#include <cassert>
#include <cstring>
#include <algorithm>
#include <campello_gpu/command_encoder.hpp>
#include <campello_gpu/command_buffer.hpp>
#include <campello_gpu/query_set.hpp>
#include <campello_gpu/buffer.hpp>
#include <campello_gpu/texture.hpp>
#include <campello_gpu/acceleration_structure.hpp>
#include <campello_gpu/ray_tracing_pass_encoder.hpp>
#include <campello_gpu/descriptors/bottom_level_acceleration_structure_descriptor.hpp>
#include <campello_gpu/descriptors/top_level_acceleration_structure_descriptor.hpp>
#include "common.hpp"
#include "command_encoder_handle.hpp"
#include "command_buffer_handle.hpp"
#include "render_pass_encoder_handle.hpp"
#include "compute_pass_encoder_handle.hpp"
#include "ray_tracing_pass_encoder_handle.hpp"
#include "buffer_handle.hpp"
#include "query_set_handle.hpp"
#include "texture_handle.hpp"
#include "texture_view_handle.hpp"
#include "surface_handle.hpp"
#include "acceleration_structure_handle.hpp"

using namespace systems::leal::campello_gpu;

namespace {
    // The layout a copy leaves its destination in. Bind groups describe
    // sampled textures as SHADER_READ_ONLY_OPTIMAL (createBindGroup), so a
    // texture that can be sampled must end there, as Texture::upload() does:
    // GENERAL made every later draw sampling it invalid
    // (VUID-vkCmdDraw-None-09600; Adreno tolerated it). GENERAL otherwise.
    VkImageLayout layoutAfterCopy(const TextureHandle* t)
    {
        return ((int)t->usage & (int)TextureUsage::textureBinding) ? VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL
                                                                    : VK_IMAGE_LAYOUT_GENERAL;
    }
}

// Extern function pointers for VK_KHR_dynamic_rendering (loaded in device.cpp)
extern PFN_vkCmdBeginRenderingKHR pfnCmdBeginRenderingKHR;

// Extern function pointers for VK_KHR_acceleration_structure + VK_KHR_ray_tracing_pipeline
extern PFN_vkGetBufferDeviceAddress                pfnGetBufferDeviceAddress;
extern PFN_vkCmdBuildAccelerationStructuresKHR     pfnCmdBuildAccelerationStructuresKHR;
extern PFN_vkCmdCopyAccelerationStructureKHR       pfnCmdCopyAccelerationStructureKHR;
extern PFN_vkCmdWriteAccelerationStructuresPropertiesKHR pfnCmdWriteAccelerationStructuresPropertiesKHR;

// After a build of `as` (built with allowCompaction): writes its compacted
// size into its query, read by AccelerationStructure::getCompactedSize().
static void recordCompactedSize(VkCommandBuffer cmd, AccelerationStructureHandle *as) {
    if (as->compactedSizeQuery == VK_NULL_HANDLE || !pfnCmdWriteAccelerationStructuresPropertiesKHR) return;
    vkCmdResetQueryPool(cmd, as->compactedSizeQuery, 0, 1);
    VkMemoryBarrier barrier{};
    barrier.sType         = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    barrier.srcAccessMask = VK_ACCESS_ACCELERATION_STRUCTURE_WRITE_BIT_KHR;
    barrier.dstAccessMask = VK_ACCESS_ACCELERATION_STRUCTURE_READ_BIT_KHR;
    vkCmdPipelineBarrier(cmd,
                         VK_PIPELINE_STAGE_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,
                         VK_PIPELINE_STAGE_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,
                         0, 1, &barrier, 0, nullptr, 0, nullptr);
    pfnCmdWriteAccelerationStructuresPropertiesKHR(cmd, 1, &as->accelerationStructure,
                                                   VK_QUERY_TYPE_ACCELERATION_STRUCTURE_COMPACTED_SIZE_KHR,
                                                   as->compactedSizeQuery, 0);
    as->compactedSizeRecorded = true;
}

// The commands write `buffer` with a copy (see VulkanBufferHandle::lastCopy).
static void noteCopyInto(CommandEncoderHandle *encoder, const VulkanBufferHandle *buffer) {
    if (buffer->lastCopy) encoder->copiedInto.push_back(buffer->lastCopy);
}

CommandEncoder::CommandEncoder(void *pd) {
    this->native = pd;

    auto data = (CommandEncoderHandle *)pd;

    // Create timestamp query pool for GPU timing.
    if (data->physicalDevice != VK_NULL_HANDLE) {
        VkPhysicalDeviceProperties props;
        vkGetPhysicalDeviceProperties(data->physicalDevice, &props);
        if (props.limits.timestampComputeAndGraphics) {
            VkQueryPoolCreateInfo queryPoolInfo{};
            queryPoolInfo.sType      = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO;
            queryPoolInfo.queryType  = VK_QUERY_TYPE_TIMESTAMP;
            queryPoolInfo.queryCount = 2;
            if (vkCreateQueryPool(data->device, &queryPoolInfo, nullptr,
                                  &data->timestampQueryPool) == VK_SUCCESS) {
                data->timestampPeriod     = props.limits.timestampPeriod;
                data->timestampQueryIndex = 0;
            }
        }
    }

    // Begin the command buffer immediately so finish() always has a recording to end,
    // even if beginRenderPass / beginComputePass are never called.
    VkCommandBufferBeginInfo info{};
    info.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    info.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    vkBeginCommandBuffer(data->commandBuffer, &info);

    // Reset query pool and write start timestamp.
    if (data->timestampQueryPool != VK_NULL_HANDLE) {
        vkCmdResetQueryPool(data->commandBuffer, data->timestampQueryPool, 0, 2);
        vkCmdWriteTimestamp(data->commandBuffer,
                            VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                            data->timestampQueryPool, 0);
    }
}


CommandEncoder::~CommandEncoder() {
    auto data = (CommandEncoderHandle *)this->native;
    // Never finished: give up the recording slot (see DeviceData::acquireFrameLock()).
    if (data->holdsFrameLock && data->deviceData) {
        data->holdsFrameLock = false;
        {
            std::lock_guard<std::mutex> lock(data->deviceData->gpu_mutex);
            data->deviceData->transfers.endRecording();
        }
        data->deviceData->releaseFrameLock();
    }
    for (VkSemaphore s : data->waitSemaphores) vkDestroySemaphore(data->device, s, nullptr);
    // Clean up query pool if it wasn't transferred to CommandBuffer
    if (data->timestampQueryPool != VK_NULL_HANDLE) {
        vkDestroyQueryPool(data->device, data->timestampQueryPool, nullptr);
    }
    delete data;
}

static VkAttachmentLoadOp getLoadOp(LoadOp loadOp) {
    switch (loadOp) {
        case LoadOp::load:  return VK_ATTACHMENT_LOAD_OP_LOAD;
        case LoadOp::clear: return VK_ATTACHMENT_LOAD_OP_CLEAR;
        default: assert(false); return VK_ATTACHMENT_LOAD_OP_DONT_CARE;
    }
}

static VkAttachmentStoreOp getStoreOp(StoreOp storeOp) {
    switch (storeOp) {
        case StoreOp::store:   return VK_ATTACHMENT_STORE_OP_STORE;
        case StoreOp::discard: return VK_ATTACHMENT_STORE_OP_DONT_CARE;
        default: assert(false); return VK_ATTACHMENT_STORE_OP_DONT_CARE;
    }
}

std::shared_ptr<RenderPassEncoder>
CommandEncoder::beginRenderPass(const BeginRenderPassDescriptor &descriptor) {

    auto data = (CommandEncoderHandle *)this->native;

    // Determine whether this is a swapchain pass or an offscreen pass.
    // A pass is offscreen when the first color attachment has an explicit view set.
    const bool hasExplicitView = !descriptor.colorAttachments.empty()
                                 && descriptor.colorAttachments[0].view != nullptr;

    VkExtent2D renderExtent;
    VkImage    firstImage = VK_NULL_HANDLE;
    bool       isSwapchain = false;
    TextureHandle *offscreenOwnerTexture = nullptr;
    uint32_t   offscreenArrayLayer = 0;
    uint32_t   offscreenMipLevel   = 0;

    // MSAA resolve target (ColorAttachment::resolveTarget), if any -- see the
    // resolve-attachment-info population and pre-pass transition below.
    // Tracked separately from offscreenImage/offscreenOwnerTexture above: end()
    // must transition *this* (the single-sample result) to
    // SHADER_READ_ONLY_OPTIMAL, not the transient multisampled attachment.
    VkImage        resolveImage         = VK_NULL_HANDLE;
    TextureHandle *resolveOwnerTexture  = nullptr;
    uint32_t       resolveArrayLayer    = 0;
    uint32_t       resolveMipLevel      = 0;

    const bool useTraditional = data->deviceData && !data->deviceData->hasDynamicRendering;
    std::vector<RenderPassEncoderHandle::ExtraColorAttachment> extraColors;

    // A Surface's swapchain image (Surface::acquireNextTexture()) is passed as
    // an explicit view, but needs the swapchain treatment, not the offscreen
    // one: PRESENT_SRC_KHR layout transitions and no TextureHandle layout
    // tracking. It was already acquired by the surface, so unlike the
    // device's legacy implicit swapchain below there is nothing to acquire.
    auto *surfaceViewHandle = hasExplicitView
        ? (TextureViewHandle *)descriptor.colorAttachments[0].view->native : nullptr;
    const bool surfacePass = surfaceViewHandle && surfaceViewHandle->surface;
    // Front-buffered surface (Surface::setFrontBufferRendering()): the view is
    // the surface's back image, which the surface copies into the shared
    // front image after this command buffer. It ends in TRANSFER_SRC_OPTIMAL
    // instead of PRESENT_SRC_KHR.
    const bool sharedPresent = surfacePass && surfaceViewHandle->surface->sharedPresent;
    const VkImageLayout surfaceDoneLayout = sharedPresent ? VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL
                                                          : VK_IMAGE_LAYOUT_PRESENT_SRC_KHR;
    // The swapchain image view / format this pass renders into, from whichever
    // swapchain it is (a Surface's, or the device's legacy one).
    VkImageView swapchainAttachView = VK_NULL_HANDLE;
    VkFormat    swapchainFormat     = VK_FORMAT_UNDEFINED;

    if (surfacePass || (!hasExplicitView && data->swapchain != VK_NULL_HANDLE)) {
        // ── Swapchain path ────────────────────────────────────────────────────
        isSwapchain = true;

        if (surfacePass) {
            firstImage          = surfaceViewHandle->image;
            renderExtent        = { surfaceViewHandle->width, surfaceViewHandle->height };
            swapchainAttachView = surfaceViewHandle->imageView;
            swapchainFormat     = surfaceViewHandle->format;
        } else {
            if (!data->swapchainImageAcquired) {
                // First beginRenderPass this frame: acquire the swapchain image.
                // Bounded timeout, not UINT64_MAX — see DeviceData::
                // beginFrameRing()'s doc comment; VK_TIMEOUT here just means
                // "skip this frame", same as a beginFrameRing() timeout.
                uint32_t imageIndex = 0;

                detail::WaitScope wait("CommandEncoder::beginRenderPass");
                VkResult acquireResult = vkAcquireNextImageKHR(
                    data->device, data->swapchain, DeviceData::kWaitTimeoutNs,
                    data->imageAvailableSemaphore, VK_NULL_HANDLE, &imageIndex);

                if (acquireResult == VK_ERROR_OUT_OF_DATE_KHR) {
                    if (data->deviceData) data->deviceData->swapchainOutOfDate = true;
                    return nullptr;
                }
                if (acquireResult != VK_SUCCESS && acquireResult != VK_SUBOPTIMAL_KHR) {
                    return nullptr;
                }

                data->currentImageIndex = imageIndex;
                // Mark the image acquired as soon as the acquire semaphore is
                // actually signaled, not only once the whole block below
                // (images-in-flight wait included) succeeds. finish() reads
                // this to decide whether the resulting command buffer owns a
                // pending swapchain image that MUST be submitted (even with an
                // empty render pass) to consume that semaphore and signal this
                // frame-ring slot's fence — see the caller-side comment in
                // Renderer::rasterFrame() for why silently dropping it here
                // deadlocks the whole ring.
                data->swapchainImageAcquired = true;
                if (data->deviceData) {
                    data->deviceData->currentImageIndex = imageIndex;

                    // "Images in flight" — see DeviceData::imagesInFlight's doc
                    // comment. The swapchain has more images than
                    // kFramesInFlight ring slots, so this specific image may
                    // still be owned by an older frame than the one
                    // beginFrameRing() (in Device::createCommandEncoder(),
                    // already run for this frame by this point) just confirmed
                    // done via the ring-slot fence — that fence alone doesn't
                    // prove THIS image is free. Wait for its actual owner too.
                    if (imageIndex < data->deviceData->imagesInFlight.size()) {
                        VkFence owner = data->deviceData->imagesInFlight[imageIndex];
                        if (owner != VK_NULL_HANDLE) {
                            // Bounded timeout — see DeviceData::beginFrameRing()'s
                            // doc comment. A timeout here just means bailing out
                            // of this frame rather than hanging indefinitely;
                            // deliberately not overwriting imagesInFlight[imageIndex]
                            // below in that case, so the next attempt re-waits on
                            // the same (still real) owner instead of silently
                            // dropping track of it.
                            if (vkWaitForFences(data->device, 1, &owner, VK_TRUE,
                                                DeviceData::kWaitTimeoutNs) != VK_SUCCESS) {
                                return nullptr;
                            }
                        }
                        data->deviceData->imagesInFlight[imageIndex] =
                            data->deviceData->inFlightFences[data->frameGen];
                    }
                }
            }

            firstImage   = data->swapchainImages[data->currentImageIndex];
            renderExtent = data->imageExtent;
            swapchainAttachView = data->swapchainImageViews[data->currentImageIndex];
            swapchainFormat     = data->deviceData ? data->deviceData->surfaceFormat.format
                                                   : VK_FORMAT_UNDEFINED;
        }

        if (!useTraditional) {
            // Dynamic rendering: transition the swapchain image to COLOR_ATTACHMENT_OPTIMAL.
            // On the first pass this frame the image starts in UNDEFINED layout.
            // On a restarted pass (e.g. after an offscreen sub-pass), render_pass_encoder::end()
            // has already transitioned the image to PRESENT_SRC_KHR — use that as oldLayout.
            // The restarted pass uses loadOp::load, so the barrier must make prior color writes
            // visible and stall color output until the load/read can proceed safely.
            const bool firstPass = descriptor.colorAttachments.empty()
                                   || descriptor.colorAttachments[0].loadOp == LoadOp::clear;
            VkImageMemoryBarrier barrier{};
            barrier.sType               = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
            barrier.oldLayout           = firstPass ? VK_IMAGE_LAYOUT_UNDEFINED
                                                    : surfaceDoneLayout;
            barrier.newLayout           = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
            barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            barrier.image               = firstImage;
            barrier.subresourceRange    = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 };
            barrier.srcAccessMask       = firstPass ? VK_ACCESS_NONE
                                                    : VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
            barrier.dstAccessMask       = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT
                                          | (firstPass ? VK_ACCESS_NONE
                                                       : VK_ACCESS_COLOR_ATTACHMENT_READ_BIT);
            vkCmdPipelineBarrier(data->commandBuffer,
                                 firstPass ? VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT
                                           : VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
                                 VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
                                 0, 0, nullptr, 0, nullptr, 1, &barrier);
        }
        // Traditional render pass: the renderPass initialLayout handles the transition.
    } else if (hasExplicitView) {
        // ── Offscreen path ────────────────────────────────────────────────────
        auto *vh = (TextureViewHandle *)descriptor.colorAttachments[0].view->native;
        firstImage   = vh->image;
        renderExtent = { vh->width, vh->height };
        offscreenOwnerTexture = vh->ownerTexture;
        offscreenArrayLayer = vh->baseArrayLayer;
        offscreenMipLevel   = vh->baseMipLevel;

        if (!useTraditional) {
            // Dynamic rendering: manually transition offscreen image → COLOR_ATTACHMENT_OPTIMAL.
            // loadOp::load means the caller wants this pass's writes layered on
            // top of what's already there (RenderDrawSurface's incremental
            // accumulation — see IDrawBackend::beginOffscreenPass()'s
            // preserve_content) — this image was necessarily used as an
            // offscreen target in an earlier pass already, which
            // RenderPassEncoder::end() always leaves in
            // SHADER_READ_ONLY_OPTIMAL. Using UNDEFINED as oldLayout there (as
            // for a genuinely first-use/clear pass) is a hint that the driver
            // is free to discard prior contents during the transition — on
            // this hardware it visibly did: circles stamped while dragging
            // intermittently vanished (a dotted stroke instead of a solid
            // one), and content wiped by clear() could later resurface.
            const bool preserving = !descriptor.colorAttachments.empty() &&
                                     descriptor.colorAttachments[0].loadOp == LoadOp::load;
            VkImageMemoryBarrier barrier{};
            barrier.sType               = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
            barrier.oldLayout           = preserving ? VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL
                                                      : VK_IMAGE_LAYOUT_UNDEFINED;
            barrier.newLayout           = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
            barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            barrier.image               = firstImage;
            barrier.subresourceRange    = { VK_IMAGE_ASPECT_COLOR_BIT, offscreenMipLevel, 1, offscreenArrayLayer, 1 };
            barrier.srcAccessMask       = preserving ? VK_ACCESS_SHADER_READ_BIT
                                                      : VK_ACCESS_MEMORY_READ_BIT;
            barrier.dstAccessMask       = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
            vkCmdPipelineBarrier(data->commandBuffer,
                                 VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                                 VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
                                 0, 0, nullptr, 0, nullptr, 1, &barrier);
        }

        // MSAA resolve target, if the caller set ColorAttachment::resolveTarget
        // (see RenderPipelineDescriptor::sampleCount's doc comment -- this is
        // only meaningful alongside a multisampled pipeline/attachment). Same
        // "manually transition offscreen image" reasoning as firstImage above,
        // just always treated as a first-use/clear case: a resolve target's
        // whole purpose is to receive this pass's resolved result, so there is
        // no "preserving prior content" case to consider here the way
        // loadOp::load's offscreen-accumulation case above has.
        //
        // Populated for BOTH paths (useTraditional or not) -- rpeHandle below
        // needs these regardless, and RenderPassEncoder::end() reads them to
        // update TextureHandle::currentLayout either way. Only the manual
        // barrier is dynamic-rendering-only: the traditional VkRenderPass built
        // in the useTraditional branch below already carries this exact
        // UNDEFINED → COLOR_ATTACHMENT_OPTIMAL transition via the resolve
        // attachment's own initialLayout (see buildRenderPass()), so a second,
        // manual one here would be redundant.
        if (descriptor.colorAttachments[0].resolveTarget) {
            auto *rvh = (TextureViewHandle *)descriptor.colorAttachments[0].resolveTarget->native;
            resolveImage        = rvh->image;
            resolveOwnerTexture = rvh->ownerTexture;
            resolveArrayLayer   = rvh->baseArrayLayer;
            resolveMipLevel     = rvh->baseMipLevel;

            if (!useTraditional) {
                VkImageMemoryBarrier resolveBarrier{};
                resolveBarrier.sType               = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
                resolveBarrier.oldLayout           = VK_IMAGE_LAYOUT_UNDEFINED;
                resolveBarrier.newLayout           = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
                resolveBarrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                resolveBarrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                resolveBarrier.image               = resolveImage;
                resolveBarrier.subresourceRange    = { VK_IMAGE_ASPECT_COLOR_BIT, resolveMipLevel, 1, resolveArrayLayer, 1 };
                resolveBarrier.srcAccessMask       = VK_ACCESS_NONE;
                resolveBarrier.dstAccessMask       = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
                vkCmdPipelineBarrier(data->commandBuffer,
                                     VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                                     VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
                                     0, 0, nullptr, 0, nullptr, 1, &resolveBarrier);
            }
        }

        // Color attachments 1..N-1 (multiple render targets): the same
        // entry transition as the first one (dynamic rendering; a
        // traditional render pass does it with initialLayout), recorded
        // for end().
        for (size_t a = 1; a < descriptor.colorAttachments.size(); a++) {
            const auto &ca = descriptor.colorAttachments[a];
            if (!ca.view) continue;
            auto *evh = (TextureViewHandle *)ca.view->native;
            RenderPassEncoderHandle::ExtraColorAttachment extra;
            extra.image          = evh->image;
            extra.textureHandle  = evh->ownerTexture;
            extra.baseArrayLayer = evh->baseArrayLayer;
            extra.baseMipLevel   = evh->baseMipLevel;
            extra.viewRef        = ca.view;
            extraColors.push_back(extra);
            if (!useTraditional) {
                const bool preserving = ca.loadOp == LoadOp::load;
                VkImageMemoryBarrier barrier{};
                barrier.sType               = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
                barrier.oldLayout           = preserving ? VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL
                                                          : VK_IMAGE_LAYOUT_UNDEFINED;
                barrier.newLayout           = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
                barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                barrier.image               = extra.image;
                barrier.subresourceRange    = { VK_IMAGE_ASPECT_COLOR_BIT, extra.baseMipLevel, 1, extra.baseArrayLayer, 1 };
                barrier.srcAccessMask       = preserving ? VK_ACCESS_SHADER_READ_BIT
                                                          : VK_ACCESS_MEMORY_READ_BIT;
                barrier.dstAccessMask       = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
                vkCmdPipelineBarrier(data->commandBuffer,
                                     VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                                     VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
                                     0, 0, nullptr, 0, nullptr, 1, &barrier);
            }
        }
    } else {
        // ── No color attachment: a depth-only pass (e.g. a shadow map) renders
        // over its depth attachment; with no attachment at all, 1x1.
        renderExtent = { 1, 1 };
        if (descriptor.depthStencilAttachment.has_value() && descriptor.depthStencilAttachment->view) {
            auto *dvh = (TextureViewHandle *)descriptor.depthStencilAttachment->view->native;
            if (dvh && dvh->width > 0 && dvh->height > 0) {
                renderExtent = { dvh->width, dvh->height };
            }
        }
    }

    auto rpeHandle = new RenderPassEncoderHandle();
    rpeHandle->commandBuffer         = data->commandBuffer;
    rpeHandle->isSwapchain           = isSwapchain;
    rpeHandle->sharedPresent         = sharedPresent;
    rpeHandle->currentSwapchainImage = isSwapchain ? firstImage : VK_NULL_HANDLE;
    rpeHandle->offscreenImage        = isSwapchain ? VK_NULL_HANDLE : firstImage;
    rpeHandle->offscreenExtent       = renderExtent;
    rpeHandle->offscreenTextureHandle = isSwapchain ? nullptr : offscreenOwnerTexture;
    rpeHandle->offscreenBaseArrayLayer = offscreenArrayLayer;
    rpeHandle->offscreenBaseMipLevel   = offscreenMipLevel;
    rpeHandle->resolveImage            = resolveImage;
    rpeHandle->resolveTextureHandle    = resolveOwnerTexture;
    rpeHandle->resolveBaseArrayLayer   = resolveArrayLayer;
    rpeHandle->resolveBaseMipLevel     = resolveMipLevel;
    rpeHandle->extraColors             = extraColors;
    TextureHandle *depthOwner = nullptr;  // the depth attachment's texture, when it has one
    if (descriptor.depthStencilAttachment.has_value() && descriptor.depthStencilAttachment->view) {
        auto *dvh = (TextureViewHandle *)descriptor.depthStencilAttachment->view->native;
        depthOwner = dvh ? dvh->ownerTexture : nullptr;
    }
    rpeHandle->depthTexture = depthOwner;
    // A depth attachment that is loaded starts in the layout the last pass
    // left it in (end() records it); a cleared one's contents don't matter.
    const bool depthLoaded = descriptor.depthStencilAttachment.has_value() &&
                             (descriptor.depthStencilAttachment->depthLoadOp == LoadOp::load ||
                              descriptor.depthStencilAttachment->depthReadOnly);
    const VkImageLayout depthStartLayout = depthLoaded && depthOwner ? depthOwner->currentLayout
                                                                     : VK_IMAGE_LAYOUT_UNDEFINED;
    if (descriptor.depthStencilAttachment.has_value() && descriptor.depthStencilAttachment->view &&
        !descriptor.depthStencilAttachment->depthReadOnly) {
        auto *dvh = (TextureViewHandle *)descriptor.depthStencilAttachment->view->native;
        TextureHandle *owner = dvh ? dvh->ownerTexture : nullptr;
        if (owner && ((uint32_t)owner->usage & (uint32_t)TextureUsage::textureBinding)) {
            rpeHandle->sampledDepthImage = dvh->image;
            rpeHandle->sampledDepthAspect = VK_IMAGE_ASPECT_DEPTH_BIT;
            if (dvh->format == VK_FORMAT_D24_UNORM_S8_UINT || dvh->format == VK_FORMAT_D32_SFLOAT_S8_UINT) {
                rpeHandle->sampledDepthAspect |= VK_IMAGE_ASPECT_STENCIL_BIT;
            }
            rpeHandle->sampledDepthTexture = owner;
        }
    }
    // Keep the offscreen TextureView alive for the duration of the pass.
    // vkCmdBeginRenderingKHR records the raw VkImageView; if the CPU-side
    // TextureView is destroyed first the validation layer looks up a freed handle.
    if (hasExplicitView) {
        rpeHandle->offscreenViewRef = descriptor.colorAttachments[0].view;
        if (descriptor.colorAttachments[0].resolveTarget) {
            rpeHandle->resolveViewRef = descriptor.colorAttachments[0].resolveTarget;
        }
    }
    if (descriptor.occlusionQuerySet) {
        rpeHandle->queryPool = ((QuerySetHandle *)descriptor.occlusionQuerySet->native)->queryPool;
    }

    if (useTraditional) {
        // ── Traditional vkCmdBeginRenderPass path ─────────────────────────────
        VkRenderPass  rp = VK_NULL_HANDLE;
        VkFramebuffer fb = VK_NULL_HANDLE;
        // An imageless framebuffer takes its views here, at begin.
        std::vector<VkImageView>        beginViews;
        VkRenderPassAttachmentBeginInfo attachmentBegin{};
        attachmentBegin.sType = VK_STRUCTURE_TYPE_RENDER_PASS_ATTACHMENT_BEGIN_INFO;
        bool imagelessBegin = false;

        VkFormat depthFormat = VK_FORMAT_UNDEFINED;
        VkImageView depthView = VK_NULL_HANDLE;
        if (descriptor.depthStencilAttachment.has_value()) {
            auto *dvh = (TextureViewHandle *)descriptor.depthStencilAttachment->view->native;
            depthFormat = dvh->format;
            depthView   = dvh->imageView;
        }

        const bool colorLoadClear = descriptor.colorAttachments.empty() ||
                                    descriptor.colorAttachments[0].loadOp == LoadOp::clear;

        if (isSwapchain && !surfacePass && depthFormat == VK_FORMAT_UNDEFINED) {
            // Use the pre-built swapchain render pass and framebuffer (legacy
            // implicit swapchain only; a Surface image goes through the cached
            // render pass + transient framebuffer below, with PRESENT_SRC final layout).
            rp = colorLoadClear ? data->deviceData->swapchainRenderPassClear
                                : data->deviceData->swapchainRenderPassLoad;
            fb = data->deviceData->swapchainFramebuffers[data->currentImageIndex];
        } else {
            // Render pass for offscreen or depth cases — looked up from
            // DeviceData::offscreenRenderPassCache rather than built fresh
            // every call. See that field's doc comment: buildRenderPass()
            // is a pure function of this key, so a cache hit is always
            // functionally identical to what a fresh build would produce.
            VkImageLayout finalLayout = isSwapchain ? surfaceDoneLayout
                                                    : VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
            // A pass with no color attachments (depth-only, or fully
            // attachment-less) has no color format to derive — leave it
            // VK_FORMAT_UNDEFINED, matching depthFormat's default above when
            // there's no depth attachment either. buildRenderPass() /
            // RenderPassKey already treat VK_FORMAT_UNDEFINED as "no
            // attachment of this kind".
            VkFormat colorFormat = VK_FORMAT_UNDEFINED;
            uint32_t colorSampleCount = 1;
            if (isSwapchain) {
                colorFormat = swapchainFormat;
            } else if (!descriptor.colorAttachments.empty()) {
                auto *cvh = (TextureViewHandle *)descriptor.colorAttachments[0].view->native;
                colorFormat = cvh->format;
                // ownerTexture is null only for views made via TextureView::fromNative()
                // (see that field's doc comment) -- not a path used for render targets here.
                if (cvh->ownerTexture) colorSampleCount = cvh->ownerTexture->samples;
            }
            VkAttachmentLoadOp colorLoadOp = colorLoadClear ? VK_ATTACHMENT_LOAD_OP_CLEAR
                                                             : VK_ATTACHMENT_LOAD_OP_LOAD;

            // MSAA resolve target (ColorAttachment::resolveTarget), traditional-render-pass
            // equivalent of the dynamic-rendering path's resolveImageView wiring above -- see
            // this device.cpp's buildRenderPass() call and RenderPassKey's doc comments for why
            // both sampleCount and resolveFormat must be part of the render pass identity, and
            // Device::createRenderPipeline()'s identical call for why they must also match what
            // the pipeline itself was built compatible with.
            VkFormat    resolveFormat = VK_FORMAT_UNDEFINED;
            VkImageView resolveImageView = VK_NULL_HANDLE;
            if (!isSwapchain && !descriptor.colorAttachments.empty() &&
                descriptor.colorAttachments[0].resolveTarget) {
                auto *rvh = (TextureViewHandle *)descriptor.colorAttachments[0].resolveTarget->native;
                resolveFormat    = rvh->format;
                resolveImageView = rvh->imageView;
            }

            std::vector<VkFormat> extraColorFormats;
            for (size_t a = 1; !isSwapchain && a < descriptor.colorAttachments.size(); a++) {
                extraColorFormats.push_back(
                    ((TextureViewHandle *)descriptor.colorAttachments[a].view->native)->format);
            }
            DepthAttachmentOps depthOps{};
            if (descriptor.depthStencilAttachment.has_value()) {
                const auto &dsa = *descriptor.depthStencilAttachment;
                depthOps.loadOp  = depthLoaded ? VK_ATTACHMENT_LOAD_OP_LOAD : VK_ATTACHMENT_LOAD_OP_CLEAR;
                depthOps.storeOp = dsa.depthReadOnly || dsa.depthStoreOp == StoreOp::store
                                       ? VK_ATTACHMENT_STORE_OP_STORE
                                       : VK_ATTACHMENT_STORE_OP_DONT_CARE;
                depthOps.stencilLoadOp  = dsa.stencilReadOnly || dsa.stencilLoadOp == LoadOp::load
                                              ? VK_ATTACHMENT_LOAD_OP_LOAD
                                              : VK_ATTACHMENT_LOAD_OP_CLEAR;
                depthOps.stencilStoreOp = dsa.stencilReadOnly || dsa.stencilStoreOp == StoreOp::store
                                              ? VK_ATTACHMENT_STORE_OP_STORE
                                              : VK_ATTACHMENT_STORE_OP_DONT_CARE;
                // A stencil load also keeps the image's contents.
                const bool keepContents = depthOps.loadOp == VK_ATTACHMENT_LOAD_OP_LOAD ||
                                          depthOps.stencilLoadOp == VK_ATTACHMENT_LOAD_OP_LOAD;
                depthOps.initialLayout = keepContents && depthOwner ? depthOwner->currentLayout
                                                                    : VK_IMAGE_LAYOUT_UNDEFINED;
            }
            const RenderPassKey rpKey{colorFormat, depthFormat, colorLoadOp, finalLayout,
                                       colorSampleCount, resolveFormat, extraColorFormats, depthOps};
            auto& rpCache = data->deviceData->offscreenRenderPassCache;
            auto  rpIt    = rpCache.find(rpKey);
            if (rpIt != rpCache.end()) {
                rp = rpIt->second;
            } else {
                rp = buildRenderPass(data->device, colorFormat, depthFormat, colorLoadOp, finalLayout,
                                      colorSampleCount, resolveFormat, extraColorFormats, depthOps);
                rpCache.emplace(rpKey, rp);
            }

            std::vector<VkImageView> attachments(3 + extraColorFormats.size());
            // The view handles behind `attachments`, null for a swapchain image.
            std::vector<TextureViewHandle *> attachmentHandles(attachments.size(), nullptr);
            uint32_t    attachCount = 0;
            if (!descriptor.colorAttachments.empty()) {
                if (isSwapchain) {
                    attachments[attachCount++] = swapchainAttachView;
                } else {
                    auto *cvh = (TextureViewHandle *)descriptor.colorAttachments[0].view->native;
                    attachmentHandles[attachCount] = cvh;
                    attachments[attachCount++]     = cvh->imageView;
                }
            }
            if (depthView != VK_NULL_HANDLE) {
                attachmentHandles[attachCount] =
                    (TextureViewHandle *)descriptor.depthStencilAttachment->view->native;
                attachments[attachCount++] = depthView;
            }
            // Must come last -- matches buildRenderPass()'s attachment push order
            // (color, then depth, then resolve) exactly.
            if (resolveImageView != VK_NULL_HANDLE) {
                attachmentHandles[attachCount] =
                    (TextureViewHandle *)descriptor.colorAttachments[0].resolveTarget->native;
                attachments[attachCount++] = resolveImageView;
            }
            // Then color attachments 1..N-1 (buildRenderPass() pushes them last).
            for (size_t a = 1; a <= extraColorFormats.size(); a++) {
                auto *evh = (TextureViewHandle *)descriptor.colorAttachments[a].view->native;
                attachmentHandles[attachCount] = evh;
                attachments[attachCount++]     = evh->imageView;
            }

            // A cached imageless framebuffer when every attachment is a
            // texture made for one (see DeviceData::imagelessFramebufferCache):
            // a view of the texture's own format, from Device::createTexture().
            bool imageless = data->deviceData->imagelessFramebuffers && attachCount > 0;
            for (uint32_t a = 0; imageless && a < attachCount; a++) {
                const TextureViewHandle *vh = attachmentHandles[a];
                const TextureHandle     *t  = vh ? vh->ownerTexture : nullptr;
                imageless = t && t->formatListed && vh->format == t->vkFormat;
            }
            if (imageless) {
                ImagelessFramebufferKey key;
                key.renderPass = rp;
                key.width      = renderExtent.width;
                key.height     = renderExtent.height;
                for (uint32_t a = 0; a < attachCount; a++) {
                    const TextureViewHandle *vh = attachmentHandles[a];
                    key.attachments.push_back({vh->ownerTexture->vkUsage, vh->ownerTexture->vkFlags,
                                               vh->width, vh->height, vh->layerCount, vh->format});
                }
                auto &fbCache = data->deviceData->imagelessFramebufferCache;
                auto  fbIt    = fbCache.find(key);
                if (fbIt == fbCache.end()) {
                    std::vector<VkFramebufferAttachmentImageInfo> imageInfos(attachCount);
                    for (uint32_t a = 0; a < attachCount; a++) {
                        const auto &k = key.attachments[a];
                        imageInfos[a]                 = {};
                        imageInfos[a].sType           = VK_STRUCTURE_TYPE_FRAMEBUFFER_ATTACHMENT_IMAGE_INFO;
                        imageInfos[a].flags           = k.flags;
                        imageInfos[a].usage           = k.usage;
                        imageInfos[a].width           = k.width;
                        imageInfos[a].height          = k.height;
                        imageInfos[a].layerCount      = k.layerCount;
                        imageInfos[a].viewFormatCount = 1;
                        imageInfos[a].pViewFormats    = &k.format;
                    }
                    VkFramebufferAttachmentsCreateInfo attachmentsInfo{};
                    attachmentsInfo.sType                    = VK_STRUCTURE_TYPE_FRAMEBUFFER_ATTACHMENTS_CREATE_INFO;
                    attachmentsInfo.attachmentImageInfoCount = attachCount;
                    attachmentsInfo.pAttachmentImageInfos    = imageInfos.data();

                    VkFramebufferCreateInfo fbInfo{};
                    fbInfo.sType           = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO;
                    fbInfo.pNext           = &attachmentsInfo;
                    fbInfo.flags           = VK_FRAMEBUFFER_CREATE_IMAGELESS_BIT;
                    fbInfo.renderPass      = rp;
                    fbInfo.attachmentCount = attachCount;
                    fbInfo.pAttachments    = nullptr;
                    fbInfo.width           = renderExtent.width;
                    fbInfo.height          = renderExtent.height;
                    fbInfo.layers          = 1;
                    VkFramebuffer created = VK_NULL_HANDLE;
                    if (vkCreateFramebuffer(data->device, &fbInfo, nullptr, &created) == VK_SUCCESS) {
                        ++data->deviceData->framebufferCount;
                        fbIt = fbCache.emplace(std::move(key), DeviceData::CachedFramebuffer{created, 0}).first;
                    }
                }
                if (fbIt != fbCache.end()) {
                    fbIt->second.lastUsedRing = data->deviceData->ringCount;
                    fb = fbIt->second.framebuffer;
                    beginViews.assign(attachments.begin(), attachments.begin() + attachCount);
                    attachmentBegin.attachmentCount = attachCount;
                    attachmentBegin.pAttachments    = beginViews.data();
                    imagelessBegin = true;
                }
            }

            if (!imagelessBegin) {
                VkFramebufferCreateInfo fbInfo{};
                fbInfo.sType           = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO;
                fbInfo.renderPass      = rp;
                fbInfo.attachmentCount = attachCount;
                fbInfo.pAttachments    = attachments.data();
                fbInfo.width           = renderExtent.width;
                fbInfo.height          = renderExtent.height;
                fbInfo.layers          = 1;
                if (vkCreateFramebuffer(data->device, &fbInfo, nullptr, &fb) == VK_SUCCESS)
                    ++data->deviceData->framebufferCount;

                // A framebuffer of these particular views (no imageless
                // framebuffers, or an attachment not made for one): destroyed
                // with the command buffer. The render pass, by contrast, is
                // owned by DeviceData::offscreenRenderPassCache (see above)
                // and must NOT also be queued for per-command-buffer
                // destruction, or the first frame to finish would destroy a
                // handle every future frame still expects to find cached.
                data->transientFramebuffers.push_back(fb);
            }
        }

        // Collect clear values.
        std::vector<VkClearValue> clearValues;
        if (!descriptor.colorAttachments.empty()) {
            VkClearValue cv{};
            const auto &ca = descriptor.colorAttachments[0];
            cv.color = { .float32 = { ca.clearValue[0], ca.clearValue[1],
                                      ca.clearValue[2], ca.clearValue[3] } };
            clearValues.push_back(cv);
        }
        if (depthFormat != VK_FORMAT_UNDEFINED) {
            VkClearValue dv{};
            dv.depthStencil = { descriptor.depthStencilAttachment->depthClearValue,
                                descriptor.depthStencilAttachment->stencilClearValue };
            clearValues.push_back(dv);
        }
        // Clear values are indexed by attachment: color attachments 1..N-1
        // come after the resolve attachment (never cleared).
        if (!isSwapchain && descriptor.colorAttachments.size() > 1) {
            if (!descriptor.colorAttachments.empty() && descriptor.colorAttachments[0].resolveTarget) {
                clearValues.push_back(VkClearValue{});
            }
            for (size_t a = 1; a < descriptor.colorAttachments.size(); a++) {
                VkClearValue cv{};
                const auto &ca = descriptor.colorAttachments[a];
                cv.color = { .float32 = { ca.clearValue[0], ca.clearValue[1],
                                          ca.clearValue[2], ca.clearValue[3] } };
                clearValues.push_back(cv);
            }
        }

        VkRenderPassBeginInfo rpBegin{};
        rpBegin.sType                    = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO;
        rpBegin.pNext                    = imagelessBegin ? &attachmentBegin : nullptr;
        rpBegin.renderPass               = rp;
        rpBegin.framebuffer              = fb;
        rpBegin.renderArea.offset        = { 0, 0 };
        rpBegin.renderArea.extent        = renderExtent;
        rpBegin.clearValueCount          = (uint32_t)clearValues.size();
        rpBegin.pClearValues             = clearValues.data();
        vkCmdBeginRenderPass(data->commandBuffer, &rpBegin, VK_SUBPASS_CONTENTS_INLINE);

        rpeHandle->usesTraditionalRenderPass = true;
    } else {
        // ── Dynamic rendering path ────────────────────────────────────────────
        // Build color attachment infos.
        std::vector<VkRenderingAttachmentInfo> colorAttachments(descriptor.colorAttachments.size());
        for (uint32_t a = 0; a < (uint32_t)descriptor.colorAttachments.size(); a++) {
            VkImageView attachView;
            if (isSwapchain) {
                attachView = swapchainAttachView;
            } else {
                auto *vh = (TextureViewHandle *)descriptor.colorAttachments[a].view->native;
                attachView = vh->imageView;
            }

            colorAttachments[a]                    = {};
            colorAttachments[a].sType              = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
            colorAttachments[a].imageView          = attachView;
            colorAttachments[a].imageLayout        = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
            if (!isSwapchain && descriptor.colorAttachments[a].resolveTarget) {
                auto *rvh = (TextureViewHandle *)descriptor.colorAttachments[a].resolveTarget->native;
                colorAttachments[a].resolveMode        = VK_RESOLVE_MODE_AVERAGE_BIT;
                colorAttachments[a].resolveImageView   = rvh->imageView;
                colorAttachments[a].resolveImageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
            } else {
                colorAttachments[a].resolveMode        = VK_RESOLVE_MODE_NONE;
                colorAttachments[a].resolveImageView   = VK_NULL_HANDLE;
                colorAttachments[a].resolveImageLayout = VK_IMAGE_LAYOUT_UNDEFINED;
            }
            colorAttachments[a].loadOp             = getLoadOp(descriptor.colorAttachments[a].loadOp);
            colorAttachments[a].storeOp            = getStoreOp(descriptor.colorAttachments[a].storeOp);
            colorAttachments[a].clearValue.color   = { .float32 = {
                descriptor.colorAttachments[a].clearValue[0],
                descriptor.colorAttachments[a].clearValue[1],
                descriptor.colorAttachments[a].clearValue[2],
                descriptor.colorAttachments[a].clearValue[3],
            }};
        }

        // Build depth/stencil attachment info if requested.
        VkRenderingAttachmentInfo depthAttachmentInfo{};
        VkRenderingAttachmentInfo stencilAttachmentInfo{};
        bool hasDepthAttachment   = false;
        bool hasStencilAttachment = false;

        if (descriptor.depthStencilAttachment.has_value()) {
            const auto &dsa = *descriptor.depthStencilAttachment;
            auto *dvh = (TextureViewHandle *)dsa.view->native;

            // Determine aspect flags from the format.
            VkImageAspectFlags depthAspect = 0;
            bool formatHasDepth   = (dvh->format != VK_FORMAT_S8_UINT);
            bool formatHasStencil = (dvh->format == VK_FORMAT_D24_UNORM_S8_UINT ||
                                     dvh->format == VK_FORMAT_D32_SFLOAT_S8_UINT ||
                                     dvh->format == VK_FORMAT_S8_UINT);
            if (formatHasDepth)   depthAspect |= VK_IMAGE_ASPECT_DEPTH_BIT;
            if (formatHasStencil) depthAspect |= VK_IMAGE_ASPECT_STENCIL_BIT;

            // Transition depth image to DEPTH_STENCIL_ATTACHMENT_OPTIMAL.
            VkImageMemoryBarrier dsBarrier{};
            dsBarrier.sType               = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
            // From the layout the last pass left it in when it's loaded (UNDEFINED
            // would discard it), else UNDEFINED.
            dsBarrier.oldLayout           = depthStartLayout;
            dsBarrier.newLayout           = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
            dsBarrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            dsBarrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            dsBarrier.image               = dvh->image;
            dsBarrier.subresourceRange    = { depthAspect, 0, 1, 0, 1 };
            // Earlier depth writes (and shader reads, when it was sampled) finish first.
            dsBarrier.srcAccessMask       = VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT | VK_ACCESS_SHADER_READ_BIT;
            dsBarrier.dstAccessMask       = VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT |
                                            VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
            vkCmdPipelineBarrier(data->commandBuffer,
                                 VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
                                 VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT,
                                 0, 0, nullptr, 0, nullptr, 1, &dsBarrier);

            if (formatHasDepth) {
                depthAttachmentInfo.sType       = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
                depthAttachmentInfo.imageView   = dvh->imageView;
                depthAttachmentInfo.imageLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
                depthAttachmentInfo.resolveMode = VK_RESOLVE_MODE_NONE;
                depthAttachmentInfo.loadOp      = getLoadOp(dsa.depthLoadOp);
                depthAttachmentInfo.storeOp     = dsa.depthReadOnly
                                                  ? VK_ATTACHMENT_STORE_OP_DONT_CARE
                                                  : getStoreOp(dsa.depthStoreOp);
                depthAttachmentInfo.clearValue.depthStencil = { dsa.depthClearValue, 0 };
                hasDepthAttachment = true;
            }
            if (formatHasStencil) {
                stencilAttachmentInfo.sType       = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
                stencilAttachmentInfo.imageView   = dvh->imageView;
                stencilAttachmentInfo.imageLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
                stencilAttachmentInfo.resolveMode = VK_RESOLVE_MODE_NONE;
                stencilAttachmentInfo.loadOp      = getLoadOp(dsa.stencilLoadOp);
                stencilAttachmentInfo.storeOp     = dsa.stencilReadOnly
                                                   ? VK_ATTACHMENT_STORE_OP_DONT_CARE
                                                   : getStoreOp(dsa.stencilStoreOp);
                stencilAttachmentInfo.clearValue.depthStencil = { 0.0f, dsa.stencilClearValue };
                hasStencilAttachment = true;
            }
        }

        VkRenderingInfo rinfo{};
        rinfo.sType                = VK_STRUCTURE_TYPE_RENDERING_INFO;
        rinfo.renderArea.offset    = { 0, 0 };
        rinfo.renderArea.extent    = renderExtent;
        rinfo.layerCount           = 1;
        rinfo.colorAttachmentCount = static_cast<uint32_t>(colorAttachments.size());
        rinfo.pColorAttachments    = colorAttachments.data();
        rinfo.pDepthAttachment     = hasDepthAttachment   ? &depthAttachmentInfo   : nullptr;
        rinfo.pStencilAttachment   = hasStencilAttachment ? &stencilAttachmentInfo : nullptr;

        pfnCmdBeginRenderingKHR(data->commandBuffer, &rinfo);
    }

    // Default viewport and scissor to the full render area.
    // Users can override with setViewport() / setScissorRect() after beginRenderPass().
    VkViewport vp{};
    vp.x        = 0.0f;
    vp.y        = 0.0f;
    vp.width    = static_cast<float>(renderExtent.width);
    vp.height   = static_cast<float>(renderExtent.height);
    vp.minDepth = 0.0f;
    vp.maxDepth = 1.0f;
    vkCmdSetViewport(data->commandBuffer, 0, 1, &vp);

    VkRect2D scissor{};
    scissor.offset = { 0, 0 };
    scissor.extent = renderExtent;
    vkCmdSetScissor(data->commandBuffer, 0, 1, &scissor);

    return std::shared_ptr<RenderPassEncoder>(new RenderPassEncoder(rpeHandle));
}

std::shared_ptr<ComputePassEncoder> CommandEncoder::beginComputePass() {
    auto data = (CommandEncoderHandle *)this->native;

    auto handle = new ComputePassEncoderHandle();
    handle->commandBuffer = data->commandBuffer;

    // Earlier work in this command buffer (copies, render passes, dispatches)
    // must land before the pass's shaders read or overwrite it; see
    // ComputePassEncoder::end() for the other direction.
    VkMemoryBarrier barrier{};
    barrier.sType         = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    barrier.srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT;
    barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT |
                            VK_ACCESS_UNIFORM_READ_BIT;
    vkCmdPipelineBarrier(data->commandBuffer,
                         VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                         VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                         0, 1, &barrier, 0, nullptr, 0, nullptr);
    return std::shared_ptr<ComputePassEncoder>(new ComputePassEncoder(handle));
}

void CommandEncoder::clearBuffer(std::shared_ptr<Buffer> buffer,
                                  uint64_t offset, uint64_t size) {
    auto data      = (CommandEncoderHandle *)this->native;
    auto bufHandle = (VulkanBufferHandle *)buffer->native;
    noteCopyInto(data, bufHandle);
    vkCmdFillBuffer(data->commandBuffer, bufHandle->buffer, offset, size, 0);
}

void CommandEncoder::copyBufferToBuffer(std::shared_ptr<Buffer> source,
                                         uint64_t sourceOffset,
                                         std::shared_ptr<Buffer> destination,
                                         uint64_t destinationOffset,
                                         uint64_t size) {
    auto data   = (CommandEncoderHandle *)this->native;
    auto src    = (VulkanBufferHandle *)source->native;
    auto dst    = (VulkanBufferHandle *)destination->native;
    // Earlier copies in this command buffer must land before this one reads
    // or overwrites what they wrote (a copy into a buffer, then out of it).
    // Metal and WebGPU order the commands of an encoder; Vulkan doesn't, and
    // compute passes only order themselves (beginComputePass, end()).
    VkMemoryBarrier barrier{};
    barrier.sType         = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    barrier.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    barrier.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
    vkCmdPipelineBarrier(data->commandBuffer,
                         VK_PIPELINE_STAGE_TRANSFER_BIT,
                         VK_PIPELINE_STAGE_TRANSFER_BIT,
                         0, 1, &barrier, 0, nullptr, 0, nullptr);
    noteCopyInto(data, dst);
    VkBufferCopy region{ sourceOffset, destinationOffset, size };
    vkCmdCopyBuffer(data->commandBuffer, src->buffer, dst->buffer, 1, &region);
}

// bufferRowLength for a buffer<->image copy with rows of `bytesPerRow`
// bytes: 0 (tightly packed) unless the rows are longer than the mip's
// (padded rows, e.g. to WebGPU's and D3D12's 256-byte copy alignment); then
// the row length in texels. Block-compressed formats count whole blocks: a
// row of blocks is bytesPerRow / blockBytes blocks of blockWidth texels.
// (Dividing by their average bits per texel, as for uncompressed formats,
// read a tightly packed 64-texel ASTC/BC7 row of 256 bytes as 256 texels and
// skewed every row.)
static uint32_t bufferRowLengthFor(PixelFormat format, uint32_t mipWidth, uint64_t bytesPerRow)
{
    uint32_t rowLength = 0;
    if (bytesPerRow > 0 && isCompressedFormat(format)) {
        const auto block = getPixelFormatBlockDimensions(format);
        const uint64_t blockBytes = getPixelFormatBlockBytes(format);
        if (blockBytes > 0 && block.width > 0 && bytesPerRow % blockBytes == 0) {
            const uint64_t rowTexels = bytesPerRow / blockBytes * block.width;
            const uint64_t mipBlocksWide = (mipWidth + block.width - 1) / block.width * block.width;
            if (rowTexels > mipBlocksWide) {
                rowLength = static_cast<uint32_t>(rowTexels);
            }
        }
    } else if (bytesPerRow > 0) {
        const uint64_t texelBits = getPixelFormatSize(format);
        if (texelBits >= 8 && texelBits % 8 == 0) {
            const uint64_t texelBytes = texelBits / 8;
            if (bytesPerRow % texelBytes == 0 && bytesPerRow / texelBytes > mipWidth) {
                rowLength = static_cast<uint32_t>(bytesPerRow / texelBytes);
            }
        }
    }
    return rowLength;
}

void CommandEncoder::copyBufferToTexture(
    std::shared_ptr<Buffer>  source,
    uint64_t                 sourceOffset,
    uint64_t                 bytesPerRow,
    std::shared_ptr<Texture> destination,
    uint32_t                 mipLevel,
    uint32_t                 arrayLayer)
{
    if (!source || !destination) return;
    auto data = (CommandEncoderHandle *)this->native;
    auto bufH = (VulkanBufferHandle *)source->native;
    auto texH = (TextureHandle *)destination->native;

    // Transition destination to TRANSFER_DST_OPTIMAL. oldLayout is always
    // UNDEFINED here, not texH->currentLayout: this call only ever targets
    // one specific (mipLevel, arrayLayer) subresource, but currentLayout is
    // a single whole-texture scalar -- for a multi-face/multi-call upload
    // (e.g. one copyBufferToTexture() per cubemap face), a later face's
    // barrier would otherwise claim whatever the *previous* face's call left
    // in that shared scalar (typically GENERAL, set below) even though this
    // face's subresource was never actually touched and is genuinely still
    // UNDEFINED -- tripping VUID-vkCmdDraw-None-09600 the first time
    // something samples the "untransitioned" faces. UNDEFINED is always a
    // valid oldLayout to claim (it just means "don't preserve prior
    // contents"), which is exactly true here since this call fully
    // overwrites the subresource's contents regardless of what came before.
    VkImageMemoryBarrier barrier{};
    barrier.sType               = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
    barrier.oldLayout           = VK_IMAGE_LAYOUT_UNDEFINED;
    barrier.newLayout           = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
    barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    barrier.image               = texH->image;
    barrier.subresourceRange    = { VK_IMAGE_ASPECT_COLOR_BIT, mipLevel, 1, arrayLayer, 1 };
    barrier.srcAccessMask       = VK_ACCESS_MEMORY_READ_BIT;
    barrier.dstAccessMask       = VK_ACCESS_TRANSFER_WRITE_BIT;
    vkCmdPipelineBarrier(data->commandBuffer,
                         VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                         VK_PIPELINE_STAGE_TRANSFER_BIT,
                         0, 0, nullptr, 0, nullptr, 1, &barrier);

    uint32_t mipWidth  = std::max(1u, texH->width  >> mipLevel);
    uint32_t mipHeight = std::max(1u, texH->height >> mipLevel);

    const uint32_t rowLength = bufferRowLengthFor(texH->pixelFormat, mipWidth, bytesPerRow);
    VkBufferImageCopy region{};
    region.bufferOffset                    = sourceOffset;
    region.bufferRowLength                 = rowLength;
    region.bufferImageHeight               = 0;
    region.imageSubresource.aspectMask     = VK_IMAGE_ASPECT_COLOR_BIT;
    region.imageSubresource.mipLevel       = mipLevel;
    region.imageSubresource.baseArrayLayer = arrayLayer;
    region.imageSubresource.layerCount     = 1;
    region.imageOffset                     = { 0, 0, 0 };
    region.imageExtent                     = { mipWidth, mipHeight, 1 };

    vkCmdCopyBufferToImage(data->commandBuffer,
                           bufH->buffer,
                           texH->image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                           1, &region);

    // Leave the destination ready to sample (see layoutAfterCopy()).
    barrier.oldLayout     = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
    barrier.newLayout     = layoutAfterCopy(texH);
    barrier.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    barrier.dstAccessMask = VK_ACCESS_MEMORY_READ_BIT;
    vkCmdPipelineBarrier(data->commandBuffer,
                         VK_PIPELINE_STAGE_TRANSFER_BIT,
                         VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                         0, 0, nullptr, 0, nullptr, 1, &barrier);
    texH->currentLayout = layoutAfterCopy(texH);
}

void CommandEncoder::copyBufferToTextureRegion(
    std::shared_ptr<Buffer>  source,
    uint64_t                 sourceOffset,
    uint64_t                 bytesPerRow,
    std::shared_ptr<Texture> destination,
    uint32_t                 mipLevel,
    uint32_t                 arrayLayer,
    uint32_t                 x,
    uint32_t                 y,
    uint32_t                 width,
    uint32_t                 height)
{
    if (!source || !destination || width == 0 || height == 0 || bytesPerRow == 0) return;
    auto data = (CommandEncoderHandle *)this->native;
    auto bufH = (VulkanBufferHandle *)source->native;
    auto texH = (TextureHandle *)destination->native;

    // Unlike copyBufferToTexture, the rest of the texture must survive: the
    // transition starts from the layout the texture is really in.
    VkImageMemoryBarrier barrier{};
    barrier.sType               = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
    barrier.oldLayout           = texH->currentLayout;
    barrier.newLayout           = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
    barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    barrier.image               = texH->image;
    barrier.subresourceRange    = { VK_IMAGE_ASPECT_COLOR_BIT, mipLevel, 1, arrayLayer, 1 };
    barrier.srcAccessMask       = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
    barrier.dstAccessMask       = VK_ACCESS_TRANSFER_WRITE_BIT;
    vkCmdPipelineBarrier(data->commandBuffer,
                         VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                         VK_PIPELINE_STAGE_TRANSFER_BIT,
                         0, 0, nullptr, 0, nullptr, 1, &barrier);

    const uint64_t texelBits = getPixelFormatSize(texH->pixelFormat);
    const uint64_t texelBytes = texelBits >= 8 ? texelBits / 8 : 1;
    VkBufferImageCopy region{};
    region.bufferOffset                    = sourceOffset;
    region.bufferRowLength                 = static_cast<uint32_t>(bytesPerRow / texelBytes);
    region.bufferImageHeight               = 0;
    region.imageSubresource.aspectMask     = VK_IMAGE_ASPECT_COLOR_BIT;
    region.imageSubresource.mipLevel       = mipLevel;
    region.imageSubresource.baseArrayLayer = arrayLayer;
    region.imageSubresource.layerCount     = 1;
    region.imageOffset                     = { static_cast<int32_t>(x), static_cast<int32_t>(y), 0 };
    region.imageExtent                     = { width, height, 1 };
    vkCmdCopyBufferToImage(data->commandBuffer, bufH->buffer, texH->image,
                           VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &region);

    barrier.oldLayout     = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
    barrier.newLayout     = layoutAfterCopy(texH);
    barrier.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    barrier.dstAccessMask = VK_ACCESS_MEMORY_READ_BIT;
    vkCmdPipelineBarrier(data->commandBuffer,
                         VK_PIPELINE_STAGE_TRANSFER_BIT,
                         VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                         0, 0, nullptr, 0, nullptr, 1, &barrier);
    texH->currentLayout = layoutAfterCopy(texH);
}

void CommandEncoder::copyTextureToBuffer(
    std::shared_ptr<Texture> source,
    uint32_t mipLevel,
    uint32_t arrayLayer,
    std::shared_ptr<Buffer> destination,
    uint64_t destinationOffset,
    uint64_t bytesPerRow)
{
    if (!source || !destination) return;
    auto data = (CommandEncoderHandle *)this->native;
    auto texH = (TextureHandle *)source->native;
    auto bufH = (VulkanBufferHandle *)destination->native;

    // Transition source image to TRANSFER_SRC_OPTIMAL.
    VkImageMemoryBarrier barrier{};
    barrier.sType               = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
    barrier.oldLayout           = texH->currentLayout;
    barrier.newLayout           = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
    barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    barrier.image               = texH->image;
    barrier.subresourceRange    = { VK_IMAGE_ASPECT_COLOR_BIT, mipLevel, 1, arrayLayer, 1 };
    barrier.srcAccessMask       = VK_ACCESS_MEMORY_WRITE_BIT;
    barrier.dstAccessMask       = VK_ACCESS_TRANSFER_READ_BIT;
    vkCmdPipelineBarrier(data->commandBuffer,
                         VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                         VK_PIPELINE_STAGE_TRANSFER_BIT,
                         0, 0, nullptr, 0, nullptr, 1, &barrier);

    uint32_t mipWidth  = std::max(1u, texH->width  >> mipLevel);
    uint32_t mipHeight = std::max(1u, texH->height >> mipLevel);

    // Rows of bytesPerRow bytes, as on the other backends (it used to be
    // ignored: rows were always tightly packed here, so a caller padding
    // them to WebGPU's 256-byte alignment got skewed rows on Vulkan only).
    VkBufferImageCopy region{};
    region.bufferOffset                    = destinationOffset;
    region.bufferRowLength                 = bufferRowLengthFor(texH->pixelFormat, mipWidth, bytesPerRow);
    region.bufferImageHeight               = 0;
    region.imageSubresource.aspectMask     = VK_IMAGE_ASPECT_COLOR_BIT;
    region.imageSubresource.mipLevel       = mipLevel;
    region.imageSubresource.baseArrayLayer = arrayLayer;
    region.imageSubresource.layerCount     = 1;
    region.imageOffset                     = { 0, 0, 0 };
    region.imageExtent                     = { mipWidth, mipHeight, 1 };

    noteCopyInto(data, bufH);
    vkCmdCopyImageToBuffer(data->commandBuffer,
                           texH->image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                           bufH->buffer, 1, &region);

    // Restore previous layout (promote UNDEFINED → GENERAL so content is preserved).
    VkImageLayout restoreLayout = (texH->currentLayout == VK_IMAGE_LAYOUT_UNDEFINED)
                                  ? VK_IMAGE_LAYOUT_GENERAL
                                  : texH->currentLayout;
    barrier.oldLayout     = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
    barrier.newLayout     = restoreLayout;
    barrier.srcAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
    barrier.dstAccessMask = VK_ACCESS_MEMORY_READ_BIT;
    vkCmdPipelineBarrier(data->commandBuffer,
                         VK_PIPELINE_STAGE_TRANSFER_BIT,
                         VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                         0, 0, nullptr, 0, nullptr, 1, &barrier);
    texH->currentLayout = restoreLayout;
}

void CommandEncoder::copyTextureToTexture(
    std::shared_ptr<Texture> source,
    uint32_t srcMipLevel,
    const Offset3D& sourceOffset,
    std::shared_ptr<Texture> destination,
    uint32_t dstMipLevel,
    const Offset3D& destinationOffset,
    const Extent3D& extent)
{
    if (!source || !destination) return;
    auto data = (CommandEncoderHandle *)this->native;
    auto srcH = (TextureHandle *)source->native;
    auto dstH = (TextureHandle *)destination->native;

    // Transition both images to their required transfer layouts.
    VkImageMemoryBarrier barriers[2] = {};

    barriers[0].sType               = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
    barriers[0].oldLayout           = srcH->currentLayout;
    barriers[0].newLayout           = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
    barriers[0].srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    barriers[0].dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    barriers[0].image               = srcH->image;
    barriers[0].subresourceRange    = { VK_IMAGE_ASPECT_COLOR_BIT, srcMipLevel, 1, 0, VK_REMAINING_ARRAY_LAYERS };
    barriers[0].srcAccessMask       = VK_ACCESS_MEMORY_WRITE_BIT;
    barriers[0].dstAccessMask       = VK_ACCESS_TRANSFER_READ_BIT;

    barriers[1].sType               = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
    barriers[1].oldLayout           = dstH->currentLayout;
    barriers[1].newLayout           = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
    barriers[1].srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    barriers[1].dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    barriers[1].image               = dstH->image;
    barriers[1].subresourceRange    = { VK_IMAGE_ASPECT_COLOR_BIT, dstMipLevel, 1, 0, VK_REMAINING_ARRAY_LAYERS };
    barriers[1].srcAccessMask       = VK_ACCESS_MEMORY_READ_BIT;
    barriers[1].dstAccessMask       = VK_ACCESS_TRANSFER_WRITE_BIT;

    vkCmdPipelineBarrier(data->commandBuffer,
                         VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                         VK_PIPELINE_STAGE_TRANSFER_BIT,
                         0, 0, nullptr, 0, nullptr, 2, barriers);

    VkImageCopy copyRegion{};
    copyRegion.srcSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, srcMipLevel, 0, 1 };
    copyRegion.srcOffset      = { sourceOffset.x, sourceOffset.y, sourceOffset.z };
    copyRegion.dstSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, dstMipLevel, 0, 1 };
    copyRegion.dstOffset      = { destinationOffset.x, destinationOffset.y, destinationOffset.z };
    copyRegion.extent         = { extent.width, extent.height, extent.depth };

    vkCmdCopyImage(data->commandBuffer,
                   srcH->image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                   dstH->image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                   1, &copyRegion);

    // Restore layouts. Source goes back to what it was; the destination is
    // left ready to sample (see layoutAfterCopy()).
    VkImageLayout srcRestore = (srcH->currentLayout == VK_IMAGE_LAYOUT_UNDEFINED)
                               ? VK_IMAGE_LAYOUT_GENERAL
                               : srcH->currentLayout;

    barriers[0].oldLayout     = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
    barriers[0].newLayout     = srcRestore;
    barriers[0].srcAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
    barriers[0].dstAccessMask = VK_ACCESS_MEMORY_READ_BIT;
    barriers[0].subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, srcMipLevel, 1, 0, VK_REMAINING_ARRAY_LAYERS };

    barriers[1].oldLayout     = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
    barriers[1].newLayout     = layoutAfterCopy(dstH);
    barriers[1].srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    barriers[1].dstAccessMask = VK_ACCESS_MEMORY_READ_BIT;
    barriers[1].subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, dstMipLevel, 1, 0, VK_REMAINING_ARRAY_LAYERS };

    vkCmdPipelineBarrier(data->commandBuffer,
                         VK_PIPELINE_STAGE_TRANSFER_BIT,
                         VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                         0, 0, nullptr, 0, nullptr, 2, barriers);

    srcH->currentLayout = srcRestore;
    dstH->currentLayout = layoutAfterCopy(dstH);
}

bool CommandEncoder::generateMipmaps(std::shared_ptr<Texture> texture) {
    if (!texture || !texture->native) return false;
    auto data = (CommandEncoderHandle *)this->native;
    auto texH = (TextureHandle *)texture->native;

    uint32_t mipLevels = texH->mipLevels;
    if (mipLevels <= 1) return false;

    for (uint32_t mip = 1; mip < mipLevels; ++mip) {
        uint32_t srcWidth  = std::max(1u, texH->width  >> (mip - 1));
        uint32_t srcHeight = std::max(1u, texH->height >> (mip - 1));
        uint32_t dstWidth  = std::max(1u, texH->width  >> mip);
        uint32_t dstHeight = std::max(1u, texH->height >> mip);

        // Transition source mip to TRANSFER_SRC_OPTIMAL.
        // mip-1's *actual* current layout depends on whether this is the
        // first iteration or not: on the first (mip==1), mip-1 is mip 0,
        // which has never been touched by this function, so it's still
        // whatever the texture's whole-resource currentLayout says (its
        // post-upload layout). On every later iteration, mip-1 was the
        // *destination* of the previous iteration, which always restores to
        // SHADER_READ_ONLY_OPTIMAL below (texH->currentLayout is a single
        // whole-texture scalar, only updated once after the whole loop
        // finishes -- reading it fresh here on every iteration was stale
        // from the second iteration onward, claiming a since-changed layout
        // and tripping VUID-VkImageMemoryBarrier-oldLayout-01197).
        VkImageMemoryBarrier srcBarrier{};
        srcBarrier.sType               = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
        srcBarrier.oldLayout           = (mip == 1) ? texH->currentLayout : VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        srcBarrier.newLayout           = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
        srcBarrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        srcBarrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        srcBarrier.image               = texH->image;
        srcBarrier.subresourceRange    = { VK_IMAGE_ASPECT_COLOR_BIT, mip - 1, 1, 0, VK_REMAINING_ARRAY_LAYERS };
        srcBarrier.srcAccessMask       = VK_ACCESS_MEMORY_WRITE_BIT;
        srcBarrier.dstAccessMask       = VK_ACCESS_TRANSFER_READ_BIT;
        vkCmdPipelineBarrier(data->commandBuffer,
                             VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                             VK_PIPELINE_STAGE_TRANSFER_BIT,
                             0, 0, nullptr, 0, nullptr, 1, &srcBarrier);

        // Transition destination mip to TRANSFER_DST_OPTIMAL. mip is always
        // being touched for the first (and only) time here, regardless of
        // iteration, so its actual layout is unconditionally UNDEFINED.
        VkImageMemoryBarrier dstBarrier{};
        dstBarrier.sType               = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
        dstBarrier.oldLayout           = VK_IMAGE_LAYOUT_UNDEFINED;
        dstBarrier.newLayout           = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
        dstBarrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        dstBarrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        dstBarrier.image               = texH->image;
        dstBarrier.subresourceRange    = { VK_IMAGE_ASPECT_COLOR_BIT, mip, 1, 0, VK_REMAINING_ARRAY_LAYERS };
        dstBarrier.srcAccessMask       = VK_ACCESS_MEMORY_READ_BIT;
        dstBarrier.dstAccessMask       = VK_ACCESS_TRANSFER_WRITE_BIT;
        vkCmdPipelineBarrier(data->commandBuffer,
                             VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                             VK_PIPELINE_STAGE_TRANSFER_BIT,
                             0, 0, nullptr, 0, nullptr, 1, &dstBarrier);

        // One region per array layer (cubemap faces / array texture layers)
        // — a single VkImageBlit's subresource only ever covers one
        // baseArrayLayer+layerCount slice, so blitting all layers of a
        // layer > 1 texture (e.g. a ttCube environment map) in one call
        // requires one region per layer, not a single hardcoded layer 0
        // region. Without this, only layer/face 0 ever got real blitted
        // content for mip levels > 0 -- the surrounding barriers already
        // transition every layer via VK_REMAINING_ARRAY_LAYERS, so this was
        // silently leaving faces 1..N's higher mips with whatever
        // uninitialized memory the image allocation happened to contain.
        uint32_t layerCount = std::max(1u, texH->arrayLayers);
        std::vector<VkImageBlit> blitRegions(layerCount);
        for (uint32_t layer = 0; layer < layerCount; ++layer) {
            VkImageBlit &blitRegion = blitRegions[layer];
            blitRegion.srcSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, mip - 1, layer, 1 };
            blitRegion.srcOffsets[0]  = { 0, 0, 0 };
            blitRegion.srcOffsets[1]  = { (int32_t)srcWidth, (int32_t)srcHeight, 1 };
            blitRegion.dstSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, mip, layer, 1 };
            blitRegion.dstOffsets[0]  = { 0, 0, 0 };
            blitRegion.dstOffsets[1]  = { (int32_t)dstWidth, (int32_t)dstHeight, 1 };
        }

        vkCmdBlitImage(data->commandBuffer,
                       texH->image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                       texH->image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                       static_cast<uint32_t>(blitRegions.size()), blitRegions.data(), VK_FILTER_LINEAR);

        // Restore both mips to SHADER_READ_ONLY_OPTIMAL (sampling-ready).
        // This must be the same target both barriers use, and the same one
        // the *next* iteration's src-entry barrier above expects its source
        // (this iteration's destination) to already be in -- previously the
        // destination restored to GENERAL while the source restored to
        // texH->currentLayout (typically SHADER_READ_ONLY_OPTIMAL), an
        // inconsistency that left every mip but the last one correctly
        // sampling-ready and the last mip stuck in GENERAL.
        srcBarrier.oldLayout     = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
        srcBarrier.newLayout     = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        srcBarrier.srcAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
        srcBarrier.dstAccessMask = VK_ACCESS_MEMORY_READ_BIT;
        vkCmdPipelineBarrier(data->commandBuffer,
                             VK_PIPELINE_STAGE_TRANSFER_BIT,
                             VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                             0, 0, nullptr, 0, nullptr, 1, &srcBarrier);

        dstBarrier.oldLayout     = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
        dstBarrier.newLayout     = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        dstBarrier.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        dstBarrier.dstAccessMask = VK_ACCESS_MEMORY_READ_BIT;
        vkCmdPipelineBarrier(data->commandBuffer,
                             VK_PIPELINE_STAGE_TRANSFER_BIT,
                             VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                             0, 0, nullptr, 0, nullptr, 1, &dstBarrier);
    }

    texH->currentLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    return true;
}

std::shared_ptr<CommandBuffer> CommandEncoder::finish() {
    auto data = (CommandEncoderHandle *)this->native;

    // Write end timestamp before ending command buffer
    if (data->timestampQueryPool != VK_NULL_HANDLE) {
        vkCmdWriteTimestamp(data->commandBuffer, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, data->timestampQueryPool, 1);
    }

    if (!data->copiedInto.empty()) {
        // For Buffer::download(): the copies become visible to the CPU.
        VkMemoryBarrier barrier{};
        barrier.sType         = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
        barrier.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        barrier.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
        vkCmdPipelineBarrier(data->commandBuffer, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT,
                             0, 1, &barrier, 0, nullptr, 0, nullptr);
    }

    VkResult endResult = vkEndCommandBuffer(data->commandBuffer);
    if (endResult != VK_SUCCESS) {
        return nullptr;
    }

    auto cbHandle                = new CommandBufferHandle();
    cbHandle->device             = data->device;
    cbHandle->commandPool        = data->commandPool;
    cbHandle->deviceData         = data->deviceData;
    // The recording slot now belongs to the command buffer: released when
    // it's submitted, or destroyed unsubmitted.
    cbHandle->holdsFrameLock     = data->holdsFrameLock;
    data->holdsFrameLock         = false;
    cbHandle->commandBuffer      = data->commandBuffer;
    cbHandle->graphicsQueue      = data->graphicsQueue;
    cbHandle->swapchain          = data->swapchain;
    cbHandle->currentImageIndex  = data->currentImageIndex;
    cbHandle->frameGen           = data->frameGen;
    // Only true once vkAcquireNextImageKHR actually signaled the acquire
    // semaphore for THIS command buffer — see the swapchainImageAcquired
    // comment in beginRenderPass() above. A bare `swapchain != VK_NULL_HANDLE`
    // check here would make Device::submit() wait on an acquire semaphore
    // that was never signaled (acquire failed) and hang forever.
    cbHandle->hasSwapchain       = (data->swapchain != VK_NULL_HANDLE)
                                 && data->swapchainImageAcquired;
    cbHandle->stagingBuffers          = std::move(data->stagingBuffers);
    cbHandle->stagingMemories         = std::move(data->stagingMemories);
    cbHandle->transientRenderPasses   = std::move(data->transientRenderPasses);
    cbHandle->transientFramebuffers   = std::move(data->transientFramebuffers);
    cbHandle->retainedUntilComplete   = std::move(data->retainedUntilComplete);
    cbHandle->copiedInto              = std::move(data->copiedInto);
    cbHandle->waitSemaphores          = std::move(data->waitSemaphores);
    data->waitSemaphores.clear();
    
    // Transfer timing data
    if (data->timestampQueryPool != VK_NULL_HANDLE) {
        cbHandle->timing = std::make_shared<TimingPool>(data->device, data->timestampQueryPool);
        cbHandle->timestampPeriod = data->timestampPeriod;
        cbHandle->queryStartIndex = 0;
        cbHandle->queryEndIndex = 1;
        // Null out the encoder's reference so it doesn't get destroyed
        data->timestampQueryPool = VK_NULL_HANDLE;
    }

    return std::shared_ptr<CommandBuffer>(new CommandBuffer(cbHandle));
}

void CommandEncoder::resolveQuerySet(std::shared_ptr<QuerySet> querySet,
                                      uint32_t firstQuery, uint32_t queryCount,
                                      std::shared_ptr<Buffer> destination,
                                      uint64_t destinationOffset) {
    auto data     = (CommandEncoderHandle *)this->native;
    auto qs       = (QuerySetHandle *)querySet->native;
    auto dst      = (VulkanBufferHandle *)destination->native;
    noteCopyInto(data, dst);
    vkCmdCopyQueryPoolResults(data->commandBuffer,
                              qs->queryPool,
                              firstQuery, queryCount,
                              dst->buffer, destinationOffset,
                              sizeof(uint64_t),
                              VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT);
}

void CommandEncoder::writeTimestamp(std::shared_ptr<QuerySet> querySet,
                                     uint32_t queryIndex) {
    auto data = (CommandEncoderHandle *)this->native;
    auto qs   = (QuerySetHandle *)querySet->native;
    vkCmdWriteTimestamp(data->commandBuffer,
                        VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,
                        qs->queryPool,
                        queryIndex);
}

// ---------------------------------------------------------------------------
// Ray tracing command encoder methods
// ---------------------------------------------------------------------------

std::shared_ptr<RayTracingPassEncoder> CommandEncoder::beginRayTracingPass() {
    auto *data   = (CommandEncoderHandle *)this->native;
    auto *handle = new RayTracingPassEncoderHandle();
    handle->commandBuffer = data->commandBuffer;
    return std::shared_ptr<RayTracingPassEncoder>(new RayTracingPassEncoder(handle));
}

// Helper used by both buildAccelerationStructure overloads: allocate a
// host-visible, device-address-capable staging buffer, write data into it,
// and register it with the command encoder for cleanup after submit.
static VkDeviceAddress allocAndUploadStaging(
    CommandEncoderHandle *data,
    VkPhysicalDevice physicalDevice,
    const void *src, VkDeviceSize size)
{
    VkBufferCreateInfo bci{};
    bci.sType       = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    bci.size        = size;
    bci.usage       = VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR
                    | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
    bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;

    VkBuffer buf = VK_NULL_HANDLE;
    if (vkCreateBuffer(data->device, &bci, nullptr, &buf) != VK_SUCCESS) return 0;

    VkMemoryRequirements req{};
    vkGetBufferMemoryRequirements(data->device, buf, &req);

    VkPhysicalDeviceMemoryProperties memProps{};
    vkGetPhysicalDeviceMemoryProperties(physicalDevice, &memProps);
    uint32_t memIdx = UINT32_MAX;
    VkMemoryPropertyFlags needed = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT
                                 | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    for (uint32_t i = 0; i < memProps.memoryTypeCount; i++) {
        if ((req.memoryTypeBits & (1 << i)) &&
            (memProps.memoryTypes[i].propertyFlags & needed) == needed) {
            memIdx = i; break;
        }
    }
    if (memIdx == UINT32_MAX) { vkDestroyBuffer(data->device, buf, nullptr); return 0; }

    VkMemoryAllocateFlagsInfo fi{};
    fi.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO;
    fi.flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT;

    VkMemoryAllocateInfo ai{};
    ai.sType           = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    ai.pNext           = &fi;
    ai.allocationSize  = req.size;
    ai.memoryTypeIndex = memIdx;

    VkDeviceMemory mem = VK_NULL_HANDLE;
    if (vkAllocateMemory(data->device, &ai, nullptr, &mem) != VK_SUCCESS) {
        vkDestroyBuffer(data->device, buf, nullptr); return 0;
    }
    vkBindBufferMemory(data->device, buf, mem, 0);

    void *mapped = nullptr;
    vkMapMemory(data->device, mem, 0, size, 0, &mapped);
    if (mapped) { memcpy(mapped, src, (size_t)size); vkUnmapMemory(data->device, mem); }

    data->stagingBuffers.push_back(buf);
    data->stagingMemories.push_back(mem);

    VkBufferDeviceAddressInfo addrInfo{};
    addrInfo.sType  = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO;
    addrInfo.buffer = buf;
    return pfnGetBufferDeviceAddress(data->device, &addrInfo);
}

static VkBuildAccelerationStructureFlagsKHR mapBuildFlags(AccelerationStructureBuildFlag f) {
    VkBuildAccelerationStructureFlagsKHR out = 0;
    auto fi = (int)f;
    if (fi & (int)AccelerationStructureBuildFlag::preferFastTrace) out |= VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR;
    if (fi & (int)AccelerationStructureBuildFlag::preferFastBuild) out |= VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_BUILD_BIT_KHR;
    if (fi & (int)AccelerationStructureBuildFlag::allowUpdate)     out |= VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_UPDATE_BIT_KHR;
    if (fi & (int)AccelerationStructureBuildFlag::allowCompaction)  out |= VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_COMPACTION_BIT_KHR;
    return out;
}

static VkDeviceAddress bufAddr(VkDevice device, VkBuffer buffer) {
    VkBufferDeviceAddressInfo i{};
    i.sType  = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO;
    i.buffer = buffer;
    return pfnGetBufferDeviceAddress(device, &i);
}

void CommandEncoder::buildAccelerationStructure(
    std::shared_ptr<AccelerationStructure> dst,
    const BottomLevelAccelerationStructureDescriptor &descriptor,
    std::shared_ptr<Buffer> scratchBuffer)
{
    if (!pfnCmdBuildAccelerationStructuresKHR) return;
    auto *data   = (CommandEncoderHandle *)this->native;
    auto *asH    = (AccelerationStructureHandle *)dst->native;
    auto *scrH   = (VulkanBufferHandle *)scratchBuffer->native;

    std::vector<VkAccelerationStructureGeometryKHR> geometries;
    std::vector<uint32_t> primCounts;

    for (const auto &g : descriptor.geometries) {
        VkAccelerationStructureGeometryKHR geom{};
        geom.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR;
        geom.flags = g.opaque ? VK_GEOMETRY_OPAQUE_BIT_KHR : 0;

        if (g.type == AccelerationStructureGeometryType::triangles) {
            geom.geometryType = VK_GEOMETRY_TYPE_TRIANGLES_KHR;
            auto &tri = geom.geometry.triangles;
            tri.sType        = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_TRIANGLES_DATA_KHR;
            tri.vertexFormat = VK_FORMAT_R32G32B32_SFLOAT;
            tri.vertexStride = g.vertexStride;
            tri.maxVertex    = g.vertexCount > 0 ? g.vertexCount - 1 : 0;
            tri.indexType    = VK_INDEX_TYPE_NONE_KHR;
            if (g.vertexBuffer) {
                auto *vh = (VulkanBufferHandle *)g.vertexBuffer->native;
                tri.vertexData.deviceAddress = bufAddr(data->device, vh->buffer) + g.vertexOffset;
            }
            if (g.indexBuffer) {
                auto *ih = (VulkanBufferHandle *)g.indexBuffer->native;
                tri.indexType = (g.indexFormat == IndexFormat::uint16)
                                ? VK_INDEX_TYPE_UINT16 : VK_INDEX_TYPE_UINT32;
                tri.indexData.deviceAddress = bufAddr(data->device, ih->buffer);
            }
            if (g.transformBuffer) {
                auto *th = (VulkanBufferHandle *)g.transformBuffer->native;
                tri.transformData.deviceAddress = bufAddr(data->device, th->buffer) + g.transformOffset;
            }
            primCounts.push_back(g.indexBuffer ? g.indexCount / 3 : g.vertexCount / 3);
        } else {
            geom.geometryType = VK_GEOMETRY_TYPE_AABBS_KHR;
            auto &aabb = geom.geometry.aabbs;
            aabb.sType  = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_AABBS_DATA_KHR;
            aabb.stride = g.aabbStride;
            if (g.aabbBuffer) {
                auto *ab = (VulkanBufferHandle *)g.aabbBuffer->native;
                aabb.data.deviceAddress = bufAddr(data->device, ab->buffer) + g.aabbOffset;
            }
            primCounts.push_back(g.aabbCount);
        }
        geometries.push_back(geom);
    }

    VkAccelerationStructureBuildGeometryInfoKHR buildInfo{};
    buildInfo.sType                     = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR;
    buildInfo.type                      = VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR;
    buildInfo.flags                     = mapBuildFlags(descriptor.buildFlags);
    buildInfo.mode                      = VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR;
    buildInfo.dstAccelerationStructure  = asH->accelerationStructure;
    buildInfo.geometryCount             = (uint32_t)geometries.size();
    buildInfo.pGeometries               = geometries.data();
    buildInfo.scratchData.deviceAddress = bufAddr(data->device, scrH->buffer);

    std::vector<VkAccelerationStructureBuildRangeInfoKHR> ranges(primCounts.size());
    for (size_t i = 0; i < primCounts.size(); i++) {
        ranges[i] = { primCounts[i], 0, 0, 0 };
    }
    const VkAccelerationStructureBuildRangeInfoKHR *pRanges = ranges.data();

    pfnCmdBuildAccelerationStructuresKHR(data->commandBuffer, 1, &buildInfo, &pRanges);

    // Memory barrier so AS is visible to subsequent reads.
    VkMemoryBarrier barrier{};
    barrier.sType         = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    barrier.srcAccessMask = VK_ACCESS_ACCELERATION_STRUCTURE_WRITE_BIT_KHR;
    barrier.dstAccessMask = VK_ACCESS_ACCELERATION_STRUCTURE_READ_BIT_KHR;
    vkCmdPipelineBarrier(data->commandBuffer,
                         VK_PIPELINE_STAGE_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,
                         VK_PIPELINE_STAGE_RAY_TRACING_SHADER_BIT_KHR,
                         0, 1, &barrier, 0, nullptr, 0, nullptr);
    recordCompactedSize(data->commandBuffer, asH);
}

void CommandEncoder::buildAccelerationStructure(
    std::shared_ptr<AccelerationStructure> dst,
    const TopLevelAccelerationStructureDescriptor &descriptor,
    std::shared_ptr<Buffer> scratchBuffer)
{
    if (!pfnCmdBuildAccelerationStructuresKHR) return;
    auto *data = (CommandEncoderHandle *)this->native;
    auto *asH  = (AccelerationStructureHandle *)dst->native;
    auto *scrH = (VulkanBufferHandle *)scratchBuffer->native;

    // Build VkAccelerationStructureInstanceKHR array from descriptor.
    struct VkInstance {
        float    transform[3][4];
        uint32_t instanceCustomIndex_mask;           // [23:0] id, [31:24] mask
        uint32_t sbtOffset_flags;                    // [23:0] offset, [31:24] flags
        uint64_t accelerationStructureReference;
    };
    static_assert(sizeof(VkInstance) == 64, "VkAccelerationStructureInstanceKHR must be 64 bytes");

    std::vector<VkInstance> instances;
    instances.reserve(descriptor.instances.size());
    for (const auto &inst : descriptor.instances) {
        VkInstance vi{};
        memcpy(vi.transform, inst.transform, sizeof(vi.transform));
        vi.instanceCustomIndex_mask = ((uint32_t)(inst.instanceId & 0xFFFFFF))
                                    | ((uint32_t)(inst.mask) << 24);
        uint32_t flags = inst.opaque ? 0x1u : 0u; // VK_GEOMETRY_INSTANCE_FORCE_OPAQUE_BIT_KHR = 1
        vi.sbtOffset_flags = ((uint32_t)(inst.hitGroupOffset & 0xFFFFFF))
                           | (flags << 24);
        if (inst.blas) {
            auto *bh = (AccelerationStructureHandle *)inst.blas->native;
            vi.accelerationStructureReference = bh->deviceAddress;
        }
        instances.push_back(vi);
    }

    VkDeviceSize instBufSize = instances.size() * sizeof(VkInstance);
    VkDeviceAddress instAddr = 0;
    if (instBufSize > 0) {
        instAddr = allocAndUploadStaging(data, /*physicalDevice unused in helper*/
            // Use a separate VkPhysicalDevice lookup — we don't store it in the handle.
            // Instead, use the dedicated staging helper which gets memProps from the device.
            // Note: physicalDevice argument to allocAndUploadStaging was removed; it
            // queries memory props internally via the logical device's parent.
            // Re-implemented inline since we can't reach physicalDevice here.
            VK_NULL_HANDLE /* placeholder */ , instances.data(), instBufSize);
    }

    // If the staging helper above doesn't work (physicalDevice not available here),
    // fall back to a simpler inline allocation.
    if (instBufSize > 0 && instAddr == 0) {
        VkBufferCreateInfo bci{};
        bci.sType       = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
        bci.size        = instBufSize;
        bci.usage       = VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR
                        | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
        bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        VkBuffer instBuf = VK_NULL_HANDLE;
        if (vkCreateBuffer(data->device, &bci, nullptr, &instBuf) == VK_SUCCESS) {
            VkMemoryRequirements req{};
            vkGetBufferMemoryRequirements(data->device, instBuf, &req);

            // Pick first HOST_VISIBLE type.
            VkPhysicalDeviceMemoryProperties memProps{};
            // We can't get physicalDevice from CommandEncoderHandle — use vkGetPhysicalDeviceMemoryProperties
            // with a workaround: query via the device's feature bits.
            // For now skip and just bind to the first compatible type via VkMemoryAllocateInfo.
            VkMemoryAllocateFlagsInfo fi{};
            fi.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO;
            fi.flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT;
            VkMemoryAllocateInfo ai{};
            ai.sType           = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
            ai.pNext           = &fi;
            ai.allocationSize  = req.size;
            ai.memoryTypeIndex = 0; // Driver will choose; may fail on non-UMA

            VkDeviceMemory instMem = VK_NULL_HANDLE;
            if (vkAllocateMemory(data->device, &ai, nullptr, &instMem) == VK_SUCCESS) {
                vkBindBufferMemory(data->device, instBuf, instMem, 0);
                void *mapped = nullptr;
                if (vkMapMemory(data->device, instMem, 0, instBufSize, 0, &mapped) == VK_SUCCESS) {
                    memcpy(mapped, instances.data(), (size_t)instBufSize);
                    vkUnmapMemory(data->device, instMem);
                }
                data->stagingBuffers.push_back(instBuf);
                data->stagingMemories.push_back(instMem);
                VkBufferDeviceAddressInfo addrInfo{};
                addrInfo.sType  = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO;
                addrInfo.buffer = instBuf;
                instAddr = pfnGetBufferDeviceAddress(data->device, &addrInfo);
            } else {
                vkDestroyBuffer(data->device, instBuf, nullptr);
            }
        }
    }

    VkAccelerationStructureGeometryInstancesDataKHR instData{};
    instData.sType           = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_INSTANCES_DATA_KHR;
    instData.arrayOfPointers = VK_FALSE;
    instData.data.deviceAddress = instAddr;

    VkAccelerationStructureGeometryKHR geom{};
    geom.sType                  = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR;
    geom.geometryType           = VK_GEOMETRY_TYPE_INSTANCES_KHR;
    geom.geometry.instances     = instData;

    VkAccelerationStructureBuildGeometryInfoKHR buildInfo{};
    buildInfo.sType                     = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR;
    buildInfo.type                      = VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR;
    buildInfo.flags                     = mapBuildFlags(descriptor.buildFlags);
    buildInfo.mode                      = VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR;
    buildInfo.dstAccelerationStructure  = asH->accelerationStructure;
    buildInfo.geometryCount             = 1;
    buildInfo.pGeometries               = &geom;
    buildInfo.scratchData.deviceAddress = bufAddr(data->device, scrH->buffer);

    uint32_t instanceCount = (uint32_t)instances.size();
    VkAccelerationStructureBuildRangeInfoKHR range{ instanceCount, 0, 0, 0 };
    const VkAccelerationStructureBuildRangeInfoKHR *pRange = &range;

    pfnCmdBuildAccelerationStructuresKHR(data->commandBuffer, 1, &buildInfo, &pRange);

    VkMemoryBarrier barrier{};
    barrier.sType         = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    barrier.srcAccessMask = VK_ACCESS_ACCELERATION_STRUCTURE_WRITE_BIT_KHR;
    barrier.dstAccessMask = VK_ACCESS_ACCELERATION_STRUCTURE_READ_BIT_KHR;
    vkCmdPipelineBarrier(data->commandBuffer,
                         VK_PIPELINE_STAGE_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,
                         VK_PIPELINE_STAGE_RAY_TRACING_SHADER_BIT_KHR,
                         0, 1, &barrier, 0, nullptr, 0, nullptr);
    recordCompactedSize(data->commandBuffer, asH);
}

void CommandEncoder::updateAccelerationStructure(
    std::shared_ptr<AccelerationStructure> src,
    std::shared_ptr<AccelerationStructure> dst,
    std::shared_ptr<Buffer> scratchBuffer)
{
    if (!pfnCmdBuildAccelerationStructuresKHR) return;
    auto *data = (CommandEncoderHandle *)this->native;
    auto *srcH = (AccelerationStructureHandle *)src->native;
    auto *dstH = (AccelerationStructureHandle *)dst->native;
    auto *scrH = (VulkanBufferHandle *)scratchBuffer->native;

    // For an update, no geometries are required — the structure is updated in-place
    // using the same geometry that was used to build the source.
    VkAccelerationStructureBuildGeometryInfoKHR buildInfo{};
    buildInfo.sType                     = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR;
    buildInfo.type                      = VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR;
    buildInfo.flags                     = VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_UPDATE_BIT_KHR;
    buildInfo.mode                      = VK_BUILD_ACCELERATION_STRUCTURE_MODE_UPDATE_KHR;
    buildInfo.srcAccelerationStructure  = srcH->accelerationStructure;
    buildInfo.dstAccelerationStructure  = dstH->accelerationStructure;
    buildInfo.geometryCount             = 0;
    buildInfo.scratchData.deviceAddress = bufAddr(data->device, scrH->buffer);

    // Update with zero primitives — caller is responsible for supplying geometry
    // via the build geometry info when performing a real update with geometry.
    // For now this is a placeholder that records the update command.
    const VkAccelerationStructureBuildRangeInfoKHR *pRange = nullptr;
    pfnCmdBuildAccelerationStructuresKHR(data->commandBuffer, 1, &buildInfo, &pRange);
}

void CommandEncoder::copyAccelerationStructure(
    std::shared_ptr<AccelerationStructure> src,
    std::shared_ptr<AccelerationStructure> dst)
{
    if (!pfnCmdCopyAccelerationStructureKHR) return;
    auto *data = (CommandEncoderHandle *)this->native;
    auto *srcH = (AccelerationStructureHandle *)src->native;
    auto *dstH = (AccelerationStructureHandle *)dst->native;

    VkCopyAccelerationStructureInfoKHR copyInfo{};
    copyInfo.sType = VK_STRUCTURE_TYPE_COPY_ACCELERATION_STRUCTURE_INFO_KHR;
    copyInfo.src   = srcH->accelerationStructure;
    copyInfo.dst   = dstH->accelerationStructure;
    // Compact only into a structure made for it: a compacting copy needs a
    // source built with allowCompaction.
    copyInfo.mode  = dstH->compacted ? VK_COPY_ACCELERATION_STRUCTURE_MODE_COMPACT_KHR
                                     : VK_COPY_ACCELERATION_STRUCTURE_MODE_CLONE_KHR;
    pfnCmdCopyAccelerationStructureKHR(data->commandBuffer, &copyInfo);
}
