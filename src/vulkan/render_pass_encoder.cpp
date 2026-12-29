#include <campello_gpu/render_pass_encoder.hpp>
#include <campello_gpu/buffer.hpp>
#include <campello_gpu/render_pipeline.hpp>
#include "render_pass_encoder_handle.hpp"
#include "buffer_handle.hpp"
#include "render_pipeline_handle.hpp"
#include "bind_group_handle.hpp"
#include "query_set_handle.hpp"
#include "texture_handle.hpp"

using namespace systems::leal::campello_gpu;

// Extern function pointer for VK_KHR_dynamic_rendering (loaded in device.cpp)
extern PFN_vkCmdEndRenderingKHR pfnCmdEndRenderingKHR;

RenderPassEncoder::RenderPassEncoder(void *pd) {
    native = pd;
}

RenderPassEncoder::~RenderPassEncoder() {
    auto data = (RenderPassEncoderHandle *)native;
    delete data;
}

void RenderPassEncoder::beginOcclusionQuery(uint32_t queryIndex) {
    auto data = (RenderPassEncoderHandle *)native;
    if (data->queryPool == VK_NULL_HANDLE) return;
    vkCmdBeginQuery(data->commandBuffer, data->queryPool, queryIndex, 0);
}

namespace {

/// Before a draw with a non-coherent advanced-blend pipeline: earlier writes
/// to each pixel are visible to its blend (the render pass's self-dependency,
/// see buildRenderPass()).
void advancedBlendBarrier(RenderPassEncoderHandle *data) {
    if (!data->advancedBlendBarrier || !data->advancedBlendPipeline) return;
    VkMemoryBarrier barrier{};
    barrier.sType         = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    barrier.srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
    barrier.dstAccessMask = VK_ACCESS_COLOR_ATTACHMENT_READ_NONCOHERENT_BIT_EXT;
    vkCmdPipelineBarrier(data->commandBuffer,
                         VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
                         VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
                         VK_DEPENDENCY_BY_REGION_BIT, 1, &barrier, 0, nullptr, 0, nullptr);
}

} // namespace

void RenderPassEncoder::draw(uint32_t vertexCount, uint32_t instanceCount,
                              uint32_t firstVertex, uint32_t firstInstance) {
    auto data = (RenderPassEncoderHandle *)native;
    // The Vulkan spec requires a graphics pipeline to be bound before vkCmdDraw
    // (VUID-vkCmdDraw-None-08606); some drivers crash rather than validate this
    // when recording without a bound pipeline. Guard it the same way
    // setBindGroup()/setPushConstants() already guard on pipelineLayout below.
    if (data->pipelineLayout == VK_NULL_HANDLE) return;
    data->bindVertexBuffers();
    advancedBlendBarrier(data);
    vkCmdDraw(data->commandBuffer, vertexCount, instanceCount, firstVertex, firstInstance);
}

void RenderPassEncoder::drawIndexed(uint32_t indexCount, uint32_t instanceCount,
                                     uint32_t firstVertex, uint32_t baseVertex,
                                     uint32_t firstInstance) {
    auto data = (RenderPassEncoderHandle *)native;
    if (data->pipelineLayout == VK_NULL_HANDLE) return;
    data->bindVertexBuffers();
    advancedBlendBarrier(data);
    vkCmdDrawIndexed(data->commandBuffer, indexCount, instanceCount,
                     firstVertex, static_cast<int32_t>(baseVertex), firstInstance);
}

void RenderPassEncoder::drawIndirect(std::shared_ptr<Buffer> indirectBuffer,
                                      uint64_t indirectOffset) {
    auto data      = (RenderPassEncoderHandle *)native;
    if (data->pipelineLayout == VK_NULL_HANDLE) return;
    auto bufHandle = (VulkanBufferHandle *)indirectBuffer->native;
    // drawCount=1, stride=sizeof(VkDrawIndirectCommand)=16
    data->bindVertexBuffers();
    advancedBlendBarrier(data);
    vkCmdDrawIndirect(data->commandBuffer, bufHandle->buffer, indirectOffset, 1, 16);
}

void RenderPassEncoder::drawIndexedIndirect(std::shared_ptr<Buffer> indirectBuffer,
                                             uint64_t indirectOffset) {
    auto data      = (RenderPassEncoderHandle *)native;
    if (data->pipelineLayout == VK_NULL_HANDLE) return;
    auto bufHandle = (VulkanBufferHandle *)indirectBuffer->native;
    // drawCount=1, stride=sizeof(VkDrawIndexedIndirectCommand)=20
    data->bindVertexBuffers();
    advancedBlendBarrier(data);
    vkCmdDrawIndexedIndirect(data->commandBuffer, bufHandle->buffer, indirectOffset, 1, 20);
}

namespace {

/// A depth attachment that is also sampled (e.g. a shadow map): from the
/// attachment layout to SHADER_READ_ONLY_OPTIMAL, after its writes.
void transitionSampledDepth(RenderPassEncoderHandle *data) {
    if (data->depthTexture) {
        data->depthTexture->currentLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
    }
    if (data->sampledDepthImage == VK_NULL_HANDLE) return;
    VkImageMemoryBarrier barrier{};
    barrier.sType               = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
    barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    barrier.image               = data->sampledDepthImage;
    barrier.subresourceRange    = { data->sampledDepthAspect, 0, 1, 0, 1 };
    barrier.oldLayout           = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
    barrier.newLayout           = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    barrier.srcAccessMask       = VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
    barrier.dstAccessMask       = VK_ACCESS_SHADER_READ_BIT;
    vkCmdPipelineBarrier(data->commandBuffer,
                         VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT,
                         VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
                         0, 0, nullptr, 0, nullptr, 1, &barrier);
    if (data->sampledDepthTexture) {
        data->sampledDepthTexture->currentLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    }
}

} // namespace

void RenderPassEncoder::end() {
    auto data = (RenderPassEncoderHandle *)native;

    if (data->usesTraditionalRenderPass) {
        // Traditional render pass: finalLayout handles image transitions — no manual barriers
        // (except a sampled depth attachment, whose finalLayout is the attachment layout).
        vkCmdEndRenderPass(data->commandBuffer);
        transitionSampledDepth(data);
        // finalLayout for the offscreen case (see beginRenderPass()'s buildRenderPass() call)
        // is always SHADER_READ_ONLY_OPTIMAL — mirror that into TextureHandle::currentLayout
        // so later ops (e.g. Texture::download()) see the real layout instead of a stale one.
        if (!data->isSwapchain && data->offscreenTextureHandle) {
            data->offscreenTextureHandle->currentLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        }
        // MSAA resolve target, if this pass had one — buildRenderPass() gives the resolve
        // attachment the same finalLayout (SHADER_READ_ONLY_OPTIMAL for the offscreen case),
        // applied automatically by vkCmdEndRenderPass; mirror it into currentLayout exactly
        // like the dynamic-rendering path's identical post-pass update below.
        if (!data->isSwapchain && data->resolveTextureHandle) {
            data->resolveTextureHandle->currentLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        }
        for (auto &extra : data->extraColors) {
            if (extra.textureHandle) extra.textureHandle->currentLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        }
        return;
    }

    pfnCmdEndRenderingKHR(data->commandBuffer);
    transitionSampledDepth(data);

    // A pass begun with no attachments (BeginRenderPassDescriptor{} with no
    // color/depth targets) has neither a swapchain image nor an offscreen
    // image to transition — skip the barrier rather than issuing it against
    // VK_NULL_HANDLE, which crashes some drivers.
    if (data->isSwapchain) {
        if (data->currentSwapchainImage == VK_NULL_HANDLE) return;
    } else {
        if (data->offscreenImage == VK_NULL_HANDLE) return;
    }

    VkImageMemoryBarrier barrier{};
    barrier.sType               = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
    barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    // The specific subresource this pass's color attachment view targeted — see
    // beginRenderPass()'s entry-barrier fix and RenderPassEncoderHandle::
    // offscreenBaseArrayLayer/offscreenBaseMipLevel's doc comment. Swapchain images
    // are always subresource (mip 0, layer 0) so this is a no-op change for that path.
    barrier.subresourceRange    = { VK_IMAGE_ASPECT_COLOR_BIT, data->offscreenBaseMipLevel, 1, data->offscreenBaseArrayLayer, 1 };
    barrier.srcAccessMask       = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
    barrier.oldLayout           = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;

    if (data->isSwapchain) {
        // Swapchain: transition to PRESENT_SRC_KHR for presentation.
        barrier.image         = data->currentSwapchainImage;
        barrier.newLayout     = data->sharedPresent ? VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL
                                                    : VK_IMAGE_LAYOUT_PRESENT_SRC_KHR;
        barrier.dstAccessMask = VK_ACCESS_NONE;
        vkCmdPipelineBarrier(data->commandBuffer,
                             VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
                             VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,
                             0, 0, nullptr, 0, nullptr, 1, &barrier);
    } else {
        // Offscreen: transition to SHADER_READ_ONLY_OPTIMAL so the image can be
        // sampled in the subsequent composite draw (createBindGroup sets this layout).
        barrier.image         = data->offscreenImage;
        barrier.newLayout     = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
        vkCmdPipelineBarrier(data->commandBuffer,
                             VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
                             VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
                             0, 0, nullptr, 0, nullptr, 1, &barrier);
        if (data->offscreenTextureHandle) {
            data->offscreenTextureHandle->currentLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        }

        // MSAA resolve target, if this pass had one -- the actual single-
        // sample result a subsequent draw will sample, as opposed to the
        // transient multisampled `offscreenImage` just transitioned above
        // (whose own post-resolve content is irrelevant and never sampled).
        if (data->resolveImage != VK_NULL_HANDLE) {
            VkImageMemoryBarrier resolveBarrier{};
            resolveBarrier.sType               = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
            resolveBarrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            resolveBarrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            resolveBarrier.subresourceRange    = { VK_IMAGE_ASPECT_COLOR_BIT, data->resolveBaseMipLevel, 1, data->resolveBaseArrayLayer, 1 };
            resolveBarrier.srcAccessMask       = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
            resolveBarrier.oldLayout           = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
            resolveBarrier.image               = data->resolveImage;
            resolveBarrier.newLayout           = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
            resolveBarrier.dstAccessMask       = VK_ACCESS_SHADER_READ_BIT;
            vkCmdPipelineBarrier(data->commandBuffer,
                                 VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
                                 VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
                                 0, 0, nullptr, 0, nullptr, 1, &resolveBarrier);
            if (data->resolveTextureHandle) {
                data->resolveTextureHandle->currentLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
            }
        }

        // Color attachments 1..N-1 (multiple render targets), like the first.
        for (auto &extra : data->extraColors) {
            VkImageMemoryBarrier extraBarrier{};
            extraBarrier.sType               = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
            extraBarrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            extraBarrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            extraBarrier.subresourceRange    = { VK_IMAGE_ASPECT_COLOR_BIT, extra.baseMipLevel, 1, extra.baseArrayLayer, 1 };
            extraBarrier.srcAccessMask       = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
            extraBarrier.oldLayout           = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
            extraBarrier.image               = extra.image;
            extraBarrier.newLayout           = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
            extraBarrier.dstAccessMask       = VK_ACCESS_SHADER_READ_BIT;
            vkCmdPipelineBarrier(data->commandBuffer,
                                 VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
                                 VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
                                 0, 0, nullptr, 0, nullptr, 1, &extraBarrier);
            if (extra.textureHandle) {
                extra.textureHandle->currentLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
            }
        }
    }
}

void RenderPassEncoder::endOcclusionQuery() {
    auto data = (RenderPassEncoderHandle *)native;
    if (data->queryPool == VK_NULL_HANDLE) return;
    vkCmdEndQuery(data->commandBuffer, data->queryPool, 0);
}

void RenderPassEncoder::setIndexBuffer(const std::shared_ptr<Buffer>& buffer,
                                        IndexFormat indexFormat,
                                        uint64_t offset, int64_t size) {
    auto data      = (RenderPassEncoderHandle *)native;
    auto bufHandle = (VulkanBufferHandle *)buffer->native;
    VkIndexType vkType = (indexFormat == IndexFormat::uint16)
                             ? VK_INDEX_TYPE_UINT16
                             : VK_INDEX_TYPE_UINT32;
    if (data->indexBuffer == bufHandle->buffer && data->indexOffset == offset && data->indexType == vkType) return;
    data->indexBuffer = bufHandle->buffer;
    data->indexOffset = offset;
    data->indexType   = vkType;
    vkCmdBindIndexBuffer(data->commandBuffer, bufHandle->buffer, offset, vkType);
}

void RenderPassEncoder::setBindGroup(uint32_t index, const std::shared_ptr<BindGroup>& bindGroup,
                                      const std::vector<uint32_t> &dynamicOffsets,
                                      uint64_t dynamicOffsetsStart,
                                      uint64_t dynamicOffsetsLength) {
    if (!native) return;
    if (!bindGroup) return;
    auto data = (RenderPassEncoderHandle *)native;
    if (data->commandBuffer == VK_NULL_HANDLE) return;
    if (data->pipelineLayout == VK_NULL_HANDLE) return;
    if (!bindGroup->native) return;
    auto bg   = (BindGroupHandle *)bindGroup->native;
    if (bg->descriptorSet == VK_NULL_HANDLE) return;

    const uint32_t *offsets     = dynamicOffsets.empty() ? nullptr
                                  : dynamicOffsets.data() + dynamicOffsetsStart;
    uint32_t        offsetCount = static_cast<uint32_t>(dynamicOffsetsLength);

    vkCmdBindDescriptorSets(data->commandBuffer,
                             VK_PIPELINE_BIND_POINT_GRAPHICS,
                             data->pipelineLayout,
                             index,
                             1, &bg->descriptorSet,
                             offsetCount, offsets);
}

void RenderPassEncoder::setPushConstants(ShaderStage stages, uint32_t offset, uint32_t size, const void* pushData) {
    if (!native) return;
    if (!pushData || size == 0) return;
    auto data = (RenderPassEncoderHandle *)native;
    if (data->commandBuffer == VK_NULL_HANDLE) return;
    if (data->pipelineLayout == VK_NULL_HANDLE) return;

    VkShaderStageFlags stageFlags = 0;
    if ((int)stages & (int)ShaderStage::vertex)        stageFlags |= VK_SHADER_STAGE_VERTEX_BIT;
    if ((int)stages & (int)ShaderStage::fragment)      stageFlags |= VK_SHADER_STAGE_FRAGMENT_BIT;
    if ((int)stages & (int)ShaderStage::compute)       stageFlags |= VK_SHADER_STAGE_COMPUTE_BIT;
    if ((int)stages & (int)ShaderStage::rayGeneration) stageFlags |= VK_SHADER_STAGE_RAYGEN_BIT_KHR;
    if ((int)stages & (int)ShaderStage::miss)          stageFlags |= VK_SHADER_STAGE_MISS_BIT_KHR;
    if ((int)stages & (int)ShaderStage::closestHit)    stageFlags |= VK_SHADER_STAGE_CLOSEST_HIT_BIT_KHR;
    if ((int)stages & (int)ShaderStage::anyHit)        stageFlags |= VK_SHADER_STAGE_ANY_HIT_BIT_KHR;
    if ((int)stages & (int)ShaderStage::intersection)  stageFlags |= VK_SHADER_STAGE_INTERSECTION_BIT_KHR;

    vkCmdPushConstants(data->commandBuffer, data->pipelineLayout, stageFlags, offset, size, pushData);
}

void RenderPassEncoder::setPipeline(const std::shared_ptr<RenderPipeline>& pipeline) {
    if (!native) return;
    if (!pipeline) return;
    auto data = (RenderPassEncoderHandle *)native;
    if (data->commandBuffer == VK_NULL_HANDLE) return;
    if (!pipeline->native) return;
    auto pipe = (RenderPipelineHandle *)pipeline->native;
    if (pipe->pipeline == VK_NULL_HANDLE) return;
    vkCmdBindPipeline(data->commandBuffer, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe->pipeline);
    data->pipelineLayout = pipe->pipelineLayout; // cache for setBindGroup
    data->advancedBlendPipeline = pipe->advancedBlend;
}

void RenderPassEncoder::setScissorRect(float x, float y, float width, float height) {
    auto data = (RenderPassEncoderHandle *)native;
    VkRect2D scissor{};
    scissor.offset = { static_cast<int32_t>(x), static_cast<int32_t>(y) };
    scissor.extent = { static_cast<uint32_t>(width), static_cast<uint32_t>(height) };
    vkCmdSetScissor(data->commandBuffer, 0, 1, &scissor);
}

void RenderPassEncoder::setStencilReference(uint32_t reference) {
    auto data = (RenderPassEncoderHandle *)native;
    vkCmdSetStencilReference(data->commandBuffer,
                             VK_STENCIL_FACE_FRONT_AND_BACK,
                             reference);
}

void RenderPassEncoder::setVertexBuffer(uint32_t slot, const std::shared_ptr<Buffer>& buffer,
                                         uint64_t offset, int64_t size) {
    auto data      = (RenderPassEncoderHandle *)native;
    auto bufHandle = (VulkanBufferHandle *)buffer->native;
    if (slot >= RenderPassEncoderHandle::kVertexSlots) return;
    if (data->vertexBuffers[slot] == bufHandle->buffer && data->vertexOffsets[slot] == offset) return;
    data->vertexBuffers[slot] = bufHandle->buffer;
    data->vertexOffsets[slot] = offset;
    data->changedVertexSlots |= 1u << slot;
}

void RenderPassEncoder::setViewport(float x, float y, float width, float height,
                                     float minDepth, float maxDepth) {
    auto data = (RenderPassEncoderHandle *)native;
    VkViewport vp{};
    vp.x        = x;
    vp.y        = y;
    vp.width    = width;
    vp.height   = height;
    vp.minDepth = minDepth;
    vp.maxDepth = maxDepth;
    vkCmdSetViewport(data->commandBuffer, 0, 1, &vp);
}
