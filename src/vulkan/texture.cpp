#include <algorithm>
#include <cstring>
#include <vector>
#include <vulkan/vulkan.h>
#include <campello_gpu/texture.hpp>
#include <campello_gpu/texture_view.hpp>
#include <campello_gpu/constants/pixel_format.hpp>
#include "texture_handle.hpp"
#include "texture_view_handle.hpp"
#include "buffer_handle.hpp"
#include "common.hpp"

using namespace systems::leal::campello_gpu;

// Forward-declared; defined in device.cpp.
VkFormat pixelFormatToNative(systems::leal::campello_gpu::PixelFormat format);

Texture::Texture(void *pd) {
    this->native = pd;
}

Texture::~Texture() {
    auto handle = (TextureHandle *)native;
    std::vector<std::shared_ptr<Buffer>> doneUploads;  // released outside gpu_mutex

    // Phase 2: Update memory tracking
    if (handle->deviceData) {
        handle->deviceData->textureCount--;
        handle->deviceData->textureBytes.fetch_sub(handle->allocatedSize);
    }

    // An upload still running writes to the image: a frame slot's fence proves
    // nothing about it when no frame was submitted since.
    if (handle->deviceData && handle->buffer) {
        std::vector<std::shared_ptr<Buffer>> done;
        std::lock_guard<std::mutex> lock(handle->deviceData->gpu_mutex);
        handle->deviceData->collectUploads(done, handle->buffer.get());
        doneUploads = std::move(done);
    }
    doneUploads.clear();
    handle->buffer = nullptr;

    // Deferred, not immediate: this destructor can run while the GPU is
    // still executing a command buffer that references defaultView/image
    // (e.g. ImageCache replacing a cached entry within microseconds of a
    // frame that drew it) -- see PendingTextureDestroy's doc comment in
    // common.hpp for the full rationale and where these actually get
    // destroyed. Only falls back to destroying immediately when there's no
    // DeviceData to defer through (device already torn down).
    if (handle->deviceData) {
        DeviceData::PendingTextureDestroy pd;
        pd.view   = handle->defaultView;
        pd.image  = handle->image;
        pd.memory = handle->imageMemory;
        std::lock_guard<std::mutex> lock(handle->deviceData->gpu_mutex);
        handle->deviceData->pendingTextureDestroys[handle->deviceData->currentFrameGen].push_back(pd);
    } else {
        if (handle->defaultView != VK_NULL_HANDLE) {
            vkDestroyImageView(handle->device, handle->defaultView, nullptr);
        }
        if (handle->image != VK_NULL_HANDLE) {
            vkDestroyImage(handle->device, handle->image, nullptr);
        }
        if (handle->imageMemory != VK_NULL_HANDLE) {
            vkFreeMemory(handle->device, handle->imageMemory, nullptr);
        }
    }
    delete handle;
}

bool Texture::upload(uint64_t offset, uint64_t length, void *data) {
    auto handle = (TextureHandle *)native;

    // Textures imported via Device::createTextureFromDmaBuf() have no CPU
    // staging buffer (there's nothing to "upload" -- the memory is owned
    // externally); download() still works since it allocates its own
    // readback buffer independent of `handle->buffer`.
    if (!handle->buffer) return false;

    // The previous upload may still be reading the staging buffer.
    std::vector<std::shared_ptr<Buffer>> doneUploads;  // released outside gpu_mutex
    if (handle->deviceData) {
        std::lock_guard<std::mutex> lock(handle->deviceData->gpu_mutex);
        handle->deviceData->collectUploads(doneUploads, handle->buffer.get());
    }
    doneUploads.clear();

    // Write data into the host-visible staging buffer.
    if (!handle->buffer->upload(offset, length, data)) return false;

    // Now copy from the staging buffer into the VkImage via a one-shot
    // command buffer. VkCommandPool requires external synchronization —
    // every operation touching it or a command buffer allocated from it
    // (allocate, record, submit, free) must not run concurrently with any
    // other thread's use of the SAME pool. Texture::upload() can run on a
    // background thread (e.g. ImageLoader's worker pool) while the main
    // raster thread is simultaneously allocating/recording from this same
    // deviceData->commandPool via Device::createCommandEncoder() — an
    // earlier version of this function only held gpu_mutex around the
    // allocate and the submit+free steps, leaving the entire record
    // (vkBeginCommandBuffer..vkEndCommandBuffer) section unlocked and
    // racing against the raster thread (caught via Vulkan's validation
    // layer as UNASSIGNED-Threading-MultipleThreads-Write). Hold one lock
    // for the whole allocate-record-submit-wait-free sequence instead.
    std::unique_lock<std::mutex> lock;
    if (handle->deviceData) lock = std::unique_lock<std::mutex>(handle->deviceData->gpu_mutex);

    VkCommandBufferAllocateInfo cbAllocInfo{};
    cbAllocInfo.sType              = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    cbAllocInfo.commandPool        = handle->commandPool;
    cbAllocInfo.level              = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cbAllocInfo.commandBufferCount = 1;
    VkCommandBuffer cmd;
    if (vkAllocateCommandBuffers(handle->device, &cbAllocInfo, &cmd) != VK_SUCCESS)
        return false;

    VkCommandBufferBeginInfo beginInfo{};
    beginInfo.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    beginInfo.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    vkBeginCommandBuffer(cmd, &beginInfo);

    // Transition image → TRANSFER_DST_OPTIMAL.
    VkImageMemoryBarrier barrier{};
    barrier.sType               = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
    barrier.oldLayout           = handle->currentLayout;
    barrier.newLayout           = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
    barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    barrier.image               = handle->image;
    barrier.subresourceRange    = { VK_IMAGE_ASPECT_COLOR_BIT, 0, handle->mipLevels, 0, 1 };
    barrier.srcAccessMask       = VK_ACCESS_MEMORY_WRITE_BIT;
    barrier.dstAccessMask       = VK_ACCESS_TRANSFER_WRITE_BIT;
    // All stages: earlier frames may still be reading the old pixels.
    vkCmdPipelineBarrier(cmd,
                         VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                         VK_PIPELINE_STAGE_TRANSFER_BIT,
                         0, 0, nullptr, 0, nullptr, 1, &barrier);

    // Build one VkBufferImageCopy per mip level covered by [offset, offset+length).
    std::vector<VkBufferImageCopy> regions;
    uint64_t bufOffset = offset;
    uint32_t w = handle->width;
    uint32_t h = handle->height;
    for (uint32_t mip = 0; mip < handle->mipLevels; mip++) {
        uint64_t mipSize = (uint64_t)w * h * handle->depth * handle->samples
                           * getPixelFormatSize(handle->pixelFormat) / 8;
        if (bufOffset + mipSize > offset + length) break; // stop when we run past uploaded data

        VkBufferImageCopy region{};
        region.bufferOffset                    = bufOffset;
        region.bufferRowLength                 = 0; // tightly packed
        region.bufferImageHeight               = 0; // tightly packed
        region.imageSubresource.aspectMask     = VK_IMAGE_ASPECT_COLOR_BIT;
        region.imageSubresource.mipLevel       = mip;
        region.imageSubresource.baseArrayLayer = 0;
        region.imageSubresource.layerCount     = 1;
        region.imageOffset                     = { 0, 0, 0 };
        region.imageExtent                     = { w, h, handle->depth };
        regions.push_back(region);

        bufOffset += mipSize;
        w = std::max(1u, w / 2);
        h = std::max(1u, h / 2);
    }

    if (!regions.empty()) {
        auto bufH = (BufferHandle *)handle->buffer->native;
        vkCmdCopyBufferToImage(cmd, bufH->buffer, handle->image,
                               VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                               static_cast<uint32_t>(regions.size()), regions.data());
    }

    // Transition → SHADER_READ_ONLY_OPTIMAL so the image is ready for sampling.
    barrier.oldLayout     = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
    barrier.newLayout     = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    barrier.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    barrier.dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
    vkCmdPipelineBarrier(cmd,
                         VK_PIPELINE_STAGE_TRANSFER_BIT,
                         VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,  // nobody waits for the fence
                         0, 0, nullptr, 0, nullptr, 1, &barrier);
    handle->currentLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;

    vkEndCommandBuffer(cmd);

    // Submit; collectUploads() frees everything once the copy is done.
    VkFenceCreateInfo fenceInfo{};
    fenceInfo.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
    VkFence fence;
    vkCreateFence(handle->device, &fenceInfo, nullptr, &fence);
    VkSubmitInfo submitInfo{};
    submitInfo.sType              = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    submitInfo.commandBufferCount = 1;
    submitInfo.pCommandBuffers    = &cmd;
    // Still holding the single lock acquired at the top of this function —
    // see its comment for why the whole sequence must stay serialized.
    if (vkQueueSubmit(handle->graphicsQueue, 1, &submitInfo, fence) != VK_SUCCESS) {
        vkDestroyFence(handle->device, fence, nullptr);
        vkFreeCommandBuffers(handle->device, handle->commandPool, 1, &cmd);
        return false;
    }
    if (handle->deviceData) {
        handle->deviceData->pendingUploads.push_back({fence, cmd, handle->buffer});
    } else {
        vkWaitForFences(handle->device, 1, &fence, VK_TRUE, UINT64_MAX);
        vkDestroyFence(handle->device, fence, nullptr);
        vkFreeCommandBuffers(handle->device, handle->commandPool, 1, &cmd);
    }

    return true;
}

std::shared_ptr<TextureView> Texture::createView(PixelFormat format,
                                                   uint32_t    arrayLayerCount,
                                                   Aspect      aspect,
                                                   uint32_t    baseArrayLayer,
                                                   uint32_t    baseMipLevel,
                                                   TextureType dimension,
                                                   uint32_t    mipLevelCount) {
    auto handle = (TextureHandle *)native;

    VkFormat nativeFormat = pixelFormatToNative(format);

    // Aspect::all means "the full texture" — for color formats that's
    // COLOR_BIT, but for depth/stencil formats it means every aspect the
    // format actually has (mirrors the default-view aspect selection in
    // Device::createTexture()). Passing COLOR_BIT for a depth/stencil format
    // is a VUID violation (aspect flags must match the format's aspects);
    // some drivers tolerate it silently but it's still undefined behavior.
    VkImageAspectFlags aspectFlags = VK_IMAGE_ASPECT_COLOR_BIT;
    if (nativeFormat == VK_FORMAT_D16_UNORM || nativeFormat == VK_FORMAT_D32_SFLOAT)
        aspectFlags = VK_IMAGE_ASPECT_DEPTH_BIT;
    else if (nativeFormat == VK_FORMAT_S8_UINT)
        aspectFlags = VK_IMAGE_ASPECT_STENCIL_BIT;
    else if (nativeFormat == VK_FORMAT_D24_UNORM_S8_UINT || nativeFormat == VK_FORMAT_D32_SFLOAT_S8_UINT)
        aspectFlags = VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT;

    switch (aspect) {
        case Aspect::depthOnly:   aspectFlags = VK_IMAGE_ASPECT_DEPTH_BIT;   break;
        case Aspect::stencilOnly: aspectFlags = VK_IMAGE_ASPECT_STENCIL_BIT; break;
        default: break;
    }

    VkImageViewType viewType = VK_IMAGE_VIEW_TYPE_2D;
    switch (dimension) {
        case TextureType::tt1d:       viewType = VK_IMAGE_VIEW_TYPE_1D;       break;
        case TextureType::tt3d:       viewType = VK_IMAGE_VIEW_TYPE_3D;       break;
        case TextureType::ttCube:     viewType = VK_IMAGE_VIEW_TYPE_CUBE;     break;
        case TextureType::ttCubeArray: viewType = VK_IMAGE_VIEW_TYPE_CUBE_ARRAY; break;
        default: break;
    }

    uint32_t layerCount = (arrayLayerCount == static_cast<uint32_t>(-1))
                              ? VK_REMAINING_ARRAY_LAYERS
                              : arrayLayerCount;
    uint32_t levelCount = (mipLevelCount == static_cast<uint32_t>(-1))
                              ? VK_REMAINING_MIP_LEVELS
                              : mipLevelCount;

    VkImageViewCreateInfo viewInfo{};
    viewInfo.sType    = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
    viewInfo.image    = handle->image;
    viewInfo.viewType = viewType;
    viewInfo.format   = nativeFormat;
    viewInfo.subresourceRange.aspectMask     = aspectFlags;
    viewInfo.subresourceRange.baseMipLevel   = baseMipLevel;
    viewInfo.subresourceRange.levelCount     = levelCount;
    viewInfo.subresourceRange.baseArrayLayer = baseArrayLayer;
    viewInfo.subresourceRange.layerCount     = layerCount;

    VkImageView imageView = VK_NULL_HANDLE;
    if (vkCreateImageView(handle->device, &viewInfo, nullptr, &imageView) != VK_SUCCESS) {
        return nullptr;
    }

    uint32_t mipW = std::max(1u, handle->width  >> baseMipLevel);
    uint32_t mipH = std::max(1u, handle->height >> baseMipLevel);

    auto vh = new TextureViewHandle();
    vh->device    = handle->device;
    vh->imageView = imageView;
    vh->image     = handle->image;
    vh->format    = viewInfo.format;
    vh->width     = mipW;
    vh->height    = mipH;
    vh->layerCount = (layerCount == VK_REMAINING_ARRAY_LAYERS) ? handle->arrayLayers - baseArrayLayer
                                                               : layerCount;
    vh->owned     = true;
    vh->baseArrayLayer = baseArrayLayer;
    vh->baseMipLevel   = baseMipLevel;
    vh->ownerTexture = handle;
    vh->deviceData   = handle->deviceData;
    auto result = std::shared_ptr<TextureView>(new TextureView(vh));
    result->owner = weak_from_this().lock();
    return result;
}

uint32_t Texture::getDepthOrarrayLayers() {
    auto* h = (TextureHandle *)native;
    if (h->textureType == TextureType::tt3d)
        return h->depth;
    return h->arrayLayers;
}

TextureType Texture::getDimension() {
    return ((TextureHandle *)native)->textureType;
}

uint64_t Texture::getNativeHandle() {
    return native ? static_cast<uint64_t>((uint64_t)((TextureHandle *)native)->image) : 0;
}

PixelFormat Texture::getFormat() {
    return ((TextureHandle *)native)->pixelFormat;
}

uint32_t Texture::getWidth() {
    return ((TextureHandle *)native)->width;
}

uint32_t Texture::getHeight() {
    return ((TextureHandle *)native)->height;
}

uint32_t Texture::getMipLevelCount() {
    return ((TextureHandle *)native)->mipLevels;
}

uint32_t Texture::getSampleCount() {
    return ((TextureHandle *)native)->samples;
}

TextureUsage Texture::getUsage() {
    return ((TextureHandle *)native)->usage;
}

bool Texture::download(uint32_t mipLevel, uint32_t arrayLayer, void *data, uint64_t length) {
    if (!native || !data || length == 0) return false;
    auto handle = (TextureHandle *)native;

    // Allocate a host-visible readback buffer.
    VkBufferCreateInfo bufInfo{};
    bufInfo.sType       = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    bufInfo.size        = length;
    bufInfo.usage       = VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    bufInfo.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    VkBuffer readbackBuffer;
    if (vkCreateBuffer(handle->device, &bufInfo, nullptr, &readbackBuffer) != VK_SUCCESS)
        return false;

    VkMemoryRequirements memReq;
    vkGetBufferMemoryRequirements(handle->device, readbackBuffer, &memReq);

    VkPhysicalDeviceMemoryProperties memProps;
    vkGetPhysicalDeviceMemoryProperties(handle->physicalDevice, &memProps);

    uint32_t memTypeIndex = UINT32_MAX;
    VkMemoryPropertyFlags needed = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    for (uint32_t i = 0; i < memProps.memoryTypeCount; i++) {
        if ((memReq.memoryTypeBits & (1u << i)) &&
            (memProps.memoryTypes[i].propertyFlags & needed) == needed) {
            memTypeIndex = i;
            break;
        }
    }
    if (memTypeIndex == UINT32_MAX) {
        vkDestroyBuffer(handle->device, readbackBuffer, nullptr);
        return false;
    }

    VkMemoryAllocateInfo allocInfo{};
    allocInfo.sType           = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    allocInfo.allocationSize  = memReq.size;
    allocInfo.memoryTypeIndex = memTypeIndex;
    VkDeviceMemory readbackMemory;
    if (vkAllocateMemory(handle->device, &allocInfo, nullptr, &readbackMemory) != VK_SUCCESS) {
        vkDestroyBuffer(handle->device, readbackBuffer, nullptr);
        return false;
    }
    vkBindBufferMemory(handle->device, readbackBuffer, readbackMemory, 0);

    // Allocate a one-shot command buffer. Single lock held across the whole
    // allocate-record-submit-free sequence — see Texture::upload()'s
    // comment on the same pattern for why splitting it (as this used to)
    // races against the main raster thread's own use of this same
    // deviceData->commandPool.
    std::unique_lock<std::mutex> lock;
    if (handle->deviceData) lock = std::unique_lock<std::mutex>(handle->deviceData->gpu_mutex);

    VkCommandBufferAllocateInfo cbAllocInfo{};
    cbAllocInfo.sType              = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    cbAllocInfo.commandPool        = handle->commandPool;
    cbAllocInfo.level              = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cbAllocInfo.commandBufferCount = 1;
    VkCommandBuffer cmd;
    if (vkAllocateCommandBuffers(handle->device, &cbAllocInfo, &cmd) != VK_SUCCESS) {
        vkFreeMemory(handle->device, readbackMemory, nullptr);
        vkDestroyBuffer(handle->device, readbackBuffer, nullptr);
        return false;
    }

    VkCommandBufferBeginInfo beginInfo{};
    beginInfo.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    beginInfo.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    vkBeginCommandBuffer(cmd, &beginInfo);

    // Transition image to TRANSFER_SRC_OPTIMAL.
    VkImageLayout oldLayout = handle->currentLayout;
    VkImageMemoryBarrier barrier{};
    barrier.sType               = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
    barrier.oldLayout           = oldLayout;
    barrier.newLayout           = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
    barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    barrier.image               = handle->image;
    barrier.subresourceRange    = { VK_IMAGE_ASPECT_COLOR_BIT, mipLevel, 1, arrayLayer, 1 };
    barrier.srcAccessMask       = VK_ACCESS_MEMORY_WRITE_BIT;
    barrier.dstAccessMask       = VK_ACCESS_TRANSFER_READ_BIT;
    vkCmdPipelineBarrier(cmd,
                         VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                         VK_PIPELINE_STAGE_TRANSFER_BIT,
                         0, 0, nullptr, 0, nullptr, 1, &barrier);

    uint32_t mipWidth  = std::max(1u, handle->width  >> mipLevel);
    uint32_t mipHeight = std::max(1u, handle->height >> mipLevel);

    VkBufferImageCopy region{};
    region.bufferOffset                    = 0;
    region.bufferRowLength                 = 0;  // tightly packed
    region.bufferImageHeight               = 0;  // tightly packed
    region.imageSubresource.aspectMask     = VK_IMAGE_ASPECT_COLOR_BIT;
    region.imageSubresource.mipLevel       = mipLevel;
    region.imageSubresource.baseArrayLayer = arrayLayer;
    region.imageSubresource.layerCount     = 1;
    region.imageOffset                     = { 0, 0, 0 };
    region.imageExtent                     = { mipWidth, mipHeight, 1 };
    vkCmdCopyImageToBuffer(cmd, handle->image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                           readbackBuffer, 1, &region);

    // Restore to previous layout (promote UNDEFINED → GENERAL).
    VkImageLayout restoreLayout = (oldLayout == VK_IMAGE_LAYOUT_UNDEFINED)
                                  ? VK_IMAGE_LAYOUT_GENERAL
                                  : oldLayout;
    barrier.oldLayout     = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
    barrier.newLayout     = restoreLayout;
    barrier.srcAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
    barrier.dstAccessMask = VK_ACCESS_MEMORY_READ_BIT;
    vkCmdPipelineBarrier(cmd,
                         VK_PIPELINE_STAGE_TRANSFER_BIT,
                         VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                         0, 0, nullptr, 0, nullptr, 1, &barrier);
    handle->currentLayout = restoreLayout;

    vkEndCommandBuffer(cmd);

    // Submit and wait synchronously.
    VkFenceCreateInfo fenceInfo{};
    fenceInfo.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
    VkFence fence;
    vkCreateFence(handle->device, &fenceInfo, nullptr, &fence);

    VkSubmitInfo submitInfo{};
    submitInfo.sType              = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    submitInfo.commandBufferCount = 1;
    submitInfo.pCommandBuffers    = &cmd;
    // Still holding the single lock acquired above.
    vkQueueSubmit(handle->graphicsQueue, 1, &submitInfo, fence);
    vkWaitForFences(handle->device, 1, &fence, VK_TRUE, UINT64_MAX);
    vkDestroyFence(handle->device, fence, nullptr);

    // Read back.
    void *p;
    vkMapMemory(handle->device, readbackMemory, 0, length, 0, &p);
    memcpy(data, p, length);
    vkUnmapMemory(handle->device, readbackMemory);

    vkFreeCommandBuffers(handle->device, handle->commandPool, 1, &cmd);
    lock.unlock();

    vkFreeMemory(handle->device, readbackMemory, nullptr);
    vkDestroyBuffer(handle->device, readbackBuffer, nullptr);

    return true;
}

void Texture::downloadAsync(uint32_t mipLevel, uint32_t arrayLayer, void* data, uint64_t length,
                            std::function<void(bool)> callback) {
    callback(download(mipLevel, arrayLayer, data, length));
}
