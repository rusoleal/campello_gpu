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
#include "../common/texture_layout.hpp"

using namespace systems::leal::campello_gpu;

// Forward-declared; defined in device.cpp.
VkFormat pixelFormatToNative(systems::leal::campello_gpu::PixelFormat format);

Texture::Texture(void *pd) {
    this->native = pd;
}

Texture::~Texture() {
    auto handle = (TextureHandle *)native;
    // Phase 2: Update memory tracking
    if (handle->deviceData) {
        handle->deviceData->textureCount--;
        handle->deviceData->textureBytes.fetch_sub(handle->allocatedSize);
    }

    // Destroyed once the GPU is done with it: a frame just submitted, an
    // upload still copying, or commands being recorded may use it.
    Transfers::Dropped dropped;
    dropped.view   = handle->defaultView;
    dropped.image  = handle->image;
    dropped.memory = handle->imageMemory;
    handle->deviceData->transfers.drop(dropped);
    delete handle;
}

// Copies `mips`, one after the other in `data`, into `layer` from `firstMip`.
static bool uploadMips(TextureHandle *handle, const std::vector<detail::MipLayout> &mips, uint32_t firstMip,
                       uint32_t layer, bool wholeTexture, const void *data) {
    uint64_t length = 0;
    for (const auto &m : mips) length += m.bytes;
    if (length == 0) return false;

    DeviceData *d = handle->deviceData;
    d->transfers.collect();
    Transfers::Staging staging = d->transfers.reserve(length);
    if (!staging) return false;
    memcpy(staging.data, data, length);

    // gpu_mutex also covers handle->currentLayout, and the queue:
    // uploads run on any thread (image loaders) while others submit.
    std::lock_guard<std::mutex> lock(d->gpu_mutex);
    const uint64_t serial = d->transfers.record(length, [&](VkCommandBuffer cmd) {
        // Transition image → TRANSFER_DST_OPTIMAL. One subresource: from
        // UNDEFINED, as it's overwritten whole and currentLayout may not be
        // its own (see CommandEncoder::copyBufferToTexture()).
        VkImageMemoryBarrier barrier{};
        barrier.sType               = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
        barrier.oldLayout           = wholeTexture ? handle->currentLayout.load() : VK_IMAGE_LAYOUT_UNDEFINED;
        barrier.newLayout           = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
        barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        barrier.image               = handle->image;
        barrier.subresourceRange    = { VK_IMAGE_ASPECT_COLOR_BIT, firstMip, wholeTexture ? handle->mipLevels : 1, layer, 1 };
        barrier.srcAccessMask       = VK_ACCESS_MEMORY_WRITE_BIT;
        barrier.dstAccessMask       = VK_ACCESS_TRANSFER_WRITE_BIT;
        // All stages: earlier frames may still be reading the old pixels.
        vkCmdPipelineBarrier(cmd,
                             VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                             VK_PIPELINE_STAGE_TRANSFER_BIT,
                             0, 0, nullptr, 0, nullptr, 1, &barrier);

        std::vector<VkBufferImageCopy> regions;
        uint64_t done = 0;
        for (const auto &m : mips) {
            VkBufferImageCopy region{};  // row length and height 0: tightly packed
            region.bufferOffset     = staging.offset + done;
            region.imageSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, firstMip + (uint32_t)regions.size(), layer, 1 };
            region.imageExtent      = { m.width, m.height, m.depth };
            regions.push_back(region);
            done += m.bytes;
        }
        vkCmdCopyBufferToImage(cmd, staging.block->buffer, handle->image,
                               VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                               static_cast<uint32_t>(regions.size()), regions.data());

        // Transition → ready for sampling.
        const VkImageLayout after = wholeTexture ? VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL : layoutAfterCopy(handle);
        barrier.oldLayout     = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
        barrier.newLayout     = after;
        barrier.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        barrier.dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
        vkCmdPipelineBarrier(cmd,
                             VK_PIPELINE_STAGE_TRANSFER_BIT,
                             VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,  // nobody waits for the fence
                             0, 0, nullptr, 0, nullptr, 1, &barrier);
        handle->currentLayout = after;
    });
    if (serial) handle->lastUpload = serial;
    d->transfers.release(staging, serial);
    return serial != 0;
}

static uint32_t depthOf(const TextureHandle *h) { return h->textureType == TextureType::tt3d ? h->depth : 1; }

bool Texture::upload(uint64_t offset, uint64_t length, void *data) {
    auto handle = (TextureHandle *)native;

    // Imported textures (dma-buf, AHardwareBuffer) have no CPU path:
    // uploadSize is 0.
    if (length == 0 || !data || offset > handle->uploadSize || length > handle->uploadSize - offset) return false;
    return uploadMips(handle, detail::mipsIn(length, handle->pixelFormat, handle->width, handle->height,
                                             depthOf(handle), handle->mipLevels), 0, 0, true, data);
}

bool Texture::upload(uint32_t mipLevel, uint32_t arrayLayer, const void *data, uint64_t length) {
    auto handle = (TextureHandle *)native;
    if (!data || handle->uploadSize == 0 || mipLevel >= handle->mipLevels || arrayLayer >= handle->arrayLayers) return false;
    const auto mip = detail::mipLayout(handle->pixelFormat, handle->width, handle->height, depthOf(handle), mipLevel);
    return length >= mip.bytes && uploadMips(handle, {mip}, mipLevel, arrayLayer, false, data);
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

// Submits the copy into a buffer the CPU can read. Null on failure.
static std::shared_ptr<VulkanBufferHandle> startRead(TextureHandle *handle, uint32_t mipLevel, uint32_t arrayLayer,
                                               uint64_t length, uint64_t &serial) {
    DeviceData *d = handle->deviceData;
    std::shared_ptr<VulkanBufferHandle> readback = createReadback(d, length);
    if (!readback) return nullptr;
    std::lock_guard<std::mutex> lock(d->gpu_mutex);
    serial = d->transfers.run([&](VkCommandBuffer cmd) {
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
                               readback->buffer, 1, &region);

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

        VkMemoryBarrier toHost{};
        toHost.sType         = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
        toHost.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        toHost.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT,
                             0, 1, &toHost, 0, nullptr, 0, nullptr);
    });
    return serial ? readback : nullptr;
}

bool Texture::download(uint32_t mipLevel, uint32_t arrayLayer, void *data, uint64_t length) {
    auto handle = (TextureHandle *)native;
    if (!data || length == 0) return false;
    uint64_t serial = 0;
    auto readback = startRead(handle, mipLevel, arrayLayer, length, serial);
    if (!readback) return false;
    handle->deviceData->transfers.waitFor(serial, "Texture::download");
    return readHostVisible(readback.get(), 0, length, data);
}

void Texture::downloadAsync(uint32_t mipLevel, uint32_t arrayLayer, void* data, uint64_t length,
                            std::function<void(bool)> callback) {
    auto handle = (TextureHandle *)native;
    DeviceData *d = handle->deviceData;
    uint64_t serial = 0;
    std::shared_ptr<VulkanBufferHandle> readback;
    if (data && length > 0) readback = startRead(handle, mipLevel, arrayLayer, length, serial);
    d->events.add([d, serial] { return d->transfers.isDone(serial); },
                  [readback, length, data, callback = std::move(callback)](bool ok) {
                      ok = ok && readback && readHostVisible(readback.get(), 0, length, data);
                      if (callback) callback(ok);
                  });
}

void Texture::uploadAsync(uint32_t mipLevel, uint32_t arrayLayer, const void *data, uint64_t length,
                          std::function<void(bool)> callback) {
    auto handle = (TextureHandle *)native;
    DeviceData *d = handle->deviceData;
    const bool valid = data && handle->uploadSize != 0 && mipLevel < handle->mipLevels && arrayLayer < handle->arrayLayers;
    const auto mip = detail::mipLayout(handle->pixelFormat, handle->width, handle->height, depthOf(handle), mipLevel);
    // An earlier upload() still to run may move every mip to another layout.
    const bool copyQueue = valid && length >= mip.bytes && d->hasCopyQueue() && d->transfers.isDone(handle->lastUpload);
    if (!copyQueue) {
        const bool uploaded = valid && upload(mipLevel, arrayLayer, data, length);
        d->events.add([] { return true; }, [uploaded, callback = std::move(callback)](bool ok) {
            if (callback) callback(ok && uploaded);
        });
        return;
    }

    // Released by the copy queue's family, acquired by the graphics one: the
    // same barrier on both. In one family it's an ordinary one, only once.
    const bool families = d->copyQueueFamily != d->queueFamilyIndex;
    VkImageMemoryBarrier handOver{};
    handOver.sType               = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
    handOver.oldLayout           = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
    handOver.newLayout           = layoutAfterCopy(handle);
    handOver.srcQueueFamilyIndex = families ? d->copyQueueFamily : VK_QUEUE_FAMILY_IGNORED;
    handOver.dstQueueFamilyIndex = families ? d->queueFamilyIndex : VK_QUEUE_FAMILY_IGNORED;
    handOver.image               = handle->image;
    handOver.subresourceRange    = { VK_IMAGE_ASPECT_COLOR_BIT, mipLevel, 1, arrayLayer, 1 };

    uint64_t serial = 0;
    d->copyTransfers.collect();
    if (Transfers::Staging staging = d->copyTransfers.reserve(mip.bytes)) {
        memcpy(staging.data, data, mip.bytes);
        std::lock_guard<std::mutex> lock(d->copyMutex);
        serial = d->copyTransfers.record(mip.bytes, [&](VkCommandBuffer cmd) {
            VkImageMemoryBarrier begin = handOver;  // contents discarded, so no ownership to acquire
            begin.oldLayout           = VK_IMAGE_LAYOUT_UNDEFINED;
            begin.newLayout           = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
            begin.srcQueueFamilyIndex = begin.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            begin.dstAccessMask       = VK_ACCESS_TRANSFER_WRITE_BIT;
            vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                 0, 0, nullptr, 0, nullptr, 1, &begin);
            VkBufferImageCopy region{};  // row length and height 0: tightly packed
            region.bufferOffset     = staging.offset;
            region.imageSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, mipLevel, arrayLayer, 1 };
            region.imageExtent      = { mip.width, mip.height, mip.depth };
            vkCmdCopyBufferToImage(cmd, staging.block->buffer, handle->image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                                   1, &region);
            VkImageMemoryBarrier release = handOver;
            release.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
            vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,
                                 0, 0, nullptr, 0, nullptr, 1, &release);
        });
        d->copyTransfers.release(staging, serial);
    }
    d->whenCopied(serial, [self = shared_from_this(), handle, handOver, families](VkCommandBuffer cmd) {
        VkImageMemoryBarrier acquire = handOver;
        if (!families) acquire.oldLayout = acquire.newLayout;  // it has it already
        acquire.dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                             0, 0, nullptr, 0, nullptr, 1, &acquire);
        handle->currentLayout = acquire.newLayout;
    }, [callback = std::move(callback)](bool ok) { if (callback) callback(ok); });
}
