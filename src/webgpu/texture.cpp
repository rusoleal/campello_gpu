#include <campello_gpu/texture.hpp>
#include <campello_gpu/texture_view.hpp>
#include <campello_gpu/constants/pixel_format.hpp>
#include "texture_handle.hpp"
#include "texture_view_handle.hpp"
#include "common.hpp"
#include "../common/texture_layout.hpp"
#include <algorithm>
#include <cstring>

using namespace systems::leal::campello_gpu;

Texture::Texture(void* pd) {
    native = pd;
}

Texture::~Texture() {
    auto* handle = static_cast<TextureHandle*>(native);
    if (handle->deviceData) {
        handle->deviceData->textureCount--;
        handle->deviceData->textureBytes.fetch_sub(handle->allocatedSize);
    }
    if (handle->defaultView) {
        wgpuTextureViewRelease(handle->defaultView);
    }
    if (handle->texture) {
        wgpuTextureRelease(handle->texture);
    }
    delete handle;
}

std::shared_ptr<TextureView> Texture::createView(
    PixelFormat format,
    uint32_t arrayLayerCount,
    Aspect aspect,
    uint32_t baseArrayLayer,
    uint32_t baseMipLevel,
    TextureType dimension,
    uint32_t mipLevelCount) {

    auto* handle = static_cast<TextureHandle*>(native);

    WGPUTextureViewDescriptor desc{};
    desc.format = toWGPUTextureFormat(format);
    desc.baseMipLevel = baseMipLevel;
    desc.mipLevelCount = (mipLevelCount == static_cast<uint32_t>(-1))
                          ? (handle->mipLevels - baseMipLevel)
                          : mipLevelCount;
    desc.baseArrayLayer = baseArrayLayer;
    desc.arrayLayerCount = (arrayLayerCount == static_cast<uint32_t>(-1))
                           ? (handle->arrayLayers - baseArrayLayer)
                           : arrayLayerCount;
    if (handle->textureType == TextureType::tt3d) desc.arrayLayerCount = 1;
    desc.dimension = toWGPUTextureViewDimension(dimension, desc.arrayLayerCount);

    switch (aspect) {
        case Aspect::depthOnly: desc.aspect = WGPUTextureAspect_DepthOnly; break;
        case Aspect::stencilOnly: desc.aspect = WGPUTextureAspect_StencilOnly; break;
        case Aspect::all: default: desc.aspect = WGPUTextureAspect_All; break;
    }

    WGPUTextureView view = wgpuTextureCreateView(handle->texture, &desc);
    if (!view) return nullptr;

    auto* viewHandle = new TextureViewHandle();
    viewHandle->view = view;
    viewHandle->ownsView = true;
    viewHandle->format = (desc.format != WGPUTextureFormat_Undefined)
                         ? desc.format : toWGPUTextureFormat(handle->pixelFormat);
    auto result = std::shared_ptr<TextureView>(new TextureView(viewHandle));
    result->owner = weak_from_this().lock();
    return result;
}

static void writeMip(TextureHandle* handle, const detail::MipLayout& m, uint32_t mip, uint32_t layer, const void* data) {
    WGPUTexelCopyTextureInfo dst{};
    dst.texture = handle->texture;
    dst.mipLevel = mip;
    dst.origin = { 0, 0, layer };
    dst.aspect = WGPUTextureAspect_All;

    WGPUTexelCopyBufferLayout layout{};
    layout.offset = 0;
    layout.bytesPerRow = static_cast<uint32_t>(m.bytesPerRow);
    layout.rowsPerImage = m.blockRows;

    // Compressed: whole blocks (a 2x2 or 1x1 mip of a 4x4 format is one
    // block); WebGPU rejects a copy size that isn't a multiple of the block.
    WGPUExtent3D extent{};
    extent.width = (m.width + m.blockWidth - 1) / m.blockWidth * m.blockWidth;
    extent.height = m.blockRows * m.blockHeight;
    extent.depthOrArrayLayers = m.depth;
    wgpuQueueWriteTexture(handle->deviceData->queue, &dst, data, m.bytes, &layout, &extent);
}

static uint32_t depthOf(const TextureHandle* h) { return h->textureType == TextureType::tt3d ? h->depth : 1; }

bool Texture::upload(uint64_t offset, uint64_t length, void* data) {
    auto* handle = static_cast<TextureHandle*>(native);
    if (!data || !handle->deviceData || !handle->deviceData->queue) return false;
    const auto mips = detail::mipsIn(length, handle->pixelFormat, handle->width, handle->height, depthOf(handle),
                                     handle->mipLevels);
    auto* bytes = static_cast<const uint8_t*>(data) + offset;
    for (uint32_t mip = 0; mip < mips.size(); ++mip) {
        writeMip(handle, mips[mip], mip, 0, bytes);
        bytes += mips[mip].bytes;
    }
    return !mips.empty();
}

// As created (Device::createTexture()): cubes always have six.
static uint32_t layersOf(const TextureHandle* h) {
    if (h->textureType == TextureType::ttCube) return 6;
    return h->textureType == TextureType::tt3d ? 1 : std::max(1u, h->depth);
}

bool Texture::upload(uint32_t mipLevel, uint32_t arrayLayer, const void* data, uint64_t length) {
    auto* handle = static_cast<TextureHandle*>(native);
    if (!data || !handle->deviceData || !handle->deviceData->queue || mipLevel >= handle->mipLevels ||
        arrayLayer >= layersOf(handle)) return false;
    const auto mip = detail::mipLayout(handle->pixelFormat, handle->width, handle->height, depthOf(handle), mipLevel);
    if (mip.bytes == 0 || length < mip.bytes) return false;
    writeMip(handle, mip, mipLevel, arrayLayer, data);
    return true;
}

// One mip/layer readback: the texture is copied into a MapRead buffer whose
// rows are padded to WebGPU's 256-byte bytesPerRow alignment, then unpadded
// into the caller's tightly packed buffer.
struct TextureReadback {
    WGPUBuffer buffer = nullptr;
    uint32_t blockRows = 0;
    uint32_t unpaddedBytesPerRow = 0;
    uint32_t paddedBytesPerRow = 0;
    uint64_t bufferSize = 0;
};

static bool submitTextureReadback(TextureHandle* handle, uint32_t mipLevel, uint32_t arrayLayer,
                                  uint64_t length, TextureReadback& rb) {
    bool compressed = isCompressedFormat(handle->pixelFormat);
    auto blockDim = compressed ? getPixelFormatBlockDimensions(handle->pixelFormat)
                               : PixelFormatBlockDimensions{1, 1};
    uint32_t blockBytes = compressed ? getPixelFormatBlockBytes(handle->pixelFormat)
                                     : getPixelFormatSize(handle->pixelFormat) / 8;

    uint32_t mipW = std::max(1u, handle->width >> mipLevel);
    uint32_t mipH = std::max(1u, handle->height >> mipLevel);
    uint32_t blocksX = (mipW + blockDim.width - 1) / blockDim.width;
    uint32_t blocksY = (mipH + blockDim.height - 1) / blockDim.height;

    rb.blockRows = blocksY;
    rb.unpaddedBytesPerRow = blocksX * blockBytes;
    rb.paddedBytesPerRow = ((rb.unpaddedBytesPerRow + 255) / 256) * 256;
    rb.bufferSize = static_cast<uint64_t>(rb.paddedBytesPerRow) * blocksY;

    if (length < static_cast<uint64_t>(rb.unpaddedBytesPerRow) * blocksY) return false;

    WGPUBufferDescriptor bufDesc{};
    bufDesc.size = rb.bufferSize;
    bufDesc.usage = WGPUBufferUsage_CopyDst | WGPUBufferUsage_MapRead;
    rb.buffer = wgpuDeviceCreateBuffer(handle->deviceData->device, &bufDesc);
    if (!rb.buffer) return false;

    WGPUCommandEncoderDescriptor encDesc{};
    WGPUCommandEncoder encoder = wgpuDeviceCreateCommandEncoder(handle->deviceData->device, &encDesc);

    WGPUTexelCopyTextureInfo src{};
    src.texture = handle->texture;
    src.mipLevel = mipLevel;
    src.origin = { 0, 0, arrayLayer };
    src.aspect = WGPUTextureAspect_All;

    WGPUTexelCopyBufferInfo dst{};
    dst.buffer = rb.buffer;
    dst.layout.offset = 0;
    dst.layout.bytesPerRow = rb.paddedBytesPerRow;
    dst.layout.rowsPerImage = blocksY;

    // Whole blocks, as for uploads: WebGPU rejects a copy of a compressed mip
    // smaller than a block (2x2, 1x1) at its own size.
    WGPUExtent3D extent{};
    extent.width = blocksX * blockDim.width;
    extent.height = blocksY * blockDim.height;
    extent.depthOrArrayLayers = 1;

    wgpuCommandEncoderCopyTextureToBuffer(encoder, &src, &dst, &extent);

    WGPUCommandBufferDescriptor cmdDesc{};
    WGPUCommandBuffer cmdBuffer = wgpuCommandEncoderFinish(encoder, &cmdDesc);
    wgpuCommandEncoderRelease(encoder);

    wgpuQueueSubmit(handle->deviceData->queue, 1, &cmdBuffer);
    wgpuCommandBufferRelease(cmdBuffer);
    return true;
}

static bool copyOutReadback(const TextureReadback& rb, void* data) {
    const uint8_t* mapped = static_cast<const uint8_t*>(
        wgpuBufferGetConstMappedRange(rb.buffer, 0, static_cast<size_t>(rb.bufferSize)));
    if (mapped) {
        uint8_t* out = static_cast<uint8_t*>(data);
        for (uint32_t row = 0; row < rb.blockRows; ++row) {
            memcpy(out + static_cast<size_t>(row) * rb.unpaddedBytesPerRow,
                   mapped + static_cast<size_t>(row) * rb.paddedBytesPerRow,
                   rb.unpaddedBytesPerRow);
        }
    }
    wgpuBufferUnmap(rb.buffer);
    return mapped != nullptr;
}

bool Texture::download(uint32_t mipLevel, uint32_t arrayLayer, void* data, uint64_t length) {
    auto* handle = static_cast<TextureHandle*>(native);
    if (!handle->deviceData || !handle->deviceData->device || !handle->deviceData->queue) return false;

    TextureReadback rb;
    if (!submitTextureReadback(handle, mipLevel, arrayLayer, length, rb)) {
        if (rb.buffer) wgpuBufferRelease(rb.buffer);
        return false;
    }

    // The map resolves once the GPU has finished the submitted copy.
    auto map = startMapRead(rb.buffer, rb.bufferSize);
    waitForAsync(map->result, "Texture::download");
    const bool ok = map->ok() && copyOutReadback(rb, data);
    wgpuBufferRelease(rb.buffer);
    return ok;
}

void Texture::downloadAsync(uint32_t mipLevel, uint32_t arrayLayer, void* data, uint64_t length,
                            std::function<void(bool)> callback) {
    auto* handle = static_cast<TextureHandle*>(native);
    TextureReadback rb;
    std::shared_ptr<PendingMap> map;
    if (submitTextureReadback(handle, mipLevel, arrayLayer, length, rb)) map = startMapRead(rb.buffer, rb.bufferSize);
    handle->deviceData->events.add([map] { return !map || map->result.done; },
                                   [map, rb, data, callback = std::move(callback)](bool ok) {
                                       ok = ok && map && map->ok() && copyOutReadback(rb, data);
                                       if (rb.buffer) wgpuBufferRelease(rb.buffer);
                                       if (callback) callback(ok);
                                   });
}

uint32_t Texture::getDepthOrarrayLayers() {
    auto* handle = static_cast<TextureHandle*>(native);
    return handle->depth;
}

TextureType Texture::getDimension() {
    auto* handle = static_cast<TextureHandle*>(native);
    return handle->textureType;
}

uint64_t Texture::getNativeHandle() {
    return native ? static_cast<uint64_t>(reinterpret_cast<uintptr_t>(static_cast<TextureHandle*>(native)->texture)) : 0;
}

PixelFormat Texture::getFormat() {
    auto* handle = static_cast<TextureHandle*>(native);
    return handle->pixelFormat;
}

uint32_t Texture::getWidth() {
    auto* handle = static_cast<TextureHandle*>(native);
    return handle->width;
}

uint32_t Texture::getHeight() {
    auto* handle = static_cast<TextureHandle*>(native);
    return handle->height;
}

uint32_t Texture::getMipLevelCount() {
    auto* handle = static_cast<TextureHandle*>(native);
    return handle->mipLevels;
}

uint32_t Texture::getSampleCount() {
    auto* handle = static_cast<TextureHandle*>(native);
    return handle->samples;
}

TextureUsage Texture::getUsage() {
    auto* handle = static_cast<TextureHandle*>(native);
    return handle->usage;
}

// One queue: what is submitted from now on sees it.
void Texture::uploadAsync(uint32_t mipLevel, uint32_t arrayLayer, const void* data, uint64_t length,
                          std::function<void(bool)> callback) {
    const bool uploaded = upload(mipLevel, arrayLayer, data, length);
    if (auto* d = static_cast<TextureHandle*>(native)->deviceData)
        d->events.add([] { return true; }, [uploaded, callback = std::move(callback)](bool ok) { if (callback) callback(ok && uploaded); });
}
