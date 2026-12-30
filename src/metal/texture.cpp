#include "Metal.hpp"
#include "common.hpp"
#include <campello_gpu/texture.hpp>
#include <campello_gpu/texture_view.hpp>
#include "texture_handle.hpp"

using namespace systems::leal::campello_gpu;

Texture::Texture(void *pd) {
    native = pd;
}

Texture::~Texture() {
    if (native != nullptr) {
        auto handle = (MetalTextureHandle *)native;
        
        // Phase 2: Update memory tracking
        if (handle->deviceData) {
            handle->deviceData->textureCount--;
            handle->deviceData->textureBytes.fetch_sub(handle->allocatedSize);
        }
        
        handle->texture->release();
        delete handle;
    }
}

uint64_t Texture::getNativeHandle() {
    return native ? static_cast<uint64_t>(reinterpret_cast<uintptr_t>(((MetalTextureHandle *)native)->texture)) : 0;
}

PixelFormat Texture::getFormat() {
    return (PixelFormat)((MetalTextureHandle *)native)->texture->pixelFormat();
}

uint32_t Texture::getWidth() {
    return (uint32_t)((MetalTextureHandle *)native)->texture->width();
}

uint32_t Texture::getHeight() {
    return (uint32_t)((MetalTextureHandle *)native)->texture->height();
}

uint32_t Texture::getDepthOrarrayLayers() {
    return (uint32_t)((MetalTextureHandle *)native)->texture->depth();
}

TextureType Texture::getDimension() {
    switch (((MetalTextureHandle *)native)->texture->textureType()) {
        case MTL::TextureType1D:            return TextureType::tt1d;
        case MTL::TextureType3D:            return TextureType::tt3d;
        case MTL::TextureTypeCube:          return TextureType::ttCube;
        case MTL::TextureTypeCubeArray:     return TextureType::ttCubeArray;
        case MTL::TextureType2D:
        case MTL::TextureType2DMultisample:
        default:                            return TextureType::tt2d;
    }
}

uint32_t Texture::getMipLevelCount() {
    return (uint32_t)((MetalTextureHandle *)native)->texture->mipmapLevelCount();
}

uint32_t Texture::getSampleCount() {
    return (uint32_t)((MetalTextureHandle *)native)->texture->sampleCount();
}

TextureUsage Texture::getUsage() {
    MTL::TextureUsage mtlUsage = ((MetalTextureHandle *)native)->texture->usage();
    int result = 0;
    if (mtlUsage & MTL::TextureUsageShaderRead)   result |= static_cast<int>(TextureUsage::textureBinding);
    if (mtlUsage & MTL::TextureUsageShaderWrite)  result |= static_cast<int>(TextureUsage::storageBinding);
    if (mtlUsage & MTL::TextureUsageRenderTarget) result |= static_cast<int>(TextureUsage::renderTarget);
    return static_cast<TextureUsage>(result);
}

bool Texture::upload(uint64_t offset, uint64_t length, void *data) {
    MetalAutoreleasePool pool;
    auto handle = (MetalTextureHandle *)native;
    auto *tex    = handle->texture;
    uint32_t w   = (uint32_t)tex->width();
    uint32_t h   = (uint32_t)tex->height();
    uint32_t d   = (uint32_t)tex->depth();

    // Compute bytes-per-row from the pixel format size stored in the texture.
    // We use the raw length / height as the row stride since callers are expected
    // to pass tightly-packed data for mip level 0.
    NS::UInteger bytesPerRow   = (h > 0) ? (length / h) : length;
    NS::UInteger bytesPerImage = length;

    if (tex->storageMode() != MTL::StorageModePrivate) {
        MTL::Region region = MTL::Region::Make3D(0, 0, 0, w, h, d);
        tex->replaceRegion(region, 0, 0, data, bytesPerRow, bytesPerImage);
        return true;
    }
    // Private (GPU-written textures, see Device::createTexture()): the CPU
    // can't write it, so the data goes through a shared staging buffer and a
    // blit. The command buffer keeps the
    // staging buffer until it's done, and later work on the queue sees the result.
    if (!handle->deviceData || !handle->deviceData->commandQueue) return false;
    auto *staging = tex->device()->newBuffer(data, length, MTL::ResourceStorageModeShared);
    if (!staging) return false;
    auto *cmdBuffer = handle->deviceData->commandQueue->commandBuffer();
    auto *blit = cmdBuffer ? cmdBuffer->blitCommandEncoder() : nullptr;
    if (!blit) {
        staging->release();
        return false;
    }
    blit->copyFromBuffer(staging, 0, bytesPerRow, bytesPerImage, MTL::Size::Make(w, h, d), tex, 0, 0,
                         MTL::Origin::Make(0, 0, 0));
    blit->endEncoding();
    handle->deviceData->commit(cmdBuffer);
    staging->release();
    return true;
}

// Commits the copy into `readback`. Null on failure.
static MetalCommands startRead(MetalTextureHandle *handle, uint32_t mipLevel, uint32_t arrayLayer, uint64_t length,
                               NS::SharedPtr<MTL::Buffer> &readback) {
    auto *tex = handle->texture;
    auto *commandQueue = handle->deviceData ? handle->deviceData->commandQueue : nullptr;
    if (!commandQueue) return {};

    // Create a readback buffer
    auto *device = tex->device();
    if (!device) return {};
    auto *readbackBuf = device->newBuffer(length, MTL::ResourceStorageModeShared);
    if (!readbackBuf) return {};

    // Create a command buffer
    auto *cmdBuffer = commandQueue->commandBuffer();
    if (!cmdBuffer) {
        readbackBuf->release();
        return {};
    }

    // Create a blit encoder
    auto *blitEncoder = cmdBuffer->blitCommandEncoder();
    if (!blitEncoder) {
        readbackBuf->release();
        return {};
    }

    // Calculate region size for the mip level
    uint32_t width  = std::max(1u, (uint32_t)tex->width() >> mipLevel);
    uint32_t height = std::max(1u, (uint32_t)tex->height() >> mipLevel);
    uint32_t depth  = std::max(1u, (uint32_t)tex->depth() >> mipLevel);

    MTL::Origin origin = MTL::Origin::Make(0, 0, 0);
    MTL::Size   size   = MTL::Size::Make(width, height, depth);

    // Bytes per row calculation
    NS::UInteger bytesPerRow = length / (height > 0 ? height : 1);

    // Copy from texture to buffer
    blitEncoder->copyFromTexture(
        tex, arrayLayer, mipLevel, origin, size,
        readbackBuf, 0, bytesPerRow, bytesPerRow * height);

    // No synchronizeResource: here. readbackBuf is shared storage, which is
    // CPU-coherent once the command buffer completes, and Metal API validation
    // aborts on synchronizeResource: for non-managed resources.
    blitEncoder->endEncoding();

    handle->deviceData->commit(cmdBuffer);
    readback = NS::TransferPtr(readbackBuf);
    return NS::RetainPtr(cmdBuffer);
}

bool Texture::download(uint32_t mipLevel, uint32_t arrayLayer, void *data, uint64_t length) {
    if (!native || !data || length == 0) return false;
    MetalAutoreleasePool pool;
    NS::SharedPtr<MTL::Buffer> readback;
    MetalCommands commands = startRead((MetalTextureHandle *)native, mipLevel, arrayLayer, length, readback);
    if (!commands) return false;
    waitUntilFinished(commands.get(), "Texture::download");
    memcpy(data, readback->contents(), length);
    return true;
}

void Texture::downloadAsync(uint32_t mipLevel, uint32_t arrayLayer, void* data, uint64_t length,
                            std::function<void(bool)> callback) {
    MetalAutoreleasePool pool;
    auto handle = (MetalTextureHandle *)native;
    NS::SharedPtr<MTL::Buffer> readback;
    MetalCommands commands;
    if (data && length > 0) commands = startRead(handle, mipLevel, arrayLayer, length, readback);
    handle->deviceData->events.add(
        [commands] { return isFinished(commands.get()); },
        [readback, length, data, callback = std::move(callback)](bool ok) {
            ok = ok && readback;
            if (ok) memcpy(data, readback->contents(), length);
            if (callback) callback(ok);
        });
}

std::shared_ptr<TextureView> Texture::createView(
    PixelFormat format,
    uint32_t arrayLayerCount,
    Aspect aspect,
    uint32_t baseArrayLayer,
    uint32_t baseMipLevel,
    TextureType dimension,
    uint32_t mipLevelCount) {

    MetalAutoreleasePool pool;
    auto handle = (MetalTextureHandle *)native;
    auto *tex = handle->texture;

    // Metal does not support creating a texture view over a multisampled
    // texture at all (newTextureView: fails validation with
    // MTLTextureType2DMultisample sources) -- unlike single-sample textures,
    // there's no format/type reinterpretation to request here, so just hand
    // back the multisample texture itself as an identity "view".
    if (tex->sampleCount() > 1) {
        auto view = TextureView::fromNative(tex);
        if (view) view->owner = weak_from_this().lock();
        return view;
    }

    uint32_t resolvedMipCount = (mipLevelCount == static_cast<uint32_t>(-1))
                                  ? (tex->mipmapLevelCount() - baseMipLevel)
                                  : mipLevelCount;
    uint32_t resolvedArrayLayerCount = (arrayLayerCount == static_cast<uint32_t>(-1))
                                  ? (tex->arrayLength() - baseArrayLayer)
                                  : arrayLayerCount;

    // Metal aborts the process otherwise.
    if (dimension == TextureType::ttCubeArray && !supportsCubeArrays(tex->device())) return nullptr;

    MTL::TextureType mtlType;
    switch (dimension) {
        case TextureType::tt1d:       mtlType = MTL::TextureType1D;       break;
        case TextureType::tt3d:       mtlType = MTL::TextureType3D;       break;
        case TextureType::ttCube:     mtlType = MTL::TextureTypeCube;     break;
        case TextureType::ttCubeArray: mtlType = MTL::TextureTypeCubeArray; break;
        // TextureType has no "2D array" enumerator of its own -- tt2d covers
        // both, same as Device::createTexture()'s array-length-based switch.
        default:                      mtlType = resolvedArrayLayerCount > 1
                                                   ? MTL::TextureType2DArray
                                                   : MTL::TextureType2D;
                                       break;
    }

    NS::Range mipRange   = NS::Range::Make(baseMipLevel, resolvedMipCount);
    NS::Range sliceRange = NS::Range::Make(baseArrayLayer, resolvedArrayLayerCount);

    const MTL::PixelFormat mtlFormat = toMTLPixelFormat(tex->device(), format);

    // The whole texture as it is, which is what most views are (every render
    // target's): the texture itself does, without another object. It also
    // avoids a fault of the virtual GPU on hosted macOS runners ("Apple
    // Paravirtual device"), where Metal fails to make some textures after
    // views were made and dropped while the GPU was busy.
    if (mtlFormat == tex->pixelFormat() && mtlType == tex->textureType() &&
        baseMipLevel == 0 && resolvedMipCount == tex->mipmapLevelCount() &&
        baseArrayLayer == 0 && resolvedArrayLayerCount == tex->arrayLength()) {
        auto view = TextureView::fromNative(tex);
        if (view) view->owner = weak_from_this().lock();
        return view;
    }

    auto *view = tex->newTextureView(mtlFormat, mtlType, mipRange, sliceRange);
    if (!view) return nullptr;
    auto result = std::shared_ptr<TextureView>(new TextureView(view));
    result->owner = weak_from_this().lock();
    return result;
}
