#define NOMINMAX
#include "common.hpp"
#include "../common/texture_layout.hpp"
#include <campello_gpu/texture.hpp>
#include <campello_gpu/texture_view.hpp>
#include <campello_gpu/constants/pixel_format.hpp>
#include <campello_gpu/constants/texture_type.hpp>
#include <campello_gpu/constants/aspect.hpp>
#include <algorithm>

// Inline helper for calculating subresource index
inline UINT CalcSubresource(UINT mipSlice, UINT arraySlice, UINT planeSlice,
                            UINT mipLevels, UINT arraySize) {
    return mipSlice + arraySlice * mipLevels + planeSlice * mipLevels * arraySize;
}

using namespace systems::leal::campello_gpu;

Texture::Texture(void* pd) : native(pd) {}

Texture::~Texture() {
    if (!native) return;
    // The handle (descriptors, resource) goes when its last view does too.
    releaseTextureHandle(static_cast<TextureHandle*>(native));
}

std::shared_ptr<TextureView> Texture::createView(
    PixelFormat format,
    uint32_t    arrayLayerCount,
    Aspect      aspect,
    uint32_t    baseArrayLayer,
    uint32_t    baseMipLevel,
    TextureType dimension,
    uint32_t    mipLevelCount)
{
    if (!native) return nullptr;
    auto* h   = static_cast<TextureHandle*>(native);
    auto* dev = h->device;
    uint32_t resolvedMipCount = (mipLevelCount == static_cast<uint32_t>(-1))
                                  ? (h->mipLevels - baseMipLevel)
                                  : mipLevelCount;

    DXGI_FORMAT fmt = toDXGIFormat(format == PixelFormat::invalid ? h->format : format);
    if (fmt == DXGI_FORMAT_UNKNOWN) return nullptr;

    bool isDepth = isDepthFormat(h->format);

    auto* vh = new TextureViewHandle();
    vh->format = fmt;
    vh->sourceHandle = h;

    if (isDepth) {
        // DSV — returned as cpu-only handle in the view
        vh->viewType = ViewType::DSV;
        vh->cpuHandle = h->dsvHandle;
        // no GPU handle for DSV
    } else {
        // In practice callers use the TextureView for render pass attachments (RTV)
        // or as a shader resource. We store the RTV handle (already allocated on
        // createTexture) and mark the type accordingly.
        if (h->rtvHandle.ptr != 0) {
            vh->viewType = ViewType::RTV;
            if (baseMipLevel == 0 && baseArrayLayer == 0) {
                // Common case: the pre-created default RTV (Device::
                // createTexture() calls CreateRenderTargetView with a null
                // desc, which targets mip 0 / array slice 0) already covers
                // this subresource — reuse it instead of allocating a new
                // descriptor.
                vh->cpuHandle = h->rtvHandle;
            } else if (h->deviceData) {
                // A view onto a non-default mip/array subresource needs its
                // own RTV -- reusing h->rtvHandle here always rendered into
                // mip 0 / layer 0 instead of the requested subresource,
                // regardless of what the caller asked for. Caught by
                // RenderPassEncoder.ClearingNonZeroMipLevelProducesCorrectContent.
                UINT idx = h->deviceData->allocRtvExtraIndex();
                if (idx == static_cast<UINT>(-1)) { delete vh; return nullptr; }
                D3D12_CPU_DESCRIPTOR_HANDLE cpu = h->deviceData->rtvExtraCpuAt(idx);

                uint32_t layers = (arrayLayerCount == static_cast<uint32_t>(-1))
                    ? std::max(h->depthOrLayers - baseArrayLayer, 1u)
                    : arrayLayerCount;

                D3D12_RENDER_TARGET_VIEW_DESC rtvDesc = {};
                rtvDesc.Format = fmt;
                if (h->depthOrLayers > 1 || baseArrayLayer != 0) {
                    rtvDesc.ViewDimension = D3D12_RTV_DIMENSION_TEXTURE2DARRAY;
                    rtvDesc.Texture2DArray.MipSlice        = baseMipLevel;
                    rtvDesc.Texture2DArray.FirstArraySlice = baseArrayLayer;
                    rtvDesc.Texture2DArray.ArraySize       = layers;
                } else {
                    rtvDesc.ViewDimension      = D3D12_RTV_DIMENSION_TEXTURE2D;
                    rtvDesc.Texture2D.MipSlice = baseMipLevel;
                }
                dev->CreateRenderTargetView(h->resource, &rtvDesc, cpu);

                vh->cpuHandle     = cpu;
                vh->rtvExtraIndex = idx;
                vh->deviceData    = h->deviceData;
            }
        } else {
            // Regular texture — create an SRV directly on the device's SRV heap.
            // We need the DeviceData for this; since we don't store it in TextureHandle,
            // create a temporary non-shader-visible heap descriptor.
            D3D12_SHADER_RESOURCE_VIEW_DESC srvDesc = {};
            srvDesc.Format                  = fmt;
            srvDesc.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;

            uint32_t layers = (arrayLayerCount == static_cast<uint32_t>(-1))
                ? std::max(h->depthOrLayers - baseArrayLayer, 1u)
                : arrayLayerCount;

            switch (dimension) {
                case TextureType::tt1d:
                    srvDesc.ViewDimension              = D3D12_SRV_DIMENSION_TEXTURE1D;
                    srvDesc.Texture1D.MostDetailedMip  = baseMipLevel;
                    srvDesc.Texture1D.MipLevels        = resolvedMipCount;
                    break;
                case TextureType::tt3d:
                    srvDesc.ViewDimension              = D3D12_SRV_DIMENSION_TEXTURE3D;
                    srvDesc.Texture3D.MostDetailedMip  = baseMipLevel;
                    srvDesc.Texture3D.MipLevels        = resolvedMipCount;
                    break;
                case TextureType::ttCube:
                    srvDesc.ViewDimension                  = D3D12_SRV_DIMENSION_TEXTURECUBE;
                    srvDesc.TextureCube.MostDetailedMip    = baseMipLevel;
                    srvDesc.TextureCube.MipLevels          = resolvedMipCount;
                    srvDesc.TextureCube.ResourceMinLODClamp = 0.0f;
                    break;
                case TextureType::ttCubeArray:
                    srvDesc.ViewDimension                      = D3D12_SRV_DIMENSION_TEXTURECUBEARRAY;
                    srvDesc.TextureCubeArray.MostDetailedMip   = baseMipLevel;
                    srvDesc.TextureCubeArray.MipLevels         = resolvedMipCount;
                    srvDesc.TextureCubeArray.First2DArrayFace  = baseArrayLayer;
                    srvDesc.TextureCubeArray.NumCubes          = layers / 6;
                    srvDesc.TextureCubeArray.ResourceMinLODClamp = 0.0f;
                    break;
                default:
                    if (layers > 1) {
                        srvDesc.ViewDimension                  = D3D12_SRV_DIMENSION_TEXTURE2DARRAY;
                        srvDesc.Texture2DArray.MostDetailedMip = baseMipLevel;
                        srvDesc.Texture2DArray.MipLevels       = resolvedMipCount;
                        srvDesc.Texture2DArray.FirstArraySlice = baseArrayLayer;
                        srvDesc.Texture2DArray.ArraySize       = layers;
                    } else {
                        srvDesc.ViewDimension             = D3D12_SRV_DIMENSION_TEXTURE2D;
                        srvDesc.Texture2D.MostDetailedMip = baseMipLevel;
                        srvDesc.Texture2D.MipLevels       = resolvedMipCount;
                    }
                    break;
            }
            vh->viewType = ViewType::SRV;
            // Use the pre-baked SRV handle created in createTexture (via DeviceData).
            // If the texture was created without textureBinding usage the handle will be
            // zero, which callers must handle.
            if (h->srvCpuHandle.ptr != 0) {
                vh->cpuHandle = h->srvCpuHandle;
            } else if (h->deviceData) {
                // Fallback: allocate a new SRV slot now (e.g. for textures created
                // without textureBinding but used as shader resources anyway).
                // Staging heap, not srvHeap — see srvStagingHeap's doc comment
                // in common.hpp (a shader-visible heap's CPU handle can't be
                // used as a CopyDescriptorsSimple source later).
                auto* d = h->deviceData;
                vh->cpuHandle = d->allocSrvStagingCpu();
                h->device->CreateShaderResourceView(h->resource, &srvDesc, vh->cpuHandle);
            }
        }
    }

    // The view keeps its texture alive (TextureHandle::refs).
    if (!h->isSurfaceImage) {
        retainTextureHandle(h);
        vh->holdsSourceRef = true;
    }
    auto result = std::shared_ptr<TextureView>(new TextureView(vh));
    result->owner = weak_from_this().lock();
    return result;
}

// Copies `mips`, one after the other in `data`, into `layer` from `firstMip`.
// `to`: the device's transfers or its copies. The copy's serial there, 0 on failure.
static UINT64 uploadMips(TextureHandle* h, const std::vector<detail::MipLayout>& mips, uint32_t firstMip,
                         uint32_t layer, const void* data, TransferQueue& to) {
    if (!h->device || !h->deviceData || !h->resource || mips.empty()) return 0;
    const D3D12_RESOURCE_DESC texDesc = h->resource->GetDesc();
    const UINT first = CalcSubresource(firstMip, layer, 0, texDesc.MipLevels,
                                       texDesc.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D ? 1 : texDesc.DepthOrArraySize);
    const UINT count = static_cast<UINT>(mips.size());
    std::vector<D3D12_PLACED_SUBRESOURCE_FOOTPRINT> footprints(count);
    UINT64 totalBytes = 0;
    h->device->GetCopyableFootprints(&texDesc, first, count, 0, footprints.data(), nullptr, nullptr, &totalBytes);
    if (totalBytes == 0 || totalBytes == UINT64_MAX) return 0;

    const bool copyQueue = to.type == D3D12_COMMAND_LIST_TYPE_COPY;
    const UINT64 serial = to.upload(totalBytes, [&](uint8_t* mapped) {
        // Row by row: D3D12's rows are 256 bytes aligned.
        auto* src = static_cast<const uint8_t*>(data);
        for (UINT i = 0; i < count; ++i) {
            const auto& m = mips[i];
            uint8_t* dst = mapped + footprints[i].Offset;
            for (uint64_t row = 0; row < uint64_t(m.blockRows) * m.depth; ++row) {
                std::memcpy(dst, src, static_cast<size_t>(m.bytesPerRow));
                dst += footprints[i].Footprint.RowPitch;
                src += m.bytesPerRow;
            }
        }
    }, [&](ID3D12GraphicsCommandList* list, ID3D12Resource* staging, UINT64 stagingOffset) {
        // Transition texture to COPY_DEST from its actual current state — NOT a
        // hardcoded COMMON. createTexture() creates any renderTarget-usage
        // texture already in RENDER_TARGET (not COMMON) for all subresources at
        // once (see Device::createTexture()); declaring "before=COMMON" for such
        // a texture's first use is a real before-state mismatch the debug layer
        // flags (same class of bug found and fixed in
        // CommandEncoder::generateMipmaps() — see its doc comment).
        D3D12_RESOURCE_BARRIER barrier = {};
        barrier.Type                   = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
        barrier.Transition.pResource   = h->resource;
        barrier.Transition.StateBefore = h->currentState;
        barrier.Transition.StateAfter  = D3D12_RESOURCE_STATE_COPY_DEST;
        // From COMMON only what is written: uploadAsync() may be writing
        // others. On a copy queue COMMON is promoted, and comes back by itself.
        const bool all = barrier.Transition.StateBefore != D3D12_RESOURCE_STATE_COMMON;
        std::vector<D3D12_RESOURCE_BARRIER> barriers(all ? 1 : count, barrier);
        for (UINT i = 0; i < barriers.size(); ++i)
            barriers[i].Transition.Subresource = all ? D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES : first + i;
        if (!copyQueue) list->ResourceBarrier(static_cast<UINT>(barriers.size()), barriers.data());

        for (UINT i = 0; i < count; ++i) {
            D3D12_TEXTURE_COPY_LOCATION dst = {};
            dst.pResource        = h->resource;
            dst.Type             = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
            dst.SubresourceIndex = first + i;

            D3D12_TEXTURE_COPY_LOCATION src = {};
            src.pResource              = staging;
            src.Type                   = D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT;
            src.PlacedFootprint        = footprints[i];
            src.PlacedFootprint.Offset += stagingOffset;
            list->CopyTextureRegion(&dst, 0, 0, 0, &src, nullptr);
        }

        // Transition COPY_DEST → COMMON, and keep the tracked state in sync —
        // otherwise a later use of this texture (e.g. generateMipmaps(),
        // beginRenderPass()) would transition it starting from the stale
        // pre-upload() state, hitting the same before-state mismatch this
        // function just avoided.
        if (copyQueue) return;
        for (auto& b : barriers) {
            b.Transition.StateBefore = D3D12_RESOURCE_STATE_COPY_DEST;
            b.Transition.StateAfter  = D3D12_RESOURCE_STATE_COMMON;
        }
        list->ResourceBarrier(static_cast<UINT>(barriers.size()), barriers.data());
        h->currentState = D3D12_RESOURCE_STATE_COMMON;
    });
    if (serial && !copyQueue) h->lastUpload = serial;
    return serial;
}

static uint32_t depthOf(const TextureHandle* h) { return h->dimension == TextureType::tt3d ? h->depthOrLayers : 1; }

bool Texture::upload(uint64_t /*offset*/, uint64_t length, void* data) {
    if (!native || !data) return false;
    auto* h = static_cast<TextureHandle*>(native);
    return uploadMips(h, detail::mipsIn(length, h->format, h->width, h->height, depthOf(h), h->mipLevels), 0, 0, data,
                      h->deviceData->transfers) != 0;
}

bool Texture::upload(uint32_t mipLevel, uint32_t arrayLayer, const void* data, uint64_t length) {
    if (!native || !data) return false;
    auto* h = static_cast<TextureHandle*>(native);
    const uint32_t layers = h->dimension == TextureType::tt3d ? 1 : h->depthOrLayers;
    if (mipLevel >= h->mipLevels || arrayLayer >= layers) return false;
    const auto mip = detail::mipLayout(h->format, h->width, h->height, depthOf(h), mipLevel);
    return mip.bytes != 0 && length >= mip.bytes && uploadMips(h, {mip}, mipLevel, arrayLayer, data, h->deviceData->transfers) != 0;
}

uint32_t    Texture::getDepthOrarrayLayers() {
    if (!native) return 1;
    return static_cast<TextureHandle*>(native)->depthOrLayers;
}
TextureType Texture::getDimension() {
    if (!native) return TextureType::tt2d;
    return static_cast<TextureHandle*>(native)->dimension;
}
uint64_t Texture::getNativeHandle() {
    return native ? static_cast<uint64_t>(reinterpret_cast<uintptr_t>(static_cast<TextureHandle*>(native)->resource)) : 0;
}

PixelFormat Texture::getFormat() {
    if (!native) return PixelFormat::invalid;
    return static_cast<TextureHandle*>(native)->format;
}
uint32_t Texture::getWidth() {
    if (!native) return 0;
    return static_cast<TextureHandle*>(native)->width;
}
uint32_t Texture::getHeight() {
    if (!native) return 0;
    return static_cast<TextureHandle*>(native)->height;
}
uint32_t Texture::getMipLevelCount() {
    if (!native) return 0;
    return static_cast<TextureHandle*>(native)->mipLevels;
}
uint32_t Texture::getSampleCount() {
    if (!native) return 1;
    return static_cast<TextureHandle*>(native)->sampleCount;
}
TextureUsage Texture::getUsage() {
    if (!native) return static_cast<TextureUsage>(0);
    return static_cast<TextureHandle*>(native)->usage;
}

namespace {
struct TextureRead {
    std::shared_ptr<DeviceData::Readback> readback;  // null on failure
    D3D12_PLACED_SUBRESOURCE_FOOTPRINT    footprint = {};
    UINT                                  numRows = 0;
    UINT64                                rowSizeInBytes = 0, totalBytes = 0;

    // Rows tightly packed, no more than `length` bytes.
    bool copyTo(void* data, uint64_t length) const {
        return readback->read(totalBytes, [&](const uint8_t* src) {
            const UINT64 pitch = footprint.Footprint.RowPitch;
            uint64_t at = 0;
            for (UINT slice = 0; slice < footprint.Footprint.Depth; ++slice) {
                for (UINT row = 0; row < numRows && at < length; ++row, at += rowSizeInBytes) {
                    memcpy(static_cast<uint8_t*>(data) + at, src + (UINT64(slice) * numRows + row) * pitch,
                           static_cast<size_t>((std::min)(rowSizeInBytes, length - at)));
                }
            }
        });
    }
};

TextureRead startRead(TextureHandle* h, uint32_t mipLevel, uint32_t arrayLayer) {
    TextureRead r;
    D3D12_RESOURCE_DESC texDesc = h->resource->GetDesc();
    UINT subresource = CalcSubresource(mipLevel, arrayLayer, 0,
        texDesc.MipLevels, texDesc.DepthOrArraySize);
    h->device->GetCopyableFootprints(&texDesc, subresource, 1, 0,
        &r.footprint, &r.numRows, &r.rowSizeInBytes, &r.totalBytes);
    const auto& footprint = r.footprint;
    r.readback = h->deviceData->transfers.readBack(r.totalBytes, [&](ID3D12GraphicsCommandList* list, ID3D12Resource* readbackBuf) {
        // Transition texture to COPY_SOURCE from whatever it's actually in right
        // now -- hardcoding COMMON here was wrong for any texture that had just
        // been rendered into (RenderPassEncoder::end() leaves those in
        // PIXEL_SHADER_RESOURCE|NON_PIXEL_SHADER_RESOURCE, not COMMON): the
        // false StateBefore claim gets queued as a D3D12 debug-layer error
        // (this backend only drains debug messages once per Device::submit(),
        // so it surfaces later than it actually fires), and unconditionally
        // restoring to COMMON below left TextureHandle::currentState stale
        // regardless of where the texture actually started -- a later pass
        // reusing this texture would then barrier from the stale tracked state
        // instead of the real one. Reproduced on real hardware (Intel Iris
        // Graphics 550) via a texture rendered into, downloaded, then reused as
        // a render target in a second pass.
        D3D12_RESOURCE_STATES originalState = h->currentState;
        D3D12_RESOURCE_BARRIER barrier = {};
        barrier.Type                   = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
        barrier.Transition.pResource   = h->resource;
        barrier.Transition.StateBefore = originalState;
        barrier.Transition.StateAfter  = D3D12_RESOURCE_STATE_COPY_SOURCE;
        barrier.Transition.Subresource = subresource;
        list->ResourceBarrier(1, &barrier);

        // Copy texture to buffer
        D3D12_TEXTURE_COPY_LOCATION srcLoc = {};
        srcLoc.pResource        = h->resource;
        srcLoc.Type             = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
        srcLoc.SubresourceIndex = subresource;

        D3D12_TEXTURE_COPY_LOCATION dstLoc = {};
        dstLoc.pResource       = readbackBuf;
        dstLoc.Type            = D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT;
        dstLoc.PlacedFootprint = footprint;

        list->CopyTextureRegion(&dstLoc, 0, 0, 0, &srcLoc, nullptr);

        // Transition texture back to its original state (not hardcoded COMMON)
        // -- keeps TextureHandle::currentState accurate for whatever the next
        // caller does with this texture; no update to h->currentState needed
        // since it's restored to exactly the value it already held.
        barrier.Transition.StateBefore = D3D12_RESOURCE_STATE_COPY_SOURCE;
        barrier.Transition.StateAfter  = originalState;
        list->ResourceBarrier(1, &barrier);
    });
    return r;
}
}  // namespace

bool Texture::download(uint32_t mipLevel, uint32_t arrayLayer, void *data, uint64_t length) {
    if (!native || !data || length == 0) return false;
    auto* h = static_cast<TextureHandle*>(native);
    if (!h->device || !h->deviceData) return false;
    TextureRead r = startRead(h, mipLevel, arrayLayer);
    if (!r.readback) return false;
    h->deviceData->transfers.waitFor(r.readback->serial, "Texture::download");
    return r.copyTo(data, length);
}

void Texture::downloadAsync(uint32_t mipLevel, uint32_t arrayLayer, void* data, uint64_t length,
                            std::function<void(bool)> callback) {
    auto* h = static_cast<TextureHandle*>(native);
    DeviceData* d = h->deviceData;
    TextureRead r;
    if (data && length > 0) r = startRead(h, mipLevel, arrayLayer);
    d->events.add([d, r] { return !r.readback || d->transfers.isDone(r.readback->serial); },
                  [r, data, length, callback = std::move(callback)](bool ok) {
                      ok = ok && r.readback && r.copyTo(data, length);
                      if (callback) callback(ok);
                  });
}

void Texture::uploadAsync(uint32_t mipLevel, uint32_t arrayLayer, const void* data, uint64_t length,
                          std::function<void(bool)> callback) {
    auto* h = static_cast<TextureHandle*>(native);
    DeviceData* d = h->deviceData;
    const uint32_t layers = h->dimension == TextureType::tt3d ? 1 : h->depthOrLayers;
    const auto mip = detail::mipLayout(h->format, h->width, h->height, depthOf(h), mipLevel);
    const bool valid = data && mipLevel < h->mipLevels && arrayLayer < layers && mip.bytes != 0 && length >= mip.bytes;
    // A copy queue takes textures in COMMON only, and an earlier upload()
    // still to run may be about to move it there.
    if (!valid || !d->copyTransfers.fence || h->currentState != D3D12_RESOURCE_STATE_COMMON ||
        !d->transfers.isDone(h->lastUpload)) {
        const bool uploaded = valid && upload(mipLevel, arrayLayer, data, length);
        d->events.add([] { return true; }, [uploaded, callback = std::move(callback)](bool ok) {
            if (callback) callback(ok && uploaded);
        });
        return;
    }
    const UINT64 serial = uploadMips(h, {mip}, mipLevel, arrayLayer, data, d->copyTransfers);
    d->events.add([d, serial] { return d->copyTransfers.isDone(serial); },
                  [self = shared_from_this(), serial, callback = std::move(callback)](bool ok) {
                      if (callback) callback(ok && serial != 0);
                  });
}
