#define NOMINMAX
#include <functional>
#include "common.hpp"
#include <campello_gpu/command_encoder.hpp>
#include <campello_gpu/command_buffer.hpp>
#include <campello_gpu/render_pass_encoder.hpp>
#include <campello_gpu/compute_pass_encoder.hpp>
#include <campello_gpu/ray_tracing_pass_encoder.hpp>
#include <campello_gpu/acceleration_structure.hpp>
#include <campello_gpu/buffer.hpp>
#include <campello_gpu/texture.hpp>
#include <campello_gpu/query_set.hpp>
#include <campello_gpu/descriptors/begin_render_pass_descriptor.hpp>
#include <campello_gpu/descriptors/bottom_level_acceleration_structure_descriptor.hpp>
#include <campello_gpu/descriptors/top_level_acceleration_structure_descriptor.hpp>
#include <campello_gpu/constants/index_format.hpp>
#include <campello_gpu/constants/acceleration_structure_build_flag.hpp>
#include <campello_gpu/constants/acceleration_structure_geometry_type.hpp>
#include <cstring>

// Inline helper for calculating subresource index (equivalent to D3D12CalcSubresource)
inline UINT CalcSubresource(UINT mipSlice, UINT arraySlice, UINT planeSlice,
                            UINT mipLevels, UINT arraySize) {
    return mipSlice + arraySlice * mipLevels + planeSlice * mipLevels * arraySize;
}

using namespace systems::leal::campello_gpu;

CommandEncoder::CommandEncoder(void* pd) : native(pd) {}

CommandEncoder::~CommandEncoder() {
    if (!native) return;
    auto* h = static_cast<CommandEncoderHandle*>(native);
    // Never finished: none of its barriers will execute, so the Surface back
    // buffers it began rendering into are still in PRESENT on the GPU.
    for (TextureHandle* th : h->surfaceImages) th->currentState = D3D12_RESOURCE_STATE_PRESENT;
    h->deviceData->giveUpRecording(h->recording);
    // If finish() was not called the list is still open — close it.
    if (h->cmdList)   { h->cmdList->Close(); h->cmdList->Release(); }
    if (h->allocator) h->allocator->Release();
    delete h;
}

std::shared_ptr<ComputePassEncoder> CommandEncoder::beginComputePass() {
    if (!native) return nullptr;
    auto* h  = static_cast<CommandEncoderHandle*>(native);

    auto* ph          = new ComputePassEncoderHandle();
    ph->cmdList       = h->cmdList;
    ph->deviceData    = h->deviceData;
    ph->bufferStates  = h->bufferStates;
    return std::shared_ptr<ComputePassEncoder>(new ComputePassEncoder(ph));
}

std::shared_ptr<RenderPassEncoder> CommandEncoder::beginRenderPass(
    const BeginRenderPassDescriptor& descriptor)
{
    if (!native) return nullptr;
    auto* h    = static_cast<CommandEncoderHandle*>(native);
    auto* list = h->cmdList;

    // Set up render target transition + OMSetRenderTargets
    std::vector<D3D12_CPU_DESCRIPTOR_HANDLE> rtvHandles;
    D3D12_CPU_DESCRIPTOR_HANDLE dsvHandle = {};
    bool hasDSV = false;
    std::vector<TextureHandle*> colorAttachmentTextures;
    std::vector<RenderPassEncoderHandle::ResolveTarget> resolveTargets;
    TextureHandle* sampledDepthTexture = nullptr;

    for (const auto& ca : descriptor.colorAttachments) {
        if (!ca.view || !ca.view->native) {
            // No explicit view means "render to the device's own swapchain"
            // — campello_renderer's Renderer::render() (the no-arg overload)
            // relies on this convention, matching Vulkan's beginRenderPass()
            // (see its isSwapchain/hasExplicitView handling), which acquires
            // and binds the swapchain image itself when colorAttachments[0]
            // has no view. This backend previously just skipped the
            // attachment entirely here — OMSetRenderTargets never included
            // it and ClearRenderTargetView was never called on it — so nothing
            // was ever drawn into the presented backbuffer even though
            // createCommandEncoder() (see its own comment) already
            // unconditionally transitions it PRESENT->RENDER_TARGET up front
            // and submit()/finish() unconditionally transition it back and
            // Present() it: a self-consistent but semantically empty cycle
            // that produced a permanently black window with no D3D12
            // validation complaints (the barriers were internally
            // consistent, just bracketing zero actual rendering).
            if (h->deviceData->swapChain && h->deviceData->rtvHeap) {
                auto* dd = h->deviceData;
                D3D12_CPU_DESCRIPTOR_HANDLE bbRtv = dd->rtvHeap->GetCPUDescriptorHandleForHeapStart();
                bbRtv.ptr += dd->frameIndex * dd->rtvDescSize;
                rtvHandles.push_back(bbRtv);
                if (ca.loadOp == LoadOp::clear) {
                    list->ClearRenderTargetView(bbRtv, ca.clearValue, 0, nullptr);
                }
            }
            continue;
        }
        auto* tvh = static_cast<TextureViewHandle*>(ca.view->native);
        rtvHandles.push_back(tvh->cpuHandle);

        // Transition into RENDER_TARGET if this texture was last left in a
        // shader-readable state by a previous RenderPassEncoder::end() (or
        // it's a brand new texture already created in RENDER_TARGET state,
        // in which case this is a no-op). Skipped for views with no
        // sourceHandle (the swapchain backbuffer — see its doc comment).
        if (tvh->sourceHandle) {
            TextureHandle* th = tvh->sourceHandle;
            if (th->currentState != D3D12_RESOURCE_STATE_RENDER_TARGET) {
                D3D12_RESOURCE_BARRIER barrier = {};
                barrier.Type                   = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
                barrier.Transition.pResource   = th->resource;
                barrier.Transition.StateBefore = th->currentState;
                barrier.Transition.StateAfter  = D3D12_RESOURCE_STATE_RENDER_TARGET;
                barrier.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
                list->ResourceBarrier(1, &barrier);
                th->currentState = D3D12_RESOURCE_STATE_RENDER_TARGET;
            }
            colorAttachmentTextures.push_back(th);
            if (th->isSurfaceImage &&
                std::find(h->surfaceImages.begin(), h->surfaceImages.end(), th) == h->surfaceImages.end()) {
                h->surfaceImages.push_back(th);
            }

            // MSAA resolve target -- the actual end-of-pass ResolveSubresource
            // call happens in RenderPassEncoder::end(), once the pass's draws
            // have actually written into `th`.
            if (ca.resolveTarget && ca.resolveTarget->native) {
                auto* rtvh = static_cast<TextureViewHandle*>(ca.resolveTarget->native);
                if (rtvh->sourceHandle) {
                    resolveTargets.push_back({ th, rtvh->sourceHandle, tvh->format });
                }
            }
        }

        if (ca.loadOp == LoadOp::clear) {
            list->ClearRenderTargetView(tvh->cpuHandle, ca.clearValue, 0, nullptr);
        }
    }

    if (descriptor.depthStencilAttachment) {
        const auto& dsa = *descriptor.depthStencilAttachment;
        if (dsa.view && dsa.view->native) {
            auto* tvh = static_cast<TextureViewHandle*>(dsa.view->native);
            dsvHandle = tvh->cpuHandle;
            hasDSV    = true;

            // A sampled depth texture (it has an SRV) may have been left
            // shader-readable by an earlier pass's end(): back to DEPTH_WRITE.
            if (TextureHandle* th = tvh->sourceHandle) {
                if (th->currentState != D3D12_RESOURCE_STATE_DEPTH_WRITE) {
                    D3D12_RESOURCE_BARRIER barrier = {};
                    barrier.Type                   = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
                    barrier.Transition.pResource   = th->resource;
                    barrier.Transition.StateBefore = th->currentState;
                    barrier.Transition.StateAfter  = D3D12_RESOURCE_STATE_DEPTH_WRITE;
                    barrier.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
                    list->ResourceBarrier(1, &barrier);
                    th->currentState = D3D12_RESOURCE_STATE_DEPTH_WRITE;
                }
                if (th->srvCpuHandle.ptr != 0) sampledDepthTexture = th;
            }

            D3D12_CLEAR_FLAGS flags = {};
            if (dsa.depthLoadOp == LoadOp::clear)   flags |= D3D12_CLEAR_FLAG_DEPTH;
            if (dsa.stencilLoadOp == LoadOp::clear) flags |= D3D12_CLEAR_FLAG_STENCIL;
            if (flags)
                list->ClearDepthStencilView(dsvHandle, flags,
                    dsa.depthClearValue,
                    static_cast<UINT8>(dsa.stencilClearValue), 0, nullptr);
        }
    }

    list->OMSetRenderTargets(
        static_cast<UINT>(rtvHandles.size()),
        rtvHandles.empty() ? nullptr : rtvHandles.data(),
        FALSE,
        hasDSV ? &dsvHandle : nullptr);

    auto* ph        = new RenderPassEncoderHandle();
    ph->cmdList     = list;
    ph->deviceData  = h->deviceData;
    ph->bufferStates = h->bufferStates;
    ph->colorAttachmentTextures = std::move(colorAttachmentTextures);
    ph->resolveTargets          = std::move(resolveTargets);
    ph->sampledDepthTexture     = sampledDepthTexture;
    if (descriptor.occlusionQuerySet && descriptor.occlusionQuerySet->native) {
        auto* qsh      = static_cast<QuerySetHandle*>(descriptor.occlusionQuerySet->native);
        ph->queryHeap  = qsh->queryHeap;
        ph->queryType  = qsh->queryType;
    }
    return std::shared_ptr<RenderPassEncoder>(new RenderPassEncoder(ph));
}

void CommandEncoder::clearBuffer(std::shared_ptr<Buffer> buffer,
                                 uint64_t offset, uint64_t size) {
    if (!native || !buffer || !buffer->native) return;
    auto* h   = static_cast<CommandEncoderHandle*>(native);
    auto* bh  = static_cast<BufferHandle*>(buffer->native);
    if (offset >= bh->size) return;
    size = (std::min)(size, bh->size - offset);
    using Memory = DeviceData::BufferMemory;
    if (bh->memory == Memory::upload || bh->memory == Memory::readback) {
        // The GPU can't write it out of order with the CPU's own writes.
        if (bh->mapped) std::memset(static_cast<uint8_t*>(bh->mapped) + offset, 0, size);
        return;
    }
    ID3D12Resource* zeros = h->deviceData->zeroBuffer();
    if (!zeros) return;
    h->bufferStates->beforeCopy(h->cmdList, bh);
    for (uint64_t done = 0; done < size; done += DeviceData::kZeroBytes)
        h->cmdList->CopyBufferRegion(bh->resource, offset + done, zeros, 0, (std::min)(size - done, DeviceData::kZeroBytes));
    h->bufferStates->afterCopy(h->cmdList, bh, D3D12_RESOURCE_STATE_COPY_DEST);
}

void CommandEncoder::copyBufferToBuffer(
    std::shared_ptr<Buffer> source,    uint64_t sourceOffset,
    std::shared_ptr<Buffer> destination, uint64_t destinationOffset,
    uint64_t size)
{
    if (!native || !source || !destination) return;
    auto* h    = static_cast<CommandEncoderHandle*>(native);
    auto* src  = static_cast<BufferHandle*>(source->native);
    auto* dst  = static_cast<BufferHandle*>(destination->native);
    h->bufferStates->beforeCopy(h->cmdList, src);
    h->bufferStates->beforeCopy(h->cmdList, dst);
    h->cmdList->CopyBufferRegion(dst->resource, destinationOffset,
                                  src->resource, sourceOffset, size);
    if (src != dst) h->bufferStates->afterCopy(h->cmdList, src, D3D12_RESOURCE_STATE_COPY_SOURCE);
    h->bufferStates->afterCopy(h->cmdList, dst, D3D12_RESOURCE_STATE_COPY_DEST);
    if (dst->lastCopy) h->copiedInto.push_back(dst->lastCopy);
}

// The copies below transition one subresource COMMON -> COPY_* -> COMMON,
// while TextureHandle::currentState is one state for every subresource
// (render passes and bind groups transition ALL_SUBRESOURCES). Bring the
// whole texture to COMMON first, so the copy's barriers start from its real
// state and currentState stays true. A renderTarget-usage texture is
// created in RENDER_TARGET, and a rendered one is left shader-readable:
// declaring COMMON for either was a before-state mismatch, and the
// environment cube (each face copied into mip 0, then generateMipmaps(),
// which trusted currentState) baked black lighting on an Intel GPU.
static void transitionToCommon(ID3D12GraphicsCommandList* list, TextureHandle* th) {
    if (!th || !th->resource || th->currentState == D3D12_RESOURCE_STATE_COMMON) return;
    D3D12_RESOURCE_BARRIER barrier = {};
    barrier.Type                   = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
    barrier.Transition.pResource   = th->resource;
    barrier.Transition.StateBefore = th->currentState;
    barrier.Transition.StateAfter  = D3D12_RESOURCE_STATE_COMMON;
    barrier.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
    list->ResourceBarrier(1, &barrier);
    th->currentState = D3D12_RESOURCE_STATE_COMMON;
}

// A copy between a buffer and a texture subresource, in the buffer layout the
// API promises: rows `pitch` bytes apart from `offset`, any texel-aligned
// values. D3D12's footprints need the rows 256 bytes apart
// (D3D12_TEXTURE_DATA_PITCH_ALIGNMENT) and the first one at a multiple of 512
// (D3D12_TEXTURE_DATA_PLACEMENT_ALIGNMENT); a layout that doesn't fit goes
// through a staging buffer laid out as D3D12 wants, moved to or from the
// caller's buffer by CopyBufferRegion, a row at a time when the pitches
// differ. `fp` is the copy's footprint (its RowPitch is replaced), `numRows`
// and `rowBytes` as GetCopyableFootprints gives them (block rows for
// compressed formats). The texture is in COPY_DEST (toTexture) or
// COPY_SOURCE.
static void copyBufferTexture(CommandEncoderHandle* h, bool toTexture,
                              ID3D12Resource* buffer, UINT64 offset, UINT64 pitch,
                              D3D12_SUBRESOURCE_FOOTPRINT fp, UINT numRows, UINT64 rowBytes,
                              const D3D12_TEXTURE_COPY_LOCATION& texLoc, UINT x, UINT y)
{
    auto* list = h->cmdList;
    const UINT64 rows = UINT64(numRows) * fp.Depth;
    if (rows == 0 || rowBytes == 0) return;

    D3D12_TEXTURE_COPY_LOCATION bufLoc = {};
    bufLoc.Type = D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT;

    if (offset % D3D12_TEXTURE_DATA_PLACEMENT_ALIGNMENT == 0 &&
        pitch % D3D12_TEXTURE_DATA_PITCH_ALIGNMENT == 0) {
        bufLoc.pResource                         = buffer;
        bufLoc.PlacedFootprint.Offset            = offset;
        bufLoc.PlacedFootprint.Footprint         = fp;
        bufLoc.PlacedFootprint.Footprint.RowPitch = static_cast<UINT>(pitch);
        if (toTexture) list->CopyTextureRegion(&texLoc, x, y, 0, &bufLoc, nullptr);
        else           list->CopyTextureRegion(&bufLoc, 0, 0, 0, &texLoc, nullptr);
        return;
    }

    const UINT64 aligned = (rowBytes + D3D12_TEXTURE_DATA_PITCH_ALIGNMENT - 1) &
                           ~UINT64(D3D12_TEXTURE_DATA_PITCH_ALIGNMENT - 1);
    D3D12_HEAP_PROPERTIES hp = {};
    hp.Type = D3D12_HEAP_TYPE_DEFAULT;
    D3D12_RESOURCE_DESC rd = {};
    rd.Dimension        = D3D12_RESOURCE_DIMENSION_BUFFER;
    rd.Width            = aligned * rows;
    rd.Height           = 1;
    rd.DepthOrArraySize = 1;
    rd.MipLevels        = 1;
    rd.Format           = DXGI_FORMAT_UNKNOWN;
    rd.SampleDesc.Count = 1;
    rd.Layout           = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
    ID3D12Resource* staging = nullptr;
    // COMMON: promoted to the first copy's state, then moved on below.
    if (FAILED(h->deviceData->device->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &rd,
            D3D12_RESOURCE_STATE_COMMON, nullptr, IID_PPV_ARGS(&staging))))
        return;
    h->stagingResources.push_back(staging);   // released once the GPU is done

    bufLoc.pResource                          = staging;
    bufLoc.PlacedFootprint.Offset             = 0;
    bufLoc.PlacedFootprint.Footprint          = fp;
    bufLoc.PlacedFootprint.Footprint.RowPitch = static_cast<UINT>(aligned);

    D3D12_RESOURCE_BARRIER barrier = {};
    barrier.Type                   = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
    barrier.Transition.pResource   = staging;
    barrier.Transition.StateBefore = D3D12_RESOURCE_STATE_COPY_DEST;
    barrier.Transition.StateAfter  = D3D12_RESOURCE_STATE_COPY_SOURCE;
    barrier.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;

    if (toTexture) {
        if (pitch == aligned)
            list->CopyBufferRegion(staging, 0, buffer, offset, aligned * (rows - 1) + rowBytes);
        else
            for (UINT64 r = 0; r < rows; ++r)
                list->CopyBufferRegion(staging, r * aligned, buffer, offset + r * pitch, rowBytes);
        list->ResourceBarrier(1, &barrier);
        list->CopyTextureRegion(&texLoc, x, y, 0, &bufLoc, nullptr);
    } else {
        list->CopyTextureRegion(&bufLoc, 0, 0, 0, &texLoc, nullptr);
        list->ResourceBarrier(1, &barrier);
        if (pitch == aligned)
            list->CopyBufferRegion(buffer, offset, staging, 0, aligned * (rows - 1) + rowBytes);
        else
            for (UINT64 r = 0; r < rows; ++r)
                list->CopyBufferRegion(buffer, offset + r * pitch, staging, r * aligned, rowBytes);
    }
}

// One subresource of a texture from `before` to `after`, around a copy.
static void transitionSubresource(ID3D12GraphicsCommandList* list, ID3D12Resource* resource,
                                  UINT subresource, D3D12_RESOURCE_STATES before,
                                  D3D12_RESOURCE_STATES after) {
    D3D12_RESOURCE_BARRIER barrier = {};
    barrier.Type                   = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
    barrier.Transition.pResource   = resource;
    barrier.Transition.StateBefore = before;
    barrier.Transition.StateAfter  = after;
    barrier.Transition.Subresource = subresource;
    list->ResourceBarrier(1, &barrier);
}

void CommandEncoder::copyBufferToTexture(
    std::shared_ptr<Buffer>  source,
    uint64_t                 sourceOffset,
    uint64_t                 bytesPerRow,
    std::shared_ptr<Texture> destination,
    uint32_t                 mipLevel,
    uint32_t                 arrayLayer)
{
    if (!native || !source || !destination || !source->native || !destination->native) return;
    auto* h   = static_cast<CommandEncoderHandle*>(native);
    auto* src = static_cast<BufferHandle*>(source->native);
    auto* dst = static_cast<TextureHandle*>(destination->native);
    transitionToCommon(h->cmdList, dst);

    D3D12_RESOURCE_DESC texDesc = dst->resource->GetDesc();

    UINT subresource = CalcSubresource(mipLevel, arrayLayer, 0,
        texDesc.MipLevels, texDesc.DepthOrArraySize);

    D3D12_PLACED_SUBRESOURCE_FOOTPRINT footprint;
    UINT   numRows;
    UINT64 rowSizeInBytes;
    UINT64 totalBytes;
    h->deviceData->device->GetCopyableFootprints(&texDesc, subresource, 1, 0,
        &footprint, &numRows, &rowSizeInBytes, &totalBytes);

    D3D12_TEXTURE_COPY_LOCATION dstLoc = {};
    dstLoc.pResource        = dst->resource;
    dstLoc.Type             = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
    dstLoc.SubresourceIndex = subresource;

    transitionSubresource(h->cmdList, dst->resource, subresource,
                          D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_COPY_DEST);
    h->bufferStates->beforeCopy(h->cmdList, src);
    copyBufferTexture(h, true, src->resource, sourceOffset,
                      bytesPerRow > 0 ? bytesPerRow : rowSizeInBytes,   // 0: tightly packed
                      footprint.Footprint, numRows, rowSizeInBytes, dstLoc, 0, 0);
    h->bufferStates->afterCopy(h->cmdList, src, D3D12_RESOURCE_STATE_COPY_SOURCE);
    transitionSubresource(h->cmdList, dst->resource, subresource,
                          D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_COMMON);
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
    if (!native || !source || !destination || !source->native || !destination->native) return;
    if (width == 0 || height == 0 || bytesPerRow == 0) return;
    auto* h   = static_cast<CommandEncoderHandle*>(native);
    auto* src = static_cast<BufferHandle*>(source->native);
    auto* dst = static_cast<TextureHandle*>(destination->native);
    transitionToCommon(h->cmdList, dst);

    D3D12_RESOURCE_DESC texDesc = dst->resource->GetDesc();
    UINT subresource = CalcSubresource(mipLevel, arrayLayer, 0,
        texDesc.MipLevels, texDesc.DepthOrArraySize);

    // The rectangle's footprint: a texture of its size.
    D3D12_RESOURCE_DESC rectDesc = texDesc;
    rectDesc.Width            = width;
    rectDesc.Height           = height;
    rectDesc.DepthOrArraySize = 1;
    rectDesc.MipLevels        = 1;
    if (rectDesc.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE1D)
        rectDesc.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
    D3D12_PLACED_SUBRESOURCE_FOOTPRINT footprint;
    UINT   numRows;
    UINT64 rowSizeInBytes;
    UINT64 totalBytes;
    h->deviceData->device->GetCopyableFootprints(&rectDesc, 0, 1, 0,
        &footprint, &numRows, &rowSizeInBytes, &totalBytes);

    D3D12_TEXTURE_COPY_LOCATION dstLoc = {};
    dstLoc.pResource        = dst->resource;
    dstLoc.Type             = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
    dstLoc.SubresourceIndex = subresource;

    transitionSubresource(h->cmdList, dst->resource, subresource,
                          D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_COPY_DEST);
    h->bufferStates->beforeCopy(h->cmdList, src);
    copyBufferTexture(h, true, src->resource, sourceOffset, bytesPerRow,
                      footprint.Footprint, numRows, rowSizeInBytes, dstLoc, x, y);
    h->bufferStates->afterCopy(h->cmdList, src, D3D12_RESOURCE_STATE_COPY_SOURCE);
    transitionSubresource(h->cmdList, dst->resource, subresource,
                          D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_COMMON);
}

void CommandEncoder::copyTextureToBuffer(
    std::shared_ptr<Texture> source,
    uint32_t mipLevel,
    uint32_t arrayLayer,
    std::shared_ptr<Buffer> destination,
    uint64_t destinationOffset,
    uint64_t bytesPerRow)
{
    if (!native || !source || !destination || !source->native || !destination->native) return;
    auto* h   = static_cast<CommandEncoderHandle*>(native);
    auto* src = static_cast<TextureHandle*>(source->native);
    auto* dst = static_cast<BufferHandle*>(destination->native);
    transitionToCommon(h->cmdList, src);

    D3D12_RESOURCE_DESC texDesc = src->resource->GetDesc();
    UINT subresource = CalcSubresource(mipLevel, arrayLayer, 0,
        texDesc.MipLevels, texDesc.DepthOrArraySize);

    D3D12_PLACED_SUBRESOURCE_FOOTPRINT footprint;
    UINT numRows;
    UINT64 rowSizeInBytes;
    UINT64 totalBytes;
    h->deviceData->device->GetCopyableFootprints(&texDesc, subresource, 1, 0,
        &footprint, &numRows, &rowSizeInBytes, &totalBytes);

    D3D12_TEXTURE_COPY_LOCATION srcLoc = {};
    srcLoc.pResource        = src->resource;
    srcLoc.Type             = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
    srcLoc.SubresourceIndex = subresource;

    // Rows bytesPerRow apart, as on the other backends (this used to take
    // D3D12's own 256-aligned pitch whatever the caller asked for).
    transitionSubresource(h->cmdList, src->resource, subresource,
                          D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_COPY_SOURCE);
    if (dst->lastCopy) h->copiedInto.push_back(dst->lastCopy);
    h->bufferStates->beforeCopy(h->cmdList, dst);
    copyBufferTexture(h, false, dst->resource, destinationOffset,
                      bytesPerRow > 0 ? bytesPerRow : rowSizeInBytes,   // 0: tightly packed
                      footprint.Footprint, numRows, rowSizeInBytes, srcLoc, 0, 0);
    h->bufferStates->afterCopy(h->cmdList, dst, D3D12_RESOURCE_STATE_COPY_DEST);
    transitionSubresource(h->cmdList, src->resource, subresource,
                          D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_COMMON);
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
    if (!native || !source || !destination || !source->native || !destination->native) return;
    auto* h   = static_cast<CommandEncoderHandle*>(native);
    auto* src = static_cast<TextureHandle*>(source->native);
    auto* dst = static_cast<TextureHandle*>(destination->native);
    transitionToCommon(h->cmdList, src);
    transitionToCommon(h->cmdList, dst);

    D3D12_RESOURCE_DESC srcDesc = src->resource->GetDesc();
    D3D12_RESOURCE_DESC dstDesc = dst->resource->GetDesc();

    UINT srcSubresource = CalcSubresource(srcMipLevel, 0, 0, srcDesc.MipLevels, srcDesc.DepthOrArraySize);
    UINT dstSubresource = CalcSubresource(dstMipLevel, 0, 0, dstDesc.MipLevels, dstDesc.DepthOrArraySize);

    // Transition source → COPY_SOURCE
    D3D12_RESOURCE_BARRIER barriers[2] = {};
    barriers[0].Type                   = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
    barriers[0].Transition.pResource   = src->resource;
    barriers[0].Transition.StateBefore = D3D12_RESOURCE_STATE_COMMON;
    barriers[0].Transition.StateAfter  = D3D12_RESOURCE_STATE_COPY_SOURCE;
    barriers[0].Transition.Subresource = srcSubresource;

    barriers[1].Type                   = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
    barriers[1].Transition.pResource   = dst->resource;
    barriers[1].Transition.StateBefore = D3D12_RESOURCE_STATE_COMMON;
    barriers[1].Transition.StateAfter  = D3D12_RESOURCE_STATE_COPY_DEST;
    barriers[1].Transition.Subresource = dstSubresource;

    h->cmdList->ResourceBarrier(2, barriers);

    D3D12_TEXTURE_COPY_LOCATION srcLoc = {};
    srcLoc.pResource        = src->resource;
    srcLoc.Type             = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
    srcLoc.SubresourceIndex = srcSubresource;

    D3D12_TEXTURE_COPY_LOCATION dstLoc = {};
    dstLoc.pResource        = dst->resource;
    dstLoc.Type             = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
    dstLoc.SubresourceIndex = dstSubresource;

    D3D12_BOX srcBox = {};
    srcBox.left   = sourceOffset.x;
    srcBox.top    = sourceOffset.y;
    srcBox.front  = sourceOffset.z;
    srcBox.right  = sourceOffset.x + extent.width;
    srcBox.bottom = sourceOffset.y + extent.height;
    srcBox.back   = sourceOffset.z + extent.depth;

    h->cmdList->CopyTextureRegion(&dstLoc,
                                  destinationOffset.x,
                                  destinationOffset.y,
                                  destinationOffset.z,
                                  &srcLoc, &srcBox);

    // Transition back to COMMON
    barriers[0].Transition.StateBefore = D3D12_RESOURCE_STATE_COPY_SOURCE;
    barriers[0].Transition.StateAfter  = D3D12_RESOURCE_STATE_COMMON;
    barriers[1].Transition.StateBefore = D3D12_RESOURCE_STATE_COPY_DEST;
    barriers[1].Transition.StateAfter  = D3D12_RESOURCE_STATE_COMMON;
    h->cmdList->ResourceBarrier(2, barriers);
}

static bool initMipmapGenResources(DeviceData* d) {
    if (d->mipmapRootSig) return true;

    // Compile HLSL shaders at runtime
    const char* vsCode = R"(
        float4 VSMain(uint vertexId : SV_VertexID) : SV_Position {
            float2 pos = float2(
                vertexId == 1 ? 3.0 : -1.0,
                vertexId == 2 ? 3.0 : -1.0
            );
            return float4(pos, 0.0, 1.0);
        }
    )";

    // dstSize (root constants, register b0) carries the DESTINATION mip's
    // pixel dimensions for the draw currently in flight — computing the
    // sample UV from this instead of Texture2D::GetDimensions() on
    // srcTexture. GetDimensions() (no explicit mip argument) previously
    // seemed like the obvious source for "this mip level's size", but
    // whether it's relative to the SRV's own view (MostDetailedMip-shifted,
    // i.e. correctly returning the SOURCE mip's actual size) or the
    // underlying resource's absolute mip 0 is exactly the kind of
    // API-semantics/compiler-target ambiguity worth not depending on here —
    // this shader targets ps_5_0 via the legacy FXC compiler (D3DCompile),
    // a different compiler and shader model entirely from the rest of this
    // codebase's ps_6_0/DXC shaders, so its exact behavior isn't verified
    // against the same assumptions. If it silently returned the resource's
    // full mip-0 size regardless of MostDetailedMip, only the FIRST
    // downsample step in a chain would happen to compute the right UV
    // scale (by coincidence, since dst == srcSize*0.5 there); every
    // subsequent step would then sample a shrinking corner of the source
    // instead of its full extent, producing degenerate (not properly
    // blurred) mip content beyond mip 1 — exactly matching a report that
    // KHR_materials_transmission's roughness-based background blur never
    // shows on DirectX despite the mip chain otherwise generating without
    // error. Passing the known-correct destination size directly removes
    // the ambiguity instead of trying to prove which interpretation FXC
    // actually implements.
    // The source is a one-slice Texture2DArray view of the layer being
    // mipmapped (generateMipmaps() handles cube and array textures layer by
    // layer; a plain 2D texture is its own single slice), so slice 0.
    const char* psCode = R"(
        Texture2DArray srcTexture : register(t0);
        SamplerState srcSampler : register(s0);
        cbuffer DstSize : register(b0) {
            float2 dstSize;
            float2 _dstSizePad;
        };

        float4 PSMain(float4 pos : SV_Position) : SV_Target0 {
            float2 uv = pos.xy / dstSize;
            return srcTexture.SampleLevel(srcSampler, float3(uv, 0.0), 0.0);
        }
    )";

    ID3DBlob* vsBlob = nullptr;
    ID3DBlob* psBlob = nullptr;
    ID3DBlob* errorBlob = nullptr;

    if (FAILED(D3DCompile(vsCode, strlen(vsCode), "vs_main", nullptr, nullptr,
                          "VSMain", "vs_5_0", D3DCOMPILE_ENABLE_STRICTNESS, 0,
                          &vsBlob, &errorBlob))) {
        if (errorBlob) errorBlob->Release();
        return false;
    }
    if (errorBlob) { errorBlob->Release(); errorBlob = nullptr; }

    if (FAILED(D3DCompile(psCode, strlen(psCode), "ps_main", nullptr, nullptr,
                          "PSMain", "ps_5_0", D3DCOMPILE_ENABLE_STRICTNESS, 0,
                          &psBlob, &errorBlob))) {
        if (errorBlob) errorBlob->Release();
        vsBlob->Release();
        return false;
    }
    if (errorBlob) { errorBlob->Release(); }

    d->mipmapVS = vsBlob;
    d->mipmapPS = psBlob;

    // Create root signature: one descriptor table for SRV, one for sampler,
    // one inline root-constant pair for the destination mip's pixel size
    // (see DstSize's doc comment in psCode above).
    D3D12_ROOT_PARAMETER1 params[3] = {};
    D3D12_DESCRIPTOR_RANGE1 srvRange = {};
    srvRange.RangeType = D3D12_DESCRIPTOR_RANGE_TYPE_SRV;
    srvRange.NumDescriptors = 1;
    srvRange.BaseShaderRegister = 0;
    srvRange.RegisterSpace = 0;
    srvRange.Flags = D3D12_DESCRIPTOR_RANGE_FLAG_NONE;
    srvRange.OffsetInDescriptorsFromTableStart = 0;

    params[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
    params[0].DescriptorTable.NumDescriptorRanges = 1;
    params[0].DescriptorTable.pDescriptorRanges = &srvRange;
    params[0].ShaderVisibility = D3D12_SHADER_VISIBILITY_PIXEL;

    D3D12_DESCRIPTOR_RANGE1 sampRange = {};
    sampRange.RangeType = D3D12_DESCRIPTOR_RANGE_TYPE_SAMPLER;
    sampRange.NumDescriptors = 1;
    sampRange.BaseShaderRegister = 0;
    sampRange.RegisterSpace = 0;
    sampRange.Flags = D3D12_DESCRIPTOR_RANGE_FLAG_NONE;
    sampRange.OffsetInDescriptorsFromTableStart = 0;

    params[1].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
    params[1].DescriptorTable.NumDescriptorRanges = 1;
    params[1].DescriptorTable.pDescriptorRanges = &sampRange;
    params[1].ShaderVisibility = D3D12_SHADER_VISIBILITY_PIXEL;

    params[2].ParameterType = D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS;
    params[2].Constants.ShaderRegister = 0;
    params[2].Constants.RegisterSpace  = 0;
    params[2].Constants.Num32BitValues = 4; // matches DstSize's float2 + pad(float2)
    params[2].ShaderVisibility = D3D12_SHADER_VISIBILITY_PIXEL;

    D3D12_VERSIONED_ROOT_SIGNATURE_DESC rsDesc = {};
    rsDesc.Version = D3D_ROOT_SIGNATURE_VERSION_1_1;
    rsDesc.Desc_1_1.NumParameters = 3;
    rsDesc.Desc_1_1.pParameters = params;
    rsDesc.Desc_1_1.Flags = D3D12_ROOT_SIGNATURE_FLAG_ALLOW_INPUT_ASSEMBLER_INPUT_LAYOUT;

    ID3DBlob* rsBlob = nullptr;
    ID3DBlob* rsError = nullptr;
    if (FAILED(D3D12SerializeVersionedRootSignature(&rsDesc, &rsBlob, &rsError))) {
        if (rsError) rsError->Release();
        return false;
    }
    if (rsError) rsError->Release();

    bool ok = SUCCEEDED(d->device->CreateRootSignature(0, rsBlob->GetBufferPointer(),
                                                        rsBlob->GetBufferSize(),
                                                        IID_PPV_ARGS(&d->mipmapRootSig)));
    rsBlob->Release();
    return ok;
}

bool CommandEncoder::generateMipmaps(std::shared_ptr<Texture> texture) {
    if (!native || !texture || !texture->native) return false;
    auto* h   = static_cast<CommandEncoderHandle*>(native);
    auto* tex = static_cast<TextureHandle*>(texture->native);
    auto* d   = h->deviceData;
    if (!d || !d->device) return false;

    if (tex->mipLevels <= 1) return false;
    // 2D textures and their arrays (cubes are 6 layers): each layer's chain
    // in turn. Before, only tt2d was handled and cubes kept black mips.
    if (tex->dimension != TextureType::tt2d && tex->dimension != TextureType::ttCube &&
        tex->dimension != TextureType::ttCubeArray) return false;
    const uint32_t layers = std::max(tex->depthOrLayers, 1u);
    // generateMipmaps() renders each mip, so the resource must allow render
    // targets (Device::createTexture() sets that for colour textures with
    // mips whose format can be one).
    if (!(tex->resource->GetDesc().Flags & D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET)) return false;

    DXGI_FORMAT fmt = toDXGIFormat(tex->format);
    if (fmt == DXGI_FORMAT_UNKNOWN) return false;

    // Create PSO for this format if not cached
    ID3D12PipelineState* pso = nullptr;
    std::unique_lock<std::mutex> firstUse(d->firstUseMutex);
    if (!initMipmapGenResources(d)) return false;
    auto it = d->mipmapPSOs.find(fmt);
    if (it != d->mipmapPSOs.end()) {
        pso = it->second;
    } else {
        D3D12_GRAPHICS_PIPELINE_STATE_DESC psd = {};
        psd.pRootSignature = d->mipmapRootSig;
        psd.VS.pShaderBytecode = d->mipmapVS->GetBufferPointer();
        psd.VS.BytecodeLength = d->mipmapVS->GetBufferSize();
        psd.PS.pShaderBytecode = d->mipmapPS->GetBufferPointer();
        psd.PS.BytecodeLength = d->mipmapPS->GetBufferSize();
        psd.BlendState.RenderTarget[0].RenderTargetWriteMask = D3D12_COLOR_WRITE_ENABLE_ALL;
        psd.SampleMask = UINT_MAX;
        psd.RasterizerState.FillMode = D3D12_FILL_MODE_SOLID;
        psd.RasterizerState.CullMode = D3D12_CULL_MODE_NONE;
        psd.PrimitiveTopologyType = D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE;
        psd.NumRenderTargets = 1;
        psd.RTVFormats[0] = fmt;
        psd.SampleDesc.Count = 1;

        if (FAILED(d->device->CreateGraphicsPipelineState(&psd, IID_PPV_ARGS(&pso)))) {
            return false;
        }
        d->mipmapPSOs[fmt] = pso;
        d->renderPipelineCount++;
    }
    firstUse.unlock();

    // Create a temporary linear sampler directly in the shader-visible
    // sampler heap (not routed through a Sampler/staging-heap round trip —
    // this is a single, self-contained slot used once and freed below, not
    // shared across a BindGroup's descriptor table, so no contiguity
    // concerns beyond allocSamplerIndexRange(1)'s own free-list reuse).
    UINT samplerIdx = d->allocSamplerIndexRange(1);
    D3D12_CPU_DESCRIPTOR_HANDLE samplerCpu = d->samplerCpuAt(samplerIdx);
    D3D12_GPU_DESCRIPTOR_HANDLE samplerGpu = d->samplerGpuAt(samplerIdx);
    D3D12_SAMPLER_DESC sampDesc = {};
    sampDesc.Filter = D3D12_FILTER_MIN_MAG_MIP_LINEAR;
    sampDesc.AddressU = D3D12_TEXTURE_ADDRESS_MODE_CLAMP;
    sampDesc.AddressV = D3D12_TEXTURE_ADDRESS_MODE_CLAMP;
    sampDesc.AddressW = D3D12_TEXTURE_ADDRESS_MODE_CLAMP;
    sampDesc.ComparisonFunc = D3D12_COMPARISON_FUNC_NEVER;
    sampDesc.MinLOD = 0;
    sampDesc.MaxLOD = D3D12_FLOAT32_MAX;
    d->device->CreateSampler(&sampDesc, samplerCpu);

    ID3D12DescriptorHeap* heaps[] = { d->srvHeap, d->samplerHeap };

    // Tracks, per subresource, whether this loop has already transitioned it
    // once. Every subresource's FIRST transition in this function must use
    // the texture's actual current state (createTexture() creates any
    // renderTarget-usage texture already in RENDER_TARGET, not COMMON, for
    // ALL subresources at once — see Device::createTexture()) rather than a
    // hardcoded COMMON, or the debug layer flags a before-state mismatch
    // (confirmed: "before=COMMON... does not match... RENDER_TARGET" for
    // every subresource of a renderTarget-usage texture, since every one of
    // them is a first touch: mip 0 as src once, every other mip as dst
    // once). Every SUBSEQUENT transition of an already-touched subresource
    // correctly uses COMMON, since each iteration below restores both
    // subresources it touches back to COMMON before returning.
    std::vector<bool> subresourceTouched(size_t(tex->mipLevels) * layers, false);

    for (uint32_t layer = 0; layer < layers; ++layer)
    for (uint32_t mip = 1; mip < tex->mipLevels; mip++) {
        uint32_t srcMip = mip - 1;
        uint32_t dstW = std::max(1u, tex->width >> mip);
        uint32_t dstH = std::max(1u, tex->height >> mip);

        UINT srcSubresource = CalcSubresource(srcMip, layer, 0, tex->mipLevels, layers);
        UINT dstSubresource = CalcSubresource(mip, layer, 0, tex->mipLevels, layers);

        const D3D12_RESOURCE_STATES srcBeforeState =
            subresourceTouched[srcSubresource] ? D3D12_RESOURCE_STATE_COMMON : tex->currentState;
        const D3D12_RESOURCE_STATES dstBeforeState =
            subresourceTouched[dstSubresource] ? D3D12_RESOURCE_STATE_COMMON : tex->currentState;
        subresourceTouched[srcSubresource] = true;
        subresourceTouched[dstSubresource] = true;

        // D3D12 forbids (flagged as invalid by the debug layer) a transition
        // barrier whose StateBefore equals StateAfter — a real case here: a
        // renderTarget-usage texture's untouched subresources start in
        // RENDER_TARGET (its creation-time state, see currentState's doc
        // comment above), which is also exactly the state this dst barrier
        // would transition TO, making it a same-state no-op transition on
        // first touch. Build the barrier list dynamically and skip any
        // that don't represent a real state change.
        D3D12_RESOURCE_BARRIER barriers[2] = {};
        UINT barrierCount = 0;
        if (srcBeforeState != D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE) {
            auto& b = barriers[barrierCount++];
            b.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
            b.Transition.pResource   = tex->resource;
            b.Transition.Subresource = srcSubresource;
            b.Transition.StateBefore = srcBeforeState;
            b.Transition.StateAfter  = D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE;
        }
        if (dstBeforeState != D3D12_RESOURCE_STATE_RENDER_TARGET) {
            auto& b = barriers[barrierCount++];
            b.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
            b.Transition.pResource   = tex->resource;
            b.Transition.Subresource = dstSubresource;
            b.Transition.StateBefore = dstBeforeState;
            b.Transition.StateAfter  = D3D12_RESOURCE_STATE_RENDER_TARGET;
        }
        if (barrierCount > 0) h->cmdList->ResourceBarrier(barrierCount, barriers);

        // Allocate temporary descriptors. Capture the index explicitly
        // rather than assuming srvOffset - 1 — allocSrvIndex() may now
        // return a reused slot from srvFreeSlots instead of a fresh one.
        // Both are freed at the end of this iteration (see the matching
        // freeSrvSlots()/freeRtvExtraSlots() calls below) — this used to
        // leak one of each per mip level, forever, for every texture ever
        // mipmapped (allocRtvExtra()'s own doc comment even said as much:
        // "where the caller doesn't wrap the allocation ... to free it ...
        // later"). Harmless for a handful of textures, but a real model
        // with many high-resolution textures (confirmed via cdb.exe:
        // loading a complex second glTF model after a simple first one)
        // permanently exhausted the 1024-slot rtvExtraHeap and hit the
        // same debug-layer fail-fast RaiseException(STATUS_FATAL_APP_EXIT)
        // pattern as the DSV/sampler heap exhaustion bugs — this is why
        // allocRtvExtraIndex()/rtvExtraCpuAt() are used directly here
        // instead of the allocRtvExtra() convenience wrapper, which
        // deliberately doesn't expose an index to free later.
        UINT srvIdx = d->allocSrvIndex();
        D3D12_CPU_DESCRIPTOR_HANDLE srvCpu = d->srvCpuAt(srvIdx);
        D3D12_GPU_DESCRIPTOR_HANDLE srvGpu = d->srvGpuAt(srvIdx);
        UINT rtvExtraIdx = d->allocRtvExtraIndex();
        if (rtvExtraIdx == static_cast<UINT>(-1)) {
            // rtvExtraHeap exhausted — skip this mip level rather than
            // writing an RTV past the heap's backing storage. Free the SRV
            // slot already reserved above so this doesn't also leak it.
            d->freeSrvSlots({ srvIdx });
            continue;
        }
        D3D12_CPU_DESCRIPTOR_HANDLE rtvCpu = d->rtvExtraCpuAt(rtvExtraIdx);

        // SRV of the source mip and RTV of the destination mip, this layer
        // only (one-slice array views, which also cover plain 2D textures).
        D3D12_SHADER_RESOURCE_VIEW_DESC srvDesc = {};
        srvDesc.Format = fmt;
        srvDesc.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2DARRAY;
        srvDesc.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
        srvDesc.Texture2DArray.MostDetailedMip = srcMip;
        srvDesc.Texture2DArray.MipLevels = 1;
        srvDesc.Texture2DArray.FirstArraySlice = layer;
        srvDesc.Texture2DArray.ArraySize = 1;
        d->device->CreateShaderResourceView(tex->resource, &srvDesc, srvCpu);

        D3D12_RENDER_TARGET_VIEW_DESC rtvDesc = {};
        rtvDesc.Format = fmt;
        rtvDesc.ViewDimension = D3D12_RTV_DIMENSION_TEXTURE2DARRAY;
        rtvDesc.Texture2DArray.MipSlice = mip;
        rtvDesc.Texture2DArray.FirstArraySlice = layer;
        rtvDesc.Texture2DArray.ArraySize = 1;
        d->device->CreateRenderTargetView(tex->resource, &rtvDesc, rtvCpu);

        // Set pipeline and render state
        h->cmdList->SetPipelineState(pso);
        h->cmdList->SetGraphicsRootSignature(d->mipmapRootSig);
        h->cmdList->SetDescriptorHeaps(2, heaps);
        h->cmdList->SetGraphicsRootDescriptorTable(0, srvGpu);
        h->cmdList->SetGraphicsRootDescriptorTable(1, samplerGpu);
        float dstSizeConsts[4] = { static_cast<float>(dstW), static_cast<float>(dstH), 0.0f, 0.0f };
        h->cmdList->SetGraphicsRoot32BitConstants(2, 4, dstSizeConsts, 0);

        D3D12_VIEWPORT vp = {};
        vp.Width = static_cast<float>(dstW);
        vp.Height = static_cast<float>(dstH);
        vp.MinDepth = 0.0f;
        vp.MaxDepth = 1.0f;
        vp.TopLeftX = 0.0f;
        vp.TopLeftY = 0.0f;
        h->cmdList->RSSetViewports(1, &vp);

        D3D12_RECT scissor = {};
        scissor.right = static_cast<LONG>(dstW);
        scissor.bottom = static_cast<LONG>(dstH);
        h->cmdList->RSSetScissorRects(1, &scissor);

        h->cmdList->OMSetRenderTargets(1, &rtvCpu, FALSE, nullptr);
        h->cmdList->IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
        h->cmdList->DrawInstanced(3, 1, 0, 0);

        // Barriers: restore to COMMON. Always both, and always a real
        // transition (RENDER_TARGET/PIXEL_SHADER_RESOURCE -> COMMON is never
        // degenerate) — a fresh, fully-specified pair, NOT a reuse of the
        // `barriers` array from the "into" step above: that array may have
        // left one slot zero-initialized (pResource == nullptr) when its
        // corresponding "into" transition was skipped as degenerate, and
        // reusing it here while only overwriting StateBefore/StateAfter
        // would emit a barrier with a null resource pointer (confirmed via
        // the debug layer: "ResourceBarrier: NULL pointer specified").
        D3D12_RESOURCE_BARRIER restoreBarriers[2] = {};
        restoreBarriers[0].Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
        restoreBarriers[0].Transition.pResource   = tex->resource;
        restoreBarriers[0].Transition.Subresource = srcSubresource;
        restoreBarriers[0].Transition.StateBefore = D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE;
        restoreBarriers[0].Transition.StateAfter  = D3D12_RESOURCE_STATE_COMMON;
        restoreBarriers[1].Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
        restoreBarriers[1].Transition.pResource   = tex->resource;
        restoreBarriers[1].Transition.Subresource = dstSubresource;
        restoreBarriers[1].Transition.StateBefore = D3D12_RESOURCE_STATE_RENDER_TARGET;
        restoreBarriers[1].Transition.StateAfter  = D3D12_RESOURCE_STATE_COMMON;
        h->cmdList->ResourceBarrier(2, restoreBarriers);

        // Deferred free is safe even though the GPU hasn't executed this
        // command list yet — freeSrvSlots()/freeRtvExtraSlots() only queue
        // the slot until this recording was submitted and the GPU is done
        // with it (DeviceData::deferSlots()), like BindGroup::~BindGroup().
        d->freeSrvSlots({ srvIdx });
        d->freeRtvExtraSlots({ rtvExtraIdx });
    }

    // Every subresource this loop touched (0 through mipLevels-1) ends at
    // COMMON — update the tracked state to match reality, or a later
    // beginRenderPass()/RenderPassEncoder::end() use of this texture would
    // transition it starting from the stale pre-generateMipmaps() state,
    // hitting the same before-state-mismatch this function itself just had.
    tex->currentState = D3D12_RESOURCE_STATE_COMMON;

    // Same deferred-free reasoning as the per-mip srvIdx/rtvExtraIdx above
    // — this sampler slot was also never freed before, leaking one entry
    // per generateMipmaps() call (smaller than the per-mip leak, but the
    // shader-visible sampler heap is far scarcer — 2048 hard ceiling vs.
    // srvHeap's 65536 — so still worth closing).
    d->freeSamplerSlots({ samplerIdx });
    return true;
}

std::shared_ptr<CommandBuffer> CommandEncoder::finish() {
    if (!native) return nullptr;
    auto* h = static_cast<CommandEncoderHandle*>(native);

    // Write end timestamp if query heap exists
    if (h->timestampQueryHeap) {
        h->cmdList->EndQuery(h->timestampQueryHeap, D3D12_QUERY_TYPE_TIMESTAMP, 1);
        // Resolve query data to readback buffer
        if (h->timestampReadbackBuffer) {
            h->cmdList->ResolveQueryData(h->timestampQueryHeap, D3D12_QUERY_TYPE_TIMESTAMP, 0, 2,
                                         h->timestampReadbackBuffer, 0);
        }
    }

    // Transition swapchain back buffer from RENDER_TARGET back to PRESENT
    if (h->deviceData->swapChain) {
        UINT frameIdx = h->deviceData->frameIndex;
        ID3D12Resource* rt = h->deviceData->renderTargets[frameIdx];
        if (rt) {
            D3D12_RESOURCE_BARRIER barrier = {};
            barrier.Type                   = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
            barrier.Transition.pResource   = rt;
            barrier.Transition.StateBefore = D3D12_RESOURCE_STATE_RENDER_TARGET;
            barrier.Transition.StateAfter  = D3D12_RESOURCE_STATE_PRESENT;
            barrier.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
            h->cmdList->ResourceBarrier(1, &barrier);
        }
    }

    // Surface back buffers rendered in this encoder go back to PRESENT, the
    // state Present() needs (see TextureHandle::isSurfaceImage).
    for (TextureHandle* th : h->surfaceImages) {
        if (th->currentState == D3D12_RESOURCE_STATE_PRESENT || !th->resource) continue;
        D3D12_RESOURCE_BARRIER barrier = {};
        barrier.Type                   = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
        barrier.Transition.pResource   = th->resource;
        barrier.Transition.StateBefore = th->currentState;
        barrier.Transition.StateAfter  = D3D12_RESOURCE_STATE_PRESENT;
        barrier.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
        h->cmdList->ResourceBarrier(1, &barrier);
        th->currentState = D3D12_RESOURCE_STATE_PRESENT;
    }
    h->surfaceImages.clear();

    if (FAILED(h->cmdList->Close())) return nullptr;

    auto* cbh               = new CommandBufferHandle();
    cbh->cmdList            = h->cmdList;
    cbh->allocator          = h->allocator;
    cbh->deviceData         = h->deviceData;
    cbh->copiedInto         = std::move(h->copiedInto);
    cbh->recording          = h->recording;
    h->recording            = 0;
    cbh->stagingResources   = std::move(h->stagingResources);
    
    // Transfer timing resources
    if (h->timestampQueryHeap && h->timestampReadbackBuffer) {
        cbh->timestampQueryHeap = h->timestampQueryHeap;
        cbh->timestampReadbackBuffer = h->timestampReadbackBuffer;
        cbh->timestampFrequency = h->timestampFrequency;
        cbh->hasTimingData = true;
        h->timestampQueryHeap = nullptr;
        h->timestampReadbackBuffer = nullptr;
    }

    // Ownership transferred to CommandBufferHandle
    h->cmdList   = nullptr;
    h->allocator = nullptr;

    return std::shared_ptr<CommandBuffer>(new CommandBuffer(cbh));
}

void CommandEncoder::resolveQuerySet(
    std::shared_ptr<QuerySet> querySet,
    uint32_t firstQuery, uint32_t queryCount,
    std::shared_ptr<Buffer> destination, uint64_t destinationOffset)
{
    if (!native || !querySet) return;
    auto* h   = static_cast<CommandEncoderHandle*>(native);
    auto* qsh = static_cast<QuerySetHandle*>(querySet->native);
    // Resolve into the QuerySet's own readback buffer (D3D12_HEAP_TYPE_READBACK,
    // already in COPY_DEST state). Upload-heap buffers cannot serve as COPY_DEST.
    if (qsh->resultBuffer)
        h->cmdList->ResolveQueryData(qsh->queryHeap, qsh->queryType,
                                      firstQuery, queryCount,
                                      qsh->resultBuffer, destinationOffset);
}

void CommandEncoder::writeTimestamp(
    std::shared_ptr<QuerySet> querySet, uint32_t queryIndex)
{
    if (!native || !querySet) return;
    auto* h   = static_cast<CommandEncoderHandle*>(native);
    auto* qsh = static_cast<QuerySetHandle*>(querySet->native);
    h->cmdList->EndQuery(qsh->queryHeap, D3D12_QUERY_TYPE_TIMESTAMP, queryIndex);
}

// -----------------------------------------------------------------------
// Ray tracing commands
// -----------------------------------------------------------------------

// Local geometry-desc builder (mirrors the one in device.cpp)
static std::vector<D3D12_RAYTRACING_GEOMETRY_DESC> buildGeometryDescs_CE(
    const BottomLevelAccelerationStructureDescriptor& descriptor,
    const std::function<BufferHandle*(const std::shared_ptr<Buffer>&)>& bufToHandle)
{
    std::vector<D3D12_RAYTRACING_GEOMETRY_DESC> descs;
    descs.reserve(descriptor.geometries.size());
    for (const auto& geo : descriptor.geometries) {
        D3D12_RAYTRACING_GEOMETRY_DESC gd = {};
        gd.Flags = geo.opaque ? D3D12_RAYTRACING_GEOMETRY_FLAG_OPAQUE
                              : D3D12_RAYTRACING_GEOMETRY_FLAG_NONE;
        if (geo.type == AccelerationStructureGeometryType::triangles) {
            gd.Type = D3D12_RAYTRACING_GEOMETRY_TYPE_TRIANGLES;
            auto& tri = gd.Triangles;
            if (geo.vertexBuffer) {
                auto* bh = bufToHandle(geo.vertexBuffer);
                if (bh) {
                    tri.VertexBuffer.StartAddress  = bh->resource->GetGPUVirtualAddress() + geo.vertexOffset;
                    tri.VertexBuffer.StrideInBytes = geo.vertexStride;
                    tri.VertexCount                = geo.vertexCount;
                    tri.VertexFormat               = DXGI_FORMAT_R32G32B32_FLOAT;
                }
            }
            if (geo.indexBuffer && geo.indexCount > 0) {
                auto* ib = bufToHandle(geo.indexBuffer);
                if (ib) {
                    tri.IndexBuffer = ib->resource->GetGPUVirtualAddress();
                    tri.IndexCount  = geo.indexCount;
                    tri.IndexFormat = (geo.indexFormat == IndexFormat::uint16)
                        ? DXGI_FORMAT_R16_UINT : DXGI_FORMAT_R32_UINT;
                }
            }
            if (geo.transformBuffer) {
                auto* tb = bufToHandle(geo.transformBuffer);
                if (tb)
                    tri.Transform3x4 = tb->resource->GetGPUVirtualAddress() + geo.transformOffset;
            }
        } else {
            gd.Type = D3D12_RAYTRACING_GEOMETRY_TYPE_PROCEDURAL_PRIMITIVE_AABBS;
            auto& aabb = gd.AABBs;
            if (geo.aabbBuffer) {
                auto* ab = bufToHandle(geo.aabbBuffer);
                if (ab) {
                    aabb.AABBs.StartAddress  = ab->resource->GetGPUVirtualAddress() + geo.aabbOffset;
                    aabb.AABBs.StrideInBytes = geo.aabbStride;
                    aabb.AABBCount           = geo.aabbCount;
                }
            }
        }
        descs.push_back(gd);
    }
    return descs;
}

static D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAGS mapBuildFlags_CE(
    AccelerationStructureBuildFlag f)
{
    D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAGS out =
        D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_NONE;
    int bf = static_cast<int>(f);
    if (bf & static_cast<int>(AccelerationStructureBuildFlag::preferFastTrace))
        out |= D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PREFER_FAST_TRACE;
    if (bf & static_cast<int>(AccelerationStructureBuildFlag::preferFastBuild))
        out |= D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PREFER_FAST_BUILD;
    if (bf & static_cast<int>(AccelerationStructureBuildFlag::allowUpdate))
        out |= D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_ALLOW_UPDATE;
    if (bf & static_cast<int>(AccelerationStructureBuildFlag::allowCompaction))
        out |= D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_ALLOW_COMPACTION;
    return out;
}

std::shared_ptr<RayTracingPassEncoder> CommandEncoder::beginRayTracingPass() {
    if (!native) return nullptr;
    auto* h = static_cast<CommandEncoderHandle*>(native);

    ID3D12GraphicsCommandList4* list4 = nullptr;
    if (FAILED(h->cmdList->QueryInterface(IID_PPV_ARGS(&list4)))) return nullptr;

    auto* ph        = new RayTracingPassEncoderHandle();
    ph->cmdList4    = list4;  // ownership transferred; released in ~RayTracingPassEncoderHandle
    ph->deviceData  = h->deviceData;
    return std::shared_ptr<RayTracingPassEncoder>(new RayTracingPassEncoder(ph));
}

// After a build of `ash` (built with allowCompaction): emits its compacted
// size and copies it to the mapped readback buffer that
// AccelerationStructure::getCompactedSize() reads.
static void recordCompactedSize(ID3D12GraphicsCommandList4* list4, AccelerationStructureHandle* ash) {
    if (!ash->postbuildInfo || !ash->postbuildReadback || !ash->postbuildMapped) return;
    *ash->postbuildMapped = 0;
    D3D12_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO_DESC info = {};
    info.DestBuffer = ash->postbuildInfo->GetGPUVirtualAddress();
    info.InfoType   = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO_COMPACTED_SIZE;
    list4->EmitRaytracingAccelerationStructurePostbuildInfo(&info, 1, &ash->gpuVA);

    D3D12_RESOURCE_BARRIER toCopy = {};
    toCopy.Type                   = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
    toCopy.Transition.pResource   = ash->postbuildInfo;
    toCopy.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
    toCopy.Transition.StateBefore = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
    toCopy.Transition.StateAfter  = D3D12_RESOURCE_STATE_COPY_SOURCE;
    list4->ResourceBarrier(1, &toCopy);
    list4->CopyResource(ash->postbuildReadback, ash->postbuildInfo);
    D3D12_RESOURCE_BARRIER back = toCopy;
    back.Transition.StateBefore = D3D12_RESOURCE_STATE_COPY_SOURCE;
    back.Transition.StateAfter  = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
    list4->ResourceBarrier(1, &back);
}

void CommandEncoder::buildAccelerationStructure(
    std::shared_ptr<AccelerationStructure> dst,
    const BottomLevelAccelerationStructureDescriptor& descriptor,
    std::shared_ptr<Buffer> scratchBuffer)
{
    if (!native || !dst || !dst->native || !scratchBuffer || !scratchBuffer->native) return;
    auto* h   = static_cast<CommandEncoderHandle*>(native);
    auto* ash = static_cast<AccelerationStructureHandle*>(dst->native);
    auto* sbh = static_cast<BufferHandle*>(scratchBuffer->native);

    ID3D12GraphicsCommandList4* list4 = nullptr;
    if (FAILED(h->cmdList->QueryInterface(IID_PPV_ARGS(&list4)))) return;

    auto bufToHandle = [](const std::shared_ptr<Buffer>& b) -> BufferHandle* {
        return b ? static_cast<BufferHandle*>(b->native) : nullptr;
    };
    auto geomDescs = buildGeometryDescs_CE(descriptor, bufToHandle);

    D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC buildDesc = {};
    buildDesc.DestAccelerationStructureData    = ash->gpuVA;
    buildDesc.ScratchAccelerationStructureData = sbh->resource->GetGPUVirtualAddress();
    buildDesc.Inputs.Type           = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL;
    buildDesc.Inputs.Flags          = mapBuildFlags_CE(descriptor.buildFlags);
    buildDesc.Inputs.NumDescs       = static_cast<UINT>(geomDescs.size());
    buildDesc.Inputs.DescsLayout    = D3D12_ELEMENTS_LAYOUT_ARRAY;
    buildDesc.Inputs.pGeometryDescs = geomDescs.empty() ? nullptr : geomDescs.data();

    list4->BuildRaytracingAccelerationStructure(&buildDesc, 0, nullptr);

    D3D12_RESOURCE_BARRIER barrier = {};
    barrier.Type          = D3D12_RESOURCE_BARRIER_TYPE_UAV;
    barrier.UAV.pResource = ash->resource;
    list4->ResourceBarrier(1, &barrier);
    recordCompactedSize(list4, ash);

    list4->Release();
}

void CommandEncoder::buildAccelerationStructure(
    std::shared_ptr<AccelerationStructure> dst,
    const TopLevelAccelerationStructureDescriptor& descriptor,
    std::shared_ptr<Buffer> scratchBuffer)
{
    if (!native || !dst || !dst->native || !scratchBuffer || !scratchBuffer->native) return;
    auto* h   = static_cast<CommandEncoderHandle*>(native);
    auto* ash = static_cast<AccelerationStructureHandle*>(dst->native);
    auto* sbh = static_cast<BufferHandle*>(scratchBuffer->native);

    ID3D12GraphicsCommandList4* list4 = nullptr;
    if (FAILED(h->cmdList->QueryInterface(IID_PPV_ARGS(&list4)))) return;

    // Upload instance descs to an upload-heap buffer
    UINT64 instBufSize = std::max<UINT64>(
        1, descriptor.instances.size()) * sizeof(D3D12_RAYTRACING_INSTANCE_DESC);

    D3D12_HEAP_PROPERTIES hp = { D3D12_HEAP_TYPE_UPLOAD };
    D3D12_RESOURCE_DESC   rd = {};
    rd.Dimension        = D3D12_RESOURCE_DIMENSION_BUFFER;
    rd.Width            = instBufSize;
    rd.Height           = 1;
    rd.DepthOrArraySize = 1;
    rd.MipLevels        = 1;
    rd.Format           = DXGI_FORMAT_UNKNOWN;
    rd.SampleDesc.Count = 1;
    rd.Layout           = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;

    ID3D12Resource* instBuf = nullptr;
    if (FAILED(h->deviceData->device->CreateCommittedResource(
            &hp, D3D12_HEAP_FLAG_NONE, &rd,
            D3D12_RESOURCE_STATE_GENERIC_READ,
            nullptr, IID_PPV_ARGS(&instBuf)))) {
        list4->Release(); return;
    }

    D3D12_RANGE readRange = {0, 0};
    D3D12_RAYTRACING_INSTANCE_DESC* mapped = nullptr;
    instBuf->Map(0, &readRange, reinterpret_cast<void**>(&mapped));
    if (mapped) {
        for (size_t i = 0; i < descriptor.instances.size(); ++i) {
            const auto& inst   = descriptor.instances[i];
            auto&       d3dInst = mapped[i];
            std::memcpy(d3dInst.Transform, inst.transform, sizeof(inst.transform));
            d3dInst.InstanceID                          = inst.instanceId  & 0xFFFFFF;
            d3dInst.InstanceMask                        = inst.mask;
            d3dInst.InstanceContributionToHitGroupIndex = inst.hitGroupOffset & 0xFFFFFF;
            d3dInst.Flags = inst.opaque
                ? D3D12_RAYTRACING_INSTANCE_FLAG_FORCE_OPAQUE
                : D3D12_RAYTRACING_INSTANCE_FLAG_NONE;
            if (inst.blas && inst.blas->native) {
                auto* blasH = static_cast<AccelerationStructureHandle*>(inst.blas->native);
                d3dInst.AccelerationStructure = blasH->gpuVA;
            }
        }
        instBuf->Unmap(0, nullptr);
    }
    // Keep alive until GPU completes
    h->stagingResources.push_back(instBuf);

    D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC buildDesc = {};
    buildDesc.DestAccelerationStructureData    = ash->gpuVA;
    buildDesc.ScratchAccelerationStructureData = sbh->resource->GetGPUVirtualAddress();
    buildDesc.Inputs.Type          = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL;
    buildDesc.Inputs.Flags         = mapBuildFlags_CE(descriptor.buildFlags);
    buildDesc.Inputs.NumDescs      = static_cast<UINT>(descriptor.instances.size());
    buildDesc.Inputs.DescsLayout   = D3D12_ELEMENTS_LAYOUT_ARRAY;
    buildDesc.Inputs.InstanceDescs = instBuf->GetGPUVirtualAddress();

    list4->BuildRaytracingAccelerationStructure(&buildDesc, 0, nullptr);

    D3D12_RESOURCE_BARRIER barrier = {};
    barrier.Type          = D3D12_RESOURCE_BARRIER_TYPE_UAV;
    barrier.UAV.pResource = ash->resource;
    list4->ResourceBarrier(1, &barrier);
    recordCompactedSize(list4, ash);

    list4->Release();
}

void CommandEncoder::updateAccelerationStructure(
    std::shared_ptr<AccelerationStructure> src,
    std::shared_ptr<AccelerationStructure> dst,
    std::shared_ptr<Buffer> scratchBuffer)
{
    if (!native || !src || !src->native || !dst || !dst->native ||
        !scratchBuffer || !scratchBuffer->native) return;
    auto* h    = static_cast<CommandEncoderHandle*>(native);
    auto* srch = static_cast<AccelerationStructureHandle*>(src->native);
    auto* dsth = static_cast<AccelerationStructureHandle*>(dst->native);
    auto* sbh  = static_cast<BufferHandle*>(scratchBuffer->native);

    ID3D12GraphicsCommandList4* list4 = nullptr;
    if (FAILED(h->cmdList->QueryInterface(IID_PPV_ARGS(&list4)))) return;

    // Re-use the same type as src. For update, Inputs.Type should match the original build.
    // We use a minimal inputs struct — the driver reuses the existing BVH structure.
    D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC buildDesc = {};
    buildDesc.SourceAccelerationStructureData  = srch->gpuVA;
    buildDesc.DestAccelerationStructureData    = dsth->gpuVA;
    buildDesc.ScratchAccelerationStructureData = sbh->resource->GetGPUVirtualAddress();
    buildDesc.Inputs.Type  = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL;
    buildDesc.Inputs.Flags = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PERFORM_UPDATE;
    // NumDescs/pGeometryDescs left at 0 — driver uses the existing structure's geometry.

    list4->BuildRaytracingAccelerationStructure(&buildDesc, 0, nullptr);

    D3D12_RESOURCE_BARRIER barrier = {};
    barrier.Type          = D3D12_RESOURCE_BARRIER_TYPE_UAV;
    barrier.UAV.pResource = dsth->resource;
    list4->ResourceBarrier(1, &barrier);

    list4->Release();
}

void CommandEncoder::copyAccelerationStructure(
    std::shared_ptr<AccelerationStructure> src,
    std::shared_ptr<AccelerationStructure> dst)
{
    if (!native || !src || !src->native || !dst || !dst->native) return;
    auto* h    = static_cast<CommandEncoderHandle*>(native);
    auto* srch = static_cast<AccelerationStructureHandle*>(src->native);
    auto* dsth = static_cast<AccelerationStructureHandle*>(dst->native);

    ID3D12GraphicsCommandList4* list4 = nullptr;
    if (FAILED(h->cmdList->QueryInterface(IID_PPV_ARGS(&list4)))) return;

    // Compact only into a structure made for it: a compacting copy needs a
    // source built with ALLOW_COMPACTION.
    list4->CopyRaytracingAccelerationStructure(
        dsth->gpuVA, srch->gpuVA,
        dsth->compacted ? D3D12_RAYTRACING_ACCELERATION_STRUCTURE_COPY_MODE_COMPACT
                        : D3D12_RAYTRACING_ACCELERATION_STRUCTURE_COPY_MODE_CLONE);

    list4->Release();
}
