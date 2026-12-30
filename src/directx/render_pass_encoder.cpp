#define NOMINMAX
#include "common.hpp"
#include <campello_gpu/render_pass_encoder.hpp>
#include <campello_gpu/render_pipeline.hpp>
#include <campello_gpu/buffer.hpp>
#include <campello_gpu/constants/index_format.hpp>
#include <campello_gpu/bind_group.hpp>
#include <campello_gpu/texture.hpp>
#include <algorithm>

using namespace systems::leal::campello_gpu;

RenderPassEncoder::RenderPassEncoder(void* pd) : native(pd) {}

RenderPassEncoder::~RenderPassEncoder() {
    if (!native) return;
    delete static_cast<RenderPassEncoderHandle*>(native);
}

void RenderPassEncoder::beginOcclusionQuery(uint32_t queryIndex) {
    if (!native) return;
    auto* h = static_cast<RenderPassEncoderHandle*>(native);
    if (!h->queryHeap) return;
    h->activeQueryIndex = queryIndex;
    h->cmdList->BeginQuery(h->queryHeap, h->queryType, queryIndex);
}

void RenderPassEncoder::draw(uint32_t vertexCount, uint32_t instanceCount,
                             uint32_t firstVertex, uint32_t firstInstance) {
    if (!native) return;
    auto* h = static_cast<RenderPassEncoderHandle*>(native);
    h->cmdList->IASetPrimitiveTopology(h->topology);
    h->cmdList->DrawInstanced(vertexCount, instanceCount, firstVertex, firstInstance);
}

void RenderPassEncoder::drawIndexed(uint32_t indexCount, uint32_t instanceCount,
                                    uint32_t firstVertex, uint32_t baseVertex,
                                    uint32_t firstInstance) {
    if (!native) return;
    auto* h = static_cast<RenderPassEncoderHandle*>(native);
    if (h->hasIBV) h->cmdList->IASetIndexBuffer(&h->ibv);
    h->cmdList->IASetPrimitiveTopology(h->topology);
    h->cmdList->DrawIndexedInstanced(indexCount, instanceCount,
                                      firstVertex, baseVertex, firstInstance);
}

void RenderPassEncoder::drawIndirect(std::shared_ptr<Buffer> indirectBuffer,
                                     uint64_t indirectOffset) {
    if (!native || !indirectBuffer || !indirectBuffer->native) return;
    auto* h  = static_cast<RenderPassEncoderHandle*>(native);
    auto* bh = static_cast<BufferHandle*>(indirectBuffer->native);
    h->deviceData->ensureDrawCommandSignature();
    if (!h->deviceData->drawCmdSig) return;
    h->cmdList->IASetPrimitiveTopology(h->topology);
    h->bufferStates->read(bh, D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT);
    h->cmdList->ExecuteIndirect(h->deviceData->drawCmdSig, 1,
                                 bh->resource, indirectOffset, nullptr, 0);
}

void RenderPassEncoder::drawIndexedIndirect(std::shared_ptr<Buffer> indirectBuffer,
                                            uint64_t indirectOffset) {
    if (!native || !indirectBuffer || !indirectBuffer->native) return;
    auto* h  = static_cast<RenderPassEncoderHandle*>(native);
    auto* bh = static_cast<BufferHandle*>(indirectBuffer->native);
    h->deviceData->ensureDrawIndexedCommandSignature();
    if (!h->deviceData->drawIndexedCmdSig) return;
    if (h->hasIBV) h->cmdList->IASetIndexBuffer(&h->ibv);
    h->cmdList->IASetPrimitiveTopology(h->topology);
    h->bufferStates->read(bh, D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT);
    h->cmdList->ExecuteIndirect(h->deviceData->drawIndexedCmdSig, 1,
                                 bh->resource, indirectOffset, nullptr, 0);
}

void RenderPassEncoder::end() {
    // The command list stays open until CommandEncoder::finish().

    // Transition every offscreen color attachment written by this pass from
    // RENDER_TARGET to a shader-readable state, so a later pass can safely
    // sample it (e.g. the next blur pass, or the final BackdropFilter/
    // ClipRRect/ShaderMask composite draw). See TextureHandle::currentState's
    // doc comment in common.hpp for why this is necessary at all on D3D12.
    if (!native) return;
    auto* h = static_cast<RenderPassEncoderHandle*>(native);

    // Regular (non-MSAA-resolved) color attachments: RENDER_TARGET -> a
    // shader-readable state. Attachments with a resolve target are handled
    // separately below via the RESOLVE_SOURCE/RESOLVE_DEST sequence
    // ResolveSubresource requires, so they're skipped here.
    std::vector<D3D12_RESOURCE_BARRIER> barriers;
    barriers.reserve(h->colorAttachmentTextures.size());
    for (TextureHandle* th : h->colorAttachmentTextures) {
        bool isResolveSource = false;
        for (const auto& rt : h->resolveTargets) {
            if (rt.msaaSource == th) { isResolveSource = true; break; }
        }
        if (isResolveSource) continue;
        // A Surface back buffer is never sampled: it stays a render target
        // until CommandEncoder::finish() returns it to PRESENT.
        if (th->isSurfaceImage) continue;
        if (th->currentState == D3D12_RESOURCE_STATE_RENDER_TARGET) {
            D3D12_RESOURCE_BARRIER barrier = {};
            barrier.Type                   = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
            barrier.Transition.pResource   = th->resource;
            barrier.Transition.StateBefore = D3D12_RESOURCE_STATE_RENDER_TARGET;
            barrier.Transition.StateAfter  = D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE |
                                              D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
            barrier.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
            barriers.push_back(barrier);
            th->currentState = D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE |
                                D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
        }
    }
    // A sampled depth attachment: DEPTH_WRITE -> shader-readable, so a later
    // pass can read it (e.g. a G-buffer's depth). beginRenderPass() returns
    // it to DEPTH_WRITE.
    if (TextureHandle* th = h->sampledDepthTexture) {
        if (th->currentState == D3D12_RESOURCE_STATE_DEPTH_WRITE) {
            D3D12_RESOURCE_BARRIER barrier = {};
            barrier.Type                   = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
            barrier.Transition.pResource   = th->resource;
            barrier.Transition.StateBefore = D3D12_RESOURCE_STATE_DEPTH_WRITE;
            barrier.Transition.StateAfter  = D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE |
                                              D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
            barrier.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
            barriers.push_back(barrier);
            th->currentState = D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE |
                                D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
        }
    }
    if (!barriers.empty())
        h->cmdList->ResourceBarrier(static_cast<UINT>(barriers.size()), barriers.data());

    // MSAA resolve targets, if this pass had any -- mirrors the Vulkan
    // backend's resolveImage handling (commit 2d5732c). ResolveSubresource
    // requires the source in RESOLVE_SOURCE and the destination in
    // RESOLVE_DEST; both end up in the same shader-readable state the plain
    // color-attachment path above uses, so a later pass/download() can
    // treat every offscreen texture the same way regardless of how it got
    // its final content.
    if (!h->resolveTargets.empty()) {
        std::vector<D3D12_RESOURCE_BARRIER> pre;
        pre.reserve(h->resolveTargets.size() * 2);
        for (auto& rt : h->resolveTargets) {
            D3D12_RESOURCE_BARRIER b = {};
            b.Type                   = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
            b.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;

            b.Transition.pResource   = rt.msaaSource->resource;
            b.Transition.StateBefore = rt.msaaSource->currentState;
            b.Transition.StateAfter  = D3D12_RESOURCE_STATE_RESOLVE_SOURCE;
            pre.push_back(b);
            rt.msaaSource->currentState = D3D12_RESOURCE_STATE_RESOLVE_SOURCE;

            b.Transition.pResource   = rt.resolveDest->resource;
            b.Transition.StateBefore = rt.resolveDest->currentState;
            b.Transition.StateAfter  = D3D12_RESOURCE_STATE_RESOLVE_DEST;
            pre.push_back(b);
            rt.resolveDest->currentState = D3D12_RESOURCE_STATE_RESOLVE_DEST;
        }
        h->cmdList->ResourceBarrier(static_cast<UINT>(pre.size()), pre.data());

        for (const auto& rt : h->resolveTargets) {
            h->cmdList->ResolveSubresource(
                rt.resolveDest->resource, 0,
                rt.msaaSource->resource, 0,
                rt.format);
        }

        std::vector<D3D12_RESOURCE_BARRIER> post;
        post.reserve(h->resolveTargets.size() * 2);
        for (auto& rt : h->resolveTargets) {
            D3D12_RESOURCE_BARRIER b = {};
            b.Type                   = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
            b.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;

            b.Transition.pResource   = rt.msaaSource->resource;
            b.Transition.StateBefore = D3D12_RESOURCE_STATE_RESOLVE_SOURCE;
            b.Transition.StateAfter  = D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE |
                                        D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
            post.push_back(b);
            rt.msaaSource->currentState = D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE |
                                           D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;

            b.Transition.pResource   = rt.resolveDest->resource;
            b.Transition.StateBefore = D3D12_RESOURCE_STATE_RESOLVE_DEST;
            b.Transition.StateAfter  = D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE |
                                        D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
            post.push_back(b);
            rt.resolveDest->currentState = D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE |
                                            D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
        }
        h->cmdList->ResourceBarrier(static_cast<UINT>(post.size()), post.data());
    }
}

void RenderPassEncoder::endOcclusionQuery() {
    if (!native) return;
    auto* h = static_cast<RenderPassEncoderHandle*>(native);
    if (!h->queryHeap) return;
    h->cmdList->EndQuery(h->queryHeap, h->queryType, h->activeQueryIndex);
}

void RenderPassEncoder::setIndexBuffer(const std::shared_ptr<Buffer>& buffer,
                                       IndexFormat indexFormat,
                                       uint64_t offset, int64_t size) {
    if (!native || !buffer || !buffer->native) return;
    auto* h  = static_cast<RenderPassEncoderHandle*>(native);
    auto* bh = static_cast<BufferHandle*>(buffer->native);

    DXGI_FORMAT fmt = (indexFormat == IndexFormat::uint16)
        ? DXGI_FORMAT_R16_UINT : DXGI_FORMAT_R32_UINT;
    UINT byteSize = (size < 0)
        ? static_cast<UINT>(bh->size - offset)
        : static_cast<UINT>(size);

    h->bufferStates->read(bh, D3D12_RESOURCE_STATE_INDEX_BUFFER);
    h->ibv.BufferLocation = bh->resource->GetGPUVirtualAddress() + offset;
    h->ibv.SizeInBytes    = byteSize;
    h->ibv.Format         = fmt;
    h->hasIBV             = true;
    h->cmdList->IASetIndexBuffer(&h->ibv);
}

void RenderPassEncoder::setPushConstants(ShaderStage, uint32_t, uint32_t, const void*) {
    // No-op — not yet wired to D3D12 root constants (its equivalent
    // concept). Nothing in this codebase calls setPushConstants() on the
    // D3D12 backend today; add a real SetGraphicsRoot32BitConstants()
    // implementation here if/when a D3D12 caller needs it.
}

void RenderPassEncoder::setPipeline(const std::shared_ptr<RenderPipeline>& pipeline) {
    if (!native || !pipeline || !pipeline->native) return;
    auto* h   = static_cast<RenderPassEncoderHandle*>(native);
    auto* rph = static_cast<RenderPipelineHandle*>(pipeline->native);
    h->topology       = rph->topology;
    h->vertexStrides  = rph->vertexStrides;
    h->groupParams    = rph->groupParams;
    h->cmdList->SetPipelineState(rph->pso);
    h->cmdList->SetGraphicsRootSignature(rph->rootSignature);
    h->hasRootSignature = true;
}

void RenderPassEncoder::setScissorRect(float x, float y, float width, float height) {
    if (!native) return;
    auto* h = static_cast<RenderPassEncoderHandle*>(native);
    D3D12_RECT r;
    r.left   = static_cast<LONG>(x);
    r.top    = static_cast<LONG>(y);
    r.right  = static_cast<LONG>(x + width);
    r.bottom = static_cast<LONG>(y + height);
    h->cmdList->RSSetScissorRects(1, &r);
}

void RenderPassEncoder::setStencilReference(uint32_t reference) {
    if (!native) return;
    auto* h = static_cast<RenderPassEncoderHandle*>(native);
    h->cmdList->OMSetStencilRef(reference);
}

void RenderPassEncoder::setVertexBuffer(uint32_t slot, const std::shared_ptr<Buffer>& buffer,
                                        uint64_t offset, int64_t size) {
    if (!native || !buffer || !buffer->native) return;
    auto* h  = static_cast<RenderPassEncoderHandle*>(native);
    auto* bh = static_cast<BufferHandle*>(buffer->native);

    UINT byteSize = (size < 0)
        ? static_cast<UINT>(bh->size - offset)
        : static_cast<UINT>(size);

    UINT stride = (slot < h->vertexStrides.size()) ? h->vertexStrides[slot] : 0;

    h->bufferStates->read(bh, D3D12_RESOURCE_STATE_VERTEX_AND_CONSTANT_BUFFER);
    D3D12_VERTEX_BUFFER_VIEW vbv;
    vbv.BufferLocation = bh->resource->GetGPUVirtualAddress() + offset;
    vbv.SizeInBytes    = byteSize;
    vbv.StrideInBytes  = stride;
    h->cmdList->IASetVertexBuffers(slot, 1, &vbv);
}

void RenderPassEncoder::setViewport(float x, float y, float width, float height,
                                    float minDepth, float maxDepth) {
    if (!native) return;
    auto* h = static_cast<RenderPassEncoderHandle*>(native);
    D3D12_VIEWPORT vp;
    vp.TopLeftX = x;
    vp.TopLeftY = y;
    vp.Width    = width;
    vp.Height   = height;
    vp.MinDepth = minDepth;
    vp.MaxDepth = maxDepth;
    h->cmdList->RSSetViewports(1, &vp);
}

void RenderPassEncoder::setBindGroup(uint32_t index, const std::shared_ptr<BindGroup>& bindGroup,
                                     const std::vector<uint32_t>& dynamicOffsets,
                                     uint64_t dynamicOffsetsStart,
                                     uint64_t dynamicOffsetsLength) {
    if (!native) return;
    if (!bindGroup) return;
    auto* h   = static_cast<RenderPassEncoderHandle*>(native);
    if (!h->cmdList) return;
    // SetGraphicsRootDescriptorTable() is undefined behavior before any
    // SetGraphicsRootSignature() call on this command list -- see
    // RenderPassEncoderHandle::hasRootSignature's doc comment.
    if (!h->hasRootSignature) return;
    if (!bindGroup->native) return;
    auto* bgh = static_cast<BindGroupHandle*>(bindGroup->native);

    // Render targets read by this group that are still writable (sampled
    // before any pass rendered into them, or a sampled depth texture):
    // shader-readable first. This pass's own attachments are left alone.
    std::vector<D3D12_RESOURCE_BARRIER> barriers;
    for (const auto& weak : bgh->textures) {
        auto texture = weak.lock();
        if (!texture || !texture->native) continue;
        auto* th = static_cast<TextureHandle*>(texture->native);
        if (th->currentState != D3D12_RESOURCE_STATE_RENDER_TARGET &&
            th->currentState != D3D12_RESOURCE_STATE_DEPTH_WRITE) continue;
        if (th == h->sampledDepthTexture ||
            std::find(h->colorAttachmentTextures.begin(), h->colorAttachmentTextures.end(), th) !=
                h->colorAttachmentTextures.end()) continue;
        D3D12_RESOURCE_BARRIER barrier = {};
        barrier.Type                   = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
        barrier.Transition.pResource   = th->resource;
        barrier.Transition.StateBefore = th->currentState;
        barrier.Transition.StateAfter  = D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE |
                                          D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
        barrier.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
        barriers.push_back(barrier);
        th->currentState = D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE |
                            D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
    }
    if (!barriers.empty())
        h->cmdList->ResourceBarrier(static_cast<UINT>(barriers.size()), barriers.data());

    // Bind group `index`'s root parameters (see BindGroupRootParams).
    const auto params = rootParamsFor(h->groupParams, index);
    if (bgh->gpuHandle.ptr != 0 && params[0] >= 0)
        h->cmdList->SetGraphicsRootDescriptorTable(static_cast<UINT>(params[0]), bgh->gpuHandle);
    if (bgh->samplerHandle.ptr != 0 && params[1] >= 0)
        h->cmdList->SetGraphicsRootDescriptorTable(static_cast<UINT>(params[1]), bgh->samplerHandle);
}
