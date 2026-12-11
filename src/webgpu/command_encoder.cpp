#include <campello_gpu/command_encoder.hpp>
#include <algorithm>
#include <campello_gpu/command_buffer.hpp>
#include <campello_gpu/buffer.hpp>
#include <campello_gpu/texture.hpp>
#include <campello_gpu/query_set.hpp>
#include <campello_gpu/render_pass_encoder.hpp>
#include <campello_gpu/compute_pass_encoder.hpp>
#include <campello_gpu/ray_tracing_pass_encoder.hpp>
#include <campello_gpu/acceleration_structure.hpp>
#include "common.hpp"
#include "command_encoder_handle.hpp"
#include "command_buffer_handle.hpp"
#include "render_pass_encoder_handle.hpp"
#include "compute_pass_encoder_handle.hpp"
#include "buffer_handle.hpp"
#include "texture_handle.hpp"
#include "query_set_handle.hpp"
#include "rt/rt_internal.hpp"

using namespace systems::leal::campello_gpu;

// The timestamp-writes struct type shared by render and compute passes; named
// via decltype because webgpu.h revisions renamed it (RenderPass/ComputePass
// TimestampWrites -> PassTimestampWrites).
using RenderPassTimestampWritesT =
    std::remove_cv_t<std::remove_pointer_t<decltype(WGPURenderPassDescriptor::timestampWrites)>>;
using ComputePassTimestampWritesT =
    std::remove_cv_t<std::remove_pointer_t<decltype(WGPUComputePassDescriptor::timestampWrites)>>;

// Reserves a begin/end timestamp pair for a pass the backend times itself.
// Returns false when timing is unavailable (no "timestamp-query" feature, or
// the per-encoder budget is used up); the pass is then simply not timed.
template <typename TimestampWrites>
static bool allocatePassTimestamps(CommandEncoderHandle* handle, bool isCompute, TimestampWrites& tw,
                                   bool isRayTracing = false) {
    auto* deviceData = handle->deviceData;
    if (!deviceData || !deviceData->timestampQueryEnabled) return false;
    if (handle->timedPasses.size() >= kMaxTimedPassesPerEncoder) return false;

    if (!handle->timestampQuerySet) {
        WGPUQuerySetDescriptor qsDesc{};
        qsDesc.type = WGPUQueryType_Timestamp;
        qsDesc.count = kMaxTimedPassesPerEncoder * 2;
        handle->timestampQuerySet = wgpuDeviceCreateQuerySet(deviceData->device, &qsDesc);
        if (!handle->timestampQuerySet) return false;
    }

    PassTimestampSlot slot;
    slot.isCompute = isCompute;
    slot.isRayTracing = isRayTracing;
    slot.beginIndex = handle->nextTimestampIndex;
    slot.endIndex = handle->nextTimestampIndex + 1;
    handle->nextTimestampIndex += 2;
    handle->timedPasses.push_back(slot);

    tw.querySet = handle->timestampQuerySet;
    tw.beginningOfPassWriteIndex = slot.beginIndex;
    tw.endOfPassWriteIndex = slot.endIndex;
    return true;
}

WGPUComputePassEncoder systems::leal::campello_gpu::beginTimedComputePass(CommandEncoderHandle* handle,
                                                                          const char* label, bool rayTracing) {
    WGPUComputePassDescriptor desc{};
    desc.label = toStringView(label);
    ComputePassTimestampWritesT timestampWrites{};
    if (allocatePassTimestamps(handle, /*isCompute=*/!rayTracing, timestampWrites, rayTracing)) {
        desc.timestampWrites = &timestampWrites;
    }
    return wgpuCommandEncoderBeginComputePass(handle->encoder, &desc);
}

CommandEncoder::CommandEncoder(void* pd) {
    native = pd;
}

CommandEncoder::~CommandEncoder() {
    auto* handle = static_cast<CommandEncoderHandle*>(native);
    if (handle->encoder) {
        wgpuCommandEncoderRelease(handle->encoder);
    }
    if (handle->timestampQuerySet) {
        wgpuQuerySetRelease(handle->timestampQuerySet);
    }
    delete handle;
}

std::shared_ptr<ComputePassEncoder> CommandEncoder::beginComputePass() {
    auto* handle = static_cast<CommandEncoderHandle*>(native);

    WGPUComputePassDescriptor desc{};
    ComputePassTimestampWritesT timestampWrites{};
    if (allocatePassTimestamps(handle, /*isCompute=*/true, timestampWrites)) {
        desc.timestampWrites = &timestampWrites;
    }
    WGPUComputePassEncoder encoder = wgpuCommandEncoderBeginComputePass(handle->encoder, &desc);
    if (!encoder) return nullptr;

    auto* passHandle = new ComputePassEncoderHandle();
    passHandle->encoder = encoder;
    passHandle->deviceData = handle->deviceData;

    if (handle->deviceData) {
        handle->deviceData->computePasses++;
    }

    return std::shared_ptr<ComputePassEncoder>(new ComputePassEncoder(passHandle));
}

std::shared_ptr<RenderPassEncoder> CommandEncoder::beginRenderPass(const BeginRenderPassDescriptor& descriptor) {
    auto* handle = static_cast<CommandEncoderHandle*>(native);

    std::vector<WGPURenderPassColorAttachment> colorAttachments;
    colorAttachments.reserve(descriptor.colorAttachments.size());

    for (const auto& ca : descriptor.colorAttachments) {
        WGPURenderPassColorAttachment wgpuCa{};
        wgpuCa.view = static_cast<TextureViewHandle*>(ca.view->native)->view;
        wgpuCa.depthSlice = WGPU_DEPTH_SLICE_UNDEFINED;  // required for non-3D attachments
        wgpuCa.loadOp = toWGPULoadOp(ca.loadOp);
        wgpuCa.storeOp = toWGPUStoreOp(ca.storeOp);
        wgpuCa.clearValue.r = ca.clearValue[0];
        wgpuCa.clearValue.g = ca.clearValue[1];
        wgpuCa.clearValue.b = ca.clearValue[2];
        wgpuCa.clearValue.a = ca.clearValue[3];
        if (ca.resolveTarget) {
            wgpuCa.resolveTarget = static_cast<TextureViewHandle*>(ca.resolveTarget->native)->view;
        }
        colorAttachments.push_back(wgpuCa);
    }

    WGPURenderPassDescriptor desc{};
    desc.colorAttachmentCount = colorAttachments.size();
    desc.colorAttachments = colorAttachments.data();

    std::unique_ptr<WGPURenderPassDepthStencilAttachment> dsAttachment;
    if (descriptor.depthStencilAttachment) {
        const auto& dsa = *descriptor.depthStencilAttachment;
        auto* viewHandle = static_cast<TextureViewHandle*>(dsa.view->native);
        dsAttachment = std::make_unique<WGPURenderPassDepthStencilAttachment>();
        *dsAttachment = WGPURenderPassDepthStencilAttachment{};
        dsAttachment->view = viewHandle->view;

        // WebGPU requires load/store ops to be *undefined* for an aspect the
        // format doesn't have, and for a read-only aspect. The format is
        // unknown only for views wrapped with TextureView::fromNative(); pass
        // the caller's ops through unchanged then.
        bool formatKnown = viewHandle->format != WGPUTextureFormat_Undefined;
        bool useDepthOps = !dsa.depthReadOnly && (!formatKnown || formatHasDepth(viewHandle->format));
        bool useStencilOps = !dsa.stencilReadOnly && (!formatKnown || formatHasStencil(viewHandle->format));

        dsAttachment->depthLoadOp = useDepthOps ? toWGPULoadOp(dsa.depthLoadOp) : WGPULoadOp_Undefined;
        dsAttachment->depthStoreOp = useDepthOps ? toWGPUStoreOp(dsa.depthStoreOp) : WGPUStoreOp_Undefined;
        dsAttachment->depthClearValue = dsa.depthClearValue;
        dsAttachment->depthReadOnly = dsa.depthReadOnly;
        dsAttachment->stencilLoadOp = useStencilOps ? toWGPULoadOp(dsa.stencilLoadOp) : WGPULoadOp_Undefined;
        dsAttachment->stencilStoreOp = useStencilOps ? toWGPUStoreOp(dsa.stencilStoreOp) : WGPUStoreOp_Undefined;
        dsAttachment->stencilClearValue = dsa.stencilClearValue;
        dsAttachment->stencilReadOnly = dsa.stencilReadOnly;
        desc.depthStencilAttachment = dsAttachment.get();
    }

    if (descriptor.occlusionQuerySet) {
        desc.occlusionQuerySet = static_cast<QuerySetHandle*>(descriptor.occlusionQuerySet->native)->querySet;
    }

    // A pass takes a single timestampWrites: the caller's own query set wins;
    // otherwise the backend times the pass for getGPUExecutionTime() and
    // Device::getPassPerformanceStats().
    RenderPassTimestampWritesT timestampWrites{};
    if (!descriptor.timestampWrites.empty() && descriptor.timestampWrites[0].querySet) {
        const auto& tw = descriptor.timestampWrites[0];
        timestampWrites.querySet = static_cast<QuerySetHandle*>(tw.querySet->native)->querySet;
        timestampWrites.beginningOfPassWriteIndex = tw.beginningOfPassWriteIndex;
        timestampWrites.endOfPassWriteIndex = tw.endOfPassWriteIndex;
        desc.timestampWrites = &timestampWrites;
    } else if (allocatePassTimestamps(handle, /*isCompute=*/false, timestampWrites)) {
        desc.timestampWrites = &timestampWrites;
    }

    WGPURenderPassEncoder encoder = wgpuCommandEncoderBeginRenderPass(handle->encoder, &desc);
    if (!encoder) return nullptr;

    auto* passHandle = new RenderPassEncoderHandle();
    passHandle->encoder = encoder;
    passHandle->deviceData = handle->deviceData;
    passHandle->pushConstants = handle->pushConstants;

    if (handle->deviceData) {
        handle->deviceData->renderPasses++;
    }

    return std::shared_ptr<RenderPassEncoder>(new RenderPassEncoder(passHandle));
}

void CommandEncoder::clearBuffer(std::shared_ptr<Buffer> buffer, uint64_t offset, uint64_t size) {
    auto* handle = static_cast<CommandEncoderHandle*>(native);
    auto* bufHandle = static_cast<BufferHandle*>(buffer->native);
    wgpuCommandEncoderClearBuffer(handle->encoder, bufHandle->buffer, offset, size);
}

void CommandEncoder::copyBufferToBuffer(std::shared_ptr<Buffer> source, uint64_t sourceOffset,
                                        std::shared_ptr<Buffer> destination, uint64_t destinationOffset,
                                        uint64_t size) {
    auto* handle = static_cast<CommandEncoderHandle*>(native);
    auto* srcHandle = static_cast<BufferHandle*>(source->native);
    auto* dstHandle = static_cast<BufferHandle*>(destination->native);
    wgpuCommandEncoderCopyBufferToBuffer(handle->encoder, srcHandle->buffer, sourceOffset,
                                         dstHandle->buffer, destinationOffset, size);
    if (handle->deviceData) {
        handle->deviceData->copies++;
    }
}

void CommandEncoder::copyBufferToTexture(std::shared_ptr<Buffer> source, uint64_t sourceOffset,
                                         uint64_t bytesPerRow, std::shared_ptr<Texture> destination,
                                         uint32_t mipLevel, uint32_t arrayLayer) {
    auto* handle = static_cast<CommandEncoderHandle*>(native);
    auto* srcHandle = static_cast<BufferHandle*>(source->native);
    auto* dstHandle = static_cast<TextureHandle*>(destination->native);

    uint32_t mipW = std::max(1u, dstHandle->width >> mipLevel);
    uint32_t mipH = std::max(1u, dstHandle->height >> mipLevel);
    uint32_t rows = mipH;
    // Block-compressed formats copy whole blocks: the copy covers the mip's
    // physical size (rounded up to the block, so a 2x2 or 1x1 mip of a 4x4
    // format copies one block) and rowsPerImage counts block rows. WebGPU
    // rejects a smaller copy size.
    if (isCompressedFormat(dstHandle->pixelFormat)) {
        const auto block = getPixelFormatBlockDimensions(dstHandle->pixelFormat);
        rows = (mipH + block.height - 1) / block.height;
        mipW = (mipW + block.width - 1) / block.width * block.width;
        mipH = rows * block.height;
    }

    WGPUTexelCopyBufferInfo srcInfo{};
    srcInfo.buffer = srcHandle->buffer;
    srcInfo.layout.offset = sourceOffset;
    srcInfo.layout.bytesPerRow = bytesPerRow;
    srcInfo.layout.rowsPerImage = rows;

    WGPUTexelCopyTextureInfo dstInfo{};
    dstInfo.texture = dstHandle->texture;
    dstInfo.mipLevel = mipLevel;
    dstInfo.origin = { 0, 0, arrayLayer };
    dstInfo.aspect = WGPUTextureAspect_All;

    WGPUExtent3D extent{};
    extent.width = mipW;
    extent.height = mipH;
    extent.depthOrArrayLayers = 1;

    wgpuCommandEncoderCopyBufferToTexture(handle->encoder, &srcInfo, &dstInfo, &extent);
    if (handle->deviceData) {
        handle->deviceData->copies++;
    }
}

void CommandEncoder::copyBufferToTextureRegion(std::shared_ptr<Buffer> source, uint64_t sourceOffset,
                                               uint64_t bytesPerRow, std::shared_ptr<Texture> destination,
                                               uint32_t mipLevel, uint32_t arrayLayer, uint32_t x, uint32_t y,
                                               uint32_t width, uint32_t height) {
    if (!source || !destination || width == 0 || height == 0 || bytesPerRow == 0) return;
    auto* handle = static_cast<CommandEncoderHandle*>(native);
    auto* srcHandle = static_cast<BufferHandle*>(source->native);
    auto* dstHandle = static_cast<TextureHandle*>(destination->native);

    WGPUTexelCopyBufferInfo srcInfo{};
    srcInfo.buffer = srcHandle->buffer;
    srcInfo.layout.offset = sourceOffset;
    srcInfo.layout.bytesPerRow = static_cast<uint32_t>(bytesPerRow);
    srcInfo.layout.rowsPerImage = height;

    WGPUTexelCopyTextureInfo dstInfo{};
    dstInfo.texture = dstHandle->texture;
    dstInfo.mipLevel = mipLevel;
    dstInfo.origin = { x, y, arrayLayer };
    dstInfo.aspect = WGPUTextureAspect_All;

    WGPUExtent3D extent{};
    extent.width = width;
    extent.height = height;
    extent.depthOrArrayLayers = 1;

    wgpuCommandEncoderCopyBufferToTexture(handle->encoder, &srcInfo, &dstInfo, &extent);
    if (handle->deviceData) {
        handle->deviceData->copies++;
    }
}

void CommandEncoder::copyTextureToBuffer(std::shared_ptr<Texture> source, uint32_t mipLevel,
                                         uint32_t arrayLayer, std::shared_ptr<Buffer> destination,
                                         uint64_t destinationOffset, uint64_t bytesPerRow) {
    auto* handle = static_cast<CommandEncoderHandle*>(native);
    auto* srcHandle = static_cast<TextureHandle*>(source->native);
    auto* dstHandle = static_cast<BufferHandle*>(destination->native);

    // Whole blocks for a compressed format (WebGPU rejects a copy of a mip
    // smaller than a block at its own size); rowsPerImage in rows of blocks.
    const bool compressed = isCompressedFormat(srcHandle->pixelFormat);
    const auto blockDim = compressed ? getPixelFormatBlockDimensions(srcHandle->pixelFormat)
                                     : PixelFormatBlockDimensions{1, 1};
    const uint32_t blocksX = (std::max(1u, srcHandle->width >> mipLevel) + blockDim.width - 1) / blockDim.width;
    const uint32_t blocksY = (std::max(1u, srcHandle->height >> mipLevel) + blockDim.height - 1) / blockDim.height;
    const uint32_t mipW = blocksX * blockDim.width;
    const uint32_t mipH = blocksY * blockDim.height;

    WGPUTexelCopyTextureInfo srcInfo{};
    srcInfo.texture = srcHandle->texture;
    srcInfo.mipLevel = mipLevel;
    srcInfo.origin = { 0, 0, arrayLayer };
    srcInfo.aspect = WGPUTextureAspect_All;

    WGPUTexelCopyBufferInfo dstInfo{};
    dstInfo.buffer = dstHandle->buffer;
    dstInfo.layout.offset = destinationOffset;
    dstInfo.layout.bytesPerRow = bytesPerRow;
    dstInfo.layout.rowsPerImage = blocksY;

    WGPUExtent3D extent{};
    extent.width = mipW;
    extent.height = mipH;
    extent.depthOrArrayLayers = 1;

    wgpuCommandEncoderCopyTextureToBuffer(handle->encoder, &srcInfo, &dstInfo, &extent);
    if (handle->deviceData) {
        handle->deviceData->copies++;
    }
}

void CommandEncoder::copyTextureToTexture(std::shared_ptr<Texture> source, uint32_t srcMipLevel,
                                          const Offset3D& sourceOffset, std::shared_ptr<Texture> destination,
                                          uint32_t dstMipLevel, const Offset3D& destinationOffset,
                                          const Extent3D& extent) {
    auto* handle = static_cast<CommandEncoderHandle*>(native);
    auto* srcHandle = static_cast<TextureHandle*>(source->native);
    auto* dstHandle = static_cast<TextureHandle*>(destination->native);

    WGPUTexelCopyTextureInfo srcInfo{};
    srcInfo.texture = srcHandle->texture;
    srcInfo.mipLevel = srcMipLevel;
    srcInfo.origin = { static_cast<uint32_t>(sourceOffset.x), static_cast<uint32_t>(sourceOffset.y), static_cast<uint32_t>(sourceOffset.z) };
    srcInfo.aspect = WGPUTextureAspect_All;

    WGPUTexelCopyTextureInfo dstInfo{};
    dstInfo.texture = dstHandle->texture;
    dstInfo.mipLevel = dstMipLevel;
    dstInfo.origin = { static_cast<uint32_t>(destinationOffset.x), static_cast<uint32_t>(destinationOffset.y), static_cast<uint32_t>(destinationOffset.z) };
    dstInfo.aspect = WGPUTextureAspect_All;

    WGPUExtent3D ext{};
    ext.width = extent.width;
    ext.height = extent.height;
    ext.depthOrArrayLayers = extent.depth;

    wgpuCommandEncoderCopyTextureToTexture(handle->encoder, &srcInfo, &dstInfo, &ext);
    if (handle->deviceData) {
        handle->deviceData->copies++;
    }
}

static bool isFilterableColorFormat(PixelFormat format) {
    switch (format) {
        case PixelFormat::r8unorm:
        case PixelFormat::r8snorm:
        case PixelFormat::rg8unorm:
        case PixelFormat::rg8snorm:
        case PixelFormat::rgba8unorm:
        case PixelFormat::rgba8unorm_srgb:
        case PixelFormat::rgba8snorm:
        case PixelFormat::bgra8unorm:
        case PixelFormat::bgra8unorm_srgb:
        case PixelFormat::r16float:
        case PixelFormat::rg16float:
        case PixelFormat::rgba16float:
        case PixelFormat::r32float:
        case PixelFormat::rgb10a2unorm:
        case PixelFormat::rg11b10ufloat:
        case PixelFormat::rgb9e5ufloat:
            return true;
        default:
            return false;
    }
}

static void releaseMipmapGenResources(MipmapGenResources& res) {
    if (res.sampler) { wgpuSamplerRelease(res.sampler); res.sampler = nullptr; }
    if (res.pipelineLayout) { wgpuPipelineLayoutRelease(res.pipelineLayout); res.pipelineLayout = nullptr; }
    if (res.bgl) { wgpuBindGroupLayoutRelease(res.bgl); res.bgl = nullptr; }
    if (res.fsModule) { wgpuShaderModuleRelease(res.fsModule); res.fsModule = nullptr; }
    if (res.vsModule) { wgpuShaderModuleRelease(res.vsModule); res.vsModule = nullptr; }
}

static bool initMipmapGenResources(WebGPUDeviceData* deviceData) {
    if (deviceData->mipmapGen.vsModule && deviceData->mipmapGen.fsModule &&
        deviceData->mipmapGen.bgl && deviceData->mipmapGen.pipelineLayout &&
        deviceData->mipmapGen.sampler) {
        return true;
    }

    // Clean up any partial state from a previous failed attempt
    releaseMipmapGenResources(deviceData->mipmapGen);

    const char* vsCode = R"(
        @vertex
        fn vs_main(@builtin(vertex_index) vertexIndex: u32) -> @builtin(position) vec4f {
            var pos = array<vec2f, 3>(
                vec2f(-1.0, -1.0),
                vec2f( 3.0, -1.0),
                vec2f(-1.0,  3.0)
            );
            return vec4f(pos[vertexIndex], 0.0, 1.0);
        }
    )";

    const char* fsCode = R"(
        @group(0) @binding(0) var srcTexture: texture_2d<f32>;
        @group(0) @binding(1) var srcSampler: sampler;

        @fragment
        fn fs_main(@builtin(position) fragCoord: vec4f) -> @location(0) vec4f {
            let srcSize = vec2f(textureDimensions(srcTexture, 0));
            let uv = fragCoord.xy / (srcSize * 0.5);
            return textureSample(srcTexture, srcSampler, uv);
        }
    )";

    deviceData->mipmapGen.vsModule = createWGSLShaderModule(deviceData->device, vsCode);
    deviceData->mipmapGen.fsModule = createWGSLShaderModule(deviceData->device, fsCode);
    if (!deviceData->mipmapGen.vsModule || !deviceData->mipmapGen.fsModule) {
        releaseMipmapGenResources(deviceData->mipmapGen);
        return false;
    }

    WGPUBindGroupLayoutEntry bglEntries[2] = {};
    bglEntries[0].binding = 0;
    bglEntries[0].visibility = WGPUShaderStage_Fragment;
    bglEntries[0].texture.sampleType = WGPUTextureSampleType_Float;
    bglEntries[0].texture.viewDimension = WGPUTextureViewDimension_2D;
    bglEntries[1].binding = 1;
    bglEntries[1].visibility = WGPUShaderStage_Fragment;
    bglEntries[1].sampler.type = WGPUSamplerBindingType_Filtering;

    WGPUBindGroupLayoutDescriptor bglDesc{};
    bglDesc.entryCount = 2;
    bglDesc.entries = bglEntries;
    deviceData->mipmapGen.bgl = wgpuDeviceCreateBindGroupLayout(deviceData->device, &bglDesc);
    if (!deviceData->mipmapGen.bgl) {
        releaseMipmapGenResources(deviceData->mipmapGen);
        return false;
    }

    WGPUPipelineLayoutDescriptor plDesc{};
    plDesc.bindGroupLayoutCount = 1;
    plDesc.bindGroupLayouts = &deviceData->mipmapGen.bgl;
    deviceData->mipmapGen.pipelineLayout = wgpuDeviceCreatePipelineLayout(deviceData->device, &plDesc);
    if (!deviceData->mipmapGen.pipelineLayout) {
        releaseMipmapGenResources(deviceData->mipmapGen);
        return false;
    }

    WGPUSamplerDescriptor samplerDesc{};
    samplerDesc.minFilter = WGPUFilterMode_Linear;
    samplerDesc.magFilter = WGPUFilterMode_Linear;
    samplerDesc.mipmapFilter = WGPUMipmapFilterMode_Linear;
    samplerDesc.addressModeU = WGPUAddressMode_ClampToEdge;
    samplerDesc.addressModeV = WGPUAddressMode_ClampToEdge;
    samplerDesc.addressModeW = WGPUAddressMode_ClampToEdge;
    samplerDesc.lodMinClamp = 0.0f;
    samplerDesc.lodMaxClamp = 32.0f;
    samplerDesc.maxAnisotropy = 1;  // 0 is invalid
    deviceData->mipmapGen.sampler = wgpuDeviceCreateSampler(deviceData->device, &samplerDesc);
    if (!deviceData->mipmapGen.sampler) {
        releaseMipmapGenResources(deviceData->mipmapGen);
        return false;
    }

    return true;
}

bool CommandEncoder::generateMipmaps(std::shared_ptr<Texture> texture) {
    auto* handle = static_cast<CommandEncoderHandle*>(native);
    auto* texHandle = static_cast<TextureHandle*>(texture->native);
    if (!handle->deviceData || !texHandle->texture) return false;

    // 2D textures (arrays too), cubes and cube arrays: each layer (a cube's
    // faces) is downsampled on its own, through 2D views of it.
    if (texHandle->mipLevels <= 1) return false;
    const TextureType type = texHandle->textureType;
    if (type != TextureType::tt2d && type != TextureType::ttCube && type != TextureType::ttCubeArray) return false;
    const uint32_t layers = std::max(texHandle->arrayLayers, 1u);

    // Must have both render target and texture binding usage
    bool hasRenderTarget = (static_cast<uint32_t>(texHandle->usage) & static_cast<uint32_t>(TextureUsage::renderTarget)) != 0;
    bool hasTextureBinding = (static_cast<uint32_t>(texHandle->usage) & static_cast<uint32_t>(TextureUsage::textureBinding)) != 0;
    if (!hasRenderTarget || !hasTextureBinding) return false;

    // Must be a filterable color format
    if (!isFilterableColorFormat(texHandle->pixelFormat)) return false;

    auto* deviceData = handle->deviceData;
    if (!initMipmapGenResources(deviceData)) return false;

    WGPUTextureFormat wgpuFormat = toWGPUTextureFormat(texHandle->pixelFormat);

    // Create render pipeline for this specific format
    WGPUVertexState vertexState{};
    vertexState.module = deviceData->mipmapGen.vsModule;
    vertexState.entryPoint = toStringView("vs_main");

    WGPUFragmentState fragmentState{};
    fragmentState.module = deviceData->mipmapGen.fsModule;
    fragmentState.entryPoint = toStringView("fs_main");
    fragmentState.targetCount = 1;
    WGPUColorTargetState colorTarget{};
    colorTarget.format = wgpuFormat;
    colorTarget.writeMask = WGPUColorWriteMask_All;
    fragmentState.targets = &colorTarget;

    WGPURenderPipelineDescriptor pipelineDesc{};
    pipelineDesc.layout = deviceData->mipmapGen.pipelineLayout;
    pipelineDesc.vertex = vertexState;
    pipelineDesc.fragment = &fragmentState;
    pipelineDesc.primitive.topology = WGPUPrimitiveTopology_TriangleList;
    // Zero-initialised structs aren't spec defaults in webgpu.h: a sample
    // count of 0 is invalid.
    pipelineDesc.multisample.count = 1;
    pipelineDesc.multisample.mask = 0xFFFFFFFF;

    WGPURenderPipeline pipeline = wgpuDeviceCreateRenderPipeline(deviceData->device, &pipelineDesc);
    if (!pipeline) return false;
    deviceData->renderPipelineCount++;

    bool anyMipGenerated = false;

    for (uint32_t layer = 0; layer < layers; layer++)
    for (uint32_t mip = 1; mip < texHandle->mipLevels; mip++) {
        uint32_t srcMip = mip - 1;

        // Create view for destination mip level (render attachment)
        WGPUTextureViewDescriptor dstViewDesc{};
        dstViewDesc.format = wgpuFormat;
        dstViewDesc.dimension = WGPUTextureViewDimension_2D;
        dstViewDesc.baseMipLevel = mip;
        dstViewDesc.mipLevelCount = 1;
        dstViewDesc.baseArrayLayer = layer;
        dstViewDesc.arrayLayerCount = 1;
        dstViewDesc.aspect = WGPUTextureAspect_All;
        WGPUTextureView dstView = wgpuTextureCreateView(texHandle->texture, &dstViewDesc);
        if (!dstView) continue;

        // Create view for source mip level (sampled)
        WGPUTextureViewDescriptor srcViewDesc{};
        srcViewDesc.format = wgpuFormat;
        srcViewDesc.dimension = WGPUTextureViewDimension_2D;
        srcViewDesc.baseMipLevel = srcMip;
        srcViewDesc.mipLevelCount = 1;
        srcViewDesc.baseArrayLayer = layer;
        srcViewDesc.arrayLayerCount = 1;
        srcViewDesc.aspect = WGPUTextureAspect_All;
        WGPUTextureView srcView = wgpuTextureCreateView(texHandle->texture, &srcViewDesc);
        if (!srcView) {
            wgpuTextureViewRelease(dstView);
            continue;
        }

        // Create bind group for this pass
        WGPUBindGroupEntry bgEntries[2] = {};
        bgEntries[0].binding = 0;
        bgEntries[0].textureView = srcView;
        bgEntries[1].binding = 1;
        bgEntries[1].sampler = deviceData->mipmapGen.sampler;

        WGPUBindGroupDescriptor bgDesc{};
        bgDesc.layout = deviceData->mipmapGen.bgl;
        bgDesc.entryCount = 2;
        bgDesc.entries = bgEntries;
        WGPUBindGroup bindGroup = wgpuDeviceCreateBindGroup(deviceData->device, &bgDesc);

        WGPURenderPassColorAttachment colorAttach{};
        colorAttach.view = dstView;
        colorAttach.depthSlice = WGPU_DEPTH_SLICE_UNDEFINED;
        colorAttach.loadOp = WGPULoadOp_Clear;
        colorAttach.storeOp = WGPUStoreOp_Store;
        colorAttach.clearValue = {0.0f, 0.0f, 0.0f, 0.0f};

        WGPURenderPassDescriptor rpDesc{};
        rpDesc.colorAttachmentCount = 1;
        rpDesc.colorAttachments = &colorAttach;

        WGPURenderPassEncoder pass = wgpuCommandEncoderBeginRenderPass(handle->encoder, &rpDesc);
        if (pass) {
            wgpuRenderPassEncoderSetPipeline(pass, pipeline);
            wgpuRenderPassEncoderSetBindGroup(pass, 0, bindGroup, 0, nullptr);
            wgpuRenderPassEncoderDraw(pass, 3, 1, 0, 0);
            wgpuRenderPassEncoderEnd(pass);
            wgpuRenderPassEncoderRelease(pass);
            deviceData->renderPasses++;
            deviceData->drawCalls++;
            anyMipGenerated = true;
        }

        if (bindGroup) wgpuBindGroupRelease(bindGroup);
        wgpuTextureViewRelease(srcView);
        wgpuTextureViewRelease(dstView);
    }

    wgpuRenderPipelineRelease(pipeline);
    return anyMipGenerated;
}

std::shared_ptr<CommandBuffer> CommandEncoder::finish() {
    auto* handle = static_cast<CommandEncoderHandle*>(native);

    // Resolve the backend's pass timestamps into a mappable readback buffer
    // (QueryResolve and MapRead can't share a buffer, hence the extra copy).
    std::shared_ptr<GpuTimingState> timing;
    if (handle->timestampQuerySet && handle->nextTimestampIndex > 0 && handle->deviceData) {
        uint64_t size = static_cast<uint64_t>(handle->nextTimestampIndex) * sizeof(uint64_t);
        WGPUDevice device = handle->deviceData->device;

        WGPUBufferDescriptor resolveDesc{};
        resolveDesc.size = size;
        resolveDesc.usage = WGPUBufferUsage_QueryResolve | WGPUBufferUsage_CopySrc;
        WGPUBuffer resolveBuffer = wgpuDeviceCreateBuffer(device, &resolveDesc);

        WGPUBufferDescriptor readbackDesc{};
        readbackDesc.size = size;
        readbackDesc.usage = WGPUBufferUsage_MapRead | WGPUBufferUsage_CopyDst;
        WGPUBuffer readbackBuffer = wgpuDeviceCreateBuffer(device, &readbackDesc);

        if (resolveBuffer && readbackBuffer) {
            wgpuCommandEncoderResolveQuerySet(handle->encoder, handle->timestampQuerySet, 0,
                                              handle->nextTimestampIndex, resolveBuffer, 0);
            wgpuCommandEncoderCopyBufferToBuffer(handle->encoder, resolveBuffer, 0,
                                                 readbackBuffer, 0, size);
            timing = std::make_shared<GpuTimingState>();
            timing->readbackBuffer = readbackBuffer;
            timing->readbackSize = size;
            timing->passes = handle->timedPasses;
            timing->deviceData = handle->deviceData;
            timing->deviceAlive = handle->deviceData->alive;
        } else if (readbackBuffer) {
            wgpuBufferRelease(readbackBuffer);
        }
        if (resolveBuffer) wgpuBufferRelease(resolveBuffer);  // the command buffer keeps it alive
    }

    WGPUCommandBufferDescriptor desc{};
    WGPUCommandBuffer commandBuffer = wgpuCommandEncoderFinish(handle->encoder, &desc);
    if (!commandBuffer) return nullptr;

    auto* cbHandle = new CommandBufferHandle();
    cbHandle->commandBuffer = commandBuffer;
    cbHandle->deviceData = handle->deviceData;

    cbHandle->timing = std::move(timing);
    if (handle->pushConstants && !handle->pushConstants->chunks.empty()) {
        cbHandle->pushConstants = std::move(handle->pushConstants);
    }
    if (handle->timestampQuerySet) {
        wgpuQuerySetRelease(handle->timestampQuerySet);
        handle->timestampQuerySet = nullptr;
    }

    // Release the encoder since it's now finished
    wgpuCommandEncoderRelease(handle->encoder);
    handle->encoder = nullptr;

    return std::shared_ptr<CommandBuffer>(new CommandBuffer(cbHandle));
}

void CommandEncoder::resolveQuerySet(std::shared_ptr<QuerySet> querySet, uint32_t firstQuery,
                                     uint32_t queryCount, std::shared_ptr<Buffer> destination,
                                     uint64_t destinationOffset) {
    auto* handle = static_cast<CommandEncoderHandle*>(native);
    auto* qsHandle = static_cast<QuerySetHandle*>(querySet->native);
    auto* dstHandle = static_cast<BufferHandle*>(destination->native);
    wgpuCommandEncoderResolveQuerySet(handle->encoder, qsHandle->querySet, firstQuery, queryCount,
                                      dstHandle->buffer, destinationOffset);
}

void CommandEncoder::writeTimestamp(std::shared_ptr<QuerySet> querySet, uint32_t queryIndex) {
    // No-op: encoder-level timestamps were removed from the WebGPU spec;
    // timestamps exist only as pass-level timestampWrites (pass them in
    // BeginRenderPassDescriptor::timestampWrites).
    (void)querySet;
    (void)queryIndex;
}

// Ray tracing passes are compute passes running emulated pipelines
// (see RayTracingPassEncoder::traceRays()).
std::shared_ptr<RayTracingPassEncoder> CommandEncoder::beginRayTracingPass() {
    auto* h = static_cast<CommandEncoderHandle*>(native);
    if (!h || !h->encoder) return nullptr;
    WGPUComputePassEncoder pass = beginTimedComputePass(h, "campello_gpu ray tracing pass", /*rayTracing=*/true);
    if (!pass) return nullptr;
    auto* handle = new RayTracingPassEncoderHandle();
    handle->encoder = pass;
    handle->deviceData = h->deviceData;
    h->deviceData->rayTracingPasses++;
    return std::shared_ptr<RayTracingPassEncoder>(new RayTracingPassEncoder(handle));
}

// Software ray tracing: builds are compute passes (src/webgpu/rt/bvh_builder.cpp).

// CommandEncoder is a friend of Buffer and AccelerationStructure: these
// resolve the handles the builder works with.
#define CAMPELLO_AS_HANDLE(as) ((as) ? static_cast<AccelerationStructureHandle*>((as)->native) : nullptr)
#define CAMPELLO_BUFFER_HANDLE(b) ((b) ? static_cast<BufferHandle*>((b)->native) : nullptr)

void CommandEncoder::buildAccelerationStructure(
    std::shared_ptr<AccelerationStructure> dst,
    const BottomLevelAccelerationStructureDescriptor& descriptor,
    std::shared_ptr<Buffer> scratchBuffer) {
    auto* h = static_cast<CommandEncoderHandle*>(native);
    auto* as = CAMPELLO_AS_HANDLE(dst);
    if (!h || !as || as->tlas) return;
    std::vector<GeometryBuffers> buffers;
    for (const auto& g : descriptor.geometries) {
        buffers.push_back({CAMPELLO_BUFFER_HANDLE(g.vertexBuffer), CAMPELLO_BUFFER_HANDLE(g.indexBuffer),
                           CAMPELLO_BUFFER_HANDLE(g.transformBuffer), CAMPELLO_BUFFER_HANDLE(g.aabbBuffer)});
    }
    if (encodeBlasBuild(h, as, descriptor, buffers, CAMPELLO_BUFFER_HANDLE(scratchBuffer), false)) {
        as->blasInput = descriptor;
    }
}

void CommandEncoder::buildAccelerationStructure(
    std::shared_ptr<AccelerationStructure> dst,
    const TopLevelAccelerationStructureDescriptor& descriptor,
    std::shared_ptr<Buffer> scratchBuffer) {
    auto* h = static_cast<CommandEncoderHandle*>(native);
    auto* as = CAMPELLO_AS_HANDLE(dst);
    if (!h || !as || !as->tlas) return;
    std::vector<AccelerationStructureHandle*> blas;
    for (const auto& inst : descriptor.instances) blas.push_back(CAMPELLO_AS_HANDLE(inst.blas));
    if (encodeTlasBuild(h, as, descriptor, blas, CAMPELLO_BUFFER_HANDLE(scratchBuffer), false)) {
        as->tlasInput = descriptor;
    }
}

// Refits `dst` from the inputs of its latest build (copying `src` into it
// first when they differ): same topology, new boxes.
void CommandEncoder::updateAccelerationStructure(
    std::shared_ptr<AccelerationStructure> src,
    std::shared_ptr<AccelerationStructure> dst,
    std::shared_ptr<Buffer> scratchBuffer) {
    auto* h = static_cast<CommandEncoderHandle*>(native);
    auto* from = CAMPELLO_AS_HANDLE(src);
    auto* to = CAMPELLO_AS_HANDLE(dst);
    if (!h || !from || !to) return;
    if (from != to && !encodeAsCopy(h->encoder, from, to)) return;
    if (to->tlas) {
        std::vector<AccelerationStructureHandle*> blas;
        for (const auto& inst : to->tlasInput.instances) blas.push_back(CAMPELLO_AS_HANDLE(inst.blas));
        encodeTlasBuild(h, to, to->tlasInput, blas, CAMPELLO_BUFFER_HANDLE(scratchBuffer), true);
    } else {
        std::vector<GeometryBuffers> buffers;
        for (const auto& g : to->blasInput.geometries) {
            buffers.push_back({CAMPELLO_BUFFER_HANDLE(g.vertexBuffer), CAMPELLO_BUFFER_HANDLE(g.indexBuffer),
                               CAMPELLO_BUFFER_HANDLE(g.transformBuffer), CAMPELLO_BUFFER_HANDLE(g.aabbBuffer)});
        }
        encodeBlasBuild(h, to, to->blasInput, buffers, CAMPELLO_BUFFER_HANDLE(scratchBuffer), true);
    }
}

void CommandEncoder::copyAccelerationStructure(
    std::shared_ptr<AccelerationStructure> src,
    std::shared_ptr<AccelerationStructure> dst) {
    auto* h = static_cast<CommandEncoderHandle*>(native);
    auto* from = CAMPELLO_AS_HANDLE(src);
    auto* to = CAMPELLO_AS_HANDLE(dst);
    if (!h || !from || !to || from == to) return;
    if (to->compacted) {
        encodeAsCompaction(h, from, to);
    } else {
        encodeAsCopy(h->encoder, from, to);
    }
}
