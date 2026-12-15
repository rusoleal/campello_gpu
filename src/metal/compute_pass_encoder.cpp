#include "Metal.hpp"
#include <campello_gpu/compute_pass_encoder.hpp>
#include <campello_gpu/buffer.hpp>
#include <campello_gpu/compute_pipeline.hpp>
#include <campello_gpu/bind_group.hpp>
#include "bind_group_data.hpp"
#include "buffer_handle.hpp"
#include "acceleration_structure_handle.hpp"
#include "texture_handle.hpp"
#include <campello_gpu/acceleration_structure.hpp>
#include <campello_gpu/sampler.hpp>
#include <campello_gpu/texture.hpp>

using namespace systems::leal::campello_gpu;

// Internal state: stores the encoder and the current pipeline to derive threadgroup size.
struct MetalComputeEncoderData {
    MTL::ComputeCommandEncoder *encoder;
    MTL::ComputePipelineState  *currentPipeline;
    MTL::Size                   threadsPerGroup;  // the pipeline's declared size, or its execution width
    bool                        ended = false;

    MetalComputeEncoderData(MTL::ComputeCommandEncoder *enc)
        : encoder(enc), currentPipeline(nullptr), threadsPerGroup(MTL::Size::Make(1, 1, 1)) {}
};

ComputePassEncoder::ComputePassEncoder(void *pd) {
    auto *enc = static_cast<MTL::ComputeCommandEncoder *>(pd);
    enc->retain(); // computeCommandEncoder() is autoreleased; retain to take ownership
    native = new MetalComputeEncoderData(enc);
}

ComputePassEncoder::~ComputePassEncoder() {
    if (native != nullptr) {
        auto *data = static_cast<MetalComputeEncoderData *>(native);
        if (!data->ended) {
            data->encoder->endEncoding();
            data->ended = true;
        }
        data->encoder->release();
        delete data;
    }
}

void ComputePassEncoder::dispatchWorkgroups(uint64_t workgroupCountX,
                                            uint64_t workgroupCountY,
                                            uint64_t workgroupCountZ) {
    auto *data = static_cast<MetalComputeEncoderData *>(native);
    if (!data->currentPipeline) return;
    data->encoder->dispatchThreadgroups(
        MTL::Size::Make(workgroupCountX, workgroupCountY, workgroupCountZ),
        data->threadsPerGroup);
}

void ComputePassEncoder::dispatchWorkgroupsIndirect(std::shared_ptr<Buffer> indirectBuffer,
                                                    uint64_t indirectOffset) {
    auto *data = static_cast<MetalComputeEncoderData *>(native);
    if (!data->currentPipeline) return;
    data->encoder->dispatchThreadgroups(
        static_cast<MTL::Buffer *>(indirectBuffer->native),
        indirectOffset,
        data->threadsPerGroup);
}

void ComputePassEncoder::end() {
    auto *data = static_cast<MetalComputeEncoderData *>(native);
    if (!data->ended) {
        data->encoder->endEncoding();
        data->ended = true;
    }
}

void ComputePassEncoder::setBindGroup(uint32_t index, std::shared_ptr<BindGroup> bindGroup,
                                      const std::vector<uint32_t> &dynamicOffsets,
                                      uint64_t dynamicOffsetsStart,
                                      uint64_t dynamicOffsetsLength) {
    (void)index; (void)dynamicOffsets; (void)dynamicOffsetsStart; (void)dynamicOffsetsLength;
    if (!bindGroup || !bindGroup->native) return;

    auto *data = static_cast<MetalComputeEncoderData *>(native);
    auto *bgData = static_cast<MetalBindGroupData *>(bindGroup->native);

    for (const auto& entry : bgData->entries) {
        if (const auto* bb = std::get_if<BufferBinding>(&entry.resource)) {
            if (!bb->buffer) continue;
            auto *handle = static_cast<MetalBufferHandle *>(bb->buffer->native);
            data->encoder->setBuffer(handle->buffer,
                                     static_cast<NS::UInteger>(bb->offset),
                                     static_cast<NS::UInteger>(entry.binding));
        } else if (const auto* as = std::get_if<std::shared_ptr<AccelerationStructure>>(&entry.resource)) {
            // Ray queries from compute: the structure and its instances' structures.
            if (!*as || !(*as)->native) continue;
            auto *asData = static_cast<MetalAccelerationStructureData *>((*as)->native);
            if (!asData->accelerationStructure) continue;
            data->encoder->setAccelerationStructure(asData->accelerationStructure,
                                                    static_cast<NS::UInteger>(entry.binding));
            asData->useIn(data->encoder);
        } else if (const auto* tex = std::get_if<std::shared_ptr<Texture>>(&entry.resource)) {
            // Sampled or storage: texture index `binding`, as in render passes.
            if (!*tex || !(*tex)->native) continue;
            auto *texHandle = static_cast<MetalTextureHandle *>((*tex)->native);
            if (!texHandle->texture) continue;
            data->encoder->setTexture(texHandle->texture, static_cast<NS::UInteger>(entry.binding));
        } else if (const auto* samp = std::get_if<std::shared_ptr<Sampler>>(&entry.resource)) {
            if (!*samp || !(*samp)->native) continue;
            data->encoder->setSamplerState(static_cast<MTL::SamplerState *>((*samp)->native),
                                           static_cast<NS::UInteger>(entry.binding));
        }
    }
}

void ComputePassEncoder::setPipeline(std::shared_ptr<ComputePipeline> pipeline) {
    auto *data = static_cast<MetalComputeEncoderData *>(native);
    data->currentPipeline = static_cast<MTL::ComputePipelineState *>(pipeline->native);
    const WorkgroupSize wg = pipeline->getWorkgroupSize();  // declared, or the execution width
    data->threadsPerGroup = MTL::Size::Make(wg.x, wg.y, wg.z);
    data->encoder->setComputePipelineState(data->currentPipeline);
}
