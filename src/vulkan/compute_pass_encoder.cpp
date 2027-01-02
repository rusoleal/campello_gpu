#include <vector>
#include <campello_gpu/compute_pass_encoder.hpp>
#include <campello_gpu/bind_group.hpp>
#include <campello_gpu/compute_pipeline.hpp>
#include "compute_pass_encoder_handle.hpp"
#include "compute_pipeline_handle.hpp"
#include "bind_group_handle.hpp"
#include "buffer_handle.hpp"
#include "texture_handle.hpp"
#include <campello_gpu/constants/texture_usage.hpp>

using namespace systems::leal::campello_gpu;

namespace {
    // Moves a texture's every subresource from its tracked layout to `to`
    // (TextureHandle::currentLayout), after the work before.
    void transition(VkCommandBuffer cmd, TextureHandle* t, VkImageLayout to,
                    VkPipelineStageFlags srcStage, VkAccessFlags srcAccess,
                    VkPipelineStageFlags dstStage, VkAccessFlags dstAccess) {
        VkImageMemoryBarrier b{};
        b.sType                           = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
        b.oldLayout                       = t->currentLayout;
        b.newLayout                       = to;
        b.srcQueueFamilyIndex             = VK_QUEUE_FAMILY_IGNORED;
        b.dstQueueFamilyIndex             = VK_QUEUE_FAMILY_IGNORED;
        b.image                           = t->image;
        b.subresourceRange.aspectMask     = VK_IMAGE_ASPECT_COLOR_BIT;
        b.subresourceRange.baseMipLevel   = 0;
        b.subresourceRange.levelCount     = VK_REMAINING_MIP_LEVELS;
        b.subresourceRange.baseArrayLayer = 0;
        b.subresourceRange.layerCount     = VK_REMAINING_ARRAY_LAYERS;
        b.srcAccessMask                   = srcAccess;
        b.dstAccessMask                   = dstAccess;
        vkCmdPipelineBarrier(cmd, srcStage, dstStage, 0, 0, nullptr, 0, nullptr, 1, &b);
        t->currentLayout = to;
    }

    // Before each dispatch: it sees what the earlier ones of the pass wrote, and doesn't
    // overwrite what they still read. Metal and WebGPU order them on their own.
    void waitForDispatches(ComputePassEncoderHandle* data) {
        if (data->dispatched) {
            VkMemoryBarrier barrier{};
            barrier.sType         = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
            barrier.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
            barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT |
                                    VK_ACCESS_UNIFORM_READ_BIT | VK_ACCESS_INDIRECT_COMMAND_READ_BIT;
            vkCmdPipelineBarrier(data->commandBuffer,
                                 VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                 VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT,
                                 0, 1, &barrier, 0, nullptr, 0, nullptr);
        }
        data->dispatched = true;
    }
}

ComputePassEncoder::ComputePassEncoder(void *pd) {
    this->native = pd;
}

ComputePassEncoder::~ComputePassEncoder() {
    auto data = (ComputePassEncoderHandle *)native;
    delete data;
}

void ComputePassEncoder::setPipeline(std::shared_ptr<ComputePipeline> pipeline) {
    if (!native) return;
    if (!pipeline) return;
    auto data = (ComputePassEncoderHandle *)native;
    if (data->commandBuffer == VK_NULL_HANDLE) return;
    if (!pipeline->native) return;
    auto pipe = (ComputePipelineHandle *)pipeline->native;
    if (pipe->pipeline == VK_NULL_HANDLE) return;
    vkCmdBindPipeline(data->commandBuffer, VK_PIPELINE_BIND_POINT_COMPUTE, pipe->pipeline);
    data->pipelineLayout = pipe->pipelineLayout; // cache for setBindGroup
}

void ComputePassEncoder::dispatchWorkgroups(uint64_t workgroupCountX,
                                             uint64_t workgroupCountY,
                                             uint64_t workgroupCountZ) {
    auto data = (ComputePassEncoderHandle *)native;
    // The Vulkan spec requires a compute pipeline to be bound before vkCmdDispatch
    // (VUID-vkCmdDispatch-None-08606); some drivers crash rather than validate this
    // when recording without a bound pipeline. Guard it the same way setBindGroup()
    // already guards on pipelineLayout below.
    if (data->pipelineLayout == VK_NULL_HANDLE) return;
    waitForDispatches(data);
    vkCmdDispatch(data->commandBuffer,
                  static_cast<uint32_t>(workgroupCountX),
                  static_cast<uint32_t>(workgroupCountY),
                  static_cast<uint32_t>(workgroupCountZ));
}

void ComputePassEncoder::dispatchWorkgroupsIndirect(std::shared_ptr<Buffer> indirectBuffer,
                                                     uint64_t indirectOffset) {
    auto data   = (ComputePassEncoderHandle *)native;
    if (data->pipelineLayout == VK_NULL_HANDLE) return;
    auto bufHandle = (VulkanBufferHandle *)indirectBuffer->native;
    waitForDispatches(data);
    vkCmdDispatchIndirect(data->commandBuffer, bufHandle->buffer, indirectOffset);
}

void ComputePassEncoder::setBindGroup(uint32_t index,
                                       std::shared_ptr<BindGroup> bindGroup,
                                       const std::vector<uint32_t> &dynamicOffsets,
                                       uint64_t dynamicOffsetsStart,
                                       uint64_t dynamicOffsetsLength) {
    if (!native) return;
    if (!bindGroup) return;
    auto data = (ComputePassEncoderHandle *)native;
    if (data->commandBuffer == VK_NULL_HANDLE) return;
    if (data->pipelineLayout == VK_NULL_HANDLE) return;
    if (!bindGroup->native) return;
    auto bg   = (BindGroupHandle *)bindGroup->native;
    if (bg->descriptorSet == VK_NULL_HANDLE) return;
    // Storage images are used in GENERAL; end() returns them.
    for (const auto& weak : bg->storageTextures) {
        auto tex = weak.lock();
        if (!tex || !tex->native) continue;
        auto* t = (TextureHandle *)tex->native;
        if (t->currentLayout == VK_IMAGE_LAYOUT_GENERAL) continue;
        transition(data->commandBuffer, t, VK_IMAGE_LAYOUT_GENERAL,
                   VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT,
                   VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
        data->storageTextures.push_back(tex);
    }

    const uint32_t *offsets    = dynamicOffsets.empty() ? nullptr
                                  : dynamicOffsets.data() + dynamicOffsetsStart;
    uint32_t        offsetCount = static_cast<uint32_t>(dynamicOffsetsLength);

    // Pipeline layout not tracked here; pass VK_NULL_HANDLE (requires layout in handle for full impl).
    vkCmdBindDescriptorSets(data->commandBuffer,
                             VK_PIPELINE_BIND_POINT_COMPUTE,
                             data->pipelineLayout,
                             index,
                             1, &bg->descriptorSet,
                             offsetCount, offsets);
}

void ComputePassEncoder::end() {
    // Make the pass's shader writes visible to whatever reads them next: a
    // copy (readback), another dispatch, a draw or an indirect argument read.
    // Vulkan doesn't order these on its own (Metal and WebGPU do), so without
    // this a copyBufferToBuffer() right after the pass can read the buffer
    // before the dispatch has written it.
    auto data = (ComputePassEncoderHandle *)native;
    if (!data || data->commandBuffer == VK_NULL_HANDLE) return;
    VkMemoryBarrier barrier{};
    barrier.sType         = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    barrier.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
    barrier.dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
    vkCmdPipelineBarrier(data->commandBuffer,
                         VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                         VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                         0, 1, &barrier, 0, nullptr, 0, nullptr);
    // Storage images back to the layout the rest of the library expects:
    // SHADER_READ_ONLY_OPTIMAL if sampled, as after a copy; else GENERAL.
    for (const auto& tex : data->storageTextures) {
        auto* t = (TextureHandle *)tex->native;
        const VkImageLayout rest = ((int)t->usage & (int)TextureUsage::textureBinding)
            ? VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL : VK_IMAGE_LAYOUT_GENERAL;
        if (t->currentLayout == rest) continue;
        transition(data->commandBuffer, t, rest,
                   VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT,
                   VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT);
    }
    data->storageTextures.clear();
}
