#pragma once

#include "../common/device_owner.hpp"
#include <memory>
#include <vulkan/vulkan.h>

namespace systems::leal::campello_gpu
{
    struct DeviceData;
    class PipelineLayout;

    struct RenderPipelineHandle
    {
        detail::DeviceOwner<DeviceData> owner;
        VkDevice         device;
        VkPipeline       pipeline;
        VkPipelineLayout pipelineLayout;
        bool             ownsPipelineLayout = false; ///< True if the layout was internally created (must destroy it).
        /// The caller's PipelineLayout, kept alive as long as the pipeline: the
        /// pipeline records the raw VkPipelineLayout above, and binding descriptor
        /// sets against a destroyed layout is undefined (callers commonly drop
        /// the layout right after creating the pipeline, as on Metal).
        std::shared_ptr<PipelineLayout> layoutRef;
        /// Blends with an advanced operation (see RenderPassEncoderHandle::advancedBlendBarrier).
        bool advancedBlend = false;
    };
}
