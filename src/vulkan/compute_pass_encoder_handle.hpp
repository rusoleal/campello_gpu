#pragma once

#include <memory>
#include <vector>
#include <vulkan/vulkan.h>
#include <campello_gpu/texture.hpp>

namespace systems::leal::campello_gpu {

    struct ComputePassEncoderHandle {
        VkCommandBuffer  commandBuffer;
        VkPipelineLayout pipelineLayout = VK_NULL_HANDLE; ///< Cached from last setPipeline call.
        bool             dispatched = false; ///< Whether the next dispatch has to wait for one before it.
        /// Storage textures moved to GENERAL by setBindGroup(), returned by end().
        std::vector<std::shared_ptr<Texture>> storageTextures;
    };

}
