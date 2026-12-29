#pragma once

#include "../common/device_owner.hpp"
#include <memory>
#include <mutex>
#include <vector>
#include <vulkan/vulkan.h>
#include <campello_gpu/texture.hpp>

namespace systems::leal::campello_gpu {
    struct DeviceData;

    struct BindGroupHandle {
        VkDescriptorSet  descriptorSet;
        // Set when createBindGroup(persistent=true) so ~BindGroup() can call
        // vkFreeDescriptorSets. Left null for per-frame-pool bind groups
        // (reclaimed by vkResetDescriptorPool in beginFrameRing()).
        VkDescriptorPool ownerPool = VK_NULL_HANDLE;
        detail::DeviceOwner<DeviceData> owner;
        // Its storage textures (not owned): a compute pass using the group
        // moves them to GENERAL and back (ComputePassEncoder::setBindGroup()
        // and end()).
        std::vector<std::weak_ptr<Texture>> storageTextures;
    };

}
