#pragma once

#include <memory>
#include <mutex>
#include <vector>
#include <vulkan/vulkan.h>
#include <campello_gpu/texture.hpp>

namespace systems::leal::campello_gpu {

    struct BindGroupHandle {
        VkDescriptorSet  descriptorSet;
        // Set when createBindGroup(persistent=true) so ~BindGroup() can call
        // vkFreeDescriptorSets. Left null for per-frame-pool bind groups
        // (reclaimed by vkResetDescriptorPool in beginFrameRing()).
        VkDevice         ownerDevice = VK_NULL_HANDLE;
        VkDescriptorPool ownerPool   = VK_NULL_HANDLE;
        std::mutex      *ownerMutex  = nullptr;  // DeviceData::persistentDescriptorMutex
        // Its storage textures (not owned): a compute pass using the group
        // moves them to GENERAL and back (ComputePassEncoder::setBindGroup()
        // and end()).
        std::vector<std::weak_ptr<Texture>> storageTextures;
    };

}
