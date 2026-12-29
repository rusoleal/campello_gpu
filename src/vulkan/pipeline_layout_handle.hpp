#pragma once

#include "../common/device_owner.hpp"
#include <vulkan/vulkan.h>

namespace systems::leal::campello_gpu {
    struct DeviceData;

    struct PipelineLayoutHandle {
        detail::DeviceOwner<DeviceData> owner;
        VkDevice device;
        VkPipelineLayout layout;
    };

}