#pragma once

#include "../common/device_owner.hpp"
#include <vulkan/vulkan.h>

namespace systems::leal::campello_gpu
{
    struct DeviceData;
    struct QuerySetHandle
    {
        detail::DeviceOwner<DeviceData> owner;
        VkDevice device;
        VkQueryPool queryPool;
    };
}
