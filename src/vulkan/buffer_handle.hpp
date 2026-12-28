#pragma once

#include <atomic>
#include <cstdint>
#include <memory>
#include <vulkan/vulkan.h>
#include <campello_gpu/constants/buffer_usage.hpp>

namespace systems::leal::campello_gpu {

    struct DeviceData;  // Forward declaration

    // (Not BufferHandle: the HarmonyOS SDK has a global one.)
    struct VulkanBufferHandle {
        VkDevice       device;
        VkBuffer       buffer;
        VkDeviceMemory memory;
        uint64_t       size;
        uint64_t       allocatedSize;  // Actual GPU memory allocated (may include alignment)
        DeviceData*    deviceData;     // For metrics tracking on destruction
        bool           isDeviceLocal  = false; ///< True if memory is DEVICE_LOCAL.
        bool           isHostVisible  = false; ///< True if memory is HOST_VISIBLE (mappable).
        /// Only for buffers the GPU can write with nothing but copies (mapRead
        /// ones): the serial of the last submission that did, so download()
        /// waits for that one only. Null: any submission may have written it.
        std::shared_ptr<std::atomic<uint64_t>> lastCopy;
    };

    /// The body of Device::createBuffer(). Internal buffers (readback) are not
    /// `counted` in the device's metrics. nullptr on failure.
    VulkanBufferHandle *createBufferHandle(DeviceData *deviceData, uint64_t size, BufferUsage usage, bool counted);

    /// Destroys the buffer once the GPU is done with it.
    void releaseBufferHandle(VulkanBufferHandle *handle, bool counted);

    /// A mapRead buffer for one download.
    std::shared_ptr<VulkanBufferHandle> createReadback(DeviceData *deviceData, uint64_t size);

    /// Copies out of a host-visible buffer, with no wait.
    bool readHostVisible(VulkanBufferHandle *handle, uint64_t offset, uint64_t length, void *data);

}
