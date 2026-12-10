#include <campello_gpu/command_buffer.hpp>
#include "command_buffer_handle.hpp"
#include "common.hpp"

using namespace systems::leal::campello_gpu;

CommandBuffer::CommandBuffer(void *pd) {
    this->native = pd;
}

CommandBuffer::~CommandBuffer() {
    auto data = (CommandBufferHandle *)native;
    // Release query pool if we allocated one for timing
    if (data->queryPool != VK_NULL_HANDLE) {
        vkDestroyQueryPool(data->device, data->queryPool, nullptr);
    }
    for (size_t i = 0; i < data->stagingBuffers.size(); i++) {
        vkFreeMemory(data->device, data->stagingMemories[i], nullptr);
        vkDestroyBuffer(data->device, data->stagingBuffers[i], nullptr);
    }
    for (auto fb : data->transientFramebuffers) {
        vkDestroyFramebuffer(data->device, fb, nullptr);
        if (data->deviceData) --data->deviceData->framebufferCount;
    }
    for (auto rp : data->transientRenderPasses)
        vkDestroyRenderPass(data->device, rp, nullptr);
    if (data->deviceData && data->commandPool == data->deviceData->commandPool) {
        // Freed later by createCommandEncoder(), which owns the pool then:
        // see DeviceData::deferredCommandBufferFrees.
        std::lock_guard<std::mutex> lock(data->deviceData->gpu_mutex);
        data->deviceData->deferredCommandBufferFrees.push_back(data->commandBuffer);
    } else {
        std::unique_lock<std::mutex> lock;
        if (data->deviceData) lock = std::unique_lock<std::mutex>(data->deviceData->gpu_mutex);
        vkFreeCommandBuffers(data->device, data->commandPool, 1, &data->commandBuffer);
    }
    // Finished but never submitted: give up the recording slot (after
    // gpu_mutex is released; see DeviceData::acquireFrameLock()).
    if (data->holdsFrameLock && data->deviceData) {
        data->holdsFrameLock = false;
        data->deviceData->releaseFrameLock();
    }
    delete data;
}

uint64_t CommandBuffer::getGPUExecutionTime() {
    auto data = (CommandBufferHandle *)native;
    
    if (!data->hasTimingData || data->queryPool == VK_NULL_HANDLE || !data->submitted) {
        return 0;
    }

    // Read back the timestamp query results
    uint64_t timestamps[2] = {0, 0};
    VkResult result = vkGetQueryPoolResults(
        data->device,
        data->queryPool,
        data->queryStartIndex, 2,  // start query, count
        sizeof(timestamps), timestamps,
        sizeof(uint64_t),
        VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT
    );
    
    if (result != VK_SUCCESS) {
        return 0;
    }
    
    // Calculate duration in nanoseconds
    // timestampPeriod is in nanoseconds per tick from VkPhysicalDeviceLimits
    uint64_t tickDelta = timestamps[1] - timestamps[0];
    return static_cast<uint64_t>(static_cast<double>(tickDelta) * data->timestampPeriod);
}

void CommandBuffer::getGPUExecutionTimeAsync(std::function<void(uint64_t)> callback) {
    callback(getGPUExecutionTime());
}
