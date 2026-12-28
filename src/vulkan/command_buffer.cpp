#include <campello_gpu/command_buffer.hpp>
#include "command_buffer_handle.hpp"
#include "common.hpp"

using namespace systems::leal::campello_gpu;

CommandBuffer::CommandBuffer(void *pd) {
    this->native = pd;
}

CommandBuffer::~CommandBuffer() {
    auto data = (CommandBufferHandle *)native;
    for (VkSemaphore s : data->waitSemaphores) vkDestroySemaphore(data->device, s, nullptr);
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
        {
            std::lock_guard<std::mutex> lock(data->deviceData->gpu_mutex);
            data->deviceData->transfers.endRecording();
        }
        data->deviceData->releaseFrameLock();
    }
    delete data;
}

// 0 if the times aren't there (yet).
static uint64_t readTiming(const TimingPool &timing, float nsPerTick) {
    uint64_t timestamps[2] = {0, 0};
    if (vkGetQueryPoolResults(timing.device, timing.pool, 0, 2, sizeof(timestamps), timestamps,
                              sizeof(uint64_t), VK_QUERY_RESULT_64_BIT) != VK_SUCCESS) {
        return 0;
    }
    return static_cast<uint64_t>(static_cast<double>(timestamps[1] - timestamps[0]) * nsPerTick);
}

uint64_t CommandBuffer::getGPUExecutionTime() {
    auto data = (CommandBufferHandle *)native;
    if (!data->timing || data->serial == 0) return 0;
    return readTiming(*data->timing, data->timestampPeriod);
}

void CommandBuffer::getGPUExecutionTimeAsync(std::function<void(uint64_t)> callback) {
    auto data = (CommandBufferHandle *)native;
    if (!callback) return;
    DeviceData *d = data->deviceData;
    const uint64_t serial = data->timing ? data->serial : 0;
    d->events.add([d, serial] { return d->transfers.isDone(serial); },
                  [timing = data->timing, period = data->timestampPeriod, serial, callback = std::move(callback)](bool ok) {
                      callback(ok && serial ? readTiming(*timing, period) : 0);
                  });
}
