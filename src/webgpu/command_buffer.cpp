#include <campello_gpu/command_buffer.hpp>
#include "command_buffer_handle.hpp"

using namespace systems::leal::campello_gpu;

CommandBuffer::CommandBuffer(void* pd) {
    native = pd;
}

CommandBuffer::~CommandBuffer() {
    auto* handle = static_cast<CommandBufferHandle*>(native);
    if (handle->commandBuffer) {
        wgpuCommandBufferRelease(handle->commandBuffer);
    }
    // handle->timing may still be referenced by an in-flight readback started
    // in Device::submit(); it is released when that completes.
    delete handle;
}

// GPU time spans the first timed pass's begin to the last timed pass's end
// (see GpuTimingState in common.hpp). Timing needs the "timestamp-query"
// feature and is only available once the GPU is done; otherwise returns 0.
uint64_t CommandBuffer::getGPUExecutionTime() {
    auto* handle = static_cast<CommandBufferHandle*>(native);
    auto timing = handle->timing;
    // submit() started the readback.
    return timing && timing->done ? timing->totalNs : 0;
}

void CommandBuffer::getGPUExecutionTimeAsync(std::function<void(uint64_t)> callback) {
    auto* handle = static_cast<CommandBufferHandle*>(native);
    auto timing = handle->timing;
    if (!callback) return;
    if (timing && !timing->submitted) timing = nullptr;
    handle->deviceData->events.add([timing] { return !timing || timing->done; },
                                   [timing, callback = std::move(callback)](bool ok) {
                                       callback(ok && timing ? timing->totalNs : 0);
                                   });
}
