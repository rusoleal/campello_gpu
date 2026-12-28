#include "Metal.hpp"
#include "common.hpp"
#include <campello_gpu/command_buffer.hpp>

using namespace systems::leal::campello_gpu;

CommandBuffer::CommandBuffer(void *pd) : native(pd) {}

CommandBuffer::~CommandBuffer() {
    if (native != nullptr) {
        static_cast<MTL::CommandBuffer *>(native)->release();
    }
}

static uint64_t executionTime(MTL::CommandBuffer *cmdBuf) {
    if (cmdBuf == nullptr) return 0;

    // GPUStartTime and GPUEndTime are in seconds (CFTimeInterval)
    double startTime = cmdBuf->GPUStartTime();
    double endTime = cmdBuf->GPUEndTime();
    
    if (startTime > 0 && endTime > startTime) {
        // Convert to nanoseconds
        return static_cast<uint64_t>((endTime - startTime) * 1e9);
    }
    return 0;
}

uint64_t CommandBuffer::getGPUExecutionTime() {
    return executionTime(static_cast<MTL::CommandBuffer *>(native));
}

void CommandBuffer::getGPUExecutionTimeAsync(std::function<void(uint64_t)> callback) {
    if (!callback) return;
    MetalAutoreleasePool pool;
    auto *cmdBuf = static_cast<MTL::CommandBuffer *>(native);
    MetalCommands commands;
    if (cmdBuf->status() >= MTL::CommandBufferStatusCommitted) commands = NS::RetainPtr(cmdBuf);
    static_cast<MetalDeviceData *>(device)->events.add(
        [commands] { return isFinished(commands.get()); },
        [commands, callback = std::move(callback)](bool ok) {
            callback(ok ? executionTime(commands.get()) : 0);
        });
}
