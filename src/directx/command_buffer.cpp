#include "common.hpp"
#include <campello_gpu/command_buffer.hpp>

using namespace systems::leal::campello_gpu;

CommandBuffer::CommandBuffer(void* pd) : native(pd) {}

CommandBuffer::~CommandBuffer() {
    if (!native) return;
    auto* h = static_cast<CommandBufferHandle*>(native);
    if (h->recording) --h->deviceData->recordings;  // never submitted
    // Release upload-heap staging buffers created during command recording (e.g. TLAS instance data).
    // Device::submit() no longer blocks until the GPU is idle — this
    // CommandBuffer is instead kept alive via DeviceData::genCommandBuffer[]
    // until DeviceData::beginFrameRing() confirms its frame's fence has
    // signaled (see that doc comment in common.hpp), which is what
    // guarantees GPU work is complete by the time this destructor runs.
    for (auto* res : h->stagingResources)
        if (res) res->Release();
    if (h->cmdList)   h->cmdList->Release();
    if (h->allocator) h->allocator->Release();
    // Release timing resources
    if (h->timestampQueryHeap) h->timestampQueryHeap->Release();
    if (h->timestampReadbackBuffer) h->timestampReadbackBuffer->Release();
    delete h;
}

static uint64_t readTiming(ID3D12Resource* readback, double frequency) {
    
    // Map the readback buffer to read the timestamps
    void* mappedData = nullptr;
    if (FAILED(readback->Map(0, nullptr, &mappedData))) {
        return 0;
    }
    
    uint64_t* timestamps = static_cast<uint64_t*>(mappedData);
    uint64_t startTick = timestamps[0];
    uint64_t endTick = timestamps[1];
    
    readback->Unmap(0, nullptr);
    
    if (endTick <= startTick) {
        return 0;
    }
    
    // Convert ticks to nanoseconds
    // frequency is ticks per second, so duration in seconds = (end - start) / frequency
    // duration in nanoseconds = (end - start) / frequency * 1e9
    uint64_t tickDelta = endTick - startTick;
    return static_cast<uint64_t>(static_cast<double>(tickDelta) / frequency * 1e9);
}

uint64_t CommandBuffer::getGPUExecutionTime() {
    auto* h = static_cast<CommandBufferHandle*>(native);
    if (!h || h->serial == 0 || !h->hasTimingData || h->timestampFrequency == 0.0) return 0;
    std::lock_guard<std::mutex> lock(h->timing->mutex);
    if (h->timing->ready) return h->timing->ns;
    if (!h->timestampReadbackBuffer || !h->deviceData->isDone(h->serial)) return 0;
    return readTiming(h->timestampReadbackBuffer, h->timestampFrequency);
}

void CommandBuffer::getGPUExecutionTimeAsync(std::function<void(uint64_t)> callback) {
    if (!callback) return;
    auto* h = static_cast<CommandBufferHandle*>(native);
    DeviceData* d = h->deviceData;
    const bool timed = h->serial != 0 && h->hasTimingData && h->timestampFrequency != 0.0;
    // createCommandEncoder() reuses the timestamps' memory once the GPU is
    // done, maybe before processEvents(): it leaves the time in `result`.
    std::shared_ptr<ID3D12Resource> readback;
    if (timed && h->timestampReadbackBuffer) {
        h->timestampReadbackBuffer->AddRef();
        readback.reset(h->timestampReadbackBuffer, [](ID3D12Resource* r) { r->Release(); });
    }
    d->events.add([d, serial = h->serial] { return d->isDone(serial); },
                  [readback, timed, result = h->timing, frequency = h->timestampFrequency,
                   callback = std::move(callback)](bool ok) {
                      uint64_t ns = 0;
                      if (ok && timed) {
                          std::lock_guard<std::mutex> lock(result->mutex);
                          if (result->ready) ns = result->ns;
                          else if (readback) ns = readTiming(readback.get(), frequency);
                      }
                      callback(ns);
                  });
}
