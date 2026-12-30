#include <algorithm>
#include <cstring>
#include <campello_gpu/buffer.hpp>
#include "buffer_handle.hpp"
#include "common.hpp"

using namespace systems::leal::campello_gpu;

Buffer::Buffer(void* pd) {
    native = pd;
}

Buffer::~Buffer() {
    auto* handle = static_cast<BufferHandle*>(native);
    if (handle->deviceData) {
        handle->deviceData->bufferCount--;
        handle->deviceData->bufferBytes.fetch_sub(handle->allocatedSize);
    }
    if (handle->buffer) {
        wgpuBufferRelease(handle->buffer);
    }
    delete handle;
}

uint64_t Buffer::getLength() {
    auto* handle = static_cast<BufferHandle*>(native);
    return handle->size;
}

// WebGPU's queue writes and buffer copies need 4-byte offsets and sizes; the
// functions below widen a range to whole words. Allocations are whole words
// (createBuffer()).
static uint64_t alignDown(uint64_t v) { return v & ~uint64_t(3); }
static uint64_t alignUp(uint64_t v) { return (v + 3) & ~uint64_t(3); }

// Replaces the bits of the buffer's word at `offset` that `mask` selects, on
// the GPU: reading the word here first would wait for it.
static bool patchWord(BufferHandle* handle, uint64_t offset, uint32_t value, uint32_t mask) {
    WebGPUDeviceData* d = handle->deviceData;
    if (!d->patchPipeline) {
        WGPUShaderSourceWGSL wgsl{};
        wgsl.chain.sType = WGPUSType_ShaderSourceWGSL;
        wgsl.code = {"@group(0) @binding(0) var<storage, read_write> w : array<u32, 3>;"
                     "@compute @workgroup_size(1) fn main() { w[0] = (w[0] & ~w[2]) | w[1]; }", WGPU_STRLEN};
        WGPUShaderModuleDescriptor moduleDesc{};
        moduleDesc.nextInChain = &wgsl.chain;
        WGPUShaderModule module = wgpuDeviceCreateShaderModule(d->device, &moduleDesc);
        WGPUComputePipelineDescriptor desc{};
        desc.compute.module = module;
        desc.compute.entryPoint = {"main", WGPU_STRLEN};
        d->patchPipeline = wgpuDeviceCreateComputePipeline(d->device, &desc);
        wgpuShaderModuleRelease(module);
        if (!d->patchPipeline) return false;
    }
    WGPUBufferDescriptor bufDesc{};
    bufDesc.size = 12;
    bufDesc.usage = WGPUBufferUsage_Storage | WGPUBufferUsage_CopySrc | WGPUBufferUsage_CopyDst;
    WGPUBuffer words = wgpuDeviceCreateBuffer(d->device, &bufDesc);
    if (!words) return false;
    const uint32_t patch[2] = {value & mask, mask};
    wgpuQueueWriteBuffer(d->queue, words, 4, patch, sizeof(patch));

    WGPUBindGroupLayout layout = wgpuComputePipelineGetBindGroupLayout(d->patchPipeline, 0);
    WGPUBindGroupEntry entry{};
    entry.buffer = words;
    entry.size = 12;
    WGPUBindGroupDescriptor groupDesc{};
    groupDesc.layout = layout;
    groupDesc.entryCount = 1;
    groupDesc.entries = &entry;
    WGPUBindGroup group = wgpuDeviceCreateBindGroup(d->device, &groupDesc);

    WGPUCommandEncoder encoder = wgpuDeviceCreateCommandEncoder(d->device, nullptr);
    wgpuCommandEncoderCopyBufferToBuffer(encoder, handle->buffer, offset, words, 0, 4);
    WGPUComputePassEncoder pass = wgpuCommandEncoderBeginComputePass(encoder, nullptr);
    wgpuComputePassEncoderSetPipeline(pass, d->patchPipeline);
    wgpuComputePassEncoderSetBindGroup(pass, 0, group, 0, nullptr);
    wgpuComputePassEncoderDispatchWorkgroups(pass, 1, 1, 1);
    wgpuComputePassEncoderEnd(pass);
    wgpuComputePassEncoderRelease(pass);
    wgpuCommandEncoderCopyBufferToBuffer(encoder, words, 0, handle->buffer, offset, 4);
    WGPUCommandBuffer commands = wgpuCommandEncoderFinish(encoder, nullptr);
    wgpuCommandEncoderRelease(encoder);
    wgpuQueueSubmit(d->queue, 1, &commands);
    wgpuCommandBufferRelease(commands);
    wgpuBindGroupRelease(group);
    wgpuBindGroupLayoutRelease(layout);
    wgpuBufferDestroy(words);  // once the submitted work is done with it
    wgpuBufferRelease(words);
    return true;
}

bool Buffer::upload(uint64_t offset, uint64_t length, void* data) {
    auto* handle = static_cast<BufferHandle*>(native);
    if (!handle->deviceData || !handle->deviceData->queue) return false;
    if (offset > handle->size || length > handle->size - offset) return false;
    if (length == 0) return true;

    const auto* bytes = static_cast<const uint8_t*>(data);
    const uint64_t end = offset + length;
    // The last word's bytes past getLength() have no content: written as zeros.
    const bool toTheEnd = end == handle->size;
    uint64_t at = offset;
    while (at < end) {
        const uint64_t word = alignDown(at);
        const uint64_t wholeWords = alignDown(end - at);
        if (at == word && wholeWords > 0) {
            wgpuQueueWriteBuffer(handle->deviceData->queue, handle->buffer, at, bytes + (at - offset),
                                 static_cast<size_t>(wholeWords));
            at += wholeWords;
            continue;
        }
        // Part of a word: its other bytes stay as they are.
        uint32_t value = 0, mask = 0;
        const uint64_t stop = std::min(end, word + 4);
        for (uint64_t i = at; i < stop; ++i) {
            const uint32_t shift = static_cast<uint32_t>(i - word) * 8;
            value |= static_cast<uint32_t>(bytes[i - offset]) << shift;
            mask |= 0xffu << shift;
        }
        if (at == word && toTheEnd) {
            wgpuQueueWriteBuffer(handle->deviceData->queue, handle->buffer, word, &value, 4);
        } else if (!patchWord(handle, word, value, mask)) {
            return false;
        }
        at = stop;
    }
    return true;
}

// A copy of the buffer's range, being mapped.
struct BufferReadback {
    WGPUBuffer buffer = nullptr;  // null on failure
    uint64_t size = 0;
    uint64_t skip = 0;    // bytes before the range asked for
    uint64_t length = 0;
    std::shared_ptr<PendingMap> map;

    // Copies the bytes out and releases the copy.
    bool finish(bool ok, void* data) const {
        if (!buffer) return false;
        ok = ok && map->ok();
        if (ok) {
            const auto* mapped = static_cast<const uint8_t*>(
                wgpuBufferGetConstMappedRange(buffer, 0, static_cast<size_t>(size)));
            if (mapped) memcpy(data, mapped + skip, static_cast<size_t>(length));
            ok = mapped != nullptr;
            wgpuBufferUnmap(buffer);
        }
        wgpuBufferRelease(buffer);
        return ok;
    }
};

static BufferReadback startRead(BufferHandle* handle, uint64_t offset, uint64_t length) {
    BufferReadback r;
    WebGPUDeviceData* d = handle->deviceData;
    const uint64_t from = alignDown(offset);
    r.size = alignUp(offset + length) - from;
    r.skip = offset - from;
    r.length = length;
    WGPUBufferDescriptor bufDesc{};
    bufDesc.size = r.size;
    bufDesc.usage = WGPUBufferUsage_CopyDst | WGPUBufferUsage_MapRead;
    r.buffer = wgpuDeviceCreateBuffer(d->device, &bufDesc);
    if (!r.buffer) return r;

    WGPUCommandEncoder encoder = wgpuDeviceCreateCommandEncoder(d->device, nullptr);
    wgpuCommandEncoderCopyBufferToBuffer(encoder, handle->buffer, from, r.buffer, 0, r.size);
    WGPUCommandBuffer commands = wgpuCommandEncoderFinish(encoder, nullptr);
    wgpuCommandEncoderRelease(encoder);
    wgpuQueueSubmit(d->queue, 1, &commands);
    wgpuCommandBufferRelease(commands);
    r.map = startMapRead(r.buffer, r.size);
    return r;
}

static bool canRead(BufferHandle* handle, uint64_t offset, uint64_t length, void* data) {
    return data && offset <= handle->size && length <= handle->size - offset;
}

bool Buffer::download(uint64_t offset, uint64_t length, void* data) {
    auto* handle = static_cast<BufferHandle*>(native);
    if (!canRead(handle, offset, length, data)) return false;
    if (length == 0) return true;
    // The map resolves once the GPU has finished the copy.
    BufferReadback r = startRead(handle, offset, length);
    if (r.map) waitForAsync(r.map->result, "Buffer::download");
    return r.finish(true, data);
}

void Buffer::downloadAsync(uint64_t offset, uint64_t length, void* data,
                           std::function<void(bool)> callback) {
    auto* handle = static_cast<BufferHandle*>(native);
    const bool valid = canRead(handle, offset, length, data);
    BufferReadback r;
    if (valid && length > 0) r = startRead(handle, offset, length);
    handle->deviceData->events.add([map = r.map] { return !map || map->result.done; },
                                   [r, data, valid, length, callback = std::move(callback)](bool ok) {
                                       ok = length == 0 ? ok && valid : r.finish(ok, data);
                                       if (callback) callback(ok);
                                   });
}

// One queue: what is submitted from now on sees it.
void Buffer::uploadAsync(uint64_t offset, uint64_t length, const void* data, std::function<void(bool)> callback) {
    const bool uploaded = upload(offset, length, const_cast<void*>(data));
    if (auto* d = static_cast<BufferHandle*>(native)->deviceData)
        d->events.add([] { return true; }, [uploaded, callback = std::move(callback)](bool ok) { if (callback) callback(ok && uploaded); });
}
