#define NOMINMAX
#include "common.hpp"
#include <campello_gpu/buffer.hpp>
#include <cstring>

using namespace systems::leal::campello_gpu;

Buffer::Buffer(void* pd) : native(pd) {}

Buffer::~Buffer() {
    if (!native) return;
    auto* h = static_cast<BufferHandle*>(native);
    
    // Phase 2: Update memory tracking
    if (h->deviceData) {
        h->deviceData->bufferCount--;
        h->deviceData->bufferBytes.fetch_sub(h->allocatedSize);
    }
    
    if (h->resource) {
        // Released, or kept for the next buffer of its size, once the GPU can
        // no longer be using it (DeviceData::deferRelease()).
        if (h->mapped && !h->reuseCapacity) h->resource->Unmap(0, nullptr);
        if (h->deviceData) h->deviceData->deferRelease(h->resource, {h->resource, h->mapped, h->memory, h->reuseCapacity});
        else h->resource->Release();
    }
    delete h;
}

uint64_t Buffer::getLength() {
    if (!native) return 0;
    return static_cast<BufferHandle*>(native)->size;
}

bool Buffer::upload(uint64_t offset, uint64_t length, void* data) {
    if (!native) return false;
    auto* h = static_cast<BufferHandle*>(native);
    if (offset > h->size || length > h->size - offset) return false;
    if (length == 0) return true;
    if (!data) return false;
    if (h->mapped) {
        std::memcpy(static_cast<uint8_t*>(h->mapped) + offset, data, length);
        return true;
    }
    // In the GPU's memory: copied into from a staging buffer, as
    // Texture::upload() does. It's in COMMON (Device::createBuffer()), which
    // promotes to COPY_DEST; back to it, as more copies may follow.
    if (h->isReadback || !h->deviceData) return false;
    return h->deviceData->transfers.upload(length,
        [&](uint8_t* staging) { std::memcpy(staging, data, length); },
        [&](ID3D12GraphicsCommandList* list, ID3D12Resource* staging, UINT64 stagingOffset) {
            list->CopyBufferRegion(h->resource, offset, staging, stagingOffset, length);
            BufferStates::barrier(list, h->resource, D3D12_RESOURCE_STATE_COPY_DEST);
        }) != 0;
}

// The copy a download reads, for buffers the CPU can't read directly.
static std::shared_ptr<DeviceData::Readback> startRead(BufferHandle* h, uint64_t offset, uint64_t length) {
    return h->deviceData->transfers.readBack(length, [&](ID3D12GraphicsCommandList* list, ID3D12Resource* readback) {
        list->CopyBufferRegion(readback, 0, h->resource, offset, length);
    });
}

static bool canRead(BufferHandle* h, uint64_t offset, uint64_t length, void* data) {
    return data && h->resource && h->deviceData && offset <= h->size && length <= h->size - offset;
}

bool Buffer::download(uint64_t offset, uint64_t length, void* data) {
    if (!native) return false;
    auto* h = static_cast<BufferHandle*>(native);
    if (!canRead(h, offset, length, data)) return false;
    if (length == 0) return true;

    if (h->isReadback && h->mapped) {
        h->deviceData->waitForFenceValue(*h->lastCopy, "Buffer::download");
        std::memcpy(data, static_cast<uint8_t*>(h->mapped) + offset, length);
        return true;
    }
    auto readback = startRead(h, offset, length);
    if (!readback) return false;
    h->deviceData->transfers.waitFor(readback->serial, "Buffer::download");
    return readback->read(length, [&](const uint8_t* bytes) { std::memcpy(data, bytes, length); });
}

void Buffer::downloadAsync(uint64_t offset, uint64_t length, void* data,
                           std::function<void(bool)> callback) {
    auto* h = static_cast<BufferHandle*>(native);
    DeviceData* d = h->deviceData;
    const bool valid = canRead(h, offset, length, data);
    if (valid && h->isReadback && h->mapped) {
        d->events.add([d, value = h->lastCopy->load()] { return d->isDone(value); },
                      [self = shared_from_this(), h, offset, length, data, callback = std::move(callback)](bool ok) {
                          if (ok) std::memcpy(data, static_cast<uint8_t*>(h->mapped) + offset, length);
                          if (callback) callback(ok);
                      });
        return;
    }
    std::shared_ptr<DeviceData::Readback> readback;
    if (valid && length > 0) readback = startRead(h, offset, length);
    const bool started = readback || (valid && length == 0);
    d->events.add([d, readback] { return !readback || d->transfers.isDone(readback->serial); },
                  [readback, started, length, data, callback = std::move(callback)](bool ok) {
                      ok = ok && started;
                      if (ok && readback) {
                          ok = readback->read(length, [&](const uint8_t* bytes) { std::memcpy(data, bytes, length); });
                      }
                      if (callback) callback(ok);
                  });
}

void Buffer::uploadAsync(uint64_t offset, uint64_t length, const void* data, std::function<void(bool)> callback) {
    auto* h = static_cast<BufferHandle*>(native);
    DeviceData* d = h->deviceData;
    const bool valid = data && length > 0 && offset <= h->size && length <= h->size - offset;
    if (!valid || h->mapped || h->isReadback || !d->copyTransfers.fence) {
        const bool uploaded = upload(offset, length, const_cast<void*>(data));
        d->events.add([] { return true; }, [uploaded, callback = std::move(callback)](bool ok) {
            if (callback) callback(ok && uploaded);
        });
        return;
    }
    // Buffers are in COMMON outside a command list, on every queue.
    const UINT64 serial = d->copyTransfers.upload(length,
        [&](uint8_t* staging) { std::memcpy(staging, data, length); },
        [&](ID3D12GraphicsCommandList* list, ID3D12Resource* staging, UINT64 stagingOffset) {
            list->CopyBufferRegion(h->resource, offset, staging, stagingOffset, length);
        });
    d->events.add([d, serial] { return d->copyTransfers.isDone(serial); },
                  [self = shared_from_this(), serial, callback = std::move(callback)](bool ok) {
                      if (callback) callback(ok && serial != 0);
                  });
}
