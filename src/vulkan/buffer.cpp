#include <cstring>
#include <memory>
#include <mutex>
#include <campello_gpu/buffer.hpp>
#include "buffer_handle.hpp"
#include "common.hpp"

using namespace systems::leal::campello_gpu;

std::shared_ptr<VulkanBufferHandle> systems::leal::campello_gpu::createReadback(DeviceData *deviceData, uint64_t size) {
    VulkanBufferHandle *handle = createBufferHandle(
        deviceData, size, (BufferUsage)((int)BufferUsage::mapRead | (int)BufferUsage::copyDst), /*counted=*/false);
    if (!handle) return nullptr;
    return std::shared_ptr<VulkanBufferHandle>(handle, [](VulkanBufferHandle *h) { releaseBufferHandle(h, /*counted=*/false); });
}

void systems::leal::campello_gpu::releaseBufferHandle(VulkanBufferHandle *data, bool counted) {
    if (counted) {
        data->deviceData->bufferCount--;
        data->deviceData->bufferBytes.fetch_sub(data->allocatedSize);
    }
    Transfers::Dropped dropped;
    dropped.buffer = data->buffer;
    dropped.memory = data->memory;
    data->deviceData->transfers.drop(dropped);
    delete data;
}

Buffer::Buffer(void *pd) {
    this->native = pd;
}

Buffer::~Buffer() {
    releaseBufferHandle((VulkanBufferHandle *)this->native, /*counted=*/true);
}

uint64_t Buffer::getLength() {
    auto data = (VulkanBufferHandle *)this->native;
    return data->size;
}

bool Buffer::upload(uint64_t offset, uint64_t length, void *data) {
    auto handle = (VulkanBufferHandle *)this->native;
    if (offset > handle->size || length > handle->size - offset) return false;
    if (length == 0) return true;
    if (!data) return false;

    // Host-visible buffers (including device-local|host-visible UMA heaps) can be
    // mapped directly. Pure device-local buffers go through a staging copy.
    if (handle->isHostVisible) {
        // Both vkMapMemory()'s offset and vkFlushMappedMemoryRanges()'s
        // range must be nonCoherentAtomSize-aligned in general (a raw
        // `[offset, offset+length)` -- e.g. a 372-byte uniform buffer write
        // -- satisfies neither): round the mapped/flushed range outward to
        // the atom boundary (down for the start, up for the end), clamped
        // to the allocation so it never runs past the end of the memory
        // (VUID-VkMappedMemoryRange-size-01390 and -00685). The actual
        // memcpy still only ever touches the caller's real
        // [offset, offset+length) within that wider mapping.
        VkDeviceSize atom = handle->deviceData ? handle->deviceData->nonCoherentAtomSize : 1;
        if (atom == 0) atom = 1;
        VkDeviceSize alignedOffset = (offset / atom) * atom;
        VkDeviceSize alignedEnd    = ((offset + length + atom - 1) / atom) * atom;
        if (alignedEnd > handle->allocatedSize) alignedEnd = handle->allocatedSize;
        VkDeviceSize mapSize = alignedEnd - alignedOffset;

        void *p;
        if (vkMapMemory(handle->device, handle->memory, alignedOffset, mapSize, 0, &p) != VK_SUCCESS) {
            return false;
        }

        memcpy((uint8_t *)p + (offset - alignedOffset), data, length);

        VkMappedMemoryRange range;
        range.sType  = VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE;
        range.pNext  = nullptr;
        range.memory = handle->memory;
        range.offset = alignedOffset;
        range.size   = mapSize;
        vkFlushMappedMemoryRanges(handle->device, 1, &range);

        vkUnmapMemory(handle->device, handle->memory);
        return true;
    }

    DeviceData *d = handle->deviceData;
    d->transfers.collect();
    Transfers::Staging staging = d->transfers.reserve(length);
    if (!staging) return false;
    memcpy(staging.data, data, length);

    std::lock_guard<std::mutex> lock(d->gpu_mutex);
    const uint64_t serial = d->transfers.record(length, [&](VkCommandBuffer cmd) {
        // In order with the work before and after it, which nobody waits for.
        VkMemoryBarrier barrier{};
        barrier.sType         = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
        barrier.srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT;
        barrier.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                             0, 1, &barrier, 0, nullptr, 0, nullptr);
        VkBufferCopy region{staging.offset, offset, length};
        vkCmdCopyBuffer(cmd, staging.block->buffer, handle->buffer, 1, &region);
        barrier.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        barrier.dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                             0, 1, &barrier, 0, nullptr, 0, nullptr);
    });
    d->transfers.release(staging, serial);
    return serial != 0;
}

// As upload(): the mapped and invalidated range rounded out to
// nonCoherentAtomSize, clamped to the allocation. Cached memory (mapRead
// buffers' first choice) may not be coherent, and then an unaligned range is
// invalid (VUID-VkMappedMemoryRange-offset-00687).
bool systems::leal::campello_gpu::readHostVisible(VulkanBufferHandle *handle, uint64_t offset, uint64_t length,
                                                  void *data) {
    VkDeviceSize atom = handle->deviceData ? handle->deviceData->nonCoherentAtomSize : 1;
    if (atom == 0) atom = 1;
    VkDeviceSize alignedOffset = (offset / atom) * atom;
    VkDeviceSize alignedEnd    = ((offset + length + atom - 1) / atom) * atom;
    if (alignedEnd > handle->allocatedSize) alignedEnd = handle->allocatedSize;
    VkDeviceSize mapSize = alignedEnd - alignedOffset;

    void *p;
    if (vkMapMemory(handle->device, handle->memory, alignedOffset, mapSize, 0, &p) != VK_SUCCESS) {
        return false;
    }

    VkMappedMemoryRange range;
    range.sType  = VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE;
    range.pNext  = nullptr;
    range.memory = handle->memory;
    range.offset = alignedOffset;
    range.size   = mapSize;
    vkInvalidateMappedMemoryRanges(handle->device, 1, &range);

    memcpy(data, (const uint8_t *)p + (offset - alignedOffset), length);
    vkUnmapMemory(handle->device, handle->memory);
    return true;
}

// Where a download reads: the buffer itself, or the copy made for it, once
// `serial` is done.
struct PendingRead {
    std::shared_ptr<VulkanBufferHandle> readback;  // null: the buffer itself
    uint64_t                      serial = 0;
    bool                          ok = false;
};

static PendingRead startRead(VulkanBufferHandle *handle, uint64_t offset, uint64_t length) {
    DeviceData *d = handle->deviceData;
    PendingRead r;
    if (offset > handle->size || length > handle->size - offset) return r;
    if (handle->isHostVisible) {
        r.serial = handle->lastCopy ? uint64_t(*handle->lastCopy) : d->transfers.lastSubmitted();
        r.ok = true;
        return r;
    }
    r.readback = createReadback(d, length);
    if (!r.readback) return r;
    std::lock_guard<std::mutex> lock(d->gpu_mutex);
    r.serial = d->transfers.run([&](VkCommandBuffer cmd) {
        VkMemoryBarrier barrier{};
        barrier.sType         = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
        barrier.srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT;
        barrier.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                             0, 1, &barrier, 0, nullptr, 0, nullptr);
        VkBufferCopy region{offset, 0, length};
        vkCmdCopyBuffer(cmd, handle->buffer, r.readback->buffer, 1, &region);
        barrier.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        barrier.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT,
                             0, 1, &barrier, 0, nullptr, 0, nullptr);
    });
    r.ok = r.serial != 0;
    return r;
}

bool Buffer::download(uint64_t offset, uint64_t length, void *data) {
    auto handle = (VulkanBufferHandle *)this->native;
    if (length == 0) return true;
    if (!data) return false;
    PendingRead r = startRead(handle, offset, length);
    if (!r.ok) return false;
    handle->deviceData->transfers.waitFor(r.serial, "Buffer::download");
    return r.readback ? readHostVisible(r.readback.get(), 0, length, data)
                      : readHostVisible(handle, offset, length, data);
}

void Buffer::downloadAsync(uint64_t offset, uint64_t length, void *data,
                           std::function<void(bool)> callback) {
    auto handle = (VulkanBufferHandle *)this->native;
    DeviceData *d = handle->deviceData;
    PendingRead r;
    r.ok = length == 0;
    if (length > 0 && data) r = startRead(handle, offset, length);
    d->events.add([d, serial = r.serial] { return d->transfers.isDone(serial); },
                  [r, self = shared_from_this(), handle, offset, length, data,
                   callback = std::move(callback)](bool ok) {
                      ok = ok && r.ok;
                      if (ok && length > 0) {
                          ok = r.readback ? readHostVisible(r.readback.get(), 0, length, data)
                                          : readHostVisible(handle, offset, length, data);
                      }
                      if (callback) callback(ok);
                  });
}

void Buffer::uploadAsync(uint64_t offset, uint64_t length, const void *data, std::function<void(bool)> callback) {
    auto handle = (VulkanBufferHandle *)native;
    DeviceData *d = handle->deviceData;
    const bool valid = data && length > 0 && offset <= handle->size && length <= handle->size - offset;
    if (!valid || handle->isHostVisible || !d->hasCopyQueue()) {
        const bool uploaded = upload(offset, length, const_cast<void *>(data));
        d->events.add([] { return true; }, [uploaded, callback = std::move(callback)](bool ok) {
            if (callback) callback(ok && uploaded);
        });
        return;
    }

    // As in Texture::uploadAsync().
    const bool families = d->copyQueueFamily != d->queueFamilyIndex;
    VkBufferMemoryBarrier handOver{};
    handOver.sType               = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
    handOver.srcQueueFamilyIndex = families ? d->copyQueueFamily : VK_QUEUE_FAMILY_IGNORED;
    handOver.dstQueueFamilyIndex = families ? d->queueFamilyIndex : VK_QUEUE_FAMILY_IGNORED;
    handOver.buffer              = handle->buffer;
    handOver.offset              = offset;
    handOver.size                = length;

    uint64_t serial = 0;
    d->copyTransfers.collect();
    if (Transfers::Staging staging = d->copyTransfers.reserve(length)) {
        memcpy(staging.data, data, length);
        std::lock_guard<std::mutex> lock(d->copyMutex);
        serial = d->copyTransfers.record(length, [&](VkCommandBuffer cmd) {
            VkBufferCopy region{staging.offset, offset, length};
            vkCmdCopyBuffer(cmd, staging.block->buffer, handle->buffer, 1, &region);
            VkBufferMemoryBarrier release = handOver;
            release.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
            vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,
                                 0, 0, nullptr, 1, &release, 0, nullptr);
        });
        d->copyTransfers.release(staging, serial);
    }
    d->whenCopied(serial, [self = shared_from_this(), handOver](VkCommandBuffer cmd) {
        VkBufferMemoryBarrier acquire = handOver;
        acquire.dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                             0, 0, nullptr, 1, &acquire, 0, nullptr);
    }, [callback = std::move(callback)](bool ok) { if (callback) callback(ok); });
}
