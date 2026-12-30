#include "Metal.hpp"
#include "common.hpp"
#include <campello_gpu/buffer.hpp>
#include "buffer_handle.hpp"

using namespace systems::leal::campello_gpu;

Buffer::Buffer(void *pd) {
    native = pd;
}

Buffer::~Buffer() {
    if (native != nullptr) {
        auto handle = (MetalBufferHandle *)native;
        
        // Phase 2: Update memory tracking
        if (handle->deviceData) {
            handle->deviceData->bufferCount--;
            handle->deviceData->bufferBytes.fetch_sub(handle->size);
        }
        
        handle->buffer->release();
        delete handle;
    }
}

uint64_t Buffer::getLength() {
    auto handle = (MetalBufferHandle *)native;
    return handle->buffer->length();
}

bool Buffer::upload(uint64_t offset, uint64_t size, void *data) {
    MetalAutoreleasePool pool;
    auto handle = (MetalBufferHandle *)native;
    const uint64_t length = handle->buffer->length();
    if (offset > length || size > length - offset) return false;
    if (size == 0) return true;
    if (!data) return false;
    uint8_t *dst = (uint8_t *)(handle->buffer->contents());
    memcpy(dst+offset,data, size);

    // Only managed buffers (macOS) keep a GPU copy to tell about the change;
    // Metal aborts on didModifyRange: for shared ones, the only kind on iOS.
    if (handle->buffer->storageMode() == MTL::StorageModeManaged)
        handle->buffer->didModifyRange(NS::Range::Make(offset, size));
    return true;
}

// What to wait for before contents() holds what the GPU wrote.
static MetalCommands startRead(MetalBufferHandle *handle, uint64_t offset, uint64_t length, bool &ok) {
    auto *buf = handle->buffer;
    ok = offset <= buf->length() && length <= buf->length() - offset && buf->contents();
    if (!ok) return {};
    // Managed buffers (macOS) keep a CPU copy that Metal updates only when
    // asked to. Shared ones (mapRead / mapWrite, or any on iOS) are one memory.
    if (buf->storageMode() != MTL::StorageModeManaged) return handle->lastWrite();
    auto *cmd  = handle->deviceData->commandQueue->commandBuffer();
    auto *blit = cmd ? cmd->blitCommandEncoder() : nullptr;
    ok = blit != nullptr;
    if (!ok) return {};
    blit->synchronizeResource(buf);
    blit->endEncoding();
    handle->deviceData->commit(cmd);
    return NS::RetainPtr(cmd);
}

static void copyOut(MetalBufferHandle *handle, uint64_t offset, uint64_t length, void *data) {
    memcpy(data, static_cast<const uint8_t *>(handle->buffer->contents()) + offset, length);
}

bool Buffer::download(uint64_t offset, uint64_t length, void *data) {
    if (!native || !data) return false;
    MetalAutoreleasePool pool;
    auto handle = (MetalBufferHandle *)native;
    bool ok = false;
    MetalCommands commands = startRead(handle, offset, length, ok);
    if (!ok) return false;
    waitUntilFinished(commands.get(), "Buffer::download");
    copyOut(handle, offset, length, data);
    return true;
}

void Buffer::downloadAsync(uint64_t offset, uint64_t length, void *data,
                           std::function<void(bool)> callback) {
    MetalAutoreleasePool pool;
    auto handle = (MetalBufferHandle *)native;
    bool started = false;
    MetalCommands commands;
    if (data) commands = startRead(handle, offset, length, started);
    handle->deviceData->events.add(
        [commands] { return isFinished(commands.get()); },
        [started, self = shared_from_this(), handle, offset, length, data, callback = std::move(callback)](bool ok) {
            ok = ok && started;
            if (ok) copyOut(handle, offset, length, data);
            if (callback) callback(ok);
        });
}

// One queue: what is submitted from now on sees it.
void Buffer::uploadAsync(uint64_t offset, uint64_t length, const void* data, std::function<void(bool)> callback) {
    const bool uploaded = upload(offset, length, const_cast<void*>(data));
    if (auto* d = static_cast<MetalBufferHandle *>(native)->deviceData)
        d->events.add([] { return true; }, [uploaded, callback = std::move(callback)](bool ok) { if (callback) callback(ok && uploaded); });
}
