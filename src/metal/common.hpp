#pragma once

#include <TargetConditionals.h>
#include "Metal.hpp"
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <memory>
#include <mutex>
#include <vector>
#include <string>
#include <campello_gpu/metrics.hpp>
#include <campello_gpu/surface.hpp>
#include <campello_gpu/constants/pixel_format.hpp>
#include "../common/event_queue.hpp"
#include "../common/wait_scope.hpp"

// Forward declarations for Metal classes
namespace MTL {
    class Device;
    class CommandQueue;
    class Buffer;
    class Texture;
}

namespace systems::leal::campello_gpu {

/**
 * @brief RAII wrapper around NSAutoreleasePool.
 *
 * The Metal-cpp wrapper follows Objective-C memory rules: methods whose names do
 * not begin with alloc/new/copy return autoreleased objects. Public campello_gpu
 * entry points instantiate this helper so those transient objects are drained
 * before returning to the caller, preventing leaks when the caller has no active
 * autorelease pool (background threads, dispatch queues, non-AppKit consumers).
 */
class MetalAutoreleasePool {
    NS::AutoreleasePool *pool;
public:
    MetalAutoreleasePool()
        : pool(NS::AutoreleasePool::alloc()->init()) {}
    ~MetalAutoreleasePool() {
        if (pool) pool->drain();
    }

    MetalAutoreleasePool(const MetalAutoreleasePool&) = delete;
    MetalAutoreleasePool& operator=(const MetalAutoreleasePool&) = delete;
    MetalAutoreleasePool(MetalAutoreleasePool&&) = delete;
    MetalAutoreleasePool& operator=(MetalAutoreleasePool&&) = delete;
};

/**
 * @brief Metal-specific fence data — pure CPU-side synchronization.
 *
 * Metal does not expose lightweight binary fences, so we use a condition
 * variable signaled from the command buffer's addCompletedHandler.
 */
struct MetalFenceData {
    std::atomic<bool> signaled{true};  // start signaled so first frame doesn't block
    // Set from the command buffer's addCompletedHandler when its status is
    // MTLCommandBufferStatusError (e.g. a driver-level GPU timeout under load)
    // instead of Completed. Metal invokes completed handlers on failure just
    // as on success, so without this a failed submission would signal the
    // fence exactly like a successful one -- the caller's wait() would return
    // normally and it would read back whatever was already sitting in the
    // destination buffer (stale data from a prior submission, not this one's
    // actual output) with no indication anything went wrong.
    std::atomic<bool> failed{false};
    // Human-readable reason for `failed`, e.g. "Caused GPU Timeout Error
    // (...)" from MTLCommandBuffer::error()->localizedDescription() -- set
    // once, before `failed` flips true and before signal(), so it's safe to
    // read after observing `failed` without additional locking.
    std::string failureReason;
    mutable std::mutex mutex;
    std::condition_variable cv;

    // Under the mutex: wait() checks `signaled` and goes to sleep holding it,
    // so a signal between the two would otherwise find nobody waiting yet
    // and its notify would be lost -- the waiter would then sleep forever
    // (or until its timeout) on a fence that's already signaled.
    void signal() {
        {
            std::lock_guard<std::mutex> lock(mutex);
            signaled.store(true, std::memory_order_release);
        }
        cv.notify_all();
    }
};

/// The command buffer commits of a device that the GPU hasn't finished.
/// Shared with the completed handlers, which may run after the device is gone.
struct MetalPacing {
    // As many as Metal's own default limit, past which it blocks.
    static constexpr uint32_t kMaxUnfinished = 64;
    // The queue's limit, so far up that uploads and downloads never reach it.
    static constexpr uint32_t kQueueLimit = 4096;

    std::mutex              mutex;
    std::condition_variable cv;
    uint32_t                unfinished = 0;  // Device::submit() ones

    void finished() {
        {
            std::lock_guard<std::mutex> lock(mutex);
            --unfinished;
        }
        cv.notify_all();
    }
};

inline bool isFinished(MTL::CommandBuffer *cmd) {
    return !cmd || cmd->status() >= MTL::CommandBufferStatusCompleted;
}

/// Waits for a committed command buffer. `function`: see WaitScope.
inline void waitUntilFinished(MTL::CommandBuffer *cmd, const char *function) {
    if (isFinished(cmd)) return;
    detail::WaitScope wait(function);
    cmd->waitUntilCompleted();
}

using MetalCommands = NS::SharedPtr<MTL::CommandBuffer>;

/**
 * @brief Metal-specific device data structure.
 * 
 * This contains all the Metal device state including counters and metrics.
 * It's defined in a header so that both device.cpp and handle headers can use it.
 */
struct MetalDeviceData {
    MTL::Device       *device;
    MTL::CommandQueue *commandQueue;

    std::shared_ptr<MetalPacing> pacing = std::make_shared<MetalPacing>();
    // Results waiting for Device::processEvents().
    detail::EventQueue events;

    /// Commits; every commit to the queue goes through here. The queue
    /// finishes in order, so once the last one is done all are.
    void commit(MTL::CommandBuffer *cmd) {
        std::lock_guard<std::mutex> lock(lastCommitMutex);
        commitUploads();
        cmd->commit();
        lastCommit = NS::RetainPtr(cmd);
    }
    MetalCommands committedLast() {
        std::lock_guard<std::mutex> lock(lastCommitMutex);
        commitUploads();
        return lastCommit;
    }

    /// Encodes an upload of `bytes` with `encode(blit encoder)`. Uploads share
    /// one command buffer, committed ahead of the next one: each costs the
    /// GPU as much as a small copy itself. False on failure.
    template <typename Encode>
    bool upload(uint64_t bytes, Encode &&encode) {
        std::lock_guard<std::mutex> lock(lastCommitMutex);
        if (!uploads) {
            auto *cmd = commandQueue->commandBuffer();
            uploadEncoder = cmd ? NS::RetainPtr(cmd->blitCommandEncoder()) : NS::SharedPtr<MTL::BlitCommandEncoder>();
            if (!uploadEncoder) return false;
            uploads = NS::RetainPtr(cmd);
            uploadBytes = 0;
        }
        encode(uploadEncoder.get());
        uploadBytes += bytes;
        if (uploadBytes >= kMaxPendingBytes) commitUploads();
        return true;
    }
    /// Commits the uploads that nothing was committed after.
    void flushUploads() {
        std::lock_guard<std::mutex> lock(lastCommitMutex);
        commitUploads();
    }
    // Under lastCommitMutex.
    void commitUploads() {
        if (!uploads) return;
        uploadEncoder->endEncoding();
        uploads->commit();
        lastCommit = uploads;
        uploadEncoder.reset();
        uploads.reset();
    }
    static constexpr uint64_t kMaxPendingBytes = 8ull << 20;
    MetalCommands                           uploads;  // encoded, not committed
    NS::SharedPtr<MTL::BlitCommandEncoder>  uploadEncoder;
    uint64_t                                uploadBytes = 0;
    std::mutex    lastCommitMutex;
    MetalCommands lastCommit;

    // copyExternalImageToTexture() state (external_image.mm), created on first use.
    void *externalImageConverter = nullptr;

    // Drawable scheduled via Device::scheduleNextPresent() — consumed on the
    // next Device::submit() call to attach presentDrawable: before commit().
    // Written from the raster thread (real per-frame drawable) AND from the
    // UI thread (drawInMTKView:'s "buildFrame skipped" path calls
    // scheduleNextPresent(nullptr) to avoid a dangling pointer) -- guard
    // every read/release/retain/store of this field with
    // pendingPresentDrawableMutex, or the two threads' unsynchronized
    // read-release-retain-store sequences can double-release the same
    // MTL::Drawable*, crashing later inside Metal's own presentDrawable:
    // completion machinery when it touches the already-freed drawable.
    void*      pendingPresentDrawable = nullptr;
    std::mutex pendingPresentDrawableMutex;

    // Resource counters
    std::atomic<uint32_t> bufferCount{0};
    std::atomic<uint32_t> textureCount{0};
    std::atomic<uint32_t> renderPipelineCount{0};
    std::atomic<uint32_t> computePipelineCount{0};
    std::atomic<uint32_t> rayTracingPipelineCount{0};
    std::atomic<uint32_t> accelerationStructureCount{0};
    std::atomic<uint32_t> shaderModuleCount{0};
    std::atomic<uint32_t> samplerCount{0};
    std::atomic<uint32_t> bindGroupCount{0};
    std::atomic<uint32_t> bindGroupLayoutCount{0};
    std::atomic<uint32_t> pipelineLayoutCount{0};
    std::atomic<uint32_t> querySetCount{0};
    
    // Command stats
    std::atomic<uint64_t> commandsSubmitted{0};
    std::atomic<uint64_t> renderPasses{0};
    std::atomic<uint64_t> computePasses{0};
    std::atomic<uint64_t> rayTracingPasses{0};
    std::atomic<uint64_t> drawCalls{0};
    std::atomic<uint64_t> dispatchCalls{0};
    std::atomic<uint64_t> traceRaysCalls{0};
    std::atomic<uint64_t> copies{0};
    
    // Phase 2: Resource memory tracking (bytes)
    std::atomic<uint64_t> bufferBytes{0};
    std::atomic<uint64_t> textureBytes{0};
    std::atomic<uint64_t> accelerationStructureBytes{0};
    std::atomic<uint64_t> shaderModuleBytes{0};
    std::atomic<uint64_t> querySetBytes{0};
    
    // Phase 2: Peak memory tracking
    std::atomic<uint64_t> peakBufferBytes{0};
    std::atomic<uint64_t> peakTextureBytes{0};
    std::atomic<uint64_t> peakAccelerationStructureBytes{0};
    std::atomic<uint64_t> peakTotalBytes{0};
    
    // Phase 3: GPU pass timing (nanoseconds)
    std::atomic<uint64_t> renderPassTimeNs{0};
    std::atomic<uint64_t> computePassTimeNs{0};
    std::atomic<uint64_t> rayTracingPassTimeNs{0};
    std::atomic<uint32_t> renderPassSampleCount{0};
    std::atomic<uint32_t> computePassSampleCount{0};
    std::atomic<uint32_t> rayTracingPassSampleCount{0};
    
    // GPU timestamp calibration (for converting GPU ticks to nanoseconds)
    std::atomic<uint64_t> gpuTimestampNumerator{1};
    std::atomic<uint64_t> gpuTimestampDenominator{1};
    
    // Timestamp query buffer for pass-level timing
    MTL::Buffer* timestampQueryBuffer = nullptr;  // Stores GPU timestamps
    std::atomic<uint32_t> nextTimestampQueryIndex{0};
    
    // Phase 3: Memory budget and pressure management
    MemoryBudget memoryBudget;
    MemoryPressureCallback memoryPressureCallback;
    std::atomic<MemoryPressureLevel> lastPressureLevel{MemoryPressureLevel::Normal};
};

/**
 * @brief Translates a campello_gpu PixelFormat to its Metal equivalent.
 *
 * campello_gpu::PixelFormat values are numbered to match MTL::PixelFormat
 * directly wherever a real Metal format exists, so most formats are a raw
 * cast. `depth24plus_stencil8` is the exception: it maps to
 * MTLPixelFormatDepth24Unorm_Stencil8, an *optional* Metal format
 * (gated by `isDepth24Stencil8PixelFormatSupported`) that most Apple
 * Silicon / paravirtualized devices don't support. Per WebGPU semantics,
 * "depth24plus" only promises *at least* 24 bits of depth, so on devices
 * without the optional format we substitute the always-supported
 * Depth32Float_Stencil8 instead of handing Metal an unusable format.
 */
// Releases MetalDeviceData::externalImageConverter (external_image.mm).
void destroyMetalExternalImageConverter(MetalDeviceData *d);

// Whether the device has MTLPixelFormatDepth24Unorm_Stencil8. Only macOS has
// the format, and the query: on iOS, iPadOS, tvOS and visionOS the device
// doesn't answer -isDepth24Stencil8PixelFormatSupported and the app dies
// with an unrecognized selector.
inline bool supportsDepth24Stencil8(MTL::Device *device) {
#if TARGET_OS_OSX
    return device && device->depth24Stencil8PixelFormatSupported();
#else
    (void)device;
    return false;
#endif
}

/// Cube array textures: every Mac, and Apple GPUs from the A11 on.
/// Not asked on a Mac: the virtual GPU of hosted macOS runners has them but
/// reports neither family.
inline bool supportsCubeArrays(MTL::Device *device) {
#if TARGET_OS_IPHONE
    return device->supportsFamily(MTL::GPUFamilyApple4) || device->supportsFamily(MTL::GPUFamilyMac2);
#else
    (void)device;
    return true;
#endif
}

inline MTL::PixelFormat toMTLPixelFormat(MTL::Device *device, PixelFormat format) {
    if (format == PixelFormat::depth24plus_stencil8 && device && !supportsDepth24Stencil8(device)) {
        return MTL::PixelFormatDepth32Float_Stencil8;
    }
    return (MTL::PixelFormat)format;
}

// One per Surface. On Metal the "swapchain" is the CAMetalLayer's drawable
// pool: acquireNextTexture() takes a drawable from it, and schedulePresent()
// hands that drawable to one specific command buffer with presentDrawable:.
// Each surface keeps its own state, so there is no device-wide slot (unlike
// MetalDeviceData::pendingPresentDrawable), and two windows can't present each
// other's drawables.
struct MetalSurfaceData {
    CA::MetalLayer    *layer    = nullptr;  // retained
    CA::MetalDrawable *drawable = nullptr;  // retained; acquired but not yet presented
    // Surface::setNextPresentId() / setNextPresentTime(): for the next
    // schedulePresent() only.
    uint32_t nextPresentId     = 0;
    uint64_t nextPresentTimeNs = 0;
    // Display times of tagged presents, filled by the drawables' presented
    // handlers (any thread), drained by getPastPresentTimings(). Shared with
    // the handlers, which can run after the surface is gone.
    struct Timings {
        std::mutex                 mutex;
        std::vector<PresentTiming> done;
    };
    std::shared_ptr<Timings> timings = std::make_shared<Timings>();
    // The contract is one thread per surface. The mutex also makes it safe to
    // destroy a surface on the UI thread while its raster thread acquires
    // (window close), and costs nothing next to nextDrawable().
    std::mutex mutex;
};

} // namespace systems::leal::campello_gpu
