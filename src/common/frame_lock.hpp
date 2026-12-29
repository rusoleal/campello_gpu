#pragma once

#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <mutex>
#include <thread>
#include "wait_scope.hpp"

namespace systems::leal::campello_gpu::detail {

    /**
     * One recording at a time, for a device with a window of its own.
     *
     * createDevice() with a native window makes a swapchain that belongs to
     * the device: its images and its rebuilding assume that. So there,
     * createCommandEncoder() acquires this, and it's released when that
     * encoder's command buffer is submitted (or given up). Without a window,
     * which is how campello_widgets and anything that uses Surface works,
     * threads record at the same time and nobody takes it.
     *
     * Recursive for the owning thread (it may create a second encoder before
     * submitting the first), and releasable from any thread.
     */
    class FrameLock {
        std::mutex              mutex;
        std::condition_variable released;
        std::thread::id         owner;      // default id = unowned
        uint32_t                depth = 0;  // outstanding holds by the owner
    public:
        /// Waits, `timeoutNs` at most, until no other thread is recording.
        /// False on timeout (the caller skips the frame), or at once if it
        /// would wait and `mayWait` is false.
        bool acquire(bool mayWait, uint64_t timeoutNs) {
            std::unique_lock<std::mutex> lock(mutex);
            const auto self = std::this_thread::get_id();
            auto free = [&] { return depth == 0 || owner == self; };
            if (!free()) {
                if (!mayWait) return false;
                WaitScope wait("Device::createCommandEncoder");
                if (!released.wait_for(lock, std::chrono::nanoseconds(timeoutNs), free)) return false;
            }
            owner = self;
            ++depth;
            return true;
        }

        /// Releases one hold (from any thread).
        void release() {
            {
                std::lock_guard<std::mutex> lock(mutex);
                if (depth == 0) return;
                if (--depth == 0) owner = std::thread::id();
            }
            released.notify_all();
        }
    };

} // namespace systems::leal::campello_gpu::detail
