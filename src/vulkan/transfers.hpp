#pragma once

#include <cstdint>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <vector>
#include <vulkan/vulkan.h>

namespace systems::leal::campello_gpu {

    struct DeviceData;

    /**
     * What the GPU has finished, and everything that waits for it.
     *
     * Every submission to the queue gets the next serial. The queue signals
     * fences in submission order, so "serial n is done" covers all before it.
     * On top of that:
     *  - run(): one-shot copies (uploads, downloads), without waiting;
     *  - staging memory for uploads, reused once the GPU has read it;
     *  - dropped objects, destroyed once no submission can use them.
     *
     * `mutex` is DeviceData::gpu_mutex. Only waitFor() waits, and never
     * while holding it: other threads keep submitting meanwhile.
     */
    class Transfers {
    public:
        struct StagingBlock {
            VkBuffer       buffer = VK_NULL_HANDLE;
            VkDeviceMemory memory = VK_NULL_HANDLE;
            uint8_t*       mapped = nullptr;
            VkDeviceSize   size = 0, used = 0;
            uint32_t       writers = 0;     // reserved, not submitted yet
            uint64_t       lastSerial = 0;  // the last copy that reads it
        };
        struct Staging {
            StagingBlock* block = nullptr;
            VkDeviceSize  offset = 0;
            uint8_t*      data = nullptr;
            explicit operator bool() const { return block != nullptr; }
        };
        /// Handles of a dropped object (null ones are skipped).
        struct Dropped {
            VkImageView    view = VK_NULL_HANDLE;
            VkImage        image = VK_NULL_HANDLE;
            VkBuffer       buffer = VK_NULL_HANDLE;
            VkDeviceMemory memory = VK_NULL_HANDLE;
            VkFence        fence = VK_NULL_HANDLE;
        };

        void init(VkDevice device, VkQueue queue, VkCommandPool pool,
                  const VkPhysicalDeviceMemoryProperties& memory, std::mutex* gpuMutex);

        // ── Under `mutex` ──

        /// A submission was made that signals `ringFence` when done. Its serial.
        uint64_t submittedFrame(VkFence ringFence);
        /// `ringFence` was seen signaled and is about to be reset.
        void reusingFrame(VkFence ringFence);
        /// Records with `record`, submits. The serial, or 0 on failure.
        uint64_t run(const std::function<void(VkCommandBuffer)>& record);
        /// run() read `staging` up to `serial` (0: it was not used).
        void release(Staging staging, uint64_t serial);
        /// Command buffers being recorded (or not submitted yet) may use
        /// objects dropped now: those wait until all of them are over.
        void beginRecording() { ++recordings; }
        void endRecording();
        uint64_t lastSubmitted() const { return submitted; }

        // ── Takes `mutex` ──

        /// Never waits.
        bool isDone(uint64_t serial);
        /// Blocks until `serial` is done. `function`: see WaitScope.
        void waitFor(uint64_t serial, const char* function);
        /// Everything submitted so far.
        void waitForAll(const char* function);
        /// Mapped, coherent memory to copy from; false when out of memory.
        Staging reserve(VkDeviceSize size);
        void drop(const Dropped& dropped);
        /// Destroys what the GPU is done with. Never waits.
        void collect();
        /// The device is idle and going away.
        void shutdown();

    private:
        struct Fence {
            VkDevice device;
            VkFence  fence;
            Fence(VkDevice d, VkFence f) : device(d), fence(f) {}
            Fence(const Fence&) = delete;
            ~Fence() { vkDestroyFence(device, fence, nullptr); }
        };
        struct Running {
            uint64_t               serial;
            VkFence                fence;
            std::shared_ptr<Fence> owned;  // null: a ring fence
            VkCommandBuffer        cmd = VK_NULL_HANDLE;
        };

        VkDevice      device = VK_NULL_HANDLE;
        VkQueue       queue = VK_NULL_HANDLE;
        VkCommandPool pool = VK_NULL_HANDLE;
        const VkPhysicalDeviceMemoryProperties* memoryProperties = nullptr;
        std::mutex*   mutex = nullptr;

        uint64_t            submitted = 0;
        uint64_t            completed = 0;
        std::deque<Running> running;
        uint32_t            recordings = 0;

        std::vector<std::unique_ptr<StagingBlock>> blocks;
        StagingBlock*                              current = nullptr;
        std::vector<Dropped>                       droppedWhileRecording;
        std::deque<std::pair<uint64_t, Dropped>>   dropped;

        void poll();
        void finishThrough(size_t index);
        void destroyBlock(StagingBlock& block);
        void destroy(const Dropped& dropped);
        bool idle(const StagingBlock& b) const { return b.writers == 0 && b.lastSerial <= completed; }
    };

} // namespace systems::leal::campello_gpu
