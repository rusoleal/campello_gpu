#pragma once

#include <cstdint>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <set>
#include <vector>
#include <vulkan/vulkan.h>
#include "recycler.hpp"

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
     * What it keeps has a lock of its own, held for moments only: whoever
     * uploads or drops something doesn't wait for a thread that is busy with
     * the queue. The queue itself is under `queueMutex`, DeviceData::gpu_mutex,
     * always taken before the other. Only waitFor() waits for the GPU, and
     * holds neither meanwhile.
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
            VkFramebuffer  framebuffer = VK_NULL_HANDLE;
            std::function<void()> other;  // destroys anything else
        };

        void init(VkDevice device, VkQueue queue,
                  const VkPhysicalDeviceMemoryProperties& memory, std::mutex* queueMutex,
                  std::shared_ptr<Recycler> recycler);

        // ── The caller holds `queueMutex` ──

        /// A submission was made that signals `fence` when done. Its serial.
        uint64_t submittedFrame(std::shared_ptr<Recycler::Fence> fence);
        /// Records with `record`, submits. The serial, or 0 on failure.
        /// `signals`: receives the fence of the submission.
        uint64_t run(const std::function<void(VkCommandBuffer)>& record,
                     std::shared_ptr<Recycler::Fence>* signals = nullptr);

        // ── From any thread, with or without `queueMutex` ──

        /// run() read `staging` up to `serial` (0: it was not used).
        void release(Staging staging, uint64_t serial);
        /// A command buffer is being recorded, until endRecording() with the
        /// id: right after its submission, or when it's given up. It may use
        /// objects dropped meanwhile, which wait for it.
        uint64_t beginRecording();
        void endRecording(uint64_t id);
        uint64_t lastSubmitted();
        /// Never waits.
        bool isDone(uint64_t serial);
        /// Blocks until `serial` is done. `function`: see WaitScope. Takes
        /// `queueMutex`: not while holding it. The same for waitForAll().
        void waitFor(uint64_t serial, const char* function);
        /// Everything submitted so far.
        void waitForAll(const char* function);
        /// Mapped, coherent memory to copy from; false when out of memory.
        Staging reserve(VkDeviceSize size);
        void drop(Dropped dropped);
        /// Destroys what the GPU is done with. Never waits.
        void collect();
        /// The device is idle and going away.
        void shutdown();

    private:
        struct Running {
            uint64_t                         serial;
            std::shared_ptr<Recycler::Fence> fence;
            std::shared_ptr<Recycler::Commands> commands;  // null: a frame, not from run()
        };

        VkDevice      device = VK_NULL_HANDLE;
        VkQueue       queue = VK_NULL_HANDLE;
        const VkPhysicalDeviceMemoryProperties* memoryProperties = nullptr;
        std::mutex*   queueMutex = nullptr;
        std::mutex    mutex;  // everything below
        std::shared_ptr<Recycler>    recycler;

        uint64_t            submitted = 0;
        uint64_t            completed = 0;
        std::deque<Running> running;
        uint64_t            lastRecording = 0;
        std::set<uint64_t>  recordings;  // not over yet

        std::vector<std::unique_ptr<StagingBlock>> blocks;
        StagingBlock*                              current = nullptr;
        // With the last recording begun by then: any up to it may use them.
        std::deque<std::pair<uint64_t, Dropped>>   droppedWhileRecording;
        std::deque<std::pair<uint64_t, Dropped>>   dropped;

        void poll();
        void finishFirst();
        void destroyBlock(StagingBlock& block);
        void destroy(const Dropped& dropped);
        bool idle(const StagingBlock& b) const { return b.writers == 0 && b.lastSerial <= completed; }
    };

} // namespace systems::leal::campello_gpu
