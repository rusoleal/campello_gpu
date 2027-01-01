#pragma once

#include <algorithm>
#include <atomic>
#include <memory>
#include <mutex>
#include <vector>
#include <vulkan/vulkan.h>

namespace systems::leal::campello_gpu {

    /**
     * Fences, command buffers and timestamp pools, reused instead of created
     * and destroyed for every submission: on Adreno each of those is a kernel
     * call or more.
     *
     * Whoever still needs one keeps its shared_ptr; it goes back when the last
     * one is gone, on any thread. So a fence is never reset while somebody can
     * wait for it, and a timestamp pool never while its times can be read.
     */
    class Recycler : public std::enable_shared_from_this<Recycler> {
    public:
        /// Signaled when one submission, and everything before it, is done.
        struct Fence {
            std::shared_ptr<Recycler> owner;
            VkFence                   fence;
            Fence(std::shared_ptr<Recycler> o, VkFence f) : owner(std::move(o)), fence(f) {}
            Fence(const Fence&) = delete;
            ~Fence() { owner->giveBack(owner->idleFences, fence); }
            /// VK_SUCCESS, VK_NOT_READY / VK_TIMEOUT or VK_ERROR_DEVICE_LOST.
            VkResult status() const {
                return owner->closed ? VK_SUCCESS : owner->noteLoss(vkGetFenceStatus(owner->device, fence));
            }
            VkResult wait(uint64_t timeoutNs) const {
                return owner->closed
                    ? VK_SUCCESS
                    : owner->noteLoss(vkWaitForFences(owner->device, 1, &fence, VK_TRUE, timeoutNs));
            }
        };
        /// The two timestamps around a command buffer.
        struct Timing {
            std::shared_ptr<Recycler> owner;
            VkQueryPool               pool;
            Timing(std::shared_ptr<Recycler> o, VkQueryPool p) : owner(std::move(o)), pool(p) {}
            Timing(const Timing&) = delete;
            ~Timing() { owner->giveBack(owner->idleTimings, pool); }
            /// Once its fence is signaled: whether the GPU got to the end of the command
            /// buffer. Adreno signals the fence of work that it stopped for taking too long,
            /// without an error; only the time at the end is missing.
            bool finished() const {
                if (owner->closed) return true;
                uint64_t end = 0;
                return vkGetQueryPoolResults(owner->device, pool, 1, 1, sizeof(end), &end, sizeof(end),
                                             VK_QUERY_RESULT_64_BIT) != VK_NOT_READY;
            }
        };

        /// A command buffer with its own pool. Resetting the pool keeps the
        /// memory it recorded into; resetting (or beginning again) a buffer of
        /// a shared pool gives it back to the system on Adreno, and the next
        /// render pass asks for it again. And with a pool each, nobody has to
        /// be kept from recording while another one is made or dropped.
        struct Commands {
            std::shared_ptr<Recycler> owner;
            VkCommandPool             pool;
            VkCommandBuffer           buffer;
            Commands(std::shared_ptr<Recycler> o, VkCommandPool p, VkCommandBuffer b)
                : owner(std::move(o)), pool(p), buffer(b) {}
            Commands(const Commands&) = delete;
            ~Commands() { owner->giveBack(*this); }
        };

        Recycler(VkDevice d, uint32_t family) : device(d), queueFamily(family) {}

        /// The device doesn't come back from it, but a driver may say it only once.
        std::atomic<bool> lost{false};
        VkResult noteLoss(VkResult result) {
            if (result == VK_ERROR_DEVICE_LOST) lost = true;
            return result;
        }

        /// Ready to begin. Null when out of memory.
        std::shared_ptr<Commands> commands() {
            IdleCommands c = take(idleCommands);
            if (c.pool) {
                vkResetCommandPool(device, c.pool, 0);
                return std::make_shared<Commands>(shared_from_this(), c.pool, c.buffer);
            }
            VkCommandPoolCreateInfo poolInfo{ VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO };
            poolInfo.queueFamilyIndex = queueFamily;
            if (vkCreateCommandPool(device, &poolInfo, nullptr, &c.pool) != VK_SUCCESS) return nullptr;
            VkCommandBufferAllocateInfo info{ VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO };
            info.commandPool        = c.pool;
            info.level              = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
            info.commandBufferCount = 1;
            if (vkAllocateCommandBuffers(device, &info, &c.buffer) != VK_SUCCESS) {
                vkDestroyCommandPool(device, c.pool, nullptr);
                return nullptr;
            }
            std::lock_guard<std::mutex> lock(mutex);
            commandPools.push_back(c.pool);
            return std::make_shared<Commands>(shared_from_this(), c.pool, c.buffer);
        }

        /// Not signaled. Null when the driver can't make one.
        std::shared_ptr<Fence> fence() {
            VkFence f = take(idleFences);
            if (f) {
                if (vkResetFences(device, 1, &f) != VK_SUCCESS) return nullptr;
            } else {
                VkFenceCreateInfo info{ VK_STRUCTURE_TYPE_FENCE_CREATE_INFO };
                if (vkCreateFence(device, &info, nullptr, &f) != VK_SUCCESS) return nullptr;
                std::lock_guard<std::mutex> lock(mutex);
                fences.push_back(f);
            }
            return std::make_shared<Fence>(shared_from_this(), f);
        }

        /// Its previous times stay readable until the GPU resets it.
        std::shared_ptr<Timing> timing() {
            VkQueryPool p = take(idleTimings);
            if (!p) {
                VkQueryPoolCreateInfo info{ VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO };
                info.queryType  = VK_QUERY_TYPE_TIMESTAMP;
                info.queryCount = 2;
                if (vkCreateQueryPool(device, &info, nullptr, &p) != VK_SUCCESS) return nullptr;
                std::lock_guard<std::mutex> lock(mutex);
                timings.push_back(p);
            }
            return std::make_shared<Timing>(shared_from_this(), p);
        }

        /// The device is idle and going away; what is still held counts as done.
        void close() {
            std::lock_guard<std::mutex> lock(mutex);
            closed = true;
            for (VkFence f : fences) vkDestroyFence(device, f, nullptr);
            for (VkQueryPool p : timings) vkDestroyQueryPool(device, p, nullptr);
            fences.clear();
            timings.clear();
            for (VkCommandPool p : commandPools) vkDestroyCommandPool(device, p, nullptr);
            commandPools.clear();
            idleCommands.clear();
            idleFences.clear();
            idleTimings.clear();
        }

    private:
        struct IdleCommands {
            VkCommandPool   pool = VK_NULL_HANDLE;
            VkCommandBuffer buffer = VK_NULL_HANDLE;
        };
        // More than this, after many uploads at once, are destroyed.
        static constexpr size_t  kMaxIdleCommands = 16;

        VkDevice                 device;
        uint32_t                 queueFamily;
        std::mutex               mutex;
        std::atomic<bool>        closed{false};
        std::vector<VkFence>     fences, idleFences;    // all of them; the unused ones
        std::vector<VkQueryPool> timings, idleTimings;
        std::vector<VkCommandPool> commandPools;
        std::vector<IdleCommands>  idleCommands;

        template <class T> T take(std::vector<T>& idle) {
            std::lock_guard<std::mutex> lock(mutex);
            if (idle.empty()) return T{};
            T t = idle.back();
            idle.pop_back();
            return t;
        }
        template <class T> void giveBack(std::vector<T>& idle, T t) {
            std::lock_guard<std::mutex> lock(mutex);
            if (!closed) idle.push_back(t);
        }
        void giveBack(const Commands& c) {
            std::lock_guard<std::mutex> lock(mutex);
            if (closed) return;
            if (idleCommands.size() < kMaxIdleCommands) {
                idleCommands.push_back({c.pool, c.buffer});
            } else {
                commandPools.erase(std::find(commandPools.begin(), commandPools.end(), c.pool));
                vkDestroyCommandPool(device, c.pool, nullptr);
            }
        }
    };

} // namespace systems::leal::campello_gpu
