#include "transfers.hpp"
#include "common.hpp"
#include "../common/wait_scope.hpp"

#include <algorithm>

using namespace systems::leal::campello_gpu;

namespace {
constexpr VkDeviceSize kBlockSize    = 4 * 1024 * 1024;
constexpr VkDeviceSize kMaxIdleBytes = 32 * 1024 * 1024;
constexpr VkDeviceSize kAlignment    = 256;  // any texel block, and optimalBufferCopyOffsetAlignment
}

void Transfers::init(VkDevice d, VkQueue q, VkCommandPool p, const VkPhysicalDeviceMemoryProperties& memory,
                     std::mutex* gpuMutex) {
    device = d;
    queue = q;
    pool = p;
    memoryProperties = &memory;
    mutex = gpuMutex;
}

void Transfers::finishThrough(size_t index) {
    for (size_t i = 0; i <= index; ++i) {
        Running& r = running.front();
        completed = r.serial;
        if (r.cmd) vkFreeCommandBuffers(device, pool, 1, &r.cmd);
        running.pop_front();
    }
}

void Transfers::poll() {
    // In order: past the first one still running there is nothing done. A
    // lost device counts as done, it will never get further.
    while (!running.empty() && vkGetFenceStatus(device, running.front().fence) != VK_NOT_READY) finishThrough(0);
}

uint64_t Transfers::submittedFrame(VkFence ringFence) {
    running.push_back({++submitted, ringFence, nullptr, VK_NULL_HANDLE});
    return submitted;
}

void Transfers::reusingFrame(VkFence ringFence) {
    poll();
    for (size_t i = running.size(); i-- > 0;) {
        if (running[i].fence == ringFence) {
            finishThrough(i);
            return;
        }
    }
}

uint64_t Transfers::run(const std::function<void(VkCommandBuffer)>& record) {
    VkCommandBufferAllocateInfo allocInfo{};
    allocInfo.sType              = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    allocInfo.commandPool        = pool;
    allocInfo.level              = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    allocInfo.commandBufferCount = 1;
    VkCommandBuffer cmd = VK_NULL_HANDLE;
    if (vkAllocateCommandBuffers(device, &allocInfo, &cmd) != VK_SUCCESS) return 0;

    VkFenceCreateInfo fenceInfo{};
    fenceInfo.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
    VkFence fence = VK_NULL_HANDLE;
    if (vkCreateFence(device, &fenceInfo, nullptr, &fence) != VK_SUCCESS) {
        vkFreeCommandBuffers(device, pool, 1, &cmd);
        return 0;
    }
    auto owned = std::make_shared<Fence>(device, fence);

    VkCommandBufferBeginInfo beginInfo{};
    beginInfo.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    beginInfo.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    vkBeginCommandBuffer(cmd, &beginInfo);
    record(cmd);
    vkEndCommandBuffer(cmd);

    VkSubmitInfo submitInfo{};
    submitInfo.sType              = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    submitInfo.commandBufferCount = 1;
    submitInfo.pCommandBuffers    = &cmd;
    if (vkQueueSubmit(queue, 1, &submitInfo, fence) != VK_SUCCESS) {
        vkFreeCommandBuffers(device, pool, 1, &cmd);
        return 0;
    }
    running.push_back({++submitted, fence, std::move(owned), cmd});
    return submitted;
}

bool Transfers::isDone(uint64_t serial) {
    std::lock_guard<std::mutex> lock(*mutex);
    if (completed < serial) poll();
    return completed >= serial;
}

void Transfers::waitFor(uint64_t serial, const char* function) {
    std::shared_ptr<Fence> fence;
    {
        std::lock_guard<std::mutex> lock(*mutex);
        if (completed < serial) poll();
        if (completed >= serial) return;
        // Not a ring fence: submit() may reset it while this thread waits.
        for (const Running& r : running) {
            if (r.serial >= serial && r.owned) { fence = r.owned; break; }
        }
        if (!fence) {
            // Everything written so far becomes visible to the CPU.
            if (!run([](VkCommandBuffer cmd) {
                    VkMemoryBarrier barrier{};
                    barrier.sType         = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
                    barrier.srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT;
                    barrier.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
                    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_HOST_BIT,
                                         0, 1, &barrier, 0, nullptr, 0, nullptr);
                })) {
                // Lost, or out of memory: the driver's own wait then.
                detail::WaitScope wait(function);
                vkQueueWaitIdle(queue);
                poll();
                return;
            }
            fence = running.back().owned;
        }
    }
    {
        detail::WaitScope wait(function);
        vkWaitForFences(device, 1, &fence->fence, VK_TRUE, UINT64_MAX);
    }
    std::lock_guard<std::mutex> lock(*mutex);
    poll();
}

void Transfers::waitForAll(const char* function) {
    uint64_t serial;
    {
        std::lock_guard<std::mutex> lock(*mutex);
        serial = submitted;
    }
    waitFor(serial, function);
}

Transfers::Staging Transfers::reserve(VkDeviceSize size) {
    if (size == 0) return {};
    std::lock_guard<std::mutex> lock(*mutex);
    poll();
    auto take = [&](StagingBlock& b) {
        Staging s{&b, b.used, b.mapped + b.used};
        b.used = std::min(b.size, (b.used + size + kAlignment - 1) / kAlignment * kAlignment);
        ++b.writers;
        return s;
    };
    if (current && idle(*current)) current->used = 0;
    if (current && current->size - current->used >= size) return take(*current);

    StagingBlock* best = nullptr;
    for (auto& b : blocks) {
        if (idle(*b) && b->size >= size && (!best || b->size < best->size)) best = b.get();
    }
    if (!best) {
        auto block = std::make_unique<StagingBlock>();
        block->size = std::max(size, kBlockSize);
        VkBufferCreateInfo info{};
        info.sType       = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
        info.size        = block->size;
        info.usage       = VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
        info.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        if (vkCreateBuffer(device, &info, nullptr, &block->buffer) != VK_SUCCESS) return {};
        VkMemoryRequirements requirements;
        vkGetBufferMemoryRequirements(device, block->buffer, &requirements);
        VkMemoryAllocateInfo alloc{};
        alloc.sType           = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
        alloc.allocationSize  = requirements.size;
        alloc.memoryTypeIndex = findMemoryTypeIndex(requirements.memoryTypeBits, *memoryProperties,
                                                    VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                                    VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        void* mapped = nullptr;
        if (alloc.memoryTypeIndex == UINT32_MAX ||
            vkAllocateMemory(device, &alloc, nullptr, &block->memory) != VK_SUCCESS ||
            vkBindBufferMemory(device, block->buffer, block->memory, 0) != VK_SUCCESS ||
            vkMapMemory(device, block->memory, 0, VK_WHOLE_SIZE, 0, &mapped) != VK_SUCCESS) {
            destroyBlock(*block);
            return {};
        }
        block->mapped = static_cast<uint8_t*>(mapped);
        best = block.get();
        blocks.push_back(std::move(block));
    }
    best->used = 0;
    // Big ones are for one upload; small uploads keep filling the current one.
    if (best->size == kBlockSize) current = best;
    return take(*best);
}

void Transfers::release(Staging staging, uint64_t serial) {
    if (!staging) return;
    --staging.block->writers;
    staging.block->lastSerial = std::max(staging.block->lastSerial, serial);
}

void Transfers::endRecording() {
    if (recordings == 0 || --recordings != 0) return;
    for (auto& d : droppedWhileRecording) dropped.push_back({submitted, d});
    droppedWhileRecording.clear();
}

void Transfers::drop(const Dropped& d) {
    {
        std::lock_guard<std::mutex> lock(*mutex);
        if (recordings > 0) {
            droppedWhileRecording.push_back(d);
            return;
        }
        if (completed < submitted) poll();
        if (completed < submitted) {
            dropped.push_back({submitted, d});
            return;
        }
    }
    destroy(d);
}

void Transfers::collect() {
    std::vector<Dropped> done;
    std::vector<std::unique_ptr<StagingBlock>> unused;
    {
        std::lock_guard<std::mutex> lock(*mutex);
        poll();
        while (!dropped.empty() && dropped.front().first <= completed) {
            done.push_back(dropped.front().second);
            dropped.pop_front();
        }
        VkDeviceSize idleBytes = 0;
        for (size_t i = 0; i < blocks.size();) {
            StagingBlock* b = blocks[i].get();
            if (idle(*b) && (idleBytes += b->size) > kMaxIdleBytes) {
                idleBytes -= b->size;
                if (current == b) current = nullptr;
                unused.push_back(std::move(blocks[i]));
                blocks.erase(blocks.begin() + i);
            } else {
                ++i;
            }
        }
    }
    for (auto& d : done) destroy(d);
    for (auto& b : unused) destroyBlock(*b);
}

void Transfers::shutdown() {
    std::lock_guard<std::mutex> lock(*mutex);
    if (!running.empty()) finishThrough(running.size() - 1);
    for (auto& [serial, d] : dropped) destroy(d);
    for (auto& d : droppedWhileRecording) destroy(d);
    for (auto& b : blocks) destroyBlock(*b);
    dropped.clear();
    droppedWhileRecording.clear();
    blocks.clear();
    current = nullptr;
}

void Transfers::destroyBlock(StagingBlock& b) {
    if (b.buffer) vkDestroyBuffer(device, b.buffer, nullptr);
    if (b.memory) vkFreeMemory(device, b.memory, nullptr);
}

void Transfers::destroy(const Dropped& d) {
    if (d.view)   vkDestroyImageView(device, d.view, nullptr);
    if (d.image)  vkDestroyImage(device, d.image, nullptr);
    if (d.buffer) vkDestroyBuffer(device, d.buffer, nullptr);
    if (d.memory) vkFreeMemory(device, d.memory, nullptr);
    if (d.fence)  vkDestroyFence(device, d.fence, nullptr);
}
