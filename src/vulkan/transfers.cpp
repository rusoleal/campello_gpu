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

void Transfers::init(VkDevice d, VkQueue q, const VkPhysicalDeviceMemoryProperties& memory,
                     std::mutex* gpuMutex, std::shared_ptr<Recycler> r) {
    device = d;
    queue = q;
    memoryProperties = &memory;
    mutex = gpuMutex;
    recycler = std::move(r);
}

void Transfers::finishFirst() {
    completed = running.front().serial;
    running.pop_front();
}

void Transfers::poll() {
    // In order: past the first one still running there is nothing done. A
    // lost device counts as done, it will never get further.
    while (!running.empty() && running.front().fence->status() != VK_NOT_READY) finishFirst();
}

uint64_t Transfers::submittedFrame(std::shared_ptr<Recycler::Fence> fence) {
    running.push_back({++submitted, std::move(fence)});
    return submitted;
}

uint64_t Transfers::run(const std::function<void(VkCommandBuffer)>& record) {
    auto fence = recycler->fence();
    if (!fence) return 0;
    auto commands = recycler->commands();
    if (!commands) return 0;
    const VkCommandBuffer cmd = commands->buffer;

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
    if (vkQueueSubmit(queue, 1, &submitInfo, fence->fence) != VK_SUCCESS) return 0;
    running.push_back({++submitted, std::move(fence), std::move(commands)});
    return submitted;
}

bool Transfers::isDone(uint64_t serial) {
    std::lock_guard<std::mutex> lock(*mutex);
    if (completed < serial) poll();
    return completed >= serial;
}

void Transfers::waitFor(uint64_t serial, const char* function) {
    std::shared_ptr<Recycler::Fence> fence;
    {
        std::lock_guard<std::mutex> lock(*mutex);
        if (completed < serial) poll();
        if (completed >= serial) return;
        // Not a frame's: it lacks the barrier below.
        for (const Running& r : running) {
            if (r.serial >= serial && r.commands) { fence = r.fence; break; }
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
            fence = running.back().fence;
        }
    }
    {
        detail::WaitScope wait(function);
        fence->wait(UINT64_MAX);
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
    while (!running.empty()) finishFirst();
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
}
