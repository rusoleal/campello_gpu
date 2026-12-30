#include "transfers.hpp"
#include "common.hpp"
#include "../common/wait_scope.hpp"

#include <algorithm>
#include <utility>

using namespace systems::leal::campello_gpu;

namespace {
constexpr VkDeviceSize kBlockSize    = 4 * 1024 * 1024;
constexpr VkDeviceSize kMaxIdleBytes = 32 * 1024 * 1024;
// Uploads don't wait for the next submission beyond this: the GPU can start.
constexpr VkDeviceSize kMaxPendingBytes = 8 * 1024 * 1024;
constexpr VkDeviceSize kAlignment    = 256;  // any texel block, and optimalBufferCopyOffsetAlignment
}

void Transfers::init(VkDevice d, VkQueue q, const VkPhysicalDeviceMemoryProperties& memory,
                     std::mutex* queueLock, std::shared_ptr<Recycler> r) {
    device = d;
    queue = q;
    memoryProperties = &memory;
    queueMutex = queueLock;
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

static bool beginCommands(VkCommandBuffer cmd) {
    VkCommandBufferBeginInfo beginInfo{};
    beginInfo.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    beginInfo.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    return vkBeginCommandBuffer(cmd, &beginInfo) == VK_SUCCESS;
}

uint64_t Transfers::record(VkDeviceSize bytes, const std::function<void(VkCommandBuffer)>& record) {
    if (!uploads) {
        auto commands = recycler->commands();
        if (!commands || !beginCommands(commands->buffer)) return 0;
        uploads = std::move(commands);
        uploadBytes = 0;
    }
    record(uploads->buffer);
    uploadBytes += bytes;
    uint64_t serial;
    {
        std::lock_guard<std::mutex> lock(mutex);
        uploadsPending = true;
        serial = lastSerial();
    }
    if (uploadBytes >= kMaxPendingBytes) flush();
    return serial;
}

std::shared_ptr<Recycler::Commands> Transfers::takeUploads() {
    if (uploads) vkEndCommandBuffer(uploads->buffer);
    return std::exchange(uploads, nullptr);
}

void Transfers::submitFailed() {
    std::lock_guard<std::mutex> lock(mutex);
    uploadsPending = false;
}

void Transfers::flush() {
    auto commands = takeUploads();
    if (!commands) return;
    auto fence = recycler->fence();
    VkSubmitInfo submitInfo{};
    submitInfo.sType              = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    submitInfo.commandBufferCount = 1;
    submitInfo.pCommandBuffers    = &commands->buffer;
    if (!fence || vkQueueSubmit(queue, 1, &submitInfo, fence->fence) != VK_SUCCESS) return submitFailed();
    submittedFrame(std::move(fence), std::move(commands));
}

uint64_t Transfers::submittedFrame(std::shared_ptr<Recycler::Fence> fence,
                                   std::shared_ptr<Recycler::Commands> before) {
    std::lock_guard<std::mutex> lock(mutex);
    uploadsPending = false;
    running.push_back({++submitted, std::move(fence), nullptr, std::move(before)});
    return submitted;
}

uint64_t Transfers::run(const std::function<void(VkCommandBuffer)>& record,
                        std::shared_ptr<Recycler::Fence>* signals) {
    auto fence = recycler->fence();
    if (!fence) return 0;
    auto commands = recycler->commands();
    if (!commands) return 0;
    const VkCommandBuffer cmd = commands->buffer;

    if (!beginCommands(cmd)) return 0;
    record(cmd);
    vkEndCommandBuffer(cmd);

    auto before = takeUploads();
    const VkCommandBuffer buffers[2] = { before ? before->buffer : cmd, cmd };
    VkSubmitInfo submitInfo{};
    submitInfo.sType              = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    submitInfo.commandBufferCount = before ? 2 : 1;
    submitInfo.pCommandBuffers    = buffers;
    if (vkQueueSubmit(queue, 1, &submitInfo, fence->fence) != VK_SUCCESS) {
        submitFailed();
        return 0;
    }
    if (signals) *signals = fence;
    std::lock_guard<std::mutex> lock(mutex);
    uploadsPending = false;
    running.push_back({++submitted, std::move(fence), std::move(commands), std::move(before)});
    return submitted;
}

uint64_t Transfers::lastSubmitted() {
    std::lock_guard<std::mutex> lock(mutex);
    return lastSerial();
}

bool Transfers::isDone(uint64_t serial) {
    std::lock_guard<std::mutex> lock(mutex);
    if (completed < serial) poll();
    return completed >= serial;
}

void Transfers::waitFor(uint64_t serial, const char* function) {
    if (isDone(serial)) return;
    std::shared_ptr<Recycler::Fence> fence;
    {
        std::lock_guard<std::mutex> queueLock(*queueMutex);
        {
            std::lock_guard<std::mutex> lock(mutex);
            // Not a frame's: it lacks the barrier below.
            for (const Running& r : running) {
                if (r.serial >= serial && r.commands) { fence = r.fence; break; }
            }
        }
        // Everything written so far becomes visible to the CPU.
        if (!fence && !run([](VkCommandBuffer cmd) {
                VkMemoryBarrier barrier{};
                barrier.sType         = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
                barrier.srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT;
                barrier.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
                vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_HOST_BIT,
                                     0, 1, &barrier, 0, nullptr, 0, nullptr);
            }, &fence)) {
            // Lost, or out of memory: the driver's own wait then.
            fence = nullptr;
            detail::WaitScope wait(function);
            vkQueueWaitIdle(queue);
        }
    }
    if (fence) {
        detail::WaitScope wait(function);
        fence->wait(UINT64_MAX);
    }
    std::lock_guard<std::mutex> lock(mutex);
    poll();
}

void Transfers::waitForAll(const char* function) {
    waitFor(lastSubmitted(), function);
}

Transfers::Staging Transfers::reserve(VkDeviceSize size) {
    if (size == 0) return {};
    std::lock_guard<std::mutex> lock(mutex);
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
    std::lock_guard<std::mutex> lock(mutex);
    --staging.block->writers;
    staging.block->lastSerial = std::max(staging.block->lastSerial, serial);
}

uint64_t Transfers::beginRecording() {
    std::lock_guard<std::mutex> lock(mutex);
    recordings.insert(++lastRecording);
    return lastRecording;
}

void Transfers::endRecording(uint64_t id) {
    std::lock_guard<std::mutex> lock(mutex);
    recordings.erase(id);
    // Not only once nobody records: with several threads that may never be.
    while (!droppedWhileRecording.empty() &&
           (recordings.empty() || droppedWhileRecording.front().first < *recordings.begin())) {
        dropped.push_back({lastSerial(), std::move(droppedWhileRecording.front().second)});
        droppedWhileRecording.pop_front();
    }
}

void Transfers::drop(Dropped d) {
    {
        std::lock_guard<std::mutex> lock(mutex);
        if (!recordings.empty()) {
            droppedWhileRecording.push_back({lastRecording, std::move(d)});
            return;
        }
        if (completed < lastSerial()) poll();
        if (completed < lastSerial()) {
            dropped.push_back({lastSerial(), std::move(d)});
            return;
        }
    }
    destroy(d);
}

void Transfers::collect() {
    std::vector<Dropped> done;
    std::vector<std::unique_ptr<StagingBlock>> unused;
    {
        std::lock_guard<std::mutex> lock(mutex);
        poll();
        while (!dropped.empty() && dropped.front().first <= completed) {
            done.push_back(std::move(dropped.front().second));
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
    uploads.reset();  // waitForAll() submitted them, unless the device is lost
    std::lock_guard<std::mutex> lock(mutex);
    uploadsPending = false;
    while (!running.empty()) finishFirst();
    for (auto& [serial, d] : dropped) destroy(d);
    for (auto& [recording, d] : droppedWhileRecording) destroy(d);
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
    if (d.other) d.other();
    if (d.framebuffer) vkDestroyFramebuffer(device, d.framebuffer, nullptr);
    if (d.view)   vkDestroyImageView(device, d.view, nullptr);
    if (d.image)  vkDestroyImage(device, d.image, nullptr);
    if (d.buffer) vkDestroyBuffer(device, d.buffer, nullptr);
    if (d.memory) vkFreeMemory(device, d.memory, nullptr);
}
