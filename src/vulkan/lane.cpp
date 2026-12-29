#include "common.hpp"

using namespace systems::leal::campello_gpu;

namespace {
// A thread that hasn't recorded for this long gives its lane to a new one.
constexpr auto kUnusedAfter = std::chrono::seconds(5);

std::shared_ptr<Lane> makeLane(DeviceData &d) {
    auto lane = std::make_shared<Lane>();
    // Sized generously: a busy UI frame makes 150+ draw calls, each with a
    // descriptor set of its own.
    constexpr uint32_t kDescriptorsPerPool = 4096;
    const VkDescriptorPoolSize sizes[] = {
        { VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,              kDescriptorsPerPool },
        { VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,              kDescriptorsPerPool },
        { VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,               kDescriptorsPerPool },
        { VK_DESCRIPTOR_TYPE_SAMPLER,                     kDescriptorsPerPool },
        { VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,               kDescriptorsPerPool },
        { VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,      kDescriptorsPerPool },
        { VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR,  kDescriptorsPerPool },
    };
    VkDescriptorPoolCreateInfo info{ VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO };
    info.maxSets       = kDescriptorsPerPool;
    info.poolSizeCount = d.rayTracingEnabled ? 7 : 6;
    info.pPoolSizes    = sizes;
    const VkSemaphoreCreateInfo semaphore{ VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO };
    for (auto &slot : lane->slots) {
        vkCreateDescriptorPool(d.device, &info, nullptr, &slot.descriptors);
        if (d.ownsWindow) vkCreateSemaphore(d.device, &semaphore, nullptr, &slot.imageAvailable);
    }
    return lane;
}

bool unused(Lane &lane, std::chrono::steady_clock::time_point now) {
    if (now - lane.lastUse < kUnusedAfter) return false;
    std::lock_guard<std::mutex> lock(lane.mutex);
    if (lane.recordings) return false;
    for (const auto &slot : lane.slots)
        if (slot.done && slot.done->status() == VK_NOT_READY) return false;
    return true;
}
}

std::shared_ptr<Lane> DeviceData::laneOfThisThread() {
    const auto self = std::this_thread::get_id();
    const auto now  = std::chrono::steady_clock::now();
    std::lock_guard<std::mutex> lock(lanesMutex);
    std::shared_ptr<Lane> mine;
    for (const auto &lane : lanes)
        if (lane->thread == self) { mine = lane; break; }
    if (!mine)
        for (const auto &lane : lanes)
            if (unused(*lane, now)) { mine = lane; break; }
    if (!mine) lanes.push_back(mine = makeLane(*this));
    mine->thread  = self;
    mine->lastUse = now;
    lastLane      = mine;
    return mine;
}

std::shared_ptr<Lane> DeviceData::laneForBindGroup() {
    const auto self = std::this_thread::get_id();
    std::lock_guard<std::mutex> lock(lanesMutex);
    for (const auto &lane : lanes)
        if (lane->thread == self) return lane;
    return lastLane.lock();
}

uint32_t DeviceData::beginFrameRing(Lane &lane, bool mayWait) {
    uint32_t next;
    std::shared_ptr<Recycler::Fence> done;
    {
        std::lock_guard<std::mutex> lock(lane.mutex);
        next = (lane.current + 1) % Lane::kFramesInFlight;
        done = lane.slots[next].done;
    }
    if (done && done->status() != VK_SUCCESS) {
        if (!mayWait) return kInvalidSlot;
        detail::WaitScope wait("Device::createCommandEncoder");
        if (done->wait(kWaitTimeoutNs) != VK_SUCCESS) return kInvalidSlot;
    }
    // The GPU is done with whatever this slot submitted last: its command
    // buffer (destroyed below, unlocked) and descriptor sets.
    std::shared_ptr<CommandBuffer> finished;
    {
        std::lock_guard<std::mutex> lock(lane.mutex);
        finished = std::move(lane.slots[next].commands);
        lane.slots[next].commands = nullptr;
        vkResetDescriptorPool(device, lane.slots[next].descriptors, 0);
        lane.current = next;
    }
    finished.reset();

    const uint64_t rings = ++ringCount;
    if (rings % 64 == 0) {
        std::vector<VkFramebuffer> old;
        {
            std::lock_guard<std::mutex> lock(cacheMutex);
            for (auto it = imagelessFramebufferCache.begin(); it != imagelessFramebufferCache.end();) {
                if (rings > it->second.lastUsedRing + kFramebufferMaxAge) {
                    old.push_back(it->second.framebuffer);
                    it = imagelessFramebufferCache.erase(it);
                } else {
                    ++it;
                }
            }
        }
        for (VkFramebuffer framebuffer : old) {
            Transfers::Dropped dropped;
            dropped.framebuffer = framebuffer;
            transfers.drop(dropped);
            --framebufferCount;
        }
    }
    return next;
}

void DeviceData::endRecording(uint64_t &recording, const std::shared_ptr<Lane> &lane, bool &holdsFrameLock) {
    if (recording == 0) return;
    transfers.endRecording(recording);
    recording = 0;
    {
        std::lock_guard<std::mutex> lock(lane->mutex);
        --lane->recordings;
    }
    if (holdsFrameLock) {
        holdsFrameLock = false;
        frameLock.release();
    }
}
