#pragma once

#include <array>
#include <chrono>
#include <cstdint>
#include <memory>
#include <mutex>
#include <thread>
#include <vulkan/vulkan.h>
#include <campello_gpu/command_buffer.hpp>
#include "recycler.hpp"

namespace systems::leal::campello_gpu {

    /**
     * What one thread records with: its own ring of frames in flight.
     *
     * Every thread that makes command encoders has a lane (see
     * DeviceData::laneOfThisThread()), so threads record at the same time
     * without waiting for each other: a game drawing its world, and a UI
     * drawing its window. A thread whose slots are all with the GPU waits for
     * the oldest of its own only.
     */
    struct Lane {
        // 3, the swapchain's image count: with 2, the CPU waited for a GPU
        // that was one frame late (Galaxy Tab S7 FE, Adreno 642L).
        static constexpr uint32_t kFramesInFlight = 3;

        struct Slot {
            /// Of the last submission made from it; null before the first.
            std::shared_ptr<Recycler::Fence> done;
            /// Keeps what the submission uses (its command buffer, staging
            /// buffers, framebuffers) until `done`.
            std::shared_ptr<CommandBuffer>   commands;
            /// For Device::createBindGroup(): a set for nearly every draw
            /// call, never freed one by one. The whole pool is reset when the
            /// slot comes round again. (With one pool, never reset, every draw
            /// call failed silently once it was full.)
            VkDescriptorPool descriptors = VK_NULL_HANDLE;
            /// The device's own window: see DeviceData::renderFinishedSemaphores.
            VkSemaphore      imageAvailable = VK_NULL_HANDLE;
        };

        // Bind groups may be made on one thread while another submits what was
        // recorded here. Never held while taking gpu_mutex or waiting.
        std::mutex                        mutex;
        std::array<Slot, kFramesInFlight> slots;
        uint32_t                          current = 0;
        uint32_t                          recordings = 0;  // encoders not submitted yet

        // Guarded by DeviceData::lanesMutex.
        std::thread::id                       thread;
        std::chrono::steady_clock::time_point lastUse{};
    };

} // namespace systems::leal::campello_gpu
