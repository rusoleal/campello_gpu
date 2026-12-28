#pragma once

#include <atomic>
#include <memory>
#include <vector>
#include <vulkan/vulkan.h>
#include "recycler.hpp"
#include "lane.hpp"
#include "surface_handle.hpp"

namespace systems::leal::campello_gpu {

    struct DeviceData;  // Forward declaration

    struct CommandBufferHandle {
        VkDevice        device;
        DeviceData*     deviceData = nullptr;
        bool            holdsFrameLock = false; ///< Released at submit, or on destruction if never submitted.
        VkCommandBuffer commandBuffer;
        std::shared_ptr<Recycler::Commands> commands;  ///< Owns commandBuffer.
        VkQueue         graphicsQueue;
        VkSwapchainKHR  swapchain;
        uint32_t        currentImageIndex;
        std::shared_ptr<Lane> lane;       ///< See CommandEncoderHandle.
        uint32_t        slot = 0;
        uint64_t        recording = 0;
        bool            hasSwapchain; ///< False if the pass did not render to the swapchain.
        /// Surface images to present after this buffer's submission
        /// (Surface::schedulePresent()); independent of hasSwapchain, which is the
        /// device's legacy implicit swapchain.
        std::vector<SurfacePresent> surfacePresents;
        // Staging buffers allocated during command recording (e.g. TLAS instance uploads).
        // Freed after the command buffer is submitted and GPU work finishes.
        std::vector<VkBuffer>       stagingBuffers;
        std::vector<VkDeviceMemory> stagingMemories;
        // Transient render passes / framebuffers for the traditional-render-pass fallback.
        std::vector<VkRenderPass>   transientRenderPasses;
        std::vector<VkFramebuffer>  transientFramebuffers;
        // See CommandEncoderHandle::retainedUntilComplete.
        std::vector<std::shared_ptr<void>> retainedUntilComplete;
        
        // GPU timing data
        uint64_t gpuStartTimestamp = 0;
        uint64_t gpuEndTimestamp = 0;
        /// The submission (see Transfers), 0 until submit().
        uint64_t serial = 0;
        /// VulkanBufferHandle::lastCopy of the buffers it copies into.
        std::vector<std::shared_ptr<std::atomic<uint64_t>>> copiedInto;
        /// Waited for by the submission: external images' acquire fences.
        std::vector<VkSemaphore> waitSemaphores;
        float timestampPeriod = 1.0f;  // Nanoseconds per tick
        /// Shared with the results still waiting for Device::processEvents().
        std::shared_ptr<Recycler::Timing> timing;  // null without timing
    };

}
