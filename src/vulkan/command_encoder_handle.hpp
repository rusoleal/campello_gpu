#pragma once

#include <atomic>
#include <memory>
#include <vector>
#include <vulkan/vulkan.h>
#include "recycler.hpp"
#include "lane.hpp"

namespace systems::leal::campello_gpu
{
    struct DeviceData; // Forward declaration

    struct CommandEncoderHandle
    {
        VkDevice                 device;
        std::shared_ptr<Recycler::Commands> commands;  // owns commandBuffer; moved out by finish()
        VkCommandBuffer          commandBuffer;
        VkExtent2D               imageExtent;
        VkSwapchainKHR           swapchain;
        VkQueue                  graphicsQueue;
        VkSemaphore              imageAvailableSemaphore;
        VkSemaphore              renderFinishedSemaphore;
        std::shared_ptr<Lane>    lane;          ///< Its thread's; `slot` of it.
        uint32_t                 slot = 0;
        uint64_t                 recording = 0; ///< Transfers::beginRecording(); 0 once over or handed to the command buffer.
        std::vector<VkImage>     swapchainImages;
        std::vector<VkImageView> swapchainImageViews;
        uint32_t                 currentImageIndex;       ///< Set by beginRenderPass after acquire.
        bool                     swapchainImageAcquired = false; ///< True after the first acquire this frame.
        DeviceData*              deviceData = nullptr; ///< Back-pointer for updating shared state.
        bool                     holdsFrameLock = false; ///< See DeviceData::acquireFrameLock(); moves to the CommandBuffer at finish().
        // Staging resources (e.g. TLAS instance buffers) transferred to CommandBufferHandle in finish().
        std::vector<VkBuffer>       stagingBuffers;
        std::vector<VkDeviceMemory> stagingMemories;
        // Transient render passes / framebuffers created for the traditional-render-pass fallback.
        // Transferred to CommandBufferHandle in finish() for deferred destruction.
        std::vector<VkRenderPass>   transientRenderPasses;
        std::vector<VkFramebuffer>  transientFramebuffers;
        // Objects the recorded commands use (e.g. imported external images),
        // released with the CommandBuffer once the GPU is done with it.
        std::vector<std::shared_ptr<void>> retainedUntilComplete;
        /// See CommandBufferHandle.
        std::vector<std::shared_ptr<std::atomic<uint64_t>>> copiedInto;
        std::vector<VkSemaphore> waitSemaphores;
        
        // GPU timing support
        VkPhysicalDevice         physicalDevice;
        std::shared_ptr<Recycler::Timing> timing;  // null: not supported, or finished
        float                    timestampPeriod;
    };
}
