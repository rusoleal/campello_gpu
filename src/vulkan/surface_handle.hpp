#pragma once

#include <atomic>
#include <cstdint>
#include <memory>
#include <mutex>
#include <vector>
#include <vulkan/vulkan.h>

#ifdef __ANDROID__
#include <android/native_window.h>
#endif
#ifdef __OHOS__
#include <native_window/external_window.h>
#endif

namespace systems::leal::campello_gpu {

    struct DeviceData;
    class TextureView;

    /**
     * @brief Per-Surface Vulkan state: one VkSurfaceKHR + its own swapchain.
     *
     * Completely independent from the device's legacy implicit swapchain
     * (DeviceData::swapchain, created from createDefaultDevice(pd)). Nothing
     * here touches DeviceData's swapchain fields or its frames-in-flight ring
     * semaphores, so apps that use the single-swapchain path behave exactly
     * as before.
     *
     * Synchronization, per frame:
     *   acquireNextTexture(): waits slotFence[slot] (the submission that last
     *     waited on acquireSemaphores[slot] has completed, so the semaphore
     *     can be reused), then vkAcquireNextImageKHR(acquireSemaphores[slot]).
     *   schedulePresent(cmd): moves the acquisition into the command buffer
     *     (CommandBufferHandle::surfacePresents).
     *   Device::submit(cmd): the real submission waits acquireSemaphores[slot]
     *     and signals renderFinished[image] + slotDone[slot]; a chained empty
     *     submission waits slotDone[slot] and signals slotFence[slot];
     *     then vkQueuePresentKHR waits renderFinished[image].
     *
     * renderFinished is per swapchain image (not per slot), for the same
     * reason as DeviceData::renderFinishedSemaphores: it's signaled and waited
     * after the image index is known, and an image can only be re-acquired once
     * the present that waited on it has been processed.
     *
     * Threading: one thread drives a surface (its window's raster thread).
     * `mutex` guards the swapchain/acquisition state against Device::submit()
     * marking it out of date and against destruction from another thread.
     * Queue access (submit, present, wait-idle) goes through DeviceData::gpu_mutex
     * as everywhere else in this backend; never take gpu_mutex and then `mutex`
     * in the opposite order of submit() (which takes gpu_mutex only).
     */
    struct SurfaceData {
        static constexpr uint32_t kSlots = 3;

        DeviceData*        deviceData = nullptr;
        VkDevice           device     = VK_NULL_HANDLE;
        VkSurfaceKHR       surface    = VK_NULL_HANDLE;
        VkSwapchainKHR     swapchain  = VK_NULL_HANDLE;
        VkSurfaceFormatKHR format{};
        VkExtent2D         extent{};
        // Size requested via createSurface()/resize(); used when the surface
        // reports currentExtent = UINT32_MAX (Wayland) and to detect resizes.
        VkExtent2D         requestedExtent{};

        std::vector<VkImage>     images;
        std::vector<VkImageView> views;
        std::vector<VkSemaphore> renderFinished;   ///< One per swapchain image.

        VkSemaphore acquireSemaphores[kSlots] = {};
        VkSemaphore slotDone[kSlots]          = {};
        VkFence     slotFences[kSlots]        = {}; ///< Created signaled.
        uint32_t    nextSlot = 0;

        // The current acquisition, until schedulePresent() hands it to a
        // command buffer. Vulkan has no way to give an acquired image back
        // without presenting it, so an abandoned acquisition is simply
        // returned again by the next acquireNextTexture().
        bool        acquired      = false;
        uint32_t    acquiredImage = 0;
        uint32_t    acquiredSlot  = 0;
        std::shared_ptr<TextureView> acquiredView;

        // Set when present/acquire reports OUT_OF_DATE (or the requested size
        // changed); the swapchain is rebuilt at the start of the next
        // acquireNextTexture(), on the surface's own thread.
        std::atomic<bool> needsRecreate{false};

        // Front-buffer rendering (Surface::setFrontBufferRendering()).
        //
        // frontBufferRequested: what the app asked for. sharedPresent: the
        // current swapchain is one shared presentable image, scanned out
        // while the app writes it. Frames are not drawn into it directly: a
        // frame is many draws, and the display would show the ones done so
        // far (a background without the widgets on it). They are drawn into
        // backImage, which acquireNextTexture() hands out; after each frame's
        // command buffer, copyCmds copy it into the shared image in one step
        // (copyCmds[0] the first time, when the shared image is still
        // UNDEFINED; then copyCmds[1]). sharedTransitioned: the first copy
        // has been submitted.
        bool              frontBufferRequested = false;
        std::atomic<bool> sharedPresent{false};
        std::atomic<bool> sharedTransitioned{false};
        VkImage           backImage  = VK_NULL_HANDLE;
        VkDeviceMemory    backMemory = VK_NULL_HANDLE;
        VkImageView       backView   = VK_NULL_HANDLE;
        VkCommandPool     copyPool   = VK_NULL_HANDLE;
        VkCommandBuffer   copyCmds[2] = {};

        // Surface::setNextPresentId(): the id for the next schedulePresent().
        uint32_t          nextPresentId = 0;
        uint64_t          nextPresentTime = 0;  ///< Surface::setNextPresentTime()

#ifdef __ANDROID__
        ANativeWindow* window = nullptr;  ///< ANativeWindow_acquire()'d.
#endif
#ifdef __OHOS__
        OHNativeWindow* window = nullptr;  ///< OH_NativeWindow_NativeObjectReference()'d.
#endif

        std::mutex mutex;

        ~SurfaceData();
    };

    /** One surface image to present after a command buffer's submission. */
    struct SurfacePresent {
        std::shared_ptr<SurfaceData> surface;
        uint32_t image = 0;
        uint32_t slot  = 0;
        uint32_t presentId = 0;  ///< VK_GOOGLE_display_timing presentID (0 = none)
        uint64_t presentTime = 0;  ///< not before it, steady_clock ns (0 = as soon as possible)
    };

    /**
     * @brief Device::submit() helpers for command buffers that carry
     *        Surface presents (see SurfaceData's doc comment).
     *
     * appendSurfaceSubmitSync() adds the wait/signal semaphores to the real
     * submission. finishSurfaceSubmits() must be called right after that
     * vkQueueSubmit, still under gpu_mutex: it chains the slot-fence
     * submissions. Then presentSurfaces(), on DeviceData::presentQueue under
     * its lock, presents every surface in one vkQueuePresentKHR call.
     * surfaceSubmitFailed() instead of both when the driver refused.
     */
    void appendSurfaceSubmitSync(const std::vector<SurfacePresent>& presents,
                                 std::vector<VkSemaphore>& waits,
                                 std::vector<VkPipelineStageFlags>& waitStages,
                                 std::vector<VkSemaphore>& signals);
    void finishSurfaceSubmits(VkQueue queue, const std::vector<SurfacePresent>& presents);
    void presentSurfaces(VkQueue queue, const std::vector<SurfacePresent>& presents);
    void surfaceSubmitFailed(const std::vector<SurfacePresent>& presents);
}
