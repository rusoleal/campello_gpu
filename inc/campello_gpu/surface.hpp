#pragma once

#include <cstdint>
#include <memory>
#include <vector>
#include <campello_gpu/constants/pixel_format.hpp>

namespace systems::leal::campello_gpu
{
    class Device;
    class TextureView;
    class CommandBuffer;

    /**
     * @brief A presentable render target bound to one native window, with its
     *        own swapchain.
     *
     * One `Device` can own any number of surfaces, one per window, and they
     * all share the device's queue, pipelines and resources. Create them with
     * `Device::createSurface()`. This replaces the one-swapchain-per-device
     * model of `Device::createDefaultDevice(pd)` / `getSwapchainTextureView()`
     * / `scheduleNextPresent()`, which stays available for single-window apps.
     *
     * Per-frame protocol (all calls for a given surface happen on one thread,
     * usually that window's raster thread; different surfaces can be driven
     * from different threads at the same time):
     *
     * @code
     * auto view = surface->acquireNextTexture();
     * if (!view) return;                         // not available: skip this frame
     * auto encoder = device->createCommandEncoder();
     * // ... beginRenderPass({.colorAttachments = {{.view = view, ...}}}) ...
     * auto cmd = encoder->finish();
     * surface->schedulePresent(cmd);             // must come before submit()
     * device->submit(cmd);
     * @endcode
     *
     * `schedulePresent()` ties presentation to *that* command buffer, so the
     * image is shown only after the GPU finishes rendering it. There is no
     * device-wide "pending present" slot, so two windows can never present
     * each other's images.
     *
     * Native handle accepted by `Device::createSurface()`, per backend:
     *   - Metal (macOS/iOS): `CA::MetalLayer*` / `(__bridge void*)CAMetalLayer`
     *     (for an `MTKView`, pass `view.layer`; then stop using
     *     `view.currentDrawable`).
     *   - Vulkan Android: `ANativeWindow*`.  Vulkan Linux: `LinuxSurfaceInfo*`.
     *   - Vulkan HarmonyOS: `OHNativeWindow*`. Pass the `XComponent`'s size to
     *     `createSurface()`, and to `resize()` from `OnSurfaceChanged`.
     *   - DirectX 12: `HWND`.
     *   - WebGPU: a `<canvas>` CSS selector string such as `"#canvas"`.
     *
     * Backend status: implemented on Metal, Vulkan (Android and Linux),
     * WebGPU and DirectX 12; a headless `createDefaultDevice(nullptr)` device
     * can present through surfaces on all of them.
     *
     * DirectX 12 specifics: DXGI allows one flip-model swapchain per `HWND`,
     * so `createSurface()` returns `nullptr` for a window that already has one
     * (such as the swapchain of `createDefaultDevice(hwnd)`). The surface
     * follows the window's client size unless an explicit size was given. A
     * minimised window acquires nothing. Recording is not thread-safe across
     * threads on this backend: encode surfaces from one thread at a time.
     *
     * WebGPU specifics: the swapchain size *is* the canvas drawing-buffer
     * size (`canvas.width`/`height`). `createSurface()` with a non-zero size
     * and `resize()` set it, and `acquireNextTexture()` follows changes made
     * by page code. Presentation is implicit: the browser shows the canvas
     * when the current task returns, so `schedulePresent()` is bookkeeping
     * there.
     *
     * Destroy every surface before its `Device`.
     */
    /** @brief When a presented frame reached the display (see Surface::getPastPresentTimings()). */
    struct PresentTiming
    {
        uint32_t presentId           = 0;  ///< The id given with Surface::setNextPresentId()
        /// When it reached the display, std::chrono::steady_clock nanoseconds
        /// (Android: CLOCK_MONOTONIC). 0 on Metal for a frame that was never
        /// shown (a later one replaced it before its refresh).
        uint64_t actualPresentTimeNs = 0;
        /// When the GPU finished the frame's last command buffer (the one
        /// given to schedulePresent()), same clock: how early it was ready
        /// for its present time. Only for presents given a time with
        /// setNextPresentTime() (Metal); 0 otherwise, or if unknown.
        uint64_t gpuDoneNs           = 0;
    };

    class Surface
    {
    private:
        friend class Device;
        void *native;
        Surface(void *pd);

    public:
        /** @brief **Blocking**: may wait for the GPU to finish the last frame. */
        ~Surface();

        Surface(const Surface &)            = delete;
        Surface &operator=(const Surface &) = delete;

        /**
         * @brief Acquires the next image to render into this frame.
         *
         * Returns `nullptr` when no image is available (window minimised or
         * zero-sized, drawable pool exhausted, swapchain out of date, GPU too
         * far behind). In that case skip the frame; an out-of-date swapchain
         * is rebuilt on the next call.
         *
         * An image acquired but never passed to `schedulePresent()` (an
         * abandoned frame) is recycled: on Metal the next call releases it and
         * takes a fresh drawable; on Vulkan, which can't give an image back
         * without presenting it, the next call returns the same image again.
         *
         * The returned view stays valid until the command buffer that presents
         * it has been submitted. Keep it no longer than that.
         *
         * **Blocking**: may wait for the display to free an image.
         */
        std::shared_ptr<TextureView> acquireNextTexture();

        /**
         * @brief Presents the image from the last `acquireNextTexture()` once
         *        `commandBuffer` has finished executing on the GPU.
         *
         * Call it after `CommandEncoder::finish()` and before
         * `Device::submit(commandBuffer)`. It does nothing (and returns
         * `false`) when no image is currently acquired.
         *
         * **Non-blocking.**
         *
         * @return `true` if a present was scheduled.
         */
        bool schedulePresent(const std::shared_ptr<CommandBuffer> &commandBuffer);

        /**
         * @brief Waits until no more than one presented frame is still on its
         *        way to the display.
         *
         * Presenting at the display's own rate never shortens a queue: after
         * one late frame, every later one is shown a refresh later than it
         * could be, and so is the input it draws. Call this before starting a
         * frame (before reading its input), once a refresh, from any thread.
         * An event loop can wait on another thread, or poll with a timeout
         * of 0.
         *
         * DirectX 12 only. Elsewhere it returns `true` at once.
         *
         * **Blocking**: may wait for the display, up to `timeoutMs`.
         *
         * @return `false` if `timeoutMs` passed first (a window that isn't
         *         shown may not report its frames): start the frame anyway.
         */
        bool waitForNextFrame(uint32_t timeoutMs);

        /**
         * @brief Resizes the swapchain images, in physical pixels.
         *
         * Call it when the window's backing size changes. Images acquired after
         * this call have the new size. A size of 0 in either dimension is
         * ignored.
         *
         * **Non-blocking.**
         */
        void resize(uint32_t width, uint32_t height);

        /**
         * @brief Asks for front-buffer rendering: one image that is both
         *        rendered into and scanned out by the display.
         *
         * Normal presentation queues finished images, and the display shows
         * each one only after the ones before it: with FIFO and 3 images,
         * 1–2 display refreshes after `submit()`. In front-buffer mode
         * there is no queue. Each present asks the display to refresh from
         * the shared image, so what was drawn shows on the next scan-out
         * pass. This is the technique behind low-latency stylus inking.
         *
         * Frames are still drawn into a separate image, and copied into the
         * shared one in a single step once complete, so the display never
         * shows a half-drawn frame. The trade-off is tearing: the display can
         * scan out during that copy, showing the new frame above some line
         * and the previous one below it for one refresh. That is invisible
         * when each frame changes little (adding ink) and visible with large
         * changes (scrolling, animations). The copy costs one full-surface
         * image copy per frame.
         *
         * Takes effect on the next `acquireNextTexture()`, which rebuilds the
         * swapchain. Vulkan on Android only (`VK_KHR_shared_presentable_image`,
         * shared demand-refresh mode). Where it is unsupported the request is
         * ignored and `isFrontBufferRendering()` stays false.
         *
         * **Non-blocking.**
         */
        void setFrontBufferRendering(bool enabled);

        /**
         * @brief Whether the current swapchain really is front-buffered
         *        (see `setFrontBufferRendering()`).
         *
         * **Non-blocking.**
         */
        bool isFrontBufferRendering() const noexcept;

        /**
         * @brief Whether this surface reports when frames reach the display
         *        (`getPastPresentTimings()`): Metal, and Vulkan with
         *        `VK_GOOGLE_display_timing` (Android).
         *
         * **Non-blocking.**
         */
        bool supportsPresentTiming() const noexcept;

        /**
         * @brief Tags the next `schedulePresent()` with `id` (non-zero), to
         *        find its display time later in `getPastPresentTimings()`.
         *
         * **Non-blocking.**
         */
        void setNextPresentId(uint32_t id);

        /**
         * @brief Presents the next `schedulePresent()` no earlier than
         *        `steadyNs` (std::chrono::steady_clock nanoseconds): the
         *        frame shows on the first display refresh at or after it.
         *        0, the default, presents as soon as the GPU is done. For
         *        the next present only.
         *
         * Metal (`presentDrawable:atTime:`) and Vulkan where
         * `supportsPresentTiming()` (Android); ignored elsewhere for now.
         *
         * **Non-blocking.**
         */
        void setNextPresentTime(uint64_t steadyNs);

        /**
         * @brief Display times of tagged presents that have reached the
         *        display since the last call, oldest first. Call it on the
         *        thread that presents this surface. Empty when unsupported.
         *
         * **Non-blocking.**
         */
        std::vector<PresentTiming> getPastPresentTimings();

        /** @brief Current swapchain image width in physical pixels. **Non-blocking.** */
        uint32_t getWidth() const noexcept;

        /** @brief Current swapchain image height in physical pixels. **Non-blocking.** */
        uint32_t getHeight() const noexcept;

        /**
         * @brief The swapchain's pixel format.
         *
         * Use it for render pipelines and offscreen textures that must be
         * render-pass compatible with this surface (see
         * `Device::getSwapchainPixelFormat()` for why that matters).
         *
         * **Non-blocking.**
         */
        PixelFormat getPixelFormat() const noexcept;
    };
}
