#pragma once

#include <cstdint>
#include <functional>

namespace systems::leal::campello_gpu {

    /**
     * @file
     * Which calls may block, and a way to see it.
     *
     * Every function of this library is one of two kinds, the same on every
     * backend:
     *
     * - **Blocking**: may wait for the GPU, the display, the shader compiler
     *   or another thread. These are the only ones:
     *   - `Device::createDevice()`, `createDefaultDevice()`,
     *     `createDefaultDeviceForCoreWindow()`, `getAdapters()`
     *   - `Device::createRenderPipeline()`, `createComputePipeline()`,
     *     `createRayTracingPipeline()`, `createTemporalUpscaler()`
     *   - `Device::createSurface()`, `getSwapchainTextureView()`,
     *     `Surface::acquireNextTexture()`, `Surface::waitForNextFrame()`
     *   - `Device::createCommandEncoder()`, and
     *     `CommandEncoder::beginRenderPass()` with an attachment without a
     *     view (the device's own window)
     *   - `Device::waitForIdle()`, `Fence::wait()`, `Buffer::download()`,
     *     `Texture::download()`, `Device::copyExternalImageToTexture()`
     *   - destroying a `Device` or a `Surface`
     *
     *   A backend with nothing to wait for returns at once, but don't count
     *   on it: call them where waiting is fine.
     * - **Non-blocking**: everything else. The results of the asynchronous
     *   ones (`...Async()`) arrive in `Device::processEvents()`.
     *
     * The locks inside the library are held for short moments only and don't
     * count as waiting.
     */

    /**
     * @brief How often the calling thread really had to wait inside a
     * blocking function of this library, since the thread started.
     *
     * A blocking function that found nothing to wait for doesn't count. For
     * tests: a non-blocking function never changes it.
     */
    uint64_t blockingWaitCount();

    /**
     * @brief Reports waits longer than `thresholdMs` to `report`.
     *
     * `report(function, milliseconds)` runs on the thread that waited, right
     * after the wait; `function` is the public function that waited, e.g.
     * "Texture::download". An empty `report` prints to the log, at most once
     * a second per function. A threshold of 0 or less turns reports off.
     *
     * On by default in debug builds of this library (2 ms, to the log), off
     * in release builds. Non-blocking.
     */
    void setSlowWaitReport(double thresholdMs, std::function<void(const char* function, double ms)> report = {});

} // namespace systems::leal::campello_gpu
