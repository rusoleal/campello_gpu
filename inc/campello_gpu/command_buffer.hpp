#pragma once

#include <cstdint>
#include <functional>

namespace systems::leal::campello_gpu
{
    class Device;

    /**
     * @brief A recorded, ready-to-submit command buffer.
     *
     * A `CommandBuffer` holds the complete sequence of GPU commands recorded by a
     * `CommandEncoder`. Once obtained from `CommandEncoder::finish()`, submit it to
     * the GPU with `Device::submit()`.
     *
     * A command buffer can only be submitted once. After submission, the GPU owns it
     * and the object should be released.
     *
     * @code
     * auto encoder    = device->createCommandEncoder();
     * auto renderPass = encoder->beginRenderPass(rpDesc);
     * // ... record draw calls ...
     * renderPass->end();
     * auto cmdBuffer = encoder->finish();
     * device->submit(cmdBuffer);
     * @endcode
     */
    class CommandBuffer
    {
        friend class Device;
        friend class CommandEncoder;
        friend class Surface;
        void *native;
        void *device = nullptr;  // the backend's device data (Metal only)
        CommandBuffer(void *pd);
    public:
        ~CommandBuffer();
        
        /**
         * @brief Returns the GPU execution time in nanoseconds.
         *
         * Returns 0 until the command buffer has completed execution on the GPU
         * (see `Fence::isSignaled()`), and if timing is not available.
         *
         * **Non-blocking.**
         *
         * @return GPU execution time in nanoseconds.
         */
        uint64_t getGPUExecutionTime();

        /**
         * @brief Asynchronously returns the GPU execution time in nanoseconds.
         *
         * `callback` runs in `Device::processEvents()`, and nowhere else, on
         * every backend, once the GPU is done with the command buffer.
         *
         * **Non-blocking.**
         *
         * @param callback Invoked with the GPU execution time in nanoseconds.
         *                 0 if timing is not available, or the command
         *                 buffer was not submitted.
         */
        void getGPUExecutionTimeAsync(std::function<void(uint64_t)> callback);
    };

}
