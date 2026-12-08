#pragma once

#include <cstdint>

namespace systems::leal::campello_gpu {

    /**
     * @brief Number of ERROR-severity Vulkan validation messages observed
     * since the last resetValidationErrorCount() call (or process start).
     *
     * Backed by the VK_EXT_debug_utils messenger installed when the library
     * is built with CAMPELLO_GPU_VALIDATION=ON (see device.cpp). Built
     * without it, this always returns 0 -- there is no messenger to count
     * from, so a test asserting on this value is only meaningful in a
     * validation-enabled build.
     *
     * On WebGPU (Emscripten) this instead counts uncaptured WebGPU errors
     * (validation, out-of-memory, internal) reported by the device's
     * uncaptured-error callback, in every build. On DirectX it counts the
     * D3D12 debug layer's ERROR and CORRUPTION messages, read at each
     * submit(), in debug builds (the layer is on there; release builds
     * return 0). Metal always returns 0.
     *
     * Intended for tests: reset before an operation under test, then assert
     * this is still 0 afterward, instead of relying on a human reading
     * stderr for "[Vulkan ERROR]" lines.
     */
    uint64_t validationErrorCount();

    /** @brief Resets validationErrorCount()'s counter to 0. */
    void resetValidationErrorCount();

} // namespace systems::leal::campello_gpu
