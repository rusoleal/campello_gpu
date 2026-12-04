#pragma once

namespace systems::leal::campello_gpu {

    /**
     * @brief The graphics API a `Device` runs on.
     *
     * Returned by `Device::getBackend()`. Tells interop code which native type
     * `Device::getNativeHandle()`, `Device::getNativeQueueHandle()` and
     * `Texture::getNativeHandle()` return.
     */
    enum class Backend {
        metal,     ///< macOS, iOS.
        vulkan,    ///< Android, Linux.
        directx12, ///< Windows, UWP, Xbox.
        webgpu     ///< The web (Emscripten, webgpu.h).
    };

}
