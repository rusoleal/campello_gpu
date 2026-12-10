#include <campello_gpu/validation_diagnostics.hpp>

// Fallback for backends without a validation-error source (Metal) -- see
// validation_diagnostics.hpp's doc comment. The Vulkan, WebGPU and DirectX
// backends provide their own definitions in their device.cpp.

namespace systems::leal::campello_gpu {

    uint64_t validationErrorCount() { return 0; }
    void resetValidationErrorCount() {}

} // namespace systems::leal::campello_gpu
