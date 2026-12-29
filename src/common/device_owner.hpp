#pragma once

#include <memory>

namespace systems::leal::campello_gpu::detail {

    /// The device an object was made with, to give its driver objects back to
    /// when it's dropped: the GPU may still use them. Objects may outlive
    /// their device; then get() is null.
    template <typename DeviceData>
    class DeviceOwner {
        DeviceData*         device = nullptr;
        std::weak_ptr<void> alive;
    public:
        DeviceOwner() = default;
        DeviceOwner(DeviceData* d) : device(d), alive(d->alive) {}
        DeviceData* get() const { return alive.expired() ? nullptr : device; }
    };

} // namespace systems::leal::campello_gpu::detail
