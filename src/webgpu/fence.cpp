#include <campello_gpu/fence.hpp>
#include "fence_handle.hpp"
#include "common.hpp"
#include <emscripten.h>

using namespace systems::leal::campello_gpu;

Fence::Fence(void* pd) {
    native = pd;
}

Fence::~Fence() {
    auto* handle = static_cast<FenceHandle*>(native);
    delete handle;
}

bool Fence::wait(uint64_t timeoutNs) {
    auto* handle = static_cast<FenceHandle*>(native);
    if (handle->state->signaled.load()) return true;
    if (timeoutNs == 0) return false;
    detail::WaitScope wait("Fence::wait");
    // The queue's done callback comes from the browser's event loop: yield
    // to it (ASYNCIFY) until then or the timeout.
    const double start = emscripten_get_now();
    while (!handle->state->signaled.load()) {
        if (timeoutNs != UINT64_MAX && (emscripten_get_now() - start) * 1e6 >= static_cast<double>(timeoutNs)) {
            return false;
        }
        emscripten_sleep(1);
    }
    return true;
}

bool Fence::isSignaled() const {
    auto* handle = static_cast<FenceHandle*>(native);
    return handle->state->signaled.load();
}

bool Fence::didFail() const {
    // Not yet tracked on this backend -- see fence.hpp's doc comment.
    return false;
}

std::string Fence::failureReason() const {
    // Not yet tracked on this backend -- see fence.hpp's doc comment.
    return {};
}
