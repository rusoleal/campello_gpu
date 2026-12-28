#pragma once

#include <chrono>

namespace systems::leal::campello_gpu::detail {

    /// Around each place that really waits (not where there was nothing to
    /// wait for): counts and reports it. `function` is the public function,
    /// a string literal. See wait_diagnostics.hpp.
    class WaitScope {
        const char* function;
        std::chrono::steady_clock::time_point from = std::chrono::steady_clock::now();
    public:
        explicit WaitScope(const char* name) : function(name) {}
        ~WaitScope();
        WaitScope(const WaitScope&) = delete;
        WaitScope& operator=(const WaitScope&) = delete;
    };

} // namespace systems::leal::campello_gpu::detail
