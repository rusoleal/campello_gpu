#include <campello_gpu/wait_diagnostics.hpp>
#include "wait_scope.hpp"

#include <atomic>
#include <cstdio>
#include <map>
#include <memory>
#include <mutex>
#include <string>

#if defined(__ANDROID__)
#include <android/log.h>
#endif

namespace systems::leal::campello_gpu {

namespace {

using Report = std::function<void(const char*, double)>;

thread_local uint64_t t_waits = 0;

#ifdef NDEBUG
std::atomic<double> g_thresholdMs{0};
#else
std::atomic<double> g_thresholdMs{2};
#endif

struct Reports {
    std::mutex mutex;
    std::shared_ptr<Report> report;  // null: the log
    std::map<std::string, std::chrono::steady_clock::time_point> logged;
};
Reports& reports() {
    static Reports* r = new Reports();  // never destroyed: threads may still wait at exit
    return *r;
}

} // namespace

uint64_t blockingWaitCount() { return t_waits; }

void setSlowWaitReport(double thresholdMs, std::function<void(const char*, double)> report) {
    auto& r = reports();
    std::lock_guard<std::mutex> lock(r.mutex);
    r.report = report ? std::make_shared<Report>(std::move(report)) : nullptr;
    r.logged.clear();
    g_thresholdMs = thresholdMs;
}

detail::WaitScope::~WaitScope() {
    ++t_waits;
    const double threshold = g_thresholdMs.load(std::memory_order_relaxed);
    if (threshold <= 0) return;
    const auto now = std::chrono::steady_clock::now();
    const double ms = std::chrono::duration<double, std::milli>(now - from).count();
    if (ms < threshold) return;
    auto& r = reports();
    std::shared_ptr<Report> report;
    {
        std::lock_guard<std::mutex> lock(r.mutex);
        report = r.report;
        if (!report) {
            auto& last = r.logged[function];
            if (last.time_since_epoch().count() != 0 && now - last < std::chrono::seconds(1)) return;
            last = now;
        }
    }
    if (report) {
        (*report)(function, ms);
        return;
    }
#if defined(__ANDROID__)
    __android_log_print(ANDROID_LOG_WARN, "campello_gpu", "%s waited %.1f ms", function, ms);
#else
    std::fprintf(stderr, "[campello_gpu] %s waited %.1f ms\n", function, ms);
#endif
}

} // namespace systems::leal::campello_gpu
