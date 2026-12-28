#pragma once

// HarmonyOS / OpenHarmony logging (hilog).

#include <cstdarg>
#include <cstdio>
#include <hilog/log.h>

namespace systems::leal::campello_gpu {

    // Formats here rather than in hilog: it prints plain %s / %d arguments as
    // "<private>", and only understands its own "%{public}s" form.
    __attribute__((format(printf, 3, 4)))
    inline void ohosLog(bool error, const char *tag, const char *fmt, ...) {
        char message[1024];
        va_list args;
        va_start(args, fmt);
        std::vsnprintf(message, sizeof(message), fmt, args);
        va_end(args);
        OH_LOG_Print(LOG_APP, error ? LOG_ERROR : LOG_DEBUG, 0, tag, "%{public}s", message);
    }

} // namespace systems::leal::campello_gpu
