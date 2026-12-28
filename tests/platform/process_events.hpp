#pragma once

#include <chrono>
#include <thread>
#include <campello_gpu/device.hpp>
#if defined(__EMSCRIPTEN__)
#include <emscripten.h>
#endif

// One turn of an app's frame loop. On the web the browser's event loop must
// run for the GPU's results to arrive (ASYNCIFY).
inline void sleepBriefly() {
#if defined(__EMSCRIPTEN__)
    emscripten_sleep(1);
#else
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
#endif
}

// Runs processEvents() as a frame loop would, until `done()` or ~5 s.
template <typename Done>
bool processEventsUntil(systems::leal::campello_gpu::Device& device, Done&& done) {
    for (int i = 0; i < 5000 && !done(); ++i) {
        device.processEvents();
        if (!done()) sleepBriefly();
    }
    return done();
}
