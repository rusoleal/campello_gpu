#pragma once

#include <functional>
#include <memory>
#include <mutex>
#include <utility>
#include <vector>

namespace systems::leal::campello_gpu::detail {

    /// The async operations of a device, delivered by Device::processEvents().
    /// `ready` polls and never waits; `finish(true)` delivers the result,
    /// `finish(false)` reports failure (the device is going away). Both run
    /// on the thread that calls process(), outside the lock: a callback may
    /// start new operations, or let go of resources.
    class EventQueue {
        struct Event {
            std::function<bool()>     ready;
            std::function<void(bool)> finish;
        };
        std::mutex         mutex;
        std::vector<Event> events;
        bool               closed = false;
    public:
        void add(std::function<bool()> ready, std::function<void(bool)> finish) {
            std::lock_guard<std::mutex> lock(mutex);
            if (closed) return;
            events.push_back({std::move(ready), std::move(finish)});
        }

        /// Delivers what is ready, in the order it was started. Returns how many.
        size_t process() {
            std::vector<Event> now;
            {
                std::lock_guard<std::mutex> lock(mutex);
                now.swap(events);
            }
            size_t delivered = 0;
            std::vector<Event> later;
            for (auto& e : now) {
                if (!e.ready()) { later.push_back(std::move(e)); continue; }
                e.finish(true);
                ++delivered;
            }
            if (!later.empty()) {
                std::lock_guard<std::mutex> lock(mutex);
                later.insert(later.end(), std::make_move_iterator(events.begin()), std::make_move_iterator(events.end()));
                events.swap(later);
            }
            return delivered;
        }

        /// At device destruction, once the GPU is idle. What a callback
        /// starts then is dropped.
        void cancel() {
            std::vector<Event> now;
            {
                std::lock_guard<std::mutex> lock(mutex);
                closed = true;
                now.swap(events);
            }
            for (auto& e : now) e.finish(false);
        }
    };

} // namespace systems::leal::campello_gpu::detail
