#pragma once

#include "common.hpp"

namespace systems::leal::campello_gpu {

    struct MetalBufferHandle {
        MTL::Buffer*        buffer;
        uint64_t            size;
        MetalDeviceData*    deviceData;
        /// The GPU can write it with nothing but copies (mapRead buffers), so
        /// download() waits for the recorded ones only, not for all work.
        bool                onlyCopies = false;
        std::mutex          copiesMutex;
        std::vector<MetalCommands> copies;  // unfinished or not committed yet

        MetalBufferHandle(MTL::Buffer *b, uint64_t s, MetalDeviceData *d) : buffer(b), size(s), deviceData(d) {}

        void copiedBy(MTL::CommandBuffer *cmd) {
            if (!onlyCopies) return;
            std::lock_guard<std::mutex> lock(copiesMutex);
            std::erase_if(copies, [&](const MetalCommands &c) { return isFinished(c.get()) || c.get() == cmd; });
            copies.push_back(NS::RetainPtr(cmd));
        }

        /// What a read of the buffer has to wait for (null: nothing).
        MetalCommands lastWrite() {
            if (!onlyCopies) return deviceData->committedLast();
            std::lock_guard<std::mutex> lock(copiesMutex);
            for (size_t i = copies.size(); i-- > 0;) {
                const auto status = copies[i]->status();
                if (status == MTL::CommandBufferStatusCommitted || status == MTL::CommandBufferStatusScheduled)
                    return copies[i];
            }
            return {};
        }
    };

}
