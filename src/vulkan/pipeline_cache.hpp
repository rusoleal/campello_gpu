#pragma once

#include <atomic>
#include <chrono>
#include <future>
#include <mutex>
#include <string>
#include <vector>
#include <vulkan/vulkan.h>

namespace systems::leal::campello_gpu {

    /**
     * The driver's compiled pipelines, kept in a file between runs
     * (Device::setPipelineCacheDirectory()): one file per GPU and driver.
     *
     * Saved on a thread of its own, once no pipeline has been made for a
     * while (apps on phones are killed, not closed), and with the device.
     */
    class PipelineCache {
    public:
        void init(VkDevice device, const VkPhysicalDeviceProperties& properties);
        /// Reads the file. Empty: nothing is kept.
        void setDirectory(const std::string& directory);
        /// For vkCreate*Pipelines; null when nothing is kept. Any thread.
        VkPipelineCache get() const { return cache; }
        /// A pipeline was made with it.
        void changed();
        /// Starts saving when it's time to. Never waits.
        void tick();
        /// Saves what isn't yet, waiting for it. The device is going away.
        void close();

    private:
        using Clock = std::chrono::steady_clock;

        VkDevice                     device = VK_NULL_HANDLE;
        VkPhysicalDeviceProperties   gpu{};
        std::atomic<VkPipelineCache> cache{VK_NULL_HANDLE};
        std::atomic<bool>            dirty{false};
        std::mutex                   mutex;       // the ones below
        std::vector<VkPipelineCache> replaced;    // other threads may still use them
        std::string                  file;
        size_t                       kept = 0;    // hash of the file's contents
        Clock::time_point            lastChange{};
        std::future<void>            saving;

        void save(VkPipelineCache from, const std::string& to);
        bool valid(const std::vector<char>& data) const;
    };

} // namespace systems::leal::campello_gpu
