#include "pipeline_cache.hpp"

#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <random>

using namespace systems::leal::campello_gpu;
namespace fs = std::filesystem;

namespace {
constexpr auto kQuiet = std::chrono::seconds(2);

// Before the driver's data: a file cut short, or damaged, isn't given to it.
struct FileHeader {
    char     magic[8] = {'C', 'G', 'P', 'U', 'V', 'K', 'P', '1'};
    uint64_t size = 0;
    uint64_t hash = 0;
};

uint64_t hashOf(const char* data, size_t size) {  // FNV-1a
    uint64_t h = 1469598103934665603ull;
    for (size_t i = 0; i < size; ++i) { h ^= uint8_t(data[i]); h *= 1099511628211ull; }
    return h;
}
}

void PipelineCache::init(VkDevice d, const VkPhysicalDeviceProperties& properties) {
    device = d;
    gpu = properties;
}

// Drivers check this themselves, but not all of them well.
bool PipelineCache::valid(const std::vector<char>& data) const {
    VkPipelineCacheHeaderVersionOne h;
    if (data.size() < sizeof h) return false;
    std::memcpy(&h, data.data(), sizeof h);
    return h.headerVersion == VK_PIPELINE_CACHE_HEADER_VERSION_ONE && h.vendorID == gpu.vendorID &&
           h.deviceID == gpu.deviceID && !std::memcmp(h.pipelineCacheUUID, gpu.pipelineCacheUUID, VK_UUID_SIZE);
}

void PipelineCache::setDirectory(const std::string& directory) {
    std::string path;
    std::vector<char> data;
    if (!directory.empty()) {
        char name[80];
        int n = std::snprintf(name, sizeof name, "vulkan_%04x_%04x_", gpu.vendorID, gpu.deviceID);
        for (uint8_t b : gpu.pipelineCacheUUID) n += std::snprintf(name + n, sizeof name - n, "%02x", b);
        path = (fs::path(directory) / (std::string(name) + ".bin")).string();
        std::ifstream in(path, std::ios::binary);
        FileHeader h, expected;
        if (in.read(reinterpret_cast<char*>(&h), sizeof h) && !std::memcmp(h.magic, expected.magic, sizeof h.magic)) {
            data.assign(std::istreambuf_iterator<char>(in), {});
            if (data.size() != h.size || hashOf(data.data(), data.size()) != h.hash || !valid(data)) data.clear();
        }
    }
    VkPipelineCache made = VK_NULL_HANDLE;
    if (!path.empty()) {
        VkPipelineCacheCreateInfo info{VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO};
        info.initialDataSize = data.size();
        info.pInitialData    = data.data();
        if (vkCreatePipelineCache(device, &info, nullptr, &made) != VK_SUCCESS && !data.empty()) {
            data.clear();
            info.initialDataSize = 0;
            info.pInitialData    = nullptr;
            if (vkCreatePipelineCache(device, &info, nullptr, &made) != VK_SUCCESS) made = VK_NULL_HANDLE;
        }
    }
    std::lock_guard<std::mutex> lock(mutex);
    file  = path;
    kept  = data.empty() ? 0 : hashOf(data.data(), data.size());
    dirty = false;
    if (VkPipelineCache old = cache.exchange(made)) replaced.push_back(old);
}

void PipelineCache::changed() {
    if (!cache) return;
    std::lock_guard<std::mutex> lock(mutex);
    lastChange = Clock::now();
    dirty = true;
}

void PipelineCache::tick() {
    if (!dirty) return;
    std::lock_guard<std::mutex> lock(mutex);
    if (!dirty || Clock::now() - lastChange < kQuiet) return;
    if (saving.valid() && saving.wait_for(std::chrono::seconds(0)) != std::future_status::ready) return;
    dirty = false;
    saving = std::async(std::launch::async, [this, from = cache.load(), to = file] { save(from, to); });
}

void PipelineCache::save(VkPipelineCache from, const std::string& to) {
    size_t size = 0;
    if (!from || vkGetPipelineCacheData(device, from, &size, nullptr) != VK_SUCCESS || !size) return;
    std::vector<char> data(size);
    // Another pipeline may have been made meanwhile: VK_INCOMPLETE, saved next time.
    if (vkGetPipelineCacheData(device, from, &size, data.data()) != VK_SUCCESS) return;
    FileHeader h;
    h.size = size;
    h.hash = hashOf(data.data(), size);
    {
        std::lock_guard<std::mutex> lock(mutex);
        if (to == file) {
            if (h.hash == kept) return;
            kept = h.hash;
        }
    }
    // Written whole: other processes may read it.
    std::error_code ec;
    fs::create_directories(fs::path(to).parent_path(), ec);
    const std::string part = to + "." + std::to_string(std::random_device{}()) + ".part";
    bool written;
    {
        std::ofstream out(part, std::ios::binary | std::ios::trunc);
        out.write(reinterpret_cast<const char*>(&h), sizeof h);
        out.write(data.data(), std::streamsize(size));
        out.flush();
        written = bool(out);
    }
    if (written) fs::rename(part, to, ec);
    if (!written || ec) {
        fs::remove(part, ec);
        std::lock_guard<std::mutex> lock(mutex);
        if (to == file) kept = 0;  // try again after the next pipeline
    }
}

void PipelineCache::close() {
    if (saving.valid()) saving.wait();
    if (dirty.exchange(false)) save(cache, file);
    if (VkPipelineCache c = cache.exchange(VK_NULL_HANDLE)) replaced.push_back(c);
    for (VkPipelineCache c : replaced) vkDestroyPipelineCache(device, c, nullptr);
    replaced.clear();
}
