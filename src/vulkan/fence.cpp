#include "common.hpp"
#include <campello_gpu/fence.hpp>

using namespace systems::leal::campello_gpu;

Fence::Fence(void *pd) : native(pd) {}

Fence::~Fence() {
    delete static_cast<VulkanFenceData *>(native);
}

static std::shared_ptr<Recycler::Fence> current(void *native) {
    auto *data = static_cast<VulkanFenceData *>(native);
    std::lock_guard<std::mutex> lock(data->mutex);
    return data->fence;
}

bool Fence::wait(uint64_t timeoutNs) {
    if (native == nullptr) return true;
    const auto fence = current(native);
    if (!fence) return true;

    VkResult result = fence->status();
    if (result == VK_NOT_READY && timeoutNs > 0) {
        detail::WaitScope wait("Fence::wait");
        result = fence->wait(timeoutNs);
    }
    // A lost device will never make further progress on this fence, so further
    // waiting can't help -- treat it the same as a normal signal (wait()
    // returning true does not imply success; see didFail()'s doc comment).
    return (result == VK_SUCCESS || result == VK_ERROR_DEVICE_LOST);
}

bool Fence::isSignaled() const {
    if (native == nullptr) return true;
    const auto fence = current(native);
    return !fence || fence->status() != VK_NOT_READY;
}

static bool refused(void *native) {
    auto *data = static_cast<VulkanFenceData *>(native);
    std::lock_guard<std::mutex> lock(data->mutex);
    return data->refused;
}

bool Fence::didFail() const {
    if (native == nullptr) return false;
    if (refused(native)) return true;
    auto *data = static_cast<VulkanFenceData *>(native);
    std::shared_ptr<Recycler::Fence>  fence;
    std::shared_ptr<Recycler::Timing> timing;
    {
        std::lock_guard<std::mutex> lock(data->mutex);
        fence  = data->fence;
        timing = data->timing;
    }
    if (!fence) return false;
    // Vulkan has no status per submission the way Metal's MTLCommandBuffer::status()
    // does: VK_ERROR_DEVICE_LOST means that the whole VkDevice is gone and must be
    // recreated. Some drivers don't even say that here, only on the next submission.
    const VkResult status = fence->status();
    if (status == VK_SUCCESS && timing && !timing->finished()) fence->owner->lost = true;
    return fence->owner->lost;
}

std::string Fence::failureReason() const {
    if (!didFail()) return {};
    const auto fence = current(native);
    if (!fence) return "vkQueueSubmit failed: the driver refused the submission, or the device was lost before it";
    return "VK_ERROR_DEVICE_LOST: the Vulkan device was lost (GPU hang/TDR, "
           "driver crash, or hardware fault); this VkDevice and all resources "
           "created from it are unusable and must be destroyed and recreated.";
}
