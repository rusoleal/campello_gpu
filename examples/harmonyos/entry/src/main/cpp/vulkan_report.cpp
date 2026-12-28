#include "vulkan_report.hpp"

#include <algorithm>
#include <vector>
#include <vulkan/vulkan.h>

namespace {

std::string version(uint32_t v) {
    return std::to_string(VK_API_VERSION_MAJOR(v)) + "." + std::to_string(VK_API_VERSION_MINOR(v)) + "." +
           std::to_string(VK_API_VERSION_PATCH(v));
}

std::string names(std::vector<VkExtensionProperties> extensions) {
    std::sort(extensions.begin(), extensions.end(), [](const auto &a, const auto &b) {
        return std::string(a.extensionName) < b.extensionName;
    });
    std::string out;
    for (const auto &e : extensions) out += std::string("  ") + e.extensionName + "\n";
    return out;
}

} // namespace

std::string vulkanReport() {
    uint32_t loader = VK_API_VERSION_1_0;
    vkEnumerateInstanceVersion(&loader);
    std::string out = "Vulkan loader " + version(loader) + "\n";

    uint32_t count = 0;
    vkEnumerateInstanceExtensionProperties(nullptr, &count, nullptr);
    std::vector<VkExtensionProperties> extensions(count);
    vkEnumerateInstanceExtensionProperties(nullptr, &count, extensions.data());
    extensions.resize(count);
    out += "Instance extensions (" + std::to_string(count) + "):\n" + names(extensions);

    VkApplicationInfo app{};
    app.sType      = VK_STRUCTURE_TYPE_APPLICATION_INFO;
    app.apiVersion = VK_API_VERSION_1_3;
    VkInstanceCreateInfo info{};
    info.sType            = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
    info.pApplicationInfo = &app;
    VkInstance instance = VK_NULL_HANDLE;
    VkResult result = vkCreateInstance(&info, nullptr, &instance);
    if (result != VK_SUCCESS) return out + "vkCreateInstance failed: " + std::to_string(result) + "\n";

    count = 0;
    vkEnumeratePhysicalDevices(instance, &count, nullptr);
    std::vector<VkPhysicalDevice> devices(count);
    vkEnumeratePhysicalDevices(instance, &count, devices.data());
    devices.resize(count);
    if (devices.empty()) out += "No Vulkan device\n";
    for (VkPhysicalDevice device : devices) {
        VkPhysicalDeviceProperties p{};
        vkGetPhysicalDeviceProperties(device, &p);
        out += std::string("\n") + p.deviceName + "\n";
        out += "Vulkan " + version(p.apiVersion) + ", driver " + std::to_string(p.driverVersion) + ", vendor " +
               std::to_string(p.vendorID) + ", device " + std::to_string(p.deviceID) + "\n";
        out += "Max 2D texture " + std::to_string(p.limits.maxImageDimension2D) + ", push constants " +
               std::to_string(p.limits.maxPushConstantsSize) + " bytes\n";
        uint32_t n = 0;
        vkEnumerateDeviceExtensionProperties(device, nullptr, &n, nullptr);
        std::vector<VkExtensionProperties> deviceExtensions(n);
        vkEnumerateDeviceExtensionProperties(device, nullptr, &n, deviceExtensions.data());
        deviceExtensions.resize(n);
        out += "Device extensions (" + std::to_string(n) + "):\n" + names(deviceExtensions);
    }
    vkDestroyInstance(instance, nullptr);
    return out;
}
