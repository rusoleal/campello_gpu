#pragma once

#include <string>

// What this device's Vulkan driver offers. Uses its own VkInstance, so it
// works even where campello_gpu fails to create a device.
std::string vulkanReport();
