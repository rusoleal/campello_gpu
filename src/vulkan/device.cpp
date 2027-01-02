#include <atomic>
#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <vector>
#include <vulkan/vulkan.h>
#ifdef __ANDROID__
#include <vulkan/vulkan_android.h>
#endif
#ifdef __OHOS__
#include <native_window/external_window.h>
#include <vulkan/vulkan_ohos.h>
#include "ohos_log.hpp"
#endif
#include "linux_wsi.hpp"
#include "campello_gpu_config.h"
#include <campello_gpu/device.hpp>
#include <campello_gpu/validation_diagnostics.hpp>
#include <campello_gpu/adapter.hpp>
#include <campello_gpu/bind_group.hpp>
#include <campello_gpu/bind_group_layout.hpp>
#include <campello_gpu/command_buffer.hpp>
#include <campello_gpu/constants/pixel_format.hpp>
#include <campello_gpu/shader_module.hpp>
#include <campello_gpu/render_pipeline.hpp>
#include <campello_gpu/acceleration_structure.hpp>
#include <campello_gpu/ray_tracing_pipeline.hpp>
#include <campello_gpu/descriptors/bottom_level_acceleration_structure_descriptor.hpp>
#include <campello_gpu/descriptors/top_level_acceleration_structure_descriptor.hpp>
#include <campello_gpu/descriptors/ray_tracing_pipeline_descriptor.hpp>
#include "acceleration_structure_handle.hpp"
#include "ray_tracing_pipeline_handle.hpp"
#include "buffer_handle.hpp"
#include "texture_handle.hpp"
#include "shader_module_handle.hpp"
#include "render_pipeline_handle.hpp"
#include "sampler_handle.hpp"
#include "query_set_handle.hpp"
#include "compute_pipeline_handle.hpp"
#include "pipeline_layout_handle.hpp"
#include "bind_group_handle.hpp"
#include "bind_group_layout_handle.hpp"
#include "command_buffer_handle.hpp"
#include "surface_handle.hpp"
#include "command_encoder_handle.hpp"
#include "common.hpp"
#include "../common/texture_layout.hpp"

using namespace systems::leal::campello_gpu;

VkInstance instance = nullptr;

// Tracks the live Wayland DeviceData so campello_gpu_wayland_resize() can reach it
// without going through the public API. Set when a Wayland device is created,
// cleared in ~Device(). Single-device assumption matches campello_widgets' usage.
static DeviceData* g_wayland_device = nullptr;

// Function pointers for VK_KHR_dynamic_rendering (needed for Android API 28 / Vulkan 1.1)
PFN_vkCmdBeginRenderingKHR pfnCmdBeginRenderingKHR = nullptr;
PFN_vkCmdEndRenderingKHR pfnCmdEndRenderingKHR = nullptr;

// ---------------------------------------------------------------------------
// Validation layer support
// ---------------------------------------------------------------------------
#ifdef CAMPELLO_GPU_VALIDATION

static VkDebugUtilsMessengerEXT g_debugMessenger = VK_NULL_HANDLE;

// Backs validationErrorCount()/resetValidationErrorCount() (see
// validation_diagnostics.hpp) -- lets a test assert "no validation errors
// fired" programmatically instead of a human reading stderr.
static std::atomic<uint64_t> g_validationErrorCount{0};

static VKAPI_ATTR VkBool32 VKAPI_CALL validationCallback(
    VkDebugUtilsMessageSeverityFlagBitsEXT severity,
    VkDebugUtilsMessageTypeFlagsEXT /*type*/,
    const VkDebugUtilsMessengerCallbackDataEXT *data,
    void * /*userData*/)
{
    const char *tag = "VERBOSE";
    if      (severity & VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT)   { tag = "ERROR"; g_validationErrorCount.fetch_add(1, std::memory_order_relaxed); }
    else if (severity & VK_DEBUG_UTILS_MESSAGE_SEVERITY_WARNING_BIT_EXT) tag = "WARNING";
    else if (severity & VK_DEBUG_UTILS_MESSAGE_SEVERITY_INFO_BIT_EXT)    tag = "INFO";

#ifdef __ANDROID__
    __android_log_print(ANDROID_LOG_DEBUG, "campello_gpu_validation",
                        "[Vulkan %s] %s", tag, data->pMessage);
#elif defined(__OHOS__)
    ohosLog((severity & VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT) != 0,
            "campello_gpu_validation", "[Vulkan %s] %s", tag, data->pMessage);
#else
    fprintf(stderr, "[Vulkan %s] %s\n", tag, data->pMessage);
#endif
    return VK_FALSE;
}

static void setupDebugMessenger(VkInstance inst)
{
    auto pfn = (PFN_vkCreateDebugUtilsMessengerEXT)
        vkGetInstanceProcAddr(inst, "vkCreateDebugUtilsMessengerEXT");
    if (!pfn) return;

    VkDebugUtilsMessengerCreateInfoEXT ci{};
    ci.sType = VK_STRUCTURE_TYPE_DEBUG_UTILS_MESSENGER_CREATE_INFO_EXT;
    ci.messageSeverity =
        VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT   |
        VK_DEBUG_UTILS_MESSAGE_SEVERITY_WARNING_BIT_EXT |
        VK_DEBUG_UTILS_MESSAGE_SEVERITY_INFO_BIT_EXT;
    ci.messageType =
        VK_DEBUG_UTILS_MESSAGE_TYPE_GENERAL_BIT_EXT    |
        VK_DEBUG_UTILS_MESSAGE_TYPE_VALIDATION_BIT_EXT |
        VK_DEBUG_UTILS_MESSAGE_TYPE_PERFORMANCE_BIT_EXT;
    ci.pfnUserCallback = validationCallback;
    pfn(inst, &ci, nullptr, &g_debugMessenger);
}

#endif // CAMPELLO_GPU_VALIDATION

namespace systems::leal::campello_gpu {

#ifdef CAMPELLO_GPU_VALIDATION
    uint64_t validationErrorCount()
    {
        return g_validationErrorCount.load(std::memory_order_relaxed);
    }

    void resetValidationErrorCount()
    {
        g_validationErrorCount.store(0, std::memory_order_relaxed);
    }
#else
    // No messenger installed in this build -- nothing to count. See
    // validation_diagnostics.hpp's doc comment: a test asserting on these
    // is only meaningful in a CAMPELLO_GPU_VALIDATION=ON build.
    uint64_t validationErrorCount() { return 0; }
    void resetValidationErrorCount() {}
#endif

} // namespace systems::leal::campello_gpu

// Whether the instance enabled VK_KHR_get_surface_capabilities2 (set when the
// instance is created, read when devices are created).
static bool g_hasSurfaceCapabilities2 = false;

// Creates a compatible VkRenderPass for the traditional-render-pass fallback path.
// colorFinalLayout: PRESENT_SRC_KHR for swapchain, GENERAL for offscreen.
VkRenderPass buildRenderPass(VkDevice device,
                                     VkFormat colorFormat,
                                     VkFormat depthFormat,
                                     VkAttachmentLoadOp colorLoadOp,
                                     VkImageLayout colorFinalLayout,
                                     uint32_t sampleCount,
                                     VkFormat resolveFormat,
                                     const std::vector<VkFormat>& extraColorFormats,
                                     const DepthAttachmentOps& depthOps,
                                     bool advancedBlendBarrier)
{
    std::vector<VkAttachmentDescription> attachments;
    const bool hasResolve = (resolveFormat != VK_FORMAT_UNDEFINED);
    const auto samples = static_cast<VkSampleCountFlagBits>(sampleCount);

    // A format of VK_FORMAT_UNDEFINED means "no color attachment" (depth-only,
    // or fully attachment-less passes) -- mirrors the existing hasDepth gate
    // below. Omitting this check made vkCreateRenderPass() reject the
    // request (VUID-VkAttachmentDescription-format-parameter forbids
    // VK_FORMAT_UNDEFINED on a real attachment), returning VK_NULL_HANDLE
    // and crashing callers that dereference the render pass unconditionally.
    bool hasColor = (colorFormat != VK_FORMAT_UNDEFINED);
    VkAttachmentReference colorRef{};
    if (hasColor) {
        VkAttachmentDescription colorAtt{};
        colorAtt.format         = colorFormat;
        colorAtt.samples        = samples;
        colorAtt.loadOp         = colorLoadOp;
        // With a resolve attachment, this (transient, multisampled) attachment's
        // own post-pass content is never read -- the resolve attachment built
        // below is what a later sample/composite actually uses. See
        // MetalDrawBackend's identical reasoning for its MSAA color texture.
        colorAtt.storeOp        = hasResolve ? VK_ATTACHMENT_STORE_OP_DONT_CARE
                                              : VK_ATTACHMENT_STORE_OP_STORE;
        colorAtt.stencilLoadOp  = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
        colorAtt.stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
        // For LOAD: initial layout = the layout the image was left in after the previous pass.
        // For CLEAR: initial layout = UNDEFINED (content discarded).
        colorAtt.initialLayout  = (colorLoadOp == VK_ATTACHMENT_LOAD_OP_LOAD)
                                  ? colorFinalLayout
                                  : VK_IMAGE_LAYOUT_UNDEFINED;
        // colorFinalLayout describes what the *sampled result* should end up as --
        // when resolving, that's the resolve attachment below, not this transient
        // one, so this attachment's own finalLayout is inconsequential (storeOp
        // above is DONT_CARE); COLOR_ATTACHMENT_OPTIMAL is simply a legal choice.
        colorAtt.finalLayout    = hasResolve ? VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL
                                              : colorFinalLayout;
        attachments.push_back(colorAtt);

        colorRef.attachment = (uint32_t)attachments.size() - 1;
        colorRef.layout     = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
    }

    bool hasDepth = (depthFormat != VK_FORMAT_UNDEFINED);
    VkAttachmentDescription depthAtt{};
    VkAttachmentReference   depthRef{};
    if (hasDepth) {
        depthAtt.format         = depthFormat;
        // Every attachment in a subpass must share one sample count -- see
        // RenderPipelineDescriptor::sampleCount's doc comment.
        depthAtt.samples        = samples;
        depthAtt.loadOp         = depthOps.loadOp;
        depthAtt.storeOp        = depthOps.storeOp;
        depthAtt.stencilLoadOp  = depthOps.stencilLoadOp;
        depthAtt.stencilStoreOp = depthOps.stencilStoreOp;
        // Loading keeps the contents, so the layout they are in now; a clear
        // discards them (UNDEFINED is always a valid starting layout then).
        depthAtt.initialLayout  = depthOps.initialLayout;
        depthAtt.finalLayout    = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
        attachments.push_back(depthAtt);
        depthRef.attachment = (uint32_t)attachments.size() - 1;
        depthRef.layout     = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
    }

    VkAttachmentReference resolveRef{};
    if (hasResolve) {
        VkAttachmentDescription resolveAtt{};
        resolveAtt.format         = resolveFormat;
        resolveAtt.samples        = VK_SAMPLE_COUNT_1_BIT;
        // Fully overwritten by the resolve operation -- no need to load prior content.
        resolveAtt.loadOp         = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
        resolveAtt.storeOp        = VK_ATTACHMENT_STORE_OP_STORE;
        resolveAtt.stencilLoadOp  = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
        resolveAtt.stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
        resolveAtt.initialLayout  = VK_IMAGE_LAYOUT_UNDEFINED;
        resolveAtt.finalLayout    = colorFinalLayout;
        attachments.push_back(resolveAtt);
        resolveRef.attachment = (uint32_t)attachments.size() - 1;
        resolveRef.layout     = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
    }

    // Color attachments 1..N-1 (multiple render targets): pushed last, so
    // color 0 / depth / resolve keep their indices; never resolved.
    std::vector<VkAttachmentReference> colorRefs;
    std::vector<VkAttachmentReference> resolveRefs;
    if (hasColor) {
        colorRefs.push_back(colorRef);
        resolveRefs.push_back(resolveRef);
        for (VkFormat extraFormat : extraColorFormats) {
            VkAttachmentDescription extraAtt{};
            extraAtt.format         = extraFormat;
            extraAtt.samples        = samples;
            extraAtt.loadOp         = colorLoadOp;
            extraAtt.storeOp        = VK_ATTACHMENT_STORE_OP_STORE;
            extraAtt.stencilLoadOp  = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
            extraAtt.stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
            extraAtt.initialLayout  = (colorLoadOp == VK_ATTACHMENT_LOAD_OP_LOAD)
                                      ? colorFinalLayout
                                      : VK_IMAGE_LAYOUT_UNDEFINED;
            extraAtt.finalLayout    = colorFinalLayout;
            attachments.push_back(extraAtt);
            VkAttachmentReference ref{};
            ref.attachment = (uint32_t)attachments.size() - 1;
            ref.layout     = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
            colorRefs.push_back(ref);
            resolveRefs.push_back({VK_ATTACHMENT_UNUSED, VK_IMAGE_LAYOUT_UNDEFINED});
        }
    }

    VkSubpassDescription subpass{};
    subpass.pipelineBindPoint       = VK_PIPELINE_BIND_POINT_GRAPHICS;
    subpass.colorAttachmentCount    = (uint32_t)colorRefs.size();
    subpass.pColorAttachments       = hasColor ? colorRefs.data() : nullptr;
    subpass.pResolveAttachments     = (hasColor && hasResolve) ? resolveRefs.data() : nullptr;
    subpass.pDepthStencilAttachment = hasDepth ? &depthRef : nullptr;

    VkSubpassDependency dep{};
    dep.srcSubpass    = VK_SUBPASS_EXTERNAL;
    dep.dstSubpass    = 0;
    // Earlier passes' attachment writes land before this one loads (or
    // overwrites) them: a pass that loads the depth or color of the previous one.
    dep.srcStageMask  = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT
                      | (hasDepth ? VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT |
                                    VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT : 0u);
    dep.srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT
                      | (hasDepth ? VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT : 0u);
    dep.dstStageMask  = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT
                      | (hasDepth ? VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT |
                                    VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT : 0u);
    dep.dstAccessMask = VK_ACCESS_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT
                      | (hasDepth ? VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT |
                                    VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT : 0u);

    VkRenderPassCreateInfo rpInfo{};
    rpInfo.sType           = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO;
    rpInfo.attachmentCount = (uint32_t)attachments.size();
    rpInfo.pAttachments    = attachments.data();
    rpInfo.subpassCount    = 1;
    rpInfo.pSubpasses      = &subpass;
    // Non-coherent advanced blending: the barrier RenderPassEncoder puts
    // before each draw with such a pipeline needs this self-dependency (a
    // barrier inside a pass must be one of its subpass's). By region: each
    // pixel waits only for earlier writes to itself.
    VkSubpassDependency deps[2] = {dep, {}};
    deps[1].srcSubpass      = 0;
    deps[1].dstSubpass      = 0;
    deps[1].srcStageMask    = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
    deps[1].dstStageMask    = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
    deps[1].srcAccessMask   = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
    deps[1].dstAccessMask   = VK_ACCESS_COLOR_ATTACHMENT_READ_NONCOHERENT_BIT_EXT;
    deps[1].dependencyFlags = VK_DEPENDENCY_BY_REGION_BIT;
    const bool selfDependency = advancedBlendBarrier && hasColor;
    rpInfo.dependencyCount = selfDependency ? 2 : 1;
    rpInfo.pDependencies   = deps;

    VkRenderPass rp = VK_NULL_HANDLE;
    vkCreateRenderPass(device, &rpInfo, nullptr, &rp);
    return rp;
}

void loadDynamicRenderingFunctions(VkDevice device)
{
    // Prefer Vulkan 1.3 core entry points; fall back to VK_KHR_dynamic_rendering.
    pfnCmdBeginRenderingKHR = (PFN_vkCmdBeginRenderingKHR)vkGetDeviceProcAddr(device, "vkCmdBeginRendering");
    if (!pfnCmdBeginRenderingKHR)
        pfnCmdBeginRenderingKHR = (PFN_vkCmdBeginRenderingKHR)vkGetDeviceProcAddr(device, "vkCmdBeginRenderingKHR");
    pfnCmdEndRenderingKHR = (PFN_vkCmdEndRenderingKHR)vkGetDeviceProcAddr(device, "vkCmdEndRendering");
    if (!pfnCmdEndRenderingKHR)
        pfnCmdEndRenderingKHR = (PFN_vkCmdEndRenderingKHR)vkGetDeviceProcAddr(device, "vkCmdEndRenderingKHR");

}

// vkGetBufferDeviceAddress is Vulkan 1.2 core; load via proc addr so it works on API-28 (Vulkan 1.1).
PFN_vkGetBufferDeviceAddress pfnGetBufferDeviceAddress = nullptr;

// Function pointers for VK_KHR_acceleration_structure and VK_KHR_ray_tracing_pipeline.
PFN_vkCreateAccelerationStructureKHR           pfnCreateAccelerationStructureKHR          = nullptr;
PFN_vkDestroyAccelerationStructureKHR          pfnDestroyAccelerationStructureKHR         = nullptr;
PFN_vkGetAccelerationStructureBuildSizesKHR    pfnGetAccelerationStructureBuildSizesKHR   = nullptr;
PFN_vkCmdBuildAccelerationStructuresKHR        pfnCmdBuildAccelerationStructuresKHR       = nullptr;
PFN_vkCmdCopyAccelerationStructureKHR          pfnCmdCopyAccelerationStructureKHR         = nullptr;
PFN_vkGetAccelerationStructureDeviceAddressKHR pfnGetAccelerationStructureDeviceAddressKHR = nullptr;
PFN_vkCreateRayTracingPipelinesKHR             pfnCreateRayTracingPipelinesKHR            = nullptr;
PFN_vkGetRayTracingShaderGroupHandlesKHR       pfnGetRayTracingShaderGroupHandlesKHR      = nullptr;
PFN_vkCmdTraceRaysKHR                          pfnCmdTraceRaysKHR                         = nullptr;
PFN_vkCmdWriteAccelerationStructuresPropertiesKHR pfnCmdWriteAccelerationStructuresPropertiesKHR = nullptr;

static void loadRayTracingFunctions(VkDevice device) {
    pfnGetBufferDeviceAddress           = (PFN_vkGetBufferDeviceAddress)           vkGetDeviceProcAddr(device, "vkGetBufferDeviceAddress");
    pfnCreateAccelerationStructureKHR          = (PFN_vkCreateAccelerationStructureKHR)         vkGetDeviceProcAddr(device, "vkCreateAccelerationStructureKHR");
    pfnDestroyAccelerationStructureKHR         = (PFN_vkDestroyAccelerationStructureKHR)        vkGetDeviceProcAddr(device, "vkDestroyAccelerationStructureKHR");
    pfnGetAccelerationStructureBuildSizesKHR   = (PFN_vkGetAccelerationStructureBuildSizesKHR)  vkGetDeviceProcAddr(device, "vkGetAccelerationStructureBuildSizesKHR");
    pfnCmdBuildAccelerationStructuresKHR       = (PFN_vkCmdBuildAccelerationStructuresKHR)      vkGetDeviceProcAddr(device, "vkCmdBuildAccelerationStructuresKHR");
    pfnCmdCopyAccelerationStructureKHR         = (PFN_vkCmdCopyAccelerationStructureKHR)        vkGetDeviceProcAddr(device, "vkCmdCopyAccelerationStructureKHR");
    pfnGetAccelerationStructureDeviceAddressKHR = (PFN_vkGetAccelerationStructureDeviceAddressKHR)vkGetDeviceProcAddr(device, "vkGetAccelerationStructureDeviceAddressKHR");
    pfnCreateRayTracingPipelinesKHR            = (PFN_vkCreateRayTracingPipelinesKHR)           vkGetDeviceProcAddr(device, "vkCreateRayTracingPipelinesKHR");
    pfnGetRayTracingShaderGroupHandlesKHR      = (PFN_vkGetRayTracingShaderGroupHandlesKHR)     vkGetDeviceProcAddr(device, "vkGetRayTracingShaderGroupHandlesKHR");
    pfnCmdTraceRaysKHR                         = (PFN_vkCmdTraceRaysKHR)                        vkGetDeviceProcAddr(device, "vkCmdTraceRaysKHR");
    pfnCmdWriteAccelerationStructuresPropertiesKHR = (PFN_vkCmdWriteAccelerationStructuresPropertiesKHR)
        vkGetDeviceProcAddr(device, "vkCmdWriteAccelerationStructuresPropertiesKHR");
}

VkFormat pixelFormatToNative(PixelFormat format);
PixelFormat nativeToPixelFormat(VkFormat format);

std::string queueFlagsToString(VkQueueFlags flags)
{
    std::vector<std::string> stringFlags;
    if (flags & VK_QUEUE_GRAPHICS_BIT)
        stringFlags.emplace_back("VK_QUEUE_GRAPHICS_BIT");
    if (flags & VK_QUEUE_COMPUTE_BIT)
        stringFlags.emplace_back("VK_QUEUE_COMPUTE_BIT");
    if (flags & VK_QUEUE_TRANSFER_BIT)
        stringFlags.emplace_back("VK_QUEUE_TRANSFER_BIT");
    if (flags & VK_QUEUE_SPARSE_BINDING_BIT)
        stringFlags.emplace_back("VK_QUEUE_SPARSE_BINDING_BIT");
    if (flags & VK_QUEUE_PROTECTED_BIT)
        stringFlags.emplace_back("VK_QUEUE_PROTECTED_BIT");
    if (flags & VK_QUEUE_VIDEO_DECODE_BIT_KHR)
        stringFlags.emplace_back("VK_QUEUE_VIDEO_DECODE_BIT_KHR");
    if (flags & VK_QUEUE_VIDEO_ENCODE_BIT_KHR)
        stringFlags.emplace_back("VK_QUEUE_VIDEO_ENCODE_BIT_KHR");
    if (flags & VK_QUEUE_OPTICAL_FLOW_BIT_NV)
        stringFlags.emplace_back("VK_QUEUE_OPTICAL_FLOW_BIT_NV");
    // if (flags&VK_QUEUE_DATA_GRAPH_BIT_ARM) stringFlags.push_back("VK_QUEUE_DATA_GRAPH_BIT_ARM");

    std::string toReturn = "[";
    if (!stringFlags.empty())
    {
        for (int a = 0; a < stringFlags.size() - 1; a++)
        {
            toReturn += stringFlags[a] + " | ";
        }
        toReturn += stringFlags[stringFlags.size() - 1];
    }
    toReturn += "]";
    return toReturn;
}

VkInstance systems::leal::campello_gpu::getInstance()
{

    if (instance != nullptr)
    {
        return instance;
    }

    uint32_t propertyCount=0;
    vkEnumerateInstanceLayerProperties(&propertyCount, nullptr);
    std::vector<VkLayerProperties> properties(propertyCount);
    vkEnumerateInstanceLayerProperties(&propertyCount, properties.data());

    uint32_t extensionCount = 0;
    std::vector<VkExtensionProperties> extensions;
    vkEnumerateInstanceExtensionProperties(nullptr, &extensionCount, nullptr);

    if (extensionCount > 0)
    {
        extensions.resize(extensionCount);
        vkEnumerateInstanceExtensionProperties(nullptr, &extensionCount, extensions.data());
    }

    VkApplicationInfo appInfo;
    appInfo.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
    appInfo.pApplicationName = "test";
    appInfo.applicationVersion = VK_MAKE_VERSION(1, 0, 0);
    appInfo.pEngineName = "campello_gpu";
    appInfo.engineVersion = VK_MAKE_VERSION(1, 0, 0);
    appInfo.apiVersion = VK_API_VERSION_1_3;
    appInfo.pNext = nullptr;

    auto hasInstanceExtension = [&](const char *name) -> bool {
        for (const auto &ext : extensions) {
            if (strcmp(ext.extensionName, name) == 0) return true;
        }
        return false;
    };

    std::vector<const char *> requiredExtensions;
#ifdef __ANDROID__
    requiredExtensions.push_back("VK_KHR_surface");
    requiredExtensions.push_back("VK_KHR_android_surface");
#elif defined(__OHOS__)
    requiredExtensions.push_back("VK_KHR_surface");
    requiredExtensions.push_back("VK_OHOS_surface");
#else
    if (hasInstanceExtension("VK_KHR_surface"))
        requiredExtensions.push_back("VK_KHR_surface");
    if (hasInstanceExtension("VK_KHR_xlib_surface"))
        requiredExtensions.push_back("VK_KHR_xlib_surface");
    if (hasInstanceExtension("VK_KHR_wayland_surface"))
        requiredExtensions.push_back("VK_KHR_wayland_surface");

    // Portability drivers (e.g. Mesa lavapipe, MoltenVK) require this extension and flag.
    bool enumeratePortability = hasInstanceExtension("VK_KHR_portability_enumeration");
    if (enumeratePortability)
        requiredExtensions.push_back("VK_KHR_portability_enumeration");
#endif

    // Required by VK_KHR_shared_presentable_image (front-buffer rendering,
    // Surface::setFrontBufferRendering()).
    if (hasInstanceExtension("VK_KHR_get_surface_capabilities2")) {
        requiredExtensions.push_back("VK_KHR_get_surface_capabilities2");
        g_hasSurfaceCapabilities2 = true;
    }

    std::vector<const char *> enabledLayers;

#ifdef CAMPELLO_GPU_VALIDATION
    // Request the Khronos validation layer if it is available.
    const char *wantedLayer = "VK_LAYER_KHRONOS_validation";
    bool validationLayerFound = false;
    for (uint32_t i = 0; i < propertyCount; ++i) {
        if (strcmp(properties[i].layerName, wantedLayer) == 0) {
            enabledLayers.push_back(wantedLayer);
            validationLayerFound = true;
            break;
        }
    }
    if (hasInstanceExtension(VK_EXT_DEBUG_UTILS_EXTENSION_NAME))
        requiredExtensions.push_back(VK_EXT_DEBUG_UTILS_EXTENSION_NAME);
#ifdef __ANDROID__
    __android_log_print(ANDROID_LOG_DEBUG, "campello_gpu",
                        "Validation layers: %s", validationLayerFound ? "ENABLED" : "NOT FOUND");
#elif defined(__OHOS__)
    ohosLog(false, "campello_gpu", "Validation layers: %s", validationLayerFound ? "ENABLED" : "NOT FOUND");
#else
    fprintf(stderr, "[campello_gpu] Validation layer %s: %s\n",
            wantedLayer, validationLayerFound ? "ENABLED" : "NOT FOUND — install vulkan-validationlayers");
#endif
#endif // CAMPELLO_GPU_VALIDATION

    VkInstanceCreateInfo instanceInfo;
    instanceInfo.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
    instanceInfo.pNext = nullptr;
#if defined(__ANDROID__) || defined(__OHOS__)
    instanceInfo.flags = 0;
#else
    instanceInfo.flags = enumeratePortability ? VK_INSTANCE_CREATE_ENUMERATE_PORTABILITY_BIT_KHR : 0;
#endif
    instanceInfo.enabledExtensionCount = requiredExtensions.size();
    instanceInfo.ppEnabledExtensionNames = requiredExtensions.data();
    instanceInfo.enabledLayerCount = static_cast<uint32_t>(enabledLayers.size());
    instanceInfo.ppEnabledLayerNames = enabledLayers.empty() ? nullptr : enabledLayers.data();
    instanceInfo.pApplicationInfo = &appInfo;

    VkInstance ins;
    auto res = vkCreateInstance(&instanceInfo, nullptr, &ins);
    if (res != VK_SUCCESS)
    {
        LOG_DEBUG("vkCreateInstance failed with error: %d", res);
        return nullptr;
    }
    instance = ins;

#ifdef CAMPELLO_GPU_VALIDATION
    setupDebugMessenger(ins);
#endif

    return ins;
}

Device::Device(void *pd)
{
    native = pd;
}

Device::~Device()
{
    if (native != nullptr)
    {
        auto deviceData = (DeviceData *)native;

        // Unregister from the Wayland resize helper before any teardown.
        if (g_wayland_device == deviceData)
            g_wayland_device = nullptr;

        // Wait for all GPU work to finish before tearing down.
        if (deviceData->hasCopyQueue()) deviceData->copyTransfers.waitForAll("Device::~Device");
        deviceData->transfers.waitForAll("Device::~Device");
        vkDeviceWaitIdle(deviceData->device);

        // Undelivered results are given up (their callbacks may drop
        // resources), then everything dropped before is destroyed.
        deviceData->events.cancel();
        for (auto& lane : deviceData->lanes)
            for (auto& slot : lane->slots) slot.commands.reset();
        deviceData->transfers.shutdown();
        if (deviceData->hasCopyQueue()) deviceData->copyTransfers.shutdown();
        // After it: a dropped pipeline may hold the last reference to its layout.
        deviceData->alive.reset();

        for (auto sem : deviceData->renderFinishedSemaphores) {
            if (sem != VK_NULL_HANDLE)
                vkDestroySemaphore(deviceData->device, sem, nullptr);
        }
        for (auto& lane : deviceData->lanes) {
            for (auto& slot : lane->slots) {
                vkDestroyDescriptorPool(deviceData->device, slot.descriptors, nullptr);
                if (slot.imageAvailable != VK_NULL_HANDLE)
                    vkDestroySemaphore(deviceData->device, slot.imageAvailable, nullptr);
            }
        }

        for (auto fb : deviceData->swapchainFramebuffers)
            vkDestroyFramebuffer(deviceData->device, fb, nullptr);
        if (deviceData->swapchainRenderPassLoad != VK_NULL_HANDLE)
            vkDestroyRenderPass(deviceData->device, deviceData->swapchainRenderPassLoad, nullptr);
        if (deviceData->swapchainRenderPassClear != VK_NULL_HANDLE)
            vkDestroyRenderPass(deviceData->device, deviceData->swapchainRenderPassClear, nullptr);

        for (auto& [key, cached] : deviceData->imagelessFramebufferCache)
            vkDestroyFramebuffer(deviceData->device, cached.framebuffer, nullptr);
        for (auto& [key, rp] : deviceData->offscreenRenderPassCache)
            vkDestroyRenderPass(deviceData->device, rp, nullptr);

        for (auto iv : deviceData->swapchainImageViews)
            vkDestroyImageView(deviceData->device, iv, nullptr);

        if (deviceData->swapchain != VK_NULL_HANDLE)
            vkDestroySwapchainKHR(deviceData->device, deviceData->swapchain, nullptr);

        if (deviceData->surface != VK_NULL_HANDLE)
            vkDestroySurfaceKHR(getInstance(), deviceData->surface, nullptr);

        for (VkDescriptorPool pool : deviceData->persistentDescriptorPools)
            vkDestroyDescriptorPool(deviceData->device, pool, nullptr);

#ifdef __ANDROID__
        destroyAhbConverter(deviceData);  // its pools, pipelines and imported buffers
#endif
        deviceData->pipelineCache.close();
        deviceData->recycler->close();
        if (deviceData->copyRecycler) deviceData->copyRecycler->close();
        vkDestroyDevice(deviceData->device, nullptr);
        delete deviceData;
    }
}

/*void *Device::getNative()
{
    return native;
}*/


std::shared_ptr<Device> Device::createDefaultDevice(void *pd)
{

    auto devicesDef = getAdapters();
    if (devicesDef.empty())
    {
        return nullptr;
    }

    return createDevice(devicesDef[0], pd);
}

std::vector<std::shared_ptr<Adapter>> Device::getAdapters()
{
    std::vector<std::shared_ptr<Adapter>> toReturn;

    VkInstance inst = getInstance();
    if (!inst) return toReturn;

    uint32_t gpuCount = 0;
    vkEnumeratePhysicalDevices(inst, &gpuCount, nullptr);

    // Allocate memory for the GPU handles
    std::vector<VkPhysicalDevice> gpus(gpuCount);

    // Second call: Get the GPU handles
    vkEnumeratePhysicalDevices(inst, &gpuCount, gpus.data());

    // Now, 'gpus' contains a list of VkPhysicalDevice handles
    for (int a = 0; a < gpuCount; a++)
    {
        const VkPhysicalDevice &gpu = gpus[a];

        uint32_t queueFamilyCount = 0;
        vkGetPhysicalDeviceQueueFamilyProperties(gpu, &queueFamilyCount, nullptr);

        std::vector<VkQueueFamilyProperties> queueFamilies(queueFamilyCount);
        vkGetPhysicalDeviceQueueFamilyProperties(gpu, &queueFamilyCount, queueFamilies.data());

        auto deviceDef = std::shared_ptr<Adapter>(new Adapter());
        deviceDef->native = (void *)gpu; // VkPhysicalDevice handle
        toReturn.push_back(deviceDef);
    }

    return toReturn;
}

std::shared_ptr<Device> Device::createDevice(std::shared_ptr<Adapter> deviceDef, void *pd)
{

    if (deviceDef == nullptr)
    {
        return nullptr;
    }

    auto gpu = (VkPhysicalDevice)deviceDef->native;
    if (!gpu) return nullptr;

    uint32_t extensionCount;
    vkEnumerateDeviceExtensionProperties(gpu, nullptr, &extensionCount, nullptr);

    std::vector<VkExtensionProperties> availableExtensions(extensionCount);
    vkEnumerateDeviceExtensionProperties(gpu, nullptr, &extensionCount, availableExtensions.data());

    // Surface and swapchain creation are only possible with a real surface handle.
    // When pd == nullptr (headless / test mode) we skip them entirely.
    VkSurfaceKHR surface = VK_NULL_HANDLE;
    VkSurfaceCapabilitiesKHR surfaceCapabilities = {};
    std::vector<VkSurfaceFormatKHR> surfaceFormats;
    VkSurfaceFormatKHR chosenFormat = {};

    if (pd != nullptr)
    {
#ifdef __ANDROID__
        VkAndroidSurfaceCreateInfoKHR create_info{};
        create_info.sType  = VK_STRUCTURE_TYPE_ANDROID_SURFACE_CREATE_INFO_KHR;
        create_info.window = (ANativeWindow *)pd;
        if (vkCreateAndroidSurfaceKHR(getInstance(), &create_info, nullptr, &surface) != VK_SUCCESS)
            return nullptr;
#elif defined(__OHOS__)
        VkSurfaceCreateInfoOHOS create_info{};
        create_info.sType  = VK_STRUCTURE_TYPE_SURFACE_CREATE_INFO_OHOS;
        create_info.window = static_cast<OHNativeWindow *>(pd);
        if (vkCreateSurfaceOHOS(getInstance(), &create_info, nullptr, &surface) != VK_SUCCESS)
            return nullptr;
#else
        auto surfInfo = (LinuxSurfaceInfo *)pd;
#if CAMPELLO_GPU_X11
        if (surfInfo->api == LinuxWindowApi::x11) {
            VkXlibSurfaceCreateInfoKHR xinfo{};
            xinfo.sType  = VK_STRUCTURE_TYPE_XLIB_SURFACE_CREATE_INFO_KHR;
            xinfo.dpy    = (Display *)surfInfo->display;
            xinfo.window = (Window)(uintptr_t)surfInfo->window;
            if (vkCreateXlibSurfaceKHR(getInstance(), &xinfo, nullptr, &surface) != VK_SUCCESS)
                return nullptr;
        } else
#endif
#if CAMPELLO_GPU_WAYLAND
        if (surfInfo->api == LinuxWindowApi::wayland) {
            VkWaylandSurfaceCreateInfoKHR winfo{};
            winfo.sType   = VK_STRUCTURE_TYPE_WAYLAND_SURFACE_CREATE_INFO_KHR;
            winfo.display = (wl_display *)surfInfo->display;
            winfo.surface = (wl_surface *)surfInfo->window;
            if (vkCreateWaylandSurfaceKHR(getInstance(), &winfo, nullptr, &surface) != VK_SUCCESS)
                return nullptr;
        } else
#endif
        {
            // No matching surface API compiled in for this platform.
            return nullptr;
        }
#endif

        if (vkGetPhysicalDeviceSurfaceCapabilitiesKHR(gpu, surface, &surfaceCapabilities) != VK_SUCCESS)
        {
            vkDestroySurfaceKHR(getInstance(), surface, nullptr);
            return nullptr;
        }

        uint32_t surfaceFormatCount;
        if (vkGetPhysicalDeviceSurfaceFormatsKHR(gpu, surface, &surfaceFormatCount, nullptr) != VK_SUCCESS)
        {
            vkDestroySurfaceKHR(getInstance(), surface, nullptr);
            return nullptr;
        }
        surfaceFormats.resize(surfaceFormatCount);
        vkGetPhysicalDeviceSurfaceFormatsKHR(gpu, surface, &surfaceFormatCount, surfaceFormats.data());
    }

    VkPhysicalDeviceFeatures deviceFeatures;
    vkGetPhysicalDeviceFeatures(gpu, &deviceFeatures);

    uint32_t queueFamilyCount = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(gpu, &queueFamilyCount, nullptr);
    std::vector<VkQueueFamilyProperties> queueFamilies(queueFamilyCount);
    vkGetPhysicalDeviceQueueFamilyProperties(gpu, &queueFamilyCount, queueFamilies.data());

    int queueFamilyIndex = -1;
    for (int a = 0; a < queueFamilyCount; a++)
    {
        if (surface != VK_NULL_HANDLE)
        {
            VkBool32 pSupported;
            if (vkGetPhysicalDeviceSurfaceSupportKHR(gpu, a, surface, &pSupported) == VK_SUCCESS && pSupported)
            {
                queueFamilyIndex = a;
                break;
            }
        }
        else if (queueFamilies[a].queueFlags & VK_QUEUE_GRAPHICS_BIT)
        {
            queueFamilyIndex = a;
            break;
        }
    }
    if (queueFamilyIndex == -1)
    {
        if (surface != VK_NULL_HANDLE)
            vkDestroySurfaceKHR(getInstance(), surface, nullptr);
        return nullptr;
    }

    // Query the device's supported Vulkan API version.
    VkPhysicalDeviceProperties deviceProps{};
    vkGetPhysicalDeviceProperties(gpu, &deviceProps);
    const bool isVulkan13 = VK_VERSION_MINOR(deviceProps.apiVersion) >= 3;
    const bool isVulkan12Plus = deviceProps.apiVersion >= VK_API_VERSION_1_2;

    // Detect extension availability.
    bool hasAS  = false, hasRTP = false, hasDHO = false, hasDynRender = false;
    bool hasCoopMat = false, hasFloat16Int8 = false;
    bool hasImagelessFramebuffer = false, hasImageFormatList = false;
    bool hasAdvancedBlend = false;
#if defined(__linux__) && !defined(__ANDROID__) && !defined(__OHOS__)
    bool hasExternalMemoryFd = false, hasExternalMemoryDmaBuf = false, hasDrmFormatModifier = false;
    bool hasPhysicalDeviceDrm = false;
#endif
#ifdef __ANDROID__
    bool hasAhbImport = false, hasQueueFamilyForeign = false;
    bool hasSemaphoreFd = false;
#endif
    for (const auto &e : availableExtensions) {
        if (strcmp(e.extensionName, VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME)   == 0) hasAS       = true;
        if (strcmp(e.extensionName, VK_KHR_RAY_TRACING_PIPELINE_EXTENSION_NAME)     == 0) hasRTP      = true;
        if (strcmp(e.extensionName, VK_KHR_DEFERRED_HOST_OPERATIONS_EXTENSION_NAME) == 0) hasDHO      = true;
        if (strcmp(e.extensionName, VK_KHR_DYNAMIC_RENDERING_EXTENSION_NAME)        == 0) hasDynRender = true;
        if (strcmp(e.extensionName, VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME)       == 0) hasCoopMat     = true;
        if (strcmp(e.extensionName, VK_KHR_SHADER_FLOAT16_INT8_EXTENSION_NAME)      == 0) hasFloat16Int8 = true;
        if (strcmp(e.extensionName, VK_KHR_IMAGELESS_FRAMEBUFFER_EXTENSION_NAME)    == 0) hasImagelessFramebuffer = true;
        if (strcmp(e.extensionName, VK_KHR_IMAGE_FORMAT_LIST_EXTENSION_NAME)        == 0) hasImageFormatList = true;
        if (strcmp(e.extensionName, VK_EXT_BLEND_OPERATION_ADVANCED_EXTENSION_NAME) == 0) hasAdvancedBlend = true;
#if defined(__linux__) && !defined(__ANDROID__) && !defined(__OHOS__)
        if (strcmp(e.extensionName, VK_KHR_EXTERNAL_MEMORY_FD_EXTENSION_NAME)       == 0) hasExternalMemoryFd     = true;
        if (strcmp(e.extensionName, VK_EXT_EXTERNAL_MEMORY_DMA_BUF_EXTENSION_NAME)  == 0) hasExternalMemoryDmaBuf = true;
        if (strcmp(e.extensionName, VK_EXT_IMAGE_DRM_FORMAT_MODIFIER_EXTENSION_NAME) == 0) hasDrmFormatModifier   = true;
        if (strcmp(e.extensionName, VK_EXT_PHYSICAL_DEVICE_DRM_EXTENSION_NAME)      == 0) hasPhysicalDeviceDrm   = true;
#endif
#ifdef __ANDROID__
        if (strcmp(e.extensionName, VK_ANDROID_EXTERNAL_MEMORY_ANDROID_HARDWARE_BUFFER_EXTENSION_NAME) == 0) hasAhbImport = true;
        if (strcmp(e.extensionName, VK_EXT_QUEUE_FAMILY_FOREIGN_EXTENSION_NAME) == 0) hasQueueFamilyForeign = true;
        if (strcmp(e.extensionName, VK_KHR_EXTERNAL_SEMAPHORE_FD_EXTENSION_NAME) == 0) hasSemaphoreFd = true;
#endif
    }
    const bool rtSupported = hasAS && hasRTP && hasDHO;
#if defined(__linux__) && !defined(__ANDROID__) && !defined(__OHOS__)
    // All three required together -- dma-buf import (Device::createTextureFromDmaBuf())
    // is only usable when the whole chain is present.
    const bool dmaBufImportSupported = hasExternalMemoryFd && hasExternalMemoryDmaBuf && hasDrmFormatModifier;

    // VK_EXT_physical_device_drm has no associated functions/features to enable --
    // it only adds the VkPhysicalDeviceDrmPropertiesEXT query struct -- but per spec
    // that struct is only validly populated once the extension is enabled, so it
    // still needs to be requested like any other (see deviceExtensions below).
    // Queried here (physical-device level, before VkDevice exists) alongside
    // cooperative-matrix properties for the same reason: fixed for this physical
    // device's lifetime, no benefit to re-querying per Device::getDrmDeviceNode() call.
    DrmDeviceNode drmDeviceNode{};
    if (hasPhysicalDeviceDrm) {
        VkPhysicalDeviceDrmPropertiesEXT drmProps{};
        drmProps.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRM_PROPERTIES_EXT;
        VkPhysicalDeviceProperties2 props2{};
        props2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
        props2.pNext = &drmProps;
        vkGetPhysicalDeviceProperties2(gpu, &props2);

        drmDeviceNode.valid       = true;
        drmDeviceNode.hasPrimary  = drmProps.hasPrimary;
        drmDeviceNode.primaryMajor = drmProps.primaryMajor;
        drmDeviceNode.primaryMinor = drmProps.primaryMinor;
        drmDeviceNode.hasRender   = drmProps.hasRender;
        drmDeviceNode.renderMajor = drmProps.renderMajor;
        drmDeviceNode.renderMinor = drmProps.renderMinor;
    }
#endif
#ifdef __ANDROID__
    // AHardwareBuffer import (Device::copyAHardwareBufferToTexture()): the
    // extension plus sampler YCbCr conversion (core in Vulkan 1.1, but its
    // feature must be enabled) -- camera buffers are in external YUV formats.
    bool ahbImportSupported = false;
    if (hasAhbImport && deviceProps.apiVersion >= VK_API_VERSION_1_1) {
        VkPhysicalDeviceSamplerYcbcrConversionFeatures ycbcrQuery{};
        ycbcrQuery.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SAMPLER_YCBCR_CONVERSION_FEATURES;
        VkPhysicalDeviceFeatures2 featuresQuery{};
        featuresQuery.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
        featuresQuery.pNext = &ycbcrQuery;
        vkGetPhysicalDeviceFeatures2(gpu, &featuresQuery);
        ahbImportSupported = ycbcrQuery.samplerYcbcrConversion == VK_TRUE;
    }
#endif
    // VK_KHR_cooperative_matrix depends on VK_KHR_shader_float16_int8, which is core
    // as of Vulkan 1.2 — on a 1.2+ driver that dependency won't show up as an extension.
    const bool coopMatSupported = hasCoopMat && (hasFloat16Int8 || isVulkan12Plus);

    // shaderFloat16 is independent of cooperative matrix — query the actual feature
    // bit rather than assuming extension/1.2-core presence implies it's set.
    bool fp16Supported = false;
    if (hasFloat16Int8 || isVulkan12Plus) {
        VkPhysicalDeviceShaderFloat16Int8Features float16Int8Query{};
        float16Int8Query.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES;
        VkPhysicalDeviceFeatures2 features2Query{};
        features2Query.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
        features2Query.pNext = &float16Int8Query;
        vkGetPhysicalDeviceFeatures2(gpu, &features2Query);
        fp16Supported = float16Int8Query.shaderFloat16;
    }

    // "Supported" isn't enough to safely emit a cooperative-matrix kernel — query the
    // actual (MSize,NSize,KSize,AType,BType,CType,ResultType) tuples this physical
    // device exposes. This only needs the VkPhysicalDevice, so it's done here rather
    // than after vkCreateDevice.
    std::vector<VkCooperativeMatrixPropertiesKHR> coopMatProperties;
    if (coopMatSupported) {
        // Extension functions are not guaranteed to be statically-exported symbols
        // (they aren't on Android's libvulkan.so) — must be resolved dynamically,
        // same as every other KHR function in this file.
        auto pfnGetCoopMatProps = (PFN_vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR)
            vkGetInstanceProcAddr(getInstance(), "vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR");
        if (pfnGetCoopMatProps) {
            uint32_t coopMatCount = 0;
            pfnGetCoopMatProps(gpu, &coopMatCount, nullptr);
            if (coopMatCount > 0) {
                coopMatProperties.resize(coopMatCount);
                for (auto &p : coopMatProperties) {
                    p.sType = VK_STRUCTURE_TYPE_COOPERATIVE_MATRIX_PROPERTIES_KHR;
                    p.pNext = nullptr;
                }
                pfnGetCoopMatProps(gpu, &coopMatCount, coopMatProperties.data());
            }
        }
    }

    // hasvk (Intel legacy driver for Gen8/BSW/HSW/BYT) reports Vulkan 1.3+ but its
    // dynamic rendering implementation is broken in practice — force the traditional
    // render pass path for any device served by this driver.
    const bool isHasvk = (strstr(deviceProps.deviceName, "BSW") != nullptr)
                      || (strstr(deviceProps.deviceName, "HSW") != nullptr)
                      || (strstr(deviceProps.deviceName, "BYT") != nullptr)
                      || (strstr(deviceProps.deviceName, "BDW") != nullptr)
                      || (strstr(deviceProps.deviceName, "CHV") != nullptr)
                      || (strstr(deviceProps.deviceName, "SKL") != nullptr && false); // placeholder
    // CAMPELLO_GPU_VULKAN_RENDER_PASSES forces the traditional render pass
    // path where dynamic rendering exists, to run what devices without it
    // (most Android GPUs on Vulkan 1.1) run: =1 with imageless framebuffers
    // where the device has them, =transient with a framebuffer per pass.
    const char *forceRenderPasses = getenv("CAMPELLO_GPU_VULKAN_RENDER_PASSES");
    const bool  forcedRenderPasses = forceRenderPasses && *forceRenderPasses && strcmp(forceRenderPasses, "0") != 0;
    const bool  forcedTransientFramebuffers = forcedRenderPasses && strcmp(forceRenderPasses, "transient") == 0;
    const bool hasDynRenderSupport = !isHasvk && !forcedRenderPasses && (isVulkan13 || hasDynRender);

    // Imageless framebuffers, for the traditional path only: see
    // DeviceData::imagelessFramebufferCache. Core in 1.2; before, the
    // extension, which needs VK_KHR_image_format_list and VK_KHR_maintenance2
    // (core in 1.1).
    bool imagelessFramebufferSupported = false;
    if (!hasDynRenderSupport && !forcedTransientFramebuffers &&
        (isVulkan12Plus || (deviceProps.apiVersion >= VK_API_VERSION_1_1 && hasImagelessFramebuffer && hasImageFormatList))) {
        VkPhysicalDeviceImagelessFramebufferFeatures imagelessQuery{};
        imagelessQuery.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGELESS_FRAMEBUFFER_FEATURES;
        VkPhysicalDeviceFeatures2 features2{};
        features2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
        features2.pNext = &imagelessQuery;
        vkGetPhysicalDeviceFeatures2(gpu, &features2);
        imagelessFramebufferSupported = imagelessQuery.imagelessFramebuffer == VK_TRUE;
    }

    LOG_DEBUG("Vulkan %d.%d.%d — dynamic_rendering: %s (core13=%d, ext=%d, hasvk=%d)",
              VK_VERSION_MAJOR(deviceProps.apiVersion),
              VK_VERSION_MINOR(deviceProps.apiVersion),
              VK_VERSION_PATCH(deviceProps.apiVersion),
              hasDynRenderSupport ? "yes" : "NO (traditional render pass fallback)",
              isVulkan13, hasDynRender, (int)isHasvk);
    LOG_DEBUG("Vulkan imageless framebuffers: %s", imagelessFramebufferSupported ? "yes" : "no");

    // Advanced blend operations (Feature::advancedBlendOperations): the
    // extension, premultiplied colours and uncorrelated overlap (the W3C
    // formulas), and the basic operations at least (multiply … exclusion are
    // among them). Where overlapping draws don't see each other by
    // themselves (not "coherent"), the encoder puts a barrier before each
    // draw with such a pipeline; inside a pass that is only allowed in a
    // traditional render pass (with a self-dependency, see buildRenderPass()),
    // so a device rendering dynamically needs coherent operations.
    // CAMPELLO_GPU_VULKAN_NO_ADVANCED_BLEND=1 leaves them off. Not on a CPU
    // rasterizer (lavapipe, SwiftShader): lavapipe (Mesa 26.2) drew a UI's
    // blended layers as if they weren't there, and a CPU gains nothing from
    // the hardware path anyway.
    bool advancedBlendSupported = false, advancedBlendCoherent = false;
    const char *noAdvancedBlend = getenv("CAMPELLO_GPU_VULKAN_NO_ADVANCED_BLEND");
    if (hasAdvancedBlend && deviceProps.apiVersion >= VK_API_VERSION_1_1 &&
        deviceProps.deviceType != VK_PHYSICAL_DEVICE_TYPE_CPU && !(noAdvancedBlend && *noAdvancedBlend == '1')) {
        VkPhysicalDeviceBlendOperationAdvancedFeaturesEXT advFeatures{};
        advFeatures.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_BLEND_OPERATION_ADVANCED_FEATURES_EXT;
        VkPhysicalDeviceFeatures2 advFeatures2{};
        advFeatures2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
        advFeatures2.pNext = &advFeatures;
        vkGetPhysicalDeviceFeatures2(gpu, &advFeatures2);
        VkPhysicalDeviceBlendOperationAdvancedPropertiesEXT advProps{};
        advProps.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_BLEND_OPERATION_ADVANCED_PROPERTIES_EXT;
        VkPhysicalDeviceProperties2 advProps2{};
        advProps2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
        advProps2.pNext = &advProps;
        vkGetPhysicalDeviceProperties2(gpu, &advProps2);
        advancedBlendCoherent  = advFeatures.advancedBlendCoherentOperations == VK_TRUE;
        advancedBlendSupported = advProps.advancedBlendMaxColorAttachments >= 1 &&
                                 (advancedBlendCoherent || !hasDynRenderSupport);
    }
    const bool advancedBlendBarrier = advancedBlendSupported && !advancedBlendCoherent;
    LOG_DEBUG("Vulkan advanced blend operations: %s", !advancedBlendSupported ? "no"
              : advancedBlendCoherent ? "yes (coherent)" : "yes (a barrier before each draw)");

    std::vector<const char *> deviceExtensions;
    // Not only when a startup surface exists: a headless device
    // (createDefaultDevice(nullptr)) can still present through Surfaces
    // created later with Device::createSurface().
    bool swapchainExtSupported = false;
    for (const auto &ext : availableExtensions) {
        if (strcmp(ext.extensionName, VK_KHR_SWAPCHAIN_EXTENSION_NAME) == 0) {
            swapchainExtSupported = true;
            break;
        }
    }
    if (surface != VK_NULL_HANDLE || swapchainExtSupported)
        deviceExtensions.push_back(VK_KHR_SWAPCHAIN_EXTENSION_NAME);
    // Shared presentable images: Surface::setFrontBufferRendering().
    bool sharedPresentSupported = false;
    if (swapchainExtSupported && g_hasSurfaceCapabilities2) {
        for (const auto &ext : availableExtensions) {
            if (strcmp(ext.extensionName, VK_KHR_SHARED_PRESENTABLE_IMAGE_EXTENSION_NAME) == 0) {
                sharedPresentSupported = true;
                break;
            }
        }
    }
    if (sharedPresentSupported)
        deviceExtensions.push_back(VK_KHR_SHARED_PRESENTABLE_IMAGE_EXTENSION_NAME);
    // Display times of presented frames: Surface::getPastPresentTimings().
    bool displayTimingSupported = false;
    if (swapchainExtSupported) {
        for (const auto &ext : availableExtensions) {
            if (strcmp(ext.extensionName, VK_GOOGLE_DISPLAY_TIMING_EXTENSION_NAME) == 0) {
                displayTimingSupported = true;
                break;
            }
        }
    }
    if (displayTimingSupported)
        deviceExtensions.push_back(VK_GOOGLE_DISPLAY_TIMING_EXTENSION_NAME);
    // Dynamic rendering is core in Vulkan 1.3; on older devices we need the extension.
    if (!isVulkan13 && hasDynRender && hasDynRenderSupport)
        deviceExtensions.push_back(VK_KHR_DYNAMIC_RENDERING_EXTENSION_NAME);
    if (imagelessFramebufferSupported && !isVulkan12Plus) {
        deviceExtensions.push_back(VK_KHR_IMAGELESS_FRAMEBUFFER_EXTENSION_NAME);
        deviceExtensions.push_back(VK_KHR_IMAGE_FORMAT_LIST_EXTENSION_NAME);
    }
    if (rtSupported) {
        deviceExtensions.push_back(VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME);
        deviceExtensions.push_back(VK_KHR_RAY_TRACING_PIPELINE_EXTENSION_NAME);
        deviceExtensions.push_back(VK_KHR_DEFERRED_HOST_OPERATIONS_EXTENSION_NAME);
    }
#if defined(__linux__) && !defined(__ANDROID__) && !defined(__OHOS__)
    if (dmaBufImportSupported) {
        deviceExtensions.push_back(VK_KHR_EXTERNAL_MEMORY_FD_EXTENSION_NAME);
        deviceExtensions.push_back(VK_EXT_EXTERNAL_MEMORY_DMA_BUF_EXTENSION_NAME);
        deviceExtensions.push_back(VK_EXT_IMAGE_DRM_FORMAT_MODIFIER_EXTENSION_NAME);
    }
    if (hasPhysicalDeviceDrm) {
        deviceExtensions.push_back(VK_EXT_PHYSICAL_DEVICE_DRM_EXTENSION_NAME);
    }
#endif
    if (coopMatSupported) {
        deviceExtensions.push_back(VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME);
    }
#ifdef __ANDROID__
    if (ahbImportSupported) {
        deviceExtensions.push_back(VK_ANDROID_EXTERNAL_MEMORY_ANDROID_HARDWARE_BUFFER_EXTENSION_NAME);
        if (hasQueueFamilyForeign) deviceExtensions.push_back(VK_EXT_QUEUE_FAMILY_FOREIGN_EXTENSION_NAME);
        if (hasSemaphoreFd) deviceExtensions.push_back(VK_KHR_EXTERNAL_SEMAPHORE_FD_EXTENSION_NAME);
    }
#endif
    // Only needed as an explicit extension pre-1.2; core afterwards. Shared between
    // cooperative matrix and fp16 since both depend on the same feature struct.
    if ((coopMatSupported || fp16Supported) && !isVulkan12Plus)
        deviceExtensions.push_back(VK_KHR_SHADER_FLOAT16_INT8_EXTENSION_NAME);
    if (advancedBlendSupported)
        deviceExtensions.push_back(VK_EXT_BLEND_OPERATION_ADVANCED_EXTENSION_NAME);

    // A second queue to present on, where there is one: DeviceData::presentQueue.
    const uint32_t queueCount = std::min(queueFamilies[queueFamilyIndex].queueCount, 2u);
    const float priority[2] = {1.0f, 1.0f};
    // For uploadAsync(), a family that can only copy: a discrete GPU's DMA
    // engine. Others would share the GPU's time with the rendering.
    // CAMPELLO_GPU_COPY_QUEUE=0: none; =1: also a third queue of our family,
    // to test on a GPU without.
    int copyFamily = -1;
    uint32_t copyQueueIndex = 0;
    const char *copySetting = getenv("CAMPELLO_GPU_COPY_QUEUE");
    if (!copySetting || strcmp(copySetting, "0") != 0) {
        for (uint32_t i = 0; i < queueFamilyCount && copyFamily < 0; ++i) {
            const VkQueueFlags f = queueFamilies[i].queueFlags;
            if ((f & VK_QUEUE_TRANSFER_BIT) && !(f & (VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT |
                                                      0x20 /* VIDEO_DECODE */ | 0x40 /* VIDEO_ENCODE */)))
                copyFamily = (int)i;
        }
        if (copyFamily < 0 && copySetting && strcmp(copySetting, "1") == 0 &&
            queueFamilies[queueFamilyIndex].queueCount > 2) {
            copyFamily     = queueFamilyIndex;
            copyQueueIndex = 2;
        }
    }
    const float copyPriority[3] = {1.0f, 1.0f, 1.0f};
    VkDeviceQueueCreateInfo queueCreateInfos[2]{};
    VkDeviceQueueCreateInfo &queueCreateInfo = queueCreateInfos[0];
    queueCreateInfo.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
    queueCreateInfo.queueFamilyIndex = queueFamilyIndex;
    queueCreateInfo.queueCount = copyQueueIndex ? 3 : queueCount;
    queueCreateInfo.pQueuePriorities = copyQueueIndex ? copyPriority : priority;
    const bool ownCopyFamily = copyFamily >= 0 && copyFamily != queueFamilyIndex;
    if (ownCopyFamily) {
        queueCreateInfos[1].sType            = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
        queueCreateInfos[1].queueFamilyIndex = (uint32_t)copyFamily;
        queueCreateInfos[1].queueCount       = 1;
        queueCreateInfos[1].pQueuePriorities = copyPriority;
    }

    // Build the pNext feature chain.
    // Dynamic rendering must always be explicitly enabled (core or extension).
    VkPhysicalDeviceDynamicRenderingFeaturesKHR dynRenderFeatures{};
    dynRenderFeatures.sType             = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DYNAMIC_RENDERING_FEATURES_KHR;
    dynRenderFeatures.dynamicRendering  = VK_TRUE;

    // RT feature chain — only attached when RT extensions are available.
    VkPhysicalDeviceBufferDeviceAddressFeatures bdaFeatures{};
    bdaFeatures.sType               = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_BUFFER_DEVICE_ADDRESS_FEATURES;
    bdaFeatures.bufferDeviceAddress = VK_TRUE;

    VkPhysicalDeviceAccelerationStructureFeaturesKHR asFeatures{};
    asFeatures.sType                 = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_FEATURES_KHR;
    asFeatures.accelerationStructure = VK_TRUE;
    asFeatures.pNext                 = &bdaFeatures;

    VkPhysicalDeviceRayTracingPipelineFeaturesKHR rtpFeatures{};
    rtpFeatures.sType              = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_TRACING_PIPELINE_FEATURES_KHR;
    rtpFeatures.rayTracingPipeline = VK_TRUE;
    rtpFeatures.pNext              = &asFeatures;

    // Cooperative matrix feature — only attached when the extension is available.
    VkPhysicalDeviceCooperativeMatrixFeaturesKHR coopMatFeatures{};
    coopMatFeatures.sType             = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR;
    coopMatFeatures.cooperativeMatrix = VK_TRUE;

    // shaderFloat16 feature — independent of cooperative matrix, only attached
    // when actually supported (see fp16Supported above).
    VkPhysicalDeviceShaderFloat16Int8Features float16Int8Features{};
    float16Int8Features.sType        = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES;
    float16Int8Features.shaderFloat16 = VK_TRUE;

    VkDeviceCreateInfo createInfo{};
    createInfo.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;

    // Build the chain tail-first: fp16 (if any) sits at the very end, coopMat (if
    // any) points to it, RT features (if any) point to whatever resulted, and
    // dynamic rendering (if any) points to whatever RT/coopMat/fp16 chain resulted.
    void *chainTail = fp16Supported ? (void *)&float16Int8Features : nullptr;
    // Coherent advanced blending is a feature to enable.
    VkPhysicalDeviceBlendOperationAdvancedFeaturesEXT advancedBlendFeatures{};
    advancedBlendFeatures.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_BLEND_OPERATION_ADVANCED_FEATURES_EXT;
    advancedBlendFeatures.advancedBlendCoherentOperations = VK_TRUE;
    if (advancedBlendSupported && advancedBlendCoherent) {
        advancedBlendFeatures.pNext = chainTail;
        chainTail = &advancedBlendFeatures;
    }
#ifdef __ANDROID__
    VkPhysicalDeviceSamplerYcbcrConversionFeatures ycbcrFeatures{};
    ycbcrFeatures.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SAMPLER_YCBCR_CONVERSION_FEATURES;
    ycbcrFeatures.samplerYcbcrConversion = VK_TRUE;
    if (ahbImportSupported) {
        ycbcrFeatures.pNext = chainTail;
        chainTail = &ycbcrFeatures;
    }
#endif
    coopMatFeatures.pNext = chainTail;
    if (coopMatSupported) chainTail = &coopMatFeatures;
    bdaFeatures.pNext = chainTail;
    if (rtSupported) chainTail = &rtpFeatures;

    VkPhysicalDeviceImagelessFramebufferFeatures imagelessFeatures{};
    imagelessFeatures.sType                = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGELESS_FRAMEBUFFER_FEATURES;
    imagelessFeatures.imagelessFramebuffer = VK_TRUE;
    if (hasDynRenderSupport) {
        dynRenderFeatures.pNext = chainTail;
        createInfo.pNext = &dynRenderFeatures;
    } else if (imagelessFramebufferSupported) {
        imagelessFeatures.pNext = chainTail;
        createInfo.pNext = &imagelessFeatures;
    } else {
        createInfo.pNext = chainTail;
    }
    createInfo.pQueueCreateInfos = queueCreateInfos;
    createInfo.queueCreateInfoCount = ownCopyFamily ? 2 : 1;
    createInfo.pEnabledFeatures = &deviceFeatures;
    createInfo.enabledExtensionCount = (uint32_t)deviceExtensions.size();
    createInfo.ppEnabledExtensionNames = deviceExtensions.empty() ? nullptr : deviceExtensions.data();

    VkDevice toReturn;
    if (vkCreateDevice(gpu, &createInfo, nullptr, &toReturn) != VK_SUCCESS)
    {
        if (surface != VK_NULL_HANDLE)
            vkDestroySurfaceKHR(getInstance(), surface, nullptr);
        return nullptr;
    }

    // Load dynamic rendering function pointers (VK_KHR_dynamic_rendering)
    loadDynamicRenderingFunctions(toReturn);

    // Load ray tracing function pointers when the extensions are available.
    if (rtSupported) loadRayTracingFunctions(toReturn);

    // create swapchain (only when a real surface is available)
    VkSwapchainKHR swapchain = VK_NULL_HANDLE;
    std::vector<VkImage> swapchainImages;
    std::vector<VkImageView> swapchainImageViews;
    VkExtent2D imageExtent = {};
    // Traditional render pass objects (populated when !hasDynRenderSupport)
    VkRenderPass swapchainRenderPassClear = VK_NULL_HANDLE;
    VkRenderPass swapchainRenderPassLoad  = VK_NULL_HANDLE;
    std::vector<VkFramebuffer> swapchainFramebuffers;

    if (surface != VK_NULL_HANDLE && !surfaceFormats.empty())
    {
        VkSwapchainCreateInfoKHR swapchainData = {};
        swapchainData.sType = VK_STRUCTURE_TYPE_SWAPCHAIN_CREATE_INFO_KHR;
        swapchainData.pNext = nullptr;
        swapchainData.flags = 0;
        swapchainData.surface = surface;
        {
            // maxImageCount == 0 means "no maximum" per the Vulkan spec.
            uint32_t count = std::max(surfaceCapabilities.minImageCount, 3u);
            if (surfaceCapabilities.maxImageCount > 0)
                count = std::min(count, surfaceCapabilities.maxImageCount);
            swapchainData.minImageCount = count;
        }
        // Strictly prefer BGRA8_UNORM, falling back to RGBA8_UNORM only if the
        // surface doesn't offer it at all — NOT "whichever of the two comes
        // first in the list". Renderer clients (campello_widgets included)
        // hardcode GPU::PixelFormat::bgra8unorm for offscreen textures
        // (composited shadows, clip shapes, etc.) rather than querying this
        // device for its chosen swapchain format, matching what the Metal
        // backend always uses. When a surface's format list happens to
        // report RGBA8_UNORM before BGRA8_UNORM (seen in practice on at
        // least one real Android/Adreno device), taking "whichever comes
        // first" chose RGBA8 here while offscreen textures stayed BGRA8 —
        // every pipeline built against this chosen format then became
        // render-pass-incompatible with offscreen composites, corrupting
        // their output (VUID-vkCmdDraw-renderPass-02684: attachment format
        // mismatch) while ordinary direct-to-swapchain draws, unaffected,
        // rendered fine — exactly the "some content renders correctly,
        // some doesn't" pattern this bug produced.
        chosenFormat = surfaceFormats[0];
        for (const auto &sf : surfaceFormats) {
            if (sf.format == VK_FORMAT_B8G8R8A8_UNORM
                && sf.colorSpace == VK_COLOR_SPACE_SRGB_NONLINEAR_KHR) {
                chosenFormat = sf;
                break;
            }
        }
        if (chosenFormat.format != VK_FORMAT_B8G8R8A8_UNORM) {
            for (const auto &sf : surfaceFormats) {
                if (sf.format == VK_FORMAT_R8G8B8A8_UNORM
                    && sf.colorSpace == VK_COLOR_SPACE_SRGB_NONLINEAR_KHR) {
                    chosenFormat = sf;
                    break;
                }
            }
        }
        swapchainData.imageFormat = chosenFormat.format;
        swapchainData.imageColorSpace = chosenFormat.colorSpace;
        // currentExtent == {UINT32_MAX, UINT32_MAX} is the Wayland compositor's way of
        // saying "choose any size within [minImageExtent, maxImageExtent]". Use the
        // caller-supplied dimensions in that case, clamped to the allowed range.
        if (surfaceCapabilities.currentExtent.width == UINT32_MAX) {
#if !defined(__ANDROID__) && !defined(__OHOS__)
            auto surfInfo2 = (LinuxSurfaceInfo *)pd;
            uint32_t w = surfInfo2->width  ? surfInfo2->width  : surfaceCapabilities.minImageExtent.width;
            uint32_t h = surfInfo2->height ? surfInfo2->height : surfaceCapabilities.minImageExtent.height;
            w = std::max(surfaceCapabilities.minImageExtent.width,  std::min(surfaceCapabilities.maxImageExtent.width,  w));
            h = std::max(surfaceCapabilities.minImageExtent.height, std::min(surfaceCapabilities.maxImageExtent.height, h));
            swapchainData.imageExtent = { w, h };
#else
            swapchainData.imageExtent = surfaceCapabilities.minImageExtent;
#endif
        } else {
            swapchainData.imageExtent = surfaceCapabilities.currentExtent;
        }
        swapchainData.imageArrayLayers = 1;
        swapchainData.imageUsage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
        swapchainData.imageSharingMode = VK_SHARING_MODE_EXCLUSIVE;
        // Setting preTransform to currentTransform tells the compositor "my
        // swapchain images are already pre-rotated to match the display" —
        // but nothing in this renderer actually rotates its content to
        // compensate (no pre-rotation matrix applied anywhere in the draw
        // path). When currentTransform is non-identity (e.g. a device
        // that's currently landscape, or an Android WSI quirk that reports
        // a rotated transform even in portrait), the compositor then
        // presents genuinely-unrotated content as if it were rotated,
        // showing the whole UI sideways/misaligned. Requesting IDENTITY
        // instead makes the compositor perform any needed rotation itself
        // — a small, acceptable compositor-side cost in exchange for
        // always receiving correctly-oriented frames from this renderer.
        swapchainData.preTransform =
            (surfaceCapabilities.supportedTransforms & VK_SURFACE_TRANSFORM_IDENTITY_BIT_KHR)
                ? VK_SURFACE_TRANSFORM_IDENTITY_BIT_KHR
                : surfaceCapabilities.currentTransform;
        // Pick the first composite alpha mode that the surface actually supports.
        {
            const VkCompositeAlphaFlagBitsKHR preferred[] = {
                VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR,
                VK_COMPOSITE_ALPHA_INHERIT_BIT_KHR,
                VK_COMPOSITE_ALPHA_PRE_MULTIPLIED_BIT_KHR,
                VK_COMPOSITE_ALPHA_POST_MULTIPLIED_BIT_KHR,
            };
            swapchainData.compositeAlpha = preferred[0];
            for (auto flag : preferred) {
                if (surfaceCapabilities.supportedCompositeAlpha & flag) {
                    swapchainData.compositeAlpha = flag;
                    break;
                }
            }
        }
        // MAILBOX is the deliberate default — see choosePresentMode()'s
        // doc comment for why. Falls back to FIFO automatically if the
        // surface doesn't support it.
        swapchainData.presentMode = choosePresentMode(gpu, surface, VK_PRESENT_MODE_MAILBOX_KHR);
        swapchainData.clipped = true;
        swapchainData.oldSwapchain = 0;
        // Use the resolved swapchainData.imageExtent (may differ from
        // currentExtent when currentExtent == {UINT32_MAX, UINT32_MAX}).
        imageExtent = swapchainData.imageExtent;
        LOG_DEBUG("swapchain extent: %u x %u", imageExtent.width, imageExtent.height);

        if (vkCreateSwapchainKHR(toReturn, &swapchainData, nullptr, &swapchain) != VK_SUCCESS)
        {
            vkDestroyDevice(toReturn, nullptr);
            vkDestroySurfaceKHR(getInstance(), surface, nullptr);
            return nullptr;
        }

        uint32_t swapchainImageCount;
        if (vkGetSwapchainImagesKHR(toReturn, swapchain, &swapchainImageCount, nullptr) != VK_SUCCESS)
        {
            vkDestroySwapchainKHR(toReturn, swapchain, nullptr);
            vkDestroyDevice(toReturn, nullptr);
            vkDestroySurfaceKHR(getInstance(), surface, nullptr);
            return nullptr;
        }
        swapchainImages.resize(swapchainImageCount);
        vkGetSwapchainImagesKHR(toReturn, swapchain, &swapchainImageCount, swapchainImages.data());
        for (uint32_t a = 0; a < swapchainImageCount; a++)
        {
            VkImageViewCreateInfo info = {};
            info.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
            info.image = swapchainImages[a];
            info.viewType = VK_IMAGE_VIEW_TYPE_2D;
            info.format = swapchainData.imageFormat;
            info.components = { VK_COMPONENT_SWIZZLE_IDENTITY, VK_COMPONENT_SWIZZLE_IDENTITY,
                                VK_COMPONENT_SWIZZLE_IDENTITY, VK_COMPONENT_SWIZZLE_IDENTITY };
            info.subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 };
            VkImageView imageView;
            vkCreateImageView(toReturn, &info, nullptr, &imageView);
            swapchainImageViews.push_back(imageView);
        }

        // Traditional render pass fallback: pre-build render passes and per-image framebuffers.
        if (!hasDynRenderSupport) {
            swapchainRenderPassClear = buildRenderPass(toReturn, chosenFormat.format,
                                                       VK_FORMAT_UNDEFINED,
                                                       VK_ATTACHMENT_LOAD_OP_CLEAR,
                                                       VK_IMAGE_LAYOUT_PRESENT_SRC_KHR,
                                                       1, VK_FORMAT_UNDEFINED, {}, {},
                                                       advancedBlendBarrier);
            swapchainRenderPassLoad  = buildRenderPass(toReturn, chosenFormat.format,
                                                       VK_FORMAT_UNDEFINED,
                                                       VK_ATTACHMENT_LOAD_OP_LOAD,
                                                       VK_IMAGE_LAYOUT_PRESENT_SRC_KHR,
                                                       1, VK_FORMAT_UNDEFINED, {}, {},
                                                       advancedBlendBarrier);
            for (auto& view : swapchainImageViews) {
                VkFramebufferCreateInfo fbInfo{};
                fbInfo.sType           = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO;
                fbInfo.renderPass      = swapchainRenderPassClear;
                fbInfo.attachmentCount = 1;
                fbInfo.pAttachments    = &view;
                fbInfo.width           = imageExtent.width;
                fbInfo.height          = imageExtent.height;
                fbInfo.layers          = 1;
                VkFramebuffer fb = VK_NULL_HANDLE;
                vkCreateFramebuffer(toReturn, &fbInfo, nullptr, &fb);
                swapchainFramebuffers.push_back(fb);
            }
        }
    }

    VkSemaphoreCreateInfo semInfo{ VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO };
    // renderFinishedSemaphores is sized per swapchain image, not per ring
    // slot — see its doc comment in common.hpp.
    std::vector<VkSemaphore> renderFinishedSemaphores(swapchainImages.size(), VK_NULL_HANDLE);
    for (auto& sem : renderFinishedSemaphores) {
        vkCreateSemaphore(toReturn, &semInfo, nullptr, &sem);
    }

    auto deviceData = new DeviceData();
    deviceData->device = toReturn;
    vkGetDeviceQueue(toReturn, queueFamilyIndex, 0, &deviceData->graphicsQueue);
    vkGetDeviceQueue(toReturn, queueFamilyIndex, queueCount - 1, &deviceData->presentQueue);
    deviceData->physicalDevice           = gpu;
    vkGetPhysicalDeviceMemoryProperties(gpu, &deviceData->memoryProperties);
    deviceData->nonCoherentAtomSize      = deviceProps.limits.nonCoherentAtomSize;
    deviceData->timestampsSupported      = deviceProps.limits.timestampComputeAndGraphics;
    deviceData->timestampPeriod          = deviceProps.limits.timestampPeriod;
    deviceData->ownsWindow               = surface != VK_NULL_HANDLE;
    deviceData->recycler                 = std::make_shared<Recycler>(toReturn, queueFamilyIndex);
    deviceData->pipelineCache.init(toReturn, deviceProps);
    deviceData->rayTracingEnabled        = rtSupported;
    deviceData->cooperativeMatrixEnabled = coopMatSupported;
    deviceData->cooperativeMatrixProperties = std::move(coopMatProperties);
    deviceData->fp16Enabled               = fp16Supported;
    deviceData->advancedBlendEnabled      = advancedBlendSupported;
    deviceData->advancedBlendBarrier      = advancedBlendBarrier;
#if defined(__linux__) && !defined(__ANDROID__) && !defined(__OHOS__)
    deviceData->drmDeviceNode              = drmDeviceNode;
    deviceData->dmaBufImportEnabled        = dmaBufImportSupported;
#endif
    deviceData->surface                  = surface;
    deviceData->swapchain                = swapchain;
    deviceData->imageExtent              = imageExtent;
    deviceData->swapchainImages          = swapchainImages;
    deviceData->swapchainImageViews      = swapchainImageViews;
    deviceData->imagesInFlight.assign(swapchainImages.size(), nullptr);
    deviceData->surfaceFormat            = surfaceFormats.empty() ? VkSurfaceFormatKHR{} : chosenFormat;
    deviceData->renderFinishedSemaphores = std::move(renderFinishedSemaphores);
    deviceData->queueFamilyIndex         = static_cast<uint32_t>(queueFamilyIndex);
    deviceData->currentImageIndex        = 0;
#ifdef __ANDROID__
    deviceData->window                   = pd ? (ANativeWindow *)pd : nullptr;
    deviceData->ahbImportEnabled         = ahbImportSupported;
    deviceData->queueFamilyForeignEnabled = ahbImportSupported && hasQueueFamilyForeign;
    if (ahbImportSupported && hasSemaphoreFd) {
        deviceData->pfnImportSemaphoreFd =
            (PFN_vkImportSemaphoreFdKHR)vkGetDeviceProcAddr(toReturn, "vkImportSemaphoreFdKHR");
    }
#endif
    deviceData->hasDynamicRendering      = hasDynRenderSupport;
    deviceData->sharedPresentEnabled     = sharedPresentSupported;
    if (displayTimingSupported) {
        deviceData->pfnGetPastPresentationTiming = (PFN_vkGetPastPresentationTimingGOOGLE)
            vkGetDeviceProcAddr(toReturn, "vkGetPastPresentationTimingGOOGLE");
    }
    deviceData->imagelessFramebuffers    = imagelessFramebufferSupported;
    deviceData->swapchainRenderPassClear = swapchainRenderPassClear;
    deviceData->swapchainRenderPassLoad  = swapchainRenderPassLoad;
    deviceData->swapchainFramebuffers    = std::move(swapchainFramebuffers);

    // Register the Wayland resize helper for this device (Linux non-Android only).
    // The guard keeps this inert on Android and on X11 (surface != VK_NULL_HANDLE
    // only when a real window surface was created).
#if CAMPELLO_GPU_WAYLAND
    if (surface != VK_NULL_HANDLE) {
        // Check whether this is actually a Wayland surface by testing for the
        // wl_surface extension (the VkSurface was created with vkCreateWaylandSurfaceKHR).
        // We rely on the fact that g_wayland_device is only meaningful when
        // campello_gpu_wayland_resize() is called, which only happens from
        // wayland_runner.cpp.
        g_wayland_device = deviceData;
    }
#endif

    deviceData->transfers.init(deviceData->device, deviceData->graphicsQueue,
                               deviceData->memoryProperties, &deviceData->gpu_mutex,
                               deviceData->recycler);
    if (copyFamily >= 0) {
        vkGetDeviceQueue(toReturn, (uint32_t)copyFamily, copyQueueIndex, &deviceData->copyQueue);
        deviceData->copyQueueFamily = (uint32_t)copyFamily;
        deviceData->copyRecycler    = std::make_shared<Recycler>(toReturn, (uint32_t)copyFamily);
        deviceData->copyTransfers.init(toReturn, deviceData->copyQueue, deviceData->memoryProperties, &deviceData->copyMutex,
                                deviceData->copyRecycler);
    }

    return std::shared_ptr<Device>(new Device(deviceData));
}

uint32_t findMemoryType(uint32_t typeFilter, VkPhysicalDeviceMemoryProperties &memProperties, VkMemoryPropertyFlags properties);

std::shared_ptr<Texture> Device::createTexture(
    TextureType type,
    PixelFormat pixelFormat,
    uint32_t width,
    uint32_t height,
    uint32_t depth,
    uint32_t mipLevels,
    uint32_t samples,
    TextureUsage usageMode)
{

    auto deviceData = (DeviceData *)this->native;

    // calculate buffer size
    uint64_t bufferSize = (width * height * depth * samples * getPixelFormatSize(pixelFormat)) / 8;
    uint32_t w = width;
    uint32_t h = height;
    for (int a = 1; a < mipLevels; a++)
    {
        w = w / 2;
        h = h / 2;
        uint64_t mipSize = (w * h * depth * samples * getPixelFormatSize(pixelFormat)) / 8;
        bufferSize += mipSize;
    }

    VkImageUsageFlags imageUsage = 0;
    if ((int)usageMode & (int)TextureUsage::copySrc)
        imageUsage |= VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
    if ((int)usageMode & (int)TextureUsage::copyDst)
        imageUsage |= VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    if ((int)usageMode & (int)TextureUsage::renderTarget) {
        // renderTarget covers both color and depth/stencil attachments (see
        // TextureUsage::renderTarget's doc comment) -- pick the Vulkan usage
        // bit that actually matches the format. Using COLOR_ATTACHMENT_BIT
        // unconditionally made depth/stencil formats fail
        // vkGetPhysicalDeviceImageFormatProperties2 with
        // VK_ERROR_FORMAT_NOT_SUPPORTED under validation (some drivers
        // tolerate the mismatch silently, but it's not portable).
        VkFormat nativeFmt = pixelFormatToNative(pixelFormat);
        bool isDepthStencil = nativeFmt == VK_FORMAT_D16_UNORM || nativeFmt == VK_FORMAT_D32_SFLOAT ||
                              nativeFmt == VK_FORMAT_S8_UINT   ||
                              nativeFmt == VK_FORMAT_D24_UNORM_S8_UINT || nativeFmt == VK_FORMAT_D32_SFLOAT_S8_UINT;
        imageUsage |= isDepthStencil ? VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT
                                      : VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
    }
    if ((int)usageMode & (int)TextureUsage::storageBinding)
        imageUsage |= VK_IMAGE_USAGE_STORAGE_BIT;
    if ((int)usageMode & (int)TextureUsage::textureBinding)
        imageUsage |= VK_IMAGE_USAGE_SAMPLED_BIT;

    // create image
    VkImageCreateInfo imageInfo = {};
    imageInfo.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
    imageInfo.pNext = nullptr;
    VkImageType imageType;
    uint32_t arrayLayers = 1;
    uint32_t extDepth = depth;
    switch (type) {
        case TextureType::tt1d:       imageType = VK_IMAGE_TYPE_1D; arrayLayers = 1;       extDepth = 1; break;
        case TextureType::tt3d:       imageType = VK_IMAGE_TYPE_3D; arrayLayers = 1;       break;
        case TextureType::ttCube:     imageType = VK_IMAGE_TYPE_2D; arrayLayers = 6;       extDepth = 1; break;
        case TextureType::ttCubeArray: imageType = VK_IMAGE_TYPE_2D; arrayLayers = depth;   extDepth = 1; break;
        default:                      imageType = VK_IMAGE_TYPE_2D; arrayLayers = depth;   extDepth = 1; break;
    }
    imageInfo.imageType = imageType;
    imageInfo.format = pixelFormatToNative(pixelFormat);
    imageInfo.extent = {width, height, extDepth};
    imageInfo.mipLevels = mipLevels;
    imageInfo.arrayLayers = arrayLayers;
    imageInfo.samples = (VkSampleCountFlagBits)samples;
    imageInfo.tiling = VK_IMAGE_TILING_OPTIMAL;
    imageInfo.usage = imageUsage;
    imageInfo.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    imageInfo.queueFamilyIndexCount = 0;
    imageInfo.pQueueFamilyIndices = nullptr;
    imageInfo.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    if (type == TextureType::ttCube || type == TextureType::ttCubeArray ||
        (type == TextureType::tt2d && depth >= 6))
        imageInfo.flags |= VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT;
    // An imageless framebuffer's attachment must come from an image that
    // lists its view formats (see DeviceData::imagelessFramebufferCache).
    const VkFormat imageFormat = imageInfo.format;
    VkImageFormatListCreateInfo formatList{};
    formatList.sType           = VK_STRUCTURE_TYPE_IMAGE_FORMAT_LIST_CREATE_INFO;
    formatList.viewFormatCount = 1;
    formatList.pViewFormats    = &imageFormat;
    if (deviceData->imagelessFramebuffers) imageInfo.pNext = &formatList;

    VkImage image;
    VkResult createImageResult = vkCreateImage(deviceData->device, &imageInfo, nullptr, &image);
    if (createImageResult != VK_SUCCESS)
    {
        LOG_DEBUG("[campello_gpu] vkCreateImage FAILED result=%d format=%d samples=%u w=%u h=%u usage=0x%x",
                   (int)createImageResult, (int)imageInfo.format, (unsigned)samples, width, height, (unsigned)imageUsage);
        return nullptr;
    }

    // Allocate and bind device-local memory for the image.
    VkPhysicalDeviceMemoryProperties imgMemProps;
    vkGetPhysicalDeviceMemoryProperties(deviceData->physicalDevice, &imgMemProps);
    VkMemoryRequirements imgMemReqs;
    vkGetImageMemoryRequirements(deviceData->device, image, &imgMemReqs);
    VkMemoryAllocateInfo imgAllocInfo{};
    imgAllocInfo.sType           = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    imgAllocInfo.allocationSize  = imgMemReqs.size;
    imgAllocInfo.memoryTypeIndex = findMemoryType(imgMemReqs.memoryTypeBits, imgMemProps, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    VkDeviceMemory imageMemory = VK_NULL_HANDLE;
    if (vkAllocateMemory(deviceData->device, &imgAllocInfo, nullptr, &imageMemory) != VK_SUCCESS)
    {
        vkDestroyImage(deviceData->device, image, nullptr);
        return nullptr;
    }
    vkBindImageMemory(deviceData->device, image, imageMemory, 0);

    // Create a default image view for this texture.
    VkImageViewCreateInfo viewInfo{};
    viewInfo.sType    = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
    viewInfo.image    = image;
    // Default view type per TextureType — cube was previously missing here and
    // fell through to VK_IMAGE_VIEW_TYPE_2D, which only surfaced once a caller
    // (campello_renderer's Vulkan IBL bind group) bound a ttCube Texture
    // directly (rather than through an explicit TextureView) into a descriptor
    // set: VUID-vkCmdDrawIndexed-viewType-07752, "VkImageViewType is
    // VK_IMAGE_VIEW_TYPE_2D but the OpTypeImage has (Dim = Cube)".
    viewInfo.viewType = (type == TextureType::tt3d)   ? VK_IMAGE_VIEW_TYPE_3D
                      : (type == TextureType::tt1d)   ? VK_IMAGE_VIEW_TYPE_1D
                      : (type == TextureType::ttCube) ? VK_IMAGE_VIEW_TYPE_CUBE
                                                       : VK_IMAGE_VIEW_TYPE_2D;
    viewInfo.format   = pixelFormatToNative(pixelFormat);
    VkImageAspectFlags defaultAspect = VK_IMAGE_ASPECT_COLOR_BIT;
    {
        VkFormat f = viewInfo.format;
        if (f == VK_FORMAT_D16_UNORM || f == VK_FORMAT_D32_SFLOAT)
            defaultAspect = VK_IMAGE_ASPECT_DEPTH_BIT;
        else if (f == VK_FORMAT_S8_UINT)
            defaultAspect = VK_IMAGE_ASPECT_STENCIL_BIT;
        else if (f == VK_FORMAT_D24_UNORM_S8_UINT || f == VK_FORMAT_D32_SFLOAT_S8_UINT)
            defaultAspect = VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT;
    }
    viewInfo.subresourceRange.aspectMask     = defaultAspect;
    viewInfo.subresourceRange.baseMipLevel   = 0;
    viewInfo.subresourceRange.levelCount     = mipLevels;
    viewInfo.subresourceRange.baseArrayLayer = 0;
    viewInfo.subresourceRange.layerCount     = arrayLayers;

    VkImageView defaultView = VK_NULL_HANDLE;
    vkCreateImageView(deviceData->device, &viewInfo, nullptr, &defaultView);

    auto toReturn = new TextureHandle();
    toReturn->device         = deviceData->device;
    toReturn->physicalDevice = deviceData->physicalDevice;
    for (const auto& m : detail::mipsIn(UINT64_MAX, pixelFormat, width, height, extDepth, mipLevels))
        toReturn->uploadSize += m.bytes;
    toReturn->image          = image;
    toReturn->imageMemory    = imageMemory;
    toReturn->defaultView    = defaultView;
    toReturn->currentLayout  = VK_IMAGE_LAYOUT_UNDEFINED;
    toReturn->width          = width;
    toReturn->height         = height;
    toReturn->depth          = depth;
    toReturn->arrayLayers    = arrayLayers;
    toReturn->mipLevels      = mipLevels;
    toReturn->samples        = samples;
    toReturn->pixelFormat    = pixelFormat;
    toReturn->usage          = usageMode;
    toReturn->textureType    = type;
    toReturn->deviceData     = deviceData;
    toReturn->vkFormat       = imageFormat;
    toReturn->vkUsage        = imageUsage;
    toReturn->vkFlags        = imageInfo.flags;
    toReturn->formatListed   = deviceData->imagelessFramebuffers;
    
    toReturn->allocatedSize = imgMemReqs.size;

    deviceData->textureCount++;
    
    // Phase 2: Track texture memory
    uint64_t newTextureBytes = deviceData->textureBytes.fetch_add(toReturn->allocatedSize) + toReturn->allocatedSize;
    
    // Update peak if needed
    uint64_t currentPeak = deviceData->peakTextureBytes.load();
    while (newTextureBytes > currentPeak && !deviceData->peakTextureBytes.compare_exchange_weak(currentPeak, newTextureBytes)) {
        // Retry if another thread updated the peak
    }
    
    // Update total peak
    uint64_t totalBytes = deviceData->bufferBytes.load() + deviceData->textureBytes.load() + 
                          deviceData->accelerationStructureBytes.load() + deviceData->querySetBytes.load();
    uint64_t currentTotalPeak = deviceData->peakTotalBytes.load();
    while (totalBytes > currentTotalPeak && !deviceData->peakTotalBytes.compare_exchange_weak(currentTotalPeak, totalBytes)) {
        // Retry if another thread updated the peak
    }
    
    return std::shared_ptr<Texture>(new Texture(toReturn));
}

#if defined(__linux__) && !defined(__ANDROID__) && !defined(__OHOS__)
// vkGetMemoryFdPropertiesKHR (VK_KHR_external_memory_fd) is not guaranteed to
// be a statically-exported symbol -- loaded lazily the first time it's
// needed, same pattern as loadRayTracingFunctions() above.
static PFN_vkGetMemoryFdPropertiesKHR pfnGetMemoryFdPropertiesKHR = nullptr;

std::shared_ptr<Texture> Device::createTextureFromDmaBuf(const DmaBufTextureDescriptor &descriptor)
{
    auto deviceData = (DeviceData *)this->native;

    // Multi-planar dma-bufs (e.g. YUV video formats) aren't implemented yet --
    // see DmaBufTextureDescriptor's doc comment.
    if (descriptor.planeCount != 1 || descriptor.width == 0 || descriptor.height == 0)
        return nullptr;

    const DmaBufPlane &plane = descriptor.planes[0];
    if (plane.fd < 0)
        return nullptr;

    if (!pfnGetMemoryFdPropertiesKHR) {
        pfnGetMemoryFdPropertiesKHR = (PFN_vkGetMemoryFdPropertiesKHR)
            vkGetDeviceProcAddr(deviceData->device, "vkGetMemoryFdPropertiesKHR");
        // VK_KHR_external_memory_fd wasn't enabled at device creation (see
        // dmaBufImportSupported in createDevice()) -- nothing to import into.
        if (!pfnGetMemoryFdPropertiesKHR)
            return nullptr;
    }

    VkImageUsageFlags imageUsage = 0;
    if ((int)descriptor.usage & (int)TextureUsage::copySrc)        imageUsage |= VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
    if ((int)descriptor.usage & (int)TextureUsage::copyDst)        imageUsage |= VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    if ((int)descriptor.usage & (int)TextureUsage::renderTarget)   imageUsage |= VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
    if ((int)descriptor.usage & (int)TextureUsage::storageBinding) imageUsage |= VK_IMAGE_USAGE_STORAGE_BIT;
    if ((int)descriptor.usage & (int)TextureUsage::textureBinding) imageUsage |= VK_IMAGE_USAGE_SAMPLED_BIT;

    VkSubresourceLayout planeLayout{};
    planeLayout.offset   = plane.offset;
    planeLayout.rowPitch = plane.stride;

    // EXPLICIT (not LIST): the layout is already fixed by whoever exported
    // this dma-buf (a Wayland client, via wlroots) -- we're describing an
    // existing buffer, not asking the driver to choose a modifier for a new
    // allocation.
    VkImageDrmFormatModifierExplicitCreateInfoEXT modifierInfo{};
    modifierInfo.sType                       = VK_STRUCTURE_TYPE_IMAGE_DRM_FORMAT_MODIFIER_EXPLICIT_CREATE_INFO_EXT;
    modifierInfo.drmFormatModifier            = descriptor.drmFormatModifier;
    modifierInfo.drmFormatModifierPlaneCount  = 1;
    modifierInfo.pPlaneLayouts                = &planeLayout;

    VkExternalMemoryImageCreateInfo extImageInfo{};
    extImageInfo.sType       = VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_IMAGE_CREATE_INFO;
    extImageInfo.handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT;
    extImageInfo.pNext       = &modifierInfo;

    VkImageCreateInfo imageInfo{};
    imageInfo.sType         = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
    imageInfo.pNext         = &extImageInfo;
    imageInfo.imageType     = VK_IMAGE_TYPE_2D;
    imageInfo.format        = pixelFormatToNative(descriptor.format);
    imageInfo.extent        = {descriptor.width, descriptor.height, 1};
    imageInfo.mipLevels     = 1;
    imageInfo.arrayLayers   = 1;
    imageInfo.samples       = VK_SAMPLE_COUNT_1_BIT;
    imageInfo.tiling        = VK_IMAGE_TILING_DRM_FORMAT_MODIFIER_EXT;
    imageInfo.usage         = imageUsage;
    imageInfo.sharingMode   = VK_SHARING_MODE_EXCLUSIVE;
    imageInfo.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;

    VkImage image = VK_NULL_HANDLE;
    if (vkCreateImage(deviceData->device, &imageInfo, nullptr, &image) != VK_SUCCESS)
        return nullptr;

    // Dedicated allocation: many drivers (RADV included) require or strongly
    // expect imported dma-buf memory to be dedicated to a single image
    // rather than suballocated -- query rather than assume, then chain
    // VkMemoryDedicatedAllocateInfo below regardless (harmless when only
    // "preferred", not required).
    VkImageMemoryRequirementsInfo2 reqInfo2{};
    reqInfo2.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_REQUIREMENTS_INFO_2;
    reqInfo2.image = image;

    VkMemoryDedicatedRequirements dedicatedReqs{};
    dedicatedReqs.sType = VK_STRUCTURE_TYPE_MEMORY_DEDICATED_REQUIREMENTS;

    VkMemoryRequirements2 memReqs2{};
    memReqs2.sType = VK_STRUCTURE_TYPE_MEMORY_REQUIREMENTS_2;
    memReqs2.pNext = &dedicatedReqs;

    vkGetImageMemoryRequirements2(deviceData->device, &reqInfo2, &memReqs2);

    // Which memory types this specific fd can actually be imported into --
    // NOT the same set vkGetImageMemoryRequirements2() alone reports. A
    // valid memory type index must be in both.
    VkMemoryFdPropertiesKHR fdProps{};
    fdProps.sType = VK_STRUCTURE_TYPE_MEMORY_FD_PROPERTIES_KHR;
    if (pfnGetMemoryFdPropertiesKHR(deviceData->device,
            VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT, plane.fd, &fdProps) != VK_SUCCESS) {
        vkDestroyImage(deviceData->device, image, nullptr);
        return nullptr;
    }

    uint32_t typeBits = memReqs2.memoryRequirements.memoryTypeBits & fdProps.memoryTypeBits;
    // properties=0: the exporter dictated this allocation's memory type, not
    // us -- there's no "preferred" property flag to ask for here, just "any
    // type both sides agree is valid".
    uint32_t memoryTypeIndex = findMemoryTypeIndex(typeBits, deviceData->memoryProperties, 0);
    if (memoryTypeIndex == UINT32_MAX) {
        vkDestroyImage(deviceData->device, image, nullptr);
        return nullptr;
    }

    // NOTE on fd ownership: per DmaBufTextureDescriptor's doc comment,
    // campello_gpu never closes plane.fd itself, regardless of whether this
    // call succeeds or fails. The Vulkan driver dups its own reference to
    // the underlying dma_buf during a successful import -- this is the
    // real-world, Mesa/RADV-verified behavior specific to
    // VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT (a refcounted kernel
    // object designed for multiple simultaneous consumers), distinct from
    // VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT, where the base Vulkan
    // spec's "a successful import transfers ownership to the driver"
    // language applies and the caller must NOT close it after import.
    // Making campello_gpu never touch the fd's lifetime sidesteps needing
    // to get that distinction right on every driver.
    VkImportMemoryFdInfoKHR importInfo{};
    importInfo.sType      = VK_STRUCTURE_TYPE_IMPORT_MEMORY_FD_INFO_KHR;
    importInfo.handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT;
    importInfo.fd         = plane.fd;

    VkMemoryDedicatedAllocateInfo dedicatedAlloc{};
    dedicatedAlloc.sType = VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO;
    dedicatedAlloc.image = image;
    dedicatedAlloc.pNext = &importInfo;

    VkMemoryAllocateInfo allocInfo{};
    allocInfo.sType           = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    allocInfo.pNext           = &dedicatedAlloc;
    allocInfo.allocationSize  = memReqs2.memoryRequirements.size;
    allocInfo.memoryTypeIndex = memoryTypeIndex;

    VkDeviceMemory imageMemory = VK_NULL_HANDLE;
    if (vkAllocateMemory(deviceData->device, &allocInfo, nullptr, &imageMemory) != VK_SUCCESS) {
        vkDestroyImage(deviceData->device, image, nullptr);
        return nullptr;
    }

    if (vkBindImageMemory(deviceData->device, image, imageMemory, 0) != VK_SUCCESS) {
        vkFreeMemory(deviceData->device, imageMemory, nullptr);
        vkDestroyImage(deviceData->device, image, nullptr);
        return nullptr;
    }

    // Imported images arrive in VK_IMAGE_LAYOUT_UNDEFINED from Vulkan's point
    // of view -- dma-buf carries no Vulkan layout metadata. Full correctness
    // across the producer/consumer boundary also wants a
    // VK_QUEUE_FAMILY_FOREIGN_EXT ownership-transfer barrier before
    // sampling, since the client's own rendering happened in a separate
    // Vulkan instance/queue context -- campello_gpu does not issue that
    // automatically (it has no visibility into the exporter's side of that
    // handshake), so the caller (compositor) must handle both the layout
    // transition and the foreign-queue acquire barrier before sampling.
    VkImageViewCreateInfo viewInfo{};
    viewInfo.sType                           = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
    viewInfo.image                           = image;
    viewInfo.viewType                        = VK_IMAGE_VIEW_TYPE_2D;
    viewInfo.format                          = imageInfo.format;
    viewInfo.subresourceRange.aspectMask     = VK_IMAGE_ASPECT_COLOR_BIT;
    viewInfo.subresourceRange.baseMipLevel   = 0;
    viewInfo.subresourceRange.levelCount     = 1;
    viewInfo.subresourceRange.baseArrayLayer = 0;
    viewInfo.subresourceRange.layerCount     = 1;

    VkImageView defaultView = VK_NULL_HANDLE;
    if (vkCreateImageView(deviceData->device, &viewInfo, nullptr, &defaultView) != VK_SUCCESS) {
        vkFreeMemory(deviceData->device, imageMemory, nullptr);
        vkDestroyImage(deviceData->device, image, nullptr);
        return nullptr;
    }

    auto toReturn = new TextureHandle();
    toReturn->device         = deviceData->device;
    toReturn->physicalDevice = deviceData->physicalDevice;
    toReturn->image          = image;
    toReturn->imageMemory    = imageMemory;
    toReturn->defaultView    = defaultView;
    toReturn->currentLayout  = VK_IMAGE_LAYOUT_UNDEFINED;
    toReturn->width          = descriptor.width;
    toReturn->height         = descriptor.height;
    toReturn->depth          = 1;
    toReturn->arrayLayers    = 1;
    toReturn->mipLevels      = 1;
    toReturn->samples        = 1;
    toReturn->pixelFormat    = descriptor.format;
    toReturn->usage          = descriptor.usage;
    toReturn->textureType    = TextureType::tt2d;
    toReturn->deviceData     = deviceData;
    toReturn->allocatedSize  = memReqs2.memoryRequirements.size;

    deviceData->textureCount++;
    uint64_t newTextureBytes = deviceData->textureBytes.fetch_add(toReturn->allocatedSize) + toReturn->allocatedSize;
    uint64_t currentPeak = deviceData->peakTextureBytes.load();
    while (newTextureBytes > currentPeak && !deviceData->peakTextureBytes.compare_exchange_weak(currentPeak, newTextureBytes)) {
        // Retry if another thread updated the peak
    }
    uint64_t totalBytes = deviceData->bufferBytes.load() + deviceData->textureBytes.load() +
                          deviceData->accelerationStructureBytes.load() + deviceData->querySetBytes.load();
    uint64_t currentTotalPeak = deviceData->peakTotalBytes.load();
    while (totalBytes > currentTotalPeak && !deviceData->peakTotalBytes.compare_exchange_weak(currentTotalPeak, totalBytes)) {
        // Retry if another thread updated the peak
    }

    return std::shared_ptr<Texture>(new Texture(toReturn));
}

std::vector<DmaBufFormatModifier> Device::getSupportedDmaBufModifiers(
    PixelFormat format, TextureUsage requiredUsage)
{
    auto deviceData = (DeviceData *)this->native;
    std::vector<DmaBufFormatModifier> toReturn;

    // See DeviceData::dmaBufImportEnabled's doc comment: don't rely on
    // driver leniency for an extension-defined pNext struct when the
    // extension itself wasn't enabled.
    if (!deviceData->dmaBufImportEnabled)
        return toReturn;

    VkFormatFeatureFlags requiredFeatures = 0;
    if ((int)requiredUsage & (int)TextureUsage::copySrc)        requiredFeatures |= VK_FORMAT_FEATURE_TRANSFER_SRC_BIT;
    if ((int)requiredUsage & (int)TextureUsage::copyDst)        requiredFeatures |= VK_FORMAT_FEATURE_TRANSFER_DST_BIT;
    if ((int)requiredUsage & (int)TextureUsage::textureBinding) requiredFeatures |= VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT;
    if ((int)requiredUsage & (int)TextureUsage::storageBinding) requiredFeatures |= VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT;
    if ((int)requiredUsage & (int)TextureUsage::renderTarget)   requiredFeatures |= VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BIT;

    VkFormat vkFormat = pixelFormatToNative(format);

    VkDrmFormatModifierPropertiesListEXT modList{};
    modList.sType = VK_STRUCTURE_TYPE_DRM_FORMAT_MODIFIER_PROPERTIES_LIST_EXT;

    VkFormatProperties2 formatProps2{};
    formatProps2.sType = VK_STRUCTURE_TYPE_FORMAT_PROPERTIES_2;
    formatProps2.pNext = &modList;

    // First call: query just the count.
    vkGetPhysicalDeviceFormatProperties2(deviceData->physicalDevice, vkFormat, &formatProps2);
    if (modList.drmFormatModifierCount == 0)
        return toReturn;

    std::vector<VkDrmFormatModifierPropertiesEXT> mods(modList.drmFormatModifierCount);
    modList.pDrmFormatModifierProperties = mods.data();
    // Second call: same struct, now with storage to actually fill.
    vkGetPhysicalDeviceFormatProperties2(deviceData->physicalDevice, vkFormat, &formatProps2);

    toReturn.reserve(mods.size());
    for (const auto &m : mods) {
        if ((m.drmFormatModifierTilingFeatures & requiredFeatures) == requiredFeatures) {
            toReturn.push_back(DmaBufFormatModifier{m.drmFormatModifier, m.drmFormatModifierPlaneCount});
        }
    }
    return toReturn;
}

DrmDeviceNode Device::getDrmDeviceNode()
{
    auto deviceData = (DeviceData *)this->native;
    return deviceData->drmDeviceNode;
}
#endif // defined(__linux__) && !defined(__ANDROID__) && !defined(__OHOS__)

uint32_t findMemoryType(uint32_t typeFilter, VkPhysicalDeviceMemoryProperties &memProperties, VkMemoryPropertyFlags properties)
{
    for (uint32_t i = 0; i < memProperties.memoryTypeCount; i++)
    {
        if ((typeFilter & (1 << i)) && (memProperties.memoryTypes[i].propertyFlags & properties) == properties)
        {
            return i;
        }
    }
    throw std::runtime_error("failed to find suitable memory type!");
}

std::shared_ptr<Buffer> Device::createBuffer(uint64_t size, BufferUsage usage)
{
    VulkanBufferHandle *handle = createBufferHandle((DeviceData *)this->native, size, usage, /*counted=*/true);
    return handle ? std::shared_ptr<Buffer>(new Buffer(handle)) : nullptr;
}

VulkanBufferHandle *systems::leal::campello_gpu::createBufferHandle(DeviceData *deviceData, uint64_t size,
                                                                    BufferUsage usage, bool counted)
{

    const bool needsHostVisible = ((int)usage & (int)BufferUsage::mapRead) ||
                                  ((int)usage & (int)BufferUsage::mapWrite);

    VkBufferCreateInfo bufferInfo{};
    bufferInfo.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    bufferInfo.size = size;
    bufferInfo.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    VkBufferUsageFlags vkUsage = 0;
    if ((int)usage & (int)BufferUsage::copySrc) vkUsage |= VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
    if ((int)usage & (int)BufferUsage::copyDst) vkUsage |= VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    if ((int)usage & (int)BufferUsage::index) vkUsage |= VK_BUFFER_USAGE_INDEX_BUFFER_BIT;
    if ((int)usage & (int)BufferUsage::indirect) vkUsage |= VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT;
    //if ((int)usage & (int)BufferUsage::mapRead) vkUsage |= VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT;
    //if ((int)usage & (int)BufferUsage::mapWrite) vkUsage |= VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT;
    //if ((int)usage & (int)BufferUsage::queryResolve) vkUsage |= VK_BUFFER_USAGE_VERTEX_BUFFER_BIT;
    if ((int)usage & (int)BufferUsage::storage) vkUsage |= VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
    if ((int)usage & (int)BufferUsage::uniform) vkUsage |= VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT;
    if ((int)usage & (int)BufferUsage::vertex)  vkUsage |= VK_BUFFER_USAGE_VERTEX_BUFFER_BIT;
    if ((int)usage & (int)BufferUsage::accelerationStructureInput)
        vkUsage |= VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR
                 | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
    if ((int)usage & (int)BufferUsage::accelerationStructureStorage)
        vkUsage |= VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR
                 | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
    // Device-local buffers need transfer usage so Buffer::upload/download can
    // copy through a staging buffer.
    if (!needsHostVisible) {
        vkUsage |= VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    }
    bufferInfo.usage = vkUsage;

    VkBuffer bufferHandle;
    if (vkCreateBuffer(deviceData->device, &bufferInfo, nullptr, &bufferHandle) != VK_SUCCESS)
    {
        return nullptr;
    }

    VkMemoryRequirements bufferRequirements;
    vkGetBufferMemoryRequirements(deviceData->device, bufferHandle, &bufferRequirements);

    // Cached once at device creation (see createDefaultDevice()) — a
    // physical device's memory types never change, and this is called
    // fresh on every single draw call's vertex buffer on this backend
    // (no pooling yet — see DeviceData::memoryProperties' doc comment).
    const VkPhysicalDeviceMemoryProperties& memProperties = deviceData->memoryProperties;

    uint32_t memoryType = UINT32_MAX;
    if (!needsHostVisible) {
        // Prefer device-local memory that is still host-visible (typical UMA/mobile).
        memoryType = findMemoryTypeIndex(bufferRequirements.memoryTypeBits, memProperties,
                                         VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT |
                                         VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT);
        if (memoryType == UINT32_MAX) {
            // Discrete-style path: pure device-local memory.
            memoryType = findMemoryTypeIndex(bufferRequirements.memoryTypeBits, memProperties,
                                             VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        }
    }
    if (memoryType == UINT32_MAX && ((int)usage & (int)BufferUsage::mapRead)) {
        // Read back by the CPU: cached memory, and not coherent if there is
        // such (download() invalidates what it reads). Uncached memory is
        // slow to read, and so is cached coherent memory on some drivers: on
        // a Samsung tablet's Adreno, reading 36 MB back took 460 ms from
        // either and 145 ms from cached, non-coherent memory (Pure Draw's tiles).
        const VkMemoryPropertyFlags cached = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_CACHED_BIT;
        for (uint32_t i = 0; i < memProperties.memoryTypeCount && memoryType == UINT32_MAX; ++i) {
            const VkMemoryPropertyFlags f = memProperties.memoryTypes[i].propertyFlags;
            if ((bufferRequirements.memoryTypeBits & (1u << i)) && (f & cached) == cached &&
                !(f & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)) {
                memoryType = i;
            }
        }
        if (memoryType == UINT32_MAX) {
            memoryType = findMemoryTypeIndex(bufferRequirements.memoryTypeBits, memProperties, cached);
        }
    }
    if (memoryType == UINT32_MAX) {
        // Final fallback for mappable buffers or when device-local is unavailable.
        memoryType = findMemoryTypeIndex(bufferRequirements.memoryTypeBits, memProperties,
                                         VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                         VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    }
    if (memoryType == UINT32_MAX) {
        vkDestroyBuffer(deviceData->device, bufferHandle, nullptr);
        return nullptr;
    }

    const bool needsBda = ((int)usage & (int)BufferUsage::accelerationStructureInput) ||
                          ((int)usage & (int)BufferUsage::accelerationStructureStorage);

    VkMemoryAllocateFlagsInfo allocFlagsInfo{};
    allocFlagsInfo.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO;
    allocFlagsInfo.flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT;

    VkMemoryAllocateInfo allocInfo;
    allocInfo.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    allocInfo.pNext = needsBda ? &allocFlagsInfo : nullptr;
    allocInfo.allocationSize = bufferRequirements.size;
    allocInfo.memoryTypeIndex = memoryType;
    VkDeviceMemory memoryHandle;
    VkResult allocated = vkAllocateMemory(deviceData->device, &allocInfo, nullptr, &memoryHandle);
    // On a discrete GPU, the device-local memory the CPU sees can be a small
    // window (256 MB without resizable BAR), and device-local memory runs out
    // before the system's: any other type the buffer can use, in that order.
    for (const VkMemoryPropertyFlags wanted : {(VkMemoryPropertyFlags)VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
                                               (VkMemoryPropertyFlags)(VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                                                       VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)}) {
        const uint32_t failedHeap = memProperties.memoryTypes[memoryType].heapIndex;
        for (uint32_t i = 0; i < memProperties.memoryTypeCount && allocated == VK_ERROR_OUT_OF_DEVICE_MEMORY; ++i) {
            const VkMemoryType& type = memProperties.memoryTypes[i];
            if (!(bufferRequirements.memoryTypeBits & (1u << i)) || type.heapIndex == failedHeap ||
                (type.propertyFlags & wanted) != wanted ||
                (needsHostVisible && !(type.propertyFlags & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT))) continue;
            allocInfo.memoryTypeIndex = i;
            allocated = vkAllocateMemory(deviceData->device, &allocInfo, nullptr, &memoryHandle);
            if (allocated == VK_SUCCESS) memoryType = i;
        }
    }
    if (allocated != VK_SUCCESS)
    {
        vkDestroyBuffer(deviceData->device, bufferHandle, nullptr);
        return nullptr;
    }

    vkBindBufferMemory(deviceData->device, bufferHandle, memoryHandle, 0);

    const VkMemoryPropertyFlags allocatedFlags = memProperties.memoryTypes[memoryType].propertyFlags;

    VulkanBufferHandle *toReturn = new VulkanBufferHandle();
    toReturn->device         = deviceData->device;
    toReturn->buffer         = bufferHandle;
    toReturn->memory         = memoryHandle;
    toReturn->size           = size;
    toReturn->allocatedSize  = bufferRequirements.size;
    toReturn->deviceData     = deviceData;
    toReturn->isDeviceLocal  = (allocatedFlags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) != 0;
    toReturn->isHostVisible  = (allocatedFlags & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) != 0;
    const int onlyCopies = (int)BufferUsage::mapRead | (int)BufferUsage::copyDst | (int)BufferUsage::copySrc |
                           (int)BufferUsage::queryResolve;
    if (((int)usage & (int)BufferUsage::mapRead) && ((int)usage & ~onlyCopies) == 0) {
        toReturn->lastCopy = std::make_shared<std::atomic<uint64_t>>(0);
    }

    if (!counted) return toReturn;
    deviceData->bufferCount++;
    
    // Phase 2: Track buffer memory
    uint64_t newBufferBytes = deviceData->bufferBytes.fetch_add(bufferRequirements.size) + bufferRequirements.size;
    
    // Update peak if needed
    uint64_t currentPeak = deviceData->peakBufferBytes.load();
    while (newBufferBytes > currentPeak && !deviceData->peakBufferBytes.compare_exchange_weak(currentPeak, newBufferBytes)) {
        // Retry if another thread updated the peak
    }
    
    // Update total peak
    uint64_t totalBytes = deviceData->bufferBytes.load() + deviceData->textureBytes.load() + 
                          deviceData->accelerationStructureBytes.load() + deviceData->querySetBytes.load();
    uint64_t currentTotalPeak = deviceData->peakTotalBytes.load();
    while (totalBytes > currentTotalPeak && !deviceData->peakTotalBytes.compare_exchange_weak(currentTotalPeak, totalBytes)) {
        // Retry if another thread updated the peak
    }
    
    return toReturn;
}

// Only Direct3D 12 keeps pipelines between runs (device.hpp).
void Device::setPipelineCacheDirectory(const std::string &directory) {
    ((DeviceData *)this->native)->pipelineCache.setDirectory(directory);
}

std::string Device::getName()
{
    auto deviceData = (DeviceData *)this->native;
    VkPhysicalDeviceProperties props;
    vkGetPhysicalDeviceProperties(deviceData->physicalDevice, &props);
    return props.deviceName;
}

Backend Device::getBackend() {
    return Backend::vulkan;
}

void* Device::getNativeHandle() {
    return native ? static_cast<void*>(static_cast<DeviceData *>(native)->device) : nullptr;
}

void* Device::getNativeQueueHandle() {
    if (!native) return nullptr;
    auto deviceData = static_cast<DeviceData *>(native);
    std::lock_guard<std::mutex> lock(deviceData->gpu_mutex);
    deviceData->transfers.flush();
    return static_cast<void*>(deviceData->graphicsQueue);
}

std::set<Feature> Device::getFeatures()
{
    auto deviceData = (DeviceData *)this->native;

    VkPhysicalDeviceProperties deviceProperties;
    vkGetPhysicalDeviceProperties(deviceData->physicalDevice, &deviceProperties);

    VkPhysicalDeviceFeatures deviceFeatures;
    vkGetPhysicalDeviceFeatures(deviceData->physicalDevice, &deviceFeatures);

    std::set<Feature> toReturn;

    if (deviceFeatures.textureCompressionBC)
    {
        toReturn.insert(Feature::bcTextureCompression);
    }

    if (deviceFeatures.textureCompressionETC2)
    {
        toReturn.insert(Feature::etc2TextureCompression);
    }

    if (deviceFeatures.textureCompressionASTC_LDR)
    {
        toReturn.insert(Feature::astcTextureCompression);
    }

    if (deviceFeatures.geometryShader)
    {
        toReturn.insert(Feature::geometryShader);
    }

    if (deviceData->rayTracingEnabled)
    {
        toReturn.insert(Feature::raytracing);
    }

    if (deviceData->cooperativeMatrixEnabled)
    {
        toReturn.insert(Feature::cooperativeMatrix);
    }

    if (deviceData->fp16Enabled)
    {
        toReturn.insert(Feature::fp16);
    }

    if (deviceData->advancedBlendEnabled)
    {
        toReturn.insert(Feature::advancedBlendOperations);
    }

    // Subgroup operations need no device-creation enable step (core since Vulkan
    // 1.1) — query the live supportedOperations bitmask rather than caching it,
    // matching the bcTextureCompression/etc2/astc/geometryShader style above.
    VkPhysicalDeviceSubgroupProperties subgroupProps{};
    subgroupProps.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES;
    VkPhysicalDeviceProperties2 subgroupProps2{};
    subgroupProps2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
    subgroupProps2.pNext = &subgroupProps;
    vkGetPhysicalDeviceProperties2(deviceData->physicalDevice, &subgroupProps2);
    constexpr VkSubgroupFeatureFlags kRequiredSubgroupOps =
        VK_SUBGROUP_FEATURE_BASIC_BIT | VK_SUBGROUP_FEATURE_BALLOT_BIT | VK_SUBGROUP_FEATURE_ARITHMETIC_BIT;
    if ((subgroupProps.supportedStages & VK_SHADER_STAGE_COMPUTE_BIT) &&
        (subgroupProps.supportedOperations & kRequiredSubgroupOps) == kRequiredSubgroupOps)
    {
        toReturn.insert(Feature::subgroupOperations);
    }

    return toReturn;
}

static CooperativeMatrixComponentType toPublicCooperativeMatrixComponentType(VkComponentTypeKHR t)
{
    switch (t) {
        case VK_COMPONENT_TYPE_FLOAT16_KHR: return CooperativeMatrixComponentType::float16;
        case VK_COMPONENT_TYPE_FLOAT32_KHR: return CooperativeMatrixComponentType::float32;
        case VK_COMPONENT_TYPE_FLOAT64_KHR: return CooperativeMatrixComponentType::float64;
        case VK_COMPONENT_TYPE_SINT8_KHR:   return CooperativeMatrixComponentType::sint8;
        case VK_COMPONENT_TYPE_SINT16_KHR:  return CooperativeMatrixComponentType::sint16;
        case VK_COMPONENT_TYPE_SINT32_KHR:  return CooperativeMatrixComponentType::sint32;
        case VK_COMPONENT_TYPE_SINT64_KHR:  return CooperativeMatrixComponentType::sint64;
        case VK_COMPONENT_TYPE_UINT8_KHR:   return CooperativeMatrixComponentType::uint8;
        case VK_COMPONENT_TYPE_UINT16_KHR:  return CooperativeMatrixComponentType::uint16;
        case VK_COMPONENT_TYPE_UINT32_KHR:  return CooperativeMatrixComponentType::uint32;
        case VK_COMPONENT_TYPE_UINT64_KHR:  return CooperativeMatrixComponentType::uint64;
        default:                            return CooperativeMatrixComponentType::float16;
    }
}

void Device::setAccelerationStructureHeapHint(uint64_t bytes) {
    (void)bytes;  // hardware ray tracing: acceleration structures have their own storage
}

RayTracingCapabilities Device::getRayTracingCapabilities()
{
    auto deviceData = (DeviceData *)this->native;
    RayTracingCapabilities caps;
    if (!deviceData->rayTracingEnabled) return caps;

    VkPhysicalDeviceRayTracingPipelinePropertiesKHR rtProps{};
    rtProps.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_TRACING_PIPELINE_PROPERTIES_KHR;
    VkPhysicalDeviceProperties2 props2{};
    props2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
    props2.pNext = &rtProps;
    vkGetPhysicalDeviceProperties2(deviceData->physicalDevice, &props2);

    caps.tier              = RayTracingTier::hardware;
    caps.pipelines         = true;
    caps.maxRecursionDepth = rtProps.maxRayRecursionDepth;
    return caps;
}

std::vector<CooperativeMatrixProperties> Device::getCooperativeMatrixProperties()
{
    auto deviceData = (DeviceData *)this->native;
    std::vector<CooperativeMatrixProperties> toReturn;
    toReturn.reserve(deviceData->cooperativeMatrixProperties.size());
    for (const auto &p : deviceData->cooperativeMatrixProperties) {
        CooperativeMatrixProperties out;
        out.mSize = p.MSize;
        out.nSize = p.NSize;
        out.kSize = p.KSize;
        out.aType = toPublicCooperativeMatrixComponentType(p.AType);
        out.bType = toPublicCooperativeMatrixComponentType(p.BType);
        out.cType = toPublicCooperativeMatrixComponentType(p.CType);
        out.resultType = toPublicCooperativeMatrixComponentType(p.ResultType);
        out.saturatingAccumulation = (p.saturatingAccumulation == VK_TRUE);
        toReturn.push_back(out);
    }
    return toReturn;
}

std::string Device::getEngineVersion()
{
    uint32_t version = VK_API_VERSION_1_0;
    vkEnumerateInstanceVersion(&version);
    return "Vulkan " +
        std::to_string(VK_API_VERSION_MAJOR(version)) + "." +
        std::to_string(VK_API_VERSION_MINOR(version)) + "." +
        std::to_string(VK_API_VERSION_PATCH(version));
}

// ---------------------------------------------------------------------------
// Metrics and monitoring (Phase 1)
// ---------------------------------------------------------------------------

DeviceMemoryInfo Device::getMemoryInfo() {
    DeviceMemoryInfo info;
    auto deviceData = (DeviceData *)this->native;
    
    // Get physical device memory properties
    VkPhysicalDeviceMemoryProperties memProperties;
    vkGetPhysicalDeviceMemoryProperties(deviceData->physicalDevice, &memProperties);
    
    // Sum up device-local heaps as total memory
    for (uint32_t i = 0; i < memProperties.memoryHeapCount; i++) {
        if (memProperties.memoryHeaps[i].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) {
            info.totalDeviceMemory += memProperties.memoryHeaps[i].size;
        }
    }
    
    // Note: Vulkan doesn't have a direct equivalent to Metal's currentAllocatedSize
    // without VK_EXT_memory_budget extension. We leave it as 0 for now.
    info.currentAllocatedSize = 0;
    info.recommendedMaxWorkingSet = 0;
    info.availableDeviceMemory = 0;
    info.hasUnifiedMemory = false;  // Most Android devices have discrete memory
    
    return info;
}

ResourceCounters Device::getResourceCounters() {
    ResourceCounters counters;
    auto deviceData = (DeviceData *)this->native;
    
    counters.bufferCount = deviceData->bufferCount.load();
    counters.textureCount = deviceData->textureCount.load();
    counters.renderPipelineCount = deviceData->renderPipelineCount.load();
    counters.computePipelineCount = deviceData->computePipelineCount.load();
    counters.rayTracingPipelineCount = deviceData->rayTracingPipelineCount.load();
    counters.accelerationStructureCount = deviceData->accelerationStructureCount.load();
    counters.shaderModuleCount = deviceData->shaderModuleCount.load();
    counters.samplerCount = deviceData->samplerCount.load();
    counters.bindGroupCount = deviceData->bindGroupCount.load();
    counters.bindGroupLayoutCount = deviceData->bindGroupLayoutCount.load();
    counters.pipelineLayoutCount = deviceData->pipelineLayoutCount.load();
    counters.querySetCount = deviceData->querySetCount.load();
    counters.framebufferCount = deviceData->framebufferCount.load();
    
    return counters;
}

CommandStats Device::getCommandStats() {
    CommandStats stats;
    auto deviceData = (DeviceData *)this->native;
    
    stats.commandsSubmitted = deviceData->commandsSubmitted.load();
    stats.renderPasses = deviceData->renderPasses.load();
    stats.computePasses = deviceData->computePasses.load();
    stats.rayTracingPasses = deviceData->rayTracingPasses.load();
    stats.drawCalls = deviceData->drawCalls.load();
    stats.dispatchCalls = deviceData->dispatchCalls.load();
    stats.traceRaysCalls = deviceData->traceRaysCalls.load();
    stats.copies = deviceData->copies.load();
    
    return stats;
}

Metrics Device::getMetrics() {
    Metrics m;
    m.deviceMemory = getMemoryInfo();
    m.resources = getResourceCounters();
    m.commands = getCommandStats();
    m.resourceMemory = getResourceMemoryStats();
    return m;
}

void Device::resetCommandStats() {
    auto deviceData = (DeviceData *)this->native;
    
    deviceData->commandsSubmitted = 0;
    deviceData->renderPasses = 0;
    deviceData->computePasses = 0;
    deviceData->rayTracingPasses = 0;
    deviceData->drawCalls = 0;
    deviceData->dispatchCalls = 0;
    deviceData->traceRaysCalls = 0;
    deviceData->copies = 0;
}

ResourceMemoryStats Device::getResourceMemoryStats() {
    ResourceMemoryStats stats;
    auto deviceData = (DeviceData *)this->native;
    
    stats.bufferBytes = deviceData->bufferBytes.load();
    stats.textureBytes = deviceData->textureBytes.load();
    stats.accelerationStructureBytes = deviceData->accelerationStructureBytes.load();
    stats.shaderModuleBytes = deviceData->shaderModuleBytes.load();
    stats.querySetBytes = deviceData->querySetBytes.load();
    stats.totalTrackedBytes = stats.bufferBytes + stats.textureBytes + 
                               stats.accelerationStructureBytes + stats.querySetBytes;
    
    stats.peakBufferBytes = deviceData->peakBufferBytes.load();
    stats.peakTextureBytes = deviceData->peakTextureBytes.load();
    stats.peakAccelerationStructureBytes = deviceData->peakAccelerationStructureBytes.load();
    stats.peakTotalBytes = deviceData->peakTotalBytes.load();
    
    return stats;
}

void Device::resetPeakMemoryStats() {
    auto deviceData = (DeviceData *)this->native;
    
    // Reset peaks to current values
    uint64_t currentBuffer = deviceData->bufferBytes.load();
    uint64_t currentTexture = deviceData->textureBytes.load();
    uint64_t currentAS = deviceData->accelerationStructureBytes.load();
    uint64_t currentTotal = currentBuffer + currentTexture + currentAS + deviceData->querySetBytes.load();
    
    deviceData->peakBufferBytes = currentBuffer;
    deviceData->peakTextureBytes = currentTexture;
    deviceData->peakAccelerationStructureBytes = currentAS;
    deviceData->peakTotalBytes = currentTotal;
}

// -----------------------------------------------------------------------------
// Phase 3: GPU Timing and Memory Pressure
// -----------------------------------------------------------------------------

PassPerformanceStats Device::getPassPerformanceStats() {
    PassPerformanceStats stats;
    auto deviceData = (DeviceData *)this->native;
    
    stats.renderPassTimeNs = deviceData->renderPassTimeNs.load();
    stats.computePassTimeNs = deviceData->computePassTimeNs.load();
    stats.rayTracingPassTimeNs = deviceData->rayTracingPassTimeNs.load();
    stats.totalPassTimeNs = stats.renderPassTimeNs + stats.computePassTimeNs + stats.rayTracingPassTimeNs;
    stats.renderPassSampleCount = deviceData->renderPassSampleCount.load();
    stats.computePassSampleCount = deviceData->computePassSampleCount.load();
    stats.rayTracingPassSampleCount = deviceData->rayTracingPassSampleCount.load();
    
    return stats;
}

void Device::resetPassPerformanceStats() {
    auto deviceData = (DeviceData *)this->native;
    
    deviceData->renderPassTimeNs = 0;
    deviceData->computePassTimeNs = 0;
    deviceData->rayTracingPassTimeNs = 0;
    deviceData->renderPassSampleCount = 0;
    deviceData->computePassSampleCount = 0;
    deviceData->rayTracingPassSampleCount = 0;
}

MemoryPressureLevel Device::getMemoryPressureLevel() {
    auto deviceData = (DeviceData *)this->native;
    auto stats = getResourceMemoryStats();
    
    // Get total device memory from physical device properties
    VkPhysicalDeviceMemoryProperties memProperties;
    vkGetPhysicalDeviceMemoryProperties(deviceData->physicalDevice, &memProperties);
    
    uint64_t totalDeviceMemory = 0;
    for (uint32_t i = 0; i < memProperties.memoryHeapCount; i++) {
        if (memProperties.memoryHeaps[i].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) {
            totalDeviceMemory += memProperties.memoryHeaps[i].size;
        }
    }
    
    if (totalDeviceMemory == 0) {
        return MemoryPressureLevel::Normal;
    }
    
    uint64_t currentUsage = stats.totalTrackedBytes;
    uint64_t warningThreshold = (totalDeviceMemory * deviceData->memoryBudget.warningThresholdPercent) / 100;
    uint64_t criticalThreshold = (totalDeviceMemory * deviceData->memoryBudget.criticalThresholdPercent) / 100;
    
    if (currentUsage >= criticalThreshold) {
        return MemoryPressureLevel::Critical;
    } else if (currentUsage >= warningThreshold) {
        return MemoryPressureLevel::Warning;
    }
    return MemoryPressureLevel::Normal;
}

void Device::setMemoryBudget(const MemoryBudget& budget) {
    auto deviceData = (DeviceData *)this->native;
    deviceData->memoryBudget = budget;
}

MemoryBudget Device::getMemoryBudget() {
    auto deviceData = (DeviceData *)this->native;
    return deviceData->memoryBudget;
}

void Device::setMemoryPressureCallback(MemoryPressureCallback callback) {
    auto deviceData = (DeviceData *)this->native;
    deviceData->memoryPressureCallback = callback;
}

MemoryPressureLevel Device::checkMemoryPressure() {
    auto deviceData = (DeviceData *)this->native;
    auto currentLevel = getMemoryPressureLevel();
    auto previousLevel = deviceData->lastPressureLevel.exchange(currentLevel);
    
    if (deviceData->memoryPressureCallback && 
        (currentLevel != previousLevel || currentLevel == MemoryPressureLevel::Critical)) {
        deviceData->memoryPressureCallback(currentLevel, getResourceMemoryStats());
    }
    
    return currentLevel;
}

MetricsWithTiming Device::getMetricsWithTiming() {
    MetricsWithTiming m;
    m.deviceMemory = getMemoryInfo();
    m.resources = getResourceCounters();
    m.commands = getCommandStats();
    m.resourceMemory = getResourceMemoryStats();
    m.passPerformance = getPassPerformanceStats();
    return m;
}

std::shared_ptr<ShaderModule> Device::createShaderModule(const uint8_t *buffer, uint64_t size)
{
    auto deviceData = (DeviceData *)this->native;

    VkShaderModuleCreateInfo info = {};
    info.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    info.pNext = nullptr;
    info.pCode = (uint32_t *)buffer;
    info.codeSize = size;

    VkShaderModule shaderModule;
    auto result = vkCreateShaderModule(deviceData->device, &info, nullptr, &shaderModule);
    switch (result) {
        case VK_ERROR_OUT_OF_HOST_MEMORY:
        case VK_ERROR_OUT_OF_DEVICE_MEMORY:
        case VK_ERROR_INVALID_SHADER_NV:
            return nullptr;
        case VK_SUCCESS: {
            auto toReturn = new ShaderModuleHandle();
            toReturn->device = deviceData->device;
            toReturn->shaderModule = shaderModule;

            deviceData->shaderModuleCount++;
            return std::shared_ptr<ShaderModule>(new ShaderModule(toReturn));
        }
        default:
            return nullptr;
    }
}

std::shared_ptr<ShaderModule> Device::createShaderModule(const char *wgslSource) {
    (void)wgslSource;
    return nullptr; // WGSL not supported on Vulkan backend
}

static VkBlendOp toVkBlendOp(BlendOperation op) {
    switch (op) {
        case BlendOperation::add:             return VK_BLEND_OP_ADD;
        case BlendOperation::subtract:        return VK_BLEND_OP_SUBTRACT;
        case BlendOperation::reverseSubtract: return VK_BLEND_OP_REVERSE_SUBTRACT;
        case BlendOperation::min:             return VK_BLEND_OP_MIN;
        case BlendOperation::max:             return VK_BLEND_OP_MAX;
        case BlendOperation::multiply:        return VK_BLEND_OP_MULTIPLY_EXT;
        case BlendOperation::screen:          return VK_BLEND_OP_SCREEN_EXT;
        case BlendOperation::overlay:         return VK_BLEND_OP_OVERLAY_EXT;
        case BlendOperation::darken:          return VK_BLEND_OP_DARKEN_EXT;
        case BlendOperation::lighten:         return VK_BLEND_OP_LIGHTEN_EXT;
        case BlendOperation::colorDodge:      return VK_BLEND_OP_COLORDODGE_EXT;
        case BlendOperation::colorBurn:       return VK_BLEND_OP_COLORBURN_EXT;
        case BlendOperation::hardLight:       return VK_BLEND_OP_HARDLIGHT_EXT;
        case BlendOperation::softLight:       return VK_BLEND_OP_SOFTLIGHT_EXT;
        case BlendOperation::difference:      return VK_BLEND_OP_DIFFERENCE_EXT;
        case BlendOperation::exclusion:       return VK_BLEND_OP_EXCLUSION_EXT;
    }
    return VK_BLEND_OP_ADD;
}

static VkBlendFactor toVkBlendFactor(BlendFactor f) {
    switch (f) {
        case BlendFactor::zero:             return VK_BLEND_FACTOR_ZERO;
        case BlendFactor::one:              return VK_BLEND_FACTOR_ONE;
        case BlendFactor::srcColor:         return VK_BLEND_FACTOR_SRC_COLOR;
        case BlendFactor::oneMinusSrcColor: return VK_BLEND_FACTOR_ONE_MINUS_SRC_COLOR;
        case BlendFactor::srcAlpha:         return VK_BLEND_FACTOR_SRC_ALPHA;
        case BlendFactor::oneMinusSrcAlpha: return VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
        case BlendFactor::dstColor:         return VK_BLEND_FACTOR_DST_COLOR;
        case BlendFactor::oneMinusDstColor: return VK_BLEND_FACTOR_ONE_MINUS_DST_COLOR;
        case BlendFactor::dstAlpha:         return VK_BLEND_FACTOR_DST_ALPHA;
        case BlendFactor::oneMinusDstAlpha: return VK_BLEND_FACTOR_ONE_MINUS_DST_ALPHA;
        default:                            return VK_BLEND_FACTOR_ONE;
    }
}

// campello_gpu::StencilOp's declared enum order does not match VkStencilOp's
// real values (VK_STENCIL_OP_KEEP=0, ZERO=1, REPLACE=2, INCREMENT_AND_CLAMP=3,
// DECREMENT_AND_CLAMP=4, INVERT=5, INCREMENT_AND_WRAP=6, DECREMENT_AND_WRAP=7)
// -- a raw static_cast silently produces the wrong operation (e.g.
// StencilOp::incrementWrap, value 4, would cast to
// VK_STENCIL_OP_DECREMENT_AND_CLAMP). Needs an explicit translation, same as
// toVkBlendFactor() above and the DirectX backend's toD3D12StencilOp().
static VkStencilOp toVkStencilOp(StencilOp op) {
    switch (op) {
        case StencilOp::keep:           return VK_STENCIL_OP_KEEP;
        case StencilOp::zero:           return VK_STENCIL_OP_ZERO;
        case StencilOp::replace:        return VK_STENCIL_OP_REPLACE;
        case StencilOp::incrementClamp: return VK_STENCIL_OP_INCREMENT_AND_CLAMP;
        case StencilOp::decrementClamp: return VK_STENCIL_OP_DECREMENT_AND_CLAMP;
        case StencilOp::invert:         return VK_STENCIL_OP_INVERT;
        case StencilOp::incrementWrap:  return VK_STENCIL_OP_INCREMENT_AND_WRAP;
        case StencilOp::decrementWrap:  return VK_STENCIL_OP_DECREMENT_AND_WRAP;
        default:                        return VK_STENCIL_OP_KEEP;
    }
}

// RenderPipelineDescriptor::sampleCount only documents 1/4 (WebGPU's own
// convention) as supported; map anything else to 1 rather than passing an
// arbitrary uint32_t straight through as a VkSampleCountFlagBits bitmask.
static VkSampleCountFlagBits toVkSampleCount(uint32_t count) {
    switch (count) {
        case 2:  return VK_SAMPLE_COUNT_2_BIT;
        case 4:  return VK_SAMPLE_COUNT_4_BIT;
        case 8:  return VK_SAMPLE_COUNT_8_BIT;
        case 16: return VK_SAMPLE_COUNT_16_BIT;
        default: return VK_SAMPLE_COUNT_1_BIT;
    }
}

namespace {
// A failed queue submission drops the frame's work. Most often the device is
// lost (VK_ERROR_DEVICE_LOST: a GPU fault or hang earlier); every later
// submission fails the same way, so it's reported once, not every frame.
void reportSubmitFailure(VkResult result) {
    static std::atomic<int> reported{0};
    if (reported.exchange(1) == 0) {
        LOG_ERROR("vkQueueSubmit failed (VkResult %d%s); this and later GPU work is dropped", (int)result,
                  result == VK_ERROR_DEVICE_LOST ? ", device lost" : "");
    }
}
}  // namespace

namespace {
// VkSpecializationInfo for a stage's ShaderConstants (4 bytes each: bools as
// VkBool32). Kept alive until the pipeline is created.
struct Specialization {
    std::vector<VkSpecializationMapEntry> entries;
    std::vector<uint32_t> data;
    VkSpecializationInfo info{};

    const VkSpecializationInfo* fill(const std::vector<ShaderConstant>& constants) {
        if (constants.empty()) return nullptr;
        entries.clear();
        data.clear();
        for (const auto& c : constants) {
            uint32_t word = 0;
            switch (c.type) {
                case ShaderConstantType::boolean: word = c.value != 0.0 ? VK_TRUE : VK_FALSE; break;
                case ShaderConstantType::int32: {
                    const int32_t v = static_cast<int32_t>(c.value);
                    std::memcpy(&word, &v, 4);
                    break;
                }
                case ShaderConstantType::uint32: word = static_cast<uint32_t>(c.value); break;
                case ShaderConstantType::float32: {
                    const float v = static_cast<float>(c.value);
                    std::memcpy(&word, &v, 4);
                    break;
                }
            }
            entries.push_back({c.id, static_cast<uint32_t>(data.size() * 4), 4});
            data.push_back(word);
        }
        info.mapEntryCount = static_cast<uint32_t>(entries.size());
        info.pMapEntries = entries.data();
        info.dataSize = data.size() * 4;
        info.pData = data.data();
        return &info;
    }
};
}  // namespace

std::shared_ptr<RenderPipeline> Device::createRenderPipeline(const RenderPipelineDescriptor &descriptor) {
    detail::WaitScope wait("Device::createRenderPipeline");  // for the shader compiler

    auto deviceData = (DeviceData *)this->native;

    if (descriptor.vertex.module == nullptr) {
        return nullptr;
    }

    std::vector<VkPipelineShaderStageCreateInfo> shaderStages;

    VkPipelineShaderStageCreateInfo vertexShaderStageInfo;
    vertexShaderStageInfo.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    vertexShaderStageInfo.pNext = nullptr;
    vertexShaderStageInfo.flags = 0;
    vertexShaderStageInfo.stage = VK_SHADER_STAGE_VERTEX_BIT;
    vertexShaderStageInfo.module = ((ShaderModuleHandle *)descriptor.vertex.module->native)->shaderModule;
    vertexShaderStageInfo.pName = descriptor.vertex.entryPoint.c_str();
    Specialization vertexSpecialization, fragmentSpecialization;
    vertexShaderStageInfo.pSpecializationInfo = vertexSpecialization.fill(descriptor.vertex.constants);
    shaderStages.push_back(vertexShaderStageInfo);

    if (descriptor.fragment.has_value()) {
        VkPipelineShaderStageCreateInfo fragmentShaderStageInfo;
        fragmentShaderStageInfo.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        fragmentShaderStageInfo.pNext = nullptr;
        fragmentShaderStageInfo.flags = 0;
        fragmentShaderStageInfo.stage = VK_SHADER_STAGE_FRAGMENT_BIT;
        fragmentShaderStageInfo.module = ((ShaderModuleHandle *)descriptor.fragment.value().module->native)->shaderModule;
        fragmentShaderStageInfo.pName = descriptor.fragment.value().entryPoint.c_str();
        fragmentShaderStageInfo.pSpecializationInfo = fragmentSpecialization.fill(descriptor.fragment.value().constants);
        shaderStages.push_back(fragmentShaderStageInfo);
    }

    std::vector<VkDynamicState> dynamicStates = {
            VK_DYNAMIC_STATE_VIEWPORT,
            VK_DYNAMIC_STATE_SCISSOR,
            // Unused (a no-op) for pipelines with no depthStencil/stencil
            // test, but required for RenderPassEncoder::setStencilReference()
            // to be valid to record at all against a pipeline that *does*
            // have one -- front/back.reference below is otherwise baked
            // into the pipeline as a static 0.
            VK_DYNAMIC_STATE_STENCIL_REFERENCE
    };

    VkPipelineDynamicStateCreateInfo dynamicState{};
    dynamicState.sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO;
    dynamicState.pNext = nullptr;
    dynamicState.flags = 0;
    dynamicState.dynamicStateCount = dynamicStates.size();
    dynamicState.pDynamicStates = dynamicStates.data();

    // Component type + count + normalized -> VkFormat. 8/16-bit vec3 use the
    // 4-component format (glTF pads them to 4 bytes; 3-component 8/16-bit
    // vertex formats are optional in Vulkan); the shader reads .xyz.
    auto vertexAttrFormat = [](ComponentType ct, AccessorType at, bool normalized) -> VkFormat {
        int n = 3;
        switch (at) {
            case AccessorType::acScalar: n = 1; break;
            case AccessorType::acVec2:   n = 2; break;
            case AccessorType::acVec3:   n = 3; break;
            case AccessorType::acVec4:   n = 4; break;
            default:                     return VK_FORMAT_R32G32B32_SFLOAT;  // matrices: not a vertex format
        }
        const auto pick = [n](VkFormat f1, VkFormat f2, VkFormat f3, VkFormat f4) {
            return n == 1 ? f1 : n == 2 ? f2 : n == 3 ? f3 : f4;
        };
        switch (ct) {
            case ComponentType::ctFloat:
                return pick(VK_FORMAT_R32_SFLOAT, VK_FORMAT_R32G32_SFLOAT, VK_FORMAT_R32G32B32_SFLOAT, VK_FORMAT_R32G32B32A32_SFLOAT);
            case ComponentType::ctUnsignedInt:
                return pick(VK_FORMAT_R32_UINT, VK_FORMAT_R32G32_UINT, VK_FORMAT_R32G32B32_UINT, VK_FORMAT_R32G32B32A32_UINT);
            case ComponentType::ctShort:
                return normalized
                    ? pick(VK_FORMAT_R16_SNORM, VK_FORMAT_R16G16_SNORM, VK_FORMAT_R16G16B16A16_SNORM, VK_FORMAT_R16G16B16A16_SNORM)
                    : pick(VK_FORMAT_R16_SINT, VK_FORMAT_R16G16_SINT, VK_FORMAT_R16G16B16A16_SINT, VK_FORMAT_R16G16B16A16_SINT);
            case ComponentType::ctUnsignedShort:
                return normalized
                    ? pick(VK_FORMAT_R16_UNORM, VK_FORMAT_R16G16_UNORM, VK_FORMAT_R16G16B16A16_UNORM, VK_FORMAT_R16G16B16A16_UNORM)
                    : pick(VK_FORMAT_R16_UINT, VK_FORMAT_R16G16_UINT, VK_FORMAT_R16G16B16A16_UINT, VK_FORMAT_R16G16B16A16_UINT);
            case ComponentType::ctByte:
                return normalized
                    ? pick(VK_FORMAT_R8_SNORM, VK_FORMAT_R8G8_SNORM, VK_FORMAT_R8G8B8A8_SNORM, VK_FORMAT_R8G8B8A8_SNORM)
                    : pick(VK_FORMAT_R8_SINT, VK_FORMAT_R8G8_SINT, VK_FORMAT_R8G8B8A8_SINT, VK_FORMAT_R8G8B8A8_SINT);
            case ComponentType::ctUnsignedByte:
                return normalized
                    ? pick(VK_FORMAT_R8_UNORM, VK_FORMAT_R8G8_UNORM, VK_FORMAT_R8G8B8A8_UNORM, VK_FORMAT_R8G8B8A8_UNORM)
                    : pick(VK_FORMAT_R8_UINT, VK_FORMAT_R8G8_UINT, VK_FORMAT_R8G8B8A8_UINT, VK_FORMAT_R8G8B8A8_UINT);
        }
        return VK_FORMAT_R32G32B32_SFLOAT;
    };

    std::vector<VkVertexInputBindingDescription>   vkBindings;
    std::vector<VkVertexInputAttributeDescription> vkAttributes;
    for (uint32_t slot = 0; slot < descriptor.vertex.buffers.size(); ++slot) {
        const auto& layout = descriptor.vertex.buffers[slot];
        VkVertexInputBindingDescription bd{};
        bd.binding   = slot;
        bd.stride    = static_cast<uint32_t>(layout.arrayStride);
        bd.inputRate = (layout.stepMode == StepMode::instance)
                       ? VK_VERTEX_INPUT_RATE_INSTANCE
                       : VK_VERTEX_INPUT_RATE_VERTEX;
        vkBindings.push_back(bd);

        for (const auto& attr : layout.attributes) {
            VkVertexInputAttributeDescription ad{};
            ad.location = attr.shaderLocation;
            ad.binding  = slot;
            ad.format   = vertexAttrFormat(attr.componentType, attr.accessorType, attr.normalized);
            ad.offset   = attr.offset;
            vkAttributes.push_back(ad);
        }
    }

    VkPipelineVertexInputStateCreateInfo vertexInputInfo{};
    vertexInputInfo.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO;
    vertexInputInfo.pNext = nullptr;
    vertexInputInfo.flags = 0;
    vertexInputInfo.vertexBindingDescriptionCount   = static_cast<uint32_t>(vkBindings.size());
    vertexInputInfo.pVertexBindingDescriptions      = vkBindings.empty()   ? nullptr : vkBindings.data();
    vertexInputInfo.vertexAttributeDescriptionCount = static_cast<uint32_t>(vkAttributes.size());
    vertexInputInfo.pVertexAttributeDescriptions    = vkAttributes.empty() ? nullptr : vkAttributes.data();

    VkPipelineInputAssemblyStateCreateInfo inputAssembly{};
    inputAssembly.sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO;
    inputAssembly.pNext = nullptr;
    inputAssembly.flags = 0;
    VkPrimitiveTopology topology;
    switch (descriptor.topology) {
        case PrimitiveTopology::lineList:
            topology = VK_PRIMITIVE_TOPOLOGY_LINE_LIST;
            break;
        case PrimitiveTopology::lineStrip:
            topology = VK_PRIMITIVE_TOPOLOGY_LINE_STRIP;
            break;
        case PrimitiveTopology::pointList:
            topology = VK_PRIMITIVE_TOPOLOGY_POINT_LIST;
            break;
        case PrimitiveTopology::triangleList:
            topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
            break;
        case PrimitiveTopology::triangleStrip:
            topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP;
            break;
    }
    inputAssembly.topology = topology;
    inputAssembly.primitiveRestartEnable = false;

    VkPipelineViewportStateCreateInfo viewportState{};
    viewportState.sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO;
    viewportState.pNext = nullptr;
    viewportState.flags = 0;
    viewportState.viewportCount = 1;
    viewportState.scissorCount = 1;

    VkPipelineRasterizationStateCreateInfo rasterizer{};
    rasterizer.sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO;
    rasterizer.pNext = nullptr;
    rasterizer.flags = 0;
    rasterizer.depthClampEnable = false;
    rasterizer.rasterizerDiscardEnable = false;
    rasterizer.polygonMode = VK_POLYGON_MODE_FILL;
    VkCullModeFlagBits cullMode;
    switch (descriptor.cullMode) {
        case CullMode::none:
            cullMode = VK_CULL_MODE_NONE;
            break;
        case CullMode::front:
            cullMode = VK_CULL_MODE_FRONT_BIT;
            break;
        case CullMode::back:
            cullMode = VK_CULL_MODE_BACK_BIT;
            break;
    }
    rasterizer.cullMode = cullMode;
    VkFrontFace frontFace;
    switch (descriptor.frontFace) {
        case FrontFace::cw:
            frontFace = VK_FRONT_FACE_CLOCKWISE;
            break;
        case FrontFace::ccw:
            frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE;
            break;
    }
    rasterizer.frontFace = frontFace;
    rasterizer.depthBiasEnable = false;
    rasterizer.depthBiasSlopeFactor = 1.0;
    rasterizer.lineWidth = 1.0;

    VkPipelineMultisampleStateCreateInfo multisampling{};
    multisampling.sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO;
    multisampling.pNext = nullptr;
    multisampling.flags = 0;
    multisampling.rasterizationSamples = toVkSampleCount(descriptor.sampleCount);
    multisampling.sampleShadingEnable = false;

    VkPipelineDepthStencilStateCreateInfo depthStencil{};
    depthStencil.sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO;
    if (descriptor.depthStencil.has_value()) {
        const auto &ds = *descriptor.depthStencil;
        depthStencil.depthTestEnable       = VK_TRUE;
        depthStencil.depthWriteEnable      = ds.depthWriteEnabled ? VK_TRUE : VK_FALSE;
        depthStencil.depthCompareOp        = static_cast<VkCompareOp>(ds.depthCompare);
        depthStencil.depthBoundsTestEnable = VK_FALSE;
        depthStencil.stencilTestEnable     = (ds.stencilFront.has_value() || ds.stencilBack.has_value()) ? VK_TRUE : VK_FALSE;
        if (ds.stencilFront.has_value()) {
            const auto &sf = *ds.stencilFront;
            depthStencil.front.compareOp  = static_cast<VkCompareOp>(sf.compare);
            depthStencil.front.failOp     = toVkStencilOp(sf.failOp);
            depthStencil.front.passOp     = toVkStencilOp(sf.passOp);
            depthStencil.front.depthFailOp = toVkStencilOp(sf.depthFailOp);
            depthStencil.front.compareMask = ds.stencilReadMask;
            depthStencil.front.writeMask   = ds.stencilWriteMask;
            depthStencil.front.reference   = 0;
        }
        if (ds.stencilBack.has_value()) {
            const auto &sb = *ds.stencilBack;
            depthStencil.back.compareOp   = static_cast<VkCompareOp>(sb.compare);
            depthStencil.back.failOp      = toVkStencilOp(sb.failOp);
            depthStencil.back.passOp      = toVkStencilOp(sb.passOp);
            depthStencil.back.depthFailOp  = toVkStencilOp(sb.depthFailOp);
            depthStencil.back.compareMask  = ds.stencilReadMask;
            depthStencil.back.writeMask    = ds.stencilWriteMask;
            depthStencil.back.reference    = 0;
        }
        depthStencil.minDepthBounds = 0.0f;
        depthStencil.maxDepthBounds = 1.0f;
    }

    std::vector<VkPipelineColorBlendAttachmentState> colorBlendAttachments;
    if (descriptor.fragment.has_value()) {
        for (const auto& cs : descriptor.fragment->targets) {
            VkPipelineColorBlendAttachmentState att = {};
            att.colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT |
                                 VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT;
            if (cs.blend) {
                att.blendEnable         = VK_TRUE;
                att.srcColorBlendFactor = toVkBlendFactor(cs.blend->color.srcFactor);
                att.dstColorBlendFactor = toVkBlendFactor(cs.blend->color.dstFactor);
                att.colorBlendOp        = toVkBlendOp(cs.blend->color.operation);
                att.srcAlphaBlendFactor = toVkBlendFactor(cs.blend->alpha.srcFactor);
                att.dstAlphaBlendFactor = toVkBlendFactor(cs.blend->alpha.dstFactor);
                att.alphaBlendOp        = toVkBlendOp(cs.blend->alpha.operation);
            } else {
                att.blendEnable = VK_FALSE;
            }
            colorBlendAttachments.push_back(att);
        }
    }
    if (colorBlendAttachments.empty()) {
        VkPipelineColorBlendAttachmentState att = {};
        att.colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT |
                             VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT;
        att.blendEnable = VK_FALSE;
        colorBlendAttachments.push_back(att);
    }

    VkPipelineColorBlendStateCreateInfo colorBlending = {};
    colorBlending.sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO;
    colorBlending.pNext = nullptr;
    // Advanced operations: premultiplied colours, uncorrelated overlap (the
    // W3C formulas). Both operations the same, one target (see BlendOperation).
    const bool advancedBlend = usesAdvancedBlendOperation(descriptor.fragment);
    VkPipelineColorBlendAdvancedStateCreateInfoEXT advancedBlendState{};
    advancedBlendState.sType            = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_ADVANCED_STATE_CREATE_INFO_EXT;
    advancedBlendState.srcPremultiplied = VK_TRUE;
    advancedBlendState.dstPremultiplied = VK_TRUE;
    advancedBlendState.blendOverlap     = VK_BLEND_OVERLAP_UNCORRELATED_EXT;
    if (advancedBlend) {
        const auto &t = descriptor.fragment->targets;
        if (!deviceData->advancedBlendEnabled || t.size() != 1 ||
            t[0].blend->color.operation != t[0].blend->alpha.operation)
            return nullptr;
        colorBlending.pNext = &advancedBlendState;
    }
    colorBlending.flags = 0;
    colorBlending.logicOpEnable = false;
    colorBlending.logicOp = VK_LOGIC_OP_COPY;
    colorBlending.attachmentCount = static_cast<uint32_t>(colorBlendAttachments.size());
    colorBlending.pAttachments = colorBlendAttachments.data();
    colorBlending.blendConstants[0] = 0.0f;
    colorBlending.blendConstants[1] = 0.0f;
    colorBlending.blendConstants[2] = 0.0f;
    colorBlending.blendConstants[3] = 0.0f;

    // Use the caller-supplied pipeline layout if provided, otherwise create an empty one.
    VkPipelineLayout pipelineLayout = VK_NULL_HANDLE;
    bool ownsPipelineLayout = false;
    if (descriptor.layout) {
        pipelineLayout = ((PipelineLayoutHandle *)descriptor.layout->native)->layout;
    } else {
        VkPipelineLayoutCreateInfo pipelineLayoutInfo = {};
        pipelineLayoutInfo.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
        pipelineLayoutInfo.setLayoutCount = 0;
        pipelineLayoutInfo.pushConstantRangeCount = 0;
        if (vkCreatePipelineLayout(deviceData->device, &pipelineLayoutInfo, nullptr, &pipelineLayout) != VK_SUCCESS) {
            return nullptr;
        }
        ownsPipelineLayout = true;
    }

    VkFormat depthAttachmentFormat   = VK_FORMAT_UNDEFINED;
    VkFormat stencilAttachmentFormat = VK_FORMAT_UNDEFINED;
    if (descriptor.depthStencil.has_value()) {
        VkFormat dsFormat = pixelFormatToNative(descriptor.depthStencil->format);
        if (dsFormat == VK_FORMAT_D16_UNORM || dsFormat == VK_FORMAT_D32_SFLOAT) {
            depthAttachmentFormat = dsFormat;
        } else if (dsFormat == VK_FORMAT_S8_UINT) {
            stencilAttachmentFormat = dsFormat;
        } else {
            // Combined depth+stencil (D24_UNORM_S8, D32_SFLOAT_S8, etc.)
            depthAttachmentFormat   = dsFormat;
            stencilAttachmentFormat = dsFormat;
        }
    }

    // Prefer the caller-specified color target format (FragmentDescriptor::targets[0])
    // over the device's swapchain surface format. The pipeline may target an offscreen
    // texture with a different format than the swapchain, and for a headless device
    // (no window surface at all, e.g. Device::createDefaultDevice(nullptr)) surfaceFormat
    // is never populated — its .format stays VK_FORMAT_UNDEFINED (see its assignment
    // above and the explicit VK_FORMAT_UNDEFINED check elsewhere in this file). Feeding
    // that into VkPipelineRenderingCreateInfo::pColorAttachmentFormats crashes the Intel
    // Mesa ANV driver inside vkCreateGraphicsPipelines rather than failing validation.
    VkFormat colorAttachmentFormat = deviceData->surfaceFormat.format;
    if (descriptor.fragment.has_value() && !descriptor.fragment->targets.empty()) {
        colorAttachmentFormat = pixelFormatToNative(descriptor.fragment->targets[0].format);
    }
    // Every target's format (multiple render targets): the first one above,
    // then targets 1..N-1.
    std::vector<VkFormat> colorAttachmentFormats{colorAttachmentFormat};
    std::vector<VkFormat> extraColorFormats;
    if (descriptor.fragment.has_value()) {
        for (size_t t = 1; t < descriptor.fragment->targets.size(); t++) {
            extraColorFormats.push_back(pixelFormatToNative(descriptor.fragment->targets[t].format));
            colorAttachmentFormats.push_back(extraColorFormats.back());
        }
    }

    VkPipelineRenderingCreateInfo pipelineRenderingCreateInfo = {};
    VkRenderPass compatibleRenderPass = VK_NULL_HANDLE;

    if (deviceData->hasDynamicRendering) {
        pipelineRenderingCreateInfo.sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO;
        pipelineRenderingCreateInfo.pNext = nullptr;
        pipelineRenderingCreateInfo.colorAttachmentCount = (uint32_t)colorAttachmentFormats.size();
        pipelineRenderingCreateInfo.pColorAttachmentFormats = colorAttachmentFormats.data();
        pipelineRenderingCreateInfo.depthAttachmentFormat   = depthAttachmentFormat;
        pipelineRenderingCreateInfo.stencilAttachmentFormat = stencilAttachmentFormat;
    } else {
        // Traditional render pass path: build a compatible render pass for pipeline creation.
        // The pipeline is compatible with any render pass sharing the same attachment
        // formats/sample counts/resolve structure -- descriptor.sampleCount and a resolve
        // attachment (whenever sampleCount > 1; every multisampled pipeline in this codebase
        // is used with a resolve target, and the resolve format always matches the color
        // format) must mirror what beginRenderPass() will actually build at draw time
        // (see its identical buildRenderPass() call), or this pipeline is incompatible with
        // the real render pass -- undefined at best, a driver-dependent black/blank result
        // at worst (observed on an Adreno 618 device before this fix).
        VkFormat resolveFormat = (descriptor.sampleCount > 1) ? colorAttachmentFormat : VK_FORMAT_UNDEFINED;
        compatibleRenderPass = buildRenderPass(deviceData->device,
                                               colorAttachmentFormat,
                                               depthAttachmentFormat,
                                               VK_ATTACHMENT_LOAD_OP_CLEAR,
                                               VK_IMAGE_LAYOUT_PRESENT_SRC_KHR,
                                               descriptor.sampleCount,
                                               resolveFormat,
                                               extraColorFormats,
                                               {},
                                               deviceData->advancedBlendBarrier);
    }

    VkGraphicsPipelineCreateInfo pipelineInfo = {};
    pipelineInfo.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO;
    pipelineInfo.pNext = deviceData->hasDynamicRendering ? &pipelineRenderingCreateInfo : nullptr;
    pipelineInfo.stageCount = static_cast<uint32_t>(shaderStages.size()),
    pipelineInfo.pStages = shaderStages.data();
    pipelineInfo.pVertexInputState = &vertexInputInfo;
    pipelineInfo.pInputAssemblyState = &inputAssembly;
    pipelineInfo.pViewportState = &viewportState;
    pipelineInfo.pRasterizationState = &rasterizer;
    pipelineInfo.pMultisampleState = &multisampling;
    pipelineInfo.pDepthStencilState = descriptor.depthStencil.has_value() ? &depthStencil : nullptr;
    pipelineInfo.pColorBlendState = &colorBlending;
    pipelineInfo.pDynamicState = &dynamicState;
    pipelineInfo.layout = pipelineLayout;
    pipelineInfo.renderPass = compatibleRenderPass; // VK_NULL_HANDLE for dynamic rendering
    pipelineInfo.basePipelineHandle = VK_NULL_HANDLE;
    pipelineInfo.basePipelineIndex = -1;

    VkPipeline pipeline;
    VkResult createPipelineResult = vkCreateGraphicsPipelines(
        deviceData->device,
        deviceData->pipelineCache.get(),
        1,
        &pipelineInfo,
        nullptr,
        &pipeline
    );
    if (createPipelineResult != VK_SUCCESS) {
        LOG_DEBUG("[campello_gpu] vkCreateGraphicsPipelines FAILED result=%d sampleCount=%u",
                   (int)createPipelineResult, (unsigned)descriptor.sampleCount);
        if (compatibleRenderPass != VK_NULL_HANDLE)
            vkDestroyRenderPass(deviceData->device, compatibleRenderPass, nullptr);
        return nullptr;
    }
    deviceData->pipelineCache.changed();
    if (compatibleRenderPass != VK_NULL_HANDLE)
        vkDestroyRenderPass(deviceData->device, compatibleRenderPass, nullptr);

    auto toReturn = new RenderPipelineHandle();
    toReturn->owner = deviceData;
    toReturn->device              = deviceData->device;
    toReturn->pipeline            = pipeline;
    toReturn->pipelineLayout      = pipelineLayout;
    toReturn->ownsPipelineLayout  = ownsPipelineLayout;
    toReturn->layoutRef           = descriptor.layout;
    toReturn->advancedBlend       = advancedBlend;

    deviceData->renderPipelineCount++;
    return std::shared_ptr<RenderPipeline>(new RenderPipeline(toReturn));
}

std::shared_ptr<ComputePipeline> Device::createComputePipeline(const ComputePipelineDescriptor &descriptor) {
    detail::WaitScope wait("Device::createComputePipeline");  // for the shader compiler

    auto deviceData = (DeviceData *)this->native;

    if (descriptor.compute.module == nullptr) {
        return nullptr;
    }

    // Use the caller-supplied pipeline layout if provided, otherwise create an empty one.
    // Mirrors createRenderPipeline()'s handling of an optional descriptor.layout.
    VkPipelineLayout pipelineLayout = VK_NULL_HANDLE;
    bool ownsPipelineLayout = false;
    if (descriptor.layout) {
        pipelineLayout = ((PipelineLayoutHandle *)descriptor.layout->native)->layout;
    } else {
        VkPipelineLayoutCreateInfo pipelineLayoutInfo = {};
        pipelineLayoutInfo.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
        pipelineLayoutInfo.setLayoutCount = 0;
        pipelineLayoutInfo.pushConstantRangeCount = 0;
        if (vkCreatePipelineLayout(deviceData->device, &pipelineLayoutInfo, nullptr, &pipelineLayout) != VK_SUCCESS) {
            return nullptr;
        }
        ownsPipelineLayout = true;
    }

    VkComputePipelineCreateInfo info;
    info.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
    info.pNext = nullptr;
    info.flags = 0;
    info.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    info.stage.pNext = nullptr;
    info.stage.flags = 0;
    info.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    info.stage.module = ((ShaderModuleHandle *)descriptor.compute.module->native)->shaderModule;
    info.stage.pName = descriptor.compute.entryPoint.c_str();
    info.stage.pSpecializationInfo = nullptr;
    info.layout = pipelineLayout;
    info.basePipelineHandle = VK_NULL_HANDLE;
    info.basePipelineIndex = -1;

    VkPipeline pipeline;
    if (vkCreateComputePipelines(
        deviceData->device,
        deviceData->pipelineCache.get(),
        1,
        &info,
        nullptr,
        &pipeline
    ) != VK_SUCCESS) {
        if (ownsPipelineLayout) {
            vkDestroyPipelineLayout(deviceData->device, pipelineLayout, nullptr);
        }
        return nullptr;
    }

    deviceData->pipelineCache.changed();
    auto toReturn = new ComputePipelineHandle();
    toReturn->owner = deviceData;
    toReturn->device             = deviceData->device;
    toReturn->pipeline           = pipeline;
    toReturn->pipelineLayout     = pipelineLayout;
    toReturn->ownsPipelineLayout = ownsPipelineLayout;
    toReturn->layoutRef          = descriptor.layout;

    deviceData->computePipelineCount++;
    auto computePipeline = std::shared_ptr<ComputePipeline>(new ComputePipeline(toReturn));
    computePipeline->declaredSize = descriptor.compute.workgroupSize;
    return computePipeline;
}

std::shared_ptr<CommandEncoder> Device::createCommandEncoder() {
    return newCommandEncoder(true);
}

std::shared_ptr<CommandEncoder> Device::tryCreateCommandEncoder() {
    return newCommandEncoder(false);
}

size_t Device::processEvents() {
    auto deviceData = (DeviceData *)this->native;
    {
        // Uploads that no submit() followed. Not if another thread is
        // submitting: it takes them along.
        std::unique_lock<std::mutex> lock(deviceData->gpu_mutex, std::try_to_lock);
        if (lock) deviceData->transfers.flush();
    }
    if (deviceData->hasCopyQueue()) {
        {
            std::lock_guard<std::mutex> lock(deviceData->copyMutex);
            deviceData->copyTransfers.flush();
        }
        deviceData->copyTransfers.collect();
    }
    const size_t delivered = deviceData->events.process();
    deviceData->transfers.collect();
    deviceData->pipelineCache.tick();
    return delivered;
}

std::shared_ptr<CommandEncoder> Device::newCommandEncoder(bool mayWait) {

    auto deviceData = (DeviceData *)this->native;

    const bool ownsWindow = deviceData->ownsWindow;
    if (ownsWindow && !deviceData->frameLock.acquire(mayWait, DeviceData::kWaitTimeoutNs)) {
        return nullptr;  // another thread held it for kWaitTimeoutNs: skip this frame
    }
    if (deviceData->swapchainOutOfDate) {
        const uint64_t last = deviceData->transfers.lastSubmitted();
        if (!mayWait && !deviceData->transfers.isDone(last)) {
            deviceData->frameLock.release();
            return nullptr;
        }
        deviceData->transfers.waitFor(last, "Device::createCommandEncoder");
        auto lock = deviceData->lockQueues();
        deviceData->swapchainOutOfDate = false;
        recreateSwapchain(deviceData);
    }

    auto lane = deviceData->laneOfThisThread();
    const uint32_t slot = deviceData->beginFrameRing(*lane, mayWait);
    // Timed out waiting for the GPU: skip this frame. The caller tries again
    // on the next refresh instead of hanging.
    auto commands = slot != DeviceData::kInvalidSlot ? deviceData->recycler->commands() : nullptr;
    if (!commands) {
        if (ownsWindow) deviceData->frameLock.release();
        return nullptr;
    }
    deviceData->transfers.collect();
    deviceData->pipelineCache.tick();
    const uint64_t recording = deviceData->transfers.beginRecording();
    {
        std::lock_guard<std::mutex> lock(lane->mutex);
        ++lane->recordings;
    }

    auto toReturn = new CommandEncoderHandle();
    toReturn->device                    = deviceData->device;
    toReturn->commandBuffer             = commands->buffer;
    toReturn->commands                  = std::move(commands);
    toReturn->imageExtent               = deviceData->imageExtent;
    toReturn->swapchain                 = deviceData->swapchain;
    toReturn->graphicsQueue             = deviceData->graphicsQueue;
    toReturn->imageAvailableSemaphore   = lane->slots[slot].imageAvailable;
    // renderFinishedSemaphore is intentionally left unset here: it's now
    // indexed by swapchain image, not frame-ring slot, and the image index
    // isn't known until acquire (in beginRenderPass()) — see its doc
    // comment in common.hpp. Device::submit() reads it directly from
    // deviceData using cbHandle->currentImageIndex instead of going through
    // this (otherwise-unused) handle field.
    toReturn->lane                      = lane;
    toReturn->slot                      = slot;
    toReturn->recording                 = recording;
    toReturn->swapchainImages           = deviceData->swapchainImages;
    toReturn->swapchainImageViews       = deviceData->swapchainImageViews;
    toReturn->currentImageIndex         = 0;
    toReturn->deviceData                = deviceData;
    toReturn->holdsFrameLock            = ownsWindow;
    toReturn->physicalDevice            = deviceData->physicalDevice;
    toReturn->timestampPeriod           = 1.0f;

    return std::shared_ptr<CommandEncoder>(new CommandEncoder(toReturn));
}


VkFilter filterModeToVkFilter(FilterMode filter) {
    switch (filter) {
        case FilterMode::fmLinear:
        case FilterMode::fmLinearMipmapLinear:
        case FilterMode::fmLinearMipmapNearest:
            return VK_FILTER_LINEAR;
        default:
            return VK_FILTER_NEAREST;
    }
}

VkSamplerMipmapMode getMipmapMode(const SamplerDescriptor &descriptor) {
    if (descriptor.minFilter == FilterMode::fmLinearMipmapLinear ||
        descriptor.minFilter == FilterMode::fmNearestMipmapLinear ||
        descriptor.magFilter == FilterMode::fmNearestMipmapLinear ||
        descriptor.magFilter == FilterMode::fmLinearMipmapLinear) {
        return VK_SAMPLER_MIPMAP_MODE_LINEAR;
    }
    return VK_SAMPLER_MIPMAP_MODE_NEAREST;
}

VkSamplerAddressMode getAddressMode(WrapMode mode) {
    switch(mode) {
        case WrapMode::repeat: return VK_SAMPLER_ADDRESS_MODE_REPEAT;
        case WrapMode::clampToEdge: return VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        case WrapMode::mirrorRepeat: return VK_SAMPLER_ADDRESS_MODE_MIRRORED_REPEAT;
        default: return VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    }
}

VkCompareOp getCompareOp(CompareOp op) {
    switch (op) {
        case CompareOp::never: return VK_COMPARE_OP_NEVER;
        case CompareOp::less: return VK_COMPARE_OP_LESS;
        case CompareOp::equal: return VK_COMPARE_OP_EQUAL;
        case CompareOp::lessEqual: return VK_COMPARE_OP_LESS_OR_EQUAL;
        case CompareOp::greater: return VK_COMPARE_OP_GREATER;
        case CompareOp::notEqual: return VK_COMPARE_OP_NOT_EQUAL;
        case CompareOp::greaterEqual: return VK_COMPARE_OP_GREATER_OR_EQUAL;
        case CompareOp::always: return VK_COMPARE_OP_ALWAYS;
        default: return VK_COMPARE_OP_ALWAYS;
    }
}

std::shared_ptr<Sampler> Device::createSampler(const SamplerDescriptor &descriptor) {

    auto deviceData = (DeviceData *)this->native;

    VkSamplerCreateInfo info;
    info.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
    info.pNext = nullptr;
    info.flags = 0;
    info.magFilter = filterModeToVkFilter(descriptor.magFilter);
    info.minFilter = filterModeToVkFilter(descriptor.minFilter);
    info.mipmapMode = getMipmapMode(descriptor);
    info.addressModeU = getAddressMode(descriptor.addressModeU);
    info.addressModeV = getAddressMode(descriptor.addressModeV);
    info.addressModeW = getAddressMode(descriptor.addressModeW);
    info.mipLodBias = 0.0;
    // maxAnisotropy has no default member initializer in SamplerDescriptor
    // (see its doc comment: "Set to 1.0 to disable anisotropic filtering"),
    // so a caller that never sets it gets 0.0 from `SamplerDescriptor sd{};`.
    // Unconditionally enabling anisotropy regardless violated
    // VUID-VkSamplerCreateInfo-anisotropyEnable-01071, which requires
    // maxAnisotropy in [1.0, maxSamplerAnisotropy] whenever enabled.
    // Anisotropic filtering is a linear filter: with it on, Vulkan filters
    // even when nearest was asked for (Metal ignores it for nearest), so only
    // when both filters are linear.
    info.anisotropyEnable = descriptor.maxAnisotropy > 1.0 && info.magFilter == VK_FILTER_LINEAR &&
                            info.minFilter == VK_FILTER_LINEAR;
    info.maxAnisotropy = info.anisotropyEnable ? (float)descriptor.maxAnisotropy : 1.0f;
    info.compareEnable = false;
    if (descriptor.compare.has_value()) {
        info.compareEnable = true;
        info.compareOp = getCompareOp(descriptor.compare.value());
    }
    info.minLod = (float)descriptor.lodMinClamp;
    info.maxLod = (float)descriptor.lodMaxClamp;
    info.borderColor = VK_BORDER_COLOR_FLOAT_TRANSPARENT_BLACK;
    info.unnormalizedCoordinates = false;

    VkSampler sampler;
    if (vkCreateSampler(deviceData->device, &info, nullptr, &sampler) != VK_SUCCESS) {
        return nullptr;
    }

    auto toReturn = new SamplerHandle();
    toReturn->owner = deviceData;
    toReturn->device = deviceData->device;
    toReturn->sampler = sampler;

    deviceData->samplerCount++;
    return std::shared_ptr<Sampler>(new Sampler(toReturn));
}

std::shared_ptr<QuerySet> Device::createQuerySet(const QuerySetDescriptor &descriptor) {

    auto deviceData = (DeviceData *)this->native;

    VkQueryPoolCreateInfo info;
    info.sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO;
    info.pNext = nullptr;
    info.flags = 0;
    info.queryType = descriptor.type == QuerySetType::occlusion ? VK_QUERY_TYPE_OCCLUSION : VK_QUERY_TYPE_TIMESTAMP;
    info.queryCount = descriptor.count;
    info.pipelineStatistics = 0;

    VkQueryPool queryPool;
    if (vkCreateQueryPool(deviceData->device, &info, nullptr, &queryPool) != VK_SUCCESS) {
        return nullptr;
    }

    auto toReturn = new QuerySetHandle();
    toReturn->owner = deviceData;
    toReturn->device = deviceData->device;
    toReturn->queryPool = queryPool;

    deviceData->querySetCount++;
    return std::shared_ptr<QuerySet>(new QuerySet(toReturn));
}

std::shared_ptr<BindGroupLayout> Device::createBindGroupLayout(const BindGroupLayoutDescriptor &descriptor) {

    auto deviceData = (DeviceData *)this->native;

    std::vector<VkDescriptorSetLayoutBinding> layoutBindings(descriptor.entries.size());
    for (int a = 0; a < (int)descriptor.entries.size(); a++) {
        const auto &entry = descriptor.entries[a];
        layoutBindings[a].binding         = entry.binding;
        layoutBindings[a].descriptorCount = 1;
        layoutBindings[a].pImmutableSamplers = nullptr;

        // Map visibility bitmask to Vulkan stage flags.
        VkShaderStageFlags stageFlags = 0;
        if ((int)entry.visibility & (int)ShaderStage::vertex)       stageFlags |= VK_SHADER_STAGE_VERTEX_BIT;
        if ((int)entry.visibility & (int)ShaderStage::fragment)     stageFlags |= VK_SHADER_STAGE_FRAGMENT_BIT;
        if ((int)entry.visibility & (int)ShaderStage::compute)      stageFlags |= VK_SHADER_STAGE_COMPUTE_BIT;
        if ((int)entry.visibility & (int)ShaderStage::rayGeneration) stageFlags |= VK_SHADER_STAGE_RAYGEN_BIT_KHR;
        if ((int)entry.visibility & (int)ShaderStage::miss)          stageFlags |= VK_SHADER_STAGE_MISS_BIT_KHR;
        if ((int)entry.visibility & (int)ShaderStage::closestHit)    stageFlags |= VK_SHADER_STAGE_CLOSEST_HIT_BIT_KHR;
        if ((int)entry.visibility & (int)ShaderStage::anyHit)        stageFlags |= VK_SHADER_STAGE_ANY_HIT_BIT_KHR;
        if ((int)entry.visibility & (int)ShaderStage::intersection)  stageFlags |= VK_SHADER_STAGE_INTERSECTION_BIT_KHR;
        layoutBindings[a].stageFlags = stageFlags;

        switch (entry.type) {
            case EntryObjectType::sampler:
                layoutBindings[a].descriptorType = VK_DESCRIPTOR_TYPE_SAMPLER;
                break;
            case EntryObjectType::texture:
                layoutBindings[a].descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
                break;
            case EntryObjectType::storageTexture:
                layoutBindings[a].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
                break;
            case EntryObjectType::buffer:
                switch (entry.data.buffer.type) {
                    case EntryObjectBufferType::uniform:
                        layoutBindings[a].descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
                        break;
                    case EntryObjectBufferType::storage:
                    case EntryObjectBufferType::readOnlyStorage:
                        layoutBindings[a].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
                        break;
                }
                break;
            case EntryObjectType::accelerationStructure:
                layoutBindings[a].descriptorType = VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR;
                break;
        }
    }

    VkDescriptorSetLayoutCreateInfo info{};
    info.sType        = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    info.bindingCount = static_cast<uint32_t>(descriptor.entries.size());
    info.pBindings    = layoutBindings.data();

    VkDescriptorSetLayout layout;
    if (vkCreateDescriptorSetLayout(deviceData->device, &info, nullptr, &layout) != VK_SUCCESS) {
        return nullptr;
    }

    auto toReturn = new BindGroupLayoutHandle();
    toReturn->device = deviceData->device;
    toReturn->layout = layout;
    for (const auto &lb : layoutBindings) {
        toReturn->bindingTypes[lb.binding] = lb.descriptorType;
    }
    deviceData->bindGroupLayoutCount++;
    return std::shared_ptr<BindGroupLayout>(new BindGroupLayout(toReturn));
}

std::shared_ptr<PipelineLayout> Device::createPipelineLayout(const PipelineLayoutDescriptor &descriptor) {

    auto deviceData = (DeviceData *)this->native;

    std::vector<VkDescriptorSetLayout> layouts;
    layouts.reserve(descriptor.bindGroupLayouts.size());
    for (const auto& layout : descriptor.bindGroupLayouts) {
        if (layout) {
            auto* h = (BindGroupLayoutHandle *)layout->native;
            layouts.push_back(h->layout);
        } else {
            layouts.push_back(VK_NULL_HANDLE);
        }
    }

    std::vector<VkPushConstantRange> pushRanges;
    pushRanges.reserve(descriptor.pushConstantRanges.size());
    for (const auto& r : descriptor.pushConstantRanges) {
        VkShaderStageFlags stageFlags = 0;
        if ((int)r.stages & (int)ShaderStage::vertex)        stageFlags |= VK_SHADER_STAGE_VERTEX_BIT;
        if ((int)r.stages & (int)ShaderStage::fragment)      stageFlags |= VK_SHADER_STAGE_FRAGMENT_BIT;
        if ((int)r.stages & (int)ShaderStage::compute)       stageFlags |= VK_SHADER_STAGE_COMPUTE_BIT;
        if ((int)r.stages & (int)ShaderStage::rayGeneration) stageFlags |= VK_SHADER_STAGE_RAYGEN_BIT_KHR;
        if ((int)r.stages & (int)ShaderStage::miss)          stageFlags |= VK_SHADER_STAGE_MISS_BIT_KHR;
        if ((int)r.stages & (int)ShaderStage::closestHit)    stageFlags |= VK_SHADER_STAGE_CLOSEST_HIT_BIT_KHR;
        if ((int)r.stages & (int)ShaderStage::anyHit)        stageFlags |= VK_SHADER_STAGE_ANY_HIT_BIT_KHR;
        if ((int)r.stages & (int)ShaderStage::intersection)  stageFlags |= VK_SHADER_STAGE_INTERSECTION_BIT_KHR;

        VkPushConstantRange vr{};
        vr.stageFlags = stageFlags;
        vr.offset     = r.offset;
        vr.size       = r.size;
        pushRanges.push_back(vr);
    }

    VkPipelineLayoutCreateInfo pipelineLayoutInfo{};
    pipelineLayoutInfo.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    pipelineLayoutInfo.setLayoutCount = static_cast<uint32_t>(layouts.size());
    pipelineLayoutInfo.pSetLayouts = layouts.empty() ? nullptr : layouts.data();
    pipelineLayoutInfo.pushConstantRangeCount = static_cast<uint32_t>(pushRanges.size());
    pipelineLayoutInfo.pPushConstantRanges = pushRanges.empty() ? nullptr : pushRanges.data();

    VkPipelineLayout pipelineLayout;
    if (vkCreatePipelineLayout(deviceData->device, &pipelineLayoutInfo, nullptr, &pipelineLayout) != VK_SUCCESS) {
        return nullptr;
    }

    auto toReturn = new PipelineLayoutHandle();
    toReturn->owner = deviceData;
    toReturn->device = deviceData->device;
    toReturn->layout = pipelineLayout;

    deviceData->pipelineLayoutCount++;
    return std::shared_ptr<PipelineLayout>(new PipelineLayout(toReturn));
}

static VkDescriptorSet allocateSet(VkDevice device, VkDescriptorPool pool, VkDescriptorSetLayout layout) {
    VkDescriptorSetAllocateInfo info{};
    info.sType              = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    info.descriptorPool     = pool;
    info.descriptorSetCount = 1;
    info.pSetLayouts        = &layout;
    VkDescriptorSet set = VK_NULL_HANDLE;
    return vkAllocateDescriptorSets(device, &info, &set) == VK_SUCCESS ? set : VK_NULL_HANDLE;
}

VkDescriptorSet DeviceData::allocatePersistentSet(VkDescriptorSetLayout layout, VkDescriptorPool& pool) {
    std::lock_guard<std::mutex> lock(persistentDescriptorMutex);
    // The newest first: the others are mostly full.
    for (auto it = persistentDescriptorPools.rbegin(); it != persistentDescriptorPools.rend(); ++it) {
        pool = *it;
        if (VkDescriptorSet set = allocateSet(device, pool, layout)) return set;
    }
    // Every kind a layout may have: a set needs its descriptors of the pool,
    // or the allocation fails (Adreno allocates anyway).
    constexpr uint32_t kSets = 512, kTextures = 4096;
    const VkDescriptorPoolSize sizes[] = {
        { VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,              kTextures },
        { VK_DESCRIPTOR_TYPE_SAMPLER,                    kTextures },
        { VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,             kSets * 2 },
        { VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,             kSets * 2 },
        { VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,              kSets },
        { VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,     kSets },
        { VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR, kSets },
    };
    VkDescriptorPoolCreateInfo info{};
    info.sType         = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    info.flags         = VK_DESCRIPTOR_POOL_CREATE_FREE_DESCRIPTOR_SET_BIT;
    info.maxSets       = kSets;
    info.poolSizeCount = rayTracingEnabled ? 7 : 6;
    info.pPoolSizes    = sizes;
    if (vkCreateDescriptorPool(device, &info, nullptr, &pool) != VK_SUCCESS) return VK_NULL_HANDLE;
    persistentDescriptorPools.push_back(pool);
    return allocateSet(device, pool, layout);
}

std::shared_ptr<BindGroup> Device::createBindGroup(const BindGroupDescriptor &descriptor,
                                                   bool persistent) {
    auto deviceData = (DeviceData *)this->native;

    auto layoutHandle = (BindGroupLayoutHandle *)descriptor.layout->native;

    // persistent=true → never-reset pool; the BindGroup destructor frees the
    // set individually when its shared_ptr is dropped (see BindGroupHandle's
    // ownerPool and BindGroup::~BindGroup()).
    // persistent=false → this thread's current slot (see Lane), reclaimed
    // wholesale when the slot comes round again.
    const std::shared_ptr<Lane> lane = persistent ? nullptr : deviceData->laneForBindGroup();
    if (!persistent && !lane) {  // before the first encoder
        deviceData->laneOfThisThread();
        return createBindGroup(descriptor, persistent);
    }
    VkDescriptorPool pool = VK_NULL_HANDLE;
    VkDescriptorSet  descriptorSet = VK_NULL_HANDLE;
    if (persistent) {
        descriptorSet = deviceData->allocatePersistentSet(layoutHandle->layout, pool);
    } else {
        std::lock_guard<std::mutex> lock(lane->mutex);
        pool = lane->slots[lane->current].descriptors;
        if (pool == VK_NULL_HANDLE) return nullptr;
        descriptorSet = allocateSet(deviceData->device, pool, layoutHandle->layout);
    }
    if (descriptorSet == VK_NULL_HANDLE) return nullptr;

    std::vector<VkWriteDescriptorSet>  writes;
    std::vector<VkDescriptorBufferInfo> bufferInfos(descriptor.entries.size());
    std::vector<VkDescriptorImageInfo>  imageInfos(descriptor.entries.size());
    std::vector<VkWriteDescriptorSetAccelerationStructureKHR> asInfos(descriptor.entries.size());
    std::vector<std::weak_ptr<Texture>> storageTextures;

    for (int a = 0; a < (int)descriptor.entries.size(); a++) {
        const auto &entry = descriptor.entries[a];

        // Skip entries whose resource kind doesn't match what the layout
        // declared for this binding — see BindGroupLayoutHandle::bindingTypes'
        // doc comment for why this legitimately happens (a binding number
        // deliberately reused for two different resource kinds, valid on
        // Metal's separate argument-index spaces, invalid on Vulkan's single
        // per-binding-type descriptor set). Writing it anyway either corrupts
        // the OTHER (correct) entry for the same binding — vkUpdateDescriptorSets
        // applies writes in order, so whichever conflicting entry comes later
        // in `descriptor.entries` silently wins — or fails validation outright
        // (VUID-VkWriteDescriptorSet-descriptorType-00319/00330) since Vulkan,
        // unlike Metal, requires the write's descriptorType to match the
        // layout's declared type for dstBinding.
        auto typeIt = layoutHandle->bindingTypes.find(entry.binding);
        if (typeIt == layoutHandle->bindingTypes.end()) continue;
        VkDescriptorType expectedType = typeIt->second;
        bool typeMatches =
            (std::holds_alternative<BufferBinding>(entry.resource) &&
             (expectedType == VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER ||
              expectedType == VK_DESCRIPTOR_TYPE_STORAGE_BUFFER)) ||
            (std::holds_alternative<std::shared_ptr<Texture>>(entry.resource) &&
             (expectedType == VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE ||
              expectedType == VK_DESCRIPTOR_TYPE_STORAGE_IMAGE)) ||
            (std::holds_alternative<std::shared_ptr<Sampler>>(entry.resource) &&
             expectedType == VK_DESCRIPTOR_TYPE_SAMPLER) ||
            (std::holds_alternative<std::shared_ptr<AccelerationStructure>>(entry.resource) &&
             expectedType == VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR);
        if (!typeMatches) continue;

        VkWriteDescriptorSet write{};
        write.sType           = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        write.dstSet          = descriptorSet;
        write.dstBinding      = entry.binding;
        write.dstArrayElement = 0;
        write.descriptorCount = 1;

        if (std::holds_alternative<BufferBinding>(entry.resource)) {
            const auto &bb     = std::get<BufferBinding>(entry.resource);
            auto bufHandle     = (VulkanBufferHandle *)bb.buffer->native;
            bufferInfos[a].buffer = bufHandle->buffer;
            bufferInfos[a].offset = bb.offset;
            bufferInfos[a].range  = bb.size;
            // The layout's type: a storage binding written as a uniform one
            // is invalid (VUID-VkWriteDescriptorSet-descriptorType-00319), and
            // Adreno then left the binding empty, so compute shaders read and
            // wrote nothing.
            write.descriptorType  = expectedType;
            write.pBufferInfo     = &bufferInfos[a];
            writes.push_back(write);
        } else if (std::holds_alternative<std::shared_ptr<Texture>>(entry.resource)) {
            const auto &tex  = std::get<std::shared_ptr<Texture>>(entry.resource);
            auto texHandle   = (TextureHandle *)tex->native;
            // A storage image is used in GENERAL: a compute pass moves it
            // there and back (ComputePassEncoder::setBindGroup()/end()).
            const bool storage = expectedType == VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
            if (storage) storageTextures.push_back(tex);
            imageInfos[a].imageView   = texHandle->defaultView;
            imageInfos[a].imageLayout = storage ? VK_IMAGE_LAYOUT_GENERAL : VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
            imageInfos[a].sampler     = VK_NULL_HANDLE;
            write.descriptorType      = expectedType;
            write.pImageInfo          = &imageInfos[a];
            writes.push_back(write);
        } else if (std::holds_alternative<std::shared_ptr<Sampler>>(entry.resource)) {
            const auto &samp = std::get<std::shared_ptr<Sampler>>(entry.resource);
            auto sampHandle  = (SamplerHandle *)samp->native;
            imageInfos[a].sampler     = sampHandle->sampler;
            imageInfos[a].imageView   = VK_NULL_HANDLE;
            imageInfos[a].imageLayout = VK_IMAGE_LAYOUT_UNDEFINED;
            write.descriptorType      = VK_DESCRIPTOR_TYPE_SAMPLER;
            write.pImageInfo          = &imageInfos[a];
            writes.push_back(write);
        } else if (std::holds_alternative<std::shared_ptr<AccelerationStructure>>(entry.resource)) {
            const auto &as   = std::get<std::shared_ptr<AccelerationStructure>>(entry.resource);
            auto asHandle    = (AccelerationStructureHandle *)as->native;
            asInfos[a].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET_ACCELERATION_STRUCTURE_KHR;
            asInfos[a].pNext = nullptr;
            asInfos[a].accelerationStructureCount = 1;
            asInfos[a].pAccelerationStructures    = &asHandle->accelerationStructure;
            write.descriptorType = VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR;
            write.pNext          = &asInfos[a];
            writes.push_back(write);
        }
    }

    if (!writes.empty()) {
        vkUpdateDescriptorSets(deviceData->device,
                               static_cast<uint32_t>(writes.size()),
                               writes.data(), 0, nullptr);
    }

    auto toReturn = new BindGroupHandle();
    toReturn->descriptorSet = descriptorSet;
    toReturn->storageTextures = std::move(storageTextures);
    if (persistent) {
        toReturn->owner     = deviceData;
        toReturn->ownerPool = pool;
    }
    deviceData->bindGroupCount++;
    return std::shared_ptr<BindGroup>(new BindGroup(toReturn));
}

// Rebuilds the swapchain, image views, and extent after a window resize.
// Called when vkAcquireNextImageKHR or vkQueuePresentKHR returns OUT_OF_DATE / SUBOPTIMAL.
void systems::leal::campello_gpu::recreateSwapchain(DeviceData *deviceData) {
    if (deviceData->surface == VK_NULL_HANDLE) return;

    vkDeviceWaitIdle(deviceData->device);

    // Destroy old traditional render pass objects (framebuffers reference image views).
    for (auto fb : deviceData->swapchainFramebuffers)
        vkDestroyFramebuffer(deviceData->device, fb, nullptr);
    deviceData->swapchainFramebuffers.clear();

    // Destroy old image views.
    for (auto iv : deviceData->swapchainImageViews)
        vkDestroyImageView(deviceData->device, iv, nullptr);
    deviceData->swapchainImageViews.clear();

    // Re-query surface capabilities for the new window size.
    VkSurfaceCapabilitiesKHR caps{};
    if (vkGetPhysicalDeviceSurfaceCapabilitiesKHR(deviceData->physicalDevice,
                                                   deviceData->surface, &caps) != VK_SUCCESS) {
        return;
    }

    VkExtent2D newExtent = caps.currentExtent;
    if (newExtent.width == UINT32_MAX) {
        // Wayland: compositor always reports currentExtent = UINT32_MAX.
        // Use the last successfully negotiated extent and clamp to the
        // allowed range. This mirrors the handling in the initial swapchain
        // creation path.
        newExtent = deviceData->imageExtent;
        newExtent.width  = std::max(caps.minImageExtent.width,
                           std::min(caps.maxImageExtent.width,  newExtent.width));
        newExtent.height = std::max(caps.minImageExtent.height,
                           std::min(caps.maxImageExtent.height, newExtent.height));
    }

    VkSwapchainCreateInfoKHR sci{};
    sci.sType            = VK_STRUCTURE_TYPE_SWAPCHAIN_CREATE_INFO_KHR;
    sci.surface          = deviceData->surface;
    {
        uint32_t count = std::max(caps.minImageCount, 3u);
        if (caps.maxImageCount > 0) count = std::min(count, caps.maxImageCount);
        sci.minImageCount = count;
    }
    sci.imageFormat      = deviceData->surfaceFormat.format;
    sci.imageColorSpace  = deviceData->surfaceFormat.colorSpace;
    sci.imageExtent      = newExtent;
    sci.imageArrayLayers = 1;
    sci.imageUsage       = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
    sci.imageSharingMode = VK_SHARING_MODE_EXCLUSIVE;
    // See the identical reasoning at the initial swapchain creation site —
    // this renderer never pre-rotates its content, so the swapchain must
    // always request IDENTITY (falling back to currentTransform only if
    // the surface genuinely doesn't support IDENTITY) or a rotated/resized
    // device shows sideways/misaligned content after recreation too.
    sci.preTransform =
        (caps.supportedTransforms & VK_SURFACE_TRANSFORM_IDENTITY_BIT_KHR)
            ? VK_SURFACE_TRANSFORM_IDENTITY_BIT_KHR
            : caps.currentTransform;
    {
        const VkCompositeAlphaFlagBitsKHR preferred[] = {
            VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR,
            VK_COMPOSITE_ALPHA_INHERIT_BIT_KHR,
            VK_COMPOSITE_ALPHA_PRE_MULTIPLIED_BIT_KHR,
            VK_COMPOSITE_ALPHA_POST_MULTIPLIED_BIT_KHR,
        };
        sci.compositeAlpha = preferred[0];
        for (auto flag : preferred) {
            if (caps.supportedCompositeAlpha & flag) { sci.compositeAlpha = flag; break; }
        }
    }
    // See the identical choosePresentMode() call at the initial swapchain
    // creation site — MAILBOX is the deliberate default, falls back to
    // FIFO automatically if unsupported.
    sci.presentMode      = choosePresentMode(
        deviceData->physicalDevice, deviceData->surface, VK_PRESENT_MODE_MAILBOX_KHR);
    sci.clipped          = VK_TRUE;
    sci.oldSwapchain     = deviceData->swapchain; // hand old swapchain to driver for reuse

    VkSwapchainKHR newSwapchain = VK_NULL_HANDLE;
    if (vkCreateSwapchainKHR(deviceData->device, &sci, nullptr, &newSwapchain) != VK_SUCCESS) {
        return;
    }

    // Destroy old swapchain only after the new one is successfully created.
    vkDestroySwapchainKHR(deviceData->device, deviceData->swapchain, nullptr);
    deviceData->swapchain   = newSwapchain;
    deviceData->imageExtent = newExtent;

    // Re-fetch swapchain images.
    uint32_t imageCount = 0;
    vkGetSwapchainImagesKHR(deviceData->device, newSwapchain, &imageCount, nullptr);
    deviceData->swapchainImages.resize(imageCount);
    vkGetSwapchainImagesKHR(deviceData->device, newSwapchain, &imageCount,
                            deviceData->swapchainImages.data());
    // New images are unowned by any in-flight frame — see imagesInFlight's
    // doc comment. vkDeviceWaitIdle above already confirmed nothing from
    // the old swapchain is still executing, so it's safe to just reset
    // rather than carry any old entries forward.
    deviceData->imagesInFlight.assign(imageCount, nullptr);

    // renderFinishedSemaphores is sized per swapchain image (see its doc
    // comment in common.hpp) — rebuild it to match the new image count.
    // Safe to destroy the old ones outright: vkDeviceWaitIdle above already
    // confirmed nothing is still using them.
    for (auto sem : deviceData->renderFinishedSemaphores) {
        if (sem != VK_NULL_HANDLE)
            vkDestroySemaphore(deviceData->device, sem, nullptr);
    }
    deviceData->renderFinishedSemaphores.assign(imageCount, VK_NULL_HANDLE);
    VkSemaphoreCreateInfo rfSemInfo{ VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO };
    for (auto& sem : deviceData->renderFinishedSemaphores) {
        vkCreateSemaphore(deviceData->device, &rfSemInfo, nullptr, &sem);
    }

    // Recreate image views.
    deviceData->swapchainImageViews.resize(imageCount);
    for (uint32_t i = 0; i < imageCount; i++) {
        VkImageViewCreateInfo viewInfo{};
        viewInfo.sType                           = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
        viewInfo.image                           = deviceData->swapchainImages[i];
        viewInfo.viewType                        = VK_IMAGE_VIEW_TYPE_2D;
        viewInfo.format                          = deviceData->surfaceFormat.format;
        viewInfo.components                      = { VK_COMPONENT_SWIZZLE_IDENTITY,
                                                     VK_COMPONENT_SWIZZLE_IDENTITY,
                                                     VK_COMPONENT_SWIZZLE_IDENTITY,
                                                     VK_COMPONENT_SWIZZLE_IDENTITY };
        viewInfo.subresourceRange                = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 };
        vkCreateImageView(deviceData->device, &viewInfo, nullptr,
                          &deviceData->swapchainImageViews[i]);
    }

    // Rebuild swapchain framebuffers for the traditional render pass fallback.
    if (!deviceData->hasDynamicRendering) {
        for (auto& view : deviceData->swapchainImageViews) {
            VkFramebufferCreateInfo fbInfo{};
            fbInfo.sType           = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO;
            fbInfo.renderPass      = deviceData->swapchainRenderPassClear;
            fbInfo.attachmentCount = 1;
            fbInfo.pAttachments    = &view;
            fbInfo.width           = newExtent.width;
            fbInfo.height          = newExtent.height;
            fbInfo.layers          = 1;
            VkFramebuffer fb = VK_NULL_HANDLE;
            vkCreateFramebuffer(deviceData->device, &fbInfo, nullptr, &fb);
            deviceData->swapchainFramebuffers.push_back(fb);
        }
    }

}

// ---------------------------------------------------------------------------
// Wayland swapchain resize helper (internal — not declared in device.hpp)
//
// campello_widgets' Wayland runner calls this between frames to resize the
// swapchain without destroying the VkDevice.  On Wayland currentExtent is
// always UINT32_MAX, so we patch imageExtent here before recreateSwapchain
// reads it as the target size.
//
// Declared extern "C" so the linker symbol is predictable and wayland_runner.cpp
// can forward-declare it without including any campello_gpu private header.
// ---------------------------------------------------------------------------
extern "C" void campello_gpu_wayland_resize(uint32_t w, uint32_t h)
{
#if CAMPELLO_GPU_WAYLAND
    if (!g_wayland_device || w == 0 || h == 0) return;
    g_wayland_device->imageExtent.width  = w;
    g_wayland_device->imageExtent.height = h;
    recreateSwapchain(g_wayland_device);
#else
    (void)w; (void)h;
#endif
}

// Non-blocking by design — see Lane and DeviceData::beginFrameRing() for the full rationale.
// Historically this called vkQueueWaitIdle unconditionally, forcing a full
// CPU<->GPU synchronization on literally every frame regardless of platform
// (unlike the Metal and DirectX12 backends, both already fully async here —
// see Metal's Device::submit() just committing the command buffer, and
// DirectX12's frames-in-flight ring). Under sustained GPU-side load (e.g.
// a fast ListView fling forcing many offscreen composite passes per frame),
// that wait-for-everything stalled whichever thread called submit() — which
// on Android, before this and the RasterThread wiring, was the same thread
// that also serviced input and vsync callbacks, freezing the whole app.
//
// Correctness now instead rests on: (1) per-ring-slot semaphores (Vulkan
// requires distinct semaphores per in-flight frame), (2) signaling
// a fence here instead of waiting for it, and (3) retaining
// `commandBuffer` in its lane's slot so the GPU resources it
// references (command buffer, staging buffers, transient framebuffers)
// stay alive until beginFrameRing() confirms this same slot's fence has
// signaled, kFramesInFlight submits from now.
void Device::submit(std::shared_ptr<CommandBuffer> commandBuffer) {
    submit(std::move(commandBuffer), nullptr);
}

void Device::submit(std::shared_ptr<CommandBuffer> commandBuffer,
                    std::shared_ptr<Fence> signalFence) {

    auto deviceData = (DeviceData *)this->native;
    auto cbHandle   = (CommandBufferHandle *)commandBuffer->native;
    auto fenceData  = signalFence ? (VulkanFenceData *)signalFence->native : nullptr;
    Lane &lane = *cbHandle->lane;
    // renderFinishedSemaphores is indexed by swapchain image, not frame-ring
    // slot — see its doc comment in common.hpp.
    VkSemaphore* renderFinished = cbHandle->hasSwapchain &&
            cbHandle->currentImageIndex < deviceData->renderFinishedSemaphores.size()
        ? &deviceData->renderFinishedSemaphores[cbHandle->currentImageIndex]
        : nullptr;

    VkPipelineStageFlags waitStage = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;

    // Surface presents (Surface::schedulePresent()) — see SurfaceData's doc
    // comment in surface_handle.hpp. Moved out of the handle so the surfaces'
    // shared ownership ends with this function, after gpu_mutex is released
    // (~SurfaceData takes gpu_mutex itself).
    std::vector<SurfacePresent> surfacePresents = std::move(cbHandle->surfacePresents);
    std::vector<VkSemaphore>          waitSemaphores;
    std::vector<VkPipelineStageFlags> waitStages;
    std::vector<VkSemaphore>          signalSemaphores;
    if (renderFinished) {
        waitSemaphores.push_back(lane.slots[cbHandle->slot].imageAvailable);
        waitStages.push_back(waitStage);
        signalSemaphores.push_back(*renderFinished);
    }
    for (VkSemaphore s : cbHandle->waitSemaphores) {
        waitSemaphores.push_back(s);
        waitStages.push_back(VK_PIPELINE_STAGE_ALL_COMMANDS_BIT);
    }
    appendSurfaceSubmitSync(surfacePresents, waitSemaphores, waitStages, signalSemaphores);

    VkSubmitInfo submitInfo{};
    submitInfo.sType                = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    submitInfo.commandBufferCount   = 1;
    submitInfo.pCommandBuffers      = &cbHandle->commandBuffer;
    submitInfo.waitSemaphoreCount   = (uint32_t)waitSemaphores.size();
    submitInfo.pWaitSemaphores      = waitSemaphores.data();
    submitInfo.pWaitDstStageMask    = waitStages.data();
    submitInfo.signalSemaphoreCount = (uint32_t)signalSemaphores.size();
    submitInfo.pSignalSemaphores    = signalSemaphores.data();

    // One fence for everybody who waits for this work: the ring slot (off-screen
    // work too: its descriptor pool and command buffer are in use as well), the
    // caller's Fence, the swapchain image and Transfers.
    const std::shared_ptr<Recycler::Fence> done = deviceData->recycler->fence();
    auto tellCaller = [&](VkResult result) {
        if (!fenceData) return;
        // Refused, also by a lost device: it never signals, so there is nothing to
        // wait for.
        std::lock_guard<std::mutex> lock(fenceData->mutex);
        fenceData->refused = result != VK_SUCCESS;
        fenceData->fence   = fenceData->refused ? nullptr : done;
        fenceData->timing  = fenceData->refused ? nullptr : cbHandle->timing;
    };
    {
        std::unique_lock<std::mutex> queueLock(deviceData->gpu_mutex);
        // Uploads since the last submission go ahead, in the same call. A
        // batch of their own: they don't wait for the frame's semaphores.
        auto uploads = deviceData->transfers.takeUploads();
        VkSubmitInfo batches[2] = {{}, submitInfo};
        if (uploads) {
            batches[0].sType              = VK_STRUCTURE_TYPE_SUBMIT_INFO;
            batches[0].commandBufferCount = 1;
            batches[0].pCommandBuffers    = &uploads->buffer;
        }
        const VkResult submitResult = done
            ? vkQueueSubmit(deviceData->graphicsQueue, uploads ? 2 : 1, uploads ? batches : batches + 1, done->fence)
            : VK_ERROR_OUT_OF_HOST_MEMORY;
        deviceData->recycler->noteLoss(submitResult);
        tellCaller(submitResult);
        if (submitResult != VK_SUCCESS) {
            deviceData->transfers.submitFailed();
            reportSubmitFailure(submitResult);
            surfaceSubmitFailed(surfacePresents);
            queueLock.unlock();
            deviceData->endRecording(cbHandle->recording, cbHandle->lane, cbHandle->holdsFrameLock);
            return;
        }
        cbHandle->serial = deviceData->transfers.submittedFrame(done, std::move(uploads));
        if (cbHandle->hasSwapchain && cbHandle->currentImageIndex < deviceData->imagesInFlight.size())
            deviceData->imagesInFlight[cbHandle->currentImageIndex] = done;
        for (auto &written : cbHandle->copiedInto) *written = cbHandle->serial;
        finishSurfaceSubmits(deviceData->graphicsQueue, surfacePresents);
    }
    if (renderFinished || !surfacePresents.empty()) {
        auto presentLock = deviceData->lockPresentQueue();
        presentSurfaces(deviceData->presentQueue, surfacePresents);
        if (renderFinished) {
            VkPresentInfoKHR presentInfo{};
            presentInfo.sType              = VK_STRUCTURE_TYPE_PRESENT_INFO_KHR;
            presentInfo.waitSemaphoreCount = 1;
            presentInfo.pWaitSemaphores    = renderFinished;
            presentInfo.swapchainCount     = 1;
            presentInfo.pSwapchains        = &deviceData->swapchain;
            presentInfo.pImageIndices      = &cbHandle->currentImageIndex;

            VkResult result = vkQueuePresentKHR(deviceData->presentQueue, &presentInfo);
            // VK_SUBOPTIMAL_KHR is advisory, not an error — the spec is
            // explicit that the swapchain "can still be used to
            // successfully present to the surface". Recreating on it
            // unconditionally (as this used to) is only correct if the
            // recreation actually converges on a swapchain that stops
            // reporting SUBOPTIMAL; it does not here — this renderer
            // deliberately never pre-rotates content, so it always
            // requests preTransform=IDENTITY whenever the surface's
            // supportedTransforms includes it (see recreateSwapchain()),
            // regardless of the surface's actual currentTransform. On a
            // physically-rotated display (e.g. a tablet in landscape
            // whose currentTransform is ROTATE_90, confirmed via
            // vkGetPhysicalDeviceSurfaceCapabilitiesKHR on a real Adreno
            // device) that mismatch is permanent, not transient — every
            // single present comes back SUBOPTIMAL forever, so
            // recreating on it destroyed and rebuilt the entire
            // swapchain (plus every swapchain image, via vkDeviceWaitIdle
            // + fresh buffer allocations through the platform's Gralloc
            // HAL) on literally every frame. Confirmed via a real
            // Perfetto trace: this was costing ~25-30ms/frame — the
            // dominant cost by far, dwarfing actual GPU execution time
            // (~10ms) and CPU draw-list encoding (~10-20ms) combined —
            // and explained an observed ~3x vsync-callback throttle
            // (SurfaceFlinger backs off delivering vsync to an app whose
            // buffer queue can't keep up). Compositing already correctly
            // presents IDENTITY-transformed content on a rotated
            // display (confirmed visually) — it's just not the
            // *optimal* path GPU-side, which SUBOPTIMAL is telling us,
            // not something that needs fixing every frame. Only
            // VK_ERROR_OUT_OF_DATE_KHR is truly mandatory (the swapchain
            // is no longer usable at all, e.g. after an actual resize).
            // Rebuilding waits for the GPU: createCommandEncoder() does it.
            if (result == VK_ERROR_OUT_OF_DATE_KHR) {
                deviceData->swapchainOutOfDate = true;
            }
        }
    }
    // NOTE: intentionally NOT calling vkQueueWaitIdle — caller waits on fence.
    // The slot keeps the command buffer (and the staging buffers and
    // framebuffers it holds) until the GPU is done, whether or not the caller
    // keeps its fence.
    std::shared_ptr<CommandBuffer> before;  // destroyed unlocked
    {
        std::lock_guard<std::mutex> lock(lane.mutex);
        lane.slots[cbHandle->slot].done = done;
        before = std::exchange(lane.slots[cbHandle->slot].commands, commandBuffer);
    }
    deviceData->commandsSubmitted++;
    deviceData->endRecording(cbHandle->recording, cbHandle->lane, cbHandle->holdsFrameLock);
}

std::shared_ptr<Fence> Device::createFence() {
    auto *fenceData = new VulkanFenceData();  // signaled, so the first frame doesn't block
    return std::shared_ptr<Fence>(new Fence(fenceData));
}

void Device::waitForIdle() {
    auto deviceData = (DeviceData *)this->native;
    if (deviceData->hasCopyQueue()) deviceData->copyTransfers.waitForAll("Device::waitForIdle");
    deviceData->transfers.waitForAll("Device::waitForIdle");
}

void Device::scheduleNextPresent(void* /*nativeDrawable*/) {
    // Vulkan handles swapchain presentation inside submit() — no-op here.
}

std::shared_ptr<TextureView> Device::getSwapchainTextureView() {
    // On Vulkan/Android the swapchain image is acquired per-frame via
    // vkAcquireNextImageKHR. Use TextureView::fromNative() with the
    // VkImageView for the current image instead.
    return nullptr;
}

PixelFormat Device::getSwapchainPixelFormat() const noexcept {
    auto deviceData = (DeviceData *)this->native;
    if (!deviceData || deviceData->surfaceFormat.format == VK_FORMAT_UNDEFINED)
        return PixelFormat::invalid;
    return nativeToPixelFormat(deviceData->surfaceFormat.format);
}

std::string systems::leal::campello_gpu::getVersion()
{
    return std::to_string(campello_gpu_VERSION_MAJOR) + "." + std::to_string(campello_gpu_VERSION_MINOR) + "." + std::to_string(campello_gpu_VERSION_PATCH);
}

VkFormat pixelFormatToNative(PixelFormat format)
{
    switch (format)
    {
    case PixelFormat::invalid:
        return VK_FORMAT_UNDEFINED;
    // 8-bit formats
    case PixelFormat::r8unorm:
        return VK_FORMAT_R8_UNORM;
    case PixelFormat::r8snorm:
        return VK_FORMAT_R8_SNORM;
    case PixelFormat::r8uint:
        return VK_FORMAT_R8_UINT;
    case PixelFormat::r8sint:
        return VK_FORMAT_R8_SINT;

    // 16-bit formats
    case PixelFormat::r16unorm:
        return VK_FORMAT_R16_UNORM;
    case PixelFormat::r16snorm:
        return VK_FORMAT_R16_SNORM;
    case PixelFormat::r16uint:
        return VK_FORMAT_R16_UINT;
    case PixelFormat::r16sint:
        return VK_FORMAT_R16_SINT;
    case PixelFormat::r16float:
        return VK_FORMAT_R16_SFLOAT;
    case PixelFormat::rg8unorm:
        return VK_FORMAT_R8G8_UNORM;
    case PixelFormat::rg8snorm:
        return VK_FORMAT_R8G8_SNORM;
    case PixelFormat::rg8uint:
        return VK_FORMAT_R8G8_UINT;
    case PixelFormat::rg8sint:
        return VK_FORMAT_R8G8_SINT;

    // 32-bit formats
    case PixelFormat::r32uint:
        return VK_FORMAT_R32_UINT;
    case PixelFormat::r32sint:
        return VK_FORMAT_R32_SINT;
    case PixelFormat::r32float:
        return VK_FORMAT_R32_SFLOAT;
    case PixelFormat::rg16unorm:
        return VK_FORMAT_R16G16_UNORM;
    case PixelFormat::rg16snorm:
        return VK_FORMAT_R16G16_SNORM;
    case PixelFormat::rg16uint:
        return VK_FORMAT_R16G16_UINT;
    case PixelFormat::rg16sint:
        return VK_FORMAT_R16G16_SINT;
    case PixelFormat::rg16float:
        return VK_FORMAT_R16G16_SFLOAT;
    case PixelFormat::rgba8unorm:
        return VK_FORMAT_R8G8B8A8_UNORM;
    case PixelFormat::rgba8unorm_srgb:
        return VK_FORMAT_R8G8B8A8_SRGB;
    case PixelFormat::rgba8snorm:
        return VK_FORMAT_R8G8B8A8_SNORM;
    case PixelFormat::rgba8uint:
        return VK_FORMAT_R8G8B8A8_UINT;
    case PixelFormat::rgba8sint:
        return VK_FORMAT_R8G8B8A8_SINT;
    case PixelFormat::bgra8unorm:
        return VK_FORMAT_B8G8R8A8_UNORM;
    case PixelFormat::bgra8unorm_srgb:
        return VK_FORMAT_B8G8R8A8_SRGB;
    // Packed 32-bit formats
    case PixelFormat::rgb9e5ufloat:
        return VK_FORMAT_E5B9G9R9_UFLOAT_PACK32;
    case PixelFormat::rgb10a2uint:
        return VK_FORMAT_A2R10G10B10_UINT_PACK32;
    case PixelFormat::rgb10a2unorm:
        return VK_FORMAT_A2R10G10B10_UNORM_PACK32;
    case PixelFormat::rg11b10ufloat:
        return VK_FORMAT_B10G11R11_UFLOAT_PACK32;

    // 64-bit formats
    case PixelFormat::rg32uint:
        return VK_FORMAT_R32G32_UINT;
    case PixelFormat::rg32sint:
        return VK_FORMAT_R32G32_SINT;
    case PixelFormat::rg32float:
        return VK_FORMAT_R32G32_SFLOAT;
    case PixelFormat::rgba16unorm:
        return VK_FORMAT_R16G16B16A16_UNORM;
    case PixelFormat::rgba16snorm:
        return VK_FORMAT_R16G16B16A16_SNORM;
    case PixelFormat::rgba16uint:
        return VK_FORMAT_R16G16B16A16_UINT;
    case PixelFormat::rgba16sint:
        return VK_FORMAT_R16G16B16A16_SINT;
    case PixelFormat::rgba16float:
        return VK_FORMAT_R16G16B16A16_SFLOAT;

    // 128-bit formats
    case PixelFormat::rgba32uint:
        return VK_FORMAT_R32G32B32A32_UINT;
    case PixelFormat::rgba32sint:
        return VK_FORMAT_R32G32B32A32_SINT;
    case PixelFormat::rgba32float:
        return VK_FORMAT_R32G32B32A32_SFLOAT;

    // Depth/stencil formats
    case PixelFormat::stencil8:
        return VK_FORMAT_S8_UINT;
    case PixelFormat::depth16unorm:
        return VK_FORMAT_D16_UNORM;
    // depth24plus, // no metal compatible
    case PixelFormat::depth24plus_stencil8:
        return VK_FORMAT_D24_UNORM_S8_UINT;
    case PixelFormat::depth32float:
        return VK_FORMAT_D32_SFLOAT;

    // "depth32float-stencil8" feature
    case PixelFormat::depth32float_stencil8:
        return VK_FORMAT_D32_SFLOAT_S8_UINT;

    // BC compressed formats usable if "texture-compression-bc" is both
    // supported by the device/user agent and enabled in requestDevice.
    case PixelFormat::bc1_rgba_unorm:
        return VK_FORMAT_BC1_RGBA_UNORM_BLOCK;
    case PixelFormat::bc1_rgba_unorm_srgb:
        return VK_FORMAT_BC1_RGBA_SRGB_BLOCK;
    case PixelFormat::bc2_rgba_unorm:
        return VK_FORMAT_BC2_UNORM_BLOCK;
    case PixelFormat::bc2_rgba_unorm_srgb:
        return VK_FORMAT_BC2_SRGB_BLOCK;
    case PixelFormat::bc3_rgba_unorm:
        return VK_FORMAT_BC3_UNORM_BLOCK;
    case PixelFormat::bc3_rgba_unorm_srgb:
        return VK_FORMAT_BC3_SRGB_BLOCK;
    case PixelFormat::bc4_r_unorm:
        return VK_FORMAT_BC4_UNORM_BLOCK;
    case PixelFormat::bc4_r_snorm:
        return VK_FORMAT_BC4_SNORM_BLOCK;
    case PixelFormat::bc5_rg_unorm:
        return VK_FORMAT_BC5_UNORM_BLOCK;
    case PixelFormat::bc5_rg_snorm:
        return VK_FORMAT_BC5_SNORM_BLOCK;
    case PixelFormat::bc6h_rgb_ufloat:
        return VK_FORMAT_BC6H_UFLOAT_BLOCK;
    case PixelFormat::bc6h_rgb_float:
        return VK_FORMAT_BC6H_SFLOAT_BLOCK;
    case PixelFormat::bc7_rgba_unorm:
        return VK_FORMAT_BC7_UNORM_BLOCK;
    case PixelFormat::bc7_rgba_unorm_srgb:
        return VK_FORMAT_BC7_SRGB_BLOCK;

    // ETC2 compressed formats usable if "texture-compression-etc2" is both
    // supported by the device/user agent and enabled in requestDevice.
    case PixelFormat::etc2_rgb8unorm:
        return VK_FORMAT_ETC2_R8G8B8_UNORM_BLOCK;
    case PixelFormat::etc2_rgb8unorm_srgb:
        return VK_FORMAT_ETC2_R8G8B8_SRGB_BLOCK;
    case PixelFormat::etc2_rgb8a1unorm:
        return VK_FORMAT_ETC2_R8G8B8A1_UNORM_BLOCK;
    case PixelFormat::etc2_rgb8a1unorm_srgb:
        return VK_FORMAT_ETC2_R8G8B8A1_SRGB_BLOCK;
    // etc2_rgba8unorm, // no metal compatible type
    // etc2_rgba8unorm_srgb, // no metal compatible type
    case PixelFormat::eac_r11unorm:
        return VK_FORMAT_EAC_R11_UNORM_BLOCK;
    case PixelFormat::eac_r11snorm:
        return VK_FORMAT_EAC_R11_SNORM_BLOCK;
    case PixelFormat::eac_rg11unorm:
        return VK_FORMAT_EAC_R11G11_UNORM_BLOCK;
    case PixelFormat::eac_rg11snorm:
        return VK_FORMAT_EAC_R11G11_SNORM_BLOCK;

    // ASTC compressed formats usable if "texture-compression-astc" is both
    // supported by the device/user agent and enabled in requestDevice.
    // astc_4x4_unorm,
    case PixelFormat::astc_4x4_unorm_srgb:
        return VK_FORMAT_ASTC_4x4_SRGB_BLOCK;
    // astc_5x4_unorm,
    case PixelFormat::astc_5x4_unorm_srgb:
        return VK_FORMAT_ASTC_5x4_SRGB_BLOCK;
    // astc_5x5_unorm,
    case PixelFormat::astc_5x5_unorm_srgb:
        return VK_FORMAT_ASTC_5x5_SRGB_BLOCK;
    // astc_6x5_unorm,
    case PixelFormat::astc_6x5_unorm_srgb:
        return VK_FORMAT_ASTC_6x5_SRGB_BLOCK;
    // astc_6x6_unorm,
    case PixelFormat::astc_6x6_unorm_srgb:
        return VK_FORMAT_ASTC_6x6_SRGB_BLOCK;
    // astc_8x5_unorm,
    case PixelFormat::astc_8x5_unorm_srgb:
        return VK_FORMAT_ASTC_8x5_SRGB_BLOCK;
    // astc_8x6_unorm,
    case PixelFormat::astc_8x6_unorm_srgb:
        return VK_FORMAT_ASTC_8x6_SRGB_BLOCK;
    // astc_8x8_unorm,
    case PixelFormat::astc_8x8_unorm_srgb:
        return VK_FORMAT_ASTC_8x8_SRGB_BLOCK;
    // astc_10x5_unorm,
    case PixelFormat::astc_10x5_unorm_srgb:
        return VK_FORMAT_ASTC_10x5_SRGB_BLOCK;
    // astc_10x6_unorm,
    case PixelFormat::astc_10x6_unorm_srgb:
        return VK_FORMAT_ASTC_10x6_SRGB_BLOCK;
    // astc_10x8_unorm,
    case PixelFormat::astc_10x8_unorm_srgb:
        return VK_FORMAT_ASTC_10x8_SRGB_BLOCK;
    // astc_10x10_unorm,
    case PixelFormat::astc_10x10_unorm_srgb:
        return VK_FORMAT_ASTC_10x10_SRGB_BLOCK;
    // astc_12x10_unorm,
    case PixelFormat::astc_12x10_unorm_srgb:
        return VK_FORMAT_ASTC_12x10_SRGB_BLOCK;
    // astc_12x12_unorm,
    case PixelFormat::astc_12x12_unorm_srgb:
        return VK_FORMAT_ASTC_12x12_SRGB_BLOCK;
    default:
        return VK_FORMAT_UNDEFINED;
    }
}

PixelFormat nativeToPixelFormat(VkFormat format)
{
    switch (format)
    {
    // 8-bit formats
    case VK_FORMAT_R8_UNORM:
        return PixelFormat::r8unorm;
    case VK_FORMAT_R8_SNORM:
        return PixelFormat::r8snorm;
    case VK_FORMAT_R8_UINT:
        return PixelFormat::r8uint;
    case VK_FORMAT_R8_SINT:
        return PixelFormat::r8sint;

    // 16-bit formats
    case VK_FORMAT_R16_UNORM:
        return PixelFormat::r16unorm;
    case VK_FORMAT_R16_SNORM:
        return PixelFormat::r16snorm;
    case VK_FORMAT_R16_UINT:
        return PixelFormat::r16uint;
    case VK_FORMAT_R16_SINT:
        return PixelFormat::r16sint;
    case VK_FORMAT_R16_SFLOAT:
        return PixelFormat::r16float;
    case VK_FORMAT_R8G8_UNORM:
        return PixelFormat::rg8unorm;
    case VK_FORMAT_R8G8_SNORM:
        return PixelFormat::rg8snorm;
    case VK_FORMAT_R8G8_UINT:
        return PixelFormat::rg8uint;
    case VK_FORMAT_R8G8_SINT:
        return PixelFormat::rg8sint;

    // 32-bit formats
    case VK_FORMAT_R32_UINT:
        return PixelFormat::r32uint;
    case VK_FORMAT_R32_SINT:
        return PixelFormat::r32sint;
    case VK_FORMAT_R32_SFLOAT:
        return PixelFormat::r32float;
    case VK_FORMAT_R16G16_UNORM:
        return PixelFormat::rg16unorm;
    case VK_FORMAT_R16G16_SNORM:
        return PixelFormat::rg16snorm;
    case VK_FORMAT_R16G16_UINT:
        return PixelFormat::rg16uint;
    case VK_FORMAT_R16G16_SINT:
        return PixelFormat::rg16sint;
    case VK_FORMAT_R16G16_SFLOAT:
        return PixelFormat::rg16float;
    case VK_FORMAT_R8G8B8A8_UNORM:
        return PixelFormat::rgba8unorm;
    case VK_FORMAT_R8G8B8A8_SRGB:
        return PixelFormat::rgba8unorm_srgb;
    case VK_FORMAT_R8G8B8A8_SNORM:
        return PixelFormat::rgba8snorm;
    case VK_FORMAT_R8G8B8A8_UINT:
        return PixelFormat::rgba8uint;
    case VK_FORMAT_R8G8B8A8_SINT:
        return PixelFormat::rgba8sint;
    case VK_FORMAT_B8G8R8A8_UNORM:
        return PixelFormat::bgra8unorm;
    case VK_FORMAT_B8G8R8A8_SRGB:
        return PixelFormat::bgra8unorm_srgb;
    // Packed 32-bit formats
    case VK_FORMAT_E5B9G9R9_UFLOAT_PACK32:
        return PixelFormat::rgb9e5ufloat;
    case VK_FORMAT_A2R10G10B10_UINT_PACK32:
        return PixelFormat::rgb10a2uint;
    case VK_FORMAT_A2R10G10B10_UNORM_PACK32:
        return PixelFormat::rgb10a2unorm;
    case VK_FORMAT_B10G11R11_UFLOAT_PACK32:
        return PixelFormat::rg11b10ufloat;

    // 64-bit formats
    case VK_FORMAT_R32G32_UINT:
        return PixelFormat::rg32uint;
    case VK_FORMAT_R32G32_SINT:
        return PixelFormat::rg32sint;
    case VK_FORMAT_R32G32_SFLOAT:
        return PixelFormat::rg32float;
    case VK_FORMAT_R16G16B16A16_UNORM:
        return PixelFormat::rgba16unorm;
    case VK_FORMAT_R16G16B16A16_SNORM:
        return PixelFormat::rgba16snorm;
    case VK_FORMAT_R16G16B16A16_UINT:
        return PixelFormat::rgba16uint;
    case VK_FORMAT_R16G16B16A16_SINT:
        return PixelFormat::rgba16sint;
    case VK_FORMAT_R16G16B16A16_SFLOAT:
        return PixelFormat::rgba16float;

    // 128-bit formats
    case VK_FORMAT_R32G32B32A32_UINT:
        return PixelFormat::rgba32uint;
    case VK_FORMAT_R32G32B32A32_SINT:
        return PixelFormat::rgba32sint;
    case VK_FORMAT_R32G32B32A32_SFLOAT:
        return PixelFormat::rgba32float;

    // Depth/stencil formats
    case VK_FORMAT_S8_UINT:
        return PixelFormat::stencil8;
    case VK_FORMAT_D16_UNORM:
        return PixelFormat::depth16unorm;
    // depth24plus, // no metal compatible
    case VK_FORMAT_D24_UNORM_S8_UINT:
        return PixelFormat::depth24plus_stencil8;
    case VK_FORMAT_D32_SFLOAT:
        return PixelFormat::depth32float;

    // "depth32float-stencil8" feature
    case VK_FORMAT_D32_SFLOAT_S8_UINT:
        return PixelFormat::depth32float_stencil8;

    // BC compressed formats usable if "texture-compression-bc" is both
    // supported by the device/user agent and enabled in requestDevice.
    case VK_FORMAT_BC1_RGBA_UNORM_BLOCK:
        return PixelFormat::bc1_rgba_unorm;
    case VK_FORMAT_BC1_RGBA_SRGB_BLOCK:
        return PixelFormat::bc1_rgba_unorm_srgb;
    case VK_FORMAT_BC2_UNORM_BLOCK:
        return PixelFormat::bc2_rgba_unorm;
    case VK_FORMAT_BC2_SRGB_BLOCK:
        return PixelFormat::bc2_rgba_unorm_srgb;
    case VK_FORMAT_BC3_UNORM_BLOCK:
        return PixelFormat::bc3_rgba_unorm;
    case VK_FORMAT_BC3_SRGB_BLOCK:
        return PixelFormat::bc3_rgba_unorm_srgb;
    case VK_FORMAT_BC4_UNORM_BLOCK:
        return PixelFormat::bc4_r_unorm;
    case VK_FORMAT_BC4_SNORM_BLOCK:
        return PixelFormat::bc4_r_snorm;
    case VK_FORMAT_BC5_UNORM_BLOCK:
        return PixelFormat::bc5_rg_unorm;
    case VK_FORMAT_BC5_SNORM_BLOCK:
        return PixelFormat::bc5_rg_snorm;
    case VK_FORMAT_BC6H_UFLOAT_BLOCK:
        return PixelFormat::bc6h_rgb_ufloat;
    case VK_FORMAT_BC6H_SFLOAT_BLOCK:
        return PixelFormat::bc6h_rgb_float;
    case VK_FORMAT_BC7_UNORM_BLOCK:
        return PixelFormat::bc7_rgba_unorm;
    case VK_FORMAT_BC7_SRGB_BLOCK:
        return PixelFormat::bc7_rgba_unorm_srgb;

    // ETC2 compressed formats usable if "texture-compression-etc2" is both
    // supported by the device/user agent and enabled in requestDevice.
    case VK_FORMAT_ETC2_R8G8B8_UNORM_BLOCK:
        return PixelFormat::etc2_rgb8unorm;
    case VK_FORMAT_ETC2_R8G8B8_SRGB_BLOCK:
        return PixelFormat::etc2_rgb8unorm_srgb;
    case VK_FORMAT_ETC2_R8G8B8A1_UNORM_BLOCK:
        return PixelFormat::etc2_rgb8a1unorm;
    case VK_FORMAT_ETC2_R8G8B8A1_SRGB_BLOCK:
        return PixelFormat::etc2_rgb8a1unorm_srgb;
    // etc2_rgba8unorm, // no metal compatible type
    // etc2_rgba8unorm_srgb, // no metal compatible type
    case VK_FORMAT_EAC_R11_UNORM_BLOCK:
        return PixelFormat::eac_r11unorm;
    case VK_FORMAT_EAC_R11_SNORM_BLOCK:
        return PixelFormat::eac_r11snorm;
    case VK_FORMAT_EAC_R11G11_UNORM_BLOCK:
        return PixelFormat::eac_rg11unorm;
    case VK_FORMAT_EAC_R11G11_SNORM_BLOCK:
        return PixelFormat::eac_rg11snorm;

    // ASTC compressed formats usable if "texture-compression-astc" is both
    // supported by the device/user agent and enabled in requestDevice.
    // astc_4x4_unorm,
    case VK_FORMAT_ASTC_4x4_SRGB_BLOCK:
        return PixelFormat::astc_4x4_unorm_srgb;
    // astc_5x4_unorm,
    case VK_FORMAT_ASTC_5x4_SRGB_BLOCK:
        return PixelFormat::astc_5x4_unorm_srgb;
    // astc_5x5_unorm,
    case VK_FORMAT_ASTC_5x5_SRGB_BLOCK:
        return PixelFormat::astc_5x5_unorm_srgb;
    // astc_6x5_unorm,
    case VK_FORMAT_ASTC_6x5_SRGB_BLOCK:
        return PixelFormat::astc_6x5_unorm_srgb;
    // astc_6x6_unorm,
    case VK_FORMAT_ASTC_6x6_SRGB_BLOCK:
        return PixelFormat::astc_6x6_unorm_srgb;
    // astc_8x5_unorm,
    case VK_FORMAT_ASTC_8x5_SRGB_BLOCK:
        return PixelFormat::astc_8x5_unorm_srgb;
    // astc_8x6_unorm,
    case VK_FORMAT_ASTC_8x6_SRGB_BLOCK:
        return PixelFormat::astc_8x6_unorm_srgb;
    // astc_8x8_unorm,
    case VK_FORMAT_ASTC_8x8_SRGB_BLOCK:
        return PixelFormat::astc_8x8_unorm_srgb;
    // astc_10x5_unorm,
    case VK_FORMAT_ASTC_10x5_SRGB_BLOCK:
        return PixelFormat::astc_10x5_unorm_srgb;
    // astc_10x6_unorm,
    case VK_FORMAT_ASTC_10x6_SRGB_BLOCK:
        return PixelFormat::astc_10x6_unorm_srgb;
    // astc_10x8_unorm,
    case VK_FORMAT_ASTC_10x8_SRGB_BLOCK:
        return PixelFormat::astc_10x8_unorm_srgb;
    // astc_10x10_unorm,
    case VK_FORMAT_ASTC_10x10_SRGB_BLOCK:
        return PixelFormat::astc_10x10_unorm_srgb;
    // astc_12x10_unorm,
    case VK_FORMAT_ASTC_12x10_SRGB_BLOCK:
        return PixelFormat::astc_12x10_unorm_srgb;
    // astc_12x12_unorm,
    case VK_FORMAT_ASTC_12x12_SRGB_BLOCK:
        return PixelFormat::astc_12x12_unorm_srgb;

    case VK_FORMAT_UNDEFINED:
    default:
        LOG_DEBUG("Unknown pixelFormat conversion: %d", format);
        return PixelFormat::invalid;
    }
}

// ---------------------------------------------------------------------------
// Ray tracing — internal helpers
// ---------------------------------------------------------------------------

// Allocate a device-local GPU buffer suitable for AS storage or SBT use.
// Returns false and leaves out/memOut as VK_NULL_HANDLE on failure.
// One-query pool receiving an acceleration structure's compacted size.
static VkQueryPool createCompactedSizeQuery(VkDevice device) {
    VkQueryPoolCreateInfo info{};
    info.sType      = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO;
    info.queryType  = VK_QUERY_TYPE_ACCELERATION_STRUCTURE_COMPACTED_SIZE_KHR;
    info.queryCount = 1;
    VkQueryPool pool = VK_NULL_HANDLE;
    if (vkCreateQueryPool(device, &info, nullptr, &pool) != VK_SUCCESS) return VK_NULL_HANDLE;
    return pool;
}

static bool allocDeviceLocalBuffer(
    VkDevice device, VkPhysicalDevice physicalDevice,
    VkDeviceSize size, VkBufferUsageFlags usage,
    VkBuffer &bufOut, VkDeviceMemory &memOut)
{
    VkBufferCreateInfo bci{};
    bci.sType       = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    bci.size        = size;
    bci.usage       = usage;
    bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    if (vkCreateBuffer(device, &bci, nullptr, &bufOut) != VK_SUCCESS) return false;

    VkMemoryRequirements req{};
    vkGetBufferMemoryRequirements(device, bufOut, &req);

    VkPhysicalDeviceMemoryProperties memProps{};
    vkGetPhysicalDeviceMemoryProperties(physicalDevice, &memProps);

    // Prefer DEVICE_LOCAL; fall back to HOST_VISIBLE (unified memory devices).
    VkMemoryPropertyFlags preferredFlags = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
    uint32_t memIdx = UINT32_MAX;
    for (uint32_t i = 0; i < memProps.memoryTypeCount; i++) {
        if ((req.memoryTypeBits & (1 << i)) &&
            (memProps.memoryTypes[i].propertyFlags & preferredFlags) == preferredFlags) {
            memIdx = i; break;
        }
    }
    if (memIdx == UINT32_MAX) {
        // Fallback to any suitable type
        for (uint32_t i = 0; i < memProps.memoryTypeCount; i++) {
            if (req.memoryTypeBits & (1 << i)) { memIdx = i; break; }
        }
    }
    if (memIdx == UINT32_MAX) { vkDestroyBuffer(device, bufOut, nullptr); return false; }

    VkMemoryAllocateFlagsInfo flagsInfo{};
    flagsInfo.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO;
    flagsInfo.flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT;

    VkMemoryAllocateInfo ai{};
    ai.sType           = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    ai.pNext           = &flagsInfo;
    ai.allocationSize  = req.size;
    ai.memoryTypeIndex = memIdx;
    if (vkAllocateMemory(device, &ai, nullptr, &memOut) != VK_SUCCESS) {
        vkDestroyBuffer(device, bufOut, nullptr); return false;
    }
    vkBindBufferMemory(device, bufOut, memOut, 0);
    return true;
}

// Retrieve GPU device address of a VkBuffer.
static VkDeviceAddress getBufferDeviceAddr(VkDevice device, VkBuffer buffer) {
    VkBufferDeviceAddressInfo info{};
    info.sType  = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO;
    info.buffer = buffer;
    return pfnGetBufferDeviceAddress(device, &info);
}

static VkFormat componentTypeToVertexFormat(ComponentType ct) {
    switch (ct) {
        case ComponentType::ctFloat:         return VK_FORMAT_R32G32B32_SFLOAT;
        case ComponentType::ctUnsignedShort: return VK_FORMAT_R16G16B16_UNORM;
        case ComponentType::ctShort:         return VK_FORMAT_R16G16B16_SNORM;
        default:                             return VK_FORMAT_R32G32B32_SFLOAT;
    }
}

// Build VkAccelerationStructureGeometryKHR + primitive counts for a BLAS descriptor.
// bufAddr resolves a Buffer shared_ptr + byte offset to a VkDeviceAddress; the caller
// provides this lambda so that the free function never touches Buffer::native directly.
static void buildBlasGeometry(
    const BottomLevelAccelerationStructureDescriptor &descriptor,
    const std::function<VkDeviceAddress(const std::shared_ptr<Buffer>&, uint64_t)> &bufAddr,
    std::vector<VkAccelerationStructureGeometryKHR> &geometries,
    std::vector<uint32_t> &primitiveCounts)
{
    geometries.reserve(descriptor.geometries.size());
    primitiveCounts.reserve(descriptor.geometries.size());

    for (const auto &g : descriptor.geometries) {
        VkAccelerationStructureGeometryKHR geom{};
        geom.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR;
        geom.flags = g.opaque ? VK_GEOMETRY_OPAQUE_BIT_KHR : 0;

        if (g.type == AccelerationStructureGeometryType::triangles) {
            geom.geometryType = VK_GEOMETRY_TYPE_TRIANGLES_KHR;
            auto &tri         = geom.geometry.triangles;
            tri.sType         = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_TRIANGLES_DATA_KHR;
            tri.vertexFormat  = componentTypeToVertexFormat(g.componentType);
            tri.vertexStride  = g.vertexStride;
            tri.maxVertex     = g.vertexCount > 0 ? g.vertexCount - 1 : 0;
            tri.indexType     = VK_INDEX_TYPE_NONE_KHR;

            if (g.vertexBuffer)
                tri.vertexData.deviceAddress = bufAddr(g.vertexBuffer, g.vertexOffset);
            if (g.indexBuffer) {
                tri.indexType = (g.indexFormat == IndexFormat::uint16)
                                ? VK_INDEX_TYPE_UINT16 : VK_INDEX_TYPE_UINT32;
                tri.indexData.deviceAddress = bufAddr(g.indexBuffer, 0);
            }
            if (g.transformBuffer)
                tri.transformData.deviceAddress = bufAddr(g.transformBuffer, g.transformOffset);

            uint32_t primitiveCount = g.indexBuffer
                ? g.indexCount / 3
                : g.vertexCount / 3;
            primitiveCounts.push_back(primitiveCount);
        } else {
            geom.geometryType = VK_GEOMETRY_TYPE_AABBS_KHR;
            auto &aabb        = geom.geometry.aabbs;
            aabb.sType        = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_AABBS_DATA_KHR;
            aabb.stride       = g.aabbStride;
            if (g.aabbBuffer)
                aabb.data.deviceAddress = bufAddr(g.aabbBuffer, g.aabbOffset);
            primitiveCounts.push_back(g.aabbCount);
        }
        geometries.push_back(geom);
    }
}

// ---------------------------------------------------------------------------
// Ray tracing — Device factory methods
// ---------------------------------------------------------------------------

std::shared_ptr<AccelerationStructure>
Device::createBottomLevelAccelerationStructure(
    const BottomLevelAccelerationStructureDescriptor &descriptor)
{
    auto *d = (DeviceData *)native;
    if (!d->rayTracingEnabled) return nullptr;

    auto bufAddr = [d](const std::shared_ptr<Buffer> &buf, uint64_t offset) -> VkDeviceAddress {
        if (!buf) return 0;
        auto *bh = (VulkanBufferHandle *)buf->native;
        return getBufferDeviceAddr(d->device, bh->buffer) + offset;
    };

    std::vector<VkAccelerationStructureGeometryKHR> geometries;
    std::vector<uint32_t> primitiveCounts;
    buildBlasGeometry(descriptor, bufAddr, geometries, primitiveCounts);
    if (geometries.empty()) return nullptr;

    // Map build flags.
    VkBuildAccelerationStructureFlagsKHR buildFlags = 0;
    auto bf = (int)descriptor.buildFlags;
    if (bf & (int)AccelerationStructureBuildFlag::preferFastTrace) buildFlags |= VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR;
    if (bf & (int)AccelerationStructureBuildFlag::preferFastBuild) buildFlags |= VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_BUILD_BIT_KHR;
    if (bf & (int)AccelerationStructureBuildFlag::allowUpdate)     buildFlags |= VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_UPDATE_BIT_KHR;
    if (bf & (int)AccelerationStructureBuildFlag::allowCompaction)  buildFlags |= VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_COMPACTION_BIT_KHR;

    VkAccelerationStructureBuildGeometryInfoKHR buildInfo{};
    buildInfo.sType         = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR;
    buildInfo.type          = VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR;
    buildInfo.flags         = buildFlags;
    buildInfo.mode          = VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR;
    buildInfo.geometryCount = (uint32_t)geometries.size();
    buildInfo.pGeometries   = geometries.data();

    VkAccelerationStructureBuildSizesInfoKHR sizeInfo{};
    sizeInfo.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR;
    pfnGetAccelerationStructureBuildSizesKHR(d->device,
        VK_ACCELERATION_STRUCTURE_BUILD_TYPE_DEVICE_KHR,
        &buildInfo, primitiveCounts.data(), &sizeInfo);

    VkBuffer       buf = VK_NULL_HANDLE;
    VkDeviceMemory mem = VK_NULL_HANDLE;
    if (!allocDeviceLocalBuffer(d->device, d->physicalDevice,
                                sizeInfo.accelerationStructureSize,
                                VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR
                                | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
                                buf, mem)) {
        LOG_DEBUG("createBLAS: backing buffer allocation failed");
        return nullptr;
    }

    VkAccelerationStructureCreateInfoKHR asCI{};
    asCI.sType  = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_CREATE_INFO_KHR;
    asCI.buffer = buf;
    asCI.size   = sizeInfo.accelerationStructureSize;
    asCI.type   = VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR;

    VkAccelerationStructureKHR as = VK_NULL_HANDLE;
    if (pfnCreateAccelerationStructureKHR(d->device, &asCI, nullptr, &as) != VK_SUCCESS) {
        vkFreeMemory(d->device, mem, nullptr);
        vkDestroyBuffer(d->device, buf, nullptr);
        return nullptr;
    }

    VkAccelerationStructureDeviceAddressInfoKHR addrInfo{};
    addrInfo.sType                 = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_DEVICE_ADDRESS_INFO_KHR;
    addrInfo.accelerationStructure = as;
    VkDeviceAddress deviceAddr     = pfnGetAccelerationStructureDeviceAddressKHR(d->device, &addrInfo);

    auto *handle                    = new AccelerationStructureHandle();
    handle->owner                 = d;
    handle->device                  = d->device;
    handle->accelerationStructure   = as;
    handle->buffer                  = buf;
    handle->memory                  = mem;
    handle->buildScratchSize        = sizeInfo.buildScratchSize;
    handle->updateScratchSize       = sizeInfo.updateScratchSize;
    handle->deviceAddress           = deviceAddr;
    handle->type                    = VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR;
    if (bf & (int)AccelerationStructureBuildFlag::allowCompaction)
        handle->compactedSizeQuery = createCompactedSizeQuery(d->device);

    return std::shared_ptr<AccelerationStructure>(new AccelerationStructure(handle));
}

std::shared_ptr<AccelerationStructure>
Device::createTopLevelAccelerationStructure(
    const TopLevelAccelerationStructureDescriptor &descriptor)
{
    auto *d = (DeviceData *)native;
    if (!d->rayTracingEnabled) return nullptr;

    uint32_t instanceCount = (uint32_t)descriptor.instances.size();

    VkAccelerationStructureGeometryInstancesDataKHR instancesData{};
    instancesData.sType           = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_INSTANCES_DATA_KHR;
    instancesData.arrayOfPointers = VK_FALSE;

    VkAccelerationStructureGeometryKHR geom{};
    geom.sType                           = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR;
    geom.geometryType                    = VK_GEOMETRY_TYPE_INSTANCES_KHR;
    geom.geometry.instances              = instancesData;

    VkBuildAccelerationStructureFlagsKHR buildFlags = 0;
    auto bf = (int)descriptor.buildFlags;
    if (bf & (int)AccelerationStructureBuildFlag::preferFastTrace) buildFlags |= VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR;
    if (bf & (int)AccelerationStructureBuildFlag::preferFastBuild) buildFlags |= VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_BUILD_BIT_KHR;
    if (bf & (int)AccelerationStructureBuildFlag::allowUpdate)     buildFlags |= VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_UPDATE_BIT_KHR;
    if (bf & (int)AccelerationStructureBuildFlag::allowCompaction)  buildFlags |= VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_COMPACTION_BIT_KHR;

    VkAccelerationStructureBuildGeometryInfoKHR buildInfo{};
    buildInfo.sType         = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR;
    buildInfo.type          = VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR;
    buildInfo.flags         = buildFlags;
    buildInfo.mode          = VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR;
    buildInfo.geometryCount = 1;
    buildInfo.pGeometries   = &geom;

    VkAccelerationStructureBuildSizesInfoKHR sizeInfo{};
    sizeInfo.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR;
    pfnGetAccelerationStructureBuildSizesKHR(d->device,
        VK_ACCELERATION_STRUCTURE_BUILD_TYPE_DEVICE_KHR,
        &buildInfo, &instanceCount, &sizeInfo);

    VkBuffer       buf = VK_NULL_HANDLE;
    VkDeviceMemory mem = VK_NULL_HANDLE;
    if (!allocDeviceLocalBuffer(d->device, d->physicalDevice,
                                sizeInfo.accelerationStructureSize,
                                VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR
                                | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
                                buf, mem)) {
        LOG_DEBUG("createTLAS: backing buffer allocation failed");
        return nullptr;
    }

    VkAccelerationStructureCreateInfoKHR asCI{};
    asCI.sType  = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_CREATE_INFO_KHR;
    asCI.buffer = buf;
    asCI.size   = sizeInfo.accelerationStructureSize;
    asCI.type   = VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR;

    VkAccelerationStructureKHR as = VK_NULL_HANDLE;
    if (pfnCreateAccelerationStructureKHR(d->device, &asCI, nullptr, &as) != VK_SUCCESS) {
        vkFreeMemory(d->device, mem, nullptr);
        vkDestroyBuffer(d->device, buf, nullptr);
        return nullptr;
    }

    VkAccelerationStructureDeviceAddressInfoKHR addrInfo{};
    addrInfo.sType                 = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_DEVICE_ADDRESS_INFO_KHR;
    addrInfo.accelerationStructure = as;
    VkDeviceAddress deviceAddr     = pfnGetAccelerationStructureDeviceAddressKHR(d->device, &addrInfo);

    auto *handle                  = new AccelerationStructureHandle();
    handle->owner                 = d;
    handle->device                = d->device;
    handle->accelerationStructure = as;
    handle->buffer                = buf;
    handle->memory                = mem;
    handle->buildScratchSize      = sizeInfo.buildScratchSize;
    handle->updateScratchSize     = sizeInfo.updateScratchSize;
    handle->deviceAddress         = deviceAddr;
    handle->type                  = VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR;
    if (bf & (int)AccelerationStructureBuildFlag::allowCompaction)
        handle->compactedSizeQuery = createCompactedSizeQuery(d->device);

    return std::shared_ptr<AccelerationStructure>(new AccelerationStructure(handle));
}

std::shared_ptr<AccelerationStructure>
Device::createCompactedAccelerationStructure(std::shared_ptr<AccelerationStructure> source)
{
    auto *d = (DeviceData *)native;
    if (!d->rayTracingEnabled || !source || !source->native) return nullptr;
    const uint64_t size = source->getCompactedSize();
    if (size == 0) return nullptr;
    auto *src = (AccelerationStructureHandle *)source->native;

    VkBuffer       buf = VK_NULL_HANDLE;
    VkDeviceMemory mem = VK_NULL_HANDLE;
    if (!allocDeviceLocalBuffer(d->device, d->physicalDevice, size,
                                VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR
                                | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
                                buf, mem)) {
        LOG_DEBUG("createCompactedAccelerationStructure: backing buffer allocation failed");
        return nullptr;
    }

    VkAccelerationStructureCreateInfoKHR asCI{};
    asCI.sType  = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_CREATE_INFO_KHR;
    asCI.buffer = buf;
    asCI.size   = size;
    asCI.type   = src->type;

    VkAccelerationStructureKHR as = VK_NULL_HANDLE;
    if (pfnCreateAccelerationStructureKHR(d->device, &asCI, nullptr, &as) != VK_SUCCESS) {
        vkFreeMemory(d->device, mem, nullptr);
        vkDestroyBuffer(d->device, buf, nullptr);
        return nullptr;
    }

    VkAccelerationStructureDeviceAddressInfoKHR addrInfo{};
    addrInfo.sType                 = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_DEVICE_ADDRESS_INFO_KHR;
    addrInfo.accelerationStructure = as;

    auto *handle                  = new AccelerationStructureHandle();
    handle->owner                 = d;
    handle->device                = d->device;
    handle->accelerationStructure = as;
    handle->buffer                = buf;
    handle->memory                = mem;
    handle->buildScratchSize      = src->buildScratchSize;
    handle->updateScratchSize     = src->updateScratchSize;
    handle->deviceAddress         = pfnGetAccelerationStructureDeviceAddressKHR(d->device, &addrInfo);
    handle->type                  = src->type;
    handle->compacted             = true;
    return std::shared_ptr<AccelerationStructure>(new AccelerationStructure(handle));
}

std::shared_ptr<RayTracingPipeline>
Device::createRayTracingPipeline(const RayTracingPipelineDescriptor &descriptor)
{
    detail::WaitScope wait("Device::createRayTracingPipeline");  // for the shader compiler
    auto *d = (DeviceData *)native;
    if (!d->rayTracingEnabled) return nullptr;

    // --- Query RT pipeline properties for SBT alignment ---
    VkPhysicalDeviceRayTracingPipelinePropertiesKHR rtProps{};
    rtProps.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_TRACING_PIPELINE_PROPERTIES_KHR;
    VkPhysicalDeviceProperties2 props2{};
    props2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
    props2.pNext = &rtProps;
    vkGetPhysicalDeviceProperties2(d->physicalDevice, &props2);

    const uint32_t handleSize      = rtProps.shaderGroupHandleSize;
    const uint32_t handleAlignment = rtProps.shaderGroupHandleAlignment;
    const uint32_t baseAlignment   = rtProps.shaderGroupBaseAlignment;

    auto alignUp = [](uint32_t val, uint32_t align) -> uint32_t {
        return (val + align - 1) & ~(align - 1);
    };
    const uint32_t handleSizeAligned = alignUp(handleSize, handleAlignment);

    // --- Build shader stages and groups ---
    std::vector<VkPipelineShaderStageCreateInfo>       stages;
    std::vector<VkRayTracingShaderGroupCreateInfoKHR>  groups;

    auto addStage = [&](const RayTracingShaderDescriptor &s, VkShaderStageFlagBits stage) -> uint32_t {
        VkPipelineShaderStageCreateInfo si{};
        si.sType  = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        si.stage  = stage;
        si.module = ((ShaderModuleHandle *)s.module->native)->shaderModule;
        si.pName  = s.entryPoint.c_str();
        stages.push_back(si);
        return (uint32_t)stages.size() - 1;
    };

    // Ray generation group
    {
        uint32_t idx = addStage(descriptor.rayGeneration, VK_SHADER_STAGE_RAYGEN_BIT_KHR);
        VkRayTracingShaderGroupCreateInfoKHR g{};
        g.sType              = VK_STRUCTURE_TYPE_RAY_TRACING_SHADER_GROUP_CREATE_INFO_KHR;
        g.type               = VK_RAY_TRACING_SHADER_GROUP_TYPE_GENERAL_KHR;
        g.generalShader      = idx;
        g.closestHitShader   = VK_SHADER_UNUSED_KHR;
        g.anyHitShader       = VK_SHADER_UNUSED_KHR;
        g.intersectionShader = VK_SHADER_UNUSED_KHR;
        groups.push_back(g);
    }

    // Miss groups
    uint32_t missGroupCount = (uint32_t)descriptor.missShaders.size();
    for (const auto &m : descriptor.missShaders) {
        uint32_t idx = addStage(m, VK_SHADER_STAGE_MISS_BIT_KHR);
        VkRayTracingShaderGroupCreateInfoKHR g{};
        g.sType              = VK_STRUCTURE_TYPE_RAY_TRACING_SHADER_GROUP_CREATE_INFO_KHR;
        g.type               = VK_RAY_TRACING_SHADER_GROUP_TYPE_GENERAL_KHR;
        g.generalShader      = idx;
        g.closestHitShader   = VK_SHADER_UNUSED_KHR;
        g.anyHitShader       = VK_SHADER_UNUSED_KHR;
        g.intersectionShader = VK_SHADER_UNUSED_KHR;
        groups.push_back(g);
    }

    // Hit groups
    uint32_t hitGroupCount = (uint32_t)descriptor.hitGroups.size();
    for (const auto &hg : descriptor.hitGroups) {
        VkRayTracingShaderGroupCreateInfoKHR g{};
        g.sType              = VK_STRUCTURE_TYPE_RAY_TRACING_SHADER_GROUP_CREATE_INFO_KHR;
        g.generalShader      = VK_SHADER_UNUSED_KHR;
        g.closestHitShader   = VK_SHADER_UNUSED_KHR;
        g.anyHitShader       = VK_SHADER_UNUSED_KHR;
        g.intersectionShader = VK_SHADER_UNUSED_KHR;

        bool isProcedural = hg.intersection.has_value();
        g.type = isProcedural
                 ? VK_RAY_TRACING_SHADER_GROUP_TYPE_PROCEDURAL_HIT_GROUP_KHR
                 : VK_RAY_TRACING_SHADER_GROUP_TYPE_TRIANGLES_HIT_GROUP_KHR;

        if (hg.closestHit.has_value())
            g.closestHitShader = addStage(*hg.closestHit, VK_SHADER_STAGE_CLOSEST_HIT_BIT_KHR);
        if (hg.anyHit.has_value())
            g.anyHitShader = addStage(*hg.anyHit, VK_SHADER_STAGE_ANY_HIT_BIT_KHR);
        if (hg.intersection.has_value())
            g.intersectionShader = addStage(*hg.intersection, VK_SHADER_STAGE_INTERSECTION_BIT_KHR);
        groups.push_back(g);
    }

    // --- Get pipeline layout ---
    VkPipelineLayout pipelineLayout = VK_NULL_HANDLE;
    if (descriptor.layout) {
        auto *plh = (PipelineLayoutHandle *)descriptor.layout->native;
        pipelineLayout = plh->layout;
    } else {
        VkPipelineLayoutCreateInfo plci{};
        plci.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
        vkCreatePipelineLayout(d->device, &plci, nullptr, &pipelineLayout);
    }

    // --- Create RT pipeline ---
    VkRayTracingPipelineCreateInfoKHR rtci{};
    rtci.sType                        = VK_STRUCTURE_TYPE_RAY_TRACING_PIPELINE_CREATE_INFO_KHR;
    rtci.stageCount                   = (uint32_t)stages.size();
    rtci.pStages                      = stages.data();
    rtci.groupCount                   = (uint32_t)groups.size();
    rtci.pGroups                      = groups.data();
    rtci.maxPipelineRayRecursionDepth = descriptor.maxRecursionDepth;
    rtci.layout                       = pipelineLayout;

    VkPipeline pipeline = VK_NULL_HANDLE;
    if (pfnCreateRayTracingPipelinesKHR(d->device, VK_NULL_HANDLE, d->pipelineCache.get(),
                                        1, &rtci, nullptr, &pipeline) != VK_SUCCESS) {
        LOG_DEBUG("createRayTracingPipeline: vkCreateRayTracingPipelinesKHR failed");
        return nullptr;
    }

    d->pipelineCache.changed();

    // --- Build Shader Binding Table ---
    const uint32_t groupCount   = (uint32_t)groups.size();
    const uint32_t sbtStride    = handleSizeAligned;

    // Compute per-region sizes (aligned to baseAlignment).
    uint32_t rgenSize = alignUp(sbtStride * 1,             baseAlignment);
    uint32_t missSize = alignUp(sbtStride * missGroupCount, baseAlignment);
    uint32_t hitSize  = alignUp(sbtStride * hitGroupCount,  baseAlignment);
    uint32_t sbtSize  = rgenSize + missSize + hitSize;

    // Allocate host-visible buffer for uploading handles.
    std::vector<uint8_t> handles(handleSize * groupCount);
    if (pfnGetRayTracingShaderGroupHandlesKHR(d->device, pipeline, 0, groupCount,
                                              handles.size(), handles.data()) != VK_SUCCESS) {
        vkDestroyPipeline(d->device, pipeline, nullptr);
        return nullptr;
    }

    // Allocate GPU-accessible SBT buffer.
    VkBuffer       sbtBuffer = VK_NULL_HANDLE;
    VkDeviceMemory sbtMemory = VK_NULL_HANDLE;
    if (!allocDeviceLocalBuffer(d->device, d->physicalDevice, sbtSize,
                                VK_BUFFER_USAGE_SHADER_BINDING_TABLE_BIT_KHR
                                | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT
                                | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                                sbtBuffer, sbtMemory)) {
        vkDestroyPipeline(d->device, pipeline, nullptr);
        return nullptr;
    }

    // Map and write handles into the SBT.  Since allocDeviceLocalBuffer prefers
    // DEVICE_LOCAL, we upload via a staging buffer on non-UMA devices.
    // For simplicity (Android is typically UMA), try direct mapping first.
    {
        void *mapped = nullptr;
        bool directMap = (vkMapMemory(d->device, sbtMemory, 0, sbtSize, 0, &mapped) == VK_SUCCESS);
        if (directMap) {
            uint8_t *dst = (uint8_t *)mapped;
            // rgen (group 0)
            memcpy(dst, handles.data(), handleSize);
            // miss (groups 1 .. 1+missGroupCount-1)
            for (uint32_t i = 0; i < missGroupCount; i++)
                memcpy(dst + rgenSize + i * sbtStride,
                       handles.data() + (1 + i) * handleSize, handleSize);
            // hit  (groups 1+missGroupCount .. end)
            for (uint32_t i = 0; i < hitGroupCount; i++)
                memcpy(dst + rgenSize + missSize + i * sbtStride,
                       handles.data() + (1 + missGroupCount + i) * handleSize, handleSize);
            vkUnmapMemory(d->device, sbtMemory);
        }
        // If mapping fails (pure DEVICE_LOCAL) the SBT will be zero; the user should
        // check Feature::raytracing and only use this on supported hardware.
    }

    VkDeviceAddress sbtAddr = getBufferDeviceAddr(d->device, sbtBuffer);

    auto *h = new RayTracingPipelineHandle();
    h->owner          = d;
    h->device         = d->device;
    h->pipeline       = pipeline;
    h->pipelineLayout = pipelineLayout;
    h->layoutRef      = descriptor.layout;
    h->sbtBuffer      = sbtBuffer;
    h->sbtMemory      = sbtMemory;

    h->rgenRegion.deviceAddress = sbtAddr;
    h->rgenRegion.stride        = sbtStride;
    h->rgenRegion.size          = rgenSize;

    h->missRegion.deviceAddress = sbtAddr + rgenSize;
    h->missRegion.stride        = sbtStride;
    h->missRegion.size          = missSize;

    h->hitRegion.deviceAddress  = sbtAddr + rgenSize + missSize;
    h->hitRegion.stride         = sbtStride;
    h->hitRegion.size           = hitSize;

    // callRegion is unused (no callable shaders).

    return std::shared_ptr<RayTracingPipeline>(new RayTracingPipeline(h));
}