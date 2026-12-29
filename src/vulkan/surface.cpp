#include "linux_wsi.hpp"  // first: defines CAMPELLO_GPU_X11 / CAMPELLO_GPU_WAYLAND
#include <campello_gpu/surface.hpp>
#include <campello_gpu/device.hpp>
#include <campello_gpu/texture_view.hpp>
#include <campello_gpu/command_buffer.hpp>
#include <campello_gpu/platform/linux_surface.hpp>
#include "common.hpp"
#include "surface_handle.hpp"
#include "texture_view_handle.hpp"
#include "command_buffer_handle.hpp"

#include <algorithm>
#include <utility>

#ifdef __ANDROID__
#include <vulkan/vulkan_android.h>
#endif
#ifdef __OHOS__
#include <native_window/external_window.h>
#include <vulkan/vulkan_ohos.h>
#endif

using namespace systems::leal::campello_gpu;

PixelFormat nativeToPixelFormat(VkFormat format);  // device.cpp

// How frames are queued for the display.
//
// Android: in order (FIFO), with room for one more. MAILBOX shows only the
// newest finished frame, so of two that finish within one refresh the first
// is thrown away: its movement is skipped, and the refresh that had no frame
// ready before showed the last one twice. In a game on a Galaxy Tab S7 FE
// (CampelloCity, 50-60 frames/s) 16% of the frames moved the camera by a
// wrong step with MAILBOX, 10% with FIFO and 3 images, 8% with FIFO and 4;
// the frame rate was the same. Frames start with the display's refresh there,
// so the queue doesn't grow.
//
// Elsewhere MAILBOX, where there is one: an application that draws as fast as
// it can isn't held back to the display's rate.
#ifdef __ANDROID__
static constexpr VkPresentModeKHR kSurfacePresentMode = VK_PRESENT_MODE_FIFO_KHR;
static constexpr uint32_t         kSurfaceImages      = 4;
#else
static constexpr VkPresentModeKHR kSurfacePresentMode = VK_PRESENT_MODE_MAILBOX_KHR;
static constexpr uint32_t         kSurfaceImages      = 3;  // see recreateSwapchain()
#endif

// Surface::native points at a heap-allocated shared_ptr<SurfaceData>: command
// buffers that carry a present (CommandBufferHandle::surfacePresents) share
// ownership, so a window closing between schedulePresent() and submit() can't
// free the swapchain under them.
namespace {

std::shared_ptr<SurfaceData> &surfaceRef(void *native) {
    return *static_cast<std::shared_ptr<SurfaceData> *>(native);
}

VkSurfaceKHR createPlatformSurface(void *nativeWindow) {
    VkSurfaceKHR surface = VK_NULL_HANDLE;
#ifdef __ANDROID__
    VkAndroidSurfaceCreateInfoKHR info{};
    info.sType  = VK_STRUCTURE_TYPE_ANDROID_SURFACE_CREATE_INFO_KHR;
    info.window = static_cast<ANativeWindow *>(nativeWindow);
    if (vkCreateAndroidSurfaceKHR(getInstance(), &info, nullptr, &surface) != VK_SUCCESS)
        return VK_NULL_HANDLE;
#elif defined(__OHOS__)
    VkSurfaceCreateInfoOHOS info{};
    info.sType  = VK_STRUCTURE_TYPE_SURFACE_CREATE_INFO_OHOS;
    info.window = static_cast<OHNativeWindow *>(nativeWindow);
    if (vkCreateSurfaceOHOS(getInstance(), &info, nullptr, &surface) != VK_SUCCESS)
        return VK_NULL_HANDLE;
#else
    auto *surfInfo = static_cast<LinuxSurfaceInfo *>(nativeWindow);
#if CAMPELLO_GPU_X11
    if (surfInfo->api == LinuxWindowApi::x11) {
        VkXlibSurfaceCreateInfoKHR xinfo{};
        xinfo.sType  = VK_STRUCTURE_TYPE_XLIB_SURFACE_CREATE_INFO_KHR;
        xinfo.dpy    = (Display *)surfInfo->display;
        xinfo.window = (Window)(uintptr_t)surfInfo->window;
        if (vkCreateXlibSurfaceKHR(getInstance(), &xinfo, nullptr, &surface) != VK_SUCCESS)
            return VK_NULL_HANDLE;
        return surface;
    }
#endif
#if CAMPELLO_GPU_WAYLAND
    if (surfInfo->api == LinuxWindowApi::wayland) {
        VkWaylandSurfaceCreateInfoKHR winfo{};
        winfo.sType   = VK_STRUCTURE_TYPE_WAYLAND_SURFACE_CREATE_INFO_KHR;
        winfo.display = (wl_display *)surfInfo->display;
        winfo.surface = (wl_surface *)surfInfo->window;
        if (vkCreateWaylandSurfaceKHR(getInstance(), &winfo, nullptr, &surface) != VK_SUCCESS)
            return VK_NULL_HANDLE;
        return surface;
    }
#endif
    (void)surfInfo;
#endif
    return surface;
}

// Same preference order as the legacy swapchain in Device creation (BGRA8,
// then RGBA8, both sRGB-nonlinear), so render pipelines built for one are
// compatible with the other and with every other surface on this device.
VkSurfaceFormatKHR chooseFormat(VkPhysicalDevice gpu, VkSurfaceKHR surface) {
    uint32_t count = 0;
    vkGetPhysicalDeviceSurfaceFormatsKHR(gpu, surface, &count, nullptr);
    std::vector<VkSurfaceFormatKHR> formats(count);
    if (count) vkGetPhysicalDeviceSurfaceFormatsKHR(gpu, surface, &count, formats.data());
    if (formats.empty()) return VkSurfaceFormatKHR{VK_FORMAT_UNDEFINED, VK_COLOR_SPACE_SRGB_NONLINEAR_KHR};
    for (VkFormat want : {VK_FORMAT_B8G8R8A8_UNORM, VK_FORMAT_R8G8B8A8_UNORM}) {
        for (const auto &f : formats) {
            if (f.format == want && f.colorSpace == VK_COLOR_SPACE_SRGB_NONLINEAR_KHR) return f;
        }
    }
    return formats[0];
}

void destroySwapchainObjects(SurfaceData *s, bool destroySwapchain) {
    // Front-buffer back image and copy commands (the pool frees the buffers).
    if (s->copyPool)   vkDestroyCommandPool(s->device, s->copyPool, nullptr);
    if (s->backView)   vkDestroyImageView(s->device, s->backView, nullptr);
    if (s->backImage)  vkDestroyImage(s->device, s->backImage, nullptr);
    if (s->backMemory) vkFreeMemory(s->device, s->backMemory, nullptr);
    s->copyPool   = VK_NULL_HANDLE;
    s->backView   = VK_NULL_HANDLE;
    s->backImage  = VK_NULL_HANDLE;
    s->backMemory = VK_NULL_HANDLE;
    s->copyCmds[0] = s->copyCmds[1] = VK_NULL_HANDLE;

    for (auto v : s->views)          vkDestroyImageView(s->device, v, nullptr);
    for (auto sem : s->renderFinished) vkDestroySemaphore(s->device, sem, nullptr);
    s->views.clear();
    s->renderFinished.clear();
    s->images.clear();
    for (uint32_t i = 0; i < SurfaceData::kSlots; ++i) {
        if (s->acquireSemaphores[i]) vkDestroySemaphore(s->device, s->acquireSemaphores[i], nullptr);
        if (s->slotDone[i])          vkDestroySemaphore(s->device, s->slotDone[i], nullptr);
        if (s->slotFences[i])        vkDestroyFence(s->device, s->slotFences[i], nullptr);
        s->acquireSemaphores[i] = VK_NULL_HANDLE;
        s->slotDone[i]          = VK_NULL_HANDLE;
        s->slotFences[i]        = VK_NULL_HANDLE;
    }
    if (destroySwapchain && s->swapchain) {
        vkDestroySwapchainKHR(s->device, s->swapchain, nullptr);
        s->swapchain = VK_NULL_HANDLE;
    }
}

// (Re)builds the swapchain and every per-swapchain/per-slot sync object.
// Caller holds s->mutex. The queue is drained first (under gpu_mutex), so no
// submission still references the old images or semaphores; this is the same
// "only on resize/out-of-date" cost the legacy recreateSwapchain() pays with
// vkDeviceWaitIdle. Recreating the acquire semaphores also discards the
// signal of an abandoned acquisition, which could otherwise never be waited.
bool supportsSharedDemandRefresh(DeviceData *dd, VkSurfaceKHR surface);
bool buildFrontBufferCopy(SurfaceData *s);

bool buildSwapchainImpl(SurfaceData *s) {
    DeviceData *dd = s->deviceData;
    {
        // The wait first, without gpu_mutex, so other threads can submit.
        dd->transfers.waitForAll("Surface::acquireNextTexture");
        auto lock = dd->lockQueues();
        dd->waitQueuesIdle();
    }
    s->acquired = false;
    s->acquiredView.reset();
    s->sharedPresent      = false;
    s->sharedTransitioned = false;

    VkSurfaceCapabilitiesKHR caps{};
    if (vkGetPhysicalDeviceSurfaceCapabilitiesKHR(dd->physicalDevice, s->surface, &caps) != VK_SUCCESS)
        return false;

    VkExtent2D extent = caps.currentExtent;
#ifdef __ANDROID__
    // Android: the window's own size is authoritative. currentExtent can
    // still report the old size when a resize or rotation is handled (it
    // follows the buffers already queued), and a swapchain left at the old
    // size is never reported out of date there: the compositor just scales
    // it, so the app's frames came out cropped after rotating. Any buffer
    // size is valid (it is scaled to the window), so take the window's.
    if (s->window) {
        const int32_t w = ANativeWindow_getWidth(s->window);
        const int32_t h = ANativeWindow_getHeight(s->window);
        if (w > 0 && h > 0) extent = {static_cast<uint32_t>(w), static_cast<uint32_t>(h)};
    }
#endif
#ifdef __OHOS__
    // HarmonyOS: an XComponent reports its size to the app
    // (OnSurfaceCreated / OnSurfaceChanged), which passes it to
    // createSurface() / resize(). Prefer it: the window only knows the size
    // of its buffers, which may still be the old one after a resize.
    if (s->requestedExtent.width > 0 && s->requestedExtent.height > 0) extent = s->requestedExtent;
#endif
    if (extent.width == UINT32_MAX) {
        extent = s->requestedExtent;
    }
    extent.width  = std::clamp(extent.width,  caps.minImageExtent.width,  caps.maxImageExtent.width);
    extent.height = std::clamp(extent.height, caps.minImageExtent.height, caps.maxImageExtent.height);
    VkSwapchainKHR oldSwapchain = s->swapchain;
    destroySwapchainObjects(s, /*destroySwapchain=*/false);
    s->extent = extent;
    if (extent.width == 0 || extent.height == 0) {
        // Minimised: keep no swapchain; acquire returns nullptr until resized.
        if (oldSwapchain) vkDestroySwapchainKHR(s->device, oldSwapchain, nullptr);
        s->swapchain = VK_NULL_HANDLE;
        return false;
    }

    VkSwapchainCreateInfoKHR sci{};
    sci.sType = VK_STRUCTURE_TYPE_SWAPCHAIN_CREATE_INFO_KHR;
    sci.surface = s->surface;
    {
        uint32_t count = std::max(caps.minImageCount, kSurfaceImages);
        if (caps.maxImageCount > 0) count = std::min(count, caps.maxImageCount);
        sci.minImageCount = count;
    }
    sci.imageFormat      = s->format.format;
    sci.imageColorSpace  = s->format.colorSpace;
    sci.imageExtent      = extent;
    sci.imageArrayLayers = 1;
    sci.imageUsage       = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
    sci.imageSharingMode = VK_SHARING_MODE_EXCLUSIVE;
    // IDENTITY whenever supported, never pre-rotated: see the long comment on
    // VK_SUBOPTIMAL_KHR in Device::submit() for why SUBOPTIMAL is ignored.
    sci.preTransform = (caps.supportedTransforms & VK_SURFACE_TRANSFORM_IDENTITY_BIT_KHR)
                           ? VK_SURFACE_TRANSFORM_IDENTITY_BIT_KHR
                           : caps.currentTransform;
    sci.compositeAlpha = VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR;
    for (auto flag : {VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR, VK_COMPOSITE_ALPHA_INHERIT_BIT_KHR,
                      VK_COMPOSITE_ALPHA_PRE_MULTIPLIED_BIT_KHR, VK_COMPOSITE_ALPHA_POST_MULTIPLIED_BIT_KHR}) {
        if (caps.supportedCompositeAlpha & flag) { sci.compositeAlpha = flag; break; }
    }
    sci.presentMode  = choosePresentMode(dd->physicalDevice, s->surface, kSurfacePresentMode);
    const bool shared = s->frontBufferRequested && supportsSharedDemandRefresh(dd, s->surface);
    if (shared) {
        // One image, shared with the display, written only by the copy from
        // the back image (see SurfaceData).
        sci.presentMode   = VK_PRESENT_MODE_SHARED_DEMAND_REFRESH_KHR;
        sci.minImageCount = 1;
        sci.imageUsage    = VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    }
    sci.clipped      = VK_TRUE;
    sci.oldSwapchain = oldSwapchain;

    VkSwapchainKHR swapchain = VK_NULL_HANDLE;
    VkResult r = vkCreateSwapchainKHR(s->device, &sci, nullptr, &swapchain);
    if (oldSwapchain) vkDestroySwapchainKHR(s->device, oldSwapchain, nullptr);
    s->swapchain = VK_NULL_HANDLE;
    if (r != VK_SUCCESS) return false;
    s->swapchain = swapchain;
    s->sharedPresent = shared;

    uint32_t imageCount = 0;
    vkGetSwapchainImagesKHR(s->device, swapchain, &imageCount, nullptr);
    s->images.resize(imageCount);
    vkGetSwapchainImagesKHR(s->device, swapchain, &imageCount, s->images.data());

    VkSemaphoreCreateInfo semInfo{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
    s->views.assign(imageCount, VK_NULL_HANDLE);
    s->renderFinished.assign(imageCount, VK_NULL_HANDLE);
    for (uint32_t i = 0; i < imageCount; ++i) {
        VkImageViewCreateInfo vi{};
        vi.sType            = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
        vi.image            = s->images[i];
        vi.viewType         = VK_IMAGE_VIEW_TYPE_2D;
        vi.format           = s->format.format;
        vi.components       = {VK_COMPONENT_SWIZZLE_IDENTITY, VK_COMPONENT_SWIZZLE_IDENTITY,
                               VK_COMPONENT_SWIZZLE_IDENTITY, VK_COMPONENT_SWIZZLE_IDENTITY};
        vi.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        // A front-buffered (shared) image is only a copy destination: no view.
        if (!shared && vkCreateImageView(s->device, &vi, nullptr, &s->views[i]) != VK_SUCCESS) return false;
        if (vkCreateSemaphore(s->device, &semInfo, nullptr, &s->renderFinished[i]) != VK_SUCCESS) return false;
    }

    VkFenceCreateInfo fenceInfo{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
    fenceInfo.flags = VK_FENCE_CREATE_SIGNALED_BIT;
    for (uint32_t i = 0; i < SurfaceData::kSlots; ++i) {
        if (vkCreateSemaphore(s->device, &semInfo, nullptr, &s->acquireSemaphores[i]) != VK_SUCCESS ||
            vkCreateSemaphore(s->device, &semInfo, nullptr, &s->slotDone[i]) != VK_SUCCESS ||
            vkCreateFence(s->device, &fenceInfo, nullptr, &s->slotFences[i]) != VK_SUCCESS) {
            return false;
        }
    }
    s->nextSlot = 0;
    if (shared && !buildFrontBufferCopy(s)) return false;
    return true;
}

// Front-buffer mode: the back image frames are drawn into, and the two
// prerecorded command buffers that copy it into the shared image (see
// SurfaceData). Caller holds s->mutex, after the swapchain was built.
bool buildFrontBufferCopy(SurfaceData *s) {
    DeviceData *dd = s->deviceData;
    const VkImage front = s->images[0];

    VkImageCreateInfo ii{};
    ii.sType         = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
    ii.imageType     = VK_IMAGE_TYPE_2D;
    ii.format        = s->format.format;
    ii.extent        = {s->extent.width, s->extent.height, 1};
    ii.mipLevels     = 1;
    ii.arrayLayers   = 1;
    ii.samples       = VK_SAMPLE_COUNT_1_BIT;
    ii.tiling        = VK_IMAGE_TILING_OPTIMAL;
    ii.usage         = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
    ii.sharingMode   = VK_SHARING_MODE_EXCLUSIVE;
    ii.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    if (vkCreateImage(s->device, &ii, nullptr, &s->backImage) != VK_SUCCESS) return false;

    VkMemoryRequirements req{};
    vkGetImageMemoryRequirements(s->device, s->backImage, &req);
    VkMemoryAllocateInfo ai{};
    ai.sType           = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    ai.allocationSize  = req.size;
    ai.memoryTypeIndex = findMemoryTypeIndex(req.memoryTypeBits, dd->memoryProperties,
                                             VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    if (ai.memoryTypeIndex == UINT32_MAX) return false;
    if (vkAllocateMemory(s->device, &ai, nullptr, &s->backMemory) != VK_SUCCESS) return false;
    if (vkBindImageMemory(s->device, s->backImage, s->backMemory, 0) != VK_SUCCESS) return false;

    VkImageViewCreateInfo vi{};
    vi.sType            = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
    vi.image            = s->backImage;
    vi.viewType         = VK_IMAGE_VIEW_TYPE_2D;
    vi.format           = s->format.format;
    vi.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    if (vkCreateImageView(s->device, &vi, nullptr, &s->backView) != VK_SUCCESS) return false;

    VkCommandPoolCreateInfo pi{};
    pi.sType            = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
    pi.queueFamilyIndex = dd->queueFamilyIndex;
    if (vkCreateCommandPool(s->device, &pi, nullptr, &s->copyPool) != VK_SUCCESS) return false;
    VkCommandBufferAllocateInfo cai{};
    cai.sType              = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    cai.commandPool        = s->copyPool;
    cai.level              = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cai.commandBufferCount = 2;
    if (vkAllocateCommandBuffers(s->device, &cai, s->copyCmds) != VK_SUCCESS) return false;

    for (int first = 1; first >= 0; --first) {
        VkCommandBuffer cb = s->copyCmds[first ? 0 : 1];
        VkCommandBufferBeginInfo bi{};
        bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        bi.flags = VK_COMMAND_BUFFER_USAGE_SIMULTANEOUS_USE_BIT;  // resubmitted every frame
        vkBeginCommandBuffer(cb, &bi);

        // The frame's render passes left the back image in
        // TRANSFER_SRC_OPTIMAL (earlier in submission order on this queue);
        // the previous copy wrote the front image.
        VkMemoryBarrier mb{};
        mb.sType         = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
        mb.srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
        mb.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
        VkImageMemoryBarrier fb{};
        fb.sType               = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
        fb.srcAccessMask       = VK_ACCESS_TRANSFER_WRITE_BIT;
        fb.dstAccessMask       = VK_ACCESS_TRANSFER_WRITE_BIT;
        fb.oldLayout           = first ? VK_IMAGE_LAYOUT_UNDEFINED : VK_IMAGE_LAYOUT_SHARED_PRESENT_KHR;
        fb.newLayout           = VK_IMAGE_LAYOUT_SHARED_PRESENT_KHR;
        fb.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        fb.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        fb.image               = front;
        fb.subresourceRange    = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        vkCmdPipelineBarrier(cb,
                             VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                             VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1, &mb, 0, nullptr, 1, &fb);

        VkImageCopy region{};
        region.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        region.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        region.extent         = {s->extent.width, s->extent.height, 1};
        vkCmdCopyImage(cb, s->backImage, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                       front, VK_IMAGE_LAYOUT_SHARED_PRESENT_KHR, 1, &region);

        // The next frame's render pass overwrites the back image: it must
        // wait for this copy to have read it.
        VkMemoryBarrier after{};
        after.sType         = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
        after.srcAccessMask = VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
        after.dstAccessMask = 0;
        vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                             0, 1, &after, 0, nullptr, 0, nullptr);
        if (vkEndCommandBuffer(cb) != VK_SUCCESS) return false;
    }
    return true;
}

// VK_PRESENT_MODE_SHARED_DEMAND_REFRESH_KHR offered for this surface (and the
// device enabled VK_KHR_shared_presentable_image).
bool supportsSharedDemandRefresh(DeviceData *dd, VkSurfaceKHR surface) {
    if (!dd->sharedPresentEnabled) return false;
    uint32_t count = 0;
    vkGetPhysicalDeviceSurfacePresentModesKHR(dd->physicalDevice, surface, &count, nullptr);
    std::vector<VkPresentModeKHR> modes(count);
    if (count) vkGetPhysicalDeviceSurfacePresentModesKHR(dd->physicalDevice, surface, &count, modes.data());
    if (std::find(modes.begin(), modes.end(), VK_PRESENT_MODE_SHARED_DEMAND_REFRESH_KHR) == modes.end())
        return false;
    // Frames are copied into the shared image (see SurfaceData): it must
    // accept transfer writes.
    auto getCaps2 = reinterpret_cast<PFN_vkGetPhysicalDeviceSurfaceCapabilities2KHR>(
        vkGetInstanceProcAddr(getInstance(), "vkGetPhysicalDeviceSurfaceCapabilities2KHR"));
    if (!getCaps2) return false;
    VkSharedPresentSurfaceCapabilitiesKHR shared{};
    shared.sType = VK_STRUCTURE_TYPE_SHARED_PRESENT_SURFACE_CAPABILITIES_KHR;
    VkSurfaceCapabilities2KHR caps{};
    caps.sType = VK_STRUCTURE_TYPE_SURFACE_CAPABILITIES_2_KHR;
    caps.pNext = &shared;
    VkPhysicalDeviceSurfaceInfo2KHR info{};
    info.sType   = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SURFACE_INFO_2_KHR;
    info.surface = surface;
    if (getCaps2(dd->physicalDevice, &info, &caps) != VK_SUCCESS) return false;
    return (shared.sharedPresentSupportedUsageFlags & VK_IMAGE_USAGE_TRANSFER_DST_BIT) != 0;
}

// All-or-nothing: on failure no swapchain is left (acquire returns nullptr
// until the next resize()/out-of-date rebuild), never a half-built one.
bool buildSwapchain(SurfaceData *s) {
    if (buildSwapchainImpl(s)) return true;
    destroySwapchainObjects(s, /*destroySwapchain=*/true);
    return false;
}

} // namespace

SurfaceData::~SurfaceData() {
    if (deviceData) {
        deviceData->transfers.waitForAll("Surface::~Surface");
        auto lock = deviceData->lockQueues();
        deviceData->waitQueuesIdle();
    }
    acquiredView.reset();
    destroySwapchainObjects(this, /*destroySwapchain=*/true);
    if (surface) vkDestroySurfaceKHR(getInstance(), surface, nullptr);
#ifdef __ANDROID__
    if (window) ANativeWindow_release(window);
#endif
#ifdef __OHOS__
    if (window) OH_NativeWindow_NativeObjectUnreference(window);
#endif
}

// ── Device::submit() helpers ────────────────────────────────────────────────

void systems::leal::campello_gpu::appendSurfaceSubmitSync(
        const std::vector<SurfacePresent> &presents,
        std::vector<VkSemaphore> &waits,
        std::vector<VkPipelineStageFlags> &waitStages,
        std::vector<VkSemaphore> &signals) {
    for (const auto &p : presents) {
        waits.push_back(p.surface->acquireSemaphores[p.slot]);
        waitStages.push_back(VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT);
        // Front-buffered: the copy into the shared image signals it instead
        // (finishSurfaceSubmits()).
        if (!p.surface->sharedPresent) signals.push_back(p.surface->renderFinished[p.image]);
        signals.push_back(p.surface->slotDone[p.slot]);
    }
}

void systems::leal::campello_gpu::surfaceSubmitFailed(const std::vector<SurfacePresent> &presents) {
    // The acquire semaphores were signaled but never waited, and the
    // images stay acquired: rebuild those swapchains from scratch.
    for (const auto &p : presents) p.surface->needsRecreate = true;
}

void systems::leal::campello_gpu::finishSurfaceSubmits(VkQueue queue, const std::vector<SurfacePresent> &presents) {
    for (const auto &p : presents) {
        SurfaceData *s = p.surface.get();
        // Chained empty submission: signals this slot's fence once the real
        // submission (which signals slotDone) has finished on the GPU.
        vkResetFences(s->device, 1, &s->slotFences[p.slot]);
        VkPipelineStageFlags stage = VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT;
        VkSubmitInfo chained{};
        chained.sType              = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        chained.waitSemaphoreCount = 1;
        chained.pWaitSemaphores    = &s->slotDone[p.slot];
        chained.pWaitDstStageMask  = &stage;
        vkQueueSubmit(queue, 1, &chained, s->slotFences[p.slot]);

        // Front-buffered: copy the frame (back image) into the shared image,
        // after the frame's submission (queue order + the copy's barrier),
        // and present once the copy is done.
        if (s->sharedPresent) {
            VkCommandBuffer copy = s->copyCmds[s->sharedTransitioned ? 1 : 0];
            VkSubmitInfo ci{};
            ci.sType                = VK_STRUCTURE_TYPE_SUBMIT_INFO;
            ci.commandBufferCount   = 1;
            ci.pCommandBuffers      = &copy;
            ci.signalSemaphoreCount = 1;
            ci.pSignalSemaphores    = &s->renderFinished[p.image];
            vkQueueSubmit(queue, 1, &ci, VK_NULL_HANDLE);
            s->sharedTransitioned = true;
        }
    }
}

void systems::leal::campello_gpu::presentSurfaces(VkQueue queue, const std::vector<SurfacePresent> &presents) {
    if (presents.empty()) return;
    std::vector<VkSwapchainKHR> swapchains;
    std::vector<uint32_t>       indices;
    std::vector<VkSemaphore>    waits;
    for (const auto &p : presents) {
        SurfaceData *s = p.surface.get();
        swapchains.push_back(s->swapchain);
        indices.push_back(p.image);
        waits.push_back(s->renderFinished[p.image]);
    }

    // One present for every window this command buffer drew.
    std::vector<VkResult> results(presents.size(), VK_SUCCESS);
    VkPresentInfoKHR info{};
    info.sType              = VK_STRUCTURE_TYPE_PRESENT_INFO_KHR;
    // VK_GOOGLE_display_timing: tag presents with their ids (one entry per
    // swapchain, 0 for untagged ones).
    std::vector<VkPresentTimeGOOGLE> times;
    VkPresentTimesInfoGOOGLE timesInfo{};
    if (presents.front().surface->deviceData->pfnGetPastPresentationTiming) {
        bool any = false;
        for (const auto &p : presents) {
            times.push_back(VkPresentTimeGOOGLE{p.presentId, p.presentTime});
            any = any || p.presentId != 0 || p.presentTime != 0;
        }
        if (any) {
            timesInfo.sType          = VK_STRUCTURE_TYPE_PRESENT_TIMES_INFO_GOOGLE;
            timesInfo.swapchainCount = (uint32_t)times.size();
            timesInfo.pTimes         = times.data();
            info.pNext               = &timesInfo;
        }
    }
    info.waitSemaphoreCount = (uint32_t)waits.size();
    info.pWaitSemaphores    = waits.data();
    info.swapchainCount     = (uint32_t)swapchains.size();
    info.pSwapchains        = swapchains.data();
    info.pImageIndices      = indices.data();
    info.pResults           = results.data();
    vkQueuePresentKHR(queue, &info);
    for (size_t i = 0; i < presents.size(); ++i) {
        // SUBOPTIMAL is advisory and permanent on rotated displays: see the
        // comment in Device::submit(). Only OUT_OF_DATE needs a rebuild.
        if (results[i] == VK_ERROR_OUT_OF_DATE_KHR || results[i] == VK_ERROR_SURFACE_LOST_KHR) {
            presents[i].surface->needsRecreate = true;
        }
    }
}

// ── Surface ─────────────────────────────────────────────────────────────────

Surface::Surface(void *pd) : native(pd) {}

Surface::~Surface() {
    delete static_cast<std::shared_ptr<SurfaceData> *>(native);
}

std::shared_ptr<Surface> Device::createSurface(void *nativeWindow, uint32_t width, uint32_t height) {
    auto *dd = static_cast<DeviceData *>(native);
    if (!nativeWindow || !dd) return nullptr;

    VkSurfaceKHR vkSurface = createPlatformSurface(nativeWindow);
    if (vkSurface == VK_NULL_HANDLE) return nullptr;

    // A headless device (createDefaultDevice(nullptr)) picked its queue
    // without a surface to check against.
    VkBool32 presentSupported = VK_FALSE;
    vkGetPhysicalDeviceSurfaceSupportKHR(dd->physicalDevice, dd->queueFamilyIndex, vkSurface,
                                         &presentSupported);
    if (!presentSupported) {
        vkDestroySurfaceKHR(getInstance(), vkSurface, nullptr);
        return nullptr;
    }

    auto data = std::make_shared<SurfaceData>();
    data->deviceData = dd;
    data->device     = dd->device;
    data->surface    = vkSurface;
    data->format     = chooseFormat(dd->physicalDevice, vkSurface);
#ifdef __ANDROID__
    data->window = static_cast<ANativeWindow *>(nativeWindow);
    ANativeWindow_acquire(data->window);
    if (width == 0 || height == 0) {
        width  = (uint32_t)std::max(0, ANativeWindow_getWidth(data->window));
        height = (uint32_t)std::max(0, ANativeWindow_getHeight(data->window));
    }
#elif defined(__OHOS__)
    // With no size given, the swapchain takes the surface's currentExtent.
    data->window = static_cast<OHNativeWindow *>(nativeWindow);
    OH_NativeWindow_NativeObjectReference(data->window);
#else
    if (width == 0 || height == 0) {
        auto *info = static_cast<LinuxSurfaceInfo *>(nativeWindow);
        width  = info->width;
        height = info->height;
    }
#endif
    data->requestedExtent = {width, height};
    if (data->format.format == VK_FORMAT_UNDEFINED) return nullptr;
    {
        std::lock_guard<std::mutex> lock(data->mutex);
        buildSwapchain(data.get());  // a 0x0 window builds later, on resize
    }
    return std::shared_ptr<Surface>(new Surface(new std::shared_ptr<SurfaceData>(std::move(data))));
}

std::shared_ptr<TextureView> Surface::acquireNextTexture() {
    SurfaceData *s = surfaceRef(native).get();
    std::lock_guard<std::mutex> lock(s->mutex);

    // Rebuild only when asked to (resize, OUT_OF_DATE, failed submit). A
    // window with no swapchain (0x0 / minimised) just skips frames here
    // instead of draining the queue on every attempt.
    if (s->needsRecreate.exchange(false)) buildSwapchain(s);
    if (s->swapchain == VK_NULL_HANDLE) return nullptr;
    if (s->acquired) return s->acquiredView;  // abandoned last frame: reuse it

    const uint32_t slot = s->nextSlot;
    if (vkGetFenceStatus(s->device, s->slotFences[slot]) != VK_SUCCESS) {
        detail::WaitScope wait("Surface::acquireNextTexture");
        if (vkWaitForFences(s->device, 1, &s->slotFences[slot], VK_TRUE,
                            DeviceData::kWaitTimeoutNs) != VK_SUCCESS) {
            return nullptr;  // GPU too far behind: skip this frame
        }
    }

    uint32_t image = 0;
    VkResult r;
    {
        detail::WaitScope wait("Surface::acquireNextTexture");
        r = vkAcquireNextImageKHR(s->device, s->swapchain, DeviceData::kWaitTimeoutNs,
                                  s->acquireSemaphores[slot], VK_NULL_HANDLE, &image);
    }
    if (r == VK_ERROR_OUT_OF_DATE_KHR || r == VK_ERROR_SURFACE_LOST_KHR) {
        s->needsRecreate = true;
        return nullptr;
    }
    if (r != VK_SUCCESS && r != VK_SUBOPTIMAL_KHR) return nullptr;  // incl. VK_TIMEOUT / NOT_READY

    auto *vh = new TextureViewHandle();
    vh->device     = s->device;
    vh->imageView  = s->views[image];
    vh->image      = s->images[image];
    if (s->sharedPresent) {
        // Front-buffered: draw into the back image (see SurfaceData).
        vh->imageView = s->backView;
        vh->image     = s->backImage;
    }
    vh->format     = s->format.format;
    vh->width      = s->extent.width;
    vh->height     = s->extent.height;
    vh->owned      = false;  // the surface owns its swapchain views
    vh->deviceData = s->deviceData;
    vh->surface    = s;

    s->acquired      = true;
    s->acquiredImage = image;
    s->acquiredSlot  = slot;
    s->nextSlot      = (slot + 1) % SurfaceData::kSlots;
    s->acquiredView  = std::shared_ptr<TextureView>(new TextureView(vh));
    return s->acquiredView;
}

bool Surface::schedulePresent(const std::shared_ptr<CommandBuffer> &commandBuffer) {
    if (!commandBuffer || !commandBuffer->native) return false;
    auto &ref = surfaceRef(native);
    std::lock_guard<std::mutex> lock(ref->mutex);
    if (!ref->acquired) return false;

    auto *cb = static_cast<CommandBufferHandle *>(commandBuffer->native);
    cb->surfacePresents.push_back(SurfacePresent{ref, ref->acquiredImage, ref->acquiredSlot,
                                                 std::exchange(ref->nextPresentId, 0u),
                                                 std::exchange(ref->nextPresentTime, uint64_t(0))});
    ref->acquired = false;
    ref->acquiredView.reset();
    return true;
}

void Surface::resize(uint32_t width, uint32_t height) {
    if (width == 0 || height == 0) return;
    SurfaceData *s = surfaceRef(native).get();
    std::lock_guard<std::mutex> lock(s->mutex);
    if (s->requestedExtent.width == width && s->requestedExtent.height == height) return;
    s->requestedExtent = {width, height};
    s->needsRecreate   = true;
}

void Surface::setFrontBufferRendering(bool enabled) {
    SurfaceData *s = surfaceRef(native).get();
    std::lock_guard<std::mutex> lock(s->mutex);
    if (s->frontBufferRequested == enabled) return;
    s->frontBufferRequested = enabled;
    s->needsRecreate        = true;
}

bool Surface::isFrontBufferRendering() const noexcept {
    return surfaceRef(native)->sharedPresent;
}

bool Surface::supportsPresentTiming() const noexcept {
    return surfaceRef(native)->deviceData->pfnGetPastPresentationTiming != nullptr;
}

// With VK_GOOGLE_display_timing; ignored without (see presentSurfaces()).
void Surface::setNextPresentTime(uint64_t steadyNs) {
    SurfaceData *s = surfaceRef(native).get();
    std::lock_guard<std::mutex> lock(s->mutex);
    s->nextPresentTime = steadyNs;  // the display's clock on Android: CLOCK_MONOTONIC
}

void Surface::setNextPresentId(uint32_t id) {
    SurfaceData *s = surfaceRef(native).get();
    std::lock_guard<std::mutex> lock(s->mutex);
    s->nextPresentId = id;
}

std::vector<PresentTiming> Surface::getPastPresentTimings() {
    std::vector<PresentTiming> out;
    SurfaceData *s = surfaceRef(native).get();
    auto fn = s->deviceData->pfnGetPastPresentationTiming;
    if (!fn) return out;
    std::lock_guard<std::mutex> lock(s->mutex);
    if (s->swapchain == VK_NULL_HANDLE) return out;
    uint32_t count = 0;
    if (fn(s->device, s->swapchain, &count, nullptr) != VK_SUCCESS || count == 0) return out;
    std::vector<VkPastPresentationTimingGOOGLE> timings(count);
    if (fn(s->device, s->swapchain, &count, timings.data()) < 0) return out;
    timings.resize(count);
    for (const auto &t : timings) {
        if (t.presentID == 0 || t.actualPresentTime == 0) continue;
        out.push_back(PresentTiming{t.presentID, t.actualPresentTime});
    }
    return out;
}

uint32_t Surface::getWidth() const noexcept {
    SurfaceData *s = surfaceRef(native).get();
    std::lock_guard<std::mutex> lock(s->mutex);
    return s->swapchain ? s->extent.width : s->requestedExtent.width;
}

uint32_t Surface::getHeight() const noexcept {
    SurfaceData *s = surfaceRef(native).get();
    std::lock_guard<std::mutex> lock(s->mutex);
    return s->swapchain ? s->extent.height : s->requestedExtent.height;
}

PixelFormat Surface::getPixelFormat() const noexcept {
    SurfaceData *s = surfaceRef(native).get();
    return nativeToPixelFormat(s->format.format);
}

// Frame pacing is DirectX 12-only (see surface.hpp).
bool systems::leal::campello_gpu::Surface::waitForNextFrame(uint32_t) { return true; }
