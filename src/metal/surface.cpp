#include "Metal.hpp"
#include "common.hpp"
#include <atomic>
#include <campello_gpu/surface.hpp>
#include <campello_gpu/device.hpp>
#include <campello_gpu/texture_view.hpp>
#include <campello_gpu/command_buffer.hpp>

#include <chrono>
#include <mutex>
#include <utility>

#include <mach/mach_time.h>

using namespace systems::leal::campello_gpu;

namespace {

// Core Animation's clock (CACurrentMediaTime, presentedTime, the time given
// to presentDrawable:atTime:) is mach_absolute_time in seconds; ours is
// std::chrono::steady_clock. Converted through "now" on both.
double machNowSeconds() {
    static const double secondsPerTick = [] {
        mach_timebase_info_data_t info{};
        mach_timebase_info(&info);
        return double(info.numer) / double(info.denom) / 1e9;
    }();
    return double(mach_absolute_time()) * secondsPerTick;
}

int64_t steadyNowNs() {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(
               std::chrono::steady_clock::now().time_since_epoch())
        .count();
}

double mediaTimeFromSteadyNs(uint64_t steadyNs) {
    return machNowSeconds() + double(int64_t(steadyNs) - steadyNowNs()) / 1e9;
}

uint64_t steadyNsFromMediaTime(double seconds) {
    const int64_t ns = steadyNowNs() + int64_t((seconds - machNowSeconds()) * 1e9);
    return ns > 0 ? uint64_t(ns) : 0;
}

void releaseDrawableLocked(MetalSurfaceData *data) {
    if (data->drawable) {
        data->drawable->release();
        data->drawable = nullptr;
    }
}

} // namespace

Surface::Surface(void *pd) : native(pd) {}

Surface::~Surface() {
    auto *data = static_cast<MetalSurfaceData *>(native);
    if (!data) return;
    {
        std::lock_guard<std::mutex> lock(data->mutex);
        releaseDrawableLocked(data);
        if (data->layer) data->layer->release();
    }
    delete data;
}

std::shared_ptr<Surface> Device::createSurface(void *nativeWindow, uint32_t width, uint32_t height) {
    if (!nativeWindow || !native) return nullptr;
    MetalAutoreleasePool pool;

    auto *deviceData = static_cast<MetalDeviceData *>(native);
    auto *layer      = static_cast<CA::MetalLayer *>(nativeWindow);

    // Drawables must come from this device, or render passes on our queue
    // can't target them. MTKView normally sets the system default device,
    // which is the same one, but don't rely on that.
    if (layer->device() != deviceData->device) {
        layer->setDevice(deviceData->device);
    }
    if (width > 0 && height > 0) {
        layer->setDrawableSize(CGSizeMake(width, height));
    }
    layer->retain();

    auto *data  = new MetalSurfaceData();
    data->layer = layer;
    return std::shared_ptr<Surface>(new Surface(data));
}

std::shared_ptr<TextureView> Surface::acquireNextTexture() {
    auto *data = static_cast<MetalSurfaceData *>(native);
    if (!data || !data->layer) return nullptr;
    MetalAutoreleasePool pool;

    std::lock_guard<std::mutex> lock(data->mutex);
    // A drawable acquired last frame but never presented (the frame was
    // abandoned) goes back to the pool here. Holding it would starve the
    // layer's small drawable pool (3 by default).
    releaseDrawableLocked(data);

    const CGSize size = data->layer->drawableSize();
    if (size.width < 1.0 || size.height < 1.0) return nullptr;

    CA::MetalDrawable *drawable;
    {
        detail::WaitScope wait("Surface::acquireNextTexture");
        drawable = data->layer->nextDrawable();
    }
    if (!drawable) return nullptr;
    drawable->retain();
    data->drawable = drawable;

    auto *texture = drawable->texture();
    if (!texture) {
        releaseDrawableLocked(data);
        return nullptr;
    }
    return TextureView::fromNative(texture);
}

bool Surface::schedulePresent(const std::shared_ptr<CommandBuffer> &commandBuffer) {
    auto *data = static_cast<MetalSurfaceData *>(native);
    if (!data || !commandBuffer || !commandBuffer->native) return false;
    MetalAutoreleasePool pool;

    std::lock_guard<std::mutex> lock(data->mutex);
    if (!data->drawable) return false;

    // presentDrawable: on the command buffer (before commit) presents at the
    // first vsync after the GPU finishes this buffer, the same guarantee
    // Device::submit()'s scheduleNextPresent path gives. The command buffer
    // retains the drawable, so we drop our reference now.
    auto *cmdBuf = static_cast<MTL::CommandBuffer *>(commandBuffer->native);
    const uint64_t at = std::exchange(data->nextPresentTimeNs, uint64_t(0));
    if (const uint32_t id = std::exchange(data->nextPresentId, 0u); id != 0 && at == 0) {
        // Added before the present, as Core Animation requires.
        std::shared_ptr<MetalSurfaceData::Timings> timings = data->timings;
        data->drawable->addPresentedHandler([timings, id](MTL::Drawable *presented) {
            const double t = presented->presentedTime();
            std::lock_guard<std::mutex> lock(timings->mutex);
            // 0: never shown (a later frame replaced it).
            timings->done.push_back({id, t > 0.0 ? steadyNsFromMediaTime(t) : 0, 0});
        });
    } else if (id != 0) {
        // A timed present also says when the GPU finished it (for pacing:
        // how much slack the frame had). One entry, pushed by whichever of
        // its two handlers runs last: a dropped frame's presented handler
        // can run before the GPU is done.
        struct Pending {
            PresentTiming    timing;
            std::atomic<int> left{2};
            std::mutex       mutex;
        };
        auto pending              = std::make_shared<Pending>();
        pending->timing.presentId = id;
        std::shared_ptr<MetalSurfaceData::Timings> timings = data->timings;
        const auto finish = [timings](const std::shared_ptr<Pending> &p) {
            if (p->left.fetch_sub(1, std::memory_order_acq_rel) != 1) return;
            std::lock_guard<std::mutex> lock(timings->mutex);
            std::lock_guard<std::mutex> own(p->mutex);
            timings->done.push_back(p->timing);
        };
        cmdBuf->addCompletedHandler([pending, finish](MTL::CommandBuffer *buf) {
            const double end = buf->GPUEndTime();
            {
                std::lock_guard<std::mutex> own(pending->mutex);
                pending->timing.gpuDoneNs = end > 0.0 ? steadyNsFromMediaTime(end) : 0;
            }
            finish(pending);
        });
        data->drawable->addPresentedHandler([pending, finish](MTL::Drawable *presented) {
            const double t = presented->presentedTime();
            {
                std::lock_guard<std::mutex> own(pending->mutex);
                pending->timing.actualPresentTimeNs = t > 0.0 ? steadyNsFromMediaTime(t) : 0;  // 0: never shown
            }
            finish(pending);
        });
    }
    if (at != 0)
        cmdBuf->presentDrawableAtTime(data->drawable, mediaTimeFromSteadyNs(at));
    else
        cmdBuf->presentDrawable(data->drawable);
    releaseDrawableLocked(data);
    return true;
}

void Surface::resize(uint32_t width, uint32_t height) {
    auto *data = static_cast<MetalSurfaceData *>(native);
    if (!data || !data->layer || width == 0 || height == 0) return;
    MetalAutoreleasePool pool;
    std::lock_guard<std::mutex> lock(data->mutex);
    data->layer->setDrawableSize(CGSizeMake(width, height));
}

uint32_t Surface::getWidth() const noexcept {
    auto *data = static_cast<MetalSurfaceData *>(native);
    if (!data || !data->layer) return 0;
    return static_cast<uint32_t>(data->layer->drawableSize().width);
}

uint32_t Surface::getHeight() const noexcept {
    auto *data = static_cast<MetalSurfaceData *>(native);
    if (!data || !data->layer) return 0;
    return static_cast<uint32_t>(data->layer->drawableSize().height);
}

PixelFormat Surface::getPixelFormat() const noexcept {
    auto *data = static_cast<MetalSurfaceData *>(native);
    if (!data || !data->layer) return PixelFormat::invalid;
    // campello_gpu's PixelFormat values are MTLPixelFormat values
    // (see toMTLPixelFormat in common.hpp).
    return static_cast<PixelFormat>(data->layer->pixelFormat());
}

// Front-buffer rendering is Vulkan-only (see surface.hpp): a no-op here.
void systems::leal::campello_gpu::Surface::setFrontBufferRendering(bool) {}
bool systems::leal::campello_gpu::Surface::isFrontBufferRendering() const noexcept { return false; }

// Present timing is Vulkan-only (see surface.hpp).
bool systems::leal::campello_gpu::Surface::supportsPresentTiming() const noexcept { return native != nullptr; }

void systems::leal::campello_gpu::Surface::setNextPresentId(uint32_t id) {
    auto *data = static_cast<MetalSurfaceData *>(native);
    if (!data) return;
    std::lock_guard<std::mutex> lock(data->mutex);
    data->nextPresentId = id;
}

void systems::leal::campello_gpu::Surface::setNextPresentTime(uint64_t steadyNs) {
    auto *data = static_cast<MetalSurfaceData *>(native);
    if (!data) return;
    std::lock_guard<std::mutex> lock(data->mutex);
    data->nextPresentTimeNs = steadyNs;
}

std::vector<systems::leal::campello_gpu::PresentTiming>
systems::leal::campello_gpu::Surface::getPastPresentTimings() {
    auto *data = static_cast<MetalSurfaceData *>(native);
    if (!data) return {};
    std::lock_guard<std::mutex> lock(data->timings->mutex);
    return std::exchange(data->timings->done, {});
}

// Frame pacing is DirectX 12-only (see surface.hpp).
bool systems::leal::campello_gpu::Surface::waitForNextFrame(uint32_t) { return true; }
