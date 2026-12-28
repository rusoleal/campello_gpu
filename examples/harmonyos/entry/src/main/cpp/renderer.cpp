#include "renderer.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstring>

#include <campello_gpu/buffer.hpp>
#include <campello_gpu/command_buffer.hpp>
#include <campello_gpu/command_encoder.hpp>
#include <campello_gpu/render_pass_encoder.hpp>
#include <campello_gpu/render_pipeline.hpp>
#include <campello_gpu/shader_module.hpp>
#include <campello_gpu/surface.hpp>
#include <campello_gpu/texture_view.hpp>
#include <hilog/log.h>
#include <native_vsync/native_vsync.h>

#include "shaders/triangle_frag.h"
#include "shaders/triangle_vert.h"

using namespace systems::leal::campello_gpu;

namespace {

constexpr char kTag[] = "campello_triangle";

struct Vertex {
    float x, y, r, g, b;
};

// Waits for the display's next refresh.
class VSync {
public:
    VSync() : native_(OH_NativeVSync_Create(kTag, std::strlen(kTag))) {}

    // Times out so that the loop can stop while the app is in the background.
    bool wait() {
        std::unique_lock<std::mutex> lock(mutex_);
        if (!requested_) {
            requested_ = true;
            fired_     = false;
            lock.unlock();
            if (!native_ || OH_NativeVSync_RequestFrame(native_, &VSync::onFrame, this) != 0) {
                lock.lock();
                requested_ = false;
                lock.unlock();
                std::this_thread::sleep_for(std::chrono::milliseconds(16));
                return true;
            }
            lock.lock();
        }
        return condition_.wait_for(lock, std::chrono::milliseconds(100), [this] { return fired_; });
    }

private:
    static void onFrame(long long, void *data) {
        auto *self = static_cast<VSync *>(data);
        std::lock_guard<std::mutex> lock(self->mutex_);
        self->fired_     = true;
        self->requested_ = false;
        self->condition_.notify_all();
    }

    std::mutex mutex_;
    std::condition_variable condition_;
    bool requested_ = false;
    bool fired_     = false;
    OH_NativeVSync *native_;
};

std::shared_ptr<RenderPipeline> createPipeline(Device &device, PixelFormat format) {
    RenderPipelineDescriptor desc{};
    desc.vertex.module = device.createShaderModule(reinterpret_cast<const uint8_t *>(kTriangle_vert),
                                                   sizeof(kTriangle_vert));
    desc.vertex.entryPoint = "main";
    VertexLayout layout{};
    layout.arrayStride = sizeof(Vertex);
    layout.stepMode    = StepMode::vertex;
    layout.attributes  = {
        {ComponentType::ctFloat, AccessorType::acVec2, offsetof(Vertex, x), 0},
        {ComponentType::ctFloat, AccessorType::acVec3, offsetof(Vertex, r), 1},
    };
    desc.vertex.buffers = {layout};

    FragmentDescriptor fragment{};
    fragment.module = device.createShaderModule(reinterpret_cast<const uint8_t *>(kTriangle_frag),
                                                sizeof(kTriangle_frag));
    fragment.entryPoint = "main";
    fragment.targets    = {ColorState{format, ColorWrite::all, std::nullopt}};
    if (!desc.vertex.module || !fragment.module) return nullptr;
    desc.fragment  = fragment;
    desc.cullMode  = CullMode::none;
    desc.frontFace = FrontFace::ccw;
    desc.topology  = PrimitiveTopology::triangleList;
    return device.createRenderPipeline(desc);
}

} // namespace

Renderer::~Renderer() { stop(); }

void Renderer::fail(const std::string &message) {
    OH_LOG_Print(LOG_APP, LOG_ERROR, 0, kTag, "%{public}s", message.c_str());
    std::lock_guard<std::mutex> lock(mutex_);
    error_ = message;
}

void Renderer::start(uint64_t surfaceId) {
    stop();
    {
        std::lock_guard<std::mutex> lock(mutex_);
        error_.clear();
    }
    if (int32_t code = OH_NativeWindow_CreateNativeWindowFromSurfaceId(surfaceId, &window_); code != 0 || !window_) {
        window_ = nullptr;
        fail("OH_NativeWindow_CreateNativeWindowFromSurfaceId failed: " + std::to_string(code));
        return;
    }
    running_ = true;
    thread_  = std::thread(&Renderer::run, this);
}

void Renderer::stop() {
    running_ = false;
    if (thread_.joinable()) thread_.join();
    if (window_) {
        OH_NativeWindow_DestroyNativeWindow(window_);
        window_ = nullptr;
    }
}

void Renderer::resize(uint32_t width, uint32_t height) {
    std::lock_guard<std::mutex> lock(mutex_);
    width_  = width;
    height_ = height;
}

void Renderer::touch(float x, float y) {
    std::lock_guard<std::mutex> lock(mutex_);
    touchX_ = x;
    touchY_ = y;
}

std::string Renderer::status() {
    std::lock_guard<std::mutex> lock(mutex_);
    char line[512];
    std::snprintf(line, sizeof(line), "%s\nsurface %ux%u, drawing %ux%u, %.0f fps, %llu frames", deviceName_.c_str(),
                  width_, height_, drawnWidth_, drawnHeight_, fps_, static_cast<unsigned long long>(frames_));
    return error_.empty() ? line : std::string(line) + "\nERROR: " + error_;
}

void Renderer::run() {
    // The device outlives the surface: going to the background and back only
    // recreates the surface.
    if (!device_) {
        device_ = Device::createDefaultDevice(nullptr);
        if (!device_) return fail("campello_gpu: no device");
        std::lock_guard<std::mutex> lock(mutex_);
        deviceName_ = device_->getName() + ", " + Device::getEngineVersion();
    }
    renderLoop();
}

void Renderer::renderLoop() {
    auto surface = device_->createSurface(window_, 0, 0);
    if (!surface) return fail("campello_gpu: createSurface() failed");
    auto pipeline = createPipeline(*device_, surface->getPixelFormat());
    if (!pipeline) return fail("campello_gpu: createRenderPipeline() failed");

    // Written every frame, so one per frame the GPU may still be reading.
    std::array<std::shared_ptr<Buffer>, 4> buffers;
    for (auto &buffer : buffers) {
        buffer = device_->createBuffer(3 * sizeof(Vertex), BufferUsage::vertex);
        if (!buffer) return fail("campello_gpu: createBuffer() failed");
    }

    using Clock = std::chrono::steady_clock;
    const auto begin = Clock::now();
    auto fpsBegin    = begin;
    int fpsFrames    = 0;
    size_t frame     = 0;
    // Never destroyed: a refresh requested just before stopping may still
    // call back afterwards.
    static VSync &vsync = *new VSync();

    while (running_) {
        if (!vsync.wait()) continue;

        uint32_t width, height;
        float touchX, touchY;
        {
            std::lock_guard<std::mutex> lock(mutex_);
            width  = width_;
            height = height_;
            touchX = touchX_;
            touchY = touchY_;
        }
        if (width == 0 || height == 0) continue;  // not laid out yet
        surface->resize(width, height);
        auto view = surface->acquireNextTexture();
        if (!view) continue;

        // The radius is in pixels, so the triangle keeps its shape and size
        // when the screen rotates: a stretched one means a wrong swapchain size.
        const float seconds = std::chrono::duration<float>(Clock::now() - begin).count();
        const float centerX = touchX < 0 ? width * 0.5f : touchX;
        const float centerY = touchY < 0 ? height * 0.65f : touchY;
        const float radius  = std::min(width, height) * 0.25f;
        Vertex vertices[3];
        for (int i = 0; i < 3; ++i) {
            const float angle = seconds + i * 2.0943951f;
            vertices[i] = {(centerX + radius * std::cos(angle)) / width * 2.0f - 1.0f,
                           (centerY + radius * std::sin(angle)) / height * 2.0f - 1.0f,
                           i == 0 ? 1.0f : 0.0f, i == 1 ? 1.0f : 0.0f, i == 2 ? 1.0f : 0.0f};
        }
        auto &buffer = buffers[frame++ % buffers.size()];
        buffer->upload(0, sizeof(vertices), vertices);

        ColorAttachment attachment{};
        attachment.view          = view;
        attachment.loadOp        = LoadOp::clear;
        attachment.storeOp       = StoreOp::store;
        attachment.clearValue[0] = 0.08f;
        attachment.clearValue[1] = 0.09f;
        attachment.clearValue[2] = 0.12f;
        attachment.clearValue[3] = 1.0f;
        BeginRenderPassDescriptor passDesc{};
        passDesc.colorAttachments = {attachment};

        auto encoder = device_->createCommandEncoder();
        auto pass    = encoder ? encoder->beginRenderPass(passDesc) : nullptr;
        if (!pass) return fail("campello_gpu: beginRenderPass() failed");
        pass->setPipeline(pipeline);
        pass->setVertexBuffer(0, buffer);
        pass->draw(3);
        pass->end();
        auto commands = encoder->finish();
        if (!commands) return fail("campello_gpu: finish() failed");
        surface->schedulePresent(commands);
        device_->submit(commands);

        ++fpsFrames;
        const auto now      = Clock::now();
        const float elapsed = std::chrono::duration<float>(now - fpsBegin).count();
        std::lock_guard<std::mutex> lock(mutex_);
        ++frames_;
        drawnWidth_  = surface->getWidth();
        drawnHeight_ = surface->getHeight();
        if (elapsed >= 1.0f) {
            fps_      = fpsFrames / elapsed;
            fpsFrames = 0;
            fpsBegin  = now;
        }
    }
    // First: it waits for the GPU, which may still read the buffers.
    surface.reset();
}
