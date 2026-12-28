#pragma once

#include <atomic>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <thread>

#include <campello_gpu/device.hpp>
#include <native_window/external_window.h>

// Draws a spinning triangle with campello_gpu on its own thread, one frame
// per display refresh. Public methods are called from the UI thread.
class Renderer {
public:
    ~Renderer();

    void start(uint64_t surfaceId);
    void stop();
    void resize(uint32_t width, uint32_t height);
    void touch(float x, float y);
    std::string status();

private:
    void run();
    void renderLoop();
    void fail(const std::string &message);

    std::shared_ptr<systems::leal::campello_gpu::Device> device_;
    OHNativeWindow *window_ = nullptr;
    std::thread thread_;
    std::atomic<bool> running_{false};

    std::mutex mutex_;  // everything below
    uint32_t width_ = 0, height_ = 0;     // as reported by the XComponent
    uint32_t drawnWidth_ = 0, drawnHeight_ = 0;  // the swapchain's
    float touchX_ = -1.0f, touchY_ = -1.0f;
    float fps_ = 0.0f;
    uint64_t frames_ = 0;
    std::string deviceName_;
    std::string error_;
};
