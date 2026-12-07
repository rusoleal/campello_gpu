// Platform integration tests for Fence.

#include <gtest/gtest.h>
#include <chrono>
#include <cstdint>
#include <algorithm>
#include <cstdlib>
#include <random>
#include <campello_gpu/device.hpp>
#include <campello_gpu/command_encoder.hpp>
#include <campello_gpu/command_buffer.hpp>
#include <campello_gpu/buffer.hpp>
#include <campello_gpu/fence.hpp>
#include <campello_gpu/constants/buffer_usage.hpp>

using namespace systems::leal::campello_gpu;

static std::shared_ptr<Device> tryCreateDevice() {
#if defined(__ANDROID__)
    return Device::createDefaultDevice(nullptr);
#elif defined(__APPLE__)
    return Device::createDefaultDevice(nullptr);
#elif defined(_WIN32)
    return Device::createDefaultDevice(nullptr);
#elif defined(__linux__)
    return Device::createDefaultDevice(nullptr);
#elif defined(__EMSCRIPTEN__)
    return Device::createDefaultDevice(nullptr);
#else
    return nullptr;
#endif
}

// didFail()/failureReason() are new (device-loss detection). This exercises
// the ordinary, non-failing path: a real submission that completes normally
// must report didFail() == false and an empty failureReason() on every
// backend that implements them (Metal, Vulkan, DirectX) as well as the
// backend that doesn't (WebGPU, which always returns false/empty).
TEST(Fence, DidFailIsFalseAfterSuccessfulSubmission) {
    auto device = tryCreateDevice();
    if (!device) {
        GTEST_SKIP() << "Device not available";
    }

    auto encoder = device->createCommandEncoder();
    ASSERT_NE(encoder, nullptr);

    auto buffer = device->createBuffer(1024, BufferUsage::storage);
    if (buffer) {
        encoder->clearBuffer(buffer, 0, 1024);
    }

    auto cmdBuffer = encoder->finish();
    ASSERT_NE(cmdBuffer, nullptr);

    auto fence = device->createFence();
    ASSERT_NE(fence, nullptr);

    device->submit(cmdBuffer, fence);
    EXPECT_TRUE(fence->wait());

    EXPECT_FALSE(fence->didFail());
    EXPECT_TRUE(fence->failureReason().empty());
}

// A fence signals when its submission's work is done, not at the submit:
// callers that limit the work in flight by it (e.g. a path tracer's
// samples) would otherwise queue all of it at once.
TEST(Fence, SignalsWhenTheWorkIsDone) {
    auto device = tryCreateDevice();
    if (!device) {
        GTEST_SKIP() << "Device not available";
    }
    auto buffer = device->createBuffer(1 << 20, BufferUsage::storage);
    ASSERT_NE(buffer, nullptr);
    auto encoder = device->createCommandEncoder();
    ASSERT_NE(encoder, nullptr);
    encoder->clearBuffer(buffer, 0, 1 << 20);
    auto fence = device->createFence();
    ASSERT_NE(fence, nullptr);
    device->submit(encoder->finish(), fence);
#if defined(__EMSCRIPTEN__)
    // (The queue's done callback can't run before the event loop does.)
    EXPECT_FALSE(fence->isSignaled());
#endif
    EXPECT_TRUE(fence->wait());
    EXPECT_TRUE(fence->isSignaled());
}

// A wait() that starts just as the GPU finishes must still wake up. The
// completion handler runs on another thread; if it signals between wait()
// checking the flag and going to sleep, the wake-up is lost: a wait without
// a timeout then sleeps forever, one with a timeout sleeps until it runs
// out. Many small submissions make that window likely to be hit; each wait
// has a generous timeout and must return long before it.
TEST(Fence, AWaitStartingAsTheWorkFinishesStillWakes) {
#if defined(__EMSCRIPTEN__)
    GTEST_SKIP() << "the web's fence is signalled by the event loop, not another thread";
#endif
    auto device = tryCreateDevice();
    if (!device) {
        GTEST_SKIP() << "Device not available";
    }
    auto buffer = device->createBuffer(256, BufferUsage::storage);
    ASSERT_NE(buffer, nullptr);
    auto fence = device->createFence();
    ASSERT_NE(fence, nullptr);
    const char* env = std::getenv("CAMPELLO_GPU_FENCE_STRESS");
    const int submissions = env != nullptr ? std::atoi(env) : 5000;
    constexpr std::uint64_t kTimeoutNs = 2'000'000'000ull;
    constexpr auto kSlow = std::chrono::milliseconds(1000);  // no submission here takes near this
    // How long one submission takes to complete, to start the waits around then.
    auto latency = std::chrono::nanoseconds(0);
    for (int i = 0; i < 50; ++i) {
        auto encoder = device->createCommandEncoder();
        ASSERT_NE(encoder, nullptr);
        encoder->clearBuffer(buffer, 0, 256);
        const auto t0 = std::chrono::steady_clock::now();
        device->submit(encoder->finish(), fence);
        ASSERT_TRUE(fence->wait(kTimeoutNs));
        latency = std::max(latency, std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0));
    }
    std::minstd_rand random(12345);
    for (int i = 0; i < submissions; ++i) {
        auto encoder = device->createCommandEncoder();
        ASSERT_NE(encoder, nullptr);
        encoder->clearBuffer(buffer, 0, 256);
        device->submit(encoder->finish(), fence);
        // Spin a random part of that time, so some waits begin just as the
        // completion handler runs.
        const auto spinUntil = std::chrono::steady_clock::now() +
                               std::chrono::nanoseconds(random() % static_cast<std::uint64_t>(latency.count() + 1));
        while (std::chrono::steady_clock::now() < spinUntil) {}
        const auto start = std::chrono::steady_clock::now();
        ASSERT_TRUE(fence->wait(kTimeoutNs));
        ASSERT_LT(std::chrono::steady_clock::now() - start, kSlow)
            << "submission " << i << ": the fence's wake-up was lost (the wait ran out its timeout)";
    }
}
