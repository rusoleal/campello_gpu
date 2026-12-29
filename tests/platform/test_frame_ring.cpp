// Platform integration tests for the Vulkan frames-in-flight ring and the
// resources tied to its lifetime: per-generation descriptor pool recycling,
// and the upload/render command-pool separation. These run headlessly
// (Device::createDefaultDevice(nullptr)) so no window surface/swapchain is
// involved -- the frame-ring, descriptor pools, and fences are all created
// unconditionally in Device::createDevice() regardless of whether a real
// surface was provided, so they're fully exercisable this way. See the doc
// comments in src/vulkan/common.hpp and src/vulkan/lane.hpp for the design these tests exercise.
//
// Only Vulkan has resource pools sized/recycled specifically around this
// ring; on other backends these tests still run (same public API) but
// aren't regression tests for anything backend-specific there.

#include <gtest/gtest.h>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <thread>
#include <vector>
#include <campello_gpu/device.hpp>
#include <campello_gpu/command_encoder.hpp>
#include <campello_gpu/command_buffer.hpp>
#include <campello_gpu/buffer.hpp>
#include <campello_gpu/fence.hpp>
#include <campello_gpu/validation_diagnostics.hpp>
#include <campello_gpu/texture.hpp>
#include <campello_gpu/texture_view.hpp>
#include <campello_gpu/render_pass_encoder.hpp>
#include <campello_gpu/bind_group.hpp>
#include <campello_gpu/bind_group_layout.hpp>
#include <campello_gpu/descriptors/bind_group_descriptor.hpp>
#include <campello_gpu/descriptors/bind_group_layout_descriptor.hpp>
#include <campello_gpu/constants/buffer_usage.hpp>
#include <campello_gpu/constants/texture_type.hpp>
#include <campello_gpu/constants/texture_usage.hpp>
#include <campello_gpu/constants/pixel_format.hpp>
#include <campello_gpu/constants/shader_stage.hpp>

using namespace systems::leal::campello_gpu;

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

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

// ---------------------------------------------------------------------------
// Frame-ring reuse
// ---------------------------------------------------------------------------

// Runs well past kFramesInFlight (3 on Vulkan) so every ring slot gets
// waited-on, reset, and reused several times over -- not just once. Device::
// submit() no longer blocks (see DeviceData::beginFrameRing()'s doc
// comment), so a regression here would show up as either a crash/validation
// error or this test hanging until the internal 3s wait timeout is hit
// repeatedly, rather than a silent pass.
TEST(FrameRing, ManyConsecutiveFrameCyclesDoNotHang) {
    auto device = tryCreateDevice();
    if (!device) GTEST_SKIP() << "No device on this platform";

    auto buffer = device->createBuffer(1024, BufferUsage::storage);
    ASSERT_NE(buffer, nullptr);

    constexpr int kFrames = 50;
    for (int i = 0; i < kFrames; ++i) {
        auto encoder = device->createCommandEncoder();
        ASSERT_NE(encoder, nullptr) << "frame " << i;
        encoder->clearBuffer(buffer, 0, 1024);
        auto cmdBuffer = encoder->finish();
        ASSERT_NE(cmdBuffer, nullptr) << "frame " << i;
        device->submit(cmdBuffer);
    }
    SUCCEED();
}

// A submit with the caller's own fence and no swapchain (a paint engine's
// off-screen passes) still holds its ring slot: by the time the ring comes
// back to that slot -- and beginFrameRing() resets its descriptor pool and
// frees its command buffer -- the work must be done. Vulkan's
// submit(commands, fence) used to signal the slot's fence only for swapchain
// frames, so the slot looked free while its work still ran
// (VUID-vkResetDescriptorPool-descriptorPool-00313); on a tablet, draws then
// read rewritten descriptor sets and sampled the wrong textures. The work
// here is long (copies of a 64 MB buffer) so the GPU is still busy when the
// ring wraps, unless the ring waits for it.
//
// Not on Metal or the web: they have no ring of slots for submits to hold.
TEST(FrameRing, AFencedOffscreenSubmitHoldsItsSlotUntilDone) {
#if defined(__APPLE__) || defined(__EMSCRIPTEN__)
    GTEST_SKIP() << "No frames-in-flight ring on this backend";
#endif
    auto device = tryCreateDevice();
    if (!device) GTEST_SKIP() << "No device on this platform";
    resetValidationErrorCount();

    constexpr uint64_t kBytes = 64ull << 20;
    const auto copies = static_cast<BufferUsage>(
        static_cast<int>(BufferUsage::copySrc) | static_cast<int>(BufferUsage::copyDst));
    auto a = device->createBuffer(kBytes, copies);
    auto b = device->createBuffer(kBytes, copies);
    ASSERT_NE(a, nullptr);
    ASSERT_NE(b, nullptr);
    auto small = device->createBuffer(1024, BufferUsage::storage);
    ASSERT_NE(small, nullptr);

    // The ring's size (kFramesInFlight in src/<backend>/common.hpp): keep in
    // step. The encoder that comes back to the fenced submit's slot is the
    // ring's size after it; the fence is checked as soon as that encoder
    // exists, before anything else is queued behind the copies (later
    // submits wait behind them on the queue, so checking any later would
    // pass whether the ring waited or not).
#if defined(_WIN32)
    constexpr int kRing = 8;
#else
    constexpr int kRing = 3;
#endif
    for (int round = 0; round < 4; ++round) {
        auto fence = device->createFence();
        ASSERT_NE(fence, nullptr);
        auto encoder = device->createCommandEncoder();
        ASSERT_NE(encoder, nullptr) << "round " << round;
        for (int i = 0; i < 16; ++i) {
            encoder->copyBufferToBuffer(a, 0, b, 0, kBytes);
            encoder->copyBufferToBuffer(b, 0, a, 0, kBytes);
        }
        device->submit(encoder->finish(), fence);

        // The ring's other slots, each with a little work of its own.
        for (int i = 0; i < kRing - 1; ++i) {
            auto e = device->createCommandEncoder();
            ASSERT_NE(e, nullptr) << "round " << round << ", encoder " << i;
            e->clearBuffer(small, 0, 1024);
            device->submit(e->finish());
        }
        auto again = device->createCommandEncoder();   // the fenced submit's slot
        ASSERT_NE(again, nullptr) << "round " << round;
        EXPECT_TRUE(fence->isSignaled())
            << "round " << round << ": the ring reused the fenced submit's slot while it still ran";
        again->clearBuffer(small, 0, 1024);
        device->submit(again->finish());
        fence->wait();
    }
    device->waitForIdle();
    EXPECT_EQ(validationErrorCount(), 0u);
}

// ---------------------------------------------------------------------------
// Texture uploads next to running work
// ---------------------------------------------------------------------------

namespace {

// Queues long copies (about 2 GB), so that the GPU is busy for a while.
std::shared_ptr<Fence> keepBusy(const std::shared_ptr<Device>& device, const std::shared_ptr<Buffer>& a,
                                const std::shared_ptr<Buffer>& b, uint64_t bytes) {
    auto encoder = device->createCommandEncoder();
    auto fence = device->createFence();
    if (!encoder || !fence) return nullptr;
    for (int i = 0; i < 16; ++i) {
        encoder->copyBufferToBuffer(a, 0, b, 0, bytes);
        encoder->copyBufferToBuffer(b, 0, a, 0, bytes);
    }
    device->submit(encoder->finish(), fence);
    return fence;
}

constexpr uint64_t kBusyBytes = 64ull << 20;
constexpr BufferUsage kCopies = static_cast<BufferUsage>(
    static_cast<int>(BufferUsage::copySrc) | static_cast<int>(BufferUsage::copyDst));
constexpr TextureUsage kUploaded = static_cast<TextureUsage>(
    static_cast<int>(TextureUsage::textureBinding) | static_cast<int>(TextureUsage::copySrc) |
    static_cast<int>(TextureUsage::copyDst));

} // namespace

// Texture::upload() used to wait for its copy, so for everything queued
// before it. A UI thread that uploads a label every frame, holding the frame
// lock, then kept every other thread from starting its next frame.
TEST(FrameRing, TextureUploadDoesNotWaitForEarlierWork) {
#if !defined(__linux__)  // Android too
    GTEST_SKIP() << "Vulkan only";
#endif
    auto device = tryCreateDevice();
    if (!device) GTEST_SKIP() << "No device on this platform";
    resetValidationErrorCount();
    auto a = device->createBuffer(kBusyBytes, kCopies), b = device->createBuffer(kBusyBytes, kCopies);
    ASSERT_NE(a, nullptr);
    ASSERT_NE(b, nullptr);
    auto texture = device->createTexture(TextureType::tt2d, PixelFormat::rgba8unorm, 64, 64, 1, 1, 1, kUploaded);
    ASSERT_NE(texture, nullptr);
    std::vector<uint8_t> pixels(64 * 64 * 4, 7);

    auto busy = keepBusy(device, a, b, kBusyBytes);
    ASSERT_NE(busy, nullptr);
    if (busy->isSignaled()) GTEST_SKIP() << "This driver runs submits at once (a software one)";
    ASSERT_TRUE(texture->upload(0, pixels.size(), pixels.data()));
    EXPECT_FALSE(busy->isSignaled()) << "the upload waited for the copies queued before it";

    std::vector<uint8_t> read(pixels.size());
    ASSERT_TRUE(texture->download(0, 0, read.data(), read.size()));
    EXPECT_EQ(read, pixels);
    device->waitForIdle();
    EXPECT_EQ(validationErrorCount(), 0u);
}

// Uploads of one texture while the GPU is behind: each submission sees the
// pixels uploaded before it, not older or newer ones.
TEST(FrameRing, TextureUploadsAreInOrderWithSubmissions) {
#if defined(__EMSCRIPTEN__) || defined(__APPLE__)
    GTEST_SKIP() << "Metal writes the pixels at once; the web can't wait here";
#endif
    auto device = tryCreateDevice();
    if (!device) GTEST_SKIP() << "No device on this platform";
    resetValidationErrorCount();
    constexpr uint32_t kRounds = 12, kSide = 64, kSize = kSide * kSide * 4;
    auto a = device->createBuffer(kBusyBytes, kCopies), b = device->createBuffer(kBusyBytes, kCopies);
    auto out = device->createBuffer(uint64_t(kRounds) * kSize, static_cast<BufferUsage>(
        static_cast<int>(BufferUsage::copyDst) | static_cast<int>(BufferUsage::mapRead)));
    auto texture = device->createTexture(TextureType::tt2d, PixelFormat::rgba8unorm, kSide, kSide, 1, 1, 1, kUploaded);
    ASSERT_NE(a, nullptr);
    ASSERT_NE(b, nullptr);
    ASSERT_NE(out, nullptr);
    ASSERT_NE(texture, nullptr);

    ASSERT_NE(keepBusy(device, a, b, kBusyBytes), nullptr);
    std::shared_ptr<Fence> fence;
    for (uint32_t round = 0; round < kRounds; ++round) {
        std::vector<uint8_t> pixels(kSize, uint8_t(200));
        // Twice in a row: the second upload reuses the staging buffer.
        ASSERT_TRUE(texture->upload(0, kSize, pixels.data()));
        std::fill(pixels.begin(), pixels.end(), uint8_t(round + 1));
        ASSERT_TRUE(texture->upload(0, kSize, pixels.data()));
        auto encoder = device->createCommandEncoder();
        ASSERT_NE(encoder, nullptr);
        encoder->copyTextureToBuffer(texture, 0, 0, out, uint64_t(round) * kSize, kSide * 4);
        fence = device->createFence();
        device->submit(encoder->finish(), fence);
    }
    fence->wait();
    std::vector<uint8_t> read(uint64_t(kRounds) * kSize);
    ASSERT_TRUE(out->download(0, read.size(), read.data()));
    for (uint32_t round = 0; round < kRounds; ++round) {
        size_t wrong = 0;
        for (uint32_t i = 0; i < kSize; ++i) wrong += read[size_t(round) * kSize + i] != uint8_t(round + 1);
        EXPECT_EQ(wrong, 0u) << "round " << round;
    }
    device->waitForIdle();
    EXPECT_EQ(validationErrorCount(), 0u);
}

// Textures dropped while their upload is still queued: neither the image nor
// the staging buffer may go before the copy is done.
TEST(FrameRing, TexturesDroppedRightAfterUploadAreSafe) {
#if defined(__EMSCRIPTEN__)
    GTEST_SKIP() << "the web can't wait here";
#endif
    auto device = tryCreateDevice();
    if (!device) GTEST_SKIP() << "No device on this platform";
    resetValidationErrorCount();
    {
        auto a = device->createBuffer(kBusyBytes, kCopies), b = device->createBuffer(kBusyBytes, kCopies);
        ASSERT_NE(a, nullptr);
        ASSERT_NE(b, nullptr);
        std::vector<uint8_t> pixels(64 * 64 * 4, 9);
        for (int round = 0; round < 4; ++round) {
            ASSERT_NE(keepBusy(device, a, b, kBusyBytes), nullptr);
            std::vector<std::shared_ptr<Texture>> textures;
            for (int i = 0; i < 16; ++i) {
                auto t = device->createTexture(TextureType::tt2d, PixelFormat::rgba8unorm, 64, 64, 1, 1, 1, kUploaded);
                ASSERT_NE(t, nullptr);
                ASSERT_TRUE(t->upload(0, pixels.size(), pixels.data()));
                if (i % 2) textures.push_back(t);  // the others go at once
            }
        }
        // One left uploading when the device goes.
        ASSERT_NE(keepBusy(device, a, b, kBusyBytes), nullptr);
        auto last = device->createTexture(TextureType::tt2d, PixelFormat::rgba8unorm, 64, 64, 1, 1, 1, kUploaded);
        ASSERT_TRUE(last->upload(0, pixels.size(), pixels.data()));
        device->waitForIdle();
    }
    device.reset();
    EXPECT_EQ(validationErrorCount(), 0u);
}

// ---------------------------------------------------------------------------
// Descriptor pool sizing
// ---------------------------------------------------------------------------

// Regression test for the "black screen, zero CPU, zero errors" bug: a
// single fixed 100-set VkDescriptorPool, created once and never reset,
// silently failed every createBindGroup() call past the first ~100 -- see
// DeviceData::descriptorPools' doc comment. All allocations here happen
// within the same frame-ring generation (no createCommandEncoder() call in
// between), matching the real-world trigger noted in that comment: a busy
// UI frame with 150+ draw calls, each allocating its own descriptor set.
TEST(FrameRing, ManyBindGroupsInASingleGenerationAllSucceed) {
    auto device = tryCreateDevice();
    if (!device) GTEST_SKIP() << "No device on this platform";

    BindGroupLayoutDescriptor layoutDesc{};
    EntryObject entry{};
    entry.binding = 0;
    entry.visibility = ShaderStage::vertex;
    entry.type = EntryObjectType::buffer;
    entry.data.buffer.type = EntryObjectBufferType::uniform;
    entry.data.buffer.hasDinamicOffaset = false;
    entry.data.buffer.minBindingSize = 256;
    layoutDesc.entries.push_back(entry);
    auto layout = device->createBindGroupLayout(layoutDesc);
    ASSERT_NE(layout, nullptr);

    // The old fixed pool capped at 100 sets total; this comfortably exceeds
    // it while staying well under the new per-generation pool's 4096.
    constexpr int kBindGroups = 250;
    for (int i = 0; i < kBindGroups; ++i) {
        auto buffer = device->createBuffer(256, BufferUsage::uniform);
        ASSERT_NE(buffer, nullptr) << "bind group " << i;

        BindGroupDescriptor bgDesc{};
        bgDesc.layout = layout;
        bgDesc.entries = { {0, BufferBinding{buffer, 0, 256}} };
        auto bindGroup = device->createBindGroup(bgDesc);
        ASSERT_NE(bindGroup, nullptr) << "bind group " << i << " failed to allocate";
    }
}

// ---------------------------------------------------------------------------
// Upload / render thread separation
// ---------------------------------------------------------------------------

// Regression test for a VkCommandPool data race: Texture::upload() used to
// share the main render thread's VkCommandPool, and recording into a pool
// concurrently from two threads is undefined behavior in Vulkan (caught via
// the validation layer as UNASSIGNED-Threading-MultipleThreads-Write) --
// see DeviceData::uploadCommandPool's doc comment. This hammers upload()
// from a background thread while the main thread simultaneously submits
// ordinary frames. With CAMPELLO_GPU_VALIDATION=ON and the Khronos
// validation layer installed, a regression here is expected to surface as a
// validation error rather than a silent pass -- lavapipe alone is not
// guaranteed to reproduce the race deterministically.
TEST(FrameRing, ConcurrentTextureUploadDuringFrameSubmissionDoesNotCrash) {
    auto device = tryCreateDevice();
    if (!device) GTEST_SKIP() << "No device on this platform";

    constexpr uint32_t W = 4, H = 4;
    constexpr uint64_t byteSize = W * H * 4; // RGBA8
    auto tex = device->createTexture(
        TextureType::tt2d, PixelFormat::rgba8unorm,
        W, H, 1, 1, 1, TextureUsage::textureBinding);
    ASSERT_NE(tex, nullptr);

    auto buffer = device->createBuffer(1024, BufferUsage::storage);
    ASSERT_NE(buffer, nullptr);

#if defined(__EMSCRIPTEN__)
    // The web build is single-threaded (no -pthread / SharedArrayBuffer).
    GTEST_SKIP() << "Needs threads; the WebGPU/WASM build is single-threaded";
#endif
    constexpr int kIterations = 30;
    std::atomic<bool> uploadFailed{false};

    std::thread uploader([&] {
        uint8_t pixels[byteSize] = {};
        for (int i = 0; i < kIterations; ++i) {
            pixels[0] = static_cast<uint8_t>(i);
            if (!tex->upload(0, byteSize, pixels)) uploadFailed = true;
        }
    });

    for (int i = 0; i < kIterations; ++i) {
        auto encoder = device->createCommandEncoder();
        ASSERT_NE(encoder, nullptr) << "frame " << i;
        encoder->clearBuffer(buffer, 0, 1024);
        auto cmdBuffer = encoder->finish();
        ASSERT_NE(cmdBuffer, nullptr) << "frame " << i;
        device->submit(cmdBuffer);
    }

    uploader.join();
    EXPECT_FALSE(uploadFailed.load());
}

#if !defined(__EMSCRIPTEN__)  // single-threaded there

// A thread that records (a game drawing its world) doesn't hold up another
// one (a UI drawing its window), nor makes it skip a frame.
TEST(FrameRing, ThreadsRecordAtTheSameTime) {
    auto device = tryCreateDevice();
    if (!device) GTEST_SKIP() << "No device on this platform";
    auto buffer = device->createBuffer(1024, BufferUsage::storage);
    ASSERT_NE(buffer, nullptr);
    auto recording = device->createCommandEncoder();
    ASSERT_NE(recording, nullptr);
    recording->clearBuffer(buffer, 0, 1024);

    int made = 0;
    std::chrono::steady_clock::duration took{};
    std::thread([&] {
        const auto start = std::chrono::steady_clock::now();
        for (int i = 0; i < 2; ++i) {  // fewer than can be with the GPU at once
            auto mine = device->createBuffer(64, BufferUsage::storage);
            auto encoder = device->tryCreateCommandEncoder();
            if (!encoder) continue;
            encoder->clearBuffer(mine, 0, 64);
            device->submit(encoder->finish());
            ++made;
        }
        took = std::chrono::steady_clock::now() - start;
    }).join();
    EXPECT_EQ(made, 2);
    EXPECT_LT(took, std::chrono::seconds(1));

    device->submit(recording->finish());
    device->waitForIdle();
}

// Several threads, each drawing into textures of its own, reading them back,
// and dropping everything while the others record.
TEST(FrameRing, ThreadsDrawTheirOwnTextures) {
    auto device = tryCreateDevice();
    if (!device) GTEST_SKIP() << "No device on this platform";
    const uint64_t errorsBefore = validationErrorCount();
    constexpr int      kThreads = 3, kFrames = 60;
    constexpr uint32_t kSize = 64;
    std::atomic<int> noTexture{0}, noEncoder{0}, noPass{0}, noDownload{0}, wrong{0};
    std::vector<std::thread> threads;
    for (int t = 0; t < kThreads; ++t) {
        threads.emplace_back([&, t] {
            for (int f = 0; f < kFrames; ++f) {
                auto texture = device->createTexture(
                    TextureType::tt2d, PixelFormat::rgba8unorm, kSize, kSize, 1, 1, 1,
                    static_cast<TextureUsage>(int(TextureUsage::renderTarget) | int(TextureUsage::copySrc)));
                auto encoder = device->createCommandEncoder();
                if (!texture) { ++noTexture; continue; }
                if (!encoder) { ++noEncoder; continue; }
                const int value = (t * 80 + f) % 256;
                BeginRenderPassDescriptor pass{};
                ColorAttachment color{};
                color.view    = texture->createView(PixelFormat::rgba8unorm, 1);
                color.loadOp  = LoadOp::clear;
                color.storeOp = StoreOp::store;
                color.clearValue[0] = value / 255.f;
                color.clearValue[3] = 1.f;
                pass.colorAttachments = {color};
                auto renderPass = encoder->beginRenderPass(pass);
                if (!renderPass) { ++noPass; continue; }
                renderPass->end();
                device->submit(encoder->finish());
                if (f % 10 != 9) continue;  // dropped while the GPU may still draw it
                std::vector<uint8_t> pixels(kSize * kSize * 4);
                if (!texture->download(0, 0, pixels.data(), pixels.size())) { ++noDownload; continue; }
                for (size_t i = 0; i < pixels.size(); i += 4)
                    if (std::abs(int(pixels[i]) - value) > 1) { ++wrong; break; }
            }
        });
    }
    for (auto& t : threads) t.join();
    device->waitForIdle();
    EXPECT_EQ(noTexture, 0);
    EXPECT_EQ(noEncoder, 0);
    EXPECT_EQ(noPass, 0);
    EXPECT_EQ(noDownload, 0);
    EXPECT_EQ(wrong, 0);
    EXPECT_EQ(validationErrorCount(), errorsBefore);
}

// Bind groups for a thread that never records, before and after others do.
TEST(FrameRing, BindGroupsOnAThreadThatDoesNotRecord) {
    auto device = tryCreateDevice();
    if (!device) GTEST_SKIP() << "No device on this platform";
    BindGroupLayoutDescriptor layoutDesc{};
    layoutDesc.entries = {{0, ShaderStage::compute, EntryObjectType::buffer, {{false, 0, EntryObjectBufferType::storage}}}};
    auto layout = device->createBindGroupLayout(layoutDesc);
    auto buffer = device->createBuffer(256, BufferUsage::storage);
    ASSERT_NE(layout, nullptr);
    ASSERT_NE(buffer, nullptr);
    std::atomic<int> failed{0};
    auto make = [&](bool persistent) {
        BindGroupDescriptor desc{};
        desc.layout  = layout;
        desc.entries = {{0, BufferBinding{buffer, 0, 256}}};
        if (!device->createBindGroup(desc, persistent)) ++failed;
    };
    make(false);
    std::vector<std::thread> threads;
    for (int t = 0; t < 2; ++t)
        threads.emplace_back([&] { for (int i = 0; i < 300; ++i) make(i % 2 == 0); });
    for (int i = 0; i < 40; ++i) {
        auto encoder = device->createCommandEncoder();
        ASSERT_NE(encoder, nullptr);
        make(false);
        device->submit(encoder->finish());
    }
    for (auto& t : threads) t.join();
    EXPECT_EQ(failed, 0);
}
#endif
