// Which calls may wait, the same on every backend (wait_diagnostics.hpp):
// non-blocking functions never do, however busy the GPU is, and results of
// asynchronous ones arrive in Device::processEvents().

#include <gtest/gtest.h>
#include <cstdint>
#include <cstring>
#include <string>
#include <thread>
#include <vector>
#include <campello_gpu/device.hpp>
#include <campello_gpu/buffer.hpp>
#include <campello_gpu/texture.hpp>
#include <campello_gpu/fence.hpp>
#include <campello_gpu/command_encoder.hpp>
#include <campello_gpu/command_buffer.hpp>
#include <campello_gpu/validation_diagnostics.hpp>
#include <campello_gpu/wait_diagnostics.hpp>
#include "process_events.hpp"

using namespace systems::leal::campello_gpu;

namespace {

BufferUsage usages(std::initializer_list<BufferUsage> list) {
    int bits = 0;
    for (auto u : list) bits |= static_cast<int>(u);
    return static_cast<BufferUsage>(bits);
}

struct Work {
    static constexpr uint64_t kBytes = 64ull << 20;
    std::shared_ptr<Device> device = Device::createDefaultDevice(nullptr);
    std::shared_ptr<Buffer> a, b;

    // Queues long copies (about 2 GB), so that the GPU is busy for a while.
    std::shared_ptr<Fence> keepBusy() {
        const auto copies = usages({BufferUsage::copySrc, BufferUsage::copyDst});
        if (!a) a = device->createBuffer(kBytes, copies);
        if (!b) b = device->createBuffer(kBytes, copies);
        auto fence = device->createFence();
        auto encoder = device->createCommandEncoder();
        if (!a || !b || !fence || !encoder) return nullptr;
        for (int i = 0; i < 16; ++i) {
            encoder->copyBufferToBuffer(a, 0, b, 0, kBytes);
            encoder->copyBufferToBuffer(b, 0, a, 0, kBytes);
        }
        device->submit(encoder->finish(), fence);
        return fence;
    }
};

std::vector<uint8_t> pattern(size_t size, uint8_t seed) {
    std::vector<uint8_t> bytes(size);
    for (size_t i = 0; i < size; ++i) bytes[i] = static_cast<uint8_t>(i * 7 + seed);
    return bytes;
}

std::shared_ptr<Texture> makeTexture(Device& device) {
    return device.createTexture(TextureType::tt2d, PixelFormat::rgba8unorm, 16, 16, 1, 1, 1,
        static_cast<TextureUsage>(static_cast<int>(TextureUsage::textureBinding) |
                                  static_cast<int>(TextureUsage::copySrc) |
                                  static_cast<int>(TextureUsage::copyDst)));
}

} // namespace

TEST(Blocking, NonBlockingFunctionsNeverWait) {
    Work w;
    if (!w.device) GTEST_SKIP() << "No device on this platform";
    resetValidationErrorCount();
    auto texture = makeTexture(*w.device);
    ASSERT_NE(texture, nullptr);
    auto storage = w.device->createBuffer(1024, BufferUsage::storage);
    auto readable = w.device->createBuffer(1024, usages({BufferUsage::copyDst, BufferUsage::mapRead}));
    auto writable = w.device->createBuffer(1024, usages({BufferUsage::copySrc, BufferUsage::mapWrite}));
    ASSERT_TRUE(storage && readable && writable);

    auto busy = w.keepBusy();
    ASSERT_NE(busy, nullptr);
    auto encoder = w.device->createCommandEncoder();  // this one may wait
    ASSERT_NE(encoder, nullptr);
    const uint64_t before = blockingWaitCount();
#define EXPECT_NO_WAIT(what) EXPECT_EQ(blockingWaitCount(), before) << what

    const auto bytes = pattern(1024, 3);
    std::vector<uint8_t> out(1024), texels(1024);
    int results = 0;
    auto count = [&](bool ok) { results += ok; };

    EXPECT_TRUE(storage->upload(0, 1024, const_cast<uint8_t*>(bytes.data())));
    EXPECT_TRUE(storage->upload(5, 7, const_cast<uint8_t*>(bytes.data()) + 5));
    EXPECT_NO_WAIT("Buffer::upload, storage");
    EXPECT_TRUE(writable->upload(3, 9, const_cast<uint8_t*>(bytes.data()) + 3));
    EXPECT_NO_WAIT("Buffer::upload, mapWrite");
    EXPECT_TRUE(texture->upload(0, 1024, const_cast<uint8_t*>(bytes.data())));
    EXPECT_NO_WAIT("Texture::upload");
    auto filled = w.device->createBuffer(1024, BufferUsage::storage, const_cast<uint8_t*>(bytes.data()));
    EXPECT_NE(filled, nullptr);
    EXPECT_NO_WAIT("Device::createBuffer");

    encoder->copyBufferToBuffer(storage, 0, readable, 0, 1024);
    auto commands = encoder->finish();
    ASSERT_NE(commands, nullptr);
    auto fence = w.device->createFence();
    w.device->submit(commands, fence);
    EXPECT_NO_WAIT("Device::submit");
    fence->isSignaled();
    EXPECT_NO_WAIT("Fence::isSignaled");
    fence->wait(0);
    EXPECT_NO_WAIT("Fence::wait(0)");
    commands->getGPUExecutionTime();
    EXPECT_NO_WAIT("CommandBuffer::getGPUExecutionTime");
    int timings = 0;
    commands->getGPUExecutionTimeAsync([&](uint64_t) { ++timings; });
    EXPECT_NO_WAIT("CommandBuffer::getGPUExecutionTimeAsync");
    readable->downloadAsync(0, 1024, out.data(), count);
    EXPECT_NO_WAIT("Buffer::downloadAsync, mapRead");
    storage->downloadAsync(0, 512, texels.data(), count);
    EXPECT_NO_WAIT("Buffer::downloadAsync, storage");
    texture->downloadAsync(0, 0, texels.data(), 1024, count);
    EXPECT_NO_WAIT("Texture::downloadAsync");
    w.device->processEvents();
    EXPECT_NO_WAIT("Device::processEvents");
    w.device->tryCreateCommandEncoder();
    EXPECT_NO_WAIT("Device::tryCreateCommandEncoder");
    // Dropped with the GPU still using them.
    storage.reset(); writable.reset(); filled.reset(); texture.reset(); commands.reset(); fence.reset(); encoder.reset();
    EXPECT_NO_WAIT("dropping resources");
#undef EXPECT_NO_WAIT

    EXPECT_TRUE(processEventsUntil(*w.device, [&] { return results == 3 && timings == 1; }))
        << results << " downloads, " << timings << " timings";
    EXPECT_EQ(out, bytes);
    EXPECT_EQ(texels, bytes);
    w.device->waitForIdle();
    EXPECT_EQ(validationErrorCount(), 0u);
}

TEST(Blocking, AsyncResultsArriveInProcessEventsInOrder) {
    Work w;
    if (!w.device) GTEST_SKIP() << "No device on this platform";
    auto bytes = pattern(256, 9);
    auto buffer = w.device->createBuffer(256, BufferUsage::storage, bytes.data());
    auto texture = makeTexture(*w.device);
    ASSERT_TRUE(buffer && texture);
    std::vector<uint8_t> out(256), texels(1024);
    std::vector<int> order;
    const auto caller = std::this_thread::get_id();
    auto note = [&](int id) {
        EXPECT_EQ(std::this_thread::get_id(), caller);
        order.push_back(id);
    };
    buffer->downloadAsync(0, 256, out.data(), [&](bool ok) { EXPECT_TRUE(ok); note(1); });
    texture->downloadAsync(0, 0, texels.data(), 1024, [&](bool ok) { EXPECT_TRUE(ok); note(2); });
    buffer->downloadAsync(0, 512, out.data(), [&](bool ok) { EXPECT_FALSE(ok); note(3); });  // out of range
    buffer->downloadAsync(0, 0, out.data(), [&](bool ok) { EXPECT_TRUE(ok); note(4); });

    w.device->waitForIdle();
    for (int i = 0; i < 50; ++i) sleepBriefly();
    EXPECT_TRUE(order.empty()) << "a callback ran outside processEvents()";

    EXPECT_EQ(w.device->processEvents(), 4u);
    EXPECT_EQ(order, (std::vector<int>{1, 2, 3, 4}));
    EXPECT_EQ(out, bytes);
    EXPECT_EQ(w.device->processEvents(), 0u);
}

TEST(Blocking, DestroyingTheDeviceFailsUndeliveredResults) {
    Work w;
    if (!w.device) GTEST_SKIP() << "No device on this platform";
    auto buffer = w.device->createBuffer(256, BufferUsage::storage);
    ASSERT_NE(buffer, nullptr);
    std::vector<uint8_t> out(256);
    int calls = 0;
    buffer->downloadAsync(0, 256, out.data(), [&](bool ok) { ++calls; EXPECT_FALSE(ok); });
    buffer.reset();
    w.device.reset();
    EXPECT_EQ(calls, 1);
}

TEST(Blocking, TryCreateCommandEncoderGivesUpInsteadOfWaiting) {
    Work w;
    if (!w.device) GTEST_SKIP() << "No device on this platform";
#if defined(__EMSCRIPTEN__)
    GTEST_SKIP() << "The browser queues any number of submits";
#endif
    auto small = w.device->createBuffer(1024, BufferUsage::storage);
    auto busy = w.keepBusy();
    ASSERT_TRUE(small && busy);
    const uint64_t before = blockingWaitCount();
    int submitted = 0;
    for (; submitted < 200; ++submitted) {
        auto encoder = w.device->tryCreateCommandEncoder();
        if (!encoder) break;
        encoder->clearBuffer(small, 0, 1024);
        w.device->submit(encoder->finish());
    }
    EXPECT_LT(submitted, 200) << "never had to wait";
    EXPECT_EQ(blockingWaitCount(), before);
    w.device->waitForIdle();
    EXPECT_NE(w.device->tryCreateCommandEncoder(), nullptr);
}

// No fence needed: a download reads what earlier submits wrote.
TEST(Blocking, DownloadsSeeEarlierSubmits) {
    Work w;
    if (!w.device) GTEST_SKIP() << "No device on this platform";
    for (auto usage : {usages({BufferUsage::copyDst, BufferUsage::mapRead}),
                       usages({BufferUsage::copyDst, BufferUsage::storage})}) {
        auto target = w.device->createBuffer(4096, usage);
        ASSERT_NE(target, nullptr);
        std::vector<uint8_t> async(4096), sync(4096);
        bool done = false;
        for (uint8_t round = 1; round <= 3; ++round) {
            auto bytes = pattern(4096, round);
            auto source = w.device->createBuffer(4096, usages({BufferUsage::copySrc, BufferUsage::copyDst}), bytes.data());
            ASSERT_NE(source, nullptr);
            ASSERT_NE(w.keepBusy(), nullptr);
            auto encoder = w.device->createCommandEncoder();
            encoder->copyBufferToBuffer(source, 0, target, 0, 4096);
            w.device->submit(encoder->finish());
            done = false;
            target->downloadAsync(0, 4096, async.data(), [&](bool ok) { done = ok; });
            ASSERT_TRUE(target->download(0, 4096, sync.data()));
            EXPECT_EQ(sync, bytes);
            EXPECT_TRUE(processEventsUntil(*w.device, [&] { return done; }));
            EXPECT_EQ(async, bytes);
        }
    }
}

TEST(Blocking, SlowWaitsAreReportedByName) {
    Work w;
    if (!w.device) GTEST_SKIP() << "No device on this platform";
    auto buffer = w.device->createBuffer(256, BufferUsage::storage);
    auto busy = w.keepBusy();
    ASSERT_TRUE(buffer && busy);
    if (busy->isSignaled()) GTEST_SKIP() << "This driver runs submits at once (a software one)";
    std::vector<uint8_t> out(256);
    std::vector<std::string> names;
    double waited = 0;
    setSlowWaitReport(0.001, [&](const char* function, double ms) { names.push_back(function); waited = ms; });
    const uint64_t before = blockingWaitCount();
    EXPECT_TRUE(buffer->download(0, 256, out.data()));
    setSlowWaitReport(0);
    EXPECT_EQ(blockingWaitCount(), before + 1);
    EXPECT_EQ(names, (std::vector<std::string>{"Buffer::download"}));
    EXPECT_GT(waited, 0.0);
}

// Any offset and size, leaving the bytes around as they were.
TEST(Blocking, UnalignedUploadsKeepTheirNeighbours) {
    Work w;
    if (!w.device) GTEST_SKIP() << "No device on this platform";
    resetValidationErrorCount();
    auto expected = pattern(22, 40);
    auto buffer = w.device->createBuffer(22, BufferUsage::storage, expected.data());
    ASSERT_NE(buffer, nullptr);
    uint8_t seed = 1;
    std::vector<uint8_t> out(22);
    for (uint64_t offset = 0; offset < 6; ++offset) {
        for (uint64_t size : {1, 2, 3, 4, 5, 8, 11, 16}) {
            auto bytes = pattern(size, seed += 13);
            ASSERT_TRUE(buffer->upload(offset, size, bytes.data()));
            std::memcpy(expected.data() + offset, bytes.data(), size);
            ASSERT_TRUE(buffer->download(0, 22, out.data()));
            ASSERT_EQ(out, expected) << "offset " << offset << ", size " << size;
        }
    }
    EXPECT_FALSE(buffer->upload(20, 3, expected.data()));
    EXPECT_EQ(validationErrorCount(), 0u);
}
