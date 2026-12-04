// Platform integration tests for GPU -> CPU readback without stalls: a
// texture copied into a mapRead buffer with padded rows, in a submission
// tracked by a fence, read once the fence is signaled.
//
// Requires a real GPU device (BUILD_INTEGRATION_TESTS=ON).

#include <gtest/gtest.h>
#include <campello_gpu/buffer.hpp>
#include <campello_gpu/command_encoder.hpp>
#include <campello_gpu/device.hpp>
#include <campello_gpu/fence.hpp>
#include <campello_gpu/texture.hpp>
#include <campello_gpu/constants/buffer_usage.hpp>
#include <campello_gpu/constants/pixel_format.hpp>
#include <campello_gpu/constants/texture_type.hpp>
#include <campello_gpu/constants/texture_usage.hpp>

#include <cstdint>
#include <vector>

#if defined(__EMSCRIPTEN__)
#include <emscripten.h>
#else
#include <chrono>
#include <thread>
#endif

using namespace systems::leal::campello_gpu;

namespace {

constexpr uint32_t kWidth = 5;      // 20 bytes per row: far from 256
constexpr uint32_t kHeight = 3;
constexpr uint64_t kBytesPerRow = 256;  // the portable copy alignment

std::shared_ptr<Device> tryCreateDevice() {
#if defined(__ANDROID__) || defined(__APPLE__) || defined(_WIN32) || defined(__linux__) || defined(__EMSCRIPTEN__)
    return Device::createDefaultDevice(nullptr);
#else
    return nullptr;
#endif
}

uint8_t texel(uint32_t x, uint32_t y, uint32_t c) {
    return static_cast<uint8_t>(y * 64 + x * 8 + c + 1);
}

// A kWidth x kHeight rgba8unorm texture with a distinct value in every byte.
std::shared_ptr<Texture> makePatternTexture(Device& device) {
    auto texture = device.createTexture(
        TextureType::tt2d, PixelFormat::rgba8unorm, kWidth, kHeight, 1, 1, 1,
        static_cast<TextureUsage>(static_cast<int>(TextureUsage::copySrc) |
                                  static_cast<int>(TextureUsage::copyDst)));
    if (!texture) return nullptr;
    std::vector<uint8_t> pixels(kWidth * kHeight * 4);
    for (uint32_t y = 0; y < kHeight; ++y)
        for (uint32_t x = 0; x < kWidth; ++x)
            for (uint32_t c = 0; c < 4; ++c) pixels[(y * kWidth + x) * 4 + c] = texel(x, y, c);
    if (!texture->upload(0, pixels.size(), pixels.data())) return nullptr;
    return texture;
}

// Every texel of every padded row, at its place.
void expectPaddedRows(const std::vector<uint8_t>& bytes) {
    for (uint32_t y = 0; y < kHeight; ++y)
        for (uint32_t x = 0; x < kWidth; ++x)
            for (uint32_t c = 0; c < 4; ++c)
                ASSERT_EQ(bytes[y * kBytesPerRow + x * 4 + c], texel(x, y, c))
                    << "x=" << x << " y=" << y << " c=" << c;
}

// One turn of a frame loop: on the web, the browser's event loop must run
// for the queue's callbacks to arrive.
void yieldBriefly() {
#if defined(__EMSCRIPTEN__)
    emscripten_sleep(1);
#else
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
#endif
}

std::shared_ptr<Buffer> makeReadbackBuffer(Device& device) {
    return device.createBuffer(kBytesPerRow * kHeight,
        static_cast<BufferUsage>(static_cast<int>(BufferUsage::mapRead) |
                                 static_cast<int>(BufferUsage::copyDst)));
}

} // namespace

// copyTextureToBuffer() lays rows out `bytesPerRow` apart on every backend.
// (Vulkan used to ignore bytesPerRow and pack rows tightly.)
TEST(Readback, CopyTextureToBufferHonoursBytesPerRow) {
    auto device = tryCreateDevice();
    if (!device) GTEST_SKIP() << "No device on this platform";
    auto texture = makePatternTexture(*device);
    ASSERT_NE(texture, nullptr);
    auto buffer = makeReadbackBuffer(*device);
    ASSERT_NE(buffer, nullptr);

    auto encoder = device->createCommandEncoder();
    ASSERT_NE(encoder, nullptr);
    encoder->copyTextureToBuffer(texture, 0, 0, buffer, 0, kBytesPerRow);
    auto fence = device->createFence();
    device->submit(encoder->finish(), fence);
    ASSERT_TRUE(fence->wait());

    std::vector<uint8_t> bytes(kBytesPerRow * kHeight);
    ASSERT_TRUE(buffer->download(0, bytes.size(), bytes.data()));
    expectPaddedRows(bytes);
}

// The non-blocking pattern: record the copy, submit with a fence, carry on;
// once isSignaled() (a poll), downloadAsync() reads the mapRead buffer.
TEST(Readback, FencedCopyThenDownloadAsync) {
    auto device = tryCreateDevice();
    if (!device) GTEST_SKIP() << "No device on this platform";
    auto texture = makePatternTexture(*device);
    ASSERT_NE(texture, nullptr);
    auto buffer = makeReadbackBuffer(*device);
    ASSERT_NE(buffer, nullptr);

    auto encoder = device->createCommandEncoder();
    encoder->copyTextureToBuffer(texture, 0, 0, buffer, 0, kBytesPerRow);
    auto fence = device->createFence();
    device->submit(encoder->finish(), fence);

    // Poll as a frame loop would, yielding between polls.
    for (int i = 0; i < 5000 && !fence->isSignaled(); ++i) {
        yieldBriefly();
    }
    ASSERT_TRUE(fence->isSignaled());

    std::vector<uint8_t> bytes(kBytesPerRow * kHeight, 0);
    int calls = 0;
    bool ok = false;
    buffer->downloadAsync(0, bytes.size(), bytes.data(), [&](bool success) {
        ++calls;
        ok = success;
    });
    for (int i = 0; i < 5000 && calls == 0; ++i) {
        yieldBriefly();
    }
    ASSERT_EQ(calls, 1);
    ASSERT_TRUE(ok);
    expectPaddedRows(bytes);
}
