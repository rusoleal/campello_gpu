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

// Polls, as a page can't block.
bool waitForFence(Fence& fence) {
    for (int i = 0; i < 5000 && !fence.isSignaled(); ++i) {
#if defined(__EMSCRIPTEN__)
        emscripten_sleep(1);
#else
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
#endif
    }
    return fence.isSignaled();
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

// Buffer layouts with rows any texel-aligned distance apart, from any
// texel-aligned offset. D3D12 copies need rows 256 apart from a multiple of
// 512, so its backend stages such layouts; WebGPU refuses them (its rows must
// be 256 apart), so these don't run there.
#if !defined(__EMSCRIPTEN__)
namespace {

std::shared_ptr<Buffer> makeUploadBuffer(Device& device, const std::vector<uint8_t>& bytes) {
    auto buffer = device.createBuffer(bytes.size(), BufferUsage::copySrc);
    if (!buffer) return nullptr;
    std::vector<uint8_t> copy = bytes;
    if (!buffer->upload(0, copy.size(), copy.data())) return nullptr;
    return buffer;
}

// The texture read back, rows kBytesPerRow apart.
std::vector<uint8_t> readTexture(Device& device, std::shared_ptr<Texture> texture) {
    auto buffer = makeReadbackBuffer(device);
    if (!buffer) return {};
    auto encoder = device.createCommandEncoder();
    encoder->copyTextureToBuffer(texture, 0, 0, buffer, 0, kBytesPerRow);
    auto fence = device.createFence();
    device.submit(encoder->finish(), fence);
    if (!fence->wait()) return {};
    std::vector<uint8_t> bytes(kBytesPerRow * kHeight);
    if (!buffer->download(0, bytes.size(), bytes.data())) return {};
    return bytes;
}

} // namespace

// Tightly packed rows, four bytes into the buffer.
TEST(Readback, CopyTextureToBufferTightAtAnOffset) {
    auto device = tryCreateDevice();
    if (!device) GTEST_SKIP() << "No device on this platform";
    auto texture = makePatternTexture(*device);
    ASSERT_NE(texture, nullptr);
    constexpr uint64_t kOffset = 4, kPitch = kWidth * 4;
    auto buffer = device->createBuffer(kOffset + kPitch * kHeight,
        static_cast<BufferUsage>(static_cast<int>(BufferUsage::mapRead) |
                                 static_cast<int>(BufferUsage::copyDst)));
    ASSERT_NE(buffer, nullptr);

    auto encoder = device->createCommandEncoder();
    encoder->copyTextureToBuffer(texture, 0, 0, buffer, kOffset, kPitch);
    auto fence = device->createFence();
    device->submit(encoder->finish(), fence);
    ASSERT_TRUE(fence->wait());

    std::vector<uint8_t> bytes(kOffset + kPitch * kHeight);
    ASSERT_TRUE(buffer->download(0, bytes.size(), bytes.data()));
    for (uint32_t y = 0; y < kHeight; ++y)
        for (uint32_t x = 0; x < kWidth; ++x)
            for (uint32_t c = 0; c < 4; ++c)
                ASSERT_EQ(bytes[kOffset + y * kPitch + x * 4 + c], texel(x, y, c))
                    << "x=" << x << " y=" << y << " c=" << c;
}

// A whole texture from rows 24 bytes apart, starting 4 bytes in.
TEST(Readback, CopyBufferToTextureUnalignedLayout) {
    auto device = tryCreateDevice();
    if (!device) GTEST_SKIP() << "No device on this platform";
    constexpr uint64_t kOffset = 4, kPitch = kWidth * 4 + 4;
    std::vector<uint8_t> source(kOffset + kPitch * kHeight, 0xAB);
    for (uint32_t y = 0; y < kHeight; ++y)
        for (uint32_t x = 0; x < kWidth; ++x)
            for (uint32_t c = 0; c < 4; ++c) source[kOffset + y * kPitch + x * 4 + c] = texel(x, y, c);
    auto buffer = makeUploadBuffer(*device, source);
    ASSERT_NE(buffer, nullptr);
    auto texture = device->createTexture(
        TextureType::tt2d, PixelFormat::rgba8unorm, kWidth, kHeight, 1, 1, 1,
        static_cast<TextureUsage>(static_cast<int>(TextureUsage::copySrc) |
                                  static_cast<int>(TextureUsage::copyDst)));
    ASSERT_NE(texture, nullptr);

    auto encoder = device->createCommandEncoder();
    encoder->copyBufferToTexture(buffer, kOffset, kPitch, texture, 0, 0);
    auto fence = device->createFence();
    device->submit(encoder->finish(), fence);
    ASSERT_TRUE(fence->wait());

    const auto bytes = readTexture(*device, texture);
    ASSERT_EQ(bytes.size(), kBytesPerRow * kHeight);
    expectPaddedRows(bytes);
}

// A 3 x 2 rectangle at (1, 1) from rows 16 bytes apart, starting 8 bytes in;
// the texels around it keep theirs.
TEST(Readback, CopyBufferToTextureRegionUnalignedLayout) {
    auto device = tryCreateDevice();
    if (!device) GTEST_SKIP() << "No device on this platform";
    auto texture = makePatternTexture(*device);
    ASSERT_NE(texture, nullptr);
    constexpr uint32_t kX = 1, kY = 1, kW = 3, kH = 2;
    constexpr uint64_t kOffset = 8, kPitch = kW * 4 + 4;
    auto inRect = [](uint32_t x, uint32_t y) { return x >= kX && x < kX + kW && y >= kY && y < kY + kH; };
    auto painted = [](uint32_t x, uint32_t y, uint32_t c) { return static_cast<uint8_t>(0xC0 + y * 16 + x * 4 + c); };
    std::vector<uint8_t> source(kOffset + kPitch * kH, 0xAB);
    for (uint32_t y = 0; y < kH; ++y)
        for (uint32_t x = 0; x < kW; ++x)
            for (uint32_t c = 0; c < 4; ++c)
                source[kOffset + y * kPitch + x * 4 + c] = painted(kX + x, kY + y, c);
    auto buffer = makeUploadBuffer(*device, source);
    ASSERT_NE(buffer, nullptr);

    auto encoder = device->createCommandEncoder();
    encoder->copyBufferToTextureRegion(buffer, kOffset, kPitch, texture, 0, 0, kX, kY, kW, kH);
    auto fence = device->createFence();
    device->submit(encoder->finish(), fence);
    ASSERT_TRUE(fence->wait());

    const auto bytes = readTexture(*device, texture);
    ASSERT_EQ(bytes.size(), kBytesPerRow * kHeight);
    for (uint32_t y = 0; y < kHeight; ++y)
        for (uint32_t x = 0; x < kWidth; ++x)
            for (uint32_t c = 0; c < 4; ++c)
                ASSERT_EQ(bytes[y * kBytesPerRow + x * 4 + c], inRect(x, y) ? painted(x, y, c) : texel(x, y, c))
                    << "x=" << x << " y=" << y << " c=" << c;
}
#endif

// createBuffer(size, usage, data) buffers come and go every frame, and the
// D3D12 backend reuses their memory: each must hold its own contents when the
// GPU reads it, though the ones before were dropped without waiting for it.
TEST(Readback, ShortLivedFilledBuffersKeepTheirOwnContents) {
    auto device = tryCreateDevice();
    if (!device) GTEST_SKIP() << "no GPU device";

    constexpr uint32_t kRounds = 64, kWords = 256;
    auto staging = device->createBuffer(
        uint64_t(kRounds) * kWords * 4,
        static_cast<BufferUsage>(static_cast<int>(BufferUsage::copyDst) | static_cast<int>(BufferUsage::mapRead)));
    ASSERT_NE(staging, nullptr);

    std::shared_ptr<Fence> fence;
    for (uint32_t round = 0; round < kRounds; ++round) {
        std::vector<uint32_t> words(kWords);
        for (uint32_t i = 0; i < kWords; ++i) words[i] = round * 1000 + i;
        auto buffer = device->createBuffer(
            kWords * 4,
            static_cast<BufferUsage>(static_cast<int>(BufferUsage::storage) | static_cast<int>(BufferUsage::copySrc)),
            words.data());
        ASSERT_NE(buffer, nullptr);
        auto encoder = device->createCommandEncoder();
        ASSERT_NE(encoder, nullptr);
        encoder->copyBufferToBuffer(buffer, 0, staging, uint64_t(round) * kWords * 4, kWords * 4);
        fence = device->createFence();
        device->submit(encoder->finish(), fence);
    }   // every buffer dropped right after its submit
    ASSERT_TRUE(waitForFence(*fence));

    std::vector<uint32_t> read(kRounds * kWords);
    ASSERT_TRUE(staging->download(0, read.size() * 4, read.data()));
    for (uint32_t round = 0; round < kRounds; ++round)
        for (uint32_t i = 0; i < kWords; ++i)
            ASSERT_EQ(read[round * kWords + i], round * 1000 + i) << "buffer " << round << ", word " << i;
}

// upload() doesn't wait for the GPU: each submission still sees the contents
// uploaded before it, not the ones uploaded after.
TEST(Readback, UploadsAreInOrderWithSubmissions) {
    auto device = tryCreateDevice();
    if (!device) GTEST_SKIP() << "no GPU device";
#if !defined(_WIN32)
    GTEST_SKIP() << "where buffers are CPU-visible, an upload changes what earlier submissions still read";
#endif
    constexpr uint32_t kRounds = 32, kWords = 4096;
    const auto src = static_cast<BufferUsage>(static_cast<int>(BufferUsage::storage) | static_cast<int>(BufferUsage::copySrc));
    auto buffer  = device->createBuffer(kWords * 4, src);
    auto staging = device->createBuffer(
        uint64_t(kRounds) * kWords * 4,
        static_cast<BufferUsage>(static_cast<int>(BufferUsage::copyDst) | static_cast<int>(BufferUsage::mapRead)));
    ASSERT_NE(buffer, nullptr);
    ASSERT_NE(staging, nullptr);

    std::shared_ptr<Fence> fence;
    for (uint32_t round = 0; round < kRounds; ++round) {
        std::vector<uint32_t> words(kWords, round + 1);
        ASSERT_TRUE(buffer->upload(0, kWords * 4, words.data()));
        auto encoder = device->createCommandEncoder();
        encoder->copyBufferToBuffer(buffer, 0, staging, uint64_t(round) * kWords * 4, kWords * 4);
        fence = device->createFence();
        device->submit(encoder->finish(), fence);
    }
    ASSERT_TRUE(waitForFence(*fence));

    std::vector<uint32_t> read(kRounds * kWords);
    ASSERT_TRUE(staging->download(0, read.size() * 4, read.data()));
    for (uint32_t round = 0; round < kRounds; ++round) {
        ASSERT_EQ(read[round * kWords], round + 1);
        ASSERT_EQ(read[round * kWords + kWords - 1], round + 1);
    }
}
