// Texture::upload() and Buffer::upload() don't submit by themselves: they are
// collected and go to the GPU ahead of the next submission. Nobody may notice.

#include <gtest/gtest.h>
#include <atomic>
#include <cstdint>
#include <cstring>
#include <memory>
#include <thread>
#include <vector>
#include <campello_gpu/device.hpp>
#include <campello_gpu/buffer.hpp>
#include <campello_gpu/texture.hpp>
#include <campello_gpu/fence.hpp>
#include <campello_gpu/command_encoder.hpp>
#include <campello_gpu/command_buffer.hpp>
#include <campello_gpu/validation_diagnostics.hpp>
#include "process_events.hpp"

using namespace systems::leal::campello_gpu;

namespace {

constexpr uint32_t kSide  = 16;
constexpr uint32_t kBytes = kSide * kSide * 4;

std::vector<uint8_t> pattern(size_t size, uint32_t seed) {
    std::vector<uint8_t> bytes(size);
    for (size_t i = 0; i < size; ++i) bytes[i] = static_cast<uint8_t>(i * 7 + seed * 31 + 1);
    return bytes;
}

// `gpuWritten`: a render target, which on Metal has GPU-only memory.
std::shared_ptr<Texture> makeTexture(Device& device, bool gpuWritten, uint32_t side = kSide) {
    int usage = static_cast<int>(TextureUsage::textureBinding) | static_cast<int>(TextureUsage::copySrc) |
                static_cast<int>(TextureUsage::copyDst);
    if (gpuWritten) usage |= static_cast<int>(TextureUsage::renderTarget);
    return device.createTexture(TextureType::tt2d, PixelFormat::rgba8unorm, side, side, 1, 1, 1,
                                static_cast<TextureUsage>(usage));
}

class Uploads : public ::testing::TestWithParam<bool> {
protected:
    std::shared_ptr<Device> device = Device::createDefaultDevice(nullptr);
    void SetUp() override {
        if (!device) GTEST_SKIP() << "No device on this platform";
        resetValidationErrorCount();
    }
    void TearDown() override {
        if (!device) return;
        device->waitForIdle();
        EXPECT_EQ(validationErrorCount(), 0u);
    }
};

} // namespace

TEST_P(Uploads, ManyAreAllThereInTheNextSubmission) {
    constexpr int kCount = 40;
    auto readback = device->createBuffer(uint64_t(kBytes) * 4 * kCount,
        static_cast<BufferUsage>(static_cast<int>(BufferUsage::copyDst) | static_cast<int>(BufferUsage::mapRead)));
    ASSERT_NE(readback, nullptr);
    std::vector<std::shared_ptr<Texture>> textures;
    for (int i = 0; i < kCount; ++i) {
        textures.push_back(makeTexture(*device, GetParam()));
        ASSERT_NE(textures.back(), nullptr);
        auto bytes = pattern(kBytes, i);
        ASSERT_TRUE(textures.back()->upload(0, kBytes, bytes.data()));
        // `bytes` goes away here: the caller's memory isn't used after upload().
    }
    auto encoder = device->createCommandEncoder();
    ASSERT_NE(encoder, nullptr);
    for (int i = 0; i < kCount; ++i)
        encoder->copyTextureToBuffer(textures[i], 0, 0, readback, uint64_t(kBytes) * 4 * i, 256);
    device->submit(encoder->finish());

    std::vector<uint8_t> out(uint64_t(kBytes) * 4 * kCount);
    ASSERT_TRUE(readback->download(0, out.size(), out.data()));
    for (int i = 0; i < kCount; ++i) {
        const auto expected = pattern(kBytes, i);
        for (uint32_t row = 0; row < kSide; ++row)
            ASSERT_EQ(0, memcmp(&out[size_t(kBytes) * 4 * i + row * 256], &expected[row * kSide * 4], kSide * 4))
                << "texture " << i << ", row " << row;
    }
}

TEST_P(Uploads, TheLastOneToATextureWins) {
    auto texture = makeTexture(*device, GetParam());
    ASSERT_NE(texture, nullptr);
    for (int round = 0; round < 3; ++round) {
        for (int i = 0; i < 5; ++i) {
            auto bytes = pattern(kBytes, round * 10 + i);
            ASSERT_TRUE(texture->upload(0, kBytes, bytes.data()));
        }
        std::vector<uint8_t> out(kBytes);
        ASSERT_TRUE(texture->download(0, 0, out.data(), kBytes));
        EXPECT_EQ(out, pattern(kBytes, round * 10 + 4)) << "round " << round;
    }
}

TEST_P(Uploads, ArriveWithoutASubmission) {
    auto texture = makeTexture(*device, GetParam());
    auto buffer  = device->createBuffer(kBytes, BufferUsage::storage);
    ASSERT_TRUE(texture && buffer);
    auto a = pattern(kBytes, 5), b = pattern(kBytes, 6);
    ASSERT_TRUE(texture->upload(0, kBytes, a.data()));
    ASSERT_TRUE(buffer->upload(0, kBytes, b.data()));
    std::vector<uint8_t> fromTexture(kBytes), fromBuffer(kBytes);
    int results = 0;
    texture->downloadAsync(0, 0, fromTexture.data(), kBytes, [&](bool ok) { results += ok; });
    buffer->downloadAsync(0, kBytes, fromBuffer.data(), [&](bool ok) { results += ok; });
    ASSERT_TRUE(processEventsUntil(*device, [&] { return results == 2; }));
    EXPECT_EQ(fromTexture, a);
    EXPECT_EQ(fromBuffer, b);

    // Nothing follows but processEvents(), waitForIdle() or the end of the device.
    ASSERT_TRUE(texture->upload(0, kBytes, b.data()));
    device->processEvents();
    ASSERT_TRUE(texture->upload(0, kBytes, a.data()));
    device->waitForIdle();
    ASSERT_TRUE(texture->upload(0, kBytes, b.data()));
}

TEST_P(Uploads, DroppedRightAfterwards) {
    for (int i = 0; i < 200; ++i) {
        auto texture = makeTexture(*device, GetParam(), 64);
        auto buffer  = device->createBuffer(kBytes, BufferUsage::storage);
        ASSERT_TRUE(texture && buffer);
        auto bytes = pattern(64 * 64 * 4, i);
        ASSERT_TRUE(texture->upload(0, bytes.size(), bytes.data()));
        ASSERT_TRUE(buffer->upload(0, kBytes, bytes.data()));
        if (i % 50 == 49) device->processEvents();
    }
}

// Larger than what is collected before it's sent on its own.
TEST_P(Uploads, LargeOnesBetweenSmallOnes) {
    constexpr uint32_t kLarge = 2048;  // 16 MB
    auto large = makeTexture(*device, GetParam(), kLarge), small = makeTexture(*device, GetParam());
    ASSERT_TRUE(large && small);
    auto s = pattern(kBytes, 1), l = pattern(size_t(kLarge) * kLarge * 4, 2), s2 = pattern(kBytes, 3);
    ASSERT_TRUE(small->upload(0, kBytes, s.data()));
    ASSERT_TRUE(large->upload(0, l.size(), l.data()));
    ASSERT_TRUE(small->upload(0, kBytes, s2.data()));
    std::vector<uint8_t> out(kBytes), outLarge(l.size());
    ASSERT_TRUE(small->download(0, 0, out.data(), kBytes));
    ASSERT_TRUE(large->download(0, 0, outLarge.data(), outLarge.size()));
    EXPECT_EQ(out, s2);
    EXPECT_TRUE(outLarge == l);
}

#ifndef __EMSCRIPTEN__
TEST_P(Uploads, ThreadsUploadWhileAnotherSubmits) {
    std::atomic<bool> stop{false};
    std::atomic<int>  wrong{0}, rounds{0};
    std::vector<std::thread> loaders;
    for (int t = 0; t < 3; ++t) {
        loaders.emplace_back([&, t] {
            for (int i = 0; i < 60; ++i) {
                auto texture = makeTexture(*device, GetParam());
                auto bytes = pattern(kBytes, t * 100 + i);
                std::vector<uint8_t> out(kBytes);
                if (!texture || !texture->upload(0, kBytes, bytes.data()) ||
                    (i % 4 == 0 && (!texture->download(0, 0, out.data(), kBytes) || out != bytes))) ++wrong;
                ++rounds;
            }
        });
    }
    std::thread frames([&] {
        auto a = device->createBuffer(1 << 20, BufferUsage::storage);
        auto b = device->createBuffer(1 << 20, BufferUsage::storage);
        while (!stop) {
            auto encoder = device->createCommandEncoder();
            if (!encoder) continue;
            encoder->copyBufferToBuffer(a, 0, b, 0, 1 << 20);
            device->submit(encoder->finish());
            device->processEvents();
        }
    });
    for (auto& l : loaders) l.join();
    stop = true;
    frames.join();
    EXPECT_EQ(wrong, 0);
    EXPECT_EQ(rounds, 180);
}
#endif

INSTANTIATE_TEST_SUITE_P(Textures, Uploads, ::testing::Bool(),
                         [](const auto& info) { return info.param ? "GpuWritten" : "Sampled"; });
