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
#include <campello_gpu/constants/feature.hpp>
#include <campello_gpu/validation_diagnostics.hpp>
#include <campello_gpu/wait_diagnostics.hpp>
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

// Every mip level of every cube face on its own, in any order.
TEST_P(Uploads, OneMipLevelOfOneLayer) {
    int usage = static_cast<int>(TextureUsage::textureBinding) | static_cast<int>(TextureUsage::copySrc) |
                static_cast<int>(TextureUsage::copyDst);
    if (GetParam()) usage |= static_cast<int>(TextureUsage::renderTarget);
    constexpr uint32_t kMips = 3, kFaces = 6;
    auto cube = device->createTexture(TextureType::ttCube, PixelFormat::rgba8unorm, kSide, kSide, 1, kMips, 1,
                                      static_cast<TextureUsage>(usage));
    ASSERT_NE(cube, nullptr);
    auto bytesOf = [](uint32_t mip) { return uint64_t(kSide >> mip) * (kSide >> mip) * 4; };
    auto seed    = [](uint32_t mip, uint32_t face) { return face * 10 + mip; };
    for (uint32_t mip = kMips; mip-- > 0;) {
        for (uint32_t face = 0; face < kFaces; ++face) {
            auto bytes = pattern(bytesOf(mip), seed(mip, face));
            ASSERT_TRUE(cube->upload(mip, face, bytes.data(), bytes.size())) << mip << " " << face;
        }
    }
    // One again: the others keep their contents.
    auto again = pattern(bytesOf(1), 99);
    ASSERT_TRUE(cube->upload(1, 4, again.data(), again.size()));
    for (uint32_t mip = 0; mip < kMips; ++mip) {
        for (uint32_t face = 0; face < kFaces; ++face) {
            std::vector<uint8_t> out(bytesOf(mip));
            ASSERT_TRUE(cube->download(mip, face, out.data(), out.size()));
            EXPECT_EQ(out, mip == 1 && face == 4 ? again : pattern(bytesOf(mip), seed(mip, face)))
                << "mip " << mip << ", face " << face;
        }
    }
    EXPECT_FALSE(cube->upload(kMips, 0, again.data(), again.size()));
    EXPECT_FALSE(cube->upload(0, kFaces, again.data(), again.size()));
    EXPECT_FALSE(cube->upload(0, 0, again.data(), again.size())) << "too short for mip 0";
    EXPECT_FALSE(cube->upload(0, 0, nullptr, kBytes));
}

// uploadAsync(): in the background, on a discrete GPU's copy queue. Most
// integrated GPUs run these on one too with CAMPELLO_GPU_COPY_QUEUE=1.
TEST_P(Uploads, AsyncArrivesInProcessEvents) {
    constexpr int kCount = 24;
    std::vector<std::shared_ptr<Texture>> textures;
    std::vector<std::shared_ptr<Buffer>>  buffers;
    int arrived = 0, failed = 0;
    auto count = [&](bool ok) { ok ? ++arrived : ++failed; };
    for (int i = 0; i < kCount; ++i) {
        textures.push_back(makeTexture(*device, GetParam()));
        buffers.push_back(device->createBuffer(kBytes, BufferUsage::storage));
        ASSERT_TRUE(textures.back() && buffers.back());
        auto a = pattern(kBytes, i), b = pattern(kBytes, 100 + i);
        const uint64_t waits = blockingWaitCount();
        textures.back()->uploadAsync(0, 0, a.data(), kBytes, count);
        buffers.back()->uploadAsync(0, kBytes, b.data(), count);
        EXPECT_EQ(blockingWaitCount(), waits);
        // Rendering goes on meanwhile.
        if (i % 8 == 7) {
            auto encoder = device->createCommandEncoder();
            ASSERT_NE(encoder, nullptr);
            device->submit(encoder->finish());
        }
    }
    EXPECT_EQ(arrived, 0) << "only in processEvents()";
    ASSERT_TRUE(processEventsUntil(*device, [&] { return arrived + failed == kCount * 2; }));
    EXPECT_EQ(failed, 0);
    for (int i = 0; i < kCount; ++i) {
        std::vector<uint8_t> out(kBytes);
        ASSERT_TRUE(textures[i]->download(0, 0, out.data(), kBytes));
        EXPECT_EQ(out, pattern(kBytes, i)) << "texture " << i;
        ASSERT_TRUE(buffers[i]->download(0, kBytes, out.data()));
        EXPECT_EQ(out, pattern(kBytes, 100 + i)) << "buffer " << i;
    }
}

// Streaming: the small mips are there and in use, the big ones come later.
TEST_P(Uploads, AsyncMipLevelBesideOthers) {
    int usage = static_cast<int>(TextureUsage::textureBinding) | static_cast<int>(TextureUsage::copySrc) |
                static_cast<int>(TextureUsage::copyDst);
    if (GetParam()) usage |= static_cast<int>(TextureUsage::renderTarget);
    auto texture = device->createTexture(TextureType::tt2d, PixelFormat::rgba8unorm, 256, 256, 1, 3, 1,
                                         static_cast<TextureUsage>(usage));
    ASSERT_NE(texture, nullptr);
    auto bytesOf = [](uint32_t mip) { return size_t(256 >> mip) * (256 >> mip) * 4; };
    auto small = pattern(bytesOf(2), 2);
    ASSERT_TRUE(texture->upload(2, 0, small.data(), small.size()));
    device->waitForIdle();
    for (uint32_t mip = 2; mip-- > 0;) {
        auto bytes = pattern(bytesOf(mip), mip);
        int result = -1;
        texture->uploadAsync(mip, 0, bytes.data(), bytes.size(), [&](bool ok) { result = ok; });
        // The mip next to it is read and written meanwhile.
        ASSERT_TRUE(texture->upload(2, 0, small.data(), small.size()));
        std::vector<uint8_t> out(small.size());
        ASSERT_TRUE(texture->download(2, 0, out.data(), out.size()));
        EXPECT_EQ(out, small);
        ASSERT_TRUE(processEventsUntil(*device, [&] { return result != -1; }));
        EXPECT_EQ(result, 1);
    }
    for (uint32_t mip = 0; mip < 3; ++mip) {
        std::vector<uint8_t> out(bytesOf(mip));
        ASSERT_TRUE(texture->download(mip, 0, out.data(), out.size()));
        EXPECT_TRUE(out == pattern(bytesOf(mip), mip)) << "mip " << mip;
    }
}

TEST_P(Uploads, AsyncInvalidOrDroppedOrTheDeviceGoes) {
    int ok = 0, failed = 0;
    auto count = [&](bool good) { good ? ++ok : ++failed; };
    auto bytes = pattern(kBytes, 1);
    {
        auto texture = makeTexture(*device, GetParam());
        auto buffer  = device->createBuffer(kBytes, BufferUsage::storage);
        ASSERT_TRUE(texture && buffer);
        texture->uploadAsync(1, 0, bytes.data(), kBytes, count);   // no such mip
        texture->uploadAsync(0, 0, bytes.data(), 5, count);        // too short
        buffer->uploadAsync(8, kBytes, bytes.data(), count);       // past the end
        ASSERT_TRUE(processEventsUntil(*device, [&] { return ok + failed == 3; }));
        EXPECT_EQ(failed, 3);
        texture->uploadAsync(0, 0, bytes.data(), kBytes, count);
        buffer->uploadAsync(0, kBytes, bytes.data(), count);
        texture->uploadAsync(0, 0, bytes.data(), 5, nullptr);
    }   // dropped
    ASSERT_TRUE(processEventsUntil(*device, [&] { return ok == 2; }));
    auto other   = Device::createDefaultDevice(nullptr);
    if (!other) return;  // the web has one
    auto texture = makeTexture(*other, GetParam());
    ASSERT_NE(texture, nullptr);
    failed = 0;
    texture->uploadAsync(0, 0, bytes.data(), kBytes, count);
    texture.reset();  // the upload keeps it
    other.reset();
    EXPECT_EQ(failed, 1) << "the callback is always called";
}

// upload(0, length, data) takes the mip levels one after the other.
TEST_P(Uploads, AMipChain) {
    int usage = static_cast<int>(TextureUsage::textureBinding) | static_cast<int>(TextureUsage::copySrc) |
                static_cast<int>(TextureUsage::copyDst);
    if (GetParam()) usage |= static_cast<int>(TextureUsage::renderTarget);
    auto texture = device->createTexture(TextureType::tt2d, PixelFormat::rgba8unorm, kSide, kSide, 1, 5, 1,
                                         static_cast<TextureUsage>(usage));
    ASSERT_NE(texture, nullptr);
    auto chain = pattern(size_t(16 * 16 + 8 * 8 + 4 * 4 + 2 * 2 + 1) * 4, 7);
    ASSERT_TRUE(texture->upload(0, chain.size(), chain.data()));
    size_t at = 0;
    for (uint32_t mip = 0; mip < 5; ++mip) {
        std::vector<uint8_t> out(size_t(kSide >> mip) * (kSide >> mip) * 4);
        ASSERT_TRUE(texture->download(mip, 0, out.data(), out.size()));
        EXPECT_EQ(0, memcmp(out.data(), &chain[at], out.size())) << "mip " << mip;
        at += out.size();
    }
    EXPECT_FALSE(texture->upload(0, 100, chain.data())) << "less than mip 0";
}

// Rows are block rows, and mips smaller than a block are a whole one.
TEST_P(Uploads, CompressedMipChain) {
    if (GetParam()) GTEST_SKIP() << "not renderable";
    const auto usage = static_cast<TextureUsage>(static_cast<int>(TextureUsage::textureBinding) |
                                                 static_cast<int>(TextureUsage::copySrc) | static_cast<int>(TextureUsage::copyDst));
    const auto features = device->getFeatures();
    PixelFormat format;
    if (features.count(Feature::bcTextureCompression)) format = PixelFormat::bc1_rgba_unorm;
    else if (features.count(Feature::etc2TextureCompression)) format = PixelFormat::etc2_rgb8unorm;
    else GTEST_SKIP() << "no compressed formats of 8 bytes per block";
    auto texture = device->createTexture(TextureType::tt2d, format, 16, 16, 1, 5, 1, usage);
    ASSERT_NE(texture, nullptr);
    auto chain = pattern(size_t(16 + 4 + 1 + 1 + 1) * 8, 3);
    ASSERT_TRUE(texture->upload(0, chain.size(), chain.data()));
    ASSERT_TRUE(texture->upload(1, 0, &chain[16 * 8], 4 * 8));
    ASSERT_TRUE(texture->upload(4, 0, &chain[22 * 8], 8));
    auto staging = device->createBuffer(1024, static_cast<BufferUsage>(static_cast<int>(BufferUsage::copyDst) |
                                                                       static_cast<int>(BufferUsage::mapRead)));
    auto encoder = device->createCommandEncoder();
    ASSERT_TRUE(staging && encoder);
    encoder->copyTextureToBuffer(texture, 0, 0, staging, 0, 256);
    device->submit(encoder->finish());
    std::vector<uint8_t> out(1024);
    ASSERT_TRUE(staging->download(0, out.size(), out.data()));
    for (int row = 0; row < 4; ++row) EXPECT_EQ(0, memcmp(&out[row * 256], &chain[row * 32], 32)) << "block row " << row;
}

// A buffer the GPU copies into, and reads and copies into again, in one
// command buffer; of every kind, as they live in different memory.
TEST(UploadBuffers, CopiedIntoAndReadInOneCommandBuffer) {
    auto device = Device::createDefaultDevice(nullptr);
    if (!device) GTEST_SKIP() << "No device on this platform";
    resetValidationErrorCount();
    for (auto kind : {BufferUsage::vertex, BufferUsage::index, BufferUsage::uniform, BufferUsage::indirect, BufferUsage::storage}) {
        const auto usage = static_cast<BufferUsage>(static_cast<int>(kind) | static_cast<int>(BufferUsage::copySrc) |
                                                    static_cast<int>(BufferUsage::copyDst));
        auto one = pattern(1024, 1), two = pattern(1024, 2);
        auto a = device->createBuffer(1024, usage, one.data());
        auto b = device->createBuffer(1024, usage);
        ASSERT_TRUE(a && b);
        ASSERT_TRUE(b->upload(0, 1024, two.data()));
        auto readback = device->createBuffer(4096, static_cast<BufferUsage>(static_cast<int>(BufferUsage::copyDst) |
                                                                            static_cast<int>(BufferUsage::mapRead)));
        auto encoder = device->createCommandEncoder();
        ASSERT_TRUE(readback && encoder);
        encoder->copyBufferToBuffer(b, 0, readback, 0, 1024);     // two
        encoder->copyBufferToBuffer(a, 0, b, 0, 1024);
        encoder->copyBufferToBuffer(b, 0, readback, 1024, 1024);  // one
        encoder->clearBuffer(a, 512, 512);
        encoder->copyBufferToBuffer(a, 0, readback, 2048, 1024);  // one, then zeros
        encoder->copyBufferToBuffer(b, 0, a, 0, 1024);
        encoder->copyBufferToBuffer(a, 0, readback, 3072, 1024);  // one
        device->submit(encoder->finish());
        std::vector<uint8_t> out(4096), expected = two;
        expected.insert(expected.end(), one.begin(), one.end());
        expected.insert(expected.end(), one.begin(), one.begin() + 512);
        expected.insert(expected.end(), 512, 0);
        expected.insert(expected.end(), one.begin(), one.end());
        ASSERT_TRUE(readback->download(0, out.size(), out.data()));
        EXPECT_TRUE(out == expected) << "usage " << static_cast<int>(kind);
    }
    device->waitForIdle();
    EXPECT_EQ(validationErrorCount(), 0u);
}

INSTANTIATE_TEST_SUITE_P(Textures, Uploads, ::testing::Bool(),
                         [](const auto& info) { return info.param ? "GpuWritten" : "Sampled"; });
