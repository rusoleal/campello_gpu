#include <cstring>
// Platform integration tests for CommandEncoder.
//
// Requires a real GPU device (BUILD_INTEGRATION_TESTS=ON).
// Tests guard against unavailable device creation with GTEST_SKIP().

#include <gtest/gtest.h>
#include <campello_gpu/device.hpp>
#include <campello_gpu/command_encoder.hpp>
#include <campello_gpu/command_buffer.hpp>
#include <campello_gpu/buffer.hpp>
#include <campello_gpu/texture.hpp>
#include <campello_gpu/query_set.hpp>
#include <campello_gpu/validation_diagnostics.hpp>
#include <campello_gpu/constants/buffer_usage.hpp>
#include <campello_gpu/constants/texture_usage.hpp>
#include <campello_gpu/constants/pixel_format.hpp>
#include <campello_gpu/constants/texture_type.hpp>
#include <campello_gpu/constants/query_set_type.hpp>
#include <campello_gpu/descriptors/query_set_descriptor.hpp>
#include <campello_gpu/types/offset_3d.hpp>
#include <campello_gpu/types/extent_3d.hpp>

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
// finish() without a render/compute pass
// ---------------------------------------------------------------------------

TEST(CommandEncoder, FinishWithoutPassReturnsCommandBuffer) {
    auto device = tryCreateDevice();
    if (!device) GTEST_SKIP() << "No device on this platform";

    auto encoder = device->createCommandEncoder();
    ASSERT_NE(encoder, nullptr);
    auto cmdBuf = encoder->finish();
    EXPECT_NE(cmdBuf, nullptr);
}

TEST(CommandEncoder, MultipleEncodersCanBeCreated) {
    auto device = tryCreateDevice();
    if (!device) GTEST_SKIP() << "No device on this platform";

    auto enc1 = device->createCommandEncoder();
    auto enc2 = device->createCommandEncoder();
    ASSERT_NE(enc1, nullptr);
    ASSERT_NE(enc2, nullptr);
    EXPECT_NE(enc1.get(), enc2.get());

    auto cb1 = enc1->finish();
    auto cb2 = enc2->finish();
    EXPECT_NE(cb1, nullptr);
    EXPECT_NE(cb2, nullptr);
}

// ---------------------------------------------------------------------------
// clearBuffer
// ---------------------------------------------------------------------------

TEST(CommandEncoder, ClearBufferDoesNotCrash) {
    auto device = tryCreateDevice();
    if (!device) GTEST_SKIP() << "No device on this platform";

    constexpr uint64_t size = 256;
    auto buffer = device->createBuffer(size, BufferUsage::storage);
    ASSERT_NE(buffer, nullptr);

    auto encoder = device->createCommandEncoder();
    ASSERT_NE(encoder, nullptr);
    encoder->clearBuffer(buffer, 0, size);

    auto cmdBuf = encoder->finish();
    EXPECT_NE(cmdBuf, nullptr);
}

TEST(CommandEncoder, ClearBufferPartialRange) {
    auto device = tryCreateDevice();
    if (!device) GTEST_SKIP() << "No device on this platform";

    constexpr uint64_t size = 512;
    auto buffer = device->createBuffer(size, BufferUsage::storage);
    ASSERT_NE(buffer, nullptr);

    auto encoder = device->createCommandEncoder();
    ASSERT_NE(encoder, nullptr);
    // Clear only the second 128 bytes.
    encoder->clearBuffer(buffer, 128, 128);

    auto cmdBuf = encoder->finish();
    EXPECT_NE(cmdBuf, nullptr);
}

// ---------------------------------------------------------------------------
// copyBufferToBuffer
// ---------------------------------------------------------------------------

TEST(CommandEncoder, CopyBufferToBufferDoesNotCrash) {
    auto device = tryCreateDevice();
    if (!device) GTEST_SKIP() << "No device on this platform";

    constexpr uint64_t size = 256;
    auto src = device->createBuffer(size, BufferUsage::storage);
    auto dst = device->createBuffer(size, BufferUsage::storage);
    ASSERT_NE(src, nullptr);
    ASSERT_NE(dst, nullptr);

    auto encoder = device->createCommandEncoder();
    ASSERT_NE(encoder, nullptr);
    encoder->copyBufferToBuffer(src, 0, dst, 0, size);

    auto cmdBuf = encoder->finish();
    EXPECT_NE(cmdBuf, nullptr);
}

TEST(CommandEncoder, CopyBufferToBufferWithOffsets) {
    auto device = tryCreateDevice();
    if (!device) GTEST_SKIP() << "No device on this platform";

    constexpr uint64_t size = 512;
    auto src = device->createBuffer(size, BufferUsage::storage);
    auto dst = device->createBuffer(size, BufferUsage::storage);
    ASSERT_NE(src, nullptr);
    ASSERT_NE(dst, nullptr);

    auto encoder = device->createCommandEncoder();
    ASSERT_NE(encoder, nullptr);
    // Copy 128 bytes from src[64] → dst[256].
    encoder->copyBufferToBuffer(src, 64, dst, 256, 128);

    auto cmdBuf = encoder->finish();
    EXPECT_NE(cmdBuf, nullptr);
}

// ---------------------------------------------------------------------------
// beginComputePass
// ---------------------------------------------------------------------------

TEST(CommandEncoder, BeginComputePassReturnsNonNull) {
    auto device = tryCreateDevice();
    if (!device) GTEST_SKIP() << "No device on this platform";

    auto encoder = device->createCommandEncoder();
    ASSERT_NE(encoder, nullptr);
    auto pass = encoder->beginComputePass();
    EXPECT_NE(pass, nullptr);
}

// ---------------------------------------------------------------------------
// writeTimestamp / resolveQuerySet
// ---------------------------------------------------------------------------

TEST(CommandEncoder, WriteTimestampDoesNotCrash) {
    auto device = tryCreateDevice();
    if (!device) GTEST_SKIP() << "No device on this platform";

    QuerySetDescriptor desc{};
    desc.count = 4;
    desc.type  = QuerySetType::timestamp;
    auto querySet = device->createQuerySet(desc);
    if (!querySet) GTEST_SKIP() << "Timestamp queries not supported";

    auto encoder = device->createCommandEncoder();
    ASSERT_NE(encoder, nullptr);
    encoder->writeTimestamp(querySet, 0);

    auto cmdBuf = encoder->finish();
    EXPECT_NE(cmdBuf, nullptr);
}

// ---------------------------------------------------------------------------
// Device::submit
// ---------------------------------------------------------------------------

TEST(CommandEncoder, SubmitEmptyCommandBufferDoesNotCrash) {
    auto device = tryCreateDevice();
    if (!device) GTEST_SKIP() << "No device on this platform";

    auto encoder = device->createCommandEncoder();
    ASSERT_NE(encoder, nullptr);
    auto cmdBuf = encoder->finish();
    ASSERT_NE(cmdBuf, nullptr);

    // An empty command list is valid to submit; the GPU should complete
    // the fence wait without error.
    EXPECT_NO_THROW(device->submit(cmdBuf));
}

TEST(CommandEncoder, ResolveQuerySetDoesNotCrash) {
    auto device = tryCreateDevice();
    if (!device) GTEST_SKIP() << "No device on this platform";

    QuerySetDescriptor desc{};
    desc.count = 4;
    desc.type  = QuerySetType::timestamp;
    auto querySet = device->createQuerySet(desc);
    if (!querySet) GTEST_SKIP() << "Timestamp queries not supported";

    // Destination buffer: 4 queries × 8 bytes each.
    constexpr uint64_t resolveSize = 4 * sizeof(uint64_t);
    auto dst = device->createBuffer(resolveSize, BufferUsage::storage);
    ASSERT_NE(dst, nullptr);

    auto encoder = device->createCommandEncoder();
    ASSERT_NE(encoder, nullptr);
    encoder->writeTimestamp(querySet, 0);
    encoder->resolveQuerySet(querySet, 0, 1, dst, 0);

    auto cmdBuf = encoder->finish();
    EXPECT_NE(cmdBuf, nullptr);
}

// ---------------------------------------------------------------------------
// copyTextureToTexture
// ---------------------------------------------------------------------------

TEST(CommandEncoder, CopyTextureToTextureDoesNotCrash) {
    auto device = tryCreateDevice();
    if (!device) GTEST_SKIP() << "No device on this platform";

    constexpr uint32_t W = 64, H = 64;
    auto src = device->createTexture(
        TextureType::tt2d, PixelFormat::rgba8unorm,
        W, H, 1, 1, 1, 
        static_cast<TextureUsage>(
            static_cast<int>(TextureUsage::textureBinding) | 
            static_cast<int>(TextureUsage::copySrc)));
    auto dst = device->createTexture(
        TextureType::tt2d, PixelFormat::rgba8unorm,
        W, H, 1, 1, 1, 
        static_cast<TextureUsage>(
            static_cast<int>(TextureUsage::textureBinding) | 
            static_cast<int>(TextureUsage::copyDst)));
    ASSERT_NE(src, nullptr);
    ASSERT_NE(dst, nullptr);

    auto encoder = device->createCommandEncoder();
    ASSERT_NE(encoder, nullptr);
    encoder->copyTextureToTexture(src, 0, {}, dst, 0, {}, Extent3D(W, H, 1));

    auto cmdBuf = encoder->finish();
    EXPECT_NE(cmdBuf, nullptr);
}

TEST(CommandEncoder, CopyTextureToTextureWithOffsets) {
    auto device = tryCreateDevice();
    if (!device) GTEST_SKIP() << "No device on this platform";

    constexpr uint32_t W = 64, H = 64;
    auto src = device->createTexture(
        TextureType::tt2d, PixelFormat::rgba8unorm,
        W, H, 1, 1, 1, 
        static_cast<TextureUsage>(
            static_cast<int>(TextureUsage::textureBinding) | 
            static_cast<int>(TextureUsage::copySrc)));
    auto dst = device->createTexture(
        TextureType::tt2d, PixelFormat::rgba8unorm,
        W, H, 1, 1, 1, 
        static_cast<TextureUsage>(
            static_cast<int>(TextureUsage::textureBinding) | 
            static_cast<int>(TextureUsage::copyDst)));
    ASSERT_NE(src, nullptr);
    ASSERT_NE(dst, nullptr);

    auto encoder = device->createCommandEncoder();
    ASSERT_NE(encoder, nullptr);
    // Copy 32x32 region from src[16, 16] to dst[32, 32]
    encoder->copyTextureToTexture(
        src, 0, Offset3D(16, 16, 0),
        dst, 0, Offset3D(32, 32, 0),
        Extent3D(32, 32, 1));

    auto cmdBuf = encoder->finish();
    EXPECT_NE(cmdBuf, nullptr);
}

TEST(CommandEncoder, CopyTextureToTexturePartialRegion) {
    auto device = tryCreateDevice();
    if (!device) GTEST_SKIP() << "No device on this platform";

    // Create larger destination, smaller source
    auto src = device->createTexture(
        TextureType::tt2d, PixelFormat::rgba8unorm,
        32, 32, 1, 1, 1, 
        static_cast<TextureUsage>(
            static_cast<int>(TextureUsage::textureBinding) | 
            static_cast<int>(TextureUsage::copySrc)));
    auto dst = device->createTexture(
        TextureType::tt2d, PixelFormat::rgba8unorm,
        128, 128, 1, 1, 1, 
        static_cast<TextureUsage>(
            static_cast<int>(TextureUsage::textureBinding) | 
            static_cast<int>(TextureUsage::copyDst)));
    ASSERT_NE(src, nullptr);
    ASSERT_NE(dst, nullptr);

    auto encoder = device->createCommandEncoder();
    ASSERT_NE(encoder, nullptr);
    // Copy entire source to middle of destination
    encoder->copyTextureToTexture(
        src, 0, Offset3D(0, 0, 0),
        dst, 0, Offset3D(48, 48, 0),
        Extent3D(32, 32, 1));

    auto cmdBuf = encoder->finish();
    EXPECT_NE(cmdBuf, nullptr);
}


TEST(CommandEncoder, CopyTextureToTextureMipLevels) {
    auto device = tryCreateDevice();
    if (!device) GTEST_SKIP() << "No device on this platform";

    constexpr uint32_t W = 64, H = 64;
    auto src = device->createTexture(
        TextureType::tt2d, PixelFormat::rgba8unorm,
        W, H, 1, 2, 1,
        static_cast<TextureUsage>(
            static_cast<int>(TextureUsage::textureBinding) |
            static_cast<int>(TextureUsage::copySrc)));
    auto dst = device->createTexture(
        TextureType::tt2d, PixelFormat::rgba8unorm,
        W, H, 1, 2, 1,
        static_cast<TextureUsage>(
            static_cast<int>(TextureUsage::textureBinding) |
            static_cast<int>(TextureUsage::copySrc) |
            static_cast<int>(TextureUsage::copyDst)));
    ASSERT_NE(src, nullptr);
    ASSERT_NE(dst, nullptr);

    // Upload distinct pattern to src mip 0
    std::vector<uint8_t> mip0Data(W * H * 4, 0xAB);
    EXPECT_TRUE(src->upload(0, mip0Data.size(), mip0Data.data()));

    auto encoder = device->createCommandEncoder();
    ASSERT_NE(encoder, nullptr);
    // Copy src mip 0's top-left corner into dst mip 1. The extent must match
    // the destination subresource's actual dimensions -- mip 1 of a 64x64
    // texture is 32x32, half the base size, not 64x64 (that would extend
    // past the destination subresource's edges).
    encoder->copyTextureToTexture(
        src, 0, Offset3D(0, 0, 0),
        dst, 1, Offset3D(0, 0, 0),
        Extent3D(W / 2, H / 2, 1));

    auto cmdBuf = encoder->finish();
    EXPECT_NE(cmdBuf, nullptr);

    auto fence = device->createFence();
    device->submit(cmdBuf, fence);
    fence->wait();

    // Download dst mip 1 (32x32) and verify
    std::vector<uint8_t> readback((W / 2) * (H / 2) * 4, 0);
    EXPECT_TRUE(dst->download(1, 0, readback.data(), readback.size()));

    EXPECT_EQ(readback[0], 0xAB);
    EXPECT_EQ(readback[1], 0xAB);
    EXPECT_EQ(readback[2], 0xAB);
    EXPECT_EQ(readback[3], 0xAB);
}

TEST(CommandEncoder, GenerateMipmapsDoesNotCrash) {
    auto device = tryCreateDevice();
    if (!device) GTEST_SKIP() << "No device on this platform";

    auto tex = device->createTexture(
        TextureType::tt2d, PixelFormat::rgba8unorm,
        64, 64, 1, 4, 1,
        static_cast<TextureUsage>(
            static_cast<int>(TextureUsage::textureBinding) |
            static_cast<int>(TextureUsage::copySrc) |
            static_cast<int>(TextureUsage::copyDst) |
            static_cast<int>(TextureUsage::renderTarget)));
    ASSERT_NE(tex, nullptr);

    auto encoder = device->createCommandEncoder();
    ASSERT_NE(encoder, nullptr);
    EXPECT_TRUE(encoder->generateMipmaps(tex));

    auto cmdBuf = encoder->finish();
    ASSERT_NE(cmdBuf, nullptr);
    device->submit(cmdBuf);
    // Device::submit() executes asynchronously (see its doc comment) and
    // only guarantees the commandBuffer object itself is safe to release
    // afterward — `tex` is a separate resource still referenced by
    // in-flight GPU work at this point. Without this wait, `tex`'s
    // destructor (at the end of this scope) can final-release the
    // underlying D3D12 resource while the GPU is still using it.
    device->waitForIdle();
}

// ---------------------------------------------------------------------------
// Pixel-correctness mipmap generation
// ---------------------------------------------------------------------------

// Every face of a cube gets its own chain: a face's smallest mip keeps its
// colour. WebGPU only did 2D textures (a cube's mips stayed empty).
TEST(CommandEncoder, GenerateMipmapsFillsEveryFaceOfACube) {
    auto device = tryCreateDevice();
    if (!device) GTEST_SKIP() << "No device on this platform";

    constexpr uint32_t W = 8, MIP_LEVELS = 4;
    constexpr uint64_t PITCH = 256;  // WebGPU's row alignment for copies
    const uint8_t colours[6][4] = {{255, 0, 0, 255}, {0, 255, 0, 255},   {0, 0, 255, 255},
                                   {255, 255, 0, 255}, {255, 255, 255, 255}, {0, 255, 255, 255}};

    auto tex = device->createTexture(
        TextureType::ttCube, PixelFormat::rgba8unorm, W, W, 1, MIP_LEVELS, 1,
        static_cast<TextureUsage>(static_cast<uint32_t>(TextureUsage::textureBinding) |
                                  static_cast<uint32_t>(TextureUsage::copyDst) |
                                  static_cast<uint32_t>(TextureUsage::copySrc) |
                                  static_cast<uint32_t>(TextureUsage::renderTarget)));
    ASSERT_NE(tex, nullptr);

    std::vector<uint8_t> faces(6 * PITCH * W, 0);
    for (uint32_t face = 0; face < 6; ++face)
        for (uint32_t y = 0; y < W; ++y)
            for (uint32_t x = 0; x < W; ++x)
                std::memcpy(faces.data() + face * PITCH * W + y * PITCH + x * 4, colours[face], 4);
    auto staging = device->createBuffer(faces.size(), BufferUsage::copySrc);
    ASSERT_NE(staging, nullptr);
    staging->upload(0, faces.size(), faces.data());

    auto encoder = device->createCommandEncoder();
    ASSERT_NE(encoder, nullptr);
    for (uint32_t face = 0; face < 6; ++face) encoder->copyBufferToTexture(staging, face * PITCH * W, PITCH, tex, 0, face);
    device->submit(encoder->finish());
    device->waitForIdle();

    encoder = device->createCommandEncoder();
    ASSERT_NE(encoder, nullptr);
    EXPECT_TRUE(encoder->generateMipmaps(tex));
    device->submit(encoder->finish());
    device->waitForIdle();

    for (uint32_t face = 0; face < 6; ++face) {
        uint8_t pixel[4] = {};
        ASSERT_TRUE(tex->download(MIP_LEVELS - 1, face, pixel, sizeof(pixel))) << "face " << face;
        for (int c = 0; c < 4; ++c) EXPECT_NEAR(pixel[c], colours[face][c], 1) << "face " << face << " channel " << c;
    }
}

// The faces copied and their mips generated in one command buffer, as
// campello_renderer builds an environment cube. D3D12's copies declared the
// render target (created in RENDER_TARGET) to be in COMMON and left the
// tracked state stale, so generateMipmaps() started from the wrong state.
TEST(CommandEncoder, GenerateMipmapsAfterCopiesInOneCommandBuffer) {
    auto device = tryCreateDevice();
    if (!device) GTEST_SKIP() << "No device on this platform";

    constexpr uint32_t W = 8, MIP_LEVELS = 4;
    constexpr uint64_t PITCH = 256;      // WebGPU's row alignment for copies
    constexpr uint64_t FACE = PITCH * W; // a multiple of 512, D3D12's placement alignment
    const uint8_t colours[6][4] = {{255, 0, 0, 255}, {0, 255, 0, 255},   {0, 0, 255, 255},
                                   {255, 255, 0, 255}, {255, 255, 255, 255}, {0, 255, 255, 255}};

    auto tex = device->createTexture(
        TextureType::ttCube, PixelFormat::rgba8unorm, W, W, 1, MIP_LEVELS, 1,
        static_cast<TextureUsage>(static_cast<uint32_t>(TextureUsage::textureBinding) |
                                  static_cast<uint32_t>(TextureUsage::copyDst) |
                                  static_cast<uint32_t>(TextureUsage::copySrc) |
                                  static_cast<uint32_t>(TextureUsage::renderTarget)));
    ASSERT_NE(tex, nullptr);

    std::vector<uint8_t> faces(6 * FACE, 0);
    for (uint32_t face = 0; face < 6; ++face)
        for (uint32_t y = 0; y < W; ++y)
            for (uint32_t x = 0; x < W; ++x)
                std::memcpy(faces.data() + face * FACE + y * PITCH + x * 4, colours[face], 4);
    auto staging = device->createBuffer(faces.size(), BufferUsage::copySrc);
    ASSERT_NE(staging, nullptr);
    staging->upload(0, faces.size(), faces.data());

    // Earlier work's messages out first (they're read at each submit()).
    device->submit(device->createCommandEncoder()->finish());
    device->waitForIdle();
    resetValidationErrorCount();

    auto encoder = device->createCommandEncoder();
    ASSERT_NE(encoder, nullptr);
    for (uint32_t face = 0; face < 6; ++face) encoder->copyBufferToTexture(staging, face * FACE, PITCH, tex, 0, face);
    EXPECT_TRUE(encoder->generateMipmaps(tex));
    device->submit(encoder->finish());
    device->waitForIdle();
    EXPECT_EQ(validationErrorCount(), 0u) << "validation errors (the D3D12 debug layer's barrier states)";

    for (uint32_t face = 0; face < 6; ++face) {
        for (uint32_t mip : {0u, MIP_LEVELS - 1}) {
            const uint32_t size = W >> mip;
            std::vector<uint8_t> pixels(size * size * 4);
            ASSERT_TRUE(tex->download(mip, face, pixels.data(), pixels.size())) << "face " << face << " mip " << mip;
            for (int c = 0; c < 4; ++c)
                EXPECT_NEAR(pixels[c], colours[face][c], 1) << "face " << face << " mip " << mip << " channel " << c;
        }
    }
}

TEST(CommandEncoder, GenerateMipmapsProducesCorrectContent) {
    auto device = tryCreateDevice();
    if (!device) GTEST_SKIP() << "No device on this platform";

    constexpr uint32_t W = 8, H = 8, MIP_LEVELS = 4;
    constexpr uint64_t MIP0_SIZE = W * H * 4; // RGBA8
    constexpr uint64_t MIP1_SIZE = 4 * 4 * 4;
    constexpr uint64_t MIP2_SIZE = 2 * 2 * 4;
    constexpr uint64_t MIP3_SIZE = 1 * 1 * 4;

    // Solid red — filtering a uniform color should always produce the same color
    std::vector<uint8_t> mip0Data(MIP0_SIZE);
    for (size_t i = 0; i < mip0Data.size(); i += 4) {
        mip0Data[i + 0] = 255; // R
        mip0Data[i + 1] = 0;   // G
        mip0Data[i + 2] = 0;   // B
        mip0Data[i + 3] = 255; // A
    }

    auto tex = device->createTexture(
        TextureType::tt2d, PixelFormat::rgba8unorm,
        W, H, 1, MIP_LEVELS, 1,
        static_cast<TextureUsage>(
            static_cast<int>(TextureUsage::textureBinding) |
            static_cast<int>(TextureUsage::copySrc) |
            static_cast<int>(TextureUsage::copyDst) |
            static_cast<int>(TextureUsage::renderTarget)));
    ASSERT_NE(tex, nullptr);

    EXPECT_TRUE(tex->upload(0, MIP0_SIZE, mip0Data.data()));

    auto encoder = device->createCommandEncoder();
    ASSERT_NE(encoder, nullptr);
    EXPECT_TRUE(encoder->generateMipmaps(tex));

    auto cmdBuf = encoder->finish();
    ASSERT_NE(cmdBuf, nullptr);
    device->submit(cmdBuf);
    device->waitForIdle(); // ensure GPU mipmap generation is complete before readback

    // Download and verify each mip level
    std::vector<uint8_t> mip1Data(MIP1_SIZE);
    std::vector<uint8_t> mip2Data(MIP2_SIZE);
    std::vector<uint8_t> mip3Data(MIP3_SIZE);

    EXPECT_TRUE(tex->download(0, 0, mip0Data.data(), MIP0_SIZE));
    EXPECT_TRUE(tex->download(1, 0, mip1Data.data(), MIP1_SIZE));
    EXPECT_TRUE(tex->download(2, 0, mip2Data.data(), MIP2_SIZE));
    EXPECT_TRUE(tex->download(3, 0, mip3Data.data(), MIP3_SIZE));

    // All mip levels should still be solid red
    for (size_t i = 0; i < mip0Data.size(); i += 4) {
        EXPECT_EQ(mip0Data[i + 0], 255) << "Mip 0 R mismatch at byte " << i;
        EXPECT_EQ(mip0Data[i + 1], 0)   << "Mip 0 G mismatch at byte " << i;
        EXPECT_EQ(mip0Data[i + 2], 0)   << "Mip 0 B mismatch at byte " << i;
        EXPECT_EQ(mip0Data[i + 3], 255) << "Mip 0 A mismatch at byte " << i;
    }
    for (size_t i = 0; i < mip1Data.size(); i += 4) {
        EXPECT_EQ(mip1Data[i + 0], 255) << "Mip 1 R mismatch at byte " << i;
        EXPECT_EQ(mip1Data[i + 1], 0)   << "Mip 1 G mismatch at byte " << i;
        EXPECT_EQ(mip1Data[i + 2], 0)   << "Mip 1 B mismatch at byte " << i;
        EXPECT_EQ(mip1Data[i + 3], 255) << "Mip 1 A mismatch at byte " << i;
    }
    for (size_t i = 0; i < mip2Data.size(); i += 4) {
        EXPECT_EQ(mip2Data[i + 0], 255) << "Mip 2 R mismatch at byte " << i;
        EXPECT_EQ(mip2Data[i + 1], 0)   << "Mip 2 G mismatch at byte " << i;
        EXPECT_EQ(mip2Data[i + 2], 0)   << "Mip 2 B mismatch at byte " << i;
        EXPECT_EQ(mip2Data[i + 3], 255) << "Mip 2 A mismatch at byte " << i;
    }
    for (size_t i = 0; i < mip3Data.size(); i += 4) {
        EXPECT_EQ(mip3Data[i + 0], 255) << "Mip 3 R mismatch at byte " << i;
        EXPECT_EQ(mip3Data[i + 1], 0)   << "Mip 3 G mismatch at byte " << i;
        EXPECT_EQ(mip3Data[i + 2], 0)   << "Mip 3 B mismatch at byte " << i;
        EXPECT_EQ(mip3Data[i + 3], 255) << "Mip 3 A mismatch at byte " << i;
    }
}
