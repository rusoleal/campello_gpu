// Platform integration tests for the native handles (Device::getBackend(),
// getNativeHandle(), getNativeQueueHandle(), Texture::getNativeHandle()).
//
// Requires a real GPU device (BUILD_INTEGRATION_TESTS=ON). Where the native
// API is at hand (Metal through metal-cpp, WebGPU through webgpu.h) the
// handles are checked against the native objects themselves.

#include <gtest/gtest.h>
#include <campello_gpu/device.hpp>
#include <campello_gpu/texture.hpp>
#include <campello_gpu/constants/backend.hpp>
#include <campello_gpu/constants/pixel_format.hpp>
#include <campello_gpu/constants/texture_type.hpp>
#include <campello_gpu/constants/texture_usage.hpp>

#include <cstdint>

#if defined(__APPLE__)
// Internal metal-cpp headers (see test_device_present_race.cpp): the symbols
// are defined once, in src/metal/context.cpp.
#include "../../src/metal/Metal.hpp"
#elif defined(__EMSCRIPTEN__)
#include <webgpu/webgpu.h>
#endif

using namespace systems::leal::campello_gpu;

static std::shared_ptr<Device> tryCreateDevice() {
#if defined(__ANDROID__) || defined(__APPLE__) || defined(_WIN32) || defined(__linux__) || defined(__EMSCRIPTEN__)
    return Device::createDefaultDevice(nullptr);
#else
    return nullptr;
#endif
}

TEST(NativeHandles, BackendMatchesPlatform) {
    auto device = tryCreateDevice();
    if (!device) GTEST_SKIP() << "No device on this platform";
#if defined(__EMSCRIPTEN__)
    EXPECT_EQ(device->getBackend(), Backend::webgpu);
#elif defined(__APPLE__)
    EXPECT_EQ(device->getBackend(), Backend::metal);
#elif defined(_WIN32)
    EXPECT_EQ(device->getBackend(), Backend::directx12);
#else
    EXPECT_EQ(device->getBackend(), Backend::vulkan);
#endif
}

TEST(NativeHandles, DeviceAndQueueAreSetAndStable) {
    auto device = tryCreateDevice();
    if (!device) GTEST_SKIP() << "No device on this platform";
    void* nativeDevice = device->getNativeHandle();
    void* queue = device->getNativeQueueHandle();
    ASSERT_NE(nativeDevice, nullptr);
    ASSERT_NE(queue, nullptr);
    EXPECT_NE(nativeDevice, queue);
    EXPECT_EQ(device->getNativeHandle(), nativeDevice);
    EXPECT_EQ(device->getNativeQueueHandle(), queue);
#if defined(__APPLE__)
    // The queue belongs to the device.
    auto* mtlQueue = static_cast<MTL::CommandQueue*>(queue);
    EXPECT_EQ(mtlQueue->device(), static_cast<MTL::Device*>(nativeDevice));
#elif defined(__EMSCRIPTEN__)
    EXPECT_EQ(nativeDevice, device->getNativeWGPUDevice());
#endif
}

TEST(NativeHandles, TextureHandleIsTheNativeTexture) {
    auto device = tryCreateDevice();
    if (!device) GTEST_SKIP() << "No device on this platform";
    auto texture = device->createTexture(TextureType::tt2d, PixelFormat::rgba8unorm, 64, 32, 1, 1, 1,
                                         TextureUsage::textureBinding);
    ASSERT_NE(texture, nullptr);
    const uint64_t handle = texture->getNativeHandle();
    ASSERT_NE(handle, 0u);
    EXPECT_EQ(texture->getNativeHandle(), handle);

    // A second texture is a different native object.
    auto other = device->createTexture(TextureType::tt2d, PixelFormat::rgba8unorm, 8, 8, 1, 1, 1,
                                       TextureUsage::textureBinding);
    ASSERT_NE(other, nullptr);
    EXPECT_NE(other->getNativeHandle(), handle);

#if defined(__APPLE__)
    auto* mtl = reinterpret_cast<MTL::Texture*>(static_cast<uintptr_t>(handle));
    EXPECT_EQ(mtl->width(), 64u);
    EXPECT_EQ(mtl->height(), 32u);
    EXPECT_EQ(mtl->pixelFormat(), MTL::PixelFormatRGBA8Unorm);
    EXPECT_EQ(mtl->device(), static_cast<MTL::Device*>(device->getNativeHandle()));
#elif defined(__EMSCRIPTEN__)
    auto wgpu = reinterpret_cast<WGPUTexture>(static_cast<uintptr_t>(handle));
    EXPECT_EQ(wgpuTextureGetWidth(wgpu), 64u);
    EXPECT_EQ(wgpuTextureGetHeight(wgpu), 32u);
#endif
}
