// Framebuffers on Vulkan's traditional render pass path (GPUs without
// dynamic rendering, most Android ones). Every pass used to create a
// VkFramebuffer, because callers make a new view for each pass; with
// imageless framebuffers (DeviceData::imagelessFramebufferCache) one is
// reused for every pass of the same kind. On Linux CI these run on lavapipe
// with CAMPELLO_GPU_VULKAN_RENDER_PASSES forcing the traditional path.

#include <gtest/gtest.h>
#include <campello_gpu/buffer.hpp>
#include <campello_gpu/command_encoder.hpp>
#include <campello_gpu/device.hpp>
#include <campello_gpu/fence.hpp>
#include <campello_gpu/metrics.hpp>
#include <campello_gpu/render_pass_encoder.hpp>
#include <campello_gpu/texture.hpp>
#include <campello_gpu/texture_view.hpp>
#include <campello_gpu/validation_diagnostics.hpp>
#include <campello_gpu/constants/buffer_usage.hpp>
#include <campello_gpu/constants/pixel_format.hpp>
#include <campello_gpu/constants/texture_type.hpp>
#include <campello_gpu/constants/texture_usage.hpp>
#include <campello_gpu/descriptors/begin_render_pass_descriptor.hpp>

#include <cstdlib>
#include <vector>

using namespace systems::leal::campello_gpu;

#if defined(__linux__) || defined(__ANDROID__)

namespace {

constexpr uint32_t kSize        = 16;
constexpr uint64_t kBytesPerRow = 256;

std::shared_ptr<Texture> makeTarget(Device& device) {
    return device.createTexture(
        TextureType::tt2d, PixelFormat::rgba8unorm, kSize, kSize, 1, 1, 1,
        static_cast<TextureUsage>(static_cast<int>(TextureUsage::renderTarget) |
                                  static_cast<int>(TextureUsage::textureBinding) |
                                  static_cast<int>(TextureUsage::copySrc)));
}

// A pass over a fresh view of `target`, as campello_widgets draws: it clears
// to `rgba` or keeps what's there.
void pass(CommandEncoder& encoder, const std::shared_ptr<Texture>& target, LoadOp loadOp,
          float r, float g, float b) {
    ColorAttachment ca{};
    ca.view          = target->createView(PixelFormat::rgba8unorm, 1);
    ca.loadOp        = loadOp;
    ca.storeOp       = StoreOp::store;
    ca.clearValue[0] = r;
    ca.clearValue[1] = g;
    ca.clearValue[2] = b;
    ca.clearValue[3] = 1.0f;
    BeginRenderPassDescriptor desc{};
    desc.colorAttachments = {ca};
    auto rpe = encoder.beginRenderPass(desc);
    ASSERT_NE(rpe, nullptr);
    rpe->end();
}

std::vector<uint8_t> readPixel00(Device& device, const std::shared_ptr<Texture>& target) {
    auto buffer = device.createBuffer(kBytesPerRow * kSize,
        static_cast<BufferUsage>(static_cast<int>(BufferUsage::mapRead) |
                                 static_cast<int>(BufferUsage::copyDst)));
    auto encoder = device.createCommandEncoder();
    encoder->copyTextureToBuffer(target, 0, 0, buffer, 0, kBytesPerRow);
    auto fence = device.createFence();
    device.submit(encoder->finish(), fence);
    EXPECT_TRUE(fence->wait());
    std::vector<uint8_t> bytes(kBytesPerRow * kSize);
    EXPECT_TRUE(buffer->download(0, bytes.size(), bytes.data()));
    return {bytes.begin(), bytes.begin() + 4};
}

// The traditional path, forced where the GPU has dynamic rendering: =1 with
// imageless framebuffers, =transient with one per pass.
std::shared_ptr<Device> deviceWithRenderPasses(const char* mode) {
    resetValidationErrorCount();  // checked at each test's end (validation builds)
    setenv("CAMPELLO_GPU_VULKAN_RENDER_PASSES", mode, 1);
    auto device = Device::createDefaultDevice(nullptr);
    unsetenv("CAMPELLO_GPU_VULKAN_RENDER_PASSES");
    return device;
}

} // namespace

TEST(VulkanRenderPasses, PassesOfOneKindShareAFramebuffer) {
    auto device = deviceWithRenderPasses("1");
    if (!device) GTEST_SKIP() << "No Vulkan device";
    auto a = makeTarget(*device);
    auto b = makeTarget(*device);
    ASSERT_TRUE(a && b);

    auto encoder = device->createCommandEncoder();
    for (int i = 0; i < 10; ++i) {
        pass(*encoder, a, LoadOp::clear, 1.0f, 0.0f, 0.0f);
        pass(*encoder, b, LoadOp::clear, 0.0f, 1.0f, 0.0f);
    }
    pass(*encoder, a, LoadOp::load, 0.0f, 0.0f, 0.0f);
    const uint32_t alive = device->getResourceCounters().framebufferCount;
    if (alive == 20 + 1) GTEST_SKIP() << "No imageless framebuffers on this device";
    // One for the clears, one for the load (a render pass of its own); views,
    // textures and passes don't matter.
    EXPECT_EQ(alive, 2u);
    device->submit(encoder->finish());

    EXPECT_EQ(readPixel00(*device, a), (std::vector<uint8_t>{255, 0, 0, 255}));
    EXPECT_EQ(readPixel00(*device, b), (std::vector<uint8_t>{0, 255, 0, 255}));
    device->waitForIdle();
    EXPECT_EQ(validationErrorCount(), 0u);
}

TEST(VulkanRenderPasses, TransientFramebuffersAreFreedOnceTheGpuIsDone) {
    auto device = deviceWithRenderPasses("transient");
    if (!device) GTEST_SKIP() << "No Vulkan device";
    auto a = makeTarget(*device);
    ASSERT_NE(a, nullptr);

    auto encoder = device->createCommandEncoder();
    for (int i = 0; i < 5; ++i) pass(*encoder, a, LoadOp::clear, 0.0f, 0.0f, 1.0f);
    EXPECT_EQ(device->getResourceCounters().framebufferCount, 5u);
    device->submit(encoder->finish());
    EXPECT_EQ(readPixel00(*device, a), (std::vector<uint8_t>{0, 0, 255, 255}));
    device->waitForIdle();
    for (int i = 0; i < 4; ++i) device->submit(device->createCommandEncoder()->finish());
    device->waitForIdle();
    EXPECT_EQ(device->getResourceCounters().framebufferCount, 0u);
    EXPECT_EQ(validationErrorCount(), 0u);
}

TEST(VulkanRenderPasses, UnusedFramebuffersAreDropped) {
    auto device = deviceWithRenderPasses("1");
    if (!device) GTEST_SKIP() << "No Vulkan device";
    auto a = makeTarget(*device);
    ASSERT_NE(a, nullptr);

    auto encoder = device->createCommandEncoder();
    pass(*encoder, a, LoadOp::clear, 1.0f, 1.0f, 1.0f);
    device->submit(encoder->finish());
    if (device->getResourceCounters().framebufferCount != 1u) GTEST_SKIP() << "No imageless framebuffers";
    // A few seconds of frames that never draw that kind of pass again.
    for (int i = 0; i < 400; ++i) device->submit(device->createCommandEncoder()->finish());
    device->waitForIdle();
    EXPECT_EQ(device->getResourceCounters().framebufferCount, 0u);
    EXPECT_EQ(validationErrorCount(), 0u);
}

#endif
