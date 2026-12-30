// Platform integration tests for the advanced blend operations
// (BlendOperation::multiply … exclusion, Feature::advancedBlendOperations):
// draws onto a known colour and checks the W3C formulas, including two
// blended draws over the same pixels in one pass (the barrier a non-coherent
// GPU needs). The draws use SPIR-V, so they run on Vulkan; elsewhere the
// feature is absent and creating such a pipeline must fail.

#include <gtest/gtest.h>
#include <campello_gpu/device.hpp>
#include <campello_gpu/command_encoder.hpp>
#include <campello_gpu/command_buffer.hpp>
#include <campello_gpu/render_pass_encoder.hpp>
#include <campello_gpu/render_pipeline.hpp>
#include <campello_gpu/shader_module.hpp>
#include <campello_gpu/texture.hpp>
#include <campello_gpu/texture_view.hpp>
#include <campello_gpu/fence.hpp>
#include <campello_gpu/bind_group.hpp>
#include <campello_gpu/bind_group_layout.hpp>
#include <campello_gpu/pipeline_layout.hpp>
#include <campello_gpu/sampler.hpp>
#include <campello_gpu/descriptors/bind_group_descriptor.hpp>
#include <campello_gpu/descriptors/bind_group_layout_descriptor.hpp>
#include <campello_gpu/descriptors/pipeline_layout_descriptor.hpp>
#include <campello_gpu/descriptors/sampler_descriptor.hpp>
#include <campello_gpu/constants/feature.hpp>
#include <campello_gpu/constants/pixel_format.hpp>
#include <campello_gpu/constants/texture_type.hpp>
#include <campello_gpu/constants/texture_usage.hpp>
#include <campello_gpu/constants/primitive_topology.hpp>
#include <campello_gpu/constants/cull_mode.hpp>
#include <campello_gpu/constants/front_face.hpp>
#include <campello_gpu/descriptors/begin_render_pass_descriptor.hpp>
#include <campello_gpu/descriptors/render_pipeline_descriptor.hpp>
#include <campello_gpu/descriptors/fragment_descriptor.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

using namespace systems::leal::campello_gpu;

namespace {

std::shared_ptr<Device> tryCreateDevice() {
#if defined(__ANDROID__) || defined(__APPLE__) || defined(_WIN32) || defined(__linux__)
    return Device::createDefaultDevice(nullptr);
#else
    return nullptr;
#endif
}

bool hasAdvancedBlend(const std::shared_ptr<Device>& device) {
    return device->getFeatures().count(Feature::advancedBlendOperations) > 0;
}

#if defined(__ANDROID__) || (defined(__linux__) && !defined(__EMSCRIPTEN__))
using Rgba = std::array<float, 4>;  // premultiplied

// --- The W3C formulas, the reference -------------------------------------
float sepBlend(BlendOperation op, float s, float d) {
    switch (op) {
        case BlendOperation::multiply:   return s * d;
        case BlendOperation::screen:     return s + d - s * d;
        case BlendOperation::overlay:    return d <= 0.5f ? 2 * s * d : 1 - 2 * (1 - s) * (1 - d);
        case BlendOperation::darken:     return std::min(s, d);
        case BlendOperation::lighten:    return std::max(s, d);
        case BlendOperation::difference: return std::fabs(s - d);
        case BlendOperation::exclusion:  return s + d - 2 * s * d;
        case BlendOperation::hardLight:  return s <= 0.5f ? 2 * s * d : 1 - 2 * (1 - s) * (1 - d);
        case BlendOperation::colorDodge:
            if (d <= 0) return 0;
            return s >= 1 ? 1 : std::min(1.0f, d / (1 - s));
        case BlendOperation::colorBurn:
            if (d >= 1) return 1;
            return s <= 0 ? 0 : 1 - std::min(1.0f, (1 - d) / s);
        case BlendOperation::softLight: {
            if (s <= 0.5f) return d - (1 - 2 * s) * d * (1 - d);
            const float g = d <= 0.25f ? ((16 * d - 12) * d + 4) * d : std::sqrt(d);
            return d + (2 * s - 1) * (g - d);
        }
        default:                         return s;
    }
}

// The result of blending `src` onto `dst` (both premultiplied).
Rgba blend(BlendOperation op, const Rgba& src, const Rgba& dst) {
    const float sa = src[3], da = dst[3];
    Rgba cs{}, cd{};  // unpremultiplied
    for (int i = 0; i < 3; i++) {
        cs[i] = sa > 0 ? src[i] / sa : 0;
        cd[i] = da > 0 ? dst[i] / da : 0;
    }
    Rgba b{};
    for (int i = 0; i < 3; i++) b[i] = sepBlend(op, cs[i], cd[i]);
    Rgba out{};
    for (int i = 0; i < 3; i++) out[i] = src[i] * (1 - da) + dst[i] * (1 - sa) + sa * da * b[i];
    out[3] = sa + da - sa * da;
    return out;
}

// A full-screen triangle (gl_VertexIndex), and a fragment shader writing the
// colour of its specialization constants 0..3 (glslangValidator -V).
const uint32_t kFullScreenVertexSpirv[] = {
	0x07230203,0x00010000,0x0008000b,0x0000002b,0x00000000,0x00020011,0x00000001,0x0006000b,
	0x00000001,0x4c534c47,0x6474732e,0x3035342e,0x00000000,0x0003000e,0x00000000,0x00000001,
	0x0007000f,0x00000000,0x00000004,0x6e69616d,0x00000000,0x0000000c,0x0000001d,0x00030003,
	0x00000002,0x000001c2,0x00040005,0x00000004,0x6e69616d,0x00000000,0x00030005,0x00000009,
	0x00000070,0x00060005,0x0000000c,0x565f6c67,0x65747265,0x646e4978,0x00007865,0x00060005,
	0x0000001b,0x505f6c67,0x65567265,0x78657472,0x00000000,0x00060006,0x0000001b,0x00000000,
	0x505f6c67,0x7469736f,0x006e6f69,0x00070006,0x0000001b,0x00000001,0x505f6c67,0x746e696f,
	0x657a6953,0x00000000,0x00070006,0x0000001b,0x00000002,0x435f6c67,0x4470696c,0x61747369,
	0x0065636e,0x00070006,0x0000001b,0x00000003,0x435f6c67,0x446c6c75,0x61747369,0x0065636e,
	0x00030005,0x0000001d,0x00000000,0x00040047,0x0000000c,0x0000000b,0x0000002a,0x00030047,
	0x0000001b,0x00000002,0x00050048,0x0000001b,0x00000000,0x0000000b,0x00000000,0x00050048,
	0x0000001b,0x00000001,0x0000000b,0x00000001,0x00050048,0x0000001b,0x00000002,0x0000000b,
	0x00000003,0x00050048,0x0000001b,0x00000003,0x0000000b,0x00000004,0x00020013,0x00000002,
	0x00030021,0x00000003,0x00000002,0x00030016,0x00000006,0x00000020,0x00040017,0x00000007,
	0x00000006,0x00000002,0x00040020,0x00000008,0x00000007,0x00000007,0x00040015,0x0000000a,
	0x00000020,0x00000001,0x00040020,0x0000000b,0x00000001,0x0000000a,0x0004003b,0x0000000b,
	0x0000000c,0x00000001,0x0004002b,0x0000000a,0x0000000e,0x00000001,0x0004002b,0x0000000a,
	0x00000010,0x00000002,0x00040017,0x00000017,0x00000006,0x00000004,0x00040015,0x00000018,
	0x00000020,0x00000000,0x0004002b,0x00000018,0x00000019,0x00000001,0x0004001c,0x0000001a,
	0x00000006,0x00000019,0x0006001e,0x0000001b,0x00000017,0x00000006,0x0000001a,0x0000001a,
	0x00040020,0x0000001c,0x00000003,0x0000001b,0x0004003b,0x0000001c,0x0000001d,0x00000003,
	0x0004002b,0x0000000a,0x0000001e,0x00000000,0x0004002b,0x00000006,0x00000020,0x40000000,
	0x0004002b,0x00000006,0x00000022,0x3f800000,0x0004002b,0x00000006,0x00000025,0x00000000,
	0x00040020,0x00000029,0x00000003,0x00000017,0x00050036,0x00000002,0x00000004,0x00000000,
	0x00000003,0x000200f8,0x00000005,0x0004003b,0x00000008,0x00000009,0x00000007,0x0004003d,
	0x0000000a,0x0000000d,0x0000000c,0x000500c4,0x0000000a,0x0000000f,0x0000000d,0x0000000e,
	0x000500c7,0x0000000a,0x00000011,0x0000000f,0x00000010,0x0004006f,0x00000006,0x00000012,
	0x00000011,0x0004003d,0x0000000a,0x00000013,0x0000000c,0x000500c7,0x0000000a,0x00000014,
	0x00000013,0x00000010,0x0004006f,0x00000006,0x00000015,0x00000014,0x00050050,0x00000007,
	0x00000016,0x00000012,0x00000015,0x0003003e,0x00000009,0x00000016,0x0004003d,0x00000007,
	0x0000001f,0x00000009,0x0005008e,0x00000007,0x00000021,0x0000001f,0x00000020,0x00050050,
	0x00000007,0x00000023,0x00000022,0x00000022,0x00050083,0x00000007,0x00000024,0x00000021,
	0x00000023,0x00050051,0x00000006,0x00000026,0x00000024,0x00000000,0x00050051,0x00000006,
	0x00000027,0x00000024,0x00000001,0x00070050,0x00000017,0x00000028,0x00000026,0x00000027,
	0x00000025,0x00000022,0x00050041,0x00000029,0x0000002a,0x0000001d,0x0000001e,0x0003003e,
	0x0000002a,0x00000028,0x000100fd,0x00010038
};
const uint32_t kColourFragmentSpirv[] = {
	0x07230203,0x00010000,0x0008000b,0x0000000f,0x00000000,0x00020011,0x00000001,0x0006000b,
	0x00000001,0x4c534c47,0x6474732e,0x3035342e,0x00000000,0x0003000e,0x00000000,0x00000001,
	0x0006000f,0x00000004,0x00000004,0x6e69616d,0x00000000,0x00000009,0x00030010,0x00000004,
	0x00000007,0x00030003,0x00000002,0x000001c2,0x00040005,0x00000004,0x6e69616d,0x00000000,
	0x00040005,0x00000009,0x6f6c6f63,0x00007275,0x00030005,0x0000000a,0x00000072,0x00030005,
	0x0000000b,0x00000067,0x00030005,0x0000000c,0x00000062,0x00030005,0x0000000d,0x00000061,
	0x00040047,0x00000009,0x0000001e,0x00000000,0x00040047,0x0000000a,0x00000001,0x00000000,
	0x00040047,0x0000000b,0x00000001,0x00000001,0x00040047,0x0000000c,0x00000001,0x00000002,
	0x00040047,0x0000000d,0x00000001,0x00000003,0x00020013,0x00000002,0x00030021,0x00000003,
	0x00000002,0x00030016,0x00000006,0x00000020,0x00040017,0x00000007,0x00000006,0x00000004,
	0x00040020,0x00000008,0x00000003,0x00000007,0x0004003b,0x00000008,0x00000009,0x00000003,
	0x00040032,0x00000006,0x0000000a,0x00000000,0x00040032,0x00000006,0x0000000b,0x00000000,
	0x00040032,0x00000006,0x0000000c,0x00000000,0x00040032,0x00000006,0x0000000d,0x3f800000,
	0x00070033,0x00000007,0x0000000e,0x0000000a,0x0000000b,0x0000000c,0x0000000d,0x00050036,
	0x00000002,0x00000004,0x00000000,0x00000003,0x000200f8,0x00000005,0x0003003e,0x00000009,
	0x0000000e,0x000100fd,0x00010038
};

// A fragment shader writing what it samples from a texture at binding 1
// with a sampler at binding 2 (glslangValidator -V).
const uint32_t kTextureFragmentSpirv[] = {
	0x07230203,0x00010000,0x0008000b,0x00000018,0x00000000,0x00020011,0x00000001,0x0006000b,
	0x00000001,0x4c534c47,0x6474732e,0x3035342e,0x00000000,0x0003000e,0x00000000,0x00000001,
	0x0006000f,0x00000004,0x00000004,0x6e69616d,0x00000000,0x00000009,0x00030010,0x00000004,
	0x00000007,0x00030003,0x00000002,0x000001c2,0x00040005,0x00000004,0x6e69616d,0x00000000,
	0x00040005,0x00000009,0x6f6c6f63,0x00007275,0x00050005,0x0000000c,0x65745f75,0x72757478,
	0x00000065,0x00050005,0x00000010,0x61735f75,0x656c706d,0x00000072,0x00040047,0x00000009,
	0x0000001e,0x00000000,0x00040047,0x0000000c,0x00000021,0x00000001,0x00040047,0x0000000c,
	0x00000022,0x00000000,0x00040047,0x00000010,0x00000021,0x00000002,0x00040047,0x00000010,
	0x00000022,0x00000000,0x00020013,0x00000002,0x00030021,0x00000003,0x00000002,0x00030016,
	0x00000006,0x00000020,0x00040017,0x00000007,0x00000006,0x00000004,0x00040020,0x00000008,
	0x00000003,0x00000007,0x0004003b,0x00000008,0x00000009,0x00000003,0x00090019,0x0000000a,
	0x00000006,0x00000001,0x00000000,0x00000000,0x00000000,0x00000001,0x00000000,0x00040020,
	0x0000000b,0x00000000,0x0000000a,0x0004003b,0x0000000b,0x0000000c,0x00000000,0x0002001a,
	0x0000000e,0x00040020,0x0000000f,0x00000000,0x0000000e,0x0004003b,0x0000000f,0x00000010,
	0x00000000,0x0003001b,0x00000012,0x0000000a,0x00040017,0x00000014,0x00000006,0x00000002,
	0x0004002b,0x00000006,0x00000015,0x3f000000,0x0005002c,0x00000014,0x00000016,0x00000015,
	0x00000015,0x00050036,0x00000002,0x00000004,0x00000000,0x00000003,0x000200f8,0x00000005,
	0x0004003d,0x0000000a,0x0000000d,0x0000000c,0x0004003d,0x0000000e,0x00000011,0x00000010,
	0x00050056,0x00000012,0x00000013,0x0000000d,0x00000011,0x00050057,0x00000007,0x00000017,
	0x00000013,0x00000016,0x0003003e,0x00000009,0x00000017,0x000100fd,0x00010038
};

constexpr uint32_t kSize = 8;

struct Fixture {
    std::shared_ptr<Device> device;
    std::shared_ptr<Texture> texture;
    std::shared_ptr<TextureView> view;
    std::shared_ptr<ShaderModule> vs, fs;
};

std::shared_ptr<RenderPipeline> colourPipeline(const Fixture& f, const Rgba& colour,
                                               std::optional<BlendOperation> op) {
    FragmentDescriptor fragment{};
    fragment.module = f.fs;
    fragment.entryPoint = "main";
    ColorState target{PixelFormat::rgba8unorm, ColorWrite::all};
    if (op) {
        BlendState b;
        b.color = {BlendFactor::one, BlendFactor::zero, *op};
        b.alpha = {BlendFactor::one, BlendFactor::zero, *op};
        target.blend = b;
    }
    fragment.targets = {target};
    for (uint32_t i = 0; i < 4; i++)
        fragment.constants.push_back(ShaderConstant{i, ShaderConstantType::float32, colour[i]});
    RenderPipelineDescriptor desc{};
    desc.vertex.module = f.vs;
    desc.vertex.entryPoint = "main";
    desc.fragment = fragment;
    desc.topology = PrimitiveTopology::triangleList;
    desc.cullMode = CullMode::none;
    desc.frontFace = FrontFace::ccw;
    return f.device->createRenderPipeline(desc);
}

// Clears to `dst`, then draws each pipeline over the whole target in one pass.
Rgba drawAndRead(const Fixture& f, const Rgba& dst,
                 const std::vector<std::shared_ptr<RenderPipeline>>& pipelines,
                 const std::shared_ptr<BindGroup>& bindGroup = nullptr) {
    auto encoder = f.device->createCommandEncoder();
    BeginRenderPassDescriptor desc{};
    ColorAttachment ca{};
    ca.view = f.view;
    ca.loadOp = LoadOp::clear;
    ca.storeOp = StoreOp::store;
    for (int i = 0; i < 4; i++) ca.clearValue[i] = dst[i];
    desc.colorAttachments = {ca};
    auto pass = encoder->beginRenderPass(desc);
    pass->setViewport(0, 0, kSize, kSize, 0, 1);
    pass->setScissorRect(0, 0, kSize, kSize);
    for (const auto& p : pipelines) {
        pass->setPipeline(p);
        if (bindGroup) pass->setBindGroup(0, bindGroup);
        pass->draw(3, 1, 0, 0);
    }
    pass->end();
    auto fence = f.device->createFence();
    f.device->submit(encoder->finish(), fence);
    fence->wait();
    std::vector<uint8_t> bytes(kSize * kSize * 4);
    if (!f.texture->download(0, 0, bytes.data(), bytes.size())) return {-1, -1, -1, -1};
    const size_t at = (static_cast<size_t>(kSize / 2) * kSize + kSize / 2) * 4;
    return {bytes[at] / 255.0f, bytes[at + 1] / 255.0f, bytes[at + 2] / 255.0f, bytes[at + 3] / 255.0f};
}

void expectNear(const Rgba& got, const Rgba& want, const char* what) {
    for (int i = 0; i < 4; i++) EXPECT_NEAR(got[i], want[i], 0.02f) << what << ", channel " << i;
}
#endif

} // namespace

TEST(AdvancedBlend, OnlyTheNewOperationsAreAdvanced) {
    EXPECT_FALSE(isAdvancedBlendOperation(BlendOperation::add));
    EXPECT_FALSE(isAdvancedBlendOperation(BlendOperation::max));
    EXPECT_TRUE(isAdvancedBlendOperation(BlendOperation::multiply));
    EXPECT_TRUE(isAdvancedBlendOperation(BlendOperation::exclusion));
}

TEST(AdvancedBlend, WithoutTheFeatureAPipelineCantUseThem) {
    auto device = tryCreateDevice();
    if (!device) GTEST_SKIP() << "No device on this platform";
    if (hasAdvancedBlend(device)) GTEST_SKIP() << "This device has them";
    // Refused before any shader is looked at.
    RenderPipelineDescriptor desc{};
    FragmentDescriptor fragment{};
    ColorState target{PixelFormat::rgba8unorm, ColorWrite::all};
    BlendState b;
    b.color = {BlendFactor::one, BlendFactor::zero, BlendOperation::multiply};
    b.alpha = b.color;
    target.blend = b;
    fragment.targets = {target};
    desc.fragment = fragment;
    EXPECT_EQ(device->createRenderPipeline(desc), nullptr);
}

// A CPU rasterizer doesn't report them (see the device's comment): lavapipe
// drew a UI's blended layers as if they weren't there.
TEST(AdvancedBlend, NotOnACpuRasterizer) {
    auto device = tryCreateDevice();
    if (!device) GTEST_SKIP() << "No device on this platform";
    const std::string name = device->getName();
    if (name.find("llvmpipe") == std::string::npos && name.find("SwiftShader") == std::string::npos)
        GTEST_SKIP() << "Not a CPU rasterizer: " << name;
    EXPECT_FALSE(hasAdvancedBlend(device));
}

#if defined(__ANDROID__) || (defined(__linux__) && !defined(__EMSCRIPTEN__))
class AdvancedBlendDraw : public ::testing::Test {
protected:
    void SetUp() override {
        f.device = tryCreateDevice();
        if (!f.device) GTEST_SKIP() << "No device on this platform";
        if (!hasAdvancedBlend(f.device)) GTEST_SKIP() << "No advanced blend operations on this GPU";
        f.texture = f.device->createTexture(
            TextureType::tt2d, PixelFormat::rgba8unorm, kSize, kSize, 1, 1, 1,
            static_cast<TextureUsage>(static_cast<int>(TextureUsage::renderTarget) |
                                      static_cast<int>(TextureUsage::textureBinding) |
                                      static_cast<int>(TextureUsage::copySrc)));
        ASSERT_NE(f.texture, nullptr);
        f.view = f.texture->createView(PixelFormat::rgba8unorm, 1);
        f.vs = f.device->createShaderModule(reinterpret_cast<const uint8_t*>(kFullScreenVertexSpirv),
                                            sizeof(kFullScreenVertexSpirv));
        f.fs = f.device->createShaderModule(reinterpret_cast<const uint8_t*>(kColourFragmentSpirv),
                                            sizeof(kColourFragmentSpirv));
        ASSERT_NE(f.vs, nullptr);
        ASSERT_NE(f.fs, nullptr);
    }
    Fixture f;
};

TEST_F(AdvancedBlendDraw, EachOperationMatchesTheFormula) {
    const Rgba dst{0.8f, 0.4f, 0.2f, 1.0f};
    const Rgba src{0.3f, 0.6f, 0.9f, 1.0f};
    for (int i = static_cast<int>(BlendOperation::multiply); i <= static_cast<int>(BlendOperation::exclusion); i++) {
        const auto op = static_cast<BlendOperation>(i);
        auto p = colourPipeline(f, src, op);
        ASSERT_NE(p, nullptr) << i;
        const std::string what = "operation " + std::to_string(i);
        expectNear(drawAndRead(f, dst, {p}), blend(op, src, dst), what.c_str());
    }
}

TEST_F(AdvancedBlendDraw, ATranslucentSourceAndDestination) {
    const Rgba dst{0.3f, 0.15f, 0.05f, 0.5f};   // (0.6, 0.3, 0.1) at half
    const Rgba src{0.15f, 0.3f, 0.45f, 0.5f};   // (0.3, 0.6, 0.9) at half
    for (auto op : {BlendOperation::multiply, BlendOperation::screen, BlendOperation::difference}) {
        auto p = colourPipeline(f, src, op);
        ASSERT_NE(p, nullptr);
        expectNear(drawAndRead(f, dst, {p}), blend(op, src, dst), "translucent");
    }
}

// The second draw must see what the first wrote, the same pixels in the same
// pass: on a GPU whose advanced blending isn't coherent, the barrier. (On an
// Adreno 642L, which says it isn't, these draws came out right without the
// barrier too: the spec requires it all the same.)
TEST_F(AdvancedBlendDraw, ADrawSeesTheOneBeforeIt) {
    const Rgba dst{0.9f, 0.9f, 0.9f, 1.0f};
    const Rgba plain{0.2f, 0.8f, 0.6f, 1.0f};
    const Rgba src{0.5f, 0.5f, 0.5f, 1.0f};
    auto over = colourPipeline(f, plain, std::nullopt);
    auto mul  = colourPipeline(f, src, BlendOperation::multiply);
    ASSERT_NE(over, nullptr);
    ASSERT_NE(mul, nullptr);
    expectNear(drawAndRead(f, dst, {over, mul}), blend(BlendOperation::multiply, src, plain),
               "an ordinary draw, then multiply");
    const Rgba once = blend(BlendOperation::multiply, src, dst);
    expectNear(drawAndRead(f, dst, {mul, mul, mul}),
               blend(BlendOperation::multiply, src, blend(BlendOperation::multiply, src, once)),
               "multiply three times");
}

// The source colour sampled from a texture through a bind group, as a UI
// compositing a layer does.
TEST_F(AdvancedBlendDraw, ASourceSampledFromATexture) {
    const Rgba dst{0.8f, 0.4f, 0.2f, 1.0f};
    const Rgba src{0.3f, 0.6f, 0.9f, 1.0f};
    auto texture = f.device->createTexture(
        TextureType::tt2d, PixelFormat::rgba8unorm, 1, 1, 1, 1, 1,
        static_cast<TextureUsage>(static_cast<int>(TextureUsage::textureBinding) |
                                  static_cast<int>(TextureUsage::copyDst)));
    ASSERT_NE(texture, nullptr);
    uint8_t texel[4];
    for (int i = 0; i < 4; i++) texel[i] = static_cast<uint8_t>(std::lround(src[i] * 255.0f));
    ASSERT_TRUE(texture->upload(0, sizeof(texel), texel));
    const Rgba sampled{texel[0] / 255.0f, texel[1] / 255.0f, texel[2] / 255.0f, texel[3] / 255.0f};

    EntryObject textureEntry{};
    textureEntry.binding = 1;
    textureEntry.visibility = ShaderStage::fragment;
    textureEntry.type = EntryObjectType::texture;
    textureEntry.data.texture.multisampled = false;
    textureEntry.data.texture.sampleType = EntryObjectTextureType::ttFloat;
    textureEntry.data.texture.viewDimension = TextureType::tt2d;
    EntryObject samplerEntry{};
    samplerEntry.binding = 2;
    samplerEntry.visibility = ShaderStage::fragment;
    samplerEntry.type = EntryObjectType::sampler;
    samplerEntry.data.sampler.type = EntryObjectSamplerType::filtering;
    BindGroupLayoutDescriptor layoutDesc{};
    layoutDesc.entries = {textureEntry, samplerEntry};
    auto bindGroupLayout = f.device->createBindGroupLayout(layoutDesc);
    ASSERT_NE(bindGroupLayout, nullptr);
    PipelineLayoutDescriptor pipelineLayoutDesc{};
    pipelineLayoutDesc.bindGroupLayouts = {bindGroupLayout};
    auto pipelineLayout = f.device->createPipelineLayout(pipelineLayoutDesc);
    ASSERT_NE(pipelineLayout, nullptr);
    SamplerDescriptor samplerDesc{};
    samplerDesc.magFilter = FilterMode::fmNearest;
    samplerDesc.minFilter = FilterMode::fmNearest;
    samplerDesc.addressModeU = WrapMode::clampToEdge;
    samplerDesc.addressModeV = WrapMode::clampToEdge;
    samplerDesc.addressModeW = WrapMode::clampToEdge;
    samplerDesc.lodMinClamp = 0.0;
    samplerDesc.lodMaxClamp = 1000.0;
    samplerDesc.maxAnisotropy = 1.0;
    auto sampler = f.device->createSampler(samplerDesc);
    ASSERT_NE(sampler, nullptr);
    BindGroupDescriptor bindGroupDesc{};
    bindGroupDesc.layout = bindGroupLayout;
    bindGroupDesc.entries = {{1, texture}, {2, sampler}};
    auto bindGroup = f.device->createBindGroup(bindGroupDesc, true);  // used across frames
    ASSERT_NE(bindGroup, nullptr);
    auto fs = f.device->createShaderModule(reinterpret_cast<const uint8_t*>(kTextureFragmentSpirv),
                                           sizeof(kTextureFragmentSpirv));
    ASSERT_NE(fs, nullptr);

    for (auto op : {BlendOperation::multiply, BlendOperation::overlay, BlendOperation::difference}) {
        FragmentDescriptor fragment{};
        fragment.module = fs;
        fragment.entryPoint = "main";
        ColorState target{PixelFormat::rgba8unorm, ColorWrite::all};
        BlendState b;
        b.color = {BlendFactor::one, BlendFactor::oneMinusSrcAlpha, op};
        b.alpha = b.color;
        target.blend = b;
        fragment.targets = {target};
        RenderPipelineDescriptor desc{};
        desc.layout = pipelineLayout;
        desc.vertex.module = f.vs;
        desc.vertex.entryPoint = "main";
        desc.fragment = fragment;
        desc.topology = PrimitiveTopology::triangleList;
        desc.cullMode = CullMode::none;
        desc.frontFace = FrontFace::ccw;
        auto p = f.device->createRenderPipeline(desc);
        ASSERT_NE(p, nullptr);
        const std::string what = "sampled, operation " + std::to_string(static_cast<int>(op));
        expectNear(drawAndRead(f, dst, {p}, bindGroup), blend(op, sampled, dst), what.c_str());
    }
}

TEST_F(AdvancedBlendDraw, DifferentOperationsForColourAndAlphaAreRefused) {
    FragmentDescriptor fragment{};
    fragment.module = f.fs;
    fragment.entryPoint = "main";
    ColorState target{PixelFormat::rgba8unorm, ColorWrite::all};
    BlendState b;
    b.color = {BlendFactor::one, BlendFactor::zero, BlendOperation::multiply};
    b.alpha = {BlendFactor::one, BlendFactor::oneMinusSrcAlpha, BlendOperation::add};
    target.blend = b;
    fragment.targets = {target};
    RenderPipelineDescriptor desc{};
    desc.vertex.module = f.vs;
    desc.vertex.entryPoint = "main";
    desc.fragment = fragment;
    EXPECT_EQ(f.device->createRenderPipeline(desc), nullptr);
}
#endif
