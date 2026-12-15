// A compute shader writes a storage texture (EntryObjectType::storageTexture),
// which is then copied out: twice, so the texture goes through its storage
// layout and back (Vulkan: GENERAL, then SHADER_READ_ONLY_OPTIMAL) and is
// written again. The shader is SPIR-V, so this runs on Vulkan only.

#include <gtest/gtest.h>
#include <campello_gpu/device.hpp>
#include <campello_gpu/buffer.hpp>
#include <campello_gpu/bind_group.hpp>
#include <campello_gpu/bind_group_layout.hpp>
#include <campello_gpu/command_encoder.hpp>
#include <campello_gpu/command_buffer.hpp>
#include <campello_gpu/compute_pass_encoder.hpp>
#include <campello_gpu/compute_pipeline.hpp>
#include <campello_gpu/pipeline_layout.hpp>
#include <campello_gpu/shader_module.hpp>
#include <campello_gpu/texture.hpp>
#include <campello_gpu/fence.hpp>
#include <campello_gpu/descriptors/bind_group_descriptor.hpp>
#include <campello_gpu/descriptors/bind_group_layout_descriptor.hpp>
#include <campello_gpu/descriptors/compute_pipeline_descriptor.hpp>
#include <campello_gpu/descriptors/pipeline_layout_descriptor.hpp>

#include <cstdint>
#include <vector>

using namespace systems::leal::campello_gpu;

#if defined(__ANDROID__) || (defined(__linux__) && !defined(__EMSCRIPTEN__))
namespace {

// image[x, y] = (x, y, add, 255) / 255, one invocation per texel (slangc
// -target spirv -profile spirv_1_3):
//
//   struct Params { uint add; uint pad0; uint pad1; uint pad2; };
//   [[vk::binding(0, 0)]] ConstantBuffer<Params> params;
//   [[vk::binding(1, 0)]] [format("rgba8")] WTexture2D<float4> image;
//   [shader("compute")] [numthreads(1, 1, 1)]
//   void main(uint3 id : SV_DispatchThreadID) {
//       image.Store(id.xy, float4(float(id.x), float(id.y), float(params.add), 255.0) / 255.0);
//   }
const uint32_t kStorageTextureSpirv[] = {
    0x07230203, 0x00010300, 0x00280000, 0x0000002a, 0x00000000, 0x00020011, 0x00000001, 0x0003000e,
    0x00000000, 0x00000001, 0x0006000f, 0x00000005, 0x00000002, 0x6e69616d, 0x00000000, 0x00000009,
    0x00060010, 0x00000002, 0x00000011, 0x00000001, 0x00000001, 0x00000001, 0x00030003, 0x0000000b,
    0x00000001, 0x00060005, 0x00000013, 0x61726150, 0x735f736d, 0x34316474, 0x00000030, 0x00040006,
    0x00000013, 0x00000000, 0x00646461, 0x00050006, 0x00000013, 0x00000001, 0x30646170, 0x00000000,
    0x00050006, 0x00000013, 0x00000002, 0x31646170, 0x00000000, 0x00050006, 0x00000013, 0x00000003,
    0x32646170, 0x00000000, 0x00040005, 0x00000015, 0x61726170, 0x0000736d, 0x00040005, 0x00000024,
    0x67616d69, 0x00000065, 0x00040005, 0x00000002, 0x6e69616d, 0x00000000, 0x00040047, 0x00000009,
    0x0000000b, 0x0000001c, 0x00030047, 0x00000013, 0x00000002, 0x00050048, 0x00000013, 0x00000000,
    0x00000023, 0x00000000, 0x00050048, 0x00000013, 0x00000001, 0x00000023, 0x00000004, 0x00050048,
    0x00000013, 0x00000002, 0x00000023, 0x00000008, 0x00050048, 0x00000013, 0x00000003, 0x00000023,
    0x0000000c, 0x00040047, 0x00000015, 0x00000021, 0x00000000, 0x00040047, 0x00000015, 0x00000022,
    0x00000000, 0x00030047, 0x00000024, 0x00000019, 0x00040047, 0x00000024, 0x00000021, 0x00000001,
    0x00040047, 0x00000024, 0x00000022, 0x00000000, 0x00020013, 0x00000001, 0x00030021, 0x00000003,
    0x00000001, 0x00040015, 0x00000005, 0x00000020, 0x00000000, 0x00040017, 0x00000006, 0x00000005,
    0x00000003, 0x00040020, 0x00000008, 0x00000001, 0x00000006, 0x00040017, 0x0000000a, 0x00000005,
    0x00000002, 0x00030016, 0x0000000e, 0x00000020, 0x0006001e, 0x00000013, 0x00000005, 0x00000005,
    0x00000005, 0x00000005, 0x00040020, 0x00000014, 0x00000002, 0x00000013, 0x00040015, 0x00000016,
    0x00000020, 0x00000001, 0x0004002b, 0x00000016, 0x00000017, 0x00000000, 0x00040020, 0x00000018,
    0x00000002, 0x00000005, 0x00040017, 0x0000001c, 0x0000000e, 0x00000004, 0x0004002b, 0x0000000e,
    0x0000001e, 0x437f0000, 0x00090019, 0x00000021, 0x0000000e, 0x00000001, 0x00000002, 0x00000000,
    0x00000000, 0x00000002, 0x00000004, 0x00040020, 0x00000023, 0x00000000, 0x00000021, 0x0004003b,
    0x00000008, 0x00000009, 0x00000001, 0x0004003b, 0x00000014, 0x00000015, 0x00000002, 0x0004003b,
    0x00000023, 0x00000024, 0x00000000, 0x0004002b, 0x0000000e, 0x00000028, 0x3b808081, 0x0007002c,
    0x0000001c, 0x00000029, 0x00000028, 0x00000028, 0x00000028, 0x00000028, 0x00050036, 0x00000001,
    0x00000002, 0x00000000, 0x00000003, 0x000200f8, 0x00000004, 0x0004003d, 0x00000006, 0x00000007,
    0x00000009, 0x0007004f, 0x0000000a, 0x0000000b, 0x00000007, 0x00000007, 0x00000000, 0x00000001,
    0x0004003d, 0x00000006, 0x0000000c, 0x00000009, 0x00050051, 0x00000005, 0x0000000d, 0x0000000c,
    0x00000000, 0x00040070, 0x0000000e, 0x0000000f, 0x0000000d, 0x0004003d, 0x00000006, 0x00000010,
    0x00000009, 0x00050051, 0x00000005, 0x00000011, 0x00000010, 0x00000001, 0x00040070, 0x0000000e,
    0x00000012, 0x00000011, 0x00050041, 0x00000018, 0x00000019, 0x00000015, 0x00000017, 0x0004003d,
    0x00000005, 0x0000001a, 0x00000019, 0x00040070, 0x0000000e, 0x0000001b, 0x0000001a, 0x00070050,
    0x0000001c, 0x0000001d, 0x0000000f, 0x00000012, 0x0000001b, 0x0000001e, 0x00050085, 0x0000001c,
    0x00000020, 0x0000001d, 0x00000029, 0x0004003d, 0x00000021, 0x00000022, 0x00000024, 0x00040063,
    0x00000022, 0x0000000b, 0x00000020, 0x000100fd, 0x00010038
};

struct Params {
    uint32_t add;
    uint32_t pad0;
    uint32_t pad1;
    uint32_t pad2;
};

constexpr uint32_t kWidth = 8, kHeight = 4;

BufferUsage operator|(BufferUsage a, BufferUsage b) {
    return static_cast<BufferUsage>(static_cast<int>(a) | static_cast<int>(b));
}
TextureUsage operator|(TextureUsage a, TextureUsage b) {
    return static_cast<TextureUsage>(static_cast<int>(a) | static_cast<int>(b));
}

}  // namespace

TEST(StorageTexture, ComputeWritesThenCopiesOutTwice) {
    auto device = Device::createDefaultDevice(nullptr);
    if (!device) GTEST_SKIP() << "No device on this platform";

    auto module = device->createShaderModule(reinterpret_cast<const uint8_t*>(kStorageTextureSpirv),
                                             sizeof(kStorageTextureSpirv));
    ASSERT_NE(module, nullptr);
    BindGroupLayoutDescriptor layoutDesc{};
    layoutDesc.entries.push_back({0, ShaderStage::compute, EntryObjectType::buffer,
                                  {{false, sizeof(Params), EntryObjectBufferType::uniform}}});
    EntryObject image{1, ShaderStage::compute, EntryObjectType::storageTexture, {}};
    image.data.storageTexture = {StorageTextureAccess::writeOnly, PixelFormat::rgba8unorm, TextureType::tt2d};
    layoutDesc.entries.push_back(image);
    auto bindGroupLayout = device->createBindGroupLayout(layoutDesc);
    ASSERT_NE(bindGroupLayout, nullptr);
    PipelineLayoutDescriptor pipelineLayoutDesc{};
    pipelineLayoutDesc.bindGroupLayouts = {bindGroupLayout};
    auto pipelineLayout = device->createPipelineLayout(pipelineLayoutDesc);
    ComputePipelineDescriptor pipelineDesc{};
    pipelineDesc.compute.module = module;
    pipelineDesc.compute.entryPoint = "main";
    pipelineDesc.layout = pipelineLayout;
    auto pipeline = device->createComputePipeline(pipelineDesc);
    ASSERT_NE(pipeline, nullptr);

    // Sampled too: between the passes it is back in the layout sampling expects.
    auto texture = device->createTexture(TextureType::tt2d, PixelFormat::rgba8unorm, kWidth, kHeight, 1, 1, 1,
                                         TextureUsage::storageBinding | TextureUsage::textureBinding |
                                             TextureUsage::copySrc);
    ASSERT_NE(texture, nullptr);
    const uint64_t bytes = uint64_t(kWidth) * kHeight * 4;

    for (uint32_t add : {7u, 200u}) {
        Params params{add, 0, 0, 0};
        auto paramBuffer = device->createBuffer(sizeof(Params), BufferUsage::uniform, &params);
        auto readback = device->createBuffer(bytes, BufferUsage::copyDst | BufferUsage::mapRead);
        ASSERT_TRUE(paramBuffer && readback);
        BindGroupDescriptor groupDesc{};
        groupDesc.layout = bindGroupLayout;
        groupDesc.entries = {
            {0, BufferBinding{paramBuffer, 0, sizeof(Params)}},
            {1, texture},
        };
        auto bindGroup = device->createBindGroup(groupDesc);
        ASSERT_NE(bindGroup, nullptr);

        auto encoder = device->createCommandEncoder();
        auto pass = encoder->beginComputePass();
        pass->setPipeline(pipeline);
        pass->setBindGroup(0, bindGroup, {}, 0, 0);
        pass->dispatchWorkgroups(kWidth, kHeight, 1);
        pass->end();
        encoder->copyTextureToBuffer(texture, 0, 0, readback, 0, uint64_t(kWidth) * 4);
        auto fence = device->createFence();
        device->submit(encoder->finish(), fence);
        fence->wait();

        std::vector<uint32_t> out(kWidth * kHeight, 0xdeadbeef);
        ASSERT_TRUE(readback->download(0, bytes, out.data()));
        for (uint32_t y = 0; y < kHeight; ++y)
            for (uint32_t x = 0; x < kWidth; ++x)
                ASSERT_EQ(out[y * kWidth + x], x | (y << 8) | (add << 16) | (255u << 24))
                    << "texel " << x << ", " << y << " (add " << add << ")";
    }
}
#endif
