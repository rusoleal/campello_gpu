// Platform integration tests for compiled pipelines kept between runs
// (Device::setPipelineCacheDirectory): the driver's blob saved, loaded by a
// fresh device, a refused one replaced, and none kept without a directory.
// Direct3D 12 (HLSL compiled here with FXC) and Vulkan (SPIR-V).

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
#include <campello_gpu/descriptors/bind_group_descriptor.hpp>
#include <campello_gpu/descriptors/bind_group_layout_descriptor.hpp>
#include <campello_gpu/descriptors/compute_pipeline_descriptor.hpp>
#include <campello_gpu/descriptors/pipeline_layout_descriptor.hpp>

#include <cstdint>
#include <filesystem>
#include <fstream>
#include <random>
#include <thread>
#include <chrono>
#include <vector>

#if defined(_WIN32)
#include <d3dcompiler.h>
#pragma comment(lib, "d3dcompiler.lib")
#endif

#if defined(_WIN32) || defined(__linux__)  // Android too

using namespace systems::leal::campello_gpu;
namespace fs = std::filesystem;

namespace {

constexpr uint32_t kCount = 32;

// outputs[i] = i * 3 + 7, one workgroup (of one invocation) per element.
std::vector<uint8_t> computeShader() {
#if defined(_WIN32)
    const char* hlsl =
        "RWStructuredBuffer<uint> outputs : register(u0);\n"
        "[numthreads(1, 1, 1)] void main(uint3 g : SV_GroupID) { outputs[g.x] = g.x * 3 + 7; }\n";
    ID3DBlob* code = nullptr;
    ID3DBlob* errors = nullptr;
    const HRESULT hr = D3DCompile(hlsl, strlen(hlsl), "cache_test", nullptr, nullptr, "main", "cs_5_0", 0, 0, &code, &errors);
    if (errors) errors->Release();
    if (FAILED(hr) || !code) return {};
    std::vector<uint8_t> out(static_cast<const uint8_t*>(code->GetBufferPointer()),
                             static_cast<const uint8_t*>(code->GetBufferPointer()) + code->GetBufferSize());
    code->Release();
    return out;
#else
    // glslc -O: layout(std430, binding = 0) buffer B { uint v[]; };
    // void main() { v[gl_GlobalInvocationID.x] = gl_GlobalInvocationID.x * 3u + 7u; }
    static const uint32_t spirv[] = {
        0x07230203, 0x00010300, 0x000d000a, 0x0000001e, 0x00000000, 0x00020011, 0x00000001, 0x0006000b,
        0x00000001, 0x4c534c47, 0x6474732e, 0x3035342e, 0x00000000, 0x0003000e, 0x00000000, 0x00000001,
        0x0006000f, 0x00000005, 0x00000004, 0x6e69616d, 0x00000000, 0x0000000f, 0x00060010, 0x00000004,
        0x00000011, 0x00000001, 0x00000001, 0x00000001, 0x00040047, 0x00000007, 0x00000006, 0x00000004,
        0x00050048, 0x00000008, 0x00000000, 0x00000023, 0x00000000, 0x00030047, 0x00000008, 0x00000002,
        0x00040047, 0x0000000a, 0x00000022, 0x00000000, 0x00040047, 0x0000000a, 0x00000021, 0x00000000,
        0x00040047, 0x0000000f, 0x0000000b, 0x0000001c, 0x00040047, 0x0000001d, 0x0000000b, 0x00000019,
        0x00020013, 0x00000002, 0x00030021, 0x00000003, 0x00000002, 0x00040015, 0x00000006, 0x00000020,
        0x00000000, 0x0003001d, 0x00000007, 0x00000006, 0x0003001e, 0x00000008, 0x00000007, 0x00040020,
        0x00000009, 0x0000000c, 0x00000008, 0x0004003b, 0x00000009, 0x0000000a, 0x0000000c, 0x00040015,
        0x0000000b, 0x00000020, 0x00000001, 0x0004002b, 0x0000000b, 0x0000000c, 0x00000000, 0x00040017,
        0x0000000d, 0x00000006, 0x00000003, 0x00040020, 0x0000000e, 0x00000001, 0x0000000d, 0x0004003b,
        0x0000000e, 0x0000000f, 0x00000001, 0x0004002b, 0x00000006, 0x00000010, 0x00000000, 0x00040020,
        0x00000011, 0x00000001, 0x00000006, 0x0004002b, 0x00000006, 0x00000016, 0x00000003, 0x0004002b,
        0x00000006, 0x00000018, 0x00000007, 0x00040020, 0x0000001a, 0x0000000c, 0x00000006, 0x0004002b,
        0x00000006, 0x0000001c, 0x00000001, 0x0006002c, 0x0000000d, 0x0000001d, 0x0000001c, 0x0000001c,
        0x0000001c, 0x00050036, 0x00000002, 0x00000004, 0x00000000, 0x00000003, 0x000200f8, 0x00000005,
        0x00050041, 0x00000011, 0x00000012, 0x0000000f, 0x00000010, 0x0004003d, 0x00000006, 0x00000013,
        0x00000012, 0x00050084, 0x00000006, 0x00000017, 0x00000013, 0x00000016, 0x00050080, 0x00000006,
        0x00000019, 0x00000017, 0x00000018, 0x00060041, 0x0000001a, 0x0000001b, 0x0000000a, 0x0000000c,
        0x00000013, 0x0003003e, 0x0000001b, 0x00000019, 0x000100fd, 0x00010038,
    };
    const auto* p = reinterpret_cast<const uint8_t*>(spirv);
    return {p, p + sizeof spirv};
#endif
}

BufferUsage operator|(BufferUsage a, BufferUsage b) {
    return static_cast<BufferUsage>(static_cast<int>(a) | static_cast<int>(b));
}

// Makes the pipeline on a new device, keeping pipelines in `dir` (none if
// empty), runs it, and returns what it wrote.
std::vector<uint32_t> run(const std::string& dir) {
    auto device = Device::createDefaultDevice(nullptr);
    if (!device) return {};
    if (!dir.empty()) device->setPipelineCacheDirectory(dir);
    const auto bytes = computeShader();
    EXPECT_FALSE(bytes.empty());
    auto module = device->createShaderModule(bytes.data(), bytes.size());
    BindGroupLayoutDescriptor layoutDesc{};
    layoutDesc.entries = {{0, ShaderStage::compute, EntryObjectType::buffer, {{false, 0, EntryObjectBufferType::storage}}}};
    auto bindGroupLayout = device->createBindGroupLayout(layoutDesc);
    PipelineLayoutDescriptor pipelineLayoutDesc{};
    pipelineLayoutDesc.bindGroupLayouts = {bindGroupLayout};
    ComputePipelineDescriptor pipelineDesc{};
    pipelineDesc.compute.module = module;
    pipelineDesc.compute.entryPoint = "main";
    pipelineDesc.layout = device->createPipelineLayout(pipelineLayoutDesc);
    auto pipeline = device->createComputePipeline(pipelineDesc);
    EXPECT_NE(pipeline, nullptr);
    if (!pipeline) return {};

    const uint64_t size = kCount * sizeof(uint32_t);
    auto output = device->createBuffer(size, BufferUsage::storage | BufferUsage::copySrc);
    auto readback = device->createBuffer(size, BufferUsage::copyDst | BufferUsage::mapRead);
    BindGroupDescriptor groupDesc{};
    groupDesc.layout = bindGroupLayout;
    groupDesc.entries = {{0, BufferBinding{output, 0, size}}};
    auto bindGroup = device->createBindGroup(groupDesc);
    auto encoder = device->createCommandEncoder();
    auto pass = encoder->beginComputePass();
    pass->setPipeline(pipeline);
    pass->setBindGroup(0, bindGroup, {}, 0, 0);
    pass->dispatchWorkgroups(kCount, 1, 1);
    pass->end();
    encoder->copyBufferToBuffer(output, 0, readback, 0, size);
    device->submit(encoder->finish());
    device->waitForIdle();
    std::vector<uint32_t> out(kCount, 0xdeadbeef);
    EXPECT_TRUE(readback->download(0, size, out.data()));
    return out;
}

void expectWritten(const std::vector<uint32_t>& out) {
    ASSERT_EQ(out.size(), kCount);
    for (uint32_t i = 0; i < kCount; ++i) ASSERT_EQ(out[i], i * 3 + 7) << "element " << i;
}

std::vector<fs::path> kept(const fs::path& dir) {
    std::vector<fs::path> out;
    std::error_code ec;
    for (const auto& e : fs::directory_iterator(dir, ec))
        if (e.path().extension() == ".bin") out.push_back(e.path());
    return out;
}

fs::path freshDirectory() {
    std::random_device rd;
    return fs::temp_directory_path() / ("campello_gpu_pipelines_" + std::to_string(rd()));
}

}  // namespace

TEST(PipelineCache, KeptLoadedAndReplaced) {
    if (!Device::createDefaultDevice(nullptr)) GTEST_SKIP() << "no GPU device";
    const fs::path dir = freshDirectory();

    // Made and kept: the directory is created, one blob in it.
    expectWritten(run(dir.string()));
    const auto files = kept(dir);
    ASSERT_EQ(files.size(), 1u);
    EXPECT_GT(fs::file_size(files[0]), 0u);
    const auto when = fs::last_write_time(files[0]);

    // A fresh device loads it, and leaves it as it was.
    expectWritten(run(dir.string()));
    ASSERT_EQ(kept(dir).size(), 1u);
    EXPECT_EQ(fs::last_write_time(files[0]), when);

    // One the driver refuses (here, not a blob at all) is made again and replaced.
    {
        std::ofstream out(files[0], std::ios::binary | std::ios::trunc);
        out << "not a pipeline";
    }
    expectWritten(run(dir.string()));
    ASSERT_EQ(kept(dir).size(), 1u);
    EXPECT_NE(fs::file_size(files[0]), std::string("not a pipeline").size());

    std::error_code ec;
    fs::remove_all(dir, ec);
}

#if !defined(_WIN32)
// An app that is killed, not closed: saved while it runs.
TEST(PipelineCache, SavedWhileRunning) {
    auto device = Device::createDefaultDevice(nullptr);
    if (!device) GTEST_SKIP() << "no GPU device";
    const fs::path dir = freshDirectory();
    device->setPipelineCacheDirectory(dir.string());
    const auto bytes = computeShader();
    ComputePipelineDescriptor desc{};
    desc.compute.module = device->createShaderModule(bytes.data(), bytes.size());
    desc.compute.entryPoint = "main";
    BindGroupLayoutDescriptor layoutDesc{};
    layoutDesc.entries = {{0, ShaderStage::compute, EntryObjectType::buffer, {{false, 0, EntryObjectBufferType::storage}}}};
    PipelineLayoutDescriptor pipelineLayoutDesc{};
    pipelineLayoutDesc.bindGroupLayouts = {device->createBindGroupLayout(layoutDesc)};
    desc.layout = device->createPipelineLayout(pipelineLayoutDesc);
    ASSERT_NE(device->createComputePipeline(desc), nullptr);
    for (int i = 0; i < 100 && kept(dir).empty(); ++i) {
        device->processEvents();
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
    }
    EXPECT_EQ(kept(dir).size(), 1u);
    std::error_code ec;
    fs::remove_all(dir, ec);
}
#endif

TEST(PipelineCache, NothingKeptWithoutADirectory) {
    if (!Device::createDefaultDevice(nullptr)) GTEST_SKIP() << "no GPU device";
    const fs::path dir = freshDirectory();
    expectWritten(run(""));
    EXPECT_FALSE(fs::exists(dir));
}
#endif
