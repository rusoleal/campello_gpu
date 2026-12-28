// WebGPU backend browser test: web-specific checks the cross-platform
// GoogleTest suite (webgpu_gtest_suite) doesn't cover — the canvas surface and
// resizing, JavaScript texture interop, GPU timing and the error counter.
//
// A self-contained program: every check prints "PASS <name>" or
// "FAIL <name>", and the run ends with "CAMPELLO_WEBGPU_TESTS_DONE
// failures=<n>". run_in_browser.mjs loads the page in headless Chrome and
// turns that output into an exit code.
//
// Blocking calls (device creation, download(), waitForIdle()) yield to the
// browser (ASYNCIFY or JSPI), so the checks read top to bottom.

#include <campello_gpu/device.hpp>
#include <campello_gpu/adapter.hpp>
#include <campello_gpu/buffer.hpp>
#include <campello_gpu/texture.hpp>
#include <campello_gpu/texture_view.hpp>
#include <campello_gpu/shader_module.hpp>
#include <campello_gpu/bind_group.hpp>
#include <campello_gpu/bind_group_layout.hpp>
#include <campello_gpu/pipeline_layout.hpp>
#include <campello_gpu/compute_pipeline.hpp>
#include <campello_gpu/render_pipeline.hpp>
#include <campello_gpu/command_encoder.hpp>
#include <campello_gpu/command_buffer.hpp>
#include <campello_gpu/compute_pass_encoder.hpp>
#include <campello_gpu/render_pass_encoder.hpp>
#include <campello_gpu/validation_diagnostics.hpp>
#include <campello_gpu/descriptors/bind_group_layout_descriptor.hpp>
#include <campello_gpu/descriptors/bind_group_descriptor.hpp>
#include <campello_gpu/descriptors/pipeline_layout_descriptor.hpp>
#include <campello_gpu/descriptors/compute_pipeline_descriptor.hpp>
#include <campello_gpu/descriptors/render_pipeline_descriptor.hpp>
#include <campello_gpu/descriptors/begin_render_pass_descriptor.hpp>
#include <emscripten.h>
#include <webgpu/webgpu.h>
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <vector>

using namespace systems::leal::campello_gpu;

static int g_failures = 0;

static void check(bool ok, const char* what) {
    printf("%s %s\n", ok ? "PASS" : "FAIL", what);
    if (!ok) g_failures++;
}

// getGPUExecutionTime() is 0 until the GPU is done: wait for it as an app would.
static uint64_t gpuTime(const std::shared_ptr<Device>& device, const std::shared_ptr<CommandBuffer>& cmd) {
    static uint64_t ns;
    static bool done;
    ns = 0;
    done = false;
    cmd->getGPUExecutionTimeAsync([](uint64_t t) { ns = t; done = true; });
    for (int i = 0; i < 5000 && !done; i++) {
        device->processEvents();
        emscripten_sleep(1);
    }
    return ns;
}

static const char* kDoubleWGSL = R"(
@group(0) @binding(0) var<storage, read_write> data: array<f32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3u) {
    if (id.x < arrayLength(&data)) { data[id.x] = data[id.x] * 2.0; }
}
)";

// Full-screen triangle filled with opaque red.
static const char* kFullscreenWGSL = R"(
@vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f {
    var p = array<vec2f, 3>(vec2f(-1.0, -1.0), vec2f(3.0, -1.0), vec2f(-1.0, 3.0));
    return vec4f(p[i], 0.5, 1.0);
}
@fragment fn fs() -> @location(0) vec4f { return vec4f(1.0, 0.0, 0.0, 1.0); }
)";

static std::shared_ptr<RenderPipeline> fullscreenPipeline(std::shared_ptr<Device> device,
                                                          PixelFormat colorFormat,
                                                          uint32_t samples, bool withDepth) {
    auto module = device->createShaderModule(kFullscreenWGSL);
    RenderPipelineDescriptor desc{};
    desc.vertex.module = module;
    desc.vertex.entryPoint = "vs";
    desc.fragment = FragmentDescriptor{};
    desc.fragment->module = module;
    desc.fragment->entryPoint = "fs";
    desc.fragment->targets = { ColorState{ colorFormat, ColorWrite::all, std::nullopt } };
    desc.topology = PrimitiveTopology::triangleList;
    desc.cullMode = CullMode::none;
    desc.frontFace = FrontFace::ccw;
    desc.sampleCount = samples;
    if (withDepth) {
        DepthStencilDescriptor ds{};
        ds.format = PixelFormat::depth32float;
        ds.depthWriteEnabled = true;
        ds.depthCompare = CompareOp::less;
        desc.depthStencil = ds;
    }
    return device->createRenderPipeline(desc);
}

static bool centerIsRed(std::shared_ptr<Texture> tex, uint32_t w, uint32_t h) {
    std::vector<uint8_t> px(w * h * 4);
    if (!tex->download(0, 0, px.data(), px.size())) return false;
    const uint8_t* c = &px[((h / 2) * w + w / 2) * 4];
    return c[0] == 255 && c[1] == 0 && c[2] == 0 && c[3] == 255;
}

// ---------------------------------------------------------------------------

static void testCompute(std::shared_ptr<Device> device) {
    const uint32_t n = 256;
    std::vector<float> input(n), output(n, 0.0f);
    for (uint32_t i = 0; i < n; i++) input[i] = float(i);

    // Storage usage only: upload()/download() rely on the copy usages the
    // backend adds implicitly.
    auto buffer = device->createBuffer(n * sizeof(float), BufferUsage::storage, input.data());
    check(buffer != nullptr, "compute: storage buffer created");

    EntryObject entry{};
    entry.binding = 0;
    entry.visibility = ShaderStage::compute;
    entry.type = EntryObjectType::buffer;
    entry.data.buffer.type = EntryObjectBufferType::storage;
    BindGroupLayoutDescriptor bglDesc{};
    bglDesc.entries = { entry };
    auto bgl = device->createBindGroupLayout(bglDesc);

    PipelineLayoutDescriptor plDesc{};
    plDesc.bindGroupLayouts = { bgl };

    ComputePipelineDescriptor cpDesc{};
    cpDesc.compute.module = device->createShaderModule(kDoubleWGSL);
    cpDesc.compute.entryPoint = "main";
    cpDesc.layout = device->createPipelineLayout(plDesc);
    auto pipeline = device->createComputePipeline(cpDesc);
    check(pipeline != nullptr, "compute: pipeline created");

    BindGroupDescriptor bgDesc{};
    bgDesc.layout = bgl;
    bgDesc.entries = { { 0, BufferBinding{ buffer, 0, n * sizeof(float) } } };
    auto bindGroup = device->createBindGroup(bgDesc, false);

    auto encoder = device->createCommandEncoder();
    auto pass = encoder->beginComputePass();
    pass->setPipeline(pipeline);
    pass->setBindGroup(0, bindGroup, {}, 0, 0);
    pass->dispatchWorkgroups(n / 64, 1, 1);
    pass->end();
    auto cmd = encoder->finish();
    device->submit(cmd);

    check(buffer->download(0, n * sizeof(float), output.data()), "compute: download() succeeds");
    bool correct = true;
    for (uint32_t i = 0; i < n; i++) correct &= (output[i] == float(i) * 2.0f);
    check(correct, "compute: results doubled");

    // 0 when the adapter lacks "timestamp-query"; informational only.
    printf("INFO compute getGPUExecutionTime = %llu ns\n",
           (unsigned long long)gpuTime(device, cmd));
}

// Counts the page's createQuerySet() and GPUQuerySet.destroy() calls.
EM_JS(void, countQuerySets, (), {
    const counts = { created: 0, destroyed: 0 };
    globalThis.campelloQueryCounts = counts;
    const create = GPUDevice.prototype.createQuerySet;
    GPUDevice.prototype.createQuerySet = function(d) { counts.created++; return create.call(this, d); };
    const destroy = GPUQuerySet.prototype.destroy;
    GPUQuerySet.prototype.destroy = function() { counts.destroyed++; return destroy.call(this); };
});
EM_JS(int, querySetsCreated, (), { return globalThis.campelloQueryCounts.created; });
EM_JS(int, querySetsDestroyed, (), { return globalThis.campelloQueryCounts.destroyed; });

// The backend times every pass with its own timestamp queries. An app drawing
// each frame made a query set and two buffers a frame, only released: on the
// web their GPU memory waited for garbage collection, and at a high frame
// rate the browser's GPU process failed. They're pooled now: many timed
// command buffers make only a few query sets, and none piles up undestroyed.
static void testTimestampQueriesReused(std::shared_ptr<Device> device) {
    countQuerySets();  // the page's own calls, from here on

    const int kCommandBuffers = 40;
    uint64_t timedNs = 0;
    for (int i = 0; i < kCommandBuffers; i++) {
        auto encoder = device->createCommandEncoder();
        auto pass = encoder->beginComputePass();  // a timed pass, with no work
        pass->end();
        auto cmd = encoder->finish();
        device->submit(cmd);
        // Two in flight, as an app drawing frames has.
        if (i % 2 == 1) timedNs += gpuTime(device, cmd);
    }
    device->waitForIdle();

    const int created = querySetsCreated();
    const int destroyed = querySetsDestroyed();
    printf("INFO timestamp query sets for %d timed command buffers: %d created, %d destroyed\n",
           kCommandBuffers, created, destroyed);
    if (created == 0) {
        printf("INFO no \"timestamp-query\" feature: query reuse not checked\n");
        return;
    }
    check(created <= 4, "timestamp queries: query sets are reused across command buffers");
    (void)timedNs;
}

static void testTextures(std::shared_ptr<Device> device) {
    const uint32_t w = 64, h = 64;
    std::vector<uint8_t> pixels(w * h * 4), back(w * h * 4, 0);
    for (size_t i = 0; i < pixels.size(); i++) pixels[i] = uint8_t(i * 7);
    auto tex = device->createTexture(TextureType::tt2d, PixelFormat::rgba8unorm, w, h, 1, 1, 1,
                                     TextureUsage::textureBinding);
    check(tex && tex->upload(0, pixels.size(), pixels.data()), "texture: upload() succeeds");
    check(tex && tex->download(0, 0, back.data(), back.size()), "texture: download() succeeds");
    check(memcmp(pixels.data(), back.data(), pixels.size()) == 0, "texture: round-trip matches");

    // A multi-layer 2D texture needs a 2D-array default view.
    auto arr = device->createTexture(TextureType::tt2d, PixelFormat::rgba8unorm, 16, 16, 3, 1, 1,
                                     TextureUsage::textureBinding);
    check(arr != nullptr, "texture: 2D array texture created");
}

// Block-compressed uploads cover whole blocks: the 2x2 and 1x1 mips of a 4x4
// format are one block each, and WebGPU rejects a copy size that isn't a
// multiple of the block. Both upload paths, with no WebGPU errors:
// Texture::upload() (tightly packed mips) and copyBufferToTexture() (rows
// padded to 256 bytes, WebGPU's bytesPerRow alignment).
static void testCompressedUploads(std::shared_ptr<Device> device) {
    if (device->getFeatures().count(Feature::bcTextureCompression) == 0) {
        printf("INFO compressed uploads: no BC formats on this device, skipped\n");
        return;
    }
    const uint32_t size = 16, mips = 5;  // 16, 8, 4, 2, 1
    const auto usage = static_cast<TextureUsage>(static_cast<int>(TextureUsage::textureBinding) |
                                                 static_cast<int>(TextureUsage::copyDst) |
                                                 static_cast<int>(TextureUsage::copySrc));
    const uint64_t before = validationErrorCount();

    std::vector<uint8_t> packed;  // tightly packed blocks, mip after mip
    for (uint32_t m = 0, s = size; m < mips; m++, s = std::max(1u, s / 2)) {
        const uint32_t blocks = (s + 3) / 4;
        packed.resize(packed.size() + blocks * blocks * 16, uint8_t(m * 40 + 1));
    }
    auto uploaded = device->createTexture(TextureType::tt2d, PixelFormat::bc7_rgba_unorm, size, size, 1, mips, 1, usage);
    check(uploaded && uploaded->upload(0, packed.size(), packed.data()),
          "compressed: upload() of a mip chain down to 1x1 succeeds");

    auto copied = device->createTexture(TextureType::tt2d, PixelFormat::bc7_rgba_unorm, size, size, 1, mips, 1, usage);
    std::vector<uint64_t> offsets;
    std::vector<uint8_t> padded;
    for (uint32_t m = 0, s = size; m < mips; m++, s = std::max(1u, s / 2)) {
        const uint32_t blocks = (s + 3) / 4;
        offsets.push_back(padded.size());
        padded.resize(padded.size() + blocks * 256, uint8_t(m * 40 + 1));
    }
    auto staging = device->createBuffer(padded.size(), BufferUsage::copySrc, padded.data());
    auto encoder = device->createCommandEncoder();
    for (uint32_t m = 0; m < mips && copied && staging && encoder; m++) {
        encoder->copyBufferToTexture(staging, offsets[m], 256, copied, m, 0);
    }
    if (encoder) device->submit(encoder->finish());
    device->waitForIdle();
    for (int i = 0; i < 200 && validationErrorCount() == before; i++) emscripten_sleep(1);
    check(validationErrorCount() == before, "compressed: both upload paths without WebGPU errors");

    // Read back the 1x1 mip (one block) both ways: download() and
    // copyTextureToBuffer() copy it as a whole block too.
    std::vector<uint8_t> block(16, 0);
    check(uploaded && uploaded->download(mips - 1, 0, block.data(), block.size()) &&
              block == std::vector<uint8_t>(16, uint8_t((mips - 1) * 40 + 1)),
          "compressed: download() reads back the 1x1 mip");
    auto readback = device->createBuffer(256, static_cast<BufferUsage>(static_cast<int>(BufferUsage::copyDst) |
                                                                       static_cast<int>(BufferUsage::mapRead)));
    auto reader = device->createCommandEncoder();
    if (reader && copied && readback) {
        reader->copyTextureToBuffer(copied, mips - 1, 0, readback, 0, 256);
        device->submit(reader->finish());
    }
    std::fill(block.begin(), block.end(), 0);
    check(readback && readback->download(0, block.size(), block.data()) &&
              block == std::vector<uint8_t>(16, uint8_t((mips - 1) * 40 + 1)),
          "compressed: copyTextureToBuffer() reads back the 1x1 mip");
    device->waitForIdle();
    for (int i = 0; i < 200 && validationErrorCount() == before; i++) emscripten_sleep(1);
    check(validationErrorCount() == before, "compressed: readbacks without WebGPU errors");
}

static void testDepthPass(std::shared_ptr<Device> device) {
    const uint32_t w = 32, h = 32;
    auto color = device->createTexture(TextureType::tt2d, PixelFormat::rgba8unorm, w, h, 1, 1, 1,
                                       TextureUsage::renderTarget);
    auto depth = device->createTexture(TextureType::tt2d, PixelFormat::depth32float, w, h, 1, 1, 1,
                                       TextureUsage::renderTarget);
    auto pipeline = fullscreenPipeline(device, PixelFormat::rgba8unorm, 1, true);

    ColorAttachment ca{};
    ca.view = color->createView(PixelFormat::rgba8unorm);
    ca.loadOp = LoadOp::clear;
    ca.storeOp = StoreOp::store;
    DepthStencilAttachment dsa{};
    dsa.view = depth->createView(PixelFormat::depth32float);
    dsa.depthClearValue = 1.0f;
    dsa.depthLoadOp = LoadOp::clear;
    dsa.depthStoreOp = StoreOp::store;
    // depth32float has no stencil aspect: the backend must drop these.
    dsa.stencilLoadOp = LoadOp::clear;
    dsa.stencilStoreOp = StoreOp::store;
    BeginRenderPassDescriptor rp{};
    rp.colorAttachments = { ca };
    rp.depthStencilAttachment = dsa;

    auto encoder = device->createCommandEncoder();
    auto pass = encoder->beginRenderPass(rp);
    pass->setPipeline(pipeline);
    pass->draw(3, 1, 0, 0);
    pass->end();
    device->submit(encoder->finish());
    check(centerIsRed(color, w, h), "render: depth32float pass draws");
}

// Push constants are emulated with a dynamic-offset uniform buffer in the
// bind group after the app's (here group 0: the layout declares none).
static const char* kPushConstantWGSL = R"(
struct PushConstants { color: vec4f, depth: f32 };
@group(0) @binding(0) var<uniform> pc: PushConstants;
@vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f {
    var p = array<vec2f, 3>(vec2f(-1.0, -1.0), vec2f(3.0, -1.0), vec2f(-1.0, 3.0));
    return vec4f(p[i], pc.depth, 1.0);
}
@fragment fn fs() -> @location(0) vec4f { return pc.color; }
)";

// Records `draws` draws, one scissored column each, whose push-constant
// color encodes (draw index + seed); more draws than one chunk holds.
static std::shared_ptr<CommandBuffer> recordPushConstantDraws(
    std::shared_ptr<Device> device, std::shared_ptr<RenderPipeline> pipeline,
    std::shared_ptr<Texture> target, uint32_t w, uint32_t draws, uint32_t seed) {
    ColorAttachment ca{};
    ca.view = target->createView(PixelFormat::rgba8unorm);
    ca.loadOp = LoadOp::clear;
    ca.storeOp = StoreOp::store;
    BeginRenderPassDescriptor rp{};
    rp.colorAttachments = { ca };
    auto encoder = device->createCommandEncoder();
    auto pass = encoder->beginRenderPass(rp);
    pass->setPipeline(pipeline);
    for (uint32_t i = 0; i < draws; ++i) {
        uint32_t v = i + seed;
        float block[5] = { (v & 255) / 255.0f, ((v >> 8) & 255) / 255.0f, 0.0f, 1.0f, 0.5f };
        pass->setPushConstants(ShaderStage::fragment, 0, 16, block);
        pass->setPushConstants(ShaderStage::vertex, 16, 4, &block[4]);
        pass->setScissorRect(static_cast<float>(i % w), 0, 1, 1);
        pass->draw(3, 1, 0, 0);
    }
    pass->end();
    return encoder->finish();
}

static bool pushConstantColumnsMatch(std::shared_ptr<Texture> target, uint32_t w,
                                     uint32_t draws, uint32_t seed) {
    std::vector<uint8_t> px(w * 4);
    if (!target->download(0, 0, px.data(), px.size())) return false;
    for (uint32_t c = 0; c < w; ++c) {
        uint32_t last = c + ((draws - 1 - c) / w) * w;  // last draw into column c
        uint32_t v = last + seed;
        if (px[c * 4] != (v & 255) || px[c * 4 + 1] != ((v >> 8) & 255)) {
            printf("INFO column %u: got (%u,%u) expected (%u,%u)\n", c, px[c * 4], px[c * 4 + 1],
                   v & 255, (v >> 8) & 255);
            return false;
        }
    }
    return true;
}

static void testPushConstants(std::shared_ptr<Device> device) {
    const uint32_t w = 64, draws = 1500;
    auto module = device->createShaderModule(kPushConstantWGSL);
    PipelineLayoutDescriptor layoutDesc{};
    layoutDesc.pushConstantRanges = {
        PushConstantRange{ ShaderStage::fragment, 0, 16 },
        PushConstantRange{ ShaderStage::vertex, 16, 4 },
    };
    auto layout = device->createPipelineLayout(layoutDesc);
    check(layout != nullptr, "push constants: layout with ranges created");

    RenderPipelineDescriptor desc{};
    desc.layout = layout;
    desc.vertex.module = module;
    desc.vertex.entryPoint = "vs";
    desc.fragment = FragmentDescriptor{};
    desc.fragment->module = module;
    desc.fragment->entryPoint = "fs";
    desc.fragment->targets = { ColorState{ PixelFormat::rgba8unorm, ColorWrite::all, std::nullopt } };
    desc.topology = PrimitiveTopology::triangleList;
    desc.cullMode = CullMode::none;
    desc.frontFace = FrontFace::ccw;
    auto pipeline = device->createRenderPipeline(desc);
    check(pipeline != nullptr, "push constants: pipeline created");
    if (!pipeline) return;

    auto a = device->createTexture(TextureType::tt2d, PixelFormat::rgba8unorm, w, 1, 1, 1, 1,
                                   TextureUsage::renderTarget);
    auto b = device->createTexture(TextureType::tt2d, PixelFormat::rgba8unorm, w, 1, 1, 1, 1,
                                   TextureUsage::renderTarget);
    // Both recorded before either is submitted: they share the chunk buffers,
    // which are filled at submit time.
    auto cbA = recordPushConstantDraws(device, pipeline, a, w, draws, 0);
    auto cbB = recordPushConstantDraws(device, pipeline, b, w, draws, 7000);
    device->submit(cbB);
    device->submit(cbA);
    check(pushConstantColumnsMatch(a, w, draws, 0), "push constants: per-draw values (first buffer)");
    check(pushConstantColumnsMatch(b, w, draws, 7000), "push constants: per-draw values (second buffer)");
}

// A map usage combined with a GPU usage (a host-visible hint on the native
// backends) must still create a working buffer.
static void testMappedVertexBuffer(std::shared_ptr<Device> device) {
    float data[4] = { 1.0f, 2.0f, 3.0f, 4.0f };
    auto usage = static_cast<BufferUsage>(static_cast<int>(BufferUsage::vertex) |
                                          static_cast<int>(BufferUsage::copyDst) |
                                          static_cast<int>(BufferUsage::mapWrite));
    uint32_t before = validationErrorCount();
    auto buffer = device->createBuffer(sizeof(data), usage, data);
    check(buffer != nullptr && validationErrorCount() == before,
          "buffer: vertex|mapWrite buffer created without errors");
    float update[4] = { 5.0f, 6.0f, 7.0f, 8.0f };
    float back[4] = {};
    check(buffer && buffer->upload(0, sizeof(update), update) &&
          buffer->download(0, sizeof(back), back) && memcmp(update, back, sizeof(back)) == 0,
          "buffer: vertex|mapWrite buffer round-trips");
}

static void testMsaa(std::shared_ptr<Device> device) {
    const uint32_t w = 32, h = 32;
    auto msaa = device->createTexture(TextureType::tt2d, PixelFormat::rgba8unorm, w, h, 1, 1, 4,
                                      TextureUsage::renderTarget);
    auto resolve = device->createTexture(TextureType::tt2d, PixelFormat::rgba8unorm, w, h, 1, 1, 1,
                                         TextureUsage::renderTarget);
    auto pipeline = fullscreenPipeline(device, PixelFormat::rgba8unorm, 4, false);
    check(pipeline != nullptr, "msaa: sampleCount=4 pipeline created");

    ColorAttachment ca{};
    ca.view = msaa->createView(PixelFormat::rgba8unorm);
    ca.resolveTarget = resolve->createView(PixelFormat::rgba8unorm);
    ca.loadOp = LoadOp::clear;
    ca.storeOp = StoreOp::discard;
    BeginRenderPassDescriptor rp{};
    rp.colorAttachments = { ca };

    auto encoder = device->createCommandEncoder();
    auto pass = encoder->beginRenderPass(rp);
    pass->setPipeline(pipeline);
    pass->draw(3, 1, 0, 0);
    pass->end();
    device->submit(encoder->finish());
    check(centerIsRed(resolve, w, h), "msaa: resolved image is red");
}

// Render pipelines compile asynchronously (createRenderPipelineAsync):
// creating them returns at once, setPipeline() waits for one that isn't
// ready, a pipeline that fails to compile skips its draws without breaking
// the pass, and destroying one still compiling is safe.
static void testAsyncPipelines(std::shared_ptr<Device> device) {
    const uint32_t w = 16, h = 16;
    std::vector<std::shared_ptr<RenderPipeline>> pipelines;
    for (int i = 0; i < 8; ++i) pipelines.push_back(fullscreenPipeline(device, PixelFormat::rgba8unorm, 1, false));
    bool allRed = true;
    for (auto& pipeline : pipelines) {
        auto target = device->createTexture(TextureType::tt2d, PixelFormat::rgba8unorm, w, h, 1, 1, 1,
                                            TextureUsage::renderTarget);
        ColorAttachment ca{};
        ca.view = target->createView(PixelFormat::rgba8unorm);
        ca.loadOp = LoadOp::clear;
        ca.storeOp = StoreOp::store;
        BeginRenderPassDescriptor rp{};
        rp.colorAttachments = { ca };
        auto encoder = device->createCommandEncoder();
        auto pass = encoder->beginRenderPass(rp);
        pass->setPipeline(pipeline);
        pass->draw(3, 1, 0, 0);
        pass->end();
        device->submit(encoder->finish());
        allRed = allRed && centerIsRed(target, w, h);
    }
    check(allRed, "async pipelines: 8 created up front all draw");

    // Destroyed while compiling: the completion callback releases it.
    fullscreenPipeline(device, PixelFormat::rgba8unorm, 1, false).reset();

    // A fragment entry point the module lacks: the pipeline fails to compile.
    uint64_t errorsBefore = validationErrorCount();
    auto module = device->createShaderModule(kFullscreenWGSL);
    RenderPipelineDescriptor desc{};
    desc.vertex.module = module;
    desc.vertex.entryPoint = "vs";
    desc.fragment = FragmentDescriptor{};
    desc.fragment->module = module;
    desc.fragment->entryPoint = "missing";
    desc.fragment->targets = { ColorState{ PixelFormat::rgba8unorm, ColorWrite::all, std::nullopt } };
    desc.topology = PrimitiveTopology::triangleList;
    desc.cullMode = CullMode::none;
    desc.frontFace = FrontFace::ccw;
    printf("INFO the next createRenderPipeline failure is expected\n");
    auto broken = device->createRenderPipeline(desc);
    check(broken != nullptr, "async pipelines: a failing pipeline is still returned");
    auto target = device->createTexture(TextureType::tt2d, PixelFormat::rgba8unorm, w, h, 1, 1, 1,
                                        TextureUsage::renderTarget);
    ColorAttachment ca{};
    ca.view = target->createView(PixelFormat::rgba8unorm);
    ca.loadOp = LoadOp::clear;
    ca.storeOp = StoreOp::store;
    ca.clearValue[0] = 0.0f; ca.clearValue[1] = 0.0f; ca.clearValue[2] = 1.0f; ca.clearValue[3] = 1.0f;
    BeginRenderPassDescriptor rp{};
    rp.colorAttachments = { ca };
    auto encoder = device->createCommandEncoder();
    auto pass = encoder->beginRenderPass(rp);
    if (broken) pass->setPipeline(broken);
    pass->draw(3, 1, 0, 0);
    pass->end();
    device->submit(encoder->finish());
    std::vector<uint8_t> px(w * h * 4);
    const bool read = target->download(0, 0, px.data(), px.size());
    const uint8_t* c = &px[((h / 2) * w + w / 2) * 4];
    check(read && c[0] == 0 && c[2] == 255, "async pipelines: draws with a failed pipeline are skipped");
    device->waitForIdle();
    for (int i = 0; i < 50; i++) emscripten_sleep(1);
    check(validationErrorCount() == errorsBefore, "async pipelines: a failed pipeline raises no WebGPU error");
}

static void testDownloadAsync(std::shared_ptr<Device> device) {
    static float src[4] = { 1, 2, 3, 4 };
    static float dst[4] = { 0, 0, 0, 0 };
    static bool done = false, ok = false;
    auto buffer = device->createBuffer(sizeof(src), BufferUsage::uniform, src);
    buffer->downloadAsync(0, sizeof(src), dst, [](bool success) { ok = success; done = true; });
    for (int i = 0; i < 5000 && !done; i++) {
        device->processEvents();
        emscripten_sleep(1);
    }
    check(done && ok && memcmp(src, dst, sizeof(src)) == 0, "buffer: downloadAsync() delivers data");
}

// Creates a 16x8 rgba8unorm texture in JavaScript on campello's own GPUDevice
// and imports it as a WGPUTexture handle (owned by the caller).
EM_JS(void*, createTextureInJavaScript, (void* devicePtr), {
    var device = Module.campelloGpu.getJsObject(devicePtr);
    var texture = device.createTexture({
        size: [16, 8],
        format: 'rgba8unorm',
        usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_SRC | GPUTextureUsage.COPY_DST,
    });
    return Module.campelloGpu.importTexture(texture);
});

static void testJavaScriptInterop(std::shared_ptr<Device> device) {
    void* devicePtr = device->getNativeWGPUDevice();
    check(devicePtr != nullptr, "interop: getNativeWGPUDevice()");

    void* handle = createTextureInJavaScript(devicePtr);
    auto tex = device->createTextureFromWGPUTexture(handle);
    wgpuTextureRelease(static_cast<WGPUTexture>(handle));  // tex keeps its own reference
    check(tex != nullptr, "interop: wrap a JavaScript GPUTexture");
    if (!tex) return;
    check(tex->getWidth() == 16 && tex->getHeight() == 8 && tex->getMipLevelCount() == 1 &&
          tex->getFormat() == PixelFormat::rgba8unorm && tex->getDimension() == TextureType::tt2d,
          "interop: wrapped texture reports the JavaScript texture's shape");

    std::vector<uint8_t> pixels(16 * 8 * 4), back(pixels.size(), 0);
    for (size_t i = 0; i < pixels.size(); i++) pixels[i] = uint8_t(i * 3 + 1);
    check(tex->upload(0, pixels.size(), pixels.data()) &&
          tex->download(0, 0, back.data(), back.size()) && pixels == back,
          "interop: upload/download through the wrapped texture");
}

static void testMemoryInfo(std::shared_ptr<Device> device) {
    auto before = device->getMemoryInfo().currentAllocatedSize;
    auto buffer = device->createBuffer(1 << 20, BufferUsage::storage);
    auto after = device->getMemoryInfo().currentAllocatedSize;
    check(after >= before + (1 << 20), "memory: getMemoryInfo() tracks allocations");
    auto stats = device->getResourceMemoryStats();
    check(stats.totalTrackedBytes >= stats.bufferBytes + stats.textureBytes && stats.totalTrackedBytes > 0,
          "memory: totalTrackedBytes is filled in");
}

static void renderToCanvas(std::shared_ptr<Device> device, std::shared_ptr<RenderPipeline> pipeline) {
    auto view = device->getSwapchainTextureView();
    if (!view) return;
    ColorAttachment ca{};
    ca.view = view;
    ca.loadOp = LoadOp::clear;
    ca.storeOp = StoreOp::store;
    BeginRenderPassDescriptor rp{};
    rp.colorAttachments = { ca };
    auto encoder = device->createCommandEncoder();
    auto pass = encoder->beginRenderPass(rp);
    pass->setPipeline(pipeline);
    pass->draw(3, 1, 0, 0);
    pass->end();
    device->submit(encoder->finish());
}

static void testCanvas(std::shared_ptr<Adapter> adapter) {
    EM_ASM({
        var c = document.getElementById('canvas');
        c.width = 320; c.height = 240;
    });
    auto device = Device::createDevice(adapter, const_cast<char*>("#canvas"));
    check(device != nullptr, "canvas: device with a canvas surface created");
    if (!device) return;

    PixelFormat format = device->getSwapchainPixelFormat();
    check(format == PixelFormat::bgra8unorm || format == PixelFormat::rgba8unorm,
          "canvas: swapchain uses the preferred canvas format");

    auto pipeline = fullscreenPipeline(device, format, 1, false);
    check(device->getSwapchainTextureView() != nullptr, "canvas: swapchain view available");
    renderToCanvas(device, pipeline);

    // The surface must follow a canvas resize without errors.
    EM_ASM({
        var c = document.getElementById('canvas');
        c.width = 200; c.height = 100;
    });
    check(device->getSwapchainTextureView() != nullptr, "canvas: swapchain view after resize");
    renderToCanvas(device, pipeline);
    device->waitForIdle();
}

int main() {
    auto adapters = Device::getAdapters();
    check(adapters.size() == 1, "getAdapters() returns the browser adapter");
    if (adapters.empty()) {
        printf("CAMPELLO_WEBGPU_TESTS_DONE failures=%d\n", g_failures);
        return 1;
    }

    auto device = Device::createDevice(adapters[0], nullptr);  // headless
    check(device != nullptr, "createDevice() without a canvas");
    if (!device) {
        printf("CAMPELLO_WEBGPU_TESTS_DONE failures=%d\n", g_failures);
        return 1;
    }
    printf("INFO device: %s\n", device->getName().c_str());

    auto features = device->getFeatures();
    printf("INFO features: fp16=%d subgroups=%d bc=%d etc2=%d astc=%d\n",
           (int)features.count(Feature::fp16), (int)features.count(Feature::subgroupOperations),
           (int)features.count(Feature::bcTextureCompression),
           (int)features.count(Feature::etc2TextureCompression),
           (int)features.count(Feature::astcTextureCompression));
    check(adapters[0]->getFeatures() == features, "adapter and device report the same features");
    check(features.count(Feature::raytracing) == 0 && features.count(Feature::cooperativeMatrix) == 0,
          "unsupported features are not reported");

    resetValidationErrorCount();
    testCompute(device);
    testTimestampQueriesReused(device);
    testTextures(device);
    testCompressedUploads(device);
    testDepthPass(device);
    testMsaa(device);
    testPushConstants(device);
    testMappedVertexBuffer(device);
    testAsyncPipelines(device);
    testDownloadAsync(device);
    testJavaScriptInterop(device);
    testMemoryInfo(device);
    testCanvas(adapters[0]);

    device->waitForIdle();
    auto stats = device->getPassPerformanceStats();
    printf("INFO pass stats: render=%llu ns (%u samples), compute=%llu ns (%u samples)\n",
           (unsigned long long)stats.renderPassTimeNs, stats.renderPassSampleCount,
           (unsigned long long)stats.computePassTimeNs, stats.computePassSampleCount);

    check(validationErrorCount() == 0, "no WebGPU errors during the tests");

    // A zero-sized texture is invalid: the uncaptured-error callback must count it.
    uint64_t before = validationErrorCount();
    printf("INFO the next WebGPU error is expected\n");
    device->createTexture(TextureType::tt2d, PixelFormat::rgba8unorm, 0, 0, 1, 1, 1,
                          TextureUsage::textureBinding);
    device->waitForIdle();
    for (int i = 0; i < 1000 && validationErrorCount() == before; i++) emscripten_sleep(1);
    check(validationErrorCount() > before, "validationErrorCount() counts a deliberate error");

    printf("CAMPELLO_WEBGPU_TESTS_DONE failures=%d\n", g_failures);
    return 0;
}
