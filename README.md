# campello_gpu

A cross-platform GPU abstraction library (C++20) with a WebGPU-inspired API. Provides a unified interface over Metal, Vulkan, DirectX 12 and WebGPU for rendering, compute and raytracing workloads.

## 🚀 Part of the Campello Engine

This project is a module within the **Campello** ecosystem.

👉 Main repository: https://github.com/rusoleal/campello

Campello is a modular, composable game engine built as a collection of independent libraries.
Each module is designed to work standalone, but integrates seamlessly into the engine runtime.

## Platforms

| OS | Engine | Status |
|----|--------|--------|
| android | Vulkan 1.x | Production ready |
| android | OpenGL | Frozen |
| linux | Vulkan 1.x | Production ready |
| linux | OpenGL | Frozen |
| macos/ios | Metal | Production ready |
| macos/ios | OpenGL | Frozen |
| macos/ios | Vulkan 1.x | Not started |
| windows | DirectX 12 | Production ready |
| windows | DirectX 11 | Frozen |
| windows | OpenGL | Frozen |
| windows | Vulkan 1.x | Not started |
| web (WASM) | WebGPU (Emscripten) | Beta — browser-tested in CI |

## Requirements

- CMake 3.22.1+
- C++20 compiler
- Platform SDK: Metal (macOS/iOS), Vulkan (Android / Linux), DirectX 12 (Windows),
  Emscripten 4.0.10+ (web / WebGPU)

## Build

```bash
cmake -B build
make -C build
```

CMake automatically selects the backend based on the target platform (`android.cmake`, `macos.cmake`, `windows.cmake`, `linux.cmake`, etc.).

### Linux

```bash
# Install dependencies (Ubuntu/Debian)
sudo apt-get install libvulkan-dev

# Build the library
cmake -B build
cmake --build build

# Build with tests and examples
cmake -B build -DBUILD_TESTS=ON -DBUILD_EXAMPLES=ON
cmake --build build

# Run tests
ctest --test-dir build --output-on-failure
```

Linux/Vulkan supports both windowed (X11/Wayland) and headless contexts. The surface
extension is optional; passing `nullptr` to `createDefaultDevice()` creates a headless
device. Verified on Mesa Intel Vulkan drivers.

### Web (Emscripten / WebGPU)

Requires **Emscripten 4.0.10 or later**. The backend uses Dawn's `emdawnwebgpu` port; the
library target passes `--use-port=emdawnwebgpu` and `-sASYNCIFY` on to anything that links it,
so your own target needs no extra WebGPU flags.

```bash
# Build the library and the examples (examples/wasm: triangle + compute)
emcmake cmake -B build -DCMAKE_BUILD_TYPE=Release -DBUILD_EXAMPLES=ON
cmake --build build

# Serve and open an example (WebGPU needs http://localhost or https)
python3 -m http.server -d build/examples/wasm 8080
# then open http://localhost:8080/campello_wasm_example.html

# Build and run the tests (Node 22+ and Chrome required)
emcmake cmake -B build -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTS=ON -DBUILD_INTEGRATION_TESTS=ON
cmake --build build
ctest --test-dir build --output-on-failure
```

`BUILD_TESTS=ON` builds the universal (no-GPU) tests, which run under Node.
`BUILD_INTEGRATION_TESTS=ON` adds the GPU tests, run in headless Chrome via
`tests/webgpu/run_in_browser.mjs`: the same GoogleTest suite the native backends run
(`tests/platform/`), plus web-specific checks in `tests/webgpu/webgpu_browser_test.cpp`. Set
`CHROME_PATH` if Chrome isn't found; on a machine without a GPU, set `CHROME_FLAGS` as the WASM job
in `.github/workflows/ci.yml` does.

**ASYNCIFY or JSPI.** Blocking calls yield to the browser through ASYNCIFY by default, which works
in every WebGPU browser. `-DCAMPELLO_GPU_WASM_JSPI=ON` uses JavaScript Promise Integration instead:
about half the wasm size and faster, but it needs a browser with JSPI (Chrome/Edge 137+), and
blocking calls must run under `main()` rather than inside a plain JavaScript callback.

## Integration

### find_package (installed library)

```bash
cmake -B build -DCMAKE_INSTALL_PREFIX=/usr/local
cmake --install build
```

```cmake
find_package(campello_gpu REQUIRED)
target_link_libraries(your_target PRIVATE campello_gpu::campello_gpu)
```

### FetchContent

```cmake
include(FetchContent)
FetchContent_Declare(
    campello_gpu
    GIT_REPOSITORY https://github.com/rusoleal/campello_gpu.git
    GIT_TAG        main
)
FetchContent_MakeAvailable(campello_gpu)

target_link_libraries(your_target PRIVATE campello_gpu::campello_gpu)
```

## Usage

All types are in the `systems::leal::campello_gpu` namespace.

```cpp
#include <campello_gpu/device.hpp>

using namespace systems::leal::campello_gpu;

// Create a device (pd is the platform window/surface handle)
auto device = Device::createDefaultDevice(pd);

// Or enumerate adapters and pick one
auto adapters = Device::getAdapters();
auto device = Device::createDevice(adapters[0], pd);

// Query device info
std::string name = device->getName();
std::set<Feature> features = device->getFeatures();
std::string version = Device::getEngineVersion();
```

#### Linux (X11 / Wayland)

```cpp
#include <campello_gpu/platform/linux_surface.hpp>

// X11
LinuxSurfaceInfo surfaceInfo{};
surfaceInfo.display = (void*)display;   // Display*
surfaceInfo.window  = (void*)window;    // Window (cast via uintptr_t)
surfaceInfo.api     = LinuxWindowApi::x11;
auto device = Device::createDefaultDevice(&surfaceInfo);

// Wayland
LinuxSurfaceInfo surfaceInfo{};
surfaceInfo.display = (void*)wl_display;
surfaceInfo.window  = (void*)wl_surface;
surfaceInfo.api     = LinuxWindowApi::wayland;
auto device = Device::createDefaultDevice(&surfaceInfo);
```

#### Web (WebGPU)

```cpp
// pd is a CSS selector for the target <canvas>; nullptr creates a headless
// device (offscreen rendering and compute only).
auto device = Device::createDefaultDevice(const_cast<char*>("#canvas"));

// The canvas format is chosen by the browser — build render pipelines with it.
PixelFormat format = device->getSwapchainPixelFormat();  // bgra8unorm or rgba8unorm

// Per frame: the swapchain follows the canvas size; the browser presents the
// frame when control returns to it (no explicit present call).
auto view = device->getSwapchainTextureView();
```

Notes for the web backend:

- Shaders are **WGSL** (`createShaderModule(const char*)`); the byte-buffer overload also takes
  WGSL text. SPIR-V, MSL and DXIL aren't accepted by browsers.
- Device creation, `Buffer::download()`, `Texture::download()`, `waitForIdle()` and
  the other blocking calls (see [Blocking and non-blocking calls](#blocking-and-non-blocking-calls))
  wait by yielding to the browser (ASYNCIFY).
- Ray tracing is emulated in compute shaders (`RayTracingTier::software`): acceleration
  structures, WGSL inline ray queries and ray tracing pipelines (recursion depth up to 4); see
  Ray Tracing below.
- Not available on WebGPU: cooperative matrix, push constants (`setPushConstants()` is
  a no-op), and `CommandEncoder::writeTimestamp()` (removed from the WebGPU spec — use
  `BeginRenderPassDescriptor::timestampWrites`).
- GPU timing (`getGPUExecutionTime()`, `getPassPerformanceStats()`) needs the browser to expose
  the `timestamp-query` feature; otherwise it reads 0.
- Invalid render/compute pipelines return `nullptr`, like the other backends (the backend waits
  for WebGPU's validation result), with the reason printed to stderr.
- `getMemoryInfo()` reports what this device allocated; the web exposes no device memory size or
  budget, so those fields are 0.

**JavaScript interop (web only).** Use textures created in JavaScript, for example from a video,
an image or another canvas, from C++:

```js
// JavaScript: devicePtr comes from device->getNativeWGPUDevice()
const gpuDevice = Module.campelloGpu.getJsObject(devicePtr);
const texture = gpuDevice.createTexture({ size: [w, h], format: 'rgba8unorm',
    usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST |
           GPUTextureUsage.RENDER_ATTACHMENT });
gpuDevice.queue.copyExternalImageToTexture({ source: video }, { texture }, [w, h]);
const handle = Module.campelloGpu.importTexture(texture);   // pass to C++
```

```cpp
auto texture = device->createTextureFromWGPUTexture(handle);  // reads size/format/usage
wgpuTextureRelease(static_cast<WGPUTexture>(handle));        // campello keeps its own reference
```

### Resource Creation

```cpp
// Buffers
auto buffer = device->createBuffer(size, BufferUsage::vertex | BufferUsage::copySrc);
auto buffer = device->createBuffer(size, BufferUsage::uniform, data);

// Readback buffer (GPU → CPU)
auto readbackBuffer = device->createBuffer(size, BufferUsage::copyDst | BufferUsage::mapRead);

// Textures
auto texture = device->createTexture(TextureType::_2D, PixelFormat::RGBA8Unorm,
                                     width, height, 1, mipLevels, 1,
                                     TextureUsage::textureBinding | TextureUsage::renderTarget);

// Shaders (compiled bytecode/binary)
auto shader = device->createShaderModule(buffer, size);
```

### Pipelines & Binding

```cpp
// Layout describes shader resource binding points
auto bindGroupLayout = device->createBindGroupLayout(bindGroupLayoutDescriptor);
auto pipelineLayout  = device->createPipelineLayout(pipelineLayoutDescriptor);

// Render pipeline
auto pipeline = device->createRenderPipeline(renderPipelineDescriptor);

// Compute pipeline
auto pipeline = device->createComputePipeline(computePipelineDescriptor);

// Bind concrete resources to a layout
auto bindGroup = device->createBindGroup(bindGroupDescriptor);
```

### Command Recording & Submission

```cpp
auto encoder = device->createCommandEncoder();

// Render pass
auto renderPass = encoder->beginRenderPass(beginRenderPassDescriptor);
renderPass->setPipeline(pipeline);
renderPass->setVertexBuffer(0, vertexBuffer, 0);
renderPass->setBindGroup(0, bindGroup, {});
renderPass->draw(vertexCount, instanceCount, 0, 0);
renderPass->end();

// Compute pass
auto computePass = encoder->beginComputePass();
computePass->setPipeline(computePipeline);
computePass->setBindGroup(0, bindGroup, {});
computePass->dispatchWorkgroups(x, y, z);
computePass->end();

auto commandBuffer = encoder->finish();
device->submit(commandBuffer);
```

### Blocking and non-blocking calls

Every function is one or the other, and the same on every backend. The header comments say which.

| Blocking: may wait | For |
|---|---|
| `Device::createDevice()`, `createDefaultDevice()`, `getAdapters()` | the driver or the browser |
| `Device::createRenderPipeline()`, `createComputePipeline()`, `createRayTracingPipeline()`, `createTemporalUpscaler()` | the shader compiler: call them at load time |
| `Device::createCommandEncoder()` | the GPU, when too many submits are still running |
| `Device::createSurface()`, `Surface::acquireNextTexture()`, `Surface::waitForNextFrame()`, `Device::getSwapchainTextureView()`, `beginRenderPass()` on the device's own window | the display |
| `Buffer::download()`, `Texture::download()`, `Device::copyExternalImageToTexture()`, `Fence::wait()`, `Device::waitForIdle()`, destroying a `Device` or a `Surface` | the GPU |

**Everything else is non-blocking**, including `submit()`, `upload()`, `createBuffer()`, `createTexture()` and dropping any resource while the GPU uses it. Where a blocking call doesn't fit, use:

| Instead of | Use |
|---|---|
| `Buffer::download()`, `Texture::download()` | `downloadAsync()` |
| `Fence::wait()` | `Fence::isSignaled()` |
| `Device::createCommandEncoder()` | `tryCreateCommandEncoder()`: `nullptr` instead of waiting |
| `Device::copyExternalImageToTexture()` | `CommandEncoder::copyExternalImageToTexture()` |

**Uploading.** `upload()` is for data the next frame needs: whatever is submitted after it sees the new contents. Uploads are sent to the GPU together, ahead of the next `submit()`, so many small ones cost little. `uploadAsync()` is for data that arrives while the app runs, such as a sharper mip level or the meshes of the next street:

```cpp
texture->uploadAsync(mipLevel, arrayLayer, pixels, size, [=](bool ok) { /* now commands may use this mip level */ });
```

On a discrete GPU (Vulkan, Direct3D 12) it copies on the GPU's copy queue, beside the rendering, and no frame waits for it. Elsewhere it's `upload()`, and the callback comes with the next `processEvents()`. `CAMPELLO_GPU_COPY_QUEUE=0` in the environment turns the copy queue off, `=1` asks for one on an integrated GPU too. `campello_gpu_upload_bench` (built with the integration tests) measures what uploads cost a frame.

Results of the `...Async()` functions arrive in `Device::processEvents()`, on the thread that calls it, and nowhere else. **Without it the callbacks never run.** Call it once a frame:

```cpp
buffer->downloadAsync(0, size, data, [](bool ok) { /* ... */ });

// each frame
device->processEvents();
```

Several threads may each record with a command encoder of their own at the same time (the web has only one).

Debug builds of the library print a line when a call waits longer than 2 ms, with its name (at most one per second and function). `setSlowWaitReport()` changes the limit, turns it on in release builds, or calls your function instead; `blockingWaitCount()` counts the waits of the calling thread, for tests (`campello_gpu/wait_diagnostics.hpp`).

### Ray Tracing

`Device::getRayTracingCapabilities()` reports how ray tracing is implemented:

| `tier` | Meaning |
|---|---|
| `RayTracingTier::hardware` | The platform's native API: Vulkan KHR on Android/Linux, Metal on macOS/iOS, DXR on Windows. `Feature::raytracing` is reported exactly in this case. |
| `RayTracingTier::software` | Emulated in compute shaders (WebGPU): acceleration structures, inline ray queries from compute and fragment shaders, and ray tracing pipelines with `maxRecursionDepth` up to 4, at compute-shader speed. |
| `RayTracingTier::none` | No ray tracing; the ray tracing calls return `nullptr`. |

`pipelines` says whether `createRayTracingPipeline()` works, and `maxRecursionDepth` is the largest `RayTracingPipelineDescriptor::maxRecursionDepth` it accepts. `hardware` names the API, not the GPU: Metal also reports it on Macs without ray tracing units, where Metal runs traversal in shader code.

```cpp
#include <campello_gpu/acceleration_structure.hpp>
#include <campello_gpu/ray_tracing_pipeline.hpp>
#include <campello_gpu/ray_tracing_pass_encoder.hpp>
#include <campello_gpu/descriptors/bottom_level_acceleration_structure_descriptor.hpp>
#include <campello_gpu/descriptors/top_level_acceleration_structure_descriptor.hpp>
#include <campello_gpu/descriptors/ray_tracing_pipeline_descriptor.hpp>
#include <campello_gpu/constants/acceleration_structure_build_flag.hpp>
#include <campello_gpu/constants/acceleration_structure_geometry_type.hpp>

// Capability check
auto rt = device->getRayTracingCapabilities();
if (rt.tier == RayTracingTier::none || !rt.pipelines) return; // not supported

// 1. Vertex buffer for triangle geometry
auto vertexBuffer = device->createBuffer(sizeof(vertices),
    BufferUsage::accelerationStructureInput, vertices);

// 2. Bottom-level acceleration structure (BLAS)
AccelerationStructureGeometryDescriptor geoDesc{};
geoDesc.type         = AccelerationStructureGeometryType::triangles;
geoDesc.opaque       = true;
geoDesc.vertexBuffer = vertexBuffer;
geoDesc.vertexStride = sizeof(float) * 3;
geoDesc.vertexCount  = 3;

BottomLevelAccelerationStructureDescriptor blasDesc{};
blasDesc.geometries = { geoDesc };
blasDesc.buildFlags = AccelerationStructureBuildFlag::preferFastTrace;

auto blas   = device->createBottomLevelAccelerationStructure(blasDesc);
auto scratch = device->createBuffer(blas->getBuildScratchSize(), BufferUsage::storage);

auto encoder = device->createCommandEncoder();
encoder->buildAccelerationStructure(blas, blasDesc, scratch);
device->submit(encoder->finish());

// 3. Top-level acceleration structure (TLAS)
AccelerationStructureInstance instance{};
instance.blas = blas;
instance.mask = 0xFF;

TopLevelAccelerationStructureDescriptor tlasDesc{};
tlasDesc.instances  = { instance };
tlasDesc.buildFlags = AccelerationStructureBuildFlag::preferFastTrace;

auto tlas    = device->createTopLevelAccelerationStructure(tlasDesc);
auto scratch2 = device->createBuffer(tlas->getBuildScratchSize(), BufferUsage::storage);

encoder = device->createCommandEncoder();
encoder->buildAccelerationStructure(tlas, tlasDesc, scratch2);
device->submit(encoder->finish());

// 4. Ray tracing pipeline
RayTracingPipelineDescriptor rtDesc{};
rtDesc.rayGeneration = { shaderModule, "rayGenMain" };
rtDesc.layout        = pipelineLayout;
rtDesc.maxRecursionDepth = 1;

auto pipeline = device->createRayTracingPipeline(rtDesc);

// 5. Dispatch rays each frame
auto rtPass = encoder->beginRayTracingPass();
rtPass->setPipeline(pipeline);
rtPass->setBindGroup(0, bindGroup, {}, 0, 0);
rtPass->traceRays(width, height, 1);
rtPass->end();
device->submit(encoder->finish());
```

#### Compaction

Build with `AccelerationStructureBuildFlag::allowCompaction`, wait for the build, then copy into a structure sized by `getCompactedSize()`:

```cpp
desc.buildFlags = AccelerationStructureBuildFlag::allowCompaction;
auto blas = device->createBottomLevelAccelerationStructure(desc);
encoder->buildAccelerationStructure(blas, desc, scratch);
device->submit(encoder->finish());
device->waitForIdle();                       // getCompactedSize() is 0 until the build has run

auto compact = device->createCompactedAccelerationStructure(blas);
encoder = device->createCommandEncoder();
encoder->copyAccelerationStructure(blas, compact);   // compacts: `compact` came from createCompacted...()
device->submit(encoder->finish());
blas.reset();                                // use `compact` from now on
```

A copy into any other structure is a plain clone. On WebGPU, compaction quantizes the BVH nodes and drops the refit data (about 20% smaller), unless the structure was built with `allowUpdate`, which keeps it updatable at full size.

#### Software ray tracing (WebGPU)

On the web, acceleration structures are built on the GPU in compute shaders (an LBVH), and WGSL traces through them with an inline ray query. Declare the acceleration structure with the pseudo-type `campello_acceleration_structure`, bind a TLAS or a BLAS to it like on the other backends (an `EntryObjectType::accelerationStructure` layout entry), and call `campello_traceRay` (closest hit) or `campello_traceRayAny` (any hit, for shadow rays) from a compute or fragment shader:

```wgsl
@group(0) @binding(0) var scene: campello_acceleration_structure;

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) id: vec3u) {
  var ray: CampelloRay;
  ray.origin = vec3f(0.0, 0.0, -5.0);
  ray.direction = normalize(vec3f(vec2f(id.xy) / 256.0 - 0.5, 1.0));
  ray.tMin = 0.001;
  ray.tMax = 1e30;
  let hit = campello_traceRay(scene, ray, CAMPELLO_RAY_FLAG_NONE, 0xFFu);
  if (hit.kind == CAMPELLO_HIT_TRIANGLE) {
    // hit.t, hit.barycentrics, hit.frontFace, hit.primitiveIndex, hit.geometryIndex,
    // hit.instanceIndex, hit.instanceId, hit.hitGroupOffset, hit.objectToWorld, hit.worldToObject
  }
}
```

- Ray flags mirror DXR / Vulkan (`CAMPELLO_RAY_FLAG_OPAQUE`, `_TERMINATE_ON_FIRST_HIT`, `_CULL_BACK_FACING_TRIANGLES`, `_SKIP_AABBS`, …); front facing is clockwise as seen from the ray origin, as on DXR and Metal. Non-opaque geometry is accepted like opaque geometry (there are no any-hit shaders for inline queries), and procedural boxes are hit at their entry distance.
- Geometry buffers need `BufferUsage::accelerationStructureInput` (a storage buffer here), 4-byte aligned offsets and strides, and float positions.
- Acceleration structures live in heap pages of 256 MiB by default, and a TLAS must be in the same page as all its BLASes. For a larger scene, call `Device::setAccelerationStructureHeapHint(bytes)` before creating its acceleration structures (up to the device's largest storage buffer binding).
- On WebGPU, binding 999 of a bind group with acceleration structures is reserved (it holds their roots).
- `updateAccelerationStructure()` refits from the inputs of the structure's latest build: same topology, new positions or transforms.
- `AccelerationStructureBuildFlag::preferFastTrace` adds a treelet-restructuring pass (Karras & Aila 2013): about 10% faster traces for a ~10x slower build. Use it for geometry built once; the default LBVH build suits per-frame rebuilds.
- Measured on an Intel UHD 630 in Chrome (1M primary rays): 20–46 Mrays/s and 7 ms to build 128k triangles (27 ms for 512k), against Metal's 26–88 Mrays/s and 47 ms (199 ms) on the same GPU and scenes.

Ray tracing pipelines are emulated too: every stage is a plain WGSL function, in one or several shader modules, and `createRayTracingPipeline()` stitches them into a compute shader. Declarations that several modules share (bindings, the payload, structs) must be identical; same-named declarations that differ are kept apart per module. The module declares its payload type, and stages have these signatures:

```wgsl
alias CampelloPayload = MyPayload;

fn rayGen() {
  let id = campello_launchId();      // and campello_launchSize()
  var payload: MyPayload;
  campello_traceRayPipeline(scene, ray, CAMPELLO_RAY_FLAG_NONE, 0xFFu,
                            0u /* sbtOffset */, 1u /* sbtStride */, 0u /* missIndex */, &payload);
}
fn miss(payload: ptr<function, CampelloPayload>, ray: CampelloRay) { ... }
fn closestHit(payload: ptr<function, CampelloPayload>, ray: CampelloRay, hit: CampelloHit) { ... }
fn anyHit(payload: ptr<function, CampelloPayload>, ray: CampelloRay, hit: CampelloHit) -> u32 {
  return CAMPELLO_ACCEPT;            // or CAMPELLO_IGNORE, CAMPELLO_ACCEPT_AND_END
}
fn intersect(ray: CampelloRay, prim: CampelloProcedural) -> CampelloIntersection { ... }
```

- The hit group is `instance.hitGroupOffset + sbtStride * geometryIndex + sbtOffset`, as on DXR; an index without a closest-hit (or past the end) leaves the payload untouched, without an any-hit accepts, and without an intersection function hits the box at its entry distance. Any-hit runs only for non-opaque geometry; intersection functions get the ray in object space.
- Closest-hit and miss functions may trace when the pipeline's `maxRecursionDepth` allows (up to 4): recursion is unrolled by cloning the tracing functions per level, and a trace past the depth returns at once, leaving the payload as it is. Any-hit and intersection functions may not trace, and a pipeline of depth 1 whose closest-hit or miss traces fails to create. Looping in ray generation is still the cheapest way to bounce.
- `traceRays(w, h, d)` runs ray generation once per launch index. The pipeline uses one bind group after the layout's groups for the launch size, so it can use at most `maxBindGroups − 1` groups.
- Shader modules that use `campello_traceRayPipeline`, `CampelloPayload` or the launch builtins are compiled only when a ray tracing pipeline is created from them.

### Video and camera frames (external images)

`copyExternalImageToTexture()` draws a platform image (a decoded video frame or a camera frame) into an RGBA texture without a CPU copy, converting YUV to RGB on the GPU. Decoding stays with the platform's media framework (AVFoundation / VideoToolbox, MediaCodec, WebCodecs); campello_gpu only takes the frame it hands out.

```cpp
#include <campello_gpu/external_image.hpp>

// target: a 2D texture with TextureUsage::renderTarget, rgba8unorm / bgra8unorm (or _srgb)
ExternalImage frame;
frame.type   = ExternalImageType::cvPixelBuffer;   // a CVPixelBufferRef from AVPlayerItemVideoOutput
frame.handle = pixelBuffer;

auto encoder = device->createCommandEncoder();
encoder->copyExternalImageToTexture(frame, target);  // recorded; draw with `target` after it
// ... render passes that sample `target` ...
device->submit(encoder->finish());
CVPixelBufferRelease(pixelBuffer);                     // fine right away: the GPU holds its own reference
```

| Platform | `ExternalImageType` | Source |
|---|---|---|
| macOS, iOS | `cvPixelBuffer` | IOSurface-backed `CVPixelBuffer` (`kCVPixelBufferMetalCompatibilityKey`): NV12 (`'420v'`, `'420f'`), 3-plane (`'y420'`, `'f420'`), `'BGRA'` |
| Android | `androidHardwareBuffer` | `AHardwareBuffer` with `GPU_SAMPLED_IMAGE` usage (camera, `MediaCodec` through `AImageReader`); vendor YUV formats through a sampler YCbCr conversion |
| Web | `webImageSource` | `Module.campelloGpu.importExternalImage(source)` of a `VideoFrame`, `<video>`, `ImageBitmap` or canvas; the browser converts |
| Windows, Linux | — | planned (`d3dSharedHandle` / `d3d12Resource`, `dmaBuf`); `supportsExternalImage()` is false |

- `ExternalImage::matrix` / `range` override the image's color metadata (BT.601 / BT.709, full / limited); without metadata, BT.709 from 720 lines up, BT.601 below, limited range. The web ignores them: the browser converts from the frame's own color space.
- `ExternalImageCopyOptions::uvTransform` maps target uv to source uv (row-major 2×3): crop, scale, rotation, mirroring.
- `Device::copyExternalImageToTexture()` does the same synchronously (submits and waits), from any thread; `copyAHardwareBufferToTexture()` remains, as an Android wrapper of it.
- Android: `ExternalImage::acquireFenceFd` takes the producer's sync_file fence (waited on, then closed).

### GPU → CPU Readback

Copy texture data to a buffer and read it on the CPU:

```cpp
// Create a readback buffer
auto readbackBuffer = device->createBuffer(
    textureSize, 
    BufferUsage::copyDst | BufferUsage::mapRead);

// Copy texture to buffer
auto encoder = device->createCommandEncoder();
encoder->copyTextureToBuffer(texture, mipLevel, arrayLayer,
                              readbackBuffer, offset, bytesPerRow);
device->submit(encoder->finish());

// Read data on CPU
std::vector<uint8_t> data(textureSize);
readbackBuffer->download(0, textureSize, data.data());
```

`download()` waits for the GPU; `downloadAsync()` takes a callback instead (see [Blocking and non-blocking calls](#blocking-and-non-blocking-calls)).

Or use the convenience method for synchronous texture readback:

```cpp
// One-liner: creates temp buffer, submits command, waits, copies data
std::vector<uint8_t> pixels(width * height * 4);
texture->download(mipLevel, arrayLayer, pixels.data(), pixels.size());
```


### Observability & Metrics

Comprehensive profiling and memory monitoring across all backends:

```cpp
#include <campello_gpu/metrics.hpp>

// --- Resource counters (Phase 1) ---
ResourceCounters counters = device->getResourceCounters();
std::cout << "Buffers: " << counters.bufferCount << "\n";
std::cout << "Textures: " << counters.textureCount << "\n";
std::cout << "Render pipelines: " << counters.renderPipelineCount << "\n";

CommandStats stats = device->getCommandStats();
std::cout << "Draw calls: " << stats.drawCalls << "\n";
std::cout << "Compute dispatches: " << stats.dispatchCalls << "\n";

// Complete snapshot
Metrics m = device->getMetrics();

// --- Memory tracking (Phase 2) ---
ResourceMemoryStats mem = device->getResourceMemoryStats();
std::cout << "GPU memory used: " << mem.totalTrackedBytes / (1024*1024) << " MB\n";
std::cout << "  Buffers: " << mem.bufferBytes / (1024*1024) << " MB\n";
std::cout << "  Textures: " << mem.textureBytes / (1024*1024) << " MB\n";
std::cout << "Peak memory: " << mem.peakTotalBytes / (1024*1024) << " MB\n";

// Reset peak tracking for a new measurement period
device->resetPeakMemoryStats();

// --- GPU timing (Phase 3) ---
auto encoder = device->createCommandEncoder();
// ... record commands ...
auto cmdBuffer = encoder->finish();
device->submit(cmdBuffer);

// Get actual GPU execution time (nanoseconds), once the GPU is done
cmdBuffer->getGPUExecutionTimeAsync([](uint64_t gpuTimeNs) {
    std::cout << "GPU time: " << (gpuTimeNs / 1e6) << " ms\n";
});
device->processEvents();  // each frame: calls back when it's known

// Accumulated pass performance stats
PassPerformanceStats perf = device->getPassPerformanceStats();
std::cout << "Render pass GPU time: " << perf.renderPassTimeNs / 1e6 << " ms\n";

// --- Memory pressure management ---
// Configure budget thresholds
MemoryBudget budget;
budget.warningThresholdPercent = 75;   // 75% of available memory
budget.criticalThresholdPercent = 90;  // 90% of available memory
device->setMemoryBudget(budget);

// Register callback for pressure changes
device->setMemoryPressureCallback([](MemoryPressureLevel level, const ResourceMemoryStats& stats) {
    switch (level) {
        case MemoryPressureLevel::Warning:
            std::cerr << "Memory warning: " << stats.totalTrackedBytes / (1024*1024) << " MB\n";
            break;
        case MemoryPressureLevel::Critical:
            std::cerr << "Memory critical! Consider freeing resources\n";
            break;
        default:
            break;
    }
});

// Check current pressure level
MemoryPressureLevel level = device->checkMemoryPressure();
```
