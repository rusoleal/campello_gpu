# Changelog

All notable changes to campello_gpu are documented here.

## [Unreleased]

## [1.2.1] - 2027-01-02

### Fixed
- **Vulkan: work that the driver stopped counted as done.** Android's drivers stop work that keeps the GPU for about two seconds. On Adreno its fence is signaled as if it had finished, and `Fence::didFail()` was false; only the next submission failed, and not even that was told to its fence, whose `wait()` returned false. Now `didFail()` is true for both, and for the device's other fences from then on.
- **Vulkan: the dispatches of a compute pass weren't ordered**, so one could read a buffer before the one that fills it had finished. Each now waits for those before it, as on Metal and the web.

## [1.2.0] - 2026-12-30

**Not run on a discrete GPU yet:** the copy queue and Direct3D 12's use of video memory were only forced on in tests on integrated GPUs, and Vulkan's hand-over between queue families hasn't run at all. If `uploadAsync()` misbehaves on one, `CAMPELLO_GPU_COPY_QUEUE=0` turns the copy queue off.

### Added
- **`Texture::upload(mipLevel, arrayLayer, data, length)`** writes one mip level of one array layer or cube face, on every backend.
- **`Texture::uploadAsync()` and `Buffer::uploadAsync()`**, for streaming. On a discrete GPU with Vulkan or Direct3D 12 they copy on its copy queue, beside the rendering; the callback, in `Device::processEvents()`, says when commands may use the data. Elsewhere they are `upload()` plus the callback. `CAMPELLO_GPU_COPY_QUEUE=0` / `=1` turns the copy queue off / on.
- `campello_gpu_upload_bench` (built with the integration tests): what uploads cost a frame.

### Changed
- **Uploads go to the GPU together**, ahead of the next `submit()`, `processEvents()` or download (Vulkan, Metal, Direct3D 12). Each was a submission of its own. On a Galaxy Tab S7 FE (Adreno 642L), 32 textures of 64x64 in a frame cost it 0.15 ms instead of 2.5, and their thread 1.3 ms instead of 6.8. On Direct3D 12 (Intel Iris 550), 16 textures of 256x256 cost a frame 0.9 ms instead of 24-31. Large ones cost what they did: that's the copy. Work you submit to `getNativeQueueHandle()` yourself: call that function again after uploading, it sends them.
- `Texture::upload(offset, length, data)` takes a mip chain on Direct3D 12 and Metal too (they read mip level 0 only), and returns false when `length` is less than mip level 0. On the web it no longer writes the other layers of an array texture; they have the new overload.
- Direct3D 12, discrete GPUs: vertex, index and indirect buffers live in the GPU's own memory, not in an upload heap that it reads over PCIe. `CAMPELLO_GPU_D3D12_DISCRETE=1` makes an integrated GPU do the same, for tests.

### Fixed
- Direct3D 12: `Texture::upload()` of block-compressed formats wrote past its staging memory.
- Direct3D 12: copying into `copyDst` buffers that aren't storage was invalid (they were in an upload heap), and so was reading a buffer and copying into it in one command buffer. `clearBuffer()` did nothing on storage buffers.
- Direct3D 12: threads uploading at the same time waited for each other's `memcpy`.
- Metal: `Texture::upload()` of block-compressed formats passed the wrong row size.
- Vulkan: a buffer that doesn't fit in the preferred memory (256 MB on discrete GPUs without resizable BAR) goes to another kind instead of failing.

Tests: `Uploads.*`, `UploadBuffers.*`.

### Fixed (iPhone and iPad)
- **`Device::getAdapters()` was empty** in an app whose minimum iOS version is below 18, on any device. It has the GPU now.
- **A render pass without attachments was null** on Apple GPUs. It is 1x1 now, as on Vulkan.
- **Drawing without a pipeline crashed** on an A10. Such a draw does nothing now, as on Vulkan.
- **Creating a cube array texture aborted the app** on GPUs before the A11, which don't have them. `createTexture()` and `createView()` return null there.

## [1.1.1] - 2026-12-30

### Fixed
- **Vulkan: a CPU rasterizer (lavapipe, SwiftShader) doesn't report `Feature::advancedBlendOperations`.** On lavapipe (Mesa 26.2) campello_widgets' layers with such a blend left the target unchanged, though the operations came out right in this library's own tests; the exact cause wasn't found. A CPU gains nothing from the hardware path: a UI there composites by copying the target, as without the feature. Tests: `AdvancedBlend.NotOnACpuRasterizer`, and `AdvancedBlendDraw.ASourceSampledFromATexture` (the source sampled from a texture through a bind group; checked on a Galaxy Tab S7 FE). Linux CI now runs `AdvancedBlend*` on lavapipe.

## [1.1.0] - 2026-12-29

### Added
- **Advanced blend operations** (`Feature::advancedBlendOperations`): `BlendOperation` gains `multiply`, `screen`, `overlay`, `darken`, `lighten`, `colorDodge`, `colorBurn`, `hardLight`, `softLight`, `difference` and `exclusion`, the W3C compositing formulas done by the GPU's blending hardware (Vulkan `VK_EXT_blend_operation_advanced`: premultiplied colours, uncorrelated overlap). For a layer blended with what's under it, no copy of the target and no pass break. Both operations of a blend state must be the same one, with one colour target. Where the driver's advanced blending isn't coherent, the render pass encoder puts a barrier before each draw with such a pipeline (inside the pass), so a device rendering dynamically needs coherent blending to report the feature. `isAdvancedBlendOperation()` and `usesAdvancedBlendOperation()` tell them apart. Not on Metal, Direct3D 12 or WebGPU, which refuse such a pipeline. The extension's hue / saturation / color / luminosity operations are left out: they came out wrong on an Adreno 642L driver. `CAMPELLO_GPU_VULKAN_NO_ADVANCED_BLEND=1` turns the feature off. Tests: `AdvancedBlend.*`, `AdvancedBlendDraw.*` (checked on a Galaxy Tab S7 FE, Adreno 642L).

## [1.0.0] - 2026-12-29

Every function is either blocking or non-blocking, the same on every backend, and says so in its comment. The README has the table ("Blocking and non-blocking calls"). Some calls had to change for that, hence the major version.

### Changed (breaking)
- **Results of `Buffer::downloadAsync()`, `Texture::downloadAsync()` and `CommandBuffer::getGPUExecutionTimeAsync()` arrive in the new `Device::processEvents()`**, on the thread that calls it, and nowhere else. On Metal, Vulkan and Direct3D 12 they used to wait for the GPU and call back before returning; on the web they called back from the browser's event loop. **Call `processEvents()` once a frame, or the callbacks never run.**
- **`CommandBuffer::getGPUExecutionTime()` never waits**: it's 0 until the GPU is done. Call it after `Fence::wait()` / `isSignaled()`, or use the asynchronous one.
- **`Buffer::upload()` refuses a range outside the buffer on Metal and Vulkan too** (returns false; it wrote past the end). An empty upload succeeds everywhere.
- **`Buffer::download()` on Direct3D 12 and Metal waits for the work submitted before it** when the buffer is `mapRead`, as on Vulkan and the web. It returned whatever was there. No fence is needed any more, on any backend.
- Direct3D 12: the wait for the display is in `Surface::acquireNextTexture()` (`createCommandEncoder()` for a device that owns its window). It was in `submit()`, inside `Present()`.
- Vulkan: a device's own swapchain is rebuilt after a resize in `createCommandEncoder()`, not in `submit()`.
- WebGPU: `mapRead` and `mapWrite` buffers are ordinary ones that are never mapped themselves, so a submit may use one while a download of it is under way.
- **Vulkan on Android: a `Surface` shows its frames in order** (FIFO, 4 images) instead of only the newest (MAILBOX, 3 images). MAILBOX dropped one of two frames that finished within a refresh, so movement jumped: in a city game on a Galaxy Tab S7 FE 16% of the frames moved the camera by a wrong step, now 8%, at the same frame rate. Desktop Linux keeps MAILBOX.
- `RenderPassEncoder::setVertexBuffer()`, `setIndexBuffer()`, `setBindGroup()` and `setPipeline()` take their `shared_ptr` by reference: no reference counting per call. Code that calls them compiles as it is.

### Added
- **`Device::processEvents()`**, see above. Destroying the `Device` calls the callbacks still waiting with a failure.
- **`Device::tryCreateCommandEncoder()`**: `nullptr` where `createCommandEncoder()` would wait.
- **`campello_gpu/wait_diagnostics.hpp`**: `setSlowWaitReport()` reports waits longer than a limit, with the function's name (on in debug builds of the library: 2 ms, to the log); `blockingWaitCount()` counts a thread's waits, for tests.
- **Vulkan: threads record at the same time.** Each thread that makes command encoders has its own frames in flight, command memory and descriptor memory. Before, one thread recorded at a time per device: a UI waited for the game's thread, and the other way round. A device that owns its window (`createDefaultDevice(window)`) still takes turns.
- **Direct3D 12: threads record at the same time** too, with the same exception. Objects and descriptors dropped while several threads record are released once all of those recordings are done with.
- **Vulkan: `Device::setPipelineCacheDirectory()`** keeps render, compute and ray tracing pipelines between runs, in one file per GPU and driver. It was ignored. The same game starts in 2.5 s instead of 4.2 on the Galaxy Tab.
- **Vulkan on Android: `Surface::setNextPresentTime()`**, with `VK_GOOGLE_display_timing`. It was ignored.
- **HarmonyOS (build support, not yet run on a device).** The Vulkan backend builds with the OpenHarmony SDK (`ohos.cmake`, API 20): surfaces from an `OHNativeWindow*` through `VK_OHOS_surface`, for both `createDefaultDevice()` and `createSurface()`, and logging to hilog. `OH_NativeBuffer` import isn't implemented: `supportsExternalImage()` returns false. CI compiles it, with the tests, for `arm64-v8a` and `x86_64`.
- **`examples/harmonyos`**: a triangle app that also shows the driver's Vulkan version and extensions. A CI workflow builds it into an unsigned HAP.

### Fixed
- **Vulkan: `Texture::upload()` and `Buffer::upload()` don't wait for the GPU.** They submitted their copy and waited for it, and so for everything queued before it. A UI that uploads a changed label every frame did that while holding the frame lock, so a thread drawing something else couldn't start its next frame. In a city game with 7,000 houses on a Galaxy Tab S7 FE, the whole town went from 28 to 58 fps and the streets from 32 to 49 with textures alone.
- **Dropping any object while the GPU uses it is safe on every backend.** Vulkan and Direct3D 12 destroy it once the GPU is done: buffers, textures, views, pipelines, samplers, query sets, persistent bind groups and acceleration structures. An application needs no `waitForIdle()` before it replaces or destroys them. A buffer dropped right after its submit was freed under it (`Readback.ShortLivedFilledBuffersKeepTheirOwnContents` failed on Adreno).
- Vulkan: objects may be dropped after their `Device`.
- Vulkan: any number of persistent bind groups. `createBindGroup(..., persistent = true)` returned `nullptr` after 512 (or fewer, with many textures each) on drivers that keep to the descriptor pool's size.
- **Vulkan: binding costs less.** A render pass skips vertex and index buffers that are already bound, and gives the driver neighbouring vertex slots in one call, when a draw needs them.
- **Vulkan: frames are presented on a queue of their own** where the GPU has a second one. Presenting takes 2 to 3 ms on Adreno 642L, and every upload and submit of the other threads waited for it. What uploads and dropped objects need to remember has its own lock too, not the queue's.
- **Vulkan: fences, command buffers and timers are used again** instead of created and destroyed for every submit, and a submit with a `Fence` is one submission, not two. Starting a frame takes about 40% less processor time on Adreno.
- Vulkan: `Fence::wait()` returns, and `didFail()` is true, after a submit the driver refused; it waited for ever.
- Vulkan: persistent bind groups may be made and dropped on several threads at once.
- `Device::copyAHardwareBufferToTexture()` is documented as blocking, as it always was.
- **Vulkan: textures have no staging buffer of their own**: uploads share blocks of memory that are used again. Less memory, and far fewer allocations (drivers allow about 4,096).
- Metal: `Texture::createView()` of a whole texture in its own format makes no new Metal object.
- Metal: private textures are uploaded without waiting. A thread that submits faster than the GPU works waits in `createCommandEncoder()` at 64 unfinished submits.
- Direct3D 12: uploads don't wait at 128 MB in flight. A fence or a buffer dropped before its submit is done is kept until then. Several threads may wait at the same time.
- WebGPU: uploads that aren't whole words are patched on the GPU; they read the buffer back first, and waited. Pipelines that are still compiling are waited for in `createCommandEncoder()`, not in `setPipeline()`.
- Tests: `Blocking.*`, on every backend, and `FrameRing.TextureUpload*`.

### Good to know
- Memory for uploads on their way to the GPU has no limit now: a loader that uploads gigabytes at once should pace itself with a fence. `upload()` returns false when there is none left.
- `Buffer::upload()` into CPU-visible memory happens at once, as before: earlier submits that haven't finished may see the new bytes.
- Vulkan on Android: `CommandEncoder::copyExternalImageToTexture()` lets the GPU wait for the camera or decoder. It returns false for a frame that isn't ready on devices that can't do that (no sync file semaphores).

## [0.48.2] - 2026-12-28

### Fixed
- **Vulkan: a submit with the caller's own fence holds its frame ring slot until its work is done.** `Device::submit(commands, fence)` marked the slot busy (`inFlightFences[gen]`) only for swapchain frames, so off-screen work submitted that way (a paint engine's own passes) left the slot looking free. When the ring came back to it, `beginFrameRing()` reset the slot's descriptor pool and freed its command buffer while the GPU still ran that work (`VUID-vkResetDescriptorPool-descriptorPool-00313`). On a Galaxy Tab S7 FE (Adreno), the descriptor sets allocated again were rewritten while in use, and UI draws sampled the wrong textures for a frame. Every fenced submit now chains the slot's fence and keeps its command buffer, as the DirectX 12 backend already does.
- Tests: `FrameRing.AFencedOffscreenSubmitHoldsItsSlotUntilDone`, which fails on the Tab without the fix.

## [0.48.1] - 2026-12-25

### Fixed
- **DirectX: a device that owns its window (`createDefaultDevice(hwnd)`, `createDefaultDeviceForCoreWindow()`) has three swapchain buffers, was two**, as Vulkan already asks for. With two, a frame slightly longer than a refresh left the GPU waiting for a free buffer, and an integrated GPU lowered its clock while it waited, making the next frames longer still. A 1280x720 scene of about 17 to 19 ms of GPU work per frame went from about 20 to about 49 fps on an Intel Iris 550 (measured on 0.45.2 with this change). One more window-sized buffer of memory. `Surface` keeps two. Not tested on UWP or Xbox.
- Tests: `DeviceWindow.*`, the first for this kind of window: presented pixels after any number of frames, window resizes, and minimising.

## [0.48.0] - 2026-12-21

When the GPU finished a timed present, for campello_widgets' frame pacing to learn how early frames are ready (camera sync).

### Added
- **`PresentTiming::gpuDoneNs`**: for presents given a time with `setNextPresentTime()`, when the GPU finished the command buffer given to `schedulePresent()` (Metal's `GPUEndTime`), in steady_clock nanoseconds; 0 for other presents and other backends. A timed present's entry now waits for both its completed and presented handlers, whichever runs last (a dropped frame's presented handler can run first). Untimed presents work as before, at no extra cost.
- Test: `Surface.TaggedPresentsReportTheirTimesOnce` checks it.

## [0.47.0] - 2026-12-21

Presents at a chosen time, and when they reached the display, on Metal: for camera sync in campello_fui (campello_widgets' `CAMERA_SYNC_PROPOSAL.md`, item 3).

### Added
- **`Surface::setNextPresentTime(steadyNs)`**: the next present shows on the first display refresh at or after that `std::chrono::steady_clock` time (`presentDrawable:atTime:`). Metal only; ignored on the other backends for now.
- **Present timing on Metal**: `supportsPresentTiming()` is now true there, and presents tagged with `setNextPresentId()` come back from `getPastPresentTimings()` with the time they reached the display (`addPresentedHandler`, the drawable's `presentedTime`), in steady_clock nanoseconds. A frame that was never shown reports 0.
- Test: `Surface.TaggedPresentsReportTheirTimesOnce`.

### Changed
- **Metal's `supportsPresentTiming()` returns true.** campello_widgets reports a frame's presentation itself where it's false; with this version it must report Metal's display times instead (it does from 0.53.0).

## [0.46.0] - 2026-12-20

An app can link campello_gpu statically, into its own binary.

### Added
- **`CAMPELLO_GPU_SHARED`** (default `ON`, as before): `OFF` builds a static library instead of a shared one on Android, macOS, iOS, Windows and Linux (the web build stays static). For an app that links every campello library into its one binary: set it `OFF` together with the others' (`CAMPELLO_WIDGETS_SHARED`, ...), or each would carry its own copy. In Pure Draw on Android, campello_widgets, campello_gpu and campello_image linked statically, with only the app's entry point exported, made the APK 7.4 MB instead of 15.1 MB.

## [0.45.2] - 2026-12-20

WebGPU: an app drawing every frame no longer makes the browser's GPU process fail. In the Campello glTF Viewer, a model playing an animation turned the whole browser window black after a few seconds, then it came back.

### Fixed
- **WebGPU: the backend's timestamp queries are reused, and destroyed when dropped.** Every command buffer with a timed pass (all of them, with the "timestamp-query" feature) made a query set of 128 timestamps and two buffers, and only released them. On the web, releasing a WebGPU object drops its JavaScript reference and nothing else: the GPU memory waits for the garbage collector. At 144 frames a second that was about 290 query sets a second, never destroyed, which can make the browser's GPU process fail. They now come from a pool per device: a command buffer gives them back once its times are read (or when it's dropped unsubmitted), a few are kept and the rest are destroyed with `destroy()`, as are those of a failed readback and those given back after the `Device` is gone. Test: `timestamp queries: query sets are reused across command buffers` (webgpu_browser_test): 40 timed command buffers made 40 query sets, now 1.

## [0.45.1] - 2026-12-19

Vulkan: reading buffers back is faster where the driver has cached memory that isn't coherent. Measured in Pure Draw on a Samsung tablet (Adreno): reading 36 MB of tiles back went from 460 to 145 ms, and filling half an A4 page over a painted layer from about 690 to 370 ms.

### Changed
- **Vulkan: `mapRead` buffers prefer cached memory.** They took the first host-visible, coherent type, which on mobile GPUs is uncached: fast for the GPU to write, slow for the CPU to read. Now the first host-visible cached type that isn't coherent, else any cached one, else as before. On the Adreno the cached coherent type read as slowly as the uncached one, hence the order.

### Fixed
- **Vulkan: `Buffer::download()` maps and invalidates a range rounded out to `nonCoherentAtomSize`**, as `upload()` already flushes one. An unaligned range is invalid on memory that isn't coherent (VUID-VkMappedMemoryRange-offset-00687).

## [0.45.0] - 2026-12-18

Direct3D 12: compiled compute pipelines can be kept between runs. Measured in Pure Draw on an Intel Iris 550 (Windows 10): its watercolour's 22 pipelines took 2.1 s to make in a first run (up to 0.55 s each on a cold driver) and 15 ms in the next one, loaded from 0.4 MB of files.

### Added
- **`Device::setPipelineCacheDirectory(directory)`**: `createComputePipeline()` looks there for the driver's compiled blob (`ID3D12PipelineState::GetCachedBlob`, given back as `CachedPSO`), named by a hash of the shader's bytecode and the serialized root signature, and saves it after making a pipeline. A blob the driver refuses (another driver or GPU) is made again and replaced. The directory is created if missing; each file is written whole (a temporary one renamed), so processes can share it. D3D12 only, compute pipelines only; Metal, Vulkan and WebGPU ignore it. Empty (the default): nothing is kept.
- Tests: `PipelineCache.KeptLoadedAndReplaced`, `PipelineCache.NothingKeptWithoutADirectory` (Windows).

## [0.44.0] - 2026-12-17

Direct3D 12: the CPU no longer waits for the GPU while a frame is prepared. Measured in Pure Draw on an Intel Iris 550 (Windows 10, 60 Hz, a self-drawn brush stroke): preparing a frame went from 25 ms to 1-3 ms, painting from about 32 to 60 frames a second, and the time from the pointer's move to the screen from 97 to 40 ms.

### Added
- **`Surface::waitForNextFrame(timeoutMs)`**: waits until no more than one presented frame is still on its way to the display. An app that presents at the display's own rate never shortens a queue, so one late frame left every later one, and the input it draws, a refresh or more behind. Call it once a refresh, before reading a frame's input, from any thread; a timeout of 0 polls. D3D12 only; Metal, Vulkan and WebGPU return `true` at once.
- Tests: `Surface.WaitForNextFrameKeepsFramesFromQueuing` (Windows), `Readback.ShortLivedFilledBuffersKeepTheirOwnContents`, `Readback.UploadsAreInOrderWithSubmissions`.

### Changed
- **D3D12: `Buffer::upload()` (storage buffers) and `Texture::upload()` don't wait for the copy.** The queue runs in order, so waiting for the copy meant waiting for every frame still on the GPU, and whatever is submitted after `upload()` returns sees the new contents anyway. Staging buffers, command allocators and lists are reused; at most 128 MB of copies are in flight, after which an upload waits for the oldest.
- **D3D12: `createBuffer(size, usage, data)` reuses memory.** The small buffers (up to 4 MB) made for one frame are kept, at most 32 MB of them, once the GPU is done with them, instead of creating and destroying a committed resource each time (0.1-0.5 ms each on some drivers). `createBuffer(size, usage)` still returns new, zeroed memory.
- **D3D12: eight command encoders can be in flight** (was two). An app that submits its own compute work before the window's frame uses several per frame, and waited for the previous frame at each. Descriptor slots are recycled as soon as the GPU is done with them, so the sampler heap holds no more than before.

## [0.43.0] - 2026-12-15

### Added
- **Storage textures: compute shaders write textures.** A bind group layout entry of type `EntryObjectType::storageTexture` (with `storageTexture.access`, `format` and `viewDimension`; access `writeOnly`, `readOnly` or `readWrite`) binds a `Texture` created with `TextureUsage::storageBinding`. Metal binds it at texture index `binding`, as sampled textures are; Vulkan as a storage image, in `GENERAL`; D3D12 as a typed UAV, in `UNORDERED_ACCESS` (a read-only one as an SRV); WebGPU as a storage texture binding. On Vulkan and D3D12, `ComputePassEncoder::setBindGroup()` moves the texture to its storage layout or state and `end()` returns it (Vulkan: `SHADER_READ_ONLY_OPTIMAL` if it is sampled, else `GENERAL`; D3D12: `COMMON`), so it can be sampled or copied after the pass, as after a copy. A compositor can write its display texture directly instead of a buffer copied into it each frame (Pure Draw: the canvas-sized buffer gone; whole-canvas composites 9–50% faster with the copy they no longer need).
- Tests: `StorageTexture.ComputeWritesThenCopiesOutTwice` (Vulkan).

### Fixed
- **Metal: compute passes bind textures and samplers.** `ComputePassEncoder::setBindGroup()` bound only buffers and acceleration structures, so a compute shader's textures read nothing.

## [0.42.2] - 2026-12-14

### Fixed
- **D3D12: copies between buffers and textures take any texel-aligned buffer layout, as on Metal and Vulkan.** D3D12 copies need the buffer's rows 256 bytes apart, starting at a multiple of 512. `copyBufferToTexture()` and `copyBufferToTextureRegion()` passed `bytesPerRow` and the offset through unaligned, so a tightly packed copy whose rows weren't a multiple of 256 bytes failed; `copyTextureToBuffer()` ignored `bytesPerRow` and wrote D3D12's own 256-aligned pitch,. Other layouts now go through a staging buffer, moved to or from the caller's buffer with one copy, or one per row when the pitches differ. `copyBufferToTextureRegion()` also brings the texture to `COMMON` first, as the other copies do. Tested by three new `Readback` tests.

## [0.42.1] - 2026-12-13

### Fixed
- **Metal: a pipeline with a combined depth-stencil format now sets its stencil format too.** `createRenderPipeline` set only `depthAttachmentPixelFormat`, so a stencil-tested pipeline (`depth24plus_stencil8`, `depth32float_stencil8`) used in a pass with that attachment failed Metal's API validation ("the render pipeline's pixelFormat (MTLPixelFormatInvalid) does not match the framebuffer's pixelFormat (MTLPixelFormatDepth32Float_Stencil8)"), on every path fill with several contours in campello_widgets. A pure `stencil8` format now sets only the stencil format. Found with `MTL_DEBUG_LAYER=1` under campello_widgets' gallery stress run.

## [0.42.0] - 2026-12-10

### Added
- **Front-buffer rendering on Vulkan surfaces (Android):** `Surface::setFrontBufferRendering()` and `isFrontBufferRendering()`. With `VK_KHR_shared_presentable_image`, the swapchain becomes one shared image in `SHARED_DEMAND_REFRESH` mode, scanned out with no present queue: a frame doesn't wait the 1-2 refreshes a queued one does (low-latency stylus inking). Frames are drawn into a back image and copied into the shared image in one step after each frame's command buffer, so the display never shows a half-drawn frame. The instance enables `VK_KHR_get_surface_capabilities2` and the device the extension when available. Metal, D3D12 and WebGPU: no-op.
- **Present timing on Vulkan surfaces** (`VK_GOOGLE_display_timing`): `Surface::supportsPresentTiming()`, `setNextPresentId()` and `getPastPresentTimings()` tag a present and read back when it reached the display (`CLOCK_MONOTONIC` on Android). Other backends report it unsupported.
- **`Device::createTextureFromAHardwareBuffer()`** (Vulkan, Android): imports an RGBA8, single-layer `AHardwareBuffer` as a dedicated-allocation image, usable as a render target and a sampled texture (draw into a SurfaceControl layer's buffer).
- **`ComputeDescriptor::workgroupSize`** (default `{0,0,0}`: not given): the workgroup size the shader was written for. Metal kernels don't carry one, so Metal dispatched `threadExecutionWidth x 1 x 1` whatever the shader declared, and 2D groups or shared memory didn't work there. Given, Metal dispatches workgroups of that size and `ComputePipeline::getWorkgroupSize()` reports it on every backend (Vulkan reported `{1,1,1}`).
- **`CommandEncoder::copyBufferToTextureRegion()`:** copies a rectangle of a buffer into part of a texture and keeps the rest (redrawing a small changed region of a large texture every frame). Metal, Vulkan, WebGPU and D3D12; uncompressed formats.

### Fixed
- **Vulkan: buffer copies in one command buffer are ordered.** A copy into a buffer and a later copy out of it had no barrier between them, so the second could read before the first landed (Metal and WebGPU order an encoder's commands). A transfer-to-transfer barrier now comes before each copy.
- **Vulkan: the persistent descriptor pool has room for storage buffers, storage images and combined image samplers.** Persistent compute bind groups allocated from it anyway: Adreno allows it, other drivers fail.
- **Vulkan: copies into a sampleable texture leave it in `SHADER_READ_ONLY_OPTIMAL`,** as `Texture::upload()` does. They left it `GENERAL` while bind groups describe sampled textures as read-only, so later draws sampling it were invalid (found with the validation layer).

## [0.41.0] - 2026-12-10

### Changed
- **Vulkan without dynamic rendering reuses its framebuffers** (most Android GPUs on Vulkan 1.1). `beginRenderPass()` created a `VkFramebuffer` for every offscreen pass, destroyed with the command buffer, because a framebuffer names its image views and callers make a new view for nearly every pass. On a Galaxy Tab S7 FE (Adreno 618), `vkCreateFramebuffer` was half of campello_widgets' raster thread drawing an FUI screen; now 3%. Devices with imageless framebuffers (`VK_KHR_imageless_framebuffer`, core in 1.2; the Adreno has it) get one framebuffer per kind of pass (render pass, size, attachment formats and usage), which takes its views at `vkCmdBeginRenderPass`, and is cached in the device. Framebuffers unused for 240 command encoders (frames, for most apps) are destroyed. On those devices `createTexture()` images list their format (`VkImageFormatListCreateInfo`), as imageless attachments must. Imported images (AHardwareBuffer, dma-buf), swapchain images and views of another format keep a framebuffer per pass.

### Added
- **`ResourceCounters::framebufferCount`**: framebuffers `beginRenderPass()` made that are still alive (Vulkan without dynamic rendering; 0 elsewhere).
- **`CAMPELLO_GPU_VULKAN_RENDER_PASSES`**, an environment variable read at device creation: forces Vulkan's traditional render pass path where dynamic rendering exists, to run on a desktop what Android GPUs run. `1` with imageless framebuffers where the device has them, `transient` with a framebuffer per pass.
- Tests: `VulkanRenderPasses.*` (Linux, Android), run in CI on lavapipe with validation.

## [0.40.5] - 2026-12-08

### Fixed
- **D3D12: texture copies start from the texture's real state.** `copyBufferToTexture()`, `copyTextureToBuffer()` and `copyTextureToTexture()` declared the subresource they copy to be in COMMON. A render target is created in RENDER_TARGET, and a rendered texture is left shader-readable, so those barriers were invalid. The copies also left the subresource in COMMON while the tracked state still said otherwise, so `generateMipmaps()` after copies in the same command buffer started from the wrong state. That is how campello_renderer builds its environment cube. The copies now bring the whole texture to COMMON first. Test: `CommandEncoder.GenerateMipmapsAfterCopiesInOneCommandBuffer`.

### Added
- **D3D12: `validationErrorCount()` counts the debug layer's ERROR and CORRUPTION messages** in debug builds, read at each `submit()`. It returned 0, so tests couldn't catch D3D12 validation errors.

## [0.40.4] - 2026-12-08

### Fixed
- **WebGPU: `generateMipmaps()` fills cubes, cube arrays and 2D arrays**, each layer (a cube's faces) with its own chain, through 2D views. It only did single-layer 2D textures and returned false for the rest, so a cube's mips stayed empty: campello_renderer's environment bake read black from them. As on D3D12, the texture needs `TextureUsage::renderTarget`. Test: `CommandEncoder.GenerateMipmapsFillsEveryFaceOfACube`.

## [0.40.3] - 2026-12-07

### Fixed
- **Metal on iOS: apps died at device creation and at their first buffer upload.** Two macOS-only Metal calls ran on every Apple platform:
  - `-isDepth24Stencil8PixelFormatSupported` (device and adapter features, and the depth24plus_stencil8 format mapping): iOS devices don't answer it, so creating a device threw an unrecognized selector. Only macOS has the format; elsewhere it is now reported unsupported without asking (`supportsDepth24Stencil8()`).
  - `-didModifyRange:` after `Buffer::upload()`: it's for managed buffers only, and Metal aborts on it for shared ones, the only kind on iOS. Now only called for managed buffers.
  - Found running campello_fui's render-parity harness on an iPad (A10). macOS is unchanged.

## [0.40.2] - 2026-12-07

### Fixed
- **Metal: `Fence::wait()` could sleep forever on a fence that was already signaled.** The completion handler set the flag and notified without holding the fence's mutex, so a GPU finishing between `wait()` checking the flag and going to sleep woke nobody: a wait without a timeout never returned, one with a timeout ran it out. It showed as rare hangs in apps that wait on readback fences (campello_widgets' `OffscreenWindow::pollPixels`). `signal()` now sets the flag under the mutex. Test: `Fence.AWaitStartingAsTheWorkFinishesStillWakes` (thousands of submissions, each wait starting at a random point near the GPU's completion time); before the fix it failed every run within a few hundred submissions.

## [0.40.1] - 2026-12-04

### Fixed
- **Windows: the pixel format helpers were not in the library.** `windows.cmake` did not compile `src/pi/pixel_format.cpp`, so `getPixelFormatSize()`, `getPixelFormatBlockBytes()`, `getPixelFormatBlockDimensions()`, `isCompressedFormat()` and `pixelFormatToString()` failed to link for anyone calling them on Windows (campello_widgets' `OffscreenWindow` readback). The universal tests compile that file themselves, which is why CI didn't notice.

## [0.40.0] - 2026-12-04

### Added
- **Native handles, for interop with other APIs in the same process** (texture sharing such as Syphon, video encoders, other renderers). `Device::getBackend()` returns the new `Backend` enum (`metal`, `vulkan`, `directx12`, `webgpu`). `Device::getNativeHandle()` and `Device::getNativeQueueHandle()` return the native device and the queue every `submit()` goes to (`MTL::Device*` / `MTL::CommandQueue*`, `VkDevice` / `VkQueue`, `ID3D12Device*` / `ID3D12CommandQueue*`, `WGPUDevice` / `WGPUQueue`). `Texture::getNativeHandle()` returns the native texture (`MTL::Texture*`, `VkImage`, `ID3D12Resource*`, `WGPUTexture`) as a `uint64_t`, because a `VkImage` is a 64-bit integer on 32-bit platforms. All are borrowed: campello_gpu keeps ownership. Verified on Metal (macOS), WebGPU (headless Chrome) and Vulkan (Android, Adreno 618); the Direct3D 12 getters are written but not yet compiled.

### Fixed
- **Vulkan: `CommandEncoder::copyTextureToBuffer()` ignored `bytesPerRow`** and always packed rows tightly, while Metal, WebGPU and Direct3D 12 lay rows out `bytesPerRow` apart. A readback with rows padded to the 256 bytes WebGPU requires came out skewed on Vulkan only. Test: `Readback.CopyTextureToBufferHonoursBytesPerRow`.

### Changed
- Documentation: `Texture::downloadAsync()` blocks on Metal, Vulkan and Direct3D 12 (it said non-blocking); its comment now describes the fenced readback that never waits (`Readback.FencedCopyThenDownloadAsync`). `copyTextureToBuffer()` documents that `bytesPerRow` should be a multiple of 256.

## [0.39.1] - 2026-12-01

### Fixed
- **WebGPU: fences signal when the GPU is done, not at submit.** `Device::submit(commands, fence)` signaled the fence at once, so `Fence::wait()` never waited and `isSignaled()` was always true: code that limits its work in flight by fences queued all of it. A path tracer rendering an image queued every sample in one go, minutes of GPU work the browser can't interrupt, and the computer's whole screen froze behind it. The fence now signals from the queue's `onSubmittedWorkDone` callback, `wait()` yields to the browser (ASYNCIFY) until then or its timeout, and a fence not submitted yet is signaled, as on Metal. Test: `Fence.SignalsWhenTheWorkIsDone`.

## [0.39.0] - 2026-12-01

### Changed
- **WebGPU: vertex and index buffers are also storage buffers.** Software ray tracing can then build acceleration structures from meshes made for drawing, and compute shaders can read them (a path tracer's normals and texture coordinates), as on the native backends, where any buffer can be read. Before, such geometry needed `BufferUsage::accelerationStructureInput` at creation. Map usages were already dropped from such buffers on WebGPU, so the extra usage is always allowed. Test: `RayQueries.VertexAndIndexBuffersBuildStructures`.

## [0.38.0] - 2026-11-25

### Added
- **`copyExternalImageToTexture()`: video and camera frames into textures without a CPU copy.** On `CommandEncoder` (recorded) and `Device` (synchronous, any thread), with `Device::supportsExternalImage()`, `ExternalImage` and `ExternalImageCopyOptions` (new header `external_image.hpp`). It draws a platform image into a 2D render-target texture (`rgba8unorm`, `bgra8unorm` or their `_srgb` variants, which receive the same bytes), converting YUV to RGB on the GPU, with an affine uv transform for crop, rotation and mirroring. The caller may release the image as soon as the call returns: the backend keeps its own reference until the command buffer completes.
  - Metal: IOSurface-backed `CVPixelBuffer`s (NV12 video and full range, 3-plane, BGRA) through a `CVMetalTextureCache`, BT.601 / BT.709 from the buffer's `kCVImageBufferYCbCrMatrixKey`.
  - Android/Vulkan: `AHardwareBuffer`s, on the 0.36.0 import (sampler YCbCr conversion with the driver's suggested settings, which `ExternalImage::matrix` / `range` can override), now also recorded into an encoder: imports are reference-counted, so an in-flight command buffer keeps its import after the cache evicts it. `acquireFenceFd` takes a sync_file fence. The import cache holds 32 buffers (was 8), enough for a decoder's whole output pool: an `AImageReader` behind an H.264 decoder cycled 21 buffers on an Adreno 618, so an 8-entry LRU missed and re-imported on every frame. Imports unused for 64 copies are dropped, so a finished source's buffers are freed. Checked end to end through campello_widgets' video player on that device. `copyAHardwareBufferToTexture()` is unchanged.
  - WebGPU: `VideoFrame`s, `<video>`, `ImageBitmap`s and canvases, registered from JavaScript with `Module.campelloGpu.importExternalImage()`; the browser's `copyExternalImageToTexture()` converts into a staging texture, and a draw recorded into the encoder applies the uv transform.
  - DirectX 12 and Linux: not yet (`supportsExternalImage()` is false); planned with shared D3D11 textures and dma-buf.
  - Tests: `ExternalImage.*` and `ExternalImageTest.*` compare synthetic frames (NV12 BT.709 limited, BT.601 full, 3-plane, BGRA into BGRA and sRGB targets, color overrides, mirror, 90° rotation, crop, odd sizes, invalid targets, keep-alive) with a CPU reference conversion, within ±2 (±3 on the web, where the browser converts). They run on Metal and WebGPU; on Android they skip until the suite can make test `AHardwareBuffer`s.

## [0.37.0] - 2026-11-25

### Added
- **`Adapter/Device::getRayTracingCapabilities()` and `RayTracingTier`.** They report how ray tracing is implemented (`none`, `software`, `hardware`), whether ray tracing pipelines work (`pipelines`), and the largest `maxRecursionDepth` a pipeline may ask for (Vulkan: `maxRayRecursionDepth`; DirectX 12: 31; Metal: 31, not enforced, since a Metal pipeline is one compute kernel). WebGPU reports `software` (below). `hardware` means the platform's native API, so `Feature::raytracing` keeps its meaning: it's present exactly when the tier is `hardware`. Tests: `Raytracing.*CapabilitiesAreConsistentWithFeatures` (device and adapters) and `RayTracingCapabilities.*` (universal).

- **WebGPU: software ray tracing (`RayTracingTier::software`), phase 1: acceleration structures and inline ray queries.**
  - Acceleration structures are built on the GPU inside `CommandEncoder::buildAccelerationStructure()`: an LBVH (Karras 2012) in one compute pass of about 30 dispatches (gather, Morton codes, an 8-pass radix sort, hierarchy, bottom-up bounds). `updateAccelerationStructure()` refits (same topology, new boxes), `copyAccelerationStructure()` copies, and `getBuildScratchSize()` / `getUpdateScratchSize()` report real sizes. Triangle (indexed or not, 16/32-bit indices, optional transform) and bounding-box geometry, and TLAS instances with transforms, masks, ids and hit group offsets.
  - WGSL traces through them with `campello_traceRay(as, ray, flags, mask)` / `campello_traceRayAny(...)`, declared with the pseudo-type `campello_acceleration_structure`, in compute and fragment shaders. `createShaderModule()` rewrites such shaders and appends the traversal library: a stack-based walk of TLAS and BLAS, the watertight ray/triangle test, DXR/Vulkan ray flags. A TLAS or a BLAS can be bound.
  - Acceleration structures live in heap pages (storage buffers, 256 MiB by default); a TLAS must share a page with its BLASes. New `Device::setAccelerationStructureHeapHint()` sets the page size (ignored by the hardware backends). Binding 999 of bind groups with acceleration structures is reserved on WebGPU.
  - `BufferUsage::accelerationStructureInput` / `accelerationStructureStorage` now include storage usage on WebGPU.
- **WebGPU: ray tracing pipelines (software tier).** `createRayTracingPipeline()` stitches the ray generation, miss and hit-group functions of one WGSL module into a compute shader: generated `switch` dispatchers call closest-hit, any-hit and intersection functions from the traversal, and `beginRayTracingPass()` / `traceRays(w, h, d)` run ray generation once per launch index. Stages are plain functions (`fn closestHit(payload: ptr<function, CampelloPayload>, ray: CampelloRay, hit: CampelloHit)`, etc.; see the README), the payload type is declared with `alias CampelloPayload = ...;`, and rays are traced with `campello_traceRayPipeline(as, ray, flags, mask, sbtOffset, sbtStride, missIndex, &payload)`. The hit group index follows DXR. Recursion up to depth 4 is supported (see below). `getRayTracingCapabilities()` reports `pipelines = true`, `maxRecursionDepth = 4` on WebGPU. Shader modules using pipeline features compile when a pipeline is created from them. Tests: `RayTracingPipelines.*` (hit groups by instance offset and geometry index, two miss shaders, an odd launch size, any-hit filtering, intersection functions tracing spheres), and the existing `Raytracing.*` pass and pipeline tests now run on WebGPU.
  - Tests: `RayQueries.*` (new, WebGPU) compare every hit with a brute-force CPU tracer (two-geometry BLAS, a three-instance TLAS with rotation and masks, 20,000 triangles, a one-triangle tree, 16-bit indices, boxes, refit, copy, a fragment shader, heap pages), and the existing `Raytracing.*` tests now run on WebGPU too: they're gated on `getRayTracingCapabilities()` instead of `Feature::raytracing`, and the pass/pipeline ones on `pipelines`.

- **WebGPU ray tracing, phase 3.**
  - **Recursion up to depth 4** (`maxRecursionDepth` reported as 4). Closest-hit and miss functions that trace, and the helpers they trace through, are cloned once per level (found through the module's call graph); each level has its own dispatchers, and a trace past the pipeline's depth returns at once with the payload unchanged. Any-hit and intersection functions still may not trace.
  - **Stages from several shader modules.** Their top-level declarations are merged: identical ones are shared, same-named different ones are renamed per module (struct members excepted).
  - **`preferFastTrace` builds restructure the tree** (treelets of 7 leaves, optimal surface area cost by dynamic programming; one pass over subtrees of 16 or more primitives). It lowers the tree's surface area cost by 7% (random triangles) to 43% (mixed triangle sizes), for traces about 10% faster and builds about 10x slower (83 ms instead of 7 ms for 128k triangles on an Intel UHD 630; three passes over every node gained 4% more for a 73x slower build).
  - Ray tracing passes and acceleration-structure builds now get GPU timestamps: they count in `CommandBuffer::getGPUExecutionTime()`, and ray tracing passes in `getPassPerformanceStats().rayTracingPassTimeNs`.
  - Measured on an Intel UHD 630 (Chrome, 1M primary rays; Metal on the same GPU and scenes in brackets): 128k-triangle terrain builds in 7.2 ms (Metal 47) and traces at 39.5 Mrays/s, 44 with treelets (Metal 88); 512k triangles: 27 ms (199), 36 / 40 Mrays/s (70); 250k random triangles: 14.6 ms (83), 19.4 / 20.1 Mrays/s (26 to 29). Ray tracing pipelines trace as fast as inline queries.
  - Tests: `RayTracingPipelines.RecursionUnrollsToTheRequestedDepth` (depths 2 to 4, through a helper shared with ray generation), `RecursionLimitsAreEnforced`, `StagesFromSeveralModules`, `RayQueries.PreferFastTraceMatchesBruteForce` (restructured BLAS, its refit, and a 40-instance TLAS).

- **Acceleration-structure compaction, on every backend.** New `AccelerationStructure::getCompactedSize()` and `Device::createCompactedAccelerationStructure(source)`: a build with `AccelerationStructureBuildFlag::allowCompaction` records the compacted-size query itself (Metal `writeCompactedAccelerationStructureSize`, Vulkan `vkCmdWriteAccelerationStructuresPropertiesKHR` into a per-structure query pool, DXR `EmitRaytracingAccelerationStructurePostbuildInfo` copied to a mapped readback buffer); `getCompactedSize()` returns it once the GPU has finished, without blocking (0 before); `copyAccelerationStructure(source, compacted)` then compacts. WebGPU compacts to quantized nodes (the child boxes as 8-bit offsets from the node's origin, per-axis power-of-two scales, rounded outward) without the refit data: 20% smaller for 3,000 triangles; structures built with `allowUpdate` keep their full, updatable format. The traversal reads the format per record, so compacted and plain BLASes and TLASes mix freely. Verified on Metal (a compacted 131k-triangle BLAS traces the same 1M rays identically) and WebGPU (compacted BLAS with triangles and boxes, and a compacted TLAS over it, against the CPU tracer). Tests: `Raytracing.CompactedSizeIsZeroWithoutAllowCompaction`, `Raytracing.CompactionOfBlasAndTlas` (all backends), `RayQueries.CompactedStructuresTraceTheSame` (WebGPU), whose checks now also fail on any WebGPU validation error.

### Fixed
- **DirectX 12: a texture view didn't keep its `Texture` alive.** The v0.33.0 fix ("texture views keep their texture alive") was applied to Vulkan only; DX12 kept the native resource through its handle refcount but never set the view's `owner`, so the public `Texture` was released while its view was still in use. `Texture::createView()` now sets it, as on the other backends. `TextureView.ViewKeepsItsTextureAlive` now passes on DirectX 12.
- **Vulkan, DirectX 12: `copyAccelerationStructure()` always used the compacting copy mode**, which is only valid from a source built with `allowCompaction` into a structure sized for it; plain copies (clones) were invalid. It now compacts only into a structure from `createCompactedAccelerationStructure()` and clones otherwise, as Metal and WebGPU do.

### Changed
- **CI builds the web backend with Emscripten 7.0.1** (was 4.0.10, which stays the minimum). Its libc++ no longer includes `<algorithm>` transitively, so `tests/webgpu/webgpu_browser_test.cpp` now includes it. All 80 web tests pass with 7.0.1, with ASYNCIFY and with JSPI.

## [0.36.0] - 2026-11-24

### Added
- **Android: `Device::copyAHardwareBufferToTexture()`, camera frames without a CPU copy.** It draws an `AHardwareBuffer` (ARCore's `ArFrame_getHardwareBuffer()`, `AImageReader`; usually vendor YUV "external formats") into an RGBA render-target texture.
  - The buffer is imported and cached while in use, and sampled through a `VkSamplerYcbcrConversion` with the driver's suggested color model, range and chroma siting.
  - It samples at an affine map of the target's uv, which covers crop, rotation and mirroring.
  - It has its own command pool, descriptor pool and fence, not the frame ring, so it can be called from any thread while another thread records a frame. It is synchronous.
  - `supportsAHardwareBufferImport()` reports availability. Device creation enables `VK_ANDROID_external_memory_android_hardware_buffer`, `VK_EXT_queue_family_foreign` and `samplerYcbcrConversion` when present.
  - Shaders are embedded as SPIR-V (`src/vulkan/shaders/`, regenerated by `embed_spirv.py` with the NDK's glslc).
  - Verified on Adreno 618 by campello_scanner's device test (a Y8Cb8Cr8_420 buffer with red and blue halves converts exactly, and a mirroring map swaps them) and in its app (camera preview, portrait and landscape).

## [0.35.1] - 2026-11-24

### Fixed
- **Vulkan: crash when a command buffer was destroyed on one thread while another was recording.** A `CommandBuffer` freed its `VkCommandBuffer` in its destructor under `gpu_mutex`, but recording into command buffers of the same `VkCommandPool` is serialized by the frame lock instead. `VkCommandPool` needs external synchronization for both, so a compute thread dropping its fence (and the command buffer it kept alive) while the UI thread recorded a frame corrupted the pool. It crashed in `vkFreeCommandBuffers` on Adreno 618 after minutes of campello_scanner's live fusion. Destroyed command buffers are now queued, and `createCommandEncoder()` frees them while it holds both the frame lock and `gpu_mutex`. campello_scanner's `GpuThreads` device test reproduced the crash within 20 s on 0.34.0 and passes 15 runs of 20 s with the fix.

## [0.35.0] - 2026-11-23

### Changed
- **WebGPU: render pipelines compile asynchronously.** `createRenderPipeline()` starts `createRenderPipelineAsync` and returns at once; the browser compiles pipelines created this way concurrently, off its GPU process's main thread. Before, each creation was synchronous and its validation error scope awaited: a round trip per pipeline, compiled one at a time, with the page blocked (campello_web_viewer's 121 startup pipelines: about 4 s; its toolbar now shows at about 3 s after navigation instead of 6). Pipelines still compiling are waited for before a canvas texture is taken (`Surface::getCurrentTextureView()`, `Device::getSwapchainTextureView()`), never while a frame holds one: yielding then lets the browser present and destroy the texture mid-frame. A pipeline created mid-frame is created synchronously instead, without waiting. A pipeline that fails to compile is still returned; the failure is printed when it's first used, and draws with it are skipped. Empty shader modules and a missing vertex module still return nullptr, as on the other backends. Browser test `async pipelines` (8 created up front all draw; one destroyed while compiling; a failing one is skipped without a WebGPU error).

## [0.34.0] - 2026-11-20

### Changed
- **WebAssembly builds use SIMD** (`-msimd128`), on by default: every browser with WebGPU supports it. The option `CAMPELLO_GPU_WASM_SIMD` turns it off. It applies to the library and is passed on to consumers (compile and link, so wasm-opt accepts the SIMD instructions).

## [0.33.3] - 2026-11-20

### Fixed
- **WebGPU: reading back a compressed mip smaller than a block failed** (`Texture::download()`, `copyTextureToBuffer()`): it was copied at its own size (2×2, 1×1), which WebGPU rejects; it's now copied as a whole block, as uploads are since 0.33.2. `testCompressedUploads` reads the 1×1 mip back both ways.

## [0.33.2] - 2026-11-19

### Fixed
- **Block-compressed uploads failed on WebGPU** (`Texture::upload()`, `CommandEncoder::copyBufferToTexture()`). Three bugs, found by campello_renderer's compressed textures test in the browser (BC7, with a mip chain down to 1x1):
  - The copy size was the mip's nominal size, so a mip smaller than a block (2x2 or 1x1 of a 4x4 format) was rejected: "copySize.width (2) is not a multiple of compressed texture format block width (4)". Compressed copies now cover whole blocks (the mip's physical size), and `copyBufferToTexture()`'s `rowsPerImage` counts block rows.
  - `Texture::upload()` passed each mip's data already advanced to the mip *and* the same offset in the copy layout, so every mip after the first was read past the end: "Data offset is too large". The layout offset is now 0.
  - Note: `copyBufferToTexture()` on WebGPU still needs `bytesPerRow` to be a multiple of 256, as WebGPU requires; callers pad rows (campello_renderer does for compressed mips).
  - New check in `tests/webgpu/webgpu_browser_test.cpp` (`testCompressedUploads`): a BC7 mip chain through both paths without WebGPU errors; skipped without BC support. It fails without the fix.
  - Test results (Edge, Intel UHD 630): `webgpu_browser_test` 36 passed, `webgpu_gtest_suite` 216 passed.

## [0.33.1] - 2026-11-19

### Fixed
- **Intel and AMD Macs reported ASTC support** (`Feature::astcTextureCompression`, Metal). The check assumed BC support meant Apple Silicon, but every Mac supports BC. ASTC textures then failed Metal validation ("invalid pixelFormat (186)"), for example when campello_renderer picked ASTC for a KTX2 texture.
  - ASTC and ETC2 are now reported on the Apple2 GPU family and later (`supportsFamily(GPUFamilyApple2)`): iOS and tvOS devices and Apple Silicon Macs.
  - New test `Device.ReportedCompressedFormatsCreateTextures`: every compressed family the device reports creates a texture. It aborted on an Intel Mac before the fix.
- **Block-compressed uploads were skewed on Vulkan** (`copyBufferToTexture()`). Bytes per row became texels by dividing by the format's average bits per texel, 8 for BC7 and ASTC 4x4. A tightly packed 64-texel row of 256 bytes was therefore read as 256 texels, set as `bufferRowLength`, and every row landed in the wrong place. Mip levels sampled as a blend of their neighbours.
  - Compressed formats now count blocks: bytes per row ÷ block bytes × block width.
  - Found by campello_renderer's compressed textures test on an Adreno 642L (ASTC). It affects every KTX2/Basis texture uploaded on Vulkan.

## [0.33.0] - 2026-11-18

### Added
- **Pipeline-time shader constants** (`ShaderConstant`, `VertexDescriptor::constants`, `FragmentDescriptor::constants`). One shader source gives a specialized pipeline per value set, and the shader compiler folds the values in, so branches on them cost nothing at run time (an über-shader's optional features, compiled out per material).
  - Metal: function constants (`MTLFunctionConstantValues`); the id is the `[[function_constant(id)]]` index. A function that declares function constants is specialized even with none set (they're undefined, so `is_function_constant_defined()` picks the shader's default); before, such a function couldn't be used at all.
  - Vulkan: specialization constants (`VkSpecializationInfo`, 4 bytes each, bools as `VkBool32`); the id is the `constant_id`.
  - WebGPU: pipeline-overridable constants keyed by the WGSL `@id`.
  - DirectX: not supported; the shader's defaults apply.
  - Types: bool, int32, uint32, float32. A constant the shader doesn't declare is ignored.

### Fixed
- **Texture views keep their texture alive** (Vulkan, WebGPU). `Texture` is `enable_shared_from_this`, and `createView()` gives the view a reference to it, released after the native view. (DirectX views already hold their texture's handle since 0.32.0.) Before, on Vulkan a view of a texture the caller had dropped pointed at a destroyed image: a render pass on it read freed memory (a 0 sample count) and crashed `vkCreateFramebuffer()` on an Adreno 642L. Metal views already retained their parent.
- **Vulkan: failed queue submissions are reported.** `Device::submit()` dropped a failed `vkQueueSubmit()` silently. After a lost device (`VK_ERROR_DEVICE_LOST`, from a GPU fault or hang) every frame failed that way and rendered nothing, with no message. The first failure is now logged with its `VkResult` (logcat on Android, stderr elsewhere).

### Tests
- `TextureView.ViewKeepsItsTextureAlive`: a view keeps its texture alive (and render passes on it work) after the caller drops the texture, and releases it with the view.
- `ShaderConstants.PipelinesSpecializeOneShader` (Metal on macOS, Vulkan): pipelines without constants, with all three set, and with some set plus an undeclared id.
- macOS 338 passed; Android: Adreno 642L (Galaxy Tab S7 FE) 227 passed, Adreno 618 226 passed (before the view fix).

## [0.32.1] - 2026-11-18

### Fixed
- **DirectX 12: a compute shader's output read back as zeros on some drivers** (WARP). A writable storage buffer is promoted to `UNORDERED_ACCESS` by the dispatch that writes it, and stays there for the rest of the command list, so copying it afterwards in the same command list (to a readback buffer, say) was an invalid state. Intel's driver tolerated it, WARP didn't, and the debug layer can't see implicit promotions. `ComputePassEncoder::end()` now returns the writable storage buffers its bind groups bound to `COMMON`.

## [0.32.0] - 2026-11-18

All DirectX 12, found while bringing campello_renderer's G-buffer, TAA, denoiser, skinning, shadows and SSAO to DirectX.

### Added
- **Sampled depth textures.** A depth texture created with `textureBinding` usage (2D, single sample) is now typeless, with a depth-stencil view and a shader resource view of its depth plane (`R32_FLOAT` for `depth32float`). Before, depth textures had no SRV, so binding one to a shader read nothing. `RenderPassEncoder::end()` moves such a depth attachment to a shader-readable state, and `beginRenderPass()` moves it back to `DEPTH_WRITE`.
- **Storage buffers are raw views.** A buffer bound where the layout declares a read-only storage buffer gets a raw SRV (`ByteAddressBuffer`), a (writable) storage buffer a raw UAV (`RWByteAddressBuffer`, UAV range in the root signature). Before, every buffer became a constant buffer view, and writable storage had an SRV range, so a compute shader writing a buffer didn't match its root signature.

### Changed
- **`setBindGroup(index)` takes the bind group index** (the position in `PipelineLayoutDescriptor::bindGroupLayouts`), as on Vulkan, Metal and WebGPU, in render, compute and ray tracing passes. It took a root parameter index: a group with samplers uses two root parameters, so every later group's index was off, and apps couldn't use two groups with samplers. Pipelines now record each group's root parameters from their layout (`BindGroupRootParams`). Layouts whose groups before the last have no samplers bind as before.

### Fixed
- **Resources released while the GPU still used them.** `~Texture()` and `~Buffer()` released their `ID3D12Resource` at once. The debug layer reports that as CORRUPTION and, without a debugger attached, raises it as an exception (code 0x87d); without the debug layer it's undefined behaviour. They're now released once the queue's fence passes the next submit (`DeviceData::deferRelease()`, collected on every submit, in `waitForIdle()` and when the device is destroyed). Fixes `Texture.DroppingTextureImmediatelyAfterSubmitTriggersNoValidationError`.
- **Sampler heap exhaustion hung the GPU.** Every bind group copied its samplers into its own run of the 2048-slot shader-visible sampler heap, so an app with many material bind groups rebuilt per frame ran out. Bind groups with the same samplers in the same order now share one reference-counted table (keyed by a per-sampler id that is never reused).
- **`generateMipmaps()` left cube and array textures, and textures without render target usage, without mips.** It returned early for anything but `tt2d` and rendered into textures that couldn't be render targets. It now handles each array layer, and colour textures with a mip chain are created render-target capable when their format allows it (flag only: no view, same initial state).
- **Storage buffers can be read by shaders and uploaded to.** They're created in `COMMON` (implicitly promoted to shader resource, unordered access or copy states) instead of `UNORDERED_ACCESS`, where reading them as a shader resource was an invalid state. `Buffer::upload()` copies through a staging buffer for default-heap buffers; before it returned false, so `createBuffer(size, storage, data)` made a buffer of zeros.
- **Render targets bound before anything rendered into them.** A render target texture stays in `RENDER_TARGET` from creation until a pass writes it. Binding it to a shader before then (a history texture on its first frame) was an invalid resource state. `RenderPassEncoder::setBindGroup()` now moves bound render targets and sampled depth textures that are still writable into a shader-readable state, except the pass's own attachments. Bind groups keep weak references to their render target textures for this.
- **Depth-only pipelines** (no fragment stage) have no render targets; they declared one `R8G8B8A8_UNORM` target, which disagreed with a pass that has only a depth attachment.
- **Comparison samplers** (`SamplerDescriptor::compare`) use a comparison filter, so `SampleCmp` compares; before only the comparison function was set.
- **A `TextureView` keeps its texture alive**, as on Metal. The view and the texture share a reference-counted handle; its descriptors and resource go with the last of them. Before, a view kept after its `Texture` was dropped pointed at a freed handle, and its render target descriptor was reused by other textures (draws then went to the wrong texture, and the debug layer reported format mismatches).
- **The debug layer's "clear values do not match" hint is filtered.** Passes clear render targets to their own colour, so no optimized clear value can match them all, and the hint (one per clear) drowned out real messages.

### Tests
- On Windows (Intel Iris 550, D3D12 debug layer): universal 76 passed; integration 225 passed (before: 224 passed, 1 failed).
- campello_renderer's suite against this build: 104 passed, 34 skipped (ray tracing and other Metal-only features), 0 failed, no debug layer errors.

## [0.31.2] - 2026-11-18

### Changed
- **Metal: GPU-written textures use GPU-only memory.** Textures created with `renderTarget` or `storageBinding` usage are `MTLStorageModePrivate` now. Before, every color texture was `Managed` on macOS and `Shared` on iOS, render targets included.
  - Only Private textures get Apple GPUs' lossless compression, so every pass that writes or samples a render target (scene color, G-buffers, history buffers, effect targets) used more memory bandwidth than it needed to. On a discrete GPU, Private also keeps them in VRAM with no CPU copy.
  - Sampled-only textures keep CPU-visible storage, so their uploads still go through `replaceRegion`.
  - `Texture::upload()` to a Private texture goes through a shared staging buffer and a blit, and returns once the copy is done, as before. `download()` already blitted.

### Tests
- `Texture.UploadDownloadRoundtripGpuWrittenTexture`: upload and download still round-trip on a render target.
- campello_renderer's suite against this build: macOS 138 passed (also with Metal API validation); Android (Adreno 618) 104 passed, 34 skipped (ray tracing).

## [0.31.1] - 2026-11-16

### Fixed
All Vulkan. Found by running campello_renderer's suite on an Adreno 618 (Android 13, Vulkan 1.1, so the traditional render pass path).
- **Storage buffers are bound.** `createBindGroup()` wrote every buffer descriptor as `VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER`, including bindings the layout declares as storage buffers. That's invalid, and Adreno left those bindings empty: compute shaders read and wrote nothing (a GPU bake came back all zeros). Buffer descriptors now use the layout's type.
- **Depth is kept when a pass asks for it (traditional render pass path).** `buildRenderPass()` hardcoded the depth attachment to clear on load and discard on store, whatever the pass descriptor said. A depth buffer sampled afterwards (screen-space AO, a depth pre-pass) read nothing, and a second pass loading the depth started from a clear.
  - The depth and stencil load/store ops and the attachment's initial layout are now part of the render pass and its cache key (`DepthAttachmentOps`).
  - A loaded depth attachment starts in the layout the previous pass left it in: render passes record it on the texture when they end.
  - The dynamic rendering path also transitioned depth from `UNDEFINED` on every pass, which discards it; a loaded depth attachment now transitions from its recorded layout.
- **Render pass dependency.** The external subpass dependency had no source access mask, so the previous pass's attachment writes weren't made visible to a pass loading them. It now covers color and depth attachment writes.
- **Compute pass barriers.** `ComputePassEncoder::end()` was a no-op, and `beginComputePass()` added no barrier, so a `copyBufferToBuffer()` (or a draw) right after a dispatch could read its output before the shader wrote it. Both ends now record a memory barrier, as Metal and WebGPU order these on their own.
- **Pipelines keep their layout alive.** Render, compute and ray tracing pipelines recorded only the raw `VkPipelineLayout`. A caller that dropped its `PipelineLayout` after creating the pipeline (fine on Metal) left later descriptor binds pointing at a destroyed layout. The pipeline now holds a reference to it.

### Tests
- `tests/platform/test_compute_dispatch.cpp` (Vulkan): a dispatch reads a uniform and a read-only storage buffer, writes a storage buffer, and the result is copied back and checked, waited on with a fence and with `waitForIdle()`. Before the bind group fix both failed on Adreno (every element 0).
- The full suite passes on an Adreno 618: 224 passed, 45 skipped (ray tracing).

## [0.31.0] - 2026-11-16

### Added
- **Vulkan: multiple render targets.** A render pipeline with several `FragmentDescriptor::targets` and a render pass with several `colorAttachments` now write every attachment, not just the first. A G-buffer can be drawn in one pass.
  - Pipelines declare every target's format: `VkPipelineRenderingCreateInfo` for dynamic rendering, the compatible render pass otherwise.
  - Render passes move attachments 1..N-1 to `COLOR_ATTACHMENT_OPTIMAL` on begin, and to `SHADER_READ_ONLY_OPTIMAL` on end, like the first one. `loadOp::load` keeps their contents.
  - The traditional render pass path (devices without dynamic rendering) adds them to the render pass, its cache key, the framebuffer and the clear values. They're never resolved.

### Tests
- `tests/platform/test_multiple_render_targets.cpp`:
  - Three attachments are each cleared to their own colour (rgba8unorm and rgba16float).
  - `loadOp::load` keeps two attachments across passes.
  - On Vulkan, a draw writes a different colour to each of three targets.
  - Passes on an Adreno 618 (Android 13). The clear tests also pass on Metal. Before this change the Vulkan tests failed: attachments 1 and 2 were never written.

## [0.30.1] - 2026-11-16

### Fixed
- **Consumers configure again on macOS and iOS.** v0.30.0 called `enable_language(OBJCXX)` in `macos.cmake` and `ios.cmake` for MetalFX's `temporal_upscaler.mm`. `enable_language()` only works in the top-level project. In a project that pulls campello_gpu in with FetchContent or `add_subdirectory` and doesn't enable OBJCXX itself (campello_widgets, for one), it left `CMAKE_OBJCXX_COMPILE_OBJECT` unset, and the generate step failed.
  - The call is gone. Without OBJCXX, CMake compiles the `.mm` as CXX and clang picks Objective-C++ from the extension; ARC stays on for that file (`-fobjc-arc`).
  - Projects that enable OBJCXX at their top level compile it as OBJCXX, as before.

## [0.30.0] - 2026-11-16

### Added
- **`TemporalUpscaler`: temporal upscaling** (`inc/campello_gpu/temporal_upscaler.hpp`). A temporal upscaler rebuilds an output-size image from jittered frames rendered at a smaller input size, using their depth and motion vectors. It keeps its own history between frames.
  - Check `Device::supportsTemporalUpscaler()`, then create one with `Device::createTemporalUpscaler(descriptor)`. The descriptor sets the input and output sizes, the colour, depth, motion and output formats, and `depthReversed`.
  - Encode it each frame with `CommandEncoder::encodeTemporalUpscale(upscaler, inputs)`. The inputs are the colour, depth, motion and output textures, the jitter in input pixels, the motion-vector scale, and `reset`.
  - Create the output with `TemporalUpscaler::outputUsage()`.
  - `Device::getTemporalUpscalerMaxScale()` gives the largest output/input ratio per axis that the device accepts (MetalFX: 2 or 3 depending on the GPU; 2 before macOS 14 / iOS 17). `createTemporalUpscaler()` returns `nullptr` for a descriptor past that ratio, or one whose output is smaller than its input, because MetalFX would assert on them rather than fail.
  - Implemented on **Metal** with MetalFX's `MTLFXTemporalScaler` (macOS 13 / iOS 16 and later). MetalFX isn't linked. It's loaded at run time, so systems without it report no support. SDKs without it, such as Xcode 16's iOS Simulator SDK, build the backend without it.
  - MetalFX only writes private-storage textures, so the upscaler renders into an internal private texture and blits it into the caller's output. The output can therefore be any texture, including one you download.
  - Other backends report no support, and `createTemporalUpscaler()` returns `nullptr` there. FSR, DLSS and XeSS on Vulkan and DirectX 12 are future work.

### Tests
- `tests/platform/test_temporal_upscaler.cpp`: invalid descriptors are refused (zero sizes, a shrinking output, a ratio past the maximum scale), a descriptor at the maximum scale is accepted, and a uniform 32×32 frame upscaled to 64×64 keeps its colour everywhere. Both pass under Metal API validation. The tests skip where there's no support.

## [0.29.1] - 2026-11-14

### Fixed
- **Vulkan `Surface` on Linux always failed:** `createSurface(LinuxSurfaceInfo*)` returned `nullptr` for every X11 and Wayland window. `surface.cpp` checked `CAMPELLO_GPU_X11` / `CAMPELLO_GPU_WAYLAND` with `#if`, but only `device.cpp` defined them, so both platforms were compiled out. They now come from a header both files include (`src/vulkan/linux_wsi.hpp`). The legacy `createDefaultDevice(&surfaceInfo)` swapchain was never affected.

### Tests
- **Linux Surface tests** (`tests/platform/test_surface.cpp`): 11 X11 tests on real windows that read back presented pixels with `XGetImage`, and 7 Wayland tests on real `xdg_toplevel`s that check sizes and frame callbacks. Covered: interleaved windows, one command buffer presenting two windows, resize, a surface destroyed with a pending present, two raster threads, and a hidden window (unmapped X11 window, Wayland surface without a role) that must not stall a visible one. Each half skips when its display server isn't reachable. The tests use a vendored, generated `xdg-shell` protocol (`tests/platform/protocols/`). Verified on Intel (Mesa ANV) under GNOME Wayland and XWayland, on lavapipe, and on Xvfb + lavapipe (Ubuntu 24.04).
- Finding: with `FIFO` presentation, an unmapped X11 window's presents stalled a visible window on another thread for about 2 minutes. Surfaces use `MAILBOX` when the driver offers it, which avoids this, but a driver without `MAILBOX` would hit it. Apps should stop drawing windows that aren't shown.

## [0.29.0] - 2026-11-13

### Added
- **`Surface`: one presentable swapchain per native window** (`inc/campello_gpu/surface.hpp`), the first step towards multi-window apps. `Device::createSurface(nativeWindow, width, height)` can be called any number of times on one device. Each frame calls `acquireNextTexture()`, renders into the result, then `schedulePresent(commandBuffer)` before `submit()`. The present is tied to that command buffer, not to a device-wide slot like `scheduleNextPresent()`, so windows on separate raster threads can't present each other's images. Implemented on **Metal** (wraps a `CAMetalLayer`) and **Vulkan** (Android `ANativeWindow*`, Linux `LinuxSurfaceInfo*`; each surface owns its swapchain, acquire semaphores and frame fences, and one command buffer can present several surfaces in a single `vkQueuePresentKHR`). On **WebGPU** a surface is a `GPUCanvasContext` on its own `<canvas>` (pass a CSS selector), so one device can drive several canvases; the swapchain follows the canvas drawing-buffer size. On **DirectX 12** each surface is a flip-model `IDXGISwapChain3` on its own `HWND` (with its own back buffers and RTV heap) on the device's single queue: back buffers move PRESENT→RENDER_TARGET when a pass begins on them and back in `finish()`, and `submit()` calls `Present()` for every surface scheduled on that command buffer, so one command buffer can present several windows. A surface follows its window's client size unless created with (or `resize()`d to) an explicit size; a minimised or zero-sized window acquires nothing. DXGI allows one flip-model swapchain per `HWND`, so `createSurface()` returns `nullptr` for a window that already has one (e.g. the legacy `createDefaultDevice(hwnd)` swapchain). DX12 recording is still single-threaded per device (unlike Vulkan's per-device lock): encode one window at a time. The single-swapchain API (`createDefaultDevice(pd)`, `getSwapchainTextureView()`, `scheduleNextPresent()`) is unchanged.
- **Vulkan: several threads can record and submit on one device** (e.g. one raster thread per window). Recording is serialized per device: `createCommandEncoder()` holds a device lock until that command buffer is submitted (or the encoder / command buffer is dropped unsubmitted), recursive for the owning thread. The frames-in-flight ring and command pool assumed a single recording thread; two concurrent encoders could reset a descriptor pool another thread was still recording into. A thread that can't get the lock within the usual 3 s bound gets `nullptr` (skip the frame).
- **Vulkan: headless devices enable `VK_KHR_swapchain`** whenever the GPU supports it (previously only when created with a window), so `createDefaultDevice(nullptr)` can present through surfaces created later. Android builds now also link `libandroid`.

### Deprecated
- **`Device::scheduleNextPresent()` and `Device::getSwapchainTextureView()`** (documentation only; both keep working): use a `Surface` per window instead. The device-wide present slot is shared by every window and thread.

### Fixed
- **Vulkan `Surface` on Android after rotation/resize**: swapchains are now sized from the `ANativeWindow` (its current size) instead of `currentExtent`, which can still report the old size when the resize is handled; Android never reports such a swapchain out of date, so frames stayed cropped after rotating.

## [0.28.2] - 2026-11-12

### Fixed
- **Metal: instanced acceleration structures weren't made resident.** A top-level acceleration structure bound to a ray tracing (or compute) pass reaches its instances' bottom-level structures by address, and Metal requires each one to be declared with `useResource()`; only the top level was bound. Rays hit the geometry only while the system happened to keep the bottom levels resident, and missed everything once memory pressure paged them out (found with campello_renderer's path tracer after Intel Open Image Denoise allocated large CPU buffers). Top levels now remember their instances' structures (at creation and each build) and passes that bind them `useResource()` them all. Compute passes now also bind acceleration structures from bind groups (ray queries).

## [0.28.1] - 2026-11-11

### Fixed
- **Vulkan: `copyBufferToTexture()` ignored `bytesPerRow`** (always tightly packed), so padded rows (e.g. to the 256-byte alignment WebGPU requires) were read skewed. It now sets `bufferRowLength` for uncompressed formats.
- **Vulkan: anisotropic filtering overrode nearest filtering** (`maxAnisotropy > 1` with nearest filters filtered linearly; Metal ignores it). Anisotropy is now enabled only when both filters are linear.
- **Vulkan: depth-only render passes** (no color attachment, e.g. a shadow map) rendered over 1x1 pixels: the render area came from the color attachment only. It now comes from the depth attachment when there's no color attachment.
- **Vulkan: sampled depth attachments.** A depth attachment whose texture has `TextureUsage::textureBinding` is moved to `SHADER_READ_ONLY_OPTIMAL` when its pass ends (both the dynamic-rendering and the render-pass paths), the layout bind groups declare for textures; it stayed in the attachment layout. Found with campello_renderer's sun shadows on Mesa lavapipe.

## [0.28.0] - 2026-11-10

### Added
- **WebGPU push constants.** `RenderPassEncoder::setPushConstants()` was a no-op on WebGPU; it is now emulated with a uniform buffer bound with a dynamic offset in one extra bind group after the pipeline layout's own (`@group(N) @binding(0) var<uniform>`, N = `bindGroupLayouts.size()`, up to 256 bytes). Blocks go into a per-device ring of chunk buffers, written right before the command buffer is submitted. Lets Vulkan-style renderers (e.g. campello_widgets) run on the web unchanged apart from WGSL shaders.

### Fixed
- **WebGPU buffers with a map usage and a GPU usage.** `mapWrite`/`mapRead` combined with e.g. `vertex` (a "keep it host-visible" hint on Vulkan, used by campello_widgets' per-frame vertex buffers) created an invalid buffer, since WebGPU only allows MapWrite with CopySrc and MapRead with CopyDst. The map usage is now dropped for such buffers, which are written with queue writes.
- **WebGPU buffers whose size isn't a multiple of 4.** Uploads to such a buffer (e.g. three uint16 indices, 6 bytes) silently failed: WebGPU writes and copies whole 4-byte words, and the last word didn't fit. Buffers are now allocated in whole words (`getLength()` still reports the requested size). Found by campello_renderer's glTF tests in the browser.
- **Metal primitive topology.** Draws always used triangles, ignoring `RenderPipelineDescriptor::topology`; the pipeline now remembers its primitive type (point, line, line strip, triangle, triangle strip) and draw calls use it. Found by campello_renderer's line meshes.
- **Vulkan and DirectX vertex formats.** Vulkan mapped every non-float vertex attribute (and float matrices) to `R32G32B32_SFLOAT`; DirectX ignored `VertexAttribute::normalized` and had no 8/16-bit vec3 formats. Both now map every component type and count, with normalized integers as UNORM/SNORM (KHR_mesh_quantization) and the rest as UINT/SINT (e.g. a uint32 id attribute). 8/16-bit vec3 use the 4-component format (glTF pads them to 4 bytes). Found by campello_renderer's app shader programs.

## [0.27.1] - 2026-11-08

### Fixed

- **[Metal] Render pipelines now honour `cullMode` and `frontFace`.** Metal keeps these on the
  render command encoder, not in the pipeline state, and the backend never set them, so every
  pipeline drew both faces with no culling. `RenderPassEncoder::setPipeline` now applies the
  pipeline's cull mode and winding (cached per encoder). Vulkan and D3D12 already did.

## [0.27.0] - 2026-11-08

### Added

- **[WebGPU] Web build docs.** README covers building, serving and testing with Emscripten, and
  using the web backend (canvas selector, WGSL, blocking calls, what isn't available).
- **[WebGPU] Compute example** (`examples/wasm/compute.cpp`): SAXPY over a million floats,
  non-blocking readback checked against the CPU, and the GPU time.
- **[WebGPU] The universal tests run under Emscripten** (in Node) with `-DBUILD_TESTS=ON`, and in
  the WASM CI job.
- **[WebGPU] The full GoogleTest GPU suite runs in the browser.** `tests/platform/` is built for
  the web as `webgpu_gtest_suite` and runs in headless Chrome (247 tests: 203 pass, 44 skip for ray
  tracing and one threaded test), in CI too.
- **[WebGPU] JavaScript texture interop** (web only): `Device::getNativeWGPUDevice()`,
  `Device::createTextureFromWGPUTexture()`, and `Module.campelloGpu` in JavaScript
  (`importTexture`, `importTextureView`, `getJsObject`), so textures filled from video, images or
  other canvases can be used from C++.
- **[WebGPU] `-DCAMPELLO_GPU_WASM_JSPI=ON`** builds with JSPI instead of ASYNCIFY: about half the
  wasm size, for browsers with JSPI (Chrome/Edge 137+). CI builds and tests both.
- **[WebGPU] Browser test in CI.** `tests/webgpu/webgpu_browser_test` covers device creation,
  compute, buffer/texture readback, depth and MSAA passes, the canvas surface and resizing, and
  the error counter. `tests/webgpu/run_in_browser.mjs` runs it in headless Chrome, and the WASM CI
  job now runs it on every push. Locally: configure with `emcmake cmake -DBUILD_INTEGRATION_TESTS=ON`,
  then `ctest` (needs Node 22+ and Chrome).

### Changed

- **[WebGPU] Invalid render/compute pipelines return `nullptr`**, like on the other backends, instead
  of an object that fails later. Creation waits for WebGPU's validation result.
- **[WebGPU] `getMemoryInfo()` reports the device's tracked allocations** (`currentAllocatedSize`),
  and `hasUnifiedMemory` is now `false`, since CPU access on the web always goes through copies.
- **[WebGPU] Anisotropic samplers use linear mip filtering**, which WebGPU requires for anisotropy.
  If min/mag filtering isn't linear, anisotropy is dropped instead of creating an invalid sampler.
- **[WebGPU] The triangle example runs on the browser's requestAnimationFrame loop** and its
  canvas fills the window, following resizes and the device pixel ratio.

### Fixed

- **[WebGPU] `Buffer::download()` failed for `mapRead` buffers**, which can't be copy sources; they're
  now mapped directly. `mapWrite` buffers are written through a map, and unaligned uploads and
  downloads are handled.
- **[WebGPU] Cube textures didn't get 6 layers.** `ttCube` used `depth` as its layer count, unlike the
  other backends, so a cube created with `depth = 1` was invalid.
- **[WebGPU] `resolveQuerySet()` failed into buffers created without `queryResolve` usage**; it's now
  added implicitly.
- **[WebGPU] `createShaderModule()` with zero bytes returned `nullptr`**; it now gives an empty module,
  like the other backends.
- **[WebGPU] `getResourceMemoryStats().totalTrackedBytes` was always 0**, and query sets weren't counted.
- **[WebGPU] A second `Device::createDevice()` with the same `Adapter` failed**, because a WebGPU
  adapter can create only one device. The backend now requests a fresh adapter for the same GPU
  once the first one is used.

## [0.26.0] - 2026-11-08

### Changed

- **[WebGPU] Ported to Dawn's `emdawnwebgpu` Emscripten port** (`--use-port=emdawnwebgpu`),
  replacing the legacy `-sUSE_WEBGPU` binding that Emscripten deprecated and removed. Requires
  Emscripten 4.0.10 or later; CI now builds with 4.0.10. `wasm.cmake` exports the port flag and
  `-sASYNCIFY` to consumers, so apps linking `campello_gpu` no longer set them themselves.
- **[WebGPU] The library now creates its own adapter and device.** `Device::getAdapters()` returns
  the browser's adapter (previously always empty), `createDevice()` honours it, and the host page
  no longer has to pre-create a device in JavaScript. Every optional feature the adapter supports
  is requested, along with the adapter's full limits.
- **[WebGPU] Buffers and textures implicitly get the copy usages** that `upload()`/`download()`
  need on WebGPU, so the same code works as on the other backends.
- **[WebGPU] `createShaderModule(const uint8_t*, size)` accepts WGSL source bytes** instead of
  returning `nullptr`.
- **[WebGPU] `CommandEncoder::writeTimestamp()` is a no-op.** Encoder-level timestamps were
  removed from the WebGPU spec; use `BeginRenderPassDescriptor::timestampWrites`.

### Added

- **[WebGPU] `Feature::subgroupOperations`** (`subgroups`), now that the header defines it.
- **[WebGPU] `validationErrorCount()` counts uncaptured WebGPU errors**, which are also printed to
  stderr.
- **[WebGPU] `rgb10a2uint` texture format** and single-component 8/16-bit vertex formats.

### Fixed

- **[Metal] `Texture::download()` and `CommandEncoder::copyTextureToBuffer()` aborted under Metal API Validation.** Both called `synchronizeResource:` on buffers in shared storage, which Metal only allows for managed storage ("synchronizeResource: only applies when ... StorageModeManaged"). `Texture::download()`'s readback buffer is always shared, so the call is removed there; `copyTextureToBuffer()` now calls it only for managed buffers. Shared buffers are CPU-coherent once the command buffer completes, so results are unchanged. Found in campello_bim, whose viewport snapshot reads back a render target.
- **[WebGPU] `getPassPerformanceStats()` always read zero.** Each render and compute pass is now
  timed with pass timestamps (when `timestamp-query` is available), and the results are added
  once the GPU finishes the submitted work. `getGPUExecutionTime()` uses the same data.
- **[WebGPU] MSAA pipelines were silently single-sampled**: `RenderPipelineDescriptor::sampleCount`
  was ignored.
- **[WebGPU] The canvas swapchain was fixed at 800×600.** It now matches the canvas size and
  follows resizes, using the browser's preferred canvas format.
- **[WebGPU] `submit()` presented after every submission.** The browser presents the canvas once
  per frame by itself.
- **[WebGPU] Depth/stencil attachments without a stencil (or depth) aspect, or marked read-only,
  failed validation** because load/store ops were always set.
- **[WebGPU] 2D textures with several layers got a 2D default view** (invalid) instead of a
  2D-array view.
- **[WebGPU] The WASM example page never loaded its script.** The build copied `index.html` over
  Emscripten's output, leaving the raw `{{{ SCRIPT }}}` placeholder; it's now a `--shell-file`.
- **[WebGPU] `wasm.cmake` declared the library `SHARED`**, which CMake silently built as static
  with a warning. It's now `STATIC`.

## [0.25.0] - 2026-11-05

### Added

- **UWP support on DirectX, including Xbox in Developer Mode.** Configure with
  `CMAKE_SYSTEM_NAME=WindowsStore`. Tested on an Xbox Series X and a Windows PC.
- **`Device::createDefaultDeviceForCoreWindow(coreWindow, width, height)`** presents into a CoreWindow,
  because UWP has no HWND. It was removed in 0.23.2 because the GDK doesn't need it; it's back for UWP only.
  The swapchain keeps its size and stretches to fill the window.

### Changed

- **Device creation falls back from feature level 12_0 to 11_0.** UWP on Xbox Series X only exposes 11_0.
  This also lets the device be created on PC hardware limited to 11_0, which wasn't possible before.

### Fixed

- **`Device::getPassPerformanceStats()` always read zero on DirectX** because nothing fed it. It now reports
  each command buffer's GPU time, in the render pass fields. This covers the whole command list, not
  individual passes.

## [0.24.1] - 2026-09-03

### Fixed

- **`ShaderStage` had no bitwise operators**, despite its own doc comment documenting it as a combinable bitmask (`entry.visibility = ShaderStage::vertex | ShaderStage::fragment;`) — a scoped `enum class` gets no implicit bitwise operators from the language, so the documented usage never actually compiled. Surfaced downstream in `campello_widgets` while wiring up a bind group visible to both the vertex and fragment stages. Added `operator|`, `operator&`, and `operator|=`.

## [0.24.0] - 2026-08-31

### Added

- **MSAA support** (`RenderPipelineDescriptor.sampleCount`, `resolveTarget`) — WebGPU-shaped multisample plumbing across the Metal and Vulkan backends, used by `campello_widgets`' `Path.fillType()` antialiasing. Metal wires `sampleCount` into pipeline state creation; Vulkan wires `resolveTarget` through both the `VK_KHR_dynamic_rendering` path and the traditional `vkCmdBeginRenderPass`/`VkFramebuffer` fallback path (`buildRenderPass()`, the pipeline-compatibility render pass, the draw-time render pass/framebuffer, `RenderPassKey`'s cache key, and `RenderPassEncoder::end()`'s layout tracking).

### Fixed

- **[Metal] `createTexture()` forced `StorageModeManaged` on MSAA textures**, which Metal's validator rejects (multisample textures require `StorageModePrivate`) — aborted on Intel integrated GPUs.
- **[Metal] `Texture::createView()` called `newTextureView()` on a multisampled texture**, which Metal disallows entirely regardless of storage mode. Fixed via an identity-view fast path through the existing `TextureView::fromNative()`.
- **[Vulkan] `resolveTarget` was only wired into the `VK_KHR_dynamic_rendering` path.** Devices without that extension (e.g. Adreno 618, Vulkan 1.1, no ext) fall back to traditional `vkCmdBeginRenderPass`/`VkFramebuffer`, which never got a resolve attachment — silently produced a blank (never-resolved) result on real hardware, with no error anywhere.
- **[Metal] `MTLDepthStencilState` was only ever built from `depthWriteEnabled`/`depthCompareFunction`** — `descriptor.depthStencil->stencilFront`/`stencilBack` were read from the public API but never applied to the `MTLDepthStencilDescriptor`, so any pipeline requesting stencil ops silently got Metal's default (stencil test always passes, no stencil writes). Fixed by wiring `frontFaceStencil`/`backFaceStencil` via new `toMTLStencilDescriptor()`/`toMTLStencilOp()`.
- **[Vulkan] `StencilOp`'s declared enum order didn't match `VkStencilOp`'s real spec values** (e.g. `StencilOp::incrementWrap`, value 4, cast to `VK_STENCIL_OP_DECREMENT_AND_CLAMP`, also value 4) — a raw `static_cast` was silently applying the wrong stencil operation. Fixed with a real translation function (`toVkStencilOp()`), matching the pattern the DirectX backend already used correctly. Also added `VK_DYNAMIC_STATE_STENCIL_REFERENCE` to the pipeline's dynamic state list, required for `RenderPassEncoder::setStencilReference()` to be valid to record against a pipeline that has depth-stencil state at all (previously only the static reference=0 baked into the pipeline took effect).
- **[Windows/DirectX] MSAA support (`RenderPipelineDescriptor.sampleCount`, `ColorAttachment.resolveTarget`) was completely unimplemented** — the Metal/Vulkan work above never touched `src/directx/*`. `Device::createRenderPipeline()` hardcoded `SampleDesc.Count = 1` regardless of `sampleCount`, and no `ResolveSubresource` call existed anywhere in the backend, so a resolve target silently received no content at all. Fixed: `createRenderPipeline()` now honors `sampleCount`, and `RenderPassEncoder::end()` performs a real `ResolveSubresource`, correctly sequenced through the `RESOLVE_SOURCE`/`RESOLVE_DEST` states D3D12 requires — mirrors the Vulkan backend's resolve handling. Verified on real hardware (Intel Iris Graphics 550): a resolve-only clear and a real MSAA draw both now produce the exact expected resolved pixel content, in both Release and D3D12-debug-layer-enabled Debug builds.
- **[Windows/DirectX] `Texture::download()` hardcoded its transition barrier's before/after state to `D3D12_RESOURCE_STATE_COMMON`**, ignoring `TextureHandle::currentState` entirely — wrong for any texture just used as a render target (left in a shader-readable state, not `COMMON`), and left the tracked state stale afterward so the *next* pass reusing that texture could barrier from the wrong assumed state (surfaced as a D3D12 debug-layer resource-barrier mismatch). Pre-existing, general bug unrelated to MSAA — just never previously exercised by a texture that's downloaded after rendering and then reused in a later pass. Fixed by reading/restoring the real `currentState` instead of hardcoding `COMMON`. Verified on real hardware: the exact repro that surfaced this (clear → download → draw → download → clear → download, same textures reused throughout) now runs clean with zero debug-layer warnings and exactly correct pixel values at every step.

Stencil fixes verified via `campello_widgets`' `Path.fillType()` (stencil-then-cover fill) gallery demo, screenshot-checked on macOS/Metal and a physical Android/Vulkan device. MSAA verified via macOS/Metal gallery screenshot (585/585 tests passing) and Android/Vulkan on-device screenshot plus a scroll-stress pass with no crash/corruption.

## [0.23.2] - 2026-08-24

### Added

- **`CAMPELLO_GDK_GAMING_DESKTOP` CMake option and `build-windows-gdk` CI job** — compiles the DirectX 12 backend under `WINAPI_FAMILY=WINAPI_FAMILY_GAMES` using the stock Windows SDK, as a partition-conformance check. Note: despite the option's name, this does **not** correspond to Microsoft GDK's Gaming.Desktop.x64 target — verified this session against the real, free, public Microsoft GDK (installed via `winget install Microsoft.Gaming.GDK`) that Gaming.Desktop.x64 actually uses `WINAPI_FAMILY_DESKTOP_APP` and needs no special handling at all; `campello_gpu` already builds, links, and passes its full integration-test suite unmodified under the real `Gaming.Desktop.x64` MSBuild platform. `WINAPI_FAMILY_GAMES` is the real Xbox **console** partition (part of the non-public GXDK, which this project has no access to), so this option/CI job is a best-effort stand-in check for that partition using only the stock SDK's copy of the same macro — see `TODO.md`'s "Windows / Xbox (Microsoft GDK) partition support" section for the full writeup.

### Fixed

- **[Windows/DirectX] `TextureView::fromNative(nullptr)` returned `nullptr` instead of a wrapper object**, unlike every other backend (Vulkan/Metal/WebGPU all construct the wrapper unconditionally, treating a null native handle as a degenerate-but-legal input). Fixed by removing the early return.
- **[Windows/DirectX] `Device::createPipelineLayout()` failed (`nullptr`) for any `PipelineLayoutDescriptor` with two or more bind group layouts.** `Device::createBindGroupLayout()` always stamps its descriptor ranges' `RegisterSpace` at `0`, so two layouts each starting their own bindings at register 0 (the normal case) collided on the same `(register, space)` slot once composed into one root signature — `D3D12SerializeVersionedRootSignature` rejects that as an overlapping binding. Fixed by stamping each layout's ranges with `RegisterSpace` set to its position within `PipelineLayoutDescriptor::bindGroupLayouts` when building the root signature, matching the `spaceN` HLSL shaders compiled against this API are expected to declare per group.
- **[Windows/DirectX] `Texture::createView()` ignored `baseMipLevel`/`baseArrayLayer` for render-target views**, always reusing the texture's single pre-created mip-0/layer-0 RTV regardless of what subresource the view actually requested — a view onto mip level 1 of a render target rendered into mip level 0 instead. Fixed by allocating a proper per-subresource RTV (from the same `rtvExtraHeap` used by mipmap generation) whenever the requested view isn't the default mip-0/layer-0 one, with lifetime cleanup on `~TextureView()` via a new `TextureViewHandle::rtvExtraIndex`.
- **[Windows/DirectX] A Windows SDK bug left `HMONITOR` undeclared when compiling under `WINAPI_FAMILY_GAMES`** (`windef.h` only declares it under `WINAPI_PARTITION_APP`/`WINAPI_PARTITION_SYSTEM`, and `dxgi.h`'s own fallback only fires for `WINVER < 0x0500` — neither holds under `WINAPI_FAMILY_GAMES`), cascading into nonsensical MSVC parse errors at `DXGI_OUTPUT_DESC`'s `HMONITOR Monitor;` field. Fixed with a manual `typedef HANDLE HMONITOR` guarded to that partition, per a confirmed Microsoft Q&A report of the same issue.
- **[macOS/Metal] `pendingPresentDrawable` was read/released/retained/stored from both the raster thread and the UI thread** (`drawInMTKView:`'s skipped-frame path) with no synchronization, letting the two threads double-release the same drawable and crash later inside Metal's own `presentDrawable:` completion machinery. Guarded with a mutex. Added a TSan build profile and a concurrency regression test (`test_device_present_race.cpp`) that reproduces the race against real drawables from an off-screen `CAMetalLayer`.
- **[macOS/Metal] `RenderPassEncoder::setScissorRect()` truncated x/y/width/height independently**, which only ever shrinks the right/bottom edge. Now rounds outward (floor/ceil) so thin content isn't asymmetrically clipped.

All four DirectX fixes above were verified by building and running `campello_gpu_integration_tests.exe` against real hardware (Intel Iris Graphics 550) both before and after: the pre-fix build reproduces all three test failures (confirmed pre-existing, not introduced by the GDK-partition work), and the post-fix build passes all 205 non-skipped integration tests, including under the real Gaming.Desktop.x64 GDK platform.

## [0.23.1] - 2026-08-17

### Fixed

- **[Windows/DirectX] `Device::createTexture()` ignored the caller-supplied contract that `depth` is irrelevant for `TextureType::ttCube`** (the Vulkan backend hardcodes 6 array layers for cube textures regardless of `depth`, and every campello_renderer call site relies on that) — DirectX instead took `depth` literally, so a cube texture created with `depth=1` ended up with `DepthOrArraySize=1`. Per-face uploads then computed out-of-range subresource indices (`CalcSubresource` against a resource with far fewer subresources than the code assumed), which escalated to `DXGI_ERROR_DEVICE_HUNG` via the D3D12 debug layer's `GetCopyableFootprints`/`CopyTextureRegion` "Subresource is too large" errors. Also never special-cased `ttCube`/`ttCubeArray` in the SRV-creation switch, always falling into the generic Texture2D/Texture2DArray path and producing an SRV of the wrong `D3D12_SRV_DIMENSION`. Now hardcodes 6 array layers for `ttCube` (matching Vulkan) and emits `D3D12_SRV_DIMENSION_TEXTURECUBE`/`TEXTURECUBEARRAY` SRVs.

- **[Windows/DirectX] `Device::createBindGroup()` couldn't guarantee contiguous descriptor-heap slots for a BindGroup with 2+ non-sampler entries.** It called `allocSrvIndex()` once per entry, whose LIFO free-list reuse can hand back non-adjacent indices — but a root-signature descriptor table's ranges must be physically contiguous in heap-write order, since `SetGraphicsRootDescriptorTable` is bound with a single base GPU handle and every subsequent range is read as adjacent to it. This misaligned every table entry after the first, surfacing as D3D12 debug-layer errors like "descriptor of type CBV... mismatching types" (expected SRV) or "resource dimensions (UNKNOWN)... expected TEXTURECUBE" and "has not been initialized" — traced to the IBL-bake bind group (CBV then SRV-CUBE), reproducibly escalating to `DXGI_ERROR_DEVICE_HUNG`. Fixed by reserving one contiguous run up front via a new `allocSrvIndexRange(count)` (scans `srvFreeSlots`, now a `std::set<UINT>` instead of a `std::vector`, for a contiguous run of free indices before falling back to bump-allocating) instead of N independent `allocSrvIndex()` calls.

- **[Windows/DirectX] `Device::createBindGroup()` had the identical contiguity bug for sampler entries, plus samplers had no non-shader-visible staging heap.** For a BindGroup with 2+ distinct `Sampler` entries (e.g. the combined PBR material bind group, 8 sampler entries), `createBindGroup()` only ever kept the *last* sampler's descriptor as the whole sampler table's base GPU handle — every other range in the table read uninitialized descriptors ("Descriptor Range... of type D3D12_DESCRIPTOR_RANGE_TYPE_SAMPLER has not been initialized"). Root cause was two-fold: `createSampler()` wrote each Sampler's canonical descriptor directly into the shader-visible `samplerHeap` (unsafe as a `CopyDescriptorsSimple` source on this hardware — the same CPU write-only/write-combined restriction already documented for `srvStagingHeap` applies equally to sampler heaps), and there was no per-BindGroup contiguous-range allocator for samplers the way `allocSrvIndexRange()` provides for SRVs/CBVs. Added a non-shader-visible `samplerStagingHeap` (samplers now write their canonical descriptor there) and `allocSamplerIndexRange(count)`/`samplerFreeSlots`/`recycleSamplerSlots()`, mirroring the SRV scheme exactly; `createBindGroup()` now copies each sampler entry into one reserved contiguous run of the shader-visible `samplerHeap` instead of reusing Sampler objects' own slots directly.

- **[Windows/DirectX] `CommandEncoder::beginRenderPass()` silently dropped any color attachment with a null `view`**, instead of treating it as "render to the device's own swapchain" — the convention `campello_renderer`'s `Renderer::render()` (no-arg overload, used on Windows/Android) relies on, and which the Vulkan backend already honors (see its `isSwapchain`/`hasExplicitView` handling in `beginRenderPass()`). Combined with `createCommandEncoder()`/`CommandEncoder::finish()`/`Device::submit()` *unconditionally* transitioning and presenting the current swapchain backbuffer on every single command encoder — even ones with no swapchain-targeting render pass at all — the PRESENT↔RENDER_TARGET barriers stayed internally self-consistent (so the D3D12 debug layer never flagged anything), while the actual presented backbuffer was never bound as a render target, cleared, or drawn into: a permanently black window with zero validation errors. Fixed by binding and clearing the current backbuffer's RTV directly inside `beginRenderPass()` when a color attachment has no view (mirrors the CPU-descriptor computation `Device::getSwapchainTextureView()` already does). The unconditional transition/present-on-every-encoder behavior itself was left as-is — harmless now that the backbuffer is actually rendered into, and out of scope for this fix.

- **[Windows/DirectX] The swapchain was never actually resized on a window resize**, crashing the app with `STATUS_ACCESS_VIOLATION`/a debug-layer fail-fast exit. The only code that resized the DirectX swapchain buffers lived inside `Device::getSwapchainTextureView()` — which the null-view `beginRenderPass()` fix above made dead code, since nothing calls it on Windows anymore. Once `beginRenderPass()` started actually binding and drawing into the backbuffer, a real window resize left the depth buffer (recreated fresh by `campello_renderer::Renderer::resize()`) and the color backbuffer (still the OLD size) as mismatched render-pass attachments. Fixed by moving the resize-detection logic into a new `DeviceData::ensureSwapchainSize()`, called at the very top of `createCommandEncoder()` — *before* it records that frame's PRESENT→RENDER_TARGET barrier against `renderTargets[frameIndex]`, since resizing later (e.g. inside `beginRenderPass()`) would leave that barrier referencing an already-released, stale resource pointer.

- **[Windows/DirectX] The DSV (depth-stencil view) descriptor heap — a fixed 32 slots — was a pure bump allocator with zero reclamation**, permanently leaking one slot per depth `Texture` for the lifetime of the `Device`. `campello_renderer::Renderer::resize()` creates a brand-new depth texture (and thus a new DSV) on every resize event; combined with the Windows example calling `renderer->resize()` synchronously on every `WM_SIZE` (Win32 dispatches dozens of these per second during a live drag-resize, all from inside the OS's own nested modal loop, with no frame actually submitted in between to let reclamation catch up), a single continuous drag-resize exhausted the heap almost instantly. Symptom was unusually hard to diagnose: the process vanished instantly with no WER "Application Error" report and no System-log TDR event — the D3D12 debug layer, on hitting `CreateDepthStencilView` with an out-of-bounds handle, fail-fast-terminates via `RaiseException(STATUS_FATAL_APP_EXIT)`, a deliberate hard exit that bypasses normal AppCrash reporting. Fixed with proper slot reclamation (`allocDsvIndex()`/`freeDsvSlots()`/`recycleDsvSlots()`, mirroring the existing `rtvExtraIndex` pattern exactly, `TextureHandle::dsvIndex` freed in `~Texture()`) and a bump from 32 to `DeviceData::kDsvHeapCapacity` (256) slots.

- **[Windows/DirectX] The shader-visible sampler descriptor heap was only 128 slots with no exhaustion guard**, silently corrupting memory once exceeded rather than failing cleanly. `campello_renderer` rebuilds every combined per-material `BindGroup` fresh on each `render()` call (no cross-frame caching — see its own doc comment on why), each with up to 8 sampler entries; a model with more than ~16 materials already needed more than 128 slots live at once. Confirmed via a real "load a second, more complex model" reproduction under `cdb.exe`: `ID3D12Device::CopyDescriptorsSimple: ... does not refer to a location in a descriptor heap. DestDescriptorRangeStart is the issue`. Fixed by raising the heap to `DeviceData::kSamplerHeapCapacity` (2048 — D3D12's hard ceiling for a shader-visible sampler heap, `D3D12_MAX_SHADER_VISIBLE_SAMPLER_HEAP_SIZE`) and adding a bounds check to `allocSamplerIndexRange()` (returns `UINT(-1)` on exhaustion, mirroring `allocRtvExtraIndex()`'s existing pattern) that `createBindGroup()` now checks and fails cleanly on instead of writing descriptors past the heap.

- **[Windows/DirectX] `CommandEncoder::generateMipmaps()` permanently leaked one SRV, one RTV-extra, and one sampler descriptor-heap slot per mip level, forever, for every texture ever mipmapped** — `allocSrvIndex()`/`allocRtvExtra()`/`allocSamplerIndexRange()` were all called with no matching free. `allocRtvExtra()`'s own doc comment even said as much: "where the caller doesn't wrap the allocation ... to free it ... later". Harmless for a handful of small textures, but `campello_renderer` calls this every frame on its `opaqueSceneTexture` (used for `KHR_materials_transmission` screen-space refraction, sized to the full render target with a full mip chain — up to 11 levels at 1280×720) — this alone leaked 3 descriptor-heap slots per mip level *per frame*, exhausting the (then 1024-slot) RTV-extra heap within seconds of continuous rendering. Fixed by switching from the transient `allocRtvExtra()` convenience wrapper to `allocRtvExtraIndex()`/`rtvExtraCpuAt()` directly (so the index is available to free) and calling `freeSrvSlots()`/`freeRtvExtraSlots()`/`freeSamplerSlots()` at the end of each iteration/call — safe even though the GPU hasn't executed the command list yet, since these queue into the current generation's pending-free list and only become reusable once `beginFrameRing()` confirms that generation's fence has signaled, by which point the mip-blit draw has long finished reading them (the same pattern `BindGroup::~BindGroup()` already relies on).

- **[Windows/DirectX] `CommandEncoder::generateMipmaps()`'s internal downsample pixel shader computed its sample UV from `Texture2D::GetDimensions()` on an SRV restricted to a single source mip (`MostDetailedMip`/`MipLevels=1`)**, relying on that call correctly returning the *view-relative* size rather than the underlying resource's absolute mip-0 size — an API-semantics detail this shader (uniquely in this codebase, target `ps_5_0` via the legacy FXC `D3DCompile`, not the `ps_6_0`/DXC path everything else uses) never had verified. If `GetDimensions()` returned the full resource's mip-0 size regardless of `MostDetailedMip`, only the *first* downsample step in a chain would happen to compute the correct UV scale (by coincidence, since destination size equals source-size×0.5 there); every subsequent step would then sample a shrinking corner of the source instead of its full extent, producing degenerate (not properly blurred) mip content beyond mip 1. Fixed by passing the known-correct destination pixel size directly via a root-constant pair (`D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS`, register `b0`) instead of relying on `GetDimensions()`.

## [0.23.0] - 2026-08-13

### Added

- **`Texture::createView()` gains an explicit `mipLevelCount` parameter** (all backends: Vulkan, Metal, DirectX, WebGPU). Defaults to `-1` ("all remaining levels from `baseMipLevel`", the prior behavior) — the right choice for a view that will be *sampled*. A render-pass color/depth attachment view requires exactly one mip level; passing `1` here is what makes that shape expressible instead of always defaulting to the full remaining chain.
- **`systems::leal::campello_gpu::validationErrorCount()` / `resetValidationErrorCount()`** (`campello_gpu/validation_diagnostics.hpp`) — lets a test assert "zero Vulkan validation errors fired" programmatically instead of a human reading stderr. Real counter in `CAMPELLO_GPU_VALIDATION=ON` builds (backed by the existing `VkDebugUtilsMessengerEXT` callback); hardcoded to `0` otherwise, since no messenger is installed to observe anything.

### Fixed

- **[Linux/Vulkan] `CommandEncoder::beginRenderPass()`'s dynamic-rendering offscreen path always transitioned the target image's layout with `oldLayout = VK_IMAGE_LAYOUT_UNDEFINED`**, even when the pass's `loadOp` was `load` (i.e. the caller explicitly wants this pass's writes preserved on top of existing content — `IDrawBackend::beginOffscreenPass(preserve_content=true)`, used by campello_widgets' `RenderDrawSurface` for incremental multi-frame canvas accumulation). `UNDEFINED` as `oldLayout` is a hint that the driver is free to discard the image's prior contents during the transition — correct for a genuinely first-use or intentionally-cleared pass, but wrong once the image has already gone through a previous offscreen pass (`RenderPassEncoder::end()` always leaves it in `SHADER_READ_ONLY_OPTIMAL` afterward). On real hardware this visibly discarded fragments of previously-written content: a freehand drawing surface accumulating stroke segments across many frames rendered as a broken/dotted line instead of solid, and content wiped by a prior `clear()` pass could resurface on a later write. The traditional (non-dynamic-rendering) render-pass path already handled this correctly (`buildRenderPass()`'s `initialLayout` already switches on `loadOp`); this brings the dynamic-rendering manual-barrier path up to the same correctness, using `oldLayout = SHADER_READ_ONLY_OPTIMAL` / `srcAccessMask = VK_ACCESS_SHADER_READ_BIT` whenever `loadOp == load`. Verified fixed on Intel Iris Graphics 550 (Mesa, dynamic rendering) — the only current caller of `preserve_content=true` is campello_widgets' draw-surface incremental update, so the fix is narrowly and safely scoped.

- **[Linux/Vulkan] `Texture`/`TextureView` destructors could destroy a still-in-use GPU resource.** `Device::submit()` is pipelined (`kFramesInFlight`-deep, doesn't block), so a `Texture`/`TextureView` could be dropped (e.g. `ImageCache` replacing a cached entry) microseconds after a frame that referenced it was submitted but before the GPU actually finished — `vkDestroyImage`/`vkDestroyImageView`/`vkFreeMemory` ran immediately and unconditionally, tripping `VUID-vkDestroyImage-image-01000`/`VUID-vkDestroyImageView-imageView-01026` under validation layers (real UB without them). Fixed by queuing the raw handles into a new `DeviceData::pendingTextureDestroys` ring, drained once `beginFrameRing()`/`Device::~Device()` prove the GPU is done with that generation — mirroring `genCommandBuffer[]`'s existing lifetime pattern. Found and fixed alongside a second, related bug: `TextureView::~TextureView()` reached through `ownerTexture->deviceData` to queue its own deferred destroy, but a `TextureView`'s lifetime is independent of its owning `Texture`'s — dropping the `Texture` first left `ownerTexture` dangling, crashing with `SIGSEGV`. `TextureViewHandle` now carries its own `deviceData`, copied at creation time instead of derived through `ownerTexture` at destroy time. Verified under AddressSanitizer: the dangling-pointer crash reproduces deterministically as `heap-use-after-free` on the pre-fix code and is clean after.

- **[Linux/Vulkan] `CommandEncoder::generateMipmaps()` only ever blitted array layer 0** — a single hardcoded `VkImageBlit` region regardless of how many layers the texture had, so mipmapping a cubemap or array texture left every face/layer past the first with uninitialized memory in its higher mips. Now issues one region per array layer. Also fixed the per-mip layout bookkeeping: it read a stale whole-texture `currentLayout` scalar on iterations after the first (that scalar is only updated once, after the whole loop finishes) and restored the final mip to `GENERAL` instead of `SHADER_READ_ONLY_OPTIMAL`, leaving it not actually sampling-ready.

- **[Linux/Vulkan] `CommandEncoder::copyBufferToTexture()` could claim the wrong `oldLayout`** for a multi-call upload targeting different subresources of the same texture (e.g. one call per cubemap face) — it read the shared whole-texture `currentLayout` scalar, which a *previous* call's barrier may have already advanced, even though the subresource this call targets was never actually touched and is genuinely still `VK_IMAGE_LAYOUT_UNDEFINED`. Tripped `VUID-vkCmdDraw-None-09600` the first time something sampled an "untransitioned" face. Now unconditionally uses `VK_IMAGE_LAYOUT_UNDEFINED`, which is always valid here since the call fully overwrites the subresource's contents regardless of what came before.

- **[Linux/Vulkan] Offscreen render-pass barriers always targeted subresource (mip 0, layer 0)**, even when the attachment view targeted a different mip/layer (e.g. one face of a cubemap render target) — `CommandEncoder::beginRenderPass()`'s entry barrier and `RenderPassEncoder::end()`'s exit barrier both hardcoded `{ 0, 1, 0, 1 }`. Every other subresource of the owning image was silently left untransitioned. Now threads the view's actual `baseArrayLayer`/`baseMipLevel` (new fields on `TextureViewHandle`, set by `Texture::createView()`) through to both barriers via new `RenderPassEncoderHandle::offscreenBaseArrayLayer`/`offscreenBaseMipLevel` fields.

- **[Linux/Vulkan] `Buffer::upload()` could violate `VUID-VkMappedMemoryRange-size-01390`** — both `vkMapMemory()`'s offset and `vkFlushMappedMemoryRanges()`'s range must be `nonCoherentAtomSize`-aligned in general, which a raw `[offset, offset+length)` write (e.g. a 372-byte uniform buffer update) doesn't generally satisfy. Now rounds the mapped/flushed range outward to the atom boundary (a new `DeviceData::nonCoherentAtomSize`, cached from `VkPhysicalDeviceLimits` at device creation), clamped to the allocation so it never runs past the end of memory; the actual `memcpy` still only ever touches the caller's real range.

- **[Linux/Vulkan] `Device::createSampler()` unconditionally enabled anisotropic filtering**, violating `VUID-VkSamplerCreateInfo-anisotropyEnable-01071` (requires `maxAnisotropy` in `[1.0, maxSamplerAnisotropy]` whenever enabled) for any caller that left `SamplerDescriptor::maxAnisotropy` at its zero-value default (no default member initializer — "set to 1.0 to disable" per its own doc comment). Now only enables anisotropy when `maxAnisotropy > 1.0`.

- **[Linux/Vulkan] `Device::createRenderPipeline()` always used the device's swapchain surface format for a pipeline's color target**, even for offscreen pipelines or headless devices with no window at all (`surfaceFormat.format == VK_FORMAT_UNDEFINED`) — crashed Mesa's Intel ANV driver inside `vkCreateGraphicsPipelines`. Now prefers the pipeline descriptor's own color target format.

- **[Linux/Vulkan] `Device::createBindGroupLayout()`/`createBindGroup()` didn't track each binding's declared descriptor type**, so a caller reusing one binding number for two different resource kinds across pipeline variants (valid on Metal's separate argument-index spaces, invalid on Vulkan's single per-binding-type descriptor set model) corrupted or validation-rejected the bind group. Now skips entries that don't match the binding's declared type.

- **[Linux/Vulkan] `Device::submit(commandBuffer, fence)` didn't retain the submitted `CommandBuffer`** — callers commonly pass a temporary straight into `submit()`; without retaining it, its destructor ran synchronously and called `vkFreeCommandBuffers`/`vkDestroyQueryPool` on a buffer the GPU was still executing asynchronously. Also now chains a semaphore signal into the device's own internal frame-ring fence when a caller supplies its own external fence for a swapchain submission, fixing a real VUID violation where the internal fence stayed permanently signaled and the next acquire reused a semaphore whose previous wait was never consumed.

- **[Linux/Vulkan] The persistent descriptor pool (long-lived `persistent=true` bind groups) only reserved `SAMPLED_IMAGE`/`SAMPLER` capacity, never `UNIFORM_BUFFER`** — any buffer entry written into a persistent bind group at a texture-declared binding was silently dropped by `createBindGroup()`'s type filter, so nothing had exercised the gap until a real uniform buffer write hit it (`vkAllocateDescriptorSets()` failure). Now reserves `UNIFORM_BUFFER` capacity too.

- **[Linux/Vulkan] A texture's default `VkImageView` (created alongside every `Texture`) picked `VK_IMAGE_VIEW_TYPE_2D` for `TextureType::ttCube`** instead of `VK_IMAGE_VIEW_TYPE_CUBE` — harmless as long as cube textures were only ever sampled through an explicitly-created `TextureView`, but broke the first caller binding a cube `Texture` directly (`VUID-vkCmdDrawIndexed-viewType-07752`).

- **[macOS/DirectX/WebGPU] `createBindGroup()` still used the old single-parameter signature** after the persistent-pool bool was added to `Device::createBindGroup()`'s declaration, breaking the iOS/macOS and wasm CI builds.

- **[macOS/DirectX/WebGPU] `validationErrorCount()`/`resetValidationErrorCount()` were undefined symbols** outside Vulkan builds — only `src/vulkan/device.cpp` defined them, so any test target linking against the Metal, DirectX, or WebGPU backends (e.g. the macOS integration tests) failed to link. Added a shared always-zero fallback, wired into `ios.cmake`, `macos.cmake`, `windows.cmake`, and `wasm.cmake`.

- **[macOS] `Texture::createView()` left Metal's array-layer "all remaining" sentinel unresolved**, passing `UINT32_MAX` straight into `NS::Range` and tripping Metal's argument validation — only the matching mip-level sentinel was being resolved. Also, `depth24plus_stencil8` was cast directly to Metal's optional/Intel-only `Depth24Unorm_Stencil8`, which paravirtualized CI devices don't support; a new `toMTLPixelFormat()` substitutes the always-supported `Depth32Float_Stencil8` on devices lacking the optional format, matching WebGPU's "depth24plus" semantics.

- **[macOS] `Texture::createView()` picked `MTL::TextureType2D` whenever `dimension` was left at its `tt2d` default**, even when the resolved slice range spanned more than one array layer — Metal requires a `Type2D` view's slice range length to be exactly 1, so viewing "all remaining layers" of an array texture aborted. Now resolves the array layer count first and promotes to `Type2DArray` when it's `>1`, mirroring the check `Device::createTexture()` already uses at creation time.

### Known Issues

- **[Linux/Vulkan] Swapchain image acquire→first-write `WRITE_AFTER_READ` hazard.** Enabling `VK_VALIDATION_FEATURE_ENABLE_SYNCHRONIZATION_VALIDATION_EXT` reports a `WRITE_AFTER_READ` hazard on `vkQueueSubmit()`: the color-attachment-write layout transition after `vkAcquireNextImageKHR()` doesn't include `VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT` in its `srcStageMask`, so it doesn't synchronize with the prior acquire read. Not caught by default validation (only surfaces with synchronization validation explicitly enabled) and hasn't visibly corrupted a frame on the one driver tested (Intel Iris Graphics 550, Mesa) — but it's a real, reproducible gap, not a false positive. Not yet fixed; needs either an image barrier with the right `srcStageMask` or a `VK_SUBPASS_EXTERNAL` dependency at render-pass begin.
- **[Linux/Vulkan] `Device::createShaderModule()`/`Device::createComputePipeline()`/`Device::createRenderPipeline()` crash (`SIGSEGV`) on empty/invalid SPIR-V bytecode** instead of returning `nullptr`. The Vulkan validation layer correctly reports `VUID-VkShaderModuleCreateInfo-codeSize-01085`/`-pCode-08738` first, but the local driver (Mesa/Intel ANV) doesn't abort on the validation error and the code crashes attempting to use the resulting invalid handle. Reproduces in isolation (`ShaderModule.CreateWithEmptyBytesReturnsNonNull` and four related `RenderPipeline`/`ComputePipeline` tests), confirmed unrelated to any change in this release — pre-existing, just not previously exercised under validation layers. Not yet fixed; needs an explicit `codeSize > 0`/magic-number check ahead of the driver call, mirroring the null-check pattern `createComputePipeline()` already uses for a null module/layout.

## [0.22.1] - 2026-08-07

### Fixed

- **[Linux/Vulkan] `Device::createComputePipeline()` crashed on a null compute module or a null layout** — unlike `createRenderPipeline()`, it unconditionally dereferenced `descriptor.compute.module->native` and `descriptor.layout->native`. Now null-checks the module (returns `nullptr`, matching the DirectX backend's existing behavior) and falls back to an internally-created empty `VkPipelineLayout` when `descriptor.layout` is absent, mirroring `createRenderPipeline()`'s established pattern — including ownership tracking (`ComputePipelineHandle::ownsPipelineLayout`) so the destructor only destroys layouts it actually created.

- **[Linux/Vulkan] `getAddressMode()`/`getCompareOp()`/`pixelFormatToNative()` had no `default:` case**, falling off the end of a non-`void` function — undefined behavior that GCC compiles to a trap instruction. Concretely triggered because `SamplerDescriptor::addressModeU/V/W` had no default member initializer: a zero-initialized `SamplerDescriptor{}` produced `WrapMode(0)`, not a valid enumerator (real values are the GL wrap-mode constants 10497/33071/33648), crashing `getAddressMode()` with `SIGILL` the moment any caller created a sampler from a default-constructed descriptor. Fixed both ends: all three switches gained sane `default:` fallbacks, and `addressModeU/V/W` now default to `WrapMode::clampToEdge`.

- **[Linux/Vulkan] `RenderPassEncoder::draw*()`/`ComputePassEncoder::dispatch*()` recorded `vkCmdDraw`/`vkCmdDispatch` with no pipeline ever bound** — invalid per spec (`VUID-vkCmdDraw-None-08606`), and the local Mesa/Intel driver segfaults on it during recording rather than deferring to a validation error. Now no-ops when `pipelineLayout == VK_NULL_HANDLE` (i.e. `setPipeline()` was never called), matching the guard already used by `setBindGroup()`/`setPushConstants()` in the same files.

- **[Linux/Vulkan] `RenderPassEncoder::end()` crashed on a render pass begun with no attachments** — it unconditionally built a post-pass image-layout-transition barrier against `data->offscreenImage`/`data->currentSwapchainImage`, both `VK_NULL_HANDLE` for a fully attachment-less pass, crashing `vkCmdPipelineBarrier`. Now skips the barrier when there is no image to transition.

- **[Linux/Vulkan] `Texture::createView()` mapped `Aspect::all` to `VK_IMAGE_ASPECT_COLOR_BIT` unconditionally** — wrong for depth/stencil formats, where "all" should mean every aspect the format actually has. A VUID violation (`vkCreateImageView(): ... aspect flags but depth/stencil image formats must have at least one of VK_IMAGE_ASPECT_DEPTH_BIT and VK_IMAGE_ASPECT_STENCIL_BIT set`) that the local driver tolerates silently instead of rejecting — caught by cross-checking new test coverage against Vulkan validation layers. Now derives the aspect mask from the view's actual format, reusing the same format-to-aspect logic already used for a texture's internal default view in `Device::createTexture()`.

- **[Linux/Vulkan] `Device::createTexture()`'s `TextureUsage::renderTarget` → `VkImageUsageFlags` mapping always used `VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT`**, even for depth/stencil pixel formats — `vkGetPhysicalDeviceImageFormatProperties2` rejects that combination (`VK_ERROR_FORMAT_NOT_SUPPORTED` under validation), breaking depth/stencil render targets (shadow maps, depth pre-pass) on any driver that actually enforces it, though this one silently tolerates it. Now picks `VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT` for depth/stencil formats.

- **[Android/Vulkan] `CommandBuffer::getGPUExecutionTime()` hung the calling thread forever** when called on a command buffer that was `finish()`ed but never submitted — the timestamp-writing commands are only *recorded* into the buffer, never executed, so `vkGetQueryPoolResults(..., VK_QUERY_RESULT_WAIT_BIT)` blocked on a query that could never become available. Invisible on desktop Mesa/Intel, which apparently doesn't actually block in this case; reproduced as a genuine, indefinite hang on a real Qualcomm Adreno 618 device (Xiaomi Redmi Note 10, Android 13) — confirmed in isolation via `adb shell` with a timeout. Fixed by tracking submission state (`CommandBufferHandle::submitted`, set by both `Device::submit()` overloads right after a successful `vkQueueSubmit`) and returning `0` immediately when not yet submitted, before ever calling `vkGetQueryPoolResults()` — exactly the behavior `CommandBuffer.GetGPUExecutionTimeReturnsZeroBeforeSubmission` already asserted.

- **[Android/Vulkan] The traditional-render-pass fallback crashed on any render pass with no color attachments** — `CommandEncoder::beginRenderPass()` takes this path (`useTraditional`) only on hardware without `VK_KHR_dynamic_rendering`, e.g. a real Adreno 618 on Vulkan 1.1; the desktop Intel driver (Vulkan 1.4, dynamic rendering always available) never exercises this branch at all, so it went untested until run on real hardware. It null-derefed `descriptor.colorAttachments[0].view` when the vector was empty. `buildRenderPass()` had the matching bug one level down: it unconditionally created a color `VkAttachmentDescription` and set `colorAttachmentCount = 1` even for `colorFormat == VK_FORMAT_UNDEFINED`, which `vkCreateRenderPass()` rejects. Fixed both: `colorFormat` is now `VK_FORMAT_UNDEFINED` when there are no color attachments (mirroring how `depthFormat` already defaults to `VK_FORMAT_UNDEFINED` when there's no depth attachment), and `buildRenderPass()` gained a `hasColor` gate mirroring the existing `hasDepth` one. Verified fixed on both a Xiaomi Redmi Note 10 (Adreno 618) and a Samsung Galaxy Tab S7 FE (Adreno 642L).

- **[Build] `tests/CMakeLists.txt` couldn't build `BUILD_TESTS=ON` for any cross-compiled target** — `gtest_discover_tests(campello_gpu_universal_tests)` was missing `DISCOVERY_MODE PRE_TEST`, present on `campello_gpu_integration_tests` but overlooked on this target. Without it, CMake tries to *execute* the freshly-linked binary on the build host immediately after linking, to discover its test list — which fails outright for a cross-compiled binary (Android, iOS device) the host can't run. Fixed by adding the same `DISCOVERY_MODE PRE_TEST`; this is what unblocked cross-compiling and running the suite on real Android hardware in the first place.

### Tests

- **Six new platform integration test files** (`test_sampler.cpp`, `test_bind_group.cpp`, `test_query_set.cpp`, `test_pipeline_layout.cpp`, `test_texture_view.cpp`, `test_adapter.cpp`) covering `Sampler`, `BindGroup`/`BindGroupLayout`, `QuerySet`, `PipelineLayout`, `TextureView`, and `Adapter` — previously exercised only incidentally as setup code inside other tests, with no dedicated coverage of their own parameter space (every `WrapMode`/`FilterMode`/`CompareOp` combination, every `EntryObjectType`, mip/array/cube `TextureView` subranges, explicit-adapter device creation, etc.). 55 new tests; found 4 of the 8 bugs fixed in this release.
- **`test_device.cpp`'s `GetAdaptersReturnsAtLeastOneOnSupportedPlatform`** was gated behind `__ANDROID__`/`__APPLE__`/`_WIN32` and unconditionally `GTEST_SKIP()`'d on Linux — but `Device::getAdapters()` is implemented unconditionally in the Vulkan backend and works fine there. Added `__linux__` to the platform guard, recovering coverage of a working codepath that had never actually been exercised on this platform.
- Full suite (universal + integration) verified at **324/324 passing on Linux/Vulkan** (Intel Iris Graphics 550, Mesa), **239/239 passing on Android/Vulkan** on both a Xiaomi Redmi Note 10 (Adreno 618, Android 13) and a Samsung Galaxy Tab S7 FE (Adreno 642L, Android 14) — cross-compiled with NDK r29 for `arm64-v8a`/API 33 and run directly via `adb shell` (no APK/Gradle needed, since GoogleTest binaries run as plain native executables on Android). Ray tracing tests skip on both real devices (no hardware RT support); all other suites pass with zero failures.

## [0.22.0] - 2026-08-04

### Added

- **[Linux/Vulkan] `Device::createTextureFromDmaBuf()`** — imports an externally-allocated dma-buf as a read-only `Texture` without copying, via the new `DmaBufTextureDescriptor`/`DmaBufPlane` types in `inc/campello_gpu/platform/linux_dmabuf.hpp`. This is the primitive a Wayland compositor needs to composite a client's buffer (as handed to it by wlroots) directly — groundwork for `campello_native`, the planned compositor for the `campello_machine` console OS. Linux/Vulkan only: the method doesn't exist as a symbol at all on Metal/DirectX12/WebGPU (guarded with `#if defined(__linux__) && !defined(__ANDROID__)` in the shared `device.hpp`), since dma-buf is a Linux kernel mechanism with no equivalent concept — or possible caller — on those platforms. Enables `VK_KHR_external_memory_fd`, `VK_EXT_external_memory_dma_buf`, and `VK_EXT_image_drm_format_modifier` when available; uses the *explicit* DRM-modifier image path (`VkImageDrmFormatModifierExplicitCreateInfoEXT`) since the buffer's layout is already fixed by its exporter, chains `VkMemoryDedicatedAllocateInfo` (several drivers, RADV included, expect dma-buf imports to be dedicated rather than suballocated), and selects a memory type from the intersection of `vkGetImageMemoryRequirements2()`'s and `vkGetMemoryFdPropertiesKHR()`'s `memoryTypeBits` — using either alone is wrong. `campello_gpu` never closes a plane's fd, on success or failure: the Vulkan driver dups its own reference during import (verified real-world Mesa/RADV behavior for `VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT` specifically, a refcounted kernel object meant for multiple simultaneous consumers — distinct from `OPAQUE_FD`, where the base spec's "ownership transfers to the driver" language applies), keeping the fd-lifetime contract simple rather than needing to get that distinction right per-driver. Only single-plane (`planeCount == 1`) import is implemented; multi-planar formats (e.g. YUV) return `nullptr` for now — not needed for the initial compositor use case. `Texture::upload()` now guards against a null staging buffer, since imported textures don't have one.

- **[Linux/Vulkan] `Device::getSupportedDmaBufModifiers()` and `Device::getDrmDeviceNode()`** — the two remaining capability queries a wlroots-compatible renderer needs alongside dma-buf import. Verified against wlroots' actual source before implementing: its Vulkan renderer never calls DRM/KMS functions directly and only ever imports pre-allocated dma-bufs, never exports its own — that's the DRM backend/allocator's job, not the renderer's. `getSupportedDmaBufModifiers()` backs `wlr_renderer_impl`'s `get_render_formats()`/`get_dmabuf_texture_formats()` (which DRM format modifiers this device can render into or sample, respectively, selected by the `requiredUsage` argument), via `vkGetPhysicalDeviceFormatProperties2()` + `VkDrmFormatModifierPropertiesListEXT`. `getDrmDeviceNode()` backs `get_drm_fd()` — which `/dev/dri` node this Vulkan device corresponds to (`VK_EXT_physical_device_drm`'s primary/render major:minor numbers), queried once at device creation like `memoryProperties`/cooperative-matrix data already are, so a compositor can confirm this device matches its own already-open DRM fd by comparing device numbers; `campello_gpu` never opens a device file itself. New `DeviceData::dmaBufImportEnabled` cached flag so the modifier query doesn't trust `VkDrmFormatModifierPropertiesListEXT` to behave when the extension wasn't actually enabled at device creation.

### Fixed

- **Missing `<cstdint>` include in `begin_render_pass_descriptor.hpp`** — the header uses `uint32_t` in several fields but never included `<cstdint>` itself, relying entirely on it arriving transitively via some other header included earlier in a given translation unit. Held on GCC 13 (the compiler CI's `ubuntu-24.04` runner actually uses — confirmed from its own job log), but broke immediately when compile-verifying this release's other changes on GCC 16: newer libstdc++ has been progressively pruning exactly this kind of accidental transitive include. Manifested as a confusing downstream error ("no member named `stencilClearValue`") in `src/vulkan/command_encoder.cpp`, one call site removed from the actual missing include — `uint32_t` failing to parse as a type meant the compiler couldn't add that struct member at all for that translation unit. A real, latent, compiler-version-dependent bug, not a contradiction of CI having been green.

### Tests

- **`tests/platform/test_dmabuf.cpp`** (Linux only — `list(APPEND ...)` gated on `CMAKE_SYSTEM_NAME` in `tests/CMakeLists.txt`, since the API it tests doesn't exist as symbols on other backends) — covers `createTextureFromDmaBuf()`'s input validation (multi-plane rejection, negative fd, zero dimensions — all rejected before the driver is ever touched, so these hold regardless of environment) plus `getSupportedDmaBufModifiers()`/`getDrmDeviceNode()` as pure capability queries needing no real dma-buf. Verified directly against CI's actual environment (`vulkaninfo` under lavapipe/llvmpipe): supports `VK_KHR_external_memory_fd`/`VK_EXT_external_memory_dma_buf` but not `VK_EXT_image_drm_format_modifier`/`VK_EXT_physical_device_drm`, and no `/dev/dri` node exists in the container at all — tests assert on that gracefully-degraded behavior (empty modifier list, `DrmDeviceNode::valid == false`) rather than hardcoding an assumption, confirmed by actually running them: 8 pass, 1 skips (the DRM-node field check, which only applies when a real DRM device is reported). A real dma-buf round-trip test (GBM-allocate, import, sample) is deliberately not included yet — no `/dev/dri` exists in CI, so it would only ever skip there, and a new `libgbm` build dependency isn't worth adding for a path never exercised; revisit once there's real hardware to run it against.

## [0.21.1] - 2026-08-02

### Added

- **`examples/macos_offscreen/raytracing_scene` — headless Cornell box ray tracing demo** — standalone command-line example exercising campello_gpu's ray tracing API end to end: a 16:9 Cornell box with 12 procedurally-placed cubes/spheres (checkerboarded, sharing just 2 BLAS across 17 TLAS instances), hard shadows, and up to 3 chained mirror-reflection bounces off every surface. Includes an in-process benchmark mode (configurable iteration count and resolution) and a README with build instructions and sample timings.

### Fixed

- **[Metal] `RayTracingPassEncoder::setBindGroup()` crashed whenever a texture was bound to a ray tracing pass** — it cast the `Texture`'s opaque `native` handle directly to `MTL::Texture*`, but on Metal that handle is actually a `MetalTextureHandle*` wrapper (the real `MTL::Texture*` plus allocation bookkeeping), same as `render_pass_encoder.cpp`, `command_encoder.cpp`, and `texture.cpp` already unwrap correctly — `ray_tracing_pass_encoder.cpp` was the one call site skipping that indirection. Found while building a ray tracing demo that binds an output storage texture for `rayGenMain` to write into: `setTexture:atIndex:` received a garbage pointer read from the wrong struct offset, faulting inside the AGX driver (`EXC_BAD_ACCESS` in `-[AGXG17FamilyComputeContext setTexture:atIndex:]`). Fixed by unwrapping through `MetalTextureHandle` like the other call sites; `tests/platform/test_raytracing.cpp` also gained broad coverage of BLAS/TLAS creation, build-flag variants, update/copy commands, and pipeline creation edge cases that weren't exercised before.

## [0.21.0] - 2026-07-30

### Added

- **Sanitizer build profiles (`ASan`, `LSan`, `UBSan`) as custom `CMAKE_BUILD_TYPE` values** — e.g. `cmake -S . -B build_asan -DCMAKE_BUILD_TYPE=ASan`. New `lsan_suppressions.txt` filters known-noisy leak reports from graphics drivers/loaders/system runtimes (Metal/AGX, Vulkan loader and vendor ICDs, DXGI/D3D12, Dawn/wgpu, shader compilers, libc++/libobjc internals) so real, project-owned leaks aren't buried in driver noise. Used to root-cause and verify the Metal command-buffer/encoder leak fix below via a real before/after Instruments + LeakSanitizer comparison.
- **`Device::createBuffer()` prefers device-local memory for non-mappable buffers** — previously always allocated `HOST_VISIBLE | HOST_COHERENT` memory regardless of usage, which is correct but suboptimal on discrete GPUs for buffers with no `mapRead`/`mapWrite` usage (pure GPU-side data — vertex/index/storage buffers written once via `upload()` and never touched by the CPU again). Now tries `DEVICE_LOCAL | HOST_VISIBLE` first (the common case on UMA/mobile GPUs, where this changes nothing since that memory is already host-visible), falls back to pure `DEVICE_LOCAL` (discrete GPUs — routes `Buffer::upload()`/`download()` through a new staging-buffer-plus-command-copy path, added alongside this), and finally to `HOST_VISIBLE | HOST_COHERENT` for buffers that request `mapRead`/`mapWrite` or when device-local memory isn't available at all.

### Changed

- **[Vulkan] Physical device memory properties cached once per `Device` instead of re-queried on every `Device::createBuffer()`/staging-buffer allocation** — `vkGetPhysicalDeviceMemoryProperties()` describes a fixed, unchanging property of the physical device, but was being re-queried on every single buffer allocation. Found mattering in practice on Android: `campello_widgets`' Vulkan draw backend calls `createBuffer()` fresh for every draw call's vertex data (see its own fix for the real solution — pooling those buffers instead of recreating them — but this at least removes the redundant per-call query cost in the meantime for any caller that does need to create buffers per-draw). `DeviceData::memoryProperties` is now populated once at device creation and reused by both `Device::createBuffer()` and `Buffer::upload()`/`download()`'s staging-buffer path.

- **[Vulkan] `kFramesInFlight` raised from 2 to 3** — matches the swapchain's own `minImageCount` (also forced to 3, see `recreateSwapchain()`). Gives the CPU a full extra frame of slack ahead of the GPU before `beginFrameRing()`'s fence wait ever blocks it. Measured on a Galaxy Tab S7 FE (Adreno 642L): helps bursty, event-driven workloads (e.g. `campello_widgets`' pointer-driven draw-surface demo) noticeably — that "images in flight" wait dropped from ~9.75ms to ~4.46ms average — but doesn't move a continuously-saturated ticker-driven workload (already submitting flat-out every vsync, so extra ring depth just changes burstiness, not sustained throughput). Costs one more frame of input-to-display latency and one more generation's worth of descriptor pools/fences/semaphores/retained command buffers.

- **[Vulkan] `VK_PRESENT_MODE_MAILBOX_KHR` requested as the default present mode** (both swapchain creation and `recreateSwapchain()`), via a new `choosePresentMode()` helper that automatically falls back to `VK_PRESENT_MODE_FIFO_KHR` if a surface doesn't support it. Removes the `vkAcquireNextImageKHR`/"images in flight" fence wait's entire cost — measured on the same Tab S7 FE dropping from ~10.6ms/frame average to ~0.2ms — because that wait is CPU time blocked until the display actually wants the next image; MAILBOX lets the CPU/GPU move on immediately instead, always keeping only the most recently completed frame ready for the next vsync. Verified this is not the classic "unbounded render loop floods the GPU with wasted frames" MAILBOX battery-drain scenario: `campello_widgets`' own frame requests are already vsync-gated by `FrameScheduler`/the platform choreographer callback, independent of present mode — measured frame count stayed ~60/sec (matching the display's refresh rate) under both FIFO and MAILBOX. The remaining, smaller caveat is GPU clock-scaling: some mobile driver DVFS heuristics lean on a predictable vsync-anchored work rhythm to downclock confidently between frames, and MAILBOX's submission timing can be less predictable for those heuristics — real and driver-dependent, but not something this repo has instrumented directly (no on-device power/clock-frequency measurement, just Vulkan-level timing).

- **[Vulkan] Cache for the transient offscreen `VkRenderPass` objects `command_encoder.cpp`'s traditional-render-pass-fallback `beginRenderPass()` builds** — previously called `vkCreateRenderPass()`/`vkCreateFramebuffer()` fresh for every single offscreen composite (every `ClipRRect`/`ClipOval`/`ShaderMask`/`BoxShadow` capture pass), despite `buildRenderPass()` being a pure function of just four parameters (color format, depth format, load op, final layout) with no image-specific state — in practice only 1-2 *distinct* combinations ever occur per frame despite ~15-20 offscreen composites needing one. New `DeviceData::offscreenRenderPassCache` (keyed by `RenderPassKey`) reuses the same `VkRenderPass` across composites and frames instead, torn down only at device destruction. Framebuffers are still per-image-view and remain transient (destroyed with their `CommandBuffer`) since they aren't pure-function-cacheable the same way. This is a genuine CPU/driver-object-creation cost reduction, confirmed via `CommandBuffer::getGPUExecutionTime()` to NOT be what was driving that measurement's ~10-12ms floor (see the box-shadow blur fix in `campello_widgets`' own changelog for what actually was) — real GPU hardware timestamps only capture GPU-side execution, not CPU-side object creation before it, so this fix's value is in reduced CPU/driver overhead and hitch risk, not the GPU_EXEC number specifically.

### Fixed

- **[Metal] Real memory leak in the command-buffer/encoder lifecycle, root-caused via Xcode Instruments** — three separate leaks, all in `src/metal/*`:
  - `RenderPassEncoder`/`ComputePassEncoder`/`RayTracingPassEncoder` now track an `ended` flag and call `endEncoding()` from their destructor if the caller never called `end()` explicitly. An un-ended Metal encoder keeps its owning command buffer "in flight" indefinitely from the driver's perspective, which was the dominant source of unbounded memory growth (confirmed via a live before/after Instruments trace running the `campello_widgets` gallery app's Images tab, which continuously creates/destroys encoders every frame).
  - New `MetalAutoreleasePool` RAII wrapper (`src/metal/common.hpp`) applied at every public entry point that creates Metal-cpp objects via non-`alloc`/`new`/`copy`-prefixed methods (`Device::createDefaultDevice()`/`createDevice()`/`getAdapters()`/`getName()`/`getFeatures()`/`getEngineVersion()`/`getMemoryInfo()`/`getMetrics()`/`getMemoryPressureLevel()`, `CommandEncoder::beginRenderPass()`/`beginComputePass()`/`beginRayTracingPass()`/`clearBuffer()`/`copyBufferToBuffer()`/`copyBufferToTexture()`/`copyTextureToBuffer()`/`copyTextureToTexture()`/`generateMipmaps()`/`finish()`/`resolveQuerySet()`/`writeTimestamp()`, `Buffer::upload()`/`download()`, `Texture::upload()`/`download()`) — per Metal-cpp's Objective-C-derived memory convention, these return autoreleased objects that only get drained when an active autorelease pool exists; on a background thread or non-AppKit consumer with none active, they leaked until the next unrelated pool drain happened to occur (or never, on a thread that doesn't have one).
  - `Texture::download()` was creating a brand new `MTL::CommandQueue` via `device->newCommandQueue()` on every single call and never releasing it — now reuses the device's own persistent command queue (`MetalDeviceData::commandQueue`) instead.
  - Also completes `Adapter`'s reference-counting: the shared `inc/campello_gpu/adapter.hpp` gained a real (non-defaulted) `~Adapter()` declaration, requiring a definition on every backend. Metal's `Device::getAdapters()` was retaining each `MTL::Device*` it returned but nothing ever released it — `~Adapter()` now does. DirectX's `IDXGIAdapter1*` had the identical bug (the `AddRef` from `EnumAdapterByGpuPreference()` was never matched by a `Release()`) — fixed the same way. Vulkan (`VkPhysicalDevice` handles are enumerated from a `VkInstance`, not individually reference-counted) and WebGPU (`native` is always null on this backend) needed no-op destructors purely to satisfy the shared declaration.

- **[Vulkan] `Device::submit()` recreated the entire swapchain on literally every frame on a physically-rotated display** — both `submit()` overloads treated `VK_SUBOPTIMAL_KHR` from `vkQueuePresentKHR` the same as the mandatory `VK_ERROR_OUT_OF_DATE_KHR`, triggering `recreateSwapchain()` (a full `vkDeviceWaitIdle()` plus destroying and reallocating every swapchain image via the platform's Gralloc HAL) unconditionally. But `VK_SUBOPTIMAL_KHR` is advisory per spec — "the swapchain can still be used to successfully present" — and on a tablet in landscape (surface `currentTransform = ROTATE_90`), it's *permanent*, not transient: this renderer deliberately never pre-rotates content, so `recreateSwapchain()` always requests `preTransform = IDENTITY` whenever the surface's `supportedTransforms` includes it, regardless of the surface's actual `currentTransform` — so every recreation just produces another swapchain that immediately reports SUBOPTIMAL again on the very next present, forever. Root-caused via a real Perfetto trace on a Galaxy Tab S7 FE (`campello_widgets`' gallery app): confirmed `CreateSwapchainKHR` firing once per `AcquireNextImageKHR` (i.e. every single frame, ~155/155 in one capture), each costing 5-16ms plus cascading buffer teardown/reallocation, while actual GPU execution time (measured via the existing but previously-unused `CommandBuffer::getGPUExecutionTime()`) was a steady ~10ms and CPU-side draw-list encoding ~10-20ms — this alone was the dominant cost, not GPU or CPU work. Now only recreates on `VK_ERROR_OUT_OF_DATE_KHR` (genuinely mandatory — the swapchain is no longer usable at all, e.g. after an actual resize); content already presents correctly with `IDENTITY` on a rotated display regardless (confirmed visually), SUBOPTIMAL was never a correctness issue, just an unnecessary optimality hint being treated as an error. Measured live: gallery app's Images tab on the same device went from ~21fps (~48ms/frame, every frame paying for a full swapchain rebuild) to ~34-43fps (~23ms/frame) — more than double, now bottlenecked by legitimate CPU draw-list encoding cost instead.

## [0.20.0] - 2026-07-24

### Added

- **`PushConstantRange` / `PipelineLayoutDescriptor::pushConstantRanges` / `RenderPassEncoder::setPushConstants()`** — lets callers update a small range of inline per-draw data (a handful of floats, e.g. a transform + color) directly in command-buffer state, without allocating a fresh descriptor set/bind group just to update a few bytes. Vulkan is the primary beneficiary and gets a real implementation (`vkCmdPushConstants`, wired into `vkCreatePipelineLayout` via the new `pushConstantRanges`); Metal, DirectX 12, and WebGPU each get an explicit no-op stub, since none of them need this concept the same way — Metal/D3D12 have their own cheaper small-constant-data paths, WebGPU has no stable equivalent yet.

- **`Device::getSwapchainPixelFormat()`** — returns the pixel format this device's swapchain was actually created with (`PixelFormat::invalid` for a headless/offscreen-only device). Not every backend/surface combination supports every format — see the Vulkan BGRA8/RGBA8 fix below — so callers building their own textures meant to be render-pass-compatible with the swapchain (e.g. offscreen composite targets) now have a way to ask instead of assuming BGRA8. Implemented on all four backends: Vulkan returns the format actually negotiated at swapchain creation; Metal always returns `bgra8unorm` (its swapchain is owned entirely outside this library by the consumer's `MTKView`, which every consumer configures as BGRA8Unorm); DirectX returns `rgba8unorm` (fixed at swapchain creation, no fallback path); WebGPU converts its tracked `surfaceFormat`.

### Fixed

- **[Vulkan] `Device::submit()` fully serialized the CPU and GPU every frame** — called `vkQueueWaitIdle` unconditionally after every submission, the same class of bug already fixed on the DirectX 12 backend in 0.19.0. Under sustained GPU-side load (driver/compositor contention, thermal throttling, a fast fling forcing many offscreen composite passes) this stalled whichever thread called `submit()`, which on Android is also the thread servicing input and vsync — freezing the whole app. Replaced with a `kFramesInFlight = 2` ring (`DeviceData::beginFrameRing()`): per-slot semaphores/fences let `submit()` signal and return immediately, only waiting — at the start of the *next* `createCommandEncoder()` — for the one ring slot about to be reused, normally already long finished by then. All waits (ring-slot fence, image acquire, images-in-flight) are bounded at 3s rather than `UINT64_MAX`, so a genuinely stuck GPU degrades to "skip this frame" instead of hanging forever with zero CPU usage and no way back.

- **[Vulkan] Fixed-size descriptor pool silently exhausted after the first frame or two of real content** — a single 100-set `VkDescriptorPool`, created once and never reset, filled up permanently since `Device::createBindGroup()` allocates a fresh descriptor set on essentially every draw call. Every draw after that point silently no-op'd (`createBindGroup()` failing, checked and skipped — no crash, no validation error), producing a black screen with zero CPU usage and zero errors. Fixed by giving each frame-in-flight ring slot its own 4096-set pool, reset via `vkResetDescriptorPool` once `beginFrameRing()` confirms that slot's prior GPU work is done — mirroring the DirectX 12 backend's per-generation descriptor-slot recycling.

- **[Vulkan] Acquired swapchain image could still be owned by an older in-flight frame** — the swapchain is created with more images than `kFramesInFlight` ring slots, so a ring slot's own fence proves the GPU is done with *that slot's* last submission but not that a freshly-acquired image (which may have last been used by a different, older frame) is actually free. Added the standard "images in flight" tracking (`DeviceData::imagesInFlight`): `CommandEncoder::beginRenderPass()` now also waits on the specific image's last owning fence after acquire.

- **[Vulkan] Restarted render pass (e.g. after an offscreen sub-pass) used the wrong barrier for `loadOp::load`** — the image-layout transition back to `COLOR_ATTACHMENT_OPTIMAL` always used `VK_ACCESS_NONE`/`VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT` as if starting fresh, even though a restarted pass loads (not clears) the previous contents. The barrier now makes prior color writes visible and stalls color output appropriately when `loadOp` is `load` rather than `clear`.

- **[Vulkan] `Texture::upload()` / `Texture::download()` raced the main render thread over a shared `VkCommandPool`** — `VkCommandPool` requires external synchronization for every operation that touches it, including recording into any command buffer allocated from it. These methods can run on a background thread (e.g. an image-loader worker pool) while the main thread simultaneously records via `Device::createCommandEncoder()`'s `commandPool`; an earlier version only locked around the allocate and submit+free steps, leaving the entire record section unlocked and racing the raster thread (caught via Vulkan's validation layer as `UNASSIGNED-Threading-MultipleThreads-Write`). Fixed by giving texture uploads/downloads their own dedicated `uploadCommandPool`, and holding one lock across the whole allocate-record-submit-wait-free sequence instead of splitting it.

- **[Vulkan] Swapchain format selection could pick RGBA8 over BGRA8 depending on driver-reported list order** — previously took "whichever of BGRA8_UNORM/RGBA8_UNORM appears first in the surface's format list," which chose RGBA8 on at least one real Android/Adreno device. Renderer clients (including `campello_widgets`) hardcode `bgra8unorm` for offscreen composite textures (shadows, clip shapes) to match what the Metal backend always uses, so a device landing on RGBA8 made every swapchain-format pipeline render-pass-incompatible with those offscreen composites (`VUID-vkCmdDraw-renderPass-02684`), while ordinary direct-to-swapchain draws rendered fine — an "some content renders correctly, some doesn't" symptom. Now strictly prefers BGRA8_UNORM, only falling back to RGBA8_UNORM if the surface doesn't offer BGRA8 at all. See the new `Device::getSwapchainPixelFormat()` above for how callers can now detect when that fallback occurred.

- **[Vulkan] Swapchain `preTransform` could present already-correct content as if it needed rotation** — always requested `surfaceCapabilities.currentTransform`, telling the compositor "my images are pre-rotated to match the display," but nothing in this renderer actually applies a pre-rotation matrix. On a device reporting a non-identity transform (landscape orientation, or an Android WSI quirk reporting rotation even in portrait), the compositor then rotated genuinely-unrotated content, showing the UI sideways/misaligned. Now requests `VK_SURFACE_TRANSFORM_IDENTITY_BIT_KHR` whenever the surface supports it (falling back to `currentTransform` only if it doesn't), both at initial swapchain creation and in `recreateSwapchain()`.

### Tests

- `PushConstantRange`/`PipelineLayoutDescriptor` universal tests — construction, defaults, and multi-range `pushConstantRanges`.
- `RenderPassEncoder.SetPushConstants*` integration tests — exercise `setPushConstants()` without a bound pipeline (no compiled cross-platform shader is available in this suite), verifying the Vulkan guard path and the Metal/DirectX/WebGPU no-op stubs never crash.
- New `FrameRing.*` integration tests exercising the frame-in-flight ring, descriptor-pool recycling, and upload-thread separation added above — all headless (`Device::createDefaultDevice(nullptr)`), since the ring/descriptor pools/fences are created unconditionally regardless of whether a real window surface is provided: `ManyConsecutiveFrameCyclesDoNotHang` runs 50 `createCommandEncoder()`/`submit()` cycles, well past `kFramesInFlight`, so every ring slot gets reused several times over; `ManyBindGroupsInASingleGenerationAllSucceed` allocates 250 bind groups within a single frame-ring generation, a direct regression test for the fixed-size-descriptor-pool exhaustion bug above (the old pool capped at 100 sets total); `ConcurrentTextureUploadDuringFrameSubmissionDoesNotCrash` hammers `Texture::upload()` from a background thread while the main thread submits ordinary frames, a regression test for the `VkCommandPool` race fixed above.
- **CI**: `build-linux-vulkan` now installs `vulkan-validationlayers` and configures with `-DCAMPELLO_GPU_VALIDATION=ON`, so synchronization/threading bugs like the `VkCommandPool` race above surface as validation errors on every push instead of depending on Mesa lavapipe happening to crash or produce visibly wrong output. The `|| true` that previously swallowed the Linux Vulkan integration test step's exit code was also removed — integration test failures now actually fail the job, where before they were silently ignored.

## [0.19.0] - 2026-07-16

### Added

- **[Vulkan/Metal] `Feature::cooperativeMatrix`** — hardware-accelerated small-tile matrix multiply-accumulate detection, wired into both `Adapter::getFeatures()` and `Device::getFeatures()`. Metal gates on `MTL::GPUFamilyApple6`; Vulkan gates on `VK_KHR_cooperative_matrix` plus its `shaderFloat16`/Vulkan-1.2 dependency, and enables `VkPhysicalDeviceCooperativeMatrixFeaturesKHR` at device creation (generalizing the existing raytracing `pNext` chain so both can coexist). DirectX and WebGPU do not implement cooperative matrix yet — researched and deferred, see `TODO.md`.

- **`CooperativeMatrixComponentType` / `CooperativeMatrixProperties` / `Device::getCooperativeMatrixProperties()`** — lets callers query the actual supported `(MSize, NSize, KSize, AType, BType, CType, ResultType)` tile shapes before compiling/dispatching a cooperative-matrix kernel, instead of relying on a bare feature flag. Vulkan returns real queried tuples (via `vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR`); Metal/DirectX/WebGPU return an empty vector (Metal has no runtime shape query at all — shapes are fixed by MSL template parameters at shader-compile time).

- **`Fence::didFail()` / `Fence::failureReason()`** on Vulkan and DirectX (previously Metal-only, via `MTLCommandBuffer::status()`). Vulkan detects `VK_ERROR_DEVICE_LOST`; DirectX detects `GetCompletedValue() == UINT64_MAX` plus `GetDeviceRemovedReason()`. Both are coarser than Metal (whole-device loss, not per-submission failure).

- **[Vulkan/Metal/DirectX/WebGPU] `Feature::fp16`, [Vulkan/Metal/DirectX] `Feature::subgroupOperations`** — two new boolean capability flags. `fp16`: Vulkan `shaderFloat16` (queried and actually enabled at device creation), Metal (unconditional — native MSL `half` type on every device), DirectX `Native16BitShaderOpsSupported`, WebGPU `shader-f16`. `subgroupOperations`: Vulkan subgroup basic+ballot+arithmetic support in the compute stage, Metal gated on `MTL::GPUFamilyApple6` (same bar as `cooperativeMatrix`), DirectX `WaveOps`. Not queried on WebGPU — Emscripten SDK 3.1.74's bundled `webgpu.h` doesn't define `WGPUFeatureName_Subgroups` yet, even though the feature itself has shipped in Chrome since version 134; see `TODO.md`.

- **[DirectX 12] Debug tooling** — `_DEBUG`-only D3D12 validation layer + `ID3D12InfoQueue` wiring, polled once per `Device::submit()` (`ID3D12InfoQueue1::RegisterMessageCallback` isn't supported on all driver stacks, e.g. older Intel iGPU drivers).

### Fixed

- **[Vulkan] `Fence::wait()` / `isSignaled()`** — only checked `VK_SUCCESS`, so a lost device was treated as "never signaled," letting callers spin/hang forever. Now also detects `VK_ERROR_DEVICE_LOST`.

- **[Vulkan] `Device::getFeatures()` missing `Feature::raytracing`** — only `Adapter::getFeatures()` inserted it, even though `DeviceData::rayTracingEnabled` was already tracked and available in that function; every Vulkan ray tracing integration test was silently skipping as a result.

- **[Android/Vulkan] Build failure on all 4 ABIs** — `ld.lld: error: undefined symbol: vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR`. Android's `libvulkan.so` only statically exports core Vulkan symbols; every other KHR extension function in `device.cpp` is already resolved dynamically via `vkGetInstanceProcAddr`/`vkGetDeviceProcAddr`, but the cooperative-matrix properties query called this one directly. Fixed by resolving it the same way. Caught via CI job log inspection and reproduced/verified locally by building against the real Android NDK toolchain before and after the fix.

- **[WebGPU] Build failure (`build-wasm`)** — `error: use of undeclared identifier 'WGPUFeatureName_Subgroups'`. Emscripten SDK 3.1.74's bundled `webgpu.h` does not define this enumerator (confirmed by fetching the header at that exact SDK tag). Fixed by not querying `Feature::subgroupOperations` on this backend. Caught via CI job log inspection and reproduced/verified locally by installing the exact CI Emscripten version and building before and after the fix.

- **[DirectX 12] `srvHeap` / `rtvExtraHeap` descriptor slot leak** — slots were only ever incremented, never reclaimed even after the owning `BindGroup`/`Texture` was destroyed — fatal for callers that create fresh bind groups or render targets per frame. `BindGroup::~BindGroup()` and `Texture::~Texture()` now push freed slots onto a pending list, merged into the reusable free list after `Device::submit()`'s `waitForGpu()` (GPU descriptor tables are read at execution time, not recording time), guarded by a mutex since these destructors can run on a background thread.

- **[DirectX 12] `rtvExtraHeap` capacity exhaustion corrupted D3D12 runtime memory** — the free-list reclamation above only makes a freed slot reusable after the *next* `Device::submit()`'s `waitForGpu()`; a single frame that creates more distinct render-target textures than the heap has slots for still exhausts it before any recycling can help. The heap was also fixed at a mere 64 slots with no bounds checking — `rtvExtraCpuAt()` computed a CPU descriptor handle past the heap's actual backing storage for any index ≥ 64, and the subsequent `CreateRenderTargetView` write there corrupted adjacent D3D12 runtime memory, observed via a full minidump as `D3D12SDKLayers.dll` itself raising a hard exception several frames deep inside its own validation code — not a crash at the call site that actually caused it. Reproduced by a widgets consumer whose grid-of-clipped-thumbnails layout could mint more than 64 distinct offscreen (ClipRRect/ClipOval) render-target sizes within a single frame. Fixed by growing `rtvExtraHeap` to `DeviceData::kRtvExtraHeapCapacity` (1024) and having `allocRtvExtraIndex()` return a sentinel (`UINT(-1)`) when that capacity would be exceeded; `Device::createTexture()` now fails the texture creation cleanly in that case instead of writing out of bounds.

- **[DirectX 12] Texture SRV staging heap** — `Device::createTexture()`'s pre-baked SRV previously lived in the same shader-visible `srvHeap` that `createBindGroup()` later copies from via `CopyDescriptorsSimple`, which D3D12 forbids (a shader-visible heap's CPU handle cannot be a copy source). Moved to a new non-shader-visible staging heap.

- **[DirectX 12] Root signature could not mix sampler and resource ranges** — `createUniversalRootSignature()` built one descriptor table per `BindGroupLayout`, mixing `SAMPLER` and `CBV/SRV/UAV` ranges in the same table, which D3D12 forbids. Now emits two tables (`[resource, sampler]`) per layout, matching `setBindGroup()`'s existing `[index, index+1]` convention.

- **[DirectX 12] `createRenderPipeline()` ignored the caller's `PipelineLayout`** — always built a hardcoded fixed PBR/IBL SRV-only root signature, so no render pipeline could ever bind a uniform buffer. Now builds the root signature from `descriptor.layout`, matching `createComputePipeline()`.

- **[DirectX 12] Missing resource-state barriers for offscreen render targets used as shader resources** — D3D12 has no implicit state tracking; a texture rendered to and then sampled (blur/composite passes) needs an explicit transition between the two uses. `beginRenderPass()`/`RenderPassEncoder::end()` now transition color attachments between `RENDER_TARGET` and a shader-readable state via a new `TextureHandle::currentState` field.

- **[DirectX 12] `RenderPassEncoder::setBindGroup()` crash when called before `setPipeline()`** — called `SetGraphicsRootDescriptorTable` with no root signature ever set on the command list, undefined behavior per the D3D12 spec, observed as a hard access violation rather than a validation error. Now guarded by `RenderPassEncoderHandle::hasRootSignature`, set by `setPipeline()`.

- **[DirectX 12] `createBottomLevelAccelerationStructure()` / `createTopLevelAccelerationStructure()` crash on non-RT hardware** — only checked that the `ID3D12Device5` interface existed (an API/runtime-version check, unrelated to hardware capability), not `D3D12_FEATURE_DATA_D3D12_OPTIONS5::RaytracingTier` (the actual check `getFeatures()` already uses). Now returns `nullptr` early when the raytracing tier is unsupported, instead of crashing.

- **[DirectX 12] `Device::submit()` fully serialized the CPU and GPU every frame** — `submit()` called `waitForGpu()` (a full pipeline drain) after every single frame; combined with a vsync-gated `Present(1, 0)`, this meant the CPU could never start recording frame N+1 until frame N had completely finished executing *and* presented, so any normal per-frame GPU execution-time variance (routine on integrated GPUs) had no slack to absorb and directly stalled the whole pipeline for a missed vblank. Confirmed via a consumer's own raster sub-phase timing: CPU-side command encoding stayed ~3ms across both "good" (~9-13ms total) and "bad" (~35-85ms total) frames for the *same* recorded work — the entire swing was inside `submit()`'s wait. Fixed by replacing the wait-every-frame model with a frame-in-flight ring exactly as deep as the swapchain itself (`DeviceData::kFramesInFlight`, tied to `kFrameCount`): `submit()` now signals a fence and stores the `CommandBuffer` against its ring slot without blocking, and the actual wait (`DeviceData::beginFrameRing()`) moved to the *start* of the next `createCommandEncoder()`, where it only waits for the specific frame that last occupied the ring slot about to be reused — normally already long finished by the time the ring comes back around to it. This is a source-compatible behavior change to `Device::submit()`'s previously-documented "blocks until GPU idle" contract; see the "Tests" note below for the one caller-visible consequence found in this codebase's own test suite.

- **[DirectX 12] `srvHeap`/`rtvExtraHeap` pending-slot recycling was unsafe once `submit()` stopped blocking** — a direct correctness follow-through of the fix above. The pending-free lists (`srvPendingFreeSlots`/`rtvExtraPendingFreeSlots`) were a single shared list, drained synchronously right after `waitForGpu()` — safe only because nothing could be "ahead" of the GPU at that point. Once `submit()` no longer blocks, a resource could drop its last reference (e.g. from a background asset-loading thread) while the *immediately preceding* frame's GPU work — one ring rotation back, not yet confirmed done — might still be reading that exact descriptor slot, silently corrupting a live draw. Fixed by partitioning each pending list into one array slot per ring generation (`std::array<std::vector<UINT>, kFramesInFlight>`), attributing each free to whichever generation is current at the moment it happens, and draining only that generation's own list once its own fence is confirmed signaled inside `beginFrameRing()`.

- **[DirectX 12] `createCommandEncoder()` recreated its command allocator/list/GPU-timing query resources from the driver every single frame** — `CreateCommandAllocator`/`CreateCommandList`/`CreateQueryHeap`/`CreateCommittedResource` (the timestamp readback buffer) were all called fresh every frame and released ~2 frames later, a measured ~3ms/frame of avoidable CPU-side driver overhead on an integrated GPU. Since `beginFrameRing()`'s fence wait already proves the GPU is done with whatever a given ring slot last submitted — exactly the precondition `ID3D12CommandAllocator::Reset()` requires — `createCommandEncoder()` now reclaims (steals) those four objects from the ring slot's retiring `CommandBuffer` and calls `Reset()` on the allocator/list instead of recreating them, falling back to real creation only the first time a given ring slot is ever used. Dropped this function's measured average cost from ~4.1ms to ~0.17ms in a consumer's live gallery app.

- **[DirectX 12] `CommandEncoder::generateMipmaps()` / `Texture::upload()` assumed a texture always starts in `COMMON` state** — both hardcoded `StateBefore = D3D12_RESOURCE_STATE_COMMON` when building their first resource-transition barrier. Wrong for any texture created with render-target usage: `Device::createTexture()` creates those already in `RENDER_TARGET` state for every subresource, not `COMMON` — a real before-state mismatch the D3D12 debug layer flags (`"before=COMMON... does not match... RENDER_TARGET"`), previously masked simply because no caller had hit the exact code path that would expose it. `generateMipmaps()` additionally needed per-subresource first-touch tracking (each mip level of a mip chain is touched exactly once as a copy source and once as a copy destination) and had to build its barrier list dynamically rather than unconditionally emitting both barriers — D3D12 also forbids a transition whose `StateBefore` equals `StateAfter`, which a render-target-usage texture's untouched subresources hit on first touch (already sitting in `RENDER_TARGET`, the exact state the destination barrier would transition *to*). Both functions now read and update `TextureHandle::currentState` (the same field the resource-state-barrier fix above introduced) instead of assuming a fixed starting state.

### Tests

- `Fence.DidFailIsFalseAfterSuccessfulSubmission` — exercises `Fence::didFail()` / `failureReason()` against a real successful submission on real hardware.
- `Device.GetCooperativeMatrixPropertiesDoesNotThrow`, `Device.GetCooperativeMatrixPropertiesEmptyWhenFeatureAbsent`, `Device.CooperativeMatrixFeatureNotReportedOnDirectX` — exercise `Device::getCooperativeMatrixProperties()`.
- Fixed `CommandEncoder.CopyTextureToTextureMipLevels` — was copying a 64x64 region into a 32x32 mip-1 destination, out of bounds per the D3D12 debug layer.
- Fixed the `RenderPassEncoder` test helper `makeRTView()` — returned a `TextureView` after letting its source `Texture` (and D3D12 resource) be destroyed, a use-after-free newly exposed by the resource-state tracking above.
- Fixed `CommandEncoder.GenerateMipmapsDoesNotCrash` — dropped its `tex` immediately after `submit()` with nothing else keeping it alive. Safe under the old blocking `submit()`; unsafe (and always a latent violation of `submit()`'s own documented contract) once `submit()` stopped blocking — `tex` is a separate resource, and `submit()` only guarantees the `CommandBuffer` object itself is safe to release immediately, not everything it referenced. Now calls `device->waitForIdle()` before `tex` goes out of scope, matching the pattern already used by the neighboring `GenerateMipmapsProducesCorrectContent` test.

## [0.18.0] - 2026-07-04

### Added

- **[Vulkan] `DeviceData::gpu_mutex`** — `std::mutex` in `DeviceData` that serializes all `VkCommandPool` and `VkQueue` access across threads. `VkCommandPool` is not thread-safe; concurrent `vkAllocateCommandBuffers` / `vkFreeCommandBuffers` calls from the raster thread and the main thread previously caused undefined behaviour.

### Fixed

- **[Vulkan/Linux] Thread safety for queue and command pool operations** — `vkAllocateCommandBuffers`, `vkFreeCommandBuffers`, `vkQueueSubmit`, `vkQueuePresentKHR`, and `vkQueueWaitIdle` are now guarded by `gpu_mutex` in `Device::createCommandEncoder()`, both `Device::submit()` overloads, `Device::waitForIdle()`, `CommandBuffer::~CommandBuffer()`, `Texture::upload()`, and `Texture::download()`.

- **[Vulkan] Double `vkAcquireNextImageKHR` per frame** — `CommandEncoderHandle` now tracks `swapchainImageAcquired`; `beginRenderPass()` skips the acquire on any call after the first within the same frame, preventing a hang when a frame encodes more than one render pass against the swapchain image.

- **[Vulkan] Offscreen `TextureView` use-after-free** — `RenderPassEncoderHandle` now holds a `shared_ptr<void> offscreenViewRef` that keeps the caller's `TextureView` alive for the duration of the pass. Previously, destroying the `TextureView` on the CPU side while `vkCmdBeginRenderingKHR` still held the raw `VkImageView` handle triggered a validation error.

- **[Vulkan] Offscreen image layout after render pass** — `RenderPassEncoder::end()` now transitions offscreen images to `VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL` (was `VK_IMAGE_LAYOUT_GENERAL`), matching the layout expected by `createBindGroup()` for subsequent texture sampling. The pipeline barrier destination stage is narrowed to `VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT`.

- **[Vulkan/Linux] Dynamic rendering broken on Intel hasvk driver** — GPUs served by `libvulkan_intel_hasvk.so` (Gen8 BSW/HSW/BYT, Gen8LP CHV, Gen8 BDW) advertise Vulkan 1.3 but their dynamic rendering implementation is unreliable in practice. `createDevice()` now detects these devices by name and forces the traditional `vkCmdBeginRenderPass` / `vkCmdEndRenderPass` path regardless of API version.

- **[Vulkan] Swapchain format preference** — the format selection loop now prefers `VK_FORMAT_B8G8R8A8_UNORM` / `VK_FORMAT_R8G8B8A8_UNORM` over the previous sRGB preference, consistent with the Metal backend and the UNORM pixel format used by campello_widgets for offscreen textures.

- **[Vulkan] `VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT` on color render targets** — `TextureUsage::renderTarget` no longer adds `VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT` to color-format images. The flag is only valid for depth/stencil formats; including it on a color image caused `vkCreateImage` to fail on strict drivers.

- **[Vulkan] Vertex input bindings and attributes silently ignored** — `Device::createRenderPipeline()` always passed `vertexBindingDescriptionCount = 0` and `vertexAttributeDescriptionCount = 0`, making vertex buffer data invisible to shaders. The descriptor now builds `VkVertexInputBindingDescription` and `VkVertexInputAttributeDescription` arrays from `RenderPipelineDescriptor::vertex.buffers`.

## [0.17.0] - 2026-06-30

### Added

- **[Linux/Wayland] `LinuxSurfaceInfo::width` / `height`** — new fields on `LinuxSurfaceInfo` that carry the desired framebuffer size in pixels. Required for Wayland, where the compositor always reports `VkSurfaceCapabilitiesKHR::currentExtent = {UINT32_MAX, UINT32_MAX}` ("choose any size within min/max bounds") instead of a concrete extent. Both initial swapchain creation and `recreateSwapchain()` now read these fields and clamp the result to `[minImageExtent, maxImageExtent]`.

- **[Linux/Wayland] `campello_gpu_wayland_resize(uint32_t w, uint32_t h)`** — new `extern "C"` function (compiled in when `CAMPELLO_GPU_WAYLAND` is defined) that lets a Wayland runner (e.g. `campello_widgets`) trigger a swapchain resize between frames without destroying the `VkDevice`. It patches `DeviceData::imageExtent` and calls `recreateSwapchain()` directly. A file-scope `g_wayland_device` pointer is set on device creation and cleared in `~Device()`.

### Fixed

- **[Android/Vulkan] Build error: `LinuxSurfaceInfo` undeclared on Android** — swapchain extent resolution at `device.cpp:726` cast `pd` to `LinuxSurfaceInfo*` without an `#ifndef __ANDROID__` guard, causing a compile error when building for Android (where `linux_surface.hpp` is not included). The block is now guarded; Android falls back to `minImageExtent` if `currentExtent.width == UINT32_MAX` (which should not occur in practice given that `ANativeWindow` always reports a concrete size).

- **[Vulkan] Wayland swapchain extent** — `createDevice()` and `recreateSwapchain()` both previously used `surfaceCapabilities.currentExtent` unconditionally. On Wayland that value is always `{UINT32_MAX, UINT32_MAX}`, causing the swapchain to be created with a 4 GiB × 4 GiB extent. Both paths now detect `currentExtent.width == UINT32_MAX` and resolve the extent from caller-supplied dimensions (clamped to the surface's `min/maxImageExtent`).

- **[Vulkan] `createDevice()` surface/swapchain/device leaks on error paths** — `VkSurfaceKHR`, `VkSwapchainKHR`, and `VkDevice` were not destroyed when `createDevice()` returned `nullptr` early due to capability query failures, no suitable queue family, `vkCreateDevice` failure, `vkCreateSwapchainKHR` failure, or `vkGetSwapchainImagesKHR` failure. All early-return paths now call the appropriate `vkDestroySurfaceKHR` / `vkDestroySwapchainKHR` / `vkDestroyDevice` before returning.

## [0.16.0] - 2026-06-28

### Added

- **Vulkan validation layer support** — new `CAMPELLO_GPU_VALIDATION` CMake option (default `OFF`)
  - When enabled, registers `VK_LAYER_KHRONOS_validation` at instance creation and sets up a
    `VkDebugUtilsMessengerEXT` that prints `[Vulkan ERROR/WARNING/INFO/VERBOSE]` to stderr on
    Linux and to logcat on Android
  - `examples/linux/run.sh --validation` (or `-v`) enables the flag automatically for the Linux
    example build
  - Install on Ubuntu/Debian: `sudo apt install vulkan-validationlayers`

- **Linux example launch script** — `examples/linux/run.sh`
  - Builds the project with `cmake`/`make` and immediately executes the Linux example
  - Accepts `--validation` / `-v` to enable Vulkan validation layers for that run

### Fixed

- **[Vulkan] Swapchain `minImageCount=0` hang** — on hardware where
  `VkSurfaceCapabilitiesKHR::maxImageCount == 0` (meaning "no maximum" per the Vulkan spec),
  the formula `std::min(std::max(minImageCount, 3), maxImageCount)` silently clamped the
  requested image count to zero.  A zero-image swapchain caused `vkAcquireNextImageKHR` to
  never signal its semaphore, making `vkQueueSubmit` appear to hang and
  `vkQueuePresentKHR` to segfault.  Fixed in both `createDevice` and `recreateSwapchain` by
  guarding the upper clamp: `if (maxImageCount > 0) count = std::min(count, maxImageCount);`
  Discovered via the new validation layer flag (`vkCreateSwapchainKHR: minImageCount is 0`).

- **[Vulkan] `waitStage` dangling pointer in `Device::submit()`** — `VkPipelineStageFlags
  waitStage` was declared inside the `if (cbHandle->hasSwapchain)` block while
  `pWaitDstStageMask` pointed to it; the pointer dangled by the time `vkQueueSubmit` read it.
  `waitStage` is now declared in the outer function scope in both `submit` overloads.

- **[Vulkan] `recreateSwapchain` hardcoded `compositeAlpha`** — `compositeAlpha` was
  unconditionally set to `VK_COMPOSITE_ALPHA_INHERIT_BIT_KHR`; on drivers that only support
  `VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR` this caused swapchain creation to fail.  Fixed by
  probing `caps.supportedCompositeAlpha` and selecting the first supported mode (preferring
  OPAQUE → INHERIT → PRE_MULTIPLIED → POST_MULTIPLIED).

- **[Vulkan] `deviceData->surfaceFormat` always `VK_FORMAT_UNDEFINED`** — in `createDevice`,
  the inner `VkSurfaceFormatKHR chosenFormat` declaration inside the swapchain creation block
  shadowed the outer variable, so `deviceData->surfaceFormat` was never populated.
  `createRenderPipeline` on the dynamic-rendering path passed `VK_FORMAT_UNDEFINED` to
  `VkPipelineRenderingCreateInfo::pColorAttachmentFormats`, causing every draw call to be
  silently rejected by the driver.  Fixed by removing the inner type declaration so the outer
  `chosenFormat` is correctly assigned.  Discovered via Vulkan validation layers
  (`VUID-vkCmdDraw-pColorAttachments-08963`).

- **[Linux example] `vkDestroyShaderModule: Invalid device` crash on exit** — `pipelineDesc`
  held `shared_ptr<ShaderModule>` references (via `vertex.module` and `fragment->module`) until
  end-of-main, keeping the shader module alive past `shaderModule.reset()`.  `device.reset()`
  then destroyed the `VkDevice` first, and the deferred module destruction triggered a Vulkan
  Loader abort.  Fixed by scoping `pipelineDesc` inside a block that ends immediately after
  `createRenderPipeline` returns, releasing the extra references before teardown.

- **[Linux example] Colored triangle rendering** — added triangle rendering to the Linux
  example using the same pre-compiled SPIR-V shader as the Android example (embedded in
  `examples/linux/triangle_shader.h`), confirming the dynamic-rendering pipeline path works
  correctly on Linux/Intel.

## [0.15.0] - 2026-06-26

### Added

- **Linux/Vulkan CI & runtime robustness**
  - Vulkan 1.3 core dynamic-rendering entry points are now loaded when available, with
    `VK_KHR_dynamic_rendering` as a fallback.
  - `VK_KHR_surface` is no longer required at instance creation, enabling headless
    Linux/Vulkan contexts.
  - `VK_KHR_portability_enumeration` + `VK_INSTANCE_CREATE_ENUMERATE_PORTABILITY_BIT_KHR`
    are enabled when available, improving compatibility with portability ICDs such as
    Mesa lavapipe and MoltenVK.
  - Compute pipelines now create an internal empty pipeline layout when the caller passes
    `nullptr`, matching the existing render-pipeline behavior.

### Fixed

- **[Linux] Example build** — `examples/linux/main.cpp` included non-existent
  `campello_gpu/constants/load_op.hpp` and `campello_gpu/constants/store_op.hpp`.
  Those includes were removed; the enums are already available via
  `begin_render_pass_descriptor.hpp`.
- **[Linux] `CommandEncoder::generateMipmaps()` missing return** — returned an
  indeterminate value on success; now returns `true`.
- **[Linux] `Device::createComputePipeline()` null-deref** — crashed when the compute
  shader module or pipeline layout was `nullptr`; now returns `nullptr` safely and
  cleans up any internally created layout.
- **[Linux] `RenderPassEncoder::beginRenderPass()` with no attachments** — segfaulted
  when no color attachment was provided; now creates a valid no-attachment pass.
- **[Linux] Draw/dispatch without a bound pipeline** — `draw`, `drawIndexed`,
  `drawIndirect`, `drawIndexedIndirect`, `dispatchWorkgroups`, and
  `dispatchWorkgroupsIndirect` now no-op instead of crashing the driver when no
  pipeline is bound.
- **[Linux] Offscreen render-target layout-transition crash** — a pipeline barrier after
  a no-draw dynamic-rendering pass crashed some Mesa Intel drivers; the barrier is
  skipped when no pipeline/draws were bound.
- **[Linux] Depth/stencil usage on color render targets** — `renderTarget` usage no
  longer adds `VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT` for color formats.

## [0.14.0] - 2026-06-26

### Added

- **`ComputePipeline::getWorkgroupSize()`** — returns the threadgroup size a compute pipeline will
  use at dispatch time. On Metal this is the pipeline's `threadExecutionWidth()`; on Vulkan,
  DirectX 12, and WebGPU it currently returns `{1, 1, 1}` (those backends already respect the
  shader-declared local size, and callers can use this query to align their host-side dispatch
  math). No dispatch behavior changed.

### Fixed

- **Missing `<cstdint>` include in `compute_pipeline.hpp`** — `WorkgroupSize` uses `uint32_t` but
  the header did not include `<cstdint>`, causing a build failure on toolchains that do not pull
  it in transitively (e.g. Ubuntu 24.04 / GCC 13 in CI).

## [0.13.3] - 2026-06-25

### Fixed

- **[Metal] `Fence::wait()` returning immediately on a fresh fence** — `MetalFenceData::signaled` defaulted to `true`, so a freshly created fence's `wait()` never blocked on the submission it was passed to via `Device::submit(cmdBuffer, fence)`. `Device::submit()` now resets the fence to unsignaled right before `commit()`, mirroring the Vulkan backend's `vkResetFences()` call before each `vkQueueSubmit` — fixes the one-shot create→submit→wait usage documented as "typical usage" in `fence.hpp`, while staying safe for ring-buffer fence reuse.
- **[Metal] `Buffer::download()` reading stale data from `Managed` buffers** — the raw `memcpy` from `buffer->contents()` had no `synchronizeResource:` call first, which Apple's docs require before a CPU read can see a prior GPU write on a `MTLResourceStorageModeManaged` buffer (any GPU-written compute/storage buffer not created with `mapRead`/`mapWrite`). `download()` now encodes and waits on a blit-encoder `synchronizeResource:` before the `memcpy`, gated on the buffer's storage mode being `Managed` (no-op for `Shared` buffers/iOS, which are always coherent).

## [0.13.2] - 2026-06-20

### Added

- **`FrameTimeSampler::recordDuration()`** — records an explicitly-measured duration directly into the circular buffer, alongside the existing `record()` (which computes a delta between successive calls). Lets consumers track actual phase-work cost (e.g. build/layout/paint duration, GPU encode/submit duration) instead of only call-to-call cadence — used by `campello_widgets::Renderer`'s Flutter-style two-lane performance overlay.

## [0.13.1] - 2026-04-28

### Fixed

- **`Device::submit()` null `signalFence` crash** — all backends except WebGPU dereferenced `signalFence` without a null check when the caller passed `nullptr` (a legal optional parameter)
  - **Metal** — `addCompletedHandler` lambda now early-returns if `signalFence` is null or its `native` handle is null; prevents `EXC_BAD_ACCESS` when the completion handler fires on a background dispatch queue
  - **DirectX 12** — `queue->Signal()` is now skipped when `signalFence` is null
  - **Vulkan (Linux & Android)** — `vkResetFences` is guarded and `vkQueueSubmit` receives `VK_NULL_HANDLE` instead of dereferencing a null fence handle

## [0.13.0] - 2026-04-27

### Added

- **ASTC and ETC2 feature detection** — `Feature::astcTextureCompression` and `Feature::etc2TextureCompression` added to public API
  - **WebGPU** — queries `WGPUFeatureName_TextureCompressionETC2` / `ASTC` via `wgpuDeviceHasFeature`
  - **Metal** — reports ASTC+ETC2 on iOS; reports ASTC on Apple Silicon Macs (via `supportsBCTextureCompression` proxy)
  - **Vulkan (Linux & Android)** — queries `VkPhysicalDeviceFeatures::textureCompressionETC2` / `textureCompressionASTC_LDR`
  - **DirectX 12** — ETC2/ASTC unsupported on native DX12 (no change)
- **Compressed texture block helpers** — `isCompressedFormat()`, `getPixelFormatBlockDimensions()`, `getPixelFormatBlockBytes()` in `pixel_format.hpp`
  - All BC, ETC2, and ASTC variants correctly report block dimensions and byte sizes
- **WASM CI** — GitHub Actions job (`build-wasm`) compiles the WebGPU backend with Emscripten on every push/PR
- **Async callback APIs** for non-blocking GPU readback on WebGPU/WASM
  - `Buffer::downloadAsync(offset, length, data, callback)` — chains `wgpuQueueOnSubmittedWorkDone` → `wgpuBufferMapAsync` → user callback without `emscripten_sleep`
  - `Texture::downloadAsync(mipLevel, arrayLayer, data, length, callback)` — same async chain for texture-to-buffer readback
  - `CommandBuffer::getGPUExecutionTimeAsync(callback)` — async timestamp query readback
  - Non-WebGPU backends implement these as immediate callbacks (synchronous behavior, same-thread)

### Fixed

- **WebGPU `Device::waitForIdle()`** — now actually blocks until GPU work completes using `emscripten_sleep` polling (previously returned immediately, breaking synchronization)
- **WebGPU `copyBufferToTexture` / `copyTextureToBuffer`** — extent now uses mip-level dimensions instead of full texture dimensions (previously copied wrong size for `mipLevel > 0`)
- **WebGPU mipmap generation resource leak** — `initMipmapGenResources` now rolls back partial allocations on failure (previously leaked `vsModule` if `fsModule` failed, causing permanent mipmap generation failure)
- **WebGPU `calculateTextureSize`** — now uses block-based math for compressed formats (`ceil(w/blockW) * ceil(h/blockH) * blockBytes`) instead of `w * h * bpp`, fixing severe over/under-allocation for BC/ETC2/ASTC textures
- **WebGPU `Texture::upload` / `download` / `downloadAsync`** — now compute row lengths and image sizes in block rows for compressed formats; previously passed bit counts as byte counts, causing incorrect data transfers for all formats

### Changed

- **`CommandEncoder::generateMipmaps` returns `bool`** instead of `void`
  - Returns `true` when mip generation commands were successfully recorded
  - Returns `false` for error conditions: null texture, wrong type, wrong usage, unsupported format, resource creation failure, or no mip levels to generate
  - Updated in all backends: WebGPU, Metal, Vulkan (Linux & Android), DirectX 12

### Tests

- `GenerateMipmapsProducesCorrectContent` — pixel-correctness test: uploads solid red to an 8×8 RGBA8 texture, generates 4 mip levels, downloads each level and verifies they all remain red
- Fixed `GetPixelFormatSize.ETC2CompressedFormats` universal test — `etc2_rgb8a1unorm` is 4 bits/texel (was incorrectly expecting 8)

### Tests

- `Buffer.AsyncDownloadRoundtrip` — verifies async buffer download produces correct data
- `Texture.AsyncDownloadRoundtrip` — verifies async texture download produces correct data
- `CommandBuffer.GetGPUExecutionTimeAsyncWorksAfterSubmission` — verifies async timing callback fires without crash

## [0.12.0] - 2026-04-23

### Added

- **Mipmap generation** — `CommandEncoder::generateMipmaps(texture)`
  - **Metal** — uses native `MTL::BlitCommandEncoder::generateMipmaps()`
  - **Vulkan (Linux & Android)** — iterative `vkCmdBlitImage` with `VK_FILTER_LINEAR` from mip N-1 into mip N
  - **DirectX 12** — shader-based render pass using `D3DCompile`-time HLSL, fullscreen triangle pixel shader with bilinear sampling, per-format PSO caching on `DeviceData`
- **`CommandEncoder::copyTextureToTexture` per-mip support** — added `srcMipLevel` and `dstMipLevel` parameters to the public API
  - **DirectX 12** — previously a stub; now fully implemented via `CopyTextureRegion` with subresource indices
  - **Metal** — passes mip levels through to `MTL::BlitCommandEncoder::copyFromTexture`
  - **Vulkan (Linux & Android)** — `vkCmdCopyImage` now targets specific mip levels with per-level layout barriers

### Tests

- `CopyTextureToTextureMipLevels` — integration test that uploads to mip 0, copies mip 0 → mip 1, and verifies the result
- `GenerateMipmapsDoesNotCrash` — smoke test covering the new mipmap generation API

## [0.11.1] - 2026-04-23

### Fixed

- **CMake** `target_include_directories` guarded with `INTERFACE_LIBRARY` check to avoid errors on header-only alias targets
- **Linux Vulkan** `recreateSwapchain` moved into `systems::leal::campello_gpu` namespace so `command_encoder.cpp` can link against it
- **Linux Vulkan** added missing `#include <cstring>` in `buffer.cpp` and `texture.cpp`
- **Linux Vulkan** added missing forward declaration for `findMemoryType` in `device.cpp`
- **Linux Vulkan** added missing `default` cases to `getAddressMode`, `getCompareOp`, and `pixelFormatToNative` switch statements
- **Public API** `command_buffer.hpp` — added missing `#include <cstdint>`
- **Universal** `pixel_format.cpp` — added missing `default` cases to `getPixelFormatSize` and `pixelFormatToString` switch statements

## [0.11.0] - 2026-04-23

### Added

- **Linux windowed desktop support** — full X11 and Wayland swapchain integration
  - New public header `inc/campello_gpu/platform/linux_surface.hpp` with `LinuxSurfaceInfo` and `LinuxWindowApi` enum
  - `Device::createDevice(pd)` accepts `LinuxSurfaceInfo*` as the `pd` parameter
  - X11: `vkCreateXlibSurfaceKHR` loaded dynamically via `vkGetInstanceProcAddr`; no X11 link-time dependency
  - Wayland: `vkCreateWaylandSurfaceKHR` loaded dynamically via `vkGetInstanceProcAddr`; no Wayland link-time dependency
  - Instance extensions `VK_KHR_xlib_surface` and `VK_KHR_wayland_surface` enabled only when reported by the Vulkan loader (headless Linux remains fully functional)
  - Surface capabilities and formats queried before queue-family selection; `vkGetPhysicalDeviceSurfaceSupportKHR` used when a surface is present
  - `Device::getSwapchainTextureView()` now returns a `TextureView::fromNative()` wrapper around the active swapchain image view instead of `nullptr`
  - Swapchain image index cached in `DeviceData` and updated during `CommandEncoder::beginRenderPass()` after `vkAcquireNextImageKHR`

- **Window resize handling** — swapchain recreation on both reactive and proactive paths
  - `recreateSwapchain()` (previously `static` in `device.cpp`) now accessible from `command_encoder.cpp` via declaration in `common.hpp`
  - Reactive: `Device::submit()` already recreated the swapchain when `vkQueuePresentKHR` returned `VK_ERROR_OUT_OF_DATE_KHR` / `VK_SUBOPTIMAL_KHR`
  - Proactive: `CommandEncoder::beginRenderPass()` now detects `VK_ERROR_OUT_OF_DATE_KHR` from `vkAcquireNextImageKHR`, calls `recreateSwapchain()`, and returns `nullptr` so the next frame starts fresh
  - `CommandEncoderHandle` gains a `DeviceData* deviceData` back-pointer (forward-declared to avoid header cycles) for shared state updates

- **Acceleration-structure descriptor binding** — `Device::createBindGroup()` now supports `AccelerationStructure` entries
  - Builds `VkWriteDescriptorSetAccelerationStructureKHR` and chains it through `VkWriteDescriptorSet::pNext`
  - Uses `VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR`
  - Required for ray-tracing descriptor sets that bind TLAS/BLAS resources

- **Linux windowed example** (`examples/linux/`)
  - Raw X11 example (`main.cpp`) that opens a 640×480 window and clears the swapchain to a rotating color
  - `examples/linux/CMakeLists.txt` — standalone or in-tree build; links `campello_gpu` + `X11`
  - `examples/linux/README.md` — build/run instructions and Wayland usage notes
  - Root `CMakeLists.txt` includes `examples/linux/` when `BUILD_EXAMPLES=ON` on Linux

### CI

- **New `build-linux-vulkan` job** in `.github/workflows/ci.yml`
  - Runs on `ubuntu-latest`
  - Installs `libvulkan-dev` and `mesa-vulkan-drivers`
  - Builds `libcampello_gpu.so` (not just universal tests)
  - Builds integration tests
  - Runs universal tests
  - Attempts to run integration tests via Mesa lavapipe (`VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/lvp_icd.x86_64.json`)

### Fixed

- **Vulkan** `device.cpp`: `chosenFormat` variable shadowing — the inner `VkSurfaceFormatKHR chosenFormat` inside the swapchain `if` block shadowed the outer variable, causing `deviceData->surfaceFormat` to always be initialized to `{}` even when a real surface existed; fixed by assigning to the outer variable

## [0.10.0] - 2026-04-22

### Added

- **Cubemap texture support** (`ttCube`, `ttCubeArray`) across all backends
  - `TextureType::ttCube = 5` and `TextureType::ttCubeArray = 6` added to public enum
  - WebGPU-style semantics: storage is a 2D texture with `depthOrArrayLayers = 6` (or multiple thereof); cubemap semantics come from the **view** dimension passed to `Texture::createView(..., dimension)`
  - **Metal**: `createTexture()` maps `ttCube` → `MTLTextureTypeCube`, `ttCubeArray` → `MTLTextureTypeCubeArray`; `tt2d` with `depth > 1` uses `MTLTextureType2DArray`; `getDimension()` and `getDepthOrArrayLayers()` updated for cube types
  - **Vulkan**: `createTexture()` sets `arrayLayers` from `depth` for 2D textures, adds `VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT` for cube-compatible images; `createView()` supports `VK_IMAGE_VIEW_TYPE_CUBE` and `VK_IMAGE_VIEW_TYPE_CUBE_ARRAY`
  - **DirectX**: `createView()` bug fixed — now correctly switches on the `dimension` parameter (was erroneously using `h->dimension`); added `D3D12_SRV_DIMENSION_TEXTURECUBE` and `D3D12_SRV_DIMENSION_TEXTURECUBEARRAY` descriptors
  - Integration tests: `CreateCubeTextureDirectly`, `CreateCubeArrayTextureDirectly`, `CreateCubeViewFrom2DArray`, `CreateCubeArrayViewFrom2DArray`

- **Linux Vulkan backend** — full headless Vulkan 1.x backend for Linux (`src/vulkan_linux/`)
  - Copy-and-adapt from the production-ready Android Vulkan backend
  - All core API implemented: Device, Adapter, Buffer, Texture, ShaderModule, RenderPipeline, ComputePipeline, BindGroup, CommandEncoder, RenderPassEncoder, ComputePassEncoder, QuerySet, Sampler, Fence
  - Dynamic rendering (`VK_KHR_dynamic_rendering`) for render passes
  - GPU timing via timestamp queries
  - Full metrics & observability: resource counters, memory tracking, pass performance stats, memory pressure management
  - Proper device-local image memory allocation for textures (fixed missing image memory bind from Android backend)
  - Headless-only in this release: windowed X11/Wayland swapchain support deferred to a future phase
  - Hardware ray tracing deferred: `AccelerationStructure`, `RayTracingPipeline`, and `RayTracingPassEncoder` compile but return nullptr until RT extensions are wired up
  - `linux.cmake` updated to build a full `SHARED` library linking `Vulkan::Vulkan`
  - Integration tests updated to run on Linux (`__linux__` added to all `tryCreateDevice()` helpers)

---

## [0.9.0] - 2026-04-19

### Added

- **CMake package installation support** — `campello_gpu` can now be consumed via `find_package(campello_gpu)` in addition to `FetchContent`/`add_subdirectory`
  - `include(GNUInstallDirs)` for standard install path variables
  - `campello_gpu::campello_gpu` alias target works transparently in both `add_subdirectory` and `find_package` contexts
  - `install(TARGETS)` exports the library to `lib/cmake/campello_gpu/campello_gpuTargets.cmake`
  - `install(DIRECTORY inc/)` installs public headers to the system include path
  - `cmake/campello_gpuConfig.cmake.in` — package config template for `find_package` discovery
  - `campello_gpuConfigVersion.cmake` generated via `write_basic_package_version_file` with `SameMajorVersion` compatibility

---

## [0.8.1] - 2026-04-12

### Added

- **New Device synchronization API**
  - `Device::scheduleNextPresent(void* nativeDrawable)` — schedules a platform drawable to be presented after the next submitted command buffer completes; on Metal this fixes "present before render" artefacts by tying presentation to GPU completion and display vsync; no-op on Vulkan and DirectX (presentation handled inside `submit()`)
  - `Device::waitForIdle()` — blocks the calling thread until all previously submitted commands have finished executing on the GPU; useful for cross-device synchronization when one device renders to a texture that another will read

### Fixed

- **Metal** `RenderPassEncoder::setBindGroup` and `RayTracingPassEncoder::setBindGroup` — texture handles were incorrectly cast via `reinterpret_cast` instead of accessing the native handle through the proper indirection, causing crashes when binding textures; corrected to use `tvh->cpuHandle.ptr` for texture and sampler binding

### Test Coverage

- 4 new `RenderPassEncoder` tests for `setBindGroup`:
  - `SetBindGroupWithNullDoesNotCrash`
  - `SetBindGroupWithEmptyGroupDoesNotCrash`
  - `SetBindGroupWithTextureDoesNotCrash` — validates the texture handle casting fix
  - `SetBindGroupWithSamplerDoesNotCrash`

---

## [0.8.0] - 2026-04-12

### Added

**Comprehensive Metrics & Observability System (3-Phase Implementation)**

- **Phase 1 — Resource & Command Counters**
  - `ResourceCounters` struct — live counts of buffers, textures, pipelines, acceleration structures, shader modules, samplers, bind groups, etc.
  - `CommandStats` struct — accumulated submission statistics: command buffers submitted, render/compute/ray tracing passes, draw/dispatch/trace/copy counts
  - `Device::getResourceCounters()`, `Device::getCommandStats()`, `Device::resetCommandStats()`
  - `Metrics` aggregate struct combining memory info, resource counters, and command stats
  - `Device::getMetrics()` convenience method returning complete snapshot

- **Phase 2 — Memory Usage Tracking**
  - `ResourceMemoryStats` struct — per-resource-type byte tracking:
    - `bufferBytes`, `textureBytes`, `accelerationStructureBytes`, `shaderModuleBytes`, `querySetBytes`
    - `totalTrackedBytes` (sum of all types)
    - Peak tracking: `peakBufferBytes`, `peakTextureBytes`, `peakAccelerationStructureBytes`, `peakTotalBytes`
  - `Device::getResourceMemoryStats()` — current memory breakdown
  - `Device::resetPeakMemoryStats()` — reset high-water marks
  - Automatic byte tracking on all resource create/destroy operations across all backends
  - Atomic counters ensure thread-safe updates without contention

- **Phase 3 — GPU Timing & Memory Pressure Management**
  - **GPU Timestamp Collection** (all backends):
    - `CommandBuffer::getGPUExecutionTime()` — returns actual GPU execution time in nanoseconds
    - Metal: uses `MTLCommandBuffer::GPUStartTime`/`GPUEndTime` with timestamp calibration via `sampleTimestamps`
    - Vulkan: uses `VK_QUERY_TYPE_TIMESTAMP` with query pools; start (`TOP_OF_PIPE`) and end (`BOTTOM_OF_PIPE`) timestamps
    - DirectX 12: uses `D3D12_QUERY_HEAP_TYPE_TIMESTAMP` with `EndQuery`/`ResolveQueryData` to readback buffer
  - `PassPerformanceStats` struct — accumulated GPU timing per pass type (render/compute/ray tracing)
  - `Device::getPassPerformanceStats()`, `Device::resetPassPerformanceStats()`
  - **Memory Pressure Management**:
    - `MemoryPressureLevel` enum — `Normal`, `Warning`, `Critical`
    - `MemoryBudget` struct — configurable thresholds (`warningThresholdPercent` 80%, `criticalThresholdPercent` 95%, `targetUsagePercent` 70%)
    - `MemoryPressureCallback` type — user-registered callback invoked on pressure level changes
    - `Device::getMemoryPressureLevel()`, `Device::setMemoryBudget()`, `Device::getMemoryBudget()`
    - `Device::setMemoryPressureCallback()`, `Device::checkMemoryPressure()`
  - `MetricsWithTiming` struct — extends `Metrics` with GPU pass performance data
  - `Device::getMetricsWithTiming()` — complete profiling snapshot

### Changed

- **Metal** `Buffer` and `Texture` handles now store `allocatedSize` and `deviceData` pointer for memory tracking
- **Vulkan** `CommandBufferHandle` extended with GPU timing fields (timestamp query results)
- **DirectX** `CommandBufferHandle` extended with `ID3D12QueryHeap*` and `ID3D12Resource*` for timestamp queries
- Internal `MetalDeviceData`, `DeviceData` (Vulkan), `DeviceData` (DirectX) extended with metrics counters

### Test Coverage

- 29 Device tests covering all metrics phases:
  - Resource counters (buffer, texture, sampler creation)
  - Memory stats (bytes tracked, peak tracking)
  - GPU timing (pass performance stats)
  - Memory pressure (budget configuration, callbacks)
- 2 CommandBuffer tests for GPU execution time retrieval

---

## [0.7.1] - 2026-04-11

### Fixed

- **Metal** `Device::createTexture()` — use `MTLStorageModeShared` instead of `MTLStorageModeManaged` for color textures on iOS and Simulator; `Managed` is macOS-only and caused a validation failure on iOS targets
- **Metal** `Device::createBuffer()` — use `MTLResourceStorageModeShared` instead of `MTLResourceStorageModeManaged` for non-mappable buffers on iOS and Simulator; same macOS-only restriction applies

---

## [0.7.0] - 2026-04-07

### Added

- **Ray tracing support** — full hardware-accelerated ray tracing on all three backends (Vulkan/Android, Metal/macOS+iOS, DirectX 12/Windows)
- **New public types**: `AccelerationStructure`, `RayTracingPipeline`, `RayTracingPassEncoder`
- **New descriptors**: `AccelerationStructureGeometryDescriptor`, `BottomLevelAccelerationStructureDescriptor`, `TopLevelAccelerationStructureDescriptor`, `RayTracingPipelineDescriptor`, `RayTracingShaderDescriptor`
- **New constants**: `AccelerationStructureBuildFlag` (`preferFastTrace`, `preferFastBuild`, `allowUpdate`, `allowCompaction`), `AccelerationStructureGeometryType` (`triangles`, `aabbs`), `ShaderStage` values for `rayGeneration`, `rayMiss`, `rayClosestHit`, `rayAnyHit`, `rayIntersection`
- **New `BufferUsage` values**: `accelerationStructureInput`, `accelerationStructureStorage`
- **`BindGroup` acceleration structure binding** — `EntryObjectType::accelerationStructure` for binding TLAS/BLAS in bind groups
- **`Device` RT factory methods**: `createBottomLevelAccelerationStructure()`, `createTopLevelAccelerationStructure()`, `createRayTracingPipeline()`
- **`CommandEncoder` RT commands**: `buildAccelerationStructure()` (BLAS and TLAS overloads), `updateAccelerationStructure()`, `copyAccelerationStructure()`, `beginRayTracingPass()`
- **`RayTracingPassEncoder`**: `setPipeline()`, `setBindGroup()`, `traceRays(width, height, depth)`, `end()`
- **Vulkan backend** (`src/vulkan_android/`): BLAS/TLAS via `VK_KHR_acceleration_structure`, RT pipeline via `VK_KHR_ray_tracing_pipeline`, SBT construction, `vkCmdTraceRaysKHR` dispatch
- **Metal backend** (`src/metal/`): BLAS/TLAS via `MTLPrimitiveAccelerationStructure`/`MTLInstanceAccelerationStructure`, RT pipeline via `MTLComputePipelineState` + `metal::raytracing::intersector`
- **DirectX 12 backend** (`src/directx/`): BLAS/TLAS via `ID3D12Device5::BuildRaytracingAccelerationStructure`, RT pipeline via `CreateStateObject` (DXR state object), shader table construction, `DispatchRays`
- **Ray tracing integration tests** (`tests/platform/test_raytracing.cpp`): 12 GPU tests, skipped automatically when `Feature::raytracing` is absent
- **Apple ray tracing example** (`examples/apple/`): Metal shader (`RaytracingShaders.metal`) + ObjC++ demo (`RaytracingDemo.mm`) — single-triangle BLAS/TLAS, barycentric colour shading
- **Android ray tracing example** (`examples/android/`): C++ demo (`RaytracingDemo.cpp`) — BLAS/TLAS via campello_gpu, SPIR-V shaders loaded from APK assets, GLSL reference source in comments

---

## [0.6.1] - 2026-04-06

### Fixed

- **DirectX** `CommandEncoder::copyBufferToTexture()` — implemented full 6-parameter version (`source`, `sourceOffset`, `bytesPerRow`, `destination`, `mipLevel`, `arrayLayer`); uses `GetCopyableFootprints` for subresource layout, overrides `RowPitch` when `bytesPerRow` is provided, and performs `COMMON→COPY_DEST→COMMON` resource barrier transitions around `CopyTextureRegion`; previously a no-op stub

---

## [0.6.0] - 2026-04-06

### Added

- **Vulkan** `CommandEncoder::copyBufferToTexture()` — proper 6-parameter implementation (`source`, `sourceOffset`, `bytesPerRow`, `destination`, `mipLevel`, `arrayLayer`) with layout transitions; public header signature updated to match (previously a no-parameter stub)
- **Vulkan** `CommandEncoder::copyTextureToBuffer()` — implemented via `vkCmdCopyImageToBuffer` with `TRANSFER_SRC_OPTIMAL` layout transitions and layout restore
- **Vulkan** `CommandEncoder::copyTextureToTexture()` — implemented via `vkCmdCopyImage` with per-image layout transitions
- **Vulkan** `CommandEncoder::beginRenderPass()` — offscreen rendering path: when `colorAttachments[0].view` is set, uses the provided `TextureView` image instead of acquiring a swapchain image; depth/stencil attachment from `descriptor.depthStencilAttachment` now fully wired (`pDepthAttachment`, `pStencilAttachment`) with format-based aspect detection and `DEPTH_STENCIL_ATTACHMENT_OPTIMAL` transition
- **Vulkan** `RenderPassEncoder::setBindGroup()` — implemented via `vkCmdBindDescriptorSets` on the graphics bind point using the pipeline layout cached by `setPipeline()`
- **Vulkan** `RenderPassEncoder::beginOcclusionQuery()` / `endOcclusionQuery()` — implemented via `vkCmdBeginQuery` / `vkCmdEndQuery`; `VkQueryPool` wired from `BeginRenderPassDescriptor::occlusionQuerySet`
- **Vulkan** `RenderPassEncoder::end()` — branches on swapchain vs offscreen: swapchain images transition to `PRESENT_SRC_KHR`, offscreen images to `GENERAL`
- **Vulkan** `ComputePassEncoder::setBindGroup()` — pipeline layout now correctly sourced from the handle (cached by `setPipeline()`) instead of `VK_NULL_HANDLE`
- **Vulkan** `Texture::upload()` — rewrote from staging-buffer-only to a full one-shot command buffer that issues `vkCmdCopyBufferToImage` with `UNDEFINED→TRANSFER_DST_OPTIMAL→SHADER_READ_ONLY_OPTIMAL` transitions; all mip levels covered
- **Vulkan** `Texture::download()` — implemented: allocates host-visible readback buffer, one-shot command buffer, `TRANSFER_SRC_OPTIMAL` transition, `vkCmdCopyImageToBuffer`, synchronous fence wait, memcpy to CPU
- **Vulkan** `Buffer::download()` — implemented via `vkMapMemory` + `vkInvalidateMappedMemoryRanges`
- **Vulkan** `Adapter::getFeatures()` — now queries `vkGetPhysicalDeviceFeatures` and `vkGetPhysicalDeviceFormatProperties`; reports `geometryShader`, `bcTextureCompression`, `depth24Stencil8PixelFormat`; `getAdapters()` stores `VkPhysicalDevice` directly in `native` instead of an index
- **Vulkan** `Device::createRenderPipeline()` — depth/stencil state (`VkPipelineDepthStencilStateCreateInfo`) now fully populated from `descriptor.depthStencil` including compare op, write enable, stencil front/back ops, read/write masks; wired to `pDepthStencilState`; `pipelineRenderingCreateInfo` now sets `depthAttachmentFormat` and `stencilAttachmentFormat` from `descriptor.depthStencil->format`
- **Vulkan** `Device::submit()` — swapchain recreation on `VK_ERROR_OUT_OF_DATE_KHR` or `VK_SUBOPTIMAL_KHR` from `vkQueuePresentKHR`: re-queries surface capabilities, rebuilds swapchain with `oldSwapchain`, destroys old image views, recreates image views at the new size
- **Vulkan** Swapchain format selection — now prefers `VK_FORMAT_B8G8R8A8_SRGB` / `VK_FORMAT_R8G8B8A8_SRGB` with `VK_COLOR_SPACE_SRGB_NONLINEAR_KHR`; falls back to `surfaceFormats[0]`
- **API** `RenderPipelineDescriptor::layout` — new optional `std::shared_ptr<PipelineLayout>` field; when set, the caller's `VkPipelineLayout` is used directly, enabling `setBindGroup()` in render pipelines; when absent, an empty layout is auto-created

### Fixed

- **Vulkan** `Device::~Device()` — leaked `VkSwapchainKHR`, two `VkSemaphore`, all swapchain `VkImageView`s, `VkSurfaceKHR`, and `VkDescriptorPool`; all now destroyed in correct order behind `vkDeviceWaitIdle`
- **Vulkan** `createRenderPipeline()` `stageCount` — was hardcoded to `2`; vertex-only pipelines (no fragment shader) would submit an incorrect count; now uses `shaderStages.size()`
- **Vulkan** `createTexture()` default image view — always used `VK_IMAGE_ASPECT_COLOR_BIT` for all formats; depth/stencil textures now get `DEPTH_BIT`, `STENCIL_BIT`, or `DEPTH_BIT | STENCIL_BIT` based on format
- **Vulkan** `createRenderPipeline()` — set `pipelineInfo.renderPass` to a real `VkRenderPass` despite using `VK_KHR_dynamic_rendering`; spec requires `VK_NULL_HANDLE`; dead render pass creation removed
- **Vulkan** `Device::submit()` — always passed swapchain semaphores regardless of whether a swapchain was present; headless and compute-only submissions now use no semaphores
- **Vulkan** `Device::createCommandEncoder()` — `vkAllocateCommandBuffers` return value was unchecked; now returns `nullptr` on failure
- **Vulkan** Debug log strings `"pepe1"`, `"pepe2"`, `"pepe3"` removed from `device.cpp`
- **API** `DepthStencilAttachment::stencilRadOnly` — renamed to `stencilReadOnly` (typo in public header)

### Changed

- **Vulkan** `createTexture()` default view — `TextureViewHandle` now stores `VkFormat format` for use in depth attachment setup and format-dependent logic
- **Vulkan** `RenderPassEncoderHandle` — extended with `isSwapchain`, `currentSwapchainImage`, `offscreenImage`, `offscreenExtent`, `queryPool`, `pipelineLayout` fields
- **Vulkan** `RenderPipelineHandle` — `VkRenderPass renderPass` removed (no longer created); `ownsPipelineLayout` flag added to track ownership of auto-created layouts

---

## [0.5.2] - 2026-04-06

### Fixed
- **Android** `texture_view.cpp` — `TextureView::fromNative` used `static_cast<VkImageView>(nativeTex)` which is rejected on 32-bit ABIs (`armeabi-v7a`, `x86`) where `VkImageView` is `uint64_t` and not a pointer type; changed to `reinterpret_cast`

### CI
- **Android** build matrix expanded from a single `arm64-v8a` job to all four supported ABIs: `arm64-v8a`, `armeabi-v7a`, `x86_64`, `x86`
- Removed `continue-on-error: true` from the Android CI job — the Vulkan backend now links successfully on all ABIs

---

## [0.5.1] - 2026-04-06

### Fixed
- **Linux** `pixel_format.hpp` — added missing `#include <cstdint>` causing `uint32_t` build errors on GCC
- **Android** `command_encoder.cpp` — fixed `copyTextureToBuffer` signature mismatch between header declaration and implementation
- **Android** dynamic rendering — `vkCmdBeginRendering`/`vkCmdEndRendering` are Vulkan 1.3 functions; now loaded dynamically via `vkGetDeviceProcAddr` as `vkCmdBeginRenderingKHR`/`vkCmdEndRenderingKHR` for compatibility with Android API 28 (Vulkan 1.1)

---

## [0.5.0] - 2026-03-30

### Added
- **New types** `Offset3D` and `Extent3D` in `campello_gpu/types/` — 3D signed offset and unsigned extent structures for texture/buffer operations
- **Tests** `CommandEncoder::copyTextureToTexture` — 3 integration tests covering full copy, offset-based copy, and partial region copy scenarios

### Changed
- **API** `CommandEncoder::copyTextureToTexture` — signature changed from `(source, destination, width, height)` to `(source, sourceOffset, destination, destinationOffset, extent)` enabling sub-rectangle copies with source and destination offsets
- **Metal** `copyTextureToTexture` — fully implemented using new `Offset3D` and `Extent3D` types mapped to `MTL::Origin` and `MTL::Size`
- **DirectX 12** `copyTextureToTexture` — signature updated (implementation pending)
- **Vulkan** `copyTextureToTexture` — signature updated (implementation pending)

---

## [0.4.1] - 2026-03-28

### Fixed
- **Metal** `command_encoder.hpp` — missing `#include <campello_gpu/texture.hpp>` caused `Texture` to be unresolvable when `Metal.hpp` was included first in `command_encoder.cpp`, as `MTL::Texture` shadowed the public type
- **Metal** `createShaderModule` — was compiling bytecode immediately via `newLibrary()`, rejecting arbitrary or empty bytes; now stores raw bytes and defers compilation to pipeline creation time, matching the intended lazy-validation contract
- **Metal** `createRenderPipeline` — now returns `nullptr` when `descriptor.vertex.module` is null instead of crashing Metal with a missing vertex function
- **Metal** `ComputePassEncoder::dispatchWorkgroups` / `dispatchWorkgroupsIndirect` — calling these without a compute pipeline set caused a Metal crash; both methods now early-return when no pipeline has been bound

---

## [0.4.0] - 2026-03-28

### Added
- **All backends** GPU→CPU readback support — new `Buffer::download()` method for reading back buffer data to CPU memory
- **All backends** `CommandEncoder::copyTextureToBuffer()` — copies texture subresource data to a buffer for readback operations
- **All backends** `Texture::download()` convenience method — synchronous texture readback that handles buffer creation, command submission, and data copy
- **DirectX 12** Readback heap buffer support in `createBuffer()` — buffers created with `BufferUsage::copyDst | BufferUsage::mapRead` use `D3D12_HEAP_TYPE_READBACK`
- **Tests** Buffer upload/download roundtrip tests with random data verification
- **Tests** Texture upload/download roundtrip tests for RGBA8, R8 formats and various sizes

### Changed
- **DirectX 12** `BufferHandle` now tracks `isReadback` flag and `queue` pointer for readback operations

---

## [0.3.9] - 2026-03-23

### Fixed
- **DirectX 12** `RenderPassEncoder::setVertexBuffer` — `StrideInBytes` was hardcoded to `0`; vertex strides are now stored in `RenderPipelineHandle` at pipeline creation time, copied into `RenderPassEncoderHandle` on `setPipeline`, and applied correctly when building the `D3D12_VERTEX_BUFFER_VIEW`

---

## [0.3.8] - 2026-03-23

### Added
- **DirectX 12** `drawIndirect` / `drawIndexedIndirect` on `RenderPassEncoder` — implemented via `ID3D12CommandSignature`; signatures are created lazily on first use and cached on `DeviceData`
- **DirectX 12** `dispatchWorkgroupsIndirect` on `ComputePassEncoder` — implemented via `ID3D12CommandSignature` with the same lazy-cache pattern
- **DirectX 12** `beginOcclusionQuery` / `endOcclusionQuery` on `RenderPassEncoder` — propagates `QuerySet` heap and type from `BeginRenderPassDescriptor::occlusionQuerySet` into the encoder handle; calls `BeginQuery` / `EndQuery` on the command list
- **DirectX 12** `RenderPassEncoder::setBindGroup` — binds SRV/CBV and sampler descriptor tables via `SetGraphicsRootDescriptorTable`
- **DirectX 12** `getSwapchainTextureView` — lazily resizes the swapchain when the window dimensions change (stores `HWND` in `DeviceData`; calls `ResizeBuffers` + recreates RTVs before returning the current back-buffer view)
- **Tests** Windows DLL copy step in `tests/CMakeLists.txt` — copies `campello_gpu.dll` next to the test binary on `WIN32` so CTest can locate it during discovery and execution

### Fixed
- **DirectX 12** `CommandEncoder::beginComputePass` — `deviceData` was not forwarded to `ComputePassEncoderHandle`, making indirect dispatch and future device-dependent operations unavailable inside compute passes
- **DirectX 12** `Device` destructor — cached command signatures (`drawCmdSig`, `drawIndexedCmdSig`, `dispatchCmdSig`) were not released

---

## [0.3.7] - 2026-03-21

### Added
- **All backends** Alpha-blending support in `createRenderPipeline` — new public types `BlendFactor`, `BlendOperation`, `BlendComponent`, and `BlendState` in `fragment_descriptor.hpp`; `ColorState` gains an `std::optional<BlendState> blend` field. When set, blending is enabled for that color attachment; when absent (default), the attachment remains opaque
- **Metal** `createRenderPipeline` — reads `ColorState::blend` and calls `setBlendingEnabled` / `setRgbBlendOperation` / `setSourceRGBBlendFactor` / `setDestinationRGBBlendFactor` / `setAlphaBlendOperation` / `setSourceAlphaBlendFactor` / `setDestinationAlphaBlendFactor` on each color attachment
- **Vulkan** `createRenderPipeline` — reads `ColorState::blend` per target and builds a `VkPipelineColorBlendAttachmentState` vector with correct `VkBlendFactor` / `VkBlendOp` values (explicit mapping required as Vulkan and Metal factor orderings differ)
- **DirectX 12** `createRenderPipeline` — reads `ColorState::blend` per target and fills `D3D12_RENDER_TARGET_BLEND_DESC` using `toD3D12Blend` / `toD3D12BlendOp` helpers; sets `IndependentBlendEnable = TRUE` when multiple render targets are present

---

## [0.3.6] - 2026-03-21

### Fixed
- **Metal** `Device::createTexture` — depth/stencil pixel formats (`depth16unorm`, `depth32float`, `depth24plus_stencil8`, `depth32float_stencil8`, `stencil8`) were always created with `StorageModeManaged`, which is invalid on macOS; they are now created with `StorageModePrivate`

---

## [0.3.5] - 2026-03-21

### Fixed
- **Metal** `RenderPassEncoder::setBindGroup` — method was entirely absent from `RenderPassEncoder`; textures, samplers, and buffers bound via a `BindGroup` were never forwarded to the Metal encoder, making textured rendering impossible
- **Metal** `Device::createBindGroup` — all resource entries from `BindGroupDescriptor` were discarded (`nullptr` stored); the bind group now retains a `MetalBindGroupData` struct containing the full entry list
- **Metal** `BindGroup` destructor — now correctly frees the `MetalBindGroupData` allocation

### Added
- **Metal** `RenderPassEncoder::setBindGroup` — iterates bind group entries and calls the appropriate Metal encoder methods (`setFragmentTexture`/`setVertexTexture`, `setFragmentSamplerState`/`setVertexSamplerState`, `setFragmentBuffer`/`setVertexBuffer`) so textures, samplers, and buffers are bound to both pipeline stages

---

## [0.3.4] - 2026-03-16

### Added
- Extended Windows/DirectX 12 integration test suite — 36 new GPU tests across 4 new files and 1 existing file:
  - `test_shader_module.cpp`: `createShaderModule` with arbitrary bytes, empty bytes, and multiple concurrent modules
  - `test_render_pipeline.cpp`: `createRenderPipeline` null/empty vertex shader (expected-null paths); `createComputePipeline` null/empty compute shader, with and without a `PipelineLayout`
  - `test_render_pass_encoder.cpp`: `beginRenderPass` (no attachments, `LoadOp::load`, `LoadOp::clear`); `setViewport` (origin zero and non-zero); `setScissorRect`; combined viewport + scissor; `setStencilReference` (zero and non-zero); `setVertexBuffer` (slot 0 and with byte offset); `setIndexBuffer` (`uint16` and `uint32`); `draw` and `drawIndexed`; `end` + `finish`; full off-screen clear pass end-to-end
  - `test_compute_pass_encoder.cpp`: `dispatchWorkgroups` (single, large, and repeated dispatches); `end`; `setBindGroup` with null and with a real `BindGroup`; `finish` after `end` and after `dispatchWorkgroups`
  - `test_command_encoder.cpp`: `Device::submit` with an empty command buffer

---

## [0.3.3] - 2026-03-15

### Added
- Extended universal test suite — 38 new tests with zero GPU dependency:
  - `test_constants_extended.cpp`: `ShaderStage` flag uniqueness and combination, `TextureUsage` flag uniqueness, `TextureType` values, `IndexFormat`, `CullMode`, `FrontFace`, `CompareOp` (8 values), `StencilOp` (8 values), `PrimitiveTopology` (5 values), `StorageMode`, `Aspect`, `ColorSpace`, `ComponentType` (glTF numeric values), `AccessorType`, `StepMode`
  - `test_descriptors_extended.cpp`: `StencilDescriptor`, `DepthStencilDescriptor` (optional stencil faces), `VertexAttribute/Layout/Descriptor`, `ColorState`, `ColorWrite` flags, `FragmentDescriptor`, `RenderPipelineDescriptor` (optional fields), `ColorAttachment`, `LoadOp`/`StoreOp`, `BeginRenderPassDescriptor`, `BindGroupDescriptor`, `ComputeDescriptor`, `ComputePipelineDescriptor`
- Extended integration test suite — 20 new GPU tests covering `Texture` and `CommandEncoder`:
  - `test_texture.cpp`: all 8 getter methods (`getWidth`, `getHeight`, `getFormat`, `getDimension`, `getMipLevelCount`, `getSampleCount`, `getUsage`, `getDepthOrArrayLayers`), `createView` (explicit args, multiple views), `upload`
  - `test_command_encoder.cpp`: `finish()` without a pass, multiple concurrent encoders, `clearBuffer` (full and partial range), `copyBufferToBuffer` (aligned and with offsets), `beginComputePass`, `writeTimestamp`, `resolveQuerySet`

### Fixed
- **Vulkan** `texture.cpp`: `getDimension()` declared `uint32_t` in the implementation but `TextureType` in the header — corrected return type
- **Vulkan** `compute_pass_encoder.cpp`: missing `#include <vector>` caused build failure on Android NDK clang
- **Vulkan** `device.cpp`: `VK_LAYER_KHRONOS_validation` hard-required at instance creation; emulators/devices without the layer returned `VK_ERROR_LAYER_NOT_PRESENT` and crashed — validation layer now only enabled when present
- **Vulkan** `device.cpp`: `getAdapters()` passed `nullptr` to `vkEnumeratePhysicalDevices` when `getInstance()` failed — added null guard
- **Vulkan** `device.cpp`: `createDevice()` crashed on `vkCreateAndroidSurfaceKHR` when `pd == nullptr` (headless/test mode) — surface, swapchain, and semaphore creation are now skipped entirely when no window handle is provided
- **Vulkan** `device.cpp`: `vkGetDeviceQueue` always used queue family index `0` — now uses the resolved `queueFamilyIndex`
- **CMake** `tests/CMakeLists.txt`: `gtest_discover_tests` ran the integration test binary on the host at build time, which fails for cross-compiled Android targets and deleted the binary — switched to `DISCOVERY_MODE PRE_TEST`

### Changed
- Android NDK target API raised from 30 to 35 to expose Vulkan 1.3 core symbols (`vkCmdBeginRendering`, `vkCmdEndRendering`) in the linker stub

---

## [0.3.2] - 2026-03-15

### Added
- Doxygen-style documentation (`/** */` / `///`) for the entire public API surface:
  - All core handle classes (`Adapter`, `Buffer`, `Texture`, `TextureView`, `Sampler`, `ShaderModule`, `RenderPipeline`, `ComputePipeline`, `PipelineLayout`, `BindGroup`, `BindGroupLayout`, `QuerySet`, `CommandBuffer`, `CommandEncoder`, `RenderPassEncoder`, `ComputePassEncoder`, `Device`)
  - All descriptor structs (`BeginRenderPassDescriptor`, `BindGroupDescriptor`, `BindGroupLayoutDescriptor`, `QuerySetDescriptor`, `PipelineLayoutDescriptor`, `RenderPipelineDescriptor`, `VertexDescriptor`, `FragmentDescriptor`, `DepthStencilDescriptor`, `SamplerDescriptor`, `ComputePipelineDescriptor`, `ComputeDescriptor`)
  - All constant enums (`BufferUsage`, `TextureUsage`, `PixelFormat`, `PrimitiveTopology`, `CullMode`, `FrontFace`, `FilterMode`, `WrapMode`, `CompareOp`, `StencilOp`, `IndexFormat`, `TextureType`, `Feature`, `ShaderStage`, `Aspect`, `StorageMode`, `QuerySetType`, `ColorSpace`)
  - `State` placeholder class

---

## [0.3.1] - 2026-03-15

### Fixed
- `RenderPassEncoder` / `ComputePassEncoder` constructors — `renderCommandEncoder()` and `computeCommandEncoder()` return autoreleased Metal objects; the missing `retain()` call caused EXC_BAD_ACCESS when the run loop's autorelease pool drained at the end of each rendered frame

### Added
- `.github/workflows/ci.yml` — GitHub Actions CI pipeline triggered on every push and pull-request:
  - **Universal tests** on macOS, Linux, and Windows (no GPU required)
  - **Metal integration tests** on macOS (GH-hosted runners are real Apple hardware)
  - **iOS build check** — cross-compiles the Metal backend for the iOS simulator (arm64, no code signing required)
  - **Android build check** — cross-compiles the Vulkan backend with the NDK (`arm64-v8a`, API 28); marked `continue-on-error` until remaining Vulkan implementations are complete
- `ios.cmake` — CMake platform file for iOS; identical Metal backend to `macos.cmake`, target platform/sysroot handled by CMake toolchain
- `linux.cmake` — placeholder CMake platform file for Linux; builds `src/pi/` only so CMake can configure and universal tests can run without a Vulkan backend

---

## [0.3.0] - 2026-03-15

### Added
- **Complete Metal/macOS backend** — all public API methods now fully implemented:
  - `Device::createShaderModule()` — loads compiled `.metallib` via `dispatch_data`
  - `Device::createRenderPipeline()` — full MTL PSO with vertex/fragment functions, color attachments, depth format, and vertex descriptor
  - `Device::createComputePipeline()` — MTL compute PSO
  - `Device::createSampler()` — full filter/wrap/compare/anisotropy mapping
  - `Device::createQuerySet()` — backed by shared `MTL::Buffer` (8 bytes/slot)
  - `Device::createCommandEncoder()` — creates `MTL::CommandBuffer` from stored command queue
  - `Device::createBindGroupLayout()`, `createBindGroup()`, `createPipelineLayout()` — no-op placeholders (Metal uses implicit binding)
  - `CommandEncoder` — `beginRenderPass`, `beginComputePass`, `clearBuffer`, `copyBufferToBuffer`, `resolveQuerySet`, `finish`
  - `RenderPassEncoder` — `draw`, `drawIndexed`, `drawIndirect`, `drawIndexedIndirect`, `setPipeline`, `setVertexBuffer`, `setIndexBuffer`, `setViewport`, `setScissorRect`, `setStencilReference`, `beginOcclusionQuery`, `endOcclusionQuery`, `end`
  - `ComputePassEncoder` — `setPipeline`, `dispatchWorkgroups`, `dispatchWorkgroupsIndirect`, `setBindGroup`, `end`
  - `CommandBuffer` — wraps `MTL::CommandBuffer`
  - `TextureView` — `createView()` via `MTL::Texture::newTextureView`
  - `Texture::upload()` — via `MTL::Texture::replaceRegion`
  - `Device::getEngineVersion()` — returns current version string
- `Device::submit(shared_ptr<CommandBuffer>)` — commits the recorded command buffer; closes the frame loop story on all backends
- `TextureView::fromNative(void*)` — static bridge factory to wrap a platform-native texture handle (e.g. `id<MTLTexture>`) into a `TextureView`; retained on construction, released on destruction
- `MetalDeviceData` internal struct — holds `MTL::Device*` and `MTL::CommandQueue*` together behind `Device::native`
- `MetalRenderEncoderData` internal struct — stores `MTL::RenderCommandEncoder*` plus index buffer state for `setIndexBuffer` + `drawIndexed`
- `MetalComputeEncoderData` internal struct — stores `MTL::ComputeCommandEncoder*` plus current pipeline for threadgroup size derivation
- **Triangle example** (`examples/apple/`) — `Renderer.mm` fully rewritten to use campello_gpu for all GPU work; only `view.currentDrawable` and `[drawable present]` remain as native calls
- `TODO.md` — comprehensive task list covering bugs and missing implementations across Metal, Vulkan, and DirectX backends
- Integration tests for Metal (`tests/platform/`) — 14 device tests and 7 buffer tests covering all newly implemented factory methods; all pass on macOS with Metal

### Fixed
- `RenderPassEncoder` / `ComputePassEncoder` constructors — `renderCommandEncoder()` and `computeCommandEncoder()` return autoreleased objects; missing `retain()` caused EXC_BAD_ACCESS when the run loop's autorelease pool drained after each rendered frame
- `BindGroupDescriptor` — replaced raw `union` containing `std::shared_ptr` members (which implicitly deleted the destructor) with `std::variant<BufferBinding, shared_ptr<Texture>, shared_ptr<Sampler>>`
- macOS example `Renderer.mm` — replaced stale `Device::getDefaultDevice()` / `getDevices()` calls (removed API) with `Device::getAdapters()`
- `friend class Device` added to `BindGroupLayout` so `Device::createBindGroupLayout()` can construct instances

### Changed
- `macos.cmake` — added `src/pi/utils.cpp` and all 13 new Metal source files to the library target
- `examples/apple/campello_test/Shaders.metal` — replaced textured-box shader with a minimal triangle shader (`vertexMain` / `fragmentMain`) using hardcoded positions and per-vertex colours; no vertex buffer required
- Integration test `tryCreateDevice()` — enabled `Device::createDefaultDevice(nullptr)` path for `__APPLE__` (was returning `nullptr`, skipping all tests)

---

## [0.2.0] - 2026-03-14

### Added
- Google Test unit test infrastructure (`tests/`) with two targets:
  - `campello_gpu_universal_tests` — enum values, pixel format utilities, descriptor construction; no GPU required, runs on every platform
  - `campello_gpu_integration_tests` — per-platform GPU device and buffer tests (opt-in via `BUILD_INTEGRATION_TESTS=ON`)
- `test.sh` — convenience script to configure, build, and run universal tests in one command
- `src/pi/pixel_format.cpp` — extracted `getPixelFormatSize` and `pixelFormatToString` from `utils.cpp` into a standalone translation unit with no platform or device dependencies; now included in all platform builds
- `src/metal/adapter.cpp` — Metal implementation of `Adapter` constructor and `getFeatures()`

### Fixed
- macOS build broken by missing `campello_gpu/context.hpp`: removed the unused `Context` class from `src/metal/context.cpp`; the file is kept as the required one-time Metal-cpp private implementation unit
- `src/metal/device.cpp` aligned with the public `Device` API:
  - `getDefaultDevice()` → `createDefaultDevice(void* pd)`
  - `getDevices()` → `getAdapters()` returning `std::vector<std::shared_ptr<Adapter>>`
  - `createBuffer(size, StorageMode)` → `createBuffer(size, BufferUsage)`
  - `createTexture(StorageMode, w, h, fmt, usage)` → full public signature with `TextureType`, depth, mip levels, and sample count
  - Added missing `createDevice(adapter, pd)`
- `src/metal/texture.cpp` aligned with the public `Texture` API:
  - `getPixelFormat()` → `getFormat()`
  - `getWidth()` / `getHeight()` return type corrected from `uint64_t` to `uint32_t`
  - `getUsageMode()` → `getUsage()` with correct `TextureUsage` flag mapping
  - Added `getDimension()`, `getMipLevelCount()`, `getSampleCount()`, `getDepthOrarrayLayers()`
- `macos.cmake` now includes `src/pi/pixel_format.cpp` and `src/metal/adapter.cpp`
- `android.cmake` now includes `src/pi/pixel_format.cpp` alongside `src/pi/utils.cpp`

---

## [0.1.1] - 2026-03-14

### Fixed
- `Buffer::upload` on Metal: corrected return type from `void` to `bool` to match the public header declaration; now returns `true` on success

---

## [0.1.0] - 2026-03-14

### Added

**WebGPU-inspired command API**
- `CommandEncoder`, `RenderPassEncoder`, `ComputePassEncoder`, `CommandBuffer` — full command recording and submission interface
- `beginRenderPass` / `beginComputePass` on `CommandEncoder`
- `draw`, `setPipeline`, `setVertexBuffer`, `setBindGroup`, `end` on `RenderPassEncoder`
- `dispatchWorkgroups`, `setPipeline`, `setBindGroup`, `end` on `ComputePassEncoder`

**Pipeline system**
- `RenderPipeline` and `ComputePipeline` types with full descriptor support
- `PipelineLayout` and `BindGroupLayout` for shader resource binding
- `BindGroup` for binding concrete resources to a layout
- `createRenderPipeline`, `createComputePipeline`, `createPipelineLayout`, `createBindGroupLayout`, `createBindGroup` on `Device`
- Vertex descriptor (`VertexDescriptor`) for vertex buffer layout definition
- Fragment descriptor (`FragmentDescriptor`)
- Depth/stencil descriptor (`DepthStencilDescriptor`)

**Resource types**
- `ShaderModule` — compiled shader bytecode (SPIR-V on Vulkan)
- `Sampler` with `SamplerDescriptor` (filter mode, wrap mode)
- `TextureView` type and `BeginRenderPassDescriptor` attachment support
- `QuerySet` with `QuerySetDescriptor`

**Constants reorganized into `constants/` subdirectory**
- `aspect.hpp`, `index_format.hpp`, `compare_op.hpp`, `filter_mode.hpp`
- `query_set_type.hpp`, `shader_stage.hpp`, `stencil_op.hpp`, `wrap_mode.hpp`
- Existing constants (`BufferUsage`, `CullMode`, `FrontFace`, `PixelFormat`, `PrimitiveTopology`, `TextureType`, `TextureUsage`, `StorageMode`, `ColorSpace`, `Feature`) moved to `inc/campello_gpu/constants/`

**Descriptors reorganized into `descriptors/` subdirectory**
- `RenderPipelineDescriptor`, `ComputePipelineDescriptor`, `PipelineLayoutDescriptor`
- `BindGroupDescriptor`, `BindGroupLayoutDescriptor`
- `SamplerDescriptor`, `QuerySetDescriptor`
- `BeginRenderPassDescriptor`
- `VertexDescriptor`, `ComputeDescriptor`

**Vulkan Android backend**
- Vulkan instance, physical device, logical device, and swapchain initialization
- Buffer creation (`VkBuffer` + device memory allocation)
- Texture creation (`VkImage`)
- Shader module loading from SPIR-V
- Render pipeline creation (`VkPipeline`)
- Compute pipeline creation
- Pipeline layout and descriptor set layout
- Command encoder and render/compute pass encoder implementations
- Sampler, QuerySet, Adapter implementations
- Vulkan validation layer support

**Android example app**
- Full Android example project under `examples/android/`
- Demonstrates buffer creation, shader loading, pipeline setup, and render loop

**Device API**
- `Device::getAdapters()` returning `Adapter` objects
- `Device::createDefaultDevice(pd)` convenience factory
- `Device::getEngineVersion()` / `getVersion()`
- `Device::getName()`, `Device::getFeatures()`

### Changed
- `render_pass.hpp` renamed to `render_pass_encoder.hpp` (`RenderPassEncoder`)
- `context.hpp` / `Context` replaced by `Sampler` / `sampler.hpp`
- `device_def.hpp` / `DeviceDef` replaced by `Adapter` / `adapter.hpp`
- `swap_chain.hpp` / `SwapChain` removed; swapchain managed internally by `DeviceData`
- Platform-independent source moved from `src/pi/device.cpp` to `src/pi/utils.cpp`
- CMake build split into platform-specific includes: `android.cmake`, `macos.cmake`, `windows.cmake`

### Fixed
- `getVersion()` linking error resolved
- CMake versioning propagated correctly via `configure_file`

---

## [0.0.3] - 2025-06-21

- CMake versioning support via `configure_file`
- `Device::getEngineVersion()` method

## [0.0.1] - Initial release

- Initial project structure
- Stub `Device`, `Buffer`, `Texture` public API
- Handle-based abstraction pattern established
