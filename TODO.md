# campello_gpu — Pending Tasks

## Bugs (breaking / incorrect behavior)

- [ ] **[Vulkan]** **Validation errors for textures used beyond their `TextureUsage`** (Linux CI's
      log, 2026-12-28; no test fails): `Texture::upload()` without `copyDst`
      (`VUID-vkCmdCopyBufferToImage-dstImage-00177`), and textures without a usage a view or the
      shader-readable layout allows (`VUID-VkImageViewCreateInfo-image-04441`,
      `VUID-VkImageMemoryBarrier-oldLayout-01211`). The other backends allow both. Also 2D views of
      cube textures (`VUID-VkImageViewCreateInfo-imageViewType-04973`).

- [x] **[Windows/DirectX]** **v0.24.0's MSAA feature (`RenderPipelineDescriptor::sampleCount`,
      `ColorAttachment::resolveTarget`, commit `2d5732c`) was completely unimplemented on
      DirectX** — that commit's own title said `feat(metal,vulkan)`; no `src/directx/*` file had
      been touched at all, despite the fields living in the shared, cross-platform public header
      with no per-backend guard. **Reproduced on real hardware first (2026-08-31, Intel Iris
      Graphics 550)** with a standalone verification program before writing any fix: the resolve
      texture came back all zeros in every case (no `ResolveSubresource` call anywhere in the
      backend), and `Device::createRenderPipeline()` hardcoded `psd.SampleDesc.Count = 1`
      regardless of `descriptor.sampleCount` — the D3D12 debug layer flagged a real validation
      **error**: `"The render target sample desc in slot 0 does not match that specified by the
      current pipeline state (pipeline state = count 1, render target view = count 4)"`.
      **Fixed, same session**: `createRenderPipeline()` now sets `psd.SampleDesc.Count =
      std::max(descriptor.sampleCount, 1u)`. `RenderPassEncoderHandle` gained a `resolveTargets`
      list (`{msaaSource, resolveDest, format}` per color attachment with a non-null
      `resolveTarget`), populated in `CommandEncoder::beginRenderPass()`; `RenderPassEncoder::
      end()` now issues the real `ResolveSubresource` call, correctly sequenced through the
      `RESOLVE_SOURCE`/`RESOLVE_DEST` states D3D12 requires (barrier in, resolve, barrier both to
      the same shader-readable state the plain color-attachment path already uses) — mirrors the
      Vulkan backend's `resolveImage`/`resolveTextureHandle` handling in the same-named function
      (commit `2d5732c`). **Re-verified on the same real hardware after the fix**, same
      verification program, both a Release and a Debug (D3D12 debug layer on) build: a resolve-only
      clear produces the exact expected resolved clear color, and a real draw (`sampleCount=4`
      pipeline, full-screen triangle) into a fresh MSAA target with a resolve target produces the
      exact expected fragment-shader color after resolve — both `PASS`, 0 failures. Also reran the
      full `campello_gpu_integration_tests.exe` suite afterward: still 205/205 passing, no
      regression. `tests/` still has no permanent unit-test coverage for `sampleCount`/
      `resolveTarget` on any backend — worth adding one, not done this session (the verification
      program was throwaway, not committed).
- [x] **[Windows/DirectX]** `Texture::download()` (`src/directx/texture.cpp`) hardcoded its
      COMMON→COPY_SOURCE transition barrier's `StateBefore` to `D3D12_RESOURCE_STATE_COMMON`
      unconditionally, and unconditionally transitioned back to `COMMON` afterward — **without ever
      reading or updating `TextureHandle::currentState`**. Correct only for a texture that had
      never been rendered into; wrong for any texture just used as a render target (`RenderPassEncoder::
      end()` correctly leaves those in `PIXEL_SHADER_RESOURCE|NON_PIXEL_SHADER_RESOURCE`, not
      `COMMON`) — `download()`'s false `StateBefore` claim got queued as a D3D12 debug-layer error
      (this backend only drains debug messages once per `Device::submit()`, so the message surfaced
      later than it actually fired, initially misread as an MSAA-specific issue — see the two now-
      superseded entries this replaces), and its unconditional "restore to COMMON" left
      `TextureHandle::currentState` stale afterward, so the *next* pass reusing that texture
      barriered from the wrong assumed state. General, pre-existing bug, unrelated to MSAA — just
      never surfaced before because it takes both the D3D12 debug layer (Debug config only, not
      exercised by the Release-config test suite) *and* a texture that's downloaded after rendering
      and then reused in a later pass within the same process, a combination no existing test
      happened to hit. **Root-caused via elimination, not guesswork** (session 2026-08-31): a
      resolve-only-clear-reused-twice repro (no draw) showed no warning; a non-MSAA draw-reused-
      twice repro (no resolve) also showed no warning; re-reading `download()`'s source pinned the
      exact mismatch to its hardcoded `COMMON` assumption, confirmed by the fact that the only run
      producing the warning was the one that called `download()` between two render passes on the
      same texture. **Fixed**: `download()` now reads `h->currentState` as the real `StateBefore`
      and restores that same value afterward (rather than hardcoding `COMMON` both ways), leaving
      `currentState` accurate with no extra bookkeeping needed since it's restored to what it
      already was. **Verified on the same real hardware**: reran the exact original repro (resolve-
      only clear → `download()` → pipeline+draw+resolve → `download()` → a third clear+resolve →
      `download()` again) in Debug config — the barrier warning is gone across all three passes,
      every downloaded pixel value exactly matches expectations. Full integration suite reran
      afterward: still 205/205 passing, no regression.
- [x] **[Windows/DirectX]** Spot-checked commit `b50262a`'s claim that DirectX's stencil-face-state
      handling was "already used correctly" (session 2026-08-31, verifying rather than trusting the
      commit message) — confirmed accurate: `toD3D12StencilOp()` (`src/directx/device.cpp:115`) is
      a real explicit switch with correct mappings (no raw enum `static_cast`, unlike the Vulkan bug
      that same commit fixed), and `stencilFront`/`stencilBack` are already wired into
      `psd.DepthStencilState` in `createRenderPipeline()`. No bug found here.

- [x] **[Vulkan]** `Device::~Device()` — leaked `VkSwapchainKHR`, `VkSemaphore` ×2, all `VkImageView` swapchain views, `VkSurfaceKHR`, `VkDescriptorPool`; now fully destroyed in order with `vkDeviceWaitIdle` guard
- [x] **[Vulkan]** `createRenderPipeline()` `stageCount` hardcoded to `2` — vertex-only pipelines (no fragment shader) would pass a wrong count; now uses `shaderStages.size()`
- [x] **[Vulkan]** `createTexture()` default view always used `VK_IMAGE_ASPECT_COLOR_BIT` for all formats — depth/stencil textures now correctly use `DEPTH_BIT`, `STENCIL_BIT`, or both based on format
- [x] **[Vulkan]** `createRenderPipeline()` set `pipelineInfo.renderPass` to a real `VkRenderPass` — dynamic rendering requires `VK_NULL_HANDLE`; dead `VkRenderPass` creation removed
- [x] **[Vulkan]** `createRenderPipeline()` always created an empty pipeline layout (`setLayoutCount = 0`) ignoring bind groups — `RenderPipelineDescriptor` now has an optional `layout` field; when set, the caller's `VkPipelineLayout` is used directly
- [x] **[API]** `DepthStencilAttachment::stencilRadOnly` typo in public header — renamed to `stencilReadOnly`
- [x] **[Vulkan]** `Device::submit()` — `VK_ERROR_OUT_OF_DATE_KHR` / `VK_SUBOPTIMAL_KHR` from `vkQueuePresentKHR` now trigger swapchain recreation via `recreateSwapchain()`: re-queries surface capabilities, rebuilds swapchain with `oldSwapchain`, destroys old image views, recreates image views at the new size
- [x] **[Vulkan]** `Device::createCommandEncoder()` — `vkAllocateCommandBuffers` return value was unchecked; now returns `nullptr` on failure

- [x] **[Metal]** `RenderPassEncoder` / `ComputePassEncoder` constructors — `renderCommandEncoder()` and `computeCommandEncoder()` return autoreleased objects; missing `retain()` in constructors caused EXC_BAD_ACCESS when autorelease pool drained after each frame
- [x] **[Vulkan]** `Device::createBindGroupLayout()` — function had no `return` statement; now fully implemented with proper `descriptorCount`, `stageFlags`, and `VkDescriptorSetLayout` creation
- [x] **[Vulkan]** `Device::getFeatures()` — was casting `native` (`DeviceData*`) directly to `VkPhysicalDevice`; fixed to use `deviceData->physicalDevice`
- [x] **[Vulkan]** `CommandEncoder::beginRenderPass()` — was missing return statement; now returns a valid `RenderPassEncoder`
- [x] **[Vulkan]** `CommandEncoder::finish()` — was empty; now calls `vkEndCommandBuffer` and returns a `CommandBuffer`
- [x] **[Vulkan]** `Buffer::getLength()` — was always returning `0`; `BufferHandle` now stores allocation size
- [x] **[Vulkan]** Memory cleanup on `createBuffer` failure — `bufferHandle` is now destroyed when `vkAllocateMemory` fails
- [x] **[DirectX]** `device.cpp` implements stale API (`getDefaultDevice`, `getDevices`, old `createBuffer`/`createTexture` signatures) — entire file rewritten to match `device.hpp`
- [x] **[Vulkan]** `Texture::upload()` — rewrote to issue `vkCmdCopyBufferToImage` via one-shot command buffer with proper UNDEFINED→TRANSFER_DST_OPTIMAL→SHADER_READ_ONLY_OPTIMAL layout transitions
- [x] **[Vulkan]** `ComputePassEncoder::setBindGroup()` — `ComputePassEncoderHandle` now stores `pipelineLayout`; `setPipeline()` caches it so `setBindGroup()` passes the correct layout
- [x] **[Vulkan]** `CommandEncoder::beginRenderPass()` — now branches on `colorAttachments[0].view`: offscreen path uses provided TextureView image; swapchain path acquires via `vkAcquireNextImageKHR`
- [x] **[Vulkan]** `Device::submit()` — semaphore usage gated on `cbHandle->hasSwapchain`; headless/compute submissions use no semaphores
- [x] **[Vulkan]** `Device::createRenderPipeline()` — `depthStencil` now zero-initialized and fully populated from `descriptor.depthStencil`; wired to `pipelineInfo.pDepthStencilState`
- [x] **[Vulkan]** Swapchain format/color-space selection always picks `surfaceFormats[0]` — now prefers `VK_FORMAT_B8G8R8A8_SRGB` / `VK_FORMAT_R8G8B8A8_SRGB` with `VK_COLOR_SPACE_SRGB_NONLINEAR_KHR`, falls back to first available
- [x] **[Vulkan]** Debug log strings `"pepe1"`, `"pepe2"`, `"pepe3"` removed from `device.cpp`
- [x] **[Metal]** `Device::createFence()` — `MetalFenceData::signaled` defaulted to `true`, so
      `Fence::wait()` on a freshly created fence returned immediately without waiting for the
      submission it was passed to. Fixed to match the Vulkan backend's behavior: Vulkan creates
      fences pre-signaled too (`VK_FENCE_CREATE_SIGNALED_BIT`) but `vkResetFences()` them right
      before each `vkQueueSubmit`, so the create-time default never matters in practice. Metal's
      `Device::submit(cmdBuffer, fence)` was missing that equivalent reset; now resets
      `fenceData->signaled` to `false` before `commit()`, so `wait()` correctly blocks until the
      completion handler signals it — fixes the one-shot create→submit→wait path while staying
      safe for ring-buffer fence reuse.
- [x] **[Metal]** `Buffer::download()` did a raw `memcpy` from `buffer->contents()` with no
      `synchronizeResource:` call first, which is invalid for `MTLResourceStorageModeManaged`
      buffers (any GPU-written compute/storage buffer not created with `mapRead`/`mapWrite`).
      Fixed by encoding a blit-encoder `synchronizeResource:` and waiting on it before the
      `memcpy`, gated on `buf->storageMode() == MTL::StorageModeManaged` (no-op for `Shared`
      buffers/iOS, which are always coherent) — mirrors the existing readback pattern in
      `texture.cpp`'s `download()`.
- [x] **[Linux/Vulkan]** `examples/linux/main.cpp` build failure — removed stale includes for
      non-existent `campello_gpu/constants/load_op.hpp` and `store_op.hpp`.
- [x] **[Linux/Vulkan]** `CommandEncoder::generateMipmaps()` missing return — returned an
      indeterminate value on success; now returns `true`.
- [x] **[Linux/Vulkan]** `Device::createComputePipeline()` null-deref — crashed with null compute
      module or layout; now returns `nullptr` safely and creates an empty layout when needed.
- [x] **[Linux/Vulkan]** `CommandEncoder::beginRenderPass()` with no attachments — segfaulted
      when `colorAttachments` was empty; now supports no-attachment render passes.
- [x] **[Linux/Vulkan]** Draw/dispatch without a bound pipeline — `draw*`, `drawIndexed*`,
      `drawIndirect*`, `dispatchWorkgroups*` now no-op instead of crashing the driver.
- [x] **[Linux/Vulkan]** Offscreen layout-transition crash after empty render passes — barrier is
      skipped when no pipeline/draws were bound to avoid a Mesa Intel driver crash.
- [x] **[Linux/Vulkan]** Dynamic-rendering entry points — now load Vulkan 1.3 core
      `vkCmdBeginRendering`/`vkCmdEndRendering`, with `KHR` fallback.
- [x] **[Linux/Vulkan]** `VK_KHR_surface` unconditionally required — made optional so headless
      contexts work; `VK_KHR_portability_enumeration` is now enabled when available.
- [x] **[Linux/Vulkan]** `renderTarget` usage added `DEPTH_STENCIL_ATTACHMENT` to color formats —
      now only adds depth/stencil usage for depth/stencil formats.
- [x] **[Android/Vulkan]** `build-android` CI job failing on all 4 ABIs (caught via the
      `arm64-v8a` job log, session 2026-07-16): `ld.lld: error: undefined symbol:
      vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR` in `src/vulkan/device.cpp`'s
      `createDevice()`. Root cause: the header declares the prototype (so it compiles
      fine), but Android's `libvulkan.so` only statically exports core Vulkan symbols —
      every other KHR extension function in this file (dynamic rendering, acceleration
      structure, ray tracing pipeline) is already resolved dynamically via
      `vkGetInstanceProcAddr`/`vkGetDeviceProcAddr` into a `pfn*` pointer; the
      cooperative-matrix properties query (added in the `Feature::cooperativeMatrix`
      work) was the one call site that skipped that pattern and called the symbol
      directly. Fixed by resolving `pfnGetCoopMatProps` via `vkGetInstanceProcAddr`
      before use. **Verified by reproducing the exact CI failure locally**: configured
      and built with the same NDK (27.0.12077973), `ANDROID_ABI=arm64-v8a`,
      `ANDROID_PLATFORM=android-28` as the CI job — confirmed the undefined-symbol link
      error with the old code, then confirmed a clean link after the fix.
- [x] **[WebGPU]** `build-wasm` CI job failing (caught via job log, session 2026-07-16):
      `error: use of undeclared identifier 'WGPUFeatureName_Subgroups'` in
      `src/webgpu/device.cpp:181`. See the WebGPU Backend subsection under
      "fp16 / Subgroup Operations Features" above for the full root-cause
      writeup and fix (Emscripten 3.1.74's bundled `webgpu.h` doesn't define
      this enumerator). Verified by installing the exact CI Emscripten
      version locally and reproducing `emcmake cmake` + `cmake --build` —
      confirmed the compile error before the fix and a clean build after.
- [x] **[Linux/Vulkan]** `Device::createComputePipeline()` null-derefed `descriptor.compute.module`
      and `descriptor.layout` unconditionally — crashed instead of returning `nullptr`; now
      null-checks the module and falls back to an internally-created empty pipeline layout when
      `descriptor.layout` is absent, mirroring `createRenderPipeline()`'s existing handling.
- [x] **[Linux/Vulkan]** `getAddressMode()`/`getCompareOp()`/`pixelFormatToNative()` switches had no
      `default:` case, falling off the end of a non-`void` function (undefined behavior, compiled
      to a trap by GCC). Triggered in practice because `SamplerDescriptor::addressModeU/V/W` had no
      default member initializer, so a zero-initialized `SamplerDescriptor{}` produced `WrapMode(0)`
      — not a valid enumerator (real values are GL constants 10497/33071/33648) — crashing
      `getAddressMode()` with `SIGILL`. Fixed both: added `default:` fallbacks to all three
      switches, and `addressModeU/V/W` now default to `WrapMode::clampToEdge`.
- [x] **[Linux/Vulkan]** `RenderPassEncoder::draw*()`/`ComputePassEncoder::dispatch*()` recorded
      `vkCmdDraw`/`vkCmdDispatch` even with no pipeline ever bound — invalid per spec
      (`VUID-vkCmdDraw-None-08606`), and this Mesa/Intel driver segfaults on it instead of
      validating. Now no-ops when `pipelineLayout == VK_NULL_HANDLE` (no `setPipeline()` call yet),
      matching the guard already used by `setBindGroup()`/`setPushConstants()`.
- [x] **[Linux/Vulkan]** `RenderPassEncoder::end()` unconditionally built a post-pass image barrier
      against `data->offscreenImage`/`data->currentSwapchainImage` — `VK_NULL_HANDLE` for a pass
      begun with no attachments at all, crashing `vkCmdPipelineBarrier`. Now skips the barrier when
      there is no image to transition.
- [x] **[Linux/Vulkan]** `Texture::createView()` mapped `Aspect::all` to `VK_IMAGE_ASPECT_COLOR_BIT`
      unconditionally — wrong for depth/stencil formats (a VUID violation some drivers tolerate
      silently, confirmed via Vulkan validation layers). Now derives the correct aspect mask from
      the view's actual format, same logic already used for the texture's internal default view.
- [x] **[Linux/Vulkan]** `Device::createTexture()`'s `TextureUsage::renderTarget` → `VkImageUsageFlags`
      mapping always used `VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT`, even for depth/stencil pixel
      formats — `vkGetPhysicalDeviceImageFormatProperties2` rejects that combination
      (`VK_ERROR_FORMAT_NOT_SUPPORTED` under validation), silently tolerated by some drivers but not
      portable. Now picks `VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT` for depth/stencil formats.
- [x] **[Android/Vulkan]** `CommandBuffer::getGPUExecutionTime()` **hung the calling thread forever**
      when called on a command buffer that was `finish()`ed but never submitted — the
      timestamp-writing commands are only *recorded*, not executed, so `vkGetQueryPoolResults(...,
      VK_QUERY_RESULT_WAIT_BIT)` blocked on a query that could never become available. Invisible on
      desktop Mesa/Intel (doesn't actually block); reproduced as a genuine hang on a real Adreno 618
      device (Xiaomi Redmi Note 10). Fixed by tracking whether the command buffer has been submitted
      (`CommandBufferHandle::submitted`, set in both `Device::submit()` overloads) and returning `0`
      immediately if not, before ever calling `vkGetQueryPoolResults()`.
- [x] **[Android/Vulkan]** Traditional-render-pass fallback (`CommandEncoder::beginRenderPass()`'s
      `useTraditional` branch, taken on hardware without `VK_KHR_dynamic_rendering` — e.g. a real
      Adreno 618 device on Vulkan 1.1, a path desktop's Vulkan 1.4 driver never exercises at all)
      null-derefed `descriptor.colorAttachments[0].view` when the pass had no color attachments.
      `buildRenderPass()` had the matching bug: it unconditionally created a color
      `VkAttachmentDescription`/set `colorAttachmentCount = 1` even for `VK_FORMAT_UNDEFINED`, which
      `vkCreateRenderPass` rejects. Fixed both: `colorFormat` is now `VK_FORMAT_UNDEFINED` when
      `colorAttachments` is empty, and `buildRenderPass()` gained a `hasColor` gate mirroring the
      existing `hasDepth` one.
- [x] **[Build]** `tests/CMakeLists.txt`'s `gtest_discover_tests(campello_gpu_universal_tests)` was
      missing `DISCOVERY_MODE PRE_TEST` — present on `campello_gpu_integration_tests` but not this
      target, so CMake tried to *execute* the cross-compiled binary on the host right after linking
      to discover its test list, breaking any cross-compiled build (Android, iOS device) that
      enables `BUILD_TESTS`. Fixed by adding the same `DISCOVERY_MODE PRE_TEST`.
- [ ] **[DirectX]** `Device::createTexture()` (`src/directx/device.cpp`, the color-render-target
      branch around line 995-1000) hardcodes the resource's `D3D12_CLEAR_VALUE` to opaque black
      (`Color[3] = 1.0f`, R/G/B left zero-initialized) for *every* render-target color texture,
      regardless of what clear color the caller actually intends to use. `createTexture()`'s public
      signature (`inc/campello_gpu/device.hpp`) has no clear-color parameter at all, so callers have
      no way to influence this. Symptom: the D3D12 debug layer logs `ID3D12CommandList::
      ClearRenderTargetView: The clear values do not match those passed to resource creation. The
      clear operation is typically slower as a result; but will still clear to the desired value.`
      on **every single frame** whenever the actual runtime clear color isn't pure black — confirmed
      via `campello_renderer`'s Windows example (loads `CommercialRefrigerator.glb`, default clear
      color `(0.08, 0.08, 0.10, 1.0)` — a dark gray, not black), where it fired on ~99% of captured
      console lines during a normal run. **Not a correctness bug** — rendering is visually and
      functionally correct, and this is a Debug-build/D3D12-debug-layer-only performance advisory
      (invisible in Release builds without validation enabled) — but it's real console noise that
      looks alarming and adds a small per-clear cost in every Debug build. Also likely affects the
      swapchain-backed (no-colorView) render path the same way, though that path clears a
      DXGI-provided backbuffer rather than a `createTexture()`-created resource — worth checking
      separately whether DXGI backbuffers even support an app-specified optimized clear value at all
      (may be a hard D3D12/DXGI limitation for direct-to-swapchain clears with non-black colors,
      not fixable the same way as the offscreen-texture case). Suggested fix: thread an optional
      clear-color hint through `createTexture()`'s public API (only meaningful for
      `TextureUsage::renderTarget` color textures) and use it to populate `D3D12_CLEAR_VALUE::Color`
      instead of hardcoding black; verify the swapchain path separately since it's a different code
      path entirely. Found while investigating `campello_renderer`'s DirectX PBR port test suite
      (session 2026-08-17) — see that repo's `test/main.cpp` `OffscreenRenderTest` fixture, which
      also hits this same warning on every offscreen render.
- [x] **[DirectX]** `TextureView::fromNative(nullptr)` (`src/directx/texture_view.cpp`) returned
      `nullptr` instead of a wrapper object — the only backend of the four (Vulkan/Metal/WebGPU all
      construct unconditionally) that special-cased a null native handle this way, breaking the
      documented "degenerate but legal input" contract. Fixed by removing the early return.
- [x] **[DirectX]** `Device::createPipelineLayout()`'s root-signature builder
      (`createUniversalRootSignature()`, `src/directx/device.cpp`) always stamped
      `RegisterSpace = 0` on every bind group layout's descriptor ranges
      (`Device::createBindGroupLayout()`'s fixed default) — a `PipelineLayoutDescriptor` with two or
      more bind group layouts that each start their own bindings at register 0 (the normal case,
      mirroring how a Vulkan `set`/WGSL `@group` layout's bindings restart at 0 per group) produced
      two root parameters claiming the same `(register, space)` slot, which
      `D3D12SerializeVersionedRootSignature` rejects as an overlapping binding — silently returning
      `nullptr` from `createPipelineLayout()` for any real multi-bind-group pipeline. Fixed by
      stamping each layout's ranges with `RegisterSpace = <its index within
      PipelineLayoutDescriptor::bindGroupLayouts>` when composing the root signature, matching the
      `spaceN` HLSL shaders compiled against this API are expected to declare per group.
- [x] **[DirectX]** `Texture::createView()`'s RTV branch (`src/directx/texture.cpp`) reused
      `TextureHandle::rtvHandle` — the single mip‑0/layer‑0 RTV pre-created in `createTexture()` —
      for *every* view onto a render-target texture, completely ignoring `baseMipLevel`/
      `baseArrayLayer`. A view onto mip level 1 of a render target rendered into mip level 0
      instead; the requested mip's actual data was left whatever the resource was initialized to.
      Fixed by only reusing the cached default RTV when `baseMipLevel == 0 && baseArrayLayer == 0`;
      otherwise a fresh `D3D12_RENDER_TARGET_VIEW_DESC` is built for the requested subresource and
      allocated from the same `rtvExtraHeap` used by mipmap generation, freed on `~TextureView()`
      via a new `TextureViewHandle::rtvExtraIndex` (mirrors `TextureHandle`'s existing slot-lifetime
      pattern; needed a `DeviceData*` copied onto the view handle rather than read back through
      `sourceHandle`, since a view's lifetime isn't tied to its source `Texture`'s).
- [x] **All three above verified by real repro, not just read**, session 2026-08-24: built and ran
      `campello_gpu_integration_tests.exe` on this session's actual Windows machine (Intel Iris
      Graphics 550) both before and after the fix. Before: `TextureView.
      FromNativeWithNullHandleReturnsNonNullWrapper`, `PipelineLayout.
      CreateWithMultipleBindGroupLayoutsReturnsNonNull`, and `RenderPassEncoder.
      ClearingNonZeroMipLevelProducesCorrectContent` failed (confirmed pre-existing — reproduced
      the same three failures at commit `6381720`, before any of this session's GDK/Xbox work, via
      a throwaway `git worktree`). After: all 205 non-skipped integration tests pass (43 raytracing
      tests correctly skip — this iGPU has no DXR support), 0 failures.

## Windows / Xbox (Microsoft GDK) partition support

> Groundwork for a future Xbox target, tracked in more detail in campello_editor's own TODO.md
> (Phase 4.5). **Correction (session 2026-08-24) — read this before touching anything below.**
> The items below were originally written and merged (`106f09d`, `3c2d413`) on an *assumed*
> premise — no actual GDK was available to check it against — that Gaming.Desktop.x64 restricts
> the app to `WINAPI_FAMILY_GAMES` and presents through an `ICoreWindow` instead of an `HWND`,
> the same way a UWP app does. **The public, free Microsoft GDK was installed this session**
> (`winget install Microsoft.Gaming.GDK` — April 2026 GDK Update 3, `2604.3.7874`; no Xbox
> developer/NDA account needed, this is the publicly redistributable Gaming.Desktop.x64 target)
> along with its real `Gaming.Desktop.x64`/`v145` Visual Studio platform toolset (the
> `VS2026PcCommon.vsix` + `VS2026PcEditionFilesV145.vsix` extensions bundled in the GDK download,
> installed via `VSIXInstaller.exe /quiet`), and both assumptions turned out to be **wrong**:
> - Microsoft's own shipped `Platform.Common.props` for `Gaming.Desktop.x64` sets
>   `WINAPI_FAMILY=WINAPI_FAMILY_DESKTOP_APP` (plus `_GAMING_DESKTOP`) — **not**
>   `WINAPI_FAMILY_GAMES`. Confirmed both by reading that props file directly (`C:\Program
>   Files\Microsoft Visual Studio\18\Community\MSBuild\Microsoft\VC\v180\Platforms\
>   Gaming.Desktop.x64\260403\Platform.Common.props`) and by inspecting the real `/D` flags MSVC
>   was actually invoked with for a `campello_gpu.vcxproj` built with `cmake -A Gaming.Desktop.x64`.
> - `CoreWindow` does not appear anywhere in the GDK's own headers (`grep -rl CoreWindow` across
>   `GRDK/GameKit/Include` and the GDK's `windows/include` returned nothing) — Gaming.Desktop.x64
>   is an ordinary `HWND`-based Win32 app that happens to link Xbox Live/game services, not a
>   UWP-style windowless app.
> - `WINAPI_FAMILY_GAMES` is real, but it's the actual Xbox **console** partition
>   (`Gaming.Xbox.*.x64`, part of the non-public GXDK) — which is *not* included in the public
>   GDK (confirmed: no `GXDK` directory anywhere under the installed GDK root, only `GRDK`) and
>   was never actually reachable in any prior session either.
>
> Net effect: `createDefaultDeviceForCoreWindow()` solves a problem Gaming.Desktop.x64 doesn't
> have, and the `CAMPELLO_GDK_GAMING_DESKTOP=ON`/`build-windows-gdk` CI job — while it does
> compile clean, both on the stock SDK and (verified this session) the real GDK toolset — proves
> partition-conformance against the *console* partition, which nothing in this repo can actually
> build or test without GXDK access. The plain, unmodified `windows.cmake` build (verified this
> session to compile, link, run, and pass its full integration-test suite under the real
> `Gaming.Desktop.x64` platform with zero changes) is what Gaming.Desktop.x64 actually needs today.
> Left the code and CI job in place rather than deleting them — they're harmless, do compile, and
> `WINAPI_FAMILY_GAMES` partition-conformance is still a real, worthwhile thing to check *if/when*
> GXDK console access ever becomes available — but the doc comments below are corrected in place
> so nobody re-trusts the original premise, and `Device::createDefaultDeviceForCoreWindow()`'s
> header doc comment (`inc/campello_gpu/device.hpp`) needs the same correction — not yet done.

- [x] `CAMPELLO_GDK_GAMING_DESKTOP` CMake option — compiles the DirectX 12 backend under
      `WINAPI_FAMILY=WINAPI_FAMILY_GAMES` using the stock Windows SDK. **Correction**: this
      partition does not describe Gaming.Desktop.x64 (see above) — it's a stand-in for the
      unreachable Xbox console (GXDK) partition, kept because it's a real, harmless, still
      meaningful-if-GXDK-ever-arrives check, not because Gaming.Desktop.x64 needs it. Fixed a real
      Windows SDK bug surfaced by this (`HMONITOR` left undeclared under `WINAPI_FAMILY_GAMES` in
      `dxgi.h`'s `DXGI_OUTPUT_DESC`, per a confirmed Microsoft Q&A report) via a manual `typedef
      HANDLE HMONITOR` guarded to that partition in `src/directx/common.hpp` — this fix is real
      and harmless regardless of the corrected premise.
- [x] `Device::createDefaultDeviceForCoreWindow(coreWindow, width, height)` — **restored for UWP** (2026-11-05). The removal below was right for the GDK, but UWP apps, including Xbox in Developer Mode, have no HWND and do need this path. Verified on an Xbox Series X, along with a fallback to feature level 11_0, the only level UWP exposes there.
- [x] `Device::createDefaultDeviceForCoreWindow(coreWindow, width, height)` — **removed** (session
      2026-08-24, same session as the correction above). It was a `CreateSwapChainForCoreWindow`-
      based presentation path added on the premise that "GDK/Xbox present into an `ICoreWindow`,
      not an `HWND`" — disproven against the real GDK (see above): Gaming.Desktop.x64 uses a plain
      `HWND` like any desktop app, and the real Xbox console needs neither `HWND` nor `CoreWindow`
      (it's `D3D12XboxCreateDevice`/`PresentX` with no window handle at all). Nothing in this repo
      ever called it, and its only justification was wrong twice over, so it was deleted rather
      than kept as unused public API: the declaration in `inc/campello_gpu/device.hpp`, the
      implementation and `pdIsCoreWindow`/`coreWindowWidth`/`coreWindowHeight` parameters on
      `createDeviceData()` in `src/directx/device.cpp`, all reverted to the plain HWND-only form
      that existed before this work. The adapter-selection generalization from the same original
      commit (`selectDefaultAdapter()`, shared between `createDefaultDevice()` and
      `createDevice()`) was kept — `EnumAdapterByGpuPreference` over `EnumAdapters1` is a strict
      improvement independent of the CoreWindow question, and both `createDefaultDevice()` call
      sites still use it.
- [x] CI job `build-windows-gdk` (`.github/workflows/ci.yml`) — compiles `campello_gpu` under
      `CAMPELLO_GDK_GAMING_DESKTOP=ON` on every push; its header comment claiming this matches
      "Gaming.Desktop.x64 and, eventually, the Xbox console target" needs correcting to just the
      console target, per above. **Verified this session (2026-08-24), not just read**: confirmed
      green on GitHub Actions via the Actions API, and reproduced locally with a real
      `cl.exe`/MSBuild both before and after the three DirectX bug fixes below — no regression.
- [x] **The real public Microsoft GDK was installed and built against this session (2026-08-24)**
      — not just the stock-SDK `WINAPI_FAMILY_GAMES` simulation above. Installed via `winget
      install Microsoft.Gaming.GDK` (April 2026 GDK Update 3, `2604.3.7874`, publicly
      redistributable, no Xbox developer account needed for the Gaming.Desktop.x64 target), plus
      its VS platform-toolset extensions (`GRDK/VS2026/VS2026PcCommon.vsix` +
      `VS2026PcEditionFilesV145.vsix`, installed via `VSIXInstaller.exe /quiet`, which registers
      `MSBuild/Microsoft/VC/v180/Platforms/Gaming.Desktop.x64`). Configured and built
      `campello_gpu` with **no CMake changes at all** via `cmake -B build -G "Visual Studio 18
      2026" -A Gaming.Desktop.x64` — compiled and linked clean using the real `v145` GDK toolset.
      Built and ran `campello_gpu_integration_tests.exe` against this session's real GPU (Intel
      Iris Graphics 550) under this real GDK platform: **all 205 non-skipped tests pass**, same
      result as the plain `windows.cmake` build — confirming the existing HWND-based
      `createDefaultDevice()` path (no GDK-specific code needed) already fully works for
      Gaming.Desktop.x64 today. This is the finding that surfaced the CoreWindow/WINAPI_FAMILY
      correction above.
- [ ] The real Xbox console target (`D3D12XboxCreateDevice`/`PresentX`, the actual
      `WINAPI_FAMILY_GAMES` / GXDK partition, distinct from the now-verified-plain-Win32
      `Gaming.Desktop.x64`) remains out of scope — GXDK requires registered Xbox developer/NDA
      access this session still doesn't have, unlike the freely downloadable GRDK used above.

## Missing implementations — Vulkan/Android

- [x] `Device::setPipelineCacheDirectory()` keeps pipelines on Vulkan too: a `VkPipelineCache`, one file per GPU and driver.
- [x] `Device::createBindGroup()` — implemented
- [x] `Device::getName()` — now queries `VkPhysicalDeviceProperties::deviceName`
- [x] `Device::getEngineVersion()` — now queries `vkEnumerateInstanceVersion`
- [x] `CommandEncoder::beginComputePass()` — implemented; `ComputePassEncoder` source file added
- [x] `Texture::createView()` — implemented via `VkImageViewCreateInfo`
- [x] `Texture` getters (`getFormat`, `getWidth`, `getHeight`, `getMipLevelCount`, `getSampleCount`, `getUsage`, `getDimension`) — implemented
- [x] `CommandEncoder::clearBuffer()` — implemented via `vkCmdFillBuffer`
- [x] `CommandEncoder::copyBufferToBuffer()` — implemented via `vkCmdCopyBuffer`
- [x] `CommandEncoder::copyTextureToBuffer()` — implemented via `vkCmdCopyImageToBuffer` with layout transitions
- [x] `CommandEncoder::copyTextureToTexture()` — implemented via `vkCmdCopyImage` with layout transitions
- [x] `CommandEncoder::resolveQuerySet()` — implemented via `vkCmdCopyQueryPoolResults`
- [x] `CommandEncoder::writeTimestamp()` — implemented via `vkCmdWriteTimestamp`
- [x] `RenderPassEncoder::draw()` — implemented via `vkCmdDraw`
- [x] `RenderPassEncoder::drawIndexed()` — implemented via `vkCmdDrawIndexed`
- [x] `RenderPassEncoder::drawIndirect()` — implemented via `vkCmdDrawIndirect`
- [x] `RenderPassEncoder::drawIndexedIndirect()` — implemented via `vkCmdDrawIndexedIndirect`
- [x] `RenderPassEncoder::end()` — implemented via `vkCmdEndRenderingKHR` + layout barrier
- [x] `RenderPassEncoder::setPipeline()` — implemented via `vkCmdBindPipeline`; also caches pipeline layout for `setBindGroup`
- [x] `RenderPassEncoder::setVertexBuffer()` — implemented via `vkCmdBindVertexBuffers`
- [x] `RenderPassEncoder::setIndexBuffer()` — implemented via `vkCmdBindIndexBuffer`
- [x] `RenderPassEncoder::setViewport()` — implemented via `vkCmdSetViewport`
- [x] `RenderPassEncoder::setScissorRect()` — implemented via `vkCmdSetScissor`
- [x] `RenderPassEncoder::setStencilReference()` — implemented via `vkCmdSetStencilReference`
- [x] `RenderPassEncoder::setBindGroup()` — implemented via `vkCmdBindDescriptorSets` (GRAPHICS bind point)
- [x] All `ComputePassEncoder` methods (`dispatchWorkgroups`, `dispatchWorkgroupsIndirect`, `end`, `setBindGroup`, `setPipeline`) — implemented
- [x] `Buffer::download()` — implemented via `vkMapMemory` + `vkInvalidateMappedMemoryRanges`
- [x] `Texture::download()` — implemented: allocates readback buffer, one-shot command buffer, layout transitions, `vkCmdCopyImageToBuffer`, synchronous fence wait
- [x] `CommandEncoder::copyBufferToTexture()` — implemented (Vulkan + Metal); public header updated with proper 6-parameter signature
- [x] `RenderPassEncoder::beginOcclusionQuery()` / `endOcclusionQuery()` — implemented via `vkCmdBeginQuery`/`vkCmdEndQuery`; `queryPool` wired from `BeginRenderPassDescriptor::occlusionQuerySet`
- [x] `Adapter::getFeatures()` — implemented; `getAdapters()` now stores `VkPhysicalDevice` directly in `native`; queries `vkGetPhysicalDeviceFeatures` for geometry shader, BC compression, and depth24+stencil8 format support
- [x] `CommandEncoder::beginRenderPass()` depth/stencil attachment — `pDepthAttachment` and `pStencilAttachment` now populated from `descriptor.depthStencilAttachment`; format-based detection of depth-only vs combined depth+stencil; image transitioned to `DEPTH_STENCIL_ATTACHMENT_OPTIMAL`
- [x] `Device::createRenderPipeline()` `pipelineRenderingCreateInfo` — `depthAttachmentFormat` and `stencilAttachmentFormat` now populated from `descriptor.depthStencil->format`

## Missing implementations — Metal/macOS

- [x] Add `src/pi/utils.cpp` to `macos.cmake` — `Device::createBuffer(size, usage, data)` has no implementation in the macOS build
- [x] `Device::createShaderModule()` — loads `.metallib` binary via `dispatch_data`
- [x] `Device::createRenderPipeline()` — full MTL PSO with vertex/fragment functions, color attachments, depth format, vertex descriptor
- [x] `Device::createComputePipeline()` — full MTL compute PSO
- [x] `Device::createBindGroupLayout()` — no-op placeholder (Metal uses implicit binding)
- [x] `Device::createBindGroup()` — no-op placeholder (Metal binds directly on encoder)
- [x] `Device::createPipelineLayout()` — no-op placeholder (Metal uses implicit layout)
- [x] `Device::createSampler()` — full filter/wrap/compare/anisotropy mapping
- [x] `Device::createQuerySet()` — backed by shared `MTL::Buffer` (8 bytes/slot)
- [x] `Device::createCommandEncoder()` — creates `MTL::CommandBuffer` from stored command queue
- [x] `CommandEncoder` — full implementation: `beginRenderPass`, `beginComputePass`, `clearBuffer`, `copyBufferToBuffer`, `resolveQuerySet`, `finish`
- [x] `RenderPassEncoder` — full implementation: `draw`, `drawIndexed`, `drawIndirect`, `drawIndexedIndirect`, `setPipeline`, `setVertexBuffer`, `setIndexBuffer`, `setViewport`, `setScissorRect`, `setStencilReference`, `beginOcclusionQuery`, `endOcclusionQuery`, `end`
- [x] `ComputePassEncoder` — full implementation: `setPipeline`, `dispatchWorkgroups`, `dispatchWorkgroupsIndirect`, `setBindGroup`, `end`
- [x] `CommandBuffer` — constructor/destructor wrapping `MTL::CommandBuffer`
- [x] `TextureView` — implemented via `MTL::Texture::newTextureView`; `createView()` fully functional
- [x] `Texture::upload()` — implemented via `MTL::Texture::replaceRegion`
- [x] `Device::getEngineVersion()` — returns library version string
- [x] `getVersion()` (free function in namespace) — returns library version string

## Missing implementations — DirectX/Windows

- [ ] Several threads recording at the same time, as on Vulkan and Metal: command allocators and descriptor ranges per thread.
- [ ] `Device::setPipelineCacheDirectory()` (0.45.0) keeps compute pipelines only. Render pipelines too: their name would hash every field of `D3D12_GRAPHICS_PIPELINE_STATE_DESC` that isn't a pointer, the shaders' bytecode and the input layout, with the root signature's.
- [ ] Compile and run `tests/platform/test_native_handles.cpp` on Windows (the Direct3D 12 `getBackend()` / `getNativeHandle()` / `getNativeQueueHandle()` / `Texture::getNativeHandle()` getters were written on macOS, uncompiled)
- [ ] Shareable textures for Spout: `TextureUsage::shared` (a texture on a shared heap) and `Texture::exportSharedHandle()` (an NT handle from `ID3D12Device::CreateSharedHandle`). Check first whether the current Spout SDK opens a D3D12 shared texture directly or needs D3D11On12. See campello_widgets `OFFSCREEN_OUTPUTS_PROPOSAL.md` item 2.

- [x] Rewrite `src/directx/device.cpp` to match the current `device.hpp` API (replace all stale method signatures)
- [x] `Device::getAdapters()` — D3D12 DXGI adapter enumeration (GPU preference ordering)
- [x] `Device::createDevice()` — D3D12 device + command queue + descriptor heaps + fence
- [x] `Device::createBuffer()` — D3D12 upload-heap committed resource, persistently mapped
- [x] `Device::createTexture()` — D3D12 default-heap texture with RTV/DSV pre-allocation for render targets
- [x] `Device::createShaderModule()` — stores raw DXIL/DXBC bytecode
- [x] `Device::createRenderPipeline()` — D3D12 graphics PSO with root signature, rasterizer, blend, depth-stencil state
- [x] `Device::createComputePipeline()` — D3D12 compute PSO with root signature
- [x] `Device::createBindGroupLayout()` / `createBindGroup()` — D3D12 descriptor range / descriptor table handles
- [x] `Device::createPipelineLayout()` — D3D12 root signature via universal helper
- [x] `Device::createSampler()` — D3D12 sampler descriptor on shader-visible sampler heap
- [x] `Device::createQuerySet()` — D3D12 query heap + readback buffer
- [x] `Device::createCommandEncoder()` — D3D12 command allocator + command list
- [x] `CommandEncoder` — `beginRenderPass`, `beginComputePass`, `clearBuffer`, `copyBufferToBuffer`, `writeTimestamp`, `resolveQuerySet`, `finish`
- [x] `RenderPassEncoder` — `draw`, `drawIndexed`, `setPipeline`, `setVertexBuffer`, `setIndexBuffer`, `setViewport`, `setScissorRect`, `setStencilReference`, `end`
- [x] `ComputePassEncoder` — `dispatchWorkgroups`, `setPipeline`, `setBindGroup`, `end`
- [x] `CommandBuffer` — wraps D3D12 command list; `Device::submit` executes and waits via fence
- [x] All resource classes (`Buffer`, `Texture`, `TextureView`, `ShaderModule`, `RenderPipeline`, `ComputePipeline`, `BindGroup`, `BindGroupLayout`, `PipelineLayout`, `Sampler`, `QuerySet`) — fully implemented

## WebGPU — migrate to `emdawnwebgpu` and reach full support

> Status audit (2026-11-07). `src/webgpu/` compiles in CI (`build-wasm`, latest run green)
> and covers most of the API, but it is written against the **legacy Emscripten
> `-sUSE_WEBGPU=1` binding**, which Emscripten deprecated in favour of Dawn's
> `--use-port=emdawnwebgpu` and is removing (emscripten-core/emscripten#25397, #25398).
> It survives only because CI pins Emscripten SDK **3.1.74**. The new port ships the
> upstream `webgpu.h`, which is *not* source-compatible with what this backend uses, so
> this is a port, not a flag flip. Goal: WebGPU as a first-class backend — same public
> API behaviour as Metal/Vulkan/DirectX, runtime-tested in a real browser.

> **Progress (2026-11-08, branch `feat/webgpu-emdawnwebgpu`):** the port and the
> functional fixes ticked below **build with Emscripten 4.0.10** (`emcmake` + `cmake --build`,
> library and example, no warnings) and were **run in headless Chrome 156 (macOS, Intel UHD
> 630)**: the triangle example renders correctly, and a scratch smoke test passed 19/19 checks —
> adapter/device creation, compute dispatch + `Buffer::download()`, texture upload/download
> round-trip, a 2D-array texture, a depth32float pass with stencil ops supplied (dropped
> correctly), a 4x MSAA pipeline + resolve, `downloadAsync()`, `getGPUExecutionTime()` and
> `getPassPerformanceStats()` returning real nanoseconds, zero WebGPU errors, and
> `validationErrorCount()` counting a deliberate error. That smoke test is not in the repo
> yet (see Tests & CI below). Webgpu.h API names whose
> spelling changed between header revisions (callback signatures, `*TimestampWrites`) are
> derived with `decltype` so either spelling compiles. Also done in the same change:
> buffers/textures implicitly get the copy usages `upload()`/`download()` need,
> depth/stencil load/store ops are left undefined for aspects a format lacks, and
> multi-layer 2D views use `2DArray`.

### Toolchain & build
- [x] Bump Emscripten to a current 4.x release (≥ 4.0.10, the floor other projects such as
      Dear ImGui now require for `emdawnwebgpu`) in `.github/workflows/ci.yml` (`build-wasm`,
      `mymindstorm/setup-emsdk` `version:`) and document the minimum version in `README.md`
- [x] `wasm.cmake`: replace `-sUSE_WEBGPU=1` with `--use-port=emdawnwebgpu` — it is needed
      at **compile** time too (it provides the headers), not only in `target_link_options`;
      also expose it as an `INTERFACE` option so consumers linking `campello_gpu` get it
- [x] Decide on `-sASYNCIFY` vs `-sJSPI` for the blocking paths (`waitForIdle`, `Buffer::download`,
      `Texture::download`, `CommandBuffer::getGPUExecutionTime`). Keep ASYNCIFY as the default
      (widest browser support); optionally add a CMake option for JSPI
      — done: ASYNCIFY stays the default; `-DCAMPELLO_GPU_WASM_JSPI=ON` switches to JSPI (about
      half the wasm size). Test builds use native wasm exceptions under JSPI (GoogleTest's
      `-fexceptions` trampolines would otherwise suspend outside `main()`). CI builds and tests both
- [x] `wasm.cmake` builds `SHARED` while TODO notes/CI refer to `libcampello_gpu.a` — confirm
      what Emscripten actually emits and switch to `STATIC` explicitly if that is the intent
- [x] `examples/wasm/CMakeLists.txt`: same flag migration as above

### API port to upstream `webgpu.h`
- [x] **Instance / adapter / device creation** (`Device::createDefaultDevice`, `src/webgpu/device.cpp`):
      replace `emscripten_webgpu_get_device()` (needs a JS-preinitialised
      `Module.preinitializedWebGPUDevice`) with `wgpuCreateInstance` →
      `wgpuInstanceRequestAdapter` → `wgpuAdapterRequestDevice`, waited on with
      `wgpuInstanceWaitAny` / `WGPUCallbackMode_AllowSpontaneous` under ASYNCIFY. The library then
      controls which features/limits get requested instead of the host page
- [x] **Surface**: `WGPUSurfaceDescriptorFromCanvasHTMLSelector` →
      `WGPUEmscriptenSurfaceSourceCanvasHTMLSelector` (`WGPUSType_EmscriptenSurfaceSourceCanvasHTMLSelector`)
- [x] **Swapchain removal**: `WGPUSwapChain`, `wgpuDeviceCreateSwapChain`,
      `wgpuSwapChainGetCurrentTextureView`, `wgpuSwapChainPresent` → `wgpuSurfaceConfigure`,
      `wgpuSurfaceGetCurrentTexture` (+ status check, + `wgpuTextureCreateView`). On the web
      presentation is implicit at the end of the rAF task — drop the explicit present from
      `Device::submit()` (it currently presents on *every* submit, wrong for multi-submit frames)
- [x] Pick the surface format with `wgpuSurfaceGetCapabilities` (≈ `navigator.gpu.getPreferredCanvasFormat()`)
      instead of hardcoding `BGRA8Unorm` in `common.hpp`; keep `getSwapchainPixelFormat()` truthful
- [x] **Async callbacks**: `wgpuBufferMapAsync`, `wgpuQueueOnSubmittedWorkDone`,
      `wgpuDeviceCreate*PipelineAsync` (if used) now take `*CallbackInfo` structs and return
      `WGPUFuture`; `WGPUBufferMapAsyncStatus` → `WGPUMapAsyncStatus`. Replace the
      `emscripten_sleep(1)` busy-loops with `wgpuInstanceWaitAny` (files: `buffer.cpp`,
      `texture.cpp`, `command_buffer.cpp`, `device.cpp`)
- [x] **Strings**: every `const char*` label/code/entryPoint becomes `WGPUStringView`
      (`{ptr, WGPU_STRLEN}`) — shader code, `entryPoint`, labels, canvas selector, `getName()`
- [x] **Shader modules**: `WGPUShaderModuleWGSLDescriptor` / `WGPUSType_ShaderModuleWGSLDescriptor`
      → `WGPUShaderSourceWGSL` / `WGPUSType_ShaderSourceWGSL`
- [x] **Copies**: `WGPUImageCopyTexture` / `WGPUImageCopyBuffer` / `WGPUTextureDataLayout` →
      `WGPUTexelCopyTextureInfo` / `WGPUTexelCopyBufferInfo` / `WGPUTexelCopyBufferLayout`
- [x] **Timestamps**: `wgpuCommandEncoderWriteTimestamp` was removed from the WebGPU spec —
      `CommandEncoder::writeTimestamp()` must become a documented no-op (or be emulated by a
      zero-work pass with `timestampWrites`); timing must rely on pass `timestampWrites` only
- [x] Error reporting: wire `WGPUDeviceDescriptor::uncapturedErrorCallbackInfo` and
      `deviceLostCallbackInfo` into the shared validation-diagnostics counters
      (`validationErrorCount()` is currently always-zero on WebGPU)
- [x] Fix remaining renamed enums/flags surfaced by the compiler (e.g. `WGPUBool`, optional-bool
      `depthWriteEnabled`, `WGPUTextureUsageFlags`/`WGPUBufferUsageFlags` → 64-bit
      `WGPUTextureUsage`/`WGPUBufferUsage`, `WGPUFeatureName` values in `conversions.cpp`)

### Functional gaps (independent of the port, but fix during it)
- [x] **`getPassPerformanceStats()` always returns zero** — `renderPassTimeNs`/`computePassTimeNs`
      are only read/reset (`device.cpp:285`), never written. Resolve the pass `timestampWrites`
      into a readback buffer and accumulate, as `453e61a` did for DirectX
- [x] **Compute pass ignores timestamps** — `CommandEncoder::beginComputePass()` never sets
      `WGPUComputePassDescriptor::timestampWrites` (render pass does)
- [x] **MSAA ignored in pipelines** — `createRenderPipeline()` hardcodes
      `multisampleState.count = 1` (`device.cpp:530`) instead of `descriptor.sampleCount`, so the
      v0.24.0 MSAA feature (resolve targets already wired in `beginRenderPass`) can't work on WebGPU
- [x] **Swapchain hardcoded to 800×600** — size from the canvas
      (`emscripten_get_canvas_element_size`), and add a resize path (reconfigure the surface on
      size change, mirroring the other backends' resize handling)
- [x] **Adapter enumeration** — `Device::getAdapters()` returns `{}` and `Adapter::native` is
      always null. Return one `Adapter` wrapping the requested `WGPUAdapter`; make
      `Adapter::getFeatures()` query `wgpuAdapterHasFeature` instead of a hardcoded set;
      honour the `adapter` argument in `createDevice()`
- [x] **Request optional features at device creation** — whatever the adapter supports out of:
      `texture-compression-bc`/`-etc2`/`-astc`, `shader-f16`, `timestamp-query`,
      `depth32float-stencil8`, `float32-filterable`, `subgroups`, `rg11b10ufloat-renderable`,
      `bgra8unorm-storage`, `indirect-first-instance`; and request adapter limits instead of defaults
- [x] **`Feature::subgroupOperations`** — re-enable via `WGPUFeatureName_Subgroups` once on
      `emdawnwebgpu` (blocked only by the 3.1.74 header; see the fp16/subgroup section below)
- [x] **`Device::getMemoryInfo()`** — returns only `hasUnifiedMemory = true`; at minimum report
      tracked allocation totals (already counted in `getResourceMemoryStats()`) and document that
      the web exposes no budget
      — done: `currentAllocatedSize` = tracked buffer + texture + query-set bytes;
      `hasUnifiedMemory` = false (CPU access is always by copy); size/budget stay 0 (unknown on the
      web). Also fixed: `totalTrackedBytes` was never filled and query-set bytes never counted
- [x] **`createShaderModule(const uint8_t*, uint64_t)`** returns `nullptr` — document as WGSL-only,
      or accept the bytes as UTF-8 WGSL text so cross-backend callers have one code path
- [x] **`TextureView::fromNative()` / external textures** — accept a `WGPUTexture`/`WGPUTextureView`
      so consumers can interop with JS-created textures (canvas, video frames)
      — done: web-only `Device::getNativeWGPUDevice()` and `Device::createTextureFromWGPUTexture()`,
      plus `Module.campelloGpu` (`src/webgpu/campello_gpu_web.js`: `importTexture`,
      `importTextureView`, `getJsObject`). Tested in `webgpu_browser_test` with a texture created
      in JavaScript
- [x] **`RGB10A2Uint`** (`conversions.cpp:139`) — now in core WebGPU as `rgb10a2uint`; map it
- [x] Audit the remaining `conversions.cpp` pixel/vertex formats against the current spec
      (e.g. `unorm10-10-10-2`, `unorm8x4-bgra`, single-component 8/16-bit vertex formats)
      — done: every `PixelFormat` has a forward mapping; the reverse map gained all 36
      block-compressed formats. Left unmapped: 16-bit unorm/snorm textures (no enum in the targeted
      webgpu.h, only experimental Chromium features) and vertex formats `ComponentType` can't
      express (float16, 10-10-10-2, BGRA8)
- [x] Push constants: emulated with a dynamic-offset uniform buffer in the bind group after
      the app's (`@group(N) @binding(0) var<uniform>`, N = the layout's bind group count),
      written at submit time. Render passes only; switch to the gpuweb "immediate data"
      proposal (`wgpuRenderPassEncoderSetImmediateData` in Dawn) once it is in the port
- [x] Ray tracing / cooperative matrix: stay unsupported (no WebGPU equivalent). Make sure every
      RT entry point fails cleanly (`nullptr` / no-op) and `getFeatures()` never advertises them
      — confirmed by the GoogleTest suite in the browser: every ray-tracing test skips cleanly

### Example
- [x] `examples/wasm/` currently can't create a device under the legacy path: `index.html` never
      sets `Module.preinitializedWebGPUDevice`, so `emscripten_webgpu_get_device()` has nothing to
      return. After the port the C++ side requests the device itself — verified: the triangle
      renders. Also fixed: the build copied `index.html` *over* emcc's output, shipping the raw
      `{{{ SCRIPT }}}` placeholder (no JS ever loaded); it's now passed as `--shell-file`
- [x] Drive the frame loop with `emscripten_request_animation_frame_loop` and handle canvas resize
      — the triangle example's canvas fills the window and its drawing buffer tracks the CSS size
      × devicePixelRatio each frame; verified resizing 900×557 → 500×400 in headless Chrome
- [x] Add a compute example (buffer readback) to exercise the async/ASYNCIFY paths —
      `examples/wasm/compute.cpp`: SAXPY over 1M floats, `downloadAsync()` readback verified
      against the CPU, GPU time via `getGPUExecutionTimeAsync()`

### Tests & CI
- [x] Run the existing `tests/universal/` suite under Emscripten + Node in CI (no GPU needed) —
      `BUILD_TESTS=ON` now builds it under Emscripten too (gtest without pthreads); CTest runs
      it through Node, CMake's cross-compiling emulator there. 76 tests pass
- [x] Turn the scratch smoke test from the 2026-11-08 session (compute, readback, depth, MSAA,
      timing, error counter) into a permanent browser test — `tests/webgpu/webgpu_browser_test.cpp`
      (plus canvas surface + resize checks), run by `tests/webgpu/run_in_browser.mjs` (no npm
      deps; headless Chrome over the DevTools protocol) and registered with CTest when
      configured with `-DBUILD_INTEGRATION_TESTS=ON` under Emscripten. Its first run caught a
      real bug: a second `createDevice()` on the same `Adapter` failed because WebGPU adapters
      are single-use; fixed by requesting a fresh adapter once one is consumed
- [x] Run `tests/platform/` against a real WebGPU implementation in CI: headless Chrome with
      `--enable-unsafe-webgpu` (SwiftShader/Vulkan) via Puppeteer/Playwright, or Node + Dawn.
      gtest needs a browser runner (`-sEXIT_RUNTIME`, results reported via console/exit code)
      — done: target `webgpu_gtest_suite` (tests/webgpu/) builds tests/platform/ for the web with a
      browser `main()`; 247 tests, 203 pass, 44 skip (ray tracing + 1 threaded test), 0 fail.
      It found and fixed: downloads from `mapRead` buffers, invalid pipelines returning non-null,
      cube textures not getting 6 layers, `resolveQuerySet` needing `QueryResolve`, anisotropy
      with a non-linear mip filter, empty shader bytes
- [x] Add per-backend skips for RT/cooperative-matrix/push-constant tests on WebGPU, mirroring
      `tests/platform/test_raytracing.cpp`
      — not needed: those tests already skip via feature checks, or pass (push constants are a
      no-op, as the tests expect)
- [x] Keep `build-wasm` as a compile gate, and add the browser test job as a separate required job
      — done in the same job instead: `build-wasm` now builds the library, example and browser
      test, then runs the test in headless Chrome on SwiftShader (the runner has no GPU)
- [x] Update `README.md` / `CLAUDE.md` / `CHANGELOG.md` to list WebGPU as a supported backend with
      its known limitations once the above lands — README: platforms table (beta), requirements,
      a web build/run/test section, a web usage section with limitations. CLAUDE.md: also fixed
      outdated facts (C++20 not C++17, `src/vulkan/` not `src/vulkan_android/`, tests exist)

## Build system

- [x] `ios.cmake` — created; mirrors `macos.cmake` (same Metal backend, CMake handles sysroot/arch)
- [x] `linux.cmake` — full Vulkan backend; builds `src/vulkan_linux/` with complete rendering/compute API (headless first, windowed X11/Wayland deferred)
- [x] Add `src/pi/utils.cpp` to `macos.cmake`
- [x] Add `src/pi/utils.cpp` to `windows.cmake` once DirectX `createBuffer` is wired up

### Linux CI (found 2026-11-14)
- [x] The Linux / Vulkan job never ran a test: `ctest -R campello_gpu_universal_tests`
      / `-R campello_gpu_integration_tests` match executable names, but ctest registers
      each gtest case under its own name ("No tests were found!!!", exit 0). It now
      runs the binaries; the integration step runs only `Surface.*` under Xvfb.
- [ ] Run the full integration suite on lavapipe + validation in CI. Run for real
      (Ubuntu 24.04 in Docker), it **segfaults** (exit 139), after
      `ShaderModule.CreateWithArbitraryBytesReturnsNonNull` fails (191 s). Validation also
      reports `VUID-vkFreeMemory-memory-00677` (memory freed while a buffer using it is in
      flight), and `Raytracing.CreateTlasWithEmptyInstancesReturnsNull` fails on lavapipe
      (also locally, at v0.29.0). Fix these, then widen the CI filter.

### Vulkan without dynamic rendering (Android, found 2026-12-10)
- [x] A framebuffer per offscreen pass: imageless framebuffers, cached (0.41.0).
- [ ] **Command buffers are freed and reallocated every frame.** On the Galaxy Tab S7 FE
      (Adreno 618) drawing campello_fui's demo, after the framebuffer cache: the driver
      allocates command-stream memory inside `vkCmdBeginRenderPass` (`gsl_memory_alloc_pure`,
      kgsl ioctls: 45% of the raster thread) and `vkFreeCommandBuffers` returns it (25%).
      Reuse each ring slot's command buffers (reset, not free) so that memory stays allocated.
- [ ] Validation on the traditional path, with `CAMPELLO_GPU_VULKAN_RENDER_PASSES=1` or
      `transient` on lavapipe (`RenderPassEncoder.*`, `TextureView.*`, before and after the
      cache): `VUID-vkCmdBeginRenderPass-initialLayout-00897` (a render pass's initial
      layout against the image's usage) and `VUID-VkImageMemoryBarrier-oldLayout-01211`
      (shader-read layout on an image without sampled usage; also with dynamic rendering).

## External images (video and camera frames)

Design: `copyExternalImageToTexture()` imports platform images zero-copy; codecs stay in the
platform media frameworks (campello_widgets players).

- [x] Phase 1: API, Metal (`CVPixelBuffer`), Android (`AHardwareBuffer`, recorded and synchronous),
      WebGPU (`VideoFrame` and other image sources).
- [ ] Android test images: allocate `AHARDWAREBUFFER_FORMAT_Y8Cb8Cr8_420` buffers and write them with
      `AHardwareBuffer_lockPlanes()`, so `ExternalImageTest.*` runs on devices instead of skipping.
- [ ] Android: wait for `acquireFenceFd` on the GPU (`VK_KHR_external_semaphore_fd`) instead of the CPU.
- [ ] Phase 2: DirectX 12 (shared D3D11 texture handle + shared fence, NV12 plane SRVs).
- [ ] Phase 3: Linux (multi-plane dma-buf with sampler YCbCr conversion).
- [ ] Phase 4: export for encoding (render into a texture backed by a platform image).
- [ ] Later: HDR (P010, BT.2020, PQ/HLG).
- [x] campello_widgets: the macOS/iOS and Android players use `copyExternalImageToTexture()`
      (recorded into the frame's encoder), and a web player on `<video>` (2026-11-25). Android
      verified on an Adreno 618 (Redmi Note 10 Pro, Android 13).

## Raytracing

### Constants & Enums
- [x] Add `BufferUsage::accelerationStructureInput` — geometry/instance data fed into AS builds
- [x] Add `BufferUsage::accelerationStructureStorage` — backing storage for built AS objects
- [x] Add `ShaderStage::rayGeneration`, `::miss`, `::closestHit`, `::anyHit`, `::intersection` values
- [x] Add `AccelerationStructureGeometryType` enum (`triangles`, `boundingBoxes`)
- [x] Add `AccelerationStructureBuildFlag` enum (`preferFastTrace`, `preferFastBuild`, `allowUpdate`, `allowCompaction`)

### Public API Types
- [x] Add `AccelerationStructure` class (`inc/campello_gpu/acceleration_structure.hpp`) — opaque handle for both BLAS and TLAS; expose `getBuildScratchSize()` and `getUpdateScratchSize()`
- [x] Add `RayTracingPipeline` class (`inc/campello_gpu/ray_tracing_pipeline.hpp`) — holds ray gen / miss / hit group shader state
- [x] Add `RayTracingPassEncoder` class (`inc/campello_gpu/ray_tracing_pass_encoder.hpp`) — `setPipeline()`, `setBindGroup()`, `traceRays()`, `end()`

### Descriptors
- [x] Add `AccelerationStructureGeometryDescriptor` — buffer refs, vertex/index format, transform buffer, geometry flags
- [x] Add `BottomLevelAccelerationStructureDescriptor` — list of geometry descriptors + build flags
- [x] Add `TopLevelAccelerationStructureDescriptor` — instance buffer (each instance references a BLAS + transform + mask), build flags
- [x] Add `RayTracingPipelineDescriptor` — ray generation shader, miss shaders, hit groups (closest/any/intersection), `PipelineLayout`, max recursion depth

### Device Factory Methods
- [x] Add `Device::createBottomLevelAccelerationStructure(const BottomLevelAccelerationStructureDescriptor&)`
- [x] Add `Device::createTopLevelAccelerationStructure(const TopLevelAccelerationStructureDescriptor&)`
- [x] Add `Device::createRayTracingPipeline(const RayTracingPipelineDescriptor&)`

### CommandEncoder Extensions
- [x] Add `CommandEncoder::beginRayTracingPass()` — returns `RayTracingPassEncoder`
- [x] Add `CommandEncoder::buildAccelerationStructure(dst, BottomLevelAccelerationStructureDescriptor, scratchBuffer)`
- [x] Add `CommandEncoder::buildAccelerationStructure(dst, TopLevelAccelerationStructureDescriptor, scratchBuffer)`
- [x] Add `CommandEncoder::updateAccelerationStructure(src, dst, scratchBuffer)` — incremental rebuild for dynamic geometry
- [x] Add `CommandEncoder::copyAccelerationStructure(src, dst)` — for AS compaction / clone

### BindGroup Extension
- [x] Add `BindingType::accelerationStructure` — maps to `VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR`, MTL acceleration structure argument, DXR SRV
- [x] Update `createBindGroup` to accept `AccelerationStructure` entries alongside buffers/textures/samplers

### Vulkan / Android Backend
- [x] Detect `VK_KHR_acceleration_structure` + `VK_KHR_ray_tracing_pipeline` + `VK_KHR_deferred_host_operations` in `src/vulkan_android/adapter.cpp`; set `Feature::raytracing`
- [x] **Bug found and fixed (session 2026-07-16):** `Device::getFeatures()` in
      `src/vulkan/device.cpp` never inserted `Feature::raytracing` — only
      `Adapter::getFeatures()` did, even though `DeviceData::rayTracingEnabled`
      was tracked and available right there. `tests/platform/test_raytracing.cpp`'s
      `requireRaytracing()` helper gates every RT test on `device->getFeatures()`,
      so every Vulkan RT integration test was silently skipping even on hardware
      that genuinely supports ray tracing. Invisible on CI because
      `build-linux-vulkan` runs through Mesa lavapipe (no RT support at all), so
      those tests were already skipping for an unrelated, coincidentally-correct
      reason and never exercised the buggy path. Fixed by inserting
      `Feature::raytracing` when `deviceData->rayTracingEnabled` is true,
      mirroring the pattern already used for `cooperativeMatrixEnabled` in the
      same function. Verified via `-fsyntax-only` against real Vulkan headers
      (no Windows/Linux-with-RT-hardware machine available this session to run
      it) — same verification caveat as the earlier cooperative-matrix Vulkan
      work.
- [x] Enable extensions and device features (`bufferDeviceAddress`, `accelerationStructure`, `rayTracingPipeline`) in `src/vulkan_android/device.cpp`
- [x] Load `VK_KHR_acceleration_structure` and `VK_KHR_ray_tracing_pipeline` function pointers (follow the existing `pfnCmdBeginRenderingKHR` pattern)
- [x] Add `acceleration_structure_handle.hpp` — wraps `VkAccelerationStructureKHR` + backing `VkBuffer`
- [x] Implement BLAS build: `vkCmdBuildAccelerationStructuresKHR` with triangle geometry
- [x] Implement TLAS build: `vkCmdBuildAccelerationStructuresKHR` with instance geometry
- [x] Add `ray_tracing_pipeline_handle.hpp` — wraps `VkPipeline` (ray tracing type) + Shader Binding Table buffers
- [x] Implement `createRayTracingPipeline`: compile ray gen/miss/hit group shaders, build SBT into a `VkBuffer`
- [x] Implement `RayTracingPassEncoder`: `vkCmdBindPipeline(VK_PIPELINE_BIND_POINT_RAY_TRACING_KHR)` + `vkCmdTraceRaysKHR`

### Metal Backend
- [x] Verify `supportsRaytracing()` detection in `src/metal/adapter.cpp` reaches `Device::getFeatures()` correctly
- [x] Add `acceleration_structure_handle.hpp` — wraps `MTL::AccelerationStructure*`
- [x] Implement BLAS build: `MTLPrimitiveAccelerationStructureDescriptor` → `MTLAccelerationStructureCommandEncoder`
- [x] Implement TLAS build: `MTLInstanceAccelerationStructureDescriptor`
- [x] Implement ray tracing pipeline: build `MTLIntersectionFunctionTable` + visible function table, link into `MTLComputePipelineState` with `linkedFunctions`
- [x] Implement `RayTracingPassEncoder` via compute pass + `MTLIntersectionFunctionTable` binds + `dispatchThreads` (Metal ray tracing uses a compute pass, not a dedicated pass type)

### DirectX 12 Backend
- [x] Verify `D3D12_RAYTRACING_TIER_1_0` detection in `src/directx/adapter.cpp` correctly inserts `Feature::raytracing`
- [x] Add `AccelerationStructureHandle` — wraps `ID3D12Resource*` for AS GPU VA (in `common.hpp`)
- [x] Implement BLAS build: `ID3D12GraphicsCommandList4::BuildRaytracingAccelerationStructure`
- [x] Implement TLAS build: same API with instance descs in an upload heap buffer
- [x] Implement ray tracing pipeline: `ID3D12Device5::CreateStateObject` with `D3D12_STATE_OBJECT_TYPE_RAYTRACING_PIPELINE`, export associations for ray gen / miss / hit groups
- [x] Build Shader Table (ray gen record, miss records, hit group records) into `ID3D12Resource`
- [x] Implement `RayTracingPassEncoder`: `ID3D12GraphicsCommandList4::DispatchRays()` with shader table addresses

### Tests & Examples
- [x] Add unit tests in `tests/platform/test_raytracing.cpp` covering BLAS/TLAS creation, build, pipeline creation, and feature-gated skip when `Feature::raytracing` is absent
- [x] Add a minimal raytracing example in `examples/android/` — `RaytracingDemo.h/.cpp` (single-triangle BLAS→TLAS→RT pipeline, SPIR-V shaders, writes to storage texture via traceRays)
- [x] Add a minimal raytracing example in `examples/apple/` — `RaytracingDemo.h/.mm` + `RaytracingShaders.metal` (same flow using Metal raytracing kernel)

### In progress — software ray tracing on WebGPU (compute)
> Decided 2026-11-24. Design doc: "Software Ray Tracing for the WebGPU Backend — Design"
> (claude.ai artifact). Metal already shows it can be done without RT hardware:
> `supportsRaytracing()` is true on Intel UHD 630 / AMD Macs, where Metal runs BVH traversal
> and intersection in ordinary compute code. The same works on WebGPU in WGSL compute.
> Phase 1 = inline ray queries (compute + fragment); phase 2 = RT pipeline emulation by
> stitching raygen/miss/hit groups into one compute shader; phase 3 = recursion up to 4,
> multi-module stitching, treelet reordering, compaction. No Vulkan software fallback for now.
- [x] `RayTracingTier { none, software, hardware }` + `RayTracingCapabilities` (`pipelines`,
      `maxRecursionDepth`) via `Adapter/Device::getRayTracingCapabilities()`. `Feature::raytracing`
      stays = `hardware` (the platform's native API, not "has RT cores": see the Metal note above).
      WebGPU reports `software`
- [x] Phase 1: AS heap pages (storage buffers, 256-byte aligned records; a TLAS shares its BLASes'
      page; `Device::setAccelerationStructureHeapHint()` sets the page size). Pages instead of one
      growable heap: reallocating a heap can't be ordered with builds already recorded in
      unsubmitted encoders. GPU LBVH build inside `buildAccelerationStructure` (gather → Morton →
      radix sort → Karras hierarchy → atomic bottom-up bounds), refit, copy, real scratch sizes
      (`src/webgpu/rt/`)
- [x] Phase 1: WGSL prelude + rewriter for `campello_acceleration_structure` / `campello_traceRay` /
      `campello_traceRayAny`, roots uniform at binding 999 (indexed by binding number), compute +
      fragment visibility; watertight triangles (with a tiny edge tolerance: WGSL has no f64 for
      the paper's fallback), ray flags, instance masks. Tests: `tests/platform/test_ray_queries.cpp`
- [x] Benchmarks (Intel UHD 630, Chrome vs native Metal on the same GPU, 1M primary rays): builds
      5–7x faster than Metal's, traces at 45–75% of Metal's speed; numbers in CHANGELOG. Worth
      repeating on a GPU with RT hardware (Apple M3+, RTX), where Metal / DXR should pull ahead
- [x] Phase 2: pipeline emulation (one `alias CampelloPayload`, launch-size group at
      `layout.groupCount`, any-hit / intersection / closest-hit / miss `switch` dispatchers,
      recursion rejected through the module's call graph). Closest-hit and any-hit also take the
      ray (`fn(payload, ray, hit)`), which the design doc's table didn't have
- [x] Phase 3: recursion depth ≤ 4 by cloning, multi-module stitching, treelet restructuring for
      `preferFastTrace` (1 pass, subtrees ≥ 16 primitives: chosen by measurement), GPU timestamps
      for ray tracing passes and builds
- [x] Compaction: `AccelerationStructure::getCompactedSize()` + `Device::createCompactedAccelerationStructure(src)`
      + a compacting `copyAccelerationStructure()`, on all backends (Vulkan/DX12 copies no longer
      compact unconditionally). WebGPU: quantized BVH2 nodes (48 B instead of 64) and no parents
      (~20% smaller). DX12 part written without a Windows build: compile and run it there
- [ ] Possible next step for WebGPU memory: quantized BVH4 (wider nodes, ~40% smaller trees)
- [x] Detection: inside the browser there's no access to the native API (`supportsRaytracing`,
      DXR tier, Vulkan extensions), and `GPUAdapterInfo` is coarsened for privacy, so whether the
      GPU has RT hardware can't be known. The emulation runs on any WebGPU device and is reported
      as `RayTracingTier::software`; the use/don't-use decision stays with the app, based on
      measured timing (calibration samples via `timestamp-query` / wall clock)
- [x] Split the feature: done as `RayTracingTier` (see above) instead of a second `Feature`;
      `Feature::raytracing` doc comment fixed
- [ ] Robustness: split work into small dispatches (tiles, few bounces) so slow GPUs don't hit the
      browser/OS GPU watchdog (device lost); check BVH size against the storage buffer limits;
      keep everything in compute (compatibility mode limits storage buffers in other stages)
- [ ] Track the official spec (re-check at each release): gpuweb#11054 (acceleration structures, open since 2026-10),
      gpuweb#11055 / #11056 (WGSL ray query), gpuweb#535 (full ray tracing). If they ship in
      Dawn/browsers, use the native feature where present and keep the compute path as the fallback
      behind the same interface

## Temporal upscaling (`TemporalUpscaler`)

- [x] Public API: `TemporalUpscalerDescriptor`, `TemporalUpscaleInputs`, `Device::supportsTemporalUpscaler()` / `createTemporalUpscaler()`, `CommandEncoder::encodeTemporalUpscale()`
- [x] Metal: MetalFX `MTLFXTemporalScaler` (weak-linked; renders into a private texture, then blits to the output)
- [ ] Metal: also expose MetalFX's spatial scaler (`MTLFXSpatialScaler`) for apps without motion vectors
- [ ] Vulkan: AMD FSR 2/3 (vendor-neutral), then DLSS where `VK_NVX_binary_import` / NGX is available
- [ ] DirectX 12: FSR, DLSS (NGX) and XeSS behind the same interface
- [ ] Exposure / reactive-mask inputs (FSR and MetalFX both accept them), and HDR output

## Cooperative Matrix Multiply

> Hardware-accelerated small-tile matrix multiply-accumulate, exposed differently per
> API: Vulkan's `VK_KHR_cooperative_matrix`, Metal's `simdgroup_matrix` /
> `simdgroup_multiply_accumulate()`, HLSL Shader Model 6.8's Wave Matrix. Motivated by
> campello_nn's `GgmlQuantizedMatmul`/`GqaMatMul` kernels, which currently do scalar
> per-thread dot products with a manual threadgroup-memory reduction — real hardware
> matrix acceleration could be a substantial lever there. **Verified this session (not
> assumed): this repo's actual Metal dev/test machine (Intel UHD 630) does NOT support
> `simdgroup_matrix`** — `supportsFamily(MTL::GPUFamilyApple6)` returns false, and a real
> test kernel compiles but fails pipeline creation with "AIR builtin function was called
> but no definition was found". Metal support here is Apple-Silicon-only (M1+, GPU family
> Apple6+); do not assume it works during local Intel Mac development — gate it and test
> the fallback path just as carefully as the accelerated one. Vulkan support is
> GPU/driver-dependent (mostly modern desktop/professional GPUs); DirectX support depends
> on Agility SDK + SM6.8 availability, not yet confirmed for this project's DirectX
> backend at all.

### Constants & Enums
- [x] Add `Feature::cooperativeMatrix` to `inc/campello_gpu/constants/feature.hpp`
- [x] Consider whether supported element/tile shapes need their own descriptor. **Resolved
      (session 2026-07-16): yes, added.** New public types:
      `inc/campello_gpu/constants/cooperative_matrix_component_type.hpp`
      (`CooperativeMatrixComponentType` — float16/32/64, sint/uint 8/16/32/64, mirrors
      `VkComponentTypeKHR`) and `inc/campello_gpu/cooperative_matrix_properties.hpp`
      (`CooperativeMatrixProperties` — mSize/nSize/kSize/aType/bType/cType/resultType/
      saturatingAccumulation; mirrors `VkCooperativeMatrixPropertiesKHR` minus its `scope`
      field, omitted since it's always subgroup-scope for this extension in practice).
      `Device::getCooperativeMatrixProperties()` added to `device.hpp` right after
      `getFeatures()`. Vulkan converts the tuples already cached on `DeviceData` (see
      below); Metal/DirectX/WebGPU all return an empty vector (documented per-backend why:
      Metal has no runtime shape query at all, the other two don't implement cooperative
      matrix). Verified end-to-end on Metal via a real build+link+run on this session's
      Intel Mac (correctly returns an empty vector); verified on Vulkan via `-fsyntax-only`
      against real Vulkan headers (same caveat as below — no real Vulkan driver available
      to actually run it).

### Vulkan Backend (`src/vulkan/`)
- [x] Detect `VK_KHR_cooperative_matrix` (+ its dependency `VK_KHR_shader_float16_int8` /
      Vulkan 1.2 baseline) in `src/vulkan/adapter.cpp`'s `Adapter::getFeatures()`, following
      the existing `Feature::raytracing` detection pattern in that same function. Also
      wired the same detection into `Device::getFeatures()` in `device.cpp` via the cached
      `DeviceData::cooperativeMatrixEnabled` flag (that function previously derived features
      straight from `vkGetPhysicalDeviceFeatures` rather than what was actually enabled at
      device-creation time).
- [x] Query `vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR` for the actual supported
      `(MSize, NSize, KSize, AType, BType, CType, ResultType, saturatingAccumulation)`
      tuples on the selected physical device — needed before compiling/dispatching any
      cooperative-matrix shader, not just a single yes/no check. Cached on
      `DeviceData::cooperativeMatrixProperties` in `src/vulkan/device.cpp`'s
      `createDevice()`. **Now exposed publicly** (session 2026-07-16) via
      `Device::getCooperativeMatrixProperties()` — see the Constants & Enums item above.
- [x] Enable the extension + `VkPhysicalDeviceCooperativeMatrixFeaturesKHR` device feature
      in `src/vulkan/device.cpp`'s device creation (mirror how raytracing's
      `bufferDeviceAddress`/`accelerationStructure`/`rayTracingPipeline` features are
      enabled there). The existing RT `pNext` chain construction was generalized (tail
      pointer built up before assigning to `dynRenderFeatures`/`createInfo`) so cooperative
      matrix, RT, and dynamic rendering features can all coexist in the chain regardless of
      which subset is actually supported.
      **Not build-verified with the real Vulkan SDK/driver** — this dev machine has no
      Vulkan SDK installed, so `src/vulkan/*.cpp` can't be linked/run locally for the
      Linux/Android targets. Verified instead via a `-fsyntax-only` type-check against the
      real `vulkan_core.h` (borrowed from the Android NDK's bundled headers, which do
      define `VK_KHR_cooperative_matrix`) — confirms the structs/enums/function signatures
      used are correct, but the actual `vkCreateDevice`/extension-enable path is unverified
      against a real driver. Recommend confirming on CI (`build-linux-vulkan` job) or a
      Linux/Android box before trusting this beyond compiling.
- [ ] Confirm the shader toolchain path: GLSL's `GL_KHR_cooperative_matrix` extension (for
      hand-written compute shaders) vs. accepting pre-compiled SPIR-V containing
      `OpTypeCooperativeMatrixKHR` directly (campello_gpu currently loads precompiled
      SPIR-V bytes, not GLSL source, for its Vulkan shader modules — verify the SPIR-V
      route works with whatever shader compiler campello_nn's build step uses)

### Metal Backend (`src/metal/`)
- [x] Add `Feature::cooperativeMatrix` detection to `src/metal/adapter.cpp`'s
      `Adapter::getFeatures()` via `dev->supportsFamily(MTL::GPUFamilyApple6)` — same
      pattern as the existing `supportsRaytracing()`/`supports32BitMSAA()`/
      `supportsBCTextureCompression()` checks in that function. Also added the matching
      check to `Device::getFeatures()` in `src/metal/device.cpp` (mirrors how raytracing/
      BC/MSAA are exposed on both `Adapter` and `Device`). Verified on this session's
      Intel UHD 630: reports `NO` for `cooperativeMatrix` while still correctly reporting
      `YES` for raytracing/BC/MSAA — confirms the detection is real family-gating, not a
      blanket flag.
- [ ] **Test on real Apple Silicon hardware before trusting this path at all** — this
      session's Intel Mac cannot validate the accelerated path locally (confirmed: kernel
      compiles, pipeline creation fails), only the "unsupported, fall back" branch;
      shipping this without ever running the accelerated path on real M-series hardware is
      a real correctness risk, not just a performance question
- [ ] Decide where `simdgroup_matrix` usage lives: campello_gpu itself has no MSL-source
      compilation entry point exposed to callers today (`createShaderModule()` only takes
      precompiled `.metallib` bytes or WGSL source, not raw MSL) — cooperative-matrix
      kernels are almost certainly hand-written MSL (like campello_nn's existing
      `.metal` shaders), so this may end up being campello_nn's concern (a new precompiled
      shader variant, selected via this new `Feature`) more than a `campello_gpu` API
      change; confirm the actual split before designing the API surface

### DirectX 12 Backend (`src/directx/`)
- [x] Research current status (session 2026-07-16, via web search — not from memory,
      given how fast this area is moving): **the TODO's original premise was imprecise.**
      SM6.8's headline feature is actually Work Graphs, not Wave Matrix. "Wave Matrix"
      (`WaveMMA`/`wave_matrix` intrinsics) is its own still-labeled-`6_x` preview spec,
      feature-gated via a distinct `D3D12_FEATURE_DATA_WAVE_MMA` cap — not cleanly tied to
      SM6.8. The actively "current" retail feature is **Cooperative Vectors** (SM6.9, went
      retail in **Agility SDK 1.619**, Feb 2026) — but per Microsoft's own DirectX
      Developer Blog, Cooperative Vectors is already being superseded by a unified
      "LinAlg Matrix" spec targeted at SM6.10, still under review/unreleased as of this
      session (2026-07-16); Microsoft states Cooperative Vectors "won't officially be
      supported in a future Agility SDK." So this is a three-way moving target (WaveMMA
      preview → Cooperative Vectors retail-but-dying → unreleased LinAlg), separate from
      the fact that this repo's `windows.cmake`/`src/directx/common.hpp` link only the
      legacy `d3dcompiler.h` (FXC, HLSL ≤5.1, no Agility SDK NuGet reference, no
      DXC/dxil.dll linkage) — there is no shader-toolchain path to emit SM6.8/6.9 bytecode
      here at all yet, independent of the feature-detection question.
      **Decision: do not implement speculative detection code now.** No Windows machine
      or D3D12/Agility SDK headers were available this session to verify anything against
      (unlike Vulkan, where real NDK headers let the change be type-checked) — writing
      `D3D12_FEATURE_DATA_WAVE_MMA`-shaped code un-verifiable against an actively-churning,
      soon-to-be-superseded spec was assessed as not worth the risk. Revisit once the
      LinAlg Matrix spec ships and stabilizes, or once real Windows/Agility SDK hardware
      is available to verify against.
- [ ] If pursued: add `Feature::cooperativeMatrix` detection to `src/directx/adapter.cpp`'s
      `Adapter::getFeatures()` — target whichever spec (LinAlg Matrix, or Cooperative
      Vectors if LinAlg still isn't out) is current at the time this is picked back up,
      not the WaveMMA name originally assumed here

### WebGPU Backend (`src/webgpu/`)
- [x] Verify current WGSL/WebGPU spec status for any cooperative-matrix-equivalent
      extension before assuming this is out of scope. Checked this session (2026-07-16)
      via web search, not memory: WGSL's "subgroup matrix" proposal (the
      cooperative-matrix equivalent, building on the now-standardized plain `subgroups`
      feature) is confirmed **still in design discussion** as of the gpuweb working
      group's March 2026 meeting minutes — the group was still debating API ergonomics
      (row/column-major layout parameters) with no shipped feature name or enable
      directive yet. Cross-checked against Chrome 144's own release notes, which ship
      unrelated subgroup features (`subgroup_id`) but make no mention of subgroup/
      cooperative matrix — confirms it isn't even behind an experimental Chromium flag.
      Documented this explicitly as a comment in `Adapter::getFeatures()`
      (`src/webgpu/adapter.cpp`) rather than silently omitting `Feature::cooperativeMatrix`,
      per this item's own instruction. Revisit once the proposal reaches at least an
      experimental flag.

### Tests & Examples
- [ ] Add unit tests (mirroring `tests/platform/test_raytracing.cpp`'s precedent) covering
      `Feature::cooperativeMatrix` detection and graceful skip when absent
- [ ] Add a minimal compute example exercising a real cooperative-matrix multiply-add on
      each backend where supported, verified against a scalar CPU reference — needed
      before trusting this for anything real, given how easily "compiles but doesn't
      actually run" surfaced during this session's Metal investigation

## fp16 / Subgroup Operations Features

> Two new boolean `Feature` flags, researched (session 2026-07-16, via web search —
> not from memory) as a follow-up to the cooperative-matrix work above, which
> raised the question of what else could be exposed the same way. `int8` and
> `int4` were considered and dropped: `int8` has no clean per-backend capability
> query verified this session (Metal in particular has no advertised "int8
> compute" flag), and `int4` isn't a real standalone shader capability on any
> backend today — it only shows up as a cooperative-matrix component type, so it
> belongs in `CooperativeMatrixComponentType` if a backend ever supports it, not
> as a top-level `Feature`.

### Constants & Enums
- [x] Add `Feature::fp16` and `Feature::subgroupOperations` to
      `inc/campello_gpu/constants/feature.hpp`, right after `cooperativeMatrix`.

### Vulkan Backend (`src/vulkan/`)
- [x] `fp16`: query `VkPhysicalDeviceShaderFloat16Int8Features::shaderFloat16` via
      `vkGetPhysicalDeviceFeatures2`, gated on the same extension-or-1.2-core
      check already computed for cooperative matrix (`hasFloat16Int8 ||
      isVulkan12Plus`) — presence of the extension only means the struct is
      meaningful to query, not that the bit is set. Enabled at device creation
      by generalizing the existing pNext chain further (fp16 → coopMat → RT →
      dynamic rendering), independent of whether coopMat itself is supported.
      Cached on `DeviceData::fp16Enabled` (new field) since it needs an actual
      enable step, mirroring `cooperativeMatrixEnabled`. Wired into both
      `Adapter::getFeatures()` and `Device::getFeatures()`.
- [x] `subgroupOperations`: query `VkPhysicalDeviceSubgroupProperties` via
      `vkGetPhysicalDeviceProperties2` (core since Vulkan 1.1, no device-creation
      enable step needed, unlike fp16) — require `VK_SHADER_STAGE_COMPUTE_BIT` in
      `supportedStages` plus `BASIC | BALLOT | ARITHMETIC` in
      `supportedOperations`, the minimum set that makes the flag actually useful
      for a compute kernel rather than a bare "subgroups exist" signal. Queried
      fresh in both `getFeatures()` calls (not cached — nothing to cache, same
      as the existing `bcTextureCompression`/`etc2`/`astc`/`geometryShader`
      checks).
- [x] **Verified via `-fsyntax-only` against real Vulkan headers** (Android NDK
      27.0.12077973's bundled `vulkan_core.h`, targeting
      `aarch64-linux-android24`) — both `src/vulkan/adapter.cpp` and
      `src/vulkan/device.cpp` compile clean with these changes. Same caveat as
      the cooperative-matrix work: no real Vulkan driver available on this dev
      machine to verify `vkCreateDevice`/the actual runtime values beyond
      type-correctness.

### Metal Backend (`src/metal/`)
- [x] `fp16`: inserted unconditionally — `half` is a native MSL scalar type on
      every Metal-capable device since MSL 1.0, so there's no `MTLDevice`
      capability query for it (nothing to gate).
- [x] `subgroupOperations`: gated on `supportsFamily(MTL::GPUFamilyApple6)` —
      same bar as `Feature::cooperativeMatrix`, and for a defensible reason:
      web research this session (Apple Developer Forums thread on SIMD-group
      shuffle availability, cross-checked against a WWDC "Metal Enhancements"
      writeup) indicates *full* SIMD-group functions (`simd_shuffle`,
      `simd_ballot`, arithmetic reductions) — as opposed to the more limited
      quad-group functions available since Apple4/A11 — require Apple6+. Did
      **not** additionally gate on `GPUFamilyMac2` (Intel/AMD Macs): general
      knowledge suggests Metal-2-era Mac GPUs support SIMD-group functions too,
      but that specific claim wasn't independently confirmed this session, and
      given this repo's own real Metal test hardware is an Intel Mac, a wrong
      positive there would be a live bug, not a theoretical one. Revisit with a
      confirmed source if Intel/AMD Mac subgroup support turns out to matter.
- [x] **Verified end-to-end via a real build+link+run on this session's Intel
      UHD 630** (same machine the cooperative-matrix work used): `fp16` reports
      `YES`, `subgroupOperations` reports `no` — matching `cooperativeMatrix`'s
      `no` on the same hardware and confirming the family gate is real, not a
      blanket flag, while `raytracing`/`bcTextureCompression` still correctly
      report `YES` alongside it.

### DirectX 12 Backend (`src/directx/`)
- [x] `fp16`: `D3D12_FEATURE_DATA_D3D12_OPTIONS4::Native16BitShaderOpsSupported`
      via `CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS4, ...)`.
- [x] `subgroupOperations`: `D3D12_FEATURE_DATA_D3D12_OPTIONS1::WaveOps` via
      `CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS1, ...)`. No
      device-creation enable step exists for either in D3D12 — `CheckFeatureSupport`
      is query-only. Field names confirmed via Microsoft Learn docs (web search,
      not memory) rather than assumed.
      **Not build-verified** — no Windows machine or D3D12 headers available
      this session (same limitation noted throughout the DirectX sections
      above); struct/field names are correct per current MS documentation but
      the actual `CheckFeatureSupport` call path is unverified against a real
      driver.

### WebGPU Backend (`src/webgpu/`)
- [x] `fp16` → `WGPUFeatureName_ShaderF16` via the existing `wgpuDeviceHasFeature`
      pattern already used for BC/ETC2/ASTC in `Device::getFeatures()`.
      Left `Adapter::getFeatures()` untouched — it's a pre-existing stub (its
      `native` is always `nullptr`, never populated by `getAdapters()`, so it
      already hardcodes a fixed feature set rather than querying anything, for
      every feature, not just this one). Note also that WebGPU device creation
      in this backend goes through `emscripten_webgpu_get_device()`, i.e. the
      JS-side `requestDevice()` call the host page makes — this C++ code has no
      control over which features actually got negotiated, exactly like the
      existing BC/ETC2/ASTC checks; `wgpuDeviceHasFeature()` will correctly
      report `false` if the host page's JS didn't request it.
- [x] **`Feature::subgroupOperations` was attempted the same way
      (`WGPUFeatureName_Subgroups`) and had to be reverted — build-wasm CI
      caught a real compile error** (session 2026-07-16): `use of undeclared
      identifier 'WGPUFeatureName_Subgroups'` in `src/webgpu/device.cpp:181`.
      This corrects an over-confident claim from earlier the same session: it's
      true that plain `subgroups` (as opposed to subgroup-matrix, still
      unshipped — see above) is a real, standardized, shipped WebGPU feature
      and a real `WGPUFeatureName` in Dawn's own headers, shipped in Chrome 134
      (Feb 2025) — but **this project's actual toolchain, Emscripten SDK
      3.1.74, bundles a `webgpu.h` that predates that enumerator entirely**
      (confirmed by fetching `system/include/webgpu/webgpu.h` at the exact
      `3.1.74` tag: `WGPUFeatureName_ShaderF16` is present, nothing containing
      "Subgroup" is). Not a runtime false-negative — a hard compile error
      regardless of which browser the output ultimately runs in. Reverted to
      not querying this feature on WebGPU at all, with a comment explaining
      why (mirrors the DirectX/WebGPU cooperative-matrix deferrals above).
      Revisit once Emscripten's vendored header catches up to Dawn.
- [x] **Build-verified for real** (session 2026-07-16, after the above fix):
      installed Emscripten SDK 3.1.74 locally (the exact version
      `build-wasm` CI uses via `mymindstorm/setup-emsdk@v14`) and ran the
      same `emcmake cmake -B build -S . -DCMAKE_BUILD_TYPE=Release` +
      `cmake --build build --config Release` steps CI runs — compiles and
      links `libcampello_gpu.a` clean. Supersedes the earlier
      "not build-verified" note for this backend.

### Tests & Examples
- [ ] Add unit tests covering `Feature::fp16`/`Feature::subgroupOperations`
      detection and graceful skip when absent, mirroring
      `tests/platform/test_raytracing.cpp`'s precedent (same gap already open
      for `Feature::cooperativeMatrix` above).

## Public API / headers

- [x] **Cubemap texture support** — `TextureType::ttCube` and `TextureType::ttCubeArray` added to public enum
  - WebGPU-style semantics: storage = 2D texture with `depthOrArrayLayers = 6` (or multiple thereof); cube semantics come from view dimension
  - `Texture::createView(..., dimension)` supports `ttCube` and `ttCubeArray` on all backends
  - Metal: `createTexture()` maps cube types to `MTLTextureTypeCube` / `MTLTextureTypeCubeArray`; 2D arrays use `MTLTextureType2DArray`
  - Vulkan: `createTexture()` sets `arrayLayers` from `depth`, adds `VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT`; `createView()` uses `VK_IMAGE_VIEW_TYPE_CUBE` / `CUBE_ARRAY`
  - DirectX: `createView()` bug fixed (was switching on storage dimension instead of view dimension); cube SRV descriptors added
- [x] `RenderPassEncoder::setBindGroup()` — implemented in Vulkan; present in Metal and DirectX
- [x] `RenderPassEncoder::executeBundles()` — not present in `render_pass_encoder.hpp`; removed from API (render bundles are a WebGPU concept with no Vulkan/Metal equivalent; out of scope)
- [x] `CommandEncoder::copyTextureToBuffer` — implemented (Vulkan + Metal)
- [x] `CommandEncoder::copyTextureToTexture` — implemented (Vulkan + Metal)
- [x] `CommandEncoder::copyBufferToTexture()` — implemented (Vulkan + Metal); public header updated with proper 6-parameter signature
- [x] `State` class (`state.hpp`) — intentional empty placeholder per docstring; reserved for future pipeline/device state tracking; no implementation required now

## Windowed Linux Desktop (X11 / Wayland)

> The Vulkan/Linux backend now supports both headless and windowed operation via `LinuxSurfaceInfo`.

### Surface & Swapchain

- [x] **X11 surface creation** — `Device::createDevice()` interprets `pd` as `LinuxSurfaceInfo*` and creates the surface via `vkCreateXlibSurfaceKHR` loaded through `vkGetInstanceProcAddr`
  - `VK_KHR_xlib_surface` enabled in instance extensions (`device.cpp`)
  - Queue family selection checks `vkGetPhysicalDeviceSurfaceSupportKHR` when a surface is present
- [x] **Wayland surface creation** — same path, uses `vkCreateWaylandSurfaceKHR`
  - `VK_KHR_wayland_surface` enabled in instance extensions
- [x] **Surface-selection priority** — `LinuxSurfaceInfo::api` field (`LinuxWindowApi::x11` or `LinuxWindowApi::wayland`) controls which surface path is taken
- [x] **Window resize handling** — `recreateSwapchain()` now called proactively from `CommandEncoder::beginRenderPass()` when `vkAcquireNextImageKHR` returns `VK_ERROR_OUT_OF_DATE_KHR`. Example tracks `ConfigureNotify` for informational purposes; backend handles recreation automatically.

### Descriptor Sets

- [x] **Acceleration-structure descriptor binding** — `Device::createBindGroup()` now builds `VkWriteDescriptorSetAccelerationStructureKHR` and chains it through `pNext` for `VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR`

### Presentation Helpers

- [x] **`Device::getSwapchainTextureView()`** — now caches the current swapchain image index in `DeviceData` and returns a `TextureView::fromNative()` wrapper around the active swapchain image view
- [x] **`Device::scheduleNextPresent()`** — documented as no-op; presentation is implicit inside `submit()`

### Build & CI

- [x] **Add Linux desktop build check to CI** — `build-linux-vulkan` job added to `.github/workflows/ci.yml` (compiles `libcampello_gpu.so` + integration tests on Ubuntu)
- [x] **Add Linux integration tests** — CI installs `mesa-vulkan-drivers` and attempts to run integration tests via lavapipe (`VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/lvp_icd.x86_64.json`)
- [x] **Linux windowed example** — `examples/linux/` added with raw-X11 clear-screen demo

### Input / Event Loop (out of scope for campello_gpu, but needed by examples)

- [x] Documented raw X11 usage in `examples/linux/README.md`; GLFW3 mentioned as alternative
