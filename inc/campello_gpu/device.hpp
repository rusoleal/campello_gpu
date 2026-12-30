#pragma once

#include <memory>
#include <set>
#include <string>
#include <vector>
#include <campello_gpu/temporal_upscaler.hpp>
#include <campello_gpu/texture.hpp>
#include <campello_gpu/buffer.hpp>
#include <campello_gpu/render_pipeline.hpp>
#include <campello_gpu/compute_pipeline.hpp>
#include <campello_gpu/shader_module.hpp>
#include <campello_gpu/bind_group_layout.hpp>
#include <campello_gpu/pipeline_layout.hpp>
#include <campello_gpu/sampler.hpp>
#include <campello_gpu/query_set.hpp>
#include <campello_gpu/command_encoder.hpp>
#include <campello_gpu/acceleration_structure.hpp>
#include <campello_gpu/ray_tracing_pipeline.hpp>
#include <campello_gpu/descriptors/render_pipeline_descriptor.hpp>
#include <campello_gpu/descriptors/compute_pipeline_descriptor.hpp>
#include <campello_gpu/descriptors/bind_group_layout_descriptor.hpp>
#include <campello_gpu/descriptors/bind_group_descriptor.hpp>
#include <campello_gpu/descriptors/pipeline_layout_descriptor.hpp>
#include <campello_gpu/descriptors/sampler_descriptor.hpp>
#include <campello_gpu/descriptors/query_set_descriptor.hpp>
#include <campello_gpu/descriptors/bottom_level_acceleration_structure_descriptor.hpp>
#include <campello_gpu/descriptors/top_level_acceleration_structure_descriptor.hpp>
#include <campello_gpu/descriptors/ray_tracing_pipeline_descriptor.hpp>
#include <campello_gpu/constants/texture_type.hpp>
#include <campello_gpu/constants/storage_mode.hpp>
#include <campello_gpu/constants/buffer_usage.hpp>
#include <campello_gpu/constants/texture_usage.hpp>
#include <campello_gpu/constants/pixel_format.hpp>
#include <campello_gpu/constants/feature.hpp>
#include <campello_gpu/constants/backend.hpp>
#include <campello_gpu/metrics.hpp>
#include <campello_gpu/fence.hpp>
#include <campello_gpu/surface.hpp>
#include <campello_gpu/cooperative_matrix_properties.hpp>
#include <campello_gpu/ray_tracing_capabilities.hpp>
#include <campello_gpu/external_image.hpp>
#if defined(__linux__) && !defined(__ANDROID__) && !defined(__OHOS__)
#include <campello_gpu/platform/linux_dmabuf.hpp>
#endif
#if defined(__ANDROID__)
struct AHardwareBuffer;
#endif

namespace systems::leal::campello_gpu
{

    class Adapter;

    /**
     * @brief Central GPU device — the primary entry point for all campello_gpu operations.
     *
     * A `Device` is a logical handle to a GPU adapter. It is the factory for every
     * GPU resource: buffers, textures, shader modules, pipelines, samplers, query sets,
     * bind groups, and command encoders. It also submits completed command buffers to
     * the GPU for execution.
     *
     * **Typical initialization:**
     * @code
     * // Option 1 — default device (picks the system's primary GPU)
     * auto device = Device::createDefaultDevice(nullptr);
     *
     * // Option 2 — choose a specific adapter
     * auto adapters = Device::getAdapters();
     * auto device   = Device::createDevice(adapters[0], nullptr);
     * @endcode
     *
     * The `void* pd` parameter accepted by factory methods is an optional
     * platform-specific window/surface handle used by some backends during device
     * creation:
     *   - Android: `ANativeWindow*`
     *   - HarmonyOS: `OHNativeWindow*` (from an `XComponent`'s surface callbacks)
     *   - Linux (X11 / Wayland): `LinuxSurfaceInfo*` (`campello_gpu/platform/linux_surface.hpp`)
     * Pass `nullptr` when no surface is needed at device creation time.
     */
    class Device
    {
    private:
        void *native;

        Device(void *data);
        std::shared_ptr<CommandEncoder> newCommandEncoder(bool mayWait);

    public:
        /** @brief **Blocking**: waits for the GPU. See `processEvents()` for results not delivered yet. */
        ~Device();

        // ------------------------------------------------------------------
        // Device information
        // ------------------------------------------------------------------

        /**
         * @brief Returns a human-readable name for the GPU adapter.
         *
         * **Non-blocking.**
         *
         * @return Adapter name string (e.g. "Apple M2" or "Intel UHD Graphics 630").
         */
        std::string getName();

        /**
         * @brief Returns the set of optional features supported by this device.
         *
         * Features must be queried before use; relying on unsupported features is
         * undefined behaviour.
         *
         * **Non-blocking.**
         *
         * @return Set of `Feature` enum values available on this device.
         */
        std::set<Feature> getFeatures();

        // ------------------------------------------------------------------
        // Native handles (interop)
        // ------------------------------------------------------------------
        //
        // An escape hatch for handing campello_gpu objects to other APIs in
        // the same process: texture sharing (Syphon), video encoders, other
        // renderers. The handles are borrowed: campello_gpu keeps ownership,
        // they are not retained, and they are valid while this object lives.
        // Work recorded through them is invisible to campello_gpu's own state
        // tracking (Vulkan image layouts, Direct3D 12 resource states): order
        // it on the queue below, after the campello_gpu submission it depends
        // on, and leave resources as you found them.

        /** @brief The graphics API this device runs on. **Non-blocking.** */
        Backend getBackend();

        // ------------------------------------------------------------------
        // Pipelines kept between runs
        // ------------------------------------------------------------------

        /**
         * @brief Keeps compiled pipelines in `directory`, so a later run (or
         * another device) loads them instead of compiling them again. Call it
         * before making pipelines.
         *
         * Some drivers compile a pipeline when it is made, and take long: an
         * Intel Iris 550 on Direct3D 12 took about 0.55 s for each, however
         * small its shader. Others compile it the first time something new is
         * drawn, and that frame is late.
         *
         * Direct3D 12: with a directory set, `createComputePipeline()` looks
         * for the driver's compiled blob there first, named by a hash
         * of the shader and the pipeline layout, and saves it after making
         * one. Vulkan: render, compute and ray tracing pipelines, in one file
         * per GPU and driver version, read here and saved on a thread of its
         * own about 2 s after the last new pipeline (while the app makes
         * command encoders or calls `processEvents()`), and with the device.
         *
         * Data the driver refuses (another driver or GPU) is replaced.
         * The directory is created if missing; files are written whole
         * (a temporary one renamed), so devices in several processes may share it.
         *
         * Metal (the system keeps them itself) and WebGPU ignore it.
         * Empty (the default): nothing is kept.
         *
         * **Non-blocking.**
         */
        void setPipelineCacheDirectory(const std::string &directory);

        /**
         * @brief The native device.
         *
         * | Backend | Type |
         * |---|---|
         * | Metal | `MTL::Device*` (metal-cpp; `id<MTLDevice>` via `(__bridge id<MTLDevice>)`) |
         * | Vulkan | `VkDevice` |
         * | Direct3D 12 | `ID3D12Device*` |
         * | WebGPU | `WGPUDevice` (same as `getNativeWGPUDevice()`) |
         *
         * **Non-blocking.**
         */
        void *getNativeHandle();

        /**
         * @brief The native queue every `submit()` goes to.
         *
         * Work submitted here runs after the campello_gpu work submitted
         * before it. `upload()` calls go to the queue with the next
         * `submit()`, or when this function is called: call it again, don't
         * keep the handle, if your work reads what was just uploaded.
         *
         * | Backend | Type |
         * |---|---|
         * | Metal | `MTL::CommandQueue*` (`id<MTLCommandQueue>`) |
         * | Vulkan | `VkQueue` (the graphics queue) |
         * | Direct3D 12 | `ID3D12CommandQueue*` (the direct queue) |
         * | WebGPU | `WGPUQueue` |
         *
         * **Non-blocking.**
         */
        void *getNativeQueueHandle();

        /**
         * @brief Queries the hardware-supported cooperative-matrix tile
         * shapes and element types on this device.
         *
         * `Feature::cooperativeMatrix` only says *some* shape/type
         * combination is supported, not which one -- check this list for a
         * compatible entry before compiling/dispatching a cooperative-matrix
         * compute shader.
         *
         * Only Vulkan currently returns real data here (queried once via
         * `vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR` at device
         * creation). Metal has no runtime shape query -- `simdgroup_matrix`
         * shapes are fixed by MSL template parameters at shader-compile
         * time, gated only by `Feature::cooperativeMatrix` itself. DirectX
         * and WebGPU do not implement cooperative matrix at all yet. All
         * three return an empty vector.
         *
         * **Non-blocking.**
         *
         * @return The supported tile shape/type combinations, or empty if
         *         `Feature::cooperativeMatrix` is absent or this backend
         *         doesn't expose per-shape data.
         */
        std::vector<CooperativeMatrixProperties> getCooperativeMatrixProperties();

        /**
         * @brief Reports how this device implements ray tracing.
         *
         * `tier` is `hardware` exactly when `Feature::raytracing` is in
         * `getFeatures()`. A `software` tier (WebGPU, compute-shader
         * emulation) supports acceleration structures and inline ray queries;
         * check `pipelines` before creating ray tracing pipelines, and keep
         * `RayTracingPipelineDescriptor::maxRecursionDepth` within
         * `maxRecursionDepth`.
         *
         * **Non-blocking.**
         *
         * @return The device's ray tracing capabilities; all-default
         *         (`RayTracingTier::none`) when ray tracing is unavailable.
         */
        RayTracingCapabilities getRayTracingCapabilities();

        /**
         * @brief Sizes the storage that software ray tracing keeps
         * acceleration structures in (`RayTracingTier::software`).
         *
         * Acceleration structures are placed in heap pages of this many
         * bytes (default 256 MiB, capped at the device's largest storage
         * buffer binding). A TLAS must share a page with all of its BLASes,
         * so a scene larger than the default needs a bigger page: call this
         * before creating its acceleration structures. Pages are created as
         * needed, and existing pages keep their size.
         *
         * Ignored by the hardware backends.
         *
         * **Non-blocking.**
         *
         * @param bytes Page size in bytes; 0 restores the default.
         */
        void setAccelerationStructureHeapHint(uint64_t bytes);

        // ------------------------------------------------------------------
        // Metrics and monitoring (Phase 1)
        // ------------------------------------------------------------------

        /**
         * @brief Returns current GPU memory metrics from the driver.
         *
         * Note: Not all backends support all fields. Fields that cannot be queried
         * will be set to 0. Check hasUnifiedMemory to understand memory architecture.
         *
         * **Non-blocking.**
         *
         * @return DeviceMemoryInfo with driver-reported memory statistics.
         */
        DeviceMemoryInfo getMemoryInfo();

        /**
         * @brief Returns current resource creation counters.
         *
         * These counters track live resources created through this Device.
         * They increment on creation and decrement on destruction.
         *
         * **Non-blocking.**
         *
         * @return ResourceCounters with current resource counts.
         */
        ResourceCounters getResourceCounters();

        /**
         * @brief Returns command submission statistics.
         *
         * These counters accumulate since device creation or the last reset.
         *
         * **Non-blocking.**
         *
         * @return CommandStats with accumulated command counts.
         */
        CommandStats getCommandStats();

        /**
         * @brief Returns a complete metrics snapshot (convenience method).
         *
         * Equivalent to querying getMemoryInfo(), getResourceCounters(), and
         * getCommandStats() in a single call.
         *
         * **Non-blocking.**
         *
         * @return Metrics struct with all available metrics.
         */
        Metrics getMetrics();

        /**
         * @brief Resets command statistics counters to zero.
         *
         * This resets all counters in CommandStats. Resource counters and
         * memory info are not affected.
         *
         * **Non-blocking.**
         */
        void resetCommandStats();

        // ------------------------------------------------------------------
        // Metrics and monitoring (Phase 2 - Enhanced)
        // ------------------------------------------------------------------

        /**
         * @brief Returns detailed resource memory statistics.
         *
         * Provides per-resource-type byte counts and peak allocation tracking.
         * Useful for memory profiling and leak detection.
         *
         * **Non-blocking.**
         *
         * @return ResourceMemoryStats with current and peak memory usage per type.
         */
        ResourceMemoryStats getResourceMemoryStats();

        /**
         * @brief Resets peak memory tracking counters.
         *
         * This resets all peak_* fields in ResourceMemoryStats to their
         * current values. Useful for measuring memory spikes over specific
         * time periods or operations.
         *
         * **Non-blocking.**
         */
        void resetPeakMemoryStats();

        // ------------------------------------------------------------------
        // Metrics and monitoring (Phase 3 - Advanced)
        // ------------------------------------------------------------------

        /**
         * @brief Returns GPU timing statistics for passes.
         *
         * Provides accumulated GPU time for render, compute, and ray tracing
         * passes. Times are in nanoseconds. Use resetPassPerformanceStats()
         * to start a new measurement period.
         *
         * **Non-blocking.**
         *
         * @return PassPerformanceStats with GPU timing data.
         */
        PassPerformanceStats getPassPerformanceStats();

        /**
         * @brief Resets GPU pass timing statistics to zero.
         *
         * This resets all timing counters in PassPerformanceStats. Call this
         * before starting a new profiling period.
         *
         * **Non-blocking.**
         */
        void resetPassPerformanceStats();

        /**
         * @brief Gets the current memory pressure level.
         *
         * Compares current memory usage against configured budget thresholds
         * to determine if the system is under memory pressure.
         *
         * **Non-blocking.**
         *
         * @return MemoryPressureLevel indicating current pressure state.
         */
        MemoryPressureLevel getMemoryPressureLevel();

        /**
         * @brief Configures memory budget and automatic resource management.
         *
         * Sets thresholds for memory pressure detection and configures
         * automatic resource eviction behavior. The budget is applied
         * immediately.
         *
         * **Non-blocking.**
         *
         * @param budget MemoryBudget configuration structure.
         */
        void setMemoryBudget(const MemoryBudget& budget);

        /**
         * @brief Gets the current memory budget configuration.
         *
         * **Non-blocking.**
         *
         * @return Current MemoryBudget settings.
         */
        MemoryBudget getMemoryBudget();

        /**
         * @brief Registers a callback for memory pressure events.
         *
         * The callback is invoked when memory pressure changes (Normal ->
         * Warning, Warning -> Critical, etc.). Only one callback can be
         * registered; subsequent calls replace the previous callback.
         *
         * Pass nullptr to unregister the callback.
         *
         * **Non-blocking.**
         *
         * @param callback MemoryPressureCallback function or nullptr.
         */
        void setMemoryPressureCallback(MemoryPressureCallback callback);

        /**
         * @brief Manually triggers memory pressure check and eviction.
         *
         * Forces a memory pressure evaluation. If pressure is Critical and
         * automatic eviction is enabled, this may evict resources. Returns
         * the current pressure level after any eviction.
         *
         * **Non-blocking.**
         *
         * @return MemoryPressureLevel after handling pressure.
         */
        MemoryPressureLevel checkMemoryPressure();

        /**
         * @brief Returns complete metrics with GPU timing data.
         *
         * Equivalent to getMetrics() plus GPU pass performance stats.
         * This is a convenience method for comprehensive profiling.
         *
         * **Non-blocking.**
         *
         * @return MetricsWithTiming with all metrics and timing data.
         */
        MetricsWithTiming getMetricsWithTiming();

        // ------------------------------------------------------------------
        // Resource creation
        // ------------------------------------------------------------------

        /**
         * @brief Creates a GPU texture.
         *
         * **Non-blocking.**
         *
         * @param type       Dimensionality: `tt1d`, `tt2d`, or `tt3d`.
         * @param pixelFormat Data format of each texel (e.g. `rgba8unorm`).
         * @param width      Width in texels.
         * @param height     Height in texels (ignored for 1D textures).
         * @param depth      Depth in texels for 3D textures, or array layer count
         *                   for array textures.
         * @param mipLevels  Number of mip-map levels (1 = no mip chain).
         * @param samples    MSAA sample count (1 = no multisampling).
         * @param usageMode  Bitfield of `TextureUsage` flags declaring how the texture
         *                   will be used (render target, sampled, storage, copy, etc.).
         * @return A new `Texture`, or `nullptr` on failure, as for a cube array
         *         on an Apple GPU before the A11, which has none.
         */
        std::shared_ptr<Texture> createTexture(
            TextureType type, PixelFormat pixelFormat,
            uint32_t width, uint32_t height, uint32_t depth,
            uint32_t mipLevels, uint32_t samples,
            TextureUsage usageMode);

#if defined(__linux__) && !defined(__ANDROID__) && !defined(__OHOS__)
        /**
         * @brief Creates a read-only `Texture` that wraps an externally-imported
         * dma-buf, without copying — for compositing a Wayland client's buffer
         * directly (see `DmaBufTextureDescriptor`'s doc comment).
         *
         * Linux/Vulkan only — this method does not exist on other backends,
         * since dma-buf is a Linux kernel mechanism with no equivalent
         * concept (or caller) on Metal/DirectX12/WebGPU.
         *
         * `campello_gpu` does not take ownership of any file descriptor in
         * `descriptor` — see `DmaBufTextureDescriptor` for the exact contract.
         *
         * **Non-blocking.**
         *
         * @param descriptor Buffer geometry, format, DRM modifier, and plane fds.
         * @return A new `Texture`, or `nullptr` on failure (including when
         *         `descriptor.planeCount != 1` — multi-planar import is not
         *         yet implemented).
         */
        std::shared_ptr<Texture> createTextureFromDmaBuf(const DmaBufTextureDescriptor &descriptor);

        /**
         * @brief Lists which DRM format modifiers this device can import (or
         * render into, depending on `requiredUsage`) dma-bufs of `format` under.
         *
         * Intended for a Wayland compositor to answer wlroots'
         * `get_render_formats()`/`get_dmabuf_texture_formats()` renderer
         * queries — i.e. to tell wlroots' buffer allocator (typically GBM)
         * which modifiers are actually usable here, before it allocates a
         * buffer this device will then import via `createTextureFromDmaBuf()`.
         *
         * **Non-blocking.**
         *
         * @param format        Pixel format to query.
         * @param requiredUsage Usage the resulting texture needs to support;
         *                      a modifier is only included if every bit set
         *                      in this mask is actually usable together for
         *                      it (e.g. `TextureUsage::renderTarget` for
         *                      wlroots' render-target query, `textureBinding`
         *                      for its texture/sampling query).
         * @return Every supported modifier and its plane count, or empty if
         *         `VK_EXT_image_drm_format_modifier` isn't available.
         */
        std::vector<DmaBufFormatModifier> getSupportedDmaBufModifiers(
            PixelFormat format, TextureUsage requiredUsage);

        /**
         * @brief Identifies the `/dev/dri` device node this device's GPU
         * corresponds to — for a compositor to confirm this Vulkan device is
         * the same physical GPU as the display it's driving (wlroots'
         * `get_drm_fd()` renderer query), by comparing major/minor device
         * numbers against its own already-open DRM fd. campello_gpu never
         * opens a DRM device file itself.
         *
         * **Non-blocking.**
         *
         * @return `DrmDeviceNode` with `valid == false` if
         *         `VK_EXT_physical_device_drm` isn't supported.
         */
        DrmDeviceNode getDrmDeviceNode();
#endif

        /**
         * @brief Whether this device can copy external images of `type` with
         * `copyExternalImageToTexture()` (here and on `CommandEncoder`).
         *
         * Metal: `cvPixelBuffer`. Android/Vulkan: `androidHardwareBuffer`,
         * when `supportsAHardwareBufferImport()`. WebGPU: `webImageSource`.
         * Other combinations: false (DirectX 12 and Linux are planned).
         *
         * **Non-blocking.**
         */
        bool supportsExternalImage(ExternalImageType type) const;

        /**
         * @brief Draws a platform image (video or camera frame) into `target`,
         * without a CPU copy, converting YUV to RGB; synchronous.
         *
         * Same conversion as `CommandEncoder::copyExternalImageToTexture()`,
         * but recorded on a private command buffer, submitted and waited for:
         * returns after the GPU finished. Can be called from any thread, also
         * while another thread records a frame; calls are serialized
         * internally. `target` must not be used by another thread meanwhile.
         * Inside a render loop, the encoder call is cheaper.
         *
         * **Blocking**: may wait for the GPU.
         * `CommandEncoder::copyExternalImageToTexture()` doesn't.
         *
         * @param source  The image; see `ExternalImage`.
         * @param target  A 2D texture with `TextureUsage::renderTarget`, in an
         *                8-bit RGBA/BGRA format (`_srgb` formats receive the
         *                same bytes as the plain ones).
         * @param options uv transform (crop, rotation, mirroring).
         * @return false when unsupported or on failure (logged).
         */
        bool copyExternalImageToTexture(const ExternalImage &source, std::shared_ptr<Texture> target,
                                        const ExternalImageCopyOptions &options = {});

#if defined(__ANDROID__)
        /**
         * @brief Android/Vulkan only: whether this device can import
         * `AHardwareBuffer`s (`copyAHardwareBufferToTexture()`), i.e. it has
         * `VK_ANDROID_external_memory_android_hardware_buffer` and sampler
         * YCbCr conversion.
         *
         * **Non-blocking.**
         */
        bool supportsAHardwareBufferImport() const;

        /**
         * @brief Android/Vulkan only: draws an `AHardwareBuffer` into `target`,
         * without a CPU copy — for camera frames (ARCore's
         * `ArFrame_getHardwareBuffer()`, `AImageReader`), whose formats are
         * usually vendor-specific YUV ("external formats").
         *
         * The buffer is imported (and cached while it stays in use: camera
         * pipelines cycle a few buffers) and sampled through a Vulkan sampler
         * YCbCr conversion with the color model, range and chroma siting the
         * driver suggests for it, so the result is RGB. `target` receives the
         * whole image: a full-screen pass where target pixel uv (in [0, 1]²,
         * origin at the top-left) samples the buffer at
         * `(u', v') = (t[0]·u + t[1]·v + t[2], t[3]·u + t[4]·v + t[5])`
         * — an affine map, enough for crop, scale, rotation and mirroring.
         * Points outside the buffer clamp to its edge.
         *
         * Synchronous: returns after the GPU finished, so the buffer may be
         * released (or reused by its producer) right after. Uses its own
         * command pool and descriptor pool, not the frame ring, so it can be
         * called from any thread, also while another thread records a frame;
         * calls are serialized internally. `target` is left in the layout for
         * sampling. It must not be drawn by another thread while this writes it.
         *
         * **Blocking**: may wait for the GPU.
         *
         * @param source      The buffer; it must have been allocated with
         *                    `AHARDWAREBUFFER_USAGE_GPU_SAMPLED_IMAGE`.
         * @param target      A 2D texture with `TextureUsage::renderTarget`.
         * @param uvTransform The affine map above, row-major 2×3 (nullptr: identity).
         * @return false when unsupported or on failure (logged).
         */
        bool copyAHardwareBufferToTexture(AHardwareBuffer *source, std::shared_ptr<Texture> target,
                                          const float uvTransform[6] = nullptr);

        /**
         * @brief Android/Vulkan only: wraps an RGBA `AHardwareBuffer` as a
         * texture that can be rendered into (and sampled), without a copy —
         * for buffers handed to the compositor, such as an
         * `ASurfaceControl` layer's.
         *
         * The buffer must be `AHARDWAREBUFFER_FORMAT_R8G8B8A8_UNORM`,
         * allocated with `AHARDWAREBUFFER_USAGE_GPU_COLOR_OUTPUT` (and
         * `GPU_SAMPLED_IMAGE` for `textureBinding`). The texture holds a
         * reference to it until destroyed. Its contents start undefined to
         * Vulkan: clear them in the first render pass. Synchronization with
         * whoever reads the buffer (the compositor) is the caller's: wait for
         * the submission's fence before handing the buffer over.
         *
         * **Non-blocking.**
         *
         * @param buffer The buffer.
         * @param usage  `renderTarget`, optionally with `textureBinding`,
         *               `copySrc`, `copyDst`.
         * @return The texture (format `rgba8unorm`), or nullptr when
         *         `supportsAHardwareBufferImport()` is false or on failure (logged).
         */
        std::shared_ptr<Texture> createTextureFromAHardwareBuffer(AHardwareBuffer *buffer, TextureUsage usage);
#endif

#if defined(__EMSCRIPTEN__)
        /**
         * @brief Web/WebGPU only: the `WGPUDevice` behind this device.
         *
         * For interop with code that uses webgpu.h or JavaScript directly. In
         * JavaScript, `Module.campelloGpu.getJsObject(handle)` returns the
         * matching `GPUDevice` (e.g. to create textures from video frames with
         * `queue.copyExternalImageToTexture()`). campello_gpu keeps ownership.
         *
         * Exists only in Emscripten builds — a web-platform concept with no
         * equivalent on the native backends.
         *
         * **Non-blocking.**
         *
         * @return The device's `WGPUDevice`, as `void*`.
         */
        void *getNativeWGPUDevice();

        /**
         * @brief Web/WebGPU only: wraps an existing `WGPUTexture` as a `Texture`.
         *
         * Typically a JavaScript `GPUTexture` imported with
         * `Module.campelloGpu.importTexture(texture)`, which returns the handle.
         * The texture must have been created on this device's `GPUDevice` (see
         * `getNativeWGPUDevice()`). Size, format, mip count, sample count and
         * usage are read from the texture itself.
         *
         * campello_gpu adds its own reference: the caller still owns theirs
         * and releases it when done (`wgpuTextureRelease()`).
         *
         * **Non-blocking.**
         *
         * @param wgpuTexture A `WGPUTexture`, as `void*`.
         * @return A new `Texture`, or `nullptr` if `wgpuTexture` is null.
         */
        std::shared_ptr<Texture> createTextureFromWGPUTexture(void *wgpuTexture);
#endif

        /**
         * @brief Creates an uninitialised GPU buffer.
         *
         * **Non-blocking.**
         *
         * @param size  Byte size of the buffer.
         * @param usage Bitfield of `BufferUsage` flags (vertex, index, uniform, etc.).
         * @return A new `Buffer`, or `nullptr` on failure.
         */
        std::shared_ptr<Buffer> createBuffer(uint64_t size, BufferUsage usage);

        /**
         * @brief Creates a GPU buffer and immediately uploads data into it.
         *
         * Equivalent to calling `createBuffer(size, usage)` followed by
         * `buffer->upload(0, size, data)`.
         *
         * **Non-blocking.**
         *
         * @param size  Byte size of the buffer.
         * @param usage Bitfield of `BufferUsage` flags.
         * @param data  Pointer to the initial data (must be at least `size` bytes).
         * @return A new `Buffer` pre-filled with `data`, or `nullptr` on failure.
         */
        std::shared_ptr<Buffer> createBuffer(uint64_t size, BufferUsage usage, void *data);

        /**
         * @brief Creates a shader module from a compiled binary.
         *
         * The binary format is platform-specific:
         * - **Metal** — compiled `.metallib` (Metal Standard Library binary).
         * - **Vulkan** — SPIR-V binary.
         *
         * **Non-blocking.**
         *
         * @param buffer Pointer to the compiled shader binary.
         * @param size   Byte length of the binary.
         * @return A new `ShaderModule`, or `nullptr` on failure.
         */
        std::shared_ptr<ShaderModule> createShaderModule(const uint8_t *buffer, uint64_t size);

        /**
         * @brief Creates a shader module from WGSL source text.
         *
         * This overload is intended for the WebGPU backend where shaders are
         * authored in WGSL. Other backends return `nullptr`.
         *
         * **Non-blocking.**
         *
         * @param wgslSource Null-terminated WGSL shader source string.
         * @return A new `ShaderModule`, or `nullptr` on failure.
         */
        std::shared_ptr<ShaderModule> createShaderModule(const char *wgslSource);

        /**
         * @brief Creates a render pipeline state object.
         *
         * Compiles and links the vertex and fragment shaders together with their
         * input layout, blend state, depth/stencil configuration, and output formats
         * into a single GPU object. Create pipelines at load time to avoid runtime
         * stalls.
         *
         * **Blocking**: may wait for the shader compiler (often milliseconds). Create pipelines at load time.
         *
         * @param descriptor Full description of the pipeline (see `RenderPipelineDescriptor`).
         * @return A new `RenderPipeline`, or `nullptr` on compilation failure.
         */
        std::shared_ptr<RenderPipeline> createRenderPipeline(const RenderPipelineDescriptor &descriptor);

        /**
         * @brief Creates a compute pipeline state object.
         *
         * **Blocking**: may wait for the shader compiler (often milliseconds). Create pipelines at load time.
         *
         * @param descriptor Full description of the pipeline (see `ComputePipelineDescriptor`).
         * @return A new `ComputePipeline`, or `nullptr` on compilation failure.
         */
        std::shared_ptr<ComputePipeline> createComputePipeline(const ComputePipelineDescriptor &descriptor);

        /**
         * @brief Creates a bind group layout.
         *
         * A layout defines the structure (slots, types, visibility) of one group of
         * shader resource bindings. It is used as a template when creating `BindGroup`
         * objects and when building pipeline layouts.
         *
         * **Non-blocking.**
         *
         * @param descriptor Description of the binding slots.
         * @return A new `BindGroupLayout`, or `nullptr` on failure.
         */
        std::shared_ptr<BindGroupLayout> createBindGroupLayout(const BindGroupLayoutDescriptor &descriptor);

        /**
         * @brief Creates a bind group from a layout and a set of concrete resources.
         *
         * **Non-blocking.**
         *
         * @param descriptor Resources to bind and the layout they conform to.
         * @param persistent When true, the bind group is allocated from a
         *   never-reset pool and freed individually when the shared_ptr is
         *   destroyed. Use this for bind groups that must outlive per-frame
         *   pool resets (e.g. cached text/image bind groups). On backends
         *   where all resources are already persistent (Metal, D3D12) this
         *   flag is a no-op.
         * @return A new `BindGroup`, or `nullptr` on failure.
         */
        std::shared_ptr<BindGroup> createBindGroup(const BindGroupDescriptor &descriptor,
                                                   bool persistent = false);

        /**
         * @brief Creates a pipeline layout.
         *
         * A pipeline layout defines the complete set of `BindGroupLayout` objects used
         * by a pipeline across all shader stages.
         *
         * **Non-blocking.**
         *
         * @param descriptor Bind group layouts that make up the pipeline layout.
         * @return A new `PipelineLayout`, or `nullptr` on failure.
         */
        std::shared_ptr<PipelineLayout> createPipelineLayout(const PipelineLayoutDescriptor &descriptor);

        /**
         * @brief Creates an immutable sampler state object.
         *
         * **Non-blocking.**
         *
         * @param descriptor Filtering, wrap, LOD, and comparison configuration.
         * @return A new `Sampler`, or `nullptr` on failure.
         */
        std::shared_ptr<Sampler> createSampler(const SamplerDescriptor &descriptor);

        /**
         * @brief Creates a query set for occlusion or timestamp queries.
         *
         * **Non-blocking.**
         *
         * @param descriptor Type and number of query slots.
         * @return A new `QuerySet`, or `nullptr` on failure.
         */
        std::shared_ptr<QuerySet> createQuerySet(const QuerySetDescriptor &descriptor);

        /**
         * @brief Creates a command encoder for recording GPU commands.
         *
         * Create one encoder per frame (or per submit). Record render/compute passes
         * and copy commands, then call `finish()` to get the `CommandBuffer` and
         * `submit()` to execute it.
         *
         * Several threads may each record with an encoder of their own at the
         * same time. What one of them draws or writes, another may use in
         * work it submits after that was submitted.
         * A device with a window of its own takes one at a time on Vulkan and
         * Direct3D 12.
         *
         * **Blocking**: may wait for the GPU to finish an earlier submit when
         * too many are still running, and for the device's own window, if it has one.
         * `tryCreateCommandEncoder()` never waits.
         *
         * @return A new `CommandEncoder`, or `nullptr` on failure.
         */
        std::shared_ptr<CommandEncoder> createCommandEncoder();

        /**
         * @brief `createCommandEncoder()` for threads that must never wait.
         *
         * **Non-blocking.**
         *
         * @return A new `CommandEncoder`, or `nullptr` if `createCommandEncoder()`
         *         would wait now (or fail): try again later.
         */
        std::shared_ptr<CommandEncoder> tryCreateCommandEncoder();

        /**
         * @brief Delivers the results of asynchronous functions that are ready.
         *
         * **Non-blocking.** `Buffer::downloadAsync()`, `Texture::downloadAsync()`,
         * `Buffer::uploadAsync()`, `Texture::uploadAsync()`
         * and `CommandBuffer::getGPUExecutionTimeAsync()` call back from here and
         * nowhere else, on the thread that calls it, on every backend. Call it
         * regularly, e.g. once per frame.
         *
         * A callback may use the device, also to start another asynchronous
         * function. Destroying the `Device` calls the callbacks still waiting
         * with a failure (`false`, or a time of 0).
         *
         * @return The number of callbacks it called.
         */
        size_t processEvents();

        // ------------------------------------------------------------------
        // Ray tracing resource creation (requires Feature::raytracing)
        // ------------------------------------------------------------------

        /**
         * @brief Creates a bottom-level acceleration structure (BLAS).
         *
         * Allocates the GPU backing memory and computes the required scratch buffer
         * sizes for the given geometry. The BVH is not built yet — call
         * `CommandEncoder::buildAccelerationStructure()` with the same descriptor and
         * a scratch buffer of at least `result->getBuildScratchSize()` bytes.
         *
         * Requires `Feature::raytracing` to be present in `getFeatures()`.
         *
         * **Non-blocking.**
         *
         * @param descriptor Geometry and build-hint configuration.
         * @return A new `AccelerationStructure` handle, or `nullptr` on failure.
         */
        std::shared_ptr<AccelerationStructure> createBottomLevelAccelerationStructure(
            const BottomLevelAccelerationStructureDescriptor &descriptor);

        /**
         * @brief Creates a top-level acceleration structure (TLAS).
         *
         * Allocates the GPU backing memory for the given instance list. The BVH is
         * not built until `CommandEncoder::buildAccelerationStructure()` is submitted.
         * All BLAS handles referenced by the instances must be fully built before
         * the TLAS build executes on the GPU.
         *
         * Requires `Feature::raytracing` to be present in `getFeatures()`.
         *
         * **Non-blocking.**
         *
         * @param descriptor Instance list and build-hint configuration.
         * @return A new `AccelerationStructure` handle, or `nullptr` on failure.
         */
        std::shared_ptr<AccelerationStructure> createTopLevelAccelerationStructure(
            const TopLevelAccelerationStructureDescriptor &descriptor);

        /**
         * @brief Creates an empty acceleration structure sized to hold `source`
         * compacted.
         *
         * `source` must have been built with
         * `AccelerationStructureBuildFlag::allowCompaction`, and that build must
         * have finished on the GPU (`source->getCompactedSize()` is non-zero).
         * Fill the result with `CommandEncoder::copyAccelerationStructure(source,
         * result)`, which compacts. The result can be updated if `source` was
         * built with `allowUpdate`.
         *
         * **Non-blocking.**
         *
         * @param source A built, compactable acceleration structure.
         * @return The compacted acceleration structure (not yet filled), or
         *         `nullptr` when the compacted size isn't known yet or allocation fails.
         */
        std::shared_ptr<AccelerationStructure> createCompactedAccelerationStructure(
            std::shared_ptr<AccelerationStructure> source);

        /**
         * @brief Creates a compiled ray tracing pipeline state object.
         *
         * Compiles and links the ray generation, miss, and hit group shaders with
         * their pipeline layout and builds the platform-specific Shader Binding Table
         * (or equivalent). Create pipelines at load time to avoid runtime stalls.
         *
         * Requires `Feature::raytracing` to be present in `getFeatures()`.
         *
         * **Blocking**: may wait for the shader compiler (often milliseconds). Create pipelines at load time.
         *
         * @param descriptor Shaders, layout, and recursion-depth configuration.
         * @return A new `RayTracingPipeline`, or `nullptr` on compilation failure.
         */
        std::shared_ptr<RayTracingPipeline> createRayTracingPipeline(
            const RayTracingPipelineDescriptor &descriptor);

        /**
         * @brief Whether this device can create a `TemporalUpscaler`.
         *
         * Metal: MetalFX's temporal scaler is available (macOS 13 / iOS 16
         * and later) and supports this GPU. Other backends: false.
         *
         * **Non-blocking.**
         */
        bool supportsTemporalUpscaler();

        /**
         * @brief The largest output / input size ratio, per axis, a
         * `TemporalUpscaler` accepts (Metal: MetalFX's, e.g. 2 or 3 by GPU;
         * 2 before macOS 14 / iOS 17). 0 where unsupported.
         *
         * **Non-blocking.**
         */
        float getTemporalUpscalerMaxScale();

        /**
         * @brief Creates a temporal upscaler (see `TemporalUpscaler`).
         *
         * **Blocking**: may wait for the shader compiler. Create it at load time.
         *
         * @return The upscaler, or `nullptr` where unsupported or the
         * descriptor's sizes / formats aren't accepted.
         */
        std::shared_ptr<TemporalUpscaler> createTemporalUpscaler(const TemporalUpscalerDescriptor &descriptor);

        /**
         * @brief Submits a completed command buffer to the GPU for execution.
         *
         * The GPU will begin executing the recorded commands asynchronously. The
         * `commandBuffer` object should be released after this call.
         *
         * **Non-blocking.**
         *
         * @param commandBuffer The command buffer obtained from `CommandEncoder::finish()`.
         */
        void submit(std::shared_ptr<CommandBuffer> commandBuffer);

        /**
         * @brief Submit a command buffer and signal a fence when GPU work completes.
         *
         * Use @p signalFence->isSignaled() or @p signalFence->wait() later to
         * know when frame resources can be reused.
         *
         * **Non-blocking.**
         *
         * @param commandBuffer The command buffer to execute.
         * @param signalFence   Fence to signal after GPU completion.
         */
        void submit(std::shared_ptr<CommandBuffer> commandBuffer,
                    std::shared_ptr<Fence> signalFence);

        /**
         * @brief Schedules a platform drawable to be presented after the next
         *        submitted command buffer completes on the GPU.
         *
         * Call this once per frame, before the final `submit()` that renders to
         * the drawable's texture.  On Metal, this calls
         * `[MTLCommandBuffer presentDrawable:]` before `commit()`, which ties
         * presentation to the GPU completion signal and to the display vsync —
         * eliminating tearing and "present before render" artefacts that occur
         * when `[drawable present]` is called separately on the CPU.
         *
         * The stored pointer is consumed by the very next `submit()` call and
         * then cleared, so it must be set again every frame.
         *
         * On Vulkan and DirectX the function is a no-op (those backends handle
         * swapchain presentation inside `submit()` already).
         *
         * **Non-blocking.**
         *
         * @param nativeDrawable  Platform drawable handle — on macOS/iOS this is
         *                        `(__bridge void*)id<CAMetalDrawable>`.
         *
         * @note Deprecated in favour of `Surface` (`createSurface()`,
         *       `Surface::schedulePresent()`), which ties a present to one
         *       command buffer. This device-wide slot is shared by every
         *       window and thread, so with several windows on separate raster
         *       threads one could present another's drawable. Kept working for
         *       single-window code.
         */
        void scheduleNextPresent(void* nativeDrawable);

        /**
         * @brief Creates a presentable surface (its own swapchain) for one
         *        native window, sharing this device's queue and resources.
         *
         * Use one surface per window for multi-window apps. See `Surface` for
         * the per-frame protocol and the native handle each backend expects.
         *
         * **Blocking**: may wait for the window system.
         *
         * @param nativeWindow Backend-specific window/layer handle.
         * @param width        Initial width in physical pixels (0 = derive
         *                     from the native window where possible).
         * @param height       Initial height in physical pixels (0 = derive
         *                     from the native window where possible).
         * @return The new surface, or `nullptr` if `nativeWindow` is null or
         *         this backend doesn't implement surfaces yet.
         */
        std::shared_ptr<Surface> createSurface(void *nativeWindow,
                                               uint32_t width  = 0,
                                               uint32_t height = 0);

        /**
         * @brief Blocks the calling thread until all previously submitted commands
         *        on this device's queue have finished executing on the GPU.
         *
         * Use this to synchronize CPU and GPU when a texture rendered by one
         * `Device` must be fully written before another `Device` (or the display
         * compositor) reads it.  For example, call this after submitting an
         * offscreen render pass and before presenting the result to the screen.
         *
         * This is a CPU-side wait: it does not stall other GPU work on unrelated
         * queues.
         * Avoid calling it every frame on a performance-critical path; prefer
         * event-based synchronization when possible.
         *
         * **Blocking**: may wait for the GPU.
         */
        void waitForIdle();

        /**
         * @brief Create a binary fence in the unsignaled state.
         *
         * **Non-blocking.**
         */
        std::shared_ptr<Fence> createFence();

        // ------------------------------------------------------------------
        // Static factory methods
        // ------------------------------------------------------------------

        /**
         * @brief Creates a device on the system's default GPU adapter.
         *
         * Convenience wrapper that selects the primary adapter automatically.
         *
         * **Blocking**: may wait for the driver or the browser.
         *
         * @param pd Platform-specific surface/window handle, or `nullptr`.
         * @return A new `Device`, or `nullptr` if no suitable adapter is found.
         */
        static std::shared_ptr<Device> createDefaultDevice(void *pd);

        /**
         * @brief Creates a device on the default GPU adapter, presenting into
         * a CoreWindow instead of an HWND.
         *
         * DirectX only; this method does not exist on other backends. For UWP
         * apps, including Xbox in Developer Mode, which have no HWND. Not for
         * the Microsoft GDK: Gaming.Desktop.x64 uses an HWND with
         * createDefaultDevice(), and console builds have no CoreWindow.
         *
         * A CoreWindow swapchain isn't resized automatically, unlike an HWND
         * one: it stays at `width`x`height` and stretches to fill the window.
         *
         * **Blocking**: may wait for the driver.
         *
         * @param coreWindow The window as an `IUnknown*`, for example
         *        `winrt::get_unknown(window)`.
         * @param width  Swapchain width in pixels.
         * @param height Swapchain height in pixels.
         * @return A new `Device`, or `nullptr` if no suitable adapter is found.
         */
        static std::shared_ptr<Device> createDefaultDeviceForCoreWindow(
            void *coreWindow, uint32_t width, uint32_t height);

        /**
         * @brief Creates a device on a specific adapter.
         *
         * **Blocking**: may wait for the driver or the browser.
         *
         * @param adapter The adapter returned by `getAdapters()`.
         * @param pd      Platform-specific surface/window handle, or `nullptr`.
         * @return A new `Device`, or `nullptr` on failure.
         */
        static std::shared_ptr<Device> createDevice(std::shared_ptr<Adapter> adapter, void *pd);

        /**
         * @brief Enumerates all available physical GPU adapters on the system.
         *
         * **Blocking**: may wait for the driver or the browser.
         *
         * @return A vector of `Adapter` objects, one per physical GPU.
         *         Empty if no supported GPUs are found.
         */
        static std::vector<std::shared_ptr<Adapter>> getAdapters();

        /**
         * @brief Returns the campello_gpu library version string.
         *
         * **Non-blocking.**
         *
         * @return Version string in `MAJOR.MINOR.PATCH` format (e.g. `"0.3.1"`).
         */
        static std::string getEngineVersion();

        /**
         * @brief Returns a TextureView wrapping the current swapchain back buffer.
         *
         * Only valid when the device was created with a window handle (`pd != nullptr`).
         * Call this once per frame before beginning a render pass that targets the
         * swapchain. The view is valid until the next `submit()` call.
         *
         * **Blocking**: may wait for the display.
         *
         * @return A `TextureView` for the current back buffer, or `nullptr` if no
         *         swapchain is present.
         *
         * @note Deprecated in favour of `Surface::acquireNextTexture()`: a
         *       device has at most one built-in swapchain, while a device can
         *       have any number of surfaces (one per window). Kept working for
         *       single-window code.
         */
        std::shared_ptr<TextureView> getSwapchainTextureView();

        /**
         * @brief Returns the pixel format this device's swapchain was actually
         *        created with.
         *
         * Not every backend/surface combination supports every format —
         * Metal always uses BGRA8, but a given Vulkan surface may only
         * expose RGBA8 (no BGRA8 variant at all), and the device silently
         * falls back accordingly at swapchain-creation time. Callers that
         * create their own textures meant to be render-pass-compatible
         * with this device's swapchain pipelines (e.g. offscreen
         * composite targets) must use this format rather than assuming
         * BGRA8 — a mismatched format there is legal separately but makes
         * every pipeline built against the swapchain format incompatible
         * with a render pass targeting the mismatched texture.
         *
         * **Non-blocking.**
         *
         * @return The swapchain's pixel format, or `PixelFormat::invalid`
         *         if this device has no swapchain (headless/offscreen-only).
         */
        PixelFormat getSwapchainPixelFormat() const noexcept;
    };

    /**
     * @brief Free-function alias for `Device::getEngineVersion()`.
     * @return Library version string in `MAJOR.MINOR.PATCH` format.
     */
    std::string getVersion();

}
