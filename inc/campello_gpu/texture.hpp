#pragma once

#include <memory>

#include <stdint.h>
#include <functional>
#include <campello_gpu/constants/pixel_format.hpp>
#include <campello_gpu/constants/texture_usage.hpp>
#include <campello_gpu/constants/texture_type.hpp>
#include <campello_gpu/constants/aspect.hpp>
#include <campello_gpu/texture_view.hpp>

namespace systems::leal::campello_gpu
{
    class Device;

    /**
     * @brief A GPU texture resource (1D, 2D, or 3D image).
     *
     * Textures store image data on the GPU. Their format, dimensions, mip-level count,
     * sample count, and allowed usages are fixed at creation time.
     *
     * Textures are created exclusively by `Device::createTexture()`. To use a texture as
     * a render-pass attachment or shader input, obtain a `TextureView` via `createView()`.
     *
     * @code
     * auto tex = device->createTexture(
     *     TextureType::tt2d, PixelFormat::rgba8unorm,
     *     512, 512, 1, 1, 1,
     *     TextureUsage::textureBinding | TextureUsage::copyDst);
     *
     * tex->upload(0, dataBytes, pixelData);
     * auto view = tex->createView(PixelFormat::rgba8unorm);
     * @endcode
     */
    class Texture : public std::enable_shared_from_this<Texture>
    {
    private:
        friend class Device;
        friend class RenderPassEncoder;
        friend class ComputePassEncoder;
        friend class RayTracingPassEncoder;
        friend class CommandEncoder;
        void *native;

        Texture(void *pd);

    public:
        ~Texture();

        /**
         * @brief Creates a `TextureView` that exposes (part of) this texture to the pipeline.
         *
         * A view is required wherever a texture is bound — render-pass color/depth
         * attachments, shader `texture2d` bindings, etc.
         *
         * **Non-blocking.**
         *
         * @param format         Pixel format of the view. Pass the texture's own format
         *                       unless you need a reinterpretation.
         * @param arrayLayerCount Number of array layers to include. Pass -1 (default) to
         *                       include all remaining layers starting from `baseArrayLayer`.
         * @param aspect         Which aspect(s) to include (color, depth, stencil, or all).
         * @param baseArrayLayer First array layer visible through this view.
         * @param baseMipLevel   Most-detailed mip level visible through this view.
         * @param dimension      Logical dimensionality of the view (default: `tt2d`).
         *                       Use `ttCube` for cubemaps (requires the underlying 2D texture
         *                       to have `depthOrArrayLayers == 6` and `width == height`).
         *                       Use `ttCubeArray` for cubemap arrays (requires `depthOrArrayLayers`
         *                       to be a multiple of 6).
         * @param mipLevelCount  Number of mip levels to include. Pass -1 (default) to include
         *                       all remaining levels starting from `baseMipLevel` — the right
         *                       choice for a view that will be *sampled* (e.g. a material
         *                       texture read with implicit/explicit LOD across its mip chain).
         *                       Pass exactly 1 for a view that will be used as a render-pass
         *                       color/depth attachment: attachment views are required to have
         *                       a single mip level (and, on Vulkan, the correct
         *                       baseArrayLayer/baseMipLevel here is what lets
         *                       CommandEncoder::beginRenderPass() and RenderPassEncoder::end()
         *                       transition the *actual* targeted subresource instead of always
         *                       subresource (mip 0, layer 0) — passing the texture's full
         *                       remaining-levels default for a non-(0,0) attachment view left
         *                       every other subresource's image layout untransitioned, which
         *                       read back as GPU-cache-incoherent garbage on affected drivers.
         * @return A new `TextureView` on success, or `nullptr` on failure.
         */
        std::shared_ptr<TextureView> createView(
            PixelFormat format,
            uint32_t    arrayLayerCount = -1,
            Aspect      aspect          = Aspect::all,
            uint32_t    baseArrayLayer  = 0,
            uint32_t    baseMipLevel    = 0,
            TextureType dimension       = TextureType::tt2d,
            uint32_t    mipLevelCount   = -1);

        /**
         * @brief Uploads CPU pixel data into the texture.
         *
         * `data` holds mip level 0, optionally followed by the next mip levels,
         * tightly packed; every level that fits in `length` is written. Array
         * layers and cube faces other than the first have
         * `upload(mipLevel, arrayLayer, data, length)`.
         *
         * `data` can be reused as soon as this returns. The GPU copies later;
         * work submitted after this call sees the new pixels. Uploads go to the
         * GPU together, ahead of the next `Device::submit()`,
         * `Device::processEvents()` or download, so many small ones are cheap.
         *
         * **Non-blocking.**
         *
         * @param offset Pass 0.
         * @param length Number of bytes to write.
         * @param data   Pointer to the source pixel data.
         * @return `true` on success, `false` otherwise, also when `length` is
         *         less than mip level 0.
         */
        bool upload(uint64_t offset, uint64_t length, void *data);

        /**
         * @brief Uploads CPU pixel data into one mip level of one array layer.
         *
         * Like `upload()` above, for a single subresource: a mip level that
         * arrives later than the others, or a cube face. The other
         * subresources keep their contents.
         *
         * **Non-blocking.**
         *
         * @param mipLevel   Mip level to write.
         * @param arrayLayer Array layer or cube face to write; 0 for 3D textures,
         *                   whose mip level is written with all its slices.
         * @param data       The whole mip level, tightly packed (whole blocks for
         *                   compressed formats).
         * @param length     Number of bytes in `data`, at least the mip level's size.
         * @return `true` on success, `false` otherwise.
         */
        bool upload(uint32_t mipLevel, uint32_t arrayLayer, const void *data, uint64_t length);

        /**
         * @brief Uploads one mip level of one array layer in the background.
         *
         * Like `upload()`, for data that no frame is waiting for: streaming. On a
         * discrete GPU the copy runs on its copy queue, beside the rendering,
         * and `callback` says when it has arrived; elsewhere this is `upload()`,
         * and the callback comes with the next `Device::processEvents()`. It
         * runs there and nowhere else, on every backend.
         *
         * From this call until the callback, no command may use this mip level
         * and layer, nor may the GPU still be using it (a mip level no view
         * includes yet, or a new texture); the others stay usable, but don't
         * upload a mip chain or generate mipmaps meanwhile. `data` can be reused
         * as soon as this returns; the texture may be dropped.
         *
         * **Non-blocking.**
         *
         * @param mipLevel   Mip level to write.
         * @param arrayLayer Array layer or cube face to write; 0 for 3D textures.
         * @param data       The whole mip level, tightly packed.
         * @param length     Number of bytes in `data`.
         * @param callback   Invoked with `true` once commands may use it, `false` on failure.
         */
        void uploadAsync(uint32_t mipLevel, uint32_t arrayLayer, const void *data, uint64_t length,
                         std::function<void(bool)> callback);

        /**
         * @brief Downloads texture pixel data to CPU memory.
         *
         * This is a convenience method that copies texture data to a temporary buffer,
         * submits the command, waits for completion, and copies the data to CPU memory.
         * For more control over the copy process (e.g., async readback), use
         * `CommandEncoder::copyTextureToBuffer()` directly.
         *
         * **Blocking**: may wait for the GPU to finish the work before it.
         * `downloadAsync()` doesn't wait.
         *
         * @param mipLevel   Mip level to download.
         * @param arrayLayer Array layer (for array textures) or depth slice (for 3D) to download.
         * @param data       Pointer to the destination CPU memory.
         * @param length     Number of bytes to read (must match the texture subresource size).
         * @return `true` on success, `false` otherwise.
         */
        bool download(uint32_t mipLevel, uint32_t arrayLayer, void *data, uint64_t length);

        /**
         * @brief Downloads texture pixel data to CPU memory, with a callback.
         *
         * The pixels are what the texture holds after everything submitted
         * before this call. `callback` runs in `Device::processEvents()`, and
         * nowhere else, on every backend. `data` must stay valid until then;
         * the texture may be dropped.
         *
         * To read many frames back (video, streaming), record
         * `CommandEncoder::copyTextureToBuffer()` into a `BufferUsage::mapRead`
         * buffer in the same submission as the drawing, and call
         * `Buffer::downloadAsync()` on that buffer: it saves a copy.
         *
         * **Non-blocking.**
         *
         * @param mipLevel   Mip level to download.
         * @param arrayLayer Array layer (for array textures) or depth slice (for 3D) to download.
         * @param data       Pointer to the destination CPU memory.
         * @param length     Number of bytes to read.
         * @param callback   Invoked with `true` on success, `false` on failure.
         */
        void downloadAsync(uint32_t mipLevel, uint32_t arrayLayer, void *data, uint64_t length,
                           std::function<void(bool)> callback);

        /** @brief Returns the number of depth slices or array layers. **Non-blocking.** */
        uint32_t    getDepthOrarrayLayers();
        /** @brief Returns the dimensionality of the texture (1D, 2D, or 3D). **Non-blocking.** */
        TextureType getDimension();
        /** @brief Returns the pixel format of the texture. **Non-blocking.** */
        PixelFormat getFormat();

        /**
         * @brief The native texture, for interop (see the "Native handles"
         * section of `Device`). Borrowed: valid while this `Texture` lives.
         *
         * A `uint64_t`, not a pointer, because a `VkImage` is a 64-bit
         * integer on 32-bit platforms. Pointers convert with
         * `reinterpret_cast<T*>(static_cast<uintptr_t>(handle))`.
         *
         * | Backend | Type |
         * |---|---|
         * | Metal | `MTL::Texture*` (metal-cpp; `id<MTLTexture>` via `(__bridge id<MTLTexture>)`) |
         * | Vulkan | `VkImage` |
         * | Direct3D 12 | `ID3D12Resource*` |
         * | WebGPU | `WGPUTexture` |
         *
         * **Non-blocking.**
         */
        uint64_t getNativeHandle();
        /** @brief Returns the width of the texture in texels. **Non-blocking.** */
        uint32_t    getWidth();
        /** @brief Returns the height of the texture in texels. **Non-blocking.** */
        uint32_t    getHeight();
        /** @brief Returns the number of mip-map levels. **Non-blocking.** */
        uint32_t    getMipLevelCount();
        /** @brief Returns the MSAA sample count (1 = no multisampling). **Non-blocking.** */
        uint32_t    getSampleCount();
        /** @brief Returns the usage flags the texture was created with. **Non-blocking.** */
        TextureUsage getUsage();
    };
}
