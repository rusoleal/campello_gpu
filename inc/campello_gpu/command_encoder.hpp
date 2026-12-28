#pragma once

#include <memory>
#include <campello_gpu/descriptors/begin_render_pass_descriptor.hpp>
#include <campello_gpu/descriptors/bottom_level_acceleration_structure_descriptor.hpp>
#include <campello_gpu/descriptors/top_level_acceleration_structure_descriptor.hpp>
#include <campello_gpu/render_pass_encoder.hpp>
#include <campello_gpu/compute_pass_encoder.hpp>
#include <campello_gpu/ray_tracing_pass_encoder.hpp>
#include <campello_gpu/acceleration_structure.hpp>
#include <campello_gpu/command_buffer.hpp>
#include <campello_gpu/buffer.hpp>
#include <campello_gpu/texture.hpp>
#include <campello_gpu/query_set.hpp>
#include <campello_gpu/temporal_upscaler.hpp>
#include <campello_gpu/types/offset_3d.hpp>
#include <campello_gpu/types/extent_3d.hpp>
#include <campello_gpu/external_image.hpp>

namespace systems::leal::campello_gpu
{
    class Device;

    /**
     * @brief Records a sequence of GPU commands for later submission.
     *
     * A `CommandEncoder` is the primary object for building GPU work. Commands are
     * recorded into it — render passes, compute passes, buffer copies, clears — and
     * then finalized into a `CommandBuffer` via `finish()`. That buffer is submitted
     * to the GPU with `Device::submit()`.
     *
     * Obtain a `CommandEncoder` from `Device::createCommandEncoder()`. A single encoder
     * records commands for one `CommandBuffer`; create a new one each frame.
     *
     * **Typical frame loop:**
     * @code
     * auto encoder    = device->createCommandEncoder();
     *
     * auto renderPass = encoder->beginRenderPass(rpDesc);
     * renderPass->setPipeline(pipeline);
     * renderPass->setVertexBuffer(0, vertexBuffer, 0);
     * renderPass->draw(3, 1, 0, 0);
     * renderPass->end();
     *
     * auto cmdBuffer = encoder->finish();
     * device->submit(cmdBuffer);
     * @endcode
     */
    class CommandEncoder
    {
        friend class Device;
        void *native;
        void *device = nullptr;  // the backend's device data (Metal only)

        CommandEncoder(void *pd);
    public:

        ~CommandEncoder();

        /**
         * @brief Begins a compute pass and returns an encoder for it.
         *
         * All compute dispatches must happen inside a compute pass. Only one pass
         * (render or compute) may be active on an encoder at a time.
         *
         * **Non-blocking.**
         *
         * @return A `ComputePassEncoder` for recording compute commands.
         */
        std::shared_ptr<ComputePassEncoder> beginComputePass();

        /**
         * @brief Begins a render pass and returns an encoder for it.
         *
         * The `descriptor` specifies the color and depth/stencil attachments, their
         * load/store actions, and clear values. Only one pass may be active at a time.
         *
         * **Non-blocking**, except when an attachment has no view (the device's own
         * window): then **blocking**, it waits for the display. A `Surface`'s wait
         * is in `Surface::acquireNextTexture()`.
         *
         * @param descriptor Configuration for the render pass attachments.
         * @return A `RenderPassEncoder` for recording draw commands.
         */
        std::shared_ptr<RenderPassEncoder> beginRenderPass(const BeginRenderPassDescriptor &descriptor);

        /**
         * @brief Fills a region of a buffer with zeros.
         *
         * **Non-blocking.**
         *
         * @param buffer The target buffer.
         * @param offset Byte offset within the buffer at which to start clearing.
         * @param size   Number of bytes to clear.
         */
        void clearBuffer(std::shared_ptr<Buffer> buffer, uint64_t offset, uint64_t size);

        /**
         * @brief Copies a region of bytes from one buffer to another.
         *
         * **Non-blocking.**
         *
         * @param source             Source buffer.
         * @param sourceOffset       Byte offset within the source.
         * @param destination        Destination buffer.
         * @param destinationOffset  Byte offset within the destination.
         * @param size               Number of bytes to copy.
         */
        void copyBufferToBuffer(std::shared_ptr<Buffer> source, uint64_t sourceOffset,
                                std::shared_ptr<Buffer> destination, uint64_t destinationOffset,
                                uint64_t size);

        /**
         * @brief Copies data from a buffer into a texture subresource.
         *
         * The buffer must have been created with `BufferUsage::copySrc`.
         * The texture must have been created with `TextureUsage::copyDst`.
         *
         * **Non-blocking.**
         *
         * @param source            Source buffer.
         * @param sourceOffset      Byte offset within the buffer to the first texel.
         * @param bytesPerRow       Bytes per row in the source buffer (row pitch).
         *                          Pass 0 for tightly-packed data.
         * @param destination       Destination texture.
         * @param mipLevel          Mip level of the destination to write into.
         * @param arrayLayer        Array layer (for array textures) or depth slice (for 3D) to write into.
         */
        void copyBufferToTexture(
            std::shared_ptr<Buffer>  source,
            uint64_t                 sourceOffset,
            uint64_t                 bytesPerRow,
            std::shared_ptr<Texture> destination,
            uint32_t                 mipLevel,
            uint32_t                 arrayLayer);

        /**
         * @brief Copies a rectangle from a buffer into part of a texture
         * subresource; the rest of the texture keeps its contents.
         *
         * For updating a small changed region of a large texture every frame
         * (a painting canvas): a whole-texture copy moves every texel.
         * Uncompressed formats only.
         *
         * The source layout needs only texel alignment, except on WebGPU,
         * which needs `bytesPerRow` aligned to 256. (D3D12 copies need rows
         * 256 bytes apart from an offset of a multiple of 512: other layouts
         * go through a staging buffer there, a copy per row.)
         *
         * **Non-blocking.**
         *
         * @param source            Source buffer (`BufferUsage::copySrc`).
         * @param sourceOffset      Byte offset of the rectangle's first texel in the buffer.
         * @param bytesPerRow       Row pitch of the source buffer, in bytes (not 0).
         * @param destination       Destination texture (`TextureUsage::copyDst`).
         * @param mipLevel          Mip level to write into.
         * @param arrayLayer        Array layer or depth slice to write into.
         * @param x, y              Top-left texel of the destination rectangle.
         * @param width, height     Size of the rectangle, in texels.
         */
        void copyBufferToTextureRegion(
            std::shared_ptr<Buffer>  source,
            uint64_t                 sourceOffset,
            uint64_t                 bytesPerRow,
            std::shared_ptr<Texture> destination,
            uint32_t                 mipLevel,
            uint32_t                 arrayLayer,
            uint32_t                 x,
            uint32_t                 y,
            uint32_t                 width,
            uint32_t                 height);

        /**
         * @brief Copies texture data into a buffer.
         *
         * Copies the contents of a texture subresource into a buffer. This is
         * typically used for readback (GPU → CPU) operations. After the copy,
         * the destination buffer can be mapped and its contents read on the CPU.
         *
         * The buffer must have been created with `BufferUsage::copyDst` usage.
         * The texture must have been created with `TextureUsage::copySrc` usage.
         *
         * **Non-blocking.**
         *
         * @param source        Source texture to copy from.
         * @param mipLevel      Mip level of the texture to copy.
         * @param arrayLayer    Array layer (for array textures) or depth slice (for 3D) to copy.
         * @param destination   Destination buffer.
         * @param destinationOffset Byte offset within the destination buffer.
         * @param bytesPerRow   Number of bytes per row in the destination buffer
         *                      (row pitch), at least the row's own size. Rows
         *                      are laid out this far apart on every backend.
         *                      Use a multiple of 256: WebGPU requires it, and
         *                      Direct3D 12 copies other pitches through a
         *                      staging buffer, a row at a time.
         */
        void copyTextureToBuffer(
            std::shared_ptr<Texture> source,
            uint32_t mipLevel,
            uint32_t arrayLayer,
            std::shared_ptr<Buffer> destination,
            uint64_t destinationOffset,
            uint64_t bytesPerRow);

        /**
         * @brief Copies a region of one texture into another.
         *
         * Both textures must be the same pixel format. The source must have been
         * created with `TextureUsage::copySrc` (or be a render-target texture that
         * supports blit reads on the platform), and the destination must have
         * `TextureUsage::copyDst`.
         *
         * **Non-blocking.**
         *
         * @param source             Source texture.
         * @param srcMipLevel        Mip level of the source to copy from.
         * @param sourceOffset       Offset within the source texture (in pixels).
         * @param destination        Destination texture.
         * @param dstMipLevel        Mip level of the destination to copy into.
         * @param destinationOffset  Offset within the destination texture (in pixels).
         * @param extent             Size of the region to copy (in pixels).
         */
        void copyTextureToTexture(
            std::shared_ptr<Texture> source,
            uint32_t srcMipLevel,
            const Offset3D& sourceOffset,
            std::shared_ptr<Texture> destination,
            uint32_t dstMipLevel,
            const Offset3D& destinationOffset,
            const Extent3D& extent);

        /**
         * @brief Generates mipmaps for a texture starting from mip level 0.
         *
         * Computes the full mip chain by downsampling from mip 0 into all
         * subsequent mip levels. The texture must have been created with
         * mipLevels > 1. Every layer of an array or cube texture (each face)
         * gets its own chain.
         *
         * On Metal this uses the native blit encoder. On Vulkan this uses
         * vkCmdBlitImage with linear filtering. On D3D12 and WebGPU it
         * renders each mip from the one above, so the texture also needs
         * TextureUsage::renderTarget there (and a filterable colour format);
         * without it this returns false and leaves the mips as they were.
         *
         * **Non-blocking.**
         *
         * @param texture The texture to generate mipmaps for.
         */
        bool generateMipmaps(std::shared_ptr<Texture> texture);

        /**
         * @brief Finalizes command recording and returns the completed command buffer.
         *
         * After calling `finish()` the encoder must not be used again. The returned
         * `CommandBuffer` is ready to be submitted with `Device::submit()`.
         *
         * **Non-blocking.**
         *
         * @return A `CommandBuffer` containing all recorded commands.
         */
        std::shared_ptr<CommandBuffer> finish();

        /**
         * @brief Copies query results from a `QuerySet` into a `Buffer`.
         *
         * Resolves `queryCount` query slots starting at `firstQuery` from `querySet`
         * into `destination` at `destinationOffset`. The resolved data is 8 bytes
         * (uint64) per query slot.
         *
         * **Non-blocking.**
         *
         * @param querySet            The query set to read from.
         * @param firstQuery          Index of the first query slot to resolve.
         * @param queryCount          Number of query slots to resolve.
         * @param destination         Buffer that receives the resolved values.
         * @param destinationOffset   Byte offset within the destination buffer.
         */
        void resolveQuerySet(std::shared_ptr<QuerySet> querySet, uint32_t firstQuery,
                             uint32_t queryCount, std::shared_ptr<Buffer> destination,
                             uint64_t destinationOffset);

        /**
         * @brief Records a GPU timestamp into a `QuerySet` slot.
         *
         * The GPU writes its current clock value into slot `queryIndex` of `querySet`
         * when this command executes. Resolve the value to a buffer later with
         * `resolveQuerySet()`.
         *
         * **Non-blocking.**
         *
         * @param querySet   The query set that receives the timestamp.
         * @param queryIndex Index of the slot to write into.
         */
        void writeTimestamp(std::shared_ptr<QuerySet> querySet, uint32_t queryIndex);

        // ------------------------------------------------------------------
        // Ray tracing commands (requires Feature::raytracing)
        // ------------------------------------------------------------------

        /**
         * @brief Begins a ray tracing pass and returns an encoder for it.
         *
         * All `traceRays()` dispatches must happen inside a ray tracing pass. Only
         * one pass (render, compute, or ray tracing) may be active at a time.
         *
         * Requires `Feature::raytracing` on the device.
         *
         * **Non-blocking.**
         *
         * @return A `RayTracingPassEncoder` for recording ray dispatch commands.
         */
        std::shared_ptr<RayTracingPassEncoder> beginRayTracingPass();

        /**
         * @brief Records a bottom-level acceleration structure build.
         *
         * The GPU builds (or rebuilds) the BVH for `dst` using the geometry described
         * in `descriptor` and the provided scratch buffer. `dst` must have been created
         * with `Device::createBottomLevelAccelerationStructure(descriptor)` using the
         * same descriptor. `scratchBuffer` must be at least
         * `dst->getBuildScratchSize()` bytes with `BufferUsage::storage`.
         *
         * **Non-blocking.**
         *
         * @param dst          The acceleration structure to build into.
         * @param descriptor   Geometry and build-flag configuration (must match creation).
         * @param scratchBuffer Temporary GPU scratch space for the builder.
         */
        void buildAccelerationStructure(
            std::shared_ptr<AccelerationStructure> dst,
            const BottomLevelAccelerationStructureDescriptor &descriptor,
            std::shared_ptr<Buffer> scratchBuffer);

        /**
         * @brief Records a top-level acceleration structure build.
         *
         * Builds the instance BVH for `dst`. All BLAS handles in `descriptor.instances`
         * must be fully built before this command executes on the GPU.
         * `scratchBuffer` must be at least `dst->getBuildScratchSize()` bytes with
         * `BufferUsage::storage`.
         *
         * **Non-blocking.**
         *
         * @param dst          The acceleration structure to build into.
         * @param descriptor   Instance list and build-flag configuration (must match creation).
         * @param scratchBuffer Temporary GPU scratch space for the builder.
         */
        void buildAccelerationStructure(
            std::shared_ptr<AccelerationStructure> dst,
            const TopLevelAccelerationStructureDescriptor &descriptor,
            std::shared_ptr<Buffer> scratchBuffer);

        /**
         * @brief Records an incremental acceleration structure update.
         *
         * Updates `dst` from `src` without a full rebuild. Both structures must have
         * been created with `AccelerationStructureBuildFlag::allowUpdate`.
         * `scratchBuffer` must be at least `dst->getUpdateScratchSize()` bytes.
         *
         * **Non-blocking.**
         *
         * @param src          Source structure (previous frame's AS).
         * @param dst          Destination structure to update in place.
         * @param scratchBuffer Temporary GPU scratch space for the update.
         */
        void updateAccelerationStructure(
            std::shared_ptr<AccelerationStructure> src,
            std::shared_ptr<AccelerationStructure> dst,
            std::shared_ptr<Buffer> scratchBuffer);

        /**
         * @brief Records a temporal upscale (see `TemporalUpscaler`): the
         * inputs' frame, depth and motion into the output, at the point
         * of the command buffer it's recorded (no pass may be open).
         * Does nothing where temporal upscaling is unsupported.
         *
         * **Non-blocking.**
         */
        void encodeTemporalUpscale(std::shared_ptr<TemporalUpscaler> upscaler, const TemporalUpscaleInputs &inputs);

        /**
         * @brief Records an acceleration structure copy: a compaction or a clone.
         *
         * When `dst` was created by `Device::createCompactedAccelerationStructure(src)`,
         * this is a compacting copy (see `AccelerationStructure::getCompactedSize()`).
         * Otherwise it clones `src` into `dst`, which must have been created with
         * the same descriptor.
         *
         * **Non-blocking.**
         *
         * @param src Source acceleration structure (built).
         * @param dst Destination acceleration structure.
         */
        void copyAccelerationStructure(
            std::shared_ptr<AccelerationStructure> src,
            std::shared_ptr<AccelerationStructure> dst);

        /**
         * @brief Records a draw of a platform image (video or camera frame)
         * into `target`, without a CPU copy, converting YUV to RGB.
         *
         * Recorded at this point of the command buffer (no pass may be open);
         * commands recorded after it see the new contents of `target`. The
         * whole target is written. The caller may release the image right
         * after this returns: the backend keeps its own reference until the
         * command buffer completes. On the web the browser's copy of the
         * image runs immediately, before this command buffer is submitted.
         *
         * **Non-blocking.**
         *
         * @param source  The image; see `ExternalImage` and
         *                `Device::supportsExternalImage()`.
         * @param target  A 2D texture with `TextureUsage::renderTarget`, in an
         *                8-bit RGBA/BGRA format (`_srgb` formats receive the
         *                same bytes as the plain ones).
         * @param options uv transform (crop, rotation, mirroring).
         * @return false when unsupported or on failure (logged); nothing is
         *         recorded then.
         */
        bool copyExternalImageToTexture(const ExternalImage &source, std::shared_ptr<Texture> target,
                                        const ExternalImageCopyOptions &options = {});
    };

}
