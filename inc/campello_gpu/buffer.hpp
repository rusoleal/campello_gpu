#pragma once

#include <stdint.h>
#include <functional>
#include <memory>

namespace systems::leal::campello_gpu
{
    class Device;

    /**
     * @brief A GPU-side memory buffer.
     *
     * Buffers hold raw data on the GPU — vertex data, index data, uniform constants,
     * storage data, etc. The intended usage is declared at creation time via `BufferUsage`
     * and cannot be changed afterwards.
     *
     * Buffers are created exclusively by `Device::createBuffer()`.
     *
     * @code
     * // Vertex buffer pre-filled with data
     * float vertices[] = { 0.f, 0.5f,  -0.5f, -0.5f,  0.5f, -0.5f };
     * auto vb = device->createBuffer(sizeof(vertices), BufferUsage::vertex, vertices);
     *
     * // Uniform buffer, filled later via upload()
     * auto ub = device->createBuffer(sizeof(Uniforms), BufferUsage::uniform);
     * ub->upload(0, sizeof(Uniforms), &uniforms);
     * @endcode
     */
    class Buffer : public std::enable_shared_from_this<Buffer>
    {
        friend class Device;
        friend class CommandEncoder;
        friend class RenderPassEncoder;
        friend class ComputePassEncoder;
        friend class RayTracingPassEncoder;
        friend class Texture;
        void *native;

        Buffer(void *pd);

    public:
        /**
         * @brief Returns the size of this buffer in bytes.
         *
         * **Non-blocking.**
         *
         * @return Allocated byte length of the buffer.
         */
        uint64_t getLength();

        /**
         * @brief Uploads CPU data into the buffer.
         *
         * Writes `length` bytes from `data` into the buffer starting at `offset`.
         *
         * Later submissions see the new data. Earlier ones that haven't finished
         * may see either: where the buffer is CPU-visible memory, the write
         * happens at once. Write to another buffer to keep what they read.
         *
         * **Non-blocking.**
         *
         * @param offset  Byte offset within the buffer at which to begin writing.
         * @param length  Number of bytes to write.
         * @param data    Pointer to the source data.
         * @return `true` on success, `false` if the range is outside the buffer or
         *         there is no memory left for the data on its way to the GPU.
         */
        bool upload(uint64_t offset, uint64_t length, void *data);

        /**
         * @brief Uploads CPU data into the buffer in the background.
         *
         * Like `upload()`, for data that no frame is waiting for: streaming. On a
         * discrete GPU the copy runs on its copy queue, beside the rendering,
         * and `callback` says when it has arrived; elsewhere this is `upload()`,
         * and the callback comes with the next `Device::processEvents()`. It
         * runs there and nowhere else, on every backend.
         *
         * From this call until the callback, no command may use these bytes of
         * the buffer, nor may the GPU still be using them. `data` can be reused
         * as soon as this returns; the buffer may be dropped.
         *
         * **Non-blocking.**
         *
         * @param offset   Byte offset within the buffer at which to begin writing.
         * @param length   Number of bytes to write.
         * @param data     Pointer to the source data.
         * @param callback Invoked with `true` once commands may use it, `false` on failure.
         */
        void uploadAsync(uint64_t offset, uint64_t length, const void *data, std::function<void(bool)> callback);

        /**
         * @brief Downloads GPU buffer data to CPU memory.
         *
         * Copies `length` bytes from the GPU buffer starting at `offset` into the
         * provided CPU memory pointer, as they are after everything submitted
         * before this call: no fence is needed.
         *
         * For textures, use `CommandEncoder::copyTextureToBuffer()` first to copy
         * texture data into a buffer, then call `download()` on that buffer.
         *
         * **Blocking**: may wait for the GPU to finish the work before it.
         * `downloadAsync()` doesn't wait.
         *
         * @param offset  Byte offset within the buffer at which to begin reading.
         * @param length  Number of bytes to read.
         * @param data    Pointer to the destination CPU memory (must be at least `length` bytes).
         * @return `true` on success, `false` if the read could not be completed.
         */
        bool download(uint64_t offset, uint64_t length, void *data);

        /**
         * @brief Asynchronously downloads GPU buffer data to CPU memory.
         *
         * The bytes are what the buffer holds after everything submitted before
         * this call. `callback` runs in `Device::processEvents()`, and nowhere
         * else, on every backend. `data` must stay valid until then; the buffer
         * may be dropped.
         *
         * **Non-blocking.**
         *
         * @param offset   Byte offset within the buffer at which to begin reading.
         * @param length   Number of bytes to read.
         * @param data     Pointer to the destination CPU memory (must be at least `length` bytes).
         * @param callback Invoked with `true` on success, `false` on failure.
         */
        void downloadAsync(uint64_t offset, uint64_t length, void *data,
                           std::function<void(bool)> callback);

        ~Buffer();
    };

}
