#pragma once

#include <algorithm>
#include <cstdint>
#include <vector>
#include <campello_gpu/constants/pixel_format.hpp>

namespace systems::leal::campello_gpu::detail {

    /// One mip level, tightly packed: what Texture::upload() takes on every
    /// backend. Compressed formats come in whole blocks, also where the mip
    /// is smaller than one.
    struct MipLayout {
        uint32_t width, height, depth;    // texels
        uint32_t blockWidth, blockHeight; // texels per block; 1x1 if uncompressed
        uint32_t blockRows;
        uint64_t bytesPerRow, bytesPerSlice, bytes;
    };

    /// `depth`: 1 unless the texture is 3D.
    inline MipLayout mipLayout(PixelFormat format, uint32_t width, uint32_t height, uint32_t depth, uint32_t mip) {
        const auto block = isCompressedFormat(format) ? getPixelFormatBlockDimensions(format)
                                                      : PixelFormatBlockDimensions{1, 1};
        MipLayout m{};
        m.width         = std::max(1u, width >> mip);
        m.height        = std::max(1u, height >> mip);
        m.depth         = std::max(1u, depth >> mip);
        m.blockWidth    = block.width;
        m.blockHeight   = block.height;
        m.blockRows     = (m.height + block.height - 1) / block.height;
        m.bytesPerRow   = uint64_t((m.width + block.width - 1) / block.width) * getPixelFormatBlockBytes(format);
        m.bytesPerSlice = m.bytesPerRow * m.blockRows;
        m.bytes         = m.bytesPerSlice * m.depth;
        return m;
    }

    /// The mips `length` bytes hold, one after the other from mip 0.
    inline std::vector<MipLayout> mipsIn(uint64_t length, PixelFormat format, uint32_t width, uint32_t height,
                                         uint32_t depth, uint32_t mipLevels) {
        std::vector<MipLayout> mips;
        for (uint32_t mip = 0; mip < mipLevels; ++mip) {
            const MipLayout m = mipLayout(format, width, height, depth, mip);
            if (m.bytes == 0 || m.bytes > length) break;
            length -= m.bytes;
            mips.push_back(m);
        }
        return mips;
    }

} // namespace systems::leal::campello_gpu::detail
