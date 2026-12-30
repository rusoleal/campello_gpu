#pragma once

#include <atomic>
#include <memory>
#include <vulkan/vulkan.h>
#include <campello_gpu/buffer.hpp>
#include <campello_gpu/constants/pixel_format.hpp>
#include <campello_gpu/constants/texture_usage.hpp>
#include <campello_gpu/constants/texture_type.hpp>

namespace systems::leal::campello_gpu {

    struct DeviceData;  // Forward declaration

    struct TextureHandle {
        VkDevice               device;
        VkPhysicalDevice       physicalDevice;
        /// Bytes of layer 0's whole mip chain: what Texture::upload() accepts.
        /// 0 for imported textures, which have no CPU path.
        uint64_t               uploadSize = 0;
        VkImage                image;
        VkDeviceMemory         imageMemory;
        VkImageView            defaultView; ///< Default view created at creation time (destroyed with texture).
        /// Tracked layout for barrier transitions. Atomic: sampled by one
        /// thread's recording while another's draws other textures or uploads.
        std::atomic<VkImageLayout> currentLayout;
        /// Transfers' serial of the last upload(), for uploadAsync().
        std::atomic<uint64_t>  lastUpload{0};
        uint32_t               width;
        uint32_t               height;
        uint32_t               depth;
        uint32_t               arrayLayers;
        uint32_t               mipLevels;
        uint32_t               samples;
        PixelFormat            pixelFormat;
        TextureUsage           usage;
        TextureType            textureType;
        uint64_t               allocatedSize;  // Actual GPU memory allocated
        DeviceData*            deviceData;     // For metrics tracking on destruction
        // What an imageless framebuffer's attachment info must match exactly
        // (see DeviceData::imagelessFramebufferCache). formatListed is set
        // only by Device::createTexture() when imageless framebuffers are on:
        // the image then carries a VkImageFormatListCreateInfo naming vkFormat.
        // Imported images (AHardwareBuffer, dma-buf) leave it false and take
        // the transient framebuffer path.
        VkFormat               vkFormat     = VK_FORMAT_UNDEFINED;
        VkImageUsageFlags      vkUsage      = 0;
        VkImageCreateFlags     vkFlags      = 0;
        bool                   formatListed = false;
    };

    // The layout a copy leaves its destination in. Bind groups describe
    // sampled textures as SHADER_READ_ONLY_OPTIMAL (createBindGroup), so a
    // texture that can be sampled must end there, as Texture::upload() does:
    // GENERAL made every later draw sampling it invalid
    // (VUID-vkCmdDraw-None-09600; Adreno tolerated it). GENERAL otherwise.
    inline VkImageLayout layoutAfterCopy(const TextureHandle* t)
    {
        return ((int)t->usage & (int)TextureUsage::textureBinding) ? VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL
                                                                    : VK_IMAGE_LAYOUT_GENERAL;
    }

}
