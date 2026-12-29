#pragma once

#include <bit>
#include <memory>
#include <vector>
#include <vulkan/vulkan.h>

namespace systems::leal::campello_gpu {

    struct TextureHandle;  // Forward declaration

    struct RenderPassEncoderHandle {
        VkCommandBuffer  commandBuffer;
        VkPipelineLayout pipelineLayout   = VK_NULL_HANDLE; ///< Cached from last setPipeline call.
        // Vertex buffers wait here until a draw needs them: unchanged ones are
        // skipped and neighbours go to the driver in one call. Binding is most
        // of a draw's cost on Adreno. The buffers outlive the recording
        // (Transfers::drop()).
        static constexpr uint32_t kVertexSlots = 32;
        VkBuffer         vertexBuffers[kVertexSlots] = {};
        VkDeviceSize     vertexOffsets[kVertexSlots] = {};
        uint32_t         changedVertexSlots = 0;  ///< One bit each.
        VkBuffer         indexBuffer = VK_NULL_HANDLE;
        VkDeviceSize     indexOffset = 0;
        VkIndexType      indexType   = VK_INDEX_TYPE_UINT16;
        void bindVertexBuffers() {
            while (changedVertexSlots) {
                const uint32_t first = std::countr_zero(changedVertexSlots);
                const uint32_t count = std::countr_one(changedVertexSlots >> first);
                vkCmdBindVertexBuffers(commandBuffer, first, count, vertexBuffers + first, vertexOffsets + first);
                changedVertexSlots &= count == 32 ? 0u : ~(((1u << count) - 1u) << first);
            }
        }
        // Swapchain path
        VkImage          currentSwapchainImage = VK_NULL_HANDLE;
        bool             isSwapchain           = false;
        bool             sharedPresent         = false;  ///< Front-buffered surface's back image (ends in TRANSFER_SRC_OPTIMAL)
        // Offscreen path
        VkImage          offscreenImage        = VK_NULL_HANDLE;
        /// A depth attachment that is also a sampled texture (a shadow map):
        /// end() moves it to SHADER_READ_ONLY_OPTIMAL for the passes that
        /// sample it (bind groups declare that layout).
        VkImage            sampledDepthImage   = VK_NULL_HANDLE;
        VkImageAspectFlags sampledDepthAspect  = 0;
        TextureHandle*     sampledDepthTexture = nullptr;
        /// The depth attachment's texture, sampled or not: end() records the
        /// layout the pass leaves it in, which the next pass loading it starts from.
        TextureHandle*     depthTexture        = nullptr;
        VkExtent2D       offscreenExtent       = {};
        // Owning texture of offscreenImage (from the view's TextureViewHandle::ownerTexture),
        // so end() can write the post-pass layout back to TextureHandle::currentLayout —
        // see that field's doc comment for why this matters for later downloads.
        TextureHandle*   offscreenTextureHandle = nullptr;
        // The specific subresource offscreenImage's view targets (from
        // TextureViewHandle::baseArrayLayer/baseMipLevel) — end() barriers this exact
        // subresource, not a hardcoded (mip 0, layer 0), so attachment views into any
        // other mip/layer (e.g. one face of a cubemap render target) get correctly
        // transitioned instead of silently left in COLOR_ATTACHMENT_OPTIMAL while later
        // reads assume SHADER_READ_ONLY_OPTIMAL.
        uint32_t         offscreenBaseArrayLayer = 0;
        uint32_t         offscreenBaseMipLevel   = 0;
        // Keeps the CPU-side TextureView alive for the duration of the offscreen pass.
        // vkCmdBeginRenderingKHR records the raw VkImageView; destroying the TextureView
        // before the pass ends would make the validation layer look up a freed handle.
        std::shared_ptr<void> offscreenViewRef;
        // MSAA resolve target (ColorAttachment::resolveTarget), if any -- mirrors
        // offscreenImage/offscreenTextureHandle/offscreenBase*/offscreenViewRef
        // above exactly, but end() must transition *this* image (the single-
        // sample resolved result a subsequent draw will actually sample) to
        // SHADER_READ_ONLY_OPTIMAL, not the transient multisampled attachment
        // those other fields track.
        VkImage          resolveImage          = VK_NULL_HANDLE;
        TextureHandle*   resolveTextureHandle  = nullptr;
        uint32_t         resolveBaseArrayLayer = 0;
        uint32_t         resolveBaseMipLevel   = 0;
        std::shared_ptr<void> resolveViewRef;
        // Color attachments 1..N-1 of an offscreen pass (multiple render
        // targets): end() moves each to SHADER_READ_ONLY_OPTIMAL like
        // offscreenImage and records it in its TextureHandle.
        struct ExtraColorAttachment {
            VkImage               image          = VK_NULL_HANDLE;
            TextureHandle*        textureHandle  = nullptr;
            uint32_t              baseArrayLayer = 0;
            uint32_t              baseMipLevel   = 0;
            std::shared_ptr<void> viewRef;
        };
        std::vector<ExtraColorAttachment> extraColors;
        // Occlusion queries
        VkQueryPool      queryPool             = VK_NULL_HANDLE;
        // True when using traditional vkCmdBeginRenderPass / vkCmdEndRenderPass.
        bool             usesTraditionalRenderPass = false;
        // Non-coherent advanced blending (DeviceData::advancedBlendBarrier):
        // a barrier before each draw while the bound pipeline is one with an
        // advanced operation, so it sees what earlier draws wrote.
        bool             advancedBlendBarrier  = false;
        bool             advancedBlendPipeline = false;
    };

}
