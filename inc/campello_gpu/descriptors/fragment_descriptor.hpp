#pragma once

#include <campello_gpu/descriptors/shader_constant.hpp>

#include <memory>
#include <optional>
#include <string>
#include <vector>
#include <campello_gpu/constants/pixel_format.hpp>
#include <campello_gpu/shader_module.hpp>

namespace systems::leal::campello_gpu {

    /** @brief Source/destination factors for a blend equation. Values match MTL::BlendFactor. */
    enum class BlendFactor : unsigned long {
        zero                  = 0,
        one                   = 1,
        srcColor              = 2,
        oneMinusSrcColor      = 3,
        srcAlpha              = 4,
        oneMinusSrcAlpha      = 5,
        dstColor              = 6,
        oneMinusDstColor      = 7,
        dstAlpha              = 8,
        oneMinusDstAlpha      = 9,
    };

    /**
     * @brief Blend equation operator. The first five values match MTL::BlendOperation.
     *
     * From `multiply` on, the advanced operations: the W3C compositing formulas
     * (as Skia's and Flutter's blend modes of the same names), computed by the
     * GPU's blending hardware from the shader's colour and the target's. The
     * separable ones only: the hue / saturation / color / luminosity modes,
     * which the extension also has, came out wrong on a driver tried (Adreno
     * 642L), so they are left to shaders. Only
     * where `Device::getFeatures()` has `Feature::advancedBlendOperations`,
     * creating a pipeline with one fails elsewhere. With one, both the shader's
     * output and the target are premultiplied, `color.operation` and
     * `alpha.operation` must be the same operation, the factors are ignored, the
     * alpha result is `as + ad - as*ad`, and the pipeline has a single colour
     * target. Overlapping draws see each other's results: where the GPU doesn't
     * do that by itself, the render pass encoder waits before each draw with
     * such a pipeline (inside the pass, without ending it).
     */
    enum class BlendOperation : unsigned long {
        add             = 0,
        subtract        = 1,
        reverseSubtract = 2,
        min             = 3,
        max             = 4,

        multiply   = 100,
        screen     = 101,
        overlay    = 102,
        darken     = 103,
        lighten    = 104,
        colorDodge = 105,
        colorBurn  = 106,
        hardLight  = 107,
        softLight  = 108,
        difference = 109,
        exclusion  = 110,
    };

    /** @brief Whether `op` is one of the advanced operations (`multiply` on). */
    constexpr bool isAdvancedBlendOperation(BlendOperation op)
    {
        return static_cast<unsigned long>(op) >= static_cast<unsigned long>(BlendOperation::multiply);
    }

    /** @brief One channel's contribution in a blend equation (src factor, dst factor, op). */
    struct BlendComponent {
        BlendFactor    srcFactor  = BlendFactor::one;
        BlendFactor    dstFactor  = BlendFactor::zero;
        BlendOperation operation  = BlendOperation::add;
    };

    /**
     * @brief Alpha-blending configuration for one color attachment.
     *
     * Set `ColorState::blend` to enable blending. Leave it as `std::nullopt` to
     * keep blending disabled (opaque pass-through).
     *
     * Standard premultiplied-alpha "over" blend:
     * @code
     * BlendState b;
     * b.color = { BlendFactor::one, BlendFactor::oneMinusSrcAlpha, BlendOperation::add };
     * b.alpha = { BlendFactor::one, BlendFactor::oneMinusSrcAlpha, BlendOperation::add };
     * @endcode
     */
    struct BlendState {
        BlendComponent color;
        BlendComponent alpha;
    };

    /**
     * @brief Bitmask flags controlling which RGBA channels a color target writes.
     *
     * Combine flags with bitwise OR to selectively enable channels.
     * Defaults to `all` when not explicitly specified.
     */
    enum class ColorWrite {
        red   = 0x01, ///< Enable writes to the red channel.
        green = 0x02, ///< Enable writes to the green channel.
        blue  = 0x04, ///< Enable writes to the blue channel.
        alpha = 0x08, ///< Enable writes to the alpha channel.
        all   = 0x0f  ///< Enable writes to all four channels (red | green | blue | alpha).
    };

    /**
     * @brief Configuration for a single color attachment output of the fragment stage.
     *
     * Each element in `FragmentDescriptor::targets` corresponds to one color
     * attachment slot in the render pass.
     */
    struct ColorState {
        /**
         * @brief Required pixel format of the color attachment this target writes into.
         *
         * Must match the format of the `TextureView` bound to the corresponding
         * color attachment slot in `BeginRenderPassDescriptor::colorAttachments`.
         */
        PixelFormat format;

        /**
         * @brief Bitmask of channels the pipeline is allowed to write.
         *
         * Combine `ColorWrite` flags (e.g. `ColorWrite::red | ColorWrite::green`) to
         * restrict writes. Defaults to `ColorWrite::all`.
         */
        ColorWrite writeMask;

        /**
         * @brief Optional alpha-blending configuration.
         *
         * When set, blending is enabled for this color attachment using the provided
         * `BlendState`. When `std::nullopt` (default), blending is disabled and the
         * fragment output overwrites the destination directly.
         */
        std::optional<BlendState> blend;
    };

    /**
     * @brief Configuration for the fragment shader stage of a render pipeline.
     *
     * Specifies the shader entry point and the color output targets produced by the
     * fragment shader. Omit `FragmentDescriptor` from `RenderPipelineDescriptor::fragment`
     * to create a depth-only pipeline.
     *
     * @code
     * FragmentDescriptor fd{};
     * fd.module     = fragShader;
     * fd.entryPoint = "fragmentMain";
     * fd.targets    = { ColorState{ PixelFormat::bgra8unorm, ColorWrite::all } };
     * @endcode
     */
    struct FragmentDescriptor {
        /**
         * @brief Shader module containing the fragment entry point.
         */
        std::shared_ptr<ShaderModule> module;

        /**
         * @brief Name of the fragment function within `module`.
         */
        std::string entryPoint;

        /**
         * @brief Color output targets, one per fragment shader output location.
         *
         * The number of entries must match the number of color attachments in the
         * `BeginRenderPassDescriptor` used with this pipeline.
         */
        std::vector<ColorState> targets;

        /**
         * @brief Values for the shader's pipeline-time constants (see
         * ShaderConstant). Empty: the shader's defaults.
         */
        std::vector<ShaderConstant> constants;
    };

    /** @brief Whether any of `fragment`'s targets blends with an advanced operation. */
    inline bool usesAdvancedBlendOperation(const std::optional<FragmentDescriptor> &fragment)
    {
        if (!fragment) return false;
        for (const auto &t : fragment->targets)
            if (t.blend && (isAdvancedBlendOperation(t.blend->color.operation) ||
                            isAdvancedBlendOperation(t.blend->alpha.operation)))
                return true;
        return false;
    }

}
