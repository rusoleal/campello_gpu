#pragma once

#include <vector>
#include <campello_gpu/constants/pixel_format.hpp>
#include <campello_gpu/constants/shader_stage.hpp>
#include <campello_gpu/constants/texture_type.hpp>

namespace systems::leal::campello_gpu {

    struct EntryObject;

    /** @brief The resource category of a bind group layout entry. */
    enum class EntryObjectType {
        buffer,               ///< A buffer resource (uniform, storage, or read-only storage).
        texture,              ///< A texture resource.
        sampler,              ///< A sampler state.
        accelerationStructure, ///< An acceleration structure (BLAS or TLAS) for ray tracing.
        storageTexture        ///< A texture shaders write (and may read) texel by texel; its
                              ///< usage must include `TextureUsage::storageBinding`.
    };

    /** @brief The specific buffer binding type. */
    enum class EntryObjectBufferType {
        readOnlyStorage, ///< Read-only storage buffer (shader cannot write to it).
        storage,         ///< Read/write storage buffer.
        uniform          ///< Uniform (constant) buffer — small, frequently updated data.
    };

    /** @brief The specific sampler binding type. */
    enum class EntryObjectSamplerType {
        comparison,   ///< Depth/shadow comparison sampler.
        filtering,    ///< Regular filtering sampler (linear, nearest, anisotropic).
        nonFiltering  ///< Non-filtering sampler (nearest only, no mip interpolation).
    };

    /** @brief The texture sample type expected by the shader. */
    enum class EntryObjectTextureType {
        ttDepth,             ///< Depth texture.
        ttFloat,             ///< Floating-point texture (filterable).
        ttSint,              ///< Signed integer texture.
        ttUint,              ///< Unsigned integer texture.
        ttUnfilterableFloat  ///< Floating-point texture that cannot be filtered.
    };

    /** @brief How shaders access a storage texture. */
    enum class StorageTextureAccess {
        writeOnly, ///< Written only (WGSL `write`, MSL `access::write`): every backend and format that allows storage.
        readOnly,  ///< Read only, without a sampler.
        readWrite  ///< Read and written: fewer formats (Metal: tier 2 for most).
    };

    /**
     * @brief Per-entry storage describing the specific resource type and its properties.
     *
     * Only the member matching `EntryObject::type` is active.
     */
    union EntryObjectStorage {
        /** @brief Properties for a buffer binding (`EntryObjectType::buffer`). */
        struct {
            bool hasDinamicOffaset;      ///< Whether this binding uses a dynamic offset.
            uint32_t minBindingSize;     ///< Minimum byte size of the bound buffer region.
            EntryObjectBufferType type;  ///< Buffer sub-type (uniform / storage / read-only storage).
        } buffer;

        /** @brief Properties for a sampler binding (`EntryObjectType::sampler`). */
        struct {
            EntryObjectSamplerType type; ///< Sampler sub-type.
        } sampler;

        /** @brief Properties for a texture binding (`EntryObjectType::texture`). */
        struct {
            bool multisampled;                ///< Whether the texture is multisampled.
            EntryObjectTextureType sampleType; ///< Expected sample type.
            TextureType viewDimension;         ///< Expected texture dimensionality.
        } texture;
        /**
         * @brief Properties for a storage texture binding (`EntryObjectType::storageTexture`).
         *
         * Within a compute pass the texture is in the backend's storage state
         * (Vulkan `GENERAL`, D3D12 `UNORDERED_ACCESS`); the pass returns it to
         * its usual state when it ends, so it can be sampled or copied after.
         * Metal binds it at texture index `binding`, as for sampled textures.
         */
        struct {
            StorageTextureAccess access;   ///< How the shader uses it.
            PixelFormat format;            ///< The texture's format, as the shader declares it.
            TextureType viewDimension;     ///< Expected texture dimensionality.
        } storageTexture;
    };

    /**
     * @brief Full description for creating a `BindGroupLayout`.
     *
     * Contains one `EntryObject` for each resource binding slot that pipelines using
     * this layout will expose to shaders.
     */
    struct BindGroupLayoutDescriptor {
        /** @brief Ordered list of binding entries; the index in the vector is not the
         *         binding number — use `EntryObject::binding` for the slot index. */
        std::vector<EntryObject> entries;
    };

    /**
     * @brief Describes a single resource binding slot in a `BindGroupLayout`.
     *
     * Defines the binding index, the shader stages that can access it, the resource
     * category, and category-specific properties.
     */
    struct EntryObject {
        /** @brief Binding index referenced in shader source (e.g. `[[buffer(0)]]`). */
        uint32_t binding;

        /** @brief Bitmask of `ShaderStage` flags indicating which stages can access this binding. */
        ShaderStage visibility;

        /** @brief Resource category: buffer, texture, or sampler. */
        EntryObjectType type;

        /** @brief Category-specific properties — read the member matching `type`. */
        EntryObjectStorage data;
    };
}
