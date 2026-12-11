#pragma once

#include <memory>
#include <string>
#include <campello_gpu/compute_pipeline.hpp>
#include <campello_gpu/shader_module.hpp>

namespace systems::leal::campello_gpu {

    /**
     * @brief Configuration for the compute shader stage of a `ComputePipeline`.
     *
     * Identifies the shader module and the entry point function name for a
     * compute dispatch. Used as the `compute` field of `ComputePipelineDescriptor`.
     */
    struct ComputeDescriptor {
        /**
         * @brief Shader module containing the compute entry point.
         */
        std::shared_ptr<ShaderModule> module;

        /**
         * @brief Name of the compute function within `module`.
         */
        std::string entryPoint;

        /**
         * @brief The workgroup size the shader declares (`[numthreads]`,
         * `local_size`, `@workgroup_size`). Optional: {0, 0, 0}, the default,
         * means not given.
         *
         * Metal kernels don't carry a threadgroup size, so Metal needs it to
         * dispatch a shader written for one: given, each workgroup is this
         * size; not given, Metal keeps its default of `threadExecutionWidth`
         * x 1 x 1. The other backends take the size from the shader itself.
         * Given, `ComputePipeline::getWorkgroupSize()` reports it on every
         * backend.
         */
        WorkgroupSize workgroupSize{0, 0, 0};
    };

}