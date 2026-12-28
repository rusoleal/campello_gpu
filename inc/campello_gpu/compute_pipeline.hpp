#pragma once

#include <cstdint>

namespace systems::leal::campello_gpu
{

    /**
     * @brief Size of a single compute threadgroup for a compiled pipeline.
     *
     * When the pipeline's `ComputeDescriptor::workgroupSize` was given, this is
     * that size, on every backend, and Metal dispatches workgroups of it.
     * Otherwise Metal reports the thread execution width it dispatches with
     * (it can't see the size a shader declares), and the other backends report
     * {1, 1, 1}.
     */
    struct WorkgroupSize
    {
        uint32_t x = 1;
        uint32_t y = 1;
        uint32_t z = 1;
    };

    /**
     * @brief A compiled, immutable compute pipeline state object.
     *
     * A `ComputePipeline` bundles a single compute shader entry point and its pipeline
     * layout into a pre-compiled GPU object. It is bound during a compute pass with
     * `ComputePassEncoder::setPipeline()` before dispatching work groups.
     *
     * Compute pipelines are created by `Device::createComputePipeline()`.
     *
     * @code
     * ComputePipelineDescriptor desc;
     * desc.compute.module     = shaderModule;
     * desc.compute.entryPoint = "computeMain";
     * auto pipeline = device->createComputePipeline(desc);
     * @endcode
     */
    class ComputePipeline
    {
    private:
        friend class Device;
        friend class ComputePassEncoder;
        void *native;
        WorkgroupSize declaredSize{0, 0, 0};  // ComputeDescriptor::workgroupSize

        ComputePipeline(void *data);

    public:
        ~ComputePipeline();

        /**
         * @brief Returns the workgroup size this pipeline will use at dispatch time.
         *
         * **Non-blocking.**
         */
        WorkgroupSize getWorkgroupSize() const;
    };

}
