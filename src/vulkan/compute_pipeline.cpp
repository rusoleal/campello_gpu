#include <campello_gpu/compute_pipeline.hpp>
#include "compute_pipeline_handle.hpp"

using namespace systems::leal::campello_gpu;

ComputePipeline::ComputePipeline(void *pd) {
    native = pd;
}

ComputePipeline::~ComputePipeline() {

    auto handle = (ComputePipelineHandle *)native;

    vkDestroyPipeline(handle->device, handle->pipeline, nullptr);
    if (handle->ownsPipelineLayout && handle->pipelineLayout != VK_NULL_HANDLE)
        vkDestroyPipelineLayout(handle->device, handle->pipelineLayout, nullptr);

    delete handle;

}

WorkgroupSize ComputePipeline::getWorkgroupSize() const {
    if (declaredSize.x != 0) return declaredSize;
    return {1, 1, 1};
}
