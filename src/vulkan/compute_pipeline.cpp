#include "common.hpp"
#include <campello_gpu/compute_pipeline.hpp>
#include "compute_pipeline_handle.hpp"

using namespace systems::leal::campello_gpu;

ComputePipeline::ComputePipeline(void *pd) {
    native = pd;
}

ComputePipeline::~ComputePipeline() {
    auto handle = (ComputePipelineHandle *)native;
    if (auto *owner = handle->owner.get()) {
        // With the caller's layout: it may be the last to use it.
        owner->dropLater([device = handle->device, pipeline = handle->pipeline, layoutRef = handle->layoutRef,
                          layout = handle->ownsPipelineLayout ? handle->pipelineLayout : VK_NULL_HANDLE] {
            vkDestroyPipeline(device, pipeline, nullptr);
            if (layout != VK_NULL_HANDLE) vkDestroyPipelineLayout(device, layout, nullptr);
        });
    }
    delete handle;
}

WorkgroupSize ComputePipeline::getWorkgroupSize() const {
    if (declaredSize.x != 0) return declaredSize;
    return {1, 1, 1};
}
