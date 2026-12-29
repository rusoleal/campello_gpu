#include "common.hpp"
#include <campello_gpu/render_pipeline.hpp>
#include "render_pipeline_handle.hpp"

using namespace systems::leal::campello_gpu;

RenderPipeline::RenderPipeline(void *pd) {
    native = pd;
}

RenderPipeline::~RenderPipeline() {
    auto handle = (RenderPipelineHandle *)native;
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
