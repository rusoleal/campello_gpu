#include "common.hpp"
#include <vulkan/vulkan.h>
#include <campello_gpu/ray_tracing_pipeline.hpp>
#include "ray_tracing_pipeline_handle.hpp"

using namespace systems::leal::campello_gpu;

RayTracingPipeline::RayTracingPipeline(void *data) : native(data) {}

RayTracingPipeline::~RayTracingPipeline() {
    if (!native) return;
    auto *h = (RayTracingPipelineHandle *)native;
    if (auto *owner = h->owner.get()) {
        owner->dropLater([device = h->device, pipeline = h->pipeline, layoutRef = h->layoutRef,
                          memory = h->sbtMemory, buffer = h->sbtBuffer] {
            if (buffer != VK_NULL_HANDLE) vkDestroyBuffer(device, buffer, nullptr);
            if (memory != VK_NULL_HANDLE) vkFreeMemory(device, memory, nullptr);
            if (pipeline != VK_NULL_HANDLE) vkDestroyPipeline(device, pipeline, nullptr);
        });
    }
    delete h;
}
