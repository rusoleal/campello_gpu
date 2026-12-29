#define NOMINMAX
#include <d3d12.h>
#include "common.hpp"
#include <campello_gpu/ray_tracing_pipeline.hpp>

using namespace systems::leal::campello_gpu;

RayTracingPipeline::RayTracingPipeline(void* data) : native(data) {}

RayTracingPipeline::~RayTracingPipeline() {
    if (!native) return;
    auto* h = static_cast<RayTracingPipelineHandle*>(native);
    releaseLater(h->owner, h->hitGroupTable);
    releaseLater(h->owner, h->missTable);
    releaseLater(h->owner, h->rayGenTable);
    releaseLater(h->owner, h->rootSignature);
    releaseLater(h->owner, h->soProps);
    releaseLater(h->owner, h->stateObject);
    delete h;
}
