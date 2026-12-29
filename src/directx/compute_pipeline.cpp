#include "common.hpp"
#include <campello_gpu/compute_pipeline.hpp>

using namespace systems::leal::campello_gpu;

ComputePipeline::ComputePipeline(void* data) : native(data) {}

ComputePipeline::~ComputePipeline() {
    if (!native) return;
    auto* h = static_cast<ComputePipelineHandle*>(native);
    releaseLater(h->owner, h->pso);
    releaseLater(h->owner, h->rootSignature);
    delete h;
}

WorkgroupSize ComputePipeline::getWorkgroupSize() const {
    if (declaredSize.x != 0) return declaredSize;
    // DirectX 12 respects the [numthreads(x,y,z)] declared in HLSL.
    // campello_nn's shaders currently declare [numthreads(1,1,1)].
    return {1, 1, 1};
}
