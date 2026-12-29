#include "common.hpp"
#include <campello_gpu/sampler.hpp>
#include "sampler_handle.hpp"

using namespace systems::leal::campello_gpu;

Sampler::Sampler(void *pd) {
    native = pd;
}

Sampler::~Sampler() {
    auto handle = (SamplerHandle *)native;
    if (auto *owner = handle->owner.get()) {
        owner->dropLater([device = handle->device, sampler = handle->sampler] {
            vkDestroySampler(device, sampler, nullptr);
        });
    }
    delete handle;
}
