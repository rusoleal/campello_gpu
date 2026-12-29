#include "common.hpp"
#include <campello_gpu/bind_group.hpp>
#include "bind_group_handle.hpp"

using namespace systems::leal::campello_gpu;

BindGroup::BindGroup(void *pd) {
    this->native = pd;
}

BindGroup::~BindGroup() {
    auto data = (BindGroupHandle *)native;
    if (auto *owner = data->ownerPool != VK_NULL_HANDLE ? data->owner.get() : nullptr) {
        owner->dropLater([owner, pool = data->ownerPool, set = data->descriptorSet] {
            std::lock_guard<std::mutex> lock(owner->persistentDescriptorMutex);
            vkFreeDescriptorSets(owner->device, pool, 1, &set);
        });
    }
    delete data;
}
