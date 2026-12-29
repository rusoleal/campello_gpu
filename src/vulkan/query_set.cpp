#include "common.hpp"
#include <campello_gpu/query_set.hpp>
#include "query_set_handle.hpp"

using namespace systems::leal::campello_gpu;

QuerySet::QuerySet(void *pd) {
    native = pd;
}

QuerySet::~QuerySet() {
    auto handle = (QuerySetHandle *)native;
    if (auto *owner = handle->owner.get()) {
        owner->dropLater([device = handle->device, pool = handle->queryPool] {
            vkDestroyQueryPool(device, pool, nullptr);
        });
    }
    delete handle;
}
