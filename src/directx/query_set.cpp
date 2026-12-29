#include "common.hpp"
#include <campello_gpu/query_set.hpp>

using namespace systems::leal::campello_gpu;

QuerySet::QuerySet(void* pd) : native(pd) {}

QuerySet::~QuerySet() {
    if (!native) return;
    auto* h = static_cast<QuerySetHandle*>(native);
    releaseLater(h->owner, h->queryHeap);
    releaseLater(h->owner, h->resultBuffer);
    delete h;
}
