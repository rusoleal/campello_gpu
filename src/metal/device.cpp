#include "Metal.hpp"
#include <cstdio>
#include "common.hpp"
#include "render_pipeline_handle.hpp"
#include "shader_module_handle.hpp"
#include "acceleration_structure_handle.hpp"
#include "ray_tracing_pipeline_handle.hpp"
#include "acceleration_structure_helpers.hpp"
#include "bind_group_data.hpp"
#include "bind_group_layout_data.hpp"
#include "pipeline_layout_data.hpp"
#include "buffer_handle.hpp"
#include "texture_handle.hpp"
#include "campello_gpu_config.h"
#include "TargetConditionals.h"
#include <campello_gpu/device.hpp>
#include <campello_gpu/adapter.hpp>
#include <campello_gpu/shader_module.hpp>
#include <campello_gpu/render_pipeline.hpp>
#include <campello_gpu/compute_pipeline.hpp>
#include <campello_gpu/bind_group_layout.hpp>
#include <campello_gpu/bind_group.hpp>
#include <campello_gpu/pipeline_layout.hpp>
#include <campello_gpu/sampler.hpp>
#include <campello_gpu/query_set.hpp>
#include <campello_gpu/command_encoder.hpp>
#include <campello_gpu/acceleration_structure.hpp>
#include <campello_gpu/ray_tracing_pipeline.hpp>
#include <campello_gpu/descriptors/render_pipeline_descriptor.hpp>
#include <campello_gpu/descriptors/compute_pipeline_descriptor.hpp>
#include <campello_gpu/descriptors/bind_group_layout_descriptor.hpp>
#include <campello_gpu/descriptors/bind_group_descriptor.hpp>
#include <campello_gpu/descriptors/pipeline_layout_descriptor.hpp>
#include <campello_gpu/descriptors/sampler_descriptor.hpp>
#include <campello_gpu/descriptors/query_set_descriptor.hpp>
#include <campello_gpu/descriptors/bottom_level_acceleration_structure_descriptor.hpp>
#include <campello_gpu/descriptors/top_level_acceleration_structure_descriptor.hpp>
#include <campello_gpu/descriptors/ray_tracing_pipeline_descriptor.hpp>
#include <campello_gpu/constants/query_set_type.hpp>
#include <dispatch/dispatch.h>
#include <iostream>
#include <cmath>
#include <atomic>
#include <unistd.h>

using namespace systems::leal::campello_gpu;

// --- Mapping helpers ---

static MTL::SamplerAddressMode toMTLAddressMode(WrapMode mode) {
    switch (mode) {
        case WrapMode::repeat:       return MTL::SamplerAddressModeRepeat;
        case WrapMode::mirrorRepeat: return MTL::SamplerAddressModeMirrorRepeat;
        default:                     return MTL::SamplerAddressModeClampToEdge;
    }
}

static MTL::SamplerMinMagFilter toMTLFilter(FilterMode mode) {
    switch (mode) {
        case FilterMode::fmLinear:
        case FilterMode::fmLinearMipmapNearest:
        case FilterMode::fmLinearMipmapLinear:  return MTL::SamplerMinMagFilterLinear;
        default:                                return MTL::SamplerMinMagFilterNearest;
    }
}

static MTL::SamplerMipFilter toMTLMipFilter(FilterMode mode) {
    switch (mode) {
        case FilterMode::fmNearestMipmapNearest:
        case FilterMode::fmLinearMipmapNearest:  return MTL::SamplerMipFilterNearest;
        case FilterMode::fmNearestMipmapLinear:
        case FilterMode::fmLinearMipmapLinear:   return MTL::SamplerMipFilterLinear;
        default:                                 return MTL::SamplerMipFilterNotMipmapped;
    }
}

static MTL::CompareFunction toMTLCompare(CompareOp op) {
    switch (op) {
        case CompareOp::never:        return MTL::CompareFunctionNever;
        case CompareOp::less:         return MTL::CompareFunctionLess;
        case CompareOp::equal:        return MTL::CompareFunctionEqual;
        case CompareOp::lessEqual:    return MTL::CompareFunctionLessEqual;
        case CompareOp::greater:      return MTL::CompareFunctionGreater;
        case CompareOp::notEqual:     return MTL::CompareFunctionNotEqual;
        case CompareOp::greaterEqual: return MTL::CompareFunctionGreaterEqual;
        default:                      return MTL::CompareFunctionAlways;
    }
}

static MTL::StencilOperation toMTLStencilOp(StencilOp op) {
    switch (op) {
        case StencilOp::zero:           return MTL::StencilOperationZero;
        case StencilOp::replace:        return MTL::StencilOperationReplace;
        case StencilOp::incrementClamp: return MTL::StencilOperationIncrementClamp;
        case StencilOp::decrementClamp: return MTL::StencilOperationDecrementClamp;
        case StencilOp::invert:         return MTL::StencilOperationInvert;
        case StencilOp::incrementWrap:  return MTL::StencilOperationIncrementWrap;
        case StencilOp::decrementWrap:  return MTL::StencilOperationDecrementWrap;
        default:                        return MTL::StencilOperationKeep;
    }
}

static MTL::StencilDescriptor* toMTLStencilDescriptor(const StencilDescriptor& sd) {
    auto *desc = MTL::StencilDescriptor::alloc()->init();
    desc->setStencilCompareFunction(toMTLCompare(sd.compare));
    desc->setStencilFailureOperation(toMTLStencilOp(sd.failOp));
    desc->setDepthFailureOperation(toMTLStencilOp(sd.depthFailOp));
    desc->setDepthStencilPassOperation(toMTLStencilOp(sd.passOp));
    return desc;
}

static MTL::VertexFormat toMTLVertexFormat(ComponentType comp, AccessorType acc, bool normalized) {
    switch (acc) {
        case AccessorType::acScalar:
            switch (comp) {
                case ComponentType::ctFloat:         return MTL::VertexFormatFloat;
                case ComponentType::ctUnsignedInt:   return MTL::VertexFormatUInt;
                case ComponentType::ctByte:          return normalized ? MTL::VertexFormatCharNormalized : MTL::VertexFormatChar;
                case ComponentType::ctUnsignedByte:  return normalized ? MTL::VertexFormatUCharNormalized : MTL::VertexFormatUChar;
                case ComponentType::ctShort:         return normalized ? MTL::VertexFormatShortNormalized : MTL::VertexFormatShort;
                case ComponentType::ctUnsignedShort: return normalized ? MTL::VertexFormatUShortNormalized : MTL::VertexFormatUShort;
                default:                             return MTL::VertexFormatFloat;
            }
        case AccessorType::acVec2:
            switch (comp) {
                case ComponentType::ctFloat:         return MTL::VertexFormatFloat2;
                case ComponentType::ctUnsignedInt:   return MTL::VertexFormatUInt2;
                case ComponentType::ctByte:          return normalized ? MTL::VertexFormatChar2Normalized : MTL::VertexFormatChar2;
                case ComponentType::ctUnsignedByte:  return normalized ? MTL::VertexFormatUChar2Normalized : MTL::VertexFormatUChar2;
                case ComponentType::ctShort:         return normalized ? MTL::VertexFormatShort2Normalized : MTL::VertexFormatShort2;
                case ComponentType::ctUnsignedShort: return normalized ? MTL::VertexFormatUShort2Normalized : MTL::VertexFormatUShort2;
                default:                             return MTL::VertexFormatFloat2;
            }
        case AccessorType::acVec3:
            switch (comp) {
                case ComponentType::ctFloat:         return MTL::VertexFormatFloat3;
                case ComponentType::ctUnsignedInt:   return MTL::VertexFormatUInt3;
                case ComponentType::ctByte:          return normalized ? MTL::VertexFormatChar3Normalized : MTL::VertexFormatChar3;
                case ComponentType::ctUnsignedByte:  return normalized ? MTL::VertexFormatUChar3Normalized : MTL::VertexFormatUChar3;
                case ComponentType::ctShort:         return normalized ? MTL::VertexFormatShort3Normalized : MTL::VertexFormatShort3;
                case ComponentType::ctUnsignedShort: return normalized ? MTL::VertexFormatUShort3Normalized : MTL::VertexFormatUShort3;
                default:                             return MTL::VertexFormatFloat3;
            }
        case AccessorType::acVec4:
            switch (comp) {
                case ComponentType::ctFloat:         return MTL::VertexFormatFloat4;
                case ComponentType::ctUnsignedInt:   return MTL::VertexFormatUInt4;
                case ComponentType::ctByte:          return normalized ? MTL::VertexFormatChar4Normalized : MTL::VertexFormatChar4;
                case ComponentType::ctUnsignedByte:  return normalized ? MTL::VertexFormatUChar4Normalized : MTL::VertexFormatUChar4;
                case ComponentType::ctShort:         return normalized ? MTL::VertexFormatShort4Normalized : MTL::VertexFormatShort4;
                case ComponentType::ctUnsignedShort: return normalized ? MTL::VertexFormatUShort4Normalized : MTL::VertexFormatUShort4;
                default:                             return MTL::VertexFormatFloat4;
            }
        default:
            return MTL::VertexFormatFloat;
    }
}

// --- Device ---

Device::Device(void *pd) {
    auto *deviceData = new MetalDeviceData();
    deviceData->device       = static_cast<MTL::Device *>(pd);
    deviceData->commandQueue = deviceData->device->newCommandQueue(MetalPacing::kQueueLimit);
    native = deviceData;

    auto *dev = deviceData->device;
    std::cout << "  - name: " << getName() << std::endl;
    std::cout << "  - supportsRayTracing: " << dev->supportsRaytracing() << std::endl;
    std::cout << "  - supports32BitMSAA: " << dev->supports32BitMSAA() << std::endl;
    std::cout << "  - supportsBCTextureCompression: " << dev->supportsBCTextureCompression() << std::endl;
    std::cout << "  - hasUnifiedMemory: " << dev->hasUnifiedMemory() << std::endl;
    std::cout << "  - currentAllocatedSize: " << dev->currentAllocatedSize() / (1024 * 1024.0) << "Mb." << std::endl;
    std::cout << "  - recommendedMaxWorkingSetSize: " << dev->recommendedMaxWorkingSetSize() / (1024 * 1024.0) << "Mb." << std::endl;
    
    // Calibrate GPU timestamps using sampleTimestamps
    MTL::Timestamp cpuTimestamp1, gpuTimestamp1;
    MTL::Timestamp cpuTimestamp2, gpuTimestamp2;
    dev->sampleTimestamps(&cpuTimestamp1, &gpuTimestamp1);
    // Small delay to get a measurable delta
    usleep(1000);  // 1ms
    dev->sampleTimestamps(&cpuTimestamp2, &gpuTimestamp2);
    
    // Calculate GPU clock to nanoseconds conversion
    uint64_t cpuDeltaNs = (cpuTimestamp2 - cpuTimestamp1);  // CPU time is in nanoseconds
    uint64_t gpuDeltaTicks = gpuTimestamp2 - gpuTimestamp1;
    
    if (gpuDeltaTicks > 0) {
        deviceData->gpuTimestampNumerator = cpuDeltaNs;
        deviceData->gpuTimestampDenominator = gpuDeltaTicks;
    }
    
    // Create timestamp query buffer (64 timestamps, 8 bytes each)
    deviceData->timestampQueryBuffer = dev->newBuffer(
        64 * sizeof(uint64_t), MTL::ResourceStorageModeShared);
}

Device::~Device() {
    if (native != nullptr) {
        auto *deviceData = static_cast<MetalDeviceData *>(native);
        deviceData->events.cancel();
        deviceData->flushUploads();
        destroyMetalExternalImageConverter(deviceData);
        if (deviceData->timestampQueryBuffer) deviceData->timestampQueryBuffer->release();
        if (deviceData->commandQueue) deviceData->commandQueue->release();
        if (deviceData->device)       deviceData->device->release();
        delete deviceData;
        std::cout << "Device::~Device()" << std::endl;
    }
}

std::shared_ptr<Device> Device::createDefaultDevice(void *pd) {
    MetalAutoreleasePool pool;
    auto *device = MTL::CreateSystemDefaultDevice();
    if (device == nullptr) return nullptr;
    std::cout << "Device::createDefaultDevice()" << std::endl;
    return std::shared_ptr<Device>(new Device(device));
}

std::shared_ptr<Device> Device::createDevice(std::shared_ptr<Adapter> adapter, void *pd) {
    MetalAutoreleasePool pool;
    if (adapter == nullptr || adapter->native == nullptr) return nullptr;
    auto *mtlDevice = static_cast<MTL::Device *>(adapter->native);
    mtlDevice->retain();
    return std::shared_ptr<Device>(new Device(mtlDevice));
}

std::vector<std::shared_ptr<Adapter>> Device::getAdapters() {
    MetalAutoreleasePool pool;
    std::vector<std::shared_ptr<Adapter>> toReturn;
    auto add = [&](MTL::Device *retained) {
        Adapter *adapter = new Adapter();
        adapter->native = retained;
        toReturn.push_back(std::shared_ptr<Adapter>(adapter));
    };
    // Null in an app that also runs on iOS before 18, which can't list devices.
    if (auto *devices = MTL::CopyAllDevices()) {
        for (NS::UInteger i = 0; i < devices->count(); ++i) {
            auto *mtlDevice = static_cast<MTL::Device *>(devices->object(i));
            mtlDevice->retain();
            add(mtlDevice);
        }
        devices->release();
    }
    if (toReturn.empty()) {
        // An iPhone or iPad has one GPU: this one.
        if (auto *mtlDevice = MTL::CreateSystemDefaultDevice()) add(mtlDevice);
    }
    return toReturn;
}

// Only Direct3D 12 keeps pipelines between runs (device.hpp).
void Device::setPipelineCacheDirectory(const std::string &) {}

std::string Device::getName() {
    MetalAutoreleasePool pool;
    return static_cast<MetalDeviceData *>(native)->device->name()->utf8String();
}

Backend Device::getBackend() {
    return Backend::metal;
}

void* Device::getNativeHandle() {
    return native ? static_cast<void*>(static_cast<MetalDeviceData *>(native)->device) : nullptr;
}

void* Device::getNativeQueueHandle() {
    if (!native) return nullptr;
    MetalAutoreleasePool pool;
    static_cast<MetalDeviceData *>(native)->flushUploads();
    return static_cast<void*>(static_cast<MetalDeviceData *>(native)->commandQueue);
}

std::set<Feature> Device::getFeatures() {
    MetalAutoreleasePool pool;
    auto *dev = static_cast<MetalDeviceData *>(native)->device;
    std::set<Feature> toReturn;
    if (dev->supportsRaytracing())
        toReturn.insert(Feature::raytracing);
    if (dev->supports32BitMSAA())
        toReturn.insert(Feature::msaa32bit);
    if (dev->supportsBCTextureCompression())
        toReturn.insert(Feature::bcTextureCompression);
    if (dev->supportsFamily(MTL::GPUFamilyApple6))
        toReturn.insert(Feature::cooperativeMatrix);
    // ASTC and ETC2: Apple GPUs (iOS and tvOS devices, Apple Silicon Macs),
    // which are the Apple2 family and later. Intel and AMD Macs have BC only.
    // (supportsBCTextureCompression() is true on every Mac, Apple Silicon or
    // not, so it can't tell them apart: deciding on it reported ASTC on
    // Intel Macs, whose textures then failed Metal validation.)
    if (dev->supportsFamily(MTL::GPUFamilyApple2)) {
        toReturn.insert(Feature::astcTextureCompression);
        toReturn.insert(Feature::etc2TextureCompression);
    }
    if (supportsDepth24Stencil8(dev))
        toReturn.insert(Feature::depth24Stencil8PixelFormat);

    // See Adapter::getFeatures() in src/metal/adapter.cpp for why these two are
    // unconditional/family-gated the way they are.
    toReturn.insert(Feature::fp16);
    if (dev->supportsFamily(MTL::GPUFamilyApple6))
        toReturn.insert(Feature::subgroupOperations);

    return toReturn;
}

void Device::setAccelerationStructureHeapHint(uint64_t bytes) {
    (void)bytes;  // hardware ray tracing: acceleration structures have their own storage
}

RayTracingCapabilities Device::getRayTracingCapabilities() {
    MetalAutoreleasePool pool;
    RayTracingCapabilities caps;
    if (static_cast<MetalDeviceData *>(native)->device->supportsRaytracing()) {
        caps.tier              = RayTracingTier::hardware;
        caps.pipelines         = true;
        caps.maxRecursionDepth = kMetalRayTracingMaxRecursionDepth;
    }
    return caps;
}

std::vector<CooperativeMatrixProperties> Device::getCooperativeMatrixProperties() {
    // Metal has no runtime shape query -- simdgroup_matrix<T, cols, rows>
    // shapes are fixed by MSL template parameters at shader-compile time,
    // gated only by Feature::cooperativeMatrix (see device.hpp's doc comment).
    return {};
}

std::string Device::getEngineVersion() {
    MetalAutoreleasePool pool;
    MTL::Device *d = MTL::CreateSystemDefaultDevice();
    if (!d) return "Metal";
    std::string result = "Metal";
#if defined(MTL_GPU_FAMILY_METAL3) || defined(__MAC_13_0) || defined(__IPHONE_16_0)
    if (d->supportsFamily(MTL::GPUFamilyMetal3)) result = "Metal 3";
    else
#endif
    if (d->supportsFamily(MTL::GPUFamilyMac2))   result = "Metal 2";
    else                                          result = "Metal 1";
    d->release();
    return result;
}

// ---------------------------------------------------------------------------
// Metrics and monitoring (Phase 1)
// ---------------------------------------------------------------------------

DeviceMemoryInfo Device::getMemoryInfo() {
    MetalAutoreleasePool pool;
    DeviceMemoryInfo info;
    auto *dev = static_cast<MetalDeviceData *>(native)->device;
    
    info.currentAllocatedSize = dev->currentAllocatedSize();
    info.recommendedMaxWorkingSet = dev->recommendedMaxWorkingSetSize();
    info.hasUnifiedMemory = dev->hasUnifiedMemory();
    
    // For total memory, we use recommended working set as a proxy
    // on Apple Silicon this is meaningful, on discrete GPUs it's VRAM
    info.totalDeviceMemory = info.hasUnifiedMemory ? 0 : info.recommendedMaxWorkingSet;
    
    // Calculate available as working set minus current (clamped to 0)
    if (info.recommendedMaxWorkingSet > info.currentAllocatedSize) {
        info.availableDeviceMemory = info.recommendedMaxWorkingSet - info.currentAllocatedSize;
    } else {
        info.availableDeviceMemory = 0;
    }
    
    return info;
}

ResourceCounters Device::getResourceCounters() {
    ResourceCounters counters;
    auto *data = static_cast<MetalDeviceData *>(native);
    
    counters.bufferCount = data->bufferCount.load();
    counters.textureCount = data->textureCount.load();
    counters.renderPipelineCount = data->renderPipelineCount.load();
    counters.computePipelineCount = data->computePipelineCount.load();
    counters.rayTracingPipelineCount = data->rayTracingPipelineCount.load();
    counters.accelerationStructureCount = data->accelerationStructureCount.load();
    counters.shaderModuleCount = data->shaderModuleCount.load();
    counters.samplerCount = data->samplerCount.load();
    counters.bindGroupCount = data->bindGroupCount.load();
    counters.bindGroupLayoutCount = data->bindGroupLayoutCount.load();
    counters.pipelineLayoutCount = data->pipelineLayoutCount.load();
    counters.querySetCount = data->querySetCount.load();
    
    return counters;
}

CommandStats Device::getCommandStats() {
    CommandStats stats;
    auto *data = static_cast<MetalDeviceData *>(native);
    
    stats.commandsSubmitted = data->commandsSubmitted.load();
    stats.renderPasses = data->renderPasses.load();
    stats.computePasses = data->computePasses.load();
    stats.rayTracingPasses = data->rayTracingPasses.load();
    stats.drawCalls = data->drawCalls.load();
    stats.dispatchCalls = data->dispatchCalls.load();
    stats.traceRaysCalls = data->traceRaysCalls.load();
    stats.copies = data->copies.load();
    
    return stats;
}

Metrics Device::getMetrics() {
    MetalAutoreleasePool pool;
    Metrics m;
    m.deviceMemory = getMemoryInfo();
    m.resources = getResourceCounters();
    m.commands = getCommandStats();
    m.resourceMemory = getResourceMemoryStats();
    return m;
}

void Device::resetCommandStats() {
    auto *data = static_cast<MetalDeviceData *>(native);
    
    data->commandsSubmitted = 0;
    data->renderPasses = 0;
    data->computePasses = 0;
    data->rayTracingPasses = 0;
    data->drawCalls = 0;
    data->dispatchCalls = 0;
    data->traceRaysCalls = 0;
    data->copies = 0;
}

ResourceMemoryStats Device::getResourceMemoryStats() {
    ResourceMemoryStats stats;
    auto *data = static_cast<MetalDeviceData *>(native);
    
    stats.bufferBytes = data->bufferBytes.load();
    stats.textureBytes = data->textureBytes.load();
    stats.accelerationStructureBytes = data->accelerationStructureBytes.load();
    stats.shaderModuleBytes = data->shaderModuleBytes.load();
    stats.querySetBytes = data->querySetBytes.load();
    stats.totalTrackedBytes = stats.bufferBytes + stats.textureBytes + 
                               stats.accelerationStructureBytes + stats.querySetBytes;
    
    stats.peakBufferBytes = data->peakBufferBytes.load();
    stats.peakTextureBytes = data->peakTextureBytes.load();
    stats.peakAccelerationStructureBytes = data->peakAccelerationStructureBytes.load();
    stats.peakTotalBytes = data->peakTotalBytes.load();
    
    return stats;
}

void Device::resetPeakMemoryStats() {
    auto *data = static_cast<MetalDeviceData *>(native);
    
    // Reset peaks to current values
    uint64_t currentBuffer = data->bufferBytes.load();
    uint64_t currentTexture = data->textureBytes.load();
    uint64_t currentAS = data->accelerationStructureBytes.load();
    uint64_t currentTotal = currentBuffer + currentTexture + currentAS + data->querySetBytes.load();
    
    data->peakBufferBytes = currentBuffer;
    data->peakTextureBytes = currentTexture;
    data->peakAccelerationStructureBytes = currentAS;
    data->peakTotalBytes = currentTotal;
}

// ---------------------------------------------------------------------------
// Phase 3: GPU Timing and Memory Pressure
// ---------------------------------------------------------------------------

PassPerformanceStats Device::getPassPerformanceStats() {
    PassPerformanceStats stats;
    auto *data = static_cast<MetalDeviceData *>(native);
    
    stats.renderPassTimeNs = data->renderPassTimeNs.load();
    stats.computePassTimeNs = data->computePassTimeNs.load();
    stats.rayTracingPassTimeNs = data->rayTracingPassTimeNs.load();
    stats.totalPassTimeNs = stats.renderPassTimeNs + stats.computePassTimeNs + stats.rayTracingPassTimeNs;
    stats.renderPassSampleCount = data->renderPassSampleCount.load();
    stats.computePassSampleCount = data->computePassSampleCount.load();
    stats.rayTracingPassSampleCount = data->rayTracingPassSampleCount.load();
    
    return stats;
}

void Device::resetPassPerformanceStats() {
    auto *data = static_cast<MetalDeviceData *>(native);
    
    data->renderPassTimeNs = 0;
    data->computePassTimeNs = 0;
    data->rayTracingPassTimeNs = 0;
    data->renderPassSampleCount = 0;
    data->computePassSampleCount = 0;
    data->rayTracingPassSampleCount = 0;
}

MemoryPressureLevel Device::getMemoryPressureLevel() {
    MetalAutoreleasePool pool;
    auto *data = static_cast<MetalDeviceData *>(native);
    auto stats = getResourceMemoryStats();
    
    // Get the recommended working set size
    uint64_t recommendedSize = data->device->recommendedMaxWorkingSetSize();
    if (recommendedSize == 0) {
        // Fallback: use total device memory if available
        recommendedSize = getMemoryInfo().totalDeviceMemory;
    }
    if (recommendedSize == 0) {
        // Can't determine pressure without a budget
        return MemoryPressureLevel::Normal;
    }
    
    uint64_t currentUsage = stats.totalTrackedBytes;
    uint64_t warningThreshold = (recommendedSize * data->memoryBudget.warningThresholdPercent) / 100;
    uint64_t criticalThreshold = (recommendedSize * data->memoryBudget.criticalThresholdPercent) / 100;
    
    if (currentUsage >= criticalThreshold) {
        return MemoryPressureLevel::Critical;
    } else if (currentUsage >= warningThreshold) {
        return MemoryPressureLevel::Warning;
    }
    return MemoryPressureLevel::Normal;
}

void Device::setMemoryBudget(const MemoryBudget& budget) {
    auto *data = static_cast<MetalDeviceData *>(native);
    data->memoryBudget = budget;
}

MemoryBudget Device::getMemoryBudget() {
    auto *data = static_cast<MetalDeviceData *>(native);
    return data->memoryBudget;
}

void Device::setMemoryPressureCallback(MemoryPressureCallback callback) {
    auto *data = static_cast<MetalDeviceData *>(native);
    data->memoryPressureCallback = callback;
}

MemoryPressureLevel Device::checkMemoryPressure() {
    MetalAutoreleasePool pool;
    auto *data = static_cast<MetalDeviceData *>(native);
    auto currentLevel = getMemoryPressureLevel();
    auto previousLevel = data->lastPressureLevel.exchange(currentLevel);
    
    // Invoke callback if level changed or if critically pressured
    if (data->memoryPressureCallback && 
        (currentLevel != previousLevel || currentLevel == MemoryPressureLevel::Critical)) {
        data->memoryPressureCallback(currentLevel, getResourceMemoryStats());
    }
    
    // TODO: Implement automatic resource eviction if enabled and critical
    
    return currentLevel;
}

MetricsWithTiming Device::getMetricsWithTiming() {
    MetalAutoreleasePool pool;
    MetricsWithTiming m;
    m.deviceMemory = getMemoryInfo();
    m.resources = getResourceCounters();
    m.commands = getCommandStats();
    m.resourceMemory = getResourceMemoryStats();
    m.passPerformance = getPassPerformanceStats();
    return m;
}

// ---------------------------------------------------------------------------
// Resource creation
// ---------------------------------------------------------------------------

std::shared_ptr<Texture> Device::createTexture(
    TextureType type, PixelFormat pixelFormat,
    uint32_t width, uint32_t height, uint32_t depth,
    uint32_t mipLevels, uint32_t samples, TextureUsage usageMode) {

    MetalAutoreleasePool pool;
    auto *dev = static_cast<MetalDeviceData *>(native)->device;
    // Metal aborts the process otherwise.
    if (type == TextureType::ttCubeArray && !supportsCubeArrays(dev)) return nullptr;
    auto *pTextureDesc = MTL::TextureDescriptor::alloc()->init();
    pTextureDesc->setWidth(width);
    pTextureDesc->setHeight(height);
    pTextureDesc->setDepth(depth > 0 ? depth : 1);
    pTextureDesc->setMipmapLevelCount(mipLevels > 0 ? mipLevels : 1);
    pTextureDesc->setSampleCount(samples > 0 ? samples : 1);
    pTextureDesc->setPixelFormat(toMTLPixelFormat(dev, pixelFormat));

    // Depth/stencil textures must use StorageModePrivate on macOS; Managed is invalid.
    bool isDepthStencil = (pixelFormat == PixelFormat::depth16unorm         ||
                           pixelFormat == PixelFormat::depth32float          ||
                           pixelFormat == PixelFormat::depth24plus_stencil8  ||
                           pixelFormat == PixelFormat::depth32float_stencil8 ||
                           pixelFormat == PixelFormat::stencil8);
    // Multisampled textures must use StorageModePrivate too -- Managed/Shared MSAA
    // surfaces are rejected by Metal's texture validation (observed as an abort in
    // newTextureWithDescriptor: on Intel integrated GPUs). MSAA attachments are
    // GPU-only intermediates anyway (never read back directly), so Private is correct.
    bool isMultisampled = samples > 1;
    // Textures the GPU writes (render targets, storage textures) live in
    // GPU-only memory: Private is what lets Apple GPUs compress them
    // losslessly (less bandwidth for every pass that writes or reads them),
    // and a discrete GPU keeps them in VRAM without a CPU copy. The CPU
    // still reaches them: download() and upload() go through a blit.
    // Textures only sampled keep CPU-visible storage for replaceRegion uploads.
    const int usageBits = static_cast<int>(usageMode);
    const bool gpuWritten = (usageBits & (static_cast<int>(TextureUsage::renderTarget) |
                                          static_cast<int>(TextureUsage::storageBinding))) != 0;
    MTL::StorageMode colorStorageMode;
#if TARGET_OS_IOS || TARGET_OS_SIMULATOR
    // MTLStorageModeManaged is macOS-only; use Shared on iOS/Simulator.
    colorStorageMode = MTL::StorageModeShared;
#else
    colorStorageMode = MTL::StorageModeManaged;
#endif
    pTextureDesc->setStorageMode((isDepthStencil || isMultisampled || gpuWritten) ? MTL::StorageModePrivate
                                                                                  : colorStorageMode);

    switch (type) {
        case TextureType::tt1d:
            pTextureDesc->setTextureType(MTL::TextureType1D);
            pTextureDesc->setDepth(1);
            pTextureDesc->setArrayLength(1);
            break;
        case TextureType::tt3d:
            pTextureDesc->setTextureType(MTL::TextureType3D);
            pTextureDesc->setArrayLength(1);
            break;
        case TextureType::ttCube:
            pTextureDesc->setTextureType(MTL::TextureTypeCube);
            pTextureDesc->setHeight(width);
            pTextureDesc->setDepth(1);
            pTextureDesc->setArrayLength(1);
            break;
        case TextureType::ttCubeArray:
            pTextureDesc->setTextureType(MTL::TextureTypeCubeArray);
            pTextureDesc->setHeight(width);
            pTextureDesc->setDepth(1);
            pTextureDesc->setArrayLength((depth > 0 ? depth : 6) / 6);
            break;
        default: {
            uint32_t arrLen = depth > 0 ? depth : 1;
            if (arrLen > 1) {
                pTextureDesc->setTextureType(MTL::TextureType2DArray);
            } else {
                pTextureDesc->setTextureType(
                    samples > 1 ? MTL::TextureType2DMultisample : MTL::TextureType2D);
            }
            pTextureDesc->setDepth(1);
            pTextureDesc->setArrayLength(arrLen);
            break;
        }
    }

    MTL::TextureUsage mtlUsage = MTL::TextureUsageUnknown;
    const int u = static_cast<int>(usageMode);
    if (u & static_cast<int>(TextureUsage::textureBinding))
        mtlUsage |= MTL::TextureUsageShaderRead;
    if (u & static_cast<int>(TextureUsage::storageBinding))
        mtlUsage |= MTL::TextureUsageShaderWrite;
    if (u & static_cast<int>(TextureUsage::renderTarget))
        mtlUsage |= MTL::TextureUsageRenderTarget;
    pTextureDesc->setUsage(mtlUsage);

    MTL::Texture *pTexture = dev->newTexture(pTextureDesc);
    pTextureDesc->release();
    if (pTexture == nullptr) return nullptr;
    
    auto *deviceData = static_cast<MetalDeviceData *>(native);
    deviceData->textureCount++;
    
    // Phase 2: Track texture memory
    uint64_t allocatedSize = pTexture->allocatedSize();
    uint64_t newTextureBytes = deviceData->textureBytes.fetch_add(allocatedSize) + allocatedSize;
    
    // Update peak if needed
    uint64_t currentPeak = deviceData->peakTextureBytes.load();
    while (newTextureBytes > currentPeak && !deviceData->peakTextureBytes.compare_exchange_weak(currentPeak, newTextureBytes)) {
        // Retry if another thread updated the peak
    }
    
    // Update total peak
    uint64_t totalBytes = deviceData->bufferBytes.load() + deviceData->textureBytes.load() + 
                          deviceData->accelerationStructureBytes.load() + deviceData->querySetBytes.load();
    uint64_t currentTotalPeak = deviceData->peakTotalBytes.load();
    while (totalBytes > currentTotalPeak && !deviceData->peakTotalBytes.compare_exchange_weak(currentTotalPeak, totalBytes)) {
        // Retry if another thread updated the peak
    }
    
    auto handle = new MetalTextureHandle{pTexture, allocatedSize, deviceData};
    return std::shared_ptr<Texture>(new Texture(handle));
}

std::shared_ptr<Buffer> Device::createBuffer(uint64_t size, BufferUsage usage) {
    MetalAutoreleasePool pool;
    auto *dev = static_cast<MetalDeviceData *>(native)->device;
    MTL::ResourceOptions options;
    const int u = static_cast<int>(usage);
    if (u & (static_cast<int>(BufferUsage::mapRead) | static_cast<int>(BufferUsage::mapWrite))) {
        options = MTL::ResourceStorageModeShared;
    } else {
#if TARGET_OS_IOS || TARGET_OS_SIMULATOR
        // MTLResourceStorageModeManaged is macOS-only; use Shared on iOS/Simulator.
        options = MTL::ResourceStorageModeShared;
#else
        options = MTL::ResourceStorageModeManaged;
#endif
    }
    MTL::Buffer *pBuffer = dev->newBuffer(size, options);
    if (pBuffer == nullptr) return nullptr;
    
    auto *deviceData = static_cast<MetalDeviceData *>(native);
    deviceData->bufferCount++;
    
    // Phase 2: Track buffer memory
    // Metal buffers are rounded up to page boundaries, use allocatedSize for accurate tracking
    uint64_t allocatedSize = pBuffer->allocatedSize();
    uint64_t newBufferBytes = deviceData->bufferBytes.fetch_add(allocatedSize) + allocatedSize;
    
    // Update peak if needed
    uint64_t currentPeak = deviceData->peakBufferBytes.load();
    while (newBufferBytes > currentPeak && !deviceData->peakBufferBytes.compare_exchange_weak(currentPeak, newBufferBytes)) {
        // Retry if another thread updated the peak
    }
    
    // Update total peak
    uint64_t totalBytes = deviceData->bufferBytes.load() + deviceData->textureBytes.load() + 
                          deviceData->accelerationStructureBytes.load() + deviceData->querySetBytes.load();
    uint64_t currentTotalPeak = deviceData->peakTotalBytes.load();
    while (totalBytes > currentTotalPeak && !deviceData->peakTotalBytes.compare_exchange_weak(currentTotalPeak, totalBytes)) {
        // Retry if another thread updated the peak
    }
    
    auto handle = new MetalBufferHandle(pBuffer, allocatedSize, deviceData);
    const int copyUses = static_cast<int>(BufferUsage::mapRead) | static_cast<int>(BufferUsage::copyDst) |
                         static_cast<int>(BufferUsage::copySrc) | static_cast<int>(BufferUsage::queryResolve);
    handle->onlyCopies = (u & static_cast<int>(BufferUsage::mapRead)) && !(u & ~copyUses);
    return std::shared_ptr<Buffer>(new Buffer(handle));
}

std::shared_ptr<ShaderModule> Device::createShaderModule(const uint8_t *buffer, uint64_t size) {
    MetalAutoreleasePool pool;
    auto *data = new MetalShaderModuleData{ std::vector<uint8_t>(buffer, buffer + size) };
    
    auto *deviceData = static_cast<MetalDeviceData *>(native);
    deviceData->shaderModuleCount++;
    
    return std::shared_ptr<ShaderModule>(new ShaderModule(data));
}

std::shared_ptr<ShaderModule> Device::createShaderModule(const char *wgslSource) {
    MetalAutoreleasePool pool;
    (void)wgslSource;
    return nullptr; // WGSL not supported on Metal backend
}

namespace {
// A library function, specialized with `constants` (function constants)
// when there are any. The caller releases it.
MTL::Function* newSpecializedFunction(MTL::Library* library, const std::string& entryPoint,
                                      const std::vector<ShaderConstant>& constants) {
    auto* name = NS::String::string(entryPoint.c_str(), NS::UTF8StringEncoding);
    if (constants.empty()) {
        // A function that declares function constants must be specialized
        // even with none set (they're then undefined:
        // is_function_constant_defined() picks the shader's default).
        auto* plain = library->newFunction(name);
        if (!plain || !plain->functionConstantsDictionary() || plain->functionConstantsDictionary()->count() == 0) {
            return plain;
        }
        plain->release();
    }
    auto* values = MTL::FunctionConstantValues::alloc()->init();
    for (const auto& c : constants) {
        switch (c.type) {
            case ShaderConstantType::boolean: {
                const bool v = c.value != 0.0;
                values->setConstantValue(&v, MTL::DataTypeBool, c.id);
                break;
            }
            case ShaderConstantType::int32: {
                const int32_t v = static_cast<int32_t>(c.value);
                values->setConstantValue(&v, MTL::DataTypeInt, c.id);
                break;
            }
            case ShaderConstantType::uint32: {
                const uint32_t v = static_cast<uint32_t>(c.value);
                values->setConstantValue(&v, MTL::DataTypeUInt, c.id);
                break;
            }
            case ShaderConstantType::float32: {
                const float v = static_cast<float>(c.value);
                values->setConstantValue(&v, MTL::DataTypeFloat, c.id);
                break;
            }
        }
    }
    NS::Error* error = nullptr;
    auto* fn = library->newFunction(name, values, &error);
    values->release();
    if (!fn && error) {
        std::fprintf(stderr, "[campello_gpu] specializing %s failed: %s\n", entryPoint.c_str(),
                     error->localizedDescription()->utf8String());
    }
    return fn;
}
}  // namespace

std::shared_ptr<RenderPipeline> Device::createRenderPipeline(const RenderPipelineDescriptor &descriptor) {
    // No advanced blend operations here (Feature::advancedBlendOperations).
    if (usesAdvancedBlendOperation(descriptor.fragment)) return nullptr;
    detail::WaitScope wait("Device::createRenderPipeline");  // for the shader compiler
    MetalAutoreleasePool pool;
    auto *dev = static_cast<MetalDeviceData *>(native)->device;
    auto *pipelineDesc = MTL::RenderPipelineDescriptor::alloc()->init();

    auto compileModule = [&](ShaderModule *module) -> MTL::Library * {
        auto *data = static_cast<MetalShaderModuleData *>(module->native);
        dispatch_data_t dispData = dispatch_data_create(
            data->bytes.data(), data->bytes.size(), nullptr, DISPATCH_DATA_DESTRUCTOR_DEFAULT);
        NS::Error *err    = nullptr;
        auto      *lib    = dev->newLibrary(dispData, &err);
        dispatch_release(dispData);
        if (!lib && err)
            std::cerr << "createRenderPipeline: " << err->localizedDescription()->utf8String() << std::endl;
        return lib;
    };

    // A vertex shader is required; return nullptr if missing.
    if (!descriptor.vertex.module) { pipelineDesc->release(); return nullptr; }

    // Vertex function
    if (descriptor.vertex.module) {
        auto *library = compileModule(descriptor.vertex.module.get());
        if (!library) { pipelineDesc->release(); return nullptr; }
        auto *fn = newSpecializedFunction(library, descriptor.vertex.entryPoint, descriptor.vertex.constants);
        pipelineDesc->setVertexFunction(fn);
        if (fn) fn->release();
        library->release();
    }

    // Fragment function + color attachments
    if (descriptor.fragment && descriptor.fragment->module) {
        auto *library = compileModule(descriptor.fragment->module.get());
        if (!library) { pipelineDesc->release(); return nullptr; }
        auto *fn = newSpecializedFunction(library, descriptor.fragment->entryPoint, descriptor.fragment->constants);
        pipelineDesc->setFragmentFunction(fn);
        if (fn) fn->release();
        library->release();

        for (size_t i = 0; i < descriptor.fragment->targets.size(); i++) {
            const auto& cs = descriptor.fragment->targets[i];
            auto* ca = pipelineDesc->colorAttachments()->object(i);
            ca->setPixelFormat((MTL::PixelFormat)cs.format);
            if (cs.blend) {
                ca->setBlendingEnabled(true);
                ca->setRgbBlendOperation(          (MTL::BlendOperation)cs.blend->color.operation);
                ca->setSourceRGBBlendFactor(       (MTL::BlendFactor)   cs.blend->color.srcFactor);
                ca->setDestinationRGBBlendFactor(  (MTL::BlendFactor)   cs.blend->color.dstFactor);
                ca->setAlphaBlendOperation(        (MTL::BlendOperation)cs.blend->alpha.operation);
                ca->setSourceAlphaBlendFactor(     (MTL::BlendFactor)   cs.blend->alpha.srcFactor);
                ca->setDestinationAlphaBlendFactor((MTL::BlendFactor)   cs.blend->alpha.dstFactor);
            }
        }
    }

    // Depth and stencil attachment pixel formats. A combined format
    // (depth24plus_stencil8, depth32float_stencil8) is both: Metal checks
    // each against the render pass's attachment, so a stencil-tested
    // pipeline with only the depth format set fails validation
    // ("render pipeline's pixelFormat (MTLPixelFormatInvalid) does not
    // match the framebuffer's"). A pure stencil8 is stencil only.
    if (descriptor.depthStencil) {
        const PixelFormat format = descriptor.depthStencil->format;
        const MTL::PixelFormat mtlFormat = toMTLPixelFormat(dev, format);
        const bool hasStencil = format == PixelFormat::stencil8 ||
                                format == PixelFormat::depth24plus_stencil8 ||
                                format == PixelFormat::depth32float_stencil8;
        if (format != PixelFormat::stencil8) pipelineDesc->setDepthAttachmentPixelFormat(mtlFormat);
        if (hasStencil) pipelineDesc->setStencilAttachmentPixelFormat(mtlFormat);
    }

    // MSAA sample count -- must match every attachment's sample count in any
    // render pass this pipeline is used with (see RenderPipelineDescriptor::
    // sampleCount's doc comment).
    pipelineDesc->setSampleCount(descriptor.sampleCount);

    // Vertex descriptor
    if (!descriptor.vertex.buffers.empty()) {
        auto *vertexDesc = MTL::VertexDescriptor::alloc()->init();
        for (size_t bufIdx = 0; bufIdx < descriptor.vertex.buffers.size(); bufIdx++) {
            const auto &layout = descriptor.vertex.buffers[bufIdx];
            vertexDesc->layouts()->object(bufIdx)->setStride((NS::UInteger)layout.arrayStride);
            vertexDesc->layouts()->object(bufIdx)->setStepFunction(
                layout.stepMode == StepMode::instance
                    ? MTL::VertexStepFunctionPerInstance
                    : MTL::VertexStepFunctionPerVertex);
            for (const auto &attr : layout.attributes) {
                auto *attrDesc = vertexDesc->attributes()->object(attr.shaderLocation);
                attrDesc->setBufferIndex(bufIdx);
                attrDesc->setOffset(attr.offset);
                attrDesc->setFormat(toMTLVertexFormat(attr.componentType, attr.accessorType, attr.normalized));
            }
        }
        pipelineDesc->setVertexDescriptor(vertexDesc);
        vertexDesc->release();
    }

    NS::Error *error       = nullptr;
    auto *pipelineState    = dev->newRenderPipelineState(pipelineDesc, &error);
    pipelineDesc->release();
    if (!pipelineState) {
        if (error) std::cerr << "createRenderPipeline: "
                             << error->localizedDescription()->utf8String() << std::endl;
        return nullptr;
    }

    // Create a MTLDepthStencilState when depth testing is requested.
    // This is a separate object from MTLRenderPipelineState and must be set
    // on the encoder via setDepthStencilState: for depth testing to work.
    MTL::DepthStencilState *depthStencilState = nullptr;
    if (descriptor.depthStencil) {
        const auto &ds = *descriptor.depthStencil;
        auto *dsDesc = MTL::DepthStencilDescriptor::alloc()->init();
        dsDesc->setDepthWriteEnabled(ds.depthWriteEnabled);
        dsDesc->setDepthCompareFunction(toMTLCompare(ds.depthCompare));

        // Stencil testing/writes are configured on separate per-face
        // MTL::StencilDescriptor objects -- previously never populated here,
        // so `stencilFront`/`stencilBack` were silently ignored and every
        // pipeline requesting stencil ops got Metal's default nil (no
        // stencil test, no stencil writes) behavior instead.
        if (ds.stencilFront) {
            auto *front = toMTLStencilDescriptor(*ds.stencilFront);
            front->setReadMask(ds.stencilReadMask);
            front->setWriteMask(ds.stencilWriteMask);
            dsDesc->setFrontFaceStencil(front);
            front->release();
        }
        if (ds.stencilBack) {
            auto *back = toMTLStencilDescriptor(*ds.stencilBack);
            back->setReadMask(ds.stencilReadMask);
            back->setWriteMask(ds.stencilWriteMask);
            dsDesc->setBackFaceStencil(back);
            back->release();
        }

        depthStencilState = dev->newDepthStencilState(dsDesc);
        dsDesc->release();
    }

    MTL::CullMode cullMode = MTL::CullModeNone;
    switch (descriptor.cullMode) {
        case CullMode::back:  cullMode = MTL::CullModeBack;  break;
        case CullMode::front: cullMode = MTL::CullModeFront; break;
        default:              cullMode = MTL::CullModeNone;  break;
    }
    const MTL::Winding winding = (descriptor.frontFace == FrontFace::cw)
        ? MTL::WindingClockwise
        : MTL::WindingCounterClockwise;

    MTL::PrimitiveType primitiveType = MTL::PrimitiveTypeTriangle;
    switch (descriptor.topology) {
        case PrimitiveTopology::pointList:     primitiveType = MTL::PrimitiveTypePoint;         break;
        case PrimitiveTopology::lineList:      primitiveType = MTL::PrimitiveTypeLine;          break;
        case PrimitiveTopology::lineStrip:     primitiveType = MTL::PrimitiveTypeLineStrip;     break;
        case PrimitiveTopology::triangleList:  primitiveType = MTL::PrimitiveTypeTriangle;      break;
        case PrimitiveTopology::triangleStrip: primitiveType = MTL::PrimitiveTypeTriangleStrip; break;
    }

    auto *handle = new MetalRenderPipelineData{ pipelineState, depthStencilState, cullMode, winding, primitiveType };
    
    auto *deviceData = static_cast<MetalDeviceData *>(native);
    deviceData->renderPipelineCount++;
    
    return std::shared_ptr<RenderPipeline>(new RenderPipeline(handle));
}

std::shared_ptr<ComputePipeline> Device::createComputePipeline(const ComputePipelineDescriptor &descriptor) {
    detail::WaitScope wait("Device::createComputePipeline");  // for the shader compiler
    MetalAutoreleasePool pool;
    auto *dev = static_cast<MetalDeviceData *>(native)->device;
    if (!descriptor.compute.module) return nullptr;

    auto *smData   = static_cast<MetalShaderModuleData *>(descriptor.compute.module->native);
    dispatch_data_t dispData = dispatch_data_create(
        smData->bytes.data(), smData->bytes.size(), nullptr, DISPATCH_DATA_DESTRUCTOR_DEFAULT);
    NS::Error *compileError = nullptr;
    auto *library = dev->newLibrary(dispData, &compileError);
    dispatch_release(dispData);
    if (!library) {
        if (compileError) std::cerr << "createComputePipeline: "
                                    << compileError->localizedDescription()->utf8String() << std::endl;
        return nullptr;
    }
    auto *funcName = NS::String::string(descriptor.compute.entryPoint.c_str(), NS::UTF8StringEncoding);
    auto *function = library->newFunction(funcName);
    library->release();
    if (!function) return nullptr;

    NS::Error *error      = nullptr;
    auto *pipelineState   = dev->newComputePipelineState(function, &error);
    function->release();
    if (!pipelineState) {
        if (error) std::cerr << "createComputePipeline: "
                             << error->localizedDescription()->utf8String() << std::endl;
        return nullptr;
    }
    
    auto *deviceData = static_cast<MetalDeviceData *>(native);
    deviceData->computePipelineCount++;
    
    auto computePipeline = std::shared_ptr<ComputePipeline>(new ComputePipeline(pipelineState));
    computePipeline->declaredSize = descriptor.compute.workgroupSize;
    return computePipeline;
}

std::shared_ptr<BindGroupLayout> Device::createBindGroupLayout(const BindGroupLayoutDescriptor &descriptor) {
    MetalAutoreleasePool pool;
    auto *deviceData = static_cast<MetalDeviceData *>(native);
    deviceData->bindGroupLayoutCount++;
    auto *data = new MetalBindGroupLayoutData{ descriptor.entries };
    return std::shared_ptr<BindGroupLayout>(new BindGroupLayout(data));
}

std::shared_ptr<BindGroup> Device::createBindGroup(const BindGroupDescriptor &descriptor, bool persistent) {
    MetalAutoreleasePool pool;
    auto *data = new MetalBindGroupData{};
    data->entries = descriptor.entries;
    if (descriptor.layout && descriptor.layout->native) {
        auto *layoutData = static_cast<MetalBindGroupLayoutData *>(descriptor.layout->native);
        for (const auto &entry : layoutData->entries) {
            data->visibility[entry.binding] = entry.visibility;
        }
    }

    auto *deviceData = static_cast<MetalDeviceData *>(native);
    deviceData->bindGroupCount++;

    return std::shared_ptr<BindGroup>(new BindGroup(data));
}

std::shared_ptr<PipelineLayout> Device::createPipelineLayout(const PipelineLayoutDescriptor &descriptor) {
    MetalAutoreleasePool pool;
    // Metal uses implicit pipeline layout; no separate object is required.
    auto *deviceData = static_cast<MetalDeviceData *>(native);
    auto *data = new MetalPipelineLayoutData();
    data->bindGroupLayouts = descriptor.bindGroupLayouts;
    deviceData->pipelineLayoutCount++;
    return std::shared_ptr<PipelineLayout>(new PipelineLayout(data));
}

std::shared_ptr<Sampler> Device::createSampler(const SamplerDescriptor &descriptor) {
    MetalAutoreleasePool pool;
    auto *dev  = static_cast<MetalDeviceData *>(native)->device;
    auto *desc = MTL::SamplerDescriptor::alloc()->init();

    desc->setSAddressMode(toMTLAddressMode(descriptor.addressModeU));
    desc->setTAddressMode(toMTLAddressMode(descriptor.addressModeV));
    desc->setRAddressMode(toMTLAddressMode(descriptor.addressModeW));
    desc->setMinFilter(toMTLFilter(descriptor.minFilter));
    desc->setMagFilter(toMTLFilter(descriptor.magFilter));
    desc->setMipFilter(toMTLMipFilter(descriptor.minFilter));
    desc->setLodMinClamp((float)descriptor.lodMinClamp);
    desc->setLodMaxClamp((float)descriptor.lodMaxClamp);
    desc->setMaxAnisotropy((NS::UInteger)std::max(1.0, descriptor.maxAnisotropy));
    if (descriptor.compare) {
        desc->setCompareFunction(toMTLCompare(*descriptor.compare));
    }

    auto *samplerState = dev->newSamplerState(desc);
    desc->release();
    if (!samplerState) return nullptr;
    
    auto *deviceData = static_cast<MetalDeviceData *>(native);
    deviceData->samplerCount++;
    
    return std::shared_ptr<Sampler>(new Sampler(samplerState));
}

std::shared_ptr<QuerySet> Device::createQuerySet(const QuerySetDescriptor &descriptor) {
    MetalAutoreleasePool pool;
    auto *dev = static_cast<MetalDeviceData *>(native)->device;
    // Use a shared buffer to store occlusion/timestamp query results (8 bytes per slot).
    auto *buffer = dev->newBuffer(
        descriptor.count * sizeof(uint64_t), MTL::ResourceStorageModeShared);
    if (!buffer) return nullptr;
    
    auto *deviceData = static_cast<MetalDeviceData *>(native);
    deviceData->querySetCount++;
    
    return std::shared_ptr<QuerySet>(new QuerySet(buffer));
}

std::shared_ptr<CommandEncoder> Device::createCommandEncoder() {
    return newCommandEncoder(true);
}

std::shared_ptr<CommandEncoder> Device::tryCreateCommandEncoder() {
    return newCommandEncoder(false);
}

size_t Device::processEvents() {
    MetalAutoreleasePool pool;
    auto *deviceData = static_cast<MetalDeviceData *>(native);
    deviceData->flushUploads();
    return deviceData->events.process();
}

std::shared_ptr<CommandEncoder> Device::newCommandEncoder(bool mayWait) {
    MetalAutoreleasePool pool;
    auto *deviceData = static_cast<MetalDeviceData *>(native);
    {
        MetalPacing &pacing = *deviceData->pacing;
        std::unique_lock<std::mutex> lock(pacing.mutex);
        auto room = [&] { return pacing.unfinished < MetalPacing::kMaxUnfinished; };
        if (!room()) {
            if (!mayWait) return nullptr;
            detail::WaitScope wait("Device::createCommandEncoder");
            pacing.cv.wait(lock, room);
        }
    }
    auto *cmdBuffer  = deviceData->commandQueue->commandBuffer();
    if (!cmdBuffer) return nullptr;
    cmdBuffer->retain();
    auto encoder = std::shared_ptr<CommandEncoder>(new CommandEncoder(cmdBuffer));
    encoder->device = deviceData;
    return encoder;
}

void Device::submit(std::shared_ptr<CommandBuffer> commandBuffer) {
    submit(std::move(commandBuffer), nullptr);
}

void Device::submit(std::shared_ptr<CommandBuffer> commandBuffer,
                    std::shared_ptr<Fence> signalFence) {
    MetalAutoreleasePool pool;
    auto *deviceData = static_cast<MetalDeviceData *>(native);
    auto *cmdBuf     = static_cast<MTL::CommandBuffer *>(commandBuffer->native);

    // If a drawable was scheduled via scheduleNextPresent(), attach it to this
    // command buffer before committing.  Metal then presents the drawable at
    // the next vsync AFTER the GPU finishes, preventing "present before render"
    // artefacts.  The drawable was retained by scheduleNextPresent(), so release
    // it after attaching it to the command buffer.
    //
    // pendingPresentDrawableMutex guards this read-release-null sequence
    // against a concurrent scheduleNextPresent() call from another thread
    // (the UI thread calls scheduleNextPresent(nullptr) from drawInMTKView:
    // whenever a frame is skipped) -- see the field's doc comment in
    // common.hpp for why an unsynchronized race here double-releases the
    // drawable.
    {
        std::lock_guard<std::mutex> lock(deviceData->pendingPresentDrawableMutex);
        if (deviceData->pendingPresentDrawable) {
            auto *drawable = static_cast<MTL::Drawable *>(deviceData->pendingPresentDrawable);
            cmdBuf->presentDrawable(drawable);
            drawable->release();
            deviceData->pendingPresentDrawable = nullptr;
        }
    }

    // Reset the fence before submitting so wait() blocks until *this*
    // submission completes, mirroring the Vulkan backend's vkResetFences
    // call. Without this, a freshly created (or previously-signaled,
    // reused) fence's wait() would return immediately instead of tracking
    // the new submission.
    if (signalFence && signalFence->native) {
        auto *fenceData = static_cast<MetalFenceData *>(signalFence->native);
        fenceData->signaled.store(false, std::memory_order_release);
    }

    // Capture shared_ptr so the fence stays alive until the GPU finishes.
    {
        std::lock_guard<std::mutex> lock(deviceData->pacing->mutex);
        ++deviceData->pacing->unfinished;
    }
    cmdBuf->addCompletedHandler([signalFence, pacing = deviceData->pacing](MTL::CommandBuffer* buf) {
        pacing->finished();
        if (!signalFence) return;
        auto *fenceData = static_cast<MetalFenceData *>(signalFence->native);
        if (!fenceData) return;
        // Metal calls the completed handler on failure (timeout, page fault,
        // device removed, ...) exactly as on success -- status() distinguishes
        // the two. See MetalFenceData::failed's doc comment for why this
        // matters: without checking it, a failed submission signals its fence
        // just like a successful one.
        if (buf->status() == MTL::CommandBufferStatusError) {
            // Capture the real reason (distinguishes e.g. a genuine execution
            // timeout from an out-of-memory or invalid-resource failure, which
            // would need a very different fix) before signaling -- see
            // MetalFenceData::failureReason's doc comment for the ordering
            // requirement.
            auto *err = buf->error();
            fenceData->failureReason = (err && err->localizedDescription())
                ? err->localizedDescription()->utf8String()
                : "(no NS::Error detail available)";
            fenceData->failed.store(true, std::memory_order_release);
        }
        fenceData->signal();
    });

    deviceData->commit(cmdBuf);
    deviceData->commandsSubmitted++;
}

void Device::scheduleNextPresent(void* nativeDrawable) {
    MetalAutoreleasePool pool;
    auto *deviceData = static_cast<MetalDeviceData *>(native);

    // Called from both the raster thread (real per-frame drawable) and the
    // UI thread (nullptr, from drawInMTKView:'s skipped-frame path) -- see
    // pendingPresentDrawable's doc comment in common.hpp.
    std::lock_guard<std::mutex> lock(deviceData->pendingPresentDrawableMutex);

    // Release any previously scheduled drawable that was not consumed.
    if (deviceData->pendingPresentDrawable) {
        static_cast<MTL::Drawable *>(deviceData->pendingPresentDrawable)->release();
    }

    if (nativeDrawable) {
        auto *drawable = static_cast<MTL::Drawable *>(nativeDrawable);
        drawable->retain();
        deviceData->pendingPresentDrawable = drawable;
    } else {
        deviceData->pendingPresentDrawable = nullptr;
    }
}

void Device::waitForIdle() {
    MetalAutoreleasePool pool;
    auto *deviceData = static_cast<MetalDeviceData *>(native);
    // Commit an empty sentinel command buffer on the same queue and wait for it.
    // Metal executes command buffers in order within a queue, so when this
    // sentinel completes all previously committed buffers are guaranteed done.
    // commandBuffer() returns an autoreleased object; retain() to take ownership,
    // then release() after we're finished (mirrors createCommandEncoder pattern).
    MTL::CommandBuffer *sentinel = deviceData->commandQueue->commandBuffer();
    if (sentinel) {
        sentinel->retain();
        deviceData->commit(sentinel);
        waitUntilFinished(sentinel, "Device::waitForIdle");
        sentinel->release();
    }
}

std::shared_ptr<Fence> Device::createFence() {
    MetalAutoreleasePool pool;
    auto *fenceData = new MetalFenceData();
    return std::shared_ptr<Fence>(new Fence(fenceData));
}

std::shared_ptr<TextureView> Device::getSwapchainTextureView() {
    // On Metal the swapchain is managed by MTKView. Use TextureView::fromNative()
    // with the CAMetalDrawable's texture instead.
    return nullptr;
}

PixelFormat Device::getSwapchainPixelFormat() const noexcept {
    // Metal's swapchain (the MTKView/CAMetalLayer) is owned and configured
    // entirely outside this library -- see getSwapchainTextureView() above
    // -- so there's no per-Device swapchain state to inspect here. Every
    // consumer of this backend sets MTKView.colorPixelFormat to
    // MTLPixelFormatBGRA8Unorm (see examples/apple's Renderer.mm), matching
    // what callers building offscreen composite textures already assume —
    // see this method's doc comment in device.hpp — so that's the fixed
    // answer for every Metal device, not something queried per-instance.
    return PixelFormat::bgra8unorm;
}

std::string getVersion() {
    return std::to_string(campello_gpu_VERSION_MAJOR) + "." +
           std::to_string(campello_gpu_VERSION_MINOR) + "." +
           std::to_string(campello_gpu_VERSION_PATCH);
}

// ---------------------------------------------------------------------------
// Ray tracing factory methods
// ---------------------------------------------------------------------------

std::shared_ptr<AccelerationStructure> Device::createBottomLevelAccelerationStructure(
    const BottomLevelAccelerationStructureDescriptor &descriptor)
{
    MetalAutoreleasePool pool;
    auto *dev = static_cast<MetalDeviceData *>(native)->device;
    if (!dev->supportsRaytracing()) return nullptr;
    if (descriptor.geometries.empty()) return nullptr;

    auto bufToMTL = [](const std::shared_ptr<Buffer> &b) -> MTL::Buffer * {
        if (!b) return nullptr;
        auto *handle = static_cast<MetalBufferHandle *>(b->native);
        return handle ? handle->buffer : nullptr;
    };
    auto *primDesc = makePrimASDescriptor(descriptor, bufToMTL);
    auto sizes     = dev->accelerationStructureSizes(primDesc);
    auto *as       = dev->newAccelerationStructure(sizes.accelerationStructureSize);
    primDesc->release();

    if (!as) return nullptr;

    auto *handle = new MetalAccelerationStructureData{
        as,
        static_cast<uint64_t>(sizes.buildScratchBufferSize),
        static_cast<uint64_t>(sizes.refitScratchBufferSize)
    };
    if (static_cast<int>(descriptor.buildFlags) & static_cast<int>(AccelerationStructureBuildFlag::allowCompaction))
        handle->compactedSize = dev->newBuffer(sizeof(uint32_t), MTL::ResourceStorageModeShared);
    
    auto *deviceData = static_cast<MetalDeviceData *>(native);
    deviceData->accelerationStructureCount++;
    
    return std::shared_ptr<AccelerationStructure>(new AccelerationStructure(handle));
}

std::shared_ptr<AccelerationStructure> Device::createTopLevelAccelerationStructure(
    const TopLevelAccelerationStructureDescriptor &descriptor)
{
    MetalAutoreleasePool pool;
    auto *dev = static_cast<MetalDeviceData *>(native)->device;
    if (!dev->supportsRaytracing()) return nullptr;
    if (descriptor.instances.empty()) return nullptr;

    auto asToMTLData = [](const std::shared_ptr<AccelerationStructure> &a) {
        return static_cast<MetalAccelerationStructureData *>(a->native);
    };
    auto [instanceDesc, instanceBuf] = makeInstanceASDescriptor(dev, descriptor, asToMTLData);
    if (!instanceDesc) return nullptr;

    auto sizes = dev->accelerationStructureSizes(instanceDesc);
    auto *as   = dev->newAccelerationStructure(sizes.accelerationStructureSize);
    instanceDesc->release();
    instanceBuf->release();

    if (!as) return nullptr;

    auto *handle = new MetalAccelerationStructureData{
        as,
        static_cast<uint64_t>(sizes.buildScratchBufferSize),
        static_cast<uint64_t>(sizes.refitScratchBufferSize)
    };
    handle->setInstanced(instancedStructures(descriptor, asToMTLData));
    if (static_cast<int>(descriptor.buildFlags) & static_cast<int>(AccelerationStructureBuildFlag::allowCompaction))
        handle->compactedSize = dev->newBuffer(sizeof(uint32_t), MTL::ResourceStorageModeShared);
    
    auto *deviceData = static_cast<MetalDeviceData *>(native);
    deviceData->accelerationStructureCount++;
    
    return std::shared_ptr<AccelerationStructure>(new AccelerationStructure(handle));
}

std::shared_ptr<AccelerationStructure> Device::createCompactedAccelerationStructure(
    std::shared_ptr<AccelerationStructure> source)
{
    MetalAutoreleasePool pool;
    if (!source || !source->native) return nullptr;
    const uint64_t size = source->getCompactedSize();
    if (size == 0) return nullptr;
    auto *src = static_cast<MetalAccelerationStructureData *>(source->native);
    auto *as  = static_cast<MetalDeviceData *>(native)->device->newAccelerationStructure(size);
    if (!as) return nullptr;
    auto *handle = new MetalAccelerationStructureData{as, src->buildScratchSize, src->updateScratchSize};
    handle->compacted = true;
    handle->setInstanced(src->instanced);  // a top level keeps its instances resident
    static_cast<MetalDeviceData *>(native)->accelerationStructureCount++;
    return std::shared_ptr<AccelerationStructure>(new AccelerationStructure(handle));
}

std::shared_ptr<RayTracingPipeline> Device::createRayTracingPipeline(
    const RayTracingPipelineDescriptor &descriptor)
{
    detail::WaitScope wait("Device::createRayTracingPipeline");  // for the shader compiler
    MetalAutoreleasePool pool;
    auto *dev = static_cast<MetalDeviceData *>(native)->device;
    if (!dev->supportsRaytracing()) return nullptr;
    if (!descriptor.rayGeneration.module) return nullptr;

    // Helper: compile a ShaderModule to a MTL::Library.
    auto compileLib = [&](ShaderModule *sm) -> MTL::Library * {
        auto *data = static_cast<MetalShaderModuleData *>(sm->native);
        dispatch_data_t dd = dispatch_data_create(
            data->bytes.data(), data->bytes.size(), nullptr, DISPATCH_DATA_DESTRUCTOR_DEFAULT);
        NS::Error *err = nullptr;
        auto *lib = dev->newLibrary(dd, &err);
        dispatch_release(dd);
        if (!lib && err)
            std::cerr << "createRayTracingPipeline: "
                      << err->localizedDescription()->utf8String() << std::endl;
        return lib;
    };

    // Compile ray generation shader.
    auto *rgLib = compileLib(descriptor.rayGeneration.module.get());
    if (!rgLib) return nullptr;
    auto *rgFuncName = NS::String::string(
        descriptor.rayGeneration.entryPoint.c_str(), NS::UTF8StringEncoding);
    auto *rgFunc = rgLib->newFunction(rgFuncName);
    rgLib->release();
    if (!rgFunc) return nullptr;

    // Collect intersection functions from hit groups.
    // Store (hitGroupIndex, MTL::Function*) pairs for IFT population later.
    struct IntersectionEntry { size_t index; MTL::Function *func; };
    std::vector<IntersectionEntry> isFuncs;

    std::vector<NS::Object *> linkedFuncObjects;
    for (size_t i = 0; i < descriptor.hitGroups.size(); i++) {
        const auto &hg = descriptor.hitGroups[i];
        if (!hg.intersection || !hg.intersection->module) continue;

        auto *isLib = compileLib(hg.intersection->module.get());
        if (!isLib) continue;
        auto *isFuncName = NS::String::string(
            hg.intersection->entryPoint.c_str(), NS::UTF8StringEncoding);
        auto *isFunc = isLib->newFunction(isFuncName);
        isLib->release();
        if (!isFunc) continue;

        linkedFuncObjects.push_back(isFunc);
        isFuncs.push_back({ i, isFunc });
    }

    // Build compute pipeline descriptor.
    auto *pipelineDesc = MTL::ComputePipelineDescriptor::alloc()->init();
    pipelineDesc->setComputeFunction(rgFunc);
    rgFunc->release();

    if (!linkedFuncObjects.empty()) {
        auto *linkedFuncsArray = NS::Array::array(
            linkedFuncObjects.data(),
            static_cast<NS::UInteger>(linkedFuncObjects.size()));
        auto *linked = MTL::LinkedFunctions::alloc()->init();
        linked->setFunctions(linkedFuncsArray);
        pipelineDesc->setLinkedFunctions(linked);
        linked->release();
    }

    NS::Error *err = nullptr;
    auto *pipelineState = dev->newComputePipelineState(
        pipelineDesc, MTL::PipelineOptionNone, nullptr, &err);
    pipelineDesc->release();
    if (!pipelineState) {
        if (err)
            std::cerr << "createRayTracingPipeline PSO: "
                      << err->localizedDescription()->utf8String() << std::endl;
        for (auto &e : isFuncs) e.func->release();
        return nullptr;
    }

    // Create intersection function table if any custom intersection shaders exist.
    MTL::IntersectionFunctionTable *ift = nullptr;
    if (!isFuncs.empty()) {
        auto *iftDesc = MTL::IntersectionFunctionTableDescriptor::alloc()->init();
        iftDesc->setFunctionCount(descriptor.hitGroups.size());
        ift = pipelineState->newIntersectionFunctionTable(iftDesc);
        iftDesc->release();

        if (ift) {
            for (auto &e : isFuncs) {
                auto *handle = pipelineState->functionHandle(e.func);
                if (handle)
                    ift->setFunction(handle, static_cast<NS::UInteger>(e.index));
            }
        }
    }
    for (auto &e : isFuncs) e.func->release();

    auto *rtHandle = new MetalRayTracingPipelineData{
        pipelineState,
        ift,
        pipelineState->threadExecutionWidth(),
        pipelineState->maxTotalThreadsPerThreadgroup()
    };
    
    auto *deviceData2 = static_cast<MetalDeviceData *>(native);
    deviceData2->rayTracingPipelineCount++;
    
    return std::shared_ptr<RayTracingPipeline>(new RayTracingPipeline(rtHandle));
}
