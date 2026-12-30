#define NOMINMAX
#include <functional>
#include <filesystem>
#include <fstream>
#include <random>
#include "campello_gpu_config.h"
// common.hpp pulls in d3d12.h/dxgi1_6.h itself (applying its HMONITOR
// workaround for WINAPI_FAMILY_GAMES builds before dxgi1_6.h is parsed --
// see its doc comment) -- must come before any direct include of those
// headers in this file, not after.
#include "common.hpp"
#include <campello_gpu/device.hpp>
#include <campello_gpu/adapter.hpp>
#include <campello_gpu/buffer.hpp>
#include <campello_gpu/texture.hpp>
#include <campello_gpu/shader_module.hpp>
#include <campello_gpu/render_pipeline.hpp>
#include <campello_gpu/compute_pipeline.hpp>
#include <campello_gpu/bind_group_layout.hpp>
#include <campello_gpu/bind_group.hpp>
#include <campello_gpu/pipeline_layout.hpp>
#include <campello_gpu/sampler.hpp>
#include <campello_gpu/query_set.hpp>
#include <campello_gpu/command_encoder.hpp>
#include <campello_gpu/descriptors/render_pipeline_descriptor.hpp>
#include <campello_gpu/descriptors/compute_pipeline_descriptor.hpp>
#include <campello_gpu/descriptors/bind_group_layout_descriptor.hpp>
#include <campello_gpu/descriptors/bind_group_descriptor.hpp>
#include <campello_gpu/descriptors/pipeline_layout_descriptor.hpp>
#include <campello_gpu/descriptors/sampler_descriptor.hpp>
#include <campello_gpu/descriptors/query_set_descriptor.hpp>
#include <campello_gpu/constants/query_set_type.hpp>
#include <campello_gpu/constants/buffer_usage.hpp>
#include <campello_gpu/constants/feature.hpp>
#include <campello_gpu/acceleration_structure.hpp>
#include <campello_gpu/ray_tracing_pipeline.hpp>
#include <campello_gpu/descriptors/bottom_level_acceleration_structure_descriptor.hpp>
#include <campello_gpu/descriptors/top_level_acceleration_structure_descriptor.hpp>
#include <campello_gpu/descriptors/ray_tracing_pipeline_descriptor.hpp>
#include <campello_gpu/constants/acceleration_structure_build_flag.hpp>
#include <campello_gpu/constants/index_format.hpp>
#include <iostream>
#include <algorithm>
#include <cstdlib>
#include <cstring>

using namespace systems::leal::campello_gpu;

// Backs validationErrorCount()/resetValidationErrorCount(): the debug
// layer's ERROR and CORRUPTION messages, counted as drainDebugMessages()
// reads them (debug builds; release builds have no debug layer: 0).
static std::atomic<uint64_t> g_validationErrorCount{0};

namespace systems::leal::campello_gpu {
    uint64_t validationErrorCount() { return g_validationErrorCount.load(std::memory_order_relaxed); }
    void resetValidationErrorCount() { g_validationErrorCount.store(0, std::memory_order_relaxed); }
}

#ifdef _DEBUG
// Drains and prints every pending D3D12 debug-layer message (see
// DeviceData::infoQueue's doc comment for why this polls instead of using
// ID3D12InfoQueue1's callback). Called once per submit() — best-effort:
// submit() doesn't wait for the GPU, so messages from THIS
// frame's GPU work may not be queued yet; this still drains whatever has
// accumulated from prior frames' work.
static void drainDebugMessages(DeviceData* d) {
    if (!d->infoQueue) return;
    UINT64 n = d->infoQueue->GetNumStoredMessages();
    for (UINT64 i = 0; i < n; ++i) {
        SIZE_T len = 0;
        d->infoQueue->GetMessage(i, nullptr, &len);
        if (len == 0) continue;
        std::vector<uint8_t> buf(len);
        auto* msg = reinterpret_cast<D3D12_MESSAGE*>(buf.data());
        if (SUCCEEDED(d->infoQueue->GetMessage(i, msg, &len))) {
            if (msg->Severity == D3D12_MESSAGE_SEVERITY_ERROR || msg->Severity == D3D12_MESSAGE_SEVERITY_CORRUPTION)
                g_validationErrorCount.fetch_add(1, std::memory_order_relaxed);
            std::cerr << "[D3D12 debug layer] " << msg->pDescription << std::endl;
        }
    }
    d->infoQueue->ClearStoredMessages();
}
#endif

// -----------------------------------------------------------------------
// Format conversion helpers
// -----------------------------------------------------------------------

// toDXGIFormat and isDepthFormat are defined as inline helpers in common.hpp

static D3D12_BLEND toD3D12Blend(BlendFactor f) {
    switch (f) {
        case BlendFactor::zero:             return D3D12_BLEND_ZERO;
        case BlendFactor::one:              return D3D12_BLEND_ONE;
        case BlendFactor::srcColor:         return D3D12_BLEND_SRC_COLOR;
        case BlendFactor::oneMinusSrcColor: return D3D12_BLEND_INV_SRC_COLOR;
        case BlendFactor::srcAlpha:         return D3D12_BLEND_SRC_ALPHA;
        case BlendFactor::oneMinusSrcAlpha: return D3D12_BLEND_INV_SRC_ALPHA;
        case BlendFactor::dstColor:         return D3D12_BLEND_DEST_COLOR;
        case BlendFactor::oneMinusDstColor: return D3D12_BLEND_INV_DEST_COLOR;
        case BlendFactor::dstAlpha:         return D3D12_BLEND_DEST_ALPHA;
        case BlendFactor::oneMinusDstAlpha: return D3D12_BLEND_INV_DEST_ALPHA;
        default:                            return D3D12_BLEND_ONE;
    }
}

static D3D12_BLEND_OP toD3D12BlendOp(BlendOperation op) {
    switch (op) {
        case BlendOperation::add:             return D3D12_BLEND_OP_ADD;
        case BlendOperation::subtract:        return D3D12_BLEND_OP_SUBTRACT;
        case BlendOperation::reverseSubtract: return D3D12_BLEND_OP_REV_SUBTRACT;
        case BlendOperation::min:             return D3D12_BLEND_OP_MIN;
        case BlendOperation::max:             return D3D12_BLEND_OP_MAX;
        default:                              return D3D12_BLEND_OP_ADD;
    }
}

static D3D12_COMPARISON_FUNC toD3D12Compare(CompareOp op) {
    switch (op) {
        case CompareOp::never:        return D3D12_COMPARISON_FUNC_NEVER;
        case CompareOp::less:         return D3D12_COMPARISON_FUNC_LESS;
        case CompareOp::equal:        return D3D12_COMPARISON_FUNC_EQUAL;
        case CompareOp::lessEqual:    return D3D12_COMPARISON_FUNC_LESS_EQUAL;
        case CompareOp::greater:      return D3D12_COMPARISON_FUNC_GREATER;
        case CompareOp::notEqual:     return D3D12_COMPARISON_FUNC_NOT_EQUAL;
        case CompareOp::greaterEqual: return D3D12_COMPARISON_FUNC_GREATER_EQUAL;
        default:                      return D3D12_COMPARISON_FUNC_ALWAYS;
    }
}

static D3D12_STENCIL_OP toD3D12StencilOp(StencilOp op) {
    switch (op) {
        case StencilOp::zero:           return D3D12_STENCIL_OP_ZERO;
        case StencilOp::replace:        return D3D12_STENCIL_OP_REPLACE;
        case StencilOp::invert:         return D3D12_STENCIL_OP_INVERT;
        case StencilOp::incrementClamp: return D3D12_STENCIL_OP_INCR_SAT;
        case StencilOp::decrementClamp: return D3D12_STENCIL_OP_DECR_SAT;
        case StencilOp::incrementWrap:  return D3D12_STENCIL_OP_INCR;
        case StencilOp::decrementWrap:  return D3D12_STENCIL_OP_DECR;
        default:                        return D3D12_STENCIL_OP_KEEP;
    }
}

// Component type + count + normalized -> DXGI_FORMAT. 8/16-bit vec3 use the
// 4-component format (DXGI has no 3-component 8/16-bit formats; glTF pads
// them to 4 bytes); the shader reads .xyz.
static DXGI_FORMAT toDXGIVertexFormat(ComponentType comp, AccessorType acc, bool normalized) {
    int n = 3;
    switch (acc) {
        case AccessorType::acScalar: n = 1; break;
        case AccessorType::acVec2:   n = 2; break;
        case AccessorType::acVec3:   n = 3; break;
        case AccessorType::acVec4:   n = 4; break;
        default:                     return DXGI_FORMAT_R32_FLOAT;  // matrices: not a vertex format
    }
    const auto pick = [n](DXGI_FORMAT f1, DXGI_FORMAT f2, DXGI_FORMAT f3, DXGI_FORMAT f4) {
        return n == 1 ? f1 : n == 2 ? f2 : n == 3 ? f3 : f4;
    };
    switch (comp) {
        case ComponentType::ctFloat:
            return pick(DXGI_FORMAT_R32_FLOAT, DXGI_FORMAT_R32G32_FLOAT, DXGI_FORMAT_R32G32B32_FLOAT, DXGI_FORMAT_R32G32B32A32_FLOAT);
        case ComponentType::ctUnsignedInt:
            return pick(DXGI_FORMAT_R32_UINT, DXGI_FORMAT_R32G32_UINT, DXGI_FORMAT_R32G32B32_UINT, DXGI_FORMAT_R32G32B32A32_UINT);
        case ComponentType::ctShort:
            return normalized
                ? pick(DXGI_FORMAT_R16_SNORM, DXGI_FORMAT_R16G16_SNORM, DXGI_FORMAT_R16G16B16A16_SNORM, DXGI_FORMAT_R16G16B16A16_SNORM)
                : pick(DXGI_FORMAT_R16_SINT, DXGI_FORMAT_R16G16_SINT, DXGI_FORMAT_R16G16B16A16_SINT, DXGI_FORMAT_R16G16B16A16_SINT);
        case ComponentType::ctUnsignedShort:
            return normalized
                ? pick(DXGI_FORMAT_R16_UNORM, DXGI_FORMAT_R16G16_UNORM, DXGI_FORMAT_R16G16B16A16_UNORM, DXGI_FORMAT_R16G16B16A16_UNORM)
                : pick(DXGI_FORMAT_R16_UINT, DXGI_FORMAT_R16G16_UINT, DXGI_FORMAT_R16G16B16A16_UINT, DXGI_FORMAT_R16G16B16A16_UINT);
        case ComponentType::ctByte:
            return normalized
                ? pick(DXGI_FORMAT_R8_SNORM, DXGI_FORMAT_R8G8_SNORM, DXGI_FORMAT_R8G8B8A8_SNORM, DXGI_FORMAT_R8G8B8A8_SNORM)
                : pick(DXGI_FORMAT_R8_SINT, DXGI_FORMAT_R8G8_SINT, DXGI_FORMAT_R8G8B8A8_SINT, DXGI_FORMAT_R8G8B8A8_SINT);
        case ComponentType::ctUnsignedByte:
            return normalized
                ? pick(DXGI_FORMAT_R8_UNORM, DXGI_FORMAT_R8G8_UNORM, DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_FORMAT_R8G8B8A8_UNORM)
                : pick(DXGI_FORMAT_R8_UINT, DXGI_FORMAT_R8G8_UINT, DXGI_FORMAT_R8G8B8A8_UINT, DXGI_FORMAT_R8G8B8A8_UINT);
    }
    return DXGI_FORMAT_R32_FLOAT;
}

static D3D12_PRIMITIVE_TOPOLOGY toPrimitiveTopology(PrimitiveTopology t) {
    switch (t) {
        case PrimitiveTopology::pointList:     return D3D_PRIMITIVE_TOPOLOGY_POINTLIST;
        case PrimitiveTopology::lineList:      return D3D_PRIMITIVE_TOPOLOGY_LINELIST;
        case PrimitiveTopology::lineStrip:     return D3D_PRIMITIVE_TOPOLOGY_LINESTRIP;
        case PrimitiveTopology::triangleStrip: return D3D_PRIMITIVE_TOPOLOGY_TRIANGLESTRIP;
        default:                               return D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST;
    }
}

// -----------------------------------------------------------------------
// DeviceData creation helper
// -----------------------------------------------------------------------

static DeviceData* createDeviceData(IDXGIAdapter1* adapter, void* pd,
                                    bool pdIsCoreWindow = false,
                                    UINT coreWindowWidth = 0,
                                    UINT coreWindowHeight = 0) {
    auto* data = new DeviceData();
    data->adapter = adapter;

#ifdef _DEBUG
    // D3D12 equivalent of Vulkan's validation layers — must be enabled
    // before D3D12CreateDevice(). Silently no-ops (D3D12GetDebugInterface
    // fails) if the "Graphics Tools" optional Windows feature isn't
    // installed, rather than blocking device creation.
    {
        ID3D12Debug* debugController = nullptr;
        HRESULT hr = D3D12GetDebugInterface(IID_PPV_ARGS(&debugController));
        if (SUCCEEDED(hr)) {
            debugController->EnableDebugLayer();
            debugController->Release();
            std::cerr << "[D3D12 debug layer] EnableDebugLayer() succeeded" << std::endl;
        } else {
            std::cerr << "[D3D12 debug layer] D3D12GetDebugInterface FAILED hr=0x"
                       << std::hex << hr << std::dec << std::endl;
        }
    }
#endif

    if (FAILED(createD3D12Device(adapter, &data->device))) {
        delete data;
        return nullptr;
    }
    auto* dev = data->device;

#ifdef _DEBUG
    // ID3D12InfoQueue1::RegisterMessageCallback isn't supported on all driver
    // stacks (confirmed E_NOINTERFACE on this machine's Intel iGPU driver),
    // so use the classic ID3D12InfoQueue instead — polled once per submit()
    // via drainDebugMessages() below, rather than pushed via callback.
    {
        HRESULT hr = dev->QueryInterface(IID_PPV_ARGS(&data->infoQueue));
        if (SUCCEEDED(hr)) {
            std::cerr << "[D3D12 debug layer] ID3D12InfoQueue acquired — draining once per frame" << std::endl;
            // Clearing a render target to a colour other than its optimized
            // clear value (or with none) is a performance hint, not an error:
            // the API takes a clear colour per pass, so no single value
            // passed at creation can match them all, and the hint drowned
            // out real messages.
            D3D12_MESSAGE_ID hidden[] = { D3D12_MESSAGE_ID_CLEARRENDERTARGETVIEW_MISMATCHINGCLEARVALUE };
            D3D12_INFO_QUEUE_FILTER filter = {};
            filter.DenyList.NumIDs  = static_cast<UINT>(std::size(hidden));
            filter.DenyList.pIDList = hidden;
            data->infoQueue->AddStorageFilterEntries(&filter);
        } else {
            std::cerr << "[D3D12 debug layer] QueryInterface(ID3D12InfoQueue) FAILED hr=0x"
                       << std::hex << hr << std::dec << std::endl;
        }
    }
#endif

    // Command queue
    D3D12_COMMAND_QUEUE_DESC qd = {};
    qd.Type  = D3D12_COMMAND_LIST_TYPE_DIRECT;
    qd.Flags = D3D12_COMMAND_QUEUE_FLAG_NONE;
    if (FAILED(dev->CreateCommandQueue(&qd, IID_PPV_ARGS(&data->queue)))) {
        dev->Release(); delete data; return nullptr;
    }

    // CBV/SRV/UAV heap — shader-visible descriptors. This heap never
    // reclaims slots (allocSrvCpu() only ever increments srvOffset), so
    // consumers that create a fresh BindGroup every frame (e.g. an
    // animated BackdropFilter blur) burn through it permanently — sized
    // generously as defense in depth on top of fixing call sites to reuse
    // BindGroups where the underlying resource is stable across frames.
    {
        D3D12_DESCRIPTOR_HEAP_DESC hd = {};
        hd.NumDescriptors = 65536;
        hd.Type  = D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV;
        hd.Flags = D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE;
        dev->CreateDescriptorHeap(&hd, IID_PPV_ARGS(&data->srvHeap));
        data->srvDescSize = dev->GetDescriptorHandleIncrementSize(
            D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
    }

    // Non-shader-visible staging heap for each Texture's canonical SRV — see
    // DeviceData::srvStagingHeap's doc comment. Sized to match srvHeap since
    // one texture ~ one staging slot, one-time cost per texture (not per bind
    // group), so far fewer than srvHeap ever actually needs in practice.
    {
        D3D12_DESCRIPTOR_HEAP_DESC hd = {};
        hd.NumDescriptors = 65536;
        hd.Type  = D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV;
        hd.Flags = D3D12_DESCRIPTOR_HEAP_FLAG_NONE;
        dev->CreateDescriptorHeap(&hd, IID_PPV_ARGS(&data->srvStagingHeap));
        data->srvStagingDescSize = dev->GetDescriptorHandleIncrementSize(
            D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
    }

    // Sampler heap — DeviceData::kSamplerHeapCapacity (2048, D3D12's hard
    // ceiling) shader-visible slots. Holds only per-BindGroup contiguous
    // copies (see DeviceData::samplerHeap's doc comment) — Sampler objects'
    // own canonical descriptors live in samplerStagingHeap below.
    {
        D3D12_DESCRIPTOR_HEAP_DESC hd = {};
        hd.NumDescriptors = DeviceData::kSamplerHeapCapacity;
        hd.Type  = D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER;
        hd.Flags = D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE;
        dev->CreateDescriptorHeap(&hd, IID_PPV_ARGS(&data->samplerHeap));
        data->samplerDescSize = dev->GetDescriptorHandleIncrementSize(
            D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER);
    }

    // Non-shader-visible staging heap for each Sampler's canonical
    // descriptor — see DeviceData::samplerStagingHeap's doc comment.
    {
        D3D12_DESCRIPTOR_HEAP_DESC hd = {};
        hd.NumDescriptors = 2048;
        hd.Type  = D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER;
        hd.Flags = D3D12_DESCRIPTOR_HEAP_FLAG_NONE;
        dev->CreateDescriptorHeap(&hd, IID_PPV_ARGS(&data->samplerStagingHeap));
        data->samplerStagingDescSize = dev->GetDescriptorHandleIncrementSize(
            D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER);
    }

    // RTV heap for user render targets (CPU-only, DeviceData::kRtvExtraHeapCapacity slots)
    {
        D3D12_DESCRIPTOR_HEAP_DESC hd = {};
        hd.NumDescriptors = DeviceData::kRtvExtraHeapCapacity;
        hd.Type  = D3D12_DESCRIPTOR_HEAP_TYPE_RTV;
        hd.Flags = D3D12_DESCRIPTOR_HEAP_FLAG_NONE;
        dev->CreateDescriptorHeap(&hd, IID_PPV_ARGS(&data->rtvExtraHeap));
        data->rtvExtraDescSize = dev->GetDescriptorHandleIncrementSize(
            D3D12_DESCRIPTOR_HEAP_TYPE_RTV);
    }

    // DSV heap (CPU-only, DeviceData::kDsvHeapCapacity slots)
    {
        D3D12_DESCRIPTOR_HEAP_DESC hd = {};
        hd.NumDescriptors = DeviceData::kDsvHeapCapacity;
        hd.Type  = D3D12_DESCRIPTOR_HEAP_TYPE_DSV;
        hd.Flags = D3D12_DESCRIPTOR_HEAP_FLAG_NONE;
        dev->CreateDescriptorHeap(&hd, IID_PPV_ARGS(&data->dsvHeap));
        data->dsvDescSize = dev->GetDescriptorHandleIncrementSize(
            D3D12_DESCRIPTOR_HEAP_TYPE_DSV);
    }

    D3D12_FEATURE_DATA_ARCHITECTURE architecture = {};
    if (SUCCEEDED(dev->CheckFeatureSupport(D3D12_FEATURE_ARCHITECTURE, &architecture, sizeof(architecture))))
        data->sharedMemoryGpu = architecture.UMA;
#if !defined(WINAPI_FAMILY) || WINAPI_FAMILY == WINAPI_FAMILY_DESKTOP_APP
    // For the tests: a discrete GPU's memory choices on an integrated one.
    if (std::getenv("CAMPELLO_GPU_D3D12_DISCRETE")) data->sharedMemoryGpu = false;
#endif

    // Fences: submits, and uploads / downloads
    dev->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&data->fence));
    data->transfers.device = data->copyTransfers.device = dev;
    data->transfers.queue  = data->queue;
    dev->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&data->transfers.fence));
    // CAMPELLO_GPU_COPY_QUEUE=0: none; =1: also on an integrated GPU, where
    // it would share the memory's bandwidth with the rendering.
    bool copyQueue = !data->sharedMemoryGpu;
#if !defined(WINAPI_FAMILY) || WINAPI_FAMILY == WINAPI_FAMILY_DESKTOP_APP
    if (const char* setting = std::getenv("CAMPELLO_GPU_COPY_QUEUE")) copyQueue = std::strcmp(setting, "0") != 0;
#endif
    D3D12_COMMAND_QUEUE_DESC copyDesc = {};
    copyDesc.Type = data->copyTransfers.type = D3D12_COMMAND_LIST_TYPE_COPY;
    if (copyQueue && SUCCEEDED(dev->CreateCommandQueue(&copyDesc, IID_PPV_ARGS(&data->copyTransfers.queue))))
        dev->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&data->copyTransfers.fence));

    // Swapchain (optional — only when a window handle is provided)
    if (pd != nullptr) {
        IDXGIFactory6* factory = nullptr;
        CreateDXGIFactory2(0, IID_PPV_ARGS(&factory));

        DXGI_SWAP_CHAIN_DESC1 scd = {};
        scd.BufferCount = DeviceData::kFrameCount;
        scd.Format      = DXGI_FORMAT_R8G8B8A8_UNORM;
        scd.BufferUsage = DXGI_USAGE_RENDER_TARGET_OUTPUT;
        scd.SwapEffect  = DXGI_SWAP_EFFECT_FLIP_DISCARD;
        scd.SampleDesc.Count = 1;
        scd.Flags       = DXGI_SWAP_CHAIN_FLAG_FRAME_LATENCY_WAITABLE_OBJECT;

        IDXGISwapChain1* sc1 = nullptr;
        if (pdIsCoreWindow) {
            // A CoreWindow has no client rect to query, so the caller supplies
            // the size. Zero-initialized scd.Scaling is DXGI_SCALING_STRETCH,
            // the mode a CoreWindow swapchain needs.
            scd.Width  = std::max<UINT>(coreWindowWidth,  1u);
            scd.Height = std::max<UINT>(coreWindowHeight, 1u);
            factory->CreateSwapChainForCoreWindow(data->queue, static_cast<IUnknown*>(pd),
                                                  &scd, nullptr, &sc1);
        } else {
#if !CAMPELLO_DX_UWP
            HWND hwnd = static_cast<HWND>(pd);
            data->hwnd = hwnd;
            RECT rect = {};
            GetClientRect(hwnd, &rect);
            scd.Width  = std::max<UINT>(rect.right  - rect.left, 1u);
            scd.Height = std::max<UINT>(rect.bottom - rect.top,  1u);
            factory->CreateSwapChainForHwnd(data->queue, hwnd, &scd,
                                            nullptr, nullptr, &sc1);
#endif
        }
        if (sc1) {
            sc1->QueryInterface(IID_PPV_ARGS(&data->swapChain));
            sc1->Release();
            if (data->swapChain) data->frameLatency.init(data->swapChain);
        }
        factory->Release();

        if (data->swapChain) {
            // RTV heap for swapchain back buffers
            D3D12_DESCRIPTOR_HEAP_DESC rd = {};
            rd.NumDescriptors = DeviceData::kFrameCount;
            rd.Type  = D3D12_DESCRIPTOR_HEAP_TYPE_RTV;
            rd.Flags = D3D12_DESCRIPTOR_HEAP_FLAG_NONE;
            dev->CreateDescriptorHeap(&rd, IID_PPV_ARGS(&data->rtvHeap));
            data->rtvDescSize = dev->GetDescriptorHandleIncrementSize(
                D3D12_DESCRIPTOR_HEAP_TYPE_RTV);

            D3D12_CPU_DESCRIPTOR_HANDLE rtvH =
                data->rtvHeap->GetCPUDescriptorHandleForHeapStart();
            for (UINT i = 0; i < DeviceData::kFrameCount; ++i) {
                data->swapChain->GetBuffer(i, IID_PPV_ARGS(&data->renderTargets[i]));
                dev->CreateRenderTargetView(data->renderTargets[i], nullptr, rtvH);
                rtvH.ptr += data->rtvDescSize;
            }
            data->frameIndex = data->swapChain->GetCurrentBackBufferIndex();
        }
    }

    return data;
}

// -----------------------------------------------------------------------
// Root signature helper — creates a minimal universal root signature
// -----------------------------------------------------------------------

// FNV-1a, 64 bits: names a kept pipeline (setPipelineCacheDirectory).
static uint64_t fnv64(const void* data, size_t size, uint64_t h = 1469598103934665603ull) {
    const auto* p = static_cast<const uint8_t*>(data);
    for (size_t i = 0; i < size; ++i) { h ^= p[i]; h *= 1099511628211ull; }
    return h;
}

static ID3D12RootSignature* createUniversalRootSignature(ID3D12Device* device,
    const std::vector<BindGroupLayoutHandle*>& layouts,
    BindGroupRootParams* groupParams = nullptr,
    uint64_t* rootHash = nullptr) {

    // Build descriptor tables from each bind group layout. Sampler
    // descriptors live in a separate heap from CBV/SRV/UAV descriptors, so a
    // D3D12 descriptor table cannot mix D3D12_DESCRIPTOR_RANGE_TYPE_SAMPLER
    // ranges with CBV/SRV/UAV ranges — a layout that declares both (e.g. the
    // widgets quad pipeline's uniform+texture+sampler layout) must contribute
    // two consecutive root parameters: [resource table, sampler table]. This
    // matches RenderPassEncoder::setBindGroup(index, ...), which always
    // writes the resource table at `index` and the sampler table at
    // `index + 1`.
    std::vector<D3D12_ROOT_PARAMETER1> params;
    std::vector<std::vector<D3D12_DESCRIPTOR_RANGE1>> allRanges;
    allRanges.reserve(layouts.size() * 2);

    auto addTable = [&](std::vector<D3D12_DESCRIPTOR_RANGE1> ranges) {
        if (ranges.empty()) return;
        allRanges.push_back(std::move(ranges));
        D3D12_ROOT_PARAMETER1 p = {};
        p.ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
        p.DescriptorTable.NumDescriptorRanges =
            static_cast<UINT>(allRanges.back().size());
        p.DescriptorTable.pDescriptorRanges   = allRanges.back().data();
        p.ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
        params.push_back(p);
    };

    if (groupParams) groupParams->assign(layouts.size(), { -1, -1 });
    for (UINT groupIndex = 0; groupIndex < layouts.size(); ++groupIndex) {
        auto* layout = layouts[groupIndex];
        if (!layout || layout->ranges.empty()) continue;

        std::vector<D3D12_DESCRIPTOR_RANGE1> resourceRanges;
        std::vector<D3D12_DESCRIPTOR_RANGE1> samplerRanges;
        for (auto range : layout->ranges) {
            // Re-derive a per-table APPEND offset — the source range may
            // have been positioned for the combined list it came from.
            range.OffsetInDescriptorsFromTableStart = D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND;
            // Every BindGroupLayout is authored independently and always
            // starts its own bindings at register 0 (Device::
            // createBindGroupLayout() hardcodes RegisterSpace = 0) — the
            // same way a Vulkan bind group layout's bindings restart at 0
            // and are disambiguated by `set`, or a WGSL bind group's by
            // `@group`. D3D12's equivalent axis is the register space, so
            // it's stamped here with this bind group layout's position in
            // PipelineLayoutDescriptor::bindGroupLayouts (matching the
            // `spaceN` a shader compiled against this API is expected to
            // declare per group). Left at the stored 0 this would put every
            // group's register 0 in the same (register, space) slot,
            // which D3D12SerializeVersionedRootSignature rejects as an
            // overlapping binding the moment two layouts share a binding
            // number — caught by PipelineLayout.
            // CreateWithMultipleBindGroupLayoutsReturnsNonNull.
            range.RegisterSpace = groupIndex;
            if (range.RangeType == D3D12_DESCRIPTOR_RANGE_TYPE_SAMPLER)
                samplerRanges.push_back(range);
            else
                resourceRanges.push_back(range);
        }

        // This group's root parameters, for setBindGroup(groupIndex).
        const bool haveResources = !resourceRanges.empty();
        const bool haveSamplers  = !samplerRanges.empty();
        if (groupParams && haveResources) (*groupParams)[groupIndex][0] = static_cast<int>(params.size());
        addTable(std::move(resourceRanges));
        if (groupParams && haveSamplers) (*groupParams)[groupIndex][1] = static_cast<int>(params.size());
        addTable(std::move(samplerRanges));
    }

    // If no layouts, create an empty root signature.
    D3D12_VERSIONED_ROOT_SIGNATURE_DESC desc = {};
    desc.Version = D3D_ROOT_SIGNATURE_VERSION_1_1;
    desc.Desc_1_1.NumParameters     = static_cast<UINT>(params.size());
    desc.Desc_1_1.pParameters       = params.empty() ? nullptr : params.data();
    desc.Desc_1_1.Flags =
        D3D12_ROOT_SIGNATURE_FLAG_ALLOW_INPUT_ASSEMBLER_INPUT_LAYOUT;

    ID3DBlob* blob  = nullptr;
    ID3DBlob* error = nullptr;
    if (FAILED(D3D12SerializeVersionedRootSignature(&desc, &blob, &error))) {
        if (error) error->Release();
        return nullptr;
    }

    if (rootHash) *rootHash = fnv64(blob->GetBufferPointer(), blob->GetBufferSize());
    ID3D12RootSignature* rs = nullptr;
    device->CreateRootSignature(0, blob->GetBufferPointer(),
                                blob->GetBufferSize(), IID_PPV_ARGS(&rs));
    blob->Release();
    if (error) error->Release();
    return rs;
}

// -----------------------------------------------------------------------
// Device
// -----------------------------------------------------------------------

Device::Device(void* pd) : native(pd) {
    auto* d = static_cast<DeviceData*>(pd);
    std::cout << "  - name: " << getName() << std::endl;
}

Device::~Device() {
    if (!native) return;
    auto* d = static_cast<DeviceData*>(native);
    d->waitForGpu("Device::~Device");
    // Undelivered results are given up; their callbacks may drop resources.
    d->events.cancel();

    // Retire the submitted command buffers while the fence still exists: one
    // may hold the last reference to a Surface, whose destructor waits on it.
    d->inFlight.clear();
    // The GPU is idle: every resource still waiting for it (deferRelease()).
    d->alive.reset();
    d->collectReleases(/*everything=*/true);
    d->transfers.release();
    d->copyTransfers.release();
    if (d->copyTransfers.queue) d->copyTransfers.queue->Release();

    if (d->fence)      d->fence->Release();

    for (UINT i = 0; i < DeviceData::kFrameCount; ++i)
        if (d->renderTargets[i]) d->renderTargets[i]->Release();
    if (d->rtvHeap)      d->rtvHeap->Release();
    if (d->swapChain)    d->swapChain->Release();

    if (d->drawCmdSig)        d->drawCmdSig->Release();
    if (d->drawIndexedCmdSig) d->drawIndexedCmdSig->Release();
    if (d->dispatchCmdSig)    d->dispatchCmdSig->Release();
    if (d->zeros)             d->zeros->Release();

    for (auto& kv : d->mipmapPSOs) {
        if (kv.second) kv.second->Release();
    }
    d->mipmapPSOs.clear();
    if (d->mipmapRootSig) d->mipmapRootSig->Release();
    if (d->mipmapVS)      d->mipmapVS->Release();
    if (d->mipmapPS)      d->mipmapPS->Release();

    if (d->srvHeap)        d->srvHeap->Release();
    if (d->srvStagingHeap) d->srvStagingHeap->Release();
    if (d->samplerHeap)  d->samplerHeap->Release();
    if (d->rtvExtraHeap) d->rtvExtraHeap->Release();
    if (d->dsvHeap)      d->dsvHeap->Release();
    if (d->infoQueue)    d->infoQueue->Release();

    if (d->queue)   d->queue->Release();
    if (d->device)  d->device->Release();
    if (d->adapter) d->adapter->Release();
    delete d;
}

// Both call sites below select a single adapter this same non-enumerating
// way -- "give me the adapter at this preference" (first the
// high-performance one, falling back to unspecified) -- rather than
// IDXGIFactory1::EnumAdapters1's iteration-oriented API. A strict
// improvement on any Windows target (picks the actual high-performance GPU
// on a hybrid-graphics laptop instead of just "adapter 0"); also matches an
// Xbox console's single fixed GPU, though that reasoning is unverified --
// this project has no GXDK console access (see TODO.md's "Windows / Xbox
// (Microsoft GDK) partition support" section).
static IDXGIAdapter1* selectDefaultAdapter(IDXGIFactory6* factory) {
    IDXGIAdapter1* adapter = nullptr;
    if (FAILED(factory->EnumAdapterByGpuPreference(
            0, DXGI_GPU_PREFERENCE_HIGH_PERFORMANCE, IID_PPV_ARGS(&adapter)))) {
        factory->EnumAdapterByGpuPreference(
            0, DXGI_GPU_PREFERENCE_UNSPECIFIED, IID_PPV_ARGS(&adapter));
    }
    return adapter;
}

std::shared_ptr<Device> Device::createDefaultDevice(void* pd) {
    IDXGIFactory6* factory = nullptr;
    if (FAILED(CreateDXGIFactory2(0, IID_PPV_ARGS(&factory)))) return nullptr;

    IDXGIAdapter1* adapter = selectDefaultAdapter(factory);
    factory->Release();
    if (!adapter) return nullptr;

    auto* data = createDeviceData(adapter, pd);
    if (!data) { adapter->Release(); return nullptr; }
    return std::shared_ptr<Device>(new Device(data));
}

std::shared_ptr<Device> Device::createDefaultDeviceForCoreWindow(void* coreWindow,
                                                                 uint32_t width,
                                                                 uint32_t height) {
    if (!coreWindow) return nullptr;

    IDXGIFactory6* factory = nullptr;
    if (FAILED(CreateDXGIFactory2(0, IID_PPV_ARGS(&factory)))) return nullptr;

    IDXGIAdapter1* adapter = selectDefaultAdapter(factory);
    factory->Release();
    if (!adapter) return nullptr;

    auto* data = createDeviceData(adapter, coreWindow, true, width, height);
    if (!data) { adapter->Release(); return nullptr; }
    return std::shared_ptr<Device>(new Device(data));
}

std::shared_ptr<Device> Device::createDevice(std::shared_ptr<Adapter> adapter, void* pd) {
    if (!adapter || !adapter->native) return nullptr;
    auto* dxgiAdapter = static_cast<IDXGIAdapter1*>(adapter->native);
    dxgiAdapter->AddRef();
    auto* data = createDeviceData(dxgiAdapter, pd);
    if (!data) { dxgiAdapter->Release(); return nullptr; }
    return std::shared_ptr<Device>(new Device(data));
}

std::vector<std::shared_ptr<Adapter>> Device::getAdapters() {
    std::vector<std::shared_ptr<Adapter>> result;
    IDXGIFactory6* factory = nullptr;
    if (FAILED(CreateDXGIFactory2(0, IID_PPV_ARGS(&factory)))) return result;

    IDXGIAdapter1* adapter = nullptr;
    for (UINT i = 0;
         factory->EnumAdapterByGpuPreference(
             i, DXGI_GPU_PREFERENCE_HIGH_PERFORMANCE,
             IID_PPV_ARGS(&adapter)) != DXGI_ERROR_NOT_FOUND;
         ++i) {
        DXGI_ADAPTER_DESC1 desc;
        adapter->GetDesc1(&desc);
        if (desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE) { adapter->Release(); continue; }
        auto* a  = new Adapter();
        a->native = adapter;  // adapter's AddRef came from EnumAdapter
        result.push_back(std::shared_ptr<Adapter>(a));
        adapter = nullptr;
    }
    factory->Release();
    return result;
}

void Device::setPipelineCacheDirectory(const std::string &directory) {
    auto* d = static_cast<DeviceData*>(native);
    std::lock_guard<std::mutex> lock(d->pipelineCacheLock);
    d->pipelineCacheDir = directory;
}

std::string Device::getName() {
    auto* d = static_cast<DeviceData*>(native);
    DXGI_ADAPTER_DESC1 desc = {};
    d->adapter->GetDesc1(&desc);
    int len = WideCharToMultiByte(CP_UTF8, 0, desc.Description, -1,
                                  nullptr, 0, nullptr, nullptr);
    std::string s(len, '\0');
    WideCharToMultiByte(CP_UTF8, 0, desc.Description, -1,
                        s.data(), len, nullptr, nullptr);
    if (!s.empty() && s.back() == '\0') s.pop_back();
    return s;
}

Backend Device::getBackend() {
    return Backend::directx12;
}

void* Device::getNativeHandle() {
    return native ? static_cast<void*>(static_cast<DeviceData*>(native)->device) : nullptr;
}

void* Device::getNativeQueueHandle() {
    if (!native) return nullptr;
    static_cast<DeviceData*>(native)->transfers.flush();
    return static_cast<void*>(static_cast<DeviceData*>(native)->queue);
}

std::set<Feature> Device::getFeatures() {
    auto* d = static_cast<DeviceData*>(native);
    std::set<Feature> features;

    D3D12_FEATURE_DATA_D3D12_OPTIONS5 opts5 = {};
    if (SUCCEEDED(d->device->CheckFeatureSupport(
            D3D12_FEATURE_D3D12_OPTIONS5, &opts5, sizeof(opts5)))) {
        if (opts5.RaytracingTier != D3D12_RAYTRACING_TIER_NOT_SUPPORTED)
            features.insert(Feature::raytracing);
    }
    D3D12_FEATURE_DATA_FORMAT_SUPPORT fmt = {};
    fmt.Format = DXGI_FORMAT_BC7_UNORM;
    d->device->CheckFeatureSupport(D3D12_FEATURE_FORMAT_SUPPORT, &fmt, sizeof(fmt));
    if (fmt.Support1 & D3D12_FORMAT_SUPPORT1_TEXTURE2D)
        features.insert(Feature::bcTextureCompression);

    D3D12_FEATURE_DATA_D3D12_OPTIONS1 opts1 = {};
    if (SUCCEEDED(d->device->CheckFeatureSupport(
            D3D12_FEATURE_D3D12_OPTIONS1, &opts1, sizeof(opts1)))) {
        if (opts1.WaveOps)
            features.insert(Feature::subgroupOperations);
    }

    D3D12_FEATURE_DATA_D3D12_OPTIONS4 opts4 = {};
    if (SUCCEEDED(d->device->CheckFeatureSupport(
            D3D12_FEATURE_D3D12_OPTIONS4, &opts4, sizeof(opts4)))) {
        if (opts4.Native16BitShaderOpsSupported)
            features.insert(Feature::fp16);
    }

    return features;
}

void Device::setAccelerationStructureHeapHint(uint64_t bytes) {
    (void)bytes;  // hardware ray tracing: acceleration structures have their own storage
}

RayTracingCapabilities Device::getRayTracingCapabilities() {
    RayTracingCapabilities caps;
    if (getFeatures().count(Feature::raytracing) == 0) return caps;
    caps.tier              = RayTracingTier::hardware;
    caps.pipelines         = true;
    caps.maxRecursionDepth = D3D12_RAYTRACING_MAX_DECLARABLE_TRACE_RECURSION_DEPTH;
    return caps;
}

std::vector<CooperativeMatrixProperties> Device::getCooperativeMatrixProperties() {
    // Not implemented -- this backend does not detect or enable any
    // cooperative-matrix-equivalent (WaveMMA / Cooperative Vectors / LinAlg
    // Matrix are all still in flux; see TODO.md). Feature::cooperativeMatrix
    // is never set here either.
    return {};
}

std::string Device::getEngineVersion() {
    const D3D_FEATURE_LEVEL levels[] = {
#ifdef D3D_FEATURE_LEVEL_12_2
        D3D_FEATURE_LEVEL_12_2,
#endif
        D3D_FEATURE_LEVEL_12_1,
        D3D_FEATURE_LEVEL_12_0,
        D3D_FEATURE_LEVEL_11_0,
    };
    for (auto level : levels) {
        if (SUCCEEDED(D3D12CreateDevice(nullptr, level,
                                        __uuidof(ID3D12Device), nullptr))) {
            switch (level) {
#ifdef D3D_FEATURE_LEVEL_12_2
                case D3D_FEATURE_LEVEL_12_2: return "Direct3D 12.2";
#endif
                case D3D_FEATURE_LEVEL_12_1: return "Direct3D 12.1";
                case D3D_FEATURE_LEVEL_12_0: return "Direct3D 12.0";
                case D3D_FEATURE_LEVEL_11_0: return "Direct3D 12 (feature level 11_0)";
                default: break;
            }
        }
    }
    return "Direct3D 12";
}

// -----------------------------------------------------------------------
// Metrics and monitoring (Phase 1)
// -----------------------------------------------------------------------

DeviceMemoryInfo Device::getMemoryInfo() {
    DeviceMemoryInfo info;
    auto* d = static_cast<DeviceData*>(native);
    
    // Query DXGI memory info
    IDXGIAdapter3* adapter3 = nullptr;
    if (SUCCEEDED(d->adapter->QueryInterface(IID_PPV_ARGS(&adapter3)))) {
        DXGI_QUERY_VIDEO_MEMORY_INFO memInfo = {};
        if (SUCCEEDED(adapter3->QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &memInfo))) {
            info.currentAllocatedSize = memInfo.CurrentUsage;
            info.availableDeviceMemory = memInfo.Budget > memInfo.CurrentUsage ? 
                memInfo.Budget - memInfo.CurrentUsage : 0;
            info.recommendedMaxWorkingSet = memInfo.Budget;
        }
        
        // Get total dedicated memory
        DXGI_ADAPTER_DESC1 desc = {};
        d->adapter->GetDesc1(&desc);
        info.totalDeviceMemory = desc.DedicatedVideoMemory;
        info.hasUnifiedMemory = (desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE) || 
                                desc.DedicatedVideoMemory == 0;
        
        adapter3->Release();
    }
    
    return info;
}

ResourceCounters Device::getResourceCounters() {
    ResourceCounters counters;
    auto* d = static_cast<DeviceData*>(native);
    
    counters.bufferCount = d->bufferCount.load();
    counters.textureCount = d->textureCount.load();
    counters.renderPipelineCount = d->renderPipelineCount.load();
    counters.computePipelineCount = d->computePipelineCount.load();
    counters.rayTracingPipelineCount = d->rayTracingPipelineCount.load();
    counters.accelerationStructureCount = d->accelerationStructureCount.load();
    counters.shaderModuleCount = d->shaderModuleCount.load();
    counters.samplerCount = d->samplerCount.load();
    counters.bindGroupCount = d->bindGroupCount.load();
    counters.bindGroupLayoutCount = d->bindGroupLayoutCount.load();
    counters.pipelineLayoutCount = d->pipelineLayoutCount.load();
    counters.querySetCount = d->querySetCount.load();
    
    return counters;
}

CommandStats Device::getCommandStats() {
    CommandStats stats;
    auto* d = static_cast<DeviceData*>(native);
    
    stats.commandsSubmitted = d->commandsSubmitted.load();
    stats.renderPasses = d->renderPasses.load();
    stats.computePasses = d->computePasses.load();
    stats.rayTracingPasses = d->rayTracingPasses.load();
    stats.drawCalls = d->drawCalls.load();
    stats.dispatchCalls = d->dispatchCalls.load();
    stats.traceRaysCalls = d->traceRaysCalls.load();
    stats.copies = d->copies.load();
    
    return stats;
}

Metrics Device::getMetrics() {
    Metrics m;
    m.deviceMemory = getMemoryInfo();
    m.resources = getResourceCounters();
    m.commands = getCommandStats();
    m.resourceMemory = getResourceMemoryStats();
    return m;
}

void Device::resetCommandStats() {
    auto* d = static_cast<DeviceData*>(native);
    
    d->commandsSubmitted = 0;
    d->renderPasses = 0;
    d->computePasses = 0;
    d->rayTracingPasses = 0;
    d->drawCalls = 0;
    d->dispatchCalls = 0;
    d->traceRaysCalls = 0;
    d->copies = 0;
}

ResourceMemoryStats Device::getResourceMemoryStats() {
    ResourceMemoryStats stats;
    auto* d = static_cast<DeviceData*>(native);
    
    stats.bufferBytes = d->bufferBytes.load();
    stats.textureBytes = d->textureBytes.load();
    stats.accelerationStructureBytes = d->accelerationStructureBytes.load();
    stats.shaderModuleBytes = d->shaderModuleBytes.load();
    stats.querySetBytes = d->querySetBytes.load();
    stats.totalTrackedBytes = stats.bufferBytes + stats.textureBytes + 
                               stats.accelerationStructureBytes + stats.querySetBytes;
    
    stats.peakBufferBytes = d->peakBufferBytes.load();
    stats.peakTextureBytes = d->peakTextureBytes.load();
    stats.peakAccelerationStructureBytes = d->peakAccelerationStructureBytes.load();
    stats.peakTotalBytes = d->peakTotalBytes.load();
    
    return stats;
}

void Device::resetPeakMemoryStats() {
    auto* d = static_cast<DeviceData*>(native);
    
    // Reset peaks to current values
    uint64_t currentBuffer = d->bufferBytes.load();
    uint64_t currentTexture = d->textureBytes.load();
    uint64_t currentAS = d->accelerationStructureBytes.load();
    uint64_t currentTotal = currentBuffer + currentTexture + currentAS + d->querySetBytes.load();
    
    d->peakBufferBytes = currentBuffer;
    d->peakTextureBytes = currentTexture;
    d->peakAccelerationStructureBytes = currentAS;
    d->peakTotalBytes = currentTotal;
}

// -----------------------------------------------------------------------------
// Phase 3: GPU Timing and Memory Pressure
// -----------------------------------------------------------------------------

PassPerformanceStats Device::getPassPerformanceStats() {
    PassPerformanceStats stats;
    auto* d = static_cast<DeviceData*>(native);
    
    stats.renderPassTimeNs = d->renderPassTimeNs.load();
    stats.computePassTimeNs = d->computePassTimeNs.load();
    stats.rayTracingPassTimeNs = d->rayTracingPassTimeNs.load();
    stats.totalPassTimeNs = stats.renderPassTimeNs + stats.computePassTimeNs + stats.rayTracingPassTimeNs;
    stats.renderPassSampleCount = d->renderPassSampleCount.load();
    stats.computePassSampleCount = d->computePassSampleCount.load();
    stats.rayTracingPassSampleCount = d->rayTracingPassSampleCount.load();
    
    return stats;
}

void Device::resetPassPerformanceStats() {
    auto* d = static_cast<DeviceData*>(native);
    
    d->renderPassTimeNs = 0;
    d->computePassTimeNs = 0;
    d->rayTracingPassTimeNs = 0;
    d->renderPassSampleCount = 0;
    d->computePassSampleCount = 0;
    d->rayTracingPassSampleCount = 0;
}

MemoryPressureLevel Device::getMemoryPressureLevel() {
    auto* d = static_cast<DeviceData*>(native);
    auto stats = getResourceMemoryStats();
    
    // Get adapter memory info
    DXGI_QUERY_VIDEO_MEMORY_INFO memInfo = {};
    if (d->adapter) {
        IDXGIAdapter3* adapter3 = nullptr;
        if (SUCCEEDED(d->adapter->QueryInterface(IID_PPV_ARGS(&adapter3)))) {
            adapter3->QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &memInfo);
            adapter3->Release();
        }
    }
    
    // Use budget from DXGI if available, otherwise fall back to tracked total
    uint64_t budget = memInfo.Budget > 0 ? memInfo.Budget : stats.totalTrackedBytes * 2;
    if (budget == 0) {
        return MemoryPressureLevel::Normal;
    }
    
    uint64_t currentUsage = stats.totalTrackedBytes;
    uint64_t warningThreshold = (budget * d->memoryBudget.warningThresholdPercent) / 100;
    uint64_t criticalThreshold = (budget * d->memoryBudget.criticalThresholdPercent) / 100;
    
    if (currentUsage >= criticalThreshold) {
        return MemoryPressureLevel::Critical;
    } else if (currentUsage >= warningThreshold) {
        return MemoryPressureLevel::Warning;
    }
    return MemoryPressureLevel::Normal;
}

void Device::setMemoryBudget(const MemoryBudget& budget) {
    auto* d = static_cast<DeviceData*>(native);
    d->memoryBudget = budget;
}

MemoryBudget Device::getMemoryBudget() {
    auto* d = static_cast<DeviceData*>(native);
    return d->memoryBudget;
}

void Device::setMemoryPressureCallback(MemoryPressureCallback callback) {
    auto* d = static_cast<DeviceData*>(native);
    d->memoryPressureCallback = callback;
}

MemoryPressureLevel Device::checkMemoryPressure() {
    auto* d = static_cast<DeviceData*>(native);
    auto currentLevel = getMemoryPressureLevel();
    auto previousLevel = d->lastPressureLevel.exchange(currentLevel);
    
    if (d->memoryPressureCallback && 
        (currentLevel != previousLevel || currentLevel == MemoryPressureLevel::Critical)) {
        d->memoryPressureCallback(currentLevel, getResourceMemoryStats());
    }
    
    return currentLevel;
}

MetricsWithTiming Device::getMetricsWithTiming() {
    MetricsWithTiming m;
    m.deviceMemory = getMemoryInfo();
    m.resources = getResourceCounters();
    m.commands = getCommandStats();
    m.resourceMemory = getResourceMemoryStats();
    m.passPerformance = getPassPerformanceStats();
    return m;
}

// -----------------------------------------------------------------------
// Resource creation
// -----------------------------------------------------------------------

// `filled`: the caller writes all of it right away, so it can be a kept buffer
// with old contents (DeviceData::takeFreeBuffer()). One without contents is
// always new, so it starts zeroed.
static BufferHandle* createBufferHandle(DeviceData* d, uint64_t size, BufferUsage usage, bool filled) {
    auto* dev = d->device;

    const int u = static_cast<int>(usage);
    bool isReadback = (u & static_cast<int>(BufferUsage::copyDst)) &&
                      (u & static_cast<int>(BufferUsage::mapRead));
    // UAV/scratch buffers need default heap (no CPU mapping)
    bool isUAV = !isReadback &&
                 ((u & static_cast<int>(BufferUsage::storage)) ||
                  (u & static_cast<int>(BufferUsage::accelerationStructureStorage)));

    // On a discrete GPU, vertices, indices and indirect arguments go to its
    // own memory: from an upload heap it would read them over PCIe for every
    // draw. Uniforms stay in the CPU's memory: small, and new every frame.
    const bool copiedInto = (u & static_cast<int>(BufferUsage::copyDst)) != 0;
    const bool gpuReads   = (u & (static_cast<int>(BufferUsage::vertex) | static_cast<int>(BufferUsage::index) |
                                  static_cast<int>(BufferUsage::indirect))) != 0;
    const bool cpuWrites  = (u & static_cast<int>(BufferUsage::mapWrite)) != 0;
    using Memory = DeviceData::BufferMemory;
    const Memory memory = isReadback                                            ? Memory::readback
                        : isUAV                                                 ? Memory::storage
                        : !d->sharedMemoryGpu && gpuReads && !cpuWrites         ? Memory::gpu
                        : copiedInto                                            ? Memory::shared
                                                                                : Memory::upload;

    D3D12_HEAP_PROPERTIES hp = {};
    switch (memory) {
        case Memory::readback: hp.Type = D3D12_HEAP_TYPE_READBACK; break;
        case Memory::storage:
        case Memory::gpu:      hp.Type = D3D12_HEAP_TYPE_DEFAULT; break;
        case Memory::upload:   hp.Type = D3D12_HEAP_TYPE_UPLOAD; break;
        case Memory::shared:
            // An upload heap in all but name: buffers in one can't leave
            // GENERIC_READ, so nothing can be copied into them.
            hp.Type                 = D3D12_HEAP_TYPE_CUSTOM;
            hp.CPUPageProperty      = D3D12_CPU_PAGE_PROPERTY_WRITE_COMBINE;
            hp.MemoryPoolPreference = D3D12_MEMORY_POOL_L0;
            break;
    }

    D3D12_RESOURCE_DESC rd = {};
    rd.Dimension        = D3D12_RESOURCE_DIMENSION_BUFFER;
    rd.Width            = (size + 255) & ~255ULL;  // align to 256 bytes
    rd.Height           = 1;
    rd.DepthOrArraySize = 1;
    rd.MipLevels        = 1;
    rd.Format           = DXGI_FORMAT_UNKNOWN;
    rd.SampleDesc.Count = 1;
    rd.Layout           = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
    rd.Flags            = isUAV ? D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS
                                : D3D12_RESOURCE_FLAG_NONE;

    // Storage buffers start in COMMON: a buffer in COMMON is promoted
    // implicitly to the state its first use in a command list needs (shader
    // resource, unordered access, copy source or destination) and decays back
    // to COMMON when the command list completes, so a storage buffer can be
    // read by a vertex shader (a joint palette), written by a compute shader or
    // uploaded to without barriers. In UNORDERED_ACCESS, reading it as a shader
    // resource was an invalid state. Acceleration structure storage keeps
    // UNORDERED_ACCESS, as before.
    const bool isAccelerationStructure = (u & static_cast<int>(BufferUsage::accelerationStructureStorage)) != 0;
    D3D12_RESOURCE_STATES initialState =
        isReadback              ? D3D12_RESOURCE_STATE_COPY_DEST :
        isAccelerationStructure ? D3D12_RESOURCE_STATE_UNORDERED_ACCESS :
        memory == Memory::upload ? D3D12_RESOURCE_STATE_GENERIC_READ :
                                  D3D12_RESOURCE_STATE_COMMON;

    const UINT64 alignedSize = rd.Width;
    const UINT64 capacity    = filled && !isReadback && !isAccelerationStructure ? DeviceData::bufferCapacity(alignedSize) : 0;
    DeviceData::FreeBuffer kept;
    if (capacity) {
        rd.Width = capacity;
        kept     = d->takeFreeBuffer(capacity, memory);
    }

    ID3D12Resource* resource = kept.resource;
    if (!resource && FAILED(dev->CreateCommittedResource(
            &hp, D3D12_HEAP_FLAG_NONE, &rd,
            initialState,
            nullptr, IID_PPV_ARGS(&resource)))) return nullptr;

    auto* handle     = new BufferHandle();
    handle->resource = resource;
    handle->device   = dev;
    handle->queue      = d->queue;
    handle->size       = size;
    handle->isReadback = isReadback;
    handle->allocatedSize = alignedSize;  // Aligned allocation size
    handle->reuseCapacity = capacity;
    handle->mapped     = kept.mapped;
    handle->memory     = memory;
    handle->copiedInto = copiedInto && !isReadback;
    handle->deviceData = d;
    if (isReadback) handle->lastCopy = std::make_shared<std::atomic<UINT64>>(0);

    // Persistently map CPU-accessible heaps (upload / readback); not for default-heap UAV
    if (memory != Memory::storage && memory != Memory::gpu && !handle->mapped) {
        D3D12_RANGE readRange = { 0, 0 };
        resource->Map(0, &readRange, &handle->mapped);
    }

    d->bufferCount++;
    
    // Phase 2: Track buffer memory
    uint64_t newBufferBytes = d->bufferBytes.fetch_add(alignedSize) + alignedSize;
    
    // Update peak if needed
    uint64_t currentPeak = d->peakBufferBytes.load();
    while (newBufferBytes > currentPeak && !d->peakBufferBytes.compare_exchange_weak(currentPeak, newBufferBytes)) {
        // Retry if another thread updated the peak
    }
    
    // Update total peak
    uint64_t totalBytes = d->bufferBytes.load() + d->textureBytes.load() + 
                          d->accelerationStructureBytes.load() + d->querySetBytes.load();
    uint64_t currentTotalPeak = d->peakTotalBytes.load();
    while (totalBytes > currentTotalPeak && !d->peakTotalBytes.compare_exchange_weak(currentTotalPeak, totalBytes)) {
        // Retry if another thread updated the peak
    }
    
    return handle;
}

std::shared_ptr<Buffer> Device::createBuffer(uint64_t size, BufferUsage usage) {
    auto* handle = createBufferHandle(static_cast<DeviceData*>(native), size, usage, /*filled=*/false);
    return handle ? std::shared_ptr<Buffer>(new Buffer(handle)) : nullptr;
}

std::shared_ptr<Buffer> Device::createBuffer(uint64_t size, BufferUsage usage, void* data) {
    auto* handle = createBufferHandle(static_cast<DeviceData*>(native), size, usage, /*filled=*/data != nullptr);
    if (!handle) return nullptr;
    auto buffer = std::shared_ptr<Buffer>(new Buffer(handle));
    buffer->upload(0, size, data);
    return buffer;
}

std::shared_ptr<Texture> Device::createTexture(
    TextureType type, PixelFormat pixelFormat,
    uint32_t width, uint32_t height, uint32_t depth,
    uint32_t mipLevels, uint32_t samples, TextureUsage usageMode) {

    auto* d   = static_cast<DeviceData*>(native);
    auto* dev = d->device;

    DXGI_FORMAT fmt = toDXGIFormat(pixelFormat);
    if (fmt == DXGI_FORMAT_UNKNOWN) return nullptr;

    D3D12_HEAP_PROPERTIES hp = {};
    hp.Type = D3D12_HEAP_TYPE_DEFAULT;

    // Cube textures always have exactly 6 array layers regardless of the
    // `depth` argument — matches the Vulkan backend's contract (see
    // Device::createTexture() in vulkan/device.cpp, which hardcodes
    // arrayLayers=6 for ttCube and ignores `depth` entirely). Without this,
    // campello_renderer's cube-texture call sites (which all pass depth=1,
    // relying on that contract) created a DirectX resource with only 1
    // array layer, so per-face uploads computed out-of-range subresource
    // indices — confirmed via the D3D12 debug layer (GetCopyableFootprints/
    // CopyTextureRegion "Subresource is too large") escalating to
    // DXGI_ERROR_DEVICE_HUNG.
    uint32_t resolvedDepth = (type == TextureType::ttCube) ? 6u : std::max(depth, 1u);

    D3D12_RESOURCE_DESC rd = {};
    rd.Width            = std::max(width, 1u);
    rd.Height           = std::max(height, 1u);
    rd.DepthOrArraySize = static_cast<UINT16>(resolvedDepth);
    rd.MipLevels        = static_cast<UINT16>(std::max(mipLevels, 1u));
    rd.Format           = fmt;
    rd.SampleDesc.Count = std::max(samples, 1u);

    const int u = static_cast<int>(usageMode);
    // A sampled depth texture: typeless, with a DSV and an SRV of their own
    // formats (see depthTypelessFormat()).
    const bool sampledDepth = isDepthFormat(pixelFormat) && pixelFormat != PixelFormat::stencil8 &&
                              (u & static_cast<int>(TextureUsage::textureBinding)) &&
                              type == TextureType::tt2d && resolvedDepth == 1 && std::max(samples, 1u) == 1;
    if (sampledDepth) rd.Format = depthTypelessFormat(pixelFormat);
    rd.Flags = D3D12_RESOURCE_FLAG_NONE;
    if (u & static_cast<int>(TextureUsage::renderTarget)) {
        if (isDepthFormat(pixelFormat))
            rd.Flags |= D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL;
        else
            rd.Flags |= D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET;
    }
    if (u & static_cast<int>(TextureUsage::storageBinding))
        rd.Flags |= D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
    // A colour texture with a mip chain can also be a render target, so
    // CommandEncoder::generateMipmaps() (which renders each mip from the one
    // above) works on it whatever its usage. Without the flag its RTVs were
    // invalid and the generated mips stayed black (e.g. an environment cube
    // uploaded with copyDst | textureBinding). Only the resource flag: no RTV
    // is made and the initial state is unchanged. Skipped for formats that
    // can't be render targets (block-compressed ones).
    if (rd.MipLevels > 1 && !isDepthFormat(pixelFormat) && type != TextureType::tt3d &&
        !(rd.Flags & D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET)) {
        D3D12_FEATURE_DATA_FORMAT_SUPPORT support = {};
        support.Format = fmt;
        if (SUCCEEDED(dev->CheckFeatureSupport(D3D12_FEATURE_FORMAT_SUPPORT, &support, sizeof(support))) &&
            (support.Support1 & D3D12_FORMAT_SUPPORT1_RENDER_TARGET)) {
            rd.Flags |= D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET;
        }
    }

    switch (type) {
        case TextureType::tt1d:
            rd.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE1D;
            break;
        case TextureType::tt3d:
            rd.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE3D;
            break;
        default:
            rd.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
            break;
    }

    D3D12_RESOURCE_STATES initialState = D3D12_RESOURCE_STATE_COMMON;
    D3D12_CLEAR_VALUE clearVal = {};
    D3D12_CLEAR_VALUE* pClear = nullptr;
    if (u & static_cast<int>(TextureUsage::renderTarget)) {
        if (isDepthFormat(pixelFormat)) {
            initialState = D3D12_RESOURCE_STATE_DEPTH_WRITE;
            clearVal.Format               = fmt;
            clearVal.DepthStencil.Depth   = 1.0f;
            clearVal.DepthStencil.Stencil = 0;
            pClear = &clearVal;
        } else {
            // Opaque black. Passes clear to their own colour, which the debug
            // layer reports as a mismatch: a performance hint, filtered in
            // the info queue (see where it's acquired).
            initialState = D3D12_RESOURCE_STATE_RENDER_TARGET;
            clearVal.Format   = fmt;
            clearVal.Color[3] = 1.0f;
            pClear = &clearVal;
        }
    }

    ID3D12Resource* resource = nullptr;
    if (FAILED(dev->CreateCommittedResource(
            &hp, D3D12_HEAP_FLAG_NONE, &rd,
            initialState, pClear, IID_PPV_ARGS(&resource)))) return nullptr;

    auto* handle           = new TextureHandle();
    handle->resource       = resource;
    handle->device         = dev;
    handle->deviceData     = d;
    handle->format         = pixelFormat;
    handle->dimension      = type;
    handle->width          = width;
    handle->height         = height;
    handle->depthOrLayers  = resolvedDepth;
    handle->mipLevels      = std::max(mipLevels, 1u);
    handle->sampleCount    = std::max(samples, 1u);
    handle->usage          = usageMode;
    handle->queue          = d->queue;
    handle->currentState   = initialState;

    // Pre-create the RTV/DSV if this texture is a render target
    if (u & static_cast<int>(TextureUsage::renderTarget)) {
        if (isDepthFormat(pixelFormat)) {
            handle->dsvIndex = d->allocDsvIndex();
            if (handle->dsvIndex == static_cast<UINT>(-1)) {
                // dsvHeap exhausted (see allocDsvIndex()'s doc comment) —
                // fail the texture creation instead of writing a DSV past
                // the heap's backing storage.
                delete handle;
                resource->Release();
                return nullptr;
            }
            handle->dsvHandle = d->dsvCpuAt(handle->dsvIndex);
            if (sampledDepth) {
                D3D12_DEPTH_STENCIL_VIEW_DESC dsvDesc = {};
                dsvDesc.Format             = fmt;
                dsvDesc.ViewDimension      = D3D12_DSV_DIMENSION_TEXTURE2D;
                dsvDesc.Texture2D.MipSlice = 0;
                dev->CreateDepthStencilView(resource, &dsvDesc, handle->dsvHandle);
            } else {
                dev->CreateDepthStencilView(resource, nullptr, handle->dsvHandle);
            }
        } else {
            handle->rtvExtraIndex = d->allocRtvExtraIndex();
            if (handle->rtvExtraIndex == static_cast<UINT>(-1)) {
                // rtvExtraHeap exhausted (see allocRtvExtraIndex()'s doc
                // comment) — fail the texture creation instead of writing
                // an RTV past the heap's backing storage.
                delete handle;
                resource->Release();
                return nullptr;
            }
            handle->rtvHandle = d->rtvExtraCpuAt(handle->rtvExtraIndex);
            dev->CreateRenderTargetView(resource, nullptr, handle->rtvHandle);
        }
    }

    // A sampled depth texture's SRV reads its depth plane.
    if (sampledDepth) {
        D3D12_SHADER_RESOURCE_VIEW_DESC srvDesc = {};
        srvDesc.Format                    = depthSrvFormat(pixelFormat);
        srvDesc.Shader4ComponentMapping   = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
        srvDesc.ViewDimension             = D3D12_SRV_DIMENSION_TEXTURE2D;
        srvDesc.Texture2D.MostDetailedMip = 0;
        srvDesc.Texture2D.MipLevels       = handle->mipLevels;
        handle->srvCpuHandle = d->allocSrvStagingCpu();
        dev->CreateShaderResourceView(resource, &srvDesc, handle->srvCpuHandle);
    }

    // Pre-create an SRV for shader-sampled textures so createBindGroup can copy it
    if ((u & static_cast<int>(TextureUsage::textureBinding)) && !isDepthFormat(pixelFormat)) {
        D3D12_SHADER_RESOURCE_VIEW_DESC srvDesc = {};
        srvDesc.Format                  = fmt;
        srvDesc.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
        uint32_t layers = resolvedDepth;
        switch (type) {
            case TextureType::tt1d:
                srvDesc.ViewDimension             = D3D12_SRV_DIMENSION_TEXTURE1D;
                srvDesc.Texture1D.MostDetailedMip = 0;
                srvDesc.Texture1D.MipLevels       = handle->mipLevels;
                break;
            case TextureType::tt3d:
                srvDesc.ViewDimension             = D3D12_SRV_DIMENSION_TEXTURE3D;
                srvDesc.Texture3D.MostDetailedMip = 0;
                srvDesc.Texture3D.MipLevels       = handle->mipLevels;
                break;
            case TextureType::ttCube:
                srvDesc.ViewDimension                   = D3D12_SRV_DIMENSION_TEXTURECUBE;
                srvDesc.TextureCube.MostDetailedMip     = 0;
                srvDesc.TextureCube.MipLevels           = handle->mipLevels;
                srvDesc.TextureCube.ResourceMinLODClamp = 0.0f;
                break;
            case TextureType::ttCubeArray:
                srvDesc.ViewDimension                        = D3D12_SRV_DIMENSION_TEXTURECUBEARRAY;
                srvDesc.TextureCubeArray.MostDetailedMip      = 0;
                srvDesc.TextureCubeArray.MipLevels            = handle->mipLevels;
                srvDesc.TextureCubeArray.First2DArrayFace     = 0;
                srvDesc.TextureCubeArray.NumCubes             = layers / 6;
                srvDesc.TextureCubeArray.ResourceMinLODClamp  = 0.0f;
                break;
            default:
                if (layers > 1) {
                    srvDesc.ViewDimension                  = D3D12_SRV_DIMENSION_TEXTURE2DARRAY;
                    srvDesc.Texture2DArray.MostDetailedMip = 0;
                    srvDesc.Texture2DArray.MipLevels       = handle->mipLevels;
                    srvDesc.Texture2DArray.FirstArraySlice = 0;
                    srvDesc.Texture2DArray.ArraySize       = layers;
                } else {
                    srvDesc.ViewDimension             = D3D12_SRV_DIMENSION_TEXTURE2D;
                    srvDesc.Texture2D.MostDetailedMip = 0;
                    srvDesc.Texture2D.MipLevels       = handle->mipLevels;
                }
                break;
        }
        // Allocated from the non-shader-visible staging heap, NOT srvHeap:
        // createBindGroup() later CopyDescriptorsSimple()s this handle INTO
        // srvHeap, and D3D12 forbids reading FROM a shader-visible heap as a
        // copy source — see srvStagingHeap's doc comment in common.hpp.
        handle->srvCpuHandle = d->allocSrvStagingCpu();
        dev->CreateShaderResourceView(resource, &srvDesc, handle->srvCpuHandle);
    }

    d->textureCount++;
    
    // Phase 2: Estimate texture memory (actual allocation is GPU-dependent)
    // Calculate size based on dimensions, format, and mip levels
    uint32_t formatSize = 4;  // Default to 4 bytes (RGBA8)
    switch (pixelFormat) {
        case PixelFormat::r8unorm:
        case PixelFormat::r8uint:
        case PixelFormat::r8sint:
        case PixelFormat::stencil8:
            formatSize = 1; break;
        case PixelFormat::r16unorm:
        case PixelFormat::r16float:
        case PixelFormat::rg8unorm:
        case PixelFormat::rg8uint:
        case PixelFormat::depth16unorm:
            formatSize = 2; break;
        case PixelFormat::r32float:
        case PixelFormat::rg16float:
        case PixelFormat::rgba8unorm:
        case PixelFormat::bgra8unorm:
        case PixelFormat::depth24plus_stencil8:
            formatSize = 4; break;
        case PixelFormat::rg32float:
        case PixelFormat::rgba16float:
            formatSize = 8; break;
        case PixelFormat::rgba32float:
            formatSize = 16; break;
        default: formatSize = 4; break;
    }
    
    uint64_t texSize = 0;
    uint32_t w = width, h = height, dep = resolvedDepth;
    for (uint32_t mip = 0; mip < mipLevels; mip++) {
        texSize += static_cast<uint64_t>(w) * h * dep * formatSize * samples;
        w = std::max(1u, w / 2);
        h = std::max(1u, h / 2);
        dep = std::max(1u, dep / 2);
    }
    handle->allocatedSize = texSize;
    
    uint64_t newTextureBytes = d->textureBytes.fetch_add(texSize) + texSize;
    
    // Update peak if needed
    uint64_t currentPeak = d->peakTextureBytes.load();
    while (newTextureBytes > currentPeak && !d->peakTextureBytes.compare_exchange_weak(currentPeak, newTextureBytes)) {
        // Retry if another thread updated the peak
    }
    
    // Update total peak
    uint64_t totalBytes = d->bufferBytes.load() + d->textureBytes.load() + 
                          d->accelerationStructureBytes.load() + d->querySetBytes.load();
    uint64_t currentTotalPeak = d->peakTotalBytes.load();
    while (totalBytes > currentTotalPeak && !d->peakTotalBytes.compare_exchange_weak(currentTotalPeak, totalBytes)) {
        // Retry if another thread updated the peak
    }
    
    return std::shared_ptr<Texture>(new Texture(handle));
}

std::shared_ptr<ShaderModule> Device::createShaderModule(
    const uint8_t* buffer, uint64_t size) {
    auto* h = new ShaderModuleHandle();
    h->bytecode.assign(buffer, buffer + size);
    
    auto* d = static_cast<DeviceData*>(native);
    d->shaderModuleCount++;
    
    return std::shared_ptr<ShaderModule>(new ShaderModule(h));
}

std::shared_ptr<ShaderModule> Device::createShaderModule(const char *wgslSource) {
    (void)wgslSource;
    return nullptr; // WGSL not supported on DirectX backend
}

std::shared_ptr<RenderPipeline> Device::createRenderPipeline(
    const RenderPipelineDescriptor& descriptor) {
    // No advanced blend operations here (Feature::advancedBlendOperations).
    if (usesAdvancedBlendOperation(descriptor.fragment)) return nullptr;
    detail::WaitScope wait("Device::createRenderPipeline");  // for the shader compiler

    auto* d   = static_cast<DeviceData*>(native);
    auto* dev = d->device;

    // Root signature comes from descriptor.layout (a PipelineLayout built from
    // the caller's BindGroupLayouts), matching the documented contract in
    // RenderPipelineDescriptor::layout and mirroring createComputePipeline()
    // below. Previously this always built its own fixed 4-table PBR/IBL
    // root signature (SRV-only, no CBV range) and ignored descriptor.layout
    // entirely, so no render pipeline could ever bind a uniform buffer.
    ID3D12RootSignature* rootSig = nullptr;
    if (descriptor.layout) {
        auto* plh = static_cast<PipelineLayoutHandle*>(descriptor.layout->native);
        rootSig = plh ? plh->rootSignature : nullptr;
        if (rootSig) rootSig->AddRef();
    }
    if (!rootSig) rootSig = createUniversalRootSignature(dev, {});
    if (!rootSig) return nullptr;

    // Input layout from vertex descriptor
    std::vector<D3D12_INPUT_ELEMENT_DESC> inputElements;
    for (size_t bi = 0; bi < descriptor.vertex.buffers.size(); ++bi) {
        const auto& layout = descriptor.vertex.buffers[bi];
        for (const auto& attr : layout.attributes) {
            D3D12_INPUT_ELEMENT_DESC e = {};
            e.SemanticName         = "TEXCOORD";
            e.SemanticIndex        = attr.shaderLocation;
            e.Format               = toDXGIVertexFormat(attr.componentType, attr.accessorType, attr.normalized);
            e.InputSlot            = static_cast<UINT>(bi);
            e.AlignedByteOffset    = static_cast<UINT>(attr.offset);
            e.InputSlotClass       = (layout.stepMode == StepMode::instance)
                ? D3D12_INPUT_CLASSIFICATION_PER_INSTANCE_DATA
                : D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA;
            e.InstanceDataStepRate = (layout.stepMode == StepMode::instance) ? 1 : 0;
            inputElements.push_back(e);
        }
    }

    D3D12_GRAPHICS_PIPELINE_STATE_DESC psd = {};
    psd.pRootSignature = rootSig;

    // Vertex shader
    if (descriptor.vertex.module) {
        auto* sm = static_cast<ShaderModuleHandle*>(descriptor.vertex.module->native);
        psd.VS = { sm->bytecode.data(), sm->bytecode.size() };
    }

    // Pixel shader
    if (descriptor.fragment && descriptor.fragment->module) {
        auto* sm = static_cast<ShaderModuleHandle*>(descriptor.fragment->module->native);
        psd.PS = { sm->bytecode.data(), sm->bytecode.size() };
    }

    // Input layout
    psd.InputLayout = { inputElements.data(), static_cast<UINT>(inputElements.size()) };

    // Rasterizer state
    psd.RasterizerState.FillMode              = D3D12_FILL_MODE_SOLID;
    psd.RasterizerState.FrontCounterClockwise =
        (descriptor.frontFace == FrontFace::ccw) ? TRUE : FALSE;
    switch (descriptor.cullMode) {
        case CullMode::back:  psd.RasterizerState.CullMode = D3D12_CULL_MODE_BACK;  break;
        case CullMode::front: psd.RasterizerState.CullMode = D3D12_CULL_MODE_FRONT; break;
        default:              psd.RasterizerState.CullMode = D3D12_CULL_MODE_NONE;  break;
    }
    psd.RasterizerState.DepthClipEnable = TRUE;
    psd.RasterizerState.DepthBias       =
        descriptor.depthStencil ? static_cast<INT>(descriptor.depthStencil->depthBias) : 0;
    psd.RasterizerState.DepthBiasClamp  =
        descriptor.depthStencil ? descriptor.depthStencil->depthBiasClamp : 0.0f;
    psd.RasterizerState.SlopeScaledDepthBias =
        descriptor.depthStencil ? descriptor.depthStencil->depthBiasSlopeScale : 0.0f;

    // Blend state — one entry per color target
    psd.BlendState.AlphaToCoverageEnable = FALSE;
    if (descriptor.fragment) {
        psd.BlendState.IndependentBlendEnable = descriptor.fragment->targets.size() > 1 ? TRUE : FALSE;
        for (size_t i = 0; i < descriptor.fragment->targets.size() && i < 8; ++i) {
            const auto& cs = descriptor.fragment->targets[i];
            auto& rt = psd.BlendState.RenderTarget[i];
            rt.RenderTargetWriteMask = D3D12_COLOR_WRITE_ENABLE_ALL;
            if (cs.blend) {
                rt.BlendEnable    = TRUE;
                rt.SrcBlend       = toD3D12Blend(cs.blend->color.srcFactor);
                rt.DestBlend      = toD3D12Blend(cs.blend->color.dstFactor);
                rt.BlendOp        = toD3D12BlendOp(cs.blend->color.operation);
                rt.SrcBlendAlpha  = toD3D12Blend(cs.blend->alpha.srcFactor);
                rt.DestBlendAlpha = toD3D12Blend(cs.blend->alpha.dstFactor);
                rt.BlendOpAlpha   = toD3D12BlendOp(cs.blend->alpha.operation);
            } else {
                rt.BlendEnable    = FALSE;
                rt.SrcBlend       = D3D12_BLEND_ONE;
                rt.DestBlend      = D3D12_BLEND_ZERO;
                rt.BlendOp        = D3D12_BLEND_OP_ADD;
                rt.SrcBlendAlpha  = D3D12_BLEND_ONE;
                rt.DestBlendAlpha = D3D12_BLEND_ZERO;
                rt.BlendOpAlpha   = D3D12_BLEND_OP_ADD;
            }
        }
    } else {
        psd.BlendState.IndependentBlendEnable = FALSE;
        psd.BlendState.RenderTarget[0].RenderTargetWriteMask = D3D12_COLOR_WRITE_ENABLE_ALL;
    }

    // Depth-stencil state
    if (descriptor.depthStencil) {
        const auto& ds = *descriptor.depthStencil;
        psd.DepthStencilState.DepthEnable    = ds.depthCompare != CompareOp::always ? TRUE : TRUE;
        psd.DepthStencilState.DepthWriteMask =
            ds.depthWriteEnabled ? D3D12_DEPTH_WRITE_MASK_ALL : D3D12_DEPTH_WRITE_MASK_ZERO;
        psd.DepthStencilState.DepthFunc      = toD3D12Compare(ds.depthCompare);
        if (ds.stencilFront || ds.stencilBack) {
            psd.DepthStencilState.StencilEnable = TRUE;
            psd.DepthStencilState.StencilReadMask  = 0xFF;
            psd.DepthStencilState.StencilWriteMask = 0xFF;
            auto setFace = [](D3D12_DEPTH_STENCILOP_DESC& out, const StencilDescriptor& s) {
                out.StencilFailOp      = toD3D12StencilOp(s.failOp);
                out.StencilDepthFailOp = toD3D12StencilOp(s.depthFailOp);
                out.StencilPassOp      = toD3D12StencilOp(s.passOp);
                out.StencilFunc        = toD3D12Compare(s.compare);
            };
            if (ds.stencilFront) setFace(psd.DepthStencilState.FrontFace, *ds.stencilFront);
            if (ds.stencilBack)  setFace(psd.DepthStencilState.BackFace,  *ds.stencilBack);
        }
        psd.DSVFormat = toDXGIFormat(ds.format);
    } else {
        psd.DepthStencilState.DepthEnable   = FALSE;
        psd.DepthStencilState.StencilEnable = FALSE;
    }

    // Render target formats
    if (descriptor.fragment) {
        psd.NumRenderTargets = static_cast<UINT>(descriptor.fragment->targets.size());
        for (size_t i = 0; i < descriptor.fragment->targets.size() && i < 8; ++i)
            psd.RTVFormats[i] = toDXGIFormat(descriptor.fragment->targets[i].format);
    } else {
        // Depth-only pipelines (no fragment stage, e.g. a shadow map pass)
        // have no render targets. Declaring one made the PSO disagree with a
        // pass that binds only a depth attachment.
        psd.NumRenderTargets = 0;
    }

    // Topology type
    switch (descriptor.topology) {
        case PrimitiveTopology::pointList:
            psd.PrimitiveTopologyType = D3D12_PRIMITIVE_TOPOLOGY_TYPE_POINT; break;
        case PrimitiveTopology::lineList:
        case PrimitiveTopology::lineStrip:
            psd.PrimitiveTopologyType = D3D12_PRIMITIVE_TOPOLOGY_TYPE_LINE;  break;
        default:
            psd.PrimitiveTopologyType = D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE; break;
    }

    psd.SampleMask        = UINT_MAX;
    psd.SampleDesc.Count  = std::max(descriptor.sampleCount, 1u);

    ID3D12PipelineState* pso = nullptr;
    if (FAILED(dev->CreateGraphicsPipelineState(&psd, IID_PPV_ARGS(&pso)))) {
        rootSig->Release(); return nullptr;
    }

    auto* h           = new RenderPipelineHandle();
    h->owner = d;
    h->pso            = pso;
    h->rootSignature  = rootSig;
    if (descriptor.layout && descriptor.layout->native)
        h->groupParams = static_cast<PipelineLayoutHandle*>(descriptor.layout->native)->groupParams;
    h->topology       = toPrimitiveTopology(descriptor.topology);
    h->vertexStrides.reserve(descriptor.vertex.buffers.size());
    for (const auto& layout : descriptor.vertex.buffers)
        h->vertexStrides.push_back(static_cast<UINT>(layout.arrayStride));
    d->renderPipelineCount++;
    return std::shared_ptr<RenderPipeline>(new RenderPipeline(h));
}

std::shared_ptr<ComputePipeline> Device::createComputePipeline(
    const ComputePipelineDescriptor& descriptor) {
    detail::WaitScope wait("Device::createComputePipeline");  // for the shader compiler

    auto* d   = static_cast<DeviceData*>(native);
    auto* dev = d->device;
    if (!descriptor.compute.module) return nullptr;

    ID3D12RootSignature* rootSig = nullptr;
    uint64_t rootHash = 0;
    if (descriptor.layout) {
        auto* plh = static_cast<PipelineLayoutHandle*>(descriptor.layout->native);
        rootSig = plh ? plh->rootSignature : nullptr;
        if (rootSig) { rootSig->AddRef(); rootHash = plh->rootHash; }
    }
    if (!rootSig) rootSig = createUniversalRootSignature(dev, {}, nullptr, &rootHash);
    if (!rootSig) return nullptr;

    auto* sm = static_cast<ShaderModuleHandle*>(descriptor.compute.module->native);
    D3D12_COMPUTE_PIPELINE_STATE_DESC psd = {};
    psd.pRootSignature = rootSig;
    psd.CS             = { sm->bytecode.data(), sm->bytecode.size() };

    // Kept from an earlier run (setPipelineCacheDirectory): the driver's
    // compiled blob, named by the shader and the root signature.
    std::filesystem::path kept;
    std::vector<char> blob;
    {
        std::lock_guard<std::mutex> lock(d->pipelineCacheLock);
        if (!d->pipelineCacheDir.empty()) {
            uint64_t key = fnv64(sm->bytecode.data(), sm->bytecode.size());
            key = fnv64(&rootHash, sizeof(rootHash), key);
            char name[40];
            std::snprintf(name, sizeof(name), "cs-%016llx.bin", static_cast<unsigned long long>(key));
            kept = std::filesystem::path(d->pipelineCacheDir) / name;
        }
    }
    if (!kept.empty()) {
        std::ifstream in(kept, std::ios::binary);
        if (in) blob.assign(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
    }
    ID3D12PipelineState* pso = nullptr;
    bool loaded = false;
    if (!blob.empty()) {
        psd.CachedPSO = { blob.data(), blob.size() };
        loaded = SUCCEEDED(dev->CreateComputePipelineState(&psd, IID_PPV_ARGS(&pso)));
        psd.CachedPSO = {};   // refused (another driver or GPU): made again below, and kept anew
    }
    if (!loaded && FAILED(dev->CreateComputePipelineState(&psd, IID_PPV_ARGS(&pso)))) {
        rootSig->Release(); return nullptr;
    }
    if (!kept.empty() && !loaded) {
        ID3DBlob* cached = nullptr;
        if (SUCCEEDED(pso->GetCachedBlob(&cached)) && cached) {
            // Written whole: a temporary file renamed, so a reader never sees half of one.
            std::error_code ec;
            std::filesystem::create_directories(kept.parent_path(), ec);
            std::random_device rd;
            auto tmp = kept;
            tmp += "." + std::to_string(rd()) + ".tmp";
            {
                std::ofstream out(tmp, std::ios::binary);
                out.write(static_cast<const char*>(cached->GetBufferPointer()),
                          static_cast<std::streamsize>(cached->GetBufferSize()));
            }
            std::filesystem::rename(tmp, kept, ec);
            if (ec) std::filesystem::remove(tmp, ec);
            cached->Release();
        }
    }

    auto* h          = new ComputePipelineHandle();
    h->owner = d;
    h->pso           = pso;
    h->rootSignature = rootSig;
    if (descriptor.layout && descriptor.layout->native)
        h->groupParams = static_cast<PipelineLayoutHandle*>(descriptor.layout->native)->groupParams;
    d->computePipelineCount++;
    auto computePipeline = std::shared_ptr<ComputePipeline>(new ComputePipeline(h));
    computePipeline->declaredSize = descriptor.compute.workgroupSize;
    return computePipeline;
}

std::shared_ptr<BindGroupLayout> Device::createBindGroupLayout(
    const BindGroupLayoutDescriptor& descriptor) {

    auto* h = new BindGroupLayoutHandle();
    for (const auto& entry : descriptor.entries) {
        D3D12_DESCRIPTOR_RANGE1 range = {};
        range.RegisterSpace             = 0;
        range.BaseShaderRegister        = entry.binding;
        range.NumDescriptors            = 1;
        range.OffsetInDescriptorsFromTableStart =
            D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND;
        range.Flags = D3D12_DESCRIPTOR_RANGE_FLAG_NONE;

        switch (entry.type) {
            case EntryObjectType::buffer:
                // Uniform -> CBV, read-only storage -> SRV, (writable)
                // storage -> UAV; storage buffers are raw views
                // ((RW)ByteAddressBuffer, see createBindGroup()).
                range.RangeType = entry.data.buffer.type == EntryObjectBufferType::uniform
                    ? D3D12_DESCRIPTOR_RANGE_TYPE_CBV
                    : entry.data.buffer.type == EntryObjectBufferType::storage
                        ? D3D12_DESCRIPTOR_RANGE_TYPE_UAV
                        : D3D12_DESCRIPTOR_RANGE_TYPE_SRV;
                break;
            case EntryObjectType::texture:
                range.RangeType = D3D12_DESCRIPTOR_RANGE_TYPE_SRV;
                break;
            case EntryObjectType::storageTexture:
                // RWTexture2D (u register); read-only: Texture2D (t register).
                range.RangeType = entry.data.storageTexture.access == StorageTextureAccess::readOnly
                    ? D3D12_DESCRIPTOR_RANGE_TYPE_SRV
                    : D3D12_DESCRIPTOR_RANGE_TYPE_UAV;
                break;
            case EntryObjectType::sampler:
                range.RangeType = D3D12_DESCRIPTOR_RANGE_TYPE_SAMPLER;
                break;
            case EntryObjectType::accelerationStructure:
                // DXR acceleration structures are accessed as SRVs.
                range.RangeType = D3D12_DESCRIPTOR_RANGE_TYPE_SRV;
                break;
        }
        h->ranges.push_back(range);
        ++h->numDescriptors;
    }
    
    auto* deviceData = static_cast<DeviceData*>(native);
    deviceData->bindGroupLayoutCount++;
    return std::shared_ptr<BindGroupLayout>(new BindGroupLayout(h));
}

std::shared_ptr<BindGroup> Device::createBindGroup(
    const BindGroupDescriptor& descriptor, bool persistent) {
    // For each texture entry, allocate an SRV slot in the shader-visible
    // heap by copying the pre-built SRV. The base GPU handle of the first
    // slot is stored so SetGraphicsRootDescriptorTable can point at it.
    //
    // NOTE: with srvFreeSlots reuse (see DeviceData's doc comment), slots
    // allocated within one createBindGroup() call are NOT guaranteed
    // contiguous the way they always were when srvOffset only incremented.
    // Every BindGroupLayout actually used by campello_widgets' DirectX
    // backend has at most one non-sampler entry, so this doesn't matter in
    // practice today — but a hypothetical future layout with 2+ SRV/CBV
    // entries bound as a single descriptor table would need contiguous
    // allocation here, which this does not currently guarantee.
    auto* h   = new BindGroupHandle();
    auto* d   = static_cast<DeviceData*>(native);
    auto* dev = d->device;
    h->deviceData = d;
    auto* layoutHandle = descriptor.layout && descriptor.layout->native
                             ? static_cast<BindGroupLayoutHandle*>(descriptor.layout->native)
                             : nullptr;

    // Count non-sampler entries up front and reserve one contiguous run for
    // all of them — see allocSrvIndexRange()'s doc comment for why this
    // must be contiguous rather than N independent allocSrvIndex() calls.
    UINT nonSamplerCount = 0;
    UINT samplerCount    = 0;
    for (const auto& entry : descriptor.entries) {
        if (auto* bbPtr = std::get_if<BufferBinding>(&entry.resource)) {
            if (bbPtr->buffer && bbPtr->buffer->native) ++nonSamplerCount;
        } else if (auto* texPtr = std::get_if<std::shared_ptr<Texture>>(&entry.resource)) {
            if (*texPtr && (*texPtr)->native) ++nonSamplerCount;
        } else if (auto* asPtr = std::get_if<std::shared_ptr<AccelerationStructure>>(&entry.resource)) {
            if (*asPtr && (*asPtr)->native) ++nonSamplerCount;
        } else if (auto* sampPtr = std::get_if<std::shared_ptr<Sampler>>(&entry.resource)) {
            if (*sampPtr && (*sampPtr)->native) ++samplerCount;
        }
    }

    bool haveSrv  = nonSamplerCount > 0;
    UINT baseIdx  = haveSrv ? d->allocSrvIndexRange(nonSamplerCount) : 0;
    UINT nextIdx  = baseIdx;

    // The sampler table: one contiguous run of the shader-visible sampler heap
    // for this bind group's sampler entries (see allocSamplerIndexRange()'s
    // doc comment for why contiguity is required), shared with every other
    // bind group that has the same samplers in the same order
    // (DeviceData::samplerTables).
    bool haveSampler   = samplerCount > 0;
    UINT baseSamplerIdx = 0;
    if (haveSampler) {
        std::vector<SamplerHandle*> samplers;
        for (const auto& entry : descriptor.entries) {
            if (auto* sampPtr = std::get_if<std::shared_ptr<Sampler>>(&entry.resource)) {
                if (*sampPtr && (*sampPtr)->native) {
                    auto* sh = static_cast<SamplerHandle*>((*sampPtr)->native);
                    samplers.push_back(sh);
                    h->samplerKey.push_back(sh->id);
                }
            }
        }
        std::lock_guard<std::mutex> lock(d->samplerTableMutex);
        auto it = d->samplerTables.find(h->samplerKey);
        if (it != d->samplerTables.end()) {
            ++it->second.refs;
            baseSamplerIdx = it->second.base;
        } else {
            baseSamplerIdx = d->allocSamplerIndexRange(samplerCount);
            if (baseSamplerIdx != static_cast<UINT>(-1)) {
                for (UINT i = 0; i < samplerCount; ++i) {
                    if (samplers[i]->cpuHandle.ptr != 0)
                        dev->CopyDescriptorsSimple(1, d->samplerCpuAt(baseSamplerIdx + i), samplers[i]->cpuHandle,
                                                   D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER);
                }
                d->samplerTables[h->samplerKey] = { baseSamplerIdx, samplerCount, 1 };
            }
        }
    }
    if (haveSampler && baseSamplerIdx == static_cast<UINT>(-1)) {
        // samplerHeap exhausted (see allocSamplerIndexRange()'s doc
        // comment) — fail the bind group instead of writing sampler
        // descriptors past the heap's backing storage. Free the SRV range
        // already reserved above so this doesn't also leak it.
        if (haveSrv) {
            std::vector<UINT> range;
            range.reserve(nonSamplerCount);
            for (UINT i = 0; i < nonSamplerCount; ++i) range.push_back(baseIdx + i);
            d->freeSrvSlots(range);
        }
        delete h;
        return nullptr;
    }

    for (const auto& entry : descriptor.entries) {
        if (auto* bbPtr = std::get_if<BufferBinding>(&entry.resource)) {
            auto& bb = *bbPtr;
            if (bb.buffer && bb.buffer->native) {
                auto* bh = static_cast<BufferHandle*>(bb.buffer->native);
                UINT idx = nextIdx++;
                h->srvSlotIndices.push_back(idx);
                D3D12_CPU_DESCRIPTOR_HANDLE dst = d->srvCpuAt(idx);
                // Uniform buffers -> CBV; (read-only) storage buffers, whose
                // layout range is an SRV, -> a raw SRV (ByteAddressBuffer).
                // A binding number can also be a texture's (separate
                // register types), so a CBV range at this binding wins.
                // A UAV range (writable storage) -> a raw UAV (RWByteAddressBuffer).
                bool storage = false, writable = false;
                if (layoutHandle) {
                    bool cbv = false, srv = false, uav = false;
                    for (const auto& range : layoutHandle->ranges) {
                        if (range.BaseShaderRegister != entry.binding) continue;
                        cbv |= range.RangeType == D3D12_DESCRIPTOR_RANGE_TYPE_CBV;
                        srv |= range.RangeType == D3D12_DESCRIPTOR_RANGE_TYPE_SRV;
                        uav |= range.RangeType == D3D12_DESCRIPTOR_RANGE_TYPE_UAV;
                    }
                    storage  = srv && !cbv && !uav;
                    writable = uav && !cbv;
                }
                if (writable) {
                    const uint64_t size = bb.size > 0 ? bb.size : (bh->size > bb.offset ? bh->size - bb.offset : 0);
                    D3D12_UNORDERED_ACCESS_VIEW_DESC uavDesc = {};
                    uavDesc.Format              = DXGI_FORMAT_R32_TYPELESS;
                    uavDesc.ViewDimension       = D3D12_UAV_DIMENSION_BUFFER;
                    uavDesc.Buffer.FirstElement = bb.offset / 4;
                    uavDesc.Buffer.NumElements  = static_cast<UINT>(size / 4);
                    uavDesc.Buffer.Flags        = D3D12_BUFFER_UAV_FLAG_RAW;
                    dev->CreateUnorderedAccessView(bh->resource, nullptr, &uavDesc, dst);
                    h->writableBuffers.push_back(bb.buffer);
                } else if (storage) {
                    const uint64_t size = bb.size > 0 ? bb.size : (bh->size > bb.offset ? bh->size - bb.offset : 0);
                    D3D12_SHADER_RESOURCE_VIEW_DESC srvDesc = {};
                    srvDesc.Format                  = DXGI_FORMAT_R32_TYPELESS;
                    srvDesc.ViewDimension           = D3D12_SRV_DIMENSION_BUFFER;
                    srvDesc.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
                    srvDesc.Buffer.FirstElement     = bb.offset / 4;
                    srvDesc.Buffer.NumElements      = static_cast<UINT>(size / 4);
                    srvDesc.Buffer.Flags            = D3D12_BUFFER_SRV_FLAG_RAW;
                    dev->CreateShaderResourceView(bh->resource, &srvDesc, dst);
                } else {
                    D3D12_CONSTANT_BUFFER_VIEW_DESC cbvDesc = {};
                    cbvDesc.BufferLocation = bh->resource->GetGPUVirtualAddress() + bb.offset;
                    cbvDesc.SizeInBytes    = static_cast<UINT>((bb.size + 255) & ~255ULL);
                    dev->CreateConstantBufferView(&cbvDesc, dst);
                }
            }
        } else if (auto* texPtr = std::get_if<std::shared_ptr<Texture>>(&entry.resource)) {
            auto& tex = *texPtr;
            if (tex && tex->native) {
                auto* th = static_cast<TextureHandle*>(tex->native);
                UINT idx = nextIdx++;
                h->srvSlotIndices.push_back(idx);
                D3D12_CPU_DESCRIPTOR_HANDLE dst = d->srvCpuAt(idx);
                // A storage texture the layout made a UAV: a typed UAV of
                // mip 0, used in UNORDERED_ACCESS by compute passes
                // (ComputePassEncoder::setBindGroup()/end()).
                bool uav = false;
                if (layoutHandle)
                    for (const auto& range : layoutHandle->ranges)
                        if (range.BaseShaderRegister == entry.binding &&
                            range.RangeType == D3D12_DESCRIPTOR_RANGE_TYPE_UAV) uav = true;
                if (uav) {
                    D3D12_UNORDERED_ACCESS_VIEW_DESC uavDesc = {};
                    uavDesc.Format = toDXGIFormat(th->format);
                    if (th->dimension == TextureType::tt2d && th->depthOrLayers > 1) {
                        uavDesc.ViewDimension                  = D3D12_UAV_DIMENSION_TEXTURE2DARRAY;
                        uavDesc.Texture2DArray.ArraySize       = th->depthOrLayers;
                    } else if (th->dimension == TextureType::tt3d) {
                        uavDesc.ViewDimension                  = D3D12_UAV_DIMENSION_TEXTURE3D;
                        uavDesc.Texture3D.WSize                = static_cast<UINT>(-1);
                    } else {
                        uavDesc.ViewDimension                  = D3D12_UAV_DIMENSION_TEXTURE2D;
                    }
                    dev->CreateUnorderedAccessView(th->resource, nullptr, &uavDesc, dst);
                    h->storageTextures.push_back(tex);
                } else if (th->srvCpuHandle.ptr != 0)
                    dev->CopyDescriptorsSimple(1, dst, th->srvCpuHandle,
                                               D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
                // Only render targets ever leave a shader-readable state.
                if (static_cast<int>(th->usage) & static_cast<int>(TextureUsage::renderTarget))
                    h->textures.push_back(tex);
            }
        } else if (std::get_if<std::shared_ptr<Sampler>>(&entry.resource)) {
            // Written above, in the (shared) sampler table.
        } else if (auto* asPtr = std::get_if<std::shared_ptr<AccelerationStructure>>(&entry.resource)) {
            auto& as = *asPtr;
            if (as && as->native) {
                auto* ash = static_cast<AccelerationStructureHandle*>(as->native);
                UINT idx = nextIdx++;
                h->srvSlotIndices.push_back(idx);
                D3D12_CPU_DESCRIPTOR_HANDLE dst = d->srvCpuAt(idx);
                D3D12_SHADER_RESOURCE_VIEW_DESC srvDesc = {};
                srvDesc.ViewDimension = D3D12_SRV_DIMENSION_RAYTRACING_ACCELERATION_STRUCTURE;
                srvDesc.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
                srvDesc.RaytracingAccelerationStructure.Location = ash->gpuVA;
                dev->CreateShaderResourceView(nullptr, &srvDesc, dst);
            }
        }
    }

    if (haveSrv)
        h->gpuHandle = d->srvGpuAt(baseIdx);
    if (haveSampler)
        h->samplerHandle = d->samplerGpuAt(baseSamplerIdx);

    d->bindGroupCount++;
    return std::shared_ptr<BindGroup>(new BindGroup(h));
}

std::shared_ptr<PipelineLayout> Device::createPipelineLayout(
    const PipelineLayoutDescriptor& descriptor) {

    auto* d   = static_cast<DeviceData*>(native);
    auto* dev = d->device;

    std::vector<BindGroupLayoutHandle*> layouts;
    layouts.reserve(descriptor.bindGroupLayouts.size());
    for (const auto& layout : descriptor.bindGroupLayouts) {
        if (layout) {
            layouts.push_back(static_cast<BindGroupLayoutHandle*>(layout->native));
        } else {
            layouts.push_back(nullptr);
        }
    }

    BindGroupRootParams groupParams;
    uint64_t rootHash = 0;
    auto* rs = createUniversalRootSignature(dev, layouts, &groupParams, &rootHash);
    if (!rs) return nullptr;

    auto* h         = new PipelineLayoutHandle();
    h->owner = d;
    h->rootSignature = rs;
    h->rootHash      = rootHash;
    h->groupParams   = std::move(groupParams);
    d->pipelineLayoutCount++;
    return std::shared_ptr<PipelineLayout>(new PipelineLayout(h));
}

std::shared_ptr<Sampler> Device::createSampler(const SamplerDescriptor& descriptor) {
    auto* d   = static_cast<DeviceData*>(native);
    auto* dev = d->device;

    auto toAddressMode = [](WrapMode m) -> D3D12_TEXTURE_ADDRESS_MODE {
        switch (m) {
            case WrapMode::repeat:       return D3D12_TEXTURE_ADDRESS_MODE_WRAP;
            case WrapMode::mirrorRepeat: return D3D12_TEXTURE_ADDRESS_MODE_MIRROR;
            default:                     return D3D12_TEXTURE_ADDRESS_MODE_CLAMP;
        }
    };
    auto toFilter = [](FilterMode mag, FilterMode min) -> D3D12_FILTER {
        bool magLin = (mag == FilterMode::fmLinear ||
                       mag == FilterMode::fmLinearMipmapLinear ||
                       mag == FilterMode::fmLinearMipmapNearest);
        bool minLin = (min == FilterMode::fmLinear ||
                       min == FilterMode::fmLinearMipmapLinear ||
                       min == FilterMode::fmLinearMipmapNearest);
        bool mipLin = (min == FilterMode::fmLinearMipmapLinear ||
                       min == FilterMode::fmNearestMipmapLinear);
        if (magLin && minLin && mipLin) return D3D12_FILTER_MIN_MAG_MIP_LINEAR;
        if (magLin && minLin)           return D3D12_FILTER_MIN_MAG_LINEAR_MIP_POINT;
        if (minLin)                     return D3D12_FILTER_MIN_LINEAR_MAG_MIP_POINT;
        return D3D12_FILTER_MIN_MAG_MIP_POINT;
    };

    D3D12_SAMPLER_DESC sd = {};
    sd.Filter        = toFilter(descriptor.magFilter, descriptor.minFilter);
    sd.AddressU      = toAddressMode(descriptor.addressModeU);
    sd.AddressV      = toAddressMode(descriptor.addressModeV);
    sd.AddressW      = toAddressMode(descriptor.addressModeW);
    sd.MipLODBias    = 0.0f;
    sd.MaxAnisotropy = static_cast<UINT>(std::max(1.0, descriptor.maxAnisotropy));
    sd.ComparisonFunc = descriptor.compare
        ? toD3D12Compare(*descriptor.compare) : D3D12_COMPARISON_FUNC_NEVER;
    // A comparison sampler (SampleCmp, shadow maps) needs a comparison filter:
    // the same basic filter with the comparison reduction type.
    if (descriptor.compare) {
        sd.Filter = D3D12_ENCODE_BASIC_FILTER(D3D12_DECODE_MIN_FILTER(sd.Filter), D3D12_DECODE_MAG_FILTER(sd.Filter),
                                              D3D12_DECODE_MIP_FILTER(sd.Filter), D3D12_FILTER_REDUCTION_TYPE_COMPARISON);
    }
    sd.MinLOD = static_cast<float>(descriptor.lodMinClamp);
    sd.MaxLOD = static_cast<float>(descriptor.lodMaxClamp);

    D3D12_CPU_DESCRIPTOR_HANDLE cpu = d->allocSamplerStagingCpu();
    dev->CreateSampler(&sd, cpu);

    auto* h      = new SamplerHandle();
    h->cpuHandle = cpu;
    h->id        = d->nextSamplerId.fetch_add(1);
    d->samplerCount++;
    return std::shared_ptr<Sampler>(new Sampler(h));
}

std::shared_ptr<QuerySet> Device::createQuerySet(const QuerySetDescriptor& descriptor) {
    auto* d   = static_cast<DeviceData*>(native);
    auto* dev = d->device;

    D3D12_QUERY_HEAP_DESC qhd = {};
    qhd.Count = descriptor.count;
    qhd.Type  = (descriptor.type == QuerySetType::timestamp)
                    ? D3D12_QUERY_HEAP_TYPE_TIMESTAMP
                    : D3D12_QUERY_HEAP_TYPE_OCCLUSION;

    ID3D12QueryHeap* queryHeap = nullptr;
    if (FAILED(dev->CreateQueryHeap(&qhd, IID_PPV_ARGS(&queryHeap)))) return nullptr;

    // Readback buffer for resolving query results
    D3D12_HEAP_PROPERTIES hp  = { D3D12_HEAP_TYPE_READBACK };
    D3D12_RESOURCE_DESC   rbd = {};
    rbd.Dimension        = D3D12_RESOURCE_DIMENSION_BUFFER;
    rbd.Width            = descriptor.count * sizeof(uint64_t);
    rbd.Height           = 1;
    rbd.DepthOrArraySize = 1;
    rbd.MipLevels        = 1;
    rbd.Format           = DXGI_FORMAT_UNKNOWN;
    rbd.SampleDesc.Count = 1;
    rbd.Layout           = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;

    ID3D12Resource* resultBuf = nullptr;
    dev->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &rbd,
                                  D3D12_RESOURCE_STATE_COPY_DEST,
                                  nullptr, IID_PPV_ARGS(&resultBuf));

    auto* h          = new QuerySetHandle();
    h->owner = d;
    h->queryHeap     = queryHeap;
    h->resultBuffer  = resultBuf;
    h->device        = dev;
    h->count         = descriptor.count;
    h->queryType     = (descriptor.type == QuerySetType::timestamp)
                           ? D3D12_QUERY_TYPE_TIMESTAMP
                           : D3D12_QUERY_TYPE_OCCLUSION;
    d->querySetCount++;
    return std::shared_ptr<QuerySet>(new QuerySet(h));
}

std::shared_ptr<CommandEncoder> Device::createCommandEncoder() {
    return newCommandEncoder(true);
}

std::shared_ptr<CommandEncoder> Device::tryCreateCommandEncoder() {
    return newCommandEncoder(false);
}

size_t Device::processEvents() {
    auto* d = static_cast<DeviceData*>(native);
    d->transfers.flush();
    d->copyTransfers.flush();
    const size_t delivered = d->events.process();
    d->collectReleases();
    return delivered;
}

std::shared_ptr<CommandEncoder> Device::newCommandEncoder(bool mayWait) {
    auto* d   = static_cast<DeviceData*>(native);
    auto* dev = d->device;

    if (d->swapChain && !d->frameLock.acquire(mayWait, DeviceData::kFrameLockTimeoutNs)) return nullptr;
    struct Release {  // the frame lock, if this fails
        DeviceData* d;
        ~Release() { if (d && d->swapChain) d->frameLock.release(); }
    } onFailure{d};

    // Must run before anything below references renderTargets[frameIndex]
    // (the PRESENT->RENDER_TARGET barrier a few lines down) — see
    // DeviceData::ensureSwapchainSize()'s doc comment.
    if (!d->ensureSwapchainSize(mayWait, "Device::createCommandEncoder")) return nullptr;
    if (!d->frameLatency.claim(mayWait, "Device::createCommandEncoder")) return nullptr;

    // The oldest submitted command buffer, once the GPU is done with it. Waits
    // for that only when there are kMaxInFlight: the CPU gets that much of a
    // head start.
    std::shared_ptr<CommandBuffer> retiring;
    {
        std::unique_lock<std::mutex> lock(d->submitMutex);
        while (d->inFlight.size() >= DeviceData::kMaxInFlight && !d->isDone(d->inFlight.front().first)) {
            if (!mayWait) return nullptr;
            const UINT64 oldest = d->inFlight.front().first;
            lock.unlock();
            d->waitForFenceValue(oldest, "Device::createCommandEncoder");
            lock.lock();
        }
        if (!d->inFlight.empty() && d->isDone(d->inFlight.front().first)) {
            retiring = std::move(d->inFlight.front().second);
            d->inFlight.pop_front();
        }
    }
    d->collectReleases();

    // Reuse its D3D12 command allocator/list/query-heap/readback-buffer
    // (Reset() instead of Create()) rather than paying for fresh
    // CreateCommandAllocator/CreateCommandList/CreateQueryHeap/
    // CreateCommittedResource driver calls every frame — measured at
    // ~3ms/frame of avoidable CPU-side overhead. The GPU is done with it,
    // which is what ID3D12CommandAllocator::Reset() requires.
    //
    // The retiring CommandBuffer's D3D12 objects are stolen (not copied)
    // out of its handle — its own fields are nulled so its destructor,
    // which runs when `retiring` goes out of scope below, releases only
    // stagingResources (genuinely per-frame, not pooled) and not these 4
    // objects, avoiding a double free.
    ID3D12CommandAllocator*    alloc          = nullptr;
    ID3D12GraphicsCommandList* list           = nullptr;
    ID3D12QueryHeap*           timestampHeap  = nullptr;
    ID3D12Resource*            readbackBuffer = nullptr;

    if (retiring) {
        // The GPU has finished this command buffer, so its timestamps are readable
        // without waiting. This is the time for the whole command list, which holds
        // all of a frame's passes, so it's what getPassPerformanceStats() reports.
        const uint64_t gpuTimeNs = retiring->getGPUExecutionTime();
        if (gpuTimeNs) {
            d->renderPassTimeNs += gpuTimeNs;
            d->renderPassSampleCount++;
        }

        auto* cbh = static_cast<CommandBufferHandle*>(retiring->native);
        {
            std::lock_guard<std::mutex> lock(cbh->timing->mutex);
            cbh->timing->ns    = gpuTimeNs;
            cbh->timing->ready = true;
        }
        alloc          = cbh->allocator;
        list           = cbh->cmdList;
        timestampHeap  = cbh->timestampQueryHeap;
        readbackBuffer = cbh->timestampReadbackBuffer;
        cbh->allocator               = nullptr;
        cbh->cmdList                 = nullptr;
        cbh->timestampQueryHeap      = nullptr;
        cbh->timestampReadbackBuffer = nullptr;
    }

    if (alloc && list) {
        if (FAILED(alloc->Reset())) return nullptr;
        if (FAILED(list->Reset(alloc, nullptr))) return nullptr;
    } else {
        // Nothing to reuse yet.
        if (FAILED(dev->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT,
                                                IID_PPV_ARGS(&alloc)))) return nullptr;
        if (FAILED(dev->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT,
                                           alloc, nullptr, IID_PPV_ARGS(&list)))) {
            alloc->Release(); return nullptr;
        }
    }

    // Set shader-visible heaps for this command list
    ID3D12DescriptorHeap* heaps[] = { d->srvHeap, d->samplerHeap };
    list->SetDescriptorHeaps(2, heaps);

    // Transition the swapchain back buffer from PRESENT to RENDER_TARGET
    if (d->swapChain && d->renderTargets[d->frameIndex]) {
        D3D12_RESOURCE_BARRIER barrier = {};
        barrier.Type                   = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
        barrier.Transition.pResource   = d->renderTargets[d->frameIndex];
        barrier.Transition.StateBefore = D3D12_RESOURCE_STATE_PRESENT;
        barrier.Transition.StateAfter  = D3D12_RESOURCE_STATE_RENDER_TARGET;
        barrier.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
        list->ResourceBarrier(1, &barrier);
    }

    // Timestamp query resources for GPU timing — reused as-is when
    // reclaimed above (EndQuery()/ResolveQueryData() overwrite their
    // contents fresh every frame, no Reset() needed), created fresh only
    // when there was nothing to reuse.
    if (!timestampHeap) {
        D3D12_QUERY_HEAP_DESC queryHeapDesc = {};
        queryHeapDesc.Type = D3D12_QUERY_HEAP_TYPE_TIMESTAMP;
        queryHeapDesc.Count = 2;  // Start and end timestamps
        queryHeapDesc.NodeMask = 0;

        if (SUCCEEDED(dev->CreateQueryHeap(&queryHeapDesc, IID_PPV_ARGS(&timestampHeap)))) {
            // Create readback buffer for query results
            D3D12_HEAP_PROPERTIES heapProps = {};
            heapProps.Type = D3D12_HEAP_TYPE_READBACK;

            D3D12_RESOURCE_DESC bufferDesc = {};
            bufferDesc.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
            bufferDesc.Width = 2 * sizeof(uint64_t);  // Two timestamps
            bufferDesc.Height = 1;
            bufferDesc.DepthOrArraySize = 1;
            bufferDesc.MipLevels = 1;
            bufferDesc.SampleDesc.Count = 1;
            bufferDesc.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;

            dev->CreateCommittedResource(&heapProps, D3D12_HEAP_FLAG_NONE, &bufferDesc,
                                         D3D12_RESOURCE_STATE_COPY_DEST, nullptr,
                                         IID_PPV_ARGS(&readbackBuffer));
        }
    }

    // Get timestamp frequency (ticks per second)
    uint64_t freq = 0;
    d->queue->GetTimestampFrequency(&freq);

    auto* h          = new CommandEncoderHandle();
    h->allocator     = alloc;
    h->cmdList       = list;
    h->deviceData    = d;
    h->timestampQueryHeap = timestampHeap;
    h->timestampReadbackBuffer = readbackBuffer;
    h->timestampFrequency = static_cast<double>(freq);
    h->recording = d->beginRecording();
    onFailure.d = nullptr;  // the encoder holds it now
    
    // Write start timestamp if query heap was created
    if (timestampHeap) {
        list->EndQuery(timestampHeap, D3D12_QUERY_TYPE_TIMESTAMP, 0);
    }
    
    return std::shared_ptr<CommandEncoder>(new CommandEncoder(h));
}

void Device::submit(std::shared_ptr<CommandBuffer> commandBuffer) {
    submit(std::move(commandBuffer), nullptr);
}

void Device::submit(std::shared_ptr<CommandBuffer> commandBuffer,
                    std::shared_ptr<Fence> signalFence) {
    // encoder->finish() returns null if the encoder was already finished/
    // invalid, or if ID3D12GraphicsCommandList::Close() failed — dereferencing
    // that null here previously crashed with no indication of why.
    if (!commandBuffer || !commandBuffer->native) return;
    auto* h  = static_cast<CommandBufferHandle*>(commandBuffer->native);
    auto* d  = h->deviceData;

    const uint64_t recording = h->recording;
    ID3D12CommandList* lists[] = { h->cmdList };
    std::unique_lock<std::mutex> submitLock(d->submitMutex);
    d->transfers.flush();  // what was uploaded before goes first
    d->queue->ExecuteCommandLists(1, lists);

    if (d->swapChain) {
        d->frameLatency.presented(d->swapChain->Present(1, 0));
        d->frameIndex = d->swapChain->GetCurrentBackBufferIndex();
    }

    // Surface presents (Surface::schedulePresent()), queued after this list.
    if (!h->surfacePresents.empty()) presentSurfaces(h, d->fenceValue + 1);

    // Signal the per-fence object instead of the global device fence.
    if (signalFence && signalFence->native) {
        auto* fenceData = static_cast<DirectXFenceData*>(signalFence->native);
        ++fenceData->value;
        d->queue->Signal(fenceData->fence, fenceData->value);
    }

    // Signal (don't wait) the device fence, with or without a caller's fence:
    // createCommandEncoder() waits for it, and what this command buffer uses
    // is released after it. The command buffer itself is kept until then.
    ++d->fenceValue;
    d->queue->Signal(d->fence, d->fenceValue);
    h->serial = d->fenceValue;
    for (auto& written : h->copiedInto) *written = h->serial;
    const bool recorded = std::exchange(h->recording, 0) != 0;
    if (recorded) d->recordings.erase(recording);
    d->inFlight.emplace_back(d->fenceValue, std::move(commandBuffer));
    submitLock.unlock();
    if (recorded && d->swapChain) d->frameLock.release();

#ifdef _DEBUG
    // Best-effort: this overload doesn't block on waitForGpu(), so messages
    // from this specific submission may not be ready yet — still drains
    // whatever's accumulated from prior work.
    drainDebugMessages(d);
#endif
    d->commandsSubmitted++;
}

std::shared_ptr<Fence> Device::createFence() {
    auto* d = static_cast<DeviceData*>(native);
    auto* fenceData = new DirectXFenceData();
    fenceData->device = d->device;
    fenceData->deviceData = d;

    if (FAILED(d->device->CreateFence(0, D3D12_FENCE_FLAG_NONE,
                                       IID_PPV_ARGS(&fenceData->fence)))) {
        delete fenceData;
        return nullptr;
    }

    return std::shared_ptr<Fence>(new Fence(fenceData));
}

void Device::waitForIdle() {
    auto* d = static_cast<DeviceData*>(native);
    d->waitForGpu("Device::waitForIdle");
}

void Device::scheduleNextPresent(void* /*nativeDrawable*/) {
    // DirectX handles swapchain presentation inside submit() — no-op here.
}

std::shared_ptr<TextureView> Device::getSwapchainTextureView() {
    auto* d = static_cast<DeviceData*>(native);
    if (!d->swapChain || !d->rtvHeap) return nullptr;

    // Now, not in createCommandEncoder(): the view is of one of the new buffers.
    d->ensureSwapchainSize(/*mayWait=*/true, "Device::getSwapchainTextureView");

    D3D12_CPU_DESCRIPTOR_HANDLE rtvH = d->rtvHeap->GetCPUDescriptorHandleForHeapStart();
    rtvH.ptr += d->frameIndex * d->rtvDescSize;

    auto* vh       = new TextureViewHandle();
    vh->cpuHandle  = rtvH;
    vh->format     = DXGI_FORMAT_R8G8B8A8_UNORM;
    vh->viewType   = ViewType::RTV;
    return std::shared_ptr<TextureView>(new TextureView(vh));
}

PixelFormat Device::getSwapchainPixelFormat() const noexcept {
    auto* d = static_cast<DeviceData*>(native);
    if (!d->swapChain) return PixelFormat::invalid;
    // Fixed at creation time -- see the DXGI_SWAP_CHAIN_DESC1::Format
    // assignment in createDevice() above; there is no fallback path here
    // the way Vulkan has for BGRA8 vs RGBA8, so this is always correct.
    return PixelFormat::rgba8unorm;
}

// -----------------------------------------------------------------------
// Ray tracing helpers
// -----------------------------------------------------------------------

static D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAGS mapBuildFlags(AccelerationStructureBuildFlag f) {
    D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAGS out =
        D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_NONE;
    int bf = static_cast<int>(f);
    if (bf & static_cast<int>(AccelerationStructureBuildFlag::preferFastTrace))
        out |= D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PREFER_FAST_TRACE;
    if (bf & static_cast<int>(AccelerationStructureBuildFlag::preferFastBuild))
        out |= D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PREFER_FAST_BUILD;
    if (bf & static_cast<int>(AccelerationStructureBuildFlag::allowUpdate))
        out |= D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_ALLOW_UPDATE;
    if (bf & static_cast<int>(AccelerationStructureBuildFlag::allowCompaction))
        out |= D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_ALLOW_COMPACTION;
    return out;
}

static std::vector<D3D12_RAYTRACING_GEOMETRY_DESC> buildGeometryDescs(
    const BottomLevelAccelerationStructureDescriptor& descriptor,
    const std::function<BufferHandle*(const std::shared_ptr<Buffer>&)>& bufToHandle)
{
    std::vector<D3D12_RAYTRACING_GEOMETRY_DESC> descs;
    descs.reserve(descriptor.geometries.size());
    for (const auto& geo : descriptor.geometries) {
        D3D12_RAYTRACING_GEOMETRY_DESC gd = {};
        gd.Flags = geo.opaque ? D3D12_RAYTRACING_GEOMETRY_FLAG_OPAQUE
                              : D3D12_RAYTRACING_GEOMETRY_FLAG_NONE;
        if (geo.type == AccelerationStructureGeometryType::triangles) {
            gd.Type = D3D12_RAYTRACING_GEOMETRY_TYPE_TRIANGLES;
            auto& tri = gd.Triangles;
            if (geo.vertexBuffer) {
                auto* bh = bufToHandle(geo.vertexBuffer);
                if (bh) {
                    tri.VertexBuffer.StartAddress  = bh->resource->GetGPUVirtualAddress() + geo.vertexOffset;
                    tri.VertexBuffer.StrideInBytes = geo.vertexStride;
                    tri.VertexCount                = geo.vertexCount;
                    tri.VertexFormat = (geo.componentType == ComponentType::ctFloat)
                        ? DXGI_FORMAT_R32G32B32_FLOAT : DXGI_FORMAT_R32G32B32_FLOAT;
                }
            }
            if (geo.indexBuffer && geo.indexCount > 0) {
                auto* ib = bufToHandle(geo.indexBuffer);
                if (ib) {
                    tri.IndexBuffer = ib->resource->GetGPUVirtualAddress();
                    tri.IndexCount  = geo.indexCount;
                    tri.IndexFormat = (geo.indexFormat == IndexFormat::uint16)
                        ? DXGI_FORMAT_R16_UINT : DXGI_FORMAT_R32_UINT;
                }
            } else {
                tri.IndexCount  = 0;
                tri.IndexFormat = DXGI_FORMAT_UNKNOWN;
            }
            if (geo.transformBuffer) {
                auto* tb = bufToHandle(geo.transformBuffer);
                if (tb)
                    tri.Transform3x4 = tb->resource->GetGPUVirtualAddress() + geo.transformOffset;
            }
        } else {
            gd.Type = D3D12_RAYTRACING_GEOMETRY_TYPE_PROCEDURAL_PRIMITIVE_AABBS;
            auto& aabb = gd.AABBs;
            if (geo.aabbBuffer) {
                auto* ab = bufToHandle(geo.aabbBuffer);
                if (ab) {
                    aabb.AABBs.StartAddress  = ab->resource->GetGPUVirtualAddress() + geo.aabbOffset;
                    aabb.AABBs.StrideInBytes = geo.aabbStride;
                    aabb.AABBCount           = geo.aabbCount;
                }
            }
        }
        descs.push_back(gd);
    }
    return descs;
}

static ID3D12Resource* allocShaderTable(ID3D12Device* device, UINT numRecords) {
    const UINT identSize  = D3D12_SHADER_IDENTIFIER_SIZE_IN_BYTES;   // 32
    const UINT tableAlign = D3D12_RAYTRACING_SHADER_TABLE_BYTE_ALIGNMENT; // 64
    UINT64 size = ((numRecords * identSize + tableAlign - 1) / tableAlign) * tableAlign;
    size = std::max(size, (UINT64)tableAlign);

    D3D12_HEAP_PROPERTIES hp = { D3D12_HEAP_TYPE_UPLOAD };
    D3D12_RESOURCE_DESC   rd = {};
    rd.Dimension        = D3D12_RESOURCE_DIMENSION_BUFFER;
    rd.Width            = size;
    rd.Height           = 1;
    rd.DepthOrArraySize = 1;
    rd.MipLevels        = 1;
    rd.Format           = DXGI_FORMAT_UNKNOWN;
    rd.SampleDesc.Count = 1;
    rd.Layout           = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;

    ID3D12Resource* res = nullptr;
    device->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &rd,
                                    D3D12_RESOURCE_STATE_GENERIC_READ,
                                    nullptr, IID_PPV_ARGS(&res));
    return res;
}

// ID3D12Device5 is an API/runtime-version interface (available since the
// Windows 10 October 2018 update) -- QueryInterface for it can succeed on
// hardware with no actual DXR silicon (e.g. pre-RTX Intel iGPUs), and calling
// GetRaytracingAccelerationStructurePrebuildInfo() on such a driver crashes
// instead of failing gracefully. D3D12_FEATURE_DATA_D3D12_OPTIONS5's
// RaytracingTier is the real hardware-capability check -- same one
// Device::getFeatures() uses to decide whether to report Feature::raytracing.
static bool deviceSupportsRaytracing(ID3D12Device* device) {
    D3D12_FEATURE_DATA_D3D12_OPTIONS5 opts5 = {};
    return SUCCEEDED(device->CheckFeatureSupport(
               D3D12_FEATURE_D3D12_OPTIONS5, &opts5, sizeof(opts5)))
           && opts5.RaytracingTier != D3D12_RAYTRACING_TIER_NOT_SUPPORTED;
}

// A buffer resource of `width` bytes on `heap`, in `state`.
static ID3D12Resource* createAsBufferResource(ID3D12Device* device, D3D12_HEAP_TYPE heap, UINT64 width,
                                              D3D12_RESOURCE_FLAGS flags, D3D12_RESOURCE_STATES state) {
    D3D12_HEAP_PROPERTIES hp = { heap };
    D3D12_RESOURCE_DESC   rd = {};
    rd.Dimension        = D3D12_RESOURCE_DIMENSION_BUFFER;
    rd.Width            = width;
    rd.Height           = 1;
    rd.DepthOrArraySize = 1;
    rd.MipLevels        = 1;
    rd.Format           = DXGI_FORMAT_UNKNOWN;
    rd.SampleDesc.Count = 1;
    rd.Layout           = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
    rd.Flags            = flags;
    ID3D12Resource* res = nullptr;
    if (FAILED(device->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &rd, state, nullptr, IID_PPV_ARGS(&res))))
        return nullptr;
    return res;
}

// For allowCompaction: the post-build info buffer and its mapped readback copy.
static void createCompactedSizeBuffers(ID3D12Device* device, AccelerationStructureHandle* h) {
    const UINT64 size = sizeof(D3D12_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO_COMPACTED_SIZE_DESC);
    h->postbuildInfo = createAsBufferResource(device, D3D12_HEAP_TYPE_DEFAULT, size,
                                              D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                                              D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    h->postbuildReadback = createAsBufferResource(device, D3D12_HEAP_TYPE_READBACK, size,
                                                  D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST);
    if (!h->postbuildInfo || !h->postbuildReadback) return;
    void* mapped = nullptr;
    if (SUCCEEDED(h->postbuildReadback->Map(0, nullptr, &mapped))) {
        h->postbuildMapped = static_cast<UINT64*>(mapped);
        *h->postbuildMapped = 0;
    }
}

std::shared_ptr<AccelerationStructure> Device::createBottomLevelAccelerationStructure(
    const BottomLevelAccelerationStructureDescriptor& descriptor)
{
    auto* d = static_cast<DeviceData*>(native);
    if (!deviceSupportsRaytracing(d->device)) return nullptr;

    ID3D12Device5* dev5 = nullptr;
    if (FAILED(d->device->QueryInterface(IID_PPV_ARGS(&dev5)))) return nullptr;

    auto bufToHandle = [](const std::shared_ptr<Buffer>& b) -> BufferHandle* {
        return b ? static_cast<BufferHandle*>(b->native) : nullptr;
    };
    auto geomDescs = buildGeometryDescs(descriptor, bufToHandle);

    D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS inputs = {};
    inputs.Type           = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL;
    inputs.Flags          = mapBuildFlags(descriptor.buildFlags);
    inputs.NumDescs       = static_cast<UINT>(geomDescs.size());
    inputs.DescsLayout    = D3D12_ELEMENTS_LAYOUT_ARRAY;
    inputs.pGeometryDescs = geomDescs.empty() ? nullptr : geomDescs.data();

    D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO info = {};
    dev5->GetRaytracingAccelerationStructurePrebuildInfo(&inputs, &info);

    D3D12_HEAP_PROPERTIES hp = { D3D12_HEAP_TYPE_DEFAULT };
    D3D12_RESOURCE_DESC   rd = {};
    rd.Dimension        = D3D12_RESOURCE_DIMENSION_BUFFER;
    rd.Width            = info.ResultDataMaxSizeInBytes;
    rd.Height           = 1;
    rd.DepthOrArraySize = 1;
    rd.MipLevels        = 1;
    rd.Format           = DXGI_FORMAT_UNKNOWN;
    rd.SampleDesc.Count = 1;
    rd.Layout           = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
    rd.Flags            = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;

    ID3D12Resource* resource = nullptr;
    if (FAILED(d->device->CreateCommittedResource(
            &hp, D3D12_HEAP_FLAG_NONE, &rd,
            D3D12_RESOURCE_STATE_RAYTRACING_ACCELERATION_STRUCTURE,
            nullptr, IID_PPV_ARGS(&resource)))) {
        dev5->Release(); return nullptr;
    }

    auto* h               = new AccelerationStructureHandle();
    h->owner = d;
    h->resource           = resource;
    h->device             = d->device;
    h->gpuVA              = resource->GetGPUVirtualAddress();
    h->buildScratchSize   = info.ScratchDataSizeInBytes;
    h->updateScratchSize  = info.UpdateScratchDataSizeInBytes;
    if (static_cast<int>(descriptor.buildFlags) & static_cast<int>(AccelerationStructureBuildFlag::allowCompaction))
        createCompactedSizeBuffers(d->device, h);

    dev5->Release();
    return std::shared_ptr<AccelerationStructure>(new AccelerationStructure(h));
}

std::shared_ptr<AccelerationStructure> Device::createTopLevelAccelerationStructure(
    const TopLevelAccelerationStructureDescriptor& descriptor)
{
    auto* d = static_cast<DeviceData*>(native);
    if (!deviceSupportsRaytracing(d->device)) return nullptr;

    ID3D12Device5* dev5 = nullptr;
    if (FAILED(d->device->QueryInterface(IID_PPV_ARGS(&dev5)))) return nullptr;

    D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS inputs = {};
    inputs.Type        = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL;
    inputs.Flags       = mapBuildFlags(descriptor.buildFlags);
    inputs.NumDescs    = static_cast<UINT>(descriptor.instances.size());
    inputs.DescsLayout = D3D12_ELEMENTS_LAYOUT_ARRAY;

    D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO info = {};
    dev5->GetRaytracingAccelerationStructurePrebuildInfo(&inputs, &info);

    D3D12_HEAP_PROPERTIES hp = { D3D12_HEAP_TYPE_DEFAULT };
    D3D12_RESOURCE_DESC   rd = {};
    rd.Dimension        = D3D12_RESOURCE_DIMENSION_BUFFER;
    rd.Width            = info.ResultDataMaxSizeInBytes;
    rd.Height           = 1;
    rd.DepthOrArraySize = 1;
    rd.MipLevels        = 1;
    rd.Format           = DXGI_FORMAT_UNKNOWN;
    rd.SampleDesc.Count = 1;
    rd.Layout           = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
    rd.Flags            = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;

    ID3D12Resource* resource = nullptr;
    if (FAILED(d->device->CreateCommittedResource(
            &hp, D3D12_HEAP_FLAG_NONE, &rd,
            D3D12_RESOURCE_STATE_RAYTRACING_ACCELERATION_STRUCTURE,
            nullptr, IID_PPV_ARGS(&resource)))) {
        dev5->Release(); return nullptr;
    }

    auto* h               = new AccelerationStructureHandle();
    h->owner = d;
    h->resource           = resource;
    h->device             = d->device;
    h->gpuVA              = resource->GetGPUVirtualAddress();
    h->buildScratchSize   = info.ScratchDataSizeInBytes;
    h->updateScratchSize  = info.UpdateScratchDataSizeInBytes;
    if (static_cast<int>(descriptor.buildFlags) & static_cast<int>(AccelerationStructureBuildFlag::allowCompaction))
        createCompactedSizeBuffers(d->device, h);

    dev5->Release();
    return std::shared_ptr<AccelerationStructure>(new AccelerationStructure(h));
}

std::shared_ptr<AccelerationStructure> Device::createCompactedAccelerationStructure(
    std::shared_ptr<AccelerationStructure> source)
{
    auto* d = static_cast<DeviceData*>(native);
    if (!source || !source->native) return nullptr;
    const uint64_t size = source->getCompactedSize();
    if (size == 0) return nullptr;
    auto* src = static_cast<AccelerationStructureHandle*>(source->native);
    ID3D12Resource* resource = createAsBufferResource(d->device, D3D12_HEAP_TYPE_DEFAULT, size,
                                                      D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                                                      D3D12_RESOURCE_STATE_RAYTRACING_ACCELERATION_STRUCTURE);
    if (!resource) return nullptr;
    auto* h              = new AccelerationStructureHandle();
    h->owner = d;
    h->resource          = resource;
    h->device            = d->device;
    h->gpuVA             = resource->GetGPUVirtualAddress();
    h->buildScratchSize  = src->buildScratchSize;
    h->updateScratchSize = src->updateScratchSize;
    h->compacted         = true;
    return std::shared_ptr<AccelerationStructure>(new AccelerationStructure(h));
}

std::shared_ptr<RayTracingPipeline> Device::createRayTracingPipeline(
    const RayTracingPipelineDescriptor& descriptor)
{
    detail::WaitScope wait("Device::createRayTracingPipeline");  // for the shader compiler
    auto* d = static_cast<DeviceData*>(native);

    ID3D12Device5* dev5 = nullptr;
    if (FAILED(d->device->QueryInterface(IID_PPV_ARGS(&dev5)))) return nullptr;

    // Root signature
    ID3D12RootSignature* rootSig = nullptr;
    if (descriptor.layout) {
        auto* plh = static_cast<PipelineLayoutHandle*>(descriptor.layout->native);
        if (plh && plh->rootSignature) { rootSig = plh->rootSignature; rootSig->AddRef(); }
    }
    if (!rootSig) rootSig = createUniversalRootSignature(d->device, {});
    if (!rootSig) { dev5->Release(); return nullptr; }

    // Convert entry point strings to wide strings
    auto toWide = [](const std::string& s) {
        return std::wstring(s.begin(), s.end());
    };

    // Collect shader entries: (module, wide entry point name)
    struct ShaderEntry { ShaderModuleHandle* mod; std::wstring name; };
    std::vector<ShaderEntry> allEntries;

    auto addEntry = [&](const RayTracingShaderDescriptor& s) -> std::wstring {
        if (!s.module || !s.module->native) return L"";
        auto wn = toWide(s.entryPoint);
        allEntries.push_back({ static_cast<ShaderModuleHandle*>(s.module->native), wn });
        return wn;
    };

    std::wstring rayGenName = addEntry(descriptor.rayGeneration);

    std::vector<std::wstring> missNames;
    for (const auto& ms : descriptor.missShaders)
        missNames.push_back(addEntry(ms));

    std::vector<std::wstring> hitGroupNames;
    std::vector<std::wstring> closestHitNames, anyHitNames, intersectionNames;
    for (size_t i = 0; i < descriptor.hitGroups.size(); ++i) {
        hitGroupNames.push_back(L"HitGroup_" + std::to_wstring(i));
        const auto& hg = descriptor.hitGroups[i];
        closestHitNames.push_back(hg.closestHit   ? addEntry(*hg.closestHit)   : L"");
        anyHitNames.push_back    (hg.anyHit        ? addEntry(*hg.anyHit)       : L"");
        intersectionNames.push_back(hg.intersection? addEntry(*hg.intersection) : L"");
    }

    // Group by module to build DXIL_LIBRARY subobjects
    struct LibGroup {
        ShaderModuleHandle*            handle;
        std::vector<std::wstring>      names;
        std::vector<D3D12_EXPORT_DESC> exports;
    };
    std::vector<LibGroup> libs;

    for (auto& e : allEntries) {
        LibGroup* g = nullptr;
        for (auto& lg : libs) if (lg.handle == e.mod) { g = &lg; break; }
        if (!g) { libs.push_back({ e.mod, {}, {} }); g = &libs.back(); }
        bool found = false;
        for (auto& n : g->names) if (n == e.name) { found = true; break; }
        if (!found) g->names.push_back(e.name);
    }
    for (auto& g : libs) {
        for (auto& n : g.names) {
            D3D12_EXPORT_DESC exp = {};
            exp.Name = n.c_str(); exp.Flags = D3D12_EXPORT_FLAG_NONE;
            g.exports.push_back(exp);
        }
    }

    // Build subobjects (must remain valid through CreateStateObject)
    std::vector<D3D12_STATE_SUBOBJECT>       subobjs;
    std::vector<D3D12_DXIL_LIBRARY_DESC>     dxilLibs;
    std::vector<D3D12_HIT_GROUP_DESC>        hitGroupDescs;

    dxilLibs.reserve(libs.size());
    for (auto& g : libs) {
        D3D12_DXIL_LIBRARY_DESC lib = {};
        lib.DXILLibrary.pShaderBytecode = g.handle->bytecode.data();
        lib.DXILLibrary.BytecodeLength  = g.handle->bytecode.size();
        lib.NumExports = static_cast<UINT>(g.exports.size());
        lib.pExports   = g.exports.data();
        dxilLibs.push_back(lib);
        subobjs.push_back({ D3D12_STATE_SUBOBJECT_TYPE_DXIL_LIBRARY, &dxilLibs.back() });
    }

    hitGroupDescs.reserve(descriptor.hitGroups.size());
    for (size_t i = 0; i < descriptor.hitGroups.size(); ++i) {
        D3D12_HIT_GROUP_DESC hgd = {};
        hgd.HitGroupExport = hitGroupNames[i].c_str();
        hgd.Type = intersectionNames[i].empty() ? D3D12_HIT_GROUP_TYPE_TRIANGLES
                                                 : D3D12_HIT_GROUP_TYPE_PROCEDURAL_PRIMITIVE;
        hgd.ClosestHitShaderImport    = closestHitNames[i].empty()   ? nullptr : closestHitNames[i].c_str();
        hgd.AnyHitShaderImport        = anyHitNames[i].empty()       ? nullptr : anyHitNames[i].c_str();
        hgd.IntersectionShaderImport  = intersectionNames[i].empty() ? nullptr : intersectionNames[i].c_str();
        hitGroupDescs.push_back(hgd);
        subobjs.push_back({ D3D12_STATE_SUBOBJECT_TYPE_HIT_GROUP, &hitGroupDescs.back() });
    }

    D3D12_RAYTRACING_SHADER_CONFIG shaderCfg = {};
    shaderCfg.MaxPayloadSizeInBytes   = 32;
    shaderCfg.MaxAttributeSizeInBytes = 8;
    subobjs.push_back({ D3D12_STATE_SUBOBJECT_TYPE_RAYTRACING_SHADER_CONFIG, &shaderCfg });

    D3D12_GLOBAL_ROOT_SIGNATURE globalRS = { rootSig };
    subobjs.push_back({ D3D12_STATE_SUBOBJECT_TYPE_GLOBAL_ROOT_SIGNATURE, &globalRS });

    D3D12_RAYTRACING_PIPELINE_CONFIG pipelineCfg = {};
    pipelineCfg.MaxTraceRecursionDepth = descriptor.maxRecursionDepth;
    subobjs.push_back({ D3D12_STATE_SUBOBJECT_TYPE_RAYTRACING_PIPELINE_CONFIG, &pipelineCfg });

    D3D12_STATE_OBJECT_DESC soDesc = {};
    soDesc.Type          = D3D12_STATE_OBJECT_TYPE_RAYTRACING_PIPELINE;
    soDesc.NumSubobjects = static_cast<UINT>(subobjs.size());
    soDesc.pSubobjects   = subobjs.data();

    ID3D12StateObject* stateObject = nullptr;
    if (FAILED(dev5->CreateStateObject(&soDesc, IID_PPV_ARGS(&stateObject)))) {
        rootSig->Release(); dev5->Release(); return nullptr;
    }

    ID3D12StateObjectProperties* soProps = nullptr;
    stateObject->QueryInterface(IID_PPV_ARGS(&soProps));

    // Shader tables
    const UINT identSize = D3D12_SHADER_IDENTIFIER_SIZE_IN_BYTES;
    UINT numMiss     = std::max<UINT>(1u, static_cast<UINT>(descriptor.missShaders.size()));
    UINT numHitGrps  = std::max<UINT>(1u, static_cast<UINT>(descriptor.hitGroups.size()));

    ID3D12Resource* rayGenTable   = allocShaderTable(d->device, 1);
    ID3D12Resource* missTable     = allocShaderTable(d->device, numMiss);
    ID3D12Resource* hitGroupTable = allocShaderTable(d->device, numHitGrps);

    auto fillTable = [&](ID3D12Resource* table, const std::vector<std::wstring>& names, UINT num) {
        if (!table || !soProps) return;
        uint8_t* mapped = nullptr;
        D3D12_RANGE rr = {0,0};
        table->Map(0, &rr, reinterpret_cast<void**>(&mapped));
        if (!mapped) return;
        for (UINT i = 0; i < num && i < static_cast<UINT>(names.size()); ++i) {
            if (names[i].empty()) continue;
            const void* id = soProps->GetShaderIdentifier(names[i].c_str());
            if (id) std::memcpy(mapped + i * identSize, id, identSize);
        }
        table->Unmap(0, nullptr);
    };

    fillTable(rayGenTable,   { rayGenName }, 1);
    fillTable(missTable,     missNames,      numMiss);
    fillTable(hitGroupTable, hitGroupNames,  numHitGrps);

    // Build DispatchRays descriptor (Width/Height/Depth filled in by traceRays)
    const UINT tableAlign = D3D12_RAYTRACING_SHADER_TABLE_BYTE_ALIGNMENT;
    auto alignUp = [](UINT64 v, UINT a) { return (v + a - 1) & ~(UINT64)(a - 1); };

    D3D12_DISPATCH_RAYS_DESC dd = {};
    if (rayGenTable) {
        dd.RayGenerationShaderRecord.StartAddress = rayGenTable->GetGPUVirtualAddress();
        dd.RayGenerationShaderRecord.SizeInBytes  = identSize;
    }
    if (missTable) {
        dd.MissShaderTable.StartAddress  = missTable->GetGPUVirtualAddress();
        dd.MissShaderTable.SizeInBytes   = alignUp(numMiss * identSize, tableAlign);
        dd.MissShaderTable.StrideInBytes = identSize;
    }
    if (hitGroupTable) {
        dd.HitGroupTable.StartAddress  = hitGroupTable->GetGPUVirtualAddress();
        dd.HitGroupTable.SizeInBytes   = alignUp(numHitGrps * identSize, tableAlign);
        dd.HitGroupTable.StrideInBytes = identSize;
    }

    auto* h           = new RayTracingPipelineHandle();
    h->owner = d;
    if (descriptor.layout && descriptor.layout->native)
        h->groupParams = static_cast<PipelineLayoutHandle*>(descriptor.layout->native)->groupParams;
    h->stateObject    = stateObject;
    h->soProps        = soProps;
    h->device         = d->device;
    h->rootSignature  = rootSig;
    h->rayGenTable    = rayGenTable;
    h->missTable      = missTable;
    h->hitGroupTable  = hitGroupTable;
    h->dispatchDesc   = dd;

    dev5->Release();
    return std::shared_ptr<RayTracingPipeline>(new RayTracingPipeline(h));
}

std::string systems::leal::campello_gpu::getVersion() {
    return std::to_string(campello_gpu_VERSION_MAJOR) + "." +
           std::to_string(campello_gpu_VERSION_MINOR) + "." +
           std::to_string(campello_gpu_VERSION_PATCH);
}
