#pragma once

#define NOMINMAX
#include <d3d12.h>

// Windows SDK bug (confirmed against a Microsoft Q&A report of this exact
// error, learn.microsoft.com/en-us/answers/questions/1024748): windef.h
// only declares HMONITOR under WINAPI_PARTITION_APP|WINAPI_PARTITION_SYSTEM,
// and dxgi.h's own fallback declaration only fires when WINVER < 0x0500 --
// neither condition holds under WINAPI_FAMILY_GAMES, so HMONITOR is left
// undeclared right where DXGI_OUTPUT_DESC declares its `HMONITOR Monitor;`
// field, which cascades into nonsensical MSVC parse errors (C3646 "unknown
// override specifier", C4430) at that line, not a real syntax problem in
// this codebase. HANDLE itself isn't partition-gated, only the HMONITOR
// alias is, so this manual declaration (the fix Microsoft's own thread
// recommends) is safe under GAMES specifically.
#if defined(WINAPI_FAMILY) && WINAPI_FAMILY == WINAPI_FAMILY_GAMES && !defined(HMONITOR_DECLARED)
#define HMONITOR_DECLARED
typedef HANDLE HMONITOR;
#endif

#include <dxgi1_6.h>
#include <d3dcompiler.h>
#include <algorithm>
#include <array>
#include <utility>
#include <vector>
#include <map>
#include <set>
#include <atomic>
#include <cstdint>
#include "../common/event_queue.hpp"
#include "../common/wait_scope.hpp"
#include "../common/frame_lock.hpp"
#include "../common/device_owner.hpp"
#include <deque>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <campello_gpu/constants/pixel_format.hpp>
#include <campello_gpu/constants/texture_type.hpp>
#include <campello_gpu/constants/texture_usage.hpp>
#include <campello_gpu/metrics.hpp>
#include <campello_gpu/command_buffer.hpp>

// UWP (including Xbox in Developer Mode): no HWND, GetClientRect or
// CreateSwapChainForHwnd. A swapchain comes from a CoreWindow instead -- see
// Device::createDefaultDeviceForCoreWindow().
#if defined(WINAPI_FAMILY) && WINAPI_FAMILY == WINAPI_FAMILY_APP
#define CAMPELLO_DX_UWP 1
#else
#define CAMPELLO_DX_UWP 0
#endif

namespace systems::leal::campello_gpu {

// Prefers 12_0, then falls back to 11_0: UWP on Xbox Series X|S only exposes
// hardware feature level 11_0 (12_0 and 11_1 return DXGI_ERROR_UNSUPPORTED,
// measured with examples/xbox_probe in campello_renderer).
inline HRESULT createD3D12Device(IUnknown* adapter, ID3D12Device** device) {
    HRESULT hr = D3D12CreateDevice(adapter, D3D_FEATURE_LEVEL_12_0, IID_PPV_ARGS(device));
    if (FAILED(hr)) {
        hr = D3D12CreateDevice(adapter, D3D_FEATURE_LEVEL_11_0, IID_PPV_ARGS(device));
    }
    return hr;
}

class TextureView;
struct SurfaceData;  // see "Per-Surface state" below

// -----------------------------------------------------------------------
// Central device state
// -----------------------------------------------------------------------
/// A swapchain's limit on queued frames, as a semaphore: with it, Present()
/// (in Device::submit()) never blocks, and the wait for the display is where
/// a frame starts instead.
struct FrameLatency {
    // Frames queued at a time: DXGI's default without this.
    static constexpr UINT kMaxFrames = 3;

    HANDLE            turn = nullptr;
    std::atomic<bool> claimed{false};  // waited for, not presented yet

    void init(IDXGISwapChain3* swapChain) {
        if (FAILED(swapChain->SetMaximumFrameLatency(kMaxFrames))) return;
        turn = swapChain->GetFrameLatencyWaitableObject();
    }
    /// False if it would have to wait and `mayWait` is false.
    bool claim(bool mayWait, const char* function) {
        if (!turn || claimed) return true;
        if (WaitForSingleObject(turn, 0) != WAIT_OBJECT_0) {
            if (!mayWait) return false;
            detail::WaitScope wait(function);
            WaitForSingleObject(turn, 1000);  // bounded: a hidden window may show nothing
        }
        claimed = true;
        return true;
    }
    /// A frame that wasn't queued (occluded window) keeps its turn.
    void presented(HRESULT result) { if (result == S_OK) claimed = false; }
    ~FrameLatency() { if (turn) CloseHandle(turn); }
};

// The copies between the CPU and GPU memory on one queue.
struct TransferQueue {
    // Copies from the CPU into GPU memory (Buffer::upload(), Texture::upload()).
    // They are recorded into one command list, executed ahead of the next
    // submission or download (flush()): an ExecuteCommandLists() for
    // each costs the CPU and the GPU more than a small copy itself. Whatever
    // is submitted after upload() returns sees the new contents, so there is
    // nothing to wait for. Staging memory, allocators and lists are reused
    // once the GPU is done with them. Thread-safe: images are uploaded from
    // worker threads, and don't wait for each other while they copy.
    struct StagingBlock {
        ID3D12Resource* resource = nullptr;
        uint8_t*        mapped   = nullptr;
        UINT64          size     = 0;
        UINT64          used     = 0;
        UINT64          serial   = 0;  // fence's value once the GPU is done with it
        uint32_t        writers  = 0;  // being filled
    };
    struct TransferList {
        ID3D12CommandAllocator*    alloc = nullptr;
        ID3D12GraphicsCommandList* list  = nullptr;
        UINT64                     serial = 0;
        void release() {
            if (list)  list->Release();
            if (alloc) alloc->Release();
        }
    };
    static constexpr UINT64 kStagingBlock     = 4ull << 20;
    static constexpr UINT64 kMaxIdleStaging   = 32ull << 20;
    static constexpr UINT64 kMaxPendingUpload = 8ull << 20;  // more than this doesn't wait for a submission
    static constexpr size_t kMaxIdleLists     = 16;
    ID3D12Device*           device = nullptr;
    ID3D12CommandQueue*     queue  = nullptr;
    D3D12_COMMAND_LIST_TYPE type   = D3D12_COMMAND_LIST_TYPE_DIRECT;
    // Under mutex, all of it.
    std::mutex                                 mutex;
    ID3D12Fence*                               fence      = nullptr;
    UINT64                                     fenceValue = 0;
    std::vector<std::unique_ptr<StagingBlock>> stagingBlocks;
    std::vector<TransferList>                  transferLists;    // executed: running or idle
    TransferList                               pending;   // recording; list null: nothing pending
    UINT64                                     pendingBytes     = 0;

    /// fence's value once everything recorded so far is done.
    UINT64 serial() const { return fenceValue + (pending.list ? 1 : 0); }

    /// `fill(uint8_t*)` writes `bytes` of staging memory; `record(list,
    /// staging, offset)` records the copy out of it. What serial() was then:
    /// isDone() of it, once copied. 0 on failure.
    template <typename Fill, typename Record>
    UINT64 upload(UINT64 bytes, Fill&& fill, Record&& record) {
        if (!device || !queue || bytes == 0) return 0;
        StagingBlock* block  = nullptr;
        UINT64        offset = 0;
        {
            std::lock_guard<std::mutex> lock(mutex);
            if (!fence || !(block = reserveStaging(bytes, offset))) return 0;
        }
        fill(block->mapped + offset);  // unlocked: it can be many MB
        std::lock_guard<std::mutex> lock(mutex);
        --block->writers;
        if (!begin()) return 0;
        record(pending.list, block->resource, offset);
        const UINT64 last = block->serial = serial();
        pendingBytes += bytes;
        if (pendingBytes >= kMaxPendingUpload) execute();
        return last;
    }

    /// Executes the uploads nothing was submitted after.
    void flush() {
        std::lock_guard<std::mutex> lock(mutex);
        execute();
    }

    StagingBlock* reserveStaging(UINT64 bytes, UINT64& offset) {
        const UINT64 done = fence->GetCompletedValue();
        StagingBlock* use = nullptr;
        UINT64 idleBytes = 0;
        for (size_t i = 0; i < stagingBlocks.size();) {
            StagingBlock& b = *stagingBlocks[i];
            if (b.writers == 0 && b.serial <= done) b.used = 0;
            if (b.size - b.used >= bytes && (!use || b.size < use->size || (b.size == use->size && b.used > use->used))) {
                use = &b;
            } else if (b.used == 0 && (idleBytes += b.size) > kMaxIdleStaging) {
                idleBytes -= b.size;
                b.resource->Release();
                stagingBlocks.erase(stagingBlocks.begin() + i);
                continue;
            }
            ++i;
        }
        if (!use) {
            auto block = std::make_unique<StagingBlock>();
            block->size = (std::max)(kStagingBlock, (bytes + 0xffff) & ~0xffffull);
            D3D12_HEAP_PROPERTIES hp = {};
            hp.Type = D3D12_HEAP_TYPE_UPLOAD;
            D3D12_RESOURCE_DESC rd = bufferDesc(block->size);
            D3D12_RANGE noRead = { 0, 0 };
            void* mapped = nullptr;
            if (FAILED(device->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &rd, D3D12_RESOURCE_STATE_GENERIC_READ,
                                                       nullptr, IID_PPV_ARGS(&block->resource)))) return nullptr;
            if (FAILED(block->resource->Map(0, &noRead, &mapped))) {
                block->resource->Release();
                return nullptr;
            }
            block->mapped = static_cast<uint8_t*>(mapped);
            use = block.get();
            stagingBlocks.push_back(std::move(block));
        }
        offset = use->used;
        // Textures start at multiples of 512.
        const UINT64 align = D3D12_TEXTURE_DATA_PLACEMENT_ALIGNMENT;
        use->used = (std::min)(use->size, (use->used + bytes + align - 1) / align * align);
        ++use->writers;
        return use;
    }

    static D3D12_RESOURCE_DESC bufferDesc(UINT64 bytes) {
        D3D12_RESOURCE_DESC rd = {};
        rd.Dimension        = D3D12_RESOURCE_DIMENSION_BUFFER;
        rd.Width            = bytes;
        rd.Height           = 1;
        rd.DepthOrArraySize = 1;
        rd.MipLevels        = 1;
        rd.Format           = DXGI_FORMAT_UNKNOWN;
        rd.SampleDesc.Count = 1;
        rd.Layout           = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
        return rd;
    }

    // Makes sure pending is recording. Caller holds mutex.
    bool begin() {
        if (pending.list) return true;
        const UINT64 done = fence->GetCompletedValue();
        TransferList use;
        for (auto it = transferLists.begin(); it != transferLists.end(); ++it) {
            if (it->serial > done) continue;
            use = *it;
            transferLists.erase(it);
            break;
        }
        if (use.list) {
            if (FAILED(use.alloc->Reset()) || FAILED(use.list->Reset(use.alloc, nullptr))) { use.release(); return false; }
        } else if (FAILED(device->CreateCommandAllocator(type, IID_PPV_ARGS(&use.alloc))) ||
                   FAILED(device->CreateCommandList(0, type, use.alloc, nullptr, IID_PPV_ARGS(&use.list)))) {
            use.release();
            return false;
        }
        pending = use;
        pendingBytes   = 0;
        return true;
    }

    // Executes pending, if any. An ExecuteCommandLists() of its own:
    // buffers go back to COMMON at its end. Caller holds mutex.
    bool execute() {
        if (!pending.list) return true;
        TransferList now = std::exchange(pending, {});
        if (FAILED(now.list->Close())) { now.release(); return false; }
        ID3D12CommandList* lists[] = { now.list };
        queue->ExecuteCommandLists(1, lists);
        now.serial = ++fenceValue;
        queue->Signal(fence, now.serial);
        const UINT64 done = fence->GetCompletedValue();
        size_t idle = 0;
        auto keep = transferLists.begin();
        for (auto& t : transferLists) {
            if (t.serial <= done && ++idle > kMaxIdleLists) t.release();
            else *keep++ = t;
        }
        transferLists.erase(keep, transferLists.end());
        transferLists.push_back(now);
        return true;
    }

    // Memory a download copies into; readable once `serial` is done
    // (isDone(), waitFor()).
    struct Readback {
        ID3D12Resource* resource = nullptr;
        UINT64          serial   = 0;
        ~Readback() { if (resource) resource->Release(); }

        /// Calls `read(const uint8_t*)`. False if it can't be mapped.
        template <typename Read>
        bool read(UINT64 bytes, Read&& read) {
            void* mapped = nullptr;
            D3D12_RANGE range = { 0, static_cast<SIZE_T>(bytes) }, noWrite = { 0, 0 };
            if (FAILED(resource->Map(0, &range, &mapped))) return false;
            read(static_cast<const uint8_t*>(mapped));
            resource->Unmap(0, &noWrite);
            return true;
        }
    };

    // Submits `record(list, readback resource)`, without waiting. Null on
    // failure. Whoever asked keeps the result until it's done.
    template <typename Record>
    std::shared_ptr<Readback> readBack(UINT64 bytes, Record&& record) {
        if (!device || !queue || !fence || bytes == 0) return nullptr;
        D3D12_HEAP_PROPERTIES hp = {};
        hp.Type = D3D12_HEAP_TYPE_READBACK;
        D3D12_RESOURCE_DESC rd = bufferDesc((bytes + 255) & ~255ull);
        auto readback = std::make_shared<Readback>();
        if (FAILED(device->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &rd, D3D12_RESOURCE_STATE_COPY_DEST,
                                                   nullptr, IID_PPV_ARGS(&readback->resource)))) return nullptr;
        std::lock_guard<std::mutex> lock(mutex);
        if (!begin()) return nullptr;
        record(pending.list, readback->resource);
        if (!execute()) return nullptr;
        readback->serial = fenceValue;
        return readback;
    }

    bool isDone(UINT64 value) const { return !fence || fence->GetCompletedValue() >= value; }
    /// Of everything so far. Never waits.
    bool isIdle() {
        std::lock_guard<std::mutex> lock(mutex);
        execute();
        return isDone(fenceValue);
    }
    /// For everything on the queue, also what others submitted.
    void waitForAll(const char* function) {
        if (!fence) return;
        UINT64 value;
        {
            std::lock_guard<std::mutex> lock(mutex);
            execute();
            value = ++fenceValue;
            queue->Signal(fence, value);
        }
        waitFor(value, function);
    }
    void waitFor(UINT64 value, const char* function) {
        if (isDone(value)) return;
        detail::WaitScope wait(function);
        fence->SetEventOnCompletion(value, nullptr);  // null event: returns once it's signaled
    }

    // At device destruction, once the GPU is idle.
    void release() {
        std::lock_guard<std::mutex> lock(mutex);
        pending.release();
        pending = {};
        for (auto& t : transferLists) t.release();
        transferLists.clear();
        for (auto& b : stagingBlocks) b->resource->Release();
        stagingBlocks.clear();
        if (fence) { fence->Release(); fence = nullptr; }
    }
};

struct DeviceData {
    // Gone once deferRelease() takes nothing any more: see DeviceOwner.
    std::shared_ptr<void>   alive = std::make_shared<char>();
    IDXGIAdapter1*          adapter           = nullptr;
    // Where compiled compute pipelines are kept between runs (setPipelineCacheDirectory); empty: not kept.
    std::string             pipelineCacheDir;
    std::mutex              pipelineCacheLock;
    ID3D12Device*           device            = nullptr;
    ID3D12CommandQueue*     queue             = nullptr;

    // Swapchain (only when a window handle is provided at creation)
    HWND                    hwnd              = nullptr;
    IDXGISwapChain3*        swapChain         = nullptr;
    // 3 (not 2): with two, a frame that just misses a refresh leaves the GPU no
    // free buffer until the next one, and an integrated GPU lowers its clock
    // while it idles, so the next frames miss too.
    static constexpr UINT   kFrameCount       = 3;
    ID3D12Resource*         renderTargets[kFrameCount] = {};
    ID3D12DescriptorHeap*   rtvHeap           = nullptr;   // swapchain RTVs
    UINT                    rtvDescSize       = 0;
    UINT                    frameIndex        = 0;

    // Resizes the swapchain buffers to match the window's current client
    // rect, if they've drifted out of sync (e.g. after the app resized the
    // window) — must run before anything in the new frame references
    // renderTargets[frameIndex], i.e. at the very top of
    // Device::createCommandEncoder(), BEFORE it records that frame's
    // PRESENT->RENDER_TARGET barrier against that pointer. Previously this
    // logic only lived inside Device::getSwapchainTextureView(), which
    // nothing on Windows actually calls (CommandEncoder::beginRenderPass()
    // acquires the current backbuffer directly by index instead — see its
    // null-colorAttachment-view handling) — so the swapchain buffers were
    // simply never resized. Once beginRenderPass() started actually binding
    // and drawing into the backbuffer, a real window resize left the
    // depth buffer (recreated fresh every resize by campello_renderer's
    // Renderer::resize()) and the color backbuffer (still the OLD size) as
    // mismatched render-pass attachments, corrupting draw-call/barrier
    // state and crashing with STATUS_ACCESS_VIOLATION inside this DLL.
    //
    // False if it would have to wait and `mayWait` is false.
    bool ensureSwapchainSize(bool mayWait, const char* function) {
#if !CAMPELLO_DX_UWP
        if (!swapChain || !hwnd) return true;

        RECT rect = {};
        GetClientRect(hwnd, &rect);
        UINT w = std::max<UINT>(rect.right  - rect.left, 1u);
        UINT h = std::max<UINT>(rect.bottom - rect.top,  1u);

        DXGI_SWAP_CHAIN_DESC1 desc = {};
        swapChain->GetDesc1(&desc);
        if (w == desc.Width && h == desc.Height) return true;
        if (!mayWait && !isIdle()) return false;

        // ResizeBuffers requires every buffer to be free of GPU references
        // and released first — the frame-in-flight ring's own per-slot
        // fence waits aren't enough (all kFrameCount backbuffers must be
        // free, not just the ring slot about to be reused), so this needs
        // a full GPU idle wait.
        waitForGpu(function);
        for (UINT i = 0; i < kFrameCount; ++i) {
            if (renderTargets[i]) {
                renderTargets[i]->Release();
                renderTargets[i] = nullptr;
            }
        }
        if (SUCCEEDED(swapChain->ResizeBuffers(0, w, h, DXGI_FORMAT_UNKNOWN,
                                               DXGI_SWAP_CHAIN_FLAG_FRAME_LATENCY_WAITABLE_OBJECT))) {
            D3D12_CPU_DESCRIPTOR_HANDLE rtvH = rtvHeap->GetCPUDescriptorHandleForHeapStart();
            for (UINT i = 0; i < kFrameCount; ++i) {
                swapChain->GetBuffer(i, IID_PPV_ARGS(&renderTargets[i]));
                device->CreateRenderTargetView(renderTargets[i], nullptr, rtvH);
                rtvH.ptr += rtvDescSize;
            }
            frameIndex = swapChain->GetCurrentBackBufferIndex();
        }
#endif
        return true;
    }

    // The legacy swapchain's turn to queue another frame (see
    // FrameLatency). False if it would have to wait and `mayWait` is false.
    FrameLatency frameLatency;

    // Submits the GPU may be busy with at a time, over all threads: with that
    // many, createCommandEncoder() waits for the oldest. A submit is a command
    // buffer, not a displayed frame: an app that submits its own compute work
    // before the window's frame uses several per frame, so with as few as
    // swapchain buffers each encoder waited for the GPU to finish the
    // previous frame's work. Callers keep frames from queuing up with
    // Surface::waitForNextFrame().
    static constexpr size_t kMaxInFlight = 8;
    // The submitted command buffers, oldest first, with their fenceValue.
    // Kept until the GPU is done with them (releasing a command list or its
    // allocator earlier is undefined behavior), and then taken apart by
    // createCommandEncoder(), which uses their lists again. Under submitMutex.
    std::deque<std::pair<UINT64, std::shared_ptr<CommandBuffer>>> inFlight;

    // Only for a device with a window of its own (swapChain): see FrameLock.
    detail::FrameLock frameLock;
    static constexpr uint64_t kFrameLockTimeoutNs = 3'000'000'000ull;

    // Persistent shader-visible CBV/SRV/UAV heap (textures, buffers)
    ID3D12DescriptorHeap*   srvHeap           = nullptr;
    UINT                    srvDescSize       = 0;
    UINT                    srvOffset         = 0;  // next free slot index

    // Non-shader-visible staging heap for each Texture's canonical/pre-baked
    // SRV (TextureHandle::srvCpuHandle). D3D12 forbids using a shader-visible
    // heap's CPU descriptor handle as a CopyDescriptorsSimple source (its
    // memory is write-combined/CPU-write-only on most hardware) — every
    // texture's SRV must live here and get copied INTO srvHeap per-bind-group,
    // never the other way around. Confirmed via the D3D12 debug layer:
    // "SrcDescriptorRangeStart points to a descriptor heap type that is CPU
    // write only, so reading it (in this case a copy source) is invalid."
    ID3D12DescriptorHeap*   srvStagingHeap    = nullptr;
    UINT                    srvStagingDescSize = 0;
    std::atomic<UINT>       srvStagingOffset{0};

    // Shader-visible sampler heap. NOT where Sampler objects live anymore —
    // see samplerStagingHeap's doc comment — this heap only ever holds
    // per-BindGroup contiguous copies, allocated via allocSamplerIndexRange()
    // exactly like srvHeap holds per-BindGroup SRV/CBV copies.
    //
    // kSamplerHeapCapacity is D3D12's hard ceiling for a shader-visible
    // sampler heap (D3D12_MAX_SHADER_VISIBLE_SAMPLER_HEAP_SIZE — unlike
    // srvHeap's CBV_SRV_UAV type, which has no such hardware-imposed limit,
    // hence its far larger 65536). Originally sized 128, which sufficed for
    // toy scenes but not real ones: campello_renderer rebuilds ALL of a
    // scene's combined per-material BindGroups fresh every render() call
    // (see its own doc comment on why — no cross-frame caching), each with
    // up to 8 sampler entries, so a model with 16+ materials already needed
    // more than 128 slots live at once (recycling only happens once the GPU
    // confirms a PAST frame's slots are free, not within the frame that's
    // still allocating them). Confirmed via cdb.exe reproducing a real
    // "load a second, more complex model" scenario: "D3D12 ERROR:
    // ID3D12Device::CopyDescriptorsSimple: ... does not refer to a location
    // in a descriptor heap. DestDescriptorRangeStart is the issue" followed
    // by the debug layer's usual fail-fast RaiseException(STATUS_FATAL_APP_EXIT).
    static constexpr UINT   kSamplerHeapCapacity = 2048;
    ID3D12DescriptorHeap*   samplerHeap       = nullptr;
    UINT                    samplerDescSize   = 0;
    UINT                    samplerOffset     = 0;

    // Non-shader-visible staging heap for each Sampler's canonical
    // descriptor — mirrors srvStagingHeap exactly (same CPU write-only/
    // write-combined restriction on copying FROM a shader-visible heap
    // applies to sampler heaps as it does to CBV/SRV/UAV heaps). Before this
    // existed, createSampler() wrote directly into the shader-visible
    // samplerHeap and createBindGroup() just grabbed whichever sampler's
    // slot happened to be written last as the WHOLE table's base GPU
    // handle — any BindGroup referencing 2+ distinct Sampler objects (e.g.
    // campello_renderer's combined PBR material bind group, which has up to
    // 8 sampler entries) read uninitialized/wrong descriptors for every
    // range after the first. Confirmed via the D3D12 debug layer:
    // "Descriptor Range (at Range Index [N] of type
    // D3D12_DESCRIPTOR_RANGE_TYPE_SAMPLER) has not been initialized."
    ID3D12DescriptorHeap*   samplerStagingHeap      = nullptr;
    UINT                    samplerStagingDescSize  = 0;
    std::atomic<UINT>       samplerStagingOffset{0};

    // CPU-only RTV heap for user render targets (non-swapchain). See
    // kRtvExtraHeapCapacity's doc comment — allocRtvExtraIndex() bounds-checks
    // against it rather than trusting recycling to always keep the live
    // working set under the heap's actual descriptor count.
    static constexpr UINT   kRtvExtraHeapCapacity = 1024;
    ID3D12DescriptorHeap*   rtvExtraHeap      = nullptr;
    UINT                    rtvExtraDescSize  = 0;
    UINT                    rtvExtraOffset    = 0;

    // CPU-only DSV heap. kDsvHeapCapacity's doc comment on allocDsvIndex()
    // explains why this needs bounds-checking + reclamation, not just a
    // bump allocator.
    static constexpr UINT   kDsvHeapCapacity  = 256;
    ID3D12DescriptorHeap*   dsvHeap           = nullptr;
    UINT                    dsvDescSize       = 0;
    UINT                    dsvOffset         = 0;

    // GPU sync
    ID3D12Fence*            fence             = nullptr;
    UINT64                  fenceValue        = 0;

    // Debug-layer message queue (classic ID3D12InfoQueue — not ID3D12InfoQueue1,
    // whose RegisterMessageCallback isn't supported on all driver stacks, e.g.
    // older Intel iGPU drivers return E_NOINTERFACE for it). Polled once per
    // submit() in _DEBUG builds; see drainDebugMessages() in device.cpp.
    ID3D12InfoQueue*        infoQueue         = nullptr;

    // srvHeap slot reclamation. A dropped BindGroup's slots go to deferSlots(),
    // not to srvFreeSlots directly: the GPU reads descriptor tables when it
    // executes a command list, not when it's recorded, so a slot reused too
    // early would corrupt a draw that is recorded, submitted or running.
    // They're free again on the same terms as a dropped resource (see
    // PendingRelease). The same for the sampler, RTV and DSV heaps.
    //
    // Guarded by srvMutex: campello_widgets' image loading pipeline runs a
    // background thread pool (ImageLoader) whose tasks own shared_ptr<Texture>/
    // shared_ptr<BindGroup> references — the LAST reference to one can be
    // dropped on a worker thread (e.g. a superseded/discarded load task),
    // triggering ~Texture()/~BindGroup() concurrently with the main render
    // thread's own allocations. Without a lock, two threads simultaneously
    // push_back()/pop_back() on the same std::vector is a data race that can
    // corrupt the vector's internal state — indistinguishable, from the
    // outside, from the exact kind of heap-corruption crash this was found
    // debugging (reproducible but with wildly inconsistent timing, which is
    // the signature of a race rather than a deterministic resource leak).
    std::mutex              srvMutex;
    // Sorted (not insertion-ordered like a vector) so allocSrvIndexRange()
    // can scan for a run of N consecutive indices — needed because every
    // campello_renderer DirectX BindGroup with 2+ non-sampler entries
    // (IBL bake, skybox, the combined PBR material layout) requires its
    // slots to land contiguously in srvHeap (see allocSrvIndexRange()'s doc
    // comment), and campello_renderer rebuilds several of these every
    // render() call — a plain LIFO free list can't find a contiguous run,
    // so createBindGroup() used to bypass reuse for those entirely, which
    // would exhaust srvHeap after enough frames.
    std::set<UINT>          srvFreeSlots;

    D3D12_CPU_DESCRIPTOR_HANDLE srvCpuAt(UINT idx) const {
        D3D12_CPU_DESCRIPTOR_HANDLE h = srvHeap->GetCPUDescriptorHandleForHeapStart();
        h.ptr += idx * srvDescSize;
        return h;
    }

    // Returns a slot index — reused from srvFreeSlots if one is available,
    // otherwise a fresh one from the end of the heap. Thread-safe — see
    // srvMutex's doc comment above.
    UINT allocSrvIndex() {
        std::lock_guard<std::mutex> lock(srvMutex);
        if (!srvFreeSlots.empty()) {
            auto it = srvFreeSlots.begin();
            UINT idx = *it;
            srvFreeSlots.erase(it);
            return idx;
        }
        return srvOffset++;
    }

    // Allocates `count` CONTIGUOUS SRV heap slots, returning the base index.
    // Required whenever a single BindGroup has 2+ non-sampler entries bound
    // as one descriptor table: createBindGroupLayout()/
    // createUniversalRootSignature() lay that table's ranges out
    // contiguously and in descriptor.entries order, so the heap writes
    // backing them must be contiguous too — allocSrvIndex() called
    // repeatedly cannot guarantee that (its free-list reuse can hand back
    // non-adjacent slots). Confirmed via the D3D12 debug layer misreporting
    // descriptors after the first as uninitialized/wrong-dimension when this
    // wasn't enforced. Prefers a contiguous run already in srvFreeSlots
    // (the common case once a same-shaped BindGroup has been rebuilt once —
    // see rebuildDirectXCombinedBindGroups()'s per-render() rebuilds)
    // before falling back to bumping srvOffset, so this doesn't leak heap
    // space the way always-bump-allocating would.
    UINT allocSrvIndexRange(UINT count) {
        std::lock_guard<std::mutex> lock(srvMutex);
        if (count == 0) return srvOffset;
        if (count == 1) {
            if (!srvFreeSlots.empty()) {
                auto it = srvFreeSlots.begin();
                UINT idx = *it;
                srvFreeSlots.erase(it);
                return idx;
            }
            return srvOffset++;
        }
        if (srvFreeSlots.size() >= count) {
            UINT runStart = 0, runLen = 0, prev = 0;
            bool haveRun = false;
            for (UINT v : srvFreeSlots) {
                if (haveRun && v == prev + 1) {
                    ++runLen;
                } else {
                    runStart = v;
                    runLen = 1;
                    haveRun = true;
                }
                prev = v;
                if (runLen == count) {
                    for (UINT i = 0; i < count; ++i) srvFreeSlots.erase(runStart + i);
                    return runStart;
                }
            }
        }
        UINT base = srvOffset;
        srvOffset += count;
        return base;
    }

    // Thread-safe. Usable again once the GPU can't read them: deferSlots().
    void freeSrvSlots(const std::vector<UINT>& indices) { deferSlots(SlotHeap::srv, indices); }

    // Allocate one SRV slot; returns the CPU handle for it.
    D3D12_CPU_DESCRIPTOR_HANDLE allocSrvCpu() {
        return srvCpuAt(allocSrvIndex());
    }
    // Allocate one slot in the non-shader-visible staging heap — see
    // srvStagingHeap's doc comment above.
    D3D12_CPU_DESCRIPTOR_HANDLE allocSrvStagingCpu() {
        D3D12_CPU_DESCRIPTOR_HANDLE h = srvStagingHeap->GetCPUDescriptorHandleForHeapStart();
        h.ptr += srvStagingOffset.fetch_add(1) * srvStagingDescSize;
        return h;
    }
    D3D12_GPU_DESCRIPTOR_HANDLE srvGpuAt(UINT idx) const {
        D3D12_GPU_DESCRIPTOR_HANDLE h = srvHeap->GetGPUDescriptorHandleForHeapStart();
        h.ptr += idx * srvDescSize;
        return h;
    }
    UINT srvCurrentIdx() const { return srvOffset == 0 ? 0 : srvOffset - 1; }

    D3D12_CPU_DESCRIPTOR_HANDLE samplerCpuAt(UINT idx) const {
        D3D12_CPU_DESCRIPTOR_HANDLE h = samplerHeap->GetCPUDescriptorHandleForHeapStart();
        h.ptr += idx * samplerDescSize;
        return h;
    }
    D3D12_GPU_DESCRIPTOR_HANDLE samplerGpuAt(UINT idx) const {
        D3D12_GPU_DESCRIPTOR_HANDLE h = samplerHeap->GetGPUDescriptorHandleForHeapStart();
        h.ptr += idx * samplerDescSize;
        return h;
    }

    // Allocates one slot in the non-shader-visible sampler staging heap for
    // a newly-created Sampler object's canonical descriptor. Persistent for
    // the Sampler's lifetime — never reclaimed (mirrors the existing,
    // pre-established persistent-resource pattern; Sampler objects are few
    // and long-lived in practice, unlike per-BindGroup allocations below).
    D3D12_CPU_DESCRIPTOR_HANDLE allocSamplerStagingCpu() {
        D3D12_CPU_DESCRIPTOR_HANDLE h = samplerStagingHeap->GetCPUDescriptorHandleForHeapStart();
        h.ptr += samplerStagingOffset.fetch_add(1) * samplerStagingDescSize;
        return h;
    }

    // Thread-safe (see srvMutex's doc comment for why — the same
    // background-thread-destruction concern applies here). Sorted for the
    // same reason srvFreeSlots is: allocSamplerIndexRange() needs to scan
    // for a run of N contiguous indices, since campello_renderer rebuilds
    // combined-material BindGroups (with multiple distinct Sampler entries
    // each) every render() call.
    // Shared sampler tables. Bind groups with the same samplers in the same
    // order share one contiguous run of samplerHeap (samplers are immutable),
    // reference-counted by BindGroupHandle::samplerKey. Without sharing, every
    // bind group took its own run, and an app rebuilding many material bind
    // groups per frame (campello_renderer: 64 materials x 3 frames x 11
    // samplers) ran past the 2048-slot hardware limit, which hung the GPU.
    // Keyed by SamplerHandle::id, which is never reused.
    struct SamplerTable {
        UINT base  = 0;
        UINT count = 0;
        UINT refs  = 0;
    };
    std::mutex                                     samplerTableMutex;
    std::map<std::vector<uint64_t>, SamplerTable>  samplerTables;
    std::atomic<uint64_t>                          nextSamplerId{1};

    std::mutex        samplerMutex;
    std::set<UINT>    samplerFreeSlots;

    // Allocates `count` CONTIGUOUS shader-visible sampler heap slots for one
    // BindGroup's sampler entries — mirrors allocSrvIndexRange() exactly;
    // see its doc comment for why contiguity is required (the root
    // signature's sampler descriptor table range layout).
    // Returns UINT(-1) if the heap is exhausted (kSamplerHeapCapacity)
    // rather than handing out an index samplerCpuAt() would compute a CPU
    // handle past the heap's actual backing storage for — see
    // allocRtvExtraIndex()'s doc comment for why that distinction matters
    // (a real CopyDescriptorsSimple/CreateSampler call at such a handle
    // corrupts adjacent memory or hits driver-dependent undefined behavior,
    // instead of failing cleanly).
    UINT allocSamplerIndexRange(UINT count) {
        std::lock_guard<std::mutex> lock(samplerMutex);
        if (count == 0) return samplerOffset;
        if (count == 1) {
            if (!samplerFreeSlots.empty()) {
                auto it = samplerFreeSlots.begin();
                UINT idx = *it;
                samplerFreeSlots.erase(it);
                return idx;
            }
            if (samplerOffset >= kSamplerHeapCapacity) return static_cast<UINT>(-1);
            return samplerOffset++;
        }
        if (samplerFreeSlots.size() >= count) {
            UINT runStart = 0, runLen = 0, prev = 0;
            bool haveRun = false;
            for (UINT v : samplerFreeSlots) {
                if (haveRun && v == prev + 1) {
                    ++runLen;
                } else {
                    runStart = v;
                    runLen = 1;
                    haveRun = true;
                }
                prev = v;
                if (runLen == count) {
                    for (UINT i = 0; i < count; ++i) samplerFreeSlots.erase(runStart + i);
                    return runStart;
                }
            }
        }
        if (samplerOffset + count > kSamplerHeapCapacity) return static_cast<UINT>(-1);
        UINT base = samplerOffset;
        samplerOffset += count;
        return base;
    }

    // Thread-safe. Usable again once the GPU can't read them: deferSlots().
    void freeSamplerSlots(const std::vector<UINT>& indices) { deferSlots(SlotHeap::sampler, indices); }

    // rtvExtraHeap slot reclamation — same rationale and lifecycle as
    // srvFreeSlots above. Before this, allocRtvExtraIndex()
    // only ever incremented rtvExtraOffset — fatal for rtvExtraHeap's mere 64
    // slots given campello_widgets' D3DDrawBackend::OffscreenTexturePool
    // creates a new render-target Texture (permanently consuming one slot
    // each) for every distinct ClipRRect/ClipOval/ShaderMask/BackdropFilter
    // offscreen size encountered across a session — confirmed via a full
    // minidump showing D3D12SDKLayers!ReportCorruption raised from inside
    // Device::createTexture()'s CreateRenderTargetView call, reached via
    // OffscreenTexturePool::acquire() -> Renderer::applyClipShape().
    std::mutex        rtvExtraMutex;
    std::vector<UINT> rtvExtraFreeSlots;

    D3D12_CPU_DESCRIPTOR_HANDLE rtvExtraCpuAt(UINT idx) const {
        D3D12_CPU_DESCRIPTOR_HANDLE h = rtvExtraHeap->GetCPUDescriptorHandleForHeapStart();
        h.ptr += idx * rtvExtraDescSize;
        return h;
    }

    // Thread-safe — mirrors allocSrvIndex(). Returns UINT(-1) if the heap is
    // exhausted (rtvExtraOffset would reach kRtvExtraHeapCapacity) rather than
    // handing out an index rtvExtraCpuAt() would compute a CPU handle past
    // the heap's actual backing storage for — a real CreateRenderTargetView
    // call at such a handle corrupts adjacent D3D12 runtime memory instead of
    // failing cleanly (confirmed via a full minidump: D3D12SDKLayers!
    // ReportCorruption from inside Device::createTexture()'s
    // CreateRenderTargetView call). Recycling only makes a freed slot
    // reusable once the GPU is done with it, so a single frame that
    // creates more than kRtvExtraHeapCapacity distinct new render-target
    // textures before ever submitting can still exhaust this — this check
    // turns that into a clean allocation failure instead of silent memory
    // corruption.
    UINT allocRtvExtraIndex() {
        std::lock_guard<std::mutex> lock(rtvExtraMutex);
        if (!rtvExtraFreeSlots.empty()) {
            UINT idx = rtvExtraFreeSlots.back();
            rtvExtraFreeSlots.pop_back();
            return idx;
        }
        if (rtvExtraOffset >= kRtvExtraHeapCapacity) return static_cast<UINT>(-1);
        return rtvExtraOffset++;
    }

    // Thread-safe. Usable again once the GPU can't read them: deferSlots().
    void freeRtvExtraSlots(const std::vector<UINT>& indices) { deferSlots(SlotHeap::rtvExtra, indices); }

    // Convenience wrapper for transient, single-command-list-recording RTV
    // use (e.g. CommandEncoder::generateMipmaps()'s per-mip-level RTV) where
    // the caller doesn't wrap the allocation in a TextureHandle to free it
    // via freeRtvExtraSlots() later. Callers that DO need to free their
    // allocation (Device::createTexture(), which stores the index in
    // TextureHandle::rtvExtraIndex) should call allocRtvExtraIndex() +
    // rtvExtraCpuAt() directly instead, as createTexture() does.
    D3D12_CPU_DESCRIPTOR_HANDLE allocRtvExtra() {
        return rtvExtraCpuAt(allocRtvExtraIndex());
    }

    // dsvHeap slot reclamation — mirrors rtvExtraFreeSlots. Before this,
    // allocDsv() only ever incremented dsvOffset against a 32-slot heap —
    // fatal for any caller that recreates its depth buffer often, e.g.
    // campello_renderer's Renderer::resize() creates a brand-new depth
    // Texture (and thus a brand-new DSV) on every single resize event with
    // no rate-limiting or debouncing — a few dozen WM_SIZE ticks from one
    // continued mouse-drag resize exhausts 32 slots almost immediately.
    // Confirmed via cdb.exe catching what looked like an untraceable,
    // instant, dialog-less process disappearance during resize (no WER
    // report, no TDR): "D3D12 ERROR: ID3D12Device::CreateDepthStencilView:
    // Specified CPU descriptor handle ... does not refer to a location in a
    // descriptor heap" immediately followed by the debug layer
    // fail-fast-terminating the process via RaiseException(STATUS_FATAL_APP_EXIT)
    // — a deliberate hard exit for a validation error this severe, which is
    // why it never showed up as a normal AppCrash/WER report.
    std::mutex        dsvMutex;
    std::vector<UINT> dsvFreeSlots;

    D3D12_CPU_DESCRIPTOR_HANDLE dsvCpuAt(UINT idx) const {
        D3D12_CPU_DESCRIPTOR_HANDLE h = dsvHeap->GetCPUDescriptorHandleForHeapStart();
        h.ptr += idx * dsvDescSize;
        return h;
    }

    // Thread-safe — mirrors allocRtvExtraIndex(). Returns UINT(-1) if the
    // heap is exhausted (kDsvHeapCapacity) rather than handing out an index
    // dsvCpuAt() would compute a CPU handle past the heap's actual backing
    // storage for — see allocRtvExtraIndex()'s doc comment for why that
    // matters (silent memory corruption vs. a clean allocation failure).
    UINT allocDsvIndex() {
        std::lock_guard<std::mutex> lock(dsvMutex);
        if (!dsvFreeSlots.empty()) {
            UINT idx = dsvFreeSlots.back();
            dsvFreeSlots.pop_back();
            return idx;
        }
        if (dsvOffset >= kDsvHeapCapacity) return static_cast<UINT>(-1);
        return dsvOffset++;
    }

    // Thread-safe. Usable again once the GPU can't read them: deferSlots().
    void freeDsvSlots(const std::vector<UINT>& indices) { deferSlots(SlotHeap::dsv, indices); }

    // Guards what recording creates on first use: the command signatures and
    // the mipmap generation resources below.
    std::mutex              firstUseMutex;

    // Cached command signatures for indirect draw/dispatch (created on first use).
    ID3D12CommandSignature* drawCmdSig        = nullptr;
    ID3D12CommandSignature* drawIndexedCmdSig = nullptr;
    ID3D12CommandSignature* dispatchCmdSig    = nullptr;

    // Cached mipmap generation resources (created on first use).
    ID3D12RootSignature*    mipmapRootSig     = nullptr;
    ID3DBlob*               mipmapVS          = nullptr;
    ID3DBlob*               mipmapPS          = nullptr;
    std::unordered_map<DXGI_FORMAT, ID3D12PipelineState*> mipmapPSOs;
    
    // Resource counters for metrics
    std::atomic<uint32_t> bufferCount{0};
    std::atomic<uint32_t> textureCount{0};
    std::atomic<uint32_t> renderPipelineCount{0};
    std::atomic<uint32_t> computePipelineCount{0};
    std::atomic<uint32_t> rayTracingPipelineCount{0};
    std::atomic<uint32_t> accelerationStructureCount{0};
    std::atomic<uint32_t> shaderModuleCount{0};
    std::atomic<uint32_t> samplerCount{0};
    std::atomic<uint32_t> bindGroupCount{0};
    std::atomic<uint32_t> bindGroupLayoutCount{0};
    std::atomic<uint32_t> pipelineLayoutCount{0};
    std::atomic<uint32_t> querySetCount{0};
    
    // Command stats
    std::atomic<uint64_t> commandsSubmitted{0};
    std::atomic<uint64_t> renderPasses{0};
    std::atomic<uint64_t> computePasses{0};
    std::atomic<uint64_t> rayTracingPasses{0};
    std::atomic<uint64_t> drawCalls{0};
    std::atomic<uint64_t> dispatchCalls{0};
    std::atomic<uint64_t> traceRaysCalls{0};
    std::atomic<uint64_t> copies{0};
    
    // Phase 2: Resource memory tracking (bytes)
    std::atomic<uint64_t> bufferBytes{0};
    std::atomic<uint64_t> textureBytes{0};
    std::atomic<uint64_t> accelerationStructureBytes{0};
    std::atomic<uint64_t> shaderModuleBytes{0};
    std::atomic<uint64_t> querySetBytes{0};
    
    // Phase 2: Peak memory tracking
    std::atomic<uint64_t> peakBufferBytes{0};
    std::atomic<uint64_t> peakTextureBytes{0};
    std::atomic<uint64_t> peakAccelerationStructureBytes{0};
    std::atomic<uint64_t> peakTotalBytes{0};
    
    // Phase 3: GPU pass timing (nanoseconds)
    std::atomic<uint64_t> renderPassTimeNs{0};
    std::atomic<uint64_t> computePassTimeNs{0};
    std::atomic<uint64_t> rayTracingPassTimeNs{0};
    std::atomic<uint32_t> renderPassSampleCount{0};
    std::atomic<uint32_t> computePassSampleCount{0};
    std::atomic<uint32_t> rayTracingPassSampleCount{0};
    
    // Phase 3: Memory budget and pressure management
    MemoryBudget memoryBudget;
    MemoryPressureCallback memoryPressureCallback;
    std::atomic<MemoryPressureLevel> lastPressureLevel{MemoryPressureLevel::Normal};

    void ensureDrawCommandSignature() {
        std::lock_guard<std::mutex> lock(firstUseMutex);
        if (drawCmdSig) return;
        D3D12_INDIRECT_ARGUMENT_DESC arg = {};
        arg.Type = D3D12_INDIRECT_ARGUMENT_TYPE_DRAW;
        D3D12_COMMAND_SIGNATURE_DESC desc = {};
        desc.ByteStride       = sizeof(D3D12_DRAW_ARGUMENTS);
        desc.NumArgumentDescs = 1;
        desc.pArgumentDescs   = &arg;
        device->CreateCommandSignature(&desc, nullptr, IID_PPV_ARGS(&drawCmdSig));
    }

    void ensureDrawIndexedCommandSignature() {
        std::lock_guard<std::mutex> lock(firstUseMutex);
        if (drawIndexedCmdSig) return;
        D3D12_INDIRECT_ARGUMENT_DESC arg = {};
        arg.Type = D3D12_INDIRECT_ARGUMENT_TYPE_DRAW_INDEXED;
        D3D12_COMMAND_SIGNATURE_DESC desc = {};
        desc.ByteStride       = sizeof(D3D12_DRAW_INDEXED_ARGUMENTS);
        desc.NumArgumentDescs = 1;
        desc.pArgumentDescs   = &arg;
        device->CreateCommandSignature(&desc, nullptr, IID_PPV_ARGS(&drawIndexedCmdSig));
    }

    // Zeros to copy from, for CommandEncoder::clearBuffer(). New resources are
    // zeroed. Null when out of memory.
    static constexpr uint64_t kZeroBytes = 1ull << 20;
    ID3D12Resource* zeros = nullptr;
    ID3D12Resource* zeroBuffer() {
        std::lock_guard<std::mutex> lock(firstUseMutex);
        if (zeros) return zeros;
        D3D12_HEAP_PROPERTIES hp = {};
        hp.Type = D3D12_HEAP_TYPE_DEFAULT;
        D3D12_RESOURCE_DESC rd = TransferQueue::bufferDesc(kZeroBytes);
        device->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &rd, D3D12_RESOURCE_STATE_COMMON,
                                        nullptr, IID_PPV_ARGS(&zeros));
        return zeros;
    }

    void ensureDispatchCommandSignature() {
        std::lock_guard<std::mutex> lock(firstUseMutex);
        if (dispatchCmdSig) return;
        D3D12_INDIRECT_ARGUMENT_DESC arg = {};
        arg.Type = D3D12_INDIRECT_ARGUMENT_TYPE_DISPATCH;
        D3D12_COMMAND_SIGNATURE_DESC desc = {};
        desc.ByteStride       = sizeof(D3D12_DISPATCH_ARGUMENTS);
        desc.NumArgumentDescs = 1;
        desc.pArgumentDescs   = &arg;
        device->CreateCommandSignature(&desc, nullptr, IID_PPV_ARGS(&dispatchCmdSig));
    }

    // Guards fenceValue together with the queue work it stands for: threads
    // submit and drop resources at the same time.
    std::mutex submitMutex;

    // Results waiting for Device::processEvents().
    detail::EventQueue events;

    // Command encoders not submitted (or dropped) yet, by id. Several threads
    // record at the same time, so the next submit may be another one's. Under
    // submitMutex.
    std::set<uint64_t> recordings;
    uint64_t           lastRecording = 0;

    uint64_t beginRecording() {
        std::lock_guard<std::mutex> lock(submitMutex);
        recordings.insert(++lastRecording);
        return lastRecording;
    }
    /// An encoder or command buffer dropped without a submit. 0: none.
    void giveUpRecording(uint64_t id) {
        if (id == 0) return;
        {
            std::lock_guard<std::mutex> lock(submitMutex);
            recordings.erase(id);
        }
        if (swapChain) frameLock.release();
    }

    bool isDone(UINT64 value) const { return !fence || fence->GetCompletedValue() >= value; }
    // Uploads and downloads, on `queue`, ahead of the next submission.
    TransferQueue transfers;
    // uploadAsync(): on a copy queue, a discrete GPU's DMA engine; no queue
    // where there is none. What it wrote is used only once the CPU has seen
    // it done, so `queue` never waits for it.
    TransferQueue copyTransfers;
    using Readback = TransferQueue::Readback;
    bool isIdle() {
        {
            std::lock_guard<std::mutex> lock(submitMutex);
            if (!isDone(fenceValue)) return false;
        }
        return transfers.isIdle();
    }

    // Block the CPU until the GPU has finished all submitted work.
    // `function`: see WaitScope.
    void waitForGpu(const char* function) {
        // Not on `fence`: its values stand for submits (deferRelease()).
        copyTransfers.waitForAll(function);
        transfers.waitForAll(function);
        collectReleases();
    }

    // Deferred release of resources the GPU may still use. A Texture or
    // Buffer dropped right after the commands using it were submitted (or
    // while they're still being recorded) used to Release() its
    // ID3D12Resource at once, which the debug layer reports as CORRUPTION
    // ("referenced by GPU operations in-flight") and raises as an exception
    // when no debugger is attached. Metal and Vulkan keep such resources
    // alive until the GPU is done. Here the object waits until every command
    // buffer that was being recorded when it was dropped has been submitted
    // (or given up), and then until the fence reaches the last submit's
    // value; when nothing was being recorded, only the latter. Checked for
    // every new encoder, in processEvents() and in waitForGpu().
    // Uploads have a fence of their own, which it must reach too. Thread-safe: destructors can run on any thread.
    //
    // Small buffers created with their contents (createBuffer(size, usage,
    // data): the uniforms and lists an app makes for one frame) aren't
    // released but kept for the next such buffer (takeFreeBuffer()):
    // creating and destroying a committed resource costs the CPU 0.1-0.5 ms
    // each on some drivers.
    // Where a buffer lives (createBufferHandle()).
    enum class BufferMemory {
        upload,    // the CPU's memory, which the GPU only reads
        shared,    // the CPU's memory, which the GPU can also copy into
        gpu,       // the GPU's own memory
        storage,   // the same, for unordered access
        readback,
    };
    // The GPU has no memory of its own (integrated GPUs).
    bool sharedMemoryGpu = true;

    struct FreeBuffer {
        ID3D12Resource* resource = nullptr;
        void*           mapped   = nullptr;  // null: only the GPU sees it
        BufferMemory    memory   = BufferMemory::upload;
        UINT64          capacity = 0;        // its size, a bufferCapacity(); 0 = not kept
    };
    enum class SlotHeap { srv, sampler, rtvExtra, dsv };
    struct PendingRelease {
        uint64_t   recording = 0;            // the last one begun by then; 0: none was going on
        UINT64     fence    = 0;
        UINT64     transfer = 0;
        IUnknown*  object = nullptr;
        FreeBuffer buffer;                   // buffer.capacity != 0: kept instead of released
        SlotHeap          heap = SlotHeap::srv;
        std::vector<UINT> slots;             // descriptors, instead of an object
    };
    static constexpr UINT64 kMaxFreeBufferBytes = 32ull << 20;
    std::mutex                   releaseMutex;
    std::vector<PendingRelease>  pendingReleases;
    std::vector<FreeBuffer>      freeBuffers;
    UINT64                       freeBufferBytes = 0;

    // The resource size for a buffer that can be kept for reuse: a power of
    // two from 64 KB (a committed resource's own granularity) to 4 MB, or 0
    // for larger ones, which get a resource of their own size.
    static UINT64 bufferCapacity(UINT64 bytes) {
        UINT64 capacity = 64ull << 10;
        while (capacity < bytes) capacity *= 2;
        return capacity <= (4ull << 20) ? capacity : 0;
    }

    // A kept buffer of this capacity the GPU is done with (its contents are
    // the previous owner's), or an empty one.
    FreeBuffer takeFreeBuffer(UINT64 capacity, BufferMemory memory) {
        std::lock_guard<std::mutex> lock(releaseMutex);
        for (auto it = freeBuffers.rbegin(); it != freeBuffers.rend(); ++it) {
            if (it->capacity != capacity || it->memory != memory) continue;
            const FreeBuffer found = *it;
            freeBuffers.erase(std::next(it).base());
            freeBufferBytes -= found.capacity;
            return found;
        }
        return {};
    }

    void deferRelease(IUnknown* object, FreeBuffer buffer = {}) {
        if (!object) return;
        if (!fence) { object->Release(); return; }
        PendingRelease release;
        release.object = object;
        release.buffer = buffer;
        defer(std::move(release));
    }

    void deferSlots(SlotHeap heap, const std::vector<UINT>& slots) {
        if (slots.empty()) return;
        PendingRelease release;
        release.heap  = heap;
        release.slots = slots;
        defer(std::move(release));
    }

    void defer(PendingRelease release) {
        {
            std::lock_guard<std::mutex> lock(submitMutex);
            release.recording = recordings.empty() ? 0 : lastRecording;
            release.fence     = fenceValue;
        }
        {
            std::lock_guard<std::mutex> lock(transfers.mutex);
            release.transfer = transfers.serial();
        }
        std::lock_guard<std::mutex> lock(releaseMutex);
        pendingReleases.push_back(std::move(release));
    }

    void reuseSlots(SlotHeap heap, const std::vector<UINT>& slots) {
        switch (heap) {
            case SlotHeap::srv: {
                std::lock_guard<std::mutex> lock(srvMutex);
                srvFreeSlots.insert(slots.begin(), slots.end());
                break;
            }
            case SlotHeap::sampler: {
                std::lock_guard<std::mutex> lock(samplerMutex);
                samplerFreeSlots.insert(slots.begin(), slots.end());
                break;
            }
            case SlotHeap::rtvExtra: {
                std::lock_guard<std::mutex> lock(rtvExtraMutex);
                rtvExtraFreeSlots.insert(rtvExtraFreeSlots.end(), slots.begin(), slots.end());
                break;
            }
            case SlotHeap::dsv: {
                std::lock_guard<std::mutex> lock(dsvMutex);
                dsvFreeSlots.insert(dsvFreeSlots.end(), slots.begin(), slots.end());
                break;
            }
        }
    }

    // Releases (or keeps, see above) the deferred objects the GPU is done
    // with; all of them, and the kept buffers, when `everything`: at device
    // destruction, once the GPU is idle.
    void collectReleases(bool everything = false) {
        std::vector<IUnknown*> ready;
        uint64_t oldestRecording;
        UINT64   lastSubmit;
        {
            std::lock_guard<std::mutex> lock(submitMutex);
            // None now: one begun after this, and what is dropped during it,
            // isn't over for this call.
            oldestRecording = recordings.empty() ? lastRecording + 1 : *recordings.begin();
            lastSubmit      = fenceValue;
        }
        {
            std::lock_guard<std::mutex> lock(releaseMutex);
            const UINT64 done = everything || !fence ? UINT64_MAX : fence->GetCompletedValue();
            const UINT64 transfersDone = everything || !transfers.fence ? UINT64_MAX : transfers.fence->GetCompletedValue();
            auto keep = pendingReleases.begin();
            for (auto& entry : pendingReleases) {
                if (entry.recording != 0 && entry.recording < oldestRecording) {
                    entry.recording = 0;
                    entry.fence     = lastSubmit;
                }
                if (!everything && (entry.recording != 0 || entry.fence > done || entry.transfer > transfersDone)) {
                    if (&*keep != &entry) *keep = std::move(entry);
                    ++keep;
                    continue;
                }
                if (!entry.slots.empty()) { reuseSlots(entry.heap, entry.slots); continue; }
                if (entry.buffer.capacity != 0 && !everything &&
                    freeBufferBytes + entry.buffer.capacity <= kMaxFreeBufferBytes) {
                    freeBuffers.push_back(entry.buffer);
                    freeBufferBytes += entry.buffer.capacity;
                }
                else ready.push_back(entry.object);
            }
            pendingReleases.erase(keep, pendingReleases.end());
            if (everything) {
                for (auto& buffer : freeBuffers) ready.push_back(buffer.resource);
                freeBuffers.clear();
                freeBufferBytes = 0;
            }
        }
        for (IUnknown* object : ready) object->Release();
    }

    // Blocks the CPU until the device-global fence reaches `value`, one that
    // Device::submit() signaled. 0: never submitted. `function`: see WaitScope.
    void waitForFenceValue(UINT64 value, const char* function) {
        if (value == 0 || isDone(value)) return;
        detail::WaitScope wait(function);
        fence->SetEventOnCompletion(value, nullptr);  // null event: returns once it's signaled
    }

};

// -----------------------------------------------------------------------
// Resource handle structs  (stored as void* in public API objects)
// -----------------------------------------------------------------------

/// Releases `object` once the GPU can't use it.
inline void releaseLater(const detail::DeviceOwner<DeviceData>& owner, IUnknown* object) {
    if (!object) return;
    if (DeviceData* d = owner.get()) d->deferRelease(object);
    else object->Release();
}

struct BufferHandle {
    ID3D12Resource* resource  = nullptr;
    ID3D12Device*   device    = nullptr;
    ID3D12CommandQueue* queue = nullptr;  // for readback synchronization
    uint64_t        size      = 0;
    void*           mapped    = nullptr;  // persistently mapped upload-heap or readback-heap pointer
    DeviceData::BufferMemory memory = DeviceData::BufferMemory::upload;
    // Copies write it and other commands read it: their states are tracked
    // (BufferStates).
    bool            copiedInto = false;
    bool            isReadback = false;   // true if created as READBACK heap
    uint64_t        allocatedSize = 0;    // Actual GPU memory allocated (includes alignment)
    uint64_t        reuseCapacity = 0;    // DeviceData::bufferCapacity() if kept for reuse, else 0
    DeviceData*     deviceData = nullptr; // For metrics tracking on destruction
    // Readback heaps only (nothing but copies writes them): fenceValue of the
    // last submit that copied into it, so download() waits for that one.
    std::shared_ptr<std::atomic<UINT64>> lastCopy;
};

// A command buffer's GPU time, for getGPUExecutionTimeAsync(): set when
// createCommandEncoder() takes the command buffer's timestamps for reuse.
struct TimingResult {
    std::mutex mutex;
    bool       ready = false;
    uint64_t   ns    = 0;
};

struct TextureHandle {
    ID3D12Resource*     resource      = nullptr;
    ID3D12Device*       device        = nullptr;
    ID3D12CommandQueue* queue         = nullptr;
    DeviceData*         deviceData    = nullptr;
    PixelFormat     format        = PixelFormat::invalid;
    TextureType     dimension     = TextureType::tt2d;
    uint32_t        width         = 0;
    uint32_t        height        = 0;
    uint32_t        depthOrLayers = 1;
    uint32_t        mipLevels     = 1;
    uint32_t        sampleCount   = 1;
    TextureUsage    usage         = static_cast<TextureUsage>(0);
    uint64_t        allocatedSize = 0;  // Actual GPU memory allocated
    // Descriptor handles (filled by createView or createTexture for render targets)
    D3D12_CPU_DESCRIPTOR_HANDLE rtvHandle    = {};
    D3D12_CPU_DESCRIPTOR_HANDLE dsvHandle    = {};
    D3D12_CPU_DESCRIPTOR_HANDLE srvCpuHandle = {};  // pre-baked SRV for shader binding
    // rtvExtraHeap slot index backing rtvHandle above, so Texture::~Texture()
    // can free it via DeviceData::freeRtvExtraSlots() — sentinel (-1) means
    // this texture was never allocated a rtvExtraHeap slot (not a render
    // target, or a depth format using dsvHandle/dsvIndex instead).
    UINT rtvExtraIndex = static_cast<UINT>(-1);
    // dsvHeap slot index backing dsvHandle above, freed the same way via
    // DeviceData::freeDsvSlots() — sentinel (-1) means no DSV slot was
    // allocated (not a depth-format render target).
    UINT dsvIndex = static_cast<UINT>(-1);

    // Current resource state (initialized in Device::createTexture() to
    // whatever InitialResourceState was passed to CreateCommittedResource,
    // then updated as CommandEncoder::beginRenderPass()/RenderPassEncoder::
    // end() transition it between RENDER_TARGET (while written as a color
    // attachment) and PIXEL_SHADER_RESOURCE|NON_PIXEL_SHADER_RESOURCE (while
    // read as a shader resource) — a texture used as an offscreen render
    // target and then sampled (BackdropFilter blur, ClipRRect/ShaderMask
    // composites) needs an explicit barrier between those two uses; D3D12
    // has no implicit tracking the way Metal/Vulkan's runtimes do. Confirmed
    // via the D3D12 debug layer: "SetGraphicsRootDescriptorTable: Resource
    // state (RENDER_TARGET) ... is invalid for use as a
    // NON_PIXEL_SHADER_RESOURCE|PIXEL_SHADER_RESOURCE" without this.
    D3D12_RESOURCE_STATES currentState = D3D12_RESOURCE_STATE_COMMON;
    // TransferQueue's serial of the last upload(), for uploadAsync().
    UINT64                lastUpload = 0;

    // A Surface's swapchain back buffer (see SurfaceData), not a texture from
    // Device::createTexture(). It starts each frame in PRESENT (== COMMON);
    // beginRenderPass() moves it to RENDER_TARGET like any color attachment,
    // but RenderPassEncoder::end() leaves it there (it is never sampled), and
    // CommandEncoder::finish() returns it to PRESENT before the list closes.
    bool isSurfaceImage = false;

    // Owners: the Texture plus each TextureView made from it (Texture::
    // createView()). The handle's descriptors and resource are released when
    // the last one goes (releaseTextureHandle()), so a view keeps its texture
    // alive as on Metal: before, a view kept after its Texture was dropped
    // pointed at a freed handle and at descriptor slots reused by other
    // textures. Surface back buffers aren't heap-owned and aren't counted.
    // A plain int updated through std::atomic_ref, so the struct stays
    // assignable (surface.cpp resets its back buffer handles by assignment).
    int refs = 1;
};

inline void retainTextureHandle(TextureHandle* h) {
    if (h) std::atomic_ref<int>(h->refs).fetch_add(1);
}

// Drops one reference to `h`; the last one frees its descriptor slots, defers
// the resource's release until the GPU is done with it, and deletes `h`.
inline void releaseTextureHandle(TextureHandle* h) {
    if (!h || std::atomic_ref<int>(h->refs).fetch_sub(1) != 1) return;
    if (h->deviceData) {
        h->deviceData->textureCount--;
        h->deviceData->textureBytes.fetch_sub(h->allocatedSize);
        if (h->rtvExtraIndex != static_cast<UINT>(-1))
            h->deviceData->freeRtvExtraSlots({ h->rtvExtraIndex });
        if (h->dsvIndex != static_cast<UINT>(-1))
            h->deviceData->freeDsvSlots({ h->dsvIndex });
    }
    // Released once the GPU can no longer be using it (DeviceData::deferRelease()).
    if (h->resource) {
        if (h->deviceData) h->deviceData->deferRelease(h->resource);
        else h->resource->Release();
    }
    delete h;
}

enum class ViewType { SRV, UAV, RTV, DSV };

struct TextureViewHandle {
    D3D12_CPU_DESCRIPTOR_HANDLE cpuHandle = {};
    D3D12_GPU_DESCRIPTOR_HANDLE gpuHandle = {};
    DXGI_FORMAT                 format    = DXGI_FORMAT_UNKNOWN;
    ViewType                    viewType  = ViewType::SRV;

    // Back-reference to the owning TextureHandle, used by beginRenderPass()/
    // RenderPassEncoder::end() to read/update TextureHandle::currentState
    // and insert resource-state barriers. Left null for views that don't
    // wrap a Device::createTexture()-created texture — e.g. the swapchain's
    // own backbuffer view from getSwapchainTextureView(), which manages its
    // PRESENT<->RENDER_TARGET transition separately and must NOT be
    // transitioned to a shader-resource state.
    TextureHandle* sourceHandle = nullptr;
    // Whether this view holds a reference to sourceHandle (TextureHandle::refs).
    bool holdsSourceRef = false;

    // rtvExtraHeap slot backing cpuHandle, for views onto a non-default
    // (non-zero mip/array) render-target subresource — see Texture::
    // createView()'s RTV branch. Sentinel (-1) means cpuHandle either isn't
    // an RTV at all, or is TextureHandle::rtvHandle's shared default-view
    // slot (owned/freed by the source Texture instead). An independent
    // copy of the owning DeviceData* is kept (not read back through
    // sourceHandle) for the same reason TextureHandle::deviceData is kept
    // independently on the Vulkan backend's equivalent handle: this view's
    // lifetime is not tied to its source Texture's, which may already be
    // destroyed by the time ~TextureView() needs to free this slot.
    UINT        rtvExtraIndex = static_cast<UINT>(-1);
    DeviceData* deviceData    = nullptr;
};

struct ShaderModuleHandle {
    std::vector<uint8_t> bytecode;
};

// Per bind group index (PipelineLayoutDescriptor::bindGroupLayouts' order):
// its root parameters, [resource table, sampler table], -1 where the group
// has none (createUniversalRootSignature()). setBindGroup(index) binds through
// this, so `index` is the bind group index as on Vulkan/Metal/WebGPU, not a
// root parameter index: a group with samplers takes two root parameters,
// which used to shift every later group's literal index.
using BindGroupRootParams = std::vector<std::array<int, 2>>;

// The root parameters of bind group `index`. Without a pipeline layout (or
// past its groups), the old literal mapping: resources at `index`, samplers
// at `index + 1`.
inline std::array<int, 2> rootParamsFor(const BindGroupRootParams& params, uint32_t index) {
    if (index < params.size()) return params[index];
    return { static_cast<int>(index), static_cast<int>(index) + 1 };
}

struct RenderPipelineHandle {
    detail::DeviceOwner<DeviceData> owner;
    ID3D12PipelineState*     pso           = nullptr;
    ID3D12RootSignature*     rootSignature = nullptr;
    BindGroupRootParams      groupParams;   // from the pipeline layout
    D3D12_PRIMITIVE_TOPOLOGY topology      = D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST;
    std::vector<UINT>        vertexStrides; // arrayStride per buffer slot
};

struct ComputePipelineHandle {
    detail::DeviceOwner<DeviceData> owner;
    ID3D12PipelineState*  pso           = nullptr;
    ID3D12RootSignature*  rootSignature = nullptr;
    BindGroupRootParams   groupParams;   // from the pipeline layout
};

struct BindGroupLayoutHandle {
    std::vector<D3D12_DESCRIPTOR_RANGE1> ranges;
    uint32_t                             numDescriptors = 0;
};

class Texture;
class Buffer;

struct BindGroupHandle {
    D3D12_GPU_DESCRIPTOR_HANDLE gpuHandle     = {};
    D3D12_GPU_DESCRIPTOR_HANDLE samplerHandle = {};

    // srvHeap slot indices this bind group's non-sampler entries consumed
    // (CBV/SRV/AS) — freed (deferred, DeviceData::deferSlots()) in
    // BindGroup::~BindGroup(). See DeviceData::srvFreeSlots' doc
    // comment for why this can't be immediate.
    std::vector<UINT> srvSlotIndices;
    // samplerHeap slot indices this bind group's sampler entries consumed —
    // see allocSamplerIndexRange()'s doc comment. Freed the same way as
    // srvSlotIndices.
    std::vector<UINT> samplerSlotIndices;
    // The shared sampler table this bind group uses (its samplers' ids, in
    // entry order; DeviceData::samplerTables), released in ~BindGroup().
    // Empty when the group has no samplers.
    std::vector<uint64_t> samplerKey;
    DeviceData*        deviceData = nullptr;
    // The textures this bind group reads (not owned): RenderPassEncoder::
    // setBindGroup() moves any still in RENDER_TARGET or DEPTH_WRITE (e.g.
    // a render target sampled before anything rendered into it) to a
    // shader-readable state. See TextureHandle::currentState.
    std::vector<std::weak_ptr<Texture>> textures;
    // The writable storage buffers this group binds (raw UAVs): a compute
    // pass using it returns them to COMMON when it ends (ComputePassEncoder::
    // end()), so a later copy or read in the same command list sees a valid
    // state. Not owned.
    std::vector<std::weak_ptr<Buffer>> writableBuffers;
    // The textures it binds as UAVs (storage textures; not owned): a compute
    // pass moves them to UNORDERED_ACCESS and back to COMMON when it ends.
    std::vector<std::weak_ptr<Texture>> storageTextures;
};

struct PipelineLayoutHandle {
    detail::DeviceOwner<DeviceData> owner;
    ID3D12RootSignature* rootSignature = nullptr;
    uint64_t             rootHash      = 0;   // of its serialized root signature: part of a kept pipeline's name
    BindGroupRootParams  groupParams;   // see BindGroupRootParams
};

struct SamplerHandle {
    // Canonical descriptor in samplerStagingHeap — copied into a
    // per-BindGroup contiguous run of the shader-visible samplerHeap by
    // createBindGroup(). See samplerStagingHeap's doc comment.
    D3D12_CPU_DESCRIPTOR_HANDLE cpuHandle = {};
    // Unique for the device's lifetime (never reused, unlike cpuHandle's
    // slot): identifies this sampler in DeviceData::samplerTables' keys.
    uint64_t id = 0;
};

struct QuerySetHandle {
    detail::DeviceOwner<DeviceData> owner;
    ID3D12QueryHeap* queryHeap    = nullptr;
    ID3D12Resource*  resultBuffer = nullptr;
    ID3D12Device*    device       = nullptr;
    uint32_t         count        = 0;
    D3D12_QUERY_TYPE queryType    = D3D12_QUERY_TYPE_TIMESTAMP;
};

struct AccelerationStructureHandle {
    detail::DeviceOwner<DeviceData> owner;
    ID3D12Resource* resource          = nullptr;
    ID3D12Device*   device            = nullptr;
    UINT64          gpuVA             = 0;
    UINT64          buildScratchSize  = 0;
    UINT64          updateScratchSize = 0;
    // Built with allowCompaction: each build emits the compacted size into
    // `postbuildInfo` (UAV, default heap) and copies it to `postbuildReadback`
    // (readback heap, mapped at `postbuildMapped`; zeroed when the build is
    // recorded, so 0 means "not known yet").
    ID3D12Resource* postbuildInfo     = nullptr;
    ID3D12Resource* postbuildReadback = nullptr;
    UINT64*         postbuildMapped   = nullptr;
    // Created by Device::createCompactedAccelerationStructure(): copies into it compact.
    bool            compacted         = false;
};

struct RayTracingPipelineHandle {
    detail::DeviceOwner<DeviceData> owner;
    ID3D12StateObject*           stateObject   = nullptr;
    ID3D12StateObjectProperties* soProps       = nullptr;
    ID3D12Device*                device        = nullptr;
    ID3D12RootSignature*         rootSignature = nullptr;
    ID3D12Resource*              rayGenTable   = nullptr;
    ID3D12Resource*              missTable     = nullptr;
    ID3D12Resource*              hitGroupTable = nullptr;
    D3D12_DISPATCH_RAYS_DESC     dispatchDesc  = {};
    BindGroupRootParams          groupParams;   // from the pipeline layout
};

struct RayTracingPassEncoderHandle {
    ID3D12GraphicsCommandList4* cmdList4      = nullptr;
    DeviceData*                 deviceData    = nullptr;
    D3D12_DISPATCH_RAYS_DESC    dispatchDesc  = {};
    BindGroupRootParams         groupParams;   // the current pipeline's
};

// The read states buffers were promoted to in a command list. A buffer starts
// each list in COMMON and is promoted by its first use; reads add up, but a
// copy into it after a read (or a read after a copy) needs a barrier.
struct BufferStates {
    std::vector<std::pair<ID3D12Resource*, D3D12_RESOURCE_STATES>> reads;

    void read(const BufferHandle* b, D3D12_RESOURCE_STATES state) {
        if (!b->copiedInto) return;
        for (auto& r : reads) if (r.first == b->resource) { r.second |= state; return; }
        reads.push_back({b->resource, state});
    }
    static void barrier(ID3D12GraphicsCommandList* list, ID3D12Resource* resource, D3D12_RESOURCE_STATES before) {
        D3D12_RESOURCE_BARRIER b = {};
        b.Type                   = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
        b.Transition.pResource   = resource;
        b.Transition.StateBefore = before;
        b.Transition.StateAfter  = D3D12_RESOURCE_STATE_COMMON;
        b.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
        list->ResourceBarrier(1, &b);
    }
    /// Around a copy: `b` is in COMMON before it, and again after it.
    void beforeCopy(ID3D12GraphicsCommandList* list, const BufferHandle* b) {
        for (auto it = reads.begin(); it != reads.end(); ++it) {
            if (it->first != b->resource) continue;
            barrier(list, b->resource, it->second);
            reads.erase(it);
            return;
        }
    }
    void afterCopy(ID3D12GraphicsCommandList* list, const BufferHandle* b, D3D12_RESOURCE_STATES state) {
        using Memory = DeviceData::BufferMemory;
        // Upload and readback heaps stay in their state.
        if (b->memory != Memory::upload && b->memory != Memory::readback) barrier(list, b->resource, state);
    }
};

struct CommandEncoderHandle {
    ID3D12CommandAllocator*    allocator         = nullptr;
    ID3D12GraphicsCommandList* cmdList           = nullptr;
    DeviceData*                deviceData        = nullptr;
    std::vector<ID3D12Resource*> stagingResources; // freed after GPU completes (via CommandBuffer)
    // Surface back buffers used as color attachments in this encoder; finish()
    // transitions them back to PRESENT (see TextureHandle::isSurfaceImage).
    std::vector<TextureHandle*> surfaceImages;
    std::vector<std::shared_ptr<std::atomic<UINT64>>> copiedInto;  // BufferHandle::lastCopy
    std::shared_ptr<BufferStates> bufferStates = std::make_shared<BufferStates>();
    uint64_t                   recording = 0;  // DeviceData::beginRecording()
    
    // GPU timestamp query resources
    ID3D12QueryHeap*           timestampQueryHeap = nullptr;
    ID3D12Resource*            timestampReadbackBuffer = nullptr;
    double                     timestampFrequency = 0.0;
};

struct RenderPassEncoderHandle {
    ID3D12GraphicsCommandList* cmdList    = nullptr;
    DeviceData*                deviceData = nullptr;
    std::shared_ptr<BufferStates> bufferStates;  // the command encoder's
    BindGroupRootParams        groupParams;   // the current pipeline's
    // Index buffer state for drawIndexed
    D3D12_INDEX_BUFFER_VIEW    ibv        = {};
    bool                       hasIBV     = false;
    D3D12_PRIMITIVE_TOPOLOGY   topology   = D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST;
    // Vertex strides per slot — copied from the pipeline on setPipeline()
    std::vector<UINT>          vertexStrides;
    // Whether setPipeline() has run SetGraphicsRootSignature() on cmdList yet.
    // SetGraphicsRootDescriptorTable() is undefined behavior (observed as an
    // access violation, not a clean validation error) if no root signature has
    // ever been set on the command list -- callers that call setBindGroup()
    // before setPipeline() (or a pass with no pipeline at all) must no-op
    // instead of issuing the call.
    bool                       hasRootSignature = false;
    // Occlusion query state (populated from BeginRenderPassDescriptor::occlusionQuerySet)
    ID3D12QueryHeap*           queryHeap        = nullptr;
    D3D12_QUERY_TYPE           queryType        = D3D12_QUERY_TYPE_OCCLUSION;
    uint32_t                   activeQueryIndex = 0;
    // Color-attachment textures transitioned to RENDER_TARGET by
    // beginRenderPass() (only those with a non-null TextureViewHandle::
    // sourceHandle — i.e. not the swapchain backbuffer) — transitioned to a
    // shader-readable state in end(). See TextureHandle::currentState's doc
    // comment.
    std::vector<TextureHandle*> colorAttachmentTextures;
    // The depth attachment when it can also be sampled (it has an SRV):
    // end() moves it from DEPTH_WRITE to a shader-readable state, like
    // colorAttachmentTextures. Null otherwise (it stays DEPTH_WRITE).
    TextureHandle* sampledDepthTexture = nullptr;

    // MSAA resolve targets for this pass's color attachments, populated by
    // beginRenderPass() whenever ColorAttachment::resolveTarget is set.
    // msaaSource is also present in colorAttachmentTextures above (it still
    // needs the RENDER_TARGET transition at pass-begin), but end() handles
    // its end-of-pass transition separately here via the RESOLVE_SOURCE/
    // RESOLVE_DEST states ResolveSubresource requires, rather than
    // colorAttachmentTextures' generic RENDER_TARGET->PIXEL_SHADER_RESOURCE
    // path — mirrors the Vulkan backend's resolveImage/resolveTextureHandle
    // handling in RenderPassEncoder::end() (see commit 2d5732c).
    struct ResolveTarget {
        TextureHandle* msaaSource;
        TextureHandle* resolveDest;
        DXGI_FORMAT    format;
    };
    std::vector<ResolveTarget> resolveTargets;
};

struct ComputePassEncoderHandle {
    ID3D12GraphicsCommandList* cmdList     = nullptr;
    DeviceData*                deviceData  = nullptr;
    std::shared_ptr<BufferStates> bufferStates;  // the command encoder's
    // Writable storage buffers bound in this pass (BindGroupHandle::
    // writableBuffers): end() returns them from UNORDERED_ACCESS to COMMON.
    std::vector<ID3D12Resource*> writtenBuffers;
    // Storage textures moved to UNORDERED_ACCESS by setBindGroup(); end()
    // returns them to COMMON (TextureHandle::currentState).
    std::vector<std::shared_ptr<Texture>> storageTextures;
    BindGroupRootParams        groupParams;   // the current pipeline's
};

struct CommandBufferHandle {
    ID3D12GraphicsCommandList* cmdList           = nullptr;
    ID3D12CommandAllocator*    allocator         = nullptr;
    DeviceData*                deviceData        = nullptr;
    std::vector<ID3D12Resource*> stagingResources; // upload-heap buffers kept alive until GPU completes
    // Surfaces to Present() right after this command list executes
    // (Surface::schedulePresent()). Holding the SurfaceData keeps its
    // swapchain alive until the GPU is done with this command buffer, so a
    // window closed between schedulePresent() and the GPU finishing is safe.
    std::vector<std::shared_ptr<SurfaceData>> surfacePresents;
    std::vector<std::shared_ptr<std::atomic<UINT64>>> copiedInto;
    uint64_t                   recording = 0;          // 0 once submitted
    UINT64                     serial = 0;             // DeviceData::fenceValue of its submit
    std::shared_ptr<TimingResult> timing = std::make_shared<TimingResult>();
    
    // GPU timing data
    ID3D12QueryHeap*           timestampQueryHeap = nullptr;
    ID3D12Resource*            timestampReadbackBuffer = nullptr;
    uint64_t                   gpuStartTimestamp = 0;
    uint64_t                   gpuEndTimestamp = 0;
    bool                       hasTimingData = false;
    double                     timestampFrequency = 0.0;  // Ticks per second
};

// -----------------------------------------------------------------------
// Per-Surface state (Surface API: one swapchain per HWND, shared queue)
// -----------------------------------------------------------------------
/**
 * One `IDXGISwapChain3` (flip model) per window, created on the device's
 * single direct queue, plus its own back buffers and RTV heap. Completely
 * independent from the device's legacy implicit swapchain
 * (DeviceData::swapChain from createDefaultDevice(hwnd)), which is untouched.
 *
 * Per frame:
 *   acquireNextTexture(): resizes the buffers if the requested size changed,
 *     waits for its turn to queue a frame (FrameLatency), then returns a
 *     view on GetCurrentBackBufferIndex(). No wait for the GPU: the queue is
 *     in order, so commands that render into a back buffer always
 *     run after the Present() that last showed it.
 *   beginRenderPass(): PRESENT -> RENDER_TARGET (TextureHandle::currentState).
 *   CommandEncoder::finish(): RENDER_TARGET -> PRESENT.
 *   schedulePresent(cmd): moves the acquisition into
 *     CommandBufferHandle::surfacePresents.
 *   Device::submit(cmd): ExecuteCommandLists, then Present() each surface.
 *
 * An abandoned acquisition (no schedulePresent()) is simply returned again
 * by the next acquireNextTexture(): the back buffer index only advances on
 * Present().
 *
 * Threading: one thread drives a surface. `mutex` guards it against the
 * submitting thread and destruction. Several threads may each drive a surface
 * of their own at the same time.
 */
struct SurfaceData {
    static constexpr UINT kBufferCount = 2;

    DeviceData*      deviceData = nullptr;
    HWND             hwnd       = nullptr;
    IDXGISwapChain3* swapChain  = nullptr;
    ID3D12DescriptorHeap* rtvHeap = nullptr;
    FrameLatency     frameLatency;
    UINT             rtvDescSize = 0;
    ID3D12Resource*  buffers[kBufferCount] = {};
    TextureHandle    bufferHandles[kBufferCount];  // state tracking per back buffer
    UINT             width  = 0;
    UINT             height = 0;
    // Size asked for by createSurface()/resize(); 0 = follow the client rect.
    UINT             requestedWidth  = 0;
    UINT             requestedHeight = 0;

    bool             acquired      = false;
    UINT             acquiredIndex = 0;
    std::shared_ptr<TextureView> acquiredView;

    // Device fence value of the last submit that presented this surface.
    UINT64           lastSubmitFence = 0;
    bool             occluded        = false;  // last Present() said DXGI_STATUS_OCCLUDED

    std::mutex       mutex;

    bool createBuffers();   // GetBuffer + RTVs for the current swapchain
    void releaseBuffers();
    ~SurfaceData();
};

// Device::submit(): Present()s every surface scheduled on `cb`, after its
// command list has been executed. Defined in surface.cpp.
void presentSurfaces(CommandBufferHandle* cb, UINT64 submitFenceValue);

/**
 * @brief Per-Fence DirectX 12 state.
 *
 * Each fence owns its own ID3D12Fence so that multiple fences
 * can be waited on independently (required for frame-in-flight rings).
 */
struct DirectXFenceData {
    ID3D12Fence* fence      = nullptr;
    UINT64       value      = 0;
    DeviceData*  deviceData = nullptr;
    // Non-owning; the device outlives every fence created from it. Needed by
    // didFail()/failureReason() to call ID3D12Device::GetDeviceRemovedReason().
    ID3D12Device* device    = nullptr;
};

} // namespace systems::leal::campello_gpu

// -----------------------------------------------------------------------
// Format helpers (shared across all directx translation units)
// -----------------------------------------------------------------------

inline DXGI_FORMAT toDXGIFormat(systems::leal::campello_gpu::PixelFormat f) {
    using namespace systems::leal::campello_gpu;
    switch (f) {
        case PixelFormat::r8unorm:               return DXGI_FORMAT_R8_UNORM;
        case PixelFormat::r8snorm:               return DXGI_FORMAT_R8_SNORM;
        case PixelFormat::r8uint:                return DXGI_FORMAT_R8_UINT;
        case PixelFormat::r8sint:                return DXGI_FORMAT_R8_SINT;
        case PixelFormat::r16unorm:              return DXGI_FORMAT_R16_UNORM;
        case PixelFormat::r16snorm:              return DXGI_FORMAT_R16_SNORM;
        case PixelFormat::r16uint:               return DXGI_FORMAT_R16_UINT;
        case PixelFormat::r16sint:               return DXGI_FORMAT_R16_SINT;
        case PixelFormat::r16float:              return DXGI_FORMAT_R16_FLOAT;
        case PixelFormat::rg8unorm:              return DXGI_FORMAT_R8G8_UNORM;
        case PixelFormat::rg8snorm:              return DXGI_FORMAT_R8G8_SNORM;
        case PixelFormat::rg8uint:               return DXGI_FORMAT_R8G8_UINT;
        case PixelFormat::rg8sint:               return DXGI_FORMAT_R8G8_SINT;
        case PixelFormat::r32uint:               return DXGI_FORMAT_R32_UINT;
        case PixelFormat::r32sint:               return DXGI_FORMAT_R32_SINT;
        case PixelFormat::r32float:              return DXGI_FORMAT_R32_FLOAT;
        case PixelFormat::rg16unorm:             return DXGI_FORMAT_R16G16_UNORM;
        case PixelFormat::rg16snorm:             return DXGI_FORMAT_R16G16_SNORM;
        case PixelFormat::rg16uint:              return DXGI_FORMAT_R16G16_UINT;
        case PixelFormat::rg16sint:              return DXGI_FORMAT_R16G16_SINT;
        case PixelFormat::rg16float:             return DXGI_FORMAT_R16G16_FLOAT;
        case PixelFormat::rgba8unorm:            return DXGI_FORMAT_R8G8B8A8_UNORM;
        case PixelFormat::rgba8unorm_srgb:       return DXGI_FORMAT_R8G8B8A8_UNORM_SRGB;
        case PixelFormat::rgba8snorm:            return DXGI_FORMAT_R8G8B8A8_SNORM;
        case PixelFormat::rgba8uint:             return DXGI_FORMAT_R8G8B8A8_UINT;
        case PixelFormat::rgba8sint:             return DXGI_FORMAT_R8G8B8A8_SINT;
        case PixelFormat::bgra8unorm:            return DXGI_FORMAT_B8G8R8A8_UNORM;
        case PixelFormat::bgra8unorm_srgb:       return DXGI_FORMAT_B8G8R8A8_UNORM_SRGB;
        case PixelFormat::rgb10a2uint:           return DXGI_FORMAT_R10G10B10A2_UINT;
        case PixelFormat::rgb10a2unorm:          return DXGI_FORMAT_R10G10B10A2_UNORM;
        case PixelFormat::rg11b10ufloat:         return DXGI_FORMAT_R11G11B10_FLOAT;
        case PixelFormat::rgb9e5ufloat:          return DXGI_FORMAT_R9G9B9E5_SHAREDEXP;
        case PixelFormat::rg32uint:              return DXGI_FORMAT_R32G32_UINT;
        case PixelFormat::rg32sint:              return DXGI_FORMAT_R32G32_SINT;
        case PixelFormat::rg32float:             return DXGI_FORMAT_R32G32_FLOAT;
        case PixelFormat::rgba16unorm:           return DXGI_FORMAT_R16G16B16A16_UNORM;
        case PixelFormat::rgba16snorm:           return DXGI_FORMAT_R16G16B16A16_SNORM;
        case PixelFormat::rgba16uint:            return DXGI_FORMAT_R16G16B16A16_UINT;
        case PixelFormat::rgba16sint:            return DXGI_FORMAT_R16G16B16A16_SINT;
        case PixelFormat::rgba16float:           return DXGI_FORMAT_R16G16B16A16_FLOAT;
        case PixelFormat::rgba32uint:            return DXGI_FORMAT_R32G32B32A32_UINT;
        case PixelFormat::rgba32sint:            return DXGI_FORMAT_R32G32B32A32_SINT;
        case PixelFormat::rgba32float:           return DXGI_FORMAT_R32G32B32A32_FLOAT;
        case PixelFormat::stencil8:              return DXGI_FORMAT_D24_UNORM_S8_UINT;
        case PixelFormat::depth16unorm:          return DXGI_FORMAT_D16_UNORM;
        case PixelFormat::depth24plus_stencil8:  return DXGI_FORMAT_D24_UNORM_S8_UINT;
        case PixelFormat::depth32float:          return DXGI_FORMAT_D32_FLOAT;
        case PixelFormat::depth32float_stencil8: return DXGI_FORMAT_D32_FLOAT_S8X24_UINT;
        case PixelFormat::bc1_rgba_unorm:        return DXGI_FORMAT_BC1_UNORM;
        case PixelFormat::bc1_rgba_unorm_srgb:   return DXGI_FORMAT_BC1_UNORM_SRGB;
        case PixelFormat::bc2_rgba_unorm:        return DXGI_FORMAT_BC2_UNORM;
        case PixelFormat::bc2_rgba_unorm_srgb:   return DXGI_FORMAT_BC2_UNORM_SRGB;
        case PixelFormat::bc3_rgba_unorm:        return DXGI_FORMAT_BC3_UNORM;
        case PixelFormat::bc3_rgba_unorm_srgb:   return DXGI_FORMAT_BC3_UNORM_SRGB;
        case PixelFormat::bc4_r_unorm:           return DXGI_FORMAT_BC4_UNORM;
        case PixelFormat::bc4_r_snorm:           return DXGI_FORMAT_BC4_SNORM;
        case PixelFormat::bc5_rg_unorm:          return DXGI_FORMAT_BC5_UNORM;
        case PixelFormat::bc5_rg_snorm:          return DXGI_FORMAT_BC5_SNORM;
        case PixelFormat::bc6h_rgb_ufloat:       return DXGI_FORMAT_BC6H_UF16;
        case PixelFormat::bc6h_rgb_float:        return DXGI_FORMAT_BC6H_SF16;
        case PixelFormat::bc7_rgba_unorm:        return DXGI_FORMAT_BC7_UNORM;
        case PixelFormat::bc7_rgba_unorm_srgb:   return DXGI_FORMAT_BC7_UNORM_SRGB;
        default:                                 return DXGI_FORMAT_UNKNOWN;
    }
}

// Depth textures that are also sampled (TextureUsage::textureBinding) are
// created typeless, so one resource has a depth-stencil view (the D format)
// and a shader resource view of its depth plane (the R format).
inline DXGI_FORMAT depthTypelessFormat(systems::leal::campello_gpu::PixelFormat f) {
    using namespace systems::leal::campello_gpu;
    switch (f) {
        case PixelFormat::depth16unorm:          return DXGI_FORMAT_R16_TYPELESS;
        case PixelFormat::depth24plus_stencil8:  return DXGI_FORMAT_R24G8_TYPELESS;
        case PixelFormat::depth32float:          return DXGI_FORMAT_R32_TYPELESS;
        case PixelFormat::depth32float_stencil8: return DXGI_FORMAT_R32G8X24_TYPELESS;
        default:                                 return DXGI_FORMAT_UNKNOWN;
    }
}

inline DXGI_FORMAT depthSrvFormat(systems::leal::campello_gpu::PixelFormat f) {
    using namespace systems::leal::campello_gpu;
    switch (f) {
        case PixelFormat::depth16unorm:          return DXGI_FORMAT_R16_UNORM;
        case PixelFormat::depth24plus_stencil8:  return DXGI_FORMAT_R24_UNORM_X8_TYPELESS;
        case PixelFormat::depth32float:          return DXGI_FORMAT_R32_FLOAT;
        case PixelFormat::depth32float_stencil8: return DXGI_FORMAT_R32_FLOAT_X8X24_TYPELESS;
        default:                                 return DXGI_FORMAT_UNKNOWN;
    }
}

inline bool isDepthFormat(systems::leal::campello_gpu::PixelFormat f) {
    using namespace systems::leal::campello_gpu;
    switch (f) {
        case PixelFormat::depth16unorm:
        case PixelFormat::depth32float:
        case PixelFormat::depth24plus_stencil8:
        case PixelFormat::depth32float_stencil8:
        case PixelFormat::stencil8:
            return true;
        default:
            return false;
    }
}
