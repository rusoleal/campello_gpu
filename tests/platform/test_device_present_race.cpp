// Regression test for the pendingPresentDrawable data race fixed alongside
// this file -- see MetalDeviceData::pendingPresentDrawable's doc comment in
// src/metal/common.hpp for the full explanation.
//
// Device::scheduleNextPresent() is called concurrently in production from
// two different threads: the UI thread (drawInMTKView:'s "buildFrame
// skipped" path calls scheduleNextPresent(nullptr) to avoid a dangling
// pointer) and the raster thread (a real per-frame drawable, followed by
// Device::submit() which consumes it). Without synchronization, the two
// threads' unsynchronized read-release-retain-store sequences on the same
// raw pointer can double-release the same drawable.
//
// This test exercises both code paths concurrently at a high iteration
// count. A plain run may pass even with the bug present -- races are
// timing-dependent, not guaranteed to manifest as a crash on any given
// run -- so the reliable way to evaluate this test is under
// ThreadSanitizer (-fsanitize=thread / the TSAN build type), which performs
// deterministic happens-before analysis and flags the unsynchronized
// access directly, independent of whether it happens to crash this run.
#if defined(__APPLE__)

#include <gtest/gtest.h>
#include <campello_gpu/device.hpp>

// Internal metal-cpp headers (not part of the public inc/campello_gpu API)
// -- needed to obtain real, retainable/releasable CAMetalDrawable objects
// via an off-screen CAMetalLayer, exactly like MTKView hands to
// scheduleNextPresent() in production. Safe to include here without
// defining MTL_PRIVATE_IMPLEMENTATION/CA_PRIVATE_IMPLEMENTATION: those
// symbols are defined exactly once, in src/metal/context.cpp, and this
// test links against campello_gpu which already contains that definition.
#include "../../src/metal/Metal.hpp"
#include "../../src/metal/common.hpp"

#include <atomic>
#include <thread>

using namespace systems::leal::campello_gpu;

TEST(Device, ScheduleNextPresentConcurrentWithNullClearDoesNotRace) {
    auto device = Device::createDefaultDevice(nullptr);
    if (!device) {
        GTEST_SKIP() << "createDefaultDevice not available on this platform";
    }

    // Off-screen CAMetalLayer -- no window/view needed, just a source of
    // real CAMetalDrawable objects with genuine Objective-C retain/release
    // semantics, matching what run_app.mm hands to scheduleNextPresent().
    MetalAutoreleasePool setupPool;
    auto *layer = CA::MetalLayer::layer();
    ASSERT_NE(layer, nullptr);
    layer->setDevice(MTL::CreateSystemDefaultDevice());
    layer->setPixelFormat(MTL::PixelFormatBGRA8Unorm);
    layer->setDrawableSize(CGSizeMake(4, 4));

    constexpr int kIterations = 2000;
    std::atomic<bool> setupFailed{false};

    // "UI thread" stand-in: mimics drawInMTKView:'s skipped-frame path.
    std::thread uiThread([&] {
        for (int i = 0; i < kIterations; ++i) {
            device->scheduleNextPresent(nullptr);
        }
    });

    // "Raster thread" stand-in: mimics Renderer::rasterFrame(), which
    // schedules a real drawable then submits a command buffer that
    // consumes it via Device::submit()'s presentDrawable/commit.
    std::thread rasterThread([&] {
        for (int i = 0; i < kIterations; ++i) {
            MetalAutoreleasePool framePool;
            auto *drawable = layer->nextDrawable();
            if (!drawable) continue;
            device->scheduleNextPresent(static_cast<void *>(drawable));

            auto encoder = device->createCommandEncoder();
            if (!encoder) { setupFailed = true; return; }
            auto cmdBuffer = encoder->finish();
            if (!cmdBuffer) { setupFailed = true; return; }
            device->submit(cmdBuffer);
        }
    });

    uiThread.join();
    rasterThread.join();

    EXPECT_FALSE(setupFailed)
        << "command buffer/encoder creation failed mid-race";
}


// TEMPORARY probe: Metal alone, without campello_gpu.
#include <atomic>
#include <mutex>
#include <thread>
#include <vector>
#include <campello_gpu/texture_view.hpp>
#include <campello_gpu/descriptors/begin_render_pass_descriptor.hpp>
enum { kView = 1, kBlit = 2, kSize = 4, kHandler = 8, kLock = 16, kLockAll = 32 };
static void metalOnly(const char* name, int threads, int with) {
    auto* device = MTL::CreateSystemDefaultDevice();
    auto* queue  = device->newCommandQueue(4096);
    std::atomic<int> noTexture{0}, noView{0}, noCommands{0}, failed{0}, wrong{0}, noBuffer{0}, first{999};
    std::mutex mutex, all;
    std::string error;
    std::vector<std::thread> workers;
    for (int t = 0; t < threads; ++t) workers.emplace_back([&] {
        for (int i = 0; i < 180 / threads; ++i) {
            std::unique_lock<std::mutex> whole(all, std::defer_lock);
            if (with & kLockAll) whole.lock();
            auto* pool = NS::AutoreleasePool::alloc()->init();
            auto* d = MTL::TextureDescriptor::alloc()->init();
            d->setTextureType(MTL::TextureType2D); d->setPixelFormat(MTL::PixelFormatRGBA8Unorm);
            d->setWidth(64); d->setHeight(64); d->setStorageMode(MTL::StorageModePrivate); d->setUsage(MTL::TextureUsageRenderTarget);
            MTL::Texture *texture, *view = nullptr;
            if (with & kLock) { std::lock_guard<std::mutex> l(mutex); texture = device->newTexture(d); } else texture = device->newTexture(d);
            d->release();
            if (!texture) { ++noTexture; int f = first; if (i < f) first = i; pool->release(); continue; }
            if (with & kSize) (void)texture->allocatedSize();
            if (with & kView) { view = texture->newTextureView(MTL::PixelFormatRGBA8Unorm, MTL::TextureType2D, NS::Range::Make(0, 1), NS::Range::Make(0, 1)); if (!view) ++noView; }
            auto* c = queue->commandBuffer();
            auto* p = MTL::RenderPassDescriptor::alloc()->init();
            p->colorAttachments()->object(0)->setTexture(view ? view : texture);
            p->colorAttachments()->object(0)->setLoadAction(MTL::LoadActionClear);
            p->colorAttachments()->object(0)->setClearColor(MTL::ClearColor::Make(1, 0, 0, 1));
            p->colorAttachments()->object(0)->setStoreAction(MTL::StoreActionStore);
            auto* e = c ? c->renderCommandEncoder(p) : nullptr;
            p->release();
            if (!e) ++noCommands;
            else {
                e->endEncoding();
                c->retain();
                if (with & kHandler) c->addCompletedHandler([](MTL::CommandBuffer*) {});
                c->commit();
                if (i % 10 == 9) {
                    if (with & kBlit) {
                        auto* b = device->newBuffer(64 * 64 * 4, MTL::ResourceStorageModeShared);
                        if (!b) ++noBuffer;
                        else {
                            auto* k = queue->commandBuffer(); auto* bl = k->blitCommandEncoder();
                            bl->copyFromTexture(texture, 0, 0, MTL::Origin::Make(0, 0, 0), MTL::Size::Make(64, 64, 1), b, 0, 256, 256 * 64);
                            bl->endEncoding(); k->commit(); k->waitUntilCompleted();
                            if (((uint8_t*)b->contents())[0] != 255) ++wrong;
                            b->release();
                        }
                    }
                    c->waitUntilCompleted();
                    if (c->status() == MTL::CommandBufferStatusError) { ++failed; std::lock_guard<std::mutex> l(mutex); error = c->error()->localizedDescription()->utf8String(); }
                }
                c->release();
            }
            if (view) view->release();
            texture->release();
            pool->release();
        }
    });
    for (auto& t : workers) t.join();
    printf("PROBE %-34s no texture %d (first %d) view %d commands %d buffer %d failed %d wrong %d %s\n", name, noTexture.load(), first.load(), noView.load(), noCommands.load(), noBuffer.load(), failed.load(), wrong.load(), error.c_str());
    queue->release(); device->release();
}
static void library(const char* name, int threads, bool drop) {
    auto device = Device::createDefaultDevice(nullptr);
    std::atomic<int> noTexture{0}, first{999};
    std::vector<std::thread> workers; std::vector<std::shared_ptr<Texture>> kept; std::mutex m;
    for (int t = 0; t < threads; ++t) workers.emplace_back([&] {
        for (int i = 0; i < 180 / threads; ++i) {
            auto texture = device->createTexture(TextureType::tt2d, PixelFormat::rgba8unorm, 64, 64, 1, 1, 1, TextureUsage::renderTarget);
            if (!texture) { ++noTexture; int f = first; if (i < f) first = i; continue; }
            if (!drop) { std::lock_guard<std::mutex> l(m); kept.push_back(texture); }
            BeginRenderPassDescriptor pass{}; ColorAttachment color{};
            color.view = texture->createView(PixelFormat::rgba8unorm, 1); color.loadOp = LoadOp::clear; color.storeOp = StoreOp::store;
            pass.colorAttachments = {color};
            auto encoder = device->createCommandEncoder(); auto r = encoder->beginRenderPass(pass); r->end(); device->submit(encoder->finish());
        }
    });
    for (auto& t : workers) t.join();
    device->waitForIdle();
    printf("PROBE library %-26s no texture %d (first %d)\n", name, noTexture.load(), first.load());
}
TEST(FrameRing, ProbeMetalAlone) {
    for (int round = 0; round < 3; ++round) {
        metalOnly("3 plain", 3, 0);
        metalOnly("3 view", 3, kView);
        metalOnly("3 blit", 3, kBlit);
        metalOnly("3 size", 3, kSize);
        metalOnly("3 handler", 3, kHandler);
        metalOnly("3 everything", 3, kView | kBlit | kSize | kHandler);
        metalOnly("3 everything, textures locked", 3, kView | kBlit | kSize | kHandler | kLock);
        metalOnly("3 everything, all locked", 3, kView | kBlit | kSize | kHandler | kLockAll);
        metalOnly("1 everything", 1, kView | kBlit | kSize | kHandler);
        library("3 threads", 3, true);
        library("3 threads, textures kept", 3, false);
        library("1 thread", 1, true);
    }
    ADD_FAILURE() << "to print the probe";
}
#endif // __APPLE__
