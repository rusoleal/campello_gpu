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
static void metalOnly(const char* name, int threads, bool lockTextures, bool render) {
    auto* device = MTL::CreateSystemDefaultDevice();
    auto* queue  = device->newCommandQueue(4096);
    std::atomic<int> noTexture{0}, noCommands{0}, failed{0};
    std::mutex mutex;
    std::vector<std::thread> all;
    for (int t = 0; t < threads; ++t) all.emplace_back([&] {
        for (int i = 0; i < 180 / threads; ++i) {
            auto* pool = NS::AutoreleasePool::alloc()->init();
            auto* d = MTL::TextureDescriptor::alloc()->init();
            d->setTextureType(MTL::TextureType2D); d->setPixelFormat(MTL::PixelFormatRGBA8Unorm);
            d->setWidth(64); d->setHeight(64); d->setStorageMode(MTL::StorageModePrivate); d->setUsage(MTL::TextureUsageRenderTarget);
            MTL::Texture* texture;
            if (lockTextures) { std::lock_guard<std::mutex> l(mutex); texture = device->newTexture(d); } else texture = device->newTexture(d);
            d->release();
            if (!texture) ++noTexture;
            else if (render) {
                auto* c = queue->commandBuffer();
                auto* p = MTL::RenderPassDescriptor::alloc()->init();
                p->colorAttachments()->object(0)->setTexture(texture);
                p->colorAttachments()->object(0)->setLoadAction(MTL::LoadActionClear);
                p->colorAttachments()->object(0)->setStoreAction(MTL::StoreActionStore);
                auto* e = c ? c->renderCommandEncoder(p) : nullptr;
                p->release();
                if (!e) ++noCommands;
                else { e->endEncoding(); c->commit(); if (i % 10 == 9) { c->waitUntilCompleted(); if (c->status() == MTL::CommandBufferStatusError) ++failed; } }
            }
            if (texture) texture->release();
            pool->release();
        }
    });
    for (auto& t : all) t.join();
    printf("PROBE %s: no texture %d, no commands %d, failed %d of 180\n", name, noTexture.load(), noCommands.load(), failed.load());
    queue->release(); device->release();
}
TEST(FrameRing, ProbeMetalAlone) {
    for (int round = 0; round < 3; ++round) {
        metalOnly("1 thread", 1, false, true);
        metalOnly("3 threads, only textures", 3, false, false);
        metalOnly("3 threads", 3, false, true);
        metalOnly("3 threads, textures one at a time", 3, true, true);
    }
    ADD_FAILURE() << "to print the probe";
}
#endif // __APPLE__
