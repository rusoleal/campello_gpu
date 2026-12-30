// What uploads cost a frame. Public API only and no shaders, so it runs on
// every desktop and mobile backend: the frame's GPU work is mipmap generation.
//   upload_bench [frames=60] [repeats=5]
// "frame" is the time per frame with 3 in flight; "calls" is how long the
// upload calls hold their thread, per frame; "arrives" how long uploadAsync()
// takes to call back. Medians.
// uploadAsync() uses the copy queue of a discrete GPU. To see what that does,
// compare with CAMPELLO_GPU_COPY_QUEUE=0 in the environment (=1 asks for one
// on an integrated GPU).

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <memory>
#include <vector>
#include <campello_gpu/adapter.hpp>
#include <campello_gpu/device.hpp>
#include <campello_gpu/buffer.hpp>
#include <campello_gpu/texture.hpp>
#include <campello_gpu/fence.hpp>
#include <campello_gpu/command_encoder.hpp>
#include <campello_gpu/command_buffer.hpp>

using namespace systems::leal::campello_gpu;

static double now() {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
}
static double median(std::vector<double> v) { std::sort(v.begin(), v.end()); return v[v.size() / 2]; }

constexpr int kInFlight = 3;

static TextureUsage usages(std::initializer_list<TextureUsage> list) {
    int bits = 0;
    for (auto u : list) bits |= static_cast<int>(u);
    return static_cast<TextureUsage>(bits);
}

int main(int argc, char** argv) {
    const int frames  = argc > 1 ? atoi(argv[1]) : 60;
    const int repeats = argc > 2 ? atoi(argv[2]) : 5;
    auto device = Device::createDefaultDevice(nullptr);
    if (!device) { printf("No device\n"); return 1; }
    printf("GPU: %s\n", device->getName().c_str());

    std::shared_ptr<Texture> scene[kInFlight];
    std::shared_ptr<Fence>   fences[kInFlight];
    for (int i = 0; i < kInFlight; ++i) {
        scene[i] = device->createTexture(TextureType::tt2d, PixelFormat::rgba8unorm, 2048, 2048, 1, 12, 1,
            usages({TextureUsage::textureBinding, TextureUsage::renderTarget, TextureUsage::copyDst, TextureUsage::copySrc}));
        fences[i] = device->createFence();
        if (!scene[i] || !fences[i]) { printf("Out of memory\n"); return 1; }
    }
    auto drawFrame = [&](int slot, int work) {
        auto encoder = device->createCommandEncoder();
        if (!encoder) return;
        for (int i = 0; i < work; ++i) encoder->generateMipmaps(scene[slot]);
        device->submit(encoder->finish(), fences[slot]);
    };
    // About 10 ms of GPU work per frame, whatever the GPU.
    int work = 1;
    for (int i = 0; i < 3; ++i) { drawFrame(0, 8); fences[0]->wait(); }  // first use is slower
    for (; work < 4096; work *= 2) {
        const double t = now();
        for (int i = 0; i < 2; ++i) { drawFrame(0, work); fences[0]->wait(); }
        if (now() - t > 20) break;
    }
    printf("%d mip chains per frame\n", work);

    std::vector<uint8_t> pixels(16 << 20);
    for (size_t i = 0; i < pixels.size(); ++i) pixels[i] = static_cast<uint8_t>(i * 131 >> 3);

    struct Load { uint32_t side; int count; const char* name; };
    struct Kind { const char* name; bool gpuWritten; };
    for (const Load load : {Load{64, 32, "32 of 64x64 (0.5 MB)"}, Load{256, 16, "16 of 256x256 (4 MB)"},
                            Load{2048, 1, "1 of 2048x2048 (16 MB)"}}) {
        printf("%s\n", load.name);
        std::vector<std::shared_ptr<Texture>> targets[2][kInFlight];
        for (int kind = 0; kind < 2; ++kind) for (auto& slot : targets[kind]) for (int i = 0; i < load.count; ++i) {
            slot.push_back(device->createTexture(TextureType::tt2d, PixelFormat::rgba8unorm, load.side, load.side, 1, 1, 1,
                kind ? usages({TextureUsage::textureBinding, TextureUsage::copyDst, TextureUsage::renderTarget})
                     : usages({TextureUsage::textureBinding, TextureUsage::copyDst})));
        }
        const uint64_t bytes = uint64_t(load.side) * load.side * 4;
        using Uploader = std::function<void(int slot)>;
        std::vector<std::pair<const char*, Uploader>> modes = {
            {"no uploads", [](int) {}},
            {"upload(), sampled textures", [&](int slot) { for (int i = 0; i < load.count; ++i) targets[0][slot][i]->upload(0, bytes, &pixels[bytes * i]); }},
            {"upload(), render targets",   [&](int slot) { for (int i = 0; i < load.count; ++i) targets[1][slot][i]->upload(0, bytes, &pixels[bytes * i]); }},
        };
        // Sets of textures no upload is on its way to. With none left, that
        // frame uploads nothing: the queue can't keep up.
        constexpr int kSets = 8;
        std::vector<std::shared_ptr<Texture>> sets[kSets];
        int onTheirWay[kSets] = {}, skipped = 0;
        for (auto& set : sets) for (int i = 0; i < load.count; ++i)
            set.push_back(device->createTexture(TextureType::tt2d, PixelFormat::rgba8unorm, load.side, load.side, 1, 1, 1,
                usages({TextureUsage::textureBinding, TextureUsage::copyDst})));
        std::vector<double> arrival;
        modes.push_back({"uploadAsync()", [&](int) {
            int s = 0;
            while (s < kSets && onTheirWay[s] > 0) ++s;
            if (s == kSets) { ++skipped; return; }
            onTheirWay[s] = load.count;
            const double begun = now();
            for (int i = 0; i < load.count; ++i)
                sets[s][i]->uploadAsync(0, 0, &pixels[bytes * i], bytes, [&, s, begun](bool) {
                    if (--onTheirWay[s] == 0) arrival.push_back(now() - begun);
                });
        }});
        std::vector<std::vector<double>> total(modes.size()), calls(modes.size());
        for (int r = 0; r <= repeats; ++r) {
            for (size_t k = 0; k < modes.size(); ++k) {
                const size_t m = (k + r) % modes.size();
                device->waitForIdle();
                double spent = 0;
                const double start = now();
                for (int f = 0; f < frames; ++f) {
                    const int slot = f % kInFlight;
                    fences[slot]->wait();
                    const double t = now();
                    modes[m].second(slot);
                    spent += now() - t;
                    drawFrame(slot, work);
                    device->processEvents();
                }
                for (auto& f : fences) f->wait();
                const double end = now();
                device->waitForIdle();
                device->processEvents();
                if (r == 0) continue;  // warm-up
                total[m].push_back((end - start) / frames);
                calls[m].push_back(spent / frames);
            }
        }
        for (size_t m = 0; m < modes.size(); ++m) {
            const double frame = median(total[m]);
            printf("  %-28s frame %6.2f ms  (+%5.2f)  calls %6.2f ms\n", modes[m].first, frame,
                   frame - median(total[0]), median(calls[m]));
        }
        if (!arrival.empty()) printf("  uploadAsync() arrives after %.2f ms", median(arrival));
        if (skipped) printf(", %d frames without uploads", skipped);
        printf("\n");
        fflush(stdout);
    }
    return 0;
}
