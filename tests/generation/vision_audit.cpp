// Manual Metal audit. Optional arguments: model directory and AB, BC, CC
// patch files from a 448x192 ABC video decoded with the 28x12 grid.
#include "model_lock.hpp"
#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstring>
#include <random>
#include "qwen/vision.hpp"
#include "tensor_vit.hpp"
using namespace engine::gpu;
namespace {
// Zero projections with distinct output biases make overwritten or reordered
// DeepStack outputs observable without requiring a model download.
struct Fixture {
    ImageTensor& gpu;
    ImageTensor::View zeros;
    unsigned layers = 0;
    ImageTensor::View get(const std::string& key, const std::vector<uint64_t>& shape) {
        if (key.ends_with("linear_fc2.bias") && !key.contains(".mlp.")) {
            unsigned slot = 0;
            for (unsigned i = 0; i < 3; ++i) {
                if (key.starts_with("deepstack_merger_list." + std::to_string(i) + ".")) {
                    slot = i + 1;
                    ensure(layers == slot * 8 + 1, "Wrong tap layer");
                }
            }
            return gpu.upload(std::vector<uint16_t>(shape.front(), uint16_t(0x3f80 + slot * 128)));
        }
        if (key.ends_with("norm.weight")) {
            ensure(shape.front() == (key.starts_with("merger.") ? 1152u : 4608u), "Merger norm axis");
        }
        if (shape.size() == 1) {
            return gpu.upload(std::vector<uint16_t>(shape.front()));
        }
        return zeros;
    }
    ImageTensor::ProjectionWeight projection(const std::string& key, unsigned, unsigned) {
        if (key.ends_with("attn.qkv")) {
            ++layers;
        }
        return {zeros};
    }
};
void check_vit() {
    constexpr auto ct = PatchOrder::CTHW, tc = PatchOrder::THWC;
    std::vector<uint16_t> source(1152 * PatchLayout::columns), packed(source.size()), restored(source.size());
    for (size_t i = 0; i < source.size(); ++i) {
        source[i] = uint16_t(i);
    }
    PatchLayout{ct, tc}.pack(std::as_bytes(std::span(source)), packed);
    ensure(packed[1] == 512 && packed[2] == 1024 && packed[768] == 256, "Patch channel and time order");
    PatchLayout{tc, ct}.pack(std::as_bytes(std::span(packed)), restored);
    ensure(restored == source, "Patch layout round trip");
    ImageTensor gpu;
    Fixture weights{gpu, gpu.upload(std::vector<uint16_t>(4608 * 4608))};
    const std::array grids{PatchGrid{weights.zeros, 2, 2, ct}, PatchGrid{weights.zeros, 4, 2, ct}};
    auto run = [&](auto config) {
        weights.layers = 0;
        auto out = encode_vit(gpu, weights, config, grids);
        ensure(weights.layers == 27, "Wrong ViT depth");
        for (size_t i = 0; i < out.size(); ++i) {
            auto data = static_cast<const uint16_t*>(out[i]->contents());
            ensure(out[i]->length() == 3 * config.output * 2 &&
                       std::all_of(data, data + 3 * config.output, [i](auto v) { return v == 0x3f80 + i * 128; }),
                   "ViT output slot or shape");
        }
    };
    run(ViTConfig<0>{"", {ct, ct}, 2048, {}});
    run(ViTConfig<3>{"", {ct, ct}, 4096, {8, 16, 24}});
    auto reject = [&](auto config, std::string_view expected) {
        weights.layers = 0;
        try {
            (void)encode_vit(gpu, weights, config, grids);
        }
        catch (const std::runtime_error& error) {
            ensure(!weights.layers && expected == error.what(), "Unexpected ViT validation failure");
            return;
        }
        throw std::runtime_error("Invalid ViT configuration accepted");
    };
    reject(ViTConfig<0>{"", {ct, tc}, 2048, {}}, "ViT patch grid");
    reject(ViTConfig<0>{"", {ct, ct}, 2049, {}}, "ViT configuration");
    reject(ViTConfig<2>{"", {ct, ct}, 4096, {8, 8}}, "ViT taps must be distinct and ordered");
    reject(ViTConfig<1>{"", {ct, ct}, 4096, {27}}, "ViT taps must be distinct and ordered");
}
} // namespace
int main(int argc, char** argv) {
    auto pool = NS::TransferPtr(NS::AutoreleasePool::alloc()->init());
    if (argc == 2 && std::string_view(argv[1]) == "--vit") {
        check_vit();
        return 0;
    }
    for (auto invalid : {"", "10", "1bad", "0bad"}) {
        setenv("KS_VISION_MPP", invalid, 1);
        setenv("KS_VISION_TILE", invalid, 1);
        ensure(!vision_mpp(false) && vision_mpp(true) && vision_tile().empty(), "Invalid vision override");
        ensure(ImageTensor::use_q4_tiles(1024, 4096, 4096), "Invalid override disabled Q4 tiles");
    }
    unsetenv("KS_VISION_MPP");
    unsetenv("KS_VISION_TILE");
    VisionTensor t;
    {
        // Partial SIMD group, clamped borders and an exact two-column step response.
        constexpr unsigned width = 17, height = 9;
        auto desc = MTL::TextureDescriptor::texture2DDescriptor(MTL::PixelFormatBGRA8Unorm, width, height, false);
        desc->setStorageMode(MTL::StorageModeShared);
        auto texture = NS::TransferPtr(t.device->newTexture(desc));
        ensure(texture.get(), "Statistics fixture allocation");
        std::array<uint32_t, width * height> pixels{};
        auto measure = [&] {
            texture->replaceRegion(MTL::Region::Make2D(0, 0, width, height), 0, pixels.data(), width * 4);
            return t.image_statistics(texture.get());
        };
        ensure(measure() == std::array<unsigned, 4>{0, 0, 0, width * height}, "Uniform texture");
        for (unsigned i = 0; i < pixels.size(); ++i)
            if (i % width >= 8)
                pixels[i] = 0xffffffff;
        ensure(measure() == std::array<unsigned, 4>{18, 18, 18, 135}, "Vertical step statistics");
        if (argc == 2 && std::string_view(argv[1]) == "--statistics")
            return 0;
    }
    std::mt19937 rng(1234);
    bool exact = true;
    auto make = [&](size_t n) {
        auto buf = t.buffer(n * 2);
        auto ptr = static_cast<uint16_t*>(buf->contents());
        for (size_t i = 0; i < n; ++i) {
            ptr[i] = std::bit_cast<uint32_t>((int(rng() % 2049) - 1024) / 32768.f) >> 16;
        }
        return buf;
    };
    for (auto [m, k, n, mode] : std::initializer_list<std::array<unsigned, 4>>{{336, 1536, 1152, 0},
                                                                               {1008, 1152, 3456, 0},
                                                                               {1008, 1152, 1152, 4},
                                                                               {1008, 1152, 4304, 1},
                                                                               {1008, 4304, 1152, 4},
                                                                               {252, 4608, 4608, 2},
                                                                               {252, 4608, 2048, 0},
                                                                               {36, 1152, 48, 1},
                                                                               {85, 4096, 80, 1},
                                                                               {131, 12288, 80, 1},
                                                                               {1024, 4096, 4096, 0},
                                                                               {1024, 4096, 12288, 0},
                                                                               {1024, 12288, 4096, 0},
                                                                               {4096, 4096, 4096, 0},
                                                                               {4096, 4096, 12288, 0},
                                                                               {4096, 12288, 4096, 0}}) {
        auto scope = NS::TransferPtr(NS::AutoreleasePool::alloc()->init());
        auto a = make(m * k), w = make(n * k), bias = make(n), res = mode == 4 ? make(m * n) : Buffer{};
        auto x = t.buffer(m * n * 2), y = t.buffer(m * n * 2);
        std::vector<double> times[2];
        for (int i = 0; i < 12; ++i) {
            int b = (i ^ (i / 2)) & 1;
            setenv("KS_VISION_MPP", b ? "1" : "0", 1);
            t.begin();
            t.linear(a, w, bias, b ? y : x, m, k, n, mode & 3, res);
            auto cmd = t.commands;
            t.finish();
            if (i >= 2) {
                times[b].push_back((cmd->GPUEndTime() - cmd->GPUStartTime()) * 1000);
            }
        }
        for (auto& v : times) {
            std::sort(v.begin(), v.end());
        }
        auto selected = "dense_mpp_" + std::to_string(k);
        if (k == 12288 && n == 4096) {
            selected += "_64x32";
        }
        ensure(t.pipelines.contains("dense_bf16") && t.pipelines.contains(selected),
               "Projection comparison did not exercise both kernels");
        if (k == 4096 || k == 12288) {
            for (const char* tile : {"64x64", "32x64", "64x32", "64x128", "128x64"}) {
                setenv("KS_VISION_MPP", "1", 1);
                setenv("KS_VISION_TILE", tile, 1);
                ensure(vision_tile() == tile && !ImageTensor::use_q4_tiles(1024, 4096, 4096), "Vision tile override");
                auto candidate = t.buffer(m * n * 2);
                std::vector<double> samples;
                for (int i = 0; i < 6; ++i) {
                    t.begin();
                    t.linear(a, w, bias, candidate, m, k, n, mode & 3, res);
                    auto cmd = t.commands;
                    t.finish();
                    if (i) {
                        samples.push_back((cmd->GPUEndTime() - cmd->GPUStartTime()) * 1000);
                    }
                }
                std::sort(samples.begin(), samples.end());
                ensure(!std::memcmp(x->contents(), candidate->contents(), m * n * 2), "Tile mismatch");
                printf("%u/%u/%u %s %.3f ms exact\n", m, k, n, tile, samples[2]);
                unsetenv("KS_VISION_TILE");
            }
        }
        auto l = static_cast<uint16_t*>(x->contents()), r = static_cast<uint16_t*>(y->contents());
        unsigned diffs = 0, first = m * n;
        float peak = 0;
        for (unsigned i = 0; i < m * n; ++i) {
            if (l[i] != r[i]) {
                ++diffs;
                first = std::min(first, i);
                peak = std::max(
                    peak,
                    std::abs(std::bit_cast<float>(uint32_t(l[i]) << 16) - std::bit_cast<float>(uint32_t(r[i]) << 16)));
            }
        }
        printf("%u/%u/%u SIMD %.3f MPP %.3f ms diff %u/%u first %d max %.8g\n",
               m,
               k,
               n,
               times[0][2],
               times[1][2],
               diffs,
               m * n,
               diffs ? int(first) : -1,
               peak);
        exact &= !diffs;
    }
    if (argc == 1) {
        return !exact;
    }
    if (argc != 5) {
        return 2;
    }
    ks_test::ModelLock model_lock;
    VisionEncoder tower(argv[1]);
    std::vector<VisionInput> inputs{{argv[2], 12, 28}, {argv[3], 12, 28}, {argv[4], 12, 28}};
    setenv("KS_VISION_MPP", "0", 1);
    std::vector<std::vector<float>> ref;
    for (auto& v : inputs) {
        ref.push_back(tower.encode({&v, 1}).front());
    }
    for (int i = 0; i < 6; ++i) {
        int b = (i ^ (i / 2)) & 1;
        setenv("KS_VISION_MPP", b ? "1" : "0", 1);
        auto start = std::chrono::steady_clock::now();
        auto batch = tower.encode(inputs);
        bool same = batch.size() == ref.size();
        for (size_t j = 0; same && j < ref.size(); ++j) {
            same = batch[j].size() == ref[j].size() &&
                   !memcmp(batch[j].data(), ref[j].data(), ref[j].size() * sizeof(float));
        }
        printf("batch mpp=%d wall %.3f ms exact=%d\n",
               b,
               std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count(),
               same);
        exact &= same;
    }
    // Different 2D grids with the same patch count,
    // repeated inputs, and a segment which must start a new 4096-row batch.
    setenv("KS_VISION_MPP", "0", 1);
    VisionInput other{argv[3], 14, 24};
    auto different = tower.encode({&other, 1}).front();
    std::vector<VisionInput> mixed(13, inputs[0]);
    mixed[1] = other;
    mixed[11] = inputs[2];
    mixed.back() = inputs[1];
    unsetenv("KS_VISION_MPP");
    auto actual = tower.encode(mixed);
    ensure(actual.size() == mixed.size(), "Wrong segment count");
    for (size_t i = 0; i < mixed.size(); ++i) {
        const auto& expected = i == 1 ? different : ref[i == 11 ? 2 : i == 12 ? 1 : 0];
        ensure(actual.at(i).size() == expected.size() &&
                   !memcmp(actual[i].data(), expected.data(), expected.size() * sizeof(float)),
               "Segment isolation");
    }
    printf("mixed grid and batch split exact\n");
    // One 336-patch segment needs about 6 MiB, two cannot fit in 8 MiB.
    auto& memory = engine::runtime::memory;
    const auto baseline = t.device->currentAllocatedSize();
    memory.create("/tmp", baseline + (64ULL << 20), baseline + (8ULL << 20), 0);
    auto& ledger = *memory.data;
    auto matches = [&](const auto& output) {
        if (output.size() != ref.size()) return false;
        for (size_t i = 0; i < ref.size(); ++i) {
            if (output[i].size() != ref[i].size() ||
                memcmp(output[i].data(), ref[i].data(), ref[i].size() * sizeof(float))) return false;
        }
        return true;
    };
    auto limited = tower.encode(inputs);
    ensure(!ledger.workers[0].denied && matches(limited), "Budget split changed outputs or leaked denial");
    ledger.device_limit = baseline + 1;
    try {
        (void)tower.encode(inputs);
        throw std::runtime_error("Oversized single group accepted");
    } catch (const DeviceBudgetExceeded&) {
        ensure(ledger.workers[0].denied, "Lost final device denial");
    }
    ledger.workers[0].denied = 0;
    ledger.device_limit = baseline + (64ULL << 20);
    ensure(matches(tower.encode(inputs)), "Failed batch contaminated subsequent encoding");
    printf("workspace split, rejection and recovery passed\n");
    return !exact;
}
