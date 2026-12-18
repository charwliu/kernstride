// Manual Metal timing and bitwise regression for dense prefix attention and
// FP32 implicit convolution. The packed timing includes OIHW -> HWIO.
#include "../generation/model_lock.hpp"
#include <algorithm>
#include <random>
#include "kernstride/comparison_fixture.hpp"
#include "../../src/metal/tensor_image.hpp"
using engine::gpu::ImageTensor;

// Hash the actual Metal decoder output, including mapped weight offsets.
// Compare with the independent CPU decoder in image21_q4_reference.py.
static int q4_hashes(const std::filesystem::path& root) {
    ks_test::ModelLock model_lock;
    ImageTensor gpu;
    for (auto component : {"text_encoder", "transformer"}) {
        auto model = engine::read_safetensors_index(root / component);
        if (!model) return 1;
        for (const auto& [key, scale] : model->tensors) {
            if (!key.ends_with(".scales")) continue;
            auto pool = NS::TransferPtr(NS::AutoreleasePool::alloc()->init());
            const auto base = key.substr(0, key.size() - 6);
            const auto& codes = model->tensors.at(base + "weight");
            const auto& bias = model->tensors.at(base + "biases");
            if (codes.dtype != engine::DType::u32 || scale.dtype != engine::DType::bf16 ||
                bias.dtype != scale.dtype || bias.shape != scale.shape || scale.shape.size() != 2 ||
                codes.shape != std::vector<uint64_t>{scale.shape[0], scale.shape[1] * 8}) return 1;
            auto w = gpu.projection_weight(codes);
            w.scales = gpu.upload(scale.data().data(), scale.bytes);
            w.biases = gpu.upload(bias.data().data(), bias.bytes);
            ImageTensor::View out;
            gpu.batch([&] { out = gpu.gather_q4(w, scale.shape[1] * 64, scale.shape[0]); });
            auto digest = engine::validation::content_sha256(
                {static_cast<const std::byte*>(out->contents()), out->length()});
            if (!digest) return 1;
            std::printf("%s/%sweight %s\n", component, base.c_str(), digest->c_str());
        }
    }
    return 0;
}

int main(int argc, char** argv) {
    if (argc == 3 && std::string_view(argv[1]) == "--q4-hashes") return q4_hashes(argv[2]);
    for (auto flag : {"KS_IMAGE_MMA", "KS_IMAGE_Q4_SWIGLU", "KS_IMAGE_COPY_WEIGHTS", "KS_IMAGE_FAST_MPP"}) {
        for (auto value : {"", "0", "1", "10", "1bad"}) {
            setenv(flag, value, 1);
            if (engine::gpu::image_flag(flag) != (std::string_view(value) == "1")) return 1;
        }
        unsetenv(flag);
        if (engine::gpu::image_flag(flag)) return 1;
    }
    ImageTensor gpu;
    std::mt19937 gen(31);
    auto init = [&](size_t n, bool fp32 = false) {
        std::vector<float> values(n);
        for (auto& x : values) {
            x = std::uniform_real_distribution<float>(-1.f, 1.f)(gen);
        }
        if (fp32) {
            return gpu.upload(values);
        }
        std::vector<uint16_t> bits;
        bits.reserve(n);
        for (auto v : values) {
            bits.push_back(std::bit_cast<unsigned>(v) >> 16);
        }
        return gpu.upload(bits);
    };
    bool pass = true;
    {
        // Chain dependent batches across per-encode pools. Exercise both the
        // explicit host read barrier and cancellation with a batch in flight.
        std::vector<uint16_t> values(4096);
        for (size_t i = 0; i < values.size(); ++i) {
            values[i] = uint16_t(i + 1);
        }
        for (bool cancel : {false, true}) {
            auto input = gpu.upload(values);
            auto output = gpu.upload(std::vector<uint16_t>(values.size()));
            {
                ImageTensor::PendingBatch pending;
                for (int i = 0; i < 7; ++i) {
                    auto dest = i == 6 ? output : gpu.temp(values.size() * 2);
                    gpu.batch([&] { gpu.copy(input, dest, unsigned(values.size())); }, &pending);
                    input = dest;
                }
                if (!cancel) {
                    pending.drain();
                }
            }
            pass &= std::memcmp(output->contents(), values.data(), values.size() * 2) == 0;
        }
        // Host preparation may fail after submission. Both exits must drain the
        // command before the caller reads or recycles the output.
        for (bool fail : {false, true}) {
            auto input = gpu.upload(values);
            auto output = gpu.upload(std::vector<uint16_t>(values.size()));
            bool prepared = false, caught = false;
            try {
                gpu.batch([&] { gpu.copy(input, output, unsigned(values.size())); }, nullptr, [&] {
                    prepared = gpu.commands == nullptr;
                    if (fail) throw std::runtime_error("preparation cancelled");
                });
            } catch (const std::runtime_error& e) {
                caught = std::string_view(e.what()) == "preparation cancelled";
            }
            pass &= prepared && caught == fail && !gpu.commands;
            pass &= std::memcmp(output->contents(), values.data(), values.size() * 2) == 0;
        }
    }
    {
        // Nonzero source and destination offsets, unequal row pitches, untouched border.
        std::vector<unsigned> src(7 * 5 * 4), blank(9 * 6 * 4, 0xdeadbeef);
        for (unsigned i = 0; i < src.size(); ++i) {
            src[i] = i;
        }
        ImageTensor::Raster a{gpu.upload(src), 7, 5, 4}, b{gpu.upload(blank), 9, 6, 4};
        gpu.batch([&] { gpu.copy_rect(a, 2, 1, b, 1, 3, 5, 3); });
        for (unsigned row = 0; row < 3; ++row) {
            std::copy_n(src.begin() + ((row + 1) * 7 + 2) * 4, 5 * 4, blank.begin() + ((row + 3) * 9 + 1) * 4);
        }
        pass &= std::memcmp(b.x->contents(), blank.data(), b.x->length()) == 0;
    }
    {
        // Compare device scratch with the original threadgroup reduction.
        // A short final query slab must still see both key panels.
        const auto saved = gen;
        constexpr unsigned rows = 520, channels = 64;
        ImageTensor::Raster qkv{init(rows * channels * 3, true), 20, 26, channels * 3};
        ImageTensor::Raster expected{};
        auto out = gpu.temp(rows * channels * 4);
        auto scores = gpu.temp(256 * rows * 4);
        gpu.batch([&] {
            expected = gpu.spatial_attention(qkv, true);
            for (unsigned start : {0u, 256u, 512u}) {
                gpu.run("tensor_spatial_slab_f32", {qkv.x, out, scores},
                        {rows, channels, std::bit_cast<unsigned>(0.125f), start},
                        std::min(256u, rows - start) * 32, 32);
            }
        });
        pass &= std::memcmp(expected.x->contents(), out->contents(), out->length()) == 0;
        gen = saved;
    }
    auto compare = [&](auto call, bool approximate = false) {
        ImageTensor::View y[2];
        std::vector<double> times[2];
        for (int path : {0, 1, 0, 1, 1, 0, 1, 0, 0, 1}) {
            auto pool = NS::TransferPtr(NS::AutoreleasePool::alloc()->init());
            gpu.begin();
            auto cmd = gpu.commands;
            y[path] = call(path != 0);
            gpu.finish();
            times[path].push_back((cmd->GPUEndTime() - cmd->GPUStartTime()) * 1e3);
        }
        for (auto& t : times) {
            std::sort(t.begin(), t.end());
            std::printf("%.4f ms ", t[t.size() / 2]);
        }
        bool match =
            y[0]->length() == y[1]->length() && std::memcmp(y[0]->contents(), y[1]->contents(), y[0]->length()) == 0;
        if (approximate) {
            double error = 0, norm = 0;
            float peak = 0;
            auto read = [&](int b, size_t i) {
                return std::bit_cast<float>(uint32_t(static_cast<uint16_t*>(y[b]->contents())[i]) << 16);
            };
            for (size_t i = 0; i < y[0]->length() / 2; ++i) {
                float ref = read(0, i), delta = read(1, i) - ref;
                error += delta * delta;
                norm += ref * ref;
                peak = std::max(peak, std::abs(delta));
            }
            std::printf("relative L2 %.7g peak %.7g\n", std::sqrt(error / norm), peak);
            // Require relative L2 below 0.1%. BF16 probabilities in PV
            // previously produced about 0.25% on these inputs.
            pass &= error < norm * 1e-6;
            return;
        }
        std::puts(match ? "exact" : "mismatch");
        pass &= match;
    };
    if (argc == 2 && std::string_view(argv[1]) == "--ordered-projections") {
        for (unsigned m : {256u, 1024u, 4096u}) for (unsigned n : {4096u, 12288u}) {
            auto x = init(m * 4096), w = init(n * 4096);
            std::printf("Projection %u %u ", m, n);
            compare([&](bool fast) {
                auto y = gpu.temp(m * n * 2);
                gpu.run(fast ? "tensor_dot32_mma_8sg" : "tensor_dot32_mma",
                        {x, w, y}, {m, 4096, n, m}, m * n * (fast ? 2 : 4), fast ? 256 : 512);
                return y;
            });
        }
        for (unsigned k : {4096u, 12288u}) for (unsigned n : {4096u, 12288u}) {
            if (k == 12288 && n == 12288) continue;
            constexpr unsigned m = 1024;
            auto x = init(m * k), w = init(n * k);
            std::printf("Projection 8x16 vs 16x16 %u %u %u ", m, k, n);
            compare([&](bool square) {
                auto y = gpu.temp(m * n * 2);
                gpu.run(square ? "tensor_dot32_mma_16x16" : "tensor_dot32_mma_8sg",
                        {x, w, y}, {m, k, n, m}, m * n * (square ? 1 : 2), 256);
                return y;
            });
        }
        constexpr unsigned m = 1024, k = 4096, n = 12288;
        auto x = init(m * k), w = init(n * k);
        std::printf("Projection 16x16 vs 16x24 %u %u %u ", m, k, n);
        compare([&](bool wide) {
            auto y = gpu.temp(m * n * 2);
            gpu.run(wide ? "tensor_dot32_mma_16x24" : "tensor_dot32_mma_16x16",
                    {x, w, y}, {m, k, n, m}, m / 16 * (n / (wide ? 24 : 16)) * 256, 256);
            return y;
        });
        auto gate_w = init(n * k), down_w = init(n * k);
        std::printf("Ordered gate/up, SwiGLU and down ");
        compare([&](bool fused) {
            ImageTensor::Dot32MmaRows rows;
            auto gate = gpu.project_dot32_mma(x, {gate_w, k, n}, m, &rows);
            if (fused) return gpu.dot32_mma_swiglu_down(rows, gate, {w, k, n}, {down_w, n, k});
            auto up = gpu.project_dot32_mma(x, {w, k, n}, m, &rows);
            gpu.silu(gate, up, true);
            return gpu.project_dot32_mma(gate, {down_w, n, k}, m);
        });
        return pass ? 0 : 1;
    }
    if (argc == 2 && std::string_view(argv[1]) == "--ordered-dit") {
        for (unsigned m : {256u, 1024u, 4096u}) {
            constexpr unsigned heads = 32, cached = 21;
            auto q = init(m * heads * 128);
            ImageTensor::KV kv{init(m * heads * 128), init(m * heads * 128)};
            ImageTensor::KV history{init(cached * heads * 128), init(cached * heads * 128)};
            auto ends = gpu.upload(std::vector<unsigned>(m, m));
            std::printf("Ordered attention %u ", m);
            compare([&](bool fast) {
                if (fast) return gpu.attention(q, kv, ends, m, heads, heads, history, cached, true, true, true, true);
                auto out = gpu.temp(q->length());
                gpu.run("tensor_sdpa128_ordered_long", {q, kv.k, kv.v, ends, out, history.k, history.v},
                        {heads, heads, m + cached, cached * 2 + 1}, m * heads * 32, 32);
                return out;
            });
        }
        return pass ? 0 : 1;
    }
    {
        // Bias first, then OIHW order, including padding after nearest-neighbor expansion.
        std::mt19937 random(73);
        auto data = [&](size_t count) {
            std::vector<float> v(count);
            for (auto& x : v) {
                x = std::uniform_real_distribution<float>(-1.f, 1.f)(random);
            }
            return v;
        };
        auto x = data(8 * 3 * 7), w = data(8 * 7 * 9), bias = data(8), gain = data(7);
        ImageTensor::Raster input{gpu.upload(x), 8, 3, 7};
        auto weights = gpu.upload(w), offsets = gpu.upload(bias), gamma = gpu.upload(gain);
        auto reference = [&](int width, int height, int stride) {
            const int ow = width * stride, oh = height * stride;
            std::vector<float> conv(ow * oh * 8);
            for (int i = 0; i < ow * oh; ++i) {
                for (int j = 0; j < 8; ++j) {
                    float sum = bias[j];
                    for (int c = 0; c < 7; ++c) {
                        for (int k = 0; k < 9; ++k) {
                            int u = i % ow + k % 3 - 1, v = i / ow + k / 3 - 1;
                            if (u < 0 || v < 0 || u >= ow || v >= oh) {
                                continue;
                            }
                            auto index = (v / stride * width + u / stride) * 7 + c;
                            sum = std::fma(x[index], w[(j * 7 + c) * 9 + k], sum);
                        }
                    }
                    conv[i * 8 + j] = sum;
                }
            }
            return gpu.upload(conv);
        };
        std::vector<float> norm(x.size());
        for (int i = 0; i < 8 * 3 * 7; i += 7) {
            float sum = 0;
            for (int c = 0; c < 7; ++c) {
                sum = std::fma(x[i + c], x[i + c], sum);
            }
            for (int c = 0; c < 7; ++c) {
                norm[i + c] = x[i + c] / std::sqrt(sum) * std::sqrt(7.f) * gain[c];
            }
        }
        auto expected = reference(8, 3, 2), normalized = gpu.upload(norm);
        std::printf("Ordered FP32 upsample convolution ");
        compare([&](bool metal) {
            return metal ? gpu.ordered_conv(input, weights, offsets, 8, 3, ImageTensor::Sampling::up).x : expected;
        });
        std::vector<float> ohwi(w.size());
        for (int j = 0; j < 8; ++j) {
            for (int k = 0; k < 9; ++k) {
                for (int c = 0; c < 7; ++c) {
                    ohwi[(j * 9 + k) * 7 + c] = w[(j * 7 + c) * 9 + k];
                }
            }
        }
        auto transposed = gpu.upload(ohwi);
        std::printf("Ordered FP32 OHWI upsample convolution ");
        compare([&](bool metal) {
            return metal ? gpu.ordered_conv(input, transposed, offsets, 8, 3, ImageTensor::Sampling::up, true).x
                         : expected;
        });
        // Page-aligned weight mappings can include both a prefix and trailing padding.
        for (bool is_ohwi : {false, true}) {
            auto padded = is_ohwi ? ohwi : w;
            padded.insert(padded.begin(), 2, -11.f);
            padded.resize(padded.size() + 4, -17.f);
            ImageTensor::ProjectionWeight binding{gpu.upload(padded), 8, true};
            std::printf("Ordered FP32 offset %s ", is_ohwi ? "OHWI" : "OIHW");
            compare([&](bool metal) {
                return metal ? gpu.ordered_conv(input, binding, offsets, 8, 3, ImageTensor::Sampling::up, is_ohwi).x
                             : expected;
            });
        }
        for (unsigned width : {16u, 18u}) {
            x = data(width * 5 * 7);
            ImageTensor::Raster plane{gpu.upload(x), width, 5, 7};
            auto same = reference(width, 5, 1);
            std::printf("Ordered FP32 convolution width %u ", width);
            compare([&](bool metal) {
                return metal ? gpu.ordered_conv(plane, weights, offsets, 8, 3, ImageTensor::Sampling::same).x : same;
            });
        }
        std::printf("Ordered FP32 channel norm ");
        compare([&](bool metal) { return metal ? gpu.ordered_channel_norm(input, gamma).x : normalized; });
    }
    {
        // Compare full reductions across slab boundaries, including a partial
        // final slab and a non-square raster.
        const auto saved = gen;
        auto check_conv = [&](unsigned w, unsigned h, unsigned channels, unsigned n, bool up = false, unsigned k = 3) {
            const unsigned depth = channels * k * k, pixels = w * h * (up ? 4 : 1);
            ImageTensor::Raster input{init(w * h * channels, true), w, h, channels};
            auto weight = init(n * depth, true), bias = init(n, true);
            const bool scalar = k == 1 || (!up && (w < 16 || w % 4 != 0));
            std::printf("Ordered %ux%u %u->%u %ux%u %sMMA vs %s ",
                        w,
                        h,
                        channels,
                        n,
                        k,
                        k,
                        up ? "upsample " : "",
                        scalar ? "scalar" : "sliding window");
            compare([&](bool mma) {
                if (mma) {
                    return gpu
                        .ordered_conv(
                            input, weight, bias, n, k, up ? ImageTensor::Sampling::up : ImageTensor::Sampling::same)
                        .x;
                }
                auto packed = gpu.temp(weight->length());
                gpu.run("tensor_pack_hwio_f32", {weight, packed}, {depth, n, 1, 0}, depth * n);
                auto y = gpu.temp(size_t(pixels) * n * sizeof(float));
                gpu.run(scalar ? "tensor_conv2d_ordered_f32"
                        : up   ? "tensor_conv_window_up_f32"
                               : "tensor_conv_window_f32",
                        {input.x, packed, bias, y},
                        {w, channels, n, k | (unsigned(up) << 4) | (h << 16)},
                        pixels * n /
                            (scalar ? 4
                             : up   ? 32
                                    : 16));
                return y;
            });
        };
        {
            ImageTensor::Raster input{init(32 * 32 * 144, true), 32, 32, 144};
            auto weight = init(144 * 144 * 9, true), bias = init(144, true);
            auto padded = gpu.temp(weight->length() + 32);
            std::memcpy(static_cast<std::byte*>(padded->contents()) + 8, weight->contents(), weight->length());
            ImageTensor::ProjectionWeight binding{padded, 8, true};
            std::printf("Ordered FP32 fused offset ");
            compare([&](bool offset) {
                return offset ? gpu.ordered_conv(input, binding, bias, 144, 3, ImageTensor::Sampling::same).x
                              : gpu.ordered_conv(input, weight, bias, 144, 3, ImageTensor::Sampling::same).x;
            });
        }
        check_conv(8, 8, 1152, 1152);
        check_conv(8, 8, 1152, 3456, false, 1);
        check_conv(8, 8, 64, 64, false, 1);
        check_conv(16, 16, 1152, 1152);
        // Equal pixel counts must not select the square-only kernels.
        check_conv(16, 4, 1152, 1152);
        check_conv(32, 8, 1152, 1152);
        for (unsigned n : {576u, 288u, 144u}) {
            const unsigned side = 18432 / n;
            check_conv(side, side, n, n);
            check_conv(side, side, 2 * n, n);
            check_conv(side, side, 2 * n, n, false, 1);
        }
        check_conv(48, 26, 576, 576); // Three output groups per spatial tile.
        check_conv(48, 26, 1152, 576);
        check_conv(40, 32, 576, 576); // Width requires separate lowering.
        check_conv(48, 25, 288, 288);
        check_conv(48, 26, 288, 288);
        check_conv(48, 26, 576, 288); // Both output groups on a non-square raster.
        check_conv(40, 32, 288, 288); // Paired lowering with a partial last slab.
        check_conv(48, 26, 144, 144); // Non-square fused convolution.
        check_conv(48, 26, 288, 144);
        check_conv(40, 32, 144, 144); // A tile would cross a scanline.
        check_conv(33, 32, 144, 144); // Odd width requires single-pixel lowering.
        check_conv(8, 8, 1152, 1152, true);
        check_conv(16, 16, 1152, 1152, true);
        check_conv(8, 12, 1152, 1152, true); // Narrow non-square upsampling.
        check_conv(12, 8, 1152, 1152, true); // Row crosses a 16-pixel tile.
        check_conv(32, 32, 576, 576, true);
        check_conv(24, 13, 576, 576, true);
        check_conv(64, 64, 288, 288, true);
        check_conv(24, 13, 288, 288, true);
        check_conv(20, 13, 288, 288, true);
        for (unsigned channels : {288u, 576u, 1152u}) {
            ImageTensor::Raster input{init(64 * channels, true), 8, 8, channels};
            auto gain = init(channels, true);
            std::printf("Ordered %u-channel SIMD vs scalar norm ", channels);
            compare([&](bool simd) {
                if (simd) {
                    return gpu.ordered_channel_norm(input, gain).x;
                }
                auto y = gpu.temp(input.x->length());
                gpu.run("tensor_channel_norm_ordered_f32",
                        {input.x, gain, y},
                        {channels, std::bit_cast<unsigned>(float(std::sqrt(double(channels))))},
                        input.rows());
                return y;
            });
        }
        gen = saved;
    }
    {
        // PyTorch ARM BF16 silu(gate) * 3, including the exp overflow boundary.
        const std::vector<uint16_t> gates{
            0xc2b2, 0xc2b1, 0xc2b0, 0xc2af, 0xc2ae, 0xbf80, 0x3f80, 0x4000, 0x40a0, 0x4120};
        auto up = gpu.upload(std::vector<uint16_t>(gates.size(), 0x4040));
        auto expected = gpu.upload(
            std::vector<uint16_t>{0x8000, 0x83a6, 0x8408, 0x8460, 0x84b7, 0xbf4f, 0x400c, 0x40a9, 0x416e, 0x41f0});
        for (int repeat = 0; repeat < 2; ++repeat) {
            auto gate = gpu.upload(gates);
            gpu.batch([&] { gpu.silu(gate, up, true); });
            pass &= std::memcmp(gate->contents(), expected->contents(), gates.size() * 2) == 0;
        }
    }
    {
        // ARM vector BF16 GELU(tanh), sampled from a multiple of 4096.
        // The scalar tail instead produces 0xb422 for -5.0625.
        auto x = gpu.upload(std::vector<uint16_t>{0xc0a2, 0xc0a1, 0xc06e, 0xbf80, 0, 0x3f80, 0x4040});
        const uint16_t expected[]{0x8000, 0xb421, 0xb984, 0xbe23, 0, 0x3f57, 0x4040};
        gpu.batch([&] { gpu.gelu_tanh_ordered(x); });
        bool exact = std::memcmp(x->contents(), expected, sizeof(expected)) == 0;
        std::printf("BF16 GELU %s\n", exact ? "exact" : "mismatch");
        pass &= exact;
    }
    {
        // BF16 tanh(1) * 3 rounds to 2.28125. Adding the skip before
        // rounding would leave 0.00390625 instead of zero.
        auto x = gpu.upload(std::vector<uint16_t>(8, 0xc012));
        auto v = gpu.upload(std::vector<uint16_t>(8, 0x4040));
        auto gate = gpu.upload(std::vector<uint16_t>{0, 0x3f80});
        gpu.batch([&] { gpu.gated_add(x, v, gate, 1, 1, true); });
        auto bits = static_cast<const uint16_t*>(x->contents());
        bool exact = std::all_of(bits, bits + 8, [](uint16_t b) { return b == 0; });
        std::printf("BF16 gated residual %s\n", exact ? "exact" : "mismatch");
        pass &= exact;
    }
    {
        // ARM BF16 LayerNorm with a large outlier and near-zero centered value.
        std::vector<uint16_t> input(4096), scales(8192, 0);
        for (int i = 0; i < 4096; ++i)
            input[i] = std::bit_cast<unsigned>(float((i * 37 + 111) % 257 - 128)) >> 16;
        input[0] = 0x457a;
        input[1] = 0x3f80;
        input[2] = 0xc110;
        scales[4097] = 0x3f80;
        auto x = gpu.upload(input), gain = gpu.upload(scales);
        ImageTensor::View y;
        gpu.batch([&] { y = gpu.layer_mod_ordered(x, gain, 1, 4096); });
        bool exact = static_cast<const uint16_t*>(y->contents())[1] == 0xb100;
        std::printf("Ordered LayerNorm %s\n", exact ? "exact" : "mismatch");
        pass &= exact;
    }
    {
        // Near cancellation in the imaginary part distinguishes the two FMA orders.
        std::vector<uint16_t> input(128);
        input[0] = 0xbe2d;
        input[1] = 0x3e0a;
        std::vector<float> angles(128);
        angles[0] = std::bit_cast<float>(0x3f4820a9u);
        angles[1] = std::bit_cast<float>(0x3f1fa3dcu);
        auto x = gpu.upload(input), phase = gpu.upload(angles);
        gpu.batch([&] { gpu.rotate_complex_ordered(x, phase, 1, 1); });
        bool exact = static_cast<const uint16_t*>(x->contents())[1] == 0xb503;
        std::printf("Ordered complex RoPE %s\n", exact ? "exact" : "mismatch");
        pass &= exact;
    }
    {
        // The last full four-score vector uses the cubic exponential.
        // A single remaining element uses the scalar exponential.
        constexpr unsigned rows = 21, width = 128;
        for (unsigned key : {19u, 20u}) {
            std::vector<uint16_t> q(rows * width), k(rows * width), v(rows * width);
            for (unsigned r = 0; r < rows; ++r) q[r * width] = 0x3f80;
            k[key * width] = 0xc165;
            std::fill_n(v.data() + key * width, width, 0x3f80);
            auto query = gpu.upload(q), ends = gpu.upload(std::vector<unsigned>(rows, rows));
            ImageTensor::KV kv{gpu.upload(k), gpu.upload(v)};
            auto expected = gpu.upload(std::vector<uint16_t>(rows * width, key == 19 ? 0x3c65 : 0x3c63));
            std::printf("Ordered SDPA tail %u ", key);
            compare([&](bool fast) {
                return fast ? gpu.attention(query, kv, ends, rows, 1, 1, {}, 0, false, true, true, true) : expected;
            });
        }
    }
    {
        // One query batch spans 21 cached and 64 current rows. Probe both
        // sides of the cache boundary, the last vector and the scalar tail.
        constexpr unsigned rows = 64, cached = 21, width = 128;
        std::vector<uint16_t> q(rows * width);
        for (unsigned i = 0; i < rows; ++i) q[i * width] = 0x3f80;
        auto query = gpu.upload(q), ends = gpu.upload(std::vector<unsigned>(rows, rows));
        for (unsigned key : {20u, 21u, 83u, 84u}) {
            auto kv = [&](unsigned base, unsigned n) {
                std::vector<uint16_t> k(n * width), v(n * width);
                if (key >= base && key < base + n) {
                    k[(key - base) * width] = 0xc165;
                    std::fill_n(v.data() + (key - base) * width, width, 0x3f80);
                }
                return ImageTensor::KV{gpu.upload(k), gpu.upload(v)};
            };
            auto prefix = kv(0, cached), current = kv(cached, rows);
            auto target = gpu.upload(std::vector<uint16_t>(rows * width, key == 84 ? 0x3b5b : 0x3b5c));
            std::printf("Ordered cached SDPA %u ", key);
            compare([&](bool fast) {
                return fast ? gpu.attention(query, current, ends, rows, 1, 1, prefix, cached, true, true, true, true)
                            : target;
            });
        }
    }
    {
        // PyTorch CPU SDPA, 4096 target rows with 21 cached keys. Exercise
        // both sides of the prefix and panel boundaries and the scalar tail.
        constexpr unsigned rows = 4096, cached = 21, width = 128;
        auto query = gpu.upload(std::vector<uint16_t>(rows * width, 0x3f80));
        auto ends = gpu.upload(std::vector<unsigned>(rows, rows));
        auto kv = [&](unsigned base, unsigned n) {
            std::vector<uint16_t> k(n * width), v(n * width);
            for (unsigned j : {0u, 20u, 21u, 511u, 512u, 1023u, 1024u, 4095u, 4096u, 4116u}) {
                if (j < base || j >= base + n) continue;
                k[(j - base) * width] = uint16_t(std::bit_cast<unsigned>(float(j % 37)) >> 16);
                v[(j - base) * width + j % width] = 0x3f80;
            }
            return ImageTensor::KV{gpu.upload(k), gpu.upload(v)};
        };
        auto prefix = kv(0, cached), current = kv(cached, rows);
        std::vector<uint16_t> expected(rows * width);
        for (unsigned r = 0; r < rows; ++r) {
            expected[r * width] = 0x3c0b;
            expected[r * width + 20] = 0x3afd;
            expected[r * width + 21] = 0x3ac8;
            expected[r * width + 127] = 0x3bf8;
        }
        auto target = gpu.upload(expected);
        std::printf("Ordered cached SDPA 4096+21 ");
        compare([&](bool fast) {
            return fast ? gpu.attention(query, current, ends, rows, 1, 1, prefix, cached, true, true, true, true)
                        : target;
        });
    }
    {
        // The last of 85 keys has delta -0x1.e2cad8p+1. Its FP32 exponential
        // is exactly the BF16 midpoint 0x3cbc8000. Ties-to-even must cancel
        // the first value; one ULP of upward error leaves a nonzero PV.
        constexpr unsigned rows = 64, cached = 21, width = 128;
        std::vector<uint16_t> q(rows * width), k(rows * width), v(rows * width);
        std::vector<uint16_t> pk(cached * width), pv(cached * width);
        for (unsigned i = 0; i < rows; ++i) std::fill_n(q.data() + i * width, 3, 0x3f80);
        pk[0] = 0x432c;
        pk[1] = 0x3e0c;
        pk[2] = 0xb840;
        const auto last = (rows - 1) * width;
        k[last] = 0x4301;
        k[last + 1] = 0x3eed;
        k[last + 2] = 0x3a14;
        std::fill_n(pv.data(), width, 0xbcbc);
        std::fill_n(v.data() + last, width, 0x3f80);
        ImageTensor::KV prefix{gpu.upload(pk), gpu.upload(pv)}, current{gpu.upload(k), gpu.upload(v)};
        auto query = gpu.upload(q), ends = gpu.upload(std::vector<unsigned>(rows, rows));
        auto zero = gpu.upload(std::vector<uint16_t>(rows * width));
        std::printf("Ordered cached SDPA midpoint ");
        compare([&](bool fast) {
            return fast ? gpu.attention(query, current, ends, rows, 1, 1, prefix, cached, true, true, true, true)
                        : zero;
        });
    }
    {
        // Uniform scores. Four-way PV cancels 2^30 before adding 1.
        // The 33rd value must enter lane zero before the final reduction.
        constexpr unsigned rows = 35, width = 128;
        std::vector<uint16_t> values(rows * width), expected(rows * width);
        std::vector<unsigned> ends(rows, 32);
        ends.back() = 33;
        for (unsigned j = 0; j < width; ++j) {
            values[j] = 0x4e80;
            values[width + j] = 0x3f80;
            values[4 * width + j] = 0xce80;
            values[32 * width + j] = 0x4200;
            if (j == 0) {
                values[width] = 0xce80;
                values[4 * width] = 0;
                values[32 * width] = 0x3f80;
            }
            for (unsigned r = 0; r < rows; ++r)
                expected[r * width + j] = j == 0 ? 0 : (ends[r] == 32 ? 0x3d00 : 0x3f80);
        }
        auto zero = gpu.upload(std::vector<uint16_t>(rows * width));
        auto mask = gpu.upload(ends), target = gpu.upload(expected);
        ImageTensor::KV kv{zero, gpu.upload(values)};
        std::printf("Ordered PV cancellation ");
        compare([&](bool fast) {
            return fast ? gpu.attention(zero, kv, mask, rows, 1, 1, {}, 0, false, true, true) : target;
        });
    }
    // With 34/35 physical columns, the second/third scalar tail item
    // cancels 2^32 in accumulator zero before the small other lane is
    // added. With 36 columns the same visible keys belong to a full
    // four-column group, so adding the small term first loses it.
    for (unsigned visible : {34u, 35u}) {
        for (unsigned rows : {visible, 36u}) {
            constexpr unsigned width = 128;
            std::vector<uint16_t> values(rows * width);
            std::fill_n(values.data(), width, 0x4f80);
            std::fill_n(values.data() + (visible - 33) * width, width,
                        uint16_t(std::bit_cast<unsigned>(float(visible)) >> 16));
            std::fill_n(values.data() + (visible - 1) * width, width, 0xcf80);
            auto zero = gpu.upload(std::vector<uint16_t>(rows * width));
            auto mask = gpu.upload(std::vector<unsigned>(rows, visible));
            auto target = gpu.upload(std::vector<uint16_t>(rows * width, rows == visible ? 0x3f80 : 0));
            ImageTensor::KV kv{zero, gpu.upload(values)};
            std::printf("Ordered PV tail %u/%u ", visible, rows);
            compare([&](bool fast) {
                return fast ? gpu.attention(zero, kv, mask, rows, 1, 1, {}, 0, false, true, true) : target;
            });
        }
    }
    {
        // Cancellation at each reduction boundary, plus a partial four-row tile.
        constexpr unsigned m = 5, k = 4096, n = 64;
        std::vector<uint16_t> x(m * k), w(n * k + 2), expected(m * n);
        auto bf = [](float f) { return uint16_t(std::bit_cast<unsigned>(f) >> 16); };
        for (unsigned r = 0; r < m; ++r) {
            std::fill_n(x.data() + r * k, k, bf(float(r + 1)));
        }
        for (unsigned c = 0; c < n; ++c) {
            auto col = w.data() + 2 + c * k;
            col[0] = bf(0x1p30f);
            col[1u << (c % 6)] = bf(1.f);
            col[2 + c] = bf(-0x1p30f);
            for (unsigned r = 0; r < m; ++r) {
                float a[32]{};
                for (unsigned t = 0; t < k; ++t)
                    a[t % 32] += float(r + 1) * std::bit_cast<float>(unsigned(col[t]) << 16);
                for (unsigned stride : {16, 8, 4})
                    for (unsigned j = 0; j < stride; ++j) a[j] += a[j + stride];
                expected[r * n + c] = bf((a[0] + a[1]) + (a[2] + a[3]));
            }
        }
        auto input = gpu.upload(x), weight = gpu.upload(w), target = gpu.upload(expected);
        std::printf("BF16 dot32 cancellation ");
        compare([&](bool fast) { return fast ? gpu.project_dot32(input, {weight, 4}, m, k, n) : target; });
    }
    {
        // 1 + 2^-8 is halfway between BF16 values. Rounding before adding
        // the skip gives zero, whereas a single final rounding gives 2^-8.
        constexpr unsigned m = 5, k = 32, n = 16;
        auto input = gpu.upload(std::vector<uint16_t>(m * k, 0x3f80));
        std::vector<uint16_t> w(n * k);
        for (unsigned j = 0; j < n; ++j) {
            w[j * k] = 0x3f80;
            w[j * k + 1] = 0x3b80;
        }
        auto weight = gpu.upload(w);
        auto skip = gpu.upload(std::vector<uint16_t>(m * n, 0xbf80));
        auto target = gpu.upload(std::vector<uint16_t>(m * n, 0));
        std::printf("BF16 dot32 residual ");
        compare([&](bool fast) { return fast ? gpu.project_dot32(input, {weight, 0}, m, k, n, skip) : target; });
    }
    for (unsigned width : {128u, 4096u}) {
        // Match the ARM reference's three reduction levels and both BF16 stores.
        const unsigned rows = width == 128 ? 1024 : 35;
        std::mt19937 rng(2329);
        auto bf = [](float f) {
            auto bits = std::bit_cast<unsigned>(f);
            return uint16_t((bits + 0x7fff + ((bits >> 16) & 1)) >> 16);
        };
        auto fp = [](uint16_t b) { return std::bit_cast<float>(unsigned(b) << 16); };
        std::vector<uint16_t> x(rows * width), gain(width), expected(x.size());
        for (auto& g : gain) g = bf(std::uniform_real_distribution<float>(0.5f, 2.f)(rng));
        for (unsigned r = 0; r < rows; ++r) {
            float sums[16]{};
            for (unsigned start = 0; start < width; start += 256) {
                float block[16]{};
                for (unsigned i = start; i < std::min(start + 256, width); ++i) {
                    auto& a = x[r * width + i];
                    a = r ? bf(std::uniform_real_distribution<float>(-1.f, 1.f)(rng)) : 0;
                    block[i % 16] += fp(a) * fp(a);
                }
                for (unsigned j = 0; j < 16; ++j) sums[j] += block[j];
            }
            float total = 0;
            for (unsigned j = 0; j < 4; ++j)
                total += sums[j] + sums[j + 4] + sums[j + 8] + sums[j + 12];
            float scale = 1.f / std::sqrt(total / float(width) + 1e-6f);
            for (unsigned i = 0; i < width; ++i)
                expected[r * width + i] = bf(fp(bf(fp(x[r * width + i]) * scale)) * fp(gain[i]));
        }
        auto input = gpu.upload(x), weight = gpu.upload(gain), target = gpu.upload(expected);
        std::printf("Ordered RMS%u ", width);
        compare([&](bool fast) { return fast ? gpu.rms_ordered(input, weight, rows, width) : target; });
    }
    for (unsigned m : {256, 1024, 4096}) {
        constexpr unsigned heads = 32, prefix = 21;
        auto q = init(m * heads * 128), ends = gpu.upload(std::vector<unsigned>(m, m));
        ImageTensor::KV kv{init(m * heads * 128), init(m * heads * 128)},
            history{init(prefix * heads * 128), init(prefix * heads * 128)};
        std::printf("sdpa %u ", m);
        unsetenv("KS_IMAGE_MMA");
        compare([&](bool fast) { return gpu.attention(q, kv, ends, m, heads, heads, history, prefix, fast); });
        if (m == 256) {
            std::printf("Invalid MMA switch %u ", m);
            compare([&](bool fast) {
                setenv("KS_IMAGE_MMA", fast ? "10" : "0", 1);
                return gpu.attention(q, kv, ends, m, heads, heads, history, prefix, true);
            });
        }
        std::printf("mma %u ", m);
        compare(
            [&](bool fast) {
                if (fast) {
                    setenv("KS_IMAGE_MMA", "1", 1);
                } else {
                    unsetenv("KS_IMAGE_MMA");
                }
                return gpu.attention(q, kv, ends, m, heads, heads, history, prefix, true);
            },
            true);
        unsetenv("KS_IMAGE_MMA");
    }
    {
        // Exercise both sides of the 32-key tile boundary, including an
        // empty history. Nonzero tail values expose duplicated padding.
        const auto saved = gen;
        constexpr unsigned m = 96, heads = 4, kvheads = 2;
        auto q = init(m * heads * 128), ends = gpu.upload(std::vector<unsigned>(m, m));
        ImageTensor::KV kv{init(m * kvheads * 128), init(m * kvheads * 128)};
        for (unsigned prefix : {0, 1, 31, 32, 33, 63, 65}) {
            ImageTensor::KV history{};
            if (prefix) {
                history = {init(prefix * kvheads * 128), init(prefix * kvheads * 128)};
            }
            std::printf("grouped mma prefix %u ", prefix);
            compare([&](bool mma) {
                setenv("KS_IMAGE_MMA", mma ? "1" : "0", 1);
                return gpu.attention(q, kv, ends, m, heads, kvheads, history, prefix, true);
            }, true);
        }
        unsetenv("KS_IMAGE_MMA");
        gen = saved;
    }
    {
        // Equal scores give the exact mean. Exercise the smallest query
        // tile and a prefix ending in a single nonzero, unpadded value.
        constexpr unsigned m = 32, prefix = 33, heads = 2, width = 128;
        auto q = gpu.upload(std::vector<uint16_t>(m * heads * width));
        auto ends = gpu.upload(std::vector<unsigned>(m, m + prefix));
        auto zeros = gpu.upload(std::vector<uint16_t>(prefix * width));
        std::vector<uint16_t> values(prefix * width);
        std::fill_n(values.end() - width, width, 0x4282); // BF16 65
        ImageTensor::View out;
        setenv("KS_IMAGE_MMA", "1", 1);
        auto pv = gpu.upload(values);
        gpu.batch([&] {
            out = gpu.attention(q, {zeros, zeros}, ends, m, heads, 1, {zeros, pv}, prefix, true);
        });
        unsetenv("KS_IMAGE_MMA");
        auto bits = static_cast<const uint16_t*>(out->contents());
        pass &= std::all_of(bits, bits + m * heads * width, [](uint16_t b) { return b == 0x3f80; });
    }
    // Cover the prefix boundary and equal softmax scores with grouped KV heads.
    for (unsigned prefix : {0, 1, 2, 3, 30, 31, 32}) {
        constexpr unsigned m = 72, heads = 4, kvheads = 2;
        auto q = prefix ? init(m * heads * 128) : gpu.upload(std::vector<uint16_t>(m * heads * 128));
        auto ends = gpu.upload(std::vector<unsigned>(m, m));
        ImageTensor::KV kv{init(m * kvheads * 128), init(m * kvheads * 128)}, history{};
        if (prefix) {
            history = {init(prefix * kvheads * 128), init(prefix * kvheads * 128)};
        }
        std::printf("grouped sdpa prefix %u ", prefix);
        compare([&](bool fast) { return gpu.attention(q, kv, ends, m, heads, kvheads, history, prefix, fast); });
    }
    // Exercise a multiple of four that is not a multiple of eight, with an odd prefix.
    {
        auto before = gen;
        constexpr unsigned m = 68, heads = 4, kvheads = 2, prefix = 3;
        auto q = init(m * heads * 128), ends = gpu.upload(std::vector<unsigned>(m, m));
        ImageTensor::KV kv{init(m * kvheads * 128), init(m * kvheads * 128)},
            history{init(prefix * kvheads * 128), init(prefix * kvheads * 128)};
        std::printf("grouped sdpa four-row tail ");
        compare([&](bool fast) { return gpu.attention(q, kv, ends, m, heads, kvheads, history, prefix, fast); });
        gen = before;
    }
    // Compare both rounding boundaries and adjacent-pair RoPE at DiT widths.
    auto saved = gen;
    for (unsigned m : {21, 1024, 4096}) {
        constexpr unsigned heads = 32;
        auto x = init(m * heads * 128), gain = init(128), phase = init(m * 128, true);
        std::printf("rms rope %u ", m);
        compare([&](bool fast) {
            if (fast) {
                return gpu.rms_rope128(x, gain, phase, m, heads);
            }
            auto y = gpu.norm(x, gain, m * heads, 128);
            gpu.rotate(y, phase, m, heads, false);
            return y;
        });
    }
    gen = saved;
    // Exercise nonzero page offsets and retain the mapping after the
    // Tensor dies. Use the executable as a read-only source of test bytes.
    {
        auto file = engine::MappedFile::open(argv[0]);
        if (!file || (*file)->size() < (1u << 20) + 16) {
            puts("file unavailable");
            return 1;
        }
        engine::Tensor t{"weight", engine::DType::bf16, {128, 4096}, 8, 1u << 20, *file};
        auto mapped = gpu.projection_weight(t);
        const auto* data = static_cast<const std::byte*>(mapped.view->contents()) + mapped.offset;
        if (mapped.mapped && data != t.data().data()) {
            puts("pointer differs");
            return 1;
        }
        if (std::memcmp(data, t.data().data(), t.bytes)) {
            return 1;
        }
        t.offset = 10;
        auto copied = gpu.projection_weight(t);
        if (copied.mapped || std::memcmp(copied.view->contents(), t.data().data(), t.bytes)) {
            return 1;
        }
        std::weak_ptr<const engine::MappedFile> lifetime = t.owner;
        t.owner.reset();
        file->reset();
        if (mapped.mapped && lifetime.expired()) {
            puts("expired");
            return 1;
        }
        std::printf("mapped weight %s, unaligned copy exact\n", mapped.mapped ? "shared" : "fallback");
    }
    // Build panel32 fixtures independently in destination order, with a
    // non-zero binding offset to exercise mmap subranges.
    auto panel32 = [&](ImageTensor::ProjectionWeight w, unsigned k, unsigned n) {
        auto src = static_cast<const uint16_t*>(w.view->contents()) + w.offset / 2;
        std::vector<uint16_t> out(8);
        if (w.scales) {
            auto scales = static_cast<const uint16_t*>(w.scales->contents());
            auto biases = static_cast<const uint16_t*>(w.biases->contents());
            out.reserve(8 + n * k / 64 * 18);
            for (unsigned c = 0; c < n; c += 32) {
                for (unsigned d = 0; d < k; d += 128) {
                    for (unsigned i = 0; i < 64; ++i) {
                        unsigned g = (c + i / 2) * (k / 64) + d / 64 + i % 2;
                        out.insert(out.end(), src + g * 16, src + g * 16 + 16);
                        out.push_back(scales[g]);
                        out.push_back(biases[g]);
                    }
                }
            }
        } else {
            out.reserve(8 + n * k);
            for (unsigned c = 0; c < n; c += 32) {
                for (unsigned d = 0; d < k; ++d) {
                    for (unsigned i = 0; i < 32; ++i) {
                        out.push_back(src[(c + i) * k + d]);
                    }
                }
            }
        }
        return ImageTensor::ProjectionWeight{gpu.upload(out), 16};
    };
    {
        constexpr unsigned k = 4096, n = 12288;
        auto g = init(n * k + 4), u = init(n * k + 6);
        auto pg = panel32({g, 8}, k, n), pu = panel32({u, 12}, k, n);
        for (unsigned m : {21, 257, 1024, 4096}) {
            auto x = init(m * k);
            std::printf("panel32 BF16 swiglu %u ", m);
            compare([&](bool fast) {
                if (!fast) {
                    return gpu.project_swiglu(x, {g, 8}, {u, 12}, m, k, n);
                }
                auto y = gpu.panel_project(x, pg, m, k, n, false);
                return gpu.panel_project(x, pu, m, k, n, false, y);
            });
            std::printf("swiglu %u ", m);
            compare([&](bool fast) {
                if (fast) {
                    return gpu.project_swiglu(x, {g, 8}, {u, 12}, m, k, n);
                }
                auto y = gpu.project(x, g, m, k, n, 0, {}, {}, 8);
                gpu.silu(y, gpu.project(x, u, m, k, n, 0, {}, {}, 12));
                return y;
            });
        }
    }
    gen = saved;
    for (unsigned k : {4096, 12288}) {
        constexpr unsigned n = 4096;
        auto w = init(k * n + 4), mod = init(4 * n);
        ImageTensor::ProjectionWeight down{};
        if (k == 12288) {
            down = panel32({w, 8}, k, n);
        }
        for (unsigned m : {21, 256, 257, 1024, 4096}) {
            auto input = init(m * k), residual = init(m * n);
            if (k == 12288) {
                std::printf("panel32 BF16 down %u ", m);
                compare([&](bool fast) {
                    auto x = gpu.temp(m * n * 2);
                    gpu.copy(residual, x, m * n);
                    if (fast) {
                        return gpu.panel_project(input, down, m, k, n, false, x, mod);
                    }
                    gpu.project_gated_add(x, input, {w, 8}, mod, k, m, k);
                    return x;
                });
            }
            std::printf("gated projection %u x %u ", m, k);
            compare([&](bool fast) {
                auto x = gpu.temp(m * n * 2);
                gpu.copy(residual, x, m * n);
                if (fast) {
                    gpu.project_gated_add(x, input, {w, 8}, mod, k, m, k);
                } else {
                    gpu.gated_add(x, gpu.project(input, w, m, k, n, 0, {}, {}, 8), mod, n, k);
                }
                return x;
            });
        }
    }
    gen = saved;
    // Independent low-nibble-first reference, including a partial SIMD tile,
    // a nonzero mapped offset, signed scales and a second group per row.
    {
        constexpr unsigned k = 128, n = 48;
        auto bits = [](float x) { return uint16_t(std::bit_cast<unsigned>(x) >> 16); };
        std::vector<uint32_t> codes(2 + n * k / 8);
        std::vector<uint16_t> dense(n * k), scales, biases;
        for (unsigned i = 0; i < n * k / 64; ++i) {
            float scale = (i % 2 ? -1.f : 1.f) / 16.f, bias = float(int(i % 9) - 4) / 8.f;
            scales.push_back(bits(scale));
            biases.push_back(bits(bias));
            for (unsigned j = 0; j < 64; ++j) {
                unsigned q = gen() & 15, idx = i * 64 + j;
                codes[2 + idx / 8] |= q << (4 * (idx % 8));
                dense[idx] = bits(scale * q + bias);
            }
        }
        ImageTensor::ProjectionWeight w{gpu.upload(codes), 8, false, gpu.upload(scales), gpu.upload(biases)};
        auto ref = gpu.upload(dense);
        std::vector<unsigned> ids{47, 0, 21, 21};
        std::vector<uint16_t> selected;
        for (auto row : ids) {
            selected.insert(selected.end(), dense.begin() + row * k, dense.begin() + (row + 1) * k);
        }
        std::printf("MLX Q4 gather ");
        compare([&](bool fast) { return fast ? gpu.gather_q4(w, k, n, ids) : gpu.upload(selected); });
        std::printf("MLX Q4 grid ");
        compare([&](bool fast) { return fast ? gpu.gather_q4(w, k, n) : ref; });
        // The second four-row store in the last eight-row tile has one valid row.
        {
            auto saved_rng = gen;
            auto x = init(13 * k);
            gen = saved_rng;
            std::printf("Q4 ordered dot partial tile without residual ");
            compare([&](bool fast) {
                return gpu.project_dot32(x, fast ? w : ImageTensor::ProjectionWeight{ref}, 13, k, n);
            });
        }
        for (unsigned m : {1, 64, 65}) {
            auto x = init(m * k), bias = init(n), skip = init(m * n);
            std::printf("Q4 vs decoded BF16 ordered dot %u ", m);
            ImageTensor::ProjectionWeight decoded{ref};
            compare([&](bool fast) { return gpu.project_dot32(x, fast ? w : decoded, m, k, n, skip); });
            std::printf("MLX Q4 projection %u ", m);
            compare([&](bool fast) {
                return fast ? gpu.project_weight(x, w, m, k, n, 1, bias, skip)
                            : gpu.project(x, ref, m, k, n, 1, bias, skip);
            });
        }
        try {
            gpu.gather_q4(w, k, n, {n});
            return 1;
        }
        catch (const std::runtime_error&) {
        }
        try {
            auto invalid = w;
            invalid.biases = init(1);
            gpu.gather_q4(invalid, k, n);
            return 1;
        }
        catch (const std::runtime_error&) {
        }
    }
    // Compare real DiT widths against the fused affine reference. Mixed
    // signs, nonzero offsets and disjoint gate/up weights expose indexing errors.
    for (unsigned m : {1024, 4096}) {
        constexpr unsigned n = 4096, wide = 12288;
        auto packed = [&](unsigned k, unsigned cols, unsigned words) {
            std::vector<uint32_t> codes(size_t(k) * cols / 8 + words);
            for (auto& word : codes) {
                word = gen();
            }
            return ImageTensor::ProjectionWeight{
                gpu.upload(codes), words * 4u, false, init(k * cols / 64), init(k * cols / 64)};
        };
        auto reference = [&](ImageTensor::View x, const ImageTensor::ProjectionWeight& w, unsigned k, unsigned cols) {
            auto y = gpu.temp(m * cols * 2);
            gpu.run("tensor_image_q4",
                    {x, w.view, w.scales, w.biases, x, x, y},
                    {m, k, cols, 0},
                    (m / 64) * (cols / 32) * 128,
                    128,
                    0,
                    0,
                    {},
                    w.offset);
            return y;
        };
        auto x = init(m * n), mod = init(4 * n);
        auto q = packed(n, n, 2);
        if (m == 1024) {
            auto activation = init(64 * n);
            std::printf("Q4 64-row attention projection SIMD vs MPP ");
            compare([&](bool fast) {
                if (fast) return gpu.project_weight(activation, q, 64, n, n);
                auto y = gpu.temp(64 * n * 2);
                gpu.run("tensor_image_q4", {activation, q.view, q.scales, q.biases, activation, activation, y},
                        {64, n, n, 0}, (n / 32) * 128, 128, 0, 0, {}, q.offset);
                return y;
            });
            ImageTensor::Dot32Rows rows;
            std::printf("Q4 ordered paired columns vs interleaved rows ");
            compare([&](bool fast) {
                if (fast) return gpu.project_dot32(activation, q, 64, n, n, {}, &rows);
                auto y = gpu.temp(64 * n * 2);
                gpu.run("tensor_q4_dot32_x2", {activation, q.view, y, activation, q.scales, q.biases},
                        {64, n, n, 0}, (64 / 8) * (n / 2) * 32, 32, 0, 0, {}, q.offset);
                return y;
            });
            std::printf("Q4 ordered 8 vs 16 rows, shared activation ");
            compare([&](bool wide) { return gpu.project_dot32(activation, q, 64, n, n, {}, &rows, wide); });
        }
        std::printf("MLX Q4 attention projection %u ", m);
        compare([&](bool fast) { return fast ? gpu.project_weight(x, q, m, n, n) : reference(x, q, n, n); });
        auto gate = packed(n, wide, 2), up = packed(n, wide, 3);
        if (m == 1024) {
            const auto saved = gen;
            auto narrow_x = init(64 * n), wide_x = init(64 * wide);
            auto down = packed(wide, n, 1);
            std::printf("Q4 ordered 8 vs 16 rows, MLP gate ");
            compare([&](bool use16) { return gpu.project_dot32(narrow_x, gate, 64, n, wide, {}, nullptr, use16); });
            std::printf("Q4 ordered 8 vs 16 rows, MLP down with residual ");
            compare([&](bool use16) { return gpu.project_dot32(wide_x, down, 64, wide, n, narrow_x, nullptr, use16); });
            if (gpu.device->supportsFamily(MTL::GPUFamilyApple9)) {
                ImageTensor::Dot32MmaRows shared;
                auto check_mma = [&](const char* name, auto input, const auto& weight, unsigned k, unsigned cols) {
                    ImageTensor::Dot32Matrix matrix{};
                    gpu.batch([&] { matrix = gpu.pack_dot32_matrix(weight, k, cols); });
                    std::printf("%s ordered vs MMA %s ", weight.scales ? "Q4" : "BF16", name);
                    compare([&](bool mma) {
                        return mma ? gpu.project_dot32_mma(input, matrix, 64, &shared)
                                   : gpu.project_dot32(input, weight, 64, k, cols, {}, nullptr, true);
                    });
                };
                check_mma("QKV", narrow_x, q, n, n);
                check_mma("gate", narrow_x, gate, n, wide);
                check_mma("up", narrow_x, up, n, wide);
                check_mma("down", wide_x, down, wide, n);
                auto bf16 = [&](unsigned k, unsigned cols) {
                    return ImageTensor::ProjectionWeight{init(size_t(k) * cols + 2), 4};
                };
                // The condition prefix and denoising share the same mapped weight.
                // Vary logical rows within one padded tile to exercise reuse.
                auto original = bf16(n, n);
                ImageTensor::Dot32Matrix matrix{};
                gpu.batch([&] { matrix = gpu.pack_dot32_matrix(original, n, n); });
                auto mapped = gpu.temp(matrix.packed->length() + 16);
                std::memcpy(static_cast<std::byte*>(mapped->contents()) + 8,
                            matrix.packed->contents(), matrix.packed->length());
                for (unsigned count : {21u, 23u, 64u}) {
                    std::printf("BF16 prepacked offset, %u rows ", count);
                    compare([&](bool direct) {
                        return direct ? gpu.project_dot32_mma(narrow_x, {mapped, n, n, 8}, count, &shared)
                                      : gpu.project_dot32(narrow_x, original, count, n, n);
                    });
                }
                check_mma("QKV", narrow_x, bf16(n, n), n, n);
                check_mma("gate/up", narrow_x, bf16(n, wide), n, wide);
                check_mma("down", wide_x, bf16(wide, n), wide, n);
            }
            gen = saved;
        }
        auto pg = panel32(gate, n, wide), pu = panel32(up, n, wide);
        for (unsigned rows : {21u, m}) {
            std::printf("panel32 Q4 swiglu %u ", rows);
            compare([&](bool fast) {
                if (!fast) {
                    return gpu.project_swiglu(x, gate, up, rows, n, wide);
                }
                auto y = gpu.panel_project(x, pg, rows, n, wide, true);
                return gpu.panel_project(x, pu, rows, n, wide, true, y);
            });
        }
        setenv("KS_IMAGE_Q4_SWIGLU", "1", 1);
        std::printf("Q4 two-pass vs fused %u ", m);
        compare([&](bool fast) {
            if (fast) {
                return gpu.project_swiglu(x, gate, up, m, n, wide);
            }
            auto y = gpu.project_weight(x, gate, m, n, wide);
            gpu.q4_tile("image_q4_swiglu", x, up, y, m, n, wide);
            return y;
        });
        std::printf("MLX Q4 SwiGLU %u ", m);
        compare([&](bool fast) {
            if (fast) {
                return gpu.project_swiglu(x, gate, up, m, n, wide);
            }
            auto y = reference(x, gate, n, wide);
            gpu.silu(y, reference(x, up, n, wide));
            return y;
        });
        unsetenv("KS_IMAGE_Q4_SWIGLU");
        for (unsigned k : {n, wide}) {
            auto input = init(m * k);
            const auto& w = k == n ? q : gate;
            std::printf("MLX Q4 gated projection %u x %u ", m, k);
            compare([&](bool fast) {
                auto y = gpu.temp(m * n * 2);
                gpu.copy(x, y, m * n);
                if (fast) {
                    gpu.project_gated_add(y, input, w, mod, k, m, k);
                } else {
                    gpu.gated_add(y, reference(input, w, k, n), mod, n, k, true);
                }
                return y;
            });
        }
    }
    gen = saved;
    for (unsigned c : {4, 32}) {
        constexpr unsigned n = 32, w = 16;
        auto x = init(w * w * c, true), weight = init(9 * c * n, true), bias = init(n, true);
        auto src = static_cast<const float*>(weight->contents());
        std::vector<float> ohwi(9 * c * n);
        for (unsigned i = 0; i < ohwi.size(); ++i) {
            ohwi[i] = src[(i / (9 * c) * c + i % c) * 9 + i / c % 9];
        }
        auto transposed = gpu.upload(ohwi);
        std::printf("MLX OHWI %u ", c);
        compare([&](bool fast) {
            return gpu.conv({x, w, w, c}, fast ? transposed : weight, bias, n, 3, ImageTensor::Sampling::same, fast).x;
        });
    }
    gen = saved;
    using Mode = ImageTensor::Sampling;
    auto conv = [&](unsigned w, unsigned h, unsigned c, unsigned n, unsigned k, Mode mode) {
        auto x = init(w * h * c, true), weight = init(k * k * c * n, true), bias = init(n, true);
        unsigned pixels = w * h;
        if (mode == Mode::up) {
            pixels *= 4;
        }
        if (mode == Mode::down) {
            pixels /= 4;
        }
        std::printf("conv %ux%u %u->%u k%u mode%u ", w, h, c, n, k, unsigned(mode));
        compare([&](bool fast) {
            if (fast) {
                return gpu.conv({x, w, h, c}, weight, bias, n, k, mode).x;
            }
            auto y = gpu.temp(size_t(pixels) * n * 4);
            gpu.run("tensor_conv2d_f32",
                    {x, weight, bias, y},
                    {w, h, c, n | (k << 16) | (unsigned(mode) << 20)},
                    size_t((pixels + 15) / 16) * ((n + 15) / 16) * 32,
                    32);
            return y;
        });
    };
    for (unsigned c : {1152, 576, 288, 144}) {
        unsigned w = 512 * 144 / c;
        conv(w, w, c, c, 3, Mode::same);
        if (c != 144) {
            conv(w / 2, w / 2, c, c, 3, Mode::up);
        }
    }
    conv(34, 38, 96, 192, 3, Mode::down);
    conv(17, 19, 64, 34, 1, Mode::same);
    return pass ? 0 : 1;
}
