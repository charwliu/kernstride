/** @file
 * @brief 小形状Qwen MoE测试夹具、CPU参考与完整位比较；不执行GPU作业。 */
#pragma once
#include <algorithm>
#include <array>
#include <bit>
#include <cfenv>
#include <cmath>
#include <cstring>
#include <fstream>
#include <map>
#include <print>
#include <stdexcept>
#include "kernstride/activation_quant.hpp"
#include "kernstride/metal_matvec.hpp"
#include "kernstride/pointwise.hpp"
#include "runtime.hpp"
namespace {
using namespace engine;
/** @brief 检查。 @param ok 条件。 @param text 描述。 */
inline void check(bool ok, std::string_view text) {
    require(ok, ErrorCode::numerical, text);
}
/** @brief 提取成功。 @tparam T 类型。 @param r 结果。 @return 值。 */
template <class T>
T take(Result<T> r) {
    if (!r) {
        fail(r.error().code, r.error().message);
    }
    return std::move(*r);
}
/** @brief 拒绝分类。 @tparam T 类型。 @param r 结果。 @param code 分类。 */
template <class T>
inline void rejected(Result<T> r, ErrorCode code) {
    check(!r && r.error().code == code, "MoE rejection code");
}
/** @brief 原始位。 @param x 值。 @return 位。 */
inline uint32_t bits(float x) {
    return std::bit_cast<uint32_t>(x);
}
/** @brief 完整位比较。 @param a 实际。 @param b 参考。 @param label 标记。 */
inline void exact(std::span<const float> a, std::span<const float> b, std::string_view label) {
    check(a.size() == b.size(), "MoE array size");
    for (size_t i = 0; i < a.size(); ++i) {
        require(bits(a[i]) == bits(b[i]),
                ErrorCode::numerical,
                std::format("{} index={} actual={:08x} expected={:08x}", label, i, bits(a[i]), bits(b[i])));
    }
}
/** @brief 原始矩阵及形状。 */
struct Raw {
    DType type;                   ///< 量化存储格式。
    uint64_t rows,                ///< 物理矩阵行数。
        columns;                  ///< 物理矩阵列数。
    std::vector<std::byte> bytes; ///< 完整原始量化权重。
};
/** @brief 一组固定小形状权重与输入。 */
struct Fixture {
    std::string label;               ///< 夹具的稳定名称。
    gpu::MetalQwenMoeShape shape;    ///< 小形状MoE配置。
    std::array<Raw, 8> weights;      ///< 路由、专家和共享八份权重。
    std::vector<float> input;        ///< 原始F32输入。
    bool zero_discriminator = false; ///< 是否校验从正零开始的顺序聚合。
};
/** @brief 写F16字。 @param bytes 目标。 @param at 偏移。 @param word 原始位。 */
inline void half(std::vector<std::byte>& bytes, size_t at, uint16_t word) {
    bytes[at] = std::byte(word & 255);
    bytes[at + 1] = std::byte(word >> 8);
}
/** @brief 生成有限固定原始权重。 @param type 类型。 @param rows 行。 @param columns 列。 @param state 随机状态。
 * @return 矩阵。 */
inline Raw raw(DType type, uint64_t rows, uint64_t columns, uint32_t& state) {
    Raw r{type, rows, columns, {}};
    const auto info = type_info(type);
    check(columns % info.block_elements == 0, "MoE fixture block width");
    r.bytes.resize(rows * (columns / info.block_elements) * info.block_bytes);
    const auto next = [&] {
        state = state * 1664525u + 1013904223u;
        return state;
    };
    if (type == DType::f32) {
        for (size_t i = 0; i < rows * columns; ++i) {
            const float x = float(int(next() % 17) - 8) / 32;
            std::memcpy(r.bytes.data() + i * 4, &x, 4);
        }
    } else {
        for (auto& b : r.bytes) {
            b = std::byte(next() >> 24);
        }
        for (size_t block = 0; block < rows * columns / info.block_elements; ++block) {
            const size_t at = block * info.block_bytes;
            half(r.bytes, at + (type == DType::q6_k ? 208 : 0), block % 2 ? 0x8800 : 0x0800);
            if (type == DType::q4_k || type == DType::q5_k) {
                half(r.bytes, at + 2, 0x0800);
            }
        }
    }
    return r;
}
/** @brief 小形状计划及初始+0可判别夹具。 @return 完整计划。 */
inline std::vector<Fixture> fixtures() {
    std::vector<Fixture> all;
    uint32_t state = 0x734a92c1;
    const auto add = [&](std::string label, gpu::MetalQwenMoeShape s, std::array<DType, 6> types, bool ties) {
        Fixture f{std::move(label),
                  s,
                  {raw(DType::f32, s.experts, s.hidden, state),
                   raw(types[0], uint64_t(s.experts) * s.expert_hidden, s.hidden, state),
                   raw(types[1], uint64_t(s.experts) * s.expert_hidden, s.hidden, state),
                   raw(types[2], uint64_t(s.experts) * s.hidden, s.expert_hidden, state),
                   raw(types[3], s.shared_hidden, s.hidden, state),
                   raw(types[4], s.shared_hidden, s.hidden, state),
                   raw(types[5], s.hidden, s.shared_hidden, state),
                   raw(DType::f32, 1, s.hidden, state)},
                  std::vector<float>(s.hidden)};
        for (size_t i = 0; i < f.input.size(); ++i) {
            f.input[i] = float(int((i * 29 + 7) % 37) - 18) / 64;
        }
        if (ties) {
            std::ranges::fill(f.weights[0].bytes, std::byte{0});
        }
        all.push_back(std::move(f));
    };
    const std::array<DType, 6> q8{DType::q8_0, DType::q8_0, DType::q8_0, DType::q8_0, DType::q8_0, DType::q8_0};
    add("q8-small32", {32, 32, 32, 5, 3}, q8, false);
    add("q8-small64-ties24", {64, 32, 64, 24, 8}, q8, true);
    add("qwen-q4-q5-q8",
        {256, 256, 256, 9, 3},
        {DType::q4_k, DType::q4_k, DType::q5_k, DType::q8_0, DType::q8_0, DType::q8_0},
        false);
    add("mixed-q6-full-topk",
        {256, 256, 256, 3, 3},
        {DType::q6_k, DType::q5_k, DType::q4_k, DType::q6_k, DType::q4_k, DType::q8_0},
        true);
    add("initial-plus-zero-discriminator",
        {256, 256, 256, 2, 2},
        {DType::q4_k, DType::q4_k, DType::q4_k, DType::q8_0, DType::q8_0, DType::q8_0},
        true);
    auto& f = all.back();
    f.zero_discriminator = true;
    std::ranges::fill(f.input, 0x1p-46f);
    for (auto& w : f.weights) {
        std::ranges::fill(w.bytes, std::byte{0});
    }
    for (size_t expert = 0; expert < 2; ++expert) {
        for (size_t which : {size_t(1), size_t(2)}) {
            for (size_t local : {size_t(0), size_t(32)}) {
                auto& b = f.weights[which].bytes;
                const size_t at = (expert * 256 + local) * 144;
                half(b, at, 1);
                const uint8_t scale = local == 32 && which == 2 ? 2 : 1, code = local == 32 ? 8 : 1;
                for (size_t g = 0; g < 4; ++g) {
                    b[at + 4 + g] = std::byte(scale);
                    b[at + 12 + g] = std::byte(scale);
                }
                for (size_t i = 16; i < 144; ++i) {
                    b[at + i] = std::byte(code | (code << 4));
                }
            }
        }
        for (size_t row = 0; row < 256; ++row) {
            auto& b = f.weights[3].bytes;
            const size_t at = (expert * 256 + row) * 144;
            half(b, at + 2, 1);
            b[at + 8] = std::byte{1};
        }
    }
    return all;
}
/** @brief CPU完整阶段参考。 */
struct Reference {
    std::map<std::string, std::vector<float>> stages; ///< 以阶段名索引的完整CPU数组。
    std::vector<float> output;                        ///< CPU块出口。
    std::vector<uint32_t> ids;                        ///< CPU参考选中专家顺序。
};
/** @brief 使用独立公开CPU算子构造逐阶段参考。 @param f 夹具。 @return 阶段。 */
inline Reference reference(const Fixture& f) {
    Reference r;
    const auto& s = f.shape;
    const auto project = [&](size_t i, std::span<const float> x, uint64_t first = 0, uint64_t count = 0) {
        const auto& w = f.weights[i];
        if (!count) {
            count = w.rows - first;
        }
        const size_t stride = w.bytes.size() / w.rows;
        const auto data = std::span(w.bytes).subspan(first * stride, count * stride);
        if (w.type == DType::f32) {
            return take(cpu::matvec(w.type, data, count, w.columns, x, cpu::DotReduction::arm_fma16));
        }
        return take(cpu::matvec_q8(w.type, data, count, w.columns, x, cpu::Q8Reduction::packed));
    };
    auto scores = project(0, f.input);
    auto selected = take(moe::route(scores,
                                    s.selected,
                                    moe::RoutingMath::arm_vector,
                                    moe::WeightPolicy::normalized_selected,
                                    moe::ExpertOrder::llvm23_reference_argsort));
    r.ids = selected.experts;
    r.stages["ffn_moe_logits"] = scores;
    r.stages["ffn_moe_probs"] = selected.probabilities;
    r.stages["ffn_moe_weights_norm"] = selected.weights;
    r.stages["ffn_moe_topk"] = std::vector<float>(r.ids.begin(), r.ids.end());
    std::vector<float> outputs;
    const auto append = [&](std::string key, const std::vector<float>& v) {
        auto& dst = r.stages[key];
        dst.insert(dst.end(), v.begin(), v.end());
    };
    for (auto id : r.ids) {
        auto gate = project(1, f.input, uint64_t(id) * s.expert_hidden, s.expert_hidden),
             up = project(2, f.input, uint64_t(id) * s.expert_hidden, s.expert_hidden);
        append("ffn_moe_gate", gate);
        append("ffn_moe_up", up);
        auto product = take(cpu::activate(gate, cpu::Activation::silu, cpu::PointwiseMath::arm_vector));
        for (size_t i = 0; i < product.size(); ++i) {
            product[i] *= up[i];
        }
        append("ffn_moe_swiglu", product);
        auto down = project(3, product, uint64_t(id) * s.hidden, s.hidden);
        append("ffn_moe_down", down);
        outputs.insert(outputs.end(), down.begin(), down.end());
    }
    auto routed = take(moe::weighted_sum(outputs, selected.weights, s.hidden));
    r.stages["ffn_moe_out"] = routed;
    auto gate = project(4, f.input), up = project(5, f.input);
    auto product = take(cpu::activate(gate, cpu::Activation::silu, cpu::PointwiseMath::arm_vector));
    for (size_t i = 0; i < product.size(); ++i) {
        product[i] *= up[i];
    }
    auto shared = project(6, product);
    r.stages["ffn_shexp"] = shared;
    auto logit = project(7, f.input);
    r.stages["shared_expert_gate"] = logit;
    auto weight = take(cpu::activate(logit, cpu::Activation::sigmoid, cpu::PointwiseMath::arm_vector));
    r.stages["shared_expert_gate_sigmoid"] = weight;
    for (auto& x : shared) {
        x *= weight[0];
    }
    r.stages["ffn_shexp_gated"] = shared;
    r.output.resize(s.hidden);
    for (size_t i = 0; i < r.output.size(); ++i) {
        r.output[i] = routed[i] + shared[i];
    }
    if (f.zero_discriminator) {
        check(std::ranges::all_of(outputs, [](float x) { return bits(x) == 0x80000001u; }),
              "fixture must produce negative minimum subnormal expert outputs");
        check(std::ranges::all_of(selected.weights, [](float x) { return bits(x) == 0x3f000000u; }),
              "fixture selected weights .5");
        check(std::ranges::all_of(routed, [](float x) { return bits(x) == 0; }), "fixture required +0 routed sum");
        std::vector<float> omitted(s.hidden);
        for (size_t i = 0; i < s.hidden; ++i) {
            omitted[i] = outputs[i] * selected.weights[0];
        }
        for (size_t e = 1; e < s.selected; ++e) {
            for (size_t i = 0; i < s.hidden; ++i) {
                omitted[i] += outputs[e * s.hidden + i] * selected.weights[e];
            }
        }
        check(std::ranges::all_of(omitted, [](float x) { return bits(x) == 0x80000000u; }),
              "fixture must distinguish omitted initial +0");
    }
    return r;
}
/** @brief 已上传夹具。 */
struct Uploaded {
    std::array<gpu::MetalMatrix, 8> matrices; ///< 同一上下文的八份设备权重。
    gpu::MetalVector input;                   ///< 同一上下文的设备输入。
};
/** @brief 上传全部原始字节。 @param gpu 上下文。 @param f 夹具。 @return 上传。 */
inline Uploaded upload(gpu::MetalMatvec& gpu, const Fixture& f) {
    Uploaded u;
    for (size_t i = 0; i < 8; ++i) {
        const auto& w = f.weights[i];
        u.matrices[i] = take(gpu.upload(w.type, w.bytes, w.rows, w.columns));
    }
    u.input = take(gpu.upload_vector(f.input));
    return u;
}
/** @brief 构造借用参数。 @param m 八份句柄。 @return 借用。 */
inline gpu::MetalQwenMoeParameters parameters(const std::array<gpu::MetalMatrix, 8>& m) {
    return {m[0], m[1], m[2], m[3], m[4], m[5], m[6], m[7]};
}
/** @brief 写原始数组。 @param p 路径。 @param raw 原始字节。 */
inline void save(const std::filesystem::path& p, std::span<const std::byte> raw) {
    std::ofstream f(p, std::ios::binary);
    f.exceptions(std::ios::badbit | std::ios::failbit);
    f.write(reinterpret_cast<const char*>(raw.data()), raw.size());
    f.close();
}
} // namespace
