/** @file @brief 原始量化权重的张量图编译、映射和复用测试。 */
#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <format>
#include <fstream>
#include <iostream>
#include <limits>
#include <numeric>
#include <thread>
#include <type_traits>
#include <unistd.h>

#include "kernstride/activation_quant.hpp"
#include "kernstride/metal_tensor.hpp"
#include "kernstride/ops.hpp"
#include "kernstride/quant.hpp"
#include "kernstride/qwen4_model.hpp"
#include "../../src/metal/tensor_graph_builder.hpp"

namespace {
using namespace engine;

template <class T>
T take(Result<T> result) {
    if (!result) {
        fail_owned(std::move(result).error());
    }
    if constexpr (!std::is_void_v<T>) {
        return std::move(*result);
    }
}

class Fixture {
    std::filesystem::path path_;

public:
    Fixture() {
        auto name = (std::filesystem::temp_directory_path() / "ks-metal-tensor.XXXXXX").string();
        const int fd = ::mkstemp(name.data());
        require(fd >= 0, ErrorCode::io, "Create tensor test fixture");
        ::close(fd);
        path_ = name;
    }

    ~Fixture() {
        std::error_code error;
        std::filesystem::remove(path_, error);
    }

    Tensor unaligned_bf16() const {
        const std::array<unsigned char, 9> bytes{0, 0x80, 0x3f, 0x00, 0x40, 0x40, 0x40, 0x80, 0x40};
        std::ofstream stream(path_, std::ios::binary | std::ios::trunc);
        stream.exceptions(std::ios::failbit | std::ios::badbit);
        stream.write(reinterpret_cast<const char*>(bytes.data()), bytes.size());
        stream.close();
        return {"bf16", DType::bf16, {2, 2}, 1, 8, take(MappedFile::open(path_))};
    }

    Tensor unaligned_bf16_experts(std::span<const uint16_t> weights, std::vector<uint64_t> shape) const {
        std::ofstream stream(path_, std::ios::binary | std::ios::trunc);
        stream.exceptions(std::ios::failbit | std::ios::badbit);
        stream.put('\0');
        stream.write(reinterpret_cast<const char*>(weights.data()), weights.size_bytes());
        stream.close();
        return {"unaligned experts", DType::bf16, std::move(shape), 1, weights.size_bytes(),
                take(MappedFile::open(path_))};
    }

    Tensor weights() const {
        std::array<char, 3 * 2 * 34> bytes{};
        const std::array<char, 3> codes{1, 2, -1};
        for (size_t block = 0; block < 6; ++block) {
            const auto start = block * 34;
            bytes[start + 1] = 0x3c; // F16(1)
            std::fill_n(bytes.begin() + start + 2, 32, codes[block / 2]);
        }
        std::ofstream stream(path_, std::ios::binary | std::ios::trunc);
        stream.exceptions(std::ios::failbit | std::ios::badbit);
        stream.write(bytes.data(), bytes.size());
        stream.close();
        return {"fixture", DType::q8_0, {64, 3}, 0, bytes.size(), take(MappedFile::open(path_))};
    }

    // Short native MMA reads a full eight-row backing, while only logical
    // rows contribute outputs. A page-aligned NoCopy image exposes that
    // bounded backing without changing the tensor's logical row count.
    Tensor padded_bf16_rows(std::span<const uint16_t> values, uint32_t width) const {
        std::vector<uint16_t> padded(std::max<size_t>(values.size(), size_t{8} * width), uint16_t{0xffff});
        std::ranges::copy(values, padded.begin());
        std::ofstream stream(path_, std::ios::binary | std::ios::trunc);
        stream.exceptions(std::ios::failbit | std::ios::badbit);
        stream.write(reinterpret_cast<const char*>(padded.data()), padded.size() * sizeof(uint16_t));
        stream.close();
        return {"BF16 rows", DType::bf16, {width, values.size() / width}, 0,
                values.size() * sizeof(uint16_t), take(MappedFile::open(path_))};
    }

    Tensor affine_weights(uint32_t rows, uint32_t columns, uint32_t experts, uint32_t bits, uint32_t group_size,
                          std::span<const uint8_t> codes, uint64_t origin = 1) const {
        const uint64_t packed_size = uint64_t{rows} * columns * experts * bits / 8;
        const uint64_t coeff_size = uint64_t{rows} * (columns / group_size) * experts * 2;
        std::vector<uint8_t> bytes(origin + packed_size + 2 * coeff_size);
        for (size_t i = 0; i < codes.size(); ++i) {
            const auto q = uint32_t(codes[i]);
            const auto bit = i * bits;
            const auto byte = origin + bit / 8;
            bytes[byte] |= uint8_t(q << (bit % 8));
            if (bit % 8 + bits > 8) {
                bytes[byte + 1] |= uint8_t(q >> (8 - bit % 8));
            }
        }
        for (size_t i = 0; i < coeff_size; i += 2) {
            const uint16_t scale = cpu::f32_to_bf16(0.25f * float(i / 2 % 3 + 1));
            const uint16_t bias = cpu::f32_to_bf16(-2.f + 0.5f * float(i / 2 % 5));
            std::memcpy(bytes.data() + origin + packed_size + i, &scale, 2);
            std::memcpy(bytes.data() + origin + packed_size + coeff_size + i, &bias, 2);
        }
        std::ofstream stream(path_, std::ios::binary | std::ios::trunc);
        stream.exceptions(std::ios::failbit | std::ios::badbit);
        stream.write(reinterpret_cast<const char*>(bytes.data()), bytes.size());
        stream.close();
        const auto file = take(MappedFile::open(path_));
        auto shape = experts > 1 ? std::vector<uint64_t>{columns, rows, experts} : std::vector<uint64_t>{columns, rows};
        return {"affine", DType::u32, std::move(shape), origin, packed_size, file,
                std::make_shared<AffineWeight>(AffineWeight{
                    bits, group_size,
                    {"scales", DType::bf16, {}, origin + packed_size, coeff_size, file},
                    {"biases", DType::bf16, {}, origin + packed_size + coeff_size, coeff_size, file}})};
    }
};

gpu::MetalTensorPlan
compile(const std::filesystem::path& library, const Fixture& fixture) {
    tensor::Graph graph;
    const auto x = take(graph.input(take(tensor::Layout::contiguous(DType::f32, std::array<uint64_t, 2>{2, 64}))));
    const auto w = take(graph.import_weight(fixture.weights(), tensor::WeightLayout::gguf_k_contiguous));
    const auto expert_weights = take(graph.reshape(w, std::array<uint64_t, 3>{3, 1, 64}));
    const auto ids = take(graph.input(take(tensor::Layout::contiguous(DType::u32, std::array<uint64_t, 2>{2, 2}))));
    const auto y = take(graph.matmul(x, w));
    const auto last = take(graph.view(y, std::array<uint64_t, 2>{1, 0}, std::array<uint64_t, 2>{1, 3}));
    const auto routed = take(graph.matmul_id(x, expert_weights, ids));
    const auto twice = take(graph.binary(y, y, tensor::BinaryOp::add));
    const auto rms_data =
        take(graph.input(take(tensor::Layout::contiguous(DType::f32, std::array<uint64_t, 2>{1, 128}))));
    const auto rms_gain = take(graph.input(take(tensor::Layout::contiguous(DType::f32, std::array<uint64_t, 1>{128}))));
    const auto normalized = take(graph.rms_norm(rms_data, rms_gain, {3.f}));
    const auto unweighted = take(graph.rms_norm(rms_data, std::nullopt, {3.f}));
    const auto indices = take(graph.reshape(ids, std::array<uint64_t, 1>{4}));
    const auto embedded = take(graph.embedding(w, indices));
    const auto selected = take(graph.argmax(y));
    for (const auto output : {last, y, routed, twice, normalized, unweighted, embedded, selected}) {
        auto marked = graph.output(output);
        if (!marked) {
            fail_owned(std::move(marked).error());
        }
    }
    auto device = take(gpu::MetalTensorDevice::create(library, 8u << 20));
    return take(device.compile(graph, {1u << 20}));
}

template <class T, size_t N>
void check(const std::vector<std::byte>& bytes, const std::array<T, N>& expected) {
    static_assert(sizeof(T) <= sizeof(uint64_t));
    require(bytes.size() == expected.size() * sizeof(T), ErrorCode::bounds, "Tensor output size");
    for (size_t i = 0; i < N; ++i) {
        if (std::memcmp(bytes.data() + i * sizeof(T), &expected[i], sizeof(T)) != 0) {
            uint64_t actual = 0, reference = 0;
            std::memcpy(&actual, bytes.data() + i * sizeof(T), sizeof(T));
            std::memcpy(&reference, &expected[i], sizeof(T));
            fail(ErrorCode::numerical,
                 std::format("Metal tensor output bits at {}: {:x} != {:x}", i, actual, reference));
        }
    }
}

void check_variant_slots(const std::filesystem::path& library) {
    using Builder = gpu::detail::MetalTensorGraphBuilder;
    using Kind = graph::ResourceKind;
    auto device = take(gpu::MetalMatvec::create(library, 8u << 20));
    Builder builder;
    auto& desc = builder.description;
    desc.key = {"variant", "arm-fma64", "variant-slots-v1", device.graph_device_generation(), 1, 1,
                graph::OutputMode::full_logits};
    std::optional<gpu::MetalGraph> first, last;
    std::optional<graph::ResourceId> state;
    for (uint32_t i = 1; i <= 1024; ++i) {
        Builder::VariantScope scope(builder);
        desc.nodes.clear();
        const auto value = builder.local_constant("value", std::as_bytes(std::span(&i, 1)));
        if (!state) {
            state = builder.resource("shared", 4, Kind::state);
        }
        const auto output = builder.resource("result", 4, Kind::output);
        builder.copy(value, *state, 4);
        builder.copy(*state, output, 4);
        desc.observables = {output};
        for (uint32_t j = 0; j < i % 7; ++j) {
            builder.floats(i);
        }
        require(desc.resources.size() <= 9 && desc.resources[*state].kind == Kind::state,
                ErrorCode::bounds, "Variant slots must stay bounded and preserve shared state");
        if (i == 1 || i == 1024) {
            (i == 1 ? first : last).emplace(builder.compile(device, desc, 1u << 20));
        }
    }
    auto verify = [&](gpu::MetalGraph& plan, uint32_t expected) {
        const auto& key = plan.plan().key();
        const std::array reads{gpu::MetalGraphRead{plan.plan().description().observables.front(), 0, 4}};
        const auto result = take(plan.execute(key, {}, reads));
        require(std::memcmp(result.front().data(), &expected, 4) == 0 &&
                    std::memcmp(builder.idle_state(device, *state).data(), &expected, 4) == 0,
                ErrorCode::numerical, "Variant bindings must outlive builder slot reuse");
    };
    verify(*last, 1024);
    verify(*first, 1);
}

void check_unaligned_bf16(const std::filesystem::path& library) {
    Fixture fixture;
    tensor::Graph graph;
    const auto x = take(graph.input(take(tensor::Layout::contiguous(DType::f32, std::array<uint64_t, 2>{1, 2}))));
    const auto w = take(graph.import_weight(fixture.unaligned_bf16(), tensor::WeightLayout::row_major));
    const auto experts = take(graph.reshape(w, std::array<uint64_t, 3>{2, 1, 2}));
    const auto id = take(graph.input(take(tensor::Layout::contiguous(DType::u32, std::array<uint64_t, 2>{1, 1}))));
    take(graph.output(take(graph.matmul(x, w))));
    take(graph.output(take(graph.matmul_id(x, experts, id))));
    auto device = take(gpu::MetalTensorDevice::create(library, 8u << 20));
    auto plan = take(device.compile(graph, {1u << 20}));
    const std::array input{1.f, 2.f};
    const std::array<uint32_t, 1> selected{1};
    const std::array<std::span<const std::byte>, 2> args{std::as_bytes(std::span(input)),
                                                         std::as_bytes(std::span(selected))};
    const auto output = take(plan.execute(args));
    check(output.at(0), std::array{5.f, 11.f});
    check(output.at(1), std::array{11.f});
}

// 同一权重区间跨计划复用，每个独立投影的非有限值都必须使整次执行失败。
void check_grouped_bf16(const std::filesystem::path& library) {
    Fixture fixture;
    tensor::Graph graph;
    const auto layout = take(tensor::Layout::contiguous(DType::f32, std::array<uint64_t, 2>{1, 2}));
    const auto w = take(graph.import_weight(fixture.unaligned_bf16(), tensor::WeightLayout::row_major));
    for (int slot = 0; slot < 2; ++slot) {
        const auto x = take(graph.input(layout));
        take(graph.output(take(graph.matmul(x, w, {.order = tensor::ProjectionOrder::arm_matrix_fma64}))));
    }
    const std::array good{1.f, 2.f};
    const std::array bad{std::numeric_limits<float>::infinity(), 2.f};
    for (size_t invalid : {0u, 1u}) {
        auto device = take(gpu::MetalTensorDevice::create(library, 8u << 20));
        const gpu::MetalTensorCompileOptions options{.arena_budget = 1u << 20, .retain_mapped_weights = true};
        std::array<std::span<const std::byte>, 2> args{std::as_bytes(std::span(good)), std::as_bytes(std::span(good))};
        {
            auto plan = take(device.compile(graph, options));
            const auto out = take(plan.execute(args));
            check(out.at(0), std::array{5.f, 11.f});
            check(out.at(1), std::array{5.f, 11.f});
        }
        auto next = take(device.compile(graph, options));
        args[invalid] = std::as_bytes(std::span(bad));
        const auto result = next.execute(args);
        require(!result && result.error().code == ErrorCode::numerical, ErrorCode::numerical,
                "Grouped BF16 projection lost an expert failure");
    }
}

void check_dense(const std::filesystem::path& library) {
    tensor::Graph graph;
    const auto input = [&](DType dtype, uint64_t rows) {
        return take(graph.input(take(tensor::Layout::contiguous(dtype, std::array<uint64_t, 2>{rows, 23}))));
    };
    const auto x = input(DType::f32, 1);
    const std::array matrices{input(DType::f32, 2), input(DType::bf16, 2), input(DType::f16, 2)};
    for (const auto w : matrices) {
        const auto y = take(graph.matmul(x, w));
        const auto marked = graph.output(y);
        require(marked.has_value(), ErrorCode::invalid_argument, "Mark dense tensor output");
    }
    const auto ids = take(graph.input(take(tensor::Layout::contiguous(DType::u32, std::array<uint64_t, 2>{1, 2}))));
    const auto f32_experts = take(graph.reshape(matrices[0], std::array<uint64_t, 3>{2, 1, 23}));
    const auto bf16_experts = take(graph.reshape(matrices[1], std::array<uint64_t, 3>{2, 1, 23}));
    const auto f16_experts = take(graph.reshape(matrices[2], std::array<uint64_t, 3>{2, 1, 23}));
    const auto arm16 = take(graph.matmul_id(x, f32_experts, ids));
    const auto arm64 =
        take(graph.matmul_id(x, bf16_experts, ids, {.order = tensor::ProjectionOrder::arm_fma64_blocked}));
    const auto plain64 = take(graph.matmul(x, matrices[1], {.order = tensor::ProjectionOrder::arm_fma64_unblocked}));
    const auto f16_arm16 = take(graph.matmul_id(x, f16_experts, ids));
    const auto f16_arm64 =
        take(graph.matmul_id(x, f16_experts, ids, {.order = tensor::ProjectionOrder::arm_fma64_blocked}));
    const auto f16_plain64 =
        take(graph.matmul(x, matrices[2], {.order = tensor::ProjectionOrder::arm_fma64_unblocked}));
    for (const auto output : {arm16, arm64, plain64, f16_arm16, f16_arm64, f16_plain64}) {
        take(graph.output(output));
    }
    auto device = take(gpu::MetalTensorDevice::create(library, 8u << 20));
    auto plan = take(device.compile(graph, {1u << 20}));

    std::array<float, 23> data;
    data.fill(1.f);
    std::array<uint32_t, 46> f32{};
    std::array<uint16_t, 46> bf16{}, f16{};
    f32[0] = 0x40000000;
    f32[16] = 0x3f800000;
    f32[22] = 0x40800000;
    f32.back() = 1;
    for (size_t i : {0, 16, 22}) {
        bf16[i] = static_cast<uint16_t>(f32[i] >> 16);
    }
    bf16.back() = 1;
    f16[0] = 0x4000;
    f16[16] = 0x3c00;
    f16[22] = 0x4400;
    f16.back() = 1;
    const std::array<uint32_t, 2> slots{1, 0};
    const std::array<std::span<const std::byte>, 5> bindings{std::as_bytes(std::span(data)),
                                                             std::as_bytes(std::span(f32)),
                                                             std::as_bytes(std::span(bf16)),
                                                             std::as_bytes(std::span(f16)),
                                                             std::as_bytes(std::span(slots))};
    const auto result = take(plan.execute(bindings));
    constexpr std::array<uint32_t, 3> min_positive{0x00000001, 0x00010000, 0x33800000};
    for (size_t i = 0; i < min_positive.size(); ++i) {
        check(result[i], std::array{7.f, std::bit_cast<float>(min_positive[i])});
    }
    check(result[3], std::array{std::bit_cast<float>(min_positive[0]), 7.f});
    const auto f16_min = std::bit_cast<float>(min_positive[2]);
    check(result[6], std::array{f16_min, 7.f});
    check(result[7], std::array{f16_min, 7.f});
    check(result[8], std::array{7.f, f16_min});
    bf16.back() = 0x3f80;
    const auto normal = take(plan.execute(bindings));
    check(normal[4], std::array{1.f, 7.f});
    check(normal[5], std::array{7.f, 1.f});
    f16.back() = 0x7c00;
    const auto invalid = plan.execute(bindings);
    require(!invalid && invalid.error().code == ErrorCode::numerical,
            ErrorCode::numerical,
            "Metal tensor rejected infinite F16 weight");
}

void check_bf16_expert_tiles(const std::filesystem::path& library) {
    constexpr uint64_t tokens = 2, slots = 3, experts = 4, rows = 9, columns = 2112;
    constexpr uint64_t weight_count = experts * rows * columns;
    const auto order_shared = tensor::ProjectionOrder::arm_fma64_blocked;
    const auto order_per_slot = tensor::ProjectionOrder::arm_fma64_unblocked;
    for (const uint64_t padding : {0u, 1u}) {
        const Fixture fixture;
        std::vector<uint16_t> weights(weight_count);
        for (size_t i = 0; i < weights.size(); ++i) {
            weights[i] = cpu::f32_to_bf16(std::cos(float(i) * 0.036f));
        }
        tensor::Graph graph;
        const auto input = [&](DType type, auto shape) {
            return take(graph.input(take(tensor::Layout::contiguous(type, shape))));
        };
        const auto x = input(DType::f32, std::array{tokens, columns});
        const auto per_slot_root = input(DType::f32, std::array{tokens * slots * columns + padding});
        const auto per_slot_view = take(graph.view(per_slot_root, std::array{padding},
                                                   std::array{tokens * slots * columns}));
        const auto per_slot = take(graph.reshape(per_slot_view, std::array{tokens, slots, columns}));
        const auto weight = padding
            ? take(graph.import_weight(fixture.unaligned_bf16_experts(weights, {experts, rows, columns}),
                                       tensor::WeightLayout::row_major))
            : input(DType::bf16, std::array{experts, rows, columns});
        const auto ids = input(DType::u32, std::array{tokens, slots});
        take(graph.output(take(graph.matmul_id(x, weight, ids, {.order = order_shared}))));
        take(graph.output(take(graph.matmul_id(per_slot, weight, ids, {.order = order_per_slot}))));
        auto device = take(gpu::MetalTensorDevice::create(library, 8u << 20));
        auto plan = take(device.compile(graph, {1u << 20}));
        std::vector<float> shared(tokens * columns), separate(tokens * slots * columns + padding);
        for (size_t i = 0; i < shared.size(); ++i) {
            shared[i] = std::sin(float(i) * 0.543f);
        }
        for (size_t i = 0; i < separate.size(); ++i) {
            separate[i] = std::cos(float(i) * 0.762f);
        }
        std::array<uint32_t, tokens * slots> selected{3, 1, 3, 2, 0, 1};
        const auto bytes = std::as_bytes(std::span(weights));
        std::vector<std::span<const std::byte>> inputs{std::as_bytes(std::span(shared)),
                                                      std::as_bytes(std::span(separate))};
        if (!padding) {
            inputs.push_back(bytes);
        }
        inputs.push_back(std::as_bytes(std::span(selected)));
        for (unsigned run = 0; run < 2; ++run) {
            const auto output = take(plan.execute(inputs));
            for (unsigned mode = 0; mode < 2; ++mode) {
                std::array<float, tokens * slots * rows> expected{};
                const auto math = mode == 0 ? cpu::DotReduction::arm_fma64 : cpu::DotReduction::arm_fma64_unblocked;
                for (size_t slot = 0; slot < selected.size(); ++slot) {
                    const auto xrow = mode == 0
                        ? std::span(shared).subspan((slot / slots) * columns, columns)
                        : std::span(separate).subspan(padding + slot * columns, columns);
                    const auto matrix_bytes = rows * columns * sizeof(uint16_t);
                    const auto wrow = bytes.subspan(selected[slot] * matrix_bytes, matrix_bytes);
                    const auto projected = take(cpu::matvec(DType::bf16, wrow, rows, columns, xrow, math));
                    std::ranges::copy(projected, expected.begin() + static_cast<ptrdiff_t>(slot * rows));
                }
                try {
                    check(output[mode], expected);
                } catch (const Failure& error) {
                    fail(error.error.code, std::format("Routed BF16 alignment mode {}, activation mode {}: {}",
                                                       padding, mode, error.error.message));
                }
            }
            std::ranges::rotate(selected, selected.begin() + 1);
        }
        selected.back() = experts;
        const auto rejected = plan.execute(inputs);
        require(!rejected && rejected.error().code == ErrorCode::numerical, ErrorCode::numerical,
                "Tiled BF16 projection must reject an out-of-range expert");
    }
}

void check_bf16_expert_subnormal(const std::filesystem::path& library) {
    tensor::Graph graph;
    const auto input = [&](DType type, auto axes) {
        return take(graph.input(take(tensor::Layout::contiguous(type, axes))));
    };
    const auto ids = input(DType::u32, std::array<uint64_t, 2>{1, 1});
    // The extra zero makes the second projection use the existing per-slot Metal kernel.
    for (const uint64_t columns : {64u, 65u}) {
        const auto x = input(DType::f32, std::array<uint64_t, 2>{1, columns});
        const auto w = input(DType::bf16, std::array<uint64_t, 3>{1, 1, columns});
        take(graph.output(take(graph.matmul_id(x, w, ids, {.order = tensor::ProjectionOrder::arm_fma64_unblocked}))));
    }
    const std::array<uint32_t, 1> index{};
    std::array<float, 65> x{};
    std::array<uint16_t, 65> w{};
    w.front() = 1; // Smallest positive BF16 subnormal.
    const std::array<std::span<const std::byte>, 5> inputs{
        std::as_bytes(std::span(index)), std::as_bytes(std::span(x).first<64>()),
        std::as_bytes(std::span(w).first<64>()), std::as_bytes(std::span(x)), std::as_bytes(std::span(w))};
    auto device = take(gpu::MetalTensorDevice::create(library, 8u << 20));
    auto plan = take(device.compile(graph, {1u << 20}));
    for (const float activation : {1.f, 0x1p31f}) {
        x.front() = activation;
        const auto actual = take(plan.execute(inputs));
        require(actual[0] == actual[1], ErrorCode::numerical,
                "Tiled BF16 differs from the per-slot Metal subnormal result");
    }
}

void check_bf16_paired_projections(const std::filesystem::path& library) {
    constexpr uint64_t rows = 259, experts = 2, slots = 2;
    const Fixture fixture;
    for (const uint64_t columns : {512u, 2048u, 4096u}) {
        auto device = take(gpu::MetalTensorDevice::create(library, 16u << 20));
        tensor::Graph graph;
        const auto x = take(graph.input(take(tensor::Layout::contiguous(
            DType::f32, std::array{2 * slots * columns + 1}))));
        const auto ids = take(graph.input(take(tensor::Layout::contiguous(
            DType::u32, std::array<uint64_t, 2>{1, slots}))));
        std::vector<uint16_t> weights(experts * rows * columns);
        for (size_t i = 0; i < weights.size(); ++i) {
            weights[i] = cpu::f32_to_bf16(std::cos(float(i) * 0.021f));
        }
        // Exercise integer BF16 widening and an odd mapped weight address.
        weights.front() = 1;
        const auto w = take(graph.import_weight(fixture.unaligned_bf16_experts(weights, {experts, rows, columns}),
                                                tensor::WeightLayout::row_major));
        const auto first = take(graph.view(w, std::array<uint64_t, 3>{0, 0, 0}, std::array{uint64_t{1}, rows, columns}));
        const auto dense = take(graph.reshape(first, std::array{rows, columns}));
        for (const auto order : {tensor::ProjectionOrder::arm_fma64_blocked,
                                 tensor::ProjectionOrder::arm_fma64_unblocked}) {
            // The second view's four-byte offset forces the original scalar-lane lowering.
            for (const uint64_t offset : {uint64_t{0}, slots * columns + 1}) {
                const auto prefix = take(graph.view(x, std::array{offset}, std::array{columns}));
                const auto one = take(graph.reshape(prefix, std::array{uint64_t{1}, columns}));
                const auto view = take(graph.view(x, std::array{offset}, std::array{slots * columns}));
                const auto routed = take(graph.reshape(view, std::array{uint64_t{1}, slots, columns}));
                take(graph.output(take(graph.matmul(one, dense, {.order = order}))));
                take(graph.output(take(graph.matmul_id(routed, w, ids, {.order = order}))));
            }
        }
        auto plan = take(device.compile(graph, {12u << 20}));
        std::vector<float> activation(2 * slots * columns + 1);
        for (size_t i = 0; i < slots * columns; ++i) {
            activation[i] = std::sin(float(i) * 0.033f);
        }
        activation.front() = 0x1p31f;
        std::ranges::copy(std::span(activation).first(slots * columns), activation.begin() + slots * columns + 1);
        std::array<uint32_t, slots> selected{1, 0};
        const std::array<std::span<const std::byte>, 2> inputs{
            std::as_bytes(std::span(activation)), std::as_bytes(std::span(selected))};
        const auto output = take(plan.execute(inputs));
        for (size_t i = 0; i < output.size(); i += 4) {
            require(output[i] == output[i + 2] && output[i + 1] == output[i + 3],
                    ErrorCode::numerical, "Paired BF16 projections differ from the original Metal reduction");
        }
        selected.back() = experts;
        const auto invalid = plan.execute(inputs);
        require(!invalid && invalid.error().code == ErrorCode::numerical,
                ErrorCode::numerical, "Paired BF16 projection must reject an out-of-range expert");
    }
}

void check_bf16_project_sigmoid_mean4(const std::filesystem::path& library) {
    constexpr uint32_t width = 7, rank = 256, streams = 4;
    std::array<uint16_t, streams * width * rank> weights;
    std::array<float, rank> input;
    std::array<float, streams * width> values;
    for (size_t i = 0; i < weights.size(); ++i) {
        weights[i] = cpu::f32_to_bf16(std::cos(float(i) * 0.44f));
    }
    for (size_t i = 0; i < input.size(); ++i) {
        input[i] = std::sin(float(i) * 0.09f);
    }
    for (size_t i = 0; i < values.size(); ++i) {
        values[i] = std::cos(float(i) * 0.93f);
    }
    const Fixture fixture;
    const auto mapped = fixture.unaligned_bf16_experts(weights, {streams, width, rank});
    auto device = take(gpu::MetalMatvec::create(library, 8u << 20));
    gpu::detail::MetalTensorGraphBuilder builder;
    using Kind = graph::ResourceKind;
    builder.description.key = {"four-stream-mean", "arm-fma64", "four-stream-mean-direct-v1",
                               device.graph_device_generation(), 1, 1, graph::OutputMode::full_logits};
    const auto w = builder.weight("projection", mapped);
    const auto x = builder.floats(input.size(), "input", Kind::input);
    const auto v = builder.floats(values.size(), "stream values", Kind::input);
    const auto fused = builder.floats(width, "fused mean", Kind::output);
    const auto logits = builder.floats(values.size());
    const auto products = builder.floats(values.size(), "unfused products", Kind::output);
    const auto status = builder.resource("status", 2 * sizeof(uint32_t), Kind::state);
    const auto flag = [&](uint64_t offset) {
        builder.description.statuses.push_back({status, offset, "Non-finite BF16 projection"});
        return builder.view(status, graph::Access::read_write, offset, sizeof(uint32_t));
    };
    builder.bf16_project_sigmoid_mean4(w, x, v, fused, flag(0));
    builder.bf16_project(w, builder.read(x), builder.write(logits), flag(sizeof(uint32_t)), streams * width, rank);
    builder.sigmoid_gate(v, logits, products, streams, width, width, 0);
    builder.description.observables = {fused, products};
    auto plan = builder.compile(device, std::move(builder.description), 1u << 20);
    const std::array inputs{gpu::MetalGraphInput{x, 0, std::as_bytes(std::span(input))},
                            gpu::MetalGraphInput{v, 0, std::as_bytes(std::span(values))}};
    const std::array outputs{gpu::MetalGraphRead{fused, 0, width * sizeof(float)},
                             gpu::MetalGraphRead{products, 0, values.size() * sizeof(float)}};
    const auto result = take(plan.execute(plan.plan().key(), inputs, outputs));
    std::memcpy(values.data(), result[1].data(), values.size() * sizeof(float));
    std::array<float, width> expected;
    for (size_t i = 0; i < width; ++i) {
        expected[i] = ((((0.f + values[i]) + values[width + i]) + values[2 * width + i]) +
                       values[3 * width + i]) *
                      0.25f;
    }
    require(std::memcmp(result[0].data(), expected.data(), result[0].size()) == 0,
            ErrorCode::numerical, "Four-stream sigmoid mean must preserve the unfused FP32 reduction order");
}

void check_bf16_short_projections(const std::filesystem::path& library) {
    constexpr uint32_t rows = 513;
    using Kind = graph::ResourceKind;
    for (const uint32_t columns : {2048u, 4096u}) {
        const Fixture fixture;
        std::vector<uint16_t> weights(size_t{rows} * columns);
        std::array<std::vector<float>, 4> activations;
        for (size_t i = 0; i < weights.size(); ++i) {
            weights[i] = cpu::f32_to_bf16(std::cos(float(i) * 0.14f));
        }
        for (size_t t = 0; t < activations.size(); ++t) {
            activations[t].resize(columns);
            for (size_t i = 0; i < columns; ++i) {
                activations[t][i] = std::sin(float(i) * (0.39f - float(t) * 0.073f) + float(t));
            }
        }
        const auto mapped = fixture.unaligned_bf16_experts(weights, {rows, columns});
        auto device = take(gpu::MetalMatvec::create(library, 16u << 20));
        gpu::detail::MetalTensorGraphBuilder builder;
        builder.description.key = {"short-projections", "arm-fma64", "short-projections-direct-v1",
                                   device.graph_device_generation(), 1, 1, graph::OutputMode::full_logits};
        const auto w = builder.weight("projection weights", mapped);
        std::array<graph::ResourceId, 4> x, y;
        std::array<gpu::MetalGraphInput, 4> inputs;
        for (size_t i = 0; i < x.size(); ++i) {
            x[i] = builder.floats(columns, "Input", Kind::input);
            y[i] = builder.floats(rows, "Four-position result", Kind::output);
            inputs[i] = {x[i], 0, std::as_bytes(std::span(activations[i]))};
        }
        const std::array pair{builder.floats(rows, "First paired result", Kind::output),
                              builder.floats(rows, "Second paired result", Kind::output)};
        const auto status = builder.resource("status", 6 * sizeof(uint32_t), Kind::state);
        const auto flag = [&](uint64_t i) {
            const auto offset = i * sizeof(uint32_t);
            builder.description.statuses.push_back({status, offset, "Non-finite BF16 projection"});
            return builder.view(status, graph::Access::read_write, offset, sizeof(uint32_t));
        };
        builder.bf16_project_pair(w, {x[0], x[1]}, pair, flag(0), rows, columns);
        builder.bf16_project_four(w, x, y, flag(1), rows, columns);
        builder.description.observables = {pair[0], pair[1], y[0], y[1], y[2], y[3]};
        std::array<gpu::MetalGraphRead, 10> outputs;
        outputs[8] = {pair[0], 0, rows * sizeof(float)};
        outputs[9] = {pair[1], 0, rows * sizeof(float)};
        for (size_t i = 0; i < x.size(); ++i) {
            const auto reference = builder.floats(rows, "independent projection", Kind::output);
            builder.bf16_project(w, builder.read(x[i]), builder.write(reference), flag(i + 2), rows, columns);
            builder.description.observables.push_back(reference);
            outputs[i] = {y[i], 0, rows * sizeof(float)};
            outputs[4 + i] = {reference, 0, rows * sizeof(float)};
        }
        auto plan = builder.compile(device, std::move(builder.description), 1u << 20);
        const auto result = take(plan.execute(plan.plan().key(), inputs, outputs));
        require(result[8] == result[4] && result[9] == result[5], ErrorCode::numerical,
                "Paired BF16 projection must preserve the independent FP32 reductions");
        for (size_t i = 0; i < x.size(); ++i) {
            require(result[i] == result[4 + i], ErrorCode::numerical,
                    "Four-position BF16 projection must preserve the independent FP32 reductions");
        }
    }
}

void check_mlx_affine_projections(const std::filesystem::path& library) {
    using Kind = graph::ResourceKind;
    constexpr uint32_t rows = 17, columns = 256, tokens = 2;
    auto device = take(gpu::MetalMatvec::create(library, 16u << 20));
    for (const auto bits : {4u, 5u, 6u, 8u}) {
        for (const auto group_size : {32u, 64u, 128u}) {
            for (const bool routed : {false, true}) {
                const uint32_t experts = routed ? 3 : 1, slots = routed ? 3 : 1;
                std::vector<float> weights(experts * rows * columns);
                std::vector<uint8_t> codes(weights.size());
                std::vector<float> input(tokens * slots * columns);
                for (size_t i = 0; i < weights.size(); ++i) {
                    codes[i] = uint8_t((i * 71 + i / columns * 13) % (1u << bits));
                    const auto group = i / group_size;
                    weights[i] = float(codes[i]) * (0.25f * float(group % 3 + 1)) -
                                 2.f + 0.5f * float(group % 5);
                }
                for (size_t i = 0; i < input.size(); ++i) {
                    input[i] = (int((i * 37 + i / columns * 3) % 17) - 8) * 0.125f;
                }
                const Fixture fixture;
                const auto mapped = fixture.affine_weights(rows, columns, experts, bits, group_size, codes);
                std::array<float, columns> decoded;
                take(cpu::decode_affine_row(mapped, experts * rows - 1, decoded));
                require(std::ranges::equal(decoded, std::span(weights).last(columns)), ErrorCode::numerical,
                        "MLX affine row decoding differs");
                gpu::detail::MetalTensorGraphBuilder builder;
                builder.description.key = {"affine", "affine-f32", "affine-direct",
                                           device.graph_device_generation(), tokens, 1, graph::OutputMode::full_logits};
                const auto w = builder.weight("weights", mapped);
                const auto x = builder.floats(input.size(), "input", Kind::input);
                const auto y = builder.floats(tokens * slots * rows, "output", Kind::output);
                const auto status = builder.resource("status", sizeof(uint32_t), Kind::state);
                const std::array<uint32_t, tokens * 3> route{2, 0, 2, 1, 2, 2};
                std::vector<gpu::MetalGraphInput> args{{x, 0, std::as_bytes(std::span(input))}};
                builder.zero(status);
                if (routed) {
                    const auto ids = builder.resource("route", sizeof(route), Kind::input);
                    args.push_back({ids, 0, std::as_bytes(std::span(route))});
                    builder.project_experts(w, x, y, ids, builder.update(status),
                                            {rows, columns, tokens, slots, experts, true});
                } else {
                    builder.project(w, builder.read(x), builder.write(y), builder.update(status), rows, columns, tokens);
                }
                builder.description.statuses.push_back({status, 0, "MLX affine projection failed"});
                builder.description.observables = {y};
                std::vector<gpu::MetalGraphRead> reads{{y, 0, tokens * slots * rows * sizeof(float)}};
                const std::array inputs{builder.floats(slots * columns, "first input", Kind::input),
                                        builder.floats(slots * columns, "second input", Kind::input)};
                const std::array outputs{builder.floats(slots * rows, "first output", Kind::output),
                                         builder.floats(slots * rows, "second output", Kind::output)};
                const auto flag = builder.resource("paired status", sizeof(uint32_t), Kind::state);
                builder.zero(flag);
                if (routed) {
                    const std::array pair_ids{builder.resource("first routes", slots * 4, Kind::input),
                                              builder.resource("second routes", slots * 4, Kind::input)};
                    for (size_t i = 0; i < pair_ids.size(); ++i) {
                        args.push_back({pair_ids[i], 0, std::as_bytes(std::span(route).subspan(i * slots, slots))});
                    }
                    builder.project_expert_pair(w, inputs, outputs, pair_ids, builder.update(flag),
                                                {rows, columns, tokens, slots, experts, true});
                } else {
                    builder.project_pair(w, inputs, outputs, builder.update(flag), rows, columns);
                }
                builder.description.statuses.push_back({flag, 0, "MLX affine pair failed"});
                for (size_t i = 0; i < inputs.size(); ++i) {
                    args.push_back({inputs[i], 0,
                                    std::as_bytes(std::span(input).subspan(i * slots * columns, slots * columns))});
                    builder.description.observables.push_back(outputs[i]);
                    reads.push_back({outputs[i], 0, slots * rows * sizeof(float)});
                }
                std::array<std::array<float, columns>, 8> wide_input;
                if (!routed) {
                    std::array<graph::ResourceId, 8> wide_x, wide_y;
                    for (size_t i = 0; i < wide_x.size(); ++i) {
                        wide_x[i] = builder.floats(columns, "wide input", Kind::input);
                        wide_y[i] = builder.floats(rows, "wide output", Kind::output);
                        for (size_t j = 0; j < columns; ++j) {
                            wide_input[i][j] = input[j] * float(i + 1);
                        }
                        args.push_back({wide_x[i], 0, std::as_bytes(std::span(wide_input[i]))});
                        builder.description.observables.push_back(wide_y[i]);
                        reads.push_back({wide_y[i], 0, rows * sizeof(float)});
                    }
                    const auto wide_flags = builder.resource("wide status", sizeof(uint32_t), Kind::state);
                    builder.zero(wide_flags);
                    builder.project_affine_batch(w, wide_x, wide_y, builder.update(wide_flags), rows, columns);
                    builder.description.statuses.push_back({wide_flags, 0, "MLX affine batch failed"});
                }
                constexpr uint32_t batch = 19;
                const auto input_width = columns * slots, output_width = rows * slots;
                std::vector<float> matrix(batch * input_width);
                for (size_t i = 0; i < matrix.size(); ++i) {
                    matrix[i] = (float(i % 113) - 56.f) / float(i % 29 + 1);
                }
                std::array<graph::ResourceId, batch> batch_rows, split;
                for (uint32_t i = 0; i < batch; ++i) {
                    batch_rows[i] = builder.floats(input_width, "Batch input row", Kind::input);
                    split[i] = builder.floats(output_width, "Batch output row");
                    args.push_back({batch_rows[i], 0, std::as_bytes(std::span(matrix).subspan(i * input_width, input_width))});
                }
                const auto packed = builder.pack_rows(batch_rows, input_width);
                const auto actual = builder.floats(batch * output_width);
                const auto expected_batch = builder.floats(batch * output_width, "Batch reference", Kind::output);
                const auto mma_batch = builder.floats(batch * output_width, "MMA batch result", Kind::output);
                const auto batch_flags = builder.resource("Batch status", 6 * sizeof(uint32_t), Kind::state);
                const auto flag_at = [&](uint32_t index) {
                    return builder.view(batch_flags, graph::Access::read_write, index * sizeof(uint32_t), sizeof(uint32_t));
                };
                builder.zero(batch_flags);
                std::vector<uint32_t> batch_ids(batch * slots);
                std::vector<float> token_inputs;
                if (routed) {
                    for (uint32_t i = 0; i < batch; ++i) {
                        batch_ids[i * slots] = 2;
                        batch_ids[i * slots + 1] = i % experts;
                        batch_ids[i * slots + 2] = 2;
                    }
                    const auto ids = builder.resource("Batch routes", batch_ids.size() * sizeof(uint32_t), Kind::input);
                    args.push_back({ids, 0, std::as_bytes(std::span(batch_ids))});
                    const auto groups = builder.group_expert_routes(ids, batch, slots, experts, flag_at(0));
                    builder.affine_grouped_matmul(w, packed, actual, groups, flag_at(1), rows, columns, true);
                    const auto mma_groups = builder.group_expert_routes(
                        ids, batch, slots, experts, flag_at(3), gpu::detail::AffineMath::bf16_simd_mma);
                    builder.affine_grouped_matmul(w, packed, mma_batch, mma_groups, flag_at(4), rows, columns, true);
                    builder.project_experts(w, packed, expected_batch, ids, flag_at(2),
                                            {rows, columns, batch, slots, experts, true});

                    token_inputs.resize(batch * columns);
                    for (uint32_t i = 0; i < batch; ++i) {
                        for (uint32_t k = 0; k < columns; ++k) {
                            token_inputs[i * columns + k] = matrix[i * input_width + k] / 16.f;
                        }
                    }
                    const auto original = builder.floats(token_inputs.size(), "Unsorted token input", Kind::input);
                    args.push_back({original, 0, std::as_bytes(std::span(token_inputs))});
                    const auto sorted_groups = builder.group_expert_routes(
                        ids, batch, slots, experts, flag_at(5), gpu::detail::AffineMath::bf16_simd_mma, true);
                    const auto projected = builder.affine_sorted_matmul_bf16(
                        w, original, sorted_groups, flag_at(5), rows, columns,
                        gpu::detail::MetalTensorGraphBuilder::SortedExpertInput::token_f32);
                    const auto active = builder.swiglu_bf16(projected, projected);
                    for (const auto source : {*sorted_groups.inverse, projected, active}) {
                        const auto bytes = builder.read(source).bytes;
                        const auto output = builder.resource("Sorted expert result", bytes, Kind::output);
                        builder.copy(source, output, bytes);
                        builder.description.observables.push_back(output);
                        reads.push_back({output, 0, bytes});
                    }
                } else {
                    builder.affine_matmul(w, builder.read(packed), builder.write(actual), flag_at(1), rows, columns, batch);
                    builder.affine_matmul(w, builder.read(packed), builder.write(mma_batch), flag_at(4), rows, columns,
                                          batch, false, gpu::detail::AffineMath::bf16_simd_mma);
                    for (uint32_t i = 0; i < batch; ++i) {
                        builder.project(w, builder.read(batch_rows[i]),
                                        builder.write(expected_batch, i * rows * sizeof(float), rows * sizeof(float)),
                                        flag_at(2), rows, columns);
                    }
                }
                builder.unpack_rows(actual, split, output_width);
                const auto roundtrip = builder.pack_rows(split, output_width);
                // A graph observable must live outside the temporary arena.
                const auto packed_output = builder.floats(batch * output_width, "Packed batch output", Kind::output);
                const auto batch_bytes = batch * output_width * sizeof(float);
                builder.copy(roundtrip, packed_output, batch_bytes);
                for (uint32_t i = 0; i < 5 + uint32_t(routed); ++i) {
                    builder.description.statuses.push_back({batch_flags, i * sizeof(uint32_t), "MLX batch projection failed"});
                }
                builder.description.observables.push_back(packed_output);
                builder.description.observables.push_back(expected_batch);
                builder.description.observables.push_back(mma_batch);
                reads.push_back({packed_output, 0, batch_bytes});
                reads.push_back({expected_batch, 0, batch_bytes});
                reads.push_back({mma_batch, 0, batch_bytes});
                auto plan = builder.compile(device, std::move(builder.description), 1u << 20);
                const auto result = take(plan.execute(plan.plan().key(), args, reads));
                require(result[result.size() - 3] == result[result.size() - 2], ErrorCode::numerical,
                        "Batched affine projection changed FP32 reduction order or route slot order");
                const auto bf16 = [](float value) { return cpu::bf16_to_f32(cpu::f32_to_bf16(value)); };
                if (routed) {
                    const auto read_value = [&](size_t result_index, size_t index) {
                        uint16_t value;
                        std::memcpy(&value, result[result_index].data() + index * sizeof(value), sizeof(value));
                        return cpu::bf16_to_f32(value);
                    };
                    std::vector<uint32_t> inverse(batch * slots);
                    std::memcpy(inverse.data(), result[3].data(), result[3].size());
                    auto permutation = inverse;
                    std::ranges::sort(permutation);
                    for (uint32_t route = 0; route < inverse.size(); ++route) {
                        require(permutation[route] == route, ErrorCode::numerical, "Invalid inverse expert route");
                        const auto token = route / slots, expert = batch_ids[route], sorted = inverse[route];
                        require(sorted < inverse.size(), ErrorCode::numerical, "Expert route out of range");
                        for (uint32_t row = 0; row < rows; ++row) {
                            const auto* coefficients = weights.data() + (expert * rows + row) * columns;
                            double reference = 0.0;
                            for (uint32_t k = 0; k < columns; ++k) {
                                reference += double(bf16(coefficients[k])) * bf16(token_inputs[token * columns + k]);
                            }
                            const float projected = bf16(static_cast<float>(reference));
                            const auto actual = read_value(4, sorted * rows + row);
                            require(std::abs(actual - projected) <= 0.008f * std::abs(projected), ErrorCode::numerical,
                                    "Sorted BF16 affine projection or inverse route differs");
                            const auto e = std::exp(-std::abs(actual));
                            const auto sigmoid = (actual >= 0.f ? 1.f : e) / (1.f + e);
                            const auto active = bf16(actual * (actual * sigmoid));
                            const auto observed = read_value(5, sorted * rows + row);
                            if (!std::isfinite(observed) ||
                                std::abs(observed - active) > 1e-30f + 0.008f * std::abs(active)) {
                                fail(ErrorCode::numerical, std::format(
                                         "Sorted BF16 SwiGLU differs at token {}, row {}: input {}, expected {}, actual {}",
                                         token, row, actual, active, observed));
                            }
                        }
                    }
                }
                for (uint32_t route_index = 0; route_index < batch * slots; ++route_index) {
                    const auto expert = batch_ids[route_index];
                    const auto* activation = matrix.data() + route_index * columns;
                    for (uint32_t row = 0; row < rows; ++row) {
                        const auto* weight = weights.data() + (expert * rows + row) * columns;
                        double reference = 0.0, magnitude = 0.0;
                        for (uint32_t k = 0; k < columns; ++k) {
                            const double product = double(bf16(weight[k])) * bf16(activation[k]);
                            reference += product;
                            magnitude += std::abs(product);
                        }
                        float value;
                        std::memcpy(&value, result.back().data() + (route_index * rows + row) * sizeof(float),
                                    sizeof(value));
                        require(std::isfinite(value) &&
                                    std::abs(double(value) - reference) <= 1e-5 + 2e-6 * magnitude,
                                ErrorCode::numerical, "Affine MMA projection differs from BF16 operand reference");
                    }
                }
                std::vector<float> expected(tokens * slots * rows);
                for (uint32_t i = 0; i < tokens * slots; ++i) {
                    const uint32_t expert = routed ? route[i] : 0;
                    for (uint32_t row = 0; row < rows; ++row) {
                        const auto offset = (expert * rows + row) * columns;
                        expected[i * rows + row] = std::inner_product(weights.begin() + offset,
                            weights.begin() + offset + columns, input.begin() + i * columns, 0.f);
                    }
                }
                require(std::ranges::equal(result[0], std::as_bytes(std::span(expected))), ErrorCode::numerical,
                        "Metal MLX affine matmul differs");
                const auto batched = std::span(result[0]);
                require(std::ranges::equal(batched.first(slots * rows * sizeof(float)), result[1]) &&
                            std::ranges::equal(batched.last(slots * rows * sizeof(float)), result[2]),
                        ErrorCode::numerical, "Metal MLX affine paired output differs");
                if (!routed) {
                    for (size_t i = 0; i < wide_input.size(); ++i) {
                        std::array<float, rows> reference;
                        for (size_t row = 0; row < rows; ++row) {
                            const auto offset = row * columns;
                            reference[row] = std::inner_product(weights.begin() + offset,
                                weights.begin() + offset + columns, wide_input[i].begin(), 0.f);
                        }
                        check(result[3 + i], reference);
                    }
                }
            }
        }
    }
}

void check_affine_hc_q8(const std::filesystem::path& library) {
    using Kind = graph::ResourceKind;
    constexpr uint32_t hidden = 128, width = hidden * 4, rank = 64, tokens = 3;
    const Fixture gain_file, down_file, up_file, inject_file;
    std::array<uint16_t, width> gain{};
    for (uint32_t i = 0; i < width; ++i) {
        gain[i] = cpu::f32_to_bf16(float(i % 9) / 32.f);
    }
    const auto gain_tensor = gain_file.unaligned_bf16_experts(gain, {width});
    const auto make_weight = [](const Fixture& file, uint32_t n, uint32_t k) {
        std::vector<uint8_t> codes(n * k);
        for (size_t i = 0; i < codes.size(); ++i) {
            codes[i] = uint8_t((i * 11 + i / k * 7) % 31);
        }
        return file.affine_weights(n, k, 1, 8, 64, codes);
    };
    const auto down_tensor = make_weight(down_file, rank, width);
    const auto up_tensor = make_weight(up_file, width, rank);
    const auto inject_tensor = make_weight(inject_file, 4, width);
    std::array<std::array<float, width>, tokens> residual{}, written{};
    std::array<std::array<float, hidden>, tokens> branch{};
    std::array<std::array<float, 4>, tokens> gates{};
    for (uint32_t t = 0; t < tokens; ++t) {
        for (uint32_t i = 0; i < hidden; ++i) {
            branch[t][i] = float(int((i + t * 9) % 21) - 10) / 64.f;
        }
        for (uint32_t i = 0; i < width; ++i) {
            residual[t][i] = float(int((i * 17 + t * 19) % 23) - 11) / 64.f;
            written[t][i] = residual[t][i] + branch[t][i % hidden]; // A zero gate injects with gain one.
        }
    }
    auto device = take(gpu::MetalMatvec::create(library, 16u << 20));
    gpu::detail::MetalTensorGraphBuilder builder;
    builder.description.key = {"affine-hc", "fp32", "fused", device.graph_device_generation(),
                               tokens, 1, graph::OutputMode::full_logits};
    const auto g = builder.weight("gain", gain_tensor), d = builder.weight("down", down_tensor);
    const auto u = builder.weight("up", up_tensor), i = builder.weight("inject", inject_tensor);
    const auto status = builder.resource("Status", sizeof(uint32_t), Kind::state);
    builder.zero(status);
    builder.description.statuses.push_back({status, 0, "Affine HC projection failed"});
    const auto flag = builder.update(status);
    std::vector<gpu::MetalGraphInput> inputs;
    const auto bind = [&](const auto& a) {
        const auto id = builder.floats(a.size(), "HC input", Kind::input);
        inputs.push_back({id, 0, std::as_bytes(std::span(a))});
        return id;
    };
    std::array<graph::ResourceId, tokens> live{}, expected{}, b{}, p{};
    for (uint32_t t = 0; t < tokens; ++t) {
        live[t] = builder.floats(width);
        builder.copy(bind(residual[t]), live[t], width * sizeof(float));
        expected[t] = bind(written[t]);
        b[t] = bind(branch[t]);
        p[t] = bind(gates[t]);
    }
    const auto reference_input = builder.pack_rows(expected, width);
    const auto reference_norm = builder.floats(tokens * width);
    builder.bf16_rms(reference_input, g, reference_norm, 4, hidden, hidden, hidden, true, {}, tokens);
    const auto reference_down = builder.floats(tokens * rank), reference_up = builder.floats(tokens * width);
    const auto reference_mix = builder.floats(tokens * hidden, "Reference mix", Kind::output);
    const auto reference_inj = builder.floats(tokens * 4, "Reference injection", Kind::output);
    builder.affine_matmul(d, builder.read(reference_norm), builder.write(reference_down), flag, rank, width,
                          tokens, true);
    builder.affine_matmul(u, builder.read(reference_down), builder.write(reference_up), flag, width, rank, tokens);
    builder.sigmoid_mean4(reference_up, reference_norm, reference_mix, tokens, hidden);
    builder.affine_matmul(i, builder.read(reference_norm), builder.write(reference_inj), flag, 4, width, tokens);
    const auto fused = builder.affine_hc_q8(g, d, u, i, live, flag, b, p);
    const auto actual_mix = builder.floats(tokens * hidden, "Fused mix", Kind::output);
    const auto actual_inj = builder.floats(tokens * 4, "Fused injection", Kind::output);
    const auto actual_residual = builder.floats(tokens * width, "Fused residual", Kind::output);
    for (uint32_t t = 0; t < tokens; ++t) {
        builder.copy(fused.mixed[t], actual_mix, hidden * sizeof(float), 0, t * hidden * sizeof(float));
        builder.copy(fused.injections[t], actual_inj, 4 * sizeof(float), 0, t * 4 * sizeof(float));
        builder.copy(live[t], actual_residual, width * sizeof(float), 0, t * width * sizeof(float));
    }
    builder.description.observables = {reference_mix, reference_inj, actual_mix, actual_inj, actual_residual};
    const std::array outputs{gpu::MetalGraphRead{reference_mix, 0, tokens * hidden * sizeof(float)},
                             gpu::MetalGraphRead{reference_inj, 0, tokens * 4 * sizeof(float)},
                             gpu::MetalGraphRead{actual_mix, 0, tokens * hidden * sizeof(float)},
                             gpu::MetalGraphRead{actual_inj, 0, tokens * 4 * sizeof(float)},
                             gpu::MetalGraphRead{actual_residual, 0, tokens * width * sizeof(float)}};
    auto graph = builder.compile(device, std::move(builder.description), 1u << 20);
    const auto result = take(graph.execute(graph.plan().key(), inputs, outputs));
    for (size_t bank = 0; bank < 2; ++bank) {
        for (size_t at = 0; at < result[bank].size(); at += sizeof(float)) {
            float a, e;
            std::memcpy(&e, result[bank].data() + at, sizeof(float));
            std::memcpy(&a, result[bank + 2].data() + at, sizeof(float));
            require(std::abs(a - e) <= 3e-4f * std::max(1.f, std::abs(e)), ErrorCode::numerical,
                    "Fused affine HC differs from the composed projections");
        }
    }
    require(std::ranges::equal(result[4], std::as_bytes(std::span(written))),
            ErrorCode::numerical, "Fused affine HC residual write differs");
}

void check_bf16_router(const std::filesystem::path& library) {
    using Builder = gpu::detail::MetalTensorGraphBuilder;
    using Kind = graph::ResourceKind;
    constexpr uint32_t experts = 256, selected = 8;
    std::array<float, experts> logits;
    logits.fill(-12.f);
    for (uint32_t i = 0; i < 5; ++i) {
        logits[i] = -float(i) * 0.5f;
    }
    logits[61] = -4.709f;
    logits[116] = -4.7343f;
    logits[164] = -4.729f;
    logits[234] = -4.730f;
    const std::array<uint32_t, selected> expected{0, 1, 2, 3, 4, 234, 164, 116};
    auto device = take(gpu::MetalMatvec::create(library, 16u << 20));
    Builder builder;
    builder.description.key = {"bf16-router", "bf16", "test", device.graph_device_generation(),
                               1, 1, graph::OutputMode::full_logits};
    const auto input = builder.constant("Gate logits", std::as_bytes(std::span(logits)));
    const auto ids = builder.resource("Experts", selected * sizeof(uint32_t), Kind::output);
    const auto weights = builder.floats(selected, "Expert weights", Kind::output);
    const auto ordered_ids = builder.resource("Ordered experts", selected * sizeof(uint32_t), Kind::output);
    const auto ordered_weights = builder.floats(selected, "Ordered expert weights", Kind::output);
    const auto ascending_ids = builder.resource("Ascending experts", selected * sizeof(uint32_t), Kind::output);
    const auto ascending_weights = builder.floats(selected, "Ascending sum weights", Kind::output);
    builder.normalized_topk(input, ids, weights, experts, selected, 1, gpu::detail::TopKMath::bf16_probabilities);
    builder.normalized_topk(input, ordered_ids, ordered_weights, experts, selected, 1,
                            gpu::detail::TopKMath::bf16_ordered);
    builder.normalized_topk(input, ascending_ids, ascending_weights, experts, selected, 1,
                            gpu::detail::TopKMath::bf16_ascending_sum);
    const auto selected_ids = builder.resource("FP32 selected experts", selected * sizeof(uint32_t), Kind::output);
    const auto selected_weights = builder.floats(selected, "FP32 selected weights", Kind::output);
    builder.topk_selected_softmax_fp32(input, selected_ids, selected_weights, experts, selected, 1);
    builder.description.observables = {ids, weights, ordered_ids, ordered_weights, ascending_ids, ascending_weights,
                                       selected_ids, selected_weights};
    auto graph = builder.compile(device, std::move(builder.description), 2u << 20);
    const std::array reads{gpu::MetalGraphRead{ids, 0, selected * sizeof(uint32_t)},
                           gpu::MetalGraphRead{weights, 0, selected * sizeof(float)},
                           gpu::MetalGraphRead{ordered_ids, 0, selected * sizeof(uint32_t)},
                           gpu::MetalGraphRead{ordered_weights, 0, selected * sizeof(float)},
                           gpu::MetalGraphRead{ascending_ids, 0, selected * sizeof(uint32_t)},
                           gpu::MetalGraphRead{ascending_weights, 0, selected * sizeof(float)},
                           gpu::MetalGraphRead{selected_ids, 0, selected * sizeof(uint32_t)},
                           gpu::MetalGraphRead{selected_weights, 0, selected * sizeof(float)}};
    const auto output = take(graph.execute(graph.plan().key(), {}, reads));
    require(std::ranges::equal(output[0], std::as_bytes(std::span(expected))),
            ErrorCode::numerical, "BF16 router changed the experts at the rounded cutoff");
    std::array<float, selected> values;
    std::memcpy(values.data(), output[1].data(), output[1].size());
    require(values[5] == values[6] && values[6] == values[7] && values[7] > 0.f &&
                cpu::bf16_to_f32(cpu::f32_to_bf16(values[7])) == values[7],
            ErrorCode::numerical, "BF16 router changed the rounded expert weights");
    const std::array<uint32_t, selected> expected_order{116, 164, 234, 4, 3, 2, 1, 0};
    // Both modes expose ascending slots and preserve the requested denominator order.
    const std::array<uint16_t, selected> expected_weights{0x3b77, 0x3b77, 0x3b77, 0x3d6a,
                                                          0x3dc1, 0x3e1f, 0x3e83, 0x3ed8};
    std::memcpy(values.data(), output[3].data(), output[3].size());
    require(std::ranges::equal(output[2], std::as_bytes(std::span(expected_order))) &&
                std::ranges::equal(values, expected_weights, {}, [](float value) { return std::bit_cast<uint32_t>(value); },
                                   [](uint16_t bits) { return uint32_t{bits} << 16; }),
            ErrorCode::numerical, "Ordered BF16 router differs from the oMLX fixture");
    const std::array<uint16_t, selected> ascending_expected{0x3b79, 0x3b79, 0x3b79, 0x3d6c,
                                                            0x3dc3, 0x3e20, 0x3e84, 0x3eda};
    std::memcpy(values.data(), output[5].data(), output[5].size());
    require(std::ranges::equal(output[4], std::as_bytes(std::span(expected_order))) &&
                std::ranges::equal(values, ascending_expected, {}, [](float value) { return std::bit_cast<uint32_t>(value); },
                                   [](uint16_t bits) { return uint32_t{bits} << 16; }),
            ErrorCode::numerical, "Ascending BF16 router used a different normalization sum");
    const std::array<uint32_t, selected> fp32_order{0, 1, 2, 3, 4, 61, 164, 234};
    std::memcpy(values.data(), output[7].data(), output[7].size());
    require(std::ranges::equal(output[6], std::as_bytes(std::span(fp32_order))),
            ErrorCode::numerical, "FP32 selected router changed the unrounded expert order");
    float denominator = 0.f;
    for (const auto expert : fp32_order) denominator += std::exp(logits[expert]);
    for (size_t slot = 0; slot < selected; ++slot) {
        require(std::abs(values[slot] - std::exp(logits[fp32_order[slot]]) / denominator) < 1e-6f,
                ErrorCode::numerical, "FP32 router included unselected experts in the softmax");
    }
}

void check_normalized_topk_rows(const std::filesystem::path& library) {
    using Builder = gpu::detail::MetalTensorGraphBuilder;
    using Kind = graph::ResourceKind;
    using Math = gpu::detail::TopKMath;
    constexpr uint32_t experts = 256, selected = 8;
    auto device = take(gpu::MetalMatvec::create(library, 16u << 20));
    Builder builder;
    builder.description.key = {"normalized-topk-rows", "ordered", "test-direct-v1", device.graph_device_generation(),
                               4, 1, graph::OutputMode::full_logits};
    const auto status = builder.resource("Router status", sizeof(uint32_t), Kind::state);
    builder.zero(status);
    builder.description.statuses.push_back({status, 0, "Grouped top-k failed"});
    std::array<graph::ResourceId, 4> inputs;
    for (uint32_t row = 0; row < inputs.size(); ++row) {
        std::array<float, experts> logits;
        for (uint32_t i = 0; i < experts; ++i) {
            const auto j = (i + row * 53) % experts;
            // Exact ties and distinct FP32 scores that tie after BF16 rounding.
            logits[i] = i < 3 ? 1.0f : -float(j % 23) * 0.11f + float(j % 3) * 0.00002f;
        }
        inputs[row] = builder.constant(std::format("Router logits {}", row), std::as_bytes(std::span(logits)));
    }
    std::vector<gpu::MetalGraphRead> reads;
    std::vector<size_t> tile_checks;
    for (const auto math : {Math::f32, Math::bf16_probabilities, Math::bf16_ordered, Math::bf16_ascending_sum}) {
        std::array<Builder::TopKRow, 4> batch;
        std::array<Builder::TopKRow, 4> fused;
        std::array<graph::Binding, 4> batch_ids;
        for (size_t i = 0; i < inputs.size(); ++i) {
            const auto ids = builder.resource("Single router IDs", selected * sizeof(uint32_t), Kind::output);
            const auto weights = builder.floats(selected, "Single router weights", Kind::output);
            batch[i] = {inputs[i], builder.resource("Batched router IDs", selected * sizeof(uint32_t), Kind::output),
                        builder.floats(selected, "Batched router weights", Kind::output)};
            batch_ids[i] = builder.read(batch[i].ids);
            fused[i] = {inputs[i], {}, builder.floats(selected, "Fused router weights", Kind::output)};
            builder.normalized_topk(inputs[i], ids, weights, experts, selected, 1, math);
            for (const auto result : {ids, batch[i].ids, weights, batch[i].weights, fused[i].weights}) {
                builder.description.observables.push_back(result);
            }
            for (const auto result : {ids, batch[i].ids, weights, batch[i].weights, weights, fused[i].weights}) {
                reads.push_back({result, 0, selected * sizeof(uint32_t)});
            }
        }
        builder.normalized_topk_rows(batch, experts, selected, math);
        const auto separate = builder.group_window_routes(batch_ids, experts, selected, builder.update(status));
        const auto combined = builder.topk_group_window_routes(fused, experts, selected, builder.update(status), math);
        tile_checks.push_back(reads.size() + 2);
        for (const auto result : {separate.indices, combined.indices, separate.tiles, combined.tiles}) {
            const auto bytes = builder.description.resources.at(result).bytes;
            const auto copy = builder.resource("Router grouping result", bytes, Kind::output);
            builder.copy(result, copy, bytes);
            builder.description.observables.push_back(copy);
            reads.push_back({copy, 0, bytes});
        }
    }
    auto graph = builder.compile(device, std::move(builder.description), 2u << 20);
    const auto output = take(graph.execute(graph.plan().key(), {}, reads));
    for (size_t i = 0; i < output.size(); i += 2) {
        if (std::ranges::find(tile_checks, i) != tile_checks.end()) continue;
        require(output[i] == output[i + 1], ErrorCode::numerical, "Batched Top-K changed ordered IDs or weights");
    }
    for (const size_t i : tile_checks) {
        uint32_t tiles = 0;
        const auto& expected = output[i];
        const auto& actual = output[i + 1];
        std::memcpy(&tiles, expected.data(), sizeof(tiles));
        require(tiles <= 4 * selected &&
                    std::equal(expected.begin(), expected.begin() + (tiles + 1) * 4 * sizeof(uint32_t), actual.begin()),
                ErrorCode::numerical, "Fused Top-K changed expert IDs or tile order");
    }
}

void check_bf16_sorted_expert_write(const std::filesystem::path& library) {
    using Kind = graph::ResourceKind;
    auto device = take(gpu::MetalMatvec::create(library, 16u << 20));
    gpu::detail::MetalTensorGraphBuilder builder;
    builder.description.key = {"bf16-sorted-experts", "bf16", "test", device.graph_device_generation(),
                               1, 1, graph::OutputMode::full_logits};
    const auto constant = [&](std::string label, const auto& data) {
        return builder.constant(std::move(label), std::as_bytes(std::span(data)));
    };
    const auto experts = constant("Experts", std::array<uint16_t, 3>{0x3b80, 0x3f80, 0xbf80});
    const auto inverse = constant("Sorted slots", std::array<uint32_t, 3>{1, 0, 2});
    const auto weights = constant("Route weights", std::array{1.f, 1.f, 1.f});
    const auto shared = constant("Shared expert", std::array{0.25f});
    const auto shared_gate = constant("Shared gate", std::array{0.f});
    const auto injection = constant("Stream gates", std::array{-2.25f, 0.f});
    const auto original = constant("Original residual", std::array{0.f, 0.25f});
    const auto residual = builder.floats(2, "Updated residual", Kind::output);
    const auto status = builder.resource("Status", sizeof(uint32_t), Kind::state);
    builder.zero(status);
    builder.description.statuses.push_back({status, 0, "BF16 expert write failed"});
    builder.copy(original, residual, 2 * sizeof(float));
    // 1 + 2^-8 ties to 1 in BF16, so the ordered routed sum is zero.
    builder.add_sorted_experts_bf16(experts, inverse, weights, shared, shared_gate, residual, injection,
                                    1, 3, 2, 1, builder.update(status));
    builder.description.observables = {residual};
    auto graph = builder.compile(device, std::move(builder.description), 2u << 20);
    const std::array reads{gpu::MetalGraphRead{residual, 0, 2 * sizeof(float)}};
    const auto output = take(graph.execute(graph.plan().key(), {}, reads));
    // The first gate distinguishes rounding the finished sigmoid from rounding its intermediate operations.
    constexpr std::array expected{0.061279296875f, 0.375f};
    require(std::ranges::equal(output[0], std::as_bytes(std::span(expected))),
            ErrorCode::numerical, "Sorted experts changed BF16 fold or residual rounding");
}

void check_short_affine_q8(const std::filesystem::path& library, DType result_precision, uint32_t active_rows) {
    using Kind = graph::ResourceKind;
    using Builder = gpu::detail::MetalTensorGraphBuilder;
    constexpr uint32_t width = 2048, tokens = 3;
    constexpr std::array sizes{32u, 512u};
    const std::array<Fixture, sizes.size()> files;
    const auto make_weight = [&](size_t i) {
        std::vector<uint8_t> codes(sizes[i] * width);
        for (size_t j = 0; j < codes.size(); ++j) {
            codes[j] = uint8_t((j * 13 + (j / width) * 17) % 251);
        }
        // Fixture rows start at byte one, exercising the shared aligned copy.
        return files[i].affine_weights(sizes[i], width, 1, 8, 64, codes);
    };
    const std::array weights{make_weight(0), make_weight(1)};
    auto device = take(gpu::MetalMatvec::create(library, 16u << 20));
    Builder builder;
    const bool bf16 = result_precision == DType::bf16;
    builder.description.key = {"short-affine-q8", bf16 ? "bf16" : "fp32", "test", device.graph_device_generation(),
                               active_rows, 1, graph::OutputMode::full_logits};
    const auto status = builder.resource("Status", sizeof(uint32_t), Kind::state);
    builder.zero(status);
    builder.description.statuses.push_back({status, 0, "Short Q8 projection failed"});
    const auto flag = builder.update(status);
    const auto round_bf16 = [](float value) { return cpu::bf16_to_f32(cpu::f32_to_bf16(value)); };
    std::array<std::array<float, width>, tokens> activation{};
    std::array<graph::ResourceId, tokens> x;
    std::array<graph::Binding, tokens> rows;
    std::vector<gpu::MetalGraphInput> inputs;
    for (size_t t = 0; t < tokens; ++t) {
        for (size_t k = 0; k < width; ++k) {
            activation[t][k] = float(int((11 * k + t * 17) % 101) - 50) / 127.f;
        }
        x[t] = builder.floats(width, "Input", Kind::input);
        rows[t] = builder.read(x[t]);
        inputs.push_back({x[t], 0, std::as_bytes(std::span(activation[t]))});
    }
    std::array<Builder::ShortAffineOutput, sizes.size()> projections{};
    std::vector<gpu::MetalGraphRead> outputs;
    for (size_t i = 0; i < sizes.size(); ++i) {
        const auto w = builder.weight(std::format("Affine weight {}", i), weights[i]);
        const auto n = sizes[i];
        const auto bytes = uint64_t{n} * sizeof(float);
        const auto fused = builder.floats(n * active_rows, "Grouped affine output", Kind::output);
        const auto reference = builder.floats(n * tokens, "Ordered affine output", Kind::output);
        std::array<graph::ResourceId, tokens> y;
        // The two-row case uses different result precisions in the same dispatch.
        const auto precision = active_rows == 2 && i == 1 ? DType::f32 : result_precision;
        projections[i] = {w, n, {}, precision};
        for (size_t t = 0; t < tokens; ++t) {
            y[t] = builder.floats(n);
            if (t < active_rows) {
                projections[i].outputs[t] = builder.write(fused, t * bytes, bytes);
            }
        }
        builder.project_affine_batch(w, x, y, flag, n, width);
        for (size_t t = 0; t < tokens; ++t) {
            builder.copy(y[t], reference, bytes, 0, t * bytes);
        }
        builder.description.observables.insert(builder.description.observables.end(), {reference, fused});
        outputs.push_back({reference, 0, active_rows * bytes});
        outputs.push_back({fused, 0, active_rows * bytes});
    }
    builder.short_affine_q8(std::span(rows).first(active_rows), projections, flag, width);
    if (!bf16) {
        const auto packed = builder.pack_rows(std::span(x).first(active_rows), width);
        const auto out = builder.floats(sizes[0] * active_rows, "Packed row Q8 projection", Kind::output);
        builder.short_affine_q8_packed(projections.front().weights, packed, out, flag, sizes[0], width, active_rows);
        builder.description.observables.push_back(out);
        outputs.push_back({out, 0, uint64_t{sizes[0]} * active_rows * sizeof(float)});
    }
    auto graph = builder.compile(device, std::move(builder.description), 2u << 20);
    const auto result = take(graph.execute(graph.plan().key(), inputs, outputs));
    if (!bf16) {
        require(result.back() == result[1], ErrorCode::numerical, "Packed Q8 changed the single-row reduction");
    }
    for (size_t i = 0; i < 2 * projections.size(); i += 2) {
        if (projections[i / 2].result_precision == DType::bf16) {
            const auto& output = result[i + 1];
            auto expected = result[i];
            for (size_t byte = 0; byte < expected.size(); byte += sizeof(float)) {
                float value;
                std::memcpy(&value, expected.data() + byte, sizeof(value));
                value = round_bf16(value);
                std::memcpy(expected.data() + byte, &value, sizeof(value));
            }
            require(output == expected, ErrorCode::numerical, "Grouped Q8 changed BF16-rounded projection");
        } else {
            require(result[i] == result[i + 1], ErrorCode::numerical, "Grouped Q8 changed ordered FP32 projection");
        }
    }
}

void check_short_q8_fp16_unaligned(const std::filesystem::path& library) {
    using Kind = graph::ResourceKind;
    constexpr uint32_t width = 8192, rows = 64, tokens = 5;
    std::vector<uint8_t> codes(rows * width);
    for (size_t i = 0; i < codes.size(); ++i) {
        codes[i] = uint8_t((i * 29 + i / width * 13) % 251);
    }
    std::vector<uint16_t> activation(tokens * width);
    for (size_t i = 0; i < activation.size(); ++i) {
        activation[i] = cpu::f32_to_bf16(float(int((i * 7 + i / width * 23) % 127) - 63) / 127.f);
    }
    const Fixture aligned_file, unaligned_file;
    const auto aligned = aligned_file.affine_weights(rows, width, 1, 8, 64, codes, 4);
    const auto unaligned = unaligned_file.affine_weights(rows, width, 1, 8, 64, codes, 1);
    auto device = take(gpu::MetalMatvec::create(library, 16u << 20));
    gpu::detail::MetalTensorGraphBuilder builder;
    builder.description.key = {"short-q8-fp16", "bf16", "alignment", device.graph_device_generation(),
                               tokens, 1, graph::OutputMode::full_logits};
    const auto x = builder.resource("BF16 activations", activation.size() * sizeof(uint16_t), Kind::input);
    const auto status = builder.resource("Status", sizeof(uint32_t), Kind::state);
    builder.zero(status);
    const auto wa = builder.weight("Aligned codes", aligned);
    const auto wu = builder.weight("Unaligned codes", unaligned);
    std::vector<gpu::MetalGraphRead> reads;
    for (bool silu : {false, true}) {
        for (const auto w : {wa, wu}) {
            const auto y = builder.affine_q8_fp16_weights_short(w, x, builder.update(status), rows, width, tokens, silu);
            const auto& kernel = std::get<graph::Kernel>(builder.description.nodes.back().operation);
            require(kernel.function == (w == wa ? "tensor_affine_q8_fp16_ordered_groups_256"
                                                : "tensor_affine_q8_fp16_ordered_groups_256_unaligned"),
                    ErrorCode::numerical, "Short Q8 FP16 projection must use ordered parallel groups");
            require(kernel.groups == std::array{rows / 2, (tokens + 3) / 4, 1u}, ErrorCode::numerical,
                    "Long-K short Q8 projection must cover every output with two-column tiles");
            const auto out = builder.floats(tokens * rows, "Short Q8 projection", Kind::output);
            builder.copy(y, out, tokens * rows * sizeof(float));
            builder.description.observables.push_back(out);
            reads.push_back({out, 0, tokens * rows * sizeof(float)});
        }
    }
    builder.description.statuses.push_back({status, 0, "Short Q8 FP16 weight status"});
    auto graph = builder.compile(device, std::move(builder.description), 8u << 20);
    const std::array inputs{gpu::MetalGraphInput{x, 0, std::as_bytes(std::span(activation))}};
    const auto result = take(graph.execute(graph.plan().key(), inputs, reads));
    require(result[0] == result[1] && result[2] == result[3], ErrorCode::numerical,
            "Unaligned codes changed the short Q8 ordered projection");
    for (uint32_t token = 0; token < tokens; ++token) {
        for (uint32_t row = 0; row < rows; ++row) {
            float sum = 0.f;
            for (uint32_t first = 0; first < width; first += 32) {
                const auto base = row * width + first;
                const auto coefficient = base / 64;
                const float scale = 0.25f * float(coefficient % 3 + 1);
                const float bias = -2.f + 0.5f * float(coefficient % 5);
                float dot = 0.f;
                for (uint32_t k = 0; k < 32; ++k) {
                    const float weight = cpu::f16_to_f32(cpu::f32_to_f16(codes[base + k] * scale + bias));
                    dot += weight * cpu::bf16_to_f32(activation[token * width + first + k]);
                }
                sum += dot;
            }
            const auto expected = cpu::bf16_to_f32(cpu::f32_to_bf16(sum));
            float actual;
            std::memcpy(&actual, result[0].data() + (token * rows + row) * sizeof(float), sizeof(float));
            require(actual == expected, ErrorCode::numerical, "Long-K short Q8 projection changed ordered dot");
        }
    }
}

template <uint32_t width>
void check_short_affine_q8_four(const std::filesystem::path& library) {
    using Kind = graph::ResourceKind;
    using Builder = gpu::detail::MetalTensorGraphBuilder;
    constexpr uint32_t tokens = 4;
    constexpr std::array sizes{512u, 272u, 32u, 8u};
    const std::array<Fixture, sizes.size()> files;
    std::array<Tensor, sizes.size()> weights;
    auto device = take(gpu::MetalMatvec::create(library, 16u << 20));
    Builder builder;
    builder.description.key = {"short-affine-q8-four", "fp32", "test", device.graph_device_generation(),
                               tokens, 1, graph::OutputMode::full_logits};
    const auto status = builder.resource("Status", sizeof(uint32_t), Kind::state);
    builder.zero(status);
    builder.description.statuses.push_back({status, 0, "Four-row Q8 projection failed"});
    const auto flag = builder.update(status);
    std::array<std::array<float, width>, tokens> values;
    std::array<graph::ResourceId, tokens> rows;
    std::array<graph::Binding, tokens> bindings;
    std::vector<gpu::MetalGraphInput> inputs;
    for (uint32_t t = 0; t < tokens; ++t) {
        for (uint32_t k = 0; k < width; ++k) {
            values[t][k] = float(int((11 * k + t * 17) % 101) - 50) / 127.f;
        }
        rows[t] = builder.floats(width, "Input", Kind::input);
        bindings[t] = builder.read(rows[t]);
        inputs.push_back({rows[t], 0, std::as_bytes(std::span(values[t]))});
    }
    const auto packed = builder.pack_rows(rows, width);
    std::array<Builder::ShortAffineMatrix, sizes.size()> projections;
    std::vector<gpu::MetalGraphRead> outputs;
    for (size_t i = 0; i < sizes.size(); ++i) {
        const auto n = sizes[i];
        std::vector<uint8_t> codes(n * width);
        for (size_t j = 0; j < codes.size(); ++j) {
            codes[j] = uint8_t((j * 13 + (j / width) * 17 + i * 19) % 251);
        }
        weights[i] = files[i].affine_weights(n, width, 1, 8, 64, codes);
        const auto w = builder.weight(std::format("Affine weight {}", i), weights[i]);
        const auto reference = builder.floats(n * tokens, "Ordered affine", Kind::output);
        const auto fused = builder.floats(n * tokens, "Grouped affine", Kind::output);
        builder.affine_matmul(w, builder.read(packed), builder.write(reference), flag, n, width, tokens);
        projections[i] = {w, n, fused};
        builder.description.observables.insert(builder.description.observables.end(), {reference, fused});
        outputs.push_back({reference, 0, uint64_t{n} * tokens * sizeof(float)});
        outputs.push_back({fused, 0, uint64_t{n} * tokens * sizeof(float)});
    }
    builder.short_affine_q8_four(bindings, projections, flag, width, &device);
    const auto& first = projections.front();
    const auto split = builder.short_affine_q8_four_rows(first.weights, bindings, flag, first.rows, width);
    const auto joined = builder.pack_rows(split, first.rows);
    const auto direct = builder.floats(first.rows * tokens, "Direct affine", Kind::output);
    const auto bytes = uint64_t{first.rows} * tokens * sizeof(float);
    builder.copy(joined, direct, bytes);
    builder.description.observables.push_back(direct);
    outputs.push_back({direct, 0, bytes});
    auto graph = builder.compile(device, std::move(builder.description), 2u << 20);
    const auto result = take(graph.execute(graph.plan().key(), inputs, outputs));
    for (size_t i = 0; i + 1 < result.size(); i += 2) {
        require(result[i] == result[i + 1], ErrorCode::numerical, "Four-row Q8 changed ordered FP32 projection");
    }
    require(result.front() == result.back(), ErrorCode::numerical, "Four-row Q8 direct output changed projection");
}

void check_device_affine_gather(const std::filesystem::path& library) {
    using Kind = graph::ResourceKind;
    constexpr uint32_t columns = 128, rows = 3;
    const Fixture first, second;
    std::array<uint8_t, rows * columns> codes;
    for (uint32_t i = 0; i < codes.size(); ++i) codes[i] = uint8_t((i / 3 + i / columns) % 16);
    const auto a = first.affine_weights(rows, columns, 1, 4, 32, codes);
    std::ranges::reverse(codes);
    const auto b = second.affine_weights(rows, columns, 1, 4, 32, codes);
    auto device = take(gpu::MetalMatvec::create(library, 4u << 20));
    gpu::detail::MetalTensorGraphBuilder builder;
    builder.description.key = {"device-affine-gather", "fp32", "test", device.graph_device_generation(), 3, 1,
                               graph::OutputMode::full_logits};
    const auto w = builder.weight("Embedding matrix", a);
    const auto range = [](const Tensor& t) {
        return Tensor{"Embedding range", DType::u8, {}, t.offset,
                      t.affine->biases.offset + t.affine->biases.bytes - t.offset, t.owner};
    };
    const auto first_range = range(a), second_range = range(b);
    const std::array sources{builder.weight("First range", first_range), builder.weight("Second range", second_range)};
    const auto entry = [](const Tensor& t, uint64_t source) {
        return std::array<uint64_t, 4>{0, t.affine->scales.offset - t.offset, t.affine->biases.offset - t.offset, source};
    };
    const std::array entries{entry(a, 0), entry(b, 1)};
    const auto table = builder.constant("Shard offsets", std::as_bytes(std::span(entries)));
    const std::array<uint32_t, 3> gather{1, 2, 0}, sharded{rows + 2, 0, rows};
    const auto idx = builder.constant("Embedding IDs", std::as_bytes(std::span(gather)));
    const auto shard_idx = builder.constant("Sharded embedding IDs", std::as_bytes(std::span(sharded)));
    const auto status = builder.resource("Status", sizeof(uint32_t), Kind::state);
    builder.zero(status);
    builder.description.statuses.push_back({status, 0, "Affine gather failed"});
    const auto plain = builder.gather_affine_rows_f32(w, idx, builder.update(status), rows, columns, gather.size());
    constexpr float scale = 0.75f;
    const auto shards = builder.gather_sharded_affine_f32(sources, table, shard_idx, builder.update(status),
                                                         rows, columns, 32, 4, sharded.size(), scale);
    const std::array observed{builder.floats(gather.size() * columns, "Embedding result", Kind::output),
                              builder.floats(sharded.size() * columns, "Sharded result", Kind::output)};
    const std::array intermediates{plain, shards};
    std::vector<gpu::MetalGraphRead> reads;
    for (size_t i = 0; i < observed.size(); ++i) {
        const auto bytes = gather.size() * columns * sizeof(float);
        builder.copy(intermediates[i], observed[i], bytes);
        builder.description.observables.push_back(observed[i]);
        reads.push_back({observed[i], 0, bytes});
    }
    auto graph = builder.compile(device, std::move(builder.description), 1u << 20);
    const auto output = take(graph.execute(graph.plan().key(), {}, reads));
    std::array<float, gather.size() * columns> expected;
    for (size_t i = 0; i < gather.size(); ++i) {
        take(cpu::decode_affine_row(a, gather[i], std::span(expected).subspan(i * columns, columns)));
    }
    check(output[0], expected);
    for (size_t i = 0; i < sharded.size(); ++i) {
        auto row = std::span(expected).subspan(i * columns, columns);
        take(cpu::decode_affine_row(sharded[i] < rows ? a : b, sharded[i] % rows, row));
        for (auto& value : row) value *= scale;
    }
    check(output[1], expected);
}

void check_argmax_rows(const std::filesystem::path& library) {
    using Kind = graph::ResourceKind;
    constexpr uint32_t columns = 2051, rows = 4;
    std::vector<float> values(columns * rows, -2.f);
    values[29] = values[columns - 1] = 1.f;
    values[columns + 1027] = 42.f;
    auto zero = values.begin() + 2 * columns;
    zero[1025] = -0.f;
    zero[columns - 1] = 0.f;
    std::fill_n(zero + columns, columns, -std::numeric_limits<float>::infinity());
    auto device = take(gpu::MetalMatvec::create(library, 4u << 20));
    gpu::detail::MetalTensorGraphBuilder builder;
    builder.description.key = {"argmax-rows", "fp32", "test", device.graph_device_generation(), rows, 1,
                               graph::OutputMode::selected};
    const auto input = builder.floats(values.size(), "Logits", Kind::input);
    const auto result = builder.resource("Selection", rows * sizeof(uint32_t), Kind::output);
    builder.argmax_rows(builder.read(input), builder.write(result), columns, rows);
    builder.description.observables.push_back(result);
    auto graph = builder.compile(device, std::move(builder.description), 1u << 20);
    const std::array inputs{gpu::MetalGraphInput{input, 0, std::as_bytes(std::span(values))}};
    const std::array outputs{gpu::MetalGraphRead{result, 0, rows * sizeof(uint32_t)}};
    check(take(graph.execute(graph.plan().key(), inputs, outputs)).front(), std::array{29u, 1027u, 1025u, 0u});
}

void check_affine_window_moe(const std::filesystem::path& library) {
    using Kind = graph::ResourceKind;
    using Builder = gpu::detail::MetalTensorGraphBuilder;
    constexpr uint32_t width = 2048, intermediate = 512, experts = 13, slots = 8, tokens = 4;
    const std::array<uint32_t, tokens * slots> routes{
        0, 1, 2, 3, 4, 5, 6, 7,  0, 1, 2, 3, 4, 8, 9, 10,
        0, 1, 2, 3, 5, 8, 11, 12,  0, 1, 2, 4, 6, 9, 10, 12};
    std::array<float, tokens * slots> probabilities;
    for (uint32_t i = 0; i < probabilities.size(); ++i) {
        probabilities[i] = float(1 + (i * 3 + i / slots) % slots) / 36.f;
    }
    const Fixture gate_file, up_file, down_file, sg_file, su_file, sd_file, scalar_file, unaligned_gate_file;
    const auto make_weight = [](const Fixture& file, uint32_t rows, uint32_t columns, uint32_t banks,
                                uint32_t bits, uint32_t seed, uint64_t origin = 0) {
        std::vector<uint8_t> codes(uint64_t{rows} * columns * banks);
        for (size_t i = 0; i < codes.size(); ++i) {
            codes[i] = uint8_t((i * 17 + i / columns * seed) % (1u << bits));
        }
        return file.affine_weights(rows, columns, banks, bits, 64, codes, origin);
    };
    const auto gw = make_weight(gate_file, intermediate, width, experts, 4, 11);
    const auto uw = make_weight(up_file, intermediate, width, experts, 4, 13);
    const auto dw = make_weight(down_file, width, intermediate, experts, 4, 17);
    const auto sgw = make_weight(sg_file, intermediate, width, 1, 8, 19);
    const auto suw = make_weight(su_file, intermediate, width, 1, 8, 23);
    const auto sdw = make_weight(sd_file, width, intermediate, 1, 8, 29);
    const auto scalar = make_weight(scalar_file, 1, width, 1, 8, 31);
    const auto unaligned_gate = make_weight(unaligned_gate_file, intermediate, width, experts, 4, 11, 1);
    auto device = take(gpu::MetalMatvec::create(library, 64u << 20));
    Builder builder;
    builder.description.key = {"affine-window-moe", "fp32", "test", device.graph_device_generation(),
                               tokens, 1, graph::OutputMode::full_logits};
    const Builder::AffineExpertWeights routed{builder.weight("gate", gw), builder.weight("up", uw),
                                               builder.weight("down", dw)};
    const Builder::AffineExpertWeights unaligned_routed{builder.weight("unaligned gate", unaligned_gate),
                                                         routed.up, routed.down};
    const Builder::AffineExpertWeights shared{builder.weight("shared gate", sgw), builder.weight("shared up", suw),
                                               builder.weight("shared down", sdw)};
    const auto shared_gate = builder.weight("shared scalar", scalar);
    const auto status = builder.resource("Status", sizeof(uint32_t), Kind::state);
    builder.zero(status);
    builder.description.statuses.push_back({status, 0, "Affine window MoE projection failed"});
    const auto flag = builder.update(status);
    std::array<std::array<float, width>, tokens> activation{};
    std::array<Builder::AffineWindowInputs, tokens> rows{};
    std::array<graph::ResourceId, tokens> x{}, ids{}, scores{};
    std::vector<gpu::MetalGraphInput> inputs;
    const auto bind = [&](std::span<const std::byte> bytes) {
        const auto id = builder.resource("MoE input", bytes.size(), Kind::input);
        inputs.push_back({id, 0, bytes});
        return id;
    };
    for (uint32_t t = 0; t < tokens; ++t) {
        for (uint32_t i = 0; i < width; ++i) {
            activation[t][i] = float(int((i * 19 + t * 23) % 131) - 65) / 128.f;
        }
        x[t] = bind(std::as_bytes(std::span(activation[t])));
        ids[t] = bind(std::as_bytes(std::span(routes).subspan(t * slots, slots)));
        scores[t] = bind(std::as_bytes(std::span(probabilities).subspan(t * slots, slots)));
        rows[t] = {x[t], ids[t], scores[t]};
    }
    const auto packed = builder.pack_rows(x, width);
    const auto packed_ids = builder.pack_rows(ids, slots);
    const auto packed_scores = builder.pack_rows(scores, slots);
    const auto active = builder.affine_q4_window_swiglu(routed.gate, routed.up, {packed, packed_ids}, flag,
                            {intermediate, width, tokens, slots, experts, false})[0];
    const auto weighted = builder.affine_q4_window_down(routed.down, {active, packed_ids, packed_scores}, flag,
                            {width, intermediate, tokens, slots, experts, true})[0];
    const auto shared_active = builder.affine_swiglu(shared.gate, shared.up, packed, flag, intermediate, width, tokens);
    const auto shared_proj = builder.floats(tokens * width, "Shared values", Kind::output);
    const auto gate_proj = builder.floats(tokens, "Shared scalars", Kind::output);
    builder.affine_matmul(shared.down, builder.read(shared_active), builder.write(shared_proj), flag,
                          width, intermediate, tokens);
    builder.affine_matmul(shared_gate, builder.read(packed), builder.write(gate_proj), flag, 1, width, tokens);
    const auto weighted_output = builder.floats(tokens * width, "Routed values", Kind::output);
    builder.copy(weighted, weighted_output, tokens * width * sizeof(float));
    std::vector<gpu::MetalGraphRead> outputs{{weighted_output, 0, tokens * width * sizeof(float)},
                                            {shared_proj, 0, tokens * width * sizeof(float)},
                                            {gate_proj, 0, tokens * sizeof(float)}};
    const auto add_window = [&](std::span<const Builder::AffineWindowInputs> window, bool bf16,
                                bool unaligned = false) {
        const auto count = window.size();
        const auto branch = builder.affine_window_moe(unaligned ? unaligned_routed : routed, shared, shared_gate,
                                                      window, flag,
                                                      width, intermediate, slots, experts, bf16);
        const auto packed_branch = builder.floats(count * width, "Fused MoE values", Kind::output);
        for (uint32_t i = 0; i < count; ++i) {
            builder.copy(branch[i], packed_branch, width * sizeof(float), 0, i * width * sizeof(float));
        }
        outputs.push_back({packed_branch, 0, count * width * sizeof(float)});
        return outputs.size() - 1;
    };
    const auto paired_fp32 = add_window(std::span(rows).first(2), false);
    const auto batch_fp32 = add_window(rows, false);
    const auto batch_bf16 = add_window(rows, true);
    const auto copied_fp32 = add_window(rows, false, true);
    const auto copied_bf16 = add_window(rows, true, true);
    require(std::ranges::count_if(builder.description.resources, [](const auto& r) {
                return r.kind == Kind::weight && r.label.starts_with("unaligned gate.") && r.label.ends_with(".aligned");
            }) == 2, ErrorCode::numerical, "Window expert coefficient copies were not reused");
    std::array<size_t, tokens> scalar_fp32, scalar_bf16;
    for (uint32_t token = 0; token < tokens; ++token) {
        const auto one = std::span(rows).subspan(token, 1);
        scalar_fp32[token] = add_window(one, false);
        scalar_bf16[token] = add_window(one, true);
    }
    const std::array<float, 4> injection{};
    std::array<float, 4 * width> initial_residual;
    for (size_t i = 0; i < initial_residual.size(); ++i) {
        initial_residual[i] = float(int(i % 113) - 56) / 64.f;
    }
    const auto gates = bind(std::as_bytes(std::span(injection)));
    const auto initial = bind(std::as_bytes(std::span(initial_residual)));
    const auto add_fused_residual = [&](bool bf16) {
        std::array<Builder::AffineWindowResidual, tokens> residuals;
        for (auto& row : residuals) {
            row = {gates, builder.floats(initial_residual.size(), "MoE residual", Kind::output)};
            builder.copy(initial, row.residual, sizeof(initial_residual));
        }
        builder.affine_window_moe(routed, shared, shared_gate, rows, flag, width, intermediate,
                                  slots, experts, bf16, residuals);
        const auto first = outputs.size();
        for (const auto& row : residuals) {
            outputs.push_back({row.residual, 0, sizeof(initial_residual)});
        }
        return first;
    };
    const auto fused_fp32 = add_fused_residual(false);
    const auto fused_bf16 = add_fused_residual(true);
    for (const auto& out : outputs) {
        builder.description.observables.push_back(out.resource);
    }
    auto graph = builder.compile(device, std::move(builder.description), 2u << 20);
    const auto result = take(graph.execute(graph.plan().key(), inputs, outputs));
    require(result[batch_fp32] == result[copied_fp32] && result[batch_bf16] == result[copied_bf16],
            ErrorCode::numerical, "Copied MoE gate/up coefficients changed expert outputs");
    const auto load = [&](size_t buffer, uint32_t element) {
        float value;
        std::memcpy(&value, result[buffer].data() + element * sizeof(float), sizeof(float));
        return value;
    };
    for (size_t buffer = paired_fp32; buffer <= batch_fp32; ++buffer) {
        for (uint32_t i = 0; i < result[buffer].size() / sizeof(float); ++i) {
            const float gate = 1.f / (1.f + std::exp(-load(2, i / width)));
            const float expected = load(0, i) + gate * load(1, i);
            const float tolerance = 2e-4f * std::max({1.f, std::abs(load(0, i)), std::abs(gate * load(1, i))});
            require(std::abs(load(buffer, i) - expected) <= tolerance, ErrorCode::numerical,
                    "Fused affine window MoE differs from separate routed and shared projections");
        }
    }
    for (uint32_t token = 0; token < tokens; ++token) {
        const auto offset = token * width * sizeof(float);
        require(std::equal(result[scalar_fp32[token]].begin(), result[scalar_fp32[token]].end(),
                           result[batch_fp32].begin() + offset) &&
                    std::equal(result[scalar_bf16[token]].begin(), result[scalar_bf16[token]].end(),
                               result[batch_bf16].begin() + offset),
                ErrorCode::numerical, "Grouping four MoE rows changed the original per-route arithmetic");
    }
    for (uint32_t i = 0; i < tokens * width; ++i) {
        const float value = load(batch_bf16, i);
        require((std::bit_cast<uint32_t>(value) & 0xffffu) == 0,
                ErrorCode::numerical, "BF16 MoE returned an unrounded branch");
    }
    for (uint32_t token = 0; token < tokens; ++token) {
        for (uint32_t i = 0; i < initial_residual.size(); ++i) {
            const auto branch = token * width + i % width;
            // Zero logits give all four streams a checkable injection coefficient of one.
            const float f32 = initial_residual[i] + load(batch_fp32, branch);
            const float bf16 = cpu::bf16_to_f32(cpu::f32_to_bf16(initial_residual[i] + load(batch_bf16, branch)));
            require(load(fused_fp32 + token, i) == f32 && load(fused_bf16 + token, i) == bf16,
                    ErrorCode::numerical, "Fused affine MoE residual differs from separate writeback");
        }
    }
}

void check_affine_expert_swiglu(const std::filesystem::path& library) {
    using Kind = graph::ResourceKind;
    constexpr uint32_t rows = 20, columns = 512, experts = 3, slots = 3, tokens = 3;
    const std::array<uint32_t, tokens * slots> routes{2, 0, 2, 1, 2, 2, 0, 2, 1};
    std::array<float, tokens * columns> input{};
    for (size_t i = 0; i < input.size(); ++i) {
        input[i] = float(int(i * 43 % 137) - 68) / 91.f;
    }
    auto device = take(gpu::MetalMatvec::create(library, 16u << 20));
    for (const auto bits : {4u, 5u, 6u, 8u}) {
        Fixture gate_fixture, up_fixture;
        std::vector<uint8_t> codes(rows * columns * experts);
        for (size_t i = 0; i < codes.size(); ++i) {
            codes[i] = uint8_t((i * 19 + i / columns * 7) % (1u << bits));
        }
        const auto gate = gate_fixture.affine_weights(rows, columns, experts, bits, 64, codes);
        std::ranges::reverse(codes);
        const auto up = up_fixture.affine_weights(rows, columns, experts, bits, 64, codes);
        gpu::detail::MetalTensorGraphBuilder builder;
        builder.description.key = {"affine-swiglu", "fp32", "test", device.graph_device_generation(),
                                   tokens, 1, graph::OutputMode::full_logits};
        const auto g = builder.weight("gate", gate), u = builder.weight("up", up);
        const auto status = builder.resource("Status", sizeof(uint32_t), Kind::state);
        builder.zero(status);
        builder.description.statuses.push_back({status, 0, "Affine SwiGLU projection failed"});
        const auto flag = builder.update(status);
        std::array<graph::ResourceId, tokens> x, ids;
        std::vector<gpu::MetalGraphInput> inputs;
        for (uint32_t t = 0; t < tokens; ++t) {
            x[t] = builder.floats(columns, "Expert input row", Kind::input);
            ids[t] = builder.resource("Expert routes", slots * sizeof(uint32_t), Kind::input);
            inputs.push_back({x[t], 0, std::as_bytes(std::span(input).subspan(t * columns, columns))});
            inputs.push_back({ids[t], 0, std::as_bytes(std::span(routes).subspan(t * slots, slots))});
        }
        const auto packed = builder.pack_rows(x, columns);
        const auto packed_ids = builder.pack_rows(ids, slots);
        const auto groups = builder.group_expert_routes(packed_ids, tokens, slots, experts, flag,
                                                         gpu::detail::AffineMath::fp32_ordered);
        const auto separate_g = builder.floats(tokens * slots * rows), separate_u = builder.floats(tokens * slots * rows);
        const gpu::detail::Bf16ProjectionShape shape{rows, columns, tokens, slots, experts, false};
        builder.project_experts(g, packed, separate_g, packed_ids, flag, shape);
        builder.project_experts(u, packed, separate_u, packed_ids, flag, shape);
        const auto expected = builder.floats(tokens * slots * rows, "Composed output", Kind::output);
        builder.swiglu(builder.read(separate_g), builder.read(separate_u), expected, tokens * slots, rows, rows);
        const auto grouped = builder.affine_swiglu(g, u, packed, flag, rows, columns, tokens, &groups);
        const auto paired = builder.affine_swiglu_pair(g, u, {x[0], x[1]}, flag, rows, columns, experts, slots,
                                                        std::array{ids[0], ids[1]});
        const auto actual = builder.floats(tokens * slots * rows, "Grouped output", Kind::output);
        const auto actual_pair = builder.floats(2 * slots * rows, "Paired output", Kind::output);
        constexpr uint64_t row_bytes = slots * rows * sizeof(float);
        builder.copy(grouped, actual, tokens * row_bytes);
        builder.copy(paired[0], actual_pair, row_bytes);
        builder.copy(paired[1], actual_pair, row_bytes, 0, row_bytes);

        builder.description.observables = {expected, actual, actual_pair};
        std::vector<gpu::MetalGraphRead> outputs{{expected, 0, tokens * row_bytes}, {actual, 0, tokens * row_bytes},
                                                 {actual_pair, 0, 2 * row_bytes}};
        std::array<float, tokens * slots * columns> routed_input{};
        std::array<float, tokens * slots> scores{};
        if (bits == 4) {
            const auto window = builder.affine_q4_window_swiglu(g, u, {packed, packed_ids}, flag, shape)[0];
            const auto window_output = builder.floats(tokens * slots * rows, "Position-local SwiGLU", Kind::output);
            builder.copy(window, window_output, tokens * row_bytes);
            builder.description.observables.push_back(window_output);
            outputs.push_back({window_output, 0, tokens * row_bytes});

            for (size_t i = 0; i < routed_input.size(); ++i) {
                routed_input[i] = input[i % input.size()] + float(i / columns) / 128.f;
            }
            for (size_t i = 0; i < scores.size(); ++i) {
                scores[i] = float(i + 1) / 24.f;
            }
            const auto rx = builder.floats(routed_input.size(), "Routed inputs", Kind::input);
            const auto rp = builder.floats(scores.size(), "Router scores", Kind::input);
            inputs.push_back({rx, 0, std::as_bytes(std::span(routed_input))});
            inputs.push_back({rp, 0, std::as_bytes(std::span(scores))});
            const auto reference_down = builder.floats(tokens * slots * rows, "Ordered down", Kind::output);
            const gpu::detail::Bf16ProjectionShape down_shape{rows, columns, tokens, slots, experts, true};
            builder.project_experts(u, rx, reference_down, packed_ids, flag, down_shape);
            const auto down = builder.affine_q4_window_down(u, {rx, packed_ids, rp}, flag, down_shape)[0];
            const auto down_output = builder.floats(tokens * rows, "Position-local down sum", Kind::output);
            builder.copy(down, down_output, tokens * rows * sizeof(float));
            builder.description.observables.insert(builder.description.observables.end(), {reference_down, down_output});
            outputs.push_back({reference_down, 0, tokens * row_bytes});
            outputs.push_back({down_output, 0, tokens * rows * sizeof(float)});
        }
        auto graph = builder.compile(device, std::move(builder.description), 1u << 20);
        const auto observed = take(graph.execute(graph.plan().key(), inputs, outputs));
        require(observed[0] == observed[1] && std::ranges::equal(observed[2], std::span(observed[0]).first(2 * row_bytes)),
                ErrorCode::numerical, "Fused affine SwiGLU changed projection arithmetic or route slot order");
        if (bits == 4) {
            const auto load = [](const std::vector<std::byte>& bytes, uint32_t i) {
                float value;
                std::memcpy(&value, bytes.data() + i * sizeof(float), sizeof(value));
                return value;
            };
            const auto close = [](float actual, float expected) {
                return std::abs(actual - expected) <= 2e-4f * std::max(1.f, std::abs(expected));
            };
            for (uint32_t i = 0; i < tokens * slots * rows; ++i) {
                require(close(load(observed[3], i), load(observed[0], i)), ErrorCode::numerical,
                        "Position-local Q4 SwiGLU differs from the ordered result");
            }
            for (uint32_t token = 0; token < tokens; ++token) {
                for (uint32_t row = 0; row < rows; ++row) {
                    float value = 0.f;
                    for (uint32_t slot = 0; slot < slots; ++slot) {
                        const uint32_t route = token * slots + slot;
                        value += scores[route] * load(observed[4], route * rows + row);
                    }
                    require(close(load(observed[5], token * rows + row), value), ErrorCode::numerical,
                            "Position-local Q4 down sum differs from the ordered result");
                }
            }
        }
    }
}




void check_retained_bf16_projection(const std::filesystem::path& library) {
    using Builder = gpu::detail::MetalTensorGraphBuilder;
    using Storage = gpu::detail::Bf16ProjectionStorage;
    constexpr uint32_t columns = 256, rows = 128;
    Fixture fixture;
    std::vector<uint8_t> codes(rows * columns);
    for (size_t i = 0; i < codes.size(); ++i) codes[i] = uint8_t(i * 19 + i / columns);
    const auto weights = fixture.affine_weights(rows, columns, 1, 8, 64, codes);
    auto device = take(gpu::MetalMatvec::create(library, 16u << 20));
    for (uint32_t tokens : {1u, 2u, 4u, 9u, 33u}) {
        Builder builder;
        builder.description.key = {"bf16-retained-projection", "bf16", "retained-cpu-dispatch-v1",
                                   device.graph_device_generation(), tokens, 1, graph::OutputMode::full_logits};
        std::vector<uint16_t> values(tokens * columns);
        for (size_t i = 0; i < values.size(); ++i)
            values[i] = cpu::f32_to_bf16(float(int(i * 13 % 67) - 33) / 128.f);
        const auto input = builder.constant("BF16 rows", std::as_bytes(std::span(values)));
        const auto weight = builder.weight("Q8 matrix", weights);
        const auto status = builder.resource("Status", 4, graph::ResourceKind::state);
        builder.zero(status);
        builder.description.statuses.push_back({status, 0, "Retained Q8 projection failed"});
        const std::array segments{Builder::AffineProjectionSegment{weight, rows, {}}};
        const auto compact = builder.tiled_project_q8(device, input, segments, columns, tokens, rows, builder.update(status));
        const auto retained = builder.tiled_project_q8(device, input, segments, columns, tokens, rows,
                                                       builder.update(status), true, Storage::retained);
        const uint64_t bytes = uint64_t{tokens} * rows * sizeof(uint16_t);
        require(builder.description.resources[compact].bytes == bytes &&
                    builder.description.resources[retained].bytes >= bytes,
                ErrorCode::numerical, "Retained projection lost its logical prefix or physical backing");
        if (device.apple_gpu_family() == 9 && (tokens == 4 || tokens == 9))
            require(builder.description.resources[retained].bytes > bytes, ErrorCode::numerical,
                    "Register projection unexpectedly discarded its padded capacity");
        builder.export_output(compact, "Compact BF16 result");
        const auto live = builder.resource("Retained live prefix", bytes, graph::ResourceKind::output);
        builder.copy(retained, live, bytes);
        builder.description.observables.push_back(live);
        auto graph = builder.compile(device, std::move(builder.description), 1u << 20);
        const std::array reads{gpu::MetalGraphRead{compact, 0, bytes}, gpu::MetalGraphRead{live, 0, bytes}};
        const auto result = take(graph.execute(graph.plan().key(), {}, reads));
        require(result[0] == result[1], ErrorCode::numerical, "Retaining BF16 padding changed live output bits");
    }
}

void check_graph_ticket(const std::filesystem::path& library) {
    using Builder = gpu::detail::MetalTensorGraphBuilder;
    using Kind = graph::ResourceKind;
    constexpr uint32_t width = 128;
    for (uint32_t action = 0; action < 5; ++action) {
        auto device = take(gpu::MetalMatvec::create(library, 4u << 20));
        auto state = take(device.create_graph_buffer(Kind::state, 4));
        Builder builder;
        builder.description.key = {"graph-ticket", "fp32", "ticket-cpu-dispatch-v1",
                                   device.graph_device_generation(), 1, 1, graph::OutputMode::full_logits};
        const auto a = builder.floats(width, "First input", Kind::input);
        const auto b = builder.floats(width, "Second input", Kind::input);
        const auto temporary = builder.floats(width);
        const auto output = builder.floats(width, "Ticket result", Kind::output);
        const auto status = builder.resource("Status", 4, Kind::state);
        builder.zero(status);
        if (action == 3) std::get<graph::Fill>(builder.description.nodes.back().operation).value = 1;
        builder.description.statuses.push_back({status, 0, "Injected ticket failure"});
        builder.swiglu(builder.read(a), builder.read(b), temporary, 1, width, width);
        require(builder.export_output(temporary, "Published prefix") == temporary &&
                    !attempt([&] { return builder.export_output(a, "Invalid input output"); }),
                ErrorCode::numerical, "Computed output export changed identity or accepted an input");
        const auto packed = builder.resource("Direct BF16 destination", width * sizeof(uint16_t));
        builder.pack_affine_bf16(builder.read(a), packed);
        builder.export_output(packed, "Published BF16 prefix");
        const auto boundary = static_cast<graph::NodeId>(builder.description.nodes.size());
        builder.swiglu(builder.read(temporary), builder.read(b), output, 1, width, width);
        builder.description.observables.push_back(output);
        auto program = builder.compile(device, std::move(builder.description), 4096);
        const auto key = program.plan().key();
        std::array<float, width> x, y;
        for (uint32_t i = 0; i < width; ++i) {
            x[i] = float(int(i % 17) - 8) / 19.f;
            y[i] = float(int(i % 13) - 6) / 11.f;
        }
        const std::array inputs{gpu::MetalGraphInput{a, 0, std::as_bytes(std::span(x))},
                                gpu::MetalGraphInput{b, 0, std::as_bytes(std::span(y))}};
        const std::array reads{gpu::MetalGraphRead{output, 0, width * sizeof(float)},
                               gpu::MetalGraphRead{temporary, 0, width * sizeof(float)},
                               gpu::MetalGraphRead{packed, 0, width * sizeof(uint16_t)}};
        if (action == 4) {
            const auto expected = take(program.execute(key, inputs, reads));
            auto ticket = take(program.submit(key, inputs, reads, boundary));
            std::jthread canceller([&] { ticket.cancel(); });
            auto result = ticket.wait();
            canceller.join();
            if (result) {
                require(*result == expected && device.snapshot_graph_state(state, 0, 4).has_value(),
                        ErrorCode::numerical, "Accepted ticket lost its cancellation race or result");
            } else {
                require(result.error().code == ErrorCode::invalid_argument &&
                            !device.snapshot_graph_state(state, 0, 4),
                        ErrorCode::numerical, "Cancelled ticket reused its unpublished state");
            }
            continue;
        }
        if (action == 0) {
            const auto expected = take(program.execute(key, inputs, reads));
            std::array<uint16_t, width> rounded;
            std::ranges::transform(x, rounded.begin(), cpu::f32_to_bf16);
            check(expected[2], rounded);
            require(!program.submit(key, inputs, reads, graph::NodeId{0}) &&
                        device.snapshot_graph_state(state, 0, 4).has_value(),
                    ErrorCode::numerical, "Rejected ticket boundary changed context health");
            Builder tail;
            tail.description.key = key;
            const auto scratch = tail.resource("Private continuation state", 4, Kind::state);
            tail.zero(scratch);
            tail.description.observables.push_back(scratch);
            auto next = tail.compile(device, std::move(tail.description), 4096);
            auto parent = take(program.submit(key, inputs, reads));
            require(!program.submit(key, {}, {}, {}, &parent), ErrorCode::numerical,
                    "Continuation accepted aliased output");
            auto pending = take(next.submit(key, {}, {}, {}, &parent));
            require(!pending.wait() && take(parent.wait()) == expected &&
                        !device.snapshot_graph_state(state, 0, 4) && !program.submit(key, inputs, reads),
                    ErrorCode::numerical, "Continuation lost its exclusive graph lease");
            auto resumed = take(program.submit(key, inputs, reads, boundary, &pending));
            require(!resumed.wait() && take(pending.wait()).empty() && take(resumed.wait()) == expected,
                    ErrorCode::numerical, "Resumed verification lost its predecessor or changed the result");
            auto ticket = take(program.submit(key, inputs, reads, boundary));
            x.fill(99.f);
            y.fill(-99.f); // Submitted inputs are owned copies, not borrowed spans.
            require(!program.execute(key, inputs, reads) && !device.snapshot_graph_state(state, 0, 4),
                    ErrorCode::numerical, "Pending ticket allowed context mutation or readback");
            auto moved = std::move(ticket);
            require(!ticket.ready(), ErrorCode::numerical, "Moved ticket retained its command lease");
            // Destroy the public graph before completion: the ticket must own
            // its pipelines, parameters, arena and external resources itself.
            std::optional<gpu::MetalGraph> owner(std::move(program));
            owner.reset();
            require(take(moved.wait()) == expected && !moved.wait() &&
                        device.snapshot_graph_state(state, 0, 4).has_value(),
                    ErrorCode::numerical, "Split ticket lost resources, results or its one-shot terminal state");
        } else {
            {
                auto ticket = take(program.submit(key, inputs, reads, boundary));
                if (action == 1) {
                    ticket.cancel();
                    const auto cancelled = ticket.wait();
                    require(!cancelled && cancelled.error().code == ErrorCode::invalid_argument,
                            ErrorCode::numerical, "Cancelled ticket published output");
                } else if (action == 3) {
                    const auto failed = ticket.wait();
                    require(!failed && failed.error().code == ErrorCode::numerical,
                            ErrorCode::numerical, "Ticket published output before checking numerical status");
                }
                // action 2 deliberately abandons a submitted ticket.
            }
            require(!program.execute(key, inputs, reads) && !device.snapshot_graph_state(state, 0, 4),
                    ErrorCode::numerical, "Cancelled or abandoned ticket reused unpublished GPU state");
        }
    }
}

// Native down is allowed to load bounded, discarded MMA rows. Poisoning
// every padding element with BF16 NaN must not change any live output.
void check_native_expert_dirty_padding(const std::filesystem::path& library) {
    using Builder = gpu::detail::MetalTensorGraphBuilder;
    using Kind = graph::ResourceKind;
    constexpr uint32_t width = 128, experts = 16;
    auto device = take(gpu::MetalMatvec::create(library, 32u << 20));
    for (const uint32_t bits : {4u, 8u}) {
        std::array<Fixture, 6> fixtures;
        std::array<Tensor, 6> tensors;
        for (uint32_t i = 0; i < tensors.size(); ++i) {
            const uint32_t n = i < 3 ? experts : 1u, b = i < 3 ? bits : 8u;
            std::vector<uint8_t> codes(uint64_t{width} * width * n);
            for (size_t j = 0; j < codes.size(); ++j)
                codes[j] = uint8_t((j * 19 + j / width * 7 + i) % (1u << b));
            tensors[i] = fixtures[i].affine_weights(width, width, n, b, i < 3 ? 64 : 128, codes);
        }
        for (const auto [tokens, tile] : std::array<std::pair<uint32_t, uint32_t>, 16>{
                 {{1, 0}, {2, 0}, {3, 0}, {4, 0}, {5, 0}, {8, 0}, {13, 0}, {16, 0}, {5, 8}, {9, 8}, {17, 8}, {33, 8},
                  {5, 32}, {9, 32}, {17, 32}, {33, 32}}}) {
            const uint32_t slots = !tile && tokens >= 4 ? 8 : 2;
            Builder builder;
            builder.stage_affine_repack_sources(bits == 8 && tokens >= 8);
            builder.description.key = {"native-moe-dirty-padding", "bf16", "padding-cpu-dispatch-v1",
                                       device.graph_device_generation(), tokens, 1, graph::OutputMode::full_logits};
            std::array<graph::ResourceId, 3> routed, shared;
            for (uint32_t i = 0; i < 3; ++i) {
                routed[i] = builder.weight("routed " + std::to_string(i), tensors[i]);
                shared[i] = builder.weight("shared " + std::to_string(i), tensors[i + 3]);
            }
            std::vector<uint16_t> input(tokens * width);
            for (size_t i = 0; i < input.size(); ++i)
                input[i] = cpu::f32_to_bf16(float(int(i * 43 % 137) - 68) / 8192.f);
            std::vector<uint32_t> ids(tokens * slots);
            for (uint32_t t = 0; t < tokens; ++t)
                for (uint32_t k = 0; k < slots; ++k) ids[t * slots + k] = (t / 3 + k) % experts;
            Fixture input_fixture;
            const auto input_image = input_fixture.padded_bf16_rows(input, width);
            const auto x = builder.weight("BF16 expert inputs", input_image);
            const auto routes = builder.constant("Fixed expert IDs", std::as_bytes(std::span(ids)));
            const auto status = builder.resource("Status", 4, Kind::state);
            builder.zero(status);
            builder.description.statuses.push_back({status, 0, "Native padded experts failed"});
            const auto flag = builder.update(status);
            // Atomic grouping can permute rows across SIMD groups. Both A/B
            // paths must consume the very same mapping, not regroup the IDs.
            std::optional<Builder::ExpertGroups> groups;
            if (tile) groups = builder.group_expert_routes(routes, tokens, slots, experts, flag,
                gpu::detail::AffineMath::bf16_simd_mma, true, tile, (width / 32 << 16) | (width / 64));
            std::vector<gpu::MetalGraphRead> outputs;
            const auto capture = [&](graph::ResourceId id, uint64_t bytes) {
                const auto result = builder.resource("Logical expert output", bytes, Kind::output);
                builder.copy(id, result, bytes);
                builder.description.observables.push_back(result);
                outputs.push_back({result, 0, bytes});
            };
            for (const bool dirty : {false, true}) {
                const auto first_resource = builder.description.resources.size();
                const auto first_node = builder.description.nodes.size();
                std::optional<graph::ResourceId> residual;
                if (!tile) {
                    const std::vector<float> probabilities(tokens * slots, 1.f / slots), zeros(tokens * 4, 0.f);
                    const auto prob = builder.constant("Route probabilities", std::as_bytes(std::span(probabilities)));
                    const auto gate = builder.constant("Shared scalar gate", std::as_bytes(std::span(zeros).first(tokens)));
                    const auto inject = builder.constant("Residual injection", std::as_bytes(std::span(zeros)));
                    residual = builder.floats(uint64_t{tokens} * width * 4, "Residual", Kind::state);
                    builder.zero(*residual);
                    const bool chained = (tokens == 3 || (tokens == 8 && bits == 4)) && device.apple_gpu_family() == 9;
                    builder.short_affine_experts(device, routed, shared, x, routes, prob, gate, *residual, inject,
                                                 flag, tokens, slots, experts, width, width, {},
                                                 (tokens == 3 || tokens >= 8) && (!chained || dirty));
                    // Use the original two-row Column reference on the clean
                    // pass. The fixture has at most ten distinct routed experts,
                    // so both descriptor grids fit the eight-row allocation.
                    if (tokens == 8 || tokens == 3) {
                        const bool mpp = tokens == 8 && bits == 8 && device.apple_gpu_family() == 9;
                        const std::string path = chained && !dirty ? "short" : mpp ? "mpp" : "column";
                        unsigned matched = 0;
                        for (size_t i = first_node; i < builder.description.nodes.size(); ++i) {
                            auto* k = std::get_if<graph::Kernel>(&builder.description.nodes[i].operation);
                            if (!k) continue;
                            if (!dirty && k->function == "tensor_group_short_affine_experts") {
                                const uint32_t limit = 2;
                                auto& arg = k->constants.at(1);
                                require(arg.index == 7 && arg.bytes.size() == sizeof(limit), ErrorCode::numerical,
                                        "Unexpected expert tile limit binding");
                                std::memcpy(arg.bytes.data(), &limit, sizeof(limit));
                            }
                            if (!k->function.starts_with("tensor_affine_" + path + "_moe_")) continue;
                            ++matched;
                            if (chained && dirty) {
                                require(k->function == (bits == 4 ? "tensor_affine_column_moe_chained_q4"
                                                                 : "tensor_affine_column_moe_chained_q8"),
                                        ErrorCode::numerical, "Expected chained experts");
                            } else if (!dirty && !chained) {
                                k->function.replace(k->function.find(path), path.size(), "short");
                            }
                        }
                        require(matched == (chained && dirty ? 1u : 2u), ErrorCode::numerical, "Expected expert passes");
                    }
                } else {
                    (void)builder.tiled_prefill_experts(device, routed, shared, x, *groups, width, width);
                }
                std::optional<graph::ResourceId> active, down;
                for (size_t i = first_resource; i < builder.description.resources.size(); ++i) {
                    const auto& name = builder.description.resources[i].label;
                    if (name == "Short affine expert BF16 intermediate" || name == "staged expert BF16 activation")
                        active = static_cast<graph::ResourceId>(i);
                    if (name == "Short affine expert BF16 output" || name == "staged expert output")
                        down = static_cast<graph::ResourceId>(i);
                }
                require(active && down, ErrorCode::numerical, "Missing native expert scratch");
                // Test-only initialization goes before its producer, never
                // between gate/up and down. Production has neither fill.
                builder.zero(*active);
                auto fill = std::move(builder.description.nodes.back());
                builder.description.nodes.pop_back();
                std::get<graph::Fill>(fill.operation).value = dirty ? 0xff : 0;
                const auto producer = std::ranges::find_if(builder.description.nodes, [&](const auto& n) {
                    const auto* k = std::get_if<graph::Kernel>(&n.operation);
                    return k && std::ranges::any_of(k->bindings, [&](const auto& b) {
                        return b.resource == *active && b.access != graph::Access::read;
                    });
                });
                require(producer != builder.description.nodes.end(), ErrorCode::numerical, "Missing expert producer");
                builder.description.nodes.insert(producer, std::move(fill));
                const auto bytes = uint64_t{tokens} * (slots + 1) * width * 2;
                capture(*active, builder.description.resources[*active].bytes);
                capture(*down, bytes);
                if (residual) capture(*residual, uint64_t{tokens} * width * 4 * sizeof(float));
            }
            auto program = builder.compile(device, std::move(builder.description), 4u << 20);
            for (uint32_t replay = 0; replay < 3; ++replay) {
                const auto result = take(program.execute(program.plan().key(), {}, outputs));
                const size_t half = result.size() / 2;
                const size_t live_bytes = uint64_t{tokens} * (slots + 1) * width * 2;
                const auto mismatch = std::mismatch(result[0].begin(), result[0].begin() + live_bytes, result[half].begin());
                if (mismatch.first != result[0].begin() + live_bytes)
                    fail(ErrorCode::numerical, std::format("Dirty SwiGLU bits={} tokens={} tile={} replay={} first_byte={} clean={} dirty={}",
                        bits, tokens, tile, replay, mismatch.first - result[0].begin(),
                        std::to_integer<unsigned>(*mismatch.first), std::to_integer<unsigned>(*mismatch.second)));

                for (size_t i = live_bytes; i < result[0].size(); ++i)
                    require(result[0][i] == std::byte{0} && result[half][i] == std::byte{0xff},
                            ErrorCode::numerical, "Padding poison was not retained through the expert passes");
                for (size_t i = 1; i < half; ++i)
                    require(result[i] == result[i + half], ErrorCode::numerical,
                            "Dirty MMA padding changed a logical native expert output");
            }
        }
    }
}

void check_adaptive_affine_experts(const std::filesystem::path& library) {
    using Builder = gpu::detail::MetalTensorGraphBuilder;
    using Kind = graph::ResourceKind;
    constexpr uint32_t width = 128, tokens = 110, experts = 4;
    std::array<float, tokens * width> input;
    for (size_t i = 0; i < input.size(); ++i) {
        input[i] = float(int(i * 43 % 137) - 68) / 91.f;
    }
    std::array<uint32_t, tokens> routes;
    auto first = routes.begin();
    constexpr std::array counts{5, 14, 25, 66};
    for (uint32_t expert = 0; expert < experts; ++expert) {
        first = std::fill_n(first, counts[expert], expert);
    }
    std::ranges::rotate(routes, routes.begin() + 37);
    require(Builder::affine_expert_tile_rows(256, 8, 256, 64) == 8 &&
                Builder::affine_expert_tile_rows(512, 8, 256, 64) == 16 &&
                Builder::affine_expert_tile_rows(1023, 8, 256, 64) == 32 &&
                Builder::affine_expert_tile_rows(1024, 8, 128, 64) == 64 &&
                Builder::affine_expert_tile_rows(1024, 8, 128, 32) == 32,
            ErrorCode::numerical, "Expert route density or hardware tile cap was ignored");
    auto device = take(gpu::MetalMatvec::create(library, 16u << 20));
    for (const auto bits : {4u, 5u, 6u, 8u}) {
        std::vector<uint8_t> codes(width * width * experts);
        for (size_t i = 0; i < codes.size(); ++i) {
            codes[i] = uint8_t((i * 19 + i / width * 7) % (1u << bits));
        }
        Fixture gate, up;
        Builder builder;
        builder.description.key = {"adaptive-experts", "bf16", "test", device.graph_device_generation(),
                                   tokens, 1, graph::OutputMode::full_logits};
        const auto gate_weight = gate.affine_weights(width, width, experts, bits, 64, codes);
        std::ranges::reverse(codes);
        const auto up_weight = up.affine_weights(width, width, experts, bits, 64, codes);
        const auto g = builder.weight("gate", gate_weight), u = builder.weight("up", up_weight);
        const auto status = builder.resource("Status", sizeof(uint32_t), Kind::state);
        builder.zero(status);
        builder.description.statuses.push_back({status, 0, "Adaptive affine experts failed"});
        const auto flag = builder.update(status);
        const auto x = builder.floats(input.size(), "Expert inputs", Kind::input);
        const auto ids = builder.resource("Expert IDs", sizeof(routes), Kind::input);
        const std::array inputs{gpu::MetalGraphInput{x, 0, std::as_bytes(std::span(input))},
                                gpu::MetalGraphInput{ids, 0, std::as_bytes(std::span(routes))}};
        const auto group = [&](uint32_t max_rows) {
            return builder.group_expert_routes(ids, tokens, 1, experts, flag, gpu::detail::AffineMath::bf16_simd_mma,
                                               true, max_rows);
        };
        constexpr std::array<uint32_t, 5> rows{0, 8, 16, 32, 64};
        std::vector<gpu::MetalGraphRead> outputs;
        const auto capture = [&](graph::ResourceId source) {
            const auto bytes = builder.read(source).bytes;
            const auto output = builder.resource("Expert comparison", bytes, Kind::output);
            builder.copy(source, output, bytes);
            builder.description.observables.push_back(output);
            outputs.push_back({output, 0, bytes});
        };
        for (const auto tile_rows : rows) {
            const auto groups = group(tile_rows);
            capture(*groups.inverse);
            capture(groups.tiles);
            for (const bool round_activation : {false, true}) {
                const auto active = [&] {
                    if (groups.specialized_tiles) {
                        return builder.affine_sorted_swiglu_bf16(g, u, x, groups, flag, width, width, round_activation);
                    }
                    const auto project = [&](graph::ResourceId weight) {
                        return builder.affine_sorted_matmul_bf16(weight, x, groups, flag, width, width,
                                                                Builder::SortedExpertInput::token_f32);
                    };
                    return builder.swiglu_bf16(project(g), project(u), round_activation);
                }();
                capture(active);
                capture(builder.affine_sorted_matmul_bf16(g, active, groups, flag, width, width,
                                                         Builder::SortedExpertInput::grouped_bf16));
            }
        }
        auto graph = builder.compile(device, std::move(builder.description), 2u << 20);
        const auto result = take(graph.execute(graph.plan().key(), inputs, outputs));
        constexpr size_t group_outputs = 6, row_bytes = width * sizeof(uint16_t);
        std::array<uint32_t, tokens> reference;
        std::memcpy(reference.data(), result[0].data(), sizeof(reference));
        for (size_t index = 1; index < rows.size(); ++index) {
            const size_t offset = index * group_outputs;
            std::array<uint32_t, tokens> actual;
            std::memcpy(actual.data(), result[offset].data(), sizeof(actual));
            for (uint32_t route = 0; route < tokens; ++route) {
                require(reference[route] < tokens && actual[route] < tokens, ErrorCode::numerical,
                        "Adaptive affine expert route out of range");
                for (size_t i = 2; i < group_outputs; ++i) {
                    require(std::ranges::equal(std::span(result[i]).subspan(reference[route] * row_bytes, row_bytes),
                                               std::span(result[offset + i]).subspan(actual[route] * row_bytes, row_bytes)),
                            ErrorCode::numerical, "Adaptive affine expert fusion changed a BF16 activation or down output");
                }
            }
            std::vector<std::array<uint32_t, 4>> tiles(result[offset + 1].size() / 16);
            std::memcpy(tiles.data(), result[offset + 1].data(), result[offset + 1].size());
            uint32_t active_rows = 0;
            for (uint32_t i = 1; i <= tiles.front()[0]; ++i) {
                require(tiles[i][2] > 0 && tiles[i][2] <= rows[index], ErrorCode::numerical,
                        "Expert tile exceeded the selected width");
                active_rows += tiles[i][2];
            }
            require(active_rows == tokens, ErrorCode::numerical, "Expert tiles lost routes");
        }
    }
}

void check_affine_q8_split_k(const std::filesystem::path& library) {
    using Kind = graph::ResourceKind;
    constexpr uint32_t tokens = 513, rows = 32, columns = 1024, group = 64;
    std::vector<uint8_t> codes(rows * columns);
    std::vector<float> input(tokens * columns);
    for (size_t i = 0; i < codes.size(); ++i) {
        codes[i] = static_cast<uint8_t>(i * 29 + i / columns);
    }
    for (uint32_t t = 0; t < tokens; ++t) {
        input[t * columns + (t * 31) % columns] = t % 2 ? -0.5f : 0.5f;
    }
    const Fixture fixture;
    const auto weight = fixture.affine_weights(rows, columns, 1, 8, group, codes);
    auto device = take(gpu::MetalMatvec::create(library, 16u << 20));
    gpu::detail::MetalTensorGraphBuilder builder;
    builder.description.key = {"affine-q8", "bf16", "split-k", device.graph_device_generation(),
                               tokens, 1, graph::OutputMode::full_logits};
    const auto w = builder.weight("Weights", weight);
    const auto x = builder.floats(input.size(), "Activations", Kind::input);
    const auto out = builder.floats(tokens * rows, "Split-K output", Kind::output);
    const auto compact_out = builder.resource("Compact output", tokens * rows * sizeof(uint16_t), Kind::output);
    const auto compact_split_out = builder.resource("Compact split-K output", tokens * rows * sizeof(uint16_t),
                                                     Kind::output);
    const auto status = builder.resource("Status", sizeof(uint32_t), Kind::state);
    builder.zero(status);
    const auto packed = builder.pack_affine_bf16(builder.read(x));
    builder.affine_matmul(w, builder.read(x), builder.write(out), builder.update(status), rows, columns, tokens,
                          false, gpu::detail::AffineMath::bf16_simd_mma, packed);
    const auto compact = builder.affine_q8_panel(w, packed, builder.update(status), rows, columns, tokens,
                                                  false, true);
    const auto compact_split = builder.affine_q8_panel(w, packed, builder.update(status), rows, columns, tokens,
                                                        false, true, DType::f32, 2);
    builder.copy(compact, compact_out, tokens * rows * sizeof(uint16_t));
    builder.copy(compact_split, compact_split_out, tokens * rows * sizeof(uint16_t));
    builder.description.statuses.push_back({status, 0, "Q8 panel status"});
    builder.description.observables = {out, compact_out, compact_split_out};
    auto plan = builder.compile(device, std::move(builder.description), 8u << 20);
    const std::array inputs{gpu::MetalGraphInput{x, 0, std::as_bytes(std::span(input))}};
    const std::array reads{gpu::MetalGraphRead{out, 0, tokens * rows * sizeof(float)},
                           gpu::MetalGraphRead{compact_out, 0, tokens * rows * sizeof(uint16_t)},
                           gpu::MetalGraphRead{compact_split_out, 0, tokens * rows * sizeof(uint16_t)}};
    const auto result = take(plan.execute(plan.plan().key(), inputs, reads));
    require(result[1] == result[2], ErrorCode::numerical,
            "Compact Split-K must agree with an unsplit Q8 panel on a single K contribution");
    for (uint32_t t = 0; t < tokens; ++t) {
        for (uint32_t row = 0; row < rows; ++row) {
            const auto k = (t * 31) % columns, coefficient = (row * columns + k) / group;
            const auto scale = 0.25f * float(coefficient % 3 + 1);
            const auto bias = -2.f + 0.5f * float(coefficient % 5);
            const auto decoded = cpu::bf16_to_f32(cpu::f32_to_bf16(scale * codes[row * columns + k] + bias));
            const auto expected = cpu::f32_to_bf16(decoded * input[t * columns + k]);
            const auto i = t * rows + row;
            float split;
            uint16_t stored;
            std::memcpy(&split, result[0].data() + i * sizeof(split), sizeof(split));
            std::memcpy(&stored, result[1].data() + i * sizeof(stored), sizeof(stored));
            require(split == cpu::bf16_to_f32(expected) && cpu::bf16_to_f32(stored) == split,
                    ErrorCode::numerical, "Split-K and compact Q8 panels must agree on a single K contribution");
        }
    }
}

void check_affine_register_tiles(const std::filesystem::path& library) {
    using Kind = graph::ResourceKind;
    using Builder = gpu::detail::MetalTensorGraphBuilder;
    constexpr uint32_t group = 64;
    auto device = take(gpu::MetalMatvec::create(library, 16u << 20));
    constexpr std::array shapes{std::array{4u, 41u, 2048u}, std::array{6u, 41u, 2048u},
                                std::array{8u, 41u, 2048u}, std::array{6u, 2064u, 256u}};
    for (const auto [bits, rows, columns] : shapes) {
        const uint32_t tokens = bits == 6 ? 7 : 9;
        const uint32_t first = bits == 6 ? 5 : 0;
        std::vector<float> input(tokens * columns);
        for (uint32_t i = 0; i < input.size(); ++i) {
            input[i] = float(int((7 * i + i / columns) % 33) - 16) / 64.f;
        }
        std::vector<uint8_t> codes((first + rows) * columns);
        for (uint32_t i = 0; i < codes.size(); ++i) {
            codes[i] = uint8_t((17 * i + i / columns + i / group) & ((1u << bits) - 1));
        }
        const Fixture fixture;
        const bool wide = rows > 41;
        const auto weights = fixture.affine_weights(first + rows, columns, 1, bits, group, codes, wide ? 2 : 1);
        Builder builder;
        builder.configure_affine_tiles(wide ? 8 : 40, false, true);
        builder.description.key = {"affine-register", "group", "test", device.graph_device_generation(),
                                   tokens, 1, graph::OutputMode::full_logits};
        const auto full = builder.weight("Weights", weights);
        const auto w = first ? builder.affine_weight_rows(full, first, rows) : full;
        const auto x = builder.floats(tokens * columns, "Input", Kind::input);
        const auto y = builder.floats(tokens * rows, "Register output", Kind::output);
        const auto rounded = builder.floats(tokens * rows, "Register BF16-rounded output", Kind::output);
        const auto status = builder.resource("Status", sizeof(uint32_t), Kind::state);
        builder.zero(status);
        builder.description.statuses.push_back({status, 0, "Affine register tile status"});
        builder.description.observables = {y, rounded};
        builder.affine_matmul(w, builder.read(x), builder.write(y), builder.update(status), rows, columns, tokens,
                              false, gpu::detail::AffineMath::bf16_simd_mma);
        builder.affine_matmul(w, builder.read(x), builder.write(rounded), builder.update(status), rows, columns, tokens,
                              false, gpu::detail::AffineMath::bf16_simd_mma, {}, false, 0, true);
        std::vector<gpu::MetalGraphRead> reads{{y, 0, tokens * rows * sizeof(float)},
                                             {rounded, 0, tokens * rows * sizeof(float)}};
        if (wide) {
            const auto packed = builder.pack_affine_bf16(builder.read(x));
            const auto from_packed = builder.floats(tokens * rows, "Register BF16 input result", Kind::output);
            builder.affine_matmul(w, builder.read(x), builder.write(from_packed), builder.update(status),
                                  rows, columns, tokens, false, gpu::detail::AffineMath::bf16_simd_mma, packed);
            builder.description.observables.push_back(from_packed);
            reads.push_back({from_packed, 0, tokens * rows * sizeof(float)});
            auto slice = weights;
            slice.shape[1] = rows;
            slice.offset += uint64_t{first} * columns * 6 / 8;
            slice.bytes = uint64_t{rows} * columns * 6 / 8;
            auto coefficients = std::make_shared<AffineWeight>(*slice.affine);
            for (auto* coefficient : {&coefficients->scales, &coefficients->biases}) {
                coefficient->offset += uint64_t{first} * columns / group * 2;
                coefficient->bytes = uint64_t{rows} * columns / group * 2;
            }
            slice.affine = coefficients;
            const auto panel_data = gpu::detail::pack_affine_register_q6_g64(slice, rows);
            const auto panel = builder.constant("Packed Q6 test weights", std::as_bytes(std::span(panel_data)));
            const auto from_panel = builder.floats(tokens * rows, "Register Q6 panel result", Kind::output);
            builder.affine_matmul(w, builder.read(x), builder.write(from_panel), builder.update(status),
                                  rows, columns, tokens, false, gpu::detail::AffineMath::bf16_simd_mma,
                                  packed, false, 0, false, {}, builder.affine_q6_panel_prefix(panel, rows, columns));
            builder.description.observables.push_back(from_panel);
            reads.push_back({from_panel, 0, tokens * rows * sizeof(float)});
        }
        auto plan = builder.compile(device, std::move(builder.description), 8u << 20);
        require(!wide || std::ranges::any_of(plan.plan().description().nodes, [](const auto& node) {
                    const auto* kernel = std::get_if<graph::Kernel>(&node.operation);
                    return kernel && kernel->function == "tensor_affine_register_q6_wide";
                }),
                ErrorCode::numerical, "Wide Q6 register projection did not select the fast path");
        const std::array inputs{gpu::MetalGraphInput{x, 0, std::as_bytes(std::span(input).first(tokens * columns))}};
        const auto result = take(plan.execute(plan.plan().key(), inputs, reads));
        require(!wide || (result[0] == result[2] && result[0] == result[3]),
                ErrorCode::numerical, "Wide Q6 packed path changed FP32 results");
        for (uint32_t t = 0; t < tokens; ++t) {
            for (uint32_t r = 0; r < rows; ++r) {
                float expected = 0.f, actual = 0.f;
                for (uint32_t k = 0; k < columns; ++k) {
                    const auto index = (first + r) * columns + k;
                    const auto coefficient = index / group;
                    const float scale = 0.25f * float(coefficient % 3 + 1);
                    const float bias = -2.f + 0.5f * float(coefficient % 5);
                    expected += input[t * columns + k] * (scale * codes[index] + bias);
                }
                std::memcpy(&actual, result.front().data() + (t * rows + r) * sizeof(float), sizeof(float));
                require(actual == expected, ErrorCode::numerical, "Affine register tile group result differs");
                float rounded_value;
                std::memcpy(&rounded_value, result[1].data() + (t * rows + r) * sizeof(float), sizeof(float));
                require(rounded_value == cpu::bf16_to_f32(cpu::f32_to_bf16(actual)), ErrorCode::numerical,
                        "Affine register write changed BF16 rounding");
            }
        }
    }
}

void check_column_row_parity(const std::filesystem::path& library, uint32_t rows, uint32_t columns,
                             uint32_t head_bits = 0) {
    using Kind = graph::ResourceKind;
    constexpr uint32_t max_tokens = 16;
    const uint32_t bits = head_bits ? head_bits : 8;
    std::vector<uint8_t> codes(rows * columns);
    for (size_t i = 0; i < codes.size(); ++i) codes[i] = uint8_t((i * 13 + i / 37) % (1u << bits));
    const Fixture fixture;
    const auto weights = fixture.affine_weights(rows, columns, 1, bits, 64, codes);
    auto device = take(gpu::MetalMatvec::create(library, 48u << 20));
    for (const uint32_t tokens : {2u, 3u, 4u, 8u, 13u, max_tokens}) {
        if (head_bits && tokens != 8 && tokens != 3) continue;
        gpu::detail::MetalTensorGraphBuilder builder;
        builder.description.key = {"tiled-column", "fp32", "test", device.graph_device_generation(),
                                   tokens, 1, graph::OutputMode::full_logits};
        const auto weight = builder.weight("Column weights", weights);
        const auto input = builder.resource("BF16 activations", uint64_t{tokens} * columns * 2, Kind::input);
        std::vector<gpu::MetalGraphRead> reads;
        const auto observe = [&](graph::ResourceId value, uint32_t count) {
            const uint64_t bytes = uint64_t{count} * rows * sizeof(float);
            const auto output = builder.resource("Column result", bytes, Kind::output);
            builder.copy(value, output, bytes);
            builder.description.observables.push_back(output);
            reads.push_back({output, 0, bytes});
        };
        const auto project = [&](graph::ResourceId x, uint32_t count) {
            return head_bits ? builder.affine_column_vocab_head(device, weight, x, rows, columns, count)
                             : builder.tiled_q8_column(device, weight, x, rows, columns, count);
        };
        const auto batched = project(input, tokens);
        if (head_bits && tokens == 8 && columns == 2048 && rows == 8192 && device.apple_gpu_family() == 9) {
            const auto& kernel = std::get<graph::Kernel>(builder.description.nodes.back().operation);
            require(kernel.function == (head_bits == 6 ? "tensor_q6_mpp_logits_r8" : "tensor_q8_mpp_logits_r8"), ErrorCode::numerical,
                    "Eight-row vocabulary head did not select MPP");
        }
        observe(batched, tokens);
        for (uint32_t row = 0; row < tokens; ++row) {
            const uint64_t row_bytes = uint64_t{columns} * 2;
            const auto single = builder.resource("Single BF16 row", row_bytes);
            builder.copy(input, single, row_bytes, row * row_bytes);
            observe(project(single, 1), 1);
        }
        auto plan = builder.compile(device, std::move(builder.description), 16u << 20);
        for (uint32_t replay = 0; replay < 3; ++replay) {
            std::vector<uint16_t> activations(tokens * columns);
            for (size_t i = 0; i < activations.size(); ++i) {
                activations[i] = cpu::f32_to_bf16(float(int((i * 47 + replay * 89) % 131) - 65) / 73.f);
            }
            const std::array inputs{gpu::MetalGraphInput{input, 0, std::as_bytes(std::span(activations))}};
            const auto result = take(plan.execute(plan.plan().key(), inputs, reads));
            for (uint32_t row = 0; row < tokens; ++row) {
                require(std::memcmp(result[0].data() + row * reads[row + 1].bytes,
                                    result[row + 1].data(), reads[row + 1].bytes) == 0,
                        ErrorCode::numerical, "Batched column projection differs from single-row projection");
            }
        }
    }
}

void check_fused_q8_rows(const std::filesystem::path& library, std::array<uint32_t, 3> widths,
                               uint32_t stride, uint32_t tokens) {
    using Kind = graph::ResourceKind;
    using Builder = gpu::detail::MetalTensorGraphBuilder;
    constexpr uint32_t columns = 2048;
    const uint32_t live = widths[0] + widths[1] + widths[2];
    auto device = take(gpu::MetalMatvec::create(library, 128u << 20));
    Builder builder;
    builder.description.key = {"fused-q8-rows", "bf16", "test", device.graph_device_generation(),
                               tokens, 1, graph::OutputMode::full_logits};
    std::array<Fixture, 3> files;
    std::array<Tensor, 3> weights;
    std::array<Builder::AffineProjectionSegment, 3> segments{};
    for (size_t i = 0; i < widths.size(); ++i) {
        std::vector<uint8_t> codes(widths[i] * columns);
        for (size_t j = 0; j < codes.size(); ++j) codes[j] = uint8_t(j * 13 + j / 37 + i * 53);
        weights[i] = files[i].affine_weights(widths[i], columns, 1, 8, 64, codes);
        segments[i] = {builder.weight("Q8 segment " + std::to_string(i), weights[i]), widths[i], {}};
    }
    constexpr uint64_t row_bytes = columns * sizeof(uint16_t);
    const auto input = builder.resource("BF16 input", tokens * row_bytes, Kind::input);
    std::vector<gpu::MetalGraphRead> reads;
    const auto project = [&](graph::ResourceId x, uint32_t count) {
        const auto y = builder.tiled_q8_columns(device, x, segments, count, columns, stride);
        const uint64_t bytes = count * stride * sizeof(uint16_t);
        const auto output = builder.resource("Fused projections", bytes, Kind::output);
        builder.copy(y, output, bytes);
        builder.description.observables.push_back(output);
        reads.push_back({output, 0, bytes});
    };
    project(input, tokens);
    for (uint32_t row = 0; row < tokens; ++row) {
        const auto single = builder.resource("Single row", row_bytes);
        builder.copy(input, single, row_bytes, row * row_bytes);
        project(single, 1);
    }
    auto plan = builder.compile(device, std::move(builder.description), 16u << 20);
    std::vector<uint16_t> x(tokens * columns);
    for (size_t i = 0; i < x.size(); ++i) x[i] = cpu::f32_to_bf16(float(int(i * 47 % 131) - 65) / 73.f);
    const std::array inputs{gpu::MetalGraphInput{input, 0, std::as_bytes(std::span(x))}};
    const auto result = take(plan.execute(plan.plan().key(), inputs, reads));
    for (uint32_t row = 0; row < tokens; ++row) {
        require(std::memcmp(result[0].data() + row * stride * sizeof(uint16_t),
                            result[row + 1].data(), live * sizeof(uint16_t)) == 0,
                ErrorCode::numerical, "Fused Q8 projection differs from single-row projection");
    }
}

void check_packed_q4_register_tiles(const std::filesystem::path& library) {
    using Kind = graph::ResourceKind;
    using Builder = gpu::detail::MetalTensorGraphBuilder;
    using Math = gpu::detail::AffineMath;
    constexpr uint32_t tokens = 7;
    auto device = take(gpu::MetalMatvec::create(library, 16u << 20));
    for (const auto [rows, columns] : {std::pair{48u, 256u}, {48u, 2048u}, {688u, 1024u}, {2048u, 2048u}}) {
        std::vector<uint8_t> codes(rows * columns);
        std::vector<float> activations(tokens * columns);
        for (size_t i = 0; i < codes.size(); ++i) codes[i] = uint8_t((i * 13 + i / 37 + i / columns) % 16);
        for (size_t i = 0; i < activations.size(); ++i) activations[i] = float(int(i * 47 % 131) - 65) / 73.f;
        const Fixture fixture;
        const auto weights = fixture.affine_weights(rows, columns, 1, 4, 64, codes);
        const auto scale = weights.affine->scales.data(), bias = weights.affine->biases.data();
        std::vector<uint16_t> scales(scale.size() / 2), biases(bias.size() / 2);
        std::memcpy(scales.data(), scale.data(), scale.size());
        std::memcpy(biases.data(), bias.data(), bias.size());
        const auto packed = gpu::detail::pack_affine_register_q4_g64(
            {reinterpret_cast<const uint8_t*>(weights.data().data()), size_t(weights.bytes)}, scales, biases,
            rows, columns);
        Builder builder;
        builder.configure_affine_tiles(40, false, true);
        builder.description.key = {"packed-q4-register", "fp32", "test", device.graph_device_generation(),
                                   tokens, 1, graph::OutputMode::full_logits};
        const auto source = builder.weight("Q4 weights", weights);
        const auto panel = builder.constant("Packed Q4 weights", std::as_bytes(std::span(packed)));
        const auto input = builder.constant("Activations", std::as_bytes(std::span(activations)));
        const auto status = builder.resource("Status", sizeof(uint32_t), Kind::state);
        builder.zero(status);
        builder.description.statuses.push_back({status, 0, "Packed Q4 register projection failed"});
        std::vector<gpu::MetalGraphRead> reads;
        for (const bool round : {false, true}) {
            for (const auto layout : {std::optional<graph::ResourceId>{}, std::optional(panel)}) {
                const auto output = builder.floats(tokens * rows, "Q4 register result", Kind::output);
                builder.affine_matmul(source, builder.read(input), builder.write(output), builder.update(status),
                                      rows, columns, tokens, false, Math::bf16_simd_mma, {}, false, 0, round, layout);
                builder.description.observables.push_back(output);
                reads.push_back({output, 0, tokens * rows * sizeof(float)});
            }
        }
        auto plan = builder.compile(device, std::move(builder.description), 2u << 20);
        const bool local = std::ranges::any_of(plan.plan().description().nodes, [](const auto& node) {
            const auto* kernel = std::get_if<graph::Kernel>(&node.operation);
            return kernel && kernel->function == "tensor_affine_register_q4_g64_local";
        });
        require(local == (rows >= 688), ErrorCode::numerical, "Unexpected packed Q4 split-K lowering");
        const auto result = take(plan.execute(plan.plan().key(), {}, reads));
        require(result[0] == result[1] && result[2] == result[3], ErrorCode::numerical,
                "Packed Q4 register projection changed FP32 or BF16-rounded results");
    }
}

void check_ordered_q6_head(const std::filesystem::path& library) {
    using Kind = graph::ResourceKind;
    using Builder = gpu::detail::MetalTensorGraphBuilder;
    constexpr uint32_t rows = 41, columns = 2048;
    std::vector<uint8_t> codes(rows * columns);
    for (uint32_t i = 0; i < codes.size(); ++i) codes[i] = uint8_t((i * 17 + i / 37) % 64);
    const Fixture fixture;
    const auto weights = fixture.affine_weights(rows, columns, 1, 6, 64, codes);
    const Fixture aligned_fixture;
    const auto aligned_weights = aligned_fixture.affine_weights(rows, columns, 1, 6, 64, codes, 2);
    auto device = take(gpu::MetalMatvec::create(library, 16u << 20));
    for (const uint32_t tokens : {4u, 7u, 8u}) {
        Builder builder;
        builder.description.key = {"ordered-q6-head", "fp32", "test", device.graph_device_generation(),
                                   tokens, 1, graph::OutputMode::full_logits};
        std::vector<float> input(tokens * columns);
        for (uint32_t i = 0; i < input.size(); ++i) input[i] = float(int((i * 13 + i / 17) % 83) - 41) / 37.f;
        const auto w = builder.weight("Q6 head", weights);
        const auto x = builder.constant("Activation", std::as_bytes(std::span(input)));
        const auto status = builder.resource("Status", sizeof(uint32_t), Kind::state);
        builder.zero(status);
        builder.description.statuses.push_back({status, 0, "Short Q6 head failed"});
        const auto ref = builder.floats(tokens * rows, "Ordered affine reference", Kind::output);
        builder.affine_matmul(w, builder.read(x), builder.write(ref), builder.update(status), rows, columns, tokens);
        const auto short_head = builder.short_q6_head(w, x, builder.update(status), rows, columns, tokens);
        const auto out = builder.floats(tokens * rows, "Short Q6 logits", Kind::output);
        const uint64_t bytes = uint64_t{tokens} * rows * sizeof(float);
        builder.copy(short_head, out, bytes);
        builder.description.observables = {ref, out};
        auto reads = std::vector{gpu::MetalGraphRead{ref, 0, bytes}, gpu::MetalGraphRead{out, 0, bytes}};
        if (tokens == 4) {
            const auto aligned_weight = builder.weight("Aligned Q6 head", aligned_weights);
            const auto aligned_head = builder.short_q6_head(aligned_weight, x, builder.update(status),
                                                            rows, columns, tokens);
            const auto aligned_out = builder.floats(tokens * rows, "Aligned Q6 logits", Kind::output);
            builder.copy(aligned_head, aligned_out, bytes);
            builder.description.observables.push_back(aligned_out);
            reads.push_back({aligned_out, 0, bytes});
        }
        auto graph = builder.compile(device, std::move(builder.description), 1u << 20);
        const auto result = take(graph.execute(graph.plan().key(), {}, reads));
        require(std::ranges::all_of(std::span(result).subspan(1), [&](const auto& logits) {
                    return logits == result.front();
                }),
                ErrorCode::numerical, "Short Q6 head changed ordered FP32 logits");
    }
}

void check_linked_plans(const std::filesystem::path& library) {
    auto device = take(gpu::MetalTensorDevice::create(library, 8u << 20));
    tensor::Graph upstream, downstream;
    const auto input = [](tensor::Graph& graph, std::array<uint64_t, 2> shape) {
        return take(graph.input(take(tensor::Layout::contiguous(DType::f32, shape))));
    };
    const auto x = input(upstream, {2, 5});
    const auto double_x = take(upstream.binary(x, x, tensor::BinaryOp::add));
    const auto tail = take(upstream.view(double_x, std::array<uint64_t, 2>{1, 0}, std::array<uint64_t, 2>{1, 5}));
    const auto head = take(upstream.view(double_x, std::array<uint64_t, 2>{0, 0}, std::array<uint64_t, 2>{1, 5}));
    take(upstream.output(tail));
    take(upstream.output(head));
    auto producer = take(device.compile(upstream, {4096}));
    const auto port = take(producer.output(0));
    const auto other_port = take(producer.output(1));
    const auto y = take(downstream.input(port.layout()));
    const auto residual = take(downstream.input(other_port.layout()));
    const auto factor = input(downstream, {1, 5});
    const auto product = take(downstream.binary(y, factor, tensor::BinaryOp::multiply));
    take(downstream.output(take(downstream.binary(product, residual, tensor::BinaryOp::add))));
    const std::array binding{gpu::MetalTensorInputBinding{y, port}, gpu::MetalTensorInputBinding{residual, other_port}};
    auto consumer = take(device.compile(downstream, {4096}, binding));
    auto other = take(gpu::MetalTensorDevice::create(library, 8u << 20));
    const auto foreign = other.compile(downstream, {4096}, binding);
    require(!foreign && foreign.error().code == ErrorCode::invalid_argument,
            ErrorCode::invalid_argument,
            "Reject a different Metal device context");
    const std::array<float, 5> multipliers{1.f, -2.f, 3.f, 4.f, 5.f};
    const std::array<std::span<const std::byte>, 1> factors{std::as_bytes(std::span(multipliers))};
    const auto unready = consumer.execute(factors);
    require(!unready && unready.error().code == ErrorCode::invalid_argument,
            ErrorCode::invalid_argument,
            "Reject an unpublished device input");

    std::array<float, 10> data{0.f, 0.f, 0.f, 0.f, 0.f, 1.f, 2.f, 3.f, 4.f, 5.f};
    const std::array<std::span<const std::byte>, 1> inputs{std::as_bytes(std::span(data))};
    take(producer.execute_resident(inputs));
    check(take(consumer.execute(factors))[0], std::array{2.f, -8.f, 18.f, 32.f, 50.f});
    data[5] = -3.f;
    data[1] = 1.f;
    take(producer.execute_resident(inputs));
    require(!producer.execute_resident(), ErrorCode::invalid_argument, "Reject missing host input");
    check(take(consumer.execute(factors))[0], std::array{-6.f, -6.f, 18.f, 32.f, 50.f});
    data[5] = std::numeric_limits<float>::infinity();
    const auto failure = producer.execute_resident(inputs);
    require(!failure && failure.error().code == ErrorCode::numerical,
            ErrorCode::numerical,
            "Reject a nonfinite device output");
    require(!consumer.execute(factors), ErrorCode::numerical, "Reject a failed producer output");
}

void check_routing(const std::filesystem::path& library) {
    tensor::Graph graph;
    const auto logits =
        take(graph.input(take(tensor::Layout::contiguous(DType::f32, std::array<uint64_t, 2>{2, 256}))));
    const auto stable = take(graph.route(logits, {2, moe::WeightPolicy::original_probability}));
    take(graph.output(stable.weights));
    take(graph.output(stable.experts));
    const auto qwen =
        take(graph.route(logits, {8, moe::WeightPolicy::normalized_selected, tensor::RoutingProfile::qwen_reference}));
    take(graph.output(qwen.probabilities));
    take(graph.output(qwen.weights));
    take(graph.output(qwen.experts));
    auto device = take(gpu::MetalTensorDevice::create(library, 8u << 20));
    auto plan = take(device.compile(graph, {1u << 20}));
    std::array<float, 512> samples{};
    const std::array<std::span<const std::byte>, 1> inputs{std::as_bytes(std::span(samples))};
    const auto result = take(plan.execute(inputs));
    std::array<float, 4> original;
    original.fill(1.f / 256.f);
    check(result[0], original);
    check(result[1], std::array<uint32_t, 4>{0, 1, 0, 1});
    std::array<float, 512> probabilities;
    probabilities.fill(1.f / 256.f);
    check(result[2], probabilities);
    std::array<float, 16> normalized;
    normalized.fill(1.f / 8.f);
    check(result[3], normalized);
    check(result[4], std::array<uint32_t, 16>{0, 1, 2, 3, 4, 5, 6, 7, 0, 1, 2, 3, 4, 5, 6, 7});
}

void check_scale_probability_view(const std::filesystem::path& library) {
    tensor::Graph graph;
    const auto input = [&](const auto& shape) {
        return take(graph.input(take(tensor::Layout::contiguous(DType::f32, shape))));
    };
    const auto x = input(std::array<uint64_t, 3>{2, 1, 3});
    const auto weights = input(std::array<uint64_t, 2>{2, 4});
    const auto slot = take(graph.view(weights, std::array<uint64_t, 2>{0, 2}, std::array<uint64_t, 2>{2, 1}));
    take(graph.output(take(graph.scale_rows(x, slot, tensor::RowScaleMath::routing_probability))));
    auto device = take(gpu::MetalTensorDevice::create(library, 8u << 20));
    auto direct = take(device.compile(graph, {4096}));
    const std::array values{2.f, -4.f, 6.f, 8.f, -16.f, 24.f};
    std::array scales{-1.f, -1.f, 0.5f, -1.f, -1.f, -1.f, 0.25f, -1.f};
    const std::array<std::span<const std::byte>, 2> inputs{std::as_bytes(std::span(values)),
                                                           std::as_bytes(std::span(scales))};
    const auto actual = take(direct.execute(inputs));
    check(actual[0], std::array{1.f, -2.f, 3.f, 2.f, -4.f, 6.f});
    scales[6] = 2.f;
    const auto invalid = direct.execute(inputs);
    require(!invalid && invalid.error().code == ErrorCode::numerical,
            ErrorCode::numerical,
            "Invalid routed row scale accepted");
}

void check_activation(const std::filesystem::path& library) {
    tensor::Graph graph;
    const auto layout = take(tensor::Layout::contiguous(DType::f32, std::array<uint64_t, 1>{2}));
    const auto x = take(graph.input(layout));
    const auto y = take(graph.input(layout));
    using tensor::ActivationMath;
    using tensor::ActivationOp;
    for (auto spec : {tensor::ActivationSpec{ActivationOp::silu, ActivationMath::stable_bits},
                      tensor::ActivationSpec{ActivationOp::sigmoid, ActivationMath::arm_reference},
                      tensor::ActivationSpec{ActivationOp::swiglu, ActivationMath::qwen_reference}}) {
        const auto output =
            take(graph.activate(x, spec, spec.operation == ActivationOp::swiglu ? std::optional{y} : std::nullopt));
        take(graph.output(output));
    }
    auto device = take(gpu::MetalTensorDevice::create(library, 8u << 20));
    auto plan = take(device.compile(graph, {4096}));
    const std::array first{0.f, 0.f}, other{2.f, 4.f};
    const std::array<std::span<const std::byte>, 2> inputs{std::as_bytes(std::span(first)),
                                                           std::as_bytes(std::span(other))};
    const auto result = take(plan.execute(inputs));
    check(result[0], first);
    check(result[1], std::array{0.5f, 0.5f});
    check(result[2], first);
}

void check_mxfp8(const std::filesystem::path& library) {
    tensor::Graph graph;
    const auto input = [&](DType dtype, uint64_t rows, uint64_t columns) {
        return take(graph.input(take(tensor::Layout::contiguous(dtype, std::array{rows, columns}))));
    };
    const auto x = input(DType::f32, 2, 256);
    const auto codes = input(DType::u32, 1, 64);
    const auto scales = input(DType::u8, 1, 8);
    const auto y = take(graph.matmul_mxfp8(x, codes, scales));
    const auto marked = graph.output(y);
    require(marked.has_value(), ErrorCode::invalid_argument, "Mark MXFP8 tensor output");
    const auto ids = take(graph.input(take(tensor::Layout::contiguous(DType::u32, std::array<uint64_t, 1>{2}))));
    const auto embedded = take(graph.embedding(codes, ids, scales));
    require(graph.output(embedded).has_value(), ErrorCode::invalid_argument, "Mark MXFP8 embedding output");
    const auto rounded = take(graph.matmul_mxfp8(x, codes, scales, {}, tensor::Mxfp8Writeback::bf16_rounded_f32));
    take(graph.output(rounded));
    auto device = take(gpu::MetalTensorDevice::create(library, 8u << 20));
    auto plan = take(device.compile(graph, {1u << 20}));

    std::array<float, 512> data;
    std::fill_n(data.begin(), 256, 1.f);
    std::fill_n(data.begin() + 256, 256, -2.f);
    data[0] = 2.f; // 289 is a BF16 tie at the end of the dot product.
    std::array<uint32_t, 64> weights;
    std::array<uint8_t, 8> exponents;
    weights.fill(0x38383838u); // MXFP8 1.0 at scale 127.
    exponents.fill(127);
    exponents.back() = 128;
    const std::array<uint32_t, 2> tokens{0, 0};
    const std::array<std::span<const std::byte>, 4> bindings{std::as_bytes(std::span(data)),
                                                             std::as_bytes(std::span(weights)),
                                                             std::as_bytes(std::span(exponents)),
                                                             std::as_bytes(std::span(tokens))};
    const auto result = take(plan.execute(bindings));
    check(result[0], std::array{289.f, -576.f});
    std::array<float, 512> expected;
    expected.fill(1.f);
    std::fill_n(expected.begin() + 224, 32, 2.f);
    std::fill_n(expected.begin() + 480, 32, 2.f);
    check(result[1], expected);
    check(result[2], std::array{288.f, -576.f});
    exponents.back() = 255;
    const auto invalid = plan.execute(bindings);
    require(!invalid && invalid.error().code == ErrorCode::numerical,
            ErrorCode::numerical,
            "Metal tensor rejected nonfinite MXFP8 scale");
}

void check_bf16_rotary(const std::filesystem::path& library) {
    tensor::Graph graph;
    const auto input = [&](DType dtype, const auto& shape) {
        return take(graph.input(take(tensor::Layout::contiguous(dtype, shape))));
    };
    const auto x = input(DType::f32, std::array<uint64_t, 3>{2, 2, 128});
    const auto positions = input(DType::u32, std::array<uint64_t, 1>{2});
    const auto first = take(graph.view(positions, std::array<uint64_t, 1>{0}, std::array<uint64_t, 1>{1}));
    for (const auto math : {tensor::RotaryMath::native_bf16, tensor::RotaryMath::eager_bf16}) {
        take(graph.output(take(graph.rope(x, positions, {.width = 128, .phase = 500000.f, .math = math}))));
        take(graph.output(take(
            graph.rope(x, first, {.width = 128, .phase = 500000.f, .consecutive_positions = true, .math = math}))));
    }
    std::array<float, 512> data{};
    data[0] = data[128] = data[256] = data[384] = 1.f;
    std::array<uint32_t, 2> position{0, 1};
    auto expected = data;
    expected[256] = expected[384] = 138.f / 256;
    expected[320] = expected[448] = 215.f / 256;
    const std::array<std::span<const std::byte>, 2> bindings{std::as_bytes(std::span(data)),
                                                             std::as_bytes(std::span(position))};
    auto device = take(gpu::MetalTensorDevice::create(library, 8u << 20));
    auto direct = take(device.compile(graph, {65536}));
    const auto output = take(direct.execute(bindings));
    for (const auto& value : output) {
        check(value, expected);
    }
    position[0] = 131071u;
    const auto invalid = direct.execute(bindings);
    require(
        !invalid && invalid.error().code == ErrorCode::numerical, ErrorCode::numerical, "BF16 rotary position limit");
}

void check_bf16_sdpa(const std::filesystem::path& library) {
    tensor::Graph graph;
    const auto bf16 = [&](uint64_t tokens, uint64_t heads) {
        return take(
            graph.input(take(tensor::Layout::contiguous(DType::bf16, std::array{tokens, heads, uint64_t{128}}))));
    };
    constexpr uint64_t slots = 1025;
    const auto query = bf16(1, 32), keys = bf16(slots, 2), values = bf16(slots, 2);
    const auto key = bf16(1, 2), value = bf16(1, 2);
    const auto at = take(graph.input(take(tensor::Layout::contiguous(DType::u32, std::array<uint64_t, 1>{1}))));
    const auto out = take(graph.causal_attention(query,
                                                 {keys, values, key, value, at, tensor::KvLayout::ring, slots, true},
                                                 1.f / std::sqrt(128.f),
                                                 DType::f32,
                                                 tensor::AttentionMath::split_sdpa_bf16));
    take(graph.output(out));
    constexpr std::array<uint16_t, 4> physical{0x3f80, 0x42c8, 0x4040, 0x4080};
    std::array<uint16_t, 4096> query_bits{};
    std::vector<uint16_t> key_bits(slots * 256), value_bits(slots * 256);
    std::array<uint16_t, 256> pending_key{}, pending_value{};
    for (size_t slot = 0; slot < physical.size(); ++slot) {
        auto first = value_bits.begin() + 256 * slot;
        std::fill_n(first, 128, physical[slot]);
        std::fill_n(first + 128, 128, physical[slot] | 0x8000);
    }
    std::fill_n(pending_value.begin(), 128, 0x4100);
    std::fill_n(pending_value.begin() + 128, 128, 0xc100);
    std::array<uint32_t, 1> position{};
    const std::array<std::span<const std::byte>, 6> bindings{std::as_bytes(std::span(query_bits)),
                                                             std::as_bytes(std::span(key_bits)),
                                                             std::as_bytes(std::span(value_bits)),
                                                             std::as_bytes(std::span(pending_key)),
                                                             std::as_bytes(std::span(pending_value)),
                                                             std::as_bytes(std::span(position))};
    auto device = take(gpu::MetalTensorDevice::create(library, 32u << 20));
    auto direct = take(device.compile(graph, {4u << 20}));
    // The same compiled graph uses 32, 64 and 128 blocks. The last position overwrites slot 1.
    for (const auto& [at, mean] : {std::pair{3u, 28.f}, std::pair{1023u, 116.f / 1024}, std::pair{1026u, 1.f / 64}}) {
        position[0] = at;
        std::array<float, 4096> expected{};
        std::fill_n(expected.begin(), 2048, mean);
        std::fill_n(expected.begin() + 2048, 2048, -mean);
        const auto output = take(direct.execute(bindings));
        check(output[0], expected);
    }
    position[0] = 4096;
    const auto invalid = direct.execute(bindings);
    require(!invalid && invalid.error().code == ErrorCode::numerical, ErrorCode::numerical, "BF16 SDPA position limit");
}

void check_bf16_snapshot(const std::filesystem::path& library) {
    tensor::Graph graph;
    const auto input = [&](DType type, std::initializer_list<uint64_t> axes) {
        return take(graph.input(take(tensor::Layout::contiguous(type, axes))));
    };
    constexpr uint32_t capacity = 1025;
    const auto q = input(DType::f32, {1, 32, 128}), k = input(DType::f32, {capacity, 2, 128}),
               v = input(DType::f32, {capacity, 2, 128}), n = input(DType::u32, {1}), s = input(DType::f32, {1});
    const auto op = take(graph.snapshot_attention({q, k, v, n, s}, tensor::AttentionMath::split_sdpa_bf16));
    take(graph.output(op.values));
    take(graph.output(op.pre_cast));
    std::array<float, 4096> query{};
    std::vector<float> keys(capacity * 256), values(capacity * 256);
    std::fill_n(values.begin(), 256, 32.f);
    const float scale = 1.f / std::sqrt(128.f);
    uint32_t count = 0;
    const std::array source{std::as_bytes(std::span(query)).subspan(0),
                            std::as_bytes(std::span(keys)),
                            std::as_bytes(std::span(values)),
                            std::as_bytes(std::span(&count, 1)),
                            std::as_bytes(std::span(&scale, 1))};
    auto device = take(gpu::MetalTensorDevice::create(library, 32u << 20));
    auto direct = take(device.compile(graph, {4u << 20}));
    for (auto rows : {1u, 1024u, 1025u}) {
        count = rows;
        if (rows < capacity) {
            keys[rows * 256] = std::numeric_limits<float>::quiet_NaN();
        }
        const float mean = 32.f / static_cast<float>(rows);
        std::array<float, 4096> rounded, pre_cast;
        rounded.fill(cpu::bf16_to_f32(cpu::f32_to_bf16(mean)));
        pre_cast.fill(mean);
        const auto actual = take(direct.execute(source));
        check(actual[0], rounded);
        check(actual[1], pre_cast);
        if (rows < capacity) {
            keys[rows * 256] = 0.f;
        }
    }
    count = capacity + 1;
    const auto invalid = direct.execute(source);
    require(
        !invalid && invalid.error().code == ErrorCode::numerical, ErrorCode::numerical, "BF16 snapshot count limit");
}

template <class Word>
void check_split_halves(gpu::MetalTensorDevice& device, DType dtype, const std::array<Word, 16>& input) {
    tensor::Graph graph;
    const auto source = take(graph.input(take(tensor::Layout::contiguous(dtype, std::array<uint64_t, 3>{2, 2, 4}))));
    const auto split = take(graph.split_halves(source));
    take(graph.output(split.first));
    take(graph.output(split.second));
    auto direct = take(device.compile(graph, {65536}));
    const std::array<std::span<const std::byte>, 1> binding{std::as_bytes(std::span(input))};
    const std::array<Word, 8> first{input[0], input[1], input[4], input[5], input[8], input[9], input[12], input[13]};
    const std::array<Word, 8> second{
        input[2], input[3], input[6], input[7], input[10], input[11], input[14], input[15]};
    const auto result = take(direct.execute(binding));
    check(result[0], first);
    check(result[1], second);
}

void check_cast(const std::filesystem::path& library) {
    constexpr std::array<uint32_t, 7> data{
        0x3f808000, 0x3f818000, 0x3f801000, 0x3f803000, 0x80000000, 0x33800000, 0x00010000};
    tensor::Graph graph;
    const auto x =
        take(graph.input(take(tensor::Layout::contiguous(DType::f32, std::array<uint64_t, 1>{data.size()}))));
    for (auto cast :
         {tensor::FloatCast::f16_storage, tensor::FloatCast::bf16_storage, tensor::FloatCast::bf16_rounded_f32}) {
        const auto y = take(graph.cast(x, cast));
        require(graph.output(y).has_value(), ErrorCode::invalid_argument, "Mark cast output");
    }
    auto device = take(gpu::MetalTensorDevice::create(library, 8u << 20));
    auto plan = take(device.compile(graph, {1u << 20}));
    const std::array<std::span<const std::byte>, 1> bindings{std::as_bytes(std::span(data))};
    const auto result = take(plan.execute(bindings));
    check(result[0], std::array<uint16_t, 7>{0x3c04, 0x3c0c, 0x3c00, 0x3c02, 0x8000, 0x0001, 0x0000});
    check(result[1], std::array<uint16_t, 7>{0x3f80, 0x3f82, 0x3f80, 0x3f80, 0x8000, 0x3380, 0x0001});
    check(result[2],
          std::array<uint32_t, 7>{0x3f800000, 0x3f820000, 0x3f800000, 0x3f800000, 0x80000000, 0x33800000, 0x00010000});
}

void check_packed_experts(const std::filesystem::path& library) {
    constexpr uint64_t columns = 256, rows = 3, experts = 2;
    constexpr std::array formats{DType::q8_0, DType::q4_k, DType::q5_k, DType::q6_k};
    tensor::Graph graph;
    const auto input = [&](DType dtype, const auto& shape) {
        return take(graph.input(take(tensor::Layout::contiguous(dtype, shape))));
    };
    const auto x = input(DType::f32, std::array{uint64_t(2), uint64_t(2), columns});
    const auto plain_x = take(graph.reshape(x, std::array{uint64_t(4), columns}));
    const auto ids = input(DType::u32, std::array<uint64_t, 2>{2, 2});
    const auto scales = input(DType::f32, std::array<uint64_t, 2>{2, 2});
    const auto q8 = take(graph.quantize_activation(x, DType::q8_0));
    const auto q8k = take(graph.quantize_activation(x, DType::q8_k));
    take(graph.output(q8));
    take(graph.output(q8k));
    std::array<std::vector<std::byte>, formats.size()> packed;
    std::array<std::array<float, rows * experts>, formats.size()> sums;
    std::array<size_t, formats.size()> weight_rows;
    for (size_t f = 0; f < formats.size(); ++f) {
        const auto w = input(formats[f], std::array{experts, rows, columns});
        const auto plain_weights = take(graph.reshape(w, std::array{experts * rows, columns}));
        const auto packed_x = formats[f] == DType::q8_0 ? q8 : q8k;
        const auto flat = take(graph.reshape(packed_x, std::array{uint64_t(4), columns}));
        const auto integer = take(graph.matmul_id(packed_x, w, ids));
        for (auto y : {take(graph.matmul(plain_x, plain_weights)),
                       take(graph.matmul_id(x, w, ids)),
                       take(graph.matmul(flat, plain_weights)),
                       integer,
                       take(graph.scale_rows(integer, scales))}) {
            take(graph.output(y));
        }
        const auto format = type_info(formats[f]);
        const auto stride = columns / format.block_elements * format.block_bytes;
        weight_rows[f] = stride;
        packed[f].resize(rows * experts * stride);
        for (size_t row = 0; row < rows * experts; ++row) {
            auto bytes = std::span(packed[f]).subspan(row * stride, stride);
            for (size_t i = 0; i < stride; ++i) {
                bytes[i] = std::byte((i * 13 + row * 17 + 1) % 256);
            }
            if (formats[f] == DType::q8_0) {
                for (size_t i = 0; i < stride; i += format.block_bytes) {
                    bytes[i] = std::byte{0};
                    bytes[i + 1] = std::byte{0x3c};
                }
            } else if (formats[f] == DType::q6_k) {
                bytes[208] = std::byte{0};
                bytes[209] = std::byte{0x3c};
            } else {
                bytes[0] = bytes[2] = bytes[3] = std::byte{0};
                bytes[1] = std::byte{0x3c};
            }
            std::array<float, columns> decoded;
            require(cpu::decode(formats[f], bytes, decoded).has_value(), ErrorCode::numerical, "Decode packed fixture");
            sums[f][row] = std::accumulate(decoded.begin(), decoded.end(), 0.f);
        }
    }
    auto device = take(gpu::MetalTensorDevice::create(library, 8u << 20));
    auto plan = take(device.compile(graph, {1u << 20}));
    constexpr std::array factors{1.f, -2.f, 3.f, -4.f};
    constexpr std::array factors_by_slot{0.5f, 0.25f, -1.f, 2.f};
    constexpr std::array<uint32_t, 4> route{1, 0, 0, 1};
    std::array<float, columns * factors.size()> data;
    for (size_t i = 0; i < factors.size(); ++i) {
        std::fill_n(data.begin() + i * columns, columns, factors[i]);
    }
    const std::array<std::span<const std::byte>, 3 + formats.size()> bindings{std::as_bytes(std::span(data)),
                                                                              std::as_bytes(std::span(route)),
                                                                              std::as_bytes(std::span(factors_by_slot)),
                                                                              packed[0],
                                                                              packed[1],
                                                                              packed[2],
                                                                              packed[3]};
    const auto result = take(plan.execute(bindings));
    const auto q8_cpu = take(cpu::quantize_activation_q8_0(data));
    const auto q8k_cpu = take(cpu::quantize_activation_q8_k(data));
    require(std::ranges::equal(result[0], std::as_bytes(std::span(q8_cpu))) &&
                std::ranges::equal(result[1], std::as_bytes(std::span(q8k_cpu))),
            ErrorCode::numerical,
            "Packed activation blocks differ from CPU");
    for (size_t f = 0; f < formats.size(); ++f) {
        std::array<float, factors.size() * rows * experts> plain;
        std::array<float, factors.size() * rows> routed;
        std::array<float, factors.size() * rows * experts> expected_plain;
        std::array<float, factors.size() * rows> expected_routed, expected_scaled;
        for (size_t i = 0; i < factors.size(); ++i) {
            for (size_t row = 0; row < plain.size() / factors.size(); ++row) {
                plain[i * rows * experts + row] = sums[f][row] * factors[i];
            }
            for (size_t row = 0; row < rows; ++row) {
                routed[i * rows + row] = sums[f][route[i] * rows + row] * factors[i];
            }
            const auto reference = take(cpu::matvec_q8(formats[f],
                                                       packed[f],
                                                       rows * experts,
                                                       columns,
                                                       std::span(data).subspan(i * columns, columns),
                                                       cpu::Q8Reduction::packed));
            std::ranges::copy(reference, expected_plain.begin() + i * rows * experts);
            for (size_t row = 0; row < rows; ++row) {
                expected_routed[i * rows + row] = reference[route[i] * rows + row];
                expected_scaled[i * rows + row] = expected_routed[i * rows + row] * factors_by_slot[i];
            }
        }
        const size_t base = 2 + 5 * f;
        check(result[base], plain);
        check(result[base + 1], routed);
        check(result[base + 2], expected_plain);
        check(result[base + 3], expected_routed);
        check(result[base + 4], expected_scaled);
    }

    tensor::Graph external;
    const auto layout = take(tensor::Layout::contiguous(DType::q8_0, std::array<uint64_t, 2>{1, 32}));
    const auto blocks = take(external.input(layout));
    const auto weight = take(external.input(layout));
    take(external.output(take(external.matmul(blocks, weight))));
    auto external_plan = take(device.compile(external, {1u << 20}));
    std::array<std::byte, 34> nonfinite{};
    nonfinite[1] = std::byte{0x7c}; // Raw F16 infinity in an external Q8_0 activation block.
    const std::array<std::span<const std::byte>, 2> malformed{
        nonfinite, std::span<const std::byte>(packed.front()).first(nonfinite.size())};
    const auto rejected = external_plan.execute(malformed);
    require(!rejected && rejected.error().code == ErrorCode::numerical,
            ErrorCode::numerical,
            "Packed tensor projection rejected nonfinite activation scale");
}

void check_rope(const std::filesystem::path& library) {
    tensor::Graph graph;
    const auto input = [&](DType dtype, const auto& shape) {
        return take(graph.input(take(tensor::Layout::contiguous(dtype, shape))));
    };
    const auto x = input(DType::f32, std::array<uint64_t, 3>{2, 2, 6});
    const auto position = input(DType::u32, std::array<uint64_t, 1>{1});
    const auto table = input(DType::f32, std::array<uint64_t, 2>{2, 4});
    for (auto pairing : {tensor::RotaryPairing::split_halves, tensor::RotaryPairing::interleaved}) {
        for (auto products : {tensor::RotaryProducts::separate, tensor::RotaryProducts::fused}) {
            const auto y = take(graph.rope(x, position, {4, table, pairing, products, true}));
            require(graph.output(y).has_value(), ErrorCode::invalid_argument, "Mark RoPE output");
        }
    }
    auto device = take(gpu::MetalTensorDevice::create(library, 8u << 20));
    auto plan = take(device.compile(graph, {1u << 20}));
    std::array<float, 24> data;
    std::iota(data.begin(), data.end(), 1.f);
    std::array<uint32_t, 1> base{0};
    constexpr std::array<float, 8> phases{1.f, 1.f, 0.f, 0.f, 0.f, 0.f, 1.f, 1.f};
    const std::array<std::span<const std::byte>, 3> bindings{
        std::as_bytes(std::span(data)), std::as_bytes(std::span(base)), std::as_bytes(std::span(phases))};
    const auto result = take(plan.execute(bindings));
    auto split = data, interleaved = data;
    for (size_t head : {12, 18}) {
        split[head] = -data[head + 2];
        split[head + 1] = -data[head + 3];
        split[head + 2] = data[head];
        split[head + 3] = data[head + 1];
        interleaved[head] = -data[head + 1];
        interleaved[head + 1] = data[head];
        interleaved[head + 2] = -data[head + 3];
        interleaved[head + 3] = data[head + 2];
    }
    check(result[0], split);
    check(result[1], split);
    check(result[2], interleaved);
    check(result[3], interleaved);
    base[0] = 1;
    const auto refused = plan.execute(bindings);
    require(!refused && refused.error().code == ErrorCode::numerical, ErrorCode::numerical, "Reject RoPE position");
}

void check_attention(const std::filesystem::path& library) {
    for (const auto ring : {false, true}) {
        for (const auto kv_type : {DType::f32, DType::f16, DType::bf16}) {
            tensor::Graph graph;
            const auto input = [&](DType dtype, auto shape) {
                return take(graph.input(take(tensor::Layout::contiguous(dtype, shape))));
            };
            const auto q = input(DType::f32, std::array<uint64_t, 3>{2, 2, 128});
            constexpr std::array<uint64_t, 3> dims{2, 1, 128};
            const auto k = input(kv_type, dims);
            const auto v = input(kv_type, dims);
            const auto pk = input(kv_type, dims);
            const auto pv = input(kv_type, dims);
            const auto pos = input(DType::u32, std::array<uint64_t, 1>{ring ? 1u : 2u});
            const tensor::AttentionCache cache{
                k, v, pk, pv, pos, ring ? tensor::KvLayout::ring : tensor::KvLayout::linear, ring ? 2u : 0u, ring};
            take(graph.output(take(graph.causal_attention(q, cache, .5f))));
            auto device = take(gpu::MetalTensorDevice::create(library, 8u << 20));
            auto plan = take(device.compile(graph, {1u << 16}));

            std::array<float, 512> query{};
            query[0] = query[256] = 1.f;
            query[128] = query[384] = -1.f;
            constexpr std::array<float, 4> keys{0.f, 1.f, -1.f, 2.f};
            constexpr std::array<float, 4> values{2.f, 4.f, 8.f, 16.f};
            std::array<std::array<float, 256>, 4> data{};
            data[0][0] = keys[0];
            data[0][128] = keys[1];
            data[2][0] = keys[2];
            data[2][128] = keys[3];
            std::fill_n(data[1].begin(), 128, values[0]);
            std::fill_n(data[1].begin() + 128, 128, values[1]);
            std::fill_n(data[3].begin(), 128, values[2]);
            std::fill_n(data[3].begin() + 128, 128, values[3]);
            std::array<uint32_t, 2> positions{ring ? 3u : 2u, ring ? 4u : 3u};
            std::array<std::array<uint16_t, 256>, 4> packed{};
            std::array<std::span<const std::byte>, 6> inputs{std::as_bytes(std::span(query))};
            const auto bind_inputs = [&] {
                for (size_t i = 0; i < data.size(); ++i) {
                    if (kv_type == DType::f32) {
                        inputs[i + 1] = std::as_bytes(std::span(data[i]));
                    } else {
                        std::ranges::transform(
                            data[i], packed[i].begin(), kv_type == DType::f16 ? cpu::f32_to_f16 : cpu::f32_to_bf16);
                        inputs[i + 1] = std::as_bytes(std::span(packed[i]));
                    }
                }
                inputs[5] = std::as_bytes(std::span(positions).first(ring ? 1 : 2));
            };
            bind_inputs();
            const auto result = take(plan.execute(inputs));
            std::array<float, 512> actual{};
            require(result[0].size() == sizeof(actual), ErrorCode::bounds, "Attention output bytes");
            std::memcpy(actual.data(), result[0].data(), sizeof(actual));
            for (size_t t = 0; t < 2; ++t) {
                for (size_t head = 0; head < 2; ++head) {
                    double sum = 0., numerator = 0.;
                    for (size_t row = ring ? t + 1 : 0; row <= t + 2; ++row) {
                        const auto source = ring && row == 1 ? 0 : row;
                        const auto weight = std::exp((head ? -.5 : .5) * keys[source]);
                        sum += weight;
                        numerator += weight * values[source];
                    }
                    for (size_t d = 0; d < 128; ++d) {
                        require(std::abs(actual[(t * 2 + head) * 128 + d] - numerator / sum) < 2e-6,
                                ErrorCode::numerical,
                                "Tensor attention GQA and cache addressing");
                    }
                }
            }

            require(take(plan.execute(inputs)) == result, ErrorCode::numerical, "Tensor attention re-execution");
            auto& invalid_position = positions[ring ? 0 : 1];
            const auto saved_position = invalid_position;
            invalid_position = std::numeric_limits<uint32_t>::max();
            const auto invalid_positions = plan.execute(inputs);
            require(!invalid_positions && invalid_positions.error().code == ErrorCode::numerical,
                    ErrorCode::numerical,
                    "Tensor attention rejected invalid positions");
            invalid_position = saved_position;
            data[2][0] = std::numeric_limits<float>::infinity();
            bind_inputs();
            auto fresh = take(gpu::MetalTensorDevice::create(library, 8u << 20));
            auto fresh_plan = take(fresh.compile(graph, {1u << 16}));
            const auto nonfinite_key = fresh_plan.execute(inputs);
            require(!nonfinite_key && nonfinite_key.error().code == ErrorCode::numerical,
                    ErrorCode::numerical,
                    "Tensor attention rejected nonfinite keys");
        }
    }
}

void check_causal_gqa_batch(const std::filesystem::path& library) {
    using Kind = graph::ResourceKind;
    using Builder = gpu::detail::MetalTensorGraphBuilder;
    constexpr uint32_t tokens = 35, heads = 4, kv_heads = 2, width = 256, capacity = 61;
    auto device = take(gpu::MetalMatvec::create(library, 8u << 20));
    Builder builder;
    builder.description.key = {"causal-gqa", "bf16-mma", "test", device.graph_device_generation(),
                               tokens, 1, graph::OutputMode::full_logits};
    std::vector<float> query(tokens * heads * width), reference(query.size());
    std::vector<uint16_t> keys(capacity * kv_heads * width), values(keys.size());
    for (size_t i = 0; i < query.size(); ++i) {
        query[i] = float(int(i % 31) - 15) / 16.f;
    }
    for (size_t i = 0; i < keys.size(); ++i) {
        keys[i] = cpu::f32_to_f16(float(int(i * 11 % 37) - 18) / 32.f);
        values[i] = cpu::f32_to_f16(float(int(i * 7 % 41) - 20) / 32.f);
    }
    std::vector<float> key_input(keys.size()), value_input(values.size());
    for (size_t i = 0; i < key_input.size(); ++i) {
        key_input[i] = cpu::f16_to_f32(keys[i]);
        value_input[i] = cpu::f16_to_f32(values[i]);
    }
    // These last entries are outside the visible prefix and distinguish the two storage encodings.
    key_input.back() = 1e-18f;
    value_input.back() = 1e8f;
    uint32_t position = 17;
    constexpr uint32_t zero = 0;
    const auto q = builder.floats(query.size(), "Queries", Kind::input);
    const auto row = builder.floats(heads * width, "Decode query", Kind::input);
    const auto k = builder.resource("Keys", keys.size() * sizeof(uint16_t), Kind::input);
    const auto v = builder.resource("Values", values.size() * sizeof(uint16_t), Kind::input);
    const auto source_k = builder.floats(keys.size(), "Projected keys", Kind::input);
    const auto source_v = builder.floats(values.size(), "Projected values", Kind::input);
    const auto k_bf16 = builder.resource("BF16 keys", keys.size() * sizeof(uint16_t), Kind::state);
    const auto v_bf16 = builder.resource("BF16 values", values.size() * sizeof(uint16_t), Kind::state);
    const auto start = builder.resource("First position", sizeof(position), Kind::input);
    const auto append_start = builder.resource("First append position", sizeof(zero), Kind::input);
    const auto status = builder.resource("Status", sizeof(uint32_t), Kind::state);
    const auto output = builder.floats(query.size(), "Attention output", Kind::output);
    const auto fused = builder.floats(query.size(), "Fused SDPA output", Kind::output);
    const auto ordered = builder.floats(query.size(), "Ordered SDPA output", Kind::output);
    const auto split_bf16 = builder.floats(query.size(), "Split BF16 KV", Kind::output);
    const auto tiled_bf16 = builder.floats(query.size(), "Tiled BF16 KV", Kind::output);
    const auto vector_f16 = builder.floats(heads * width, "Vector F16 KV", Kind::output);
    const auto vector_bf16 = builder.floats(heads * width, "Vector BF16 KV", Kind::output);
    const auto stored_k = builder.resource("Stored BF16 keys", keys.size() * sizeof(uint16_t), Kind::output);
    const auto stored_v = builder.resource("Stored BF16 values", values.size() * sizeof(uint16_t), Kind::output);
    builder.zero(status);
    builder.description.statuses.push_back({status, 0, "Invalid causal GQA"});
    builder.description.observables = {output, fused, ordered, split_bf16, tiled_bf16,
                                       vector_f16, vector_bf16, stored_k, stored_v};
    builder.append_bf16_kv(source_k, source_v, append_start, k_bf16, v_bf16, builder.update(status),
                           capacity, kv_heads * width, capacity);
    builder.causal_gqa(q, k, v, start, output, builder.update(status), tokens, heads, kv_heads, width, capacity);
    builder.causal_sdpa(q, k, v, start, fused, builder.update(status),
                            {tokens, heads, kv_heads, width, capacity, 1.f / 16});
    builder.causal_sdpa(q, k, v, start, ordered, builder.update(status),
                            {tokens, heads, kv_heads, width, capacity, 1.f / 16},
                            gpu::detail::CausalSdpaMath::ordered_bf16_probabilities);
    builder.causal_gqa(q, k_bf16, v_bf16, start, split_bf16, builder.update(status),
                       tokens, heads, kv_heads, width, capacity, DType::bf16);
    builder.causal_sdpa(q, k_bf16, v_bf16, start, tiled_bf16, builder.update(status),
                        {tokens, heads, kv_heads, width, capacity, 1.f / 16},
                        gpu::detail::CausalSdpaMath::ordered_bf16_probabilities, {}, DType::bf16);
    const std::array row_f16{Builder::VectorGqaRow{row, start, vector_f16, {}}};
    const std::array row_bf16{Builder::VectorGqaRow{row, start, vector_bf16, {}}};
    builder.vector_gqa_f16(k, v, row_f16, heads, kv_heads, width, capacity, false);
    builder.vector_gqa(k_bf16, v_bf16, row_bf16, heads, kv_heads, width, capacity, false, false, {}, DType::bf16);
    builder.copy(k_bf16, stored_k, keys.size() * sizeof(uint16_t));
    builder.copy(v_bf16, stored_v, values.size() * sizeof(uint16_t));
    auto graph = builder.compile(device, std::move(builder.description), 1u << 20);
    const std::array inputs{gpu::MetalGraphInput{q, 0, std::as_bytes(std::span(query))},
                            gpu::MetalGraphInput{row, 0, std::as_bytes(std::span(query).first(heads * width))},
                            gpu::MetalGraphInput{k, 0, std::as_bytes(std::span(keys))},
                            gpu::MetalGraphInput{v, 0, std::as_bytes(std::span(values))},
                            gpu::MetalGraphInput{source_k, 0, std::as_bytes(std::span(key_input))},
                            gpu::MetalGraphInput{source_v, 0, std::as_bytes(std::span(value_input))},
                            gpu::MetalGraphInput{start, 0, std::as_bytes(std::span(&position, 1))},
                            gpu::MetalGraphInput{append_start, 0, std::as_bytes(std::span(&zero, 1))}};
    const std::array outputs{gpu::MetalGraphRead{output, 0, query.size() * sizeof(float)},
                            gpu::MetalGraphRead{fused, 0, query.size() * sizeof(float)},
                            gpu::MetalGraphRead{ordered, 0, query.size() * sizeof(float)},
                            gpu::MetalGraphRead{split_bf16, 0, query.size() * sizeof(float)},
                            gpu::MetalGraphRead{tiled_bf16, 0, query.size() * sizeof(float)},
                            gpu::MetalGraphRead{vector_f16, 0, heads * width * sizeof(float)},
                            gpu::MetalGraphRead{vector_bf16, 0, heads * width * sizeof(float)},
                            gpu::MetalGraphRead{stored_k, 0, keys.size() * sizeof(uint16_t)},
                            gpu::MetalGraphRead{stored_v, 0, values.size() * sizeof(uint16_t)}};
    const auto observed = take(graph.execute(graph.plan().key(), inputs, outputs));
    require(observed[0] == observed[2], ErrorCode::numerical, "Ordered tiled SDPA changed the reference bits");
    require(observed[0] == observed[3] && observed[2] == observed[4] && observed[5] == observed[6],
            ErrorCode::numerical, "BF16 attention changed exactly representable visible inputs");
    for (size_t i = 0; i < key_input.size(); ++i) {
        uint16_t stored_key, stored_value;
        std::memcpy(&stored_key, observed[7].data() + i * sizeof(uint16_t), sizeof(uint16_t));
        std::memcpy(&stored_value, observed[8].data() + i * sizeof(uint16_t), sizeof(uint16_t));
        require(stored_key == cpu::f32_to_bf16(key_input[i]) && stored_value == cpu::f32_to_bf16(value_input[i]),
                ErrorCode::numerical, "KV append did not store the BF16 bit patterns");
    }
    const auto bf16 = [](float x) { return cpu::bf16_to_f32(cpu::f32_to_bf16(x)); };
    for (uint32_t t = 0; t < tokens; ++t) {
        for (uint32_t h = 0; h < heads; ++h) {
            std::array<float, capacity> score{};
            const auto offset = (t * heads + h) * width;
            const auto kv_head = h / (heads / kv_heads);
            float sum = 0.f;
            for (uint32_t s = 0; s <= position + t; ++s) {
                float dot = 0.f;
                for (uint32_t d = 0; d < width; ++d) {
                    dot += query[offset + d] * cpu::f16_to_f32(keys[(s * kv_heads + kv_head) * width + d]);
                }
                score[s] = std::exp(bf16(dot / 16.f));
                sum += score[s];
            }
            for (uint32_t s = 0; s <= position + t; ++s) {
                for (uint32_t d = 0; d < width; ++d) {
                    reference[offset + d] += bf16(score[s] / sum) *
                                             cpu::f16_to_f32(values[(s * kv_heads + kv_head) * width + d]);
                }
            }
        }
    }
    for (size_t i = 0; i < reference.size(); ++i) {
        float value;
        std::memcpy(&value, observed.front().data() + i * sizeof(float), sizeof(float));
        require(std::abs(value - reference[i]) < 3e-5f, ErrorCode::numerical,
                "Batched causal GQA differs from the BF16 operand reference");
        std::memcpy(&value, observed[1].data() + i * sizeof(float), sizeof(float));
        require(std::abs(value - reference[i]) < 0.003f, ErrorCode::numerical,
                "Online causal SDPA differs from the BF16 operand reference");
    }

    // The public Tensor form receives the prefix and pending K/V separately.
    tensor::Graph tensors;
    const auto input = [&](DType type, auto shape) {
        return take(tensors.input(take(tensor::Layout::contiguous(type, shape))));
    };
    const auto tq = input(DType::f32, std::array<uint64_t, 3>{tokens, heads, width});
    const auto tk = input(DType::f16, std::array<uint64_t, 3>{position, kv_heads, width});
    const auto tv = input(DType::f16, std::array<uint64_t, 3>{position, kv_heads, width});
    const auto pk = input(DType::f16, std::array<uint64_t, 3>{tokens, kv_heads, width});
    const auto pv = input(DType::f16, std::array<uint64_t, 3>{tokens, kv_heads, width});
    const auto pos = input(DType::u32, std::array<uint64_t, 1>{1});
    const tensor::AttentionCache cache{tk, tv, pk, pv, pos, tensor::KvLayout::linear, 0, true};
    const auto attended = take(tensors.causal_attention(tq, cache, 1.f / 16, DType::f32,
                                                         tensor::AttentionMath::tiled_sdpa_bf16));
    take(tensors.output(attended));
    auto tensor_device = take(gpu::MetalTensorDevice::create(library, 8u << 20));
    auto plan = take(tensor_device.compile(tensors, {1u << 20}));
    const auto prefix = position * kv_heads * width, pending = tokens * kv_heads * width;
    const std::array bindings{std::as_bytes(std::span(query)), std::as_bytes(std::span(keys).first(prefix)),
                              std::as_bytes(std::span(values).first(prefix)),
                              std::as_bytes(std::span(keys).subspan(prefix, pending)),
                              std::as_bytes(std::span(values).subspan(prefix, pending)),
                              std::as_bytes(std::span(&position, 1))};
    const auto split = take(plan.execute(bindings));
    require(split.front() == observed[1], ErrorCode::numerical,
            "Separate pending K/V changed tiled SDPA output");
    ++position;
    const auto invalid_pending = plan.execute(bindings);
    require(!invalid_pending && invalid_pending.error().code == ErrorCode::numerical, ErrorCode::numerical,
            "Tiled SDPA accepted a gap before pending K/V");

    position = capacity - tokens + 1;
    const auto invalid = graph.execute(graph.plan().key(), inputs, outputs);
    require(!invalid && invalid.error().code == ErrorCode::numerical, ErrorCode::numerical,
            "Batched causal GQA accepted a position beyond the cache");
}

void check_indexed_gqa_partitioned_values(const std::filesystem::path& library) {
    using Kind = graph::ResourceKind;
    constexpr uint32_t heads = 4, kv_heads = 2, width = 32, capacity = 259;
    constexpr size_t query_elements = heads * width;
    std::array<float, query_elements> query{};
    std::array<uint16_t, capacity * kv_heads * width> keys{}, values{};
    std::array<uint32_t, capacity + 1> indices{};
    for (size_t i = 0; i < query.size(); ++i) {
        query[i] = float(int(i % 31) - 15) / 16.f;
    }
    for (size_t i = 0; i < keys.size(); ++i) {
        keys[i] = cpu::f32_to_f16(float(int(i * 11 % 37) - 18) / 32.f);
        values[i] = cpu::f32_to_f16(float(int(i * 7 % 41) - 20) / 32.f);
    }
    for (uint32_t i = 0; i < capacity; ++i) {
        indices[i + 1] = (i * 23) % capacity;
    }
    auto device = take(gpu::MetalMatvec::create(library, 8u << 20));
    gpu::detail::MetalTensorGraphBuilder builder;
    builder.description.key = {"indexed-gqa", "fp32", "partitioned-values", device.graph_device_generation(),
                               1, 1, graph::OutputMode::full_logits};
    const auto q = builder.floats(query.size(), "Query", Kind::input);
    const auto k = builder.resource("Key cache", sizeof(keys), Kind::input);
    const auto v = builder.resource("Value cache", sizeof(values), Kind::input);
    const auto tokens = builder.resource("Position indices", sizeof(indices), Kind::input);
    const auto ordered = builder.floats(query.size(), "Ordered attention", Kind::output);
    const auto partitioned = builder.floats(query.size(), "Partitioned attention", Kind::output);
    builder.indexed_gqa_f16(q, k, v, tokens, ordered, heads, kv_heads, width, capacity);
    builder.indexed_gqa_f16(q, k, v, tokens, partitioned, heads, kv_heads, width, capacity, true);
    builder.description.observables = {ordered, partitioned};
    auto graph = builder.compile(device, std::move(builder.description), 1u << 20);
    const std::array inputs{gpu::MetalGraphInput{q, 0, std::as_bytes(std::span(query))},
                            gpu::MetalGraphInput{k, 0, std::as_bytes(std::span(keys))},
                            gpu::MetalGraphInput{v, 0, std::as_bytes(std::span(values))},
                            gpu::MetalGraphInput{tokens, 0, std::as_bytes(std::span(indices))}};
    const std::array outputs{gpu::MetalGraphRead{ordered, 0, sizeof(query)},
                             gpu::MetalGraphRead{partitioned, 0, sizeof(query)}};
    for (const uint32_t count : {capacity, 77u, 0u, capacity + 1}) {
        indices[0] = count;
        const auto actual = take(graph.execute(graph.plan().key(), inputs, outputs));
        std::array<float, query_elements> expected{}, result{};
        std::memcpy(expected.data(), actual[0].data(), sizeof(expected));
        std::memcpy(result.data(), actual[1].data(), sizeof(result));
        for (size_t i = 0; i < query_elements; ++i) {
            const bool valid = count && count <= capacity;
            require(valid ? std::abs(result[i] - expected[i]) < 2e-6f : std::isnan(result[i]),
                    ErrorCode::numerical, "Partitioned indexed GQA value reduction differs");
        }
    }
    indices[0] = 77;
    indices[71] = capacity; // Invalid index in the second partition.
    const auto invalid = take(graph.execute(graph.plan().key(), inputs, outputs));
    std::array<float, query_elements> result{};
    std::memcpy(result.data(), invalid[1].data(), sizeof(result));
    require(std::ranges::all_of(result, [](float value) { return std::isnan(value); }),
            ErrorCode::numerical, "Partitioned indexed GQA accepted an invalid cache index");
}

void check_four_row_bf16_qkv(const std::filesystem::path& library) {
    using Kind = graph::ResourceKind;
    using Id = graph::ResourceId;
    constexpr uint32_t heads = 4, kv_heads = 2, width = 256, rotary = 64, capacity = 8;
    constexpr uint32_t query_width = heads * width, kv_width = kv_heads * width;
    constexpr uint64_t cache_bytes = capacity * kv_width * sizeof(uint16_t);
    auto device = take(gpu::MetalMatvec::create(library, 4u << 20));
    gpu::detail::MetalTensorGraphBuilder builder;
    builder.description.key = {"four-row-bf16-qkv", "fp32", "test", device.graph_device_generation(),
                               4, capacity, graph::OutputMode::full_logits};
    const auto create = [&](uint32_t count, float shift) {
        std::vector<float> data(count);
        for (uint32_t i = 0; i < count; ++i) data[i] = std::sin(float(i) * 0.033f + shift);
        return builder.constant("QKV input", std::as_bytes(std::span(data)));
    };
    std::array<uint16_t, width> gain;
    for (uint32_t i = 0; i < width; ++i) gain[i] = cpu::f32_to_bf16(float(i % 29) / 128.f - 0.1f);
    const auto q_gain = builder.constant("Query gain", std::as_bytes(std::span(gain)));
    std::ranges::reverse(gain);
    const auto k_gain = builder.constant("Key gain", std::as_bytes(std::span(gain)));
    const auto phases = create(capacity * rotary, 0.13f);
    const auto status = builder.resource("Status", sizeof(uint32_t), Kind::state);
    builder.zero(status);
    builder.description.statuses.push_back({status, 0, "Four-row BF16 QKV failed"});
    const auto flag = builder.update(status);
    const auto alloc_cache = [&] {
        const auto id = builder.resource("KV cache", cache_bytes, Kind::output);
        builder.zero(id);
        return id;
    };
    const auto keys = alloc_cache(), values = alloc_cache();
    const auto fused_keys = alloc_cache(), fused_values = alloc_cache();
    constexpr std::array<uint32_t, 4> positions{1, 2, 4, 6};
    std::array<Id, 4> q, k, v, pos, reference;
    for (uint32_t row = 0; row < q.size(); ++row) {
        q[row] = create(2 * query_width, 0.17f * row);
        k[row] = create(kv_width, 0.22f * row);
        v[row] = create(kv_width, 0.37f * row);
        pos[row] = builder.constant("Position", std::as_bytes(std::span(&positions[row], 1)));
        reference[row] = builder.rms_rope_bf16_256(q[row], q_gain, phases, pos[row], heads, 2 * width, rotary);
        const auto key = builder.rms_rope_bf16_256(k[row], k_gain, phases, pos[row], kv_heads, width, rotary);
        builder.append_bf16_kv(key, v[row], pos[row], keys, values, flag, 1, kv_width, capacity);
    }
    const auto fused = builder.qkv_rms_rope_bf16_four(q, k, v, pos, q_gain, k_gain, phases, fused_keys, fused_values,
                                                      flag, heads, kv_heads, rotary, capacity);
    std::vector<gpu::MetalGraphRead> reads{
        {keys, 0, cache_bytes}, {fused_keys, 0, cache_bytes}, {values, 0, cache_bytes}, {fused_values, 0, cache_bytes}};
    for (uint32_t row = 0; row < reference.size(); ++row) {
        for (const auto source : {reference[row], fused[row]}) {
            const auto copy = builder.floats(query_width, "Observed query", Kind::output);
            constexpr auto bytes = uint64_t{query_width} * sizeof(float);
            builder.copy(source, copy, bytes);
            reads.push_back({copy, 0, bytes});
        }
    }
    for (const auto& read : reads) builder.description.observables.push_back(read.resource);
    auto graph = builder.compile(device, std::move(builder.description), 2u << 20);
    const auto result = take(graph.execute(graph.plan().key(), {}, reads));
    for (size_t i = 0; i < result.size(); i += 2) {
        require(result[i] == result[i + 1], ErrorCode::numerical, "Four-row QKV changed BF16 cache or query bits");
    }
}

void check_four_row_qsa_index(const std::filesystem::path& library) {
    using Kind = graph::ResourceKind;
    constexpr uint32_t width = 128, capacity = 12, tokens = 4;
    using Index = gpu::detail::MetalTensorGraphBuilder::Bf16BlockIndex;
    constexpr auto pending_bytes = capacity * width * sizeof(uint16_t);
    constexpr auto block_bytes = pending_bytes / Index::block_rows;
    auto device = take(gpu::MetalMatvec::create(library, 4u << 20));
    gpu::detail::MetalTensorGraphBuilder builder;
    builder.description.key = {"four-row-qsa-index", "bf16", "test", device.graph_device_generation(),
                               tokens, capacity, graph::OutputMode::full_logits};
    std::array<float, 32> frequencies;
    for (uint32_t i = 0; i < frequencies.size(); ++i) frequencies[i] = std::exp(-0.25f * i);
    std::array<uint16_t, width> gains;
    for (uint32_t i = 0; i < gains.size(); ++i) gains[i] = cpu::f32_to_bf16(float(i % 29) / 128.f - 0.1f);
    std::array<float, width * tokens> projected;
    for (uint32_t i = 0; i < projected.size(); ++i) projected[i] = std::sin(float(i) * 0.017f);
    const auto freq = builder.constant("Frequencies", std::as_bytes(std::span(frequencies)));
    const auto gain = builder.constant("Gain", std::as_bytes(std::span(gains)));
    const auto input = builder.constant("Projected keys", std::as_bytes(std::span(projected)));
    std::vector<gpu::MetalGraphRead> reads;
    for (uint32_t first = 4; first < 8; ++first) {
        const auto position = builder.constant("Position", std::as_bytes(std::span(&first, 1)));
        std::array<uint16_t, capacity * width> prior{};
        for (uint32_t i = 0; i < first * width; ++i) prior[i] = cpu::f32_to_bf16(std::cos(float(i) * 0.021f));
        const auto seed = builder.constant("Prior keys", std::as_bytes(std::span(prior)));
        const auto make_state = [&] {
            const Index index{builder.resource("Index keys", pending_bytes, Kind::output),
                              builder.resource("Index blocks", block_bytes, Kind::output)};
            builder.copy(seed, index.pending, pending_bytes);
            builder.zero(index.blocks);
            return index;
        };
        // Compare each accepted prefix with ordinary append, including untouched suffix rows.
        for (uint32_t keep = 1; keep <= tokens; ++keep) {
            const auto count = builder.constant("Accepted rows", std::as_bytes(std::span(&keep, 1)));
            const auto prefix = builder.constant("Accepted keys", std::as_bytes(std::span(projected).first(keep * width)));
            const auto reference = make_state(), actual = make_state();
            builder.bf16_index_append(prefix, gain, freq, position, reference, keep);
            builder.bf16_index_commit(input, gain, freq, position, actual, count);
            reads.push_back({reference.pending, 0, pending_bytes});
            reads.push_back({actual.pending, 0, pending_bytes});
            reads.push_back({reference.blocks, 0, block_bytes});
            reads.push_back({actual.blocks, 0, block_bytes});
        }
    }
    for (const auto& read : reads) builder.description.observables.push_back(read.resource);
    auto graph = builder.compile(device, std::move(builder.description), 2u << 20);
    const auto result = take(graph.execute(graph.plan().key(), {}, reads));
    for (size_t i = 0; i < result.size(); i += 2) {
        require(result[i] == result[i + 1], ErrorCode::numerical, "QSA prefix commit changed BF16 index state");
    }
}

void check_vector_gqa(const std::filesystem::path& library) {
    using Kind = graph::ResourceKind;
    using Row = gpu::detail::MetalTensorGraphBuilder::VectorGqaRow;
    constexpr uint32_t heads = 4, kv_heads = 2, width = 128, capacity = 137, tokens = 4;
    constexpr size_t elements = heads * width, output_bytes = elements * sizeof(float);
    std::array<uint16_t, capacity * kv_heads * width> keys{}, values{};
    for (size_t i = 0; i < keys.size(); ++i) {
        keys[i] = cpu::f32_to_f16(float(int(i * 11 % 37) - 18) / 16.f);
        values[i] = cpu::f32_to_f16(float(int(i * 7 % 41) - 20) / 32.f);
    }
    constexpr uint32_t page_rows = 4, page_elements = page_rows * kv_heads * width;
    auto paged_keys = keys, paged_values = values;
    std::swap_ranges(paged_keys.begin(), paged_keys.begin() + page_elements, paged_keys.begin() + page_elements);
    std::swap_ranges(paged_values.begin(), paged_values.begin() + page_elements, paged_values.begin() + page_elements);
    std::array<uint32_t, (capacity - 1) / page_rows + 1> page_table{};
    for (uint32_t i = 0; i < page_table.size(); ++i) {
        page_table[i] = i < 2 ? 1 - i : i;
    }
    std::array<std::array<float, elements>, tokens> q{};
    std::array<std::array<float, 2 * elements>, tokens> gates{};
    std::array<std::array<uint32_t, capacity + 1>, tokens> indices{};
    std::array<uint32_t, tokens> positions{5, 64, 95, capacity - 1};
    auto device = take(gpu::MetalMatvec::create(library, 8u << 20));
    for (bool indexed : {false, true}) {
        gpu::detail::MetalTensorGraphBuilder builder;
        builder.description.key = {"vector-gqa", "fp32", "test", device.graph_device_generation(),
                                   tokens, 1, graph::OutputMode::full_logits};
        std::vector<gpu::MetalGraphInput> inputs;
        std::vector<gpu::MetalGraphRead> outputs;
        const auto bind = [&](std::span<const std::byte> bytes) {
            const auto id = builder.resource("Attention input", bytes.size(), Kind::input);
            inputs.push_back({id, 0, bytes});
            return id;
        };
        const auto k = bind(std::as_bytes(std::span(keys))), v = bind(std::as_bytes(std::span(values)));
        const auto pk = bind(std::as_bytes(std::span(paged_keys))), pv = bind(std::as_bytes(std::span(paged_values)));
        const auto table = bind(std::as_bytes(std::span(page_table)));
        std::array<Row, tokens> rows{}, ungated_rows{}, bf16_rows{}, paged_rows{};
        std::array<std::array<uint32_t, capacity + 1>, tokens> dense_indices{};
        for (uint32_t t = 0; t < tokens; ++t) {
            for (uint32_t i = 0; i < q[t].size(); ++i) {
                q[t][i] = float(int((i * 17 + t * 11) % 43) - 21) / 19.f;
            }
            for (uint32_t i = 0; i < gates[t].size(); ++i) {
                gates[t][i] = float(int((i * 13 + t * 7) % 37) - 18) / 11.f;
            }
            indices[t][0] = positions[t] + 1;
            for (uint32_t i = 0; i < capacity; ++i) {
                indices[t][i + 1] = indexed ? (i * 19 + t) % capacity : i;
            }
            const auto query = bind(std::as_bytes(std::span(q[t])));
            const auto gate = bind(std::as_bytes(std::span(gates[t])));
            const auto index = bind(std::as_bytes(std::span(indices[t])));
            const auto history = indexed ? index : bind(std::as_bytes(std::span(&positions[t], 1)));
            const auto result = builder.floats(elements, "Vector attention", Kind::output);
            const auto ungated = builder.floats(elements);
            const auto reference = builder.floats(elements, "Ordered attention", Kind::output);
            const auto vector_ungated = builder.floats(elements);
            const auto bf16_fused = builder.floats(elements, "Vector attention with BF16 gate", Kind::output);
            const auto bf16_unfused = builder.floats(elements, "Separate BF16 gate", Kind::output);
            const auto bf16_packed = builder.resource("Packed BF16 gate", elements * sizeof(uint16_t), Kind::output);
            const auto paged = builder.floats(elements, "Paged attention", Kind::output);
            dense_indices[t][0] = (positions[t] + 1) | 0x80000000u;
            builder.indexed_gqa_f16(query, k, v, index, ungated, heads, kv_heads, width, capacity);
            builder.sigmoid_gate(ungated, gate, reference, heads, width, 2 * width, width);
            rows[t] = {query, history, result, gate};
            ungated_rows[t] = {query, history, vector_ungated, {}};
            bf16_rows[t] = {query, history, bf16_fused, gate};
            paged_rows[t] = {query, indexed ? history : bind(std::as_bytes(std::span(dense_indices[t]))), paged, gate};
            builder.description.observables.insert(builder.description.observables.end(),
                                                   {reference, result, bf16_fused, bf16_unfused, bf16_packed, paged});
            outputs.push_back({reference, 0, output_bytes});
            outputs.push_back({result, 0, output_bytes});
            outputs.push_back({bf16_fused, 0, output_bytes});
            outputs.push_back({bf16_unfused, 0, output_bytes});
            outputs.push_back({bf16_packed, 0, elements * sizeof(uint16_t)});
            outputs.push_back({paged, 0, output_bytes});
        }
        builder.vector_gqa_f16(k, v, rows, heads, kv_heads, width, capacity, indexed);
        builder.vector_gqa_f16(k, v, ungated_rows, heads, kv_heads, width, capacity, indexed);
        builder.vector_gqa_f16(k, v, bf16_rows, heads, kv_heads, width, capacity, indexed, true);
        const gpu::detail::MetalTensorGraphBuilder::VectorGqaPages pages{table, page_rows};
        builder.vector_gqa(pk, pv, paged_rows, heads, kv_heads, width, capacity, true, false, {}, DType::f16, pages);
        for (uint32_t t = 0; t < tokens; ++t) {
            builder.sigmoid_gate(ungated_rows[t].output, *rows[t].gates, outputs[6 * t + 3].resource,
                                 heads, width, 2 * width, width, DType::f32, true);
            builder.sigmoid_gate(ungated_rows[t].output, *rows[t].gates, outputs[6 * t + 4].resource,
                                 heads, width, 2 * width, width, DType::bf16, true);
        }
        auto graph = builder.compile(device, std::move(builder.description), 1u << 20);
        const auto observed = take(graph.execute(graph.plan().key(), inputs, outputs));
        for (uint32_t t = 0; t < tokens; ++t) {
            std::array<float, elements> expected{}, actual{};
            const auto first = 6 * t;
            std::memcpy(expected.data(), observed[first].data(), output_bytes);
            std::memcpy(actual.data(), observed[first + 1].data(), output_bytes);
            for (uint32_t i = 0; i < elements; ++i) {
                require(std::abs(actual[i] - expected[i]) < 3e-5f, ErrorCode::numerical,
                        "Vector GQA differs from indexed attention with the same mask and gate");
            }
            require(observed[first + 2] == observed[first + 3], ErrorCode::numerical,
                    "Fused vector GQA BF16 gate differs from the separate gate");
            require(observed[first + 1] == observed[first + 5], ErrorCode::numerical,
                    "Paged attention differs after remapping KV pages");
            std::array<uint32_t, elements> unpacked{};
            std::array<uint16_t, elements> packed{};
            std::memcpy(unpacked.data(), observed[first + 3].data(), sizeof(unpacked));
            std::memcpy(packed.data(), observed[first + 4].data(), sizeof(packed));
            for (uint32_t i = 0; i < elements; ++i) {
                require(unpacked[i] == (uint32_t(packed[i]) << 16), ErrorCode::numerical,
                        "Packed BF16 gate differs from its FP32 view");
            }
        }
    }
}

void check_bf16_kv_tail(const std::filesystem::path& library) {
    using Builder = gpu::detail::MetalTensorGraphBuilder;
    using Kind = graph::ResourceKind;
    constexpr uint32_t width = 256, tokens = 4, capacity = 40;
    constexpr size_t row_bytes = width * sizeof(uint16_t);
    constexpr uint32_t first = 31;
    auto device = take(gpu::MetalMatvec::create(library, 8u << 20));
    Builder builder;
    builder.description.key = {"bf16-kv-tail", "fp32", "test-direct-v1", device.graph_device_generation(),
                               tokens, capacity, graph::OutputMode::full_logits};
    std::array<uint16_t, capacity * width> old_keys{}, old_values{};
    std::array<uint16_t, tokens * width> tail_keys{}, tail_values{};
    for (size_t i = 0; i < old_keys.size(); ++i) {
        old_keys[i] = cpu::f32_to_bf16(float(int(i % 31) - 15) / 32);
        old_values[i] = cpu::f32_to_bf16(float(int(i % 29) - 14) / 32);
    }
    for (size_t i = 0; i < tail_keys.size(); ++i) {
        tail_keys[i] = cpu::f32_to_bf16(float(int(i % 23) - 11) / 32);
        tail_values[i] = cpu::f32_to_bf16(float(int(i % 27) - 13) / 32);
    }
    const auto constant = [&](const auto& values) {
        return builder.constant("Attention fixture", std::as_bytes(std::span(&values, 1)));
    };
    const auto begin = constant(first);
    const Builder::Bf16KvTail tail{constant(tail_keys), constant(tail_values), begin, tokens};
    const auto keys = builder.resource("Persistent keys", sizeof(old_keys), Kind::output);
    const auto values = builder.resource("Persistent values", sizeof(old_values), Kind::output);
    builder.copy(constant(old_keys), keys, sizeof(old_keys));
    builder.copy(constant(old_values), values, sizeof(old_values));
    auto reference_keys = old_keys, reference_values = old_values;
    std::ranges::copy(tail_keys, reference_keys.begin() + first * width);
    std::ranges::copy(tail_values, reference_values.begin() + first * width);
    const auto reference_k = constant(reference_keys), reference_v = constant(reference_values);
    std::array<float, width> query{};
    for (size_t i = 0; i < query.size(); ++i) query[i] = float(int(i % 43) - 21) / 19.f;
    const auto q = constant(query);
    std::array<Builder::VectorGqaRow, tokens> actual{}, expected{};
    std::vector<gpu::MetalGraphRead> reads;
    for (uint32_t row = 0; row < tokens; ++row) {
        const auto position = constant(first + row);
        const auto a = builder.floats(width, "Tentative attention", Kind::output);
        const auto b = builder.floats(width, "Reference attention", Kind::output);
        actual[row] = {q, position, a, {}};
        expected[row] = {q, position, b, {}};
        reads.push_back({a, 0, width * sizeof(float)});
        reads.push_back({b, 0, width * sizeof(float)});
    }
    builder.vector_gqa(keys, values, actual, 1, 1, width, capacity, false, false, {}, DType::bf16, {}, false, true, tail);
    builder.vector_gqa(reference_k, reference_v, expected, 1, 1, width, capacity, false, false, {}, DType::bf16,
                      {}, false, true);
    const auto length = builder.resource("Accepted KV rows", sizeof(uint32_t), Kind::input);
    const auto status = builder.resource("KV commit status", sizeof(uint32_t), Kind::state);
    builder.zero(status);
    builder.description.statuses.push_back({status, 0, "BF16 KV tail commit"});
    builder.commit_bf16_kv(tail, length, keys, values, builder.update(status), width, capacity);
    reads.push_back({keys, 0, sizeof(old_keys)});
    reads.push_back({values, 0, sizeof(old_values)});
    for (const auto& read : reads) builder.description.observables.push_back(read.resource);
    auto graph = builder.compile(device, std::move(builder.description), 2u << 20);
    for (uint32_t kept : {0u, 2u, 4u, 1u}) {
        const std::array inputs{gpu::MetalGraphInput{length, 0, std::as_bytes(std::span(&kept, 1))}};
        const auto result = take(graph.execute(graph.plan().key(), inputs, reads));
        for (uint32_t row = 0; row < tokens; ++row) {
            require(result[row * 2] == result[row * 2 + 1], ErrorCode::numerical,
                    "Paged attention changed with an equivalent tentative BF16 KV tail");
        }
        auto k = old_keys, v = old_values;
        std::copy_n(tail_keys.begin(), kept * width, k.begin() + first * width);
        std::copy_n(tail_values.begin(), kept * width, v.begin() + first * width);
        require(std::memcmp(k.data(), result[2 * tokens].data(), capacity * row_bytes) == 0 &&
                    std::memcmp(v.data(), result[2 * tokens + 1].data(), capacity * row_bytes) == 0,
                ErrorCode::numerical, "BF16 KV tail commit changed an unaccepted row");
    }
}

// The same logical continuation must select the same words after swapping
// siblings. Rejected slots must stay out of the GDN mask and returned rows.
void check_tree_choices(const std::filesystem::path& library) {
    using Kind = graph::ResourceKind;
    auto device = take(gpu::MetalMatvec::create(library, 8u << 20));
    for (uint32_t width : {4u, 8u, 16u}) {
        for (bool swap : {false, true}) {
            for (uint32_t stop : {1u, 2u, 3u}) {
                gpu::detail::MetalTensorGraphBuilder b;
                b.description.key = {"tree-choices",
                                     "bf16",
                                     "cpu-dispatch-v1",
                                     device.graph_device_generation(),
                                     width,
                                     1,
                                     graph::OutputMode::full_logits};
                uint32_t child = swap ? 2u : 1u, length = 4;
                std::vector<uint32_t> words(width), selected(width, 99), nodes(width * 4);
                words[0] = 7;
                words[child] = 8;
                words[3 - child] = 9;
                words[3] = 10;
                selected[0] = stop == 1 ? 11 : 8;
                selected[child] = stop == 2 ? 12 : 10;
                selected[3] = 13;
                for (uint32_t i = 0; i < length; ++i) {
                    nodes[4 * i] = 1u | (1u << i) | (i == 3 ? 1u << child : 0u);
                    nodes[4 * i + 1] = i == 3 ? child : 0u;
                    nodes[4 * i + 2] = i == 3 ? 2u : uint32_t(i > 0);
                }
                auto constant = [&](auto data) { return b.constant("tree input", std::as_bytes(std::span(data))); };
                auto count = constant(std::array{length}), cap = constant(std::array{width});
                auto committed = b.resource("count", 4, Kind::output),
                     path = b.resource("path", 4 * width, Kind::output);
                auto output = b.resource("tokens", 4 * width, Kind::output),
                     decision = b.resource("mask", 4, Kind::output);
                b.zero(decision);
                b.kernel("qwen4_accept_verify_tree",
                         {1, 1, 1},
                         32,
                         {b.read(constant(selected)),
                          b.read(constant(words)),
                          b.read(constant(nodes)),
                          b.read(count),
                          b.write(committed),
                          b.write(path),
                          b.write(output),
                          b.read(cap),
                          b.update(decision)},
                         {b.arg(9, width)});
                b.description.observables = {committed, path, output, decision};
                auto plan = b.compile(device, std::move(b.description), 1u << 20);
                const std::array reads{gpu::MetalGraphRead{committed, 0, 4},
                                       gpu::MetalGraphRead{path, 0, width * 4},
                                       gpu::MetalGraphRead{output, 0, width * 4},
                                       gpu::MetalGraphRead{decision, 0, 4}};
                auto rows = take(plan.execute(plan.plan().key(), {}, reads));
                auto word = [&](size_t index, size_t at = 0) {
                    uint32_t x;
                    std::memcpy(&x, rows[index].data() + 4 * at, 4);
                    return x;
                };
                const std::array expected{0u, child, 3u};
                require(word(0) == stop && word(3) == (0x80000000u | nodes[4 * expected[stop - 1]]),
                        ErrorCode::numerical,
                        "Tree commit mask");
                for (uint32_t i = 0; i < width; ++i) {
                    require(word(1, i) == (i < stop ? expected[i] : 0u) &&
                                word(2, i) == (i < stop ? selected[expected[i]] : 0u),
                            ErrorCode::numerical,
                            "Tree sibling order or rejected suffix");
                }
            }
        }
    }
}

// Replay all proposal widths using exactly the live score buffer. Each
// successor has a distinct dot product so swapped edges cannot pass.
void check_dflash_edges(const std::filesystem::path& library) {
    using Kind = graph::ResourceKind;
    constexpr uint32_t rank = 256, k = 16;
    struct Candidate { float score; uint32_t token; };
    auto device = take(gpu::MetalMatvec::create(library, 8u << 20));
    for (const uint32_t width : {2u, 3u, 4u, 8u, 16u}) {
        const uint32_t positions = std::min(7u, width - 1);
        gpu::detail::MetalTensorGraphBuilder b;
        b.description.key = {"draft-edges", "bf16", "cpu-dispatch-v1", device.graph_device_generation(),
                             positions, 1, graph::OutputMode::full_logits};
        std::vector<Candidate> candidates(positions * k);
        std::vector<uint16_t> codebook(k * rank);
        std::vector<float> hidden((positions + 1) * rank);
        for (uint32_t i = 0; i < positions * k; ++i) candidates[i] = {float(i / k * k + k - 1 - i % k), i % k};
        for (uint32_t i = 0; i < k * rank; ++i) codebook[i] = cpu::f32_to_bf16(float(i / rank + 1));
        for (uint32_t i = 0; i < hidden.size(); ++i) hidden[i] = float(i / rank);
        const uint32_t anchor = 3;
        const auto ids = b.constant("Candidates", std::as_bytes(std::span(candidates)));
        const auto context = b.constant("Selector", std::as_bytes(std::span(hidden)));
        const auto start = b.constant("Anchor", std::as_bytes(std::span(&anchor, 1)));
        const auto codes = b.constant("Codebook", std::as_bytes(std::span(codebook)));
        const uint64_t bytes = positions * k * k * sizeof(float);
        const auto edges = b.resource("Edges", bytes, Kind::output);
        const auto merged = b.resource("Merged", candidates.size() * sizeof(Candidate));
        b.kernel("qwen4_dflash2_edges", {positions, 1, 1}, 256,
                 {b.read(ids), b.read(context), b.read(start), b.read(codes), b.read(codes), b.write(edges),
                  b.write(merged)}, {b.arg(7, 1u)});
        Qwen4LookupChain lookup;
        lookup.count = width - 1;
        lookup.tokens.fill(17); // Absent from the codebook, selected via lookup only.
        lookup.rates.fill(1.f);
        const auto chain = b.constant("Lookup", std::as_bytes(std::span(&lookup, 1)));
        const uint32_t zero = 0;
        const auto eog = b.constant("EOG mask", std::as_bytes(std::span(&zero, 1)));
        const auto tokens = b.resource("Tokens", width * 4, Kind::output);
        const auto tree = b.resource("Tree", width * 16, Kind::output);
        const auto count = b.resource("Count", 16, Kind::output);
        b.kernel("qwen4_dflash2_select_tree", {1, 1, 1}, 32,
                 {b.read(merged), b.read(edges), b.read(start), b.read(eog), b.write(tokens), b.write(tree),
                  b.write(count), b.read(chain)}, {b.arg(8, width)});
        // A warm eight-row graph may serve a shorter tail. A matching
        // descendant beyond the commit limit must not enter the path.
        const std::vector<uint32_t> predictions(width, 17);
        const auto selected = b.constant("Predictions", std::as_bytes(std::span(predictions)));
        const uint32_t limit = width == 8 ? 3 : width;
        const auto cap = b.constant("Commit limit", std::as_bytes(std::span(&limit, 1)));
        const auto committed = b.resource("Committed", 4, Kind::output);
        const auto path = b.resource("Path", width * 4, Kind::output);
        const auto output = b.resource("Output", width * 4, Kind::output);
        const auto decision = b.resource("GDN accepted path", 4, Kind::output);
        b.zero(decision);
        b.kernel("qwen4_accept_verify_tree", {1, 1, 1}, 32,
                 {b.read(selected), b.read(tokens), b.read(tree), b.read(count), b.write(committed),
                  b.write(path), b.write(output), b.read(cap), b.update(decision)}, {b.arg(9, width)});
        b.description.observables = {edges, tokens, tree, count, committed, path, output, decision};
        auto plan = b.compile(device, std::move(b.description), 1u << 20);
        const std::array reads{gpu::MetalGraphRead{edges, 0, bytes}, gpu::MetalGraphRead{tokens, 0, width * 4},
                               gpu::MetalGraphRead{tree, 0, width * 16}, gpu::MetalGraphRead{count, 0, 16},
                               gpu::MetalGraphRead{committed, 0, 4}, gpu::MetalGraphRead{path, 0, width * 4},
                               gpu::MetalGraphRead{output, 0, width * 4}, gpu::MetalGraphRead{decision, 0, 4}};
        const auto result = take(plan.execute(plan.plan().key(), {}, reads));
        const auto word = [&](size_t buffer, uint32_t offset) {
            uint32_t value;
            std::memcpy(&value, result[buffer].data() + offset * 4, 4);
            return value;
        };
        require(word(7, 0) == (0x80000000u | ((1u << limit) - 1)), ErrorCode::numerical, "GDN accepted mask");
        require(word(4, 0) == limit, ErrorCode::numerical, "DFlash2 commit limit");
        for (uint32_t i = 0; i < width; ++i)
            require(word(5, i) == (i < limit ? i : 0u) && word(6, i) == (i < limit ? 17u : 0u),
                    ErrorCode::numerical, "DFlash2 bounded acceptance path");
        require(word(3, 0) == width && word(3, 1) == width - 1 && word(3, 3) == width - 1 &&
                    word(1, 0) == anchor, ErrorCode::numerical, "DFlash2 tree width and depth");
        for (uint32_t i = 1; i < width; ++i)
            require(((word(3, 2) >> (2 * (i - 1))) & 3u) == (i <= 7 ? 2u : 3u) &&
                        word(1, i) == 17 && word(2, 4 * i) == (2u << i) - 1 &&
                        word(2, 4 * i + 1) == i - 1 && word(2, 4 * i + 2) == i,
                    ErrorCode::numerical, "DFlash2 lookup ancestry");
        for (uint32_t z = 0; z < positions; ++z)
            for (uint32_t y = 0; y < (z ? k : 1u); ++y)
                for (uint32_t x = 0; x < k; ++x) {
                    float actual;
                    std::memcpy(&actual, result.front().data() + ((z * k + y) * k + x) * sizeof(float), sizeof(float));
                    const float expected = float(z * k + k - 1 - x + rank * (z + 1) * ((z ? y : anchor) + 1) * (x + 1));
                    require(actual == expected, ErrorCode::numerical, "DFlash2 candidate edge mismatch");
                }
    }
}

// A cancellation near a BF16 midpoint distinguishes the two possible
// contractions of the high RoPE half on Apple9.
void check_qsa_rotary_rounding(const std::filesystem::path& library) {
    auto device = take(gpu::MetalMatvec::create(library, 32u << 20));
    if (device.apple_gpu_family() != 9) return;
    gpu::detail::MetalTensorGraphBuilder b;
    b.description.key = {"qsa-rotation", "bf16", "cpu-dispatch-v1", device.graph_device_generation(),
                         1, 64, graph::OutputMode::full_logits};
    std::vector<uint16_t> inputs(8 * 36 * 256, cpu::f32_to_bf16(1.f));
    inputs[0] = cpu::f32_to_bf16(-2.21875f);
    inputs[32] = cpu::f32_to_bf16(-0.6328125f);
    std::array<uint16_t, 256> gains{};
    gains[0] = gains[32] = cpu::f32_to_bf16(0.00634765625f);
    const std::array<float, 32> frequencies{1.f};
    const uint32_t pos = 52;
    const auto gain = b.constant("Gain", std::as_bytes(std::span(gains)));
    const auto freq = b.constant("Frequencies", std::as_bytes(std::span(frequencies)));
    const auto first = b.constant("Position", std::as_bytes(std::span(&pos, 1)));
    const auto x = b.constant("Projection", std::as_bytes(std::span(inputs)));
    const auto prepared = b.tiled_qsa_prepare(x, gain, gain, freq, first, 1, 64);
    const std::array reads{gpu::MetalGraphRead{b.export_output(prepared.queries, "Rotated Q"), 32 * 2, 2}};
    auto plan = b.compile(device, std::move(b.description), 8u << 20);
    const auto result = take(plan.execute(plan.plan().key(), {}, reads));
    uint16_t actual;
    std::memcpy(&actual, result[0].data(), sizeof(actual));
    require(actual == cpu::f32_to_bf16(-2.078125f), ErrorCode::numerical, "QSA high-half FMA order");
}

// The last row is a child of row 0. Its K/V order and split reductions
// must match a serial step even when a sibling reaches a later page.
template<uint32_t rows = 16>
void check_qsa_sibling_partition(const std::filesystem::path& library, bool sparse, uint32_t start,
                                 uint32_t expected_splits) {
    using Kind = graph::ResourceKind;
    constexpr uint32_t capacity = 1056, stride = 36 * 256, output = 16 * 256;
    static_assert(rows == 8 || rows == 16);
    auto device = take(gpu::MetalMatvec::create(library, 192u << 20));
    gpu::detail::MetalTensorGraphBuilder b;
    b.description.key = {"qsa-sibling", "bf16", "cpu-dispatch-v1", device.graph_device_generation(),
                         rows, capacity, graph::OutputMode::full_logits};
    std::array<uint32_t, capacity / 32> pages{};
    for (uint32_t i = 0; i < pages.size(); ++i) pages[i] = i;
    const auto table = b.constant("Pages", std::as_bytes(std::span(pages)));
    std::array<uint32_t, rows * 4> tree{
        1,0,0,0, 3,0,1,0, 7,1,2,0, 15,2,3,0,
        31,3,4,0, 63,4,5,0, 127,5,6,0, 129,0,1,0};
    for (uint32_t i = 8; i < rows; ++i) {
        tree[4 * i] = 1u | (1u << i);
        tree[4 * i + 2] = 1;
    }
    const auto path = b.constant("Branch", std::as_bytes(std::span(tree)));
    const std::array<uint16_t, 256> gains{};
    const std::array<float, 32> frequencies{};
    const auto gain = b.constant("Gain", std::as_bytes(std::span(gains)));
    const auto freq = b.constant("Frequencies", std::as_bytes(std::span(frequencies)));
    std::vector<uint16_t> inputs(rows * stride), history(capacity * 512);
    uint32_t seed = 17;
    for (auto* values : {&inputs, &history}) {
        for (auto& x : *values) {
            seed = seed * 1664525u + 1013904223u;
            x = cpu::f32_to_bf16(float(int(seed >> 16) - 32768) / 32768.f);
        }
    }
    const auto initial = b.constant("History", std::as_bytes(std::span(history)));
    const auto keys = b.resource("Keys", history.size() * 2, Kind::state);
    const auto values = b.resource("Values", history.size() * 2, Kind::state);
    b.copy(initial, keys, history.size() * 2);
    b.copy(initial, values, history.size() * 2);
    const auto step = [&](uint32_t pos, uint32_t count, std::optional<graph::ResourceId> branch) {
        const auto first = b.constant("Position", std::as_bytes(std::span(&pos, 1)));
        const auto x = b.constant("Projection", std::as_bytes(std::span(inputs).first(std::max(count, 8u) * stride)));
        return b.tiled_qsa_prepare(x, gain, gain, freq, first, count, capacity, branch, std::array{keys, values});
    };
    const auto projected = b.constant("Gates", std::as_bytes(std::span(inputs)));
    const auto batched = step(start, rows, path);
    // The first split matches, but the next split has equal length and
    // different page IDs. Reuse must compare the ordered IDs, not just count.
    std::optional<graph::ResourceId> masks, ancestor_mask, serial_mask;
    if (sparse) {
        constexpr uint32_t words = (capacity / 4 + 31) / 32;
        std::array<uint32_t, rows * words> bits;
        bits.fill(~0u);
        for (uint32_t i = 7; i < rows; ++i) bits[(i + 1) * words - 1] = 0;
        for (uint32_t i = 0; i < rows; ++i)
            bits[i * words] &= ~(1u << (i + 1 == rows ? 10 : 9));
        masks = b.constant("Sparse rows", std::as_bytes(std::span(bits)));
        serial_mask = b.constant("Serial blocks", std::as_bytes(std::span(bits).last(words)));
        std::array<uint32_t, rows> visible{};
        for (uint32_t i = 0; i < rows; ++i) visible[i] = tree[i * 4];
        ancestor_mask = b.constant("Visible ancestors", std::as_bytes(std::span(visible)));
    }
    const auto tree_out = b.tiled_qsa_attention(projected, batched, keys, values, {table, 32}, capacity,
                                                masks, path, ancestor_mask);
    std::copy_n(inputs.begin() + (rows - 1) * stride, stride, inputs.begin());
    const auto last = b.constant("Last gates", std::as_bytes(std::span(inputs).first(8 * stride)));
    const auto single = step(start + 1, 1, {});
    const auto serial = b.tiled_qsa_attention(last, single, keys, values, {table, 32}, capacity, serial_mask);
    const std::array reads{
        gpu::MetalGraphRead{b.export_output(*tree_out.bf16, "Branch output"), (rows - 1) * output * 2, output * 2},
        gpu::MetalGraphRead{b.export_output(*serial.bf16, "Serial output"), 0, output * 2},
        gpu::MetalGraphRead{b.export_output(batched.dispatch_plan, "Tree split count"), 3 * sizeof(uint32_t),
                            sizeof(uint32_t)}};
    auto plan = b.compile(device, std::move(b.description), 128u << 20);
    const auto result = take(plan.execute(plan.plan().key(), {}, reads));
    require(result[0] == result[1], ErrorCode::numerical, "Sibling changed logical QSA split or KV order");
    uint32_t splits;
    std::memcpy(&splits, result[2].data(), sizeof(splits));
    require(splits == expected_splits, ErrorCode::numerical, "QSA dispatch must follow the deepest path");
}

void check_draft_context_bf16(const std::filesystem::path& library) {
    using Kind = graph::ResourceKind;
    constexpr uint32_t rows = 8, width = 256, window = 2048, first = window - 2, kept = 5;
    auto device = take(gpu::MetalMatvec::create(library, 16u << 20));
    gpu::detail::MetalTensorGraphBuilder b;
    b.description.key = {"draft-context", "bf16", "test-cpu-dispatch-v1", device.graph_device_generation(),
                         rows, 1, graph::OutputMode::full_logits};
    std::array<uint16_t, rows * width * 2> input{};
    std::array<uint16_t, 128> gain{};
    std::array<float, rows * 128> phases{};
    for (size_t i = 0; i < input.size(); ++i) input[i] = cpu::f32_to_bf16(float(int(i % 127) - 63) / 17.f);
    for (size_t i = 0; i < gain.size(); ++i) gain[i] = cpu::f32_to_bf16(float(i + 1) / 67.f);
    for (size_t i = 0; i < phases.size(); ++i) phases[i] = float(i % 17) / 17.f;
    const auto kv = b.constant("K/V", std::as_bytes(std::span(input)));
    const auto g = b.constant("Gain", std::as_bytes(std::span(gain)));
    const auto p = b.constant("Phases", std::as_bytes(std::span(phases)));
    const auto start = b.constant("Start", std::as_bytes(std::span(&first, 1)));
    const auto count = b.constant("Count", std::as_bytes(std::span(&kept, 1)));
    const auto wide = b.widen_tiled_q8_rows(kv, rows, 2 * width);
    std::vector<gpu::MetalGraphRead> reads;
    for (bool direct : {false, true}) {
        const auto k = b.resource("Key", window * width * 2, Kind::output);
        const auto v = b.resource("Value", window * width * 2, Kind::output);
        b.zero(k);
        b.zero(v);
        b.kernel(direct ? "tensor_tiled_draft_context_bf16" : "tensor_tiled_draft_context",
                 {2, rows, 1}, 256, {b.read(direct ? kv : wide), b.read(g), b.read(p), b.read(start),
                                     b.read(count), b.update(k), b.update(v)},
                 {b.arg(7, std::array{2 * window, rows, 1u, 0u})});
        for (auto id : {k, v}) {
            b.description.observables.push_back(id);
            reads.push_back({id, 0, window * width * 2});
        }
    }
    auto plan = b.compile(device, std::move(b.description), 1u << 20);
    const auto result = take(plan.execute(plan.plan().key(), {}, reads));
    require(result[0] == result[2] && result[1] == result[3], ErrorCode::numerical,
            "BF16 draft context changed partially accepted K/V across window wrap");
}

// A 528-wide row spans two vector tiles and ends with one coefficient group.
template <uint32_t Width>
void check_dynamic_conv2(gpu::MetalMatvec& device) {
    constexpr uint32_t rows = 3, groups = Width / 16;
    gpu::detail::MetalTensorGraphBuilder b;
    b.description.key = {"conv2", "bf16", "test", device.graph_device_generation(),
                         rows, 1, graph::OutputMode::full_logits};
    const auto data = [&](const auto& values) { return b.constant("Input", std::as_bytes(std::span(values))); };
    std::array<float, rows * Width> input{}, residual{};
    std::array<float, rows * 4 * groups> dynamic{};
    std::array<uint16_t, 4 * Width> base{};
    std::array<uint16_t, rows * Width> packed{};
    std::array<uint16_t, rows * 4 * groups> coefficients{};
    for (size_t j = 0; j < input.size(); ++j) {
        input[j] = float(int(j % 31) - 15) / 16;
        residual[j] = float(j % 7) / 8;
        packed[j] = cpu::f32_to_bf16(input[j]);
    }
    for (size_t j = 0; j < base.size(); ++j) base[j] = cpu::f32_to_bf16(float(j % 13) / 32);
    for (size_t j = 0; j < dynamic.size(); ++j) {
        dynamic[j] = float(int(j % 11) - 5) / 32;
        coefficients[j] = cpu::f32_to_bf16(dynamic[j]);
    }
    const auto x = data(input), w = data(base), r = data(residual), d = data(dynamic), packed_d = data(coefficients);
    std::vector<gpu::MetalGraphRead> reads;
    for (bool finish : {false, true}) {
        for (bool bf16 : {false, true}) {
            const auto y = b.dynamic_conv2(bf16 && finish ? data(packed) : x, bf16 ? packed_d : d,
                                           w, r, rows, Width, finish);
            b.export_output(y, "Convolution");
            reads.push_back({y, 0, sizeof(input)});
        }
    }
    auto plan = b.compile(device, std::move(b.description), 1u << 20);
    const auto result = take(plan.execute(plan.plan().key(), {}, reads));
    for (uint32_t stage = 0; stage < 2; ++stage) {
        std::array<float, rows * Width> expected{};
        for (uint32_t t = 0; t < rows; ++t) {
            for (uint32_t c = 0; c < Width; ++c) {
                const auto j = t * Width + c;
                const auto product = [&](uint32_t tap) {
                    const auto k = 2 * stage + tap;
                    const auto weight = cpu::bf16_to_f32(base[k * Width + c]) + dynamic[(4 * t + k) * groups + c / 16];
                    return input[j - tap * Width] * weight;
                };
                // Preserve the sign of zero in the first product, as in both Metal paths.
                float value = product(0);
                if (t) value += product(1);
                if (stage) value += residual[j];
                expected[j] = cpu::bf16_to_f32(cpu::f32_to_bf16(value));
            }
        }
        check(result[2 * stage], expected);
        check(result[2 * stage + 1], expected);
    }
}

void check_sequence_ops(const std::filesystem::path& library) {
    auto device = take(gpu::MetalMatvec::create(library, 4u << 20));
    check_dynamic_conv2<48>(device);
    check_dynamic_conv2<528>(device);
    gpu::detail::MetalTensorGraphBuilder b;
    b.description.key = {"sequence", "fp32", "test", device.graph_device_generation(),
                         5, 1, graph::OutputMode::full_logits};
    const auto data = [&](const auto& values) { return b.constant("Input", std::as_bytes(std::span(values))); };
    const auto first = data(std::array{2u}), count = data(std::array{4u});
    const auto path = data(std::array{0u, 2u, 4u, 1u, 3u});
    const auto input = data(std::array{1.f, 2.f, 3.f, 4.f, 5.f, 6.f, 7.f, 8.f, 9.f, 10.f});
    const auto ring = b.floats(6), tree = b.floats(6), capture = b.floats(20);
    for (auto id : {ring, tree, capture}) b.zero(id);
    b.ring_write_rows(input, ring, first, 5, 2, 3);
    b.ring_write_rows(input, tree, first, 5, 2, 3, count, path);
    b.round_bf16_rows(input, capture, 5, 2, 4, 2);
    const auto sum = b.broadcast_add_f32(input, capture, 5, 2, 2);
    const auto state = b.floats(2);
    b.select_state(input, count, state, 5);
    const auto prior = data(std::array{-3.f, -2.f, -1.f, -6.f, -5.f, -4.f});
    const auto history = b.floats(6), saved = b.floats(6);
    b.copy(prior, history, 6 * sizeof(float));
    const auto conv = b.conv4_silu_f32(input, data(std::array<uint16_t, 8>{}), history, 5, 2, saved);
    b.conv4_restore_prefix(input, saved, history, first, 5, 2);
    const auto [best, shards] = b.top16_shards(data(std::array{1.f, 5.f, 2.f}), data(std::array{5.f, 0.f}),
                                              1, 3, 2, 100);
    require(shards == 1, ErrorCode::bounds, "Top-16 short shard count");
    std::vector<gpu::MetalGraphRead> reads;
    for (auto id : {ring, tree, sum, state, conv, history, best}) {
        b.export_output(id, "Sequence result");
        reads.push_back({id, 0, b.description.resources[id].bytes});
    }
    auto plan = b.compile(device, std::move(b.description), 1u << 20);
    const auto result = take(plan.execute(plan.plan().key(), {}, reads));
    check(result[0], std::array{9.f, 10.f, 5.f, 6.f, 7.f, 8.f});
    check(result[1], std::array{5.f, 6.f, 9.f, 10.f, 3.f, 4.f});
    check(result[2], std::array{1.f, 2.f, 2.f, 4.f, 3.f, 4.f, 6.f, 8.f, 5.f, 6.f,
                                10.f, 12.f, 7.f, 8.f, 14.f, 16.f, 9.f, 10.f, 18.f, 20.f});
    check(result[3], std::array{7.f, 8.f});
    check(result[4], std::array<float, 10>{});
    check(result[5], std::array{-1.f, 1.f, 3.f, -4.f, 2.f, 4.f});
    std::array<uint32_t, 32> pairs{};
    std::memcpy(pairs.data(), result[6].data(), sizeof(pairs));
    constexpr std::array ids{1u, 98u, 2u, 0u, 99u};
    for (size_t i = 0; i < 16; ++i)
        require(pairs[2 * i + 1] == (i < ids.size() ? ids[i] : UINT32_MAX),
                ErrorCode::numerical, "Top-16 tie order or band offset");
}

void check_concurrent_segment(const std::filesystem::path& library) {
    auto device = take(gpu::MetalMatvec::create(library, 4u << 20));
    gpu::detail::MetalTensorGraphBuilder b;
    b.description.key = {"mixed-dispatch", "fp32", "test-cpu-dispatch-v1", device.graph_device_generation(),
                         1, 1, graph::OutputMode::full_logits};
    std::array<float, 257> input{};
    for (size_t i = 0; i < input.size(); ++i) input[i] = float(i + 1);
    const auto x = b.constant("Input", std::as_bytes(std::span(input)));
    const auto repeat = [&](graph::ResourceId src, bool concurrent) {
        const auto width = static_cast<uint32_t>(b.description.resources[src].bytes / sizeof(float));
        const auto dst = b.repeat_row_f32(src, 1, width, 2, false);
        std::get<graph::Kernel>(b.description.nodes.back().operation).concurrent = concurrent;
        return dst;
    };
    // Same pipeline across both encoder changes. The middle segment also
    // contains a dependent read that requires a buffer barrier.
    const auto start = repeat(x, false);
    const auto left = repeat(start, true);
    const auto right = repeat(x, true);
    const auto middle = repeat(left, true);
    const auto end = repeat(middle, false);
    std::vector<gpu::MetalGraphRead> reads;
    for (const auto id : {right, end}) {
        b.description.resources[id].kind = graph::ResourceKind::output;
        b.description.observables.push_back(id);
        reads.push_back({id, 0, b.description.resources[id].bytes});
    }
    auto plan = b.compile(device, std::move(b.description), 1u << 20);
    const auto result = take(plan.execute(plan.plan().key(), {}, reads));
    for (const auto& data : result) {
        for (size_t offset = 0; offset < data.size(); offset += sizeof(input))
            require(std::memcmp(data.data() + offset, input.data(), sizeof(input)) == 0,
                    ErrorCode::numerical, "Mixed dispatch lost an encoder dependency");
    }
}

void check_tree_index_masks(const std::filesystem::path& library) {
    using Kind = graph::ResourceKind;
    constexpr uint32_t rows = 8, blocks = 2048, words = blocks / 32;
    auto device = take(gpu::MetalMatvec::create(library, 4u << 20));
    gpu::detail::MetalTensorGraphBuilder b;
    b.description.key = {"tree-index", "bf16", "test", device.graph_device_generation(),
                         rows, blocks * 4, graph::OutputMode::full_logits};
    // Siblings at the same depth may see different physical ancestors.
    constexpr uint32_t parents[rows] = {0, 0, 0, 1, 2, 3, 4, 6};
    std::array<std::array<uint32_t, 4>, rows> tree{};
    std::vector<float> scores(rows * blocks);
    for (uint32_t r = 0; r < rows; ++r) {
        tree[r][0] = tree[parents[r]][0] | (1u << r);
        tree[r][2] = r ? tree[parents[r]][2] + 1 : 0;
        for (uint32_t j = 0; j < blocks; ++j)
            scores[r * blocks + j] = r == 0 ? 0.f : r % 2 ? float((j * 31 + r) % 7) : std::abs(std::sin(float(j + r)));
    }
    const auto values = b.constant("Scores", std::as_bytes(std::span(scores)));
    const auto nodes = b.constant("Tree", std::as_bytes(std::span(tree)));
    const auto pos = b.resource("Anchor", 4, Kind::input);
    const auto masks = b.resource("Selected", rows * words * 4, Kind::output);
    const auto tails = b.resource("Ancestors", rows * 4, Kind::output);
    b.kernel("qwen4_index_select_tree_masks", {rows, 1, 1}, 256,
             {b.read(values), b.read(pos), b.write(masks), b.read(nodes), b.write(tails)},
             {b.arg(5, std::array{blocks, words})});
    b.description.observables = {masks, tails};
    const std::array reads{gpu::MetalGraphRead{masks, 0, rows * words * 4}, gpu::MetalGraphRead{tails, 0, rows * 4}};
    auto plan = b.compile(device, std::move(b.description), 2u << 20);
    for (const uint32_t anchor : {2047u, 2051u, 2084u, 4095u, 8184u}) {
        std::array<uint32_t, rows * words> bits{};
        std::array<uint32_t, rows> visible{};
        for (uint32_t r = 0; r < rows; ++r) {
            const uint32_t end = anchor + tree[r][2] + 1;
            std::vector<uint32_t> order(end / 4);
            std::iota(order.begin(), order.end(), 0u);
            std::stable_sort(order.begin(), order.end(), [&](auto a, auto b) {
                return scores[r * blocks + a] > scores[r * blocks + b];
            });
            if (order.size() > 512) order.resize(512);
            if (end % 4) order.push_back(end / 4);
            for (auto j : order) bits[r * words + j / 32] |= 1u << (j % 32);
            for (uint32_t slot = 0; slot < rows; ++slot) {
                const auto j = (anchor + tree[slot][2]) / 4;
                if (bits[r * words + j / 32] & (1u << (j % 32))) visible[r] |= tree[r][0] & (1u << slot);
            }
        }
        const std::array inputs{gpu::MetalGraphInput{pos, 0, std::as_bytes(std::span(&anchor, 1))}};
        const auto result = take(plan.execute(plan.plan().key(), inputs, reads));
        require(!std::memcmp(result[0].data(), bits.data(), sizeof(bits)) &&
                    !std::memcmp(result[1].data(), visible.data(), sizeof(visible)),
                ErrorCode::numerical, "Tree index masks differ from stable top-512");
    }
}

void check_tiled_qsa_slot_commit(const std::filesystem::path& library, bool indexed) {
    using Kind = graph::ResourceKind;
    constexpr uint32_t width = 128, rows = 16, capacity = 24, first = 7;
    auto device = take(gpu::MetalMatvec::create(library, 4u << 20));
    gpu::detail::MetalTensorGraphBuilder builder;
    builder.description.key = {"tiled-qsa-slots", "bf16", "cpu-dispatch-v1", device.graph_device_generation(),
                               rows, capacity, graph::OutputMode::full_logits};
    std::array<uint16_t, capacity * width> initial_keys{}, initial_values{};
    for (size_t i = 0; i < initial_keys.size(); ++i) {
        initial_keys[i] = cpu::f32_to_bf16(float(i) / 128);
        initial_values[i] = cpu::f32_to_bf16(-float(i) / 128);
    }
    const auto keys = builder.resource("K/V keys", sizeof(initial_keys), Kind::output);
    const auto values = builder.resource("K/V values", sizeof(initial_values), Kind::output);
    builder.copy(builder.constant("Initial keys", std::as_bytes(std::span(initial_keys))), keys, sizeof(initial_keys));
    builder.copy(builder.constant("Initial values", std::as_bytes(std::span(initial_values))), values, sizeof(initial_values));
    const auto start = builder.constant("Start position", std::as_bytes(std::span(&first, 1)));
    const auto count = builder.resource("Accepted rows", 4, Kind::input);
    const auto path = builder.resource("Accepted slots", rows * 4, Kind::input);
    std::array<float, rows * width> projected{};
    std::array<uint16_t, rows * width> pooled{};
    for (size_t i = 0; i < projected.size(); ++i) {
        projected[i] = float(i) * 0.003f;
        pooled[i] = cpu::f32_to_bf16(-projected[i]);
    }
    std::array<uint16_t, capacity * width> pending{};
    std::array<uint16_t, capacity / 4 * width> blocks{};
    std::optional<gpu::detail::MetalTensorGraphBuilder::PooledIndexCommit> index;
    builder.description.observables = {keys, values};
    std::vector<gpu::MetalGraphRead> reads{{keys, 0, sizeof(initial_keys)}, {values, 0, sizeof(initial_values)}};
    if (indexed) {
        index.emplace(builder.constant("Projected", std::as_bytes(std::span(projected))),
                      builder.constant("Pooled", std::as_bytes(std::span(pooled))),
                      builder.resource("Pending", sizeof(pending), Kind::output),
                      builder.resource("Blocks", sizeof(blocks), Kind::output));
        builder.zero(index->pending);
        builder.zero(index->blocks);
        builder.description.observables.push_back(index->pending);
        builder.description.observables.push_back(index->blocks);
        reads.push_back({index->pending, 0, sizeof(pending)});
        reads.push_back({index->blocks, 0, sizeof(blocks)});
    }
    builder.commit_tiled_qsa_slots(keys, values, start, count, path, width, capacity, rows, index);
    auto plan = builder.compile(device, std::move(builder.description), 2u << 20);
    const std::array accepted_path{0u, 2u, 3u, 1u, 7u, 4u, 5u, 6u, 15u, 14u, 13u, 12u, 11u, 10u, 9u, 8u};
    for (const uint32_t kept : {1u, 3u, 4u, 6u, 8u, 9u, 15u, 16u}) {
        pending.fill(0);
        blocks.fill(0);
        auto wanted_keys = initial_keys, wanted_values = initial_values;
        for (uint32_t row = 0; row < kept; ++row) {
            const size_t src = (first + accepted_path[row]) * width, dst = (first + row) * width;
            const size_t local = accepted_path[row] * width;
            for (uint32_t d = 0; d < width; ++d) pending[dst + d] = cpu::f32_to_bf16(projected[local + d]);
            if ((first + row) % 4 == 3)
                std::copy_n(pooled.begin() + local, width, blocks.begin() + (first + row) / 4 * width);
            std::copy_n(initial_keys.begin() + src, width, wanted_keys.begin() + dst);
            std::copy_n(initial_values.begin() + src, width, wanted_values.begin() + dst);
        }
        const std::array inputs{gpu::MetalGraphInput{count, 0, std::as_bytes(std::span(&kept, 1))},
                                gpu::MetalGraphInput{path, 0, std::as_bytes(std::span(accepted_path))}};
        const auto result = take(plan.execute(plan.plan().key(), inputs, reads));
        if (indexed)
            require(!std::memcmp(result[2].data(), pending.data(), sizeof(pending)) &&
                        !std::memcmp(result[3].data(), blocks.data(), sizeof(blocks)),
                    ErrorCode::numerical, "Pooled index commit changed accepted rows or untouched suffix");
        require(std::memcmp(result[0].data(), wanted_keys.data(), sizeof(wanted_keys)) == 0 &&
                    std::memcmp(result[1].data(), wanted_values.data(), sizeof(wanted_values)) == 0,
                ErrorCode::numerical, "KV slot compaction changed a source row");
    }
}

void check_short_rounded_rms(const std::filesystem::path& library) {
    using Kind = graph::ResourceKind;
    constexpr uint32_t rows = 8, width = 2048, stride = width + 3;
    auto device = take(gpu::MetalMatvec::create(library, 8u << 20));
    gpu::detail::MetalTensorGraphBuilder b;
    b.description.key = {"short-rms", "bf16", "test", device.graph_device_generation(),
                         rows, 1, graph::OutputMode::full_logits};
    std::vector<float> input(rows * stride);
    std::vector<uint16_t> gain(width);
    for (size_t i = stride; i < input.size(); ++i) input[i] = float(int(i * 31 % 127) - 63) / 19.f;
    for (size_t i = 0; i < gain.size(); ++i) gain[i] = cpu::f32_to_bf16(float(i % 53) / 71.f);
    const auto x = b.constant("Input", std::as_bytes(std::span(input)));
    const auto g = b.constant("Gain", std::as_bytes(std::span(gain)));
    const auto fast = b.floats(rows * width, "Short RMS", Kind::output);
    const auto ref = b.floats(rows * width, "Generic RMS", Kind::output);
    const auto packed = b.resource("Packed", rows * width * 2, Kind::output);
    b.bf16_rms(x, g, fast, rows, width, stride, 0, false, {}, 1, DType::f32, {}, true);
    b.bf16_rms(x, g, ref, rows, width, stride, 0, false, {}, 1, DType::f32, packed, true);
    b.description.observables = {fast, ref, packed};
    const std::array reads{gpu::MetalGraphRead{fast, 0, rows * width * sizeof(float)},
                           gpu::MetalGraphRead{ref, 0, rows * width * sizeof(float)}};
    auto plan = b.compile(device, std::move(b.description), 4u << 20);
    const auto result = take(plan.execute(plan.plan().key(), {}, reads));
    require(result[0] == result[1], ErrorCode::numerical, "Short RMS changed BF16 rounding");
}

void check_rms_table16(const std::filesystem::path& library) {
    using Kind = graph::ResourceKind;
    constexpr uint32_t rows = 8, width = 2048;
    auto device = take(gpu::MetalMatvec::create(library, 8u << 20));
    gpu::detail::MetalTensorGraphBuilder b;
    b.description.key = {"rms-table16", "bf16", "test", device.graph_device_generation(),
                         rows, 1, graph::OutputMode::full_logits};
    std::vector<float> input(rows * width);
    std::vector<uint16_t> gain(width);
    for (size_t i = width; i < input.size(); ++i) input[i] = float(int(i * 31 % 127) - 63) / 19.f;
    for (size_t i = 0; i < gain.size(); ++i) gain[i] = cpu::f32_to_bf16(float(i % 53) / 71.f);
    const auto x = b.constant("Input", std::as_bytes(std::span(input)));
    const auto g = b.constant("Gain", std::as_bytes(std::span(gain)));
    const auto ref = b.floats(rows * width, "Reference RMS", Kind::output);
    const auto out = b.floats(rows * width, "Fused RMS", Kind::output);
    b.bf16_rms(x, g, ref, rows, width, width, 0, false, {}, 1, DType::f32, {}, true);
    const auto expected = b.tiled_register_prepare_f32(b.read(ref), rows, width);
    const auto actual = b.rms_table16_2048(x, g, out);
    std::vector<gpu::MetalGraphRead> reads;
    for (auto id : {ref, expected.table, expected.sums, out, actual.table, actual.sums}) {
        b.description.resources[id].kind = Kind::output;
        b.description.observables.push_back(id);
        reads.push_back({id, 0, b.description.resources[id].bytes});
    }
    auto plan = b.compile(device, std::move(b.description), 4u << 20);
    const auto result = take(plan.execute(plan.plan().key(), {}, reads));
    require(result[0] == result[3], ErrorCode::numerical, "Fused RMS changed rounded values");
    require(result[1] == result[4], ErrorCode::numerical, "Fused RMS changed Table16 values");
    require(result[2] == result[5], ErrorCode::numerical, "Fused RMS changed Table16 sums");
}

void check_packed_stream_injection(const std::filesystem::path& library) {
    using Kind = graph::ResourceKind;
    using Builder = gpu::detail::MetalTensorGraphBuilder;
    constexpr uint32_t tokens = 8, width = 2048, row = width * 4;
    auto device = take(gpu::MetalMatvec::create(library, 16u << 20));
    std::vector<uint8_t> codes(row * 4);
    for (size_t i = 0; i < codes.size(); ++i) codes[i] = uint8_t(i * 19 + i / 64);
    Fixture fixture;
    const auto weights = fixture.affine_weights(4, row, 1, 8, 64, codes);
    std::vector<float> residual(tokens * row), factors(tokens * 4);
    std::vector<uint16_t> gain(row), branch(tokens * width);
    for (size_t i = 0; i < residual.size(); ++i) residual[i] = float(int(i * 19 % 97) - 48) / 31.f;
    for (size_t i = 0; i < factors.size(); ++i) factors[i] = float(int(i % 11) - 5) / 7.f;
    for (size_t i = 0; i < gain.size(); ++i) gain[i] = cpu::f32_to_bf16(float(i % 53) / 71.f);
    for (size_t i = 0; i < branch.size(); ++i) branch[i] = cpu::f32_to_bf16(float(int(i % 43) - 21) / 17.f);

    for (bool precomputed : {false, true}) {
        Builder b;
        b.description.key = {"stream-inject", "bf16", "test", device.graph_device_generation(),
                             tokens, 1, graph::OutputMode::full_logits};
        const auto w = b.weight("Injection", weights);
        const auto x = b.constant("Residual", std::as_bytes(std::span(residual)));
        const auto g = b.constant("Gain", std::as_bytes(std::span(gain)));
        const std::array inputs{b.constant("Branch", std::as_bytes(std::span(branch))),
                                b.constant("Factors", std::as_bytes(std::span(factors)))};
        const auto status = b.resource("Status", 4, Kind::state);
        b.zero(status);
        b.description.statuses.push_back({status, 0, "Invalid stream injection"});
        std::vector<gpu::MetalGraphRead> reads;
        for (bool packed_only : {false, true}) {
            const auto state = b.floats(tokens * row, "Updated residual", Kind::output);
            b.copy(x, state, tokens * row * sizeof(float));
            const auto packed = b.resource("Normalized BF16", tokens * row * 2, Kind::output);
            std::optional<graph::ResourceId> normalized;
            if (!packed_only) normalized = b.floats(tokens * row);
            const auto dots = b.stream_rms_bf16_affine_q8_injection(
                device, state, g, normalized, packed, w, b.update(status), width, tokens,
                inputs, true, !precomputed, precomputed);
            b.description.resources[dots].kind = Kind::output;
            for (auto id : {state, packed, dots}) {
                b.description.observables.push_back(id);
                reads.push_back({id, 0, b.description.resources[id].bytes});
            }
        }
        auto plan = b.compile(device, std::move(b.description), 4u << 20);
        const auto result = take(plan.execute(plan.plan().key(), {}, reads));
        for (size_t i = 0; i < 3; ++i)
            require(result[i] == result[i + 3], ErrorCode::numerical, "Packed stream injection changed output bits");
    }
}

void check_expanded_affine_fp32(const std::filesystem::path& library) {
    using Kind = graph::ResourceKind;
    using Builder = gpu::detail::MetalTensorGraphBuilder;
    auto device = take(gpu::MetalMatvec::create(library, 8u << 20));
    for (const uint32_t columns : {2048u, 8192u}) {
        const uint32_t rows = columns == 2048 ? 1 : 4;
        constexpr uint32_t tokens = 4;
        std::vector<uint8_t> codes(uint64_t{rows} * columns);
        for (size_t i = 0; i < codes.size(); ++i) codes[i] = uint8_t(i * 37 + i / 64);
        Fixture fixture;
        const auto weight = fixture.affine_weights(rows, columns, 1, 8, 64, codes);
        Builder builder;
        builder.description.key = {"expanded-affine", "fp32-image", "test", device.graph_device_generation(),
                                   tokens, 1, graph::OutputMode::full_logits};
        const auto w = builder.weight("gate", weight);
        const auto expanded = builder.affine_q8_fp32_image(device, w, rows, columns);
        require(expanded == builder.affine_q8_fp32_image(device, w, rows, columns),
                ErrorCode::numerical, "Affine FP32 expansion cache was not reused");
        std::vector<uint16_t> input(uint64_t{tokens} * columns);
        for (size_t i = 0; i < input.size(); ++i)
            input[i] = cpu::f32_to_bf16(float(int(i * 13 % 83) - 41) / 32.f);
        const auto x = builder.resource("BF16 activations", input.size() * 2, Kind::input);
        const auto status = builder.resource("Status", 4, Kind::state);
        builder.zero(status);
        builder.description.statuses.push_back({status, 0, "Nonfinite FP32 gate"});
        const auto old = builder.affine_q8_dot_rows_fp32(w, x, builder.update(status), rows, columns, tokens, true);
        const auto cached = builder.expanded_affine_q8_dot_rows_fp32(device, w, x, builder.update(status),
                                                                    rows, columns, tokens);
        builder.description.resources[old].kind = Kind::output;
        builder.description.resources[cached].kind = Kind::output;
        const auto image = builder.resource("Expanded FP32 image readback", uint64_t{rows} * columns * 4, Kind::output);
        builder.copy(expanded, image, uint64_t{rows} * columns * 4);
        builder.description.observables = {old, cached, image};
        const std::array outputs{gpu::MetalGraphRead{old, 0, uint64_t{rows} * tokens * 4},
                                gpu::MetalGraphRead{cached, 0, uint64_t{rows} * tokens * 4},
                                gpu::MetalGraphRead{image, 0, uint64_t{rows} * columns * 4}};
        auto graph = builder.compile(device, std::move(builder.description), 1u << 20);
        const std::array inputs{gpu::MetalGraphInput{x, 0, std::as_bytes(std::span(input))}};
        const auto result = take(graph.execute(graph.plan().key(), inputs, outputs));
        require(result[0] == result[1], ErrorCode::numerical,
                "Expanded FP32 weights changed the shared gate/injection reduction");
        std::vector<float> expected(codes.size());
        for (size_t i = 0; i < expected.size(); ++i) {
            const auto group = i / 64;
            expected[i] = std::fma(float(codes[i]), .25f * float(group % 3 + 1), -2.f + .5f * float(group % 5));
        }
        require(std::ranges::equal(result[2], std::as_bytes(std::span(expected))), ErrorCode::numerical,
                "Expanded affine FP32 image changed decoded weight values");
        require(take(graph.execute(graph.plan().key(), inputs, outputs)) == result, ErrorCode::numerical,
                "Expanded affine image changed during replay");
    }
}

void check_int8_kv(const std::filesystem::path& library) {
    using Kind = graph::ResourceKind;
    using Builder = gpu::detail::MetalTensorGraphBuilder;
    constexpr uint32_t heads = 4, kv_heads = 2, width = 256, capacity = 19, tokens = 3;
    constexpr size_t elements = heads * width, entry_count = capacity * kv_heads;
    constexpr size_t cache_elements = entry_count * width, output_bytes = elements * sizeof(float);
    auto device = take(gpu::MetalMatvec::create(library, 8u << 20));
    Builder builder;
    builder.description.key = {"int8-kv", "per-head", "test", device.graph_device_generation(),
                               tokens, 1, graph::OutputMode::full_logits};
    std::vector<gpu::MetalGraphInput> inputs;
    const auto bind = [&](auto bytes) {
        const auto id = builder.resource("Attention input", bytes.size(), Kind::input);
        inputs.push_back({id, 0, bytes});
        return id;
    };
    std::array<float, cache_elements> key_input{}, value_input{};
    std::array<uint16_t, cache_elements> key_reference{}, value_reference{};
    auto fill = [](auto& input, auto& reference, uint32_t offset) {
        for (size_t i = 0; i < input.size(); ++i) {
            const auto entry = i / width;
            const float scale = entry == offset ? 0.f : float((entry + offset) % 5 + 1) / 256.f;
            const int code = int((i % width + offset) % 255) - 127;
            input[i] = float(code) * scale;
            reference[i] = cpu::f32_to_f16(input[i]);
        }
    };
    fill(key_input, key_reference, 0);
    fill(value_input, value_reference, 1);
    const auto k = builder.resource("INT8 Keys", cache_elements, Kind::state);
    const auto v = builder.resource("INT8 Values", cache_elements, Kind::state);
    const Builder::Int8KvScales scales{builder.floats(entry_count, "Key scales", Kind::state),
                                      builder.floats(entry_count, "Value scales", Kind::state)};
    const auto k_ref = bind(std::as_bytes(std::span(key_reference)));
    const auto v_ref = bind(std::as_bytes(std::span(value_reference)));
    const auto status = builder.resource("Status", sizeof(uint32_t), Kind::state);
    builder.zero(status);
    builder.description.statuses.push_back({status, 0, "Invalid INT8 KV append"});
    constexpr uint32_t split = capacity - tokens;
    constexpr std::array batches{std::pair{0u, split}, std::pair{split, tokens}};
    for (const auto& [position, count] : batches) {
        const size_t begin = position * kv_heads * width, length = count * kv_heads * width;
        const auto input_k = bind(std::as_bytes(std::span(key_input).subspan(begin, length)));
        const auto input_v = bind(std::as_bytes(std::span(value_input).subspan(begin, length)));
        const auto start = bind(std::as_bytes(std::span(&position, 1)));
        builder.append_int8_kv(input_k, input_v, start, k, v, scales, builder.update(status),
                               count, kv_heads, width, capacity, false);
    }
    std::array<float, elements * tokens> queries{};
    for (size_t i = 0; i < queries.size(); ++i) {
        queries[i] = float(int(i % 17) - 8) / 16.f;
    }
    const auto packed_query = bind(std::as_bytes(std::span(queries)));
    const auto start = bind(std::as_bytes(std::span(&split, 1)));
    const auto tiled = builder.floats(queries.size(), "Ordered INT8 SDPA", Kind::output);
    const auto tiled_ref = builder.floats(queries.size(), "Ordered FP16 SDPA", Kind::output);
    const gpu::detail::CausalSdpaShape shape{tokens, heads, kv_heads, width, capacity, 1.f / 16};
    constexpr auto math = gpu::detail::CausalSdpaMath::ordered_bf16_probabilities;
    builder.causal_sdpa(packed_query, k, v, start, tiled, builder.update(status), shape, math, scales);
    builder.causal_sdpa(packed_query, k_ref, v_ref, start, tiled_ref, builder.update(status), shape, math);
    constexpr std::array indices{3u, 18u, 0u, 9u};
    std::array<uint32_t, capacity + 1> history{};
    std::ranges::copy(indices, history.begin());
    const auto indexed = bind(std::as_bytes(std::span(history)));
    const auto query = bind(std::as_bytes(std::span(queries).first(elements)));
    const auto vector = builder.floats(elements, "Indexed INT8 GQA", Kind::output);
    const auto vector_ref = builder.floats(elements, "Indexed FP16 GQA", Kind::output);
    const std::array rows{Builder::VectorGqaRow{query, indexed, vector, {}}};
    const std::array reference_rows{Builder::VectorGqaRow{query, indexed, vector_ref, {}}};
    builder.vector_gqa(k, v, rows, heads, kv_heads, width, capacity, true, false, scales);
    builder.vector_gqa_f16(k_ref, v_ref, reference_rows, heads, kv_heads, width, capacity, true);
    builder.description.observables = {tiled, tiled_ref, vector, vector_ref};
    auto graph = builder.compile(device, std::move(builder.description), 1u << 20);
    const std::array outputs{gpu::MetalGraphRead{tiled, 0, sizeof(queries)},
                             gpu::MetalGraphRead{tiled_ref, 0, sizeof(queries)},
                             gpu::MetalGraphRead{vector, 0, output_bytes},
                             gpu::MetalGraphRead{vector_ref, 0, output_bytes}};
    const auto observed = take(graph.execute(graph.plan().key(), inputs, outputs));
    require(observed[0] == observed[1], ErrorCode::numerical, "INT8 KV changed exact BF16 tile inputs");
    std::array<float, elements> actual{}, expected{};
    std::memcpy(actual.data(), observed[2].data(), output_bytes);
    std::memcpy(expected.data(), observed[3].data(), output_bytes);
    for (size_t i = 0; i < elements; ++i) {
        require(std::abs(actual[i] - expected[i]) < 2e-6f, ErrorCode::numerical,
                "Indexed INT8 GQA did not recover exactly representable KV");
    }
}

void check_int8_kv_commit(const std::filesystem::path& library) {
    using Kind = graph::ResourceKind;
    using Builder = gpu::detail::MetalTensorGraphBuilder;
    constexpr uint32_t rows = 4, heads = 2, width = 256, capacity = 9, first = 3;
    constexpr uint32_t columns = heads * width;
    auto device = take(gpu::MetalMatvec::create(library, 4u << 20));
    Builder builder;
    builder.description.key = {"int8-kv-commit", "accepted-tree", "cpu-dispatch-v1",
                               device.graph_device_generation(), rows, capacity, graph::OutputMode::full_logits};
    std::array<uint16_t, rows * columns> source{};
    for (size_t i = 0; i < source.size(); ++i) {
        const auto entry = i / width;
        const float scale = entry ? float(1u << (entry % 5)) / 128.f : 0.f;
        source[i] = cpu::f32_to_bf16(float(int(i % width % 255) - 127) * scale);
    }
    const auto input = builder.constant("Tentative BF16 KV", std::as_bytes(std::span(source)));
    const auto position = builder.constant("First KV position", std::as_bytes(std::span(&first, 1)));
    const auto count = builder.resource("Accepted count", 4, Kind::input);
    constexpr std::array path{0u, 2u, 3u, 1u};
    const auto selected = builder.constant("Accepted tree rows", std::as_bytes(std::span(path)));
    const auto keys = builder.resource("INT8 keys", capacity * columns, Kind::output);
    const auto values = builder.resource("INT8 values", capacity * columns, Kind::output);
    const Builder::Int8KvScales scales{builder.floats(capacity * heads, "Key scales", Kind::output),
                                       builder.floats(capacity * heads, "Value scales", Kind::output)};
    const auto status = builder.resource("Status", 4, Kind::state);
    for (const auto id : {keys, values, scales.keys, scales.values, status}) builder.zero(id);
    builder.description.statuses.push_back({status, 0, "INT8 accepted KV commit"});
    builder.commit_int8_kv_bf16({input, input, position, rows}, keys, values, scales,
                               builder.update(status), width, heads, capacity, count, selected);
    builder.description.observables = {keys, values, scales.keys, scales.values};
    auto graph = builder.compile(device, std::move(builder.description), 1u << 20);
    const std::array reads{gpu::MetalGraphRead{keys, 0, capacity * columns},
                           gpu::MetalGraphRead{values, 0, capacity * columns},
                           gpu::MetalGraphRead{scales.keys, 0, capacity * heads * sizeof(float)},
                           gpu::MetalGraphRead{scales.values, 0, capacity * heads * sizeof(float)}};
    for (const uint32_t accepted : {0u, 2u, 4u, 1u}) {
        const std::array inputs{gpu::MetalGraphInput{count, 0, std::as_bytes(std::span(&accepted, 1))}};
        const auto result = take(graph.execute(graph.plan().key(), inputs, reads));
        std::array<int8_t, capacity * columns> expected{};
        std::array<float, capacity * heads> expected_scales{};
        for (uint32_t row = 0; row < accepted; ++row) {
            for (uint32_t head = 0; head < heads; ++head) {
                const auto entry = path[row] * heads + head;
                expected_scales[(first + row) * heads + head] = entry ? float(1u << (entry % 5)) / 128.f : 0.f;
                for (uint32_t d = 0; d < width; ++d) {
                    expected[(first + row) * columns + head * width + d] =
                        entry ? int8_t(int(d % 255) - 127) : int8_t{0};
                }
            }
        }
        require(result[0] == result[1] && result[2] == result[3] &&
                    std::memcmp(result[0].data(), expected.data(), sizeof(expected)) == 0 &&
                    std::memcmp(result[2].data(), expected_scales.data(), sizeof(expected_scales)) == 0,
                ErrorCode::numerical, "INT8 KV acceptance changed codes, scales or unaccepted rows");
    }
}

void check_convolution(const std::filesystem::path& library) {
    tensor::Graph graph;
    const auto input = [&](auto shape) {
        return take(graph.input(take(tensor::Layout::contiguous(DType::f32, shape))));
    };
    const auto signal = input(std::array<uint64_t, 2>{3, 2});
    const auto weight = input(std::array<uint64_t, 2>{2, 4});
    const auto history = input(std::array<uint64_t, 2>{2, 3});
    const auto bf16 = take(graph.input(take(tensor::Layout::contiguous(DType::bf16, std::array<uint64_t, 2>{2, 4}))));
    const auto native = take(graph.causal_conv1d(signal, bf16, history));
    const auto separate = take(graph.causal_conv1d(signal, weight, history));
    const auto fused = take(graph.causal_conv1d(signal, weight, history, tensor::CausalConvMath::qwen_silu));
    for (const auto tensor : {separate.values, separate.next_history, fused.values, fused.next_history, native.values, native.next_history}) {
        take(graph.output(tensor));
    }
    constexpr std::array sample{4.f, 8.f, 5.f, 10.f, 6.f, 12.f};
    constexpr std::array taps{1.f, 2.f, 3.f, 4.f, -1.f, 0.f, 1.f, 0.f};
    constexpr std::array prior{1.f, 2.f, 3.f, 2.f, 4.f, 6.f};
    constexpr std::array expected{30.f, 4.f, 40.f, 4.f, 50.f, 4.f};
    constexpr std::array next{4.f, 5.f, 6.f, 8.f, 10.f, 12.f};
    std::array<uint16_t, 8> bf16_taps;
    std::ranges::transform(taps, bf16_taps.begin(), [](float x) { return uint16_t(std::bit_cast<uint32_t>(x) >> 16); });
    const std::array<std::span<const std::byte>, 4> data{
        std::as_bytes(std::span(sample)), std::as_bytes(std::span(taps)), std::as_bytes(std::span(prior)),
        std::as_bytes(std::span(bf16_taps))};
    auto device = take(gpu::MetalTensorDevice::create(library, 8u << 20));
    auto direct = take(device.compile(graph, {1u << 16}));
    const auto output = take(direct.execute(data));
    check(output[0], expected);
    check(output[1], next);
    check(output[3], next);
    check(output[4], expected);
    check(output[5], next);
    std::array<float, expected.size()> active;
    require(output[2].size() == sizeof(active), ErrorCode::bounds, "Fused convolution output shape");
    std::memcpy(active.data(), output[2].data(), sizeof(active));
    for (size_t i = 0; i < active.size(); ++i) {
        const double reference = expected[i] / (1. + std::exp(-double(expected[i])));
        require(std::abs(active[i] - reference) < 2e-6, ErrorCode::numerical, "Qwen convolution SiLU numerical result");
    }
}

void check_rms_profiles(const std::filesystem::path& library) {
    constexpr uint64_t width = 17;
    constexpr float epsilon = 1e-6f;
    tensor::Graph graph;
    const auto input = take(graph.input(take(tensor::Layout::contiguous(DType::f32, std::array{uint64_t{2}, width}))));
    const auto gain = take(graph.input(take(tensor::Layout::contiguous(DType::f32, std::array{width}))));
    constexpr std::array profiles{std::pair{tensor::RmsMath::sequential_f32, cpu::RmsReduction::f32},
                                  std::pair{tensor::RmsMath::arm_cascade_f32, cpu::RmsReduction::arm_cascade_f32},
                                  std::pair{tensor::RmsMath::f64_sum, cpu::RmsReduction::f64_sum}};
    for (const auto& [math, reduction] : profiles) {
        (void)reduction;
        take(graph.output(take(graph.rms_norm(input, gain, {epsilon, math, tensor::RmsGain::centered}))));
    }
    std::array<float, 2 * width> signal;
    std::array<float, width> gains;
    for (size_t i = 0; i < signal.size(); ++i) {
        signal[i] = std::ldexp(float(int(i % 13) - 6), int(i % 9) - 8);
    }
    for (size_t i = 0; i < gains.size(); ++i) {
        gains[i] = float(int(i % 9) - 4) / 8.f;
    }
    auto device = take(gpu::MetalTensorDevice::create(library, 8u << 20));
    auto plan = take(device.compile(graph, {1u << 16}));
    const std::array<std::span<const std::byte>, 2> bindings{std::as_bytes(std::span(signal)),
                                                             std::as_bytes(std::span(gains))};
    const auto actual = take(plan.execute(bindings));
    for (size_t i = 0; i < profiles.size(); ++i) {
        std::vector<float> expected;
        for (size_t row = 0; row < 2; ++row) {
            const auto x = std::span(signal).subspan(row * width, width);
            const auto norm = take(cpu::rms_norm(x, gains, epsilon, cpu::Gain::centered, profiles[i].second));
            expected.insert(expected.end(), norm.begin(), norm.end());
        }
        require(std::ranges::equal(actual[i], std::as_bytes(std::span(expected))),
                ErrorCode::numerical,
                "IEEE tensor RMS arithmetic differs from CPU");
    }

    tensor::Graph grouped;
    constexpr std::array<uint64_t, 2> dims{2, 128};
    const auto x = take(grouped.input(take(tensor::Layout::contiguous(DType::f32, dims))));
    const auto w = take(grouped.input(take(tensor::Layout::contiguous(DType::f32, std::array<uint64_t, 1>{128}))));
    take(grouped.output(take(grouped.rms_norm(x, w, {3.f, tensor::RmsMath::grouped_bf16, tensor::RmsGain::centered}))));
    for (const uint64_t qwen_width : {256, 2048}) {
        tensor::Graph qwen;
        const std::array<uint64_t, 2> qwen_shape{2, qwen_width};
        const auto qwen_x = take(qwen.input(take(tensor::Layout::contiguous(DType::f32, qwen_shape))));
        const auto qwen_w = take(qwen.input(
            take(tensor::Layout::contiguous(DType::f32, std::array{qwen_width}))));
        take(qwen.output(take(qwen.rms_norm(qwen_x, qwen_w, {3.f, tensor::RmsMath::qwen_compensated}))));
        std::vector<float> samples(2 * qwen_width, 1.f), gain(qwen_width), expected(2 * qwen_width);
        double squares = 0;
        for (size_t i = 0; i < qwen_width; ++i) {
            gain[i] = 1.f + float(i % 7) / 16.f;
            const auto value = float(static_cast<int>(i % 17) - 8) / 16.f;
            samples[qwen_width + i] = value;
            squares += double(value) * value;
        }
        const double norm = std::sqrt(squares / double(qwen_width) + 3.0);
        for (size_t i = 0; i < qwen_width; ++i) {
            expected[i] = 0.5f * gain[i];
            expected[qwen_width + i] = float(double(samples[qwen_width + i]) * gain[i] / norm);
        }
        const std::array args{std::as_bytes(std::span<const float>(samples)),
                              std::as_bytes(std::span<const float>(gain))};
        auto qwen_plan = take(device.compile(qwen, {1u << 16}));
        const auto qwen_output = take(qwen_plan.execute(args));
        require(std::ranges::equal(qwen_output[0], std::as_bytes(std::span(expected))),
                ErrorCode::numerical,
                "Qwen compensated RMS differs from the FP64 oracle");
    }
    std::array<float, 256> ones;
    std::array<float, 128> twos;
    std::array<float, 256> scaled;
    ones.fill(1.f);
    twos.fill(2.f);
    scaled.fill(1.5f);
    const std::array<std::span<const std::byte>, 2> grouped_bindings{std::as_bytes(std::span(ones)),
                                                                  std::as_bytes(std::span(twos))};
    auto grouped_plan = take(device.compile(grouped, {1u << 16}));
    check(take(grouped_plan.execute(grouped_bindings))[0], scaled);
}

void check_gdn_gates(const std::filesystem::path& library) {
    tensor::Graph graph;
    const auto input = [&](auto shape) {
        return take(graph.input(take(tensor::Layout::contiguous(DType::f32, shape))));
    };
    constexpr std::array<uint64_t, 2> shape{2, 3};
    constexpr std::array<uint64_t, 1> heads{3};
    const auto alpha = input(shape);
    const auto logits = input(shape);
    const auto bias = input(heads);
    const auto a = input(heads);
    using enum tensor::GdnGateMath;
    const std::array profiles{std::pair{stable, tensor::DecayStorage::f32},
                              std::pair{arm_reference, tensor::DecayStorage::f32},
                              std::pair{qwen_reference, tensor::DecayStorage::f32},
                              std::pair{qwen_reference, tensor::DecayStorage::compensated_f32}
    };
    for (const auto& [math, storage] : profiles) {
        const auto out = take(graph.gdn_gates({alpha, logits, bias, a, math, storage}));
        for (const auto output : {out.log_decay, out.beta, out.decay}) {
            take(graph.output(output));
        }
    }
    constexpr std::array inputs{24.f, 24.f, 24.f, 28.f, 28.f, 28.f};
    constexpr std::array<float, 6> zeros{};
    constexpr std::array offsets{0.f, 2.f, -2.f};
    constexpr std::array negative{-0.25f, -0.125f, -0.5f};
    constexpr std::array logs{-6.f, -3.25f, -11.f, -7.f, -3.75f, -13.f};
    constexpr std::array beta{.5f, .5f, .5f, .5f, .5f, .5f};
    std::array<std::span<const std::byte>, 4> values{std::as_bytes(std::span(inputs)),
                                                     std::as_bytes(std::span(zeros)),
                                                     std::as_bytes(std::span(offsets)),
                                                     std::as_bytes(std::span(negative))};
    auto device = take(gpu::MetalTensorDevice::create(library, 8u << 20));
    auto plan = take(device.compile(graph, {1u << 16}));
    const auto output = take(plan.execute(values));
    for (size_t p = 0; p < profiles.size(); ++p) {
        check(output[3 * p], logs);
        check(output[3 * p + 1], beta);
        const size_t stride = profiles[p].second == tensor::DecayStorage::compensated_f32 ? 2 : 1;
        std::array<float, 12> decay{};
        const auto& bytes = output[3 * p + 2];
        require(bytes.size() == logs.size() * stride * sizeof(float), ErrorCode::bounds, "GDN gate decay bytes");
        std::memcpy(decay.data(), bytes.data(), bytes.size());
        for (size_t i = 0; i < logs.size(); ++i) {
            const double reference = std::exp(double(logs[i]));
            const double actual = double(decay[i * stride]) + (stride == 2 ? decay[2 * i + 1] : 0.f);
            require(std::abs(actual - reference) < reference * 3e-6, ErrorCode::numerical, "GDN gates decay");
        }
    }
    auto with_zero_alpha = inputs;
    with_zero_alpha[0] = 0.f;
    values[0] = std::as_bytes(std::span(with_zero_alpha));
    const auto log_output = take(plan.execute(values));
    auto arm_logs = logs;
    arm_logs[0] = -0x1.62e43p-3f; // -0.25 * log(2)
    check(log_output[3], arm_logs);

    constexpr std::array<float, 3> invalid_a{0.f, -0.125f, -0.5f};
    values[3] = std::as_bytes(std::span(invalid_a));
    const auto invalid = plan.execute(values);
    require(!invalid && invalid.error().code == ErrorCode::numerical, ErrorCode::numerical, "GDN invalid A rejected");
}

void check_gdn_norm(const std::filesystem::path& library) {
    using enum tensor::GdnNormMath;
    constexpr std::array modes{sequential_f32, f64_sum, qwen_reference};
    tensor::Graph graph;
    const auto mixed =
        take(graph.input(take(tensor::Layout::contiguous(DType::f32, std::array<uint64_t, 3>{2, 3, 128}))));
    for (const auto math : modes) {
        const auto qkv = take(graph.gdn_qkv_norm(mixed, {1, 1, 3.f, math}));
        for (const auto id : {qkv.query, qkv.key, qkv.value}) {
            take(graph.output(id));
        }
    }
    std::array<float, 6 * 128> data{};
    std::array<float, 2 * 128> query{}, key{}, value{};
    for (size_t t = 0; t < 2; ++t) {
        const float sign = t ? -1.f : 1.f;
        data[(3 * t) * 128] = sign;
        data[(3 * t + 1) * 128 + 7] = -sign;
        std::fill_n(data.begin() + (3 * t + 2) * 128, 128, 2.f * sign);
        query[t * 128] = 0.5f * sign;
        key[t * 128 + 7] = -0.5f * sign;
        std::fill_n(value.begin() + t * 128, 128, 2.f * sign);
    }
    const std::array inputs{std::as_bytes(std::span<const float>(data))};
    auto device = take(gpu::MetalTensorDevice::create(library, 8u << 20));
    auto direct = take(device.compile(graph, {1u << 16}));
    const auto output = take(direct.execute(inputs));
    for (size_t mode = 0; mode < modes.size(); ++mode) {
        for (const auto& [index, reference] : {std::pair{3 * mode, &query}, std::pair{3 * mode + 1, &key}}) {
            std::array<float, 2 * 128> actual{};
            require(output[index].size() == sizeof(actual), ErrorCode::bounds, "GDN Q/K bytes");
            std::memcpy(actual.data(), output[index].data(), sizeof(actual));
            for (size_t i = 0; i < actual.size(); ++i) {
                require(std::abs(actual[i] - (*reference)[i]) <= 0x1p-23f, ErrorCode::numerical, "GDN Q/K values");
            }
        }
        check(output[3 * mode + 2], value);
    }
}

void check_delta(const std::filesystem::path& library) {
    tensor::Graph graph;
    const auto input = [&](const auto& shape) {
        return take(graph.input(take(tensor::Layout::contiguous(DType::f32, shape))));
    };
    const auto q = input(std::array<uint64_t, 3>{2, 1, 128});
    const auto v = input(std::array<uint64_t, 3>{2, 1, 128});
    const auto gate = input(std::array<uint64_t, 2>{2, 1});
    const auto initial = input(std::array<uint64_t, 3>{1, 128, 128});
    const auto delta = take(graph.gated_delta({q, q, v, gate, gate, initial}));
    require(graph.output(delta.values).has_value() && graph.output(delta.next_state).has_value(),
            ErrorCode::invalid_argument,
            "Mark gated delta outputs");
    const auto first_head = [&](tensor::TensorId id) {
        return take(graph.view(id, std::array<uint64_t, 3>{0, 0, 0}, std::array<uint64_t, 3>{1, 1, 128}));
    };
    const auto first_q = first_head(q);
    const auto first_v = first_head(v);
    const auto first_gate = take(graph.view(gate, std::array<uint64_t, 2>{0, 0}, std::array<uint64_t, 2>{1, 1}));
    for (auto math : {tensor::GatedDeltaMath::qwen_reference, tensor::GatedDeltaMath::qwen_reference_vector}) {
        const auto one = take(graph.gated_delta(
            {first_q, first_q, first_v, first_gate, first_gate, initial, tensor::DecayStorage::f32, math}));
        take(graph.output(one.values));
        take(graph.output(one.next_state));
    }
    const auto sequence = take(graph.gated_delta(
        {q, q, v, gate, gate, initial, tensor::DecayStorage::f32, tensor::GatedDeltaMath::qwen_reference}));
    take(graph.output(sequence.values));
    take(graph.output(sequence.next_state));
    auto device = take(gpu::MetalTensorDevice::create(library, 8u << 20));
    auto plan = take(device.compile(graph, {1u << 20}));
    std::array<float, 256> activations{}, values{}, expected{};
    activations[0] = activations[128] = 1.f;
    values[0] = 2.f;
    values[128] = 4.f;
    const std::array ones{1.f, 1.f};
    const std::array<float, 128 * 128> state{};
    const std::array<std::span<const std::byte>, 4> bindings{std::as_bytes(std::span(activations)),
                                                             std::as_bytes(std::span(values)),
                                                             std::as_bytes(std::span(ones)),
                                                             std::as_bytes(std::span(state))};
    const auto result = take(plan.execute(bindings));
    constexpr float scale = std::bit_cast<float>(0x3db504f3u);
    expected[0] = 2.f * scale;
    expected[128] = 4.f * scale;
    auto final_state = state;
    final_state[0] = 4.f;
    check(result[0], expected);
    check(result[1], final_state);
    check(result[6], expected);
    check(result[7], final_state);
    std::array<float, 128> first{};
    first[0] = 2.f * scale;
    final_state[0] = 2.f;
    check(result[2], first);
    check(result[3], final_state);
    check(result[4], first);
    check(result[5], final_state);
}

void check_fused_gdn_pair(const std::filesystem::path& library) {
    using Kind = graph::ResourceKind;
    using Builder = gpu::detail::MetalTensorGraphBuilder;
    constexpr uint32_t query_heads = 16, value_heads = 32, dim = 128;
    constexpr uint32_t query_width = query_heads * dim, value_width = value_heads * dim;
    constexpr uint32_t channels = 2 * query_width + value_width, history_size = 3 * channels;
    constexpr uint32_t memory_size = value_width * dim;
    const Fixture conv_file, dt_file, decay_file, norm_file;
    const auto sample = [](size_t i, unsigned salt) { return float(int((i * 13 + salt * 17) % 31) - 15) / 128.f; };
    const auto make_bf16 = [&](const Fixture& fixture, uint32_t count, unsigned salt) {
        std::vector<uint16_t> data(count);
        for (size_t i = 0; i < data.size(); ++i) {
            data[i] = cpu::f32_to_bf16(sample(i, salt));
        }
        return fixture.unaligned_bf16_experts(data, {count});
    };
    const auto conv_w = make_bf16(conv_file, channels * 4, 1);
    const auto dt_w = make_bf16(dt_file, value_heads, 2);
    const auto decay_w = make_bf16(decay_file, value_heads, 3);
    const auto norm_w = make_bf16(norm_file, dim, 4);
    auto device = take(gpu::MetalMatvec::create(library, 64u << 20));
    Builder builder;
    builder.description.key = {"gdn-pair-f32", "fp32", "test", device.graph_device_generation(),
                               2, 1, graph::OutputMode::full_logits};
    const auto conv = builder.weight("Convolution", conv_w), dt = builder.weight("Decay bias", dt_w);
    const auto decay = builder.weight("Log decay", decay_w), norm = builder.weight("Norm gain", norm_w);
    const auto status = builder.resource("Status", sizeof(uint32_t), Kind::state);
    builder.zero(status);
    builder.description.statuses.push_back({status, 0, "GDN verification state"});
    const auto flag = builder.update(status);
    std::deque<std::vector<float>> data;
    std::vector<gpu::MetalGraphInput> inputs;
    const auto bind = [&](uint32_t count) {
        const auto id = builder.floats(count, "GDN input", Kind::input);
        const auto salt = static_cast<unsigned>(data.size());
        auto& row = data.emplace_back(count);
        for (size_t i = 0; i < row.size(); ++i) {
            row[i] = sample(i, salt);
        }
        inputs.push_back({id, 0, std::as_bytes(std::span(row))});
        return id;
    };
    const auto initial_history = bind(history_size), initial_memory = bind(memory_size);
    std::array<Builder::GdnProjectedRow, 2> rows;
    for (auto& row : rows) {
        row = {bind(channels), bind(value_width), bind(value_heads), bind(value_heads)};
    }
    const auto fixed_bank = builder.resource("Fixed bank", value_heads * sizeof(uint32_t));
    builder.zero(fixed_bank);
    const auto new_state = [&] {
        return Builder::GdnState{builder.floats(history_size), builder.floats(memory_size), fixed_bank};
    };
    const auto reference = new_state(), reference_saved = new_state();
    const auto fused_bank = builder.resource("Active recurrent bank", value_heads * sizeof(uint32_t));
    const auto fused_selector = builder.resource("Initial recurrent bank", value_heads * sizeof(uint32_t), Kind::input);
    const auto fused_memory = builder.floats(2 * memory_size, "Initial recurrent state banks", Kind::input);
    const auto decision = builder.resource("Accepted prefix", sizeof(uint32_t), Kind::input);
    const Builder::GdnState fused{builder.floats(history_size), builder.floats(2 * memory_size), fused_bank};
    for (const auto state : {reference, fused}) {
        builder.copy(initial_history, state.convolution, history_size * sizeof(float));
    }
    builder.copy(initial_memory, reference.recurrent, memory_size * sizeof(float));
    builder.copy(fused_memory, fused.recurrent, 2 * memory_size * sizeof(float));
    builder.copy(fused_selector, fused.active_bank, value_heads * sizeof(uint32_t));
    const auto [actual, pending] = builder.gdn_verify_pair_f32(rows, fused, {conv, dt, decay, norm},
                                                               query_heads, value_heads, flag);
    builder.gdn_commit_f32(pending, decision, 0, flag);
    std::array<graph::ResourceId, 2> qk, values, gates, expected, delta;
    for (size_t t = 0; t < rows.size(); ++t) {
        const auto saved = t ? std::optional(reference_saved.convolution) : std::nullopt;
        values[t] = builder.conv4_silu_f32(rows[t].qkv, conv, reference.convolution, 1, channels, saved);
        qk[t] = builder.l2_heads_f32(values[t], 1, channels, 2 * query_heads, dim);
        gates[t] = builder.floats(2 * value_heads);
        delta[t] = builder.floats(value_width);
        expected[t] = builder.floats(value_width);
        builder.gdn_gates_f32(rows[t].alpha, rows[t].beta, dt, decay, gates[t], flag, 1, value_heads);
        // The second serial step checkpoints the state after the first accepted row.
        builder.kernel(t ? "qwen4_gdn_step_checkpoint" : "qwen4_gdn_step", {value_width / 4, 1, 1}, 128,
                       {builder.read(qk[t]), builder.read(values[t], 2 * query_width * sizeof(float)),
                        builder.read(gates[t]), builder.update(reference.recurrent), builder.write(delta[t]), flag,
                        builder.write(reference_saved.recurrent), builder.read(fixed_bank)});
        builder.bf16_rms(delta[t], norm, expected[t], value_heads, dim, dim, 0, false, rows[t].z);
    }
    std::vector<gpu::MetalGraphRead> outputs;
    const auto observe = [&](graph::ResourceId id, uint64_t elements) {
        const auto output = builder.floats(elements, "Observed GDN result", Kind::output);
        builder.copy(id, output, elements * sizeof(float));
        builder.description.observables.push_back(output);
        outputs.push_back({output, 0, elements * sizeof(float)});
    };
    for (size_t t = 0; t < rows.size(); ++t) {
        observe(expected[t], value_width);
        observe(actual[t], value_width);
    }
    for (const auto state : {reference_saved, reference}) {
        observe(state.convolution, history_size);
        observe(state.recurrent, memory_size);
    }
    observe(fused.convolution, history_size);
    observe(fused.recurrent, 2 * memory_size);
    observe(fused.active_bank, value_heads);
    auto graph = builder.compile(device, std::move(builder.description), 24u << 20);
    const auto history_input = inputs[0].data;
    const auto memory_input = inputs[1].data;
    std::vector<std::byte> bank_input(2 * memory_size * sizeof(float));
    for (uint32_t initial_bank : {0u, 1u}) {
        std::array<uint32_t, value_heads> banks;
        banks.fill(initial_bank);
        std::ranges::fill(bank_input, std::byte{});
        std::ranges::copy(memory_input, bank_input.begin() + initial_bank * memory_input.size());
        for (uint32_t keep : {0u, 1u, 2u}) {
            auto recorded = inputs;
            recorded.push_back({fused_selector, 0, std::as_bytes(std::span(banks))});
            recorded.push_back({fused_memory, 0, bank_input});
            recorded.push_back({decision, 0, std::as_bytes(std::span(&keep, 1))});
            const auto result = take(graph.execute(graph.plan().key(), recorded, outputs));
            require(result[0] == result[1] && result[2] == result[3],
                    ErrorCode::numerical, "Fused GDN changed the ordered FP32 output");
            const auto expected_history = keep ? std::span<const std::byte>(result[2 + 2 * keep]) : history_input;
            const auto expected_memory = keep ? std::span<const std::byte>(result[3 + 2 * keep]) : memory_input;
            const auto committed_bank = initial_bank ^ uint32_t(keep == 2);
            const auto recurrent = std::span<const std::byte>(result[9]);
            const auto bank = [&](uint32_t index) {
                return recurrent.subspan(index * memory_input.size(), memory_input.size());
            };
            banks.fill(committed_bank);
            require(std::ranges::equal(result[10], std::as_bytes(std::span(banks))) &&
                        std::ranges::equal(result[8], expected_history) &&
                        std::ranges::equal(bank(committed_bank), expected_memory),
                    ErrorCode::numerical, "Fused GDN changed the committed state");
            const auto remaining = keep == 2 ? memory_input : std::span<const std::byte>(result[7]);
            require(std::ranges::equal(bank(committed_bank ^ 1), remaining),
                    ErrorCode::numerical, "Fused GDN overwrote the other recurrent bank");
        }
    }
}

void check_gdn_verification(const std::filesystem::path& library, uint32_t width, bool bf16_math,
                            bool retained_math = false, bool simd_scan = false) {
    using Builder = gpu::detail::MetalTensorGraphBuilder;
    using Kind = graph::ResourceKind;
    constexpr uint32_t queries = 1, heads = 2, dim = 128;
    constexpr uint32_t values = heads * dim, channels = (2 * queries + heads) * dim;
    constexpr uint32_t state_elements = values * dim;
    auto device = take(gpu::MetalMatvec::create(library, 16u << 20));
    Builder builder;
    builder.description.key = {"gdn-verify", bf16_math ? "bf16" : "f32", "test", device.graph_device_generation(),
                               width, 1, graph::OutputMode::full_logits};
    const auto status = builder.resource("Status", sizeof(uint32_t), Kind::state);
    builder.zero(status);
    builder.description.statuses.push_back({status, 0, "GDN verification state"});
    const auto flag = builder.update(status);
    const auto weight = [&](std::string_view label, uint32_t count, float scale) {
        std::vector<uint16_t> data(count);
        for (uint32_t i = 0; i < count; ++i) {
            data[i] = cpu::f32_to_bf16(scale * std::cos(float(i) * 0.029f));
        }
        return builder.constant(std::string(label), std::as_bytes(std::span(data)));
    };
    std::array<float, heads> decay_scales;
    for (uint32_t i = 0; i < heads; ++i) {
        const auto x = cpu::bf16_to_f32(cpu::f32_to_bf16(0.4f * std::cos(float(i) * 0.029f)));
        decay_scales[i] = static_cast<float>(-std::exp(static_cast<double>(x)));
    }
    const auto decay = simd_scan ? builder.constant("decay", std::as_bytes(std::span(decay_scales)))
                                   : weight("Log decay", heads, 0.4f);
    const Builder::GdnWeights weights{weight("Convolution", 4 * channels, 0.25f),
                                      weight("Decay bias", heads, 0.1f),
                                      decay, weight("Norm gain", dim, 0.7f)};
    const auto input = [&](std::string_view label, uint32_t count, float offset) {
        std::vector<float> data(count);
        for (uint32_t i = 0; i < count; ++i) {
            const float value = 0.18f * std::sin(float(i) * 0.017f + offset);
            data[i] = bf16_math ? cpu::bf16_to_f32(cpu::f32_to_bf16(value)) : value;
        }
        return builder.constant(std::string(label), std::as_bytes(std::span(data)));
    };
    const auto initial_state = input("Initial state", state_elements, 0.1f);
    const auto initial_history = input("Initial convolution", 3 * channels, 0.2f);
    const auto make_state = [&](uint32_t banks) {
        const Builder::GdnState state{builder.floats(3 * channels), builder.floats(banks * state_elements),
                                      builder.resource("Bank", heads * sizeof(uint32_t))};
        builder.zero(state.active_bank);
        builder.zero(state.recurrent);
        builder.copy(initial_state, state.recurrent, state_elements * sizeof(float));
        builder.copy(initial_history, state.convolution, 3 * channels * sizeof(float));
        return state;
    };
    const auto serial = make_state(1), spec = make_state(2);
    std::optional<Builder::GdnRetained> retained;
    if (retained_math) {
        retained = Builder::GdnRetained{builder.floats(width * queries * dim), builder.floats(width * values),
                                        builder.floats(width * heads * 2),
                                        builder.resource("Retained GDN rows", sizeof(uint32_t)), width};
        for (const auto id : {retained->keys, retained->values, retained->gates, retained->count}) builder.zero(id);
    }
    std::vector<Builder::GdnProjectedRow> rows(width);
    std::vector<gpu::MetalGraphRead> output;
    const auto observe = [&](graph::ResourceId id) {
        const auto bytes = builder.description.resources[id].bytes;
        const auto copy = builder.resource("Observed GDN buffer", bytes, Kind::output);
        builder.copy(id, copy, bytes);
        builder.description.observables.push_back(copy);
        output.push_back({copy, 0, bytes});
    };
    for (uint32_t t = 0; t < width; ++t) {
        rows[t] = {input("QKV", channels, 0.7f + t), input("Z", values, 0.1f + t),
                   input("Alpha", heads, 0.2f + t), input("Beta", heads, 0.3f + t)};
        observe(builder.gdn_decode_row(rows[t], serial, weights, queries, heads, flag, bf16_math,
                                       retained_math || simd_scan, simd_scan, simd_scan));
        observe(serial.recurrent);
        observe(serial.convolution);
    }
    if (simd_scan && width == 8) {
        // Place a sibling between the root and its accepted child. Every
        // prefix must materialize the serial state, including all three taps.
        constexpr uint32_t stride = 1024;
        std::array<std::array<uint32_t, 4>, 8> tree{};
        std::vector<uint16_t> projected(width * stride);
        for (uint32_t slot = 0; slot < width; ++slot) {
            const uint32_t depth = slot > 1 ? slot - 1 : slot;
            const uint32_t parent = slot > 2 ? slot - 1 : 0;
            tree[slot] = {tree[parent][0] | (1u << slot), parent, depth, 0};
            const auto fill = [&](uint32_t start, uint32_t n, float offset) {
                for (uint32_t i = 0; i < n; ++i)
                    projected[slot * stride + start + i] =
                        cpu::f32_to_bf16(0.18f * std::sin(float(i) * 0.017f + offset));
            };
            const auto t = slot == 1 ? 7u : depth;
            fill(0, channels, 0.7f + t);
            fill(channels, values, 0.1f + t);
            fill(channels + values, heads, 0.3f + t);
            fill(channels + values + heads, heads, 0.2f + t);
        }
        const auto packed = builder.constant("Projected", std::as_bytes(std::span(projected)));
        const auto nodes = builder.constant("Tree", std::as_bytes(std::span(tree)));
        const auto storage = builder.resource("Tape", Builder::GdnTreeTape::bytes(queries, heads), Kind::state);
        builder.zero(storage);
        const uint32_t empty = 0;
        const auto initial = builder.constant("Empty path", std::as_bytes(std::span(&empty, 1)));
        const auto accepted = builder.resource("Accepted tree", 4, Kind::input);
        observe(builder.gdn_tree_tape({packed, packed, packed, packed}, spec, weights, width, queries, heads, flag,
                                      {storage, initial}, nodes));
        builder.materialize_gdn_tree(spec, {storage, accepted}, queries, heads, flag);
        observe(spec.recurrent);
        observe(spec.convolution);
        auto graph = builder.compile(device, std::move(builder.description), 8u << 20);
        for (uint32_t slot = 0; slot < width; ++slot) {
            if (slot == 1) continue;
            const auto decision = 0x80000000u | tree[slot][0];
            const std::array inputs{gpu::MetalGraphInput{accepted, 0, std::as_bytes(std::span(&decision, 1))}};
            const auto result = take(graph.execute(graph.plan().key(), inputs, output));
            const auto depth = tree[slot][2];
            for (uint32_t d = 0; d < values; ++d) {
                float expected;
                uint16_t actual;
                std::memcpy(&expected, result[3 * depth].data() + d * sizeof(float), sizeof(float));
                std::memcpy(&actual, result[3 * width].data() + (slot * values + d) * sizeof(actual), sizeof(actual));
                require(actual == cpu::f32_to_bf16(expected), ErrorCode::numerical, "GDN tree changed gated output");
            }
            require(!std::memcmp(result[3 * width + 1].data(), result[3 * depth + 1].data(), state_elements * 4) &&
                        result[3 * width + 2] == result[3 * depth + 2],
                    ErrorCode::numerical, "GDN tree changed FP32 state or convolution history");
        }
        return;
    }
    const auto verify = [&] {
        if (width == 2 && !simd_scan) {
            const auto [result, pending] =
                builder.gdn_verify_pair_f32({rows[0], rows[1]}, spec, weights, queries, heads, flag, bf16_math);
            observe(builder.pack_rows(result, values));
            return pending;
        }
        const auto pack = [&](graph::ResourceId Builder::GdnProjectedRow::*member, uint32_t columns) {
            std::vector<graph::ResourceId> ids;
            ids.reserve(rows.size());
            for (const auto& row : rows) {
                ids.push_back(row.*member);
            }
            return builder.pack_rows(ids, columns);
        };
        const Builder::GdnProjectedRow packed{pack(&Builder::GdnProjectedRow::qkv, channels),
                                               pack(&Builder::GdnProjectedRow::z, values),
                                               pack(&Builder::GdnProjectedRow::alpha, heads),
                                               pack(&Builder::GdnProjectedRow::beta, heads)};
        const auto [result, pending] = width == 3 && !simd_scan
            ? builder.gdn_verify_three_f32(packed, spec, weights, queries, heads, flag, bf16_math)
            : builder.gdn_verify_packed(packed, spec, weights, width, queries, heads, flag, bf16_math,
                                        retained_math || simd_scan, retained, simd_scan);
        observe(result);
        return pending;
    };
    const auto pending = verify();
    const auto decision = builder.resource("Accepted prefix", sizeof(uint32_t), Kind::input);
    builder.gdn_commit_f32(pending, decision, 0, flag);
    if (retained) builder.fold_retained_gdn(spec, *retained, queries, heads, flag);
    observe(spec.recurrent);
    observe(spec.convolution);
    observe(spec.active_bank);
    auto graph = builder.compile(device, std::move(builder.description), 8u << 20);
    for (uint32_t keep = 1; keep <= width; ++keep) {
        const std::array inputs{gpu::MetalGraphInput{decision, 0, std::as_bytes(std::span(&keep, 1))}};
        const auto result = take(graph.execute(graph.plan().key(), inputs, output));
        const auto packed = std::span<const std::byte>(result[3 * width]);
        constexpr uint32_t row_bytes = values * sizeof(float), bank_bytes = state_elements * sizeof(float);
        for (uint32_t t = 0; t < width; ++t) {
            require(std::ranges::equal(packed.subspan(t * row_bytes, row_bytes), result[3 * t]),
                    ErrorCode::numerical, "GDN verification changed gated output");
        }
        const auto active = uint32_t(!retained && keep == width);
        const std::array banks{active, active};
        const auto state = std::span<const std::byte>(result[3 * width + 1]).subspan(active * bank_bytes, bank_bytes);
        require(std::ranges::equal(state, result[3 * (keep - 1) + 1]) &&
                    result[3 * width + 2] == result[3 * (keep - 1) + 2] &&
                    std::ranges::equal(result[3 * width + 3], std::as_bytes(std::span(banks))),
                ErrorCode::numerical, "GDN verification changed committed state");
    }
}

void check_paired_delta(const std::filesystem::path& library) {
    tensor::Graph graph;
    const auto input = [&](const auto& shape) {
        return take(graph.input(take(tensor::Layout::contiguous(DType::f32, shape))));
    };
    const auto q = input(std::array<uint64_t, 3>{2, 1, 128});
    const auto v = input(std::array<uint64_t, 3>{2, 1, 128});
    const auto decay = input(std::array<uint64_t, 3>{2, 1, 2});
    const auto beta = input(std::array<uint64_t, 2>{2, 1});
    const auto state = input(std::array<uint64_t, 3>{1, 128, 128});
    const auto step = take(graph.gated_delta(
        {q, q, v, decay, beta, state, tensor::DecayStorage::compensated_f32, tensor::GatedDeltaMath::qwen_reference}));
    take(graph.output(step.values));
    take(graph.output(step.next_state));
    auto device = take(gpu::MetalTensorDevice::create(library, 8u << 20));
    auto direct = take(device.compile(graph, {1u << 20}));
    std::array<float, 256> query{}, values{}, expected{};
    std::array<float, 128 * 128> initial{};
    query[0] = query[128] = 1.f;
    initial[0] = 3.f;
    std::array factors{0.5f, 0x1p-25f, 0.5f, 0x1p-25f};
    const std::array<float, 2> rates{};
    const std::array bindings{std::as_bytes(std::span<const float>(query)),
                              std::as_bytes(std::span<const float>(values)),
                              std::as_bytes(std::span<const float>(factors)),
                              std::as_bytes(std::span<const float>(rates)),
                              std::as_bytes(std::span<const float>(initial))};
    const auto result = take(direct.execute(bindings));
    constexpr double factor = 0.5 + 0x1p-25;
    constexpr double scale = 0x1.6a09e6p-4f;
    const float first = static_cast<float>(3.0 * factor);
    expected[0] = static_cast<float>((3.0 * factor) * scale);
    expected[128] = static_cast<float>((first * factor) * scale);
    auto final_state = initial;
    final_state[0] = static_cast<float>(first * factor);
    check(result[0], expected);
    check(result[1], final_state);
    factors[3] = std::numeric_limits<float>::quiet_NaN();
    const auto failed = direct.execute(bindings);
    require(!failed && failed.error().code == ErrorCode::numerical,
            ErrorCode::numerical,
            "Paired delta accepted a nonfinite second token");
}

} // namespace

int main(int argc, char** argv) {
    if (argc != 2) {
        std::cerr << "Usage: ks_metal_tensor_tests METALLIB\n";
        return 2;
    }
    try {
        const Fixture fixture;
        check_variant_slots(argv[1]);
        auto plan = compile(argv[1], fixture);
        const auto missing = plan.execute({});
        require(!missing && missing.error().code == ErrorCode::invalid_argument,
                ErrorCode::invalid_argument,
                "Tensor rejected missing input");
        std::array<float, 128> data;
        std::array<float, 128> ones, halves;
        ones.fill(1.f);
        halves.fill(0.5f);
        const auto unit_data = std::as_bytes(std::span(ones));
        const std::array<uint32_t, 4> ids{1, 2, 0, 1};
        for (float factor : {1.f, -0.5f}) {
            std::fill_n(data.begin(), 64, factor);
            std::fill_n(data.begin() + 64, 64, 2 * factor);
            const std::array<std::span<const std::byte>, 4> inputs{
                std::as_bytes(std::span(data)), std::as_bytes(std::span(ids)), unit_data, unit_data};
            const auto result = take(plan.execute(inputs));
            require(result.size() == 8, ErrorCode::bounds, "Tensor output count");
            check(result[0], std::array{128.f * factor, 256.f * factor, -128.f * factor});
            check(result[1],
                  std::array{
                      64.f * factor, 128.f * factor, -64.f * factor, 128.f * factor, 256.f * factor, -128.f * factor});
            check(result[2], std::array{128.f * factor, -64.f * factor, 128.f * factor, 256.f * factor});
            check(
                result[3],
                std::array{
                    128.f * factor, 256.f * factor, -128.f * factor, 256.f * factor, 512.f * factor, -256.f * factor});
            check(result[4], halves);
            check(result[5], halves);
            std::array<float, 256> embedded;
            constexpr std::array<float, 3> row{1.f, 2.f, -1.f};
            for (size_t i = 0; i < ids.size(); ++i) {
                std::fill_n(embedded.begin() + i * 64, 64, row[ids[i]]);
            }
            check(result[6], embedded);
            const auto selected = factor > 0 ? 1u : 2u;
            check(result[7], std::array{selected, selected});
        }
        auto invalid_ids = ids;
        invalid_ids[2] = 3;
        const std::array<std::span<const std::byte>, 4> invalid{
            std::as_bytes(std::span(data)), std::as_bytes(std::span(invalid_ids)), unit_data, unit_data};
        const auto rejected = plan.execute(invalid);
        require(!rejected && rejected.error().code == ErrorCode::numerical,
                ErrorCode::invalid_argument,
                "Metal tensor expert range check");
        check_dense(argv[1]);
        check_bf16_expert_tiles(argv[1]);
        check_bf16_expert_subnormal(argv[1]);
        check_bf16_paired_projections(argv[1]);
        check_bf16_project_sigmoid_mean4(argv[1]);
        check_bf16_short_projections(argv[1]);
        check_mlx_affine_projections(argv[1]);
        check_affine_hc_q8(argv[1]);
        check_affine_expert_swiglu(argv[1]);
        check_adaptive_affine_experts(argv[1]);
        check_native_expert_dirty_padding(argv[1]);
        check_retained_bf16_projection(argv[1]);
        check_graph_ticket(argv[1]);
        check_device_affine_gather(argv[1]);
        check_argmax_rows(argv[1]);
        check_affine_window_moe(argv[1]);
        check_bf16_router(argv[1]);
        check_normalized_topk_rows(argv[1]);
        check_bf16_sorted_expert_write(argv[1]);
        check_short_affine_q8(argv[1], DType::f32, 3);
        check_short_q8_fp16_unaligned(argv[1]);
        check_short_affine_q8_four<2048>(argv[1]);
        check_short_affine_q8_four<4096>(argv[1]);
        for (uint32_t rows = 1; rows <= 3; ++rows) {
            check_short_affine_q8(argv[1], DType::bf16, rows);
        }
        check_affine_q8_split_k(argv[1]);
        check_affine_register_tiles(argv[1]);
        for (auto rows : {3u, 8u}) {
            check_fused_q8_rows(argv[1], {8192, 4096, 64}, 12544, rows);
            check_fused_q8_rows(argv[1], {8192, 512, 512}, 9216, rows);
        }
        check_column_row_parity(argv[1], 64, 2048);
        check_column_row_parity(argv[1], 2048, 4096);
        check_column_row_parity(argv[1], 8192, 256);
        // Compare all FP32 logits before any BF16 rounding can mask a mismatch.
        check_column_row_parity(argv[1], 8192, 256, 6);
        check_column_row_parity(argv[1], 8192, 2048, 6);
        check_column_row_parity(argv[1], 8192, 256, 8);
        check_column_row_parity(argv[1], 8192, 2048, 8);
        check_packed_q4_register_tiles(argv[1]);
        check_ordered_q6_head(argv[1]);
        check_unaligned_bf16(argv[1]);
        check_grouped_bf16(argv[1]);
        check_linked_plans(argv[1]);
        check_routing(argv[1]);
        check_scale_probability_view(argv[1]);
        check_activation(argv[1]);
        check_mxfp8(argv[1]);
        check_bf16_rotary(argv[1]);
        check_bf16_sdpa(argv[1]);
        check_bf16_snapshot(argv[1]);
        {
            auto device = take(gpu::MetalTensorDevice::create(argv[1], 4u << 20));
            check_split_halves(device,
                               DType::f32,
                               std::array<uint32_t, 16>{0,
                                                        0x80000000,
                                                        1,
                                                        0x807fffff,
                                                        0x3f800000,
                                                        0x3f000000,
                                                        0x7f7fffff,
                                                        0x00400000,
                                                        0x3f000000,
                                                        0x7f7fffff,
                                                        0x3f800000,
                                                        0x7fffff,
                                                        0x80000001,
                                                        0x80400000,
                                                        0,
                                                        0x80000000});
            check_split_halves(device,
                               DType::f16,
                               std::array<uint16_t, 16>{0,
                                                        0x8000,
                                                        1,
                                                        0x83ff,
                                                        0x3c00,
                                                        0x3800,
                                                        0x7bff,
                                                        0x0200,
                                                        0x3800,
                                                        0x7bff,
                                                        0x3c00,
                                                        0x03ff,
                                                        0x8001,
                                                        0x8200,
                                                        0,
                                                        0x8000});
            check_split_halves(device,
                               DType::bf16,
                               std::array<uint16_t, 16>{0,
                                                        0x8000,
                                                        1,
                                                        0x807f,
                                                        0x3f80,
                                                        0x3f00,
                                                        0x7f7f,
                                                        0x0040,
                                                        0x3f00,
                                                        0x7f7f,
                                                        0x3f80,
                                                        0x007f,
                                                        0x8001,
                                                        0x8040,
                                                        0,
                                                        0x8000});
        }
        check_cast(argv[1]);
        check_packed_experts(argv[1]);
        check_rope(argv[1]);
        check_attention(argv[1]);
        check_causal_gqa_batch(argv[1]);
        check_indexed_gqa_partitioned_values(argv[1]);
        check_four_row_bf16_qkv(argv[1]);
        check_four_row_qsa_index(argv[1]);
        check_vector_gqa(argv[1]);
        check_bf16_kv_tail(argv[1]);
        check_draft_context_bf16(argv[1]);
        check_sequence_ops(argv[1]);
        check_concurrent_segment(argv[1]);
        check_tree_index_masks(argv[1]);
        check_tiled_qsa_slot_commit(argv[1], false);
        check_tiled_qsa_slot_commit(argv[1], true);
        check_qsa_rotary_rounding(argv[1]);
        check_dflash_edges(argv[1]);
        check_tree_choices(argv[1]);
        // Dense eight-row trees: the deepest sibling crosses a split boundary
        // at 1022, while at 1040 the paths share sixteen full history splits.
        check_qsa_sibling_partition<8>(argv[1], false, 1022, 32);
        check_qsa_sibling_partition<8>(argv[1], false, 1040, 32);
        check_qsa_sibling_partition(argv[1], false, 1022, 32);
        check_qsa_sibling_partition<8>(argv[1], true, 1022, 32);
        check_qsa_sibling_partition(argv[1], true, 1022, 32);
        // The root sees 320 tokens (10 splits), the child sees 321 (11).
        check_qsa_sibling_partition<8>(argv[1], false, 319, 11);
        check_qsa_sibling_partition(argv[1], false, 319, 11);
        // The deepest path has seven nodes regardless of the later siblings.
        check_qsa_sibling_partition<8>(argv[1], false, 313, 10);
        check_qsa_sibling_partition(argv[1], false, 314, 11);
        check_short_rounded_rms(argv[1]);
        check_rms_table16(argv[1]);
        check_packed_stream_injection(argv[1]);
        check_expanded_affine_fp32(argv[1]);
        check_int8_kv(argv[1]);
        check_int8_kv_commit(argv[1]);
        check_convolution(argv[1]);
        check_rms_profiles(argv[1]);
        check_gdn_gates(argv[1]);
        check_gdn_norm(argv[1]);
        check_delta(argv[1]);
        check_paired_delta(argv[1]);
        check_fused_gdn_pair(argv[1]);
        for (const bool bf16_math : {false, true}) {
            for (const uint32_t width : {1u, 2u, 3u, 4u, 9u}) {
                check_gdn_verification(argv[1], width, bf16_math);
            }
        }
        check_gdn_verification(argv[1], 4, true, true);
        check_gdn_verification(argv[1], 8, true, false, true);
        for (const uint32_t width : {2u, 3u, 4u, 9u}) {
            check_gdn_verification(argv[1], width, true, false, true);
        }
        std::cout << "Metal tensor projections, embedding, RoPE, RMS, attention, convolution, gated delta, casts and "
                     "views verified\n";
        return 0;
    }
    catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
