/** @file @brief 验证张量布局、别名范围和矩阵投影形状。 */
#include <array>
#include <boost/ut.hpp>
#include <limits>

#include "kernstride/tensor.hpp"

namespace {
using namespace engine;
using namespace engine::tensor;
using namespace boost::ut;

template <class T>
T take(Result<T> result) {
    expect(result.has_value()) << (result ? "" : result.error().message) << fatal;
    return std::move(*result);
}

template <class T>
void rejects(const Result<T>& result, ErrorCode code) {
    expect(!result.has_value()) << fatal;
    expect(result.error().code == code);
}

} // namespace

int main() {
    "packed layout keeps byte bounds and one backing resource"_test = [] {
        Graph graph;
        const auto layout = take(Layout::contiguous(DType::q8_0, std::array<uint64_t, 2>{4, 64}));
        expect(layout.byte_span() == 272u);
        expect(layout.block_axis() == 1u);
        const auto root = take(graph.input(layout));
        const auto view = take(graph.view(root, std::array<uint64_t, 2>{1, 32}, std::array<uint64_t, 2>{2, 32}));
        const auto& value = take(graph.value(view)).get();
        expect(value.storage == root);
        expect(value.offset_bytes == 102u);
        expect(value.layout.byte_span() == 102u);
        expect(!value.layout.is_contiguous());
        rejects(graph.view(view, std::array<uint64_t, 2>{0, 0}, std::array<uint64_t, 2>{3, 32}), ErrorCode::bounds);
        rejects(graph.view(root, std::array<uint64_t, 2>{0, 1}, std::array<uint64_t, 2>{1, 32}),
                ErrorCode::invalid_argument);
        rejects(graph.reshape(view, std::array<uint64_t, 1>{64}), ErrorCode::unsupported);

        const auto rotated = take(graph.transpose(root, 0, 1));
        const auto& after = take(graph.value(rotated)).get();
        expect(after.layout.block_axis() == 0u);
        expect(after.layout.axes()[0].extent == 64u);
        expect(after.layout.axes()[1].stride_bytes == 68u);
        const auto final = take(graph.view(rotated, std::array<uint64_t, 2>{32, 2}, std::array<uint64_t, 2>{32, 1}));
        expect(take(graph.value(final)).get().offset_bytes == 170u);
    };
    "layout rejects partial quantization blocks and overflow"_test = [] {
        rejects(Layout::contiguous(DType::q4_k, std::array<uint64_t, 2>{4, 255}), ErrorCode::invalid_argument);
        rejects(Layout::contiguous(DType::f32, std::array<uint64_t, 2>{0, 32}), ErrorCode::invalid_argument);
        rejects(Layout::contiguous(DType::f32, std::array{std::numeric_limits<uint64_t>::max()}), ErrorCode::overflow);
    };
    "projection shape validation preserves the graph after an error"_test = [] {
        Graph graph, other;
        const auto x = take(graph.input(take(Layout::contiguous(DType::f32, std::array<uint64_t, 2>{5, 64}))));
        const auto valid = take(Layout::contiguous(DType::q8_0, std::array<uint64_t, 2>{7, 64}));
        const auto w = take(graph.input(valid));
        const auto foreign = take(other.input(valid));
        const auto wrong_k = take(graph.input(take(Layout::contiguous(DType::bf16, std::array<uint64_t, 2>{7, 32}))));
        rejects(graph.matmul(x, wrong_k), ErrorCode::invalid_argument);
        rejects(graph.matmul(x, foreign), ErrorCode::invalid_argument);
        expect(graph.operations().empty());
        expect(graph.values().size() == 3u);

        const auto y = take(graph.matmul(x, w, {DType::f16, Accumulation::compensated_f32}));
        const auto& operation = std::get<Matmul>(graph.operations().front());
        expect(operation.output == y);
        expect(operation.projection.accumulation == Accumulation::compensated_f32);
        const auto& value = take(graph.value(y)).get();
        expect(value.layout.axes()[0].extent == 5u);
        expect(value.layout.axes()[1].extent == 7u);
        expect(value.layout.byte_span() == 70u);
        rejects(graph.binary(y, x, BinaryOp::add), ErrorCode::unsupported);
        const auto difference = graph.binary(y, y, BinaryOp::multiply);
        expect(difference.has_value());
        expect(graph.output(y).has_value());
        rejects(graph.output(y), ErrorCode::invalid_argument);
    };
    "expert projection keeps token and ordered slot dimensions"_test = [] {
        Graph graph;
        const auto input = [&](DType type, const auto& dims) {
            return take(graph.input(take(Layout::contiguous(type, dims))));
        };
        const auto x = input(DType::f32, std::array<uint64_t, 3>{3, 8, 256});
        const auto w = input(DType::q5_k, std::array<uint64_t, 3>{64, 16, 256});
        const auto wrong = input(DType::u32, std::array<uint64_t, 2>{3, 7});
        rejects(graph.matmul_id(x, w, wrong), ErrorCode::invalid_argument);
        const auto ids = input(DType::u32, std::array<uint64_t, 2>{3, 8});
        const auto y = take(graph.matmul_id(x, w, ids));
        expect(std::get<MatmulId>(graph.operations().front()).experts == ids);
        const auto axes = take(graph.value(y)).get().layout.axes();
        expect(axes.size() == 3u);
        expect(axes[0].extent == 3u && axes[1].extent == 8u && axes[2].extent == 16u);
        const auto q8 = take(graph.quantize_activation(x, DType::q8_0));
        rejects(graph.matmul_id(q8, w, ids), ErrorCode::unsupported);
        const auto q8k = take(graph.quantize_activation(x, DType::q8_k));
        const auto& packed = take(graph.value(q8k)).get().layout;
        expect(packed.byte_span() == 3u * 8u * 292u && packed.axes()[1].stride_bytes == 292u);
        const auto integer = take(graph.matmul_id(q8k, w, ids));
        expect(std::get<MatmulId>(graph.operations().back()).input == q8k);
        const auto wrong_scales = input(DType::f32, std::array<uint64_t, 2>{3, 16});
        rejects(graph.scale_rows(integer, wrong_scales), ErrorCode::invalid_argument);
        const auto scales = input(DType::f32, std::array<uint64_t, 2>{3, 8});
        const auto scaled = take(graph.scale_rows(integer, scales));
        expect(take(graph.value(scaled)).get().layout.byte_span() == 3u * 8u * 16u * sizeof(float));
    };
    "RMS binds gain to the last axis and preserves the output shape"_test = [] {
        Graph graph;
        const auto input = [&](const auto& dims) {
            return take(graph.input(take(Layout::contiguous(DType::f32, dims))));
        };
        const auto x = input(std::array<uint64_t, 2>{2, 4});
        const auto gain = input(std::array<uint64_t, 1>{4});
        rejects(graph.rms_norm(x, x, {1e-6f}), ErrorCode::invalid_argument);
        rejects(graph.rms_norm(x, gain, {0.f}), ErrorCode::invalid_argument);
        rejects(graph.rms_norm(x, gain, {std::numeric_limits<float>::infinity()}), ErrorCode::invalid_argument);
        expect(graph.operations().empty());
        const auto y = take(graph.rms_norm(x, gain, {1e-6f}));
        const auto& op = std::get<RmsNorm>(graph.operations().back());
        expect(op.gain == gain);
        expect(op.output == y);
        const auto axes = take(graph.value(y)).get().layout.axes();
        expect(axes[0].extent == 2u && axes[1].extent == 4u);
        take(graph.rms_norm(x, std::nullopt, {1e-6f}));
        expect(!std::get<RmsNorm>(graph.operations().back()).gain);
    };
    return cfg<>.run();
}
