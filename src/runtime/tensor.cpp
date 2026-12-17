/**
 * @file
 * @brief 张量布局校验、别名视图和投影形状推导。
 */
#include "kernstride/tensor.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <iterator>
#include <limits>

#include "tensor_projection_internal.hpp"
#include "tensor_routing_internal.hpp"

namespace engine::tensor {
namespace {

    bool floating(DType dtype) noexcept {
        return dtype == DType::f32 || dtype == DType::f16 || dtype == DType::bf16;
    }

} // namespace

Layout::Layout(DType dtype, std::vector<Axis> axes, std::optional<size_t> block_axis, uint64_t byte_span) :
    dtype_(dtype), axes_(std::move(axes)), block_axis_(block_axis), byte_span_(byte_span) {
}

Layout Layout::dense(DType dtype, std::span<const uint64_t> shape) {
    require(!shape.empty(), ErrorCode::invalid_argument, "Tensor layout needs at least one axis");
    const auto type = type_info(dtype);
    require(shape.back() % type.block_elements == 0, ErrorCode::invalid_argument, "Incomplete tensor storage block");
    std::vector<Axis> axes(shape.size());
    uint64_t bytes = type.block_bytes;
    for (size_t i = shape.size(); i-- > 0;) {
        require(shape[i] > 0, ErrorCode::invalid_argument, "Tensor axis has zero extent");
        axes[i] = {shape[i], bytes};
        bytes = checked_mul(bytes, shape[i] / (i == shape.size() - 1 ? type.block_elements : 1));
    }
    return {dtype, std::move(axes), type.block_elements > 1 ? std::optional{shape.size() - 1} : std::nullopt, bytes};
}

Result<Layout> Layout::contiguous(DType dtype, std::span<const uint64_t> shape) {
    return attempt([&] { return dense(dtype, shape); });
}

bool Layout::is_contiguous() const noexcept {
    // 已验证的轴范围所含存储单元数不会超过完整资源。
    const auto type = type_info(dtype_);
    uint64_t stride = type.block_bytes;
    for (size_t i = axes_.size(); i-- > 0;) {
        const uint64_t count = axes_[i].extent / (block_axis_ == i ? type.block_elements : 1);
        if (count > 1 && axes_[i].stride_bytes != stride) {
            return false;
        }
        stride *= count;
    }
    return !axes_.empty() && stride == byte_span_;
}

const Value& Graph::at(TensorId id) const {
    require(id.graph_ == this && id.index_ < values_.size(),
            ErrorCode::invalid_argument,
            "Tensor belongs to another graph");
    return values_[id.index_];
}

TensorId Graph::add_root(Layout layout, Storage kind, std::optional<Tensor> weight) {
    const TensorId id(this, values_.size());
    values_.push_back({std::move(layout), id, 0, kind, std::move(weight)});
    return id;
}

TensorId Graph::add_view(const Value& source, Layout layout, uint64_t offset) {
    require(checked_add(offset, layout.byte_span()) <= at(source.storage).layout.byte_span(),
            ErrorCode::bounds,
            "Tensor view exceeds its storage");
    const TensorId id(this, values_.size());
    values_.push_back({std::move(layout), source.storage, offset, source.kind, {}});
    return id;
}

Result<TensorId> Graph::input(Layout layout) {
    return attempt([&] {
        require(!layout.axes().empty(), ErrorCode::invalid_argument, "Tensor input layout is empty");
        return add_root(std::move(layout), Storage::input);
    });
}

Result<TensorId> Graph::import_weight(const Tensor& weight, WeightLayout layout) {
    return attempt([&] {
        require(weight.dtype != DType::q8_k, ErrorCode::unsupported, "Q8_K is temporary activation storage");
        auto shape = weight.shape;
        switch (layout) {
        case WeightLayout::gguf_k_contiguous:
            std::ranges::reverse(shape);
            break;
        case WeightLayout::row_major:
            break;
        default:
            fail(ErrorCode::invalid_argument, "Unknown tensor weight layout");
        }
        auto physical = Layout::dense(weight.dtype, shape);
        require(
            weight.owner && weight.bytes == physical.byte_span(), ErrorCode::invalid_format, "Tensor weight storage");
        (void)weight.data(); // 校验映射区间，不读取载荷。
        return add_root(std::move(physical), Storage::weight, weight);
    });
}

Result<TensorId> Graph::view(TensorId source, std::span<const uint64_t> starts, std::span<const uint64_t> extents) {
    return attempt([&] {
        const auto& value = at(source);
        auto layout = value.layout;
        require(starts.size() == layout.axes_.size() && extents.size() == starts.size(),
                ErrorCode::invalid_argument,
                "Tensor view rank");
        const auto type = type_info(layout.dtype_);
        uint64_t offset = value.offset_bytes;
        uint64_t bytes = type.block_bytes;
        for (size_t i = 0; i < starts.size(); ++i) {
            auto& axis = layout.axes_[i];
            const uint64_t block = layout.block_axis_ == i ? type.block_elements : 1;
            require(extents[i] > 0 && starts[i] <= axis.extent && extents[i] <= axis.extent - starts[i],
                    ErrorCode::bounds,
                    "Tensor view axis range");
            require(starts[i] % block == 0 && extents[i] % block == 0,
                    ErrorCode::invalid_argument,
                    "Tensor view crosses a storage block boundary");
            offset = checked_add(offset, checked_mul(starts[i] / block, axis.stride_bytes));
            bytes = checked_add(bytes, checked_mul(extents[i] / block - 1, axis.stride_bytes));
            axis.extent = extents[i];
        }
        layout.byte_span_ = bytes;
        return add_view(value, std::move(layout), offset);
    });
}

Result<TensorId> Graph::reshape(TensorId source, std::span<const uint64_t> shape) {
    return attempt([&] {
        const auto& value = at(source);
        require(value.layout.is_contiguous(), ErrorCode::unsupported, "Tensor reshape requires contiguous storage");
        auto layout = Layout::dense(value.layout.dtype(), shape);
        require(
            layout.byte_span() == value.layout.byte_span(), ErrorCode::invalid_argument, "Tensor reshape changes size");
        return add_view(value, std::move(layout), value.offset_bytes);
    });
}

Result<TensorId> Graph::transpose(TensorId source, size_t first, size_t second) {
    return attempt([&] {
        const auto& value = at(source);
        auto layout = value.layout;
        require(
            first < layout.axes_.size() && second < layout.axes_.size(), ErrorCode::bounds, "Tensor transpose axis");
        std::swap(layout.axes_[first], layout.axes_[second]);
        if (layout.block_axis_ == first) {
            layout.block_axis_ = second;
        } else if (layout.block_axis_ == second) {
            layout.block_axis_ = first;
        }
        return add_view(value, std::move(layout), value.offset_bytes);
    });
}

template <class MakeOperation>
TensorId Graph::add_operation(Layout layout, MakeOperation make) {
    const auto id = add_root(std::move(layout), Storage::temporary);
    try {
        operations_.push_back(make(id));
    }
    catch (...) {
        values_.pop_back();
        throw;
    }
    return id;
}

template <size_t N, class MakeOperation>
std::array<TensorId, N> Graph::add_operation(std::array<Layout, N> layouts, MakeOperation make) {
    const auto previous = values_.size();
    try {
        const auto outputs = [&]<size_t... I>(std::index_sequence<I...>) {
            return std::array<TensorId, N>{add_root(std::move(layouts[I]), Storage::temporary)...};
        }(std::make_index_sequence<N>{});
        operations_.push_back(make(outputs));
        return outputs;
    }
    catch (...) {
        while (values_.size() > previous) {
            values_.pop_back();
        }
        throw;
    }
}

TensorId
Graph::add_projection(TensorId input, TensorId weight, std::optional<TensorId> experts, Projection projection) {
    const auto& x = at(input).layout;
    const auto& w = at(weight).layout;
    const auto a = x.axes();
    const auto b = w.axes();
    require(a.size() == 2 || (experts && a.size() == 3), ErrorCode::invalid_argument, "Projection activation rank");
    require(b.size() == (experts ? 3u : 2u), ErrorCode::invalid_argument, "Projection weight rank or K axis");
    const auto matrix = detail::projection_window(a.back().extent,
                                                  b[b.size() - 2].extent,
                                                  b.back().extent,
                                                  0,
                                                  0,
                                                  "Projection weight rank or K axis",
                                                  "Projection weight row range");
    const bool packed_activation = detail::packed_activation_type(w.dtype()) == x.dtype();
    require((floating(x.dtype()) || packed_activation) && floating(projection.output_type),
            ErrorCode::unsupported,
            "Projection activation or output type");
    require(floating(w.dtype()) || (w.dtype() != DType::q8_k && w.block_axis() == b.size() - 1),
            ErrorCode::unsupported,
            "Projection requires floating or K-aligned packed weights");
    require(!packed_activation || (x.block_axis() == a.size() - 1 && projection.accumulation == Accumulation::f32 &&
                                   projection.output_type == DType::f32),
            ErrorCode::unsupported,
            "Packed activation projection requires K-aligned blocks and F32 accumulation and output");
    require(projection.accumulation == Accumulation::f32 || projection.accumulation == Accumulation::compensated_f32,
            ErrorCode::invalid_argument,
            "Projection accumulation mode");

    switch (projection.order) {
    case ProjectionOrder::backend_default:
        break;
    case ProjectionOrder::arm_fma16:
    case ProjectionOrder::arm_fma64_blocked:
    case ProjectionOrder::arm_fma64_unblocked:
    case ProjectionOrder::arm_matrix_fma64:
        require(floating(w.dtype()), ErrorCode::unsupported, "ARM projection order requires floating weights");
        break;
    default:
        fail(ErrorCode::invalid_argument, "Unknown tensor projection order");
    }
    const auto width = matrix.rows;
    auto output_layout = [&] {
        if (experts) {
            const auto& ids = at(*experts).layout;
            require(ids.dtype() == DType::u32 && ids.axes().size() == 2 && ids.axes()[0].extent == a[0].extent &&
                        (a.size() == 2 || ids.axes()[1].extent == a[1].extent),
                    ErrorCode::invalid_argument,
                    "Projection expert ID shape or type");
            return Layout::dense(projection.output_type, std::array{a[0].extent, ids.axes()[1].extent, width});
        }
        return Layout::dense(projection.output_type, std::array{a[0].extent, width});
    }();

    return add_operation(std::move(output_layout), [&](TensorId id) -> Operation {
        if (experts) {
            return MatmulId{input, weight, *experts, id, projection};
        }
        return Matmul{input, weight, id, projection};
    });
}

Result<TensorId> Graph::matmul(TensorId input, TensorId weight, Projection projection) {
    return attempt([&] { return add_projection(input, weight, {}, projection); });
}

Result<TensorId> Graph::matmul_id(TensorId input, TensorId weight, TensorId expert_ids, Projection projection) {
    return attempt([&] { return add_projection(input, weight, expert_ids, projection); });
}

Result<TensorId> Graph::quantize_activation(TensorId input, DType format) {
    return attempt([&] {
        const auto& x = at(input).layout;
        require(x.dtype() == DType::f32 && (format == DType::q8_0 || format == DType::q8_k),
                ErrorCode::unsupported,
                "Activation quantization requires F32 input and Q8_0 or Q8_K output");
        std::vector<uint64_t> shape;
        shape.reserve(x.axes().size());
        std::ranges::transform(x.axes(), std::back_inserter(shape), &Axis::extent);
        return add_operation(Layout::dense(format, shape),
                             [&](TensorId result) { return QuantizeActivation{input, result}; });
    });
}

Result<TensorId>
Graph::matmul_mxfp8(TensorId input, TensorId codes, TensorId scales, Projection projection, Mxfp8Writeback writeback) {
    return attempt([&] {
        const auto& x = at(input).layout;
        const auto& w = at(codes).layout;
        const auto& s = at(scales).layout;
        require(floating(x.dtype()) && floating(projection.output_type) && w.dtype() == DType::u32 &&
                    s.dtype() == DType::u8,
                ErrorCode::unsupported,
                "MXFP8 projection tensor type");
        require(projection.accumulation == Accumulation::f32 ||
                    projection.accumulation == Accumulation::compensated_f32,
                ErrorCode::invalid_argument,
                "MXFP8 projection accumulation mode");
        require(projection.order == ProjectionOrder::backend_default,
                ErrorCode::unsupported,
                "MXFP8 uses its own projection order");
        require(writeback == Mxfp8Writeback::f32 || writeback == Mxfp8Writeback::bf16_rounded_f32,
                ErrorCode::invalid_argument,
                "Unknown MXFP8 writeback");
        require(writeback != Mxfp8Writeback::bf16_rounded_f32 || projection.output_type == DType::f32,
                ErrorCode::invalid_argument,
                "MXFP8 rounded writeback uses F32 storage");
        const auto a = x.axes(), b = w.axes(), c = s.axes();
        require(a.size() == 2 && b.size() == 2 && c.size() == 2,
                ErrorCode::invalid_argument,
                "MXFP8 projection requires matrices");
        const auto k = a[1].extent;
        require(k % 32 == 0 && b[1].extent == k / 4 && c[1].extent == k / 32 && b[0].extent == c[0].extent,
                ErrorCode::invalid_argument,
                "MXFP8 code and scale geometry");
        return add_operation(Layout::dense(projection.output_type, std::array{a[0].extent, b[0].extent}),
                             [&](TensorId id) { return MatmulMxfp8{input, codes, scales, id, projection, writeback}; });
    });
}

Result<TensorId> Graph::binary(TensorId left, TensorId right, BinaryOp operation) {
    return attempt([&] {
        const auto& a = at(left).layout;
        const auto& b = at(right).layout;
        require(operation == BinaryOp::add || operation == BinaryOp::multiply,
                ErrorCode::unsupported,
                "Unknown tensor binary operation");
        require(a.dtype() == b.dtype() && floating(a.dtype()), ErrorCode::unsupported, "Tensor binary operand types");
        require(std::ranges::equal(a.axes(), b.axes(), {}, &Axis::extent, &Axis::extent),
                ErrorCode::invalid_argument,
                "Tensor binary operand shape");
        std::vector<uint64_t> shape;
        shape.reserve(a.axes().size());
        for (const auto axis : a.axes()) {
            shape.push_back(axis.extent);
        }
        return add_operation(Layout::dense(a.dtype(), shape),
                             [&](TensorId id) { return Binary{left, right, id, operation}; });
    });
}

Result<TensorId> Graph::scale_rows(TensorId input, TensorId scales, RowScaleMath math) {
    return attempt([&] {
        const auto& x = at(input).layout;
        const auto& s = at(scales).layout;
        require(x.dtype() == DType::f32 && s.dtype() == DType::f32,
                ErrorCode::unsupported,
                "Row scaling requires F32 operands");
        require(math == RowScaleMath::f32 || math == RowScaleMath::routing_probability,
                ErrorCode::invalid_argument,
                "Unknown row scale arithmetic");
        const auto axes = x.axes();
        require(axes.size() > 1 &&
                    std::ranges::equal(axes.first(axes.size() - 1), s.axes(), {}, &Axis::extent, &Axis::extent),
                ErrorCode::invalid_argument,
                "Row scale shape differs from leading input axes");
        std::vector<uint64_t> shape;
        shape.reserve(axes.size());
        std::ranges::transform(axes, std::back_inserter(shape), &Axis::extent);
        return add_operation(Layout::dense(DType::f32, shape),
                             [&](TensorId output) { return ScaleRows{input, scales, output, math}; });
    });
}

Result<TensorId> Graph::rms_norm(TensorId input, std::optional<TensorId> gain, RmsOptions options) {
    return attempt([&] {
        const auto& x = at(input).layout;
        require(floating(x.dtype()), ErrorCode::unsupported, "RMS input type");
        require(std::isfinite(options.epsilon) && options.epsilon > 0.f, ErrorCode::invalid_argument, "RMS epsilon");
        require(options.gain == RmsGain::ordinary || (options.gain == RmsGain::centered && gain),
                ErrorCode::invalid_argument,
                "RMS gain mode");
        switch (options.math) {
        case RmsMath::qwen_f32:
        case RmsMath::qwen_compensated:
            require(options.gain == RmsGain::ordinary && (options.math != RmsMath::qwen_compensated || gain),
                    ErrorCode::unsupported,
                    "Qwen RMS supports ordinary gain");
            break;
        case RmsMath::sequential_f32:
        case RmsMath::arm_cascade_f32:
        case RmsMath::f64_sum:
        case RmsMath::grouped_bf16:
            break;
        default:
            fail(ErrorCode::invalid_argument, "RMS arithmetic profile");
        }
        if (gain) {
            const auto& w = at(*gain).layout;
            require(floating(w.dtype()), ErrorCode::unsupported, "RMS gain type");
            require(w.axes().size() == 1 && w.axes()[0].extent == x.axes().back().extent,
                    ErrorCode::invalid_argument,
                    "RMS gain extent");
        }
        std::vector<uint64_t> shape;
        shape.reserve(x.axes().size());
        for (const auto axis : x.axes()) {
            shape.push_back(axis.extent);
        }
        return add_operation(Layout::dense(x.dtype(), shape),
                             [&](TensorId output) { return RmsNorm{input, output, gain, options}; });
    });
}

Result<TensorId> Graph::cast(TensorId input, FloatCast conversion) {
    return attempt([&] {
        const auto& source = at(input).layout;
        require(source.dtype() == DType::f32, ErrorCode::unsupported, "Tensor conversion requires F32 input");
        const auto target = [&] {
            switch (conversion) {
            case FloatCast::f16_storage:
                return DType::f16;
            case FloatCast::bf16_storage:
                return DType::bf16;
            case FloatCast::bf16_rounded_f32:
                return DType::f32;
            }
            fail(ErrorCode::invalid_argument, "Unknown tensor conversion");
        }();
        std::vector<uint64_t> shape;
        shape.reserve(source.axes().size());
        for (const auto axis : source.axes()) {
            shape.push_back(axis.extent);
        }
        return add_operation(Layout::dense(target, shape),
                             [&](TensorId output) { return Cast{input, output, conversion}; });
    });
}

Result<SplitHalvesOutput> Graph::split_halves(TensorId input) {
    return attempt([&] {
        const auto& layout = at(input).layout;
        require(floating(layout.dtype()), ErrorCode::unsupported, "Split halves requires floating storage");
        const auto axes = layout.axes();
        require(axes.back().extent % 2 == 0, ErrorCode::invalid_argument, "Split halves requires an even last axis");
        std::vector<uint64_t> shape;
        shape.reserve(axes.size());
        for (const auto& axis : axes) {
            shape.push_back(axis.extent);
        }
        shape.back() /= 2;
        const auto half = Layout::dense(layout.dtype(), shape);
        const auto ids = add_operation(
            std::array{half, half}, [&](const auto& outputs) { return SplitHalves{input, {outputs[0], outputs[1]}}; });
        return SplitHalvesOutput{ids[0], ids[1]};
    });
}

Result<TensorId> Graph::embedding(TensorId weights, TensorId indices, std::optional<TensorId> scales) {
    return attempt([&] {
        const auto& w = at(weights).layout;
        const auto& ids = at(indices).layout;
        require(w.axes().size() == 2 && ids.axes().size() == 1 && ids.dtype() == DType::u32,
                ErrorCode::invalid_argument,
                "Embedding weight shape or token indices");
        require(scales ? w.dtype() == DType::u32 : floating(w.dtype()) || w.dtype() == DType::q8_0,
                ErrorCode::unsupported,
                "Embedding weight storage");
        auto width = w.axes()[1].extent;
        if (scales) {
            const auto& s = at(*scales).layout;
            width = checked_mul(width, 4);
            require(s.dtype() == DType::u8 && s.axes().size() == 2 && s.axes()[0].extent == w.axes()[0].extent &&
                        width % 32 == 0 && s.axes()[1].extent == width / 32,
                    ErrorCode::invalid_argument,
                    "Embedding MXFP8 scales");
        }
        return add_operation(Layout::dense(DType::f32, std::array{ids.axes()[0].extent, width}),
                             [&](TensorId output) { return Embedding{weights, indices, output, scales}; });
    });
}

Result<TensorId> Graph::rope(TensorId input, TensorId positions, RopeOptions options) {
    return attempt([&] {
        const auto& x = at(input).layout;
        const auto& p = at(positions).layout;
        const auto axes = x.axes();
        require(axes.size() == 3 && p.axes().size() == 1 && p.dtype() == DType::u32 &&
                    p.axes()[0].extent == (options.consecutive_positions ? 1u : axes[0].extent),
                ErrorCode::invalid_argument,
                "RoPE activation or position shape");
        require(floating(x.dtype()), ErrorCode::unsupported, "RoPE activation type");
        require(options.width > 0 && options.width <= axes[2].extent && options.width % 2 == 0,
                ErrorCode::invalid_argument,
                "RoPE rotary width");
        require((options.pairing == RotaryPairing::split_halves || options.pairing == RotaryPairing::interleaved) &&
                    (options.products == RotaryProducts::separate || options.products == RotaryProducts::fused),
                ErrorCode::invalid_argument,
                "RoPE math options");
        if (const auto* table = std::get_if<TensorId>(&options.phase)) {
            const auto& phase = at(*table).layout;
            require(phase.dtype() == DType::f32 && phase.axes().size() == 2 && phase.axes()[1].extent == options.width,
                    ErrorCode::invalid_argument,
                    "RoPE phase table shape");
        } else {
            const auto base = std::get<float>(options.phase);
            require(std::isfinite(base) && base > 0.f, ErrorCode::invalid_argument, "RoPE frequency base");
        }
        if (options.math != RotaryMath::standard) {
            const auto* base = std::get_if<float>(&options.phase);
            require((options.math == RotaryMath::native_bf16 || options.math == RotaryMath::eager_bf16) &&
                        x.dtype() == DType::f32 && (axes[1].extent == 2 || axes[1].extent == 32) &&
                        axes[2].extent == 128 && options.width == 128 && base && *base == 500000.f &&
                        options.pairing == RotaryPairing::split_halves && options.products == RotaryProducts::separate,
                    ErrorCode::unsupported,
                    "BF16 RoPE requires 128-wide BF16 carriers, split halves and base 500000");
        }
        return add_operation(Layout::dense(x.dtype(), std::array{axes[0].extent, axes[1].extent, axes[2].extent}),
                             [&](TensorId output) { return Rope{input, positions, output, options}; });
    });
}

Result<TensorId>
Graph::causal_attention(TensorId query, AttentionCache cache, float scale, DType output_type, AttentionMath math) {
    return attempt([&] {
        const auto& q = at(query).layout;
        const auto& keys = at(cache.keys).layout;
        const auto& values = at(cache.values).layout;
        const auto& pending_keys = at(cache.pending_keys).layout;
        const auto& pending_values = at(cache.pending_values).layout;
        const auto& pos = at(cache.positions).layout;
        const auto a = q.axes(), k = keys.axes(), v = values.axes(), pk = pending_keys.axes(),
                   pv = pending_values.axes(), p = pos.axes();
        require(floating(q.dtype()) && floating(keys.dtype()) && floating(values.dtype()) && floating(output_type) &&
                    pending_keys.dtype() == keys.dtype() && pending_values.dtype() == values.dtype(),
                ErrorCode::unsupported,
                "Attention tensor type");
        require(a.size() == 3 && k.size() == 3 && v.size() == 3 && pk.size() == 3 && pv.size() == 3 &&
                    pos.dtype() == DType::u32 && p.size() == 1,
                ErrorCode::invalid_argument,
                "Attention tensor rank");
        require(k[0].extent == v[0].extent && k[1].extent == v[1].extent && a[1].extent % k[1].extent == 0 &&
                    a[2].extent == k[2].extent && pk[0].extent == a[0].extent && pv[0].extent == a[0].extent &&
                    pk[1].extent == k[1].extent && pv[1].extent == v[1].extent && pk[2].extent == k[2].extent &&
                    pv[2].extent == v[2].extent && p[0].extent == (cache.consecutive_positions ? 1u : a[0].extent),
                ErrorCode::invalid_argument,
                "Attention head or position geometry");
        require(std::isfinite(scale) && scale > 0.f && cache.window <= k[0].extent &&
                    (cache.layout == KvLayout::linear || (cache.layout == KvLayout::ring && cache.window != 0)),
                ErrorCode::invalid_argument,
                "Attention window or scale");
        if (math == AttentionMath::sdk_f32_128) {
            require(q.dtype() == DType::f32 && keys.dtype() == DType::f32 && values.dtype() == DType::f32 &&
                        output_type == DType::f32 && a[2].extent == 128 && v[2].extent == 128 && k[0].extent <= 4096 &&
                        a[0].extent <= k[0].extent && cache.layout == KvLayout::linear && cache.window == 0 &&
                        scale == sdk128_attention_scale,
                    ErrorCode::unsupported,
                    "SDK attention requires 128-wide F32 Q/K/V and full linear KV");
        } else if (math == AttentionMath::qwen_arm_f16) {
            require(q.dtype() == DType::f16 && keys.dtype() == DType::f16 && values.dtype() == DType::f16 &&
                        output_type == DType::f32 && a[0].extent == 1 && a[2].extent == 256 && v[2].extent == 256 &&
                        k[0].extent <= 4096 && a[1].extent <= std::numeric_limits<uint32_t>::max() / 4096 &&
                        cache.layout == KvLayout::linear && cache.window == 0 && scale == qwen_arm_attention_scale,
                    ErrorCode::unsupported,
                    "Qwen ARM attention requires single-token F16 Q/K/V and full linear KV");
        } else if (math == AttentionMath::tiled_sdpa_bf16) {
            require(q.dtype() == DType::f32 && keys.dtype() == DType::f16 && values.dtype() == DType::f16 &&
                        output_type == DType::f32 && a[2].extent == v[2].extent && a[2].extent <= 256 &&
                        a[2].extent % 32 == 0 && cache.layout == KvLayout::linear && cache.window == 0 &&
                        cache.consecutive_positions,
                    ErrorCode::unsupported,
                    "Tiled SDPA requires F32 queries, equal-width F16 K/V heads and consecutive linear positions");
        } else if (math != AttentionMath::ieee_f32) {
            require(math == AttentionMath::split_sdpa_bf16 && q.dtype() == DType::bf16 && keys.dtype() == DType::bf16 &&
                        values.dtype() == DType::bf16 && output_type == DType::f32 && a[0].extent == 1 &&
                        a[1].extent == 32 && k[1].extent == 2 && k[2].extent == 128 && v[2].extent == 128 &&
                        k[0].extent <= 4096 &&
                        (cache.layout == KvLayout::ring ? cache.window == k[0].extent : cache.window == 0),
                    ErrorCode::unsupported,
                    "BF16 SDPA requires single-token BF16 Q/K/V and complete physical slots");
        }
        return add_operation(Layout::dense(output_type, std::array{a[0].extent, a[1].extent, v[2].extent}),
                             [&](TensorId output) { return CausalAttention{query, output, cache, scale, math}; });
    });
}

Result<SnapshotAttentionOutput> Graph::snapshot_attention(SnapshotAttentionInput input, AttentionMath math) {
    return attempt([&] {
        const auto& q = at(input.query).layout;
        const auto& k = at(input.keys).layout;
        const auto& v = at(input.values).layout;
        const auto& count = at(input.count).layout;
        const auto& scale = at(input.scale).layout;
        const auto a = q.axes(), b = k.axes(), c = v.axes();
        require(math == AttentionMath::split_sdpa_bf16 && q.dtype() == DType::f32 && k.dtype() == DType::f32 &&
                    v.dtype() == DType::f32,
                ErrorCode::unsupported,
                "Snapshot attention requires BF16 SDPA and F32 host carriers");
        require(a.size() == 3 && b.size() == 3 && c.size() == 3 && a[0].extent == 1 && a[1].extent == 32 &&
                    a[2].extent == 128 && b[0].extent <= 4096 && b[1].extent == 2 && b[2].extent == 128 &&
                    c[0].extent == b[0].extent && c[1].extent == 2 && c[2].extent == 128 &&
                    count.dtype() == DType::u32 && count.axes().size() == 1 && count.axes()[0].extent == 1 &&
                    scale.dtype() == DType::f32 && scale.axes().size() == 1 && scale.axes()[0].extent == 1,
                ErrorCode::invalid_argument,
                "Snapshot attention tensor geometry");
        const auto out = Layout::dense(DType::f32, std::array<uint64_t, 3>{1, 32, 128});
        const auto ids = add_operation(std::array{out, out}, [&](const auto& outputs) {
            return SnapshotAttention{input, {outputs[0], outputs[1]}, math};
        });
        return SnapshotAttentionOutput{ids[0], ids[1]};
    });
}

Result<CausalConvOutput> Graph::causal_conv1d(TensorId input, TensorId weight, TensorId history, CausalConvMath math) {
    return attempt([&] {
        const auto& x = at(input).layout;
        const auto& w = at(weight).layout;
        const auto& h = at(history).layout;
        require(x.dtype() == DType::f32 &&
                    (w.dtype() == DType::f32 || (math == CausalConvMath::separate_f32 && w.dtype() == DType::bf16)) &&
                    h.dtype() == DType::f32,
                ErrorCode::unsupported,
                "Causal convolution storage types");
        const auto a = x.axes(), b = w.axes(), state = h.axes();
        require(a.size() == 2 && b.size() == 2 && state.size() == 2 && a[1].extent == b[0].extent &&
                    b[0].extent == state[0].extent && state[1].extent == b[1].extent - 1,
                ErrorCode::invalid_argument,
                "Causal convolution channel or history geometry");
        require(math == CausalConvMath::separate_f32 || (math == CausalConvMath::qwen_silu && b[1].extent == 4),
                ErrorCode::unsupported,
                "Causal convolution arithmetic");
        const auto outputs = add_operation(
            std::array{Layout::dense(DType::f32, std::array{a[0].extent, a[1].extent}),
                       Layout::dense(DType::f32, std::array{state[0].extent, state[1].extent})},
            [&](const auto& ids) { return CausalConv1d{input, weight, history, {ids[0], ids[1]}, math}; });
        return CausalConvOutput{outputs[0], outputs[1]};
    });
}

Result<GdnGateOutput> Graph::gdn_gates(GdnGateInputs input) {
    return attempt([&] {
        const auto& alpha = at(input.alpha).layout;
        const auto& logits = at(input.beta_logits).layout;
        const auto& bias = at(input.dt_bias).layout;
        const auto& a = at(input.negative_a).layout;
        for (const auto* operand : {&alpha, &logits, &bias, &a}) {
            require(operand->dtype() == DType::f32, ErrorCode::unsupported, "GDN gates require F32");
        }
        const auto shape = alpha.axes(), bias_shape = bias.axes();
        require(shape.size() == 2 && bias_shape.size() == 1 && bias_shape[0].extent == shape[1].extent &&
                    std::ranges::equal(shape, logits.axes(), {}, &Axis::extent, &Axis::extent) &&
                    std::ranges::equal(bias_shape, a.axes(), {}, &Axis::extent, &Axis::extent),
                ErrorCode::invalid_argument,
                "GDN gates head geometry");
        require(input.math == GdnGateMath::stable || input.math == GdnGateMath::arm_reference ||
                    input.math == GdnGateMath::qwen_reference,
                ErrorCode::invalid_argument,
                "GDN gate arithmetic profile");
        const bool paired = input.storage == DecayStorage::compensated_f32;
        require(input.storage == DecayStorage::f32 || (paired && input.math == GdnGateMath::qwen_reference),
                ErrorCode::unsupported,
                "GDN compensated decay requires Qwen reference arithmetic");
        const auto tokens = shape[0].extent, heads = shape[1].extent;
        const auto plane = Layout::dense(DType::f32, std::array{tokens, heads});
        auto decay = paired ? Layout::dense(DType::f32, std::array{tokens, heads, uint64_t{2}}) : plane;
        const auto [log, beta, d] = add_operation(std::array{plane, plane, std::move(decay)}, [&](const auto& ids) {
            return GdnGates{input, {ids[0], ids[1], ids[2]}};
        });
        return GdnGateOutput{log, beta, d};
    });
}

Result<GdnQkv> Graph::gdn_qkv_norm(TensorId input, GdnNormOptions options) {
    return attempt([&] {
        const auto& x = at(input).layout;
        require(x.dtype() == DType::f32, ErrorCode::unsupported, "GDN Q/K normalization requires F32");
        const auto axes = x.axes();
        const auto [kh, vh, epsilon, math] = options;
        require(kh && vh && vh % kh == 0 && axes.size() == 3 && axes[1].extent == static_cast<uint64_t>(kh) * 2 + vh &&
                    axes[2].extent == 128,
                ErrorCode::invalid_argument,
                "GDN Q/K normalization head geometry");
        require(math == GdnNormMath::sequential_f32 || math == GdnNormMath::f64_sum ||
                    math == GdnNormMath::qwen_reference,
                ErrorCode::invalid_argument,
                "GDN Q/K normalization arithmetic");
        require(std::isfinite(epsilon) && epsilon > 0.f &&
                    (math != GdnNormMath::f64_sum || std::bit_cast<uint32_t>(epsilon) > 64),
                ErrorCode::invalid_argument,
                "GDN Q/K normalization epsilon");
        const auto q = Layout::dense(DType::f32, std::array{axes[0].extent, static_cast<uint64_t>(kh), uint64_t{128}});
        auto v = Layout::dense(DType::f32, std::array{axes[0].extent, static_cast<uint64_t>(vh), uint64_t{128}});
        const auto result = add_operation(std::array{q, q, std::move(v)}, [&](const auto& ids) {
            return GdnQkvNorm{input, {ids[0], ids[1], ids[2]}, options};
        });
        return GdnQkv{result[0], result[1], result[2]};
    });
}

Result<GatedDeltaOutput> Graph::gated_delta(GatedDeltaInputs input) {
    return attempt([&] {
        const auto& query = at(input.query).layout;
        const auto& key = at(input.key).layout;
        const auto& val = at(input.value).layout;
        const auto& decay = at(input.decay).layout;
        const auto& beta = at(input.beta).layout;
        const auto& state = at(input.initial_state).layout;
        const auto q = query.axes(), k = key.axes(), v = val.axes(), d = decay.axes(), b = beta.axes(),
                   s = state.axes();
        for (const auto* layout : {&query, &key, &val, &decay, &beta, &state}) {
            require(layout->dtype() == DType::f32, ErrorCode::unsupported, "Gated delta requires F32 operands");
        }
        require(q.size() == 3 && v.size() == 3 && s.size() == 3 && b.size() == 2 &&
                    std::ranges::equal(q, k, {}, &Axis::extent, &Axis::extent),
                ErrorCode::invalid_argument,
                "Gated delta query, key or state shape");
        require(q[0].extent == v[0].extent && v[1].extent % q[1].extent == 0 && b[0].extent == v[0].extent &&
                    b[1].extent == v[1].extent && s[0].extent == v[1].extent && s[1].extent == v[2].extent &&
                    s[2].extent == q[2].extent,
                ErrorCode::invalid_argument,
                "Gated delta head or state shape");
        const bool paired = input.decay_storage == DecayStorage::compensated_f32;
        require(input.math == GatedDeltaMath::fma16 || input.math == GatedDeltaMath::qwen_reference ||
                    input.math == GatedDeltaMath::qwen_reference_vector,
                ErrorCode::invalid_argument,
                "Gated delta arithmetic");
        require(!paired || input.math != GatedDeltaMath::fma16,
                ErrorCode::unsupported,
                "Compensated decay requires Qwen delta arithmetic");
        require((paired || input.decay_storage == DecayStorage::f32) && d.size() == (paired ? 3u : 2u) &&
                    d[0].extent == v[0].extent && d[1].extent == v[1].extent && (!paired || d[2].extent == 2),
                ErrorCode::invalid_argument,
                "Gated delta decay shape");
        auto output_layout = Layout::dense(DType::f32, std::array{v[0].extent, v[1].extent, v[2].extent});
        auto state_layout = Layout::dense(DType::f32, std::array{s[0].extent, s[1].extent, s[2].extent});
        const auto [out, next] = add_operation(std::array{std::move(output_layout), std::move(state_layout)},
                                               [&](const auto& ids) { return GatedDelta{input, {ids[0], ids[1]}}; });
        return GatedDeltaOutput{out, next};
    });
}

Result<TensorId> Graph::argmax(TensorId input) {
    return attempt([&] {
        const auto& layout = at(input).layout;
        const auto dims = layout.axes();
        require(floating(layout.dtype()), ErrorCode::unsupported, "Argmax needs a floating input");
        require(dims.back().extent <= std::numeric_limits<uint32_t>::max(),
                ErrorCode::unsupported,
                "Argmax index exceeds U32 range");
        std::vector<uint64_t> shape;
        shape.reserve(std::max<size_t>(1, dims.size() - 1));
        for (const auto axis : dims.first(dims.size() - 1)) {
            shape.push_back(axis.extent);
        }
        if (shape.empty()) {
            shape.push_back(1);
        }
        return add_operation(Layout::dense(DType::u32, shape), [&](TensorId output) { return Argmax{input, output}; });
    });
}

Result<RoutingOutput> Graph::route(TensorId logits, Routing routing) {
    return attempt([&] {
        const auto& input = at(logits).layout;
        require(input.dtype() == DType::f32, ErrorCode::unsupported, "Routing requires F32 logits");
        const auto dims = input.axes();
        require(dims.size() == 2, ErrorCode::invalid_argument, "Routing requires [T,E] logits");
        detail::validate_routing(
            dims[1].extent, routing, "Tensor routing top-k or expert count", "Tensor routing weight policy");
        const std::array<uint64_t, 2> slots{dims[0].extent, routing.top_k};
        const auto [prob, weight, experts] =
            add_operation(std::array{Layout::dense(DType::f32, std::array{dims[0].extent, dims[1].extent}),
                                     Layout::dense(DType::f32, slots),
                                     Layout::dense(DType::u32, slots)},
                          [&](const auto& ids) { return Route{logits, {ids[0], ids[1], ids[2]}, routing}; });
        return RoutingOutput{prob, weight, experts};
    });
}

Result<TensorId> Graph::activate(TensorId input, ActivationSpec spec, std::optional<TensorId> other) {
    return attempt([&] {
        const auto& x = at(input).layout;
        const auto operation = spec.operation;
        const bool silu = operation == ActivationOp::silu, sigmoid = operation == ActivationOp::sigmoid,
                   swiglu = operation == ActivationOp::swiglu;
        require(x.dtype() == DType::f32, ErrorCode::unsupported, "Activation requires an F32 tensor");
        switch (spec.math) {
        case ActivationMath::stable_bits:
            require(silu, ErrorCode::unsupported, "Stable activation requires SiLU");
            break;
        case ActivationMath::arm_reference:
            require(silu || sigmoid, ErrorCode::unsupported, "ARM activation requires SiLU or sigmoid");
            break;
        case ActivationMath::qwen_reference:
            require(silu || sigmoid || swiglu, ErrorCode::unsupported, "Qwen reference activation");
            break;
        default:
            fail(ErrorCode::invalid_argument, "Unknown activation math profile");
        }
        require(other.has_value() == swiglu, ErrorCode::invalid_argument, "Activation operand count");
        if (other) {
            const auto& rhs = at(*other).layout;
            require(rhs.dtype() == x.dtype() &&
                        std::ranges::equal(rhs.axes(), x.axes(), {}, &Axis::extent, &Axis::extent),
                    ErrorCode::invalid_argument,
                    "SwiGLU operand shape or storage");
        }
        std::vector<uint64_t> shape;
        shape.reserve(x.axes().size());
        for (const auto axis : x.axes()) {
            shape.push_back(axis.extent);
        }
        return add_operation(Layout::dense(DType::f32, shape),
                             [&](TensorId output) { return Activate{input, output, other, spec}; });
    });
}

Result<void> Graph::output(TensorId id) {
    return attempt([&] {
               (void)at(id);
               require(std::ranges::find(outputs_, id) == outputs_.end(),
                       ErrorCode::invalid_argument,
                       "Duplicate tensor output");
               outputs_.push_back(id);
               return true;
           })
        .transform([](bool) {});
}

Result<std::reference_wrapper<const Value>> Graph::value(TensorId id) const {
    return attempt([&] { return std::cref(at(id)); });
}

} // namespace engine::tensor
