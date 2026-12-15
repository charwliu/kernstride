/** @file @brief 把语义张量绑定到模型既有的 Metal 执行计划资源。 */
#pragma once
#include <algorithm>
#include <array>

#include "kernstride/graph.hpp"
#include "kernstride/tensor.hpp"

namespace engine::gpu::detail {

/** @brief 在模型建图时建立张量与物理资源的对应，保持模型的状态和资源提交顺序。 */
class ModelTensorBindings {
    using R = graph::ResourceId;
    const graph::Description& description_;
    tensor::Graph tensors_;
    std::vector<std::optional<tensor::TensorId>> by_resource_;
    std::vector<std::optional<R>> by_storage_;

    template <class T>
    static T take(Result<T> result) {
        if (!result) {
            fail_owned(std::move(result).error());
        }
        return std::move(*result);
    }

    const tensor::Value& value(tensor::TensorId id) const {
        return take(tensors_.value(id)).get();
    }

    R resource(tensor::TensorId id) const {
        const auto index = value(id).storage.index();
        require(index < by_storage_.size() && by_storage_[index].has_value(),
                ErrorCode::invalid_argument,
                "Model tensor has no physical resource");
        return *by_storage_[index];
    }

    tensor::TensorId bind(R id, DType dtype, std::span<const uint64_t> shape) {
        require(id < description_.resources.size(), ErrorCode::bounds, "Model tensor resource ID");
        if (id < by_resource_.size() && by_resource_[id]) {
            const auto old = *by_resource_[id];
            const auto& layout = value(old).layout;
            require(layout.dtype() == dtype, ErrorCode::invalid_argument, "Model tensor storage type changed");
            if (std::ranges::equal(layout.axes(), shape, {}, &tensor::Axis::extent)) {
                return old;
            }
            return take(tensors_.reshape(old, shape));
        }
        auto layout = take(tensor::Layout::contiguous(dtype, shape));
        require(layout.byte_span() == description_.resources[id].bytes,
                ErrorCode::invalid_argument,
                "Model tensor layout differs from resource size");
        const auto tensor = take(tensors_.input(std::move(layout)));
        assign(tensor, id);
        return tensor;
    }

    tensor::TensorId index_view(R resource, uint64_t offset, uint64_t count) {
        const auto words = description_.resources.at(resource).bytes / sizeof(uint32_t);
        const auto input = bind(resource, DType::u32, std::array{words});
        return take(tensors_.view(input, std::array{offset}, std::array{count}));
    }

public:
    explicit ModelTensorBindings(const graph::Description& description) : description_(description) {
    }

    /** @brief 由语义运算产生的输出绑定到模型为该输出分配的资源。 */
    void assign(tensor::TensorId id, R output) {
        const auto& result = value(id);
        require(output < description_.resources.size() && result.offset_bytes == 0 &&
                    result.layout.byte_span() == description_.resources[output].bytes,
                ErrorCode::invalid_argument,
                "Model tensor output size");
        if (output >= by_resource_.size()) {
            by_resource_.resize(size_t(output) + 1);
        }
        const auto root = result.storage.index();
        if (root >= by_storage_.size()) {
            by_storage_.resize(root + 1);
        }
        require(!by_resource_[output] && !by_storage_[root], ErrorCode::invalid_argument, "Model tensor bound twice");
        by_resource_[output] = id;
        by_storage_[root] = output;
    }

    struct ExpertSlot {
        R resource;
        uint32_t experts;
        uint32_t slots;
        uint32_t slot;
    };

    struct Projection {
        tensor::TensorId output;
        R weights, activation;
        std::optional<ExpertSlot> experts;
        uint32_t rows, columns;
        tensor::Projection arithmetic;
    };

    /** @brief 建立普通或固定专家槽投影。固定槽是完整路由张量的视图。 */
    Projection project(R weights, R activation, DType storage, uint32_t tokens, uint32_t rows, uint32_t columns,
                       std::optional<ExpertSlot> expert = {}, tensor::Projection arithmetic = {},
                       DType activation_type = DType::f32) {
        const auto x = bind(activation, activation_type, std::array<uint64_t, 2>{tokens, columns});
        if (expert) {
            const auto w = bind(weights, storage, std::array<uint64_t, 3>{expert->experts, rows, columns});
            const auto ids = bind(expert->resource, DType::u32, std::array<uint64_t, 2>{tokens, expert->slots});
            const auto slot =
                take(tensors_.view(ids, std::array<uint64_t, 2>{0, expert->slot}, std::array<uint64_t, 2>{tokens, 1}));
            const auto output = take(tensors_.matmul_id(x, w, slot, arithmetic));
            const auto& op = std::get<tensor::MatmulId>(tensors_.operations().back());
            const auto out = take(tensors_.reshape(output, std::array<uint64_t, 2>{tokens, rows}));
            const auto& dims = value(op.weight).layout.axes();
            return {out,
                    resource(op.weight),
                    resource(op.input),
                    ExpertSlot{resource(op.experts),
                               static_cast<uint32_t>(dims[0].extent),
                               expert->slots,
                               static_cast<uint32_t>(value(op.experts).offset_bytes / sizeof(uint32_t))},
                    static_cast<uint32_t>(dims[1].extent),
                    static_cast<uint32_t>(dims[2].extent),
                    op.projection};
        }
        const auto w = bind(weights, storage, std::array<uint64_t, 2>{rows, columns});
        const auto output = take(tensors_.matmul(x, w, arithmetic));
        const auto& op = std::get<tensor::Matmul>(tensors_.operations().back());
        const auto dims = value(op.weight).layout.axes();
        return {output,
                resource(op.weight),
                resource(op.input),
                {},
                static_cast<uint32_t>(dims[0].extent),
                static_cast<uint32_t>(dims[1].extent),
                op.projection};
    }

    struct Mxfp8Projection {
        tensor::TensorId output;
        R input, codes, scales;
        uint32_t rows, columns;
    };

    struct ExpertProjection {
        tensor::TensorId output;
        R weights, activation, indices;
        uint32_t rows, columns, experts, slots;
        tensor::Projection arithmetic;
    };

    ExpertProjection
    project_experts(R weights, R activation, R indices, DType storage, uint32_t tokens, uint32_t rows, uint32_t columns,
                    uint32_t experts, uint32_t slots, bool per_slot_input, DType activation_type = DType::f32,
                    tensor::Projection arithmetic = {}) {
        const auto x = per_slot_input
                           ? bind(activation, activation_type, std::array<uint64_t, 3>{tokens, slots, columns})
                           : bind(activation, activation_type, std::array<uint64_t, 2>{tokens, columns});
        const auto w = bind(weights, storage, std::array<uint64_t, 3>{experts, rows, columns});
        const auto ids = bind(indices, DType::u32, std::array<uint64_t, 2>{tokens, slots});
        const auto output = take(tensors_.matmul_id(x, w, ids, arithmetic));
        const auto& op = std::get<tensor::MatmulId>(tensors_.operations().back());
        const auto weight_axes = value(op.weight).layout.axes();
        return {output,
                resource(op.weight),
                resource(op.input),
                resource(op.experts),
                static_cast<uint32_t>(weight_axes[1].extent),
                static_cast<uint32_t>(weight_axes[2].extent),
                static_cast<uint32_t>(weight_axes[0].extent),
                static_cast<uint32_t>(value(op.experts).layout.axes()[1].extent),
                op.projection};
    }

    Mxfp8Projection project_mxfp8(R codes, R scales, R input, uint32_t tokens, uint32_t rows, uint32_t columns) {
        const auto x = bind(input, DType::f32, std::array<uint64_t, 2>{tokens, columns});
        const auto w = bind(codes, DType::u32, std::array<uint64_t, 2>{rows, columns / 4});
        const auto s = bind(scales, DType::u8, std::array<uint64_t, 2>{rows, columns / 32});
        const auto output = take(tensors_.matmul_mxfp8(x, w, s));
        const auto& op = std::get<tensor::MatmulMxfp8>(tensors_.operations().back());
        return {output,
                resource(op.input),
                resource(op.codes),
                resource(op.scales),
                static_cast<uint32_t>(value(op.output).layout.axes()[1].extent),
                static_cast<uint32_t>(value(op.input).layout.axes()[1].extent)};
    }

    struct Binary {
        tensor::TensorId output;
        R left, right;
        tensor::BinaryOp operation;
        uint32_t width;
    };

    Binary binary(R a, R b, uint32_t tokens, uint32_t width, tensor::BinaryOp operation) {
        const std::array<uint64_t, 2> shape{tokens, width};
        const auto left = bind(a, DType::f32, shape);
        const auto right = bind(b, DType::f32, shape);
        const auto output = take(tensors_.binary(left, right, operation));
        const auto& op = std::get<tensor::Binary>(tensors_.operations().back());
        return {output,
                resource(op.left),
                resource(op.right),
                op.operation,
                static_cast<uint32_t>(value(output).layout.axes().back().extent)};
    }

    struct RmsNorm {
        tensor::TensorId output;
        R input;
        std::optional<R> gain;
        uint32_t rows, width;
        tensor::RmsOptions options;
    };

    RmsNorm rms_norm(R input, std::optional<R> gain, uint32_t rows, uint32_t width, tensor::RmsOptions options) {
        const auto x = bind(input, DType::f32, std::array<uint64_t, 2>{rows, width});
        const auto w = gain ? std::optional{bind(*gain, DType::f32, std::array<uint64_t, 1>{width})} : std::nullopt;
        const auto output = take(tensors_.rms_norm(x, w, options));
        const auto& op = std::get<tensor::RmsNorm>(tensors_.operations().back());
        const auto axes = value(op.output).layout.axes();
        return {output,
                resource(op.input),
                op.gain ? std::optional{resource(*op.gain)} : std::nullopt,
                static_cast<uint32_t>(axes[0].extent),
                static_cast<uint32_t>(axes[1].extent),
                op.options};
    }

    struct Cast {
        tensor::TensorId output;
        R input;
        uint32_t count;
    };

    Cast cast(R input, uint32_t count, tensor::FloatCast conversion) {
        const auto x = bind(input, DType::f32, std::array<uint64_t, 1>{count});
        const auto output = take(tensors_.cast(x, conversion));
        const auto& op = std::get<tensor::Cast>(tensors_.operations().back());
        return {output, resource(op.input), static_cast<uint32_t>(value(op.output).layout.axes()[0].extent)};
    }

    struct Embedding {
        tensor::TensorId output;
        R weights;
        std::optional<R> scales;
        uint32_t width;
    };

    Embedding embedding(R weights, DType storage, uint32_t vocab, uint32_t width, R input, uint32_t token_offset,
                        uint32_t tokens, std::optional<R> scales = {}) {
        const auto w = bind(weights, storage, std::array<uint64_t, 2>{vocab, scales ? width / 4 : width});
        const auto ids = index_view(input, token_offset, tokens);
        const auto s =
            scales ? std::optional{bind(*scales, DType::u8, std::array<uint64_t, 2>{vocab, width / 32})} : std::nullopt;
        const auto output = take(tensors_.embedding(w, ids, s));
        const auto& op = std::get<tensor::Embedding>(tensors_.operations().back());
        return {output,
                resource(op.weights),
                op.scales ? std::optional{resource(*op.scales)} : std::nullopt,
                static_cast<uint32_t>(value(output).layout.axes().back().extent)};
    }

    tensor::SplitHalvesOutput split_halves(R input, uint32_t tokens, uint32_t heads, uint32_t width) {
        const auto x = bind(input, DType::f32, std::array<uint64_t, 3>{tokens, heads, uint64_t(width) * 2});
        return take(tensors_.split_halves(x));
    }

    struct Rope {
        tensor::TensorId output;
        R input;
        std::optional<R> table;
        uint32_t heads, head_width, rotary_width;
        float base;
        tensor::RotaryMath math;
    };

    Rope rope(R input, R position_packet, uint32_t position_offset, uint32_t tokens, uint32_t heads,
              uint32_t head_width, uint32_t rotary_width, float base, std::optional<R> table = {},
              uint32_t capacity = 0, tensor::RotaryProducts products = tensor::RotaryProducts::separate,
              tensor::RotaryMath math = tensor::RotaryMath::standard) {
        const auto positions = index_view(position_packet, position_offset, 1);
        const auto x = bind(input, DType::f32, std::array<uint64_t, 3>{tokens, heads, head_width});
        std::variant<tensor::TensorId, float> phase{base};
        if (table) {
            phase = bind(*table, DType::f32, std::array<uint64_t, 2>{capacity, rotary_width});
        }
        const auto output = take(tensors_.rope(
            x, positions, {rotary_width, phase, tensor::RotaryPairing::split_halves, products, true, math}));
        const auto& op = std::get<tensor::Rope>(tensors_.operations().back());
        const auto axes = value(op.output).layout.axes();
        const auto* table_id = std::get_if<tensor::TensorId>(&op.options.phase);
        return {output,
                resource(op.input),
                table_id ? std::optional{resource(*table_id)} : std::nullopt,
                static_cast<uint32_t>(axes[1].extent),
                static_cast<uint32_t>(axes[2].extent),
                op.options.width,
                table_id ? 0.f : std::get<float>(op.options.phase),
                op.options.math};
    }

    struct AttentionResources {
        R query, keys, values, pending_keys, pending_values, input;
    };

    struct AttentionShape {
        uint32_t tokens, heads, kv_heads, head_width, capacity;
        DType query_type, kv_type;
    };

    struct Attention {
        tensor::TensorId output;
        R query, keys, values, pending_keys, pending_values;
        uint32_t heads, kv_heads, out_width;
    };

    Attention attention(AttentionResources r, AttentionShape shape, uint32_t position_offset, float scale,
                        uint32_t window = 0, tensor::AttentionMath math = tensor::AttentionMath::ieee_f32) {
        const auto positions = index_view(r.input, position_offset, 1);
        const auto q =
            bind(r.query, shape.query_type, std::array<uint64_t, 3>{shape.tokens, shape.heads, shape.head_width});
        const std::array<uint64_t, 3> cache_shape{shape.capacity, shape.kv_heads, shape.head_width};
        const std::array<uint64_t, 3> current_shape{shape.tokens, shape.kv_heads, shape.head_width};
        const auto keys = bind(r.keys, shape.kv_type, cache_shape);
        const auto values = bind(r.values, shape.kv_type, cache_shape);
        const auto next_k = bind(r.pending_keys, shape.kv_type, current_shape);
        const auto next_v = bind(r.pending_values, shape.kv_type, current_shape);
        const auto output = take(tensors_.causal_attention(q,
                                                           {keys,
                                                            values,
                                                            next_k,
                                                            next_v,
                                                            positions,
                                                            window ? tensor::KvLayout::ring : tensor::KvLayout::linear,
                                                            window,
                                                            true},
                                                           scale,
                                                           DType::f32,
                                                           math));
        const auto& op = std::get<tensor::CausalAttention>(tensors_.operations().back());
        const auto dims = value(op.output).layout.axes();
        const auto kv_heads = value(op.cache.keys).layout.axes()[1].extent;
        return {output,
                resource(op.query),
                resource(op.cache.keys),
                resource(op.cache.values),
                resource(op.cache.pending_keys),
                resource(op.cache.pending_values),
                static_cast<uint32_t>(dims[1].extent),
                static_cast<uint32_t>(kv_heads),
                static_cast<uint32_t>(dims[1].extent * dims[2].extent)};
    }

    struct GateResources {
        R alpha, beta_logits, bias, negative_a;
    };

    struct Gates {
        tensor::GdnGateOutput output;
        GateResources resources;
        tensor::GdnGateMath math;
        tensor::DecayStorage storage;
        uint32_t tokens, heads;
    };

    Gates gdn_gates(GateResources r, uint32_t tokens, uint32_t heads, tensor::GdnGateMath math,
                    tensor::DecayStorage storage) {
        const std::array<uint64_t, 2> shape{tokens, heads};
        const std::array<uint64_t, 1> per_head{heads};
        const auto alpha = bind(r.alpha, DType::f32, shape);
        const auto logits = bind(r.beta_logits, DType::f32, shape);
        const auto bias = bind(r.bias, DType::f32, per_head);
        const auto a = bind(r.negative_a, DType::f32, per_head);
        const auto output = take(tensors_.gdn_gates({alpha, logits, bias, a, math, storage}));
        const auto& input = std::get<tensor::GdnGates>(tensors_.operations().back()).input;
        const auto axes = value(output.log_decay).layout.axes();
        return {
            output,
            {resource(input.alpha), resource(input.beta_logits), resource(input.dt_bias), resource(input.negative_a)},
            input.math,
            input.storage,
            static_cast<uint32_t>(axes[0].extent),
            static_cast<uint32_t>(axes[1].extent)};
    }

    tensor::GdnQkv gdn_qkv_norm(R input, uint32_t tokens, tensor::GdnNormOptions options) {
        const auto heads = uint64_t(options.key_heads) * 2 + options.value_heads;
        const auto mixed = bind(input, DType::f32, std::array<uint64_t, 3>{tokens, heads, 128});
        return take(tensors_.gdn_qkv_norm(mixed, options));
    }

    struct DeltaResources {
        R query, key, value, decay, beta, initial;
    };

    struct Delta {
        tensor::GatedDeltaOutput output;
        DeltaResources resources;
        uint32_t key_heads, value_heads;
    };

    Delta gated_delta(DeltaResources r, uint32_t tokens, uint32_t key_heads, uint32_t value_heads,
                      tensor::DecayStorage storage, tensor::GatedDeltaMath math) {
        const std::array<uint64_t, 3> q_shape{tokens, key_heads, 128};
        const auto query = bind(r.query, DType::f32, q_shape);
        const auto key = bind(r.key, DType::f32, q_shape);
        const auto v = bind(r.value, DType::f32, std::array<uint64_t, 3>{tokens, value_heads, 128});
        const auto beta = bind(r.beta, DType::f32, std::array<uint64_t, 2>{tokens, value_heads});
        const auto decay = storage == tensor::DecayStorage::compensated_f32
                               ? bind(r.decay, DType::f32, std::array<uint64_t, 3>{tokens, value_heads, 2})
                               : bind(r.decay, DType::f32, std::array<uint64_t, 2>{tokens, value_heads});
        const auto initial = bind(r.initial, DType::f32, std::array<uint64_t, 3>{value_heads, 128, 128});
        const auto output = take(tensors_.gated_delta({query, key, v, decay, beta, initial, storage, math}));
        const auto& op = std::get<tensor::GatedDelta>(tensors_.operations().back());
        return {output,
                {resource(op.input.query),
                 resource(op.input.key),
                 resource(op.input.value),
                 resource(op.input.decay),
                 resource(op.input.beta),
                 resource(op.input.initial_state)},
                static_cast<uint32_t>(value(op.input.key).layout.axes()[1].extent),
                static_cast<uint32_t>(value(output.values).layout.axes()[1].extent)};
    }

    struct Argmax {
        tensor::TensorId output;
        R input;
        uint32_t width, tiles;
    };

    Argmax argmax(R input, uint32_t rows, uint32_t width) {
        const auto x = bind(input, DType::f32, std::array<uint64_t, 2>{rows, width});
        const auto output = take(tensors_.argmax(x));
        const auto& op = std::get<tensor::Argmax>(tensors_.operations().back());
        const auto elements = static_cast<uint32_t>(value(op.input).layout.axes().back().extent);
        return {output, resource(op.input), elements, (elements - 1) / 256 + 1};
    }

    struct Route {
        tensor::RoutingOutput output;
        R logits;
        uint32_t experts;
        tensor::Routing routing;
    };

    Route route(R logits, uint32_t rows, uint32_t experts, tensor::Routing routing) {
        const auto x = bind(logits, DType::f32, std::array<uint64_t, 2>{rows, experts});
        const auto output = take(tensors_.route(x, routing));
        const auto& op = std::get<tensor::Route>(tensors_.operations().back());
        return {output,
                resource(op.logits),
                static_cast<uint32_t>(value(op.logits).layout.axes()[1].extent),
                op.routing};
    }

    uint64_t bytes(tensor::TensorId id) const {
        return value(id).layout.byte_span();
    }

    tensor::TensorId quantize_activation(R input, uint32_t width, DType format) {
        return take(tensors_.quantize_activation(bind(input, DType::f32, std::array<uint64_t, 2>{1, width}), format));
    }

    tensor::TensorId quantize_arm_swiglu(R gate, R up, uint32_t slots, uint32_t width, DType format) {
        const std::array<uint64_t, 2> shape{slots, width};
        const auto x = bind(gate, DType::f32, shape);
        const auto y = bind(up, DType::f32, shape);
        const auto silu =
            take(tensors_.activate(x, {tensor::ActivationOp::silu, tensor::ActivationMath::arm_reference}));
        const auto product = take(tensors_.binary(y, silu, tensor::BinaryOp::multiply));
        return take(tensors_.quantize_activation(product, format));
    }

    tensor::TensorId scale_rows(tensor::TensorId input, R scales, uint32_t tokens, uint32_t slots) {
        return take(tensors_.scale_rows(input, bind(scales, DType::f32, std::array<uint64_t, 2>{tokens, slots})));
    }

    struct ScaleSlot {
        tensor::TensorId output;
        R input, scales;
        uint32_t slot;
    };

    ScaleSlot scale_probability(R input, R scales, uint32_t tokens, uint32_t width, uint32_t slots, uint32_t slot) {
        const auto x = bind(input, DType::f32, std::array<uint64_t, 3>{tokens, 1, width});
        const auto all = bind(scales, DType::f32, std::array<uint64_t, 2>{tokens, slots});
        const auto selected =
            take(tensors_.view(all, std::array<uint64_t, 2>{0, slot}, std::array<uint64_t, 2>{tokens, 1}));
        const auto result = take(tensors_.scale_rows(x, selected, tensor::RowScaleMath::routing_probability));
        const auto& op = std::get<tensor::ScaleRows>(tensors_.operations().back());
        const auto out = take(tensors_.reshape(result, std::array<uint64_t, 2>{tokens, width}));
        return {out,
                resource(op.input),
                resource(op.scales),
                static_cast<uint32_t>(value(op.scales).offset_bytes / sizeof(float))};
    }

    struct Convolution {
        tensor::CausalConvOutput output;
        R input, weight, history;
        uint32_t tokens, channels;
        tensor::CausalConvMath math;
    };

    Convolution
    causal_conv4(R input, R weight, R history, uint32_t rows, uint32_t channels, tensor::CausalConvMath math) {
        const auto x = bind(input, DType::f32, std::array<uint64_t, 2>{rows, channels});
        const auto w = bind(weight, DType::f32, std::array<uint64_t, 2>{channels, 4});
        const auto h = bind(history, DType::f32, std::array<uint64_t, 2>{channels, 3});
        const auto output = take(tensors_.causal_conv1d(x, w, h, math));
        const auto& op = std::get<tensor::CausalConv1d>(tensors_.operations().back());
        const auto axes = value(output.values).layout.axes();
        return {output,
                resource(op.input),
                resource(op.weight),
                resource(op.initial_history),
                static_cast<uint32_t>(axes[0].extent),
                static_cast<uint32_t>(axes[1].extent),
                op.math};
    }
};

} // namespace engine::gpu::detail
