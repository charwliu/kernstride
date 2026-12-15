/** @file
 * @brief 由matvec.cpp包含的Qwen GPU MoE编排；算子间仅传设备向量。 */
#pragma once
namespace engine::gpu {
Result<MetalDeviceQwenMoeOutput>
MetalMatvec::qwen_ffn_group(const MetalVector& input, const MetalVector& attention, const MetalVector& gain,
                            const MetalQwenMoeParameters& weights, MetalQwenMoeShape shape, float epsilon,
                            MetalQwenFfnActivity* activity) {
    return attempt([&] {
        require(impl_ && !impl_->failed && input.impl_ && input.impl_->context == impl_,
                ErrorCode::invalid_argument,
                "Qwen device MoE input ownership/state");
        require(shape.hidden && shape.expert_hidden && shape.shared_hidden && shape.experts && shape.experts <= 256 &&
                    shape.selected && shape.selected <= shape.experts && input.size() == shape.hidden,
                ErrorCode::invalid_argument,
                "Qwen device MoE shape");
        require(std::fegetround() == FE_TONEAREST, ErrorCode::unsupported, "Qwen device MoE requires nearest-even");
        require(has_qwen_moe_kernels() && has_device_expert_kernels(),
                ErrorCode::unsupported,
                "Qwen device MoE kernel set incomplete");
        const auto matrix = [&](const MetalMatrix& value, uint64_t rows, uint64_t columns, bool packed) {
            require(value.impl_ && value.impl_->context == impl_ && value.rows() == rows && value.columns() == columns,
                    ErrorCode::invalid_argument,
                    "Qwen device MoE weight ownership/shape");
            const auto type = value.storage_type();
            require(packed ? (type == DType::q8_0 || type == DType::q4_k || type == DType::q5_k || type == DType::q6_k)
                           : type == DType::f32,
                    ErrorCode::unsupported,
                    "Qwen device MoE weight format");
        };
        matrix(weights.router, shape.experts, shape.hidden, false);
        matrix(weights.shared_router, 1, shape.hidden, false);
        matrix(weights.expert_gate, uint64_t(shape.experts) * shape.expert_hidden, shape.hidden, true);
        matrix(weights.expert_up, uint64_t(shape.experts) * shape.expert_hidden, shape.hidden, true);
        matrix(weights.expert_down, uint64_t(shape.experts) * shape.hidden, shape.expert_hidden, true);
        matrix(weights.shared_gate, shape.shared_hidden, shape.hidden, true);
        matrix(weights.shared_up, shape.shared_hidden, shape.hidden, true);
        matrix(weights.shared_down, shape.hidden, shape.shared_hidden, true);
        require(!impl_->qwen_fused_graph && has_qwen_ffn_group_kernels(),
                ErrorCode::unsupported,
                "Qwen FFN group requires unfused certified RMS graph");
        require(shape.hidden <= 4096 && shape.selected <= 16 &&
                    uint64_t(shape.experts) * std::max(shape.hidden, shape.expert_hidden) <= UINT32_MAX,
                ErrorCode::unsupported,
                "Qwen FFN group graph shape");
        require(attention.impl_ && attention.impl_->context == impl_ && attention.size() == shape.hidden &&
                    gain.impl_ && gain.impl_->context == impl_ && gain.size() == shape.hidden &&
                    std::isfinite(epsilon) && epsilon > 0,
                ErrorCode::invalid_argument,
                "Qwen FFN group residual/gain/epsilon");
        auto result = qwen_moe_graph(
            input, weights, shape, activity ? &activity->moe : nullptr, &attention, &gain, epsilon, activity);
        if (!result) {
            fail_owned(std::move(result).error());
        }
        require(result->has_value(), ErrorCode::unsupported, "Qwen FFN group unavailable");
        return std::move(**result);
    });
}
bool MetalMatvec::has_qwen_ffn_group_kernels() const noexcept {
    return impl_ && impl_->qwen_graph_available && has_qwen_moe_kernels() && has_device_expert_kernels() &&
           has_rms_kernel() && has_certified_rms_kernel();
}
bool MetalMatvec::has_qwen_moe_kernels() const noexcept {
    return has_qwen_routing_kernel() && has_matvec16_kernel() && has_packed_ieee_kernel() &&
           has_gpu_activation_kernel() && has_reference_activation_kernel() && has_pointwise_kernel() &&
           has_routing_kernel();
}
std::string_view MetalMatvec::qwen_moe_math_profile() const noexcept {
    return has_qwen_moe_kernels() ? metal_qwen_moe_math_profile : std::string_view{};
}
Result<MetalQwenMoeOutput>
MetalMatvec::qwen_moe_block(const MetalVector& input, const MetalQwenMoeParameters& weights, MetalQwenMoeShape shape,
                            const MetalQwenMoeObserver& observer, MetalQwenMoeActivity* activity) {
    return attempt([&] {
        require(impl_ && !impl_->failed && input.impl_ && input.impl_->context == impl_,
                ErrorCode::invalid_argument,
                "Qwen MoE input ownership/state");
        require(shape.hidden && shape.expert_hidden && shape.shared_hidden && shape.experts && shape.experts <= 256 &&
                    shape.selected && shape.selected <= shape.experts && input.size() == shape.hidden,
                ErrorCode::invalid_argument,
                "Qwen MoE shape");
        require(
            std::fegetround() == FE_TONEAREST, ErrorCode::unsupported, "Qwen MoE requires nearest-even host profile");
        require(has_qwen_moe_kernels(), ErrorCode::unsupported, "Qwen MoE kernel set incomplete");
        // 在首条命令前检查全部八个句柄，包括本次可能不触及的专家行。
        const auto matrix = [&](const MetalMatrix& value, uint64_t rows, uint64_t columns, bool packed) {
            require(value.impl_ && value.impl_->context == impl_ && value.rows() == rows && value.columns() == columns,
                    ErrorCode::invalid_argument,
                    "Qwen MoE weight ownership/shape");
            const auto type = value.storage_type();
            require(packed ? (type == DType::q8_0 || type == DType::q4_k || type == DType::q5_k || type == DType::q6_k)
                           : type == DType::f32,
                    ErrorCode::unsupported,
                    "Qwen MoE floating/packed weight format");
        };
        matrix(weights.router, shape.experts, shape.hidden, false);
        matrix(weights.shared_router, 1, shape.hidden, false);
        matrix(weights.expert_gate, uint64_t(shape.experts) * shape.expert_hidden, shape.hidden, true);
        matrix(weights.expert_up, uint64_t(shape.experts) * shape.expert_hidden, shape.hidden, true);
        matrix(weights.expert_down, uint64_t(shape.experts) * shape.hidden, shape.expert_hidden, true);
        matrix(weights.shared_gate, shape.shared_hidden, shape.hidden, true);
        matrix(weights.shared_up, shape.shared_hidden, shape.hidden, true);
        matrix(weights.shared_down, shape.hidden, shape.shared_hidden, true);
        const auto take = []<class T>(Result<T> result) {
            if (!result) {
                fail_owned(std::move(result).error());
            }
            return std::move(*result);
        };
        uint64_t projections = 0, downloads = 0;
        const auto project_float = [&](const MetalMatrix& weight, const MetalVector& x) {
            auto y = take(project(weight, x, {0, 0, tensor::ProjectionOrder::arm_fma16}));
            ++projections;
            if (activity) {
                ++activity->projections;
            }
            return y;
        };
        const auto project_packed = [&](const MetalMatrix& weight, const MetalVector& x, MetalQuantizedRange range) {
            auto y = take(project_packed_gpu(weight, x, range));
            ++projections;
            if (activity) {
                ++activity->projections;
            }
            return y;
        };
        const auto observe = [&](std::string_view stage, const MetalVector& value) {
            if (observer) {
                const auto host = take(download(value));
                ++downloads;
                if (activity) {
                    ++activity->observer_downloads;
                }
                observer(stage, host);
            }
        };
        const auto collect = [&](std::vector<float>& destination, const MetalVector& value) {
            if (observer) {
                const auto host = take(download(value));
                ++downloads;
                if (activity) {
                    ++activity->observer_downloads;
                }
                destination.insert(destination.end(), host.begin(), host.end());
            }
        };
        auto scores = project_float(weights.router, input);
        auto routing = take(route(scores, detail::qwen_arm_routing(shape.selected)));
        observe("ffn_moe_logits", scores);
        observe("ffn_moe_probs", routing.probabilities);
        observe("ffn_moe_weights_norm", routing.weights);
        if (observer) {
            const std::vector<float> ids(routing.experts.begin(), routing.experts.end());
            observer("ffn_moe_topk", ids);
        }
        // 正零由设备填充；保留CPU out=+0; out+=weight*expert的首步，含零符号。
        auto routed = take(zeros(shape.hidden));
        std::vector<float> gates, ups, products, outputs;
        for (uint32_t k = 0; k < shape.selected; ++k) {
            const auto id = routing.experts[k];
            const MetalQuantizedRange rows{uint64_t(id) * shape.expert_hidden, shape.expert_hidden};
            auto gate = project_packed(weights.expert_gate, input, rows);
            auto up = project_packed(weights.expert_up, input, rows);
            collect(gates, gate);
            collect(ups, up);
            auto activated = take(reference_activation(gate, MetalReferenceOperation::arm_silu));
            auto product = take(binary(up, activated, tensor::BinaryOp::multiply));
            collect(products, product);
            auto down = project_packed(weights.expert_down, product, {uint64_t(id) * shape.hidden, shape.hidden});
            collect(outputs, down);
            auto weighted = take(scale_by_weight(down, routing.weights, k));
            routed = take(binary(routed, weighted, tensor::BinaryOp::add));
        }
        if (observer) {
            observer("ffn_moe_gate", gates);
            observer("ffn_moe_up", ups);
            observer("ffn_moe_swiglu", products);
            observer("ffn_moe_down", outputs);
        }
        observe("ffn_moe_out", routed);
        auto gate = project_packed(weights.shared_gate, input, {});
        auto up = project_packed(weights.shared_up, input, {});
        auto activated = take(reference_activation(gate, MetalReferenceOperation::arm_silu));
        auto product = take(binary(up, activated, tensor::BinaryOp::multiply));
        auto shared = project_packed(weights.shared_down, product, {});
        observe("ffn_shexp", shared);
        auto shared_logit = project_float(weights.shared_router, input);
        observe("shared_expert_gate", shared_logit);
        auto shared_gate = take(reference_activation(shared_logit, MetalReferenceOperation::arm_sigmoid));
        observe("shared_expert_gate_sigmoid", shared_gate);
        auto gated = take(scale_by_weight(shared, shared_gate, 0));
        observe("ffn_shexp_gated", gated);
        auto combined = take(binary(routed, gated, tensor::BinaryOp::add));
        return MetalQwenMoeOutput{std::move(combined), std::move(routing.experts), projections, downloads};
    });
}
/** @brief 普通路径保持原完整MoE算术，三个专家投影均由设备编号选择行。 */
Result<MetalDeviceQwenMoeOutput>
MetalMatvec::qwen_moe_block_device(const MetalVector& input, const MetalQwenMoeParameters& weights,
                                   MetalQwenMoeShape shape, MetalQwenMoeActivity* activity) {
    return attempt([&] {
        require(impl_ && !impl_->failed && input.impl_ && input.impl_->context == impl_,
                ErrorCode::invalid_argument,
                "Qwen device MoE input ownership/state");
        require(shape.hidden && shape.expert_hidden && shape.shared_hidden && shape.experts && shape.experts <= 256 &&
                    shape.selected && shape.selected <= shape.experts && input.size() == shape.hidden,
                ErrorCode::invalid_argument,
                "Qwen device MoE shape");
        require(std::fegetround() == FE_TONEAREST, ErrorCode::unsupported, "Qwen device MoE requires nearest-even");
        require(has_qwen_moe_kernels() && has_device_expert_kernels(),
                ErrorCode::unsupported,
                "Qwen device MoE kernel set incomplete");
        const auto matrix = [&](const MetalMatrix& value, uint64_t rows, uint64_t columns, bool packed) {
            require(value.impl_ && value.impl_->context == impl_ && value.rows() == rows && value.columns() == columns,
                    ErrorCode::invalid_argument,
                    "Qwen device MoE weight ownership/shape");
            const auto type = value.storage_type();
            require(packed ? (type == DType::q8_0 || type == DType::q4_k || type == DType::q5_k || type == DType::q6_k)
                           : type == DType::f32,
                    ErrorCode::unsupported,
                    "Qwen device MoE weight format");
        };
        matrix(weights.router, shape.experts, shape.hidden, false);
        matrix(weights.shared_router, 1, shape.hidden, false);
        matrix(weights.expert_gate, uint64_t(shape.experts) * shape.expert_hidden, shape.hidden, true);
        matrix(weights.expert_up, uint64_t(shape.experts) * shape.expert_hidden, shape.hidden, true);
        matrix(weights.expert_down, uint64_t(shape.experts) * shape.hidden, shape.expert_hidden, true);
        matrix(weights.shared_gate, shape.shared_hidden, shape.hidden, true);
        matrix(weights.shared_up, shape.shared_hidden, shape.hidden, true);
        matrix(weights.shared_down, shape.hidden, shape.shared_hidden, true);
        const auto take = []<class T>(Result<T> result) {
            if (!result) {
                fail_owned(std::move(result).error());
            }
            return std::move(*result);
        };
        auto graph = take(qwen_moe_graph(input, weights, shape, activity));
        if (graph) {
            return std::move(*graph);
        }
        uint64_t projections = 0;
        const auto count_projection = [&] {
            ++projections;
            if (activity) {
                ++activity->projections;
            }
        };
        const auto project_float = [&](const MetalMatrix& weight, const MetalVector& x) {
            auto y = take(project(weight, x, {0, 0, tensor::ProjectionOrder::arm_fma16}));
            count_projection();
            return y;
        };
        const auto project_shared = [&](const MetalMatrix& weight, const MetalVector& x) {
            auto y = take(project_packed_gpu(weight, x));
            count_projection();
            return y;
        };
        auto scores = project_float(weights.router, input);
        auto routing = take(route_device(scores, detail::qwen_arm_routing(shape.selected)));
        const auto project_expert =
            [&](const MetalMatrix& weight, const MetalVector& x, uint32_t selected, uint32_t rows) {
                auto y = take(project_packed_expert_gpu(weight, x, routing.experts, selected, rows));
                count_projection();
                return y;
            };
        auto routed = take(zeros(shape.hidden));
        const auto reserve = checked_add(
            checked_mul(std::max({shape.hidden, shape.expert_hidden, shape.shared_hidden}), uint64_t{128}), 4096);
        auto pairs = take(project_expert_pairs_gpu(
            weights.expert_gate, weights.expert_up, input, routing.experts, shape.expert_hidden, reserve));
        const auto pair_value = [&](uint32_t i) {
            const auto flags = pairs.flags[i];
            if (flags != 0) {
                const bool input_rejected = (flags & 2u) && !(flags & ~3u);
                if (!input_rejected) {
                    impl_->failed = true;
                }
                fail(ErrorCode::numerical,
                     input_rejected ? "GPU Q8 activation scale or code rejected"
                                    : "Metal indirect expert result/index invalid");
            }
            count_projection();
            return std::move(pairs.values[i]);
        };
        for (uint32_t k = 0; k < shape.selected; ++k) {
            auto gate = pairs.values.empty() ? project_expert(weights.expert_gate, input, k, shape.expert_hidden)
                                             : pair_value(2 * k);
            auto up = pairs.values.empty() ? project_expert(weights.expert_up, input, k, shape.expert_hidden)
                                           : pair_value(2 * k + 1);
            auto activated = take(reference_activation(gate, MetalReferenceOperation::arm_silu));
            auto product = take(binary(up, activated, tensor::BinaryOp::multiply));
            auto down = project_expert(weights.expert_down, product, k, shape.hidden);
            auto weighted = take(scale_by_weight(down, routing.weights, k));
            routed = take(binary(routed, weighted, tensor::BinaryOp::add));
        }
        auto gate = project_shared(weights.shared_gate, input);
        auto up = project_shared(weights.shared_up, input);
        auto activated = take(reference_activation(gate, MetalReferenceOperation::arm_silu));
        auto product = take(binary(up, activated, tensor::BinaryOp::multiply));
        auto shared = project_shared(weights.shared_down, product);
        auto shared_logit = project_float(weights.shared_router, input);
        auto shared_gate = take(reference_activation(shared_logit, MetalReferenceOperation::arm_sigmoid));
        auto gated = take(scale_by_weight(shared, shared_gate, 0));
        auto combined = take(binary(routed, gated, tensor::BinaryOp::add));
        return MetalDeviceQwenMoeOutput{std::move(combined), std::move(routing.experts), projections};
    });
}
} // namespace engine::gpu
