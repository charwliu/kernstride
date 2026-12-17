/** @file
 * @brief 完整Qwen MoE单命令图：GPU间接派发守卫、全部资源持有及终态后发布。
 */
#pragma once
namespace engine::gpu {
Result<std::optional<MetalDeviceQwenMoeOutput>>
MetalMatvec::qwen_moe_graph(const MetalVector& input, const MetalQwenMoeParameters& weights, MetalQwenMoeShape shape,
                            MetalQwenMoeActivity* activity, const MetalVector* attention, const MetalVector* gain,
                            float epsilon, MetalQwenFfnActivity* ffn_activity) {
    bool submitted = false, input_rejected = false;
    detail::SubmissionIsolation isolation(impl_ ? &impl_->failed : nullptr, submitted);
    auto result = attempt([&]() -> std::optional<MetalDeviceQwenMoeOutput> {
        constexpr uint64_t control_bytes = 16384; ///< 单个共享控制页组，覆盖最多16个选中专家。
        if (shape.selected > 16 || uint64_t(shape.experts) * std::max(shape.hidden, shape.expert_hidden) > UINT32_MAX) {
            return {};
        }
        const uint64_t k = shape.selected, h = shape.hidden, e = shape.expert_hidden, shared = shape.shared_hidden;
        const auto vector_elements =
            (attention ? 3 * h : 0) + 2 * uint64_t(shape.experts) + k + (3 * k + 4) * h + 4 * k * e + 4 * shared + 2;
        const auto activation_bytes = [](uint64_t n, bool q8) {
            return ((n + (q8 ? 31 : 255)) / (q8 ? 32 : 256)) * (q8 ? 34 : 292);
        };
        const auto temporary_bytes = activation_bytes(h, true) + activation_bytes(h, false) +
                                     k * std::max(activation_bytes(e, true), activation_bytes(e, false)) +
                                     std::max(activation_bytes(shared, true), activation_bytes(shared, false));
        const auto norm_scratch = attention ? 64 + sizeof(MetalRmsDiagnostics) : 0;
        const auto peak = checked_add(checked_mul(vector_elements + k, 4),
                                      checked_add(temporary_bytes, control_bytes + norm_scratch));
        if (peak > impl_->budget - impl_->resident) {
            require(!attention, ErrorCode::resource_limit, "Qwen FFN group workspace budget");
            return {};
        }
        const auto domain_bytes = checked_mul(2 * k * e + (k + 1) * h + 2 * shared, 4);
        auto pool = NS::TransferPtr(NS::AutoreleasePool::alloc()->init());
        require(bool(pool), ErrorCode::resource_limit, "Qwen MoE graph autorelease pool");
        if (!impl_->qwen_graph_checked) {
            constexpr std::array names{"engine_qwen_moe_dispatch_guard_msl400_v1", "engine_qwen_moe_zero_msl400_v1"};
            decltype(impl_->qwen_graph_pipelines) pipelines;
            bool compatible = true;
            for (size_t i = 0; i < names.size(); ++i) {
                auto function = NS::TransferPtr(impl_->library->newFunction(string(names[i])));
                if (!function) {
                    compatible = false;
                    break;
                }
                NS::Error* error = nullptr;
                auto pipeline = NS::TransferPtr(impl_->device->newComputePipelineState(function.get(), &error));
                require_created_pipeline(pipeline.get(), error, "Metal Qwen graph pipeline");
                if (pipeline->maxTotalThreadsPerThreadgroup() < (i == 0 ? 1u : 64u) ||
                    pipeline->staticThreadgroupMemoryLength() > impl_->device->maxThreadgroupMemoryLength()) {
                    compatible = false;
                    break;
                }
                pipelines[i] = std::move(pipeline);
            }
            if (compatible) {
                impl_->qwen_graph_pipelines = std::move(pipelines);
            }
            impl_->qwen_graph_checked = true;
        }
        if (!impl_->qwen_graph_pipelines[0]) {
            require(!attention, ErrorCode::unsupported, "Qwen FFN group graph capability missing");
            return {};
        }
        const bool native = domain_bytes <= impl_->budget - impl_->resident - peak && packed_native_pipelines(*impl_);
        const auto native_charge = native ? domain_bytes : 0;
        const auto arm16_domain_bytes = checked_mul(uint64_t(shape.experts) + 1, 4);
        const bool native_arm16 = h <= 4096 &&
                                  arm16_domain_bytes <= impl_->budget - impl_->resident - peak - native_charge &&
                                  matvec16_native_pipelines(*impl_);
        matvec16_pipeline(*impl_);
        qwen_routing_pipeline(*impl_);
        device_expert_pipelines(*impl_);
        activation_pipeline(*impl_);
        packed_pipeline(*impl_);
        reference_pipeline(*impl_, false);
        pointwise_pipeline(*impl_);
        routing_pipelines(*impl_);
        if (attention) {
            rms_pipeline(*impl_);
            certified_rms_pipeline(*impl_);
        }
        require(!impl_->qwen_fused_graph || impl_->qwen_routing_threads == 128,
                ErrorCode::unsupported,
                "Qwen fused graph requires parallel128 routing");
        require(!impl_->qwen_fused_graph || impl_->quantized_threads == 32,
                ErrorCode::unsupported,
                "Qwen fused graph requires SIMD32 packed projection");
        /** @brief 图中一个逻辑操作的完整原状态及已完成投影语义。 */
        struct Check {
            uint32_t offset;          ///< 控制缓冲中原始状态字偏移。
            std::string_view message; ///< 与同步操作相同的静态根诊断。
            bool projection;          ///< 本操作成功后才接受一个投影活动。
            bool activation;          ///< Q8明确输入拒绝允许保持上下文健康。
            uint32_t ffn_stage;       ///< 0为MoE内部，1/2/3/4为前残差/RMS/后残差/MoE出口。
        };
        /** @brief 所有中间量活到命令终态；驱动或数值失败先隔离，再释放/退账。
         */
        struct Frame {
            detail::MetalContext& state;                     ///< 原唯一上下文。
            const bool& submitted;                           ///< 实际提交标记。
            bool accepted = false;                           ///< 成功或明确Q8输入拒绝。
            uint64_t scratch_charge = 0;                     ///< 已真实分配临时缓冲的逻辑费用。
            NS::SharedPtr<MTL::CommandBuffer> command;       ///< 保留全部SDK资源。
            std::deque<MetalVector> vectors;                 ///< 地址稳定的拥有型中间量。
            std::vector<NS::SharedPtr<MTL::Buffer>> scratch; ///< 控制与激活临时存储。
            /** @brief 将owner原串行上下文和started实际提交标记绑定为引用；其余资源为空。 */
            Frame(detail::MetalContext& owner, const bool& started) : state(owner), submitted(started) {
            }
            /** @brief 终态后释放；未提交也不发布任何半成品。 */
            ~Frame() noexcept {
                if (submitted && !accepted) {
                    state.failed = true;
                    state.clear_workspace_cache();
                }
                command.reset();
                vectors.clear();
                for (auto& value : scratch) {
                    state.release_buffer(value);
                }
                scratch.clear();
                state.resident -= scratch_charge;
            }
        } frame{*impl_, submitted};
        const auto scratch = [&](uint64_t bytes) {
            require(bytes <= impl_->budget - impl_->resident, ErrorCode::resource_limit, "Qwen graph scratch budget");
            auto value = buffer(*impl_, bytes);
            auto* pointer = value.get();
            frame.scratch.push_back(std::move(value));
            frame.scratch_charge += bytes;
            impl_->resident += bytes;
            return pointer;
        };
        auto* control = scratch(control_bytes);
        std::memset(control->contents(), 0, control_bytes);
        uint32_t cursor = 8; ///< root0和永久零状态4之后开始分配。
        const auto region = [&](uint32_t bytes) {
            require(bytes <= control_bytes - cursor, ErrorCode::resource_limit, "Qwen graph control capacity");
            const auto offset = cursor;
            cursor += bytes;
            return offset;
        };
        const auto vector = [&](uint32_t n) -> MetalVector& {
            frame.vectors.push_back(allocate_vector(n));
            return frame.vectors.back();
        };
        std::vector<Check> checks;
        checks.reserve(8 * shape.selected + 16);
        const auto checkpoint =
            [&](std::string_view message, bool projection = false, bool activation = false, uint32_t ffn_stage = 0) {
                checks.push_back({region(4), message, projection, activation, ffn_stage});
                return uint32_t(checks.size() - 1);
            };
        frame.command = NS::RetainPtr(impl_->queue->commandBuffer());
        require(bool(frame.command), ErrorCode::resource_limit, "Qwen graph command allocation");
        require(frame.command->retainedReferences(), ErrorCode::unsupported, "Qwen graph requires retained resources");
        uint32_t previous = UINT32_MAX;
        /** @brief GPU只读取前序原状态并写间接几何，不读取任何推理向量。 */
        const auto guard = [&](MTL::Size groups) {
            const auto args = region(12);
            auto* encoder = frame.command->computeCommandEncoder();
            require(encoder, ErrorCode::resource_limit, "Qwen graph guard encoder allocation");
            encoder->setComputePipelineState(impl_->qwen_graph_pipelines[0].get());
            encoder->setBuffer(control, 0, 0);
            encoder->setBuffer(control, previous == UINT32_MAX ? 4 : checks[previous].offset, 1);
            encoder->setBuffer(control, args, 2);
            const std::array<uint32_t, 8> params{previous == UINT32_MAX ? 0 : previous + 1,
                                                 uint32_t(groups.width),
                                                 uint32_t(groups.height),
                                                 uint32_t(groups.depth),
                                                 0,
                                                 0,
                                                 0,
                                                 0};
            encoder->setBytes(params.data(), sizeof(params), 3);
            encoder->dispatchThreadgroups(MTL::Size(1, 1, 1), MTL::Size(1, 1, 1));
            encoder->endEncoding();
            return args;
        };
        const auto encode =
            [&](MTL::ComputePipelineState* pipeline, uint32_t check, MTL::Size groups, uint32_t threads, auto&& bind) {
                // 同检查点的量化/native/fallback共同写原状态，必须先完成独立守卫再执行。
                const bool fused = impl_->qwen_fused_graph && previous != check;
                MTL::ComputePipelineState* selected = pipeline;
                if (fused) {
                    require(previous == UINT32_MAX || checks[previous].offset != checks[check].offset,
                            ErrorCode::invalid_argument,
                            "Qwen fused graph status alias");
                    const std::array originals{impl_->matvec16_native_pipelines[0].get(),
                                               impl_->matvec16_pipeline.get(),
                                               impl_->qwen_routing_pipeline.get(),
                                               impl_->expert_validation_pipeline.get(),
                                               impl_->qwen_graph_pipelines[1].get(),
                                               impl_->activation_pipeline.get(),
                                               impl_->packed_native_pipelines[0].get(),
                                               impl_->packed_native_pipelines[2].get(),
                                               impl_->quantized_pipeline.get(),
                                               impl_->expert_projection_pipeline.get(),
                                               impl_->reference_pipeline.get(),
                                               impl_->pointwise_pipeline.get(),
                                               impl_->routing_pipelines[1].get()};
                    const auto found = std::find(originals.begin(), originals.end(), pipeline);
                    require(found != originals.end(), ErrorCode::unsupported, "Qwen fused graph unmapped pipeline");
                    selected = impl_->qwen_fused_graph_pipelines[size_t(found - originals.begin())].get();
                    require(selected, ErrorCode::unsupported, "Qwen fused graph unavailable pipeline");
                }
                const auto args = fused ? 0 : guard(groups);
                auto* encoder = frame.command->computeCommandEncoder();
                require(encoder, ErrorCode::resource_limit, "Qwen graph compute encoder allocation");
                encoder->setComputePipelineState(selected);
                bind(encoder);
                if (fused) {
                    const std::array<uint32_t, 8> params{
                        previous == UINT32_MAX ? 0 : previous + 1, 0, 0, 0, 0, 0, 0, 0};
                    encoder->setBuffer(control, 0, 20);
                    encoder->setBuffer(control, previous == UINT32_MAX ? 4 : checks[previous].offset, 21);
                    encoder->setBytes(params.data(), sizeof(params), 22);
                    encoder->dispatchThreadgroups(groups, MTL::Size(threads, 1, 1));
                } else {
                    encoder->dispatchThreadgroups(control, args, MTL::Size(threads, 1, 1));
                }
                encoder->endEncoding();
                previous = check;
            };
        const auto set_status = [&](auto* encoder, uint32_t check, uint32_t index) {
            encoder->setBuffer(control, checks[check].offset, index);
        };
        const auto binary = [&](const MetalVector& left,
                                const MetalVector& right,
                                uint32_t operation,
                                uint32_t ffn_stage = 0) -> MetalVector& {
            auto& y = vector(uint32_t(left.size()));
            const auto check = checkpoint("Metal pointwise nonfinite arithmetic/output", false, false, ffn_stage);
            const PointwiseParams params{uint32_t(left.size()), operation, 0, {0, 0, 0, 0, 0}};
            encode(impl_->pointwise_pipeline.get(),
                   check,
                   MTL::Size((left.size() + 63) / 64, 1, 1),
                   64,
                   [&](auto* encoder) {
                       encoder->setBuffer(left.impl_->buffer.get(), 0, 0);
                       encoder->setBuffer(right.impl_->buffer.get(), 0, 1);
                       encoder->setBuffer(y.impl_->buffer.get(), 0, 2);
                       set_status(encoder, check, 3);
                       encoder->setBytes(&params, sizeof(params), 4);
                   });
            return y;
        };
        const auto float_projection = [&](const MetalMatrix& weight, const MetalVector& x) -> MetalVector& {
            auto& y = vector(uint32_t(weight.rows()));
            const auto check = checkpoint("Metal resident projection nonfinite output", true);
            const auto params = detail::dense_projection_parameters(
                weight.storage_type(), {0, weight.rows(), weight.columns()}, tensor::ProjectionOrder::arm_fma16);
            if (native_arm16) {
                auto* domain = scratch(checked_mul(weight.rows(), 4));
                for (size_t mode = 0; mode < 2; ++mode) {
                    encode(impl_->matvec16_native_pipelines[mode].get(),
                           check,
                           MTL::Size(weight.rows(), 1, 1),
                           32,
                           [&](auto* encoder) {
                               encoder->setBuffer(weight.impl_->buffer.get(), 0, 0);
                               encoder->setBuffer(x.impl_->buffer.get(), 0, 1);
                               encoder->setBuffer(y.impl_->buffer.get(), 0, 2);
                               set_status(encoder, check, 3);
                               encoder->setBytes(&params, sizeof(params), 4);
                               encoder->setBuffer(domain, 0, 5);
                           });
                }
                return y;
            }
            const auto threads = uint32_t(std::min<uint64_t>(64, weight.rows()));
            encode(impl_->matvec16_pipeline.get(),
                   check,
                   MTL::Size((weight.rows() + threads - 1) / threads, 1, 1),
                   threads,
                   [&](auto* encoder) {
                       encoder->setBuffer(weight.impl_->buffer.get(), 0, 0);
                       encoder->setBuffer(x.impl_->buffer.get(), 0, 1);
                       encoder->setBuffer(y.impl_->buffer.get(), 0, 2);
                       set_status(encoder, check, 3);
                       encoder->setBytes(&params, sizeof(params), 4);
                   });
            return y;
        };
        const MetalVector* moe_input = &input;
        MetalVector* residual = nullptr;
        if (attention) {
            residual = &binary(input, *attention, 0, 1);
            auto& normalized = vector(shape.hidden);
            auto* certificate = scratch(64);
            auto* diagnostic = scratch(sizeof(MetalRmsDiagnostics));
            // 若前残差被拒绝，证书核不执行，零几何确保精确回退也不读未初始化向量。
            std::memset(certificate->contents(), 0, 64);
            const auto check = checkpoint("Metal RMS nonfinite arithmetic/output", false, false, 2);
            const auto params = detail::ieee_rms_parameters(shape.hidden, 1, {epsilon, tensor::RmsMath::f64_sum});
            encode(impl_->rms_certified_pipeline.get(), check, MTL::Size(1, 1, 1), 64, [&](auto* encoder) {
                encoder->setBuffer(residual->impl_->buffer.get(), 0, 0);
                encoder->setBuffer(gain->impl_->buffer.get(), 0, 1);
                encoder->setBuffer(normalized.impl_->buffer.get(), 0, 2);
                set_status(encoder, check, 3);
                encoder->setBytes(&params, sizeof(params), 4);
                encoder->setBuffer(certificate, 0, 5);
            });
            auto* encoder = frame.command->computeCommandEncoder();
            require(encoder, ErrorCode::resource_limit, "Qwen FFN RMS fallback encoder allocation");
            encoder->setComputePipelineState(impl_->rms_pipeline.get());
            encoder->setBuffer(residual->impl_->buffer.get(), 0, 0);
            encoder->setBuffer(gain->impl_->buffer.get(), 0, 1);
            encoder->setBuffer(normalized.impl_->buffer.get(), 0, 2);
            set_status(encoder, check, 3);
            encoder->setBytes(&params, sizeof(params), 4);
            encoder->setBuffer(diagnostic, 0, 5);
            encoder->dispatchThreadgroups(certificate, 32, MTL::Size(64, 1, 1));
            encoder->endEncoding();
            moe_input = &normalized;
        }
        auto& scores = float_projection(weights.router, *moe_input);
        auto& probabilities = vector(shape.experts);
        auto& routing_weights = vector(shape.selected);
        auto ids = std::make_unique<MetalExpertIndices::Impl>();
        ids->context = impl_;
        ids->count = shape.selected;
        ids->experts = shape.experts;
        ids->buffer = buffer(*impl_, checked_mul(shape.selected, 4));
        ids->charge = checked_mul(shape.selected, 4);
        impl_->resident += ids->charge;
        MetalExpertIndices indices(std::move(ids));
        const auto route = checkpoint("Device routing nonfinite result or invalid expert index");
        const auto route_params = detail::routing_parameters(shape.experts, detail::qwen_arm_routing(shape.selected));
        encode(impl_->qwen_routing_pipeline.get(),
               route,
               MTL::Size(1, 1, 1),
               impl_->qwen_routing_threads,
               [&](auto* encoder) {
                   encoder->setBuffer(scores.impl_->buffer.get(), 0, 0);
                   encoder->setBuffer(probabilities.impl_->buffer.get(), 0, 1);
                   encoder->setBuffer(routing_weights.impl_->buffer.get(), 0, 2);
                   encoder->setBuffer(indices.impl_->buffer.get(), 0, 3);
                   set_status(encoder, route, 4);
                   encoder->setBytes(route_params.data(), sizeof(route_params), 5);
               });
        const std::array<uint32_t, 2> counts{shape.selected, shape.experts};
        encode(impl_->expert_validation_pipeline.get(), route, MTL::Size(1, 1, 1), 1, [&](auto* encoder) {
            encoder->setBuffer(indices.impl_->buffer.get(), 0, 0);
            set_status(encoder, route, 1);
            encoder->setBytes(counts.data(), sizeof(counts), 2);
        });
        auto* routed = &vector(shape.hidden);
        const auto zero = checkpoint("Qwen graph initial zero");
        encode(impl_->qwen_graph_pipelines[1].get(), zero, MTL::Size((h + 63) / 64, 1, 1), 64, [&](auto* encoder) {
            encoder->setBuffer(routed->impl_->buffer.get(), 0, 0);
            encoder->setBytes(&shape.hidden, sizeof(shape.hidden), 1);
        });
        /** @brief 同一拥有型输入和激活布局只量化一次，不读取CPU推理值。 */
        struct Activation {
            const MetalVector::Impl* input; ///< 稳定实现地址。
            DType format;                   ///< Q8_0与Q8_K分别缓存。
            MTL::Buffer* buffer;            ///< frame独占直到终态。
        };
        std::vector<Activation> activations;
        activations.reserve(2 * shape.selected + 4);
        const auto packed = [&](const MetalMatrix& weight,
                                const MetalVector& x,
                                uint32_t selected,
                                uint32_t rows,
                                bool expert) -> MetalVector& {
            auto& y = vector(rows);
            const auto check = checkpoint(expert ? "Metal indirect expert result/index invalid"
                                                 : "Metal resident packed nonfinite output",
                                          true,
                                          true);
            const auto format = tensor::detail::packed_activation_type(weight.storage_type());
            require(format.has_value(), ErrorCode::unsupported, "Qwen resident packed activation");
            const auto storage = type_info(*format);
            const uint32_t blocks = uint32_t(weight.columns() / storage.block_elements);
            MTL::Buffer* temporary = nullptr;
            for (const auto& saved : activations) {
                if (saved.input == x.impl_.get() && saved.format == *format) {
                    temporary = saved.buffer;
                    break;
                }
            }
            if (!temporary) {
                temporary = scratch(checked_mul(blocks, storage.block_bytes));
                const auto dispatch = detail::activation_quant_dispatch(*format, blocks);
                encode(impl_->activation_pipeline.get(),
                       check,
                       activation_groups(*impl_, blocks),
                       dispatch.threads,
                       [&](auto* encoder) {
                           encoder->setBuffer(x.impl_->buffer.get(), 0, 0);
                           encoder->setBuffer(temporary, 0, 1);
                           set_status(encoder, check, 2);
                           encoder->setBytes(dispatch.parameters.data(), sizeof(dispatch.parameters), 3);
                       });
                activations.push_back({x.impl_.get(), *format, temporary});
            }
            const detail::PackedExpertProjectionParameters params{
                detail::packed_projection_parameters(weight.storage_type(), {0, rows, weight.columns()}),
                selected,
                shape.selected,
                shape.experts};
            if (native && blocks <= 256) {
                auto* domain = scratch(checked_mul(rows, 4));
                const auto base = expert ? 2u : 0u;
                for (uint32_t mode = 0; mode < 2; ++mode) {
                    encode(impl_->packed_native_pipelines[base + mode].get(),
                           check,
                           MTL::Size(rows, 1, 1),
                           32,
                           [&](auto* encoder) {
                               encoder->setBuffer(weight.impl_->buffer.get(), 0, 0);
                               encoder->setBuffer(temporary, 0, 1);
                               encoder->setBuffer(y.impl_->buffer.get(), 0, 2);
                               set_status(encoder, check, 3);
                               encoder->setBytes(&params, expert ? sizeof(params) : sizeof(params.projection), 4);
                               encoder->setBuffer(domain, 0, 5);
                               if (expert) {
                                   encoder->setBuffer(indices.impl_->buffer.get(), 0, 6);
                               }
                           });
                }
                return y;
            }
            encode(expert ? impl_->expert_projection_pipeline.get() : impl_->quantized_pipeline.get(),
                   check,
                   MTL::Size(rows, 1, 1),
                   expert ? 64 : impl_->quantized_threads,
                   [&](auto* encoder) {
                       encoder->setBuffer(weight.impl_->buffer.get(), 0, 0);
                       encoder->setBuffer(temporary, 0, 1);
                       encoder->setBuffer(y.impl_->buffer.get(), 0, 2);
                       set_status(encoder, check, 3);
                       encoder->setBytes(&params, expert ? sizeof(params) : sizeof(params.projection), 4);
                       if (expert) {
                           encoder->setBuffer(indices.impl_->buffer.get(), 0, 5);
                       }
                   });
            return y;
        };
        const auto activation = [&](const MetalVector& x, MetalReferenceOperation operation) -> MetalVector& {
            auto& y = vector(uint32_t(x.size()));
            const auto check = checkpoint("Metal reference activation nonfinite input/output");
            const ReferenceActivationParams params{uint32_t(x.size()), uint32_t(operation), {0, 0, 0, 0, 0, 0}};
            encode(
                impl_->reference_pipeline.get(), check, MTL::Size((x.size() + 63) / 64, 1, 1), 64, [&](auto* encoder) {
                    encoder->setBuffer(x.impl_->buffer.get(), 0, 0);
                    encoder->setBuffer(y.impl_->buffer.get(), 0, 1);
                    set_status(encoder, check, 2);
                    encoder->setBytes(&params, sizeof(params), 3);
                });
            return y;
        };
        const auto weighted = [&](const MetalVector& x, const MetalVector& weights, uint32_t index) -> MetalVector& {
            auto& y = vector(uint32_t(x.size()));
            const auto check = checkpoint("Metal routing scale invalid weight/input/output");
            const RoutingParams params{uint32_t(x.size()), uint32_t(weights.size()), index, {0, 0, 0, 0, 0}};
            encode(impl_->routing_pipelines[1].get(),
                   check,
                   MTL::Size((x.size() + 63) / 64, 1, 1),
                   64,
                   [&](auto* encoder) {
                       encoder->setBuffer(x.impl_->buffer.get(), 0, 0);
                       encoder->setBuffer(weights.impl_->buffer.get(), 0, 1);
                       encoder->setBuffer(y.impl_->buffer.get(), 0, 2);
                       set_status(encoder, check, 3);
                       encoder->setBytes(&params, sizeof(params), 4);
                   });
            return y;
        };
        for (uint32_t i = 0; i < shape.selected; ++i) {
            auto& gate = packed(weights.expert_gate, *moe_input, i, shape.expert_hidden, true);
            auto& up = packed(weights.expert_up, *moe_input, i, shape.expert_hidden, true);
            auto& active = activation(gate, MetalReferenceOperation::arm_silu);
            auto& product = binary(up, active, 1);
            auto& down = packed(weights.expert_down, product, i, shape.hidden, true);
            auto& scaled = weighted(down, routing_weights, i);
            routed = &binary(*routed, scaled, 0);
        }
        auto& gate = packed(weights.shared_gate, *moe_input, 0, shape.shared_hidden, false);
        auto& up = packed(weights.shared_up, *moe_input, 0, shape.shared_hidden, false);
        auto& active = activation(gate, MetalReferenceOperation::arm_silu);
        auto& product = binary(up, active, 1);
        auto& down = packed(weights.shared_down, product, 0, shape.hidden, false);
        auto& logit = float_projection(weights.shared_router, *moe_input);
        auto& sigmoid = activation(logit, MetalReferenceOperation::arm_sigmoid);
        auto& scaled = weighted(down, sigmoid, 0);
        auto& combined = binary(*routed, scaled, 0, attention ? 4u : 0u);
        auto& final = attention ? binary(*residual, combined, 0, 3) : combined;
        guard(MTL::Size(0, 0, 0));
        submitted = true;
        frame.command->commit();
        frame.command->waitUntilCompleted();
        require_completed_command(frame.command.get(),
                                  attention ? "Metal Qwen FFN group command" : "Metal Qwen MoE graph command");
        const auto* words = static_cast<const uint32_t*>(control->contents());
        uint64_t projections = 0, norms = 0, residual_adds = 0, moe_blocks = 0;
        const auto account = [&] {
            if (activity) {
                activity->projections += projections;
            }
            if (ffn_activity) {
                ffn_activity->norms += norms;
                ffn_activity->residual_adds += residual_adds;
                ffn_activity->moe_blocks += moe_blocks;
            }
        };
        for (uint32_t i = 0; i < checks.size(); ++i) {
            const auto& check = checks[i];
            const auto flags = words[check.offset / 4];
            if (flags != 0) {
                require(words[0] == i + 1, ErrorCode::numerical, "Qwen graph first-error checkpoint mismatch");
                account();
                input_rejected = check.activation && (flags & 2u) && !(flags & ~3u);
                frame.accepted = input_rejected;
                fail(ErrorCode::numerical,
                     input_rejected ? "GPU Q8 activation scale or code rejected" : std::string(check.message));
            }
            projections += check.projection;
            norms += check.ffn_stage == 2;
            moe_blocks += check.ffn_stage == 4;
            residual_adds += check.ffn_stage == 1 || check.ffn_stage == 3;
        }
        require(words[0] == 0, ErrorCode::numerical, "Qwen graph unexpected root checkpoint");
        account();
        MetalDeviceQwenMoeOutput output{std::move(final), std::move(indices), projections};
        frame.accepted = true;
        return std::optional(std::move(output));
    });
    if (result || input_rejected) {
        isolation.succeeded();
    }
    return result;
}
} // namespace engine::gpu
