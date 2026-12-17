/** @file
 * @brief 原ordinary/F64 RMS或其均值证书及有序输入投影的一次提交，保留独立状态和原逻辑语义。
 */
#pragma once
namespace engine::gpu {
Result<MetalNormProjectionOutput>
MetalMatvec::rms_project_packed_group(const MetalVector& input, const MetalVector& weight,
                                      std::span<const MetalMatrix* const> matrices, float epsilon,
                                      MetalNormProjectionActivity* activity) {
    return rms_project_packed_group_impl(input, weight, matrices, epsilon, activity, false);
}
Result<MetalNormProjectionOutput>
MetalMatvec::rms_project_packed_group_certified(const MetalVector& input, const MetalVector& weight,
                                                std::span<const MetalMatrix* const> matrices, float epsilon,
                                                MetalNormProjectionActivity* activity) {
    return rms_project_packed_group_impl(input, weight, matrices, epsilon, activity, true);
}
Result<MetalNormProjectionOutput>
MetalMatvec::rms_project_packed_group_impl(const MetalVector& input, const MetalVector& weight,
                                           std::span<const MetalMatrix* const> matrices, float epsilon,
                                           MetalNormProjectionActivity* activity, bool certified) {
    bool submitted = false, input_rejected = false;
    detail::SubmissionIsolation isolation(impl_ ? &impl_->failed : nullptr, submitted);
    auto result = attempt([&] {
        require(impl_ && !impl_->failed && input.impl_ && input.impl_->context == impl_ && weight.impl_ &&
                    weight.impl_->context == impl_ && weight.size() == input.size(),
                ErrorCode::invalid_argument,
                "Metal input projection group ownership/state");
        require(std::isfinite(epsilon) && epsilon > 0,
                ErrorCode::invalid_argument,
                "Metal RMS positive finite epsilon required");
        require(
            std::fegetround() == FE_TONEAREST, ErrorCode::unsupported, "Metal RMS requires nearest-even host profile");
        require(!matrices.empty() && matrices.size() <= 4,
                ErrorCode::invalid_argument,
                "Metal input projection group count");
        constexpr uint64_t control_bytes = 256; ///< root、零槽、5个独立状态及最多9份间接几何。
        const bool certificate = certified && input.size() <= 4096;
        const uint64_t certificate_bytes = certificate ? 64 : 0;
        /** @brief 完整投影原参数及分配计划；不复用量化结果或改变原native选择。 */
        struct Plan {
            const MetalMatrix::Impl* matrix;           ///< 同上下文不可变权重。
            detail::PackedProjectionParameters params; ///< 原完整行范围和格式。
            DType activation;                          ///< 临时 Q8 激活格式。
            uint64_t temporary_bytes;                  ///< 本投影独占Q8临时激活。
            uint64_t output_bytes;                     ///< 全部输出行。
            bool native = false;                       ///< 与原串行预算/能力选择一致。
        };
        std::vector<Plan> plans;
        plans.reserve(matrices.size());
        const auto free = impl_->budget - impl_->resident;
        const auto norm_bytes = checked_mul(input.size(), 4);
        uint64_t output_bytes = norm_bytes;
        uint64_t scratch_bytes =
            checked_add(checked_add(control_bytes, sizeof(MetalRmsDiagnostics)), certificate_bytes);
        uint64_t legacy_free = free >= norm_bytes ? free - norm_bytes : 0;
        bool native_eligible = false;
        for (const auto* value : matrices) {
            require(value && value->impl_ && value->impl_->context == impl_ && value->columns() == input.size(),
                    ErrorCode::invalid_argument,
                    "Metal input projection group matrix ownership/shape");
            const auto& matrix = *value->impl_;
            const auto format = tensor::detail::packed_activation_type(matrix.type);
            require(format.has_value(), ErrorCode::unsupported, "Metal resident packed format");
            const auto storage = type_info(*format);
            const auto blocks = matrix.columns / storage.block_elements;
            const auto temporary = checked_mul(blocks, storage.block_bytes);
            const auto bytes = checked_mul(matrix.rows, 4);
            const auto workspace = checked_add(checked_add(temporary, bytes), sizeof(uint32_t));
            const bool eligible = blocks <= 256 && workspace <= legacy_free && bytes <= legacy_free - workspace;
            native_eligible |= eligible;
            plans.push_back({&matrix,
                             detail::packed_projection_parameters(matrix.type, {0, matrix.rows, matrix.columns}),
                             *format,
                             temporary,
                             bytes,
                             eligible});
            output_bytes = checked_add(output_bytes, bytes);
            scratch_bytes = checked_add(scratch_bytes, temporary);
            legacy_free = bytes <= legacy_free ? legacy_free - bytes : 0;
        }
        require(checked_add(output_bytes, scratch_bytes) <= free,
                ErrorCode::resource_limit,
                "Metal input projection group workspace budget");
        auto pool = NS::TransferPtr(NS::AutoreleasePool::alloc()->init());
        require(bool(pool), ErrorCode::resource_limit, "Metal input projection group autorelease pool");
        rms_pipeline(*impl_);
        if (certificate && !impl_->rms_certified_pipeline) {
            auto function = NS::TransferPtr(impl_->library->newFunction(string("engine_rms_certified_f64_msl400_v1")));
            require(bool(function), ErrorCode::unsupported, "MSL4 certified RMS function missing");
            NS::Error* error = nullptr;
            auto pipeline = NS::TransferPtr(impl_->device->newComputePipelineState(function.get(), &error));
            require_created_pipeline(pipeline.get(), error, "Metal certified RMS pipeline");
            require(pipeline->maxTotalThreadsPerThreadgroup() >= 64 &&
                        pipeline->staticThreadgroupMemoryLength() <= impl_->device->maxThreadgroupMemoryLength(),
                    ErrorCode::unsupported,
                    "Metal certified RMS threadgroup limits");
            impl_->rms_certified_pipeline = std::move(pipeline);
        }
        activation_pipeline(*impl_);
        packed_pipeline(*impl_);
        const bool native_available = native_eligible && packed_native_pipelines(*impl_);
        for (auto& plan : plans) {
            plan.native &= native_available;
            if (plan.native) {
                scratch_bytes = checked_add(scratch_bytes, plan.output_bytes);
            }
        }
        require(checked_add(output_bytes, scratch_bytes) <= free,
                ErrorCode::resource_limit,
                "Metal input projection group native workspace budget");
        if (!impl_->input_projection_guard_pipeline) {
            auto function =
                NS::TransferPtr(impl_->library->newFunction(string("engine_qwen_moe_dispatch_guard_msl400_v1")));
            require(bool(function), ErrorCode::unsupported, "Metal input projection group guard missing");
            NS::Error* error = nullptr;
            auto pipeline = NS::TransferPtr(impl_->device->newComputePipelineState(function.get(), &error));
            require_created_pipeline(pipeline.get(), error, "Metal input projection group guard pipeline");
            require(pipeline->maxTotalThreadsPerThreadgroup() >= 1 &&
                        pipeline->staticThreadgroupMemoryLength() <= impl_->device->maxThreadgroupMemoryLength(),
                    ErrorCode::unsupported,
                    "Metal input projection group guard capability");
            impl_->input_projection_guard_pipeline = std::move(pipeline);
        }
        /** @brief 提交终态前持有所有资源；失败先隔离，之后才释放并归还完整逻辑费用。 */
        struct Frame {
            detail::MetalContext& state;                     ///< 原串行上下文。
            const bool& submitted;                           ///< 原实际提交标记。
            bool accepted = false;                           ///< 全成功或原纯Q8拒绝。
            uint64_t charge = 0;                             ///< 已分配scratch账本。
            NS::SharedPtr<MTL::CommandBuffer> command;       ///< 先于资源释放。
            std::vector<NS::SharedPtr<MTL::Buffer>> scratch; ///< 独占或缓存借出的全部中间缓冲。
            MetalNormProjectionOutput output;                ///< 只在完整成功后移出。
            /** @brief 引用owner原上下文和started实际提交标记，两者必须覆盖整个组生命周期。 */
            Frame(detail::MetalContext& owner, const bool& started) : state(owner), submitted(started) {
            }
            /** @brief 不抛异常地解除命令所有权及退账。 */
            ~Frame() noexcept {
                if (submitted && !accepted) {
                    state.failed = true;
                    state.clear_workspace_cache();
                }
                command.reset();
                output.projections.clear();
                output.normalized = MetalVector{};
                for (auto& value : scratch) {
                    state.release_buffer(value);
                }
                scratch.clear();
                state.resident -= charge;
            }
        } frame{*impl_, submitted};
        frame.scratch.reserve(2 + size_t(certificate) + 2 * plans.size());
        frame.output.projections.reserve(plans.size());
        const auto scratch = [&](uint64_t bytes) {
            auto value = buffer(*impl_, bytes);
            auto* pointer = value.get();
            frame.scratch.push_back(std::move(value));
            frame.charge += bytes;
            impl_->resident += bytes;
            return pointer;
        };
        auto* control = scratch(control_bytes);
        auto* diagnostic = scratch(sizeof(MetalRmsDiagnostics));
        auto* certificate_control = certificate ? scratch(certificate_bytes) : nullptr;
        if (certificate) {
            std::memset(certificate_control->contents(), 0, certificate_bytes);
        }
        std::memset(control->contents(), 0, control_bytes);
        frame.output.normalized = allocate_vector(input.size());
        /** @brief 当前投影的独占资源；地址在命令完成前不复用。 */
        struct Resources {
            MTL::Buffer* activation; ///< 原Q8临时布局。
            MTL::Buffer* domain;     ///< 可选逐行native/fallback域。
        };
        std::vector<Resources> resources;
        resources.reserve(plans.size());
        for (const auto& plan : plans) {
            frame.output.projections.push_back(allocate_vector(plan.params.rows));
            resources.push_back({scratch(plan.temporary_bytes), plan.native ? scratch(plan.output_bytes) : nullptr});
        }
        frame.command = NS::RetainPtr(impl_->queue->commandBuffer());
        require(bool(frame.command), ErrorCode::resource_limit, "Metal input projection group command allocation");
        require(frame.command->retainedReferences(),
                ErrorCode::unsupported,
                "Metal input projection group retained resources");
        // 0为首错，4为永久零，8为RMS状态，12..24为最多4个有序投影状态。
        uint32_t cursor = 28, previous = 1, previous_offset = 8;
        const auto guard = [&](MTL::Size groups) {
            require(cursor + 12 <= control_bytes,
                    ErrorCode::resource_limit,
                    "Metal input projection group control capacity");
            const auto args = cursor;
            cursor += 12;
            auto* encoder = frame.command->computeCommandEncoder();
            require(encoder, ErrorCode::resource_limit, "Metal input projection group guard encoder allocation");
            encoder->setComputePipelineState(impl_->input_projection_guard_pipeline.get());
            encoder->setBuffer(control, 0, 0);
            encoder->setBuffer(control, previous_offset, 1);
            encoder->setBuffer(control, args, 2);
            const std::array<uint32_t, 8> p{
                previous, uint32_t(groups.width), uint32_t(groups.height), uint32_t(groups.depth), 0, 0, 0, 0};
            encoder->setBytes(p.data(), sizeof(p), 3);
            encoder->dispatchThreadgroups(MTL::Size(1, 1, 1), MTL::Size(1, 1, 1));
            encoder->endEncoding();
            return args;
        };
        const auto encode = [&](MTL::ComputePipelineState* pipeline, uint32_t args, uint32_t threads, auto&& bind) {
            auto* encoder = frame.command->computeCommandEncoder();
            require(encoder, ErrorCode::resource_limit, "Metal input projection group compute encoder allocation");
            encoder->setComputePipelineState(pipeline);
            bind(encoder);
            encoder->dispatchThreadgroups(control, args, MTL::Size(threads, 1, 1));
            encoder->endEncoding();
        };
        for (uint32_t stage = 0; stage < (certificate ? 2u : 1u); ++stage) {
            auto* encoder = frame.command->computeCommandEncoder();
            require(encoder, ErrorCode::resource_limit, "Metal input projection group RMS encoder allocation");
            const auto p = detail::ieee_rms_parameters(uint32_t(input.size()), 1, {epsilon, tensor::RmsMath::f64_sum});
            const bool proving = certificate && stage == 0;
            encoder->setComputePipelineState(proving ? impl_->rms_certified_pipeline.get() : impl_->rms_pipeline.get());
            encoder->setBuffer(input.impl_->buffer.get(), 0, 0);
            encoder->setBuffer(weight.impl_->buffer.get(), 0, 1);
            encoder->setBuffer(frame.output.normalized.impl_->buffer.get(), 0, 2);
            encoder->setBuffer(control, 8, 3);
            encoder->setBytes(&p, sizeof(p), 4);
            encoder->setBuffer(proving ? certificate_control : diagnostic, 0, 5);
            if (certificate && !proving) {
                encoder->dispatchThreadgroups(certificate_control, 32, MTL::Size(64, 1, 1));
            } else {
                encoder->dispatchThreadgroups(MTL::Size(1, 1, 1), MTL::Size(64, 1, 1));
            }
            encoder->endEncoding();
        }
        for (size_t i = 0; i < plans.size(); ++i) {
            const auto& p = plans[i].params;
            const auto current = uint32_t(12 + 4 * i);
            const auto activation_args = guard(activation_groups(*impl_, p.blocks));
            const auto dispatch = detail::activation_quant_dispatch(plans[i].activation, p.blocks);
            encode(impl_->activation_pipeline.get(), activation_args, dispatch.threads, [&](auto* encoder) {
                encoder->setBuffer(frame.output.normalized.impl_->buffer.get(), 0, 0);
                encoder->setBuffer(resources[i].activation, 0, 1);
                encoder->setBuffer(control, current, 2);
                encoder->setBytes(dispatch.parameters.data(), sizeof(dispatch.parameters), 3);
            });
            // 本投影内部必须继续观察相同的前一逻辑状态，不能用量化自己的2/3位截断原精确行为。
            const auto projection_args = guard(MTL::Size(p.rows, 1, 1));
            const size_t modes = plans[i].native ? 2 : 1;
            for (size_t mode = 0; mode < modes; ++mode) {
                auto* pipeline =
                    plans[i].native ? impl_->packed_native_pipelines[mode].get() : impl_->quantized_pipeline.get();
                encode(pipeline, projection_args, plans[i].native ? 32 : impl_->quantized_threads, [&](auto* encoder) {
                    encoder->setBuffer(plans[i].matrix->buffer.get(), 0, 0);
                    encoder->setBuffer(resources[i].activation, 0, 1);
                    encoder->setBuffer(frame.output.projections[i].impl_->buffer.get(), 0, 2);
                    encoder->setBuffer(control, current, 3);
                    encoder->setBytes(&p, sizeof(p), 4);
                    if (plans[i].native) {
                        encoder->setBuffer(resources[i].domain, 0, 5);
                    }
                });
            }
            previous = uint32_t(i + 2);
            previous_offset = current;
        }
        guard(MTL::Size(0, 0, 0));
        submitted = true;
        frame.command->commit();
        frame.command->waitUntilCompleted();
        require_completed_command(frame.command.get(), "Metal input projection group command");
        const auto* states = static_cast<const uint32_t*>(control->contents());
        uint32_t first = 0;
        for (size_t i = 0; i <= plans.size(); ++i) {
            if (states[2 + i] && !first) {
                first = uint32_t(i + 1);
            }
        }
        require(states[0] == first, ErrorCode::numerical, "Metal input projection group root/status mismatch");
        require(states[2] == 0, ErrorCode::numerical, "Metal RMS nonfinite arithmetic/output");
        if (activity) {
            ++activity->norms;
        }
        for (size_t i = 0; i < plans.size(); ++i) {
            const auto flags = states[3 + i];
            if ((flags & 2u) && !(flags & ~3u)) {
                input_rejected = true;
                frame.accepted = true;
                fail(ErrorCode::numerical, "GPU Q8 activation scale or code rejected");
            }
            require(flags == 0, ErrorCode::numerical, "Metal resident packed nonfinite output");
            if (activity) {
                ++activity->projections;
            }
        }
        frame.accepted = true;
        return std::move(frame.output);
    });
    if (result || input_rejected) {
        isolation.succeeded();
    }
    return result;
}
} // namespace engine::gpu
