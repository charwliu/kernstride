/** @file
 * @brief matvec.cpp内的常驻U32路由、显式诊断与设备专家间接投影。
 */
#pragma once
namespace engine::gpu {
namespace {
    /** @brief 创建指定设备索引管线；验证入口只要求单线程能力。
     * @param state 所属串行上下文。 @param destination 管线缓存。
     * @param name 离线入口。 @param threads 所需线程组宽度。
     */
    void device_expert_pipeline(detail::MetalContext& state, NS::SharedPtr<MTL::ComputePipelineState>& destination,
                                const char* name, uint32_t threads) {
        if (destination) {
            return;
        }
        auto function = NS::TransferPtr(state.library->newFunction(string(name)));
        require(bool(function), ErrorCode::unsupported, "MSL4 device expert function missing");
        NS::Error* error = nullptr;
        auto pipeline = NS::TransferPtr(state.device->newComputePipelineState(function.get(), &error));
        require_created_pipeline(pipeline.get(), error, "Metal device expert pipeline");
        require(pipeline->maxTotalThreadsPerThreadgroup() >= threads &&
                    pipeline->staticThreadgroupMemoryLength() <= state.device->maxThreadgroupMemoryLength(),
                ErrorCode::unsupported,
                "Metal device expert threadgroup limits");
        destination = std::move(pipeline);
    }
    /** @brief 延迟创建独立编号验证管线，不加载packed投影。
     * @param state 所属串行上下文。 */
    void device_index_validation_pipeline(detail::MetalContext& state) {
        require(state.expert_indices_available, ErrorCode::unsupported, "MSL4 expert index validation missing");
        device_expert_pipeline(state, state.expert_validation_pipeline, "engine_expert_indices_validate_msl400_v1", 1);
    }
    /** @brief 间接packed投影需要验证与投影两个入口。 @param state 所属串行上下文。 */
    void device_expert_pipelines(detail::MetalContext& state) {
        require(state.device_experts_available && state.packed_ieee_available,
                ErrorCode::unsupported,
                "MSL4 device expert entrypoints missing");
        device_index_validation_pipeline(state);
        device_expert_pipeline(state, state.expert_projection_pipeline, "engine_quantized_expert_ieee_msl400_v1", 64);
    }
} // namespace
bool MetalMatvec::has_device_expert_kernels() const noexcept {
    return impl_ && impl_->device_experts_available && impl_->packed_ieee_available;
}
bool MetalMatvec::has_device_routing_kernel() const noexcept {
    return impl_ && impl_->routing_scores_available && impl_->expert_indices_available;
}
Result<MetalDeviceRouting> MetalMatvec::route_device(const MetalVector& logits, tensor::Routing routing) {
    bool submitted = false;
    detail::SubmissionIsolation isolation(impl_ ? &impl_->failed : nullptr, submitted);
    auto result = attempt([&] {
        require(impl_ && !impl_->failed && logits.impl_ && logits.impl_->context == impl_,
                ErrorCode::invalid_argument,
                "Metal device routing ownership/state");
        tensor::detail::validate_routing(logits.size(),
                                         routing,
                                         "Metal device routing requires 1 <= top-k <= experts <= 256",
                                         "Metal device routing weight policy");
        const auto top_k = routing.top_k;
        const bool qwen = routing.profile == tensor::RoutingProfile::qwen_arm_vector;
        require(qwen || routing.profile == tensor::RoutingProfile::stable_bits,
                ErrorCode::unsupported,
                "Metal resident routing profile");
        require(std::fegetround() == FE_TONEAREST, ErrorCode::unsupported, "Device routing requires nearest-even");
        require(impl_->expert_indices_available && (qwen ? has_qwen_routing_kernel() : impl_->routing_scores_available),
                ErrorCode::unsupported,
                "MSL4 selected device routing kernel set incomplete");
        const auto workspace = checked_add(checked_add(checked_mul(logits.size(), 4), checked_mul(top_k, 8)), 4);
        require(
            workspace <= impl_->budget - impl_->resident, ErrorCode::resource_limit, "Device routing workspace budget");
        auto pool = NS::TransferPtr(NS::AutoreleasePool::alloc()->init());
        require(bool(pool), ErrorCode::resource_limit, "Device routing autorelease pool");
        if (qwen) {
            qwen_routing_pipeline(*impl_);
        } else {
            routing_pipelines(*impl_, true);
        }
        device_index_validation_pipeline(*impl_);
        auto indices = std::make_unique<MetalExpertIndices::Impl>();
        indices->context = impl_;
        indices->count = top_k;
        indices->experts = static_cast<uint32_t>(logits.size());
        indices->buffer = buffer(*impl_, checked_mul(top_k, 4));
        indices->charge = checked_mul(top_k, 4);
        impl_->resident += indices->charge;
        MetalDeviceRouting output{
            allocate_vector(logits.size()), allocate_vector(top_k), MetalExpertIndices(std::move(indices))};
        auto status = buffer(*impl_, 4);
        *static_cast<uint32_t*>(status->contents()) = 0;
        const auto params = detail::routing_parameters(static_cast<uint32_t>(logits.size()), routing);
        auto command = NS::RetainPtr(impl_->queue->commandBuffer());
        require(bool(command), ErrorCode::resource_limit, "Device routing command allocation");
        auto* encoder = command->computeCommandEncoder();
        require(encoder, ErrorCode::resource_limit, "Device routing encoder allocation");
        encoder->setComputePipelineState(qwen ? impl_->qwen_routing_pipeline.get() : impl_->routing_pipelines[0].get());
        encoder->setBuffer(logits.impl_->buffer.get(), 0, 0);
        encoder->setBuffer(output.probabilities.impl_->buffer.get(), 0, 1);
        encoder->setBuffer(output.weights.impl_->buffer.get(), 0, 2);
        encoder->setBuffer(output.experts.impl_->buffer.get(), 0, 3);
        encoder->setBuffer(status.get(), 0, 4);
        encoder->setBytes(params.data(), sizeof(params), 5);
        encoder->dispatchThreadgroups(MTL::Size(1, 1, 1), MTL::Size(qwen ? impl_->qwen_routing_threads : 1, 1, 1));
        encoder->endEncoding();
        encoder = command->computeCommandEncoder();
        require(encoder, ErrorCode::resource_limit, "Device routing validation encoder");
        encoder->setComputePipelineState(impl_->expert_validation_pipeline.get());
        encoder->setBuffer(output.experts.impl_->buffer.get(), 0, 0);
        encoder->setBuffer(status.get(), 0, 1);
        const std::array<uint32_t, 2> counts{top_k, static_cast<uint32_t>(logits.size())};
        encoder->setBytes(counts.data(), sizeof(counts), 2);
        encoder->dispatchThreadgroups(MTL::Size(1, 1, 1), MTL::Size(1, 1, 1));
        encoder->endEncoding();
        submitted = true;
        command->commit();
        command->waitUntilCompleted();
        require_completed_command(command.get(), "Metal device routing command");
        require(*static_cast<uint32_t*>(status->contents()) == 0,
                ErrorCode::numerical,
                "Device routing nonfinite result or invalid expert index");
        return output;
    });
    if (result) {
        isolation.succeeded();
    }
    return result;
}
Result<std::vector<uint32_t>> MetalMatvec::download(const MetalExpertIndices& indices) {
    auto result = attempt([&] {
        require(impl_ && !impl_->failed && indices.impl_ && indices.impl_->context == impl_,
                ErrorCode::invalid_argument,
                "Metal expert indices ownership/state");
        std::vector<uint32_t> output(indices.size());
        std::memcpy(output.data(), indices.impl_->buffer->contents(), checked_mul(output.size(), 4));
        std::array<bool, 256> seen{};
        for (auto id : output) {
            require(id < indices.expert_count() && !seen[id], ErrorCode::numerical, "Downloaded expert index invalid");
            seen[id] = true;
        }
        return output;
    });
    if (!result && result.error().code == ErrorCode::numerical && impl_) {
        impl_->failed = true;
    }
    return result;
}
Result<MetalVector>
MetalMatvec::project_packed_expert_gpu(const MetalMatrix& matrix, const MetalVector& input,
                                       const MetalExpertIndices& indices, uint32_t selected, uint32_t rows_per_expert) {
    bool submitted = false, input_rejected = false;
    detail::SubmissionIsolation isolation(impl_ ? &impl_->failed : nullptr, submitted);
    auto result = attempt([&] {
        require(impl_ && !impl_->failed && matrix.impl_ && matrix.impl_->context == impl_ && input.impl_ &&
                    input.impl_->context == impl_ && indices.impl_ && indices.impl_->context == impl_,
                ErrorCode::invalid_argument,
                "Metal indirect expert ownership/state");
        const auto& weight = *matrix.impl_;
        const auto format = tensor::detail::packed_activation_type(weight.type);
        require(format.has_value(), ErrorCode::unsupported, "Metal indirect expert packed format");
        require(std::fegetround() == FE_TONEAREST, ErrorCode::unsupported, "Indirect expert requires nearest-even");
        require(input.size() == weight.columns && rows_per_expert && selected < indices.size() &&
                    checked_mul(rows_per_expert, indices.expert_count()) == weight.rows && weight.rows <= UINT32_MAX,
                ErrorCode::invalid_argument,
                "Metal indirect expert shape/selection");
        require(has_device_expert_kernels() && has_gpu_activation_kernel(),
                ErrorCode::unsupported,
                "MSL4 indirect expert kernel set incomplete");
        const auto storage = type_info(*format);
        const auto blocks = weight.columns / storage.block_elements;
        const auto xbytes = checked_mul(blocks, storage.block_bytes);
        const auto workspace = checked_add(checked_add(xbytes, checked_mul(rows_per_expert, 4)), 4);
        require(workspace <= impl_->budget - impl_->resident,
                ErrorCode::resource_limit,
                "Indirect expert workspace budget");
        auto pool = NS::TransferPtr(NS::AutoreleasePool::alloc()->init());
        require(bool(pool), ErrorCode::resource_limit, "Indirect expert autorelease pool");
        activation_pipeline(*impl_);
        device_expert_pipelines(*impl_);
        auto output = allocate_vector(rows_per_expert);
        auto temporary = buffer(*impl_, xbytes), status = buffer(*impl_, 4);
        *static_cast<uint32_t*>(status->contents()) = 0;
        const detail::PackedExpertProjectionParameters params{
            detail::packed_projection_parameters(weight.type, {0, rows_per_expert, weight.columns}),
            selected,
            indices.size(),
            indices.expert_count()};
        auto command = NS::RetainPtr(impl_->queue->commandBuffer());
        require(bool(command), ErrorCode::resource_limit, "Indirect expert command allocation");
        encode_activation(*impl_,
                          command.get(),
                          input.impl_->buffer.get(),
                          temporary.get(),
                          status.get(),
                          static_cast<uint32_t>(blocks),
                          *format);
        auto* encoder = command->computeCommandEncoder();
        require(encoder, ErrorCode::resource_limit, "Indirect expert encoder allocation");
        encoder->setComputePipelineState(impl_->expert_projection_pipeline.get());
        encoder->setBuffer(weight.buffer.get(), 0, 0);
        encoder->setBuffer(temporary.get(), 0, 1);
        encoder->setBuffer(output.impl_->buffer.get(), 0, 2);
        encoder->setBuffer(status.get(), 0, 3);
        encoder->setBytes(&params, sizeof(params), 4);
        encoder->setBuffer(indices.impl_->buffer.get(), 0, 5);
        encoder->dispatchThreadgroups(MTL::Size(rows_per_expert, 1, 1), MTL::Size(64, 1, 1));
        encoder->endEncoding();
        submitted = true;
        command->commit();
        command->waitUntilCompleted();
        require_completed_command(command.get(), "Metal indirect expert command");
        const auto flags = *static_cast<uint32_t*>(status->contents());
        if ((flags & 2u) && !(flags & ~3u)) {
            input_rejected = true;
            fail(ErrorCode::numerical, "GPU Q8 activation scale or code rejected");
        }
        require(flags == 0, ErrorCode::numerical, "Metal indirect expert result/index invalid");
        return output;
    });
    if (result || input_rejected) {
        isolation.succeeded();
    }
    return result;
}
} // namespace engine::gpu
