/** @file
 * @brief 同输入专家gate/up投影的单提交波次；不把独立投影的晚错误提前发布。
 */
#pragma once
namespace engine::gpu {
Result<MetalMatvec::ExpertPairBatch>
MetalMatvec::project_expert_pairs_gpu(const MetalMatrix& gate, const MetalMatrix& up, const MetalVector& input,
                                      const MetalExpertIndices& indices, uint32_t rows, uint64_t reserve) {
    bool submitted = false;
    detail::SubmissionIsolation isolation(impl_ ? &impl_->failed : nullptr, submitted);
    auto result = attempt([&] {
        ExpertPairBatch output;
        require(impl_ && !impl_->failed && gate.impl_ && up.impl_ && input.impl_ && indices.impl_ &&
                    gate.impl_->context == impl_ && up.impl_->context == impl_ && input.impl_->context == impl_ &&
                    indices.impl_->context == impl_,
                ErrorCode::invalid_argument,
                "Expert wave ownership/state");
        const auto format = tensor::detail::packed_activation_type(gate.storage_type());
        // 可选优化只覆盖相同激活布局的最多16个专家；其余保持原逐项拒绝和预算合同。
        if (!format || format != tensor::detail::packed_activation_type(up.storage_type()) || indices.size() == 0 ||
            indices.size() > 16 || !rows || gate.columns() != up.columns() || input.size() != gate.columns() ||
            gate.rows() != uint64_t(rows) * indices.expert_count() || up.rows() != gate.rows() ||
            gate.rows() > UINT32_MAX) {
            return output;
        }
        const auto storage = type_info(*format);
        const auto blocks = gate.columns() / storage.block_elements;
        const auto xbytes = checked_mul(blocks, storage.block_bytes);
        const uint32_t count = 2 * indices.size();
        const auto workspace =
            checked_add(checked_add(xbytes, checked_mul(count, checked_mul(rows, 4))), checked_mul(count + 1, 4));
        if (checked_add(workspace, reserve) > impl_->budget - impl_->resident) {
            return output;
        }
        auto pool = NS::TransferPtr(NS::AutoreleasePool::alloc()->init());
        require(bool(pool), ErrorCode::resource_limit, "Expert wave autorelease pool");
        if (!impl_->expert_wave_checked) {
            auto function =
                NS::TransferPtr(impl_->library->newFunction(string("engine_quantized_expert_wave_ieee_msl400_v1")));
            if (function) {
                NS::Error* error = nullptr;
                auto pipeline = NS::TransferPtr(impl_->device->newComputePipelineState(function.get(), &error));
                require_created_pipeline(pipeline.get(), error, "Metal expert wave pipeline");
                if (pipeline->maxTotalThreadsPerThreadgroup() >= 64 &&
                    pipeline->staticThreadgroupMemoryLength() <= impl_->device->maxThreadgroupMemoryLength()) {
                    impl_->expert_wave_pipeline = std::move(pipeline);
                }
            }
            impl_->expert_wave_checked = true;
        }
        if (!impl_->expert_wave_pipeline) {
            return output;
        }
        activation_pipeline(*impl_);
        device_index_validation_pipeline(*impl_);
        output.values.reserve(count);
        output.flags.resize(count);
        for (uint32_t i = 0; i < count; ++i) {
            output.values.push_back(allocate_vector(rows));
        }
        auto temporary = buffer(*impl_, xbytes);
        auto status = buffer(*impl_, checked_mul(count + 1, 4));
        std::memset(status->contents(), 0, static_cast<size_t>(checked_mul(count + 1, 4)));
        auto command = NS::RetainPtr(impl_->queue->commandBuffer());
        require(bool(command), ErrorCode::resource_limit, "Expert wave command allocation");
        require(command->retainedReferences(), ErrorCode::unsupported, "Expert wave requires retained SDK resources");
        encode_activation(*impl_,
                          command.get(),
                          input.impl_->buffer.get(),
                          temporary.get(),
                          status.get(),
                          static_cast<uint32_t>(blocks),
                          *format);
        auto* validation = command->computeCommandEncoder();
        require(validation, ErrorCode::resource_limit, "Expert wave validation encoder");
        validation->setComputePipelineState(impl_->expert_validation_pipeline.get());
        validation->setBuffer(indices.impl_->buffer.get(), 0, 0);
        validation->setBuffer(status.get(), 0, 1);
        const std::array<uint32_t, 2> counts{indices.size(), indices.expert_count()};
        validation->setBytes(counts.data(), sizeof(counts), 2);
        validation->dispatchThreadgroups(MTL::Size(1, 1, 1), MTL::Size(1, 1, 1));
        validation->endEncoding();
        for (uint32_t i = 0; i < count; ++i) {
            const auto& weight = *(i % 2 == 0 ? gate.impl_ : up.impl_);
            const detail::PackedExpertProjectionParameters params{
                detail::packed_projection_parameters(weight.type, {0, rows, weight.columns}),
                i / 2,
                indices.size(),
                indices.expert_count()};
            auto* encoder = command->computeCommandEncoder();
            require(encoder, ErrorCode::resource_limit, "Expert wave projection encoder");
            encoder->setComputePipelineState(impl_->expert_wave_pipeline.get());
            encoder->setBuffer(weight.buffer.get(), 0, 0);
            encoder->setBuffer(temporary.get(), 0, 1);
            encoder->setBuffer(output.values[i].impl_->buffer.get(), 0, 2);
            encoder->setBuffer(status.get(), uint64_t(i + 1) * 4, 3);
            encoder->setBytes(&params, sizeof(params), 4);
            encoder->setBuffer(indices.impl_->buffer.get(), 0, 5);
            encoder->setBuffer(status.get(), 0, 6);
            encoder->dispatchThreadgroups(MTL::Size(rows, 1, 1), MTL::Size(64, 1, 1));
            encoder->endEncoding();
        }
        submitted = true;
        command->commit();
        command->waitUntilCompleted();
        require_completed_command(command.get(), "Metal expert wave command");
        const auto* flags = static_cast<const uint32_t*>(status->contents());
        std::copy_n(flags + 1, count, output.flags.begin());
        // 各投影互不依赖；晚专家的数值错误只能在原串行消费位置被接受，保留根错误和活动前缀。
        return output;
    });
    if (result) {
        isolation.succeeded();
    }
    return result;
}
} // namespace engine::gpu
