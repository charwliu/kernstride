/** @file
 * @brief matvec.cpp内的分片浮点专家上传及设备索引投影，保持原投影算术。
 */
#pragma once
namespace engine::gpu {
Result<MetalMatrix> MetalMatvec::upload_experts(DType type, std::span<const std::span<const std::byte>> weights,
                                                uint64_t rows_per_expert, uint64_t columns) {
    return attempt([&] {
        require(impl_ && !impl_->failed, ErrorCode::invalid_argument, "Metal floating expert upload ownership/state");
        const auto layout = detail::floating_expert_layout(type, weights, rows_per_expert, columns);
        require(layout.total_bytes <= impl_->budget - impl_->resident,
                ErrorCode::resource_limit,
                "Floating expert upload resident budget");
        require(layout.total_bytes <= impl_->device->maxBufferLength(),
                ErrorCode::resource_limit,
                "Floating expert upload buffer limit");
        for (const auto part : weights) {
            finite_weights(type, part);
        }
        auto pool = NS::TransferPtr(NS::AutoreleasePool::alloc()->init());
        require(bool(pool), ErrorCode::resource_limit, "Floating expert upload autorelease pool");
        auto storage = std::make_unique<MetalMatrix::Impl>();
        storage->context = impl_;
        storage->buffer = buffer(*impl_, layout.total_bytes);
        auto* output = static_cast<std::byte*>(storage->buffer->contents());
        uint64_t offset = 0;
        for (const auto part : weights) {
            std::memcpy(output + offset, part.data(), part.size());
            offset += layout.part_bytes;
        }
        storage->rows = layout.rows;
        storage->columns = layout.columns;
        storage->type = type;
        impl_->resident += layout.total_bytes;
        storage->charge = layout.total_bytes;
        return MetalMatrix(std::move(storage));
    });
}
bool MetalMatvec::has_floating_expert_kernel(tensor::ProjectionOrder order) const noexcept {
    if (!impl_) {
        return false;
    }
    if (order == tensor::ProjectionOrder::arm_fma16) {
        return impl_->floating_expert_available[1];
    }
    return detail::dense_arm64(order) && impl_->floating_expert_available[0];
}
Result<MetalVector>
MetalMatvec::project_expert_gpu(const MetalMatrix& matrix, const MetalVector& input, const MetalExpertIndices& indices,
                                uint32_t selected, uint32_t rows_per_expert, tensor::ProjectionOrder order) {
    bool submitted = false;
    detail::SubmissionIsolation isolation(impl_ ? &impl_->failed : nullptr, submitted);
    auto result = attempt([&] {
        require(impl_ && !impl_->failed && matrix.impl_ && matrix.impl_->context == impl_ && input.impl_ &&
                    input.impl_->context == impl_ && indices.impl_ && indices.impl_->context == impl_,
                ErrorCode::invalid_argument,
                "Metal floating expert ownership/state");
        const auto& weight = *matrix.impl_;
        require(weight.type == DType::f32 || weight.type == DType::bf16,
                ErrorCode::unsupported,
                "Metal floating expert requires F32/BF16");
        require(input.size() == weight.columns && rows_per_expert && selected < indices.size() &&
                    checked_mul(rows_per_expert, indices.expert_count()) == weight.rows,
                ErrorCode::invalid_argument,
                "Metal floating expert shape/selection");
        require(has_floating_expert_kernel(order),
                ErrorCode::unsupported,
                "MSL4 floating expert reduction/entrypoint missing");
        const bool arm16 = order == tensor::ProjectionOrder::arm_fma16;
        require(!arm16 || std::fegetround() == FE_TONEAREST,
                ErrorCode::unsupported,
                "Floating ARM16 expert requires nearest-even");
        const auto workspace = checked_add(checked_mul(rows_per_expert, 4), sizeof(uint32_t));
        require(
            workspace <= impl_->budget - impl_->resident, ErrorCode::resource_limit, "Floating expert output budget");
        auto pool = NS::TransferPtr(NS::AutoreleasePool::alloc()->init());
        require(bool(pool), ErrorCode::resource_limit, "Floating expert autorelease pool");
        const size_t pipeline_index = arm16 ? 1 : 0;
        device_expert_pipeline(*impl_,
                               impl_->floating_expert_pipelines[pipeline_index],
                               floating_expert_names[pipeline_index],
                               arm16 ? 1 : 64);
        auto output = allocate_vector(rows_per_expert);
        auto status = buffer(*impl_, sizeof(uint32_t));
        *static_cast<uint32_t*>(status->contents()) = 0;
        const detail::DenseExpertProjectionParameters params{
            detail::dense_projection_parameters(weight.type, {0, rows_per_expert, weight.columns}, order),
            selected,
            indices.size(),
            indices.expert_count()};
        auto command = NS::RetainPtr(impl_->queue->commandBuffer());
        require(bool(command), ErrorCode::resource_limit, "Floating expert command allocation");
        auto* encoder = command->computeCommandEncoder();
        require(encoder, ErrorCode::resource_limit, "Floating expert encoder allocation");
        encoder->setComputePipelineState(impl_->floating_expert_pipelines[pipeline_index].get());
        encoder->setBuffer(weight.buffer.get(), 0, 0);
        encoder->setBuffer(input.impl_->buffer.get(), 0, 1);
        encoder->setBuffer(output.impl_->buffer.get(), 0, 2);
        encoder->setBuffer(status.get(), 0, 3);
        encoder->setBytes(&params, sizeof(params), 4);
        encoder->setBuffer(indices.impl_->buffer.get(), 0, 5);
        if (arm16) {
            encoder->dispatchThreads(MTL::Size(rows_per_expert, 1, 1),
                                     MTL::Size(std::min<uint32_t>(64, rows_per_expert), 1, 1));
        } else {
            encoder->dispatchThreadgroups(MTL::Size(rows_per_expert, 1, 1), MTL::Size(64, 1, 1));
        }
        encoder->endEncoding();
        submitted = true;
        command->commit();
        command->waitUntilCompleted();
        require_completed_command(command.get(), "Metal floating expert command");
        require(*static_cast<uint32_t*>(status->contents()) == 0,
                ErrorCode::numerical,
                "Metal floating expert result/index invalid");
        return output;
    });
    if (result) {
        isolation.succeeded();
    }
    return result;
}
} // namespace engine::gpu
