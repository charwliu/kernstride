/** @file
 * @brief 显式并行RMS证书、同命令精确回退与终态后发布。
 */
#pragma once
namespace engine::gpu {
Result<MetalVector> MetalMatvec::rms_norm_certified(const MetalVector& input, const MetalVector* weight,
                                                    tensor::RmsOptions options, MetalRmsCertificate* certificate) {
    if (options.math != tensor::RmsMath::f64_sum) {
        return unexpected_error(ErrorCode::invalid_argument, "Certified Metal RMS requires F64 sum");
    }
    if (input.size() > 4096) {
        auto value = rms_norm(input, weight, options);
        if (value && certificate) {
            *certificate = {};
        }
        return value;
    }
    bool submitted = false;
    detail::SubmissionIsolation isolation(impl_ ? &impl_->failed : nullptr, submitted);
    auto result = attempt([&] {
        require(impl_ && !impl_->failed && input.impl_ && input.impl_->context == impl_,
                ErrorCode::invalid_argument,
                "Metal RMS input ownership/state");
        require(std::isfinite(options.epsilon) && options.epsilon > 0,
                ErrorCode::invalid_argument,
                "Metal RMS positive finite epsilon required");
        require(options.gain == tensor::RmsGain::ordinary || (options.gain == tensor::RmsGain::centered && weight),
                ErrorCode::invalid_argument,
                "Metal RMS unknown gain");
        require(!weight || (weight->impl_ && weight->impl_->context == impl_ && weight->size() == input.size()),
                ErrorCode::invalid_argument,
                "Metal RMS gain shape/ownership");
        require(
            std::fegetround() == FE_TONEAREST, ErrorCode::unsupported, "Metal RMS requires nearest-even host profile");
        constexpr uint64_t control_bytes = 64; ///< 证书及offset32的间接几何。
        constexpr uint64_t scratch_bytes = control_bytes + sizeof(uint32_t) + sizeof(MetalRmsDiagnostics);
        require(checked_add(checked_mul(input.size(), 4), scratch_bytes) <= impl_->budget - impl_->resident,
                ErrorCode::resource_limit,
                "Metal RMS workspace budget");
        auto pool = NS::TransferPtr(NS::AutoreleasePool::alloc()->init());
        require(bool(pool), ErrorCode::resource_limit, "Metal RMS autorelease pool");
        rms_pipeline(*impl_);
        if (!impl_->rms_certified_pipeline) {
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
        /** @brief 命令终态前持有输出及全部scratch；失败先隔离再释放，账本覆盖所有临时缓冲。 */
        struct Frame {
            detail::MetalContext& state;                       ///< 原串行上下文。
            const bool& submitted;                             ///< 实际提交标志，覆盖本对象寿命。
            bool success = false;                              ///< 完整原数值及SDK终态通过。
            uint64_t charge = 0;                               ///< scratch逻辑费用。
            NS::SharedPtr<MTL::CommandBuffer> command;         ///< 先于资源释放。
            std::array<NS::SharedPtr<MTL::Buffer>, 3> scratch; ///< 控制、状态及旧诊断。
            MetalVector output;                                ///< 成功前不发布。
            /** @brief 从owner和started借用覆盖Frame寿命的上下文及提交状态。 */
            Frame(detail::MetalContext& owner, const bool& started) : state(owner), submitted(started) {
            }
            /** @brief 不抛异常地隔离、释放和退账。 */
            ~Frame() noexcept {
                if (submitted && !success) {
                    state.failed = true;
                    state.clear_workspace_cache();
                }
                command.reset();
                output = MetalVector{};
                for (auto& item : scratch) {
                    state.release_buffer(item);
                }
                state.resident -= charge;
            }
        } frame{*impl_, submitted};
        const auto allocate = [&](size_t slot, uint64_t bytes) {
            frame.scratch[slot] = buffer(*impl_, bytes);
            frame.charge += bytes;
            impl_->resident += bytes;
            return frame.scratch[slot].get();
        };
        auto* control = allocate(0, control_bytes);
        auto* status = allocate(1, sizeof(uint32_t));
        auto* diagnostic = allocate(2, sizeof(MetalRmsDiagnostics));
        std::memset(control->contents(), 0, control_bytes);
        *static_cast<uint32_t*>(status->contents()) = 0;
        frame.output = allocate_vector(input.size());
        const auto params = detail::ieee_rms_parameters(
            static_cast<uint32_t>(input.size()), detail::rms_gain_code(weight != nullptr, options.gain), options);
        frame.command = NS::RetainPtr(impl_->queue->commandBuffer());
        require(bool(frame.command), ErrorCode::resource_limit, "Metal RMS command allocation");
        require(frame.command->retainedReferences(), ErrorCode::unsupported, "Metal RMS retained resources");
        for (uint32_t stage = 0; stage < 2; ++stage) {
            auto* encoder = frame.command->computeCommandEncoder();
            require(encoder, ErrorCode::resource_limit, "Metal RMS encoder allocation");
            encoder->setComputePipelineState(stage == 0 ? impl_->rms_certified_pipeline.get()
                                                        : impl_->rms_pipeline.get());
            encoder->setBuffer(input.impl_->buffer.get(), 0, 0);
            encoder->setBuffer(weight ? weight->impl_->buffer.get() : input.impl_->buffer.get(), 0, 1);
            encoder->setBuffer(frame.output.impl_->buffer.get(), 0, 2);
            encoder->setBuffer(status, 0, 3);
            encoder->setBytes(&params, sizeof(params), 4);
            encoder->setBuffer(stage == 0 ? control : diagnostic, 0, 5);
            if (stage == 0) {
                encoder->dispatchThreadgroups(MTL::Size(1, 1, 1), MTL::Size(64, 1, 1));
            } else {
                encoder->dispatchThreadgroups(control, 32, MTL::Size(64, 1, 1));
            }
            encoder->endEncoding();
        }
        submitted = true;
        frame.command->commit();
        frame.command->waitUntilCompleted();
        require_completed_command(frame.command.get(), "Metal RMS command");
        require(*static_cast<uint32_t*>(status->contents()) == 0,
                ErrorCode::numerical,
                "Metal RMS nonfinite arithmetic/output");
        if (certificate) {
            const auto* bytes = static_cast<const std::byte*>(control->contents());
            MetalRmsCertificate value;
            std::memcpy(&value.floor_sum, bytes, 8);
            std::memcpy(&value.base_exponent, bytes + 8, 4);
            std::memcpy(&value.lower_mean_bits, bytes + 12, 4);
            std::memcpy(&value.upper_mean_bits, bytes + 16, 4);
            uint32_t accepted = 0;
            std::memcpy(&accepted, bytes + 20, 4);
            value.accepted = accepted != 0;
            *certificate = value;
        }
        frame.success = true;
        return std::move(frame.output);
    });
    if (result) {
        isolation.succeeded();
    }
    return result;
}
} // namespace engine::gpu
