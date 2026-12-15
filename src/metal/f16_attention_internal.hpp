/** @file
 * @brief 仅由matvec.cpp包含的F16注意力设备状态、算子编排和延迟提交实现。 */
#pragma once
namespace engine::gpu {
namespace detail {
    /** @brief pending保留身份令牌，防止reset或销毁后的缓存地址重用。 */
    struct F16AttentionIdentity {};
    /** @brief 真实16位设备存储及独立预算归还；没有F32向量别名。 */
    struct F16AttentionStorage {
        std::shared_ptr<MetalContext> context; ///< 串行上下文。
        NS::SharedPtr<MTL::Buffer> buffer;     ///< 专有F16缓冲区。
        uint64_t count = 0;                    ///< F16元素数。
        uint64_t charge = 0;                   ///< 已计入预算的字节数。
        /** @brief 在自动释放池内释放存储并归还预算。 */
        ~F16AttentionStorage() {
            auto pool = NS::TransferPtr(NS::AutoreleasePool::alloc()->init());
            buffer.reset();
            if (context) {
                context->resident -= charge;
            }
        }
    };
} // namespace detail
/** @brief 固定256维独占原始F16缓存与位置身份。 */
struct MetalF16AttentionCache::Impl {
    std::shared_ptr<detail::MetalContext> context;          ///< 所属上下文。
    std::shared_ptr<detail::F16AttentionIdentity> identity; ///< 缓存代际。
    std::unique_ptr<detail::F16AttentionStorage> keys;      ///< 位置、KV头、256维。
    std::unique_ptr<detail::F16AttentionStorage> values;    ///< 同布局原始F16值。
    uint32_t query_heads = 0;                               ///< 查询头数。
    uint32_t kv_heads = 0;                                  ///< KV头数。
    uint32_t capacity = 0;                                  ///< 最大词元数。
    uint32_t position = 0;                                  ///< 已提交位置。
};
/** @brief 当前未提交键值及其原缓存身份/位置；不持有原GPU历史。 */
struct MetalF16AttentionPending::Impl {
    std::shared_ptr<detail::MetalContext> context;          ///< 原上下文。
    std::shared_ptr<detail::F16AttentionIdentity> identity; ///< 原缓存代际。
    std::unique_ptr<detail::F16AttentionStorage> keys;      ///< 当前键。
    std::unique_ptr<detail::F16AttentionStorage> values;    ///< 当前值。
    uint32_t position = 0;                                  ///< 准备时的位置。
};
MetalF16AttentionCache::MetalF16AttentionCache() noexcept = default;
MetalF16AttentionCache::MetalF16AttentionCache(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {
}
MetalF16AttentionCache::MetalF16AttentionCache(MetalF16AttentionCache&& other) noexcept = default;
MetalF16AttentionCache& MetalF16AttentionCache::operator=(MetalF16AttentionCache&& other) noexcept = default;
MetalF16AttentionCache::~MetalF16AttentionCache() = default;
bool MetalF16AttentionCache::valid() const noexcept {
    return bool(impl_);
}
uint32_t MetalF16AttentionCache::size() const noexcept {
    return impl_ ? impl_->position : 0;
}
uint32_t MetalF16AttentionCache::capacity() const noexcept {
    return impl_ ? impl_->capacity : 0;
}
MetalF16AttentionPending::MetalF16AttentionPending() noexcept = default;
MetalF16AttentionPending::MetalF16AttentionPending(MetalF16AttentionPending&& other) noexcept = default;
MetalF16AttentionPending& MetalF16AttentionPending::operator=(MetalF16AttentionPending&& other) noexcept = default;
MetalF16AttentionPending::~MetalF16AttentionPending() = default;
bool MetalF16AttentionPending::ready() const noexcept {
    return bool(impl_);
}
const MetalF16AttentionOutput& MetalF16AttentionPending::output() const noexcept {
    return output_;
}
namespace {
    /** @brief 分配真实F16设备存储并在成功后计入预算。
     * @param context 串行上下文。 @param count F16元素数。 @return 独占存储。 */
    std::unique_ptr<detail::F16AttentionStorage>
    allocate_f16(const std::shared_ptr<detail::MetalContext>& context, uint64_t count) {
        require(count > 0 && count <= UINT32_MAX, ErrorCode::bounds, "F16 storage count");
        const auto charge = checked_mul(count, 2);
        require(charge <= context->budget - context->resident, ErrorCode::resource_limit, "F16 storage budget");
        auto out = std::make_unique<detail::F16AttentionStorage>();
        out->context = context;
        out->buffer = buffer(*context, charge);
        out->count = count;
        out->charge = charge;
        context->resident += charge;
        return out;
    }
    /** @brief 延迟建立四条F16注意力管线。 @param state 串行上下文。 */
    void f16_attention_pipelines(detail::MetalContext& state) {
        require(state.f16_attention_available, ErrorCode::unsupported, "MSL4 F16 attention entrypoints missing");
        constexpr std::array names{"engine_pack_f16_msl400_v1",
                                   "engine_attention_qk256_f16_msl400_v1",
                                   "engine_attention_softmax_f16_arm_msl400_v1",
                                   "engine_attention_pv256_f16_msl400_v1"};
        for (size_t i = 0; i < names.size(); ++i) {
            if (state.f16_attention_pipelines[i]) {
                continue;
            }
            auto function = NS::TransferPtr(state.library->newFunction(string(names[i])));
            require(bool(function), ErrorCode::unsupported, "MSL4 F16 attention entrypoint missing");
            NS::Error* error = nullptr;
            auto pipe = NS::TransferPtr(state.device->newComputePipelineState(function.get(), &error));
            require_created_pipeline(pipe.get(), error, "Metal F16 attention pipeline");
            require(pipe->maxTotalThreadsPerThreadgroup() >= 64 &&
                        pipe->staticThreadgroupMemoryLength() <= state.device->maxThreadgroupMemoryLength(),
                    ErrorCode::unsupported,
                    "Metal F16 attention threadgroup limits");
            state.f16_attention_pipelines[i] = std::move(pipe);
        }
    }
    /** @brief 在现有命令内编码F32到F16，不提交或等待。
     * @param state 串行上下文。 @param command 命令。 @param input F32缓冲区。 @param output F16缓冲区。
     * @param count 元素数。 @param status 错误位。 */
    void encode_f16_pack(detail::MetalContext& state, MTL::CommandBuffer* command, MTL::Buffer* input,
                         MTL::Buffer* output, uint32_t count, MTL::Buffer* status) {
        auto* encoder = command->computeCommandEncoder();
        require(encoder, ErrorCode::resource_limit, "F16 pack encoder");
        encoder->setComputePipelineState(state.f16_attention_pipelines[0].get());
        encoder->setBuffer(input, 0, 0);
        encoder->setBuffer(output, 0, 1);
        encoder->setBuffer(status, 0, 2);
        const FusedParams params{count, {0, 0, 0, 0, 0, 0, 0}};
        encoder->setBytes(&params, sizeof(params), 3);
        encoder->dispatchThreadgroups(MTL::Size((uint64_t(count) + 63) / 64, 1, 1), MTL::Size(64, 1, 1));
        encoder->endEncoding();
    }
} // namespace
bool MetalMatvec::has_f16_attention_kernel() const noexcept {
    return impl_ && impl_->f16_attention_available;
}
std::string_view MetalMatvec::f16_attention_math_profile() const noexcept {
    return has_f16_attention_kernel() ? metal_f16_attention_math_profile : std::string_view{};
}
Result<MetalF16AttentionCache> MetalMatvec::create_f16_attention_cache(uint32_t qh, uint32_t kh, uint32_t capacity) {
    return attempt([&] {
        require(impl_ && !impl_->failed, ErrorCode::invalid_argument, "F16 attention executor moved/failed");
        require(qh && kh && qh % kh == 0 && capacity && capacity <= 4096,
                ErrorCode::invalid_argument,
                "F16 attention heads/capacity");
        const auto count = checked_mul(checked_mul(capacity, kh), 256);
        require(
            count <= UINT32_MAX && checked_mul(qh, 4096) <= UINT32_MAX, ErrorCode::bounds, "F16 attention index range");
        require(checked_mul(count, 4) <= impl_->budget - impl_->resident,
                ErrorCode::resource_limit,
                "F16 complete KV budget");
        auto pool = NS::TransferPtr(NS::AutoreleasePool::alloc()->init());
        require(bool(pool), ErrorCode::resource_limit, "F16 cache pool");
        f16_attention_pipelines(*impl_);
        auto c = std::make_unique<MetalF16AttentionCache::Impl>();
        c->context = impl_;
        c->query_heads = qh;
        c->kv_heads = kh;
        c->capacity = capacity;
        c->keys = allocate_f16(impl_, count);
        c->values = allocate_f16(impl_, count);
        auto result = MetalF16AttentionCache(std::move(c));
        auto reset = reset_f16_attention_cache(result);
        if (!reset) {
            fail_owned(std::move(reset).error());
        }
        return result;
    });
}
Result<void> MetalMatvec::reset_f16_attention_cache(MetalF16AttentionCache& cache) {
    bool submitted = false;
    detail::SubmissionIsolation isolation(impl_ ? &impl_->failed : nullptr, submitted);
    auto result = attempt([&] {
        require(impl_ && !impl_->failed && cache.impl_ && cache.impl_->context == impl_,
                ErrorCode::invalid_argument,
                "F16 reset ownership/state");
        auto identity = std::make_shared<detail::F16AttentionIdentity>();
        auto pool = NS::TransferPtr(NS::AutoreleasePool::alloc()->init());
        require(bool(pool), ErrorCode::resource_limit, "F16 reset pool");
        auto command = NS::RetainPtr(impl_->queue->commandBuffer());
        require(bool(command), ErrorCode::resource_limit, "F16 reset command");
        auto* encoder = command->blitCommandEncoder();
        require(encoder, ErrorCode::resource_limit, "F16 reset blit");
        encoder->fillBuffer(cache.impl_->keys->buffer.get(), NS::Range(0, cache.impl_->keys->charge), 0);
        encoder->fillBuffer(cache.impl_->values->buffer.get(), NS::Range(0, cache.impl_->values->charge), 0);
        encoder->endEncoding();
        submitted = true;
        command->commit();
        command->waitUntilCompleted();
        require_completed_command(command.get(), "F16 reset");
        cache.impl_->identity = std::move(identity);
        cache.impl_->position = 0;
        return true;
    });
    if (result) {
        isolation.succeeded();
    }
    if (!result) {
        return std::unexpected(std::move(result).error());
    }
    return {};
}
Result<MetalF16AttentionSnapshot>
MetalMatvec::snapshot_f16_attention(const MetalF16AttentionCache& cache, bool physical) {
    return attempt([&] {
        require(impl_ && !impl_->failed && cache.impl_ && cache.impl_->context == impl_,
                ErrorCode::invalid_argument,
                "F16 snapshot ownership/state");
        const auto& c = *cache.impl_;
        const auto count = uint64_t(physical ? c.capacity : c.position) * c.kv_heads * 256;
        MetalF16AttentionSnapshot out;
        out.size = c.position;
        out.keys.resize(count);
        out.values.resize(count);
        if (count) {
            std::memcpy(out.keys.data(), c.keys->buffer->contents(), count * 2);
            std::memcpy(out.values.data(), c.values->buffer->contents(), count * 2);
        }
        return out;
    });
}
Result<void> MetalMatvec::load_f16_attention_prefix(MetalF16AttentionCache& cache, const MetalVector& keys,
                                                    const MetalVector& values, uint32_t tokens) {
    bool submitted = false;
    detail::SubmissionIsolation isolation(impl_ ? &impl_->failed : nullptr, submitted);
    auto result = attempt([&] {
        require(impl_ && !impl_->failed && cache.impl_ && cache.impl_->context == impl_ && keys.impl_ && values.impl_ &&
                    keys.impl_->context == impl_ && values.impl_->context == impl_,
                ErrorCode::invalid_argument,
                "F16 prefix ownership/state");
        auto& c = *cache.impl_;
        require(
            c.position == 0 && tokens > 0 && tokens <= c.capacity, ErrorCode::bounds, "F16 prefix position/capacity");
        const auto count = uint64_t(tokens) * c.kv_heads * 256;
        require(keys.size() == count && values.size() == count, ErrorCode::invalid_argument, "F16 prefix shape");
        require(std::fegetround() == FE_TONEAREST, ErrorCode::unsupported, "F16 prefix nearest-even");
        require(4 <= impl_->budget - impl_->resident, ErrorCode::resource_limit, "F16 prefix workspace");
        auto identity = std::make_shared<detail::F16AttentionIdentity>();
        auto pool = NS::TransferPtr(NS::AutoreleasePool::alloc()->init());
        require(bool(pool), ErrorCode::resource_limit, "F16 prefix pool");
        f16_attention_pipelines(*impl_);
        auto status = buffer(*impl_, 4);
        *static_cast<uint32_t*>(status->contents()) = 0;
        auto command = NS::RetainPtr(impl_->queue->commandBuffer());
        require(bool(command), ErrorCode::resource_limit, "F16 prefix command");
        encode_f16_pack(
            *impl_, command.get(), keys.impl_->buffer.get(), c.keys->buffer.get(), uint32_t(count), status.get());
        encode_f16_pack(
            *impl_, command.get(), values.impl_->buffer.get(), c.values->buffer.get(), uint32_t(count), status.get());
        submitted = true;
        command->commit();
        command->waitUntilCompleted();
        require_completed_command(command.get(), "F16 prefix");
        require(
            *static_cast<uint32_t*>(status->contents()) == 0, ErrorCode::numerical, "F16 prefix nonfinite conversion");
        c.identity = std::move(identity);
        c.position = tokens;
        return true;
    });
    if (result) {
        isolation.succeeded();
    }
    if (!result) {
        return std::unexpected(std::move(result).error());
    }
    return {};
}
Result<MetalF16AttentionPending>
MetalMatvec::prepare_attention(const MetalF16AttentionCache& cache, const MetalVector& query, const MetalVector& key,
                               const MetalVector& value, tensor::AttentionMath math) {
    bool submitted = false;
    detail::SubmissionIsolation isolation(impl_ ? &impl_->failed : nullptr, submitted);
    auto result = attempt([&] {
        require(impl_ && !impl_->failed && cache.impl_ && cache.impl_->context == impl_ && query.impl_ && key.impl_ &&
                    value.impl_ && query.impl_->context == impl_ && key.impl_->context == impl_ &&
                    value.impl_->context == impl_,
                ErrorCode::invalid_argument,
                "F16 prepare ownership/state");
        const auto& c = *cache.impl_;
        require(c.position < c.capacity, ErrorCode::bounds, "F16 prepare capacity");
        require(math == tensor::AttentionMath::qwen_arm_f16,
                ErrorCode::unsupported,
                "F16 KV cache requires Qwen ARM attention arithmetic");
        const uint64_t qcount = uint64_t(c.query_heads) * 256, kcount = uint64_t(c.kv_heads) * 256,
                       count = c.position + 1, padded = detail::qwen_f16_attention_padded(uint32_t(count));
        require(query.size() == qcount && key.size() == kcount && value.size() == kcount,
                ErrorCode::invalid_argument,
                "F16 prepare shape");
        require(std::fegetround() == FE_TONEAREST, ErrorCode::unsupported, "F16 prepare nearest-even");
        const auto scores = checked_mul(c.query_heads, count), rounded = checked_mul(c.query_heads, padded);
        const auto workspace =
            checked_add(checked_add(checked_mul(kcount, 4), checked_mul(qcount, 6)),
                        checked_add(checked_mul(scores, 8), checked_add(checked_mul(rounded, 2), 4)));
        require(
            workspace <= impl_->budget - impl_->resident, ErrorCode::resource_limit, "F16 attention workspace budget");
        auto pool = NS::TransferPtr(NS::AutoreleasePool::alloc()->init());
        require(bool(pool), ErrorCode::resource_limit, "F16 prepare pool");
        f16_attention_pipelines(*impl_);
        MetalF16AttentionPending out;
        auto p = std::make_unique<MetalF16AttentionPending::Impl>();
        p->context = impl_;
        p->identity = c.identity;
        p->position = c.position;
        p->keys = allocate_f16(impl_, kcount);
        p->values = allocate_f16(impl_, kcount);
        out.output_ = {allocate_vector(qcount), allocate_vector(scores), allocate_vector(scores)};
        auto q = allocate_f16(impl_, qcount), probabilities = allocate_f16(impl_, rounded);
        auto status = buffer(*impl_, 4);
        *static_cast<uint32_t*>(status->contents()) = 0;
        auto command = NS::RetainPtr(impl_->queue->commandBuffer());
        require(bool(command), ErrorCode::resource_limit, "F16 prepare command");
        encode_f16_pack(
            *impl_, command.get(), query.impl_->buffer.get(), q->buffer.get(), uint32_t(qcount), status.get());
        encode_f16_pack(
            *impl_, command.get(), key.impl_->buffer.get(), p->keys->buffer.get(), uint32_t(kcount), status.get());
        encode_f16_pack(
            *impl_, command.get(), value.impl_->buffer.get(), p->values->buffer.get(), uint32_t(kcount), status.get());
        const auto params = detail::qwen_f16_attention_parameters(c.query_heads, c.kv_heads, c.position);
        for (size_t stage = 1; stage <= 3; ++stage) {
            auto* encoder = command->computeCommandEncoder();
            require(encoder, ErrorCode::resource_limit, "F16 attention encoder");
            encoder->setComputePipelineState(impl_->f16_attention_pipelines[stage].get());
            if (stage == 2) {
                const std::array buffers{out.output_.scores.impl_->buffer.get(),
                                         out.output_.probabilities.impl_->buffer.get(),
                                         probabilities->buffer.get(),
                                         status.get()};
                for (size_t i = 0; i < buffers.size(); ++i) {
                    encoder->setBuffer(buffers[i], 0, i);
                }
                encoder->setBytes(params.data(), sizeof(params), 4);
            } else {
                const std::array buffers{stage == 1 ? q->buffer.get() : probabilities->buffer.get(),
                                         stage == 1 ? c.keys->buffer.get() : c.values->buffer.get(),
                                         stage == 1 ? p->keys->buffer.get() : p->values->buffer.get(),
                                         stage == 1 ? out.output_.scores.impl_->buffer.get()
                                                    : out.output_.values.impl_->buffer.get(),
                                         status.get()};
                for (size_t i = 0; i < buffers.size(); ++i) {
                    encoder->setBuffer(buffers[i], 0, i);
                }
                encoder->setBytes(params.data(), sizeof(params), 5);
            }
            const auto width = stage == 1 ? scores : (stage == 2 ? c.query_heads : qcount);
            encoder->dispatchThreadgroups(MTL::Size((width + 63) / 64, 1, 1), MTL::Size(64, 1, 1));
            encoder->endEncoding();
        }
        submitted = true;
        command->commit();
        command->waitUntilCompleted();
        require_completed_command(command.get(), "F16 attention compute");
        require(
            *static_cast<uint32_t*>(status->contents()) == 0, ErrorCode::numerical, "F16 attention nonfinite stage");
        out.impl_ = std::move(p);
        return out;
    });
    if (result) {
        isolation.succeeded();
    }
    return result;
}
Result<void> MetalMatvec::commit_attention(MetalF16AttentionCache& cache, MetalF16AttentionPending& pending) {
    std::array caches{&cache};
    std::array results{&pending};
    return commit_attention_batch(caches, results);
}
Result<void> MetalMatvec::commit_attention_batch(std::span<MetalF16AttentionCache* const> caches,
                                                 std::span<MetalF16AttentionPending* const> pending) {
    bool submitted = false;
    detail::SubmissionIsolation isolation(impl_ ? &impl_->failed : nullptr, submitted);
    auto result = attempt([&] {
        require(impl_ && !impl_->failed && !caches.empty() && caches.size() == pending.size(),
                ErrorCode::invalid_argument,
                "F16 batch executor/count");
        for (size_t i = 0; i < caches.size(); ++i) {
            require(caches[i] && pending[i] && caches[i]->impl_ && pending[i]->impl_,
                    ErrorCode::invalid_argument,
                    "F16 batch empty handle");
            const auto& c = *caches[i]->impl_;
            const auto& p = *pending[i]->impl_;
            require(c.context == impl_ && p.context == impl_ && c.identity == p.identity && c.position == p.position &&
                        c.position < c.capacity,
                    ErrorCode::invalid_argument,
                    "F16 batch ownership/stale/capacity");
            for (size_t j = 0; j < i; ++j) {
                require(caches[j] != caches[i] && pending[j] != pending[i],
                        ErrorCode::invalid_argument,
                        "F16 batch duplicate");
            }
        }
        auto pool = NS::TransferPtr(NS::AutoreleasePool::alloc()->init());
        require(bool(pool), ErrorCode::resource_limit, "F16 commit pool");
        auto command = NS::RetainPtr(impl_->queue->commandBuffer());
        require(bool(command), ErrorCode::resource_limit, "F16 commit command");
        auto* encoder = command->blitCommandEncoder();
        require(encoder, ErrorCode::resource_limit, "F16 commit blit");
        for (size_t i = 0; i < caches.size(); ++i) {
            auto& c = *caches[i]->impl_;
            const auto& p = *pending[i]->impl_;
            const auto bytes = p.keys->charge, offset = uint64_t(c.position) * bytes;
            encoder->copyFromBuffer(p.keys->buffer.get(), 0, c.keys->buffer.get(), offset, bytes);
            encoder->copyFromBuffer(p.values->buffer.get(), 0, c.values->buffer.get(), offset, bytes);
        }
        encoder->endEncoding();
        submitted = true;
        command->commit();
        command->waitUntilCompleted();
        require_completed_command(command.get(), "F16 KV commit");
        for (size_t i = 0; i < caches.size(); ++i) {
            ++caches[i]->impl_->position;
            pending[i]->impl_.reset();
        }
        return true;
    });
    if (result) {
        isolation.succeeded();
    }
    if (!result) {
        return std::unexpected(std::move(result).error());
    }
    return {};
}
Result<void> MetalMatvec::commit_qwen_state_batch(std::span<MetalGdnCache* const> gdn_caches,
                                                  std::span<MetalGdnPending* const> gdn_pending,
                                                  std::span<MetalF16AttentionCache* const> attention_caches,
                                                  std::span<MetalF16AttentionPending* const> attention_pending) {
    auto result = attempt([&] {
        require(impl_ && !impl_->failed && !gdn_caches.empty() && gdn_caches.size() == gdn_pending.size() &&
                    !attention_caches.empty() && attention_caches.size() == attention_pending.size(),
                ErrorCode::invalid_argument,
                "Qwen mixed commit executor/count");
        uint32_t position = 0;
        for (size_t i = 0; i < gdn_caches.size(); ++i) {
            require(gdn_caches[i] && gdn_pending[i] && gdn_caches[i]->impl_ && gdn_pending[i]->impl_,
                    ErrorCode::invalid_argument,
                    "Qwen mixed commit GDN handle");
            const auto& c = *gdn_caches[i]->impl_;
            const auto& p = *gdn_pending[i]->impl_;
            if (i == 0) {
                position = c.position;
            }
            require(c.context == impl_ && p.context == impl_ && c.identity == p.identity && c.position == p.position &&
                        c.position == position && c.position < c.capacity,
                    ErrorCode::invalid_argument,
                    "Qwen mixed commit GDN state");
            for (size_t j = 0; j < i; ++j) {
                require(gdn_caches[j] != gdn_caches[i] && gdn_pending[j] != gdn_pending[i],
                        ErrorCode::invalid_argument,
                        "Qwen mixed commit GDN duplicate");
            }
        }
        for (const auto* cache : attention_caches) {
            require(cache && cache->impl_ && cache->impl_->context == impl_ && cache->impl_->position == position,
                    ErrorCode::invalid_argument,
                    "Qwen mixed commit F16 position/context");
        }
        auto committed = commit_attention_batch(attention_caches, attention_pending);
        if (!committed) {
            fail_owned(std::move(committed).error());
        }
        static_assert(std::is_nothrow_move_assignable_v<MetalVector>);
        // 此后仅作无抛出移动/整数递增；任何可失败检查均已在设备KV复制前完成。
        for (size_t i = 0; i < gdn_caches.size(); ++i) {
            auto& c = *gdn_caches[i]->impl_;
            auto& p = *gdn_pending[i]->impl_;
            c.convolution = std::move(p.convolution);
            c.recurrent = std::move(p.recurrent);
            ++c.position;
            gdn_pending[i]->impl_.reset();
        }
        return true;
    });
    if (!result) {
        return std::unexpected(std::move(result).error());
    }
    return {};
}
MetalQwenAttentionPlan::MetalQwenAttentionPlan(uint32_t capacity, uint32_t heads, uint32_t kv_heads, uint32_t width,
                                               uint32_t rotary, tensor::RmsOptions norm,
                                               tensor::RotaryProducts rotation, tensor::AttentionMath attention,
                                               tensor::ActivationSpec activation) :
    capacity_(capacity), heads_(heads), kv_heads_(kv_heads), width_(width), rotary_(rotary), norm_(norm),
    rotation_(rotation), attention_(attention), activation_(activation) {
}

Result<MetalQwenAttentionPlan> MetalQwenAttentionPlan::compile(uint32_t capacity, float epsilon) {
    return attempt([&] {
        require(capacity != 0 && capacity <= 4096, ErrorCode::invalid_argument, "Qwen attention Tensor capacity");
        const auto take = []<class T>(Result<T> result) {
            if (!result) {
                fail_owned(std::move(result).error());
            }
            if constexpr (!std::is_void_v<T>) {
                return std::move(*result);
            }
        };
        tensor::Graph graph;
        const auto input = [&](DType dtype, std::initializer_list<uint64_t> axes) {
            return take(graph.input(take(tensor::Layout::contiguous(dtype, axes))));
        };
        const auto query_gate = input(DType::f32, {1, 16, 512});
        const auto key = input(DType::f32, {1, 2, 256}), value = input(DType::f32, {1, 2, 256});
        const auto qgain = input(DType::f32, {256}), kgain = input(DType::f32, {256});
        const auto phases = input(DType::f32, {capacity, 64}), position = input(DType::u32, {1});
        const auto keys = input(DType::f16, {capacity, 2, 256}), values = input(DType::f16, {capacity, 2, 256});
        const auto split = take(graph.split_halves(query_gate));
        const auto normalized_q = take(graph.rms_norm(split.first, qgain, {epsilon, tensor::RmsMath::f64_sum}));
        const auto norm = std::get<tensor::RmsNorm>(graph.operations().back()).options;
        const auto normalized_k = take(graph.rms_norm(key, kgain, norm));
        const tensor::RopeOptions rope{64, phases, tensor::RotaryPairing::split_halves, tensor::RotaryProducts::fused};
        const auto qrot = take(graph.rope(normalized_q, position, rope));
        const auto krot = take(graph.rope(normalized_k, position, rope));
        const auto rotation = std::get<tensor::Rope>(graph.operations().back()).options;
        const auto pack = [&](tensor::TensorId id) { return take(graph.cast(id, tensor::FloatCast::f16_storage)); };
        const auto attention = take(graph.causal_attention(pack(qrot),
                                                           {keys, values, pack(krot), pack(value), position},
                                                           tensor::qwen_arm_attention_scale,
                                                           DType::f32,
                                                           tensor::AttentionMath::qwen_arm_f16));
        const auto attention_math = std::get<tensor::CausalAttention>(graph.operations().back()).math;
        const auto gate =
            take(graph.activate(split.second, {tensor::ActivationOp::sigmoid, tensor::ActivationMath::arm_reference}));
        const auto activation = std::get<tensor::Activate>(graph.operations().back()).spec;
        take(graph.output(take(graph.binary(attention, gate, tensor::BinaryOp::multiply))));
        const auto q = take(graph.value(qrot)).get().layout.axes();
        const auto k = take(graph.value(krot)).get().layout.axes();
        return MetalQwenAttentionPlan(capacity,
                                      uint32_t(q[1].extent),
                                      uint32_t(k[1].extent),
                                      uint32_t(q[2].extent),
                                      rotation.width,
                                      norm,
                                      rotation.products,
                                      attention_math,
                                      activation);
    });
}

Result<MetalQwenAttentionFront>
MetalMatvec::prepare_qwen_attention_front(const MetalF16AttentionCache& cache, const MetalVector& query_gate,
                                          const MetalVector& key, const MetalVector& value,
                                          const MetalVector& query_gain, const MetalVector& key_gain,
                                          const MetalVector& phases, uint64_t position,
                                          const MetalQwenAttentionPlan& plan) {
    return attempt([&] {
        require(impl_ && !impl_->failed && cache.impl_ && cache.impl_->context == impl_,
                ErrorCode::invalid_argument,
                "Qwen attention front cache ownership/state");
        const auto& c = *cache.impl_;
        require(c.query_heads == plan.heads_ && c.kv_heads == plan.kv_heads_ && c.capacity == plan.capacity_ &&
                    c.position == position && position < c.capacity,
                ErrorCode::invalid_argument,
                "Qwen attention front cache shape/position/capacity");
        for (const auto* v : {&query_gate, &key, &value, &query_gain, &key_gain, &phases}) {
            require(v->impl_ && v->impl_->context == impl_,
                    ErrorCode::invalid_argument,
                    "Qwen attention front input ownership");
        }
        const auto q_count = uint64_t(plan.heads_) * plan.width_, kv_count = uint64_t(plan.kv_heads_) * plan.width_;
        require(query_gate.size() == 2 * q_count && key.size() == kv_count && value.size() == kv_count &&
                    query_gain.size() == plan.width_ && key_gain.size() == plan.width_ &&
                    phases.size() % plan.rotary_ == 0 && position < phases.size() / plan.rotary_,
                ErrorCode::invalid_argument,
                "Qwen attention front input shape/epsilon");
        require(has_head_split_kernel() && has_head_norm256_kernel() && has_arm_rope_kernel() &&
                    has_f16_attention_kernel() && has_reference_activation_kernel() && has_pointwise_kernel(),
                ErrorCode::unsupported,
                "Qwen attention front complete capability missing");
        require(
            std::fegetround() == FE_TONEAREST, ErrorCode::unsupported, "Qwen attention front requires nearest-even");
        const auto take = []<class T>(Result<T> r) {
            if (!r) {
                fail_owned(std::move(r).error());
            }
            return std::move(*r);
        };
        MetalQwenAttentionFront out;
        auto split = take(split_halves(query_gate, plan.heads_, plan.width_));
        out.query = std::move(split.first);
        out.gate = std::move(split.second);
        out.query_norm = take(head_rms_norm({1, plan.heads_}, out.query, query_gain, plan.width_, plan.norm_));
        out.key_norm = take(head_rms_norm({1, plan.kv_heads_}, key, key_gain, plan.width_, plan.norm_));
        out.query_rope = take(rope_table(out.query_norm, phases, plan.width_, plan.rotary_, position, plan.rotation_));
        out.key_rope = take(rope_table(out.key_norm, phases, plan.width_, plan.rotary_, position, plan.rotation_));
        out.attention = take(prepare_attention(cache, out.query_rope, out.key_rope, value, plan.attention_));
        out.gate_sigmoid = take(activate(out.gate, plan.activation_));
        out.values = take(binary(out.attention.output().values, out.gate_sigmoid, tensor::BinaryOp::multiply));
        return out;
    });
}
} // namespace engine::gpu
