/**
 * @file attention.cpp
 * @brief 实现顺序 F32、固定 ARM F16 注意力及提交前计算的环形 KV 状态。
 */
#include <algorithm>
#include <array>
#include <cfenv>
#include <cmath>
#include <utility>

#include "../math/exp_internal.hpp"
#include "attention_sdk128_internal.hpp"
#include "kernstride/attention.hpp"
#include "kernstride/quant.hpp"
#include "f16_dot_internal.hpp"

namespace engine::cpu {
namespace {
    /** @brief 检查本算子不允许包含 NaN/Inf 的实际数据。 @param input 需要检查的元素。 */
    void finite(std::span<const float> input) {
        for (const float v : input) {
            require(std::isfinite(v), ErrorCode::numerical, "Attention input contains NaN/Inf");
        }
    }

    /**
     * @brief 验证 GQA 的连续分组形状及缩放。
     * @param qh 查询头数。
     * @param kh KV 头数。
     * @param dim 每头维度。
     * @param scale QK 缩放。
     */
    void dimensions(uint64_t qh, uint64_t kh, uint64_t dim, float scale) {
        require(
            qh > 0 && kh > 0 && dim > 0 && qh % kh == 0, ErrorCode::invalid_argument, "Invalid attention GQA shape");
        require(std::isfinite(scale) && scale > 0,
                ErrorCode::invalid_argument,
                "Attention scale must be positive and finite");
        require(checked_mul(qh, dim) <= SIZE_MAX / sizeof(float) && checked_mul(kh, dim) <= SIZE_MAX / sizeof(float),
                ErrorCode::overflow,
                "Attention row exceeds address space");
    }

    /** @brief 验证注意力算术配置。 @param math 配置。 @param window 滑窗。 @param start KV 首位置。
     * @param dim 每头维度。 @param scale 调用方缩放。 */
    void validate_math(AttentionMath math, uint64_t window, uint64_t start, uint64_t dim, float scale) {
        require(math == AttentionMath::sequential_f32 || math == AttentionMath::arm_f16 ||
                    math == AttentionMath::sdk_f32_128,
                ErrorCode::invalid_argument,
                "Unknown attention math");
        if (math == AttentionMath::arm_f16) {
            require(
                window == 0 && start == 0, ErrorCode::unsupported, "ARM F16 attention requires full history from zero");
            require(std::fegetround() == FE_TONEAREST,
                    ErrorCode::unsupported,
                    "ARM F16 attention requires nearest-even rounding");
        }
        if (math == AttentionMath::sdk_f32_128) {
            require(window == 0 && start == 0 && dim == 128 && scale == 1.f / std::sqrt(128.f),
                    ErrorCode::unsupported,
                    "SDK F32 attention requires dim128, standard scale and full history from zero");
            require(std::fegetround() == FE_TONEAREST,
                    ErrorCode::unsupported,
                    "SDK F32 attention requires nearest-even rounding");
        }
    }
    /** @brief 转换 F16 并拒绝溢出。 @param x 有限 F32 输入。 @return 舍入后 F32 值。 */
    float half_checked(float x) {
        const float out = detail::half_round(static_cast<double>(x));
        require(std::isfinite(out), ErrorCode::numerical, "Attention F16 conversion overflow");
        return out;
    }
    /**
     * @brief 在只读访问器上执行固定 ARM F16 算术的单查询 GQA。
     * @tparam Key K 访问器类型。
     * @tparam Value V 访问器类型。
     * @param query 当前查询全部头。
     * @param qh 查询头数。
     * @param kh KV 头数。
     * @param dim 每头宽度。
     * @param scale QK 缩放。
     * @param count 可见完整历史长度。
     * @param key 按词元、头、维度访问 K。
     * @param value 同布局 V 访问器。
     * @param output 输出 [qh,dim]。
     * @param probabilities 可选转换 F16 前的概率 [qh,count]。
     */
    template <class Key, class Value>
    void evaluate_f16(std::span<const float> query, uint64_t qh, uint64_t kh, uint64_t dim, float scale, uint64_t count,
                      Key key, Value value, std::span<float> output, std::span<float> probabilities) {
        const auto padded = checked_mul(checked_add(count, 255) / 256, 256);
        require(padded <= SIZE_MAX / sizeof(float), ErrorCode::overflow, "Attention padded row overflow");
        std::vector<float> scores(static_cast<size_t>(padded));
        std::vector<float> q(query.size());
        std::transform(query.begin(), query.end(), q.begin(), half_checked);
        for (uint64_t h = 0; h < qh; ++h) {
            const auto kv = h / (qh / kh);
            std::fill(scores.begin(), scores.end(), -INFINITY);
            float maximum = -INFINITY;
            for (uint64_t t = 0; t < count; ++t) {
                const float dot = detail::dot_f16_unchecked(
                    static_cast<size_t>(dim),
                    [&](size_t d) { return q[static_cast<size_t>(h * dim + d)]; },
                    [&](size_t d) { return half_checked(key(t, kv, d)); });
                const float score = dot * scale;
                require(std::isfinite(dot) && std::isfinite(score), ErrorCode::numerical, "Attention F16 QK overflow");
                scores[static_cast<size_t>(t)] = score;
                maximum = std::max(maximum, score);
            }
            double sum = 0;
            for (size_t i = 0; i < scores.size(); i += 4) {
                for (size_t j = 0; j < 4; ++j) {
                    scores[i + j] = math_detail::vector_exp(scores[i + j] - maximum);
                }
                const auto* p = scores.data() + i;
                sum += static_cast<double>((p[0] + p[1]) + (p[2] + p[3]));
            }
            require(std::isfinite(sum) && sum > 0, ErrorCode::numerical, "Attention ARM softmax normalization failed");
            const float inverse = static_cast<float>(1.0 / sum);
            for (size_t t = 0; t < scores.size(); ++t) {
                scores[t] *= inverse;
                if (t < count && !probabilities.empty()) {
                    probabilities[static_cast<size_t>(h * count) + t] = scores[t];
                }
                scores[t] = half_checked(scores[t]);
            }
            for (uint64_t d = 0; d < dim; ++d) {
                const float total = detail::dot_f16_unchecked(
                    scores.size(),
                    [&](size_t t) { return scores[t]; },
                    [&](size_t t) { return t < count ? half_checked(value(t, kv, d)) : 0.f; });
                require(std::isfinite(total), ErrorCode::numerical, "Attention F16 PV overflow");
                output[static_cast<size_t>(h * dim + d)] = total;
            }
        }
    }
    /**
     * @brief 在调用方提供的只读 KV 访问器上执行单个查询词元。
     * @param query 当前查询词元的全部查询头。
     * @param qh 查询头数。
     * @param kh KV 头数。
     * @param dim 每头维度。
     * @param scale QK 缩放。
     * @param count 本查询可见 KV 数量。
     * @param key 以可见词元、KV 头和维度索引的 K 访问器。
     * @param value 与 key 同坐标的 V 访问器。
     * @param output 当前查询的输出目标。
     * @param scores 至少容纳 count 个元素的临时分数空间。
     * @param probabilities 可选紧凑概率输出 [qh,count]。
     * @param math 已验证的算术配置。
     * @note 访问器的词元索引从本次窗口的最老可见位置开始；完整掩码布局由调用方处理。
     */
    template <class Key, class Value>
    void evaluate(std::span<const float> query, uint64_t qh, uint64_t kh, uint64_t dim, float scale, uint64_t count,
                  Key key, Value value, std::span<float> output, std::span<float> scores,
                  std::span<float> probabilities = {}, AttentionMath math = AttentionMath::sequential_f32) {
        require(count > 0, ErrorCode::numerical, "Attention query has no visible key");
        if (math == AttentionMath::sdk_f32_128) {
            for (uint64_t h = 0; h < qh; ++h) {
                const auto kv = h / (qh / kh);
                const auto q = query.subspan(static_cast<size_t>(h * 128), 128);
                std::array<float, 128> k{};
                for (size_t t = 0; t < count; ++t) {
                    for (size_t d = 0; d < 128; ++d) {
                        k[d] = key(t, kv, d);
                    }
                    scores[t] = detail::qk_sdk128_unchecked(q, k, static_cast<size_t>(count), t);
                    require(std::isfinite(scores[t]), ErrorCode::numerical, "SDK F32 attention QK overflow");
                }
                auto normalized = softmax(scores.first(static_cast<size_t>(count)), SoftmaxMath::four_lane_sdk_f32);
                if (!normalized) {
                    fail_owned(std::move(normalized).error());
                }
                for (size_t d = 0; d < 128; ++d) {
                    const float result =
                        detail::pv_sdk128_unchecked(*normalized, [&](size_t t) { return value(t, kv, d); });
                    require(std::isfinite(result), ErrorCode::numerical, "SDK F32 attention PV overflow");
                    output[static_cast<size_t>(h * 128) + d] = result;
                }
                if (!probabilities.empty()) {
                    std::ranges::copy(*normalized, probabilities.begin() + static_cast<ptrdiff_t>(h * count));
                }
            }
            return;
        }
        if (math == AttentionMath::arm_f16) {
            evaluate_f16(query, qh, kh, dim, scale, count, key, value, output, probabilities);
            return;
        }
        for (uint64_t h = 0; h < qh; ++h) {
            const auto kv = h / (qh / kh);
            float maximum = -INFINITY;
            for (uint64_t t = 0; t < count; ++t) {
                float dot = 0;
                for (uint64_t d = 0; d < dim; ++d) {
                    dot += query[static_cast<size_t>(h * dim + d)] * key(t, kv, d);
                }
                const float score = dot * scale;
                require(
                    std::isfinite(dot) && std::isfinite(score), ErrorCode::numerical, "Attention QK score overflow");
                scores[static_cast<size_t>(t)] = score;
                maximum = std::max(maximum, score);
            }
            float sum = 0;
            for (uint64_t t = 0; t < count; ++t) {
                auto& score = scores[static_cast<size_t>(t)];
                score = std::exp(score - maximum);
                sum += score;
            }
            require(std::isfinite(sum) && sum > 0, ErrorCode::numerical, "Attention softmax normalization failed");
            for (uint64_t t = 0; t < count; ++t) {
                scores[static_cast<size_t>(t)] /= sum;
            }
            for (uint64_t d = 0; d < dim; ++d) {
                float total = 0;
                for (uint64_t t = 0; t < count; ++t) {
                    total += scores[static_cast<size_t>(t)] * value(t, kv, d);
                }
                require(std::isfinite(total), ErrorCode::numerical, "Attention weighted sum overflow");
                output[static_cast<size_t>(h * dim + d)] = total;
            }
            if (!probabilities.empty()) {
                std::copy_n(scores.begin(),
                            static_cast<size_t>(count),
                            probabilities.begin() + static_cast<ptrdiff_t>(h * count));
            }
        }
    }
    /**
     * @brief 计算含当前词元的滑窗下界，避免无符号减法下溢。
     * @param position 当前查询的绝对位置。
     * @param window 窗口宽度；零表示完整历史。
     * @return 第一个可见绝对位置。
     */
    uint64_t lower_bound(uint64_t position, uint64_t window) {
        return window && position >= window - 1 ? position - (window - 1) : 0;
    }
    /**
     * @brief 模拟 BF16/F16 状态写回并拒绝有限 F32 舍入成无穷的情况。
     * @param value 待保存的有限 F32 值。
     * @param storage 目标 KV 精度。
     * @return 存储后重新读出为 F32 的值。
     */
    float rounded(float value, KVStorage storage) {
        const float result = storage == KVStorage::bf16  ? bf16_to_f32(f32_to_bf16(value))
                             : storage == KVStorage::f16 ? f16_to_f32(f32_to_f16(value))
                                                         : value;
        require(std::isfinite(result), ErrorCode::numerical, "KV storage rounding overflow");
        return result;
    }
} // namespace
Result<AttentionOutput> causal_gqa(const AttentionInput& in) {
    return attempt([&] {
        dimensions(in.query_heads, in.kv_heads, in.head_dim, in.scale);
        validate_math(in.math, in.window, in.key_position, in.head_dim, in.scale);
        require(in.math != AttentionMath::sdk_f32_128 || in.key_tokens <= 4096,
                ErrorCode::unsupported,
                "SDK F32 attention supports at most4096 KV tokens");
        require(in.query_tokens > 0 && in.key_tokens > 0,
                ErrorCode::invalid_argument,
                "Attention needs nonempty queries and KV");
        checked_add(in.query_position, in.query_tokens - 1);
        const auto key_end = checked_add(in.key_position, in.key_tokens - 1);
        const auto qrow = checked_mul(in.query_heads, in.head_dim), krow = checked_mul(in.kv_heads, in.head_dim);
        require(checked_mul(in.query_tokens, qrow) == in.queries.size() &&
                    checked_mul(in.key_tokens, krow) == in.keys.size() && in.values.size() == in.keys.size(),
                ErrorCode::invalid_argument,
                "Attention span/shape mismatch");
        finite(in.queries);
        finite(in.keys);
        finite(in.values);
        AttentionOutput out;
        out.values.resize(in.queries.size());
        if (in.capture_probabilities) {
            const auto n = checked_mul(checked_mul(in.query_tokens, in.query_heads), in.key_tokens);
            require(n <= SIZE_MAX / sizeof(float),
                    ErrorCode::overflow,
                    "Attention probability matrix exceeds address space");
            out.probabilities.assign(static_cast<size_t>(n), 0);
        }
        require(in.key_tokens <= SIZE_MAX / sizeof(float),
                ErrorCode::overflow,
                "Attention workspace exceeds address space");
        std::vector<float> scratch(static_cast<size_t>(in.key_tokens));
        std::vector<float> probs(
            in.capture_probabilities ? static_cast<size_t>(checked_mul(in.query_heads, in.key_tokens)) : 0);
        for (uint64_t q = 0; q < in.query_tokens; ++q) {
            const auto position = in.query_position + q;
            const auto begin = std::max(in.key_position, lower_bound(position, in.window)),
                       end = std::min(position, key_end);
            require(begin <= end, ErrorCode::numerical, "Attention query has no visible key");
            const auto count = end - begin + 1, first = begin - in.key_position;
            auto load = [&](std::span<const float> data, uint64_t t, uint64_t h, uint64_t d) {
                return data[static_cast<size_t>((first + t) * krow + h * in.head_dim + d)];
            };
            evaluate(
                in.queries.subspan(static_cast<size_t>(q * qrow), static_cast<size_t>(qrow)),
                in.query_heads,
                in.kv_heads,
                in.head_dim,
                in.scale,
                count,
                [&](auto t, auto h, auto d) { return load(in.keys, t, h, d); },
                [&](auto t, auto h, auto d) { return load(in.values, t, h, d); },
                std::span(out.values).subspan(static_cast<size_t>(q * qrow), static_cast<size_t>(qrow)),
                scratch,
                in.capture_probabilities ? std::span(probs).first(static_cast<size_t>(in.query_heads * count))
                                         : std::span<float>{},
                in.math);
            if (in.capture_probabilities) {
                for (uint64_t h = 0; h < in.query_heads; ++h) {
                    std::copy_n(probs.begin() + static_cast<ptrdiff_t>(h * count),
                                static_cast<size_t>(count),
                                out.probabilities.begin() +
                                    static_cast<ptrdiff_t>((q * in.query_heads + h) * in.key_tokens + first));
                }
            }
        }
        return out;
    });
}
AttentionCache::AttentionCache(AttentionCache&& other) noexcept {
    *this = std::move(other);
}
AttentionCache& AttentionCache::operator=(AttentionCache&& other) noexcept {
    if (this != &other) {
        config_ = other.config_;
        meta_ = other.meta_;
        keys_ = std::move(other.keys_);
        values_ = std::move(other.values_);
        active_ = std::exchange(other.active_, false);
        other.meta_ = {};
    }
    return *this;
}
Result<AttentionCache> AttentionCache::create(const KVCacheConfig& config) {
    return attempt([&] {
        dimensions(config.query_heads, config.kv_heads, config.head_dim, config.scale);
        validate_math(config.math, config.window, 0, config.head_dim, config.scale);
        require(config.math != AttentionMath::sdk_f32_128 ||
                    (config.context_capacity <= 4096 && config.storage == KVStorage::f32),
                ErrorCode::unsupported,
                "SDK F32 attention requires F32 cache and at most4096 capacity");
        require(config.math != AttentionMath::arm_f16 || config.storage == KVStorage::f16,
                ErrorCode::unsupported,
                "ARM F16 attention requires F16 cache storage");
        require(config.context_capacity > 0, ErrorCode::invalid_argument, "KV context capacity must be positive");
        require(config.storage == KVStorage::f32 || config.storage == KVStorage::bf16 ||
                    config.storage == KVStorage::f16,
                ErrorCode::unsupported,
                "Unsupported KV storage type");
        const auto slots = config.window ? std::min(config.context_capacity, config.window) : config.context_capacity;
        const auto elements = checked_mul(slots, checked_mul(config.kv_heads, config.head_dim));
        const auto bytes = checked_mul(checked_mul(elements, config.storage == KVStorage::f32 ? 4 : 2), 2);
        require(bytes <= config.max_cache_bytes, ErrorCode::resource_limit, "KV allocation exceeds cache budget");
        require(elements <= SIZE_MAX / sizeof(float), ErrorCode::overflow, "KV storage exceeds address space");
        AttentionCache out;
        out.config_ = config;
        out.meta_.slots = slots;
        if (config.storage == KVStorage::f32) {
            out.keys_ = std::vector<float>(static_cast<size_t>(elements));
            out.values_ = std::vector<float>(static_cast<size_t>(elements));
        } else {
            out.keys_ = std::vector<uint16_t>(static_cast<size_t>(elements));
            out.values_ = std::vector<uint16_t>(static_cast<size_t>(elements));
        }
        out.active_ = true;
        return out;
    });
}
float AttentionCache::stored(const std::variant<std::vector<float>, std::vector<uint16_t>>& data,
                             size_t offset) const noexcept {
    return config_.storage == KVStorage::f32   ? std::get<std::vector<float>>(data)[offset]
           : config_.storage == KVStorage::f16 ? f16_to_f32(std::get<std::vector<uint16_t>>(data)[offset])
                                               : bf16_to_f32(std::get<std::vector<uint16_t>>(data)[offset]);
}

Result<CachedAttentionOutput>
AttentionCache::append(std::span<const float> query, std::span<const float> key, std::span<const float> value) {
    return attempt([&] {
        require(active_, ErrorCode::invalid_argument, "Cannot use moved-from KV cache");
        validate_math(config_.math, config_.window, 0, config_.head_dim, config_.scale);
        const auto qrow = config_.query_heads * config_.head_dim, krow = config_.kv_heads * config_.head_dim;
        require(query.size() == qrow && key.size() == krow && value.size() == krow,
                ErrorCode::invalid_argument,
                "KV append shape mismatch");
        require(meta_.next_position < config_.context_capacity, ErrorCode::bounds, "KV context capacity reached");
        finite(query);
        finite(key);
        finite(value);
        // 全部检查和分配在写入环槽前完成，环绕时也不破坏上一次成功状态。
        std::vector<float> current_key(key.size()), current_value(value.size());
        for (size_t i = 0; i < key.size(); ++i) {
            current_key[i] = rounded(key[i], config_.storage);
            current_value[i] = rounded(value[i], config_.storage);
        }
        const auto position = meta_.next_position, begin = lower_bound(position, config_.window),
                   count = position - begin + 1;
        std::vector<float> scores(static_cast<size_t>(count));
        CachedAttentionOutput out;
        out.values.resize(static_cast<size_t>(qrow));
        out.next_position = position + 1;
        const auto load = [&](const auto& data, const auto& current, uint64_t t, uint64_t h, uint64_t d) {
            auto p = begin + t;
            return p == position
                       ? current[static_cast<size_t>(h * config_.head_dim + d)]
                       : stored(data, static_cast<size_t>((p % meta_.slots) * krow + h * config_.head_dim + d));
        };
        evaluate(
            query,
            config_.query_heads,
            config_.kv_heads,
            config_.head_dim,
            config_.scale,
            count,
            [&](auto t, auto h, auto d) { return load(keys_, current_key, t, h, d); },
            [&](auto t, auto h, auto d) { return load(values_, current_value, t, h, d); },
            out.values,
            scores,
            {},
            config_.math);
        const auto offset = static_cast<size_t>((position % meta_.slots) * krow);
        if (config_.storage == KVStorage::f32) {
            std::copy(current_key.begin(),
                      current_key.end(),
                      std::get<std::vector<float>>(keys_).begin() + static_cast<ptrdiff_t>(offset));
            std::copy(current_value.begin(),
                      current_value.end(),
                      std::get<std::vector<float>>(values_).begin() + static_cast<ptrdiff_t>(offset));
        } else {
            for (size_t i = 0; i < key.size(); ++i) {
                std::get<std::vector<uint16_t>>(keys_)[offset + i] =
                    config_.storage == KVStorage::f16 ? f32_to_f16(current_key[i]) : f32_to_bf16(current_key[i]);
                std::get<std::vector<uint16_t>>(values_)[offset + i] =
                    config_.storage == KVStorage::f16 ? f32_to_f16(current_value[i]) : f32_to_bf16(current_value[i]);
            }
        }
        meta_.next_position = position + 1;
        meta_.valid_tokens = std::min(meta_.next_position, meta_.slots);
        meta_.logical_start = meta_.next_position - meta_.valid_tokens;
        meta_.physical_start = meta_.logical_start % meta_.slots;
        return out;
    });
}

Result<void> AttentionCache::reset() {
    auto result = attempt([&] {
        require(active_, ErrorCode::invalid_argument, "Cannot reset moved-from KV cache");
        std::visit([](auto& v) { std::fill(v.begin(), v.end(), 0); }, keys_);
        std::visit([](auto& v) { std::fill(v.begin(), v.end(), 0); }, values_);
        meta_ = {0, 0, 0, 0, meta_.slots};
        return true;
    });
    if (!result) {
        return std::unexpected(std::move(result).error());
    }
    return {};
}

Result<KVSnapshot> AttentionCache::snapshot(KVOrder order) const {
    return attempt([&] {
        require(active_, ErrorCode::invalid_argument, "Cannot snapshot moved-from KV cache");
        require(order == KVOrder::logical || order == KVOrder::physical,
                ErrorCode::invalid_argument,
                "Unknown KV snapshot order");
        KVSnapshot out;
        out.metadata = meta_;
        out.storage = config_.storage;
        out.order = order;
        const auto row = config_.kv_heads * config_.head_dim,
                   count = order == KVOrder::logical ? meta_.valid_tokens : meta_.slots;
        const auto copy = [&](const auto& data) -> std::variant<std::vector<float>, std::vector<uint16_t>> {
            using Vector = std::decay_t<decltype(data)>;
            Vector result(static_cast<size_t>(count * row));
            for (uint64_t t = 0; t < count; ++t) {
                const auto slot = order == KVOrder::physical ? t : (meta_.logical_start + t) % meta_.slots;
                std::copy_n(data.begin() + static_cast<ptrdiff_t>(slot * row),
                            static_cast<size_t>(row),
                            result.begin() + static_cast<ptrdiff_t>(t * row));
            }
            return result;
        };
        out.keys = std::visit(copy, keys_);
        out.values = std::visit(copy, values_);
        return out;
    });
}
} // namespace engine::cpu
