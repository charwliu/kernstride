/** @file
 * @brief 以映射身份保护缓存的独占Metal投影适配器。 */
#include <algorithm>
#include <array>
#include <cfenv>
#include <cmath>
#include <map>
#include "floating_expert_sources.hpp"
#include "kernstride/metal_projection.hpp"
#include "library_identity_internal.hpp"
#include "model_tensor_sessions.hpp"
#include "tensor_dispatch_internal.hpp"

namespace engine::gpu {
namespace {
    /** @brief 提取成功值并保留原始错误。 @tparam T 值类型。 @param value 结果。 @return 成功值。 */
    template <class T>
    T take(Result<T> value) {
        if (!value) {
            fail_owned(std::move(value).error());
        }
        return std::move(*value);
    }

} // namespace
/** @brief 后端独占缓存、重建参数和设备。 */
struct MetalProjectionBackend::Impl {
    /** @brief 权重来源的完整逻辑身份及拥有数据的GPU句柄。 */
    struct Entry {
        std::shared_ptr<const MappedFile> owner; ///< 保留源映射身份，防止地址复用。
        uint64_t offset;                         ///< 源文件偏移。
        uint64_t bytes;                          ///< 源物理长度。
        MetalMatrix matrix;                      ///< 复制后常驻权重。
    };
    /** @brief 一维增益的完整来源身份及拥有数据的GPU句柄。 */
    struct NormEntry {
        std::shared_ptr<const MappedFile> owner; ///< 保留映射身份。
        uint64_t offset;                         ///< 原字节偏移。
        uint64_t bytes;                          ///< 原物理长度。
        DType dtype;                             ///< 原存储类型。
        MetalVector weight;                      ///< 解码后独立常驻的F32增益。
    };
    /** @brief 完整有序专家来源；元数据和映射引用均由缓存拥有。 */
    struct ExpertEntry {
        std::vector<Tensor> sources; ///< 按原专家编号排列的完整不可变身份快照。
        MetalMatrix matrix;          ///< 按同一顺序直接上传的拥有型设备矩阵。
    };
    /** @brief 标准接口的独占编号，携带后端来源及reset代际。 */
    struct ExpertIndices final : ResidentExpertIndices {
        MetalExpertIndices indices;                ///< 不公开主机地址的U32存储。
        std::shared_ptr<const uint8_t> generation; ///< 创建时的后端代际。
        /** @brief 预分配包装，路由提交后只转移设备句柄。 @param epoch 当前代际。 */
        explicit ExpertIndices(std::shared_ptr<const uint8_t> epoch) : generation(std::move(epoch)) {
        }
        /** @brief 返回选中数量。 @return top-k。 */
        uint32_t size() const noexcept override {
            return indices.size();
        }
        /** @brief 返回原专家数量。 @return 完整路由宽度。 */
        uint32_t expert_count() const noexcept override {
            return indices.expert_count();
        }
    };
    /** @brief 标准库接口的设备值，保留上下文及创建时的reset代际。 */
    struct Value final : ResidentVector {
        MetalVector vector;                        ///< 独立GPU存储。
        std::shared_ptr<const uint8_t> generation; ///< 创建时的后端代际。
        /** @brief 绑定设备所有权及代际。 @param data 设备值。 @param epoch 当前代际。 */
        Value(MetalVector data, std::shared_ptr<const uint8_t> epoch) :
            vector(std::move(data)), generation(std::move(epoch)) {
        }
        /** @brief 返回设备元素数。 @return F32个数。 */
        uint64_t size() const noexcept override {
            return vector.size();
        }
    };
    /** @brief 设备KV及其创建代际；不能与别的后端或reset后的状态混用。 */
    struct AttentionState final : ResidentAttentionState {
        MetalAttentionCache cache;                 ///< 独占设备KV。
        std::shared_ptr<const uint8_t> generation; ///< 当前来源代际。
        uint32_t kv_heads;                         ///< 快照布局使用的KV头数。
        /** @brief 预先分配包装，设备提交后不再分配主机所有权对象。
         * @param epoch 当前代际。 @param heads KV头数。
         */
        AttentionState(std::shared_ptr<const uint8_t> epoch, uint32_t heads) :
            generation(std::move(epoch)), kv_heads(heads) {
        }
        /** @brief 已提交位置。 @return 下一位置。 */
        uint64_t size() const noexcept override {
            return cache.size();
        }
        /** @brief 创建时容量。 @return 最大词元数。 */
        uint64_t capacity() const noexcept override {
            return cache.capacity();
        }
    };
    std::filesystem::path library;                           ///< 调用方保证身份不变的离线库。
    uint64_t budget;                                         ///< 重建设备时保持同一逻辑预算。
    MetalMatvec executor;                                    ///< 同步设备上下文。
    std::map<std::string, Entry, std::less<>> cache;         ///< 名称索引；命中后再核对完整身份。
    std::map<std::string, NormEntry, std::less<>> norms;     ///< 独立增益缓存，名称不得与矩阵冲突。
    std::map<std::string, ExpertEntry, std::less<>> experts; ///< 以首专家名索引，命中仍核对完整有序身份。
    uint64_t rms_calls = 0;                                  ///< 当前设备的成功RMS调用数。
    bool rms_used = false;                                   ///< 恢复时不得丢失已经使用的RMS能力。
    bool resident_used = false;                              ///< 恢复时不得丢失常驻计算能力。
    bool rope_used = false;                                  ///< 恢复时不得丢失已经使用的半区RoPE能力。
    bool embedding_used = false;                             ///< 恢复时不得丢失已使用的嵌入能力。
    bool attention_used = false;                             ///< 恢复时不得丢失已使用的完整注意力能力。
    bool routing_used = false;                               ///< 恢复时不得丢失路由及设备权重缩放能力。
    bool stable_silu_used = false;                           ///< 恢复时不得丢失已使用的稳定SiLU能力。
    bool greedy_used = false;                                ///< 恢复时不得丢失两个设备词元选择入口。
    bool device_routing_used = false;                        ///< 恢复时不得丢失通用路由及编号验证。
    bool expert_projection_used = false;                     ///< 恢复时不得丢失64路浮点专家投影。
    std::shared_ptr<const uint8_t> generation = std::make_shared<const uint8_t>(0); ///< 句柄来源及reset代际。
    ResidentCounters counters;                                                      ///< 当前代际成功的常驻操作。
    detail::MetalLibraryDigest library_sha;                                         ///< 创建时固定的完整库摘要。
    /** @brief 建立空缓存。 @param path 离线库。 @param limit 逻辑预算。 @param gpu 设备。 @param identity 库摘要。 */
    Impl(std::filesystem::path path, uint64_t limit, MetalMatvec gpu, detail::MetalLibraryDigest identity) :
        library(std::move(path)), budget(limit), executor(std::move(gpu)), library_sha(identity) {
    }
    /** @brief 包装成功的有限设备结果。 @param vector GPU值。 @return 当前代际句柄。 */
    ResidentValue wrap(MetalVector vector) {
        auto value = std::make_unique<Value>(std::move(vector), generation);
        resident_used = true;
        return value;
    }
    /** @brief 验证实现类型和代际，不借用其他后端的值。 @param input 不透明输入。 @return GPU值。 */
    const MetalVector& node(const ResidentVector& input) const {
        const auto* value = dynamic_cast<const Value*>(&input);
        require(value && value->generation == generation && value->vector.valid(),
                ErrorCode::invalid_argument,
                "Metal resident value belongs to another backend or reset generation");
        return value->vector;
    }
    /** @brief 核对编号的实现类型、来源、存储及reset代际。
     * @param input 不透明编号。 @return 同上下文编号；不下载内容。 */
    const MetalExpertIndices& expert_node(const ResidentExpertIndices& input) const {
        const auto* value = dynamic_cast<const ExpertIndices*>(&input);
        require(value && value->generation == generation && value->indices.valid(),
                ErrorCode::invalid_argument,
                "Metal expert indices belong to another backend or reset generation");
        return value->indices;
    }
    /** @brief 检查任何已缓存专家是否占用此张量名。 @param name 名称。 @return 是否冲突。 */
    bool expert_name_used(std::string_view name) const {
        for (const auto& [key, group] : experts) {
            for (const auto& source : group.sources) {
                if (source.name == name) {
                    return true;
                }
            }
        }
        return false;
    }
    /** @brief 复用完整有序专家缓存，所有来源在上传及插入前均已验证。
     * @param weights 按编号排列的全部专家。 @param columns 输入列数。 @return 拥有型完整矩阵。 */
    const MetalMatrix& expert_matrix(std::span<const Tensor* const> weights, uint64_t columns) {
        const auto layout = detail::floating_expert_sources(weights, columns);
        auto entry = experts.find(weights.front()->name);
        if (entry != experts.end()) {
            require(detail::same_floating_expert_sources(entry->second.sources, weights),
                    ErrorCode::invalid_argument,
                    "Metal floating expert cache source identity/order mismatch");
            return entry->second.matrix;
        }
        const auto output_workspace = checked_add(checked_mul(layout.rows / weights.size(), 4), sizeof(uint32_t));
        const auto peak = checked_add(layout.total_bytes, output_workspace);
        const auto resident = executor.resident_bytes();
        require(resident <= budget && peak <= budget - resident,
                ErrorCode::resource_limit,
                "Metal floating expert group plus output workspace budget");
        std::vector<Tensor> sources;
        sources.reserve(weights.size());
        std::array<std::span<const std::byte>, 256> parts;
        for (size_t i = 0; i < weights.size(); ++i) {
            const auto& source = *weights[i];
            require(!cache.contains(source.name) && !norms.contains(source.name) && !expert_name_used(source.name),
                    ErrorCode::invalid_argument,
                    "Metal floating expert source name already cached");
            sources.push_back(source);
            parts[i] = sources.back().data();
        }
        auto key = sources.front().name;
        auto matrix = take(executor.upload_experts(
            sources.front().dtype, std::span(parts).first(sources.size()), layout.rows / sources.size(), columns));
        return experts.emplace(std::move(key), ExpertEntry{std::move(sources), std::move(matrix)}).first->second.matrix;
    }
    /** @brief 检查独占状态的类型、来源和代际。 @param state 缓存。 @return 可更新设备状态。 */
    AttentionState& attention_node(ResidentAttentionState& state) const {
        auto* value = dynamic_cast<AttentionState*>(&state);
        require(value && value->generation == generation && value->cache.valid(),
                ErrorCode::invalid_argument,
                "Metal attention belongs to another backend or reset generation");
        return *value;
    }
    /** @brief 只读状态的类型、来源和代际检查。 @param state 缓存。 @return 设备状态。 */
    const AttentionState& attention_node(const ResidentAttentionState& state) const {
        const auto* value = dynamic_cast<const AttentionState*>(&state);
        require(value && value->generation == generation && value->cache.valid(),
                ErrorCode::invalid_argument,
                "Metal attention belongs to another backend or reset generation");
        return *value;
    }
    /** @brief 共用矩阵缓存和完整映射身份检查。 @param weight 权重。 @param columns 输入列数。
     * @return 常驻矩阵，不借用主机输入。
     */
    const MetalMatrix& matrix(const Tensor& weight, uint64_t columns) {
        require(!weight.name.empty() && weight.owner && weight.shape.size() == 2,
                ErrorCode::invalid_argument,
                "Metal projection requires named mapped rank-2 weight");
        require(weight.shape[1] == columns, ErrorCode::invalid_argument, "Metal projection input shape");
        require(weight.dtype == DType::f32 || weight.dtype == DType::bf16,
                ErrorCode::unsupported,
                "Metal floating projection backend requires F32/BF16 weight");
        require(!norms.contains(weight.name), ErrorCode::invalid_argument, "Metal weight name used by RMS");
        require(!expert_name_used(weight.name), ErrorCode::invalid_argument, "Metal weight name used by expert group");
        auto entry = cache.find(weight.name);
        if (entry == cache.end()) {
            auto matrix = take(executor.upload(weight.dtype, weight.data(), weight.shape[0], weight.shape[1]));
            entry =
                cache.emplace(weight.name, Entry{weight.owner, weight.offset, weight.bytes, std::move(matrix)}).first;
        } else {
            const auto& stored = entry->second;
            require(stored.owner == weight.owner && stored.offset == weight.offset && stored.bytes == weight.bytes &&
                        stored.matrix.storage_type() == weight.dtype && stored.matrix.rows() == weight.shape[0] &&
                        stored.matrix.columns() == weight.shape[1],
                    ErrorCode::invalid_argument,
                    "Metal projection cache weight identity mismatch");
        }
        return entry->second.matrix;
    }
    /** @brief 共用一维增益缓存和映射身份检查。 @param weight 增益。 @param count 行宽。 @return 常驻增益。 */
    const MetalVector& norm(const Tensor& weight, uint64_t count) {
        require(!weight.name.empty() && weight.owner && weight.shape.size() == 1 && count > 0 &&
                    weight.shape[0] == count,
                ErrorCode::invalid_argument,
                "Metal RMS requires named mapped rank-1 gain matching input");
        require(weight.dtype == DType::f32 || weight.dtype == DType::bf16,
                ErrorCode::unsupported,
                "Metal RMS gain requires F32/BF16");
        require(weight.bytes == checked_mul(count, weight.dtype == DType::f32 ? 4 : 2),
                ErrorCode::invalid_argument,
                "Metal RMS gain byte count");
        require(!cache.contains(weight.name), ErrorCode::invalid_argument, "Metal weight name used by matrix");
        require(!expert_name_used(weight.name), ErrorCode::invalid_argument, "Metal RMS name used by expert group");
        auto entry = norms.find(weight.name);
        if (entry == norms.end()) {
            std::vector<float> decoded(count);
            if (auto result = cpu::decode(weight.dtype, weight.data(), decoded); !result) {
                fail_owned(std::move(result).error());
            }
            auto vector = take(executor.upload_vector(decoded));
            entry = norms
                        .emplace(weight.name,
                                 NormEntry{weight.owner, weight.offset, weight.bytes, weight.dtype, std::move(vector)})
                        .first;
        } else {
            const auto& stored = entry->second;
            require(stored.owner == weight.owner && stored.offset == weight.offset && stored.bytes == weight.bytes &&
                        stored.dtype == weight.dtype && stored.weight.size() == weight.shape[0],
                    ErrorCode::invalid_argument,
                    "Metal RMS cache weight identity mismatch");
        }
        return entry->second.weight;
    }
};
MetalProjectionBackend::MetalProjectionBackend(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {
}
MetalProjectionBackend::~MetalProjectionBackend() = default;

Result<std::unique_ptr<MetalProjectionBackend>>
MetalProjectionBackend::create(const std::filesystem::path& library, uint64_t max_buffer_bytes) {
    return attempt([&] {
        const auto identity = detail::metal_library_identity(library);
        auto executor = take(MetalMatvec::create(library, max_buffer_bytes));
        require(detail::metal_library_identity(library) == identity,
                ErrorCode::invalid_format,
                "Metal library changed during create");
        return std::unique_ptr<MetalProjectionBackend>(new MetalProjectionBackend(std::make_unique<Impl>(
            detail::metal_library_path(library), max_buffer_bytes, std::move(executor), identity)));
    });
}
bool MetalProjectionBackend::supports(cpu::DotReduction reduction) const noexcept {
    return detail::dense_arm64(detail::dense_order(reduction));
}
Result<std::vector<float>>
MetalProjectionBackend::project(const Tensor& weight, std::span<const float> input, cpu::DotReduction reduction) {
    return attempt([&] {
        require(supports(reduction), ErrorCode::unsupported, "Metal projection requires 64-lane reduction");
        return take(impl_->executor.evaluate(
            impl_->matrix(weight, input.size()), input, {0, 0, detail::dense_order(reduction)}));
    });
}
bool MetalProjectionBackend::supports_rms(cpu::RmsReduction reduction) const noexcept {
    return impl_->executor.has_rms_kernel() &&
           (reduction == cpu::RmsReduction::f32 || reduction == cpu::RmsReduction::arm_cascade_f32 ||
            reduction == cpu::RmsReduction::f64_sum);
}
Result<std::vector<float>>
MetalProjectionBackend::rms_norm(const Tensor& weight, std::span<const float> input, float epsilon, cpu::Gain gain,
                                 cpu::RmsReduction reduction) {
    return attempt([&] {
        require(supports_rms(reduction), ErrorCode::unsupported, "Metal RMS backend capability/reduction");
        require(gain == cpu::Gain::ordinary || gain == cpu::Gain::centered,
                ErrorCode::invalid_argument,
                "Metal mapped RMS requires ordinary/centered gain");
        require(std::isfinite(epsilon) && epsilon > 0 &&
                    std::ranges::all_of(input, [](float value) { return std::isfinite(value); }),
                ErrorCode::invalid_argument,
                "Metal RMS finite input/positive epsilon");
        require(std::fegetround() == FE_TONEAREST, ErrorCode::unsupported, "Metal RMS backend requires nearest-even");
        const auto& norm = impl_->norm(weight, input.size());
        auto vector = take(impl_->executor.upload_vector(input));
        impl_->rms_used = true;
        auto normalized = take(
            impl_->executor.rms_norm(vector, &norm, {epsilon, detail::rms_math(reduction), detail::rms_gain(gain)}));
        auto output = take(impl_->executor.download(normalized));
        ++impl_->rms_calls;
        return output;
    });
}
bool MetalProjectionBackend::supports_resident() const noexcept {
    return impl_->executor.has_rms_kernel() && impl_->executor.has_pointwise_kernel();
}
Result<ResidentValue> MetalProjectionBackend::upload_resident(std::span<const float> input) {
    return attempt([&] {
        require(supports_resident(), ErrorCode::unsupported, "Metal resident kernels unavailable");
        auto value = impl_->wrap(take(impl_->executor.upload_vector(input)));
        ++impl_->counters.uploads;
        return value;
    });
}
Result<ResidentValue> MetalProjectionBackend::zeros_resident(uint64_t count) {
    return attempt([&] {
        require(supports_resident(), ErrorCode::unsupported, "Metal resident kernels unavailable");
        auto value = impl_->wrap(take(impl_->executor.zeros(count)));
        ++impl_->counters.zeros;
        return value;
    });
}
Result<std::vector<float>> MetalProjectionBackend::download_resident(const ResidentVector& input) {
    return attempt([&] {
        auto value = take(impl_->executor.download(impl_->node(input)));
        ++impl_->counters.downloads;
        return value;
    });
}
Result<ResidentValue> MetalProjectionBackend::project_resident(const Tensor& weight, const ResidentVector& input,
                                                               cpu::DotReduction reduction) {
    return attempt([&] {
        require(supports_resident() && supports(reduction),
                ErrorCode::unsupported,
                "Metal resident projection capability/reduction");
        const auto& vector = impl_->node(input);
        const auto& matrix = impl_->matrix(weight, vector.size());
        auto value = impl_->wrap(take(impl_->executor.project(matrix, vector, {0, 0, detail::dense_order(reduction)})));
        ++impl_->counters.projects;
        return value;
    });
}
Result<ResidentValue> MetalProjectionBackend::rms_resident(const Tensor& weight, const ResidentVector& input,
                                                           float epsilon, cpu::Gain gain, cpu::RmsReduction reduction) {
    return attempt([&] {
        require(supports_resident() && supports_rms(reduction),
                ErrorCode::unsupported,
                "Metal resident RMS capability/reduction");
        const auto& vector = impl_->node(input);
        require(gain == cpu::Gain::ordinary || gain == cpu::Gain::centered,
                ErrorCode::invalid_argument,
                "Metal mapped RMS requires ordinary/centered gain");
        require(std::isfinite(epsilon) && epsilon > 0, ErrorCode::invalid_argument, "Metal RMS positive epsilon");
        require(std::fegetround() == FE_TONEAREST, ErrorCode::unsupported, "Metal RMS backend requires nearest-even");
        const auto& norm = impl_->norm(weight, vector.size());
        impl_->rms_used = true;
        auto value = impl_->wrap(take(
            impl_->executor.rms_norm(vector, &norm, {epsilon, detail::rms_math(reduction), detail::rms_gain(gain)})));
        ++impl_->counters.norms;
        ++impl_->rms_calls;
        return value;
    });
}
Result<ResidentValue> MetalProjectionBackend::binary_resident(const ResidentVector& left, const ResidentVector& right,
                                                              ResidentBinaryOperation operation) {
    return attempt([&] {
        require(supports_resident(), ErrorCode::unsupported, "Metal resident kernels unavailable");
        require(operation == ResidentBinaryOperation::add || operation == ResidentBinaryOperation::multiply,
                ErrorCode::invalid_argument,
                "Unknown resident binary operation");
        auto value = impl_->wrap(take(impl_->executor.binary(
            impl_->node(left),
            impl_->node(right),
            operation == ResidentBinaryOperation::add ? tensor::BinaryOp::add : tensor::BinaryOp::multiply)));
        ++impl_->counters.binaries;
        return value;
    });
}
Result<ResidentValue> MetalProjectionBackend::scale_resident(const ResidentVector& input, float factor) {
    return attempt([&] {
        require(supports_resident(), ErrorCode::unsupported, "Metal resident kernels unavailable");
        auto value = impl_->wrap(take(impl_->executor.scale(impl_->node(input), factor)));
        ++impl_->counters.scales;
        return value;
    });
}
bool MetalProjectionBackend::supports_attention() const noexcept {
    return supports_embedding() && impl_->executor.has_attention_kernel();
}
std::string_view MetalProjectionBackend::attention_math_profile() const noexcept {
    return supports_attention() ? metal_attention_math_profile : std::string_view{};
}
Result<ResidentAttentionValue>
MetalProjectionBackend::create_attention_resident(uint32_t query_heads, uint32_t kv_heads, uint32_t capacity) {
    return attempt([&]() -> ResidentAttentionValue {
        require(supports_attention(), ErrorCode::unsupported, "Metal resident attention capability unavailable");
        impl_->attention_used = true;
        auto state = std::make_unique<Impl::AttentionState>(impl_->generation, kv_heads);
        state->cache = take(impl_->executor.create_attention_cache(query_heads, kv_heads, capacity));
        impl_->resident_used = true;
        ++impl_->counters.attention_caches;
        return state;
    });
}
Result<ResidentValue>
MetalProjectionBackend::attention_resident(ResidentAttentionState& state, const ResidentVector& query,
                                           const ResidentVector& key, const ResidentVector& value) {
    return attempt([&]() -> ResidentValue {
        require(supports_attention(), ErrorCode::unsupported, "Metal resident attention capability unavailable");
        auto& cache = impl_->attention_node(state);
        const auto& q = impl_->node(query);
        const auto& k = impl_->node(key);
        const auto& v = impl_->node(value);
        auto output = std::make_unique<Impl::Value>(MetalVector{}, impl_->generation);
        impl_->attention_used = true;
        auto result = take(impl_->executor.append_causal_attention(cache.cache, q, k, v));
        output->vector = std::move(result.values);
        impl_->resident_used = true;
        ++impl_->counters.attentions;
        return output;
    });
}
Result<cpu::KVSnapshot>
MetalProjectionBackend::attention_snapshot_resident(const ResidentAttentionState& state, cpu::KVOrder order) {
    return attempt([&] {
        require(order == cpu::KVOrder::logical || order == cpu::KVOrder::physical,
                ErrorCode::invalid_argument,
                "Metal attention snapshot order");
        const auto& cache = impl_->attention_node(state);
        auto data = take(impl_->executor.snapshot_attention(cache.cache, order == cpu::KVOrder::physical));
        const auto count = (order == cpu::KVOrder::physical ? cache.capacity() : cache.size()) * cache.kv_heads * 128;
        require(data.keys.size() == count && data.values.size() == count,
                ErrorCode::numerical,
                "Metal attention complete snapshot shape");
        cpu::KVSnapshot output;
        output.metadata = {data.size, 0, 0, data.size, cache.capacity()};
        output.storage = cpu::KVStorage::f32;
        output.order = order;
        output.keys = std::move(data.keys);
        output.values = std::move(data.values);
        ++impl_->counters.attention_snapshots;
        return output;
    });
}
bool MetalProjectionBackend::supports_stable_silu() const noexcept {
    return supports_attention() && impl_->executor.has_stable_silu_kernel();
}
std::string_view MetalProjectionBackend::stable_silu_math_profile() const noexcept {
    return supports_stable_silu() ? metal_stable_silu_math_profile : std::string_view{};
}
Result<ResidentValue> MetalProjectionBackend::silu_stable_resident(const ResidentVector& input) {
    return attempt([&]() -> ResidentValue {
        require(supports_stable_silu(), ErrorCode::unsupported, "Metal resident stable SiLU capability unavailable");
        const auto& node = impl_->node(input);
        auto output = std::make_unique<Impl::Value>(MetalVector{}, impl_->generation);
        impl_->stable_silu_used = true;
        output->vector = take(impl_->executor.silu_stable(node));
        impl_->resident_used = true;
        ++impl_->counters.stable_silus;
        return output;
    });
}
bool MetalProjectionBackend::supports_routing() const noexcept {
    return supports_stable_silu() && impl_->executor.has_routing_kernel();
}
std::string_view MetalProjectionBackend::routing_math_profile() const noexcept {
    return supports_routing() ? metal_routing_math_profile : std::string_view{};
}
Result<ResidentRoutingSelection>
MetalProjectionBackend::route_resident(const ResidentVector& logits, uint32_t top_k, moe::WeightPolicy policy) {
    return attempt([&] {
        require(supports_routing(), ErrorCode::unsupported, "Metal resident routing capability unavailable");
        const auto& input = impl_->node(logits);
        auto probabilities = std::make_unique<Impl::Value>(MetalVector{}, impl_->generation);
        auto weights = std::make_unique<Impl::Value>(MetalVector{}, impl_->generation);
        impl_->routing_used = true;
        auto result = take(impl_->executor.route(input, {top_k, policy}));
        probabilities->vector = std::move(result.probabilities);
        weights->vector = std::move(result.weights);
        impl_->resident_used = true;
        ++impl_->counters.routings;
        ++impl_->counters.routing_id_downloads;
        return ResidentRoutingSelection{std::move(probabilities), std::move(weights), std::move(result.experts)};
    });
}
Result<ResidentValue> MetalProjectionBackend::scale_by_weight_resident(const ResidentVector& input,
                                                                       const ResidentVector& weights, uint32_t index) {
    return attempt([&]() -> ResidentValue {
        require(supports_routing(), ErrorCode::unsupported, "Metal resident routing capability unavailable");
        const auto& x = impl_->node(input);
        const auto& w = impl_->node(weights);
        auto output = std::make_unique<Impl::Value>(MetalVector{}, impl_->generation);
        impl_->routing_used = true;
        output->vector = take(impl_->executor.scale_by_weight(x, w, index));
        impl_->resident_used = true;
        ++impl_->counters.weight_scales;
        return output;
    });
}
bool MetalProjectionBackend::supports_device_routing() const noexcept {
    return supports_routing() && impl_->executor.has_device_routing_kernel();
}
Result<ResidentDeviceRoutingSelection>
MetalProjectionBackend::route_device_resident(const ResidentVector& logits, uint32_t top_k, moe::WeightPolicy policy) {
    return attempt([&] {
        require(supports_device_routing(), ErrorCode::unsupported, "Metal resident device routing unavailable");
        const auto& input = impl_->node(logits);
        auto probabilities = std::make_unique<Impl::Value>(MetalVector{}, impl_->generation);
        auto weights = std::make_unique<Impl::Value>(MetalVector{}, impl_->generation);
        auto indices = std::make_unique<Impl::ExpertIndices>(impl_->generation);
        impl_->routing_used = true;
        impl_->device_routing_used = true;
        auto result = take(impl_->executor.route_device(input, {top_k, policy}));
        probabilities->vector = std::move(result.probabilities);
        weights->vector = std::move(result.weights);
        indices->indices = std::move(result.experts);
        impl_->resident_used = true;
        ++impl_->counters.routings;
        ++impl_->counters.device_routings;
        return ResidentDeviceRoutingSelection{std::move(probabilities), std::move(weights), std::move(indices)};
    });
}
Result<std::vector<uint32_t>>
MetalProjectionBackend::download_expert_indices_resident(const ResidentExpertIndices& indices) {
    return attempt([&] {
        const auto& node = impl_->expert_node(indices);
        auto result = take(impl_->executor.download(node));
        ++impl_->counters.routing_id_downloads;
        return result;
    });
}
bool MetalProjectionBackend::supports_expert_projection(cpu::DotReduction reduction) const noexcept {
    const auto order = detail::dense_order(reduction);
    return supports_resident() && detail::dense_arm64(order) && impl_->executor.has_floating_expert_kernel(order);
}
Result<ResidentValue>
MetalProjectionBackend::project_expert_resident(std::span<const Tensor* const> weights, const ResidentVector& input,
                                                const ResidentExpertIndices& indices, uint32_t selected,
                                                cpu::DotReduction reduction) {
    return attempt([&]() -> ResidentValue {
        require(supports_expert_projection(reduction),
                ErrorCode::unsupported,
                "Metal resident floating expert projection unavailable");
        const auto& x = impl_->node(input);
        const auto& ids = impl_->expert_node(indices);
        require(weights.size() == ids.expert_count() && selected < ids.size(),
                ErrorCode::invalid_argument,
                "Metal resident expert count/selected index mismatch");
        auto output = std::make_unique<Impl::Value>(MetalVector{}, impl_->generation);
        const auto& matrix = impl_->expert_matrix(weights, x.size());
        impl_->expert_projection_used = true;
        output->vector = take(impl_->executor.project_expert_gpu(matrix,
                                                                 x,
                                                                 ids,
                                                                 selected,
                                                                 static_cast<uint32_t>(matrix.rows() / weights.size()),
                                                                 detail::dense_order(reduction)));
        impl_->resident_used = true;
        ++impl_->counters.projects;
        ++impl_->counters.expert_projects;
        return output;
    });
}
MetalProjectionBackend::ResidentCounters MetalProjectionBackend::resident_counters() const noexcept {
    return impl_->counters;
}
bool MetalProjectionBackend::supports_greedy() const noexcept {
    return supports_routing() && impl_->executor.has_argmax_kernel();
}
std::string_view MetalProjectionBackend::greedy_math_profile() const noexcept {
    return supports_greedy() ? resident_greedy_math_profile : std::string_view{};
}
Result<uint32_t> MetalProjectionBackend::argmax_resident(const ResidentVector& logits) {
    return attempt([&] {
        require(supports_greedy(), ErrorCode::unsupported, "Metal resident greedy capability unavailable");
        const auto& input = impl_->node(logits);
        impl_->greedy_used = true;
        const auto result = take(impl_->executor.argmax(input));
        ++impl_->counters.selections;
        return result;
    });
}
bool MetalProjectionBackend::supports_rope() const noexcept {
    return supports_resident() && impl_->executor.has_rope_kernel();
}
Result<ResidentValue> MetalProjectionBackend::rope_resident(const ResidentVector& input, const ResidentVector& phases,
                                                            uint64_t head_dim, uint64_t rotary, uint64_t position) {
    return attempt([&] {
        require(supports_rope(), ErrorCode::unsupported, "Metal resident RoPE capability unavailable");
        impl_->rope_used = true;
        auto value = impl_->wrap(take(impl_->executor.rope_table(
            impl_->node(input), impl_->node(phases), head_dim, rotary, position, tensor::RotaryProducts::separate)));
        ++impl_->counters.ropes;
        return value;
    });
}
Result<void> MetalProjectionBackend::reset() {
    auto result = attempt([&] {
        auto next = std::make_shared<const uint8_t>(0);
        if (impl_->executor.failed()) {
            require(detail::metal_library_identity(impl_->library) == impl_->library_sha,
                    ErrorCode::invalid_format,
                    "Metal library content changed before recovery");
            auto replacement = take(MetalMatvec::create(impl_->library, impl_->budget));
            require(detail::metal_library_identity(impl_->library) == impl_->library_sha,
                    ErrorCode::invalid_format,
                    "Metal library content changed during recovery");
            require(!impl_->rms_used || replacement.has_rms_kernel(),
                    ErrorCode::unsupported,
                    "Metal RMS capability lost during backend recovery");
            require(!impl_->resident_used || (replacement.has_rms_kernel() && replacement.has_pointwise_kernel()),
                    ErrorCode::unsupported,
                    "Metal resident capability lost during backend recovery");
            require(!impl_->rope_used || replacement.has_rope_kernel(),
                    ErrorCode::unsupported,
                    "Metal RoPE capability lost during backend recovery");
            require(!impl_->embedding_used || replacement.has_embedding_kernel(),
                    ErrorCode::unsupported,
                    "Metal embedding capability lost during backend recovery");
            require(!impl_->attention_used || replacement.has_attention_kernel(),
                    ErrorCode::unsupported,
                    "Metal attention capability lost during backend recovery");
            require(!impl_->stable_silu_used || replacement.has_stable_silu_kernel(),
                    ErrorCode::unsupported,
                    "Metal stable SiLU capability lost during backend recovery");
            require(!impl_->routing_used || replacement.has_routing_kernel(),
                    ErrorCode::unsupported,
                    "Metal routing capability lost during backend recovery");
            require(!impl_->greedy_used || replacement.has_argmax_kernel(),
                    ErrorCode::unsupported,
                    "Metal greedy capability lost during backend recovery");
            require(!impl_->device_routing_used || replacement.has_device_routing_kernel(),
                    ErrorCode::unsupported,
                    "Metal device routing capability lost during backend recovery");
            require(!impl_->expert_projection_used || replacement.has_floating_expert_kernel(),
                    ErrorCode::unsupported,
                    "Metal floating expert capability lost during backend recovery");
            impl_->cache.clear();
            impl_->norms.clear();
            impl_->experts.clear();
            impl_->executor = std::move(replacement);
            impl_->rms_calls = 0;
        }
        impl_->generation = std::move(next);
        impl_->counters = {};
        return true;
    });
    if (!result) {
        return std::unexpected(std::move(result).error());
    }
    return {};
}
uint64_t MetalProjectionBackend::resident_bytes() const noexcept {
    return impl_->executor.resident_bytes();
}
bool MetalProjectionBackend::supports_embedding() const noexcept {
    return supports_rope() && impl_->executor.has_embedding_kernel();
}
Result<ResidentValue> MetalProjectionBackend::embedding_resident(const Tensor& weight, uint64_t row) {
    return attempt([&] {
        require(supports_embedding(), ErrorCode::unsupported, "Metal resident embedding capability unavailable");
        require(weight.shape.size() == 2 && row < weight.shape[0],
                ErrorCode::invalid_argument,
                "Metal resident embedding shape/row");
        impl_->embedding_used = true;
        const auto& matrix = impl_->matrix(weight, weight.shape[1]);
        auto value = impl_->wrap(take(impl_->executor.embedding(matrix, row)));
        ++impl_->counters.embeddings;
        return value;
    });
}
size_t MetalProjectionBackend::cached_matrices() const noexcept {
    return impl_->cache.size();
}
size_t MetalProjectionBackend::cached_norms() const noexcept {
    return impl_->norms.size();
}
size_t MetalProjectionBackend::cached_expert_groups() const noexcept {
    return impl_->experts.size();
}
uint64_t MetalProjectionBackend::rms_calls() const noexcept {
    return impl_->rms_calls;
}
bool MetalProjectionBackend::failed() const noexcept {
    return impl_->executor.failed();
}
std::string_view MetalProjectionBackend::device_name() const noexcept {
    return impl_->executor.device_name();
}
} // namespace engine::gpu
