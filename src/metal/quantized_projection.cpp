/** @file
 * @brief 普通量化矩阵和选中专家切片的源身份缓存及故障恢复。
 */
#include <map>
#include "kernstride/metal_quantized_projection.hpp"
#include "library_identity_internal.hpp"
#include "model_tensor_sessions.hpp"

namespace engine::gpu {
namespace {
    /** @brief 提取成功值。 @tparam T 类型。 @param value 结果。 @return 值。 */
    template <class T>
    T take(Result<T> value) {
        if (!value) {
            fail_owned(std::move(value).error());
        }
        return std::move(*value);
    }
    /** @brief 在模型访问或缓存替换前核对量化库能力。 @param path 库路径。 @param budget 预算。
     * @param source 激活来源。 @return 执行器。 */
    MetalMatvec executor(const std::filesystem::path& path, uint64_t budget, MetalActivationSource source) {
        require(source == MetalActivationSource::cpu_reference || source == MetalActivationSource::gpu_ieee_bits,
                ErrorCode::invalid_argument,
                "Unknown Metal backend activation source");
        auto value = take(MetalMatvec::create(path, budget));
        require(value.has_packed_kernel(),
                ErrorCode::unsupported,
                "Metal quantized backend requires packed ABI entrypoint");
        require(source != MetalActivationSource::gpu_ieee_bits || value.has_gpu_activation_kernel(),
                ErrorCode::unsupported,
                "Metal backend requires GPU activation ABI entrypoint");
        return value;
    }
} // namespace
/** @brief 不可变权重缓存与可重建的设备执行器。 */
struct MetalQuantizedProjectionBackend::Impl {
    /** @brief 完整映射身份及独立GPU权重副本。 */
    struct Entry {
        std::shared_ptr<const MappedFile> owner; ///< 原映射身份及生命周期。
        uint64_t offset;                         ///< 绝对偏移。
        uint64_t bytes;                          ///< 精确物理字节数。
        MetalMatrix matrix;                      ///< 常驻GPU副本。
    };
    std::filesystem::path library;                   ///< 不可变离线库路径。
    uint64_t budget;                                 ///< 逻辑预算。
    MetalMatvec executor;                            ///< 单队列同步上下文。
    MetalActivationSource source;                    ///< 实例生命周期内固定的激活来源。
    std::map<std::string, Entry, std::less<>> cache; ///< 切片名称到完整身份。
    detail::MetalLibraryDigest library_sha;          ///< 创建时固定的完整库摘要。
    /** @brief 初始化空缓存。 @param path 库路径。 @param limit 预算。 @param gpu 执行器。 @param activation 激活来源。
     * @param identity 创建时完整库摘要。
     */
    Impl(std::filesystem::path path, uint64_t limit, MetalMatvec gpu, MetalActivationSource activation,
         detail::MetalLibraryDigest identity) :
        library(std::move(path)), budget(limit), executor(std::move(gpu)), source(activation), library_sha(identity) {
    }
};
MetalQuantizedProjectionBackend::MetalQuantizedProjectionBackend(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {
}
MetalQuantizedProjectionBackend::~MetalQuantizedProjectionBackend() = default;

Result<std::unique_ptr<MetalQuantizedProjectionBackend>>
MetalQuantizedProjectionBackend::create(const std::filesystem::path& library, uint64_t max_buffer_bytes) {
    return create(library, max_buffer_bytes, MetalActivationSource::cpu_reference);
}
Result<std::unique_ptr<MetalQuantizedProjectionBackend>>
MetalQuantizedProjectionBackend::create(const std::filesystem::path& library, uint64_t max_buffer_bytes,
                                        MetalActivationSource source) {
    return attempt([&] {
        require(source == MetalActivationSource::cpu_reference || source == MetalActivationSource::gpu_ieee_bits,
                ErrorCode::invalid_argument,
                "Unknown Metal backend activation source");
        const auto identity = detail::metal_library_identity(library);
        auto device = executor(library, max_buffer_bytes, source);
        require(detail::metal_library_identity(library) == identity,
                ErrorCode::invalid_format,
                "Metal quantized library changed during create");
        return std::unique_ptr<MetalQuantizedProjectionBackend>(
            new MetalQuantizedProjectionBackend(std::make_unique<Impl>(
                detail::metal_library_path(library), max_buffer_bytes, std::move(device), source, identity)));
    });
}
bool MetalQuantizedProjectionBackend::supports(DType type, cpu::Q8Reduction reduction) const noexcept {
    return reduction == cpu::Q8Reduction::packed &&
           (type == DType::q8_0 || type == DType::q4_k || type == DType::q5_k || type == DType::q6_k);
}
Result<std::vector<float>> MetalQuantizedProjectionBackend::project(const Tensor& weight, std::span<const float> input,
                                                                    cpu::Q8Reduction reduction) {
    return attempt([&] {
        require(supports(weight.dtype, reduction),
                ErrorCode::unsupported,
                "Metal quantized backend requires packed format");
        require(!weight.name.empty() && weight.owner && weight.shape.size() == 2,
                ErrorCode::invalid_argument,
                "Metal quantized backend requires named mapped rank-2 view");
        require(weight.shape[1] == input.size(), ErrorCode::invalid_argument, "Metal quantized input shape");
        auto entry = impl_->cache.find(weight.name);
        if (entry == impl_->cache.end()) {
            auto matrix = take(impl_->executor.upload(weight.dtype, weight.data(), weight.shape[0], weight.shape[1]));
            entry = impl_->cache
                        .emplace(weight.name, Impl::Entry{weight.owner, weight.offset, weight.bytes, std::move(matrix)})
                        .first;
        } else {
            const auto& saved = entry->second;
            require(saved.owner == weight.owner && saved.offset == weight.offset && saved.bytes == weight.bytes &&
                        saved.matrix.storage_type() == weight.dtype && saved.matrix.rows() == weight.shape[0] &&
                        saved.matrix.columns() == weight.shape[1],
                    ErrorCode::invalid_argument,
                    "Metal quantized cache source identity mismatch");
        }
        return take(impl_->executor.evaluate_packed(entry->second.matrix, input, {}, impl_->source));
    });
}
Result<void> MetalQuantizedProjectionBackend::reset() {
    auto result = attempt([&] {
        if (impl_->executor.failed()) {
            require(detail::metal_library_identity(impl_->library) == impl_->library_sha,
                    ErrorCode::invalid_format,
                    "Metal quantized library content changed before recovery");
            auto replacement = executor(impl_->library, impl_->budget, impl_->source);
            require(detail::metal_library_identity(impl_->library) == impl_->library_sha,
                    ErrorCode::invalid_format,
                    "Metal quantized library content changed during recovery");
            impl_->cache.clear();
            impl_->executor = std::move(replacement);
        }
        return true;
    });
    if (!result) {
        return std::unexpected(std::move(result).error());
    }
    return {};
}
uint64_t MetalQuantizedProjectionBackend::resident_bytes() const noexcept {
    return impl_->executor.resident_bytes();
}
size_t MetalQuantizedProjectionBackend::cached_matrices() const noexcept {
    return impl_->cache.size();
}
bool MetalQuantizedProjectionBackend::failed() const noexcept {
    return impl_->executor.failed();
}
std::string_view MetalQuantizedProjectionBackend::device_name() const noexcept {
    return impl_->executor.device_name();
}
MetalActivationSource MetalQuantizedProjectionBackend::activation_source() const noexcept {
    return impl_->source;
}
} // namespace engine::gpu
