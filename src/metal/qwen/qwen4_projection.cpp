/** @file @brief Qwen4 的 Metal 映射矩阵缓存。 */
#include "qwen4_projection.hpp"

#include <algorithm>
#include <list>
#include <unistd.h>
#include "kernstride/metal_matvec.hpp"

namespace engine::gpu::detail {
namespace {
    template <class T>
    T take(Result<T> value) {
        if (!value) {
            fail_owned(std::move(value).error());
        }
        return std::move(*value);
    }
    /** @brief Qwen4 共享映射权重和受预算约束的 Metal 矩阵缓存。 */
    class Qwen4MetalProjection final : public Qwen4ProjectionBackend {
        struct Weight {
            Tensor source;
            gpu::MetalMatrix matrix;
        };
        static constexpr uint64_t budget = uint64_t{8} << 30;
        static constexpr uint64_t workspace = uint64_t{32} << 20;
        gpu::MetalMatvec executor_ = take(gpu::MetalMatvec::create({}, budget));
        std::list<Weight> weights_;
        std::map<std::string, std::list<Weight>::iterator, std::less<>> names_;

        const gpu::MetalMatrix& cached(const Tensor& tensor) {
            const auto found = names_.find(tensor.name);
            if (found == names_.end()) {
                const auto page = static_cast<uint64_t>(getpagesize());
                const auto charge = align_up(checked_add(tensor.offset % page, tensor.bytes), page);
                require(charge <= budget - workspace, ErrorCode::resource_limit, "Qwen4 Metal tensor budget");
                while (!weights_.empty() && executor_.resident_bytes() > budget - workspace - charge) {
                    names_.erase(weights_.back().source.name);
                    weights_.pop_back();
                }
                auto matrix = take(executor_.map_matrix(tensor));
                weights_.push_front({tensor, std::move(matrix)});
                try {
                    names_.emplace(tensor.name, weights_.begin());
                }
                catch (...) {
                    weights_.pop_front();
                    throw;
                }
            } else {
                const auto& source = found->second->source;
                require(source.owner == tensor.owner && source.offset == tensor.offset &&
                            source.bytes == tensor.bytes && source.shape == tensor.shape &&
                            source.dtype == tensor.dtype,
                        ErrorCode::invalid_argument,
                        "Qwen4 Metal weight identity");
                weights_.splice(weights_.begin(), weights_, found->second);
            }
            return weights_.front().matrix;
        }

    public:
        bool supports(cpu::DotReduction reduction) const noexcept override {
            return reduction == cpu::DotReduction::arm_matrix_fma64;
        }

        Result<std::vector<float>>
        project(const Tensor& tensor, std::span<const float> input, cpu::DotReduction reduction) override {
            return attempt([&] {
                require(supports(reduction), ErrorCode::unsupported, "Qwen4 Metal projection math");
                require(tensor.shape.size() == 2 && tensor.shape[1] == input.size(),
                        ErrorCode::invalid_argument,
                        "Qwen4 Metal input dimensions");
                const auto& matrix = cached(tensor);
                if (tensor.dtype == DType::bf16 && tensor.shape[1] == 2048 && tensor.shape[0] % 4 == 0) {
                    return take(executor_.evaluate_bf16_tile(matrix, input));
                }
                if (tensor.dtype == DType::bf16 || tensor.dtype == DType::f32) {
                    return take(executor_.evaluate(matrix, input));
                }
                return take(executor_.evaluate_packed(matrix, input));
            });
        }

        Result<std::array<std::vector<float>, 2>>
        project_pair(const Tensor& tensor, std::span<const float> first, std::span<const float> second) override {
            return attempt([&] {
                require(tensor.dtype == DType::bf16 && first.size() == 2048 && second.size() == first.size(),
                        ErrorCode::invalid_argument,
                        "Qwen4 BF16 output pair dimensions");
                std::array<float, 4096> input;
                std::ranges::copy(first, input.begin());
                std::ranges::copy(second, input.begin() + 2048);
                auto output = take(executor_.evaluate_bf16_tile(cached(tensor), input));
                const auto midpoint = output.begin() + static_cast<ptrdiff_t>(tensor.shape[0]);
                auto second_output = std::vector<float>(midpoint, output.end());
                output.erase(midpoint, output.end());
                return std::array{std::move(output), std::move(second_output)};
            });
        }

        Result<void> reset() override {
            auto result = attempt([&] {
                if (failed()) {
                    auto executor = take(gpu::MetalMatvec::create({}, budget));
                    names_.clear();
                    weights_.clear();
                    executor_ = std::move(executor);
                }
                return true;
            });
            if (!result) {
                return std::unexpected(std::move(result).error());
            }
            return {};
        }

        bool failed() const noexcept override {
            return executor_.failed();
        }
    };
} // namespace

Result<std::unique_ptr<Qwen4ProjectionBackend>> create_qwen4_projection() {
    return attempt(
        []() -> std::unique_ptr<Qwen4ProjectionBackend> { return std::make_unique<Qwen4MetalProjection>(); });
}

} // namespace engine::gpu::detail
