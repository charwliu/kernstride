/** @file
 * @brief 用真实生成控制器验证已拥有的后端错误只在借用异常边界复制一次；不加载模型或GPU。
 */
#include <array>
#include <cstdlib>
#include <limits>
#include <new>
#include <print>
#include "kernstride/generation_metrics.hpp"

namespace {
thread_local int64_t remaining = -1;   ///< 负数不限制，零起拒绝后续普通new。
thread_local bool tracking = false;    ///< 只统计后端交出错误之后的实际分配。
thread_local uint64_t allocations = 0; ///< 后端错误转移后的普通分配尝试数。
thread_local uint64_t denied = 0;      ///< 真实拒绝次数。
uint64_t checks = 0;                   ///< 成功断言数。
uint64_t tick = 0;                     ///< 注入单调时钟，不读取GPU或系统日期。
uint64_t samples = 0;                  ///< 失败请求不得采样内存账本。
} // namespace
/** @brief 注入进程局部普通分配预算，不影响异常运行时使用的malloc。
 * @param size 字节数。 @return malloc存储。 @throws std::bad_alloc 预算或实际存储耗尽。 */
void* operator new(std::size_t size) {
    if (tracking) {
        ++allocations;
        if (remaining == 0) {
            ++denied;
            throw std::bad_alloc();
        }
        if (remaining > 0) {
            --remaining;
        }
    }
    if (auto* memory = std::malloc(size ? size : 1)) {
        return memory;
    }
    throw std::bad_alloc();
}
/** @brief 与普通new配对。 @param memory 拥有的存储。 */
void operator delete(void* memory) noexcept {
    std::free(memory);
}
/** @brief 释放具有大小信息的普通存储。 @param memory 存储。 @param size 原大小。 */
void operator delete(void* memory, std::size_t size) noexcept {
    (void)size;
    std::free(memory);
}

namespace {
using namespace engine;
/** @brief 检查必须在撤销注入后成立。 @param condition 条件。 @param message 失败说明。 */
void check(bool condition, std::string_view message) {
    require(!tracking && condition, ErrorCode::numerical, message);
    ++checks;
}
/** @brief 确定性计量时钟。 @return 严格递增的读数。 */
uint64_t clock_read() noexcept {
    return ++tick;
}
/** @brief 记录意外采样。 @return 空账本；不访问GPU。 */
GenerationMemory memory_read() noexcept {
    ++samples;
    return {};
}
/** @brief 运行一条真实错误轨迹，在指定消费位置才启用实际普通new预算。
 * @param selected 是否直接使用设备ID控制器。 @param measured 是否穿过实际可选计量装饰。
 * @param failure_at 第几次消费返回已拥有的错误。 @param budget -1不限制、0全拒绝、1仅允许借用异常复制。
 */
void failure(bool selected, bool measured, uint64_t failure_at, int64_t budget) {
    const std::array<uint32_t, 3> prompt{1, 2, 3};
    const GenerationConfig config{8, 6, 4, {}};
    const ErrorCode code = failure_at == 1   ? ErrorCode::io
                           : failure_at == 3 ? ErrorCode::unsupported
                                             : ErrorCode::bounds;
    std::string message(8192, 'x');
    message[4095] = '\0';
    Error owned{code, message};
    uint64_t calls = 0, observations = 0;
    allocations = denied = 0;
    std::optional<GenerationMetrics> metrics;
    if (measured) {
        metrics.emplace(clock_read, memory_read);
    }
    const auto before_samples = samples;
    auto* recorder = metrics ? &*metrics : nullptr;
    const auto fails = [&] {
        ++calls;
        if (calls != failure_at) {
            return false;
        }
        remaining = budget;
        tracking = true;
        return true;
    };
    const auto observe = [&](const auto&) { ++observations; };
    Result<GenerationResult> result;
    try {
        if (selected) {
            result = generate_greedy_selected_measured(
                prompt,
                config,
                [&](uint32_t, bool) -> Result<SelectedGenerationStep> {
                    if (fails()) {
                        return std::unexpected(std::move(owned));
                    }
                    return SelectedGenerationStep{5, calls};
                },
                observe,
                recorder);
        } else {
            result = generate_greedy_measured(
                prompt,
                config,
                [&](uint32_t, bool want) -> Result<GenerationStep> {
                    if (fails()) {
                        return std::unexpected(std::move(owned));
                    }
                    std::vector<float> logits;
                    if (want) {
                        logits.assign(8, -1);
                        logits[5] = 1;
                    }
                    return GenerationStep{std::move(logits), calls};
                },
                observe,
                recorder);
        }
    }
    catch (...) {
        tracking = false;
        remaining = -1;
        throw;
    }
    tracking = false;
    remaining = -1;
    const auto used = allocations, refused = denied;
    check(!result && calls == failure_at && observations == (failure_at == 4 ? 1u : 0u),
          "Error continued consumption/observation or escaped Result");
    if (budget == 0) {
        check(result.error().code == ErrorCode::resource_limit && refused == 1,
              "No diagnostic storage did not map to resource_limit");
    } else {
        if (result.error().code != code || result.error().message != message) {
            std::println(stderr,
                         "expected={} actual={} bytes={} allocations={} denied={}",
                         error_name(code),
                         error_name(result.error().code),
                         result.error().message.size(),
                         used,
                         refused);
        }
        check(result.error().code == code && result.error().message == message,
              "Owned error lost original code/embedded-NUL message under one-copy budget");
        check(used == 1 && refused == 0, "Owned error needs more than the one borrowed Failure copy");
    }
    if (metrics) {
        check(!metrics->finish() && samples == before_samples, "Failed metrics published or sampled");
    }
}
} // namespace
/** @brief 原生真实控制器的36个受限分配分支，不创建GPU。 @return 全通过零。 */
int main() {
    uint64_t failures = 0;
    for (bool selected : {false, true}) {
        for (bool measured : {false, true}) {
            for (uint64_t position : {1u, 3u, 4u}) {
                for (int64_t budget : {0, 1, -1}) {
                    try {
                        failure(selected, measured, position, budget);
                    }
                    catch (const std::exception& error) {
                        tracking = false;
                        remaining = -1;
                        ++failures;
                        std::println(stderr,
                                     "CASE FAIL selected={} measured={} position={} budget={}: {}",
                                     selected,
                                     measured,
                                     position,
                                     budget,
                                     error.what());
                    }
                }
            }
        }
    }
    if (failures) {
        std::println(stderr, "FAIL {} of 36 owned-error real controller branches; no model/GPU", failures);
        return 1;
    }
    std::println("PASS {} owned-error generation assertions across 36 real controller branches; no model/GPU", checks);
    return 0;
}
