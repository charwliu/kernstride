/** @file
 * @brief 同步命令的原始时钟账本及模型无关校验；不含SDK对象或设备调用。
 * @note GPU与主机时钟只比较各自区间；GPU执行与主机wait重叠，不相加。
 */
#pragma once
#include <chrono>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>
#include "kernstride/error.hpp"

namespace engine::test::command_timing {
inline constexpr size_t command_bound = 8192; ///< 每个同步服务调用最多记录的命令数。
/** @brief 主机单调时钟纳秒，不与GPU绝对时间对齐。 @return 本机steady epoch纳秒。 */
inline int64_t tick() {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch())
        .count();
}
/** @brief 一条原命令的观察；对象地址仅用于未完成命令匹配，不拥有或解引用对象。 */
struct Row {
    uintptr_t object = 0;      ///< 非拥有身份，wait后不得解引用。
    int64_t factory_begin = 0; ///< 原SDK工厂入口。
    int64_t factory_end = 0;   ///< 原SDK工厂返回。
    int64_t commit_begin = 0;  ///< 原SDK提交入口。
    int64_t commit_end = 0;    ///< 原SDK提交返回。
    int64_t wait_begin = 0;    ///< 原SDK等待入口。
    int64_t wait_end = 0;      ///< 原SDK等待返回，排除观察查询。
    int64_t observed_end = 0;  ///< status/error/GPU时间查询结束。
    double gpu_begin = 0;      ///< 原SDK GPU开始时钟秒。
    double gpu_end = 0;        ///< 原SDK GPU结束时钟秒。
    uint64_t status = 0;       ///< 原SDK状态枚举数值。
    bool error = false;        ///< 原SDK是否返回NSError。
    bool committed = false;    ///< 已观察原commit入口。
    bool waited = false;       ///< 已观察原wait返回及SDK时钟查询。
};
/** @brief 一次同步消费的独占账本，预分配在服务时钟之前。 */
struct State {
    std::vector<Row> rows{};     ///< 只保存POD，不retain任何命令或模型资源。
    uintptr_t command_class = 0; ///< 与本次实际设备同类的命令覆盖范围。
    int64_t begin = 0;           ///< 公共服务入口。
    int64_t end = 0;             ///< 公共服务返回。
    /** @brief 查找未完成的原命令，允许已完成地址随后被SDK复用。
     * @param object 实际原接收者地址。 @return 未完成行。 */
    Row& find(uintptr_t object) {
        for (auto it = rows.rbegin(); it != rows.rend(); ++it) {
            if (it->object == object && !it->waited) {
                return *it;
            }
        }
        fail(ErrorCode::unsupported, "Unobserved SDK command in timing window");
    }
};
/** @brief 仅相加互不重叠的主机区间；GPU总和单独保存。 */
struct Totals {
    uint64_t commands = 0;               ///< 实际完整命令数，不是dispatch数。
    int64_t service_ns = 0;              ///< 公共同步调用墙钟。
    int64_t factory_ns = 0;              ///< 原工厂入口至返回。
    int64_t preparation_encoding_ns = 0; ///< 工厂返回至提交入口，包括主机准备和编码。
    int64_t commit_ns = 0;               ///< 原commit调用。
    int64_t wait_ns = 0;                 ///< 原wait调用，可能包含GPU执行。
    int64_t observation_ns = 0;          ///< SDK时间及状态查询成本。
    int64_t other_host_ns = 0;           ///< 以上互斥主机区间之外的服务时间，不叫纯CPU工作。
    double gpu_seconds = 0;              ///< 各条命令原GPU时间差之和，与wait重叠。
    double gpu_tolerance_seconds = 0;    ///< 两端double各一ULP及主机两端各1ns量化界的累计。
};
/** @brief 拒绝缺失终态、时钟倒序、不同步覆盖或无效GPU时间；不读取SDK。
 * @param state 原始拥有型账本。 @return 分开计量的主机区间与GPU区间。
 */
inline Totals summarize(const State& state) {
    require(state.begin > 0 && state.end >= state.begin && !state.rows.empty() && state.rows.size() <= command_bound,
            ErrorCode::invalid_format,
            "Incomplete command timing service");
    Totals result{.commands = state.rows.size(), .service_ns = state.end - state.begin};
    auto previous = state.begin;
    double previous_gpu_end = 0;
    for (const auto& row : state.rows) {
        require(row.object && row.committed && row.waited && row.status == 4 && !row.error,
                ErrorCode::invalid_format,
                "Command timing requires original completed success");
        require(previous <= row.factory_begin && row.factory_begin <= row.factory_end &&
                    row.factory_end <= row.commit_begin && row.commit_begin <= row.commit_end &&
                    row.commit_end <= row.wait_begin && row.wait_begin <= row.wait_end &&
                    row.wait_end <= row.observed_end && row.observed_end <= state.end,
                ErrorCode::invalid_format,
                "Command timing host order or synchronous coverage");
        require(std::isfinite(row.gpu_begin) && std::isfinite(row.gpu_end) && row.gpu_begin > 0 &&
                    row.gpu_end > row.gpu_begin && row.gpu_begin >= previous_gpu_end,
                ErrorCode::unsupported,
                "SDK GPU interval unavailable or invalid");
        const auto duration = row.gpu_end - row.gpu_begin;
        const auto infinity = std::numeric_limits<double>::infinity();
        const auto tolerance = 2e-9 + (std::nextafter(row.gpu_begin, infinity) - row.gpu_begin) +
                               (std::nextafter(row.gpu_end, infinity) - row.gpu_end);
        // 原commit前与原wait后包住GPU执行；epoch不同不能解释区间时长越界。
        require(std::isfinite(tolerance) && duration > tolerance &&
                    duration <= double(row.wait_end - row.commit_begin) * 1e-9 + tolerance,
                ErrorCode::invalid_format,
                "GPU duration exceeds synchronous commit/wait host envelope");
        result.factory_ns += row.factory_end - row.factory_begin;
        result.preparation_encoding_ns += row.commit_begin - row.factory_end;
        result.commit_ns += row.commit_end - row.commit_begin;
        result.wait_ns += row.wait_end - row.wait_begin;
        result.observation_ns += row.observed_end - row.wait_end;
        result.gpu_seconds += duration;
        result.gpu_tolerance_seconds += tolerance;
        previous = row.observed_end;
        previous_gpu_end = row.gpu_end;
    }
    require(std::isfinite(result.gpu_seconds), ErrorCode::invalid_format, "GPU interval total overflow");
    require(result.gpu_seconds <= double(result.service_ns) * 1e-9 + result.gpu_tolerance_seconds,
            ErrorCode::invalid_format,
            "GPU duration exceeds synchronous service");
    result.other_host_ns = result.service_ns - result.factory_ns - result.preparation_encoding_ns - result.commit_ns -
                           result.wait_ns - result.observation_ns;
    require(result.other_host_ns >= 0, ErrorCode::invalid_format, "Overlapping host timing intervals");
    return result;
}
} // namespace engine::test::command_timing
