/** @file
 * @brief 在诊断窗口关闭后保存全部时钟原件；不发布正式性能验收结论。
 */
#pragma once
#include "command_timing_ledger.hpp"
#include "kernstride/json.hpp"

namespace engine::test::command_timing {
/** @brief 完整输出原始时间及主机互斥区间；不把GPU时间加进主机分解。
 * @param state 已结束的拥有型账本。 @return 可独立复算的JSON记录。 */
inline json::Value record(const State& state) {
    using V = json::Value;
    const auto total = summarize(state);
    V::Array rows;
    for (const auto& row : state.rows) {
        rows.emplace_back(V::Object{{"object_identity", json::number(uint64_t(row.object))},
                                    {"factory_begin_ns", json::number(row.factory_begin)},
                                    {"factory_end_ns", json::number(row.factory_end)},
                                    {"commit_begin_ns", json::number(row.commit_begin)},
                                    {"commit_end_ns", json::number(row.commit_end)},
                                    {"wait_begin_ns", json::number(row.wait_begin)},
                                    {"wait_end_ns", json::number(row.wait_end)},
                                    {"observation_end_ns", json::number(row.observed_end)},
                                    {"GPUStartTime_seconds", json::number(row.gpu_begin)},
                                    {"GPUEndTime_seconds", json::number(row.gpu_end)},
                                    {"status", json::number(row.status)},
                                    {"error_present", V(row.error)},
                                    {"commit_observed", V(row.committed)},
                                    {"wait_observed", V(row.waited)}});
    }
    return V(V::Object{{"service_begin_ns", json::number(state.begin)},
                       {"service_end_ns", json::number(state.end)},
                       {"commands", json::number(total.commands)},
                       {"service_ns", json::number(total.service_ns)},
                       {"factory_ns", json::number(total.factory_ns)},
                       {"preparation_encoding_ns", json::number(total.preparation_encoding_ns)},
                       {"commit_ns", json::number(total.commit_ns)},
                       {"wait_ns", json::number(total.wait_ns)},
                       {"observation_ns", json::number(total.observation_ns)},
                       {"other_host_ns", json::number(total.other_host_ns)},
                       {"GPU_interval_seconds", json::number(total.gpu_seconds)},
                       {"GPU_representation_tolerance_seconds", json::number(total.gpu_tolerance_seconds)},
                       {"rows", V(std::move(rows))},
                       {"GPU_and_wait_overlap", V(true)},
                       {"clock_epochs_aligned", V(false)},
                       {"per_kernel_measurement", V(false)},
                       {"formal_performance_sample", V(false)}});
}
} // namespace engine::test::command_timing
