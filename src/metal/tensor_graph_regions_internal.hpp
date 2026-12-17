/** @file
 * @brief 张量图语义区域到真实编译指令的只读映射；仅诊断请求时构造，不改变图调度或数学。
 */
#pragma once
#include <set>
#include "kernstride/graph.hpp"

namespace engine::gpu::detail {
/** @brief 原lowering生成顺序上的一个半开区域，包含其guard、checkpoint及残差。 */
struct TensorGraphRegion {
    std::string name;              ///< input、gdn、attention、moe、head或kv。
    std::optional<uint32_t> layer; ///< 层区域为0..39，其余为空。
    size_t node_begin = 0;         ///< 原逻辑节点起点。
    size_t node_end = 0;           ///< 原逻辑节点终点，不包含。
};
/** @brief 经过编译调度验证的一段compute；初始control.clear blit单独保留，不计入compute时长。 */
struct TensorStageRegion {
    TensorGraphRegion logical;    ///< 原语义区域，节点编号保持。
    size_t instruction_begin = 0; ///< 编译指令起点，可能含初始blit。
    size_t instruction_end = 0;   ///< 编译指令终点。
    size_t first_kernel = 0;      ///< 本区域首次compute的实际指令编号。
    size_t kernel_count = 0;      ///< 包括间接零网格的编码kernel，不冒充实际非零执行数。
};
/** @brief 覆盖全部指令的stage计划，无权重数据、SDK对象或运行时回调。 */
struct TensorStagePlan {
    std::vector<TensorStageRegion> regions{};     ///< 每区域恰有一个compute pass。
    std::vector<size_t> region_for_instruction{}; ///< 每条真实编译指令唯一归属。
    size_t kernels = 0;                           ///< 全部编码compute数。
    size_t blits = 0;                             ///< 当前只允许input区域的control.clear。
};
/** @brief 严格验证张量图节点半开分区及编译顺序；拒绝漏项、重叠、重排和未知blit。
 * @param plan 实际图编译产物。 @param regions 由同一lowering附加产生的分区。
 * @return 精确覆盖编译步骤的诊断计划。
 */
inline TensorStagePlan make_tensor_stage_plan(const graph::Plan& plan, std::span<const TensorGraphRegion> regions) {
    const auto& description = plan.description();
    const bool prefix = plan.key().output == graph::OutputMode::prefix;
    require(regions.size() == (prefix ? 82u : 83u) && !plan.steps().empty() &&
                plan.steps().size() == description.nodes.size(),
            ErrorCode::invalid_argument,
            "Tensor stage plan complete bounded instruction coverage");
    require(regions.front().name == "input" && !regions.front().layer && regions.back().name == "kv" &&
                !regions.back().layer && (prefix || (regions[81].name == "head" && !regions[81].layer)),
            ErrorCode::invalid_argument,
            "Tensor stage global sequence");
    for (uint32_t layer = 0; layer < 40; ++layer) {
        const auto& attention = regions[1 + 2 * layer];
        const auto& moe = regions[2 + 2 * layer];
        require(attention.name == (layer % 4 == 3 ? "attention" : "gdn") && attention.layer == layer &&
                    moe.name == "moe" && moe.layer == layer,
                ErrorCode::invalid_argument,
                "Tensor stage complete ordered forty-layer sequence");
    }
    TensorStagePlan result;
    result.region_for_instruction.resize(plan.steps().size());
    std::set<std::pair<std::string, std::optional<uint32_t>>> unique;
    size_t end = 0;
    for (size_t index = 0; index < regions.size(); ++index) {
        const auto& region = regions[index];
        require(region.node_begin == end && region.node_end > region.node_begin &&
                    region.node_end <= description.nodes.size() && !region.name.empty() &&
                    unique.emplace(region.name, region.layer).second,
                ErrorCode::invalid_argument,
                "Tensor stage partition gap/overlap/duplicate");
        if (region.layer) {
            require(*region.layer < 40 &&
                        (region.name == "gdn" || region.name == "attention" || region.name == "moe") &&
                        (region.name == "moe" || (region.name == "attention") == (*region.layer % 4 == 3)),
                    ErrorCode::invalid_argument,
                    "Tensor stage layer identity");
        } else {
            require(region.name == "input" || region.name == "head" || region.name == "kv",
                    ErrorCode::invalid_argument,
                    "Tensor stage global identity");
        }
        TensorStageRegion compiled{.logical = region,
                                   .instruction_begin = region.node_begin,
                                   .instruction_end = region.node_end,
                                   .first_kernel = region.node_end};
        for (size_t instruction = region.node_begin; instruction < region.node_end; ++instruction) {
            require(plan.steps()[instruction].node == instruction,
                    ErrorCode::unsupported,
                    "Tensor stage instrumentation requires original stable node order");
            const auto& operation = description.nodes[instruction].operation;
            if (std::holds_alternative<graph::Kernel>(operation)) {
                if (!compiled.kernel_count) {
                    compiled.first_kernel = instruction;
                }
                ++compiled.kernel_count;
                ++result.kernels;
            } else {
                require(instruction == 0 && index == 0 && region.name == "input" &&
                            std::holds_alternative<graph::Fill>(operation),
                        ErrorCode::unsupported,
                        "Tensor stage unexpected non-compute operation");
                ++result.blits;
            }
            result.region_for_instruction[instruction] = index;
        }
        require(compiled.kernel_count > 0, ErrorCode::invalid_argument, "Tensor empty compute stage");
        result.regions.push_back(std::move(compiled));
        end = region.node_end;
    }
    require(end == description.nodes.size() && result.blits == 1 && regions.front().name == "input" &&
                regions.back().name == "kv",
            ErrorCode::invalid_argument,
            "Tensor stage terminal coverage");
    return result;
}
} // namespace engine::gpu::detail
