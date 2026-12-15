/**
 * @file
 * @brief 设备softmax/top-k及常驻权重缩放的标准C++接口；仅专家编号回到调度端。
 */
#pragma once
#include "kernstride/moe_routing.hpp"
#include "kernstride/resident_silu.hpp"

namespace engine {
/** @brief 范围归约指数、顺序F32归约、概率降序及小编号平局的显式身份。 */
inline constexpr std::string_view resident_routing_math_profile = "msl400-range-exp-sequential-f32-topk-id-v1";
/** @brief 同代际独占概率/权重与设备选出的调度编号。 */
struct ResidentRoutingSelection {
    ResidentValue probabilities;   ///< 原专家编号顺序的完整F32概率。
    ResidentValue weights;         ///< 与experts对齐的F32权重。
    std::vector<uint32_t> experts; ///< 调度端仅使用设备选出的专家编号。
};

/** @brief 常驻专家编号的独占标准C++句柄，不暴露主机地址；实现须验证来源及reset代际。 */
class ResidentExpertIndices {
public:
    /** @brief 完成同步使用后释放存储，允许先于或晚于后端销毁。 */
    virtual ~ResidentExpertIndices() = default;
    /**
     * @brief 选中专家数。
     * @return 非空句柄的top-k。
     */
    [[nodiscard]]
    virtual uint32_t size() const noexcept = 0;
    /**
     * @brief 路由原专家总数。
     * @return 1至256。
     */
    [[nodiscard]]
    virtual uint32_t expert_count() const noexcept = 0;
};

/**
 * @brief 同一后端、同一reset代际产生的概率、权重和不透明设备编号。
 */
struct ResidentDeviceRoutingSelection {
    ResidentValue probabilities;                    ///< 原编号顺序的全部概率。
    ResidentValue weights;                          ///< 按选中顺序排列的权重。
    std::unique_ptr<ResidentExpertIndices> indices; ///< 独立拥有的U32编号，普通执行不下载。
};

/**
 * @brief 在完整注意力/SiLU图上增加设备路由，禁止主机softmax/top-k或权重回传。
 */
class ResidentRoutingBackend : public ResidentSiluBackend {
public:
    /**
     * @brief 查询完整设备图及路由/设备权重缩放能力，不查询健康状态。
     * @return 能力标志。 */
    [[nodiscard]]
    virtual bool supports_routing() const noexcept = 0;
    /**
     * @brief 查询明确的路由指数、归约及平局身份。
     * @return 固定配置或空串。
     */
    [[nodiscard]]
    virtual std::string_view routing_math_profile() const noexcept = 0;
    /**
     * @brief 设备计算完整概率和top-k，主机仅获取编号用于专家调度。
     * @param logits 本后端当前代际1至256项有限F32分数。
     * @param top_k 1至专家数。
     * @param policy 显式原始概率或选中项归一化。
     * @return 当前代际独立概率/权重与编号，或错误。
     */
    virtual Result<ResidentRoutingSelection>
    route_resident(const ResidentVector& logits, uint32_t top_k, moe::WeightPolicy policy) = 0;
    /**
     * @brief 在设备读取选中权重的一项并缩放专家输出。
     * @param input 当前代际专家输出。
     * @param weights 当前代际路由权重。
     * @param index 权重索引。
     * @return 独立同形设备输出；不得下载或重传权重。
     */
    virtual Result<ResidentValue>
    scale_by_weight_resident(const ResidentVector& input, const ResidentVector& weights, uint32_t index) = 0;
    /**
     * @brief 查询保留U32编号的设备路由能力；旧后端默认明确不支持。
     * @return 能力，不查询健康状态。
     */
    [[nodiscard]]
    virtual bool supports_device_routing() const noexcept {
        return false;
    }
    /**
     * @brief 路由后保留设备编号，禁止主机softmax、排序或编号回读。
     * @param logits 当前代际分数。
     * @param top_k 选中数。
     * @param policy 权重规则。
     * @return 三份当前代际独占出口；旧后端明确拒绝，不调用旧主机编号路径。
     */
    virtual Result<ResidentDeviceRoutingSelection>
    route_device_resident([[maybe_unused]] const ResidentVector& logits, [[maybe_unused]] uint32_t top_k,
                          [[maybe_unused]] moe::WeightPolicy policy) {
        return unexpected_error(ErrorCode::unsupported, "Resident device routing unavailable");
    }
    /**
     * @brief 仅显式观察器/诊断下载当前代际编号，不改变其存储。
     * @param indices 当前后端的设备编号。
     * @return 完整主机副本或明确未支持错误。
     */
    virtual Result<std::vector<uint32_t>>
    download_expert_indices_resident([[maybe_unused]] const ResidentExpertIndices& indices) {
        return unexpected_error(ErrorCode::unsupported, "Resident expert index download unavailable");
    }
    /**
     * @brief 查询浮点专家设备选行能力。
     * @param reduction 显式归约。
     * @return 能力，不查询健康状态。 */
    [[nodiscard]]
    virtual bool supports_expert_projection([[maybe_unused]] cpu::DotReduction reduction) const noexcept {
        return false;
    }
    /**
     * @brief 按不透明编号投影一组完整有序专家；不得在主机按编号挑选权重。
     * @param weights 按原专家编号排列的具名映射F32/BF16同形二维张量；数量须等于expert_count。
     * @param input 当前代际输入。
     * @param indices 同后端当前代际编号。
     * @param selected 选中列表下标。
     * @param reduction 原单专家归约，分面板阈值只使用单专家尺寸。
     * @return 独立常驻F32输出；旧后端明确拒绝，不调用主机投影。
     */
    virtual Result<ResidentValue>
    project_expert_resident([[maybe_unused]] std::span<const Tensor* const> weights,
                            [[maybe_unused]] const ResidentVector& input,
                            [[maybe_unused]] const ResidentExpertIndices& indices, [[maybe_unused]] uint32_t selected,
                            [[maybe_unused]] cpu::DotReduction reduction) {
        return unexpected_error(ErrorCode::unsupported, "Resident floating expert projection unavailable");
    }
};
} // namespace engine
