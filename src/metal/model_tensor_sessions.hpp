/** @file @brief 生成和比较工具使用的 Metal 张量模型入口。 */
#pragma once
#include "kernstride/quantized_projection.hpp"

namespace engine::gpu {
class MetalProjectionBackend;

namespace detail {

    /** @brief 当前代际成功的常驻操作计数，不包含权重/增益上传及旧主机接口。 */
    struct MetalResidentCounters {
        uint64_t uploads = 0;              ///< 显式数据上传次数。
        uint64_t downloads = 0;            ///< 显式F32下载次数。
        uint64_t projects = 0;             ///< 常驻投影次数。
        uint64_t norms = 0;                ///< 常驻RMS次数。
        uint64_t binaries = 0;             ///< 常驻加法/乘法次数。
        uint64_t scales = 0;               ///< 常驻缩放次数。
        uint64_t zeros = 0;                ///< GPU正零构造次数。
        uint64_t ropes = 0;                ///< 分步F32半区RoPE次数；旧入口为零。
        uint64_t embeddings = 0;           ///< GPU嵌入行读取次数；旧入口为零。
        uint64_t attention_caches = 0;     ///< 当前代际成功创建的设备KV数。
        uint64_t attentions = 0;           ///< 完整GPU注意力及KV提交次数。
        uint64_t attention_snapshots = 0;  ///< 显式KV快照，不含在向量downloads内。
        uint64_t stable_silus = 0;         ///< 显式稳定GPU SiLU成功次数；旧模型入口为零。
        uint64_t routings = 0;             ///< 设备softmax/top-k成功次数。
        uint64_t routing_id_downloads = 0; ///< 设备专家编号回读次数，与F32向量downloads分开。
        uint64_t weight_scales = 0;        ///< 从常驻权重取值的缩放次数，不包含主机scalar缩放。
        uint64_t device_routings = 0;      ///< 编号保持常驻的路由次数，是routings的子集。
        uint64_t expert_projects = 0;      ///< 设备编号选择的专家投影次数，是projects的子集。
        uint64_t selections = 0;           ///< 设备词元argmax成功次数；每次回读8字节编号及状态。
        /** @brief 按值比较计数快照。 @param other 另一快照。 @return 各项是否相同。 */
        bool operator==(const MetalResidentCounters& other) const = default;
    };

} // namespace detail
} // namespace engine::gpu
