/**
 * @file
 * @brief Qwen GDN 会话可见的非线性配置。
 */
#pragma once

namespace engine::gpu {

enum class MetalGdnMath {
    stable,       ///< 原 GPU 稳定公式。
    arm_reference ///< 固定系统标量表和 ARM 向量公式。
};

} // namespace engine::gpu
