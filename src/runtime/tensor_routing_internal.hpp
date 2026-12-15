/**
 * @file
 * @brief 张量图与常驻 MoE 共用的路由几何和权重策略。
 */
#pragma once

#include "kernstride/tensor.hpp"

namespace engine::tensor::detail {

inline void
validate_routing(uint64_t experts, Routing routing, std::string_view shape_error, std::string_view policy_error) {
    require(routing.top_k > 0 && routing.top_k <= experts && experts <= 256, ErrorCode::invalid_argument, shape_error);
    require(routing.weights == moe::WeightPolicy::original_probability ||
                routing.weights == moe::WeightPolicy::normalized_selected,
            ErrorCode::invalid_argument,
            policy_error);
    switch (routing.profile) {
    case RoutingProfile::stable_bits:
        return;
    case RoutingProfile::qwen_reference:
        require(experts == 256 && routing.top_k == 8, ErrorCode::invalid_argument, shape_error);
        [[fallthrough]];
    case RoutingProfile::qwen_arm_vector:
        require(routing.weights == moe::WeightPolicy::normalized_selected, ErrorCode::invalid_argument, policy_error);
        return;
    }
    fail(ErrorCode::invalid_argument, "Unknown tensor routing profile");
}

constexpr uint32_t routing_policy_word(Routing routing) noexcept {
    return routing.profile == RoutingProfile::stable_bits && routing.weights == moe::WeightPolicy::normalized_selected;
}

} // namespace engine::tensor::detail
