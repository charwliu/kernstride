/** @file
 * @brief 小形状Qwen GPU MoE完整阶段、符号零、活动累计与故障契约验证。 */
#include "../../src/metal/tensor_dispatch_internal.hpp"
#include "qwen_moe_fixture.hpp"

namespace {
/** @brief 完整阶段捕获和普通/诊断/故障后的精确计数。 @param library 库。 @param folder 新采集目录。 */
void arithmetic(const std::filesystem::path& library, const std::filesystem::path& folder) {
    auto gpu = take(gpu::MetalMatvec::create(library));
    check(gpu.has_packed_ieee_kernel() && gpu.has_qwen_moe_kernels() &&
              gpu.qwen_moe_math_profile() == gpu::metal_qwen_moe_math_profile,
          "MoE capability/profile");
    if (!folder.empty()) {
        check(!std::filesystem::exists(folder) && std::filesystem::create_directory(folder), "MoE capture must be new");
    }
    const auto cases = fixtures();
    json::Value::Array descriptions;
    const std::vector<std::string> order{"ffn_moe_logits",
                                         "ffn_moe_probs",
                                         "ffn_moe_weights_norm",
                                         "ffn_moe_topk",
                                         "ffn_moe_gate",
                                         "ffn_moe_up",
                                         "ffn_moe_swiglu",
                                         "ffn_moe_down",
                                         "ffn_moe_out",
                                         "ffn_shexp",
                                         "shared_expert_gate",
                                         "shared_expert_gate_sigmoid",
                                         "ffn_shexp_gated"};
    size_t index = 0;
    for (const auto& f : cases) {
        const auto expected = reference(f);
        auto u = upload(gpu, f);
        const auto base = gpu.resident_bytes();
        const auto& s = f.shape;
        std::map<std::string, std::vector<float>> observed;
        std::vector<float> captured_output;
        std::vector<std::string> seen;
        gpu::MetalQwenMoeActivity activity{7, 11};
        {
            auto plain = take(gpu.qwen_moe_block(u.input, parameters(u.matrices), s, {}, &activity));
            check(plain.projections == 3 * s.selected + 5 && plain.observer_downloads == 0 &&
                      activity.projections == 7 + plain.projections && activity.observer_downloads == 11,
                  "MoE ordinary activity");
            check(plain.experts == expected.ids, "MoE ordinary IDs");
            exact(take(gpu.download(plain.value)), expected.output, "MoE ordinary output");
            check(gpu.resident_bytes() == base + 4 * s.hidden, "MoE ordinary retained bytes");
        }
        check(gpu.resident_bytes() == base, "MoE ordinary release");
        {
            gpu::MetalQwenMoeActivity device_activity{17, 29};
            auto device = take(gpu.qwen_moe_block_device(u.input, parameters(u.matrices), s, &device_activity));
            check(device.projections == 3 * s.selected + 5 && device_activity.projections == 17 + device.projections &&
                      device_activity.observer_downloads == 29,
                  "Device MoE projection/observer activity");
            check(device.experts.valid() && device.experts.size() == s.selected &&
                      device.experts.expert_count() == s.experts,
                  "Device MoE opaque indices metadata");
            check(take(gpu.download(device.experts)) == expected.ids, "Device MoE explicit diagnostic IDs");
            exact(take(gpu.download(device.value)), expected.output, "Device MoE full output");
            check(gpu.resident_bytes() == base + 4 * (s.hidden + s.selected), "Device MoE index/output budget");
        }
        check(gpu.resident_bytes() == base && !gpu.failed(), "Device MoE complete release");
        {
            const auto observer = [&](std::string_view stage, std::span<const float> values) {
                seen.emplace_back(stage);
                observed[std::string(stage)] = {values.begin(), values.end()};
                exact(values, expected.stages.at(std::string(stage)), stage);
            };
            auto result = take(gpu.qwen_moe_block(u.input, parameters(u.matrices), s, observer));
            check(result.experts == expected.ids && result.projections == 3 * s.selected + 5 &&
                      result.observer_downloads == 4 * s.selected + 8,
                  "MoE observed counts");
            check(seen == order && observed.size() == 13, "MoE exact observer order");
            captured_output = take(gpu.download(result.value));
            exact(captured_output, expected.output, "MoE observed output");
        }
        for (const std::string fault : {"ffn_moe_logits", "ffn_moe_topk", "ffn_moe_gate", "ffn_shexp_gated"}) {
            gpu::MetalQwenMoeActivity a{19, 23};
            const auto observer = [&](std::string_view stage, std::span<const float>) {
                if (stage == fault) {
                    fail(ErrorCode::io, "observer sentinel");
                }
            };
            auto result = gpu.qwen_moe_block(u.input, parameters(u.matrices), s, observer, &a);
            rejected(std::move(result), ErrorCode::io);
            const uint64_t projects = fault == "ffn_moe_logits" || fault == "ffn_moe_topk" ? 1
                                      : fault == "ffn_moe_gate"                            ? 1 + 3 * s.selected
                                                                                           : 3 * s.selected + 5;
            const uint64_t downloads = fault == "ffn_moe_logits" ? 1
                                       : fault == "ffn_moe_topk" ? 3
                                       : fault == "ffn_moe_gate" ? 3 + 4 * s.selected
                                                                 : 4 * s.selected + 8;
            check(a.projections == 19 + projects && a.observer_downloads == 23 + downloads && !gpu.failed() &&
                      gpu.resident_bytes() == base,
                  "MoE observer failure actual activity/release");
        }
        exact(take(gpu.download(u.input)), f.input, "MoE input preserved");
        if (!folder.empty()) {
            const auto dir = folder / std::format("case-{}", index);
            check(std::filesystem::create_directory(dir), "MoE case directory");
            save(dir / "input.f32", std::as_bytes(std::span(f.input)));
            save(dir / "output.f32", std::as_bytes(std::span(captured_output)));
            for (const auto& [name, v] : observed) {
                save(dir / (name + ".f32"), std::as_bytes(std::span(v)));
            }
            for (size_t i = 0; i < 8; ++i) {
                save(dir / std::format("weight-{}.bin", i), f.weights[i].bytes);
            }
            json::Value::Array types;
            for (const auto& w : f.weights) {
                types.emplace_back(json::number(static_cast<uint64_t>(w.type)));
            }
            descriptions.emplace_back(
                json::Value::Object{{"index", json::number(static_cast<uint64_t>(index))},
                                    {"label", json::Value(f.label)},
                                    {"hidden", json::number(static_cast<uint64_t>(s.hidden))},
                                    {"expert_hidden", json::number(static_cast<uint64_t>(s.expert_hidden))},
                                    {"shared_hidden", json::number(static_cast<uint64_t>(s.shared_hidden))},
                                    {"experts", json::number(static_cast<uint64_t>(s.experts))},
                                    {"selected", json::number(static_cast<uint64_t>(s.selected))},
                                    {"types", json::Value(types)}});
        }
        std::println("PASS MoE {} projections={} observer_downloads={} initial_plus_zero={}",
                     f.label,
                     3 * s.selected + 5,
                     4 * s.selected + 8,
                     f.zero_discriminator);
        ++index;
    }
    if (!folder.empty()) {
        std::ofstream out(folder / "manifest.json");
        out.exceptions(std::ios::badbit | std::ios::failbit);
        out << json::dump(json::Value(
                   json::Value::Object{{"schema", json::Value("qwen-moe-component-v1")},
                                       {"profile", json::Value(std::string(gpu::metal_qwen_moe_math_profile))},
                                       {"cases", json::Value(descriptions)},
                                       {"whole_model_acceptance", json::Value(false)}}))
            << '\n';
        out.close();
    }
}
/** @brief 常驻U32索引的形状、移动、上下文和精确预算边界。
 * @param library 本次离线库。
 */
void device_controls(const std::filesystem::path& library) {
    auto gpu = take(gpu::MetalMatvec::create(library)), other = take(gpu::MetalMatvec::create(library));
    check(gpu.has_device_expert_kernels(), "Device expert kernel capability");
    const std::array scores{7.0f, 1.0f, 6.0f, 3.0f, 4.0f};
    auto logits = take(gpu.upload_vector(scores));
    auto routing = take(gpu.route_device(logits, gpu::detail::qwen_arm_routing(3)));
    check(take(gpu.download(routing.experts)) == std::vector<uint32_t>{0, 2, 4}, "Device route distinct ordering");
    const auto f = fixtures().front();
    auto u = upload(gpu, f);
    const auto base = gpu.resident_bytes();
    for (uint32_t k = 0; k < 3; ++k) {
        const std::array<uint32_t, 3> ids{0, 2, 4};
        auto actual =
            take(gpu.project_packed_expert_gpu(u.matrices[1], u.input, routing.experts, k, f.shape.expert_hidden));
        auto expected = take(gpu.project_packed_gpu(
            u.matrices[1], u.input, {uint64_t(ids[k]) * f.shape.expert_hidden, f.shape.expert_hidden}));
        exact(take(gpu.download(actual)), take(gpu.download(expected)), "Indirect packed row selection");
    }
    check(gpu.resident_bytes() == base, "Indirect workspace released");
    auto foreign_logits = take(other.upload_vector(scores));
    auto foreign = take(other.route_device(foreign_logits, gpu::detail::qwen_arm_routing(3)));
    gpu::MetalExpertIndices empty;
    rejected(gpu.download(empty), ErrorCode::invalid_argument);
    rejected(gpu.download(foreign.experts), ErrorCode::invalid_argument);
    rejected(gpu.project_packed_expert_gpu(u.matrices[1], u.input, empty, 0, f.shape.expert_hidden),
             ErrorCode::invalid_argument);
    rejected(gpu.project_packed_expert_gpu(u.matrices[1], u.input, foreign.experts, 0, f.shape.expert_hidden),
             ErrorCode::invalid_argument);
    rejected(gpu.project_packed_expert_gpu(u.matrices[1], u.input, routing.experts, 3, f.shape.expert_hidden),
             ErrorCode::invalid_argument);
    rejected(gpu.project_packed_expert_gpu(u.matrices[1], u.input, routing.experts, 0, 0), ErrorCode::invalid_argument);
    rejected(gpu.project_packed_expert_gpu(u.matrices[1], u.input, routing.experts, 0, 1), ErrorCode::invalid_argument);
    auto moved = std::move(routing.experts);
    check(moved.valid() && moved.size() == 3 && moved.expert_count() == 5 && !routing.experts.valid() &&
              routing.experts.size() == 0 && routing.experts.expert_count() == 0,
          "Device indices move ownership");
    rejected(gpu.download(routing.experts), ErrorCode::invalid_argument);
    check(gpu.resident_bytes() == base && !gpu.failed(), "Device refusal preserves context/budget");
    for (uint32_t experts : {1u, 256u}) {
        auto x = take(gpu.upload_vector(std::vector<float>(experts, 0.0f)));
        auto r = take(gpu.route_device(x, gpu::detail::qwen_arm_routing(experts)));
        auto ids = take(gpu.download(r.experts));
        std::ranges::sort(ids);
        for (uint32_t i = 0; i < experts; ++i) {
            check(ids[i] == i, "Device full top-k unique coverage");
        }
    }
    // 输入20B，概率20B，权重12B，索引12B，临时状态4B：总峰值精确68B。
    for (uint64_t budget : {67u, 68u}) {
        auto limited = take(gpu::MetalMatvec::create(library, budget));
        auto input = take(limited.upload_vector(scores));
        auto result = limited.route_device(input, gpu::detail::qwen_arm_routing(3));
        if (budget == 67) {
            rejected(std::move(result), ErrorCode::resource_limit);
        } else {
            check(bool(result) && limited.resident_bytes() == 64, "Device route exact peak budget");
        }
        result = std::unexpected(Error{ErrorCode::invalid_argument, "release test result"});
        check(!limited.failed() && limited.resident_bytes() == 20, "Device route budget refund");
    }
    std::println("PASS device expert routing/move/cross-context/indirect/budget controls");
}
/** @brief 输入/形状/八权重预检、预算和旧库拒绝。 @param library 库。 @param old 旧库。 */
void controls(const std::filesystem::path& library, const std::filesystem::path& old) {
    const auto f = fixtures().front();
    auto gpu = take(gpu::MetalMatvec::create(library)), other = take(gpu::MetalMatvec::create(library));
    auto u = upload(gpu, f), foreign = upload(other, f);
    const auto base = gpu.resident_bytes();
    const auto refusal = [&](const gpu::MetalVector& input,
                             const gpu::MetalQwenMoeParameters& p,
                             gpu::MetalQwenMoeShape s,
                             ErrorCode code) {
        gpu::MetalQwenMoeActivity a;
        uint32_t calls = 0;
        auto r = gpu.qwen_moe_block(input, p, s, [&](std::string_view, std::span<const float>) { ++calls; }, &a);
        rejected(std::move(r), code);
        check(!a.projections && !a.observer_downloads && !calls && !gpu.failed() && gpu.resident_bytes() == base,
              "MoE preflight activity/state");
        gpu::MetalQwenMoeActivity device_activity{3, 5};
        rejected(gpu.qwen_moe_block_device(input, p, s, &device_activity), code);
        check(device_activity.projections == 3 && device_activity.observer_downloads == 5 && !gpu.failed() &&
                  gpu.resident_bytes() == base,
              "Device MoE all-eight preflight activity/state");
    };
    gpu::MetalVector empty;
    refusal(empty, parameters(u.matrices), f.shape, ErrorCode::invalid_argument);
    refusal(foreign.input, parameters(u.matrices), f.shape, ErrorCode::invalid_argument);
    for (uint32_t which = 0; which < 5; ++which) {
        auto s = f.shape;
        if (which == 0) {
            s.hidden = 0;
        }
        if (which == 1) {
            s.expert_hidden = 0;
        }
        if (which == 2) {
            s.shared_hidden = 0;
        }
        if (which == 3) {
            s.experts = 257;
        }
        if (which == 4) {
            s.selected = 0;
        }
        refusal(u.input, parameters(u.matrices), s, ErrorCode::invalid_argument);
    }
    for (size_t i = 0; i < 8; ++i) {
        std::array<const gpu::MetalMatrix*, 8> m;
        for (size_t j = 0; j < 8; ++j) {
            m[j] = j == i ? &foreign.matrices[j] : &u.matrices[j];
        }
        refusal(
            u.input, {*m[0], *m[1], *m[2], *m[3], *m[4], *m[5], *m[6], *m[7]}, f.shape, ErrorCode::invalid_argument);
    }
    check(std::fesetround(FE_UPWARD) == 0, "MoE set rounding");
    auto bad_round = gpu.qwen_moe_block(u.input, parameters(u.matrices), f.shape);
    auto bad_device_round = gpu.qwen_moe_block_device(u.input, parameters(u.matrices), f.shape);
    check(std::fesetround(FE_TONEAREST) == 0, "MoE restore rounding");
    rejected(std::move(bad_round), ErrorCode::unsupported);
    rejected(std::move(bad_device_round), ErrorCode::unsupported);
    auto tight = take(gpu::MetalMatvec::create(library, base));
    auto t = upload(tight, f);
    gpu::MetalQwenMoeActivity a;
    rejected(tight.qwen_moe_block(t.input, parameters(t.matrices), f.shape, {}, &a), ErrorCode::resource_limit);
    check(!a.projections && !a.observer_downloads && !tight.failed() && tight.resident_bytes() == base,
          "MoE first workspace refusal");
    rejected(tight.qwen_moe_block_device(t.input, parameters(t.matrices), f.shape, &a), ErrorCode::resource_limit);
    check(!a.projections && !a.observer_downloads && !tight.failed() && tight.resident_bytes() == base,
          "Device MoE first workspace refusal");
    if (!old.empty()) {
        auto legacy = take(gpu::MetalMatvec::create(old));
        auto l = upload(legacy, f);
        check(!legacy.has_qwen_moe_kernels() && legacy.qwen_moe_math_profile().empty(), "MoE legacy capability");
        const auto legacy_base = legacy.resident_bytes();
        gpu::MetalQwenMoeActivity legacy_activity{13, 17};
        uint32_t legacy_observers = 0;
        rejected(legacy.qwen_moe_block(
                     l.input,
                     parameters(l.matrices),
                     f.shape,
                     [&](std::string_view, std::span<const float>) { ++legacy_observers; },
                     &legacy_activity),
                 ErrorCode::unsupported);
        check(!legacy.failed() && legacy.resident_bytes() == legacy_base && legacy_activity.projections == 13 &&
                  legacy_activity.observer_downloads == 17 && !legacy_observers,
              "MoE legacy preflight activity/charges");
        check(!legacy.has_packed_ieee_kernel(), "MoE legacy library lacks strict packed-v2");
        if (legacy.has_qwen_routing_kernel()) {
            check(legacy.has_packed_kernel(), "Old route library retains packed-v1");
            auto routing = take(legacy.route(l.input, gpu::detail::qwen_arm_routing(1)));
            check(routing.experts.size() == 1, "Old route library still executes Qwen route");
            std::println(
                "PASS old route library has Qwen route/packed-v1 but lacks packed-v2; MoE rejected before activity");
        }
    }
    std::println("PASS MoE input/shape/all-eight-ownership/FE/budget/old capability legacy_checked={}", !old.empty());
}
/** @brief 波次仍按原消费顺序接受数值错误，晚专家失败不能掩盖更早的SwiGLU错误。
 * @param library 新库可执行波次，旧库保留相同的逐项合同。 */
void wave_error_controls(const std::filesystem::path& library) {
    {
        auto f = fixtures().front();
        std::ranges::fill(f.input, 1e10f);
        std::ranges::fill(f.weights[0].bytes, std::byte{0});
        auto device = take(gpu::MetalMatvec::create(library));
        auto u = upload(device, f);
        const auto resident = device.resident_bytes();
        gpu::MetalQwenMoeActivity activity{19, 23};
        auto result = device.qwen_moe_block_device(u.input, parameters(u.matrices), f.shape, &activity);
        check(!result && result.error().code == ErrorCode::numerical &&
                  result.error().message == "GPU Q8 activation scale or code rejected" && !device.failed() &&
                  activity.projections == 20 && activity.observer_downloads == 23 &&
                  device.resident_bytes() == resident,
              "Wave common Q8 input rejection preserves context/count/resource contract");
    }
    for (bool earlier_product : {false, true}) {
        auto f = fixtures()[2];
        std::ranges::fill(f.input, 1e35f);
        for (auto& weight : f.weights) {
            std::ranges::fill(weight.bytes, std::byte{0});
        }
        const auto selected = take(moe::route(std::vector<float>(f.shape.experts, 0.0f),
                                              f.shape.selected,
                                              moe::RoutingMath::arm_vector,
                                              moe::WeightPolicy::normalized_selected,
                                              moe::ExpertOrder::llvm23_reference_argsort));
        const auto fill_row = [&](uint32_t matrix, uint32_t id, uint16_t scale) {
            auto& data = f.weights[matrix].bytes;
            const size_t at = uint64_t(id) * f.shape.expert_hidden * 144;
            half(data, at, scale);
            for (uint32_t group = 0; group < 4; ++group) {
                data[at + 4 + group] = std::byte{1};
                data[at + 12 + group] = std::byte{1};
            }
            for (size_t i = 16; i < 144; ++i) {
                data[at + i] = std::byte{0x11};
            }
        };
        fill_row(1, selected.experts[1], 0x7bff);
        if (earlier_product) {
            fill_row(1, selected.experts[0], 1);
            fill_row(2, selected.experts[0], 1);
        }
        auto device = take(gpu::MetalMatvec::create(library));
        auto u = upload(device, f);
        const auto resident = device.resident_bytes();
        gpu::MetalQwenMoeActivity activity{19, 23};
        const auto result = device.qwen_moe_block_device(u.input, parameters(u.matrices), f.shape, &activity);
        check(!result && result.error().code == ErrorCode::numerical && device.failed() &&
                  activity.projections == 19 + (earlier_product ? 3u : 4u) && activity.observer_downloads == 23 &&
                  device.resident_bytes() == resident,
              "Wave failure preserves exact accepted projection prefix and resource release");
        check(result.error().message == (earlier_product ? "Metal pointwise nonfinite arithmetic/output"
                                                         : "Metal indirect expert result/index invalid"),
              "Wave late expert error must not replace earlier product root error");
    }
    std::println("PASS expert wave input refusal and ordered root error/activity/resource controls");
}
} // namespace
/** @brief 执行组件。 @param argc 参数数。 @param argv LIB [NEW_CAPTURE [OLD_LIB]]。 @return 成功0。 */
int main(int argc, char** argv) {
    try {
        check(argc >= 2 && argc <= 4, "Expected LIB [NEW_CAPTURE [OLD_LIB]]");
        arithmetic(argv[1], argc >= 3 ? std::filesystem::path(argv[2]) : std::filesystem::path{});
        controls(argv[1], argc >= 4 ? std::filesystem::path(argv[3]) : std::filesystem::path{});
        device_controls(argv[1]);
        wave_error_controls(argv[1]);
        test::gpu_runtime_identity(KS_EXPECTED_LLVM_ROOT);
        return 0;
    }
    catch (const std::exception& e) {
        std::println(stderr, "{}", e.what());
        return 1;
    }
}
