/** @file
 * @brief 显式数值判定的独立解析案例、边界、掩码、完整词表归一化和输入拒绝。
 */
#include <array>
#include <bit>
#include <cfenv>
#include <cmath>
#include <format>
#include <limits>
#include <numbers>
#include <print>

#include "kernstride/comparison.hpp"
#include "fixtures/logprob_reference.hpp"

namespace {
using namespace engine;
using namespace engine::validation;
/** @brief 检查一项契约。 @param value 条件。 @param message 失败原因。 */
void check(bool value, std::string_view message) {
    require(value, ErrorCode::numerical, message);
}
/** @brief 提取成功值。 @tparam T 返回类型。 @param value 实际结果。 @return 值。 */
template <class T>
T take(Result<T> value) {
    if (!value) {
        fail(value.error().code, value.error().message);
    }
    return std::move(*value);
}
/** @brief 断言具体拒绝类别。 @tparam T 返回类型。
 * @param value 实际结果。 @param code 指定类别。 */
template <class T>
void rejects(Result<T> value, ErrorCode code) {
    check(!value && value.error().code == code, "Expected specific comparison rejection");
}
/** @brief 以各自完整一维形状比较。 @param actual 实际。 @param reference 参考。
 * @param policy 指定判定。 @return 完整比较结果。 */
Result<Report> vectors(std::span<const float> actual, std::span<const float> reference, const Policy& policy = {}) {
    const std::array<uint64_t, 1> a{actual.size()}, r{reference.size()};
    constexpr std::array<std::string_view, 1> axes{"element"};
    return compare({actual, a, axes}, {reference, r, axes}, policy);
}
/** @brief 默认缺门限与严格位比较；正负零和非正规位不会被数值相等掩盖。 */
void bits_and_missing() {
    constexpr std::array reference{1.f, 2.f};
    constexpr std::array actual{1.f, 4.f};
    const auto unknown = take(vectors(actual, reference));
    check(unknown.status == Status::unverified && !unknown.first_failure && unknown.failed_elements == 0,
          "Missing threshold is unverified");
    check(unknown.elements == 2 && unknown.finite_pairs == 2 && unknown.maximum_absolute_error == 2 &&
              unknown.maximum_absolute_index == 1 && unknown.maximum_relative_error == 1 &&
              std::abs(*unknown.rmse - std::numbers::sqrt2) < 1e-14,
          "Independent complete diagnostics");
    constexpr Policy exact{Threshold{}, Infinity::reject};
    constexpr std::array zero{-0.f, std::numeric_limits<float>::denorm_min()};
    constexpr std::array positive{0.f, std::numeric_limits<float>::denorm_min()};
    const auto report = take(vectors(zero, positive, exact));
    check(report.status == Status::failed && report.failed_elements == 1 && report.first_bit_difference == 0 &&
              report.first_failure->index == 0 && report.first_failure->reason == Reason::bits &&
              report.maximum_absolute_error == 0 && report.rmse == 0,
          "Signed zero bit difference despite zero error");
    check(take(vectors(reference, reference, exact)).status == Status::passed, "Exact finite complete equality");
}
/** @brief 显式逐元素边界、RMSE不能代替门限、零参考及门限溢出。 */
void tolerance() {
    constexpr Policy policy{Threshold{Mode::absolute_relative, .5, .125}, Infinity::reject};
    check(take(vectors(std::array{5.f}, std::array{4.f}, policy)).status == Status::passed,
          "Exact absolute plus relative boundary");
    const auto outside = take(vectors(std::array{std::nextafter(5.f, 6.f)}, std::array{4.f}, policy));
    check(outside.status == Status::failed && outside.first_failure->reason == Reason::tolerance,
          "First representable value outside boundary");
    constexpr Policy absolute{Threshold{Mode::absolute_relative, .6, 0}, Infinity::reject};
    const auto rmse = take(vectors(std::array{0.f, 0.f, 0.f, 1.f}, std::array{0.f, 0.f, 0.f, 0.f}, absolute));
    check(rmse.rmse == .5 && rmse.status == Status::failed && rmse.failed_elements == 1 &&
              rmse.first_failure->index == 3,
          "RMSE below threshold cannot hide failing element");
    const auto guarded = take(vectors(std::array{std::numeric_limits<float>::min()}, std::array{0.f}));
    check(guarded.maximum_relative_error == 1, "Zero reference denominator is explicitly protected");
    constexpr auto huge = std::numeric_limits<float>::max();
    const auto large = take(vectors(std::array{huge}, std::array{-huge}));
    check(large.maximum_absolute_error == 2 * static_cast<double>(huge) && std::isfinite(*large.rmse),
          "Extreme F32 errors stay F64 finite");
    rejects(vectors(std::array{2.f},
                    std::array{2.f},
                    {Threshold{Mode::absolute_relative, 0, std::numeric_limits<double>::max()}, Infinity::reject}),
            ErrorCode::overflow);
}
/** @brief NaN不能按位通过，无穷掩码须显式允许且位置/符号一致。 */
void nonfinite() {
    constexpr auto inf = std::numeric_limits<float>::infinity();
    constexpr auto nan = std::bit_cast<float>(uint32_t{0x7fc12345});
    constexpr Policy exact{Threshold{}, Infinity::reject};
    constexpr std::array bad{nan, inf, -inf};
    const auto rejected = take(vectors(bad, bad, exact));
    check(rejected.status == Status::failed && rejected.failed_elements == 3 && rejected.actual_nan == 1 &&
              rejected.reference_nan == 1 && rejected.actual_infinity == 2 && rejected.reference_infinity == 2 &&
              rejected.finite_pairs == 0 && !rejected.rmse && !rejected.maximum_absolute_error &&
              !rejected.first_bit_difference && rejected.first_failure->reason == Reason::nonfinite,
          "Identical nonfinite bits never silently pass");
    constexpr Policy masks{Threshold{}, Infinity::matching_masks};
    const auto matching = take(vectors(std::array{inf, -inf}, std::array{inf, -inf}, masks));
    check(matching.status == Status::passed && matching.finite_pairs == 0 && !matching.maximum_absolute_index,
          "Only explicitly matching masks pass");
    check(take(vectors(std::array{inf, 0.f}, std::array{0.f, inf}, masks)).failed_elements == 2,
          "Mask position differs");
    check(take(vectors(std::array{inf}, std::array{-inf}, masks)).status == Status::failed, "Mask sign differs");
    check(take(vectors(std::array{nan}, std::array{nan}, masks)).status == Status::failed,
          "NaN is not an infinity mask");
    const auto pending = take(vectors(bad, bad));
    check(pending.status == Status::unverified && pending.actual_nan == 1 && pending.actual_infinity == 2,
          "Missing threshold retains invalid-value diagnostics without claiming pass");
}
/** @brief 形状、完整数据、轴名称、标量、溢出和显式策略类型。 */
void structure() {
    constexpr std::array data{1.f, 2.f, 3.f, 4.f};
    constexpr std::array<uint64_t, 2> shape{2, 2};
    constexpr std::array<std::string_view, 2> axes{"head", "dimension"}, reversed{"dimension", "head"},
        repeated{"head", "head"};
    rejects(compare({data, shape, axes}, {data, shape, reversed}), ErrorCode::invalid_argument);
    rejects(compare({data, shape, repeated}, {data, shape, axes}), ErrorCode::invalid_argument);
    constexpr std::array<uint64_t, 2> wrong{1, 4}, overflow{UINT64_MAX, 2}, empty{0, 4};
    rejects(compare({data, wrong, axes}, {data, shape, axes}), ErrorCode::invalid_argument);
    rejects(compare({data, overflow, axes}, {data, shape, axes}), ErrorCode::overflow);
    rejects(compare({data, empty, axes}, {data, shape, axes}), ErrorCode::invalid_argument);
    rejects(compare({data, shape, {}}, {data, shape, axes}), ErrorCode::invalid_argument);
    rejects(vectors({}, {}), ErrorCode::invalid_argument);
    check(take(compare({std::span(data).first(1), {}, {}}, {std::span(data).first(1), {}, {}}, {Threshold{}})).status ==
              Status::passed,
          "Rank zero is exactly one scalar");
    for (const auto value : {-1., std::numeric_limits<double>::infinity(), std::numeric_limits<double>::quiet_NaN()}) {
        rejects(vectors(data, data, {Threshold{Mode::absolute_relative, value, 0}}), ErrorCode::invalid_argument);
        rejects(vectors(data, data, {Threshold{Mode::absolute_relative, 0, value}}), ErrorCode::invalid_argument);
    }
    rejects(vectors(data, data, {Threshold{Mode::bitwise, 1, 0}}), ErrorCode::invalid_argument);
    rejects(vectors(data, data, {Threshold{static_cast<Mode>(9), 0, 0}}), ErrorCode::invalid_argument);
    rejects(vectors(data, data, {Threshold{}, static_cast<Infinity>(9)}), ErrorCode::invalid_argument);
}

/** @brief 独立均匀分布、极端范围、掩码以及按完整词表归一化的候选统计。 */
void vocabulary() {
    const auto uniform = take(log_softmax(std::array{1000.f, 1000.f}));
    check(std::abs(uniform[0] + std::numbers::ln2) < 1e-15 && uniform[0] == uniform[1],
          "Uniform logprob is minus log2");
    constexpr auto huge = std::numeric_limits<float>::max();
    const auto extreme = take(log_softmax(std::array{huge, -huge}));
    check(extreme[0] == 0 && extreme[1] == -2 * static_cast<double>(huge) && std::isfinite(extreme[1]),
          "Stable logprob does not log an underflow exponential");
    const auto top = take(top_candidates(std::array{0.f, -0.f, 0.f, 0.f}, 2));
    check(top.size() == 2 && top[0].token == 0 && top[1].token == 1 &&
              std::abs(top[0].logprob + 2 * std::numbers::ln2) < 1e-15,
          "Top tie uses minimum ID and complete four-entry normalization");
    constexpr auto inf = std::numeric_limits<float>::infinity();
    const auto masked = take(log_softmax(std::array{-inf, 0.f, 0.f}, true));
    check(masked[0] == -std::numeric_limits<double>::infinity() && std::abs(masked[1] + std::numbers::ln2) < 1e-15,
          "Negative infinity mask preserves complete active normalization");
    rejects(log_softmax({}), ErrorCode::invalid_argument);
    rejects(log_softmax(std::array{-inf, -inf}, true), ErrorCode::numerical);
    rejects(log_softmax(std::array{-inf, 0.f}), ErrorCode::numerical);
    rejects(log_softmax(std::array{inf, 0.f}, true), ErrorCode::numerical);
    rejects(log_softmax(std::array{std::numeric_limits<float>::quiet_NaN(), 0.f}, true), ErrorCode::numerical);
    rejects(top_candidates(std::array{0.f}, 0), ErrorCode::invalid_argument);
    rejects(top_candidates(std::array{0.f}, 2), ErrorCode::invalid_argument);
}

/** @brief 与独立高精度舍入参考比较，近零负logprob不可被零掩盖。
 * @param actual 实际F64。 @param bits 冻结期望位。 @param name 案例名。 @param index 原词元ID。 */
void probability(double actual, uint64_t bits, std::string_view name, size_t index) {
    const auto expected = std::bit_cast<double>(bits);
    if (actual == expected) {
        return;
    }
    const auto actual_bits = std::bit_cast<uint64_t>(actual);
    const auto distance = actual_bits > bits ? actual_bits - bits : bits - actual_bits;
    check(std::isfinite(actual) && std::isfinite(expected) && actual < 0 && expected < 0 && distance <= 8,
          std::format("Independent logprob {} token {}: actual {:a}, expected {:a}, ULP {}",
                      name,
                      index,
                      actual,
                      expected,
                      distance));
}

/** @brief 用独立Decimal 500/800位一致参考逐项核对大词表、微小尾质量和全部最高候选。 */
void independent_vocabulary() {
    size_t checked = 0;
    for (const auto& reference : logprob_reference::cases) {
        std::vector<float> input;
        for (const auto& group : reference.groups) {
            input.insert(input.end(), group.count, std::bit_cast<float>(group.bits));
        }
        const auto actual = take(log_softmax(input, reference.allow_masks));
        check(actual.size() == input.size(), "Independent full-vocabulary result shape");
        size_t index = 0;
        for (const auto& group : reference.groups) {
            for (size_t i = 0; i < group.count; ++i, ++index) {
                probability(actual[index], group.expected, reference.name, index);
                ++checked;
            }
        }
        const auto top = take(top_candidates(input, reference.top.size(), reference.allow_masks));
        for (size_t i = 0; i < top.size(); ++i) {
            check(top[i].token == reference.top[i] &&
                      std::bit_cast<uint32_t>(top[i].logit) == std::bit_cast<uint32_t>(input[reference.top[i]]),
                  "Independent candidate order and original F32 bits");
            size_t offset = 0;
            for (const auto& group : reference.groups) {
                if (top[i].token < offset + group.count) {
                    probability(top[i].logprob, group.expected, reference.name, top[i].token);
                    break;
                }
                offset += group.count;
            }
        }
    }
    std::println("independent Decimal logprob: {} cases, {} complete values", logprob_reference::cases.size(), checked);
}

/** @brief 非默认舍入配置拒绝，测试结束恢复调用者模式。 */
void rounding() {
    const auto saved = std::fegetround();
    /** @brief 恢复测试前舍入模式。 */
    struct Restore {
        int mode; ///< 原模式。
        /** @brief 无抛出恢复。 */
        ~Restore() {
            std::fesetround(mode);
        }
    } restore{saved};
    check(std::fesetround(FE_DOWNWARD) == 0, "Set test rounding mode");
    rejects(vectors(std::array{1.f}, std::array{1.f}), ErrorCode::unsupported);
    rejects(log_softmax(std::array{0.f}), ErrorCode::unsupported);
}
} // namespace

/** @brief 运行不访问模型或GPU的独立判定案例。 @return 全部符合契约0，否则1。 */
int main() {
    try {
        bits_and_missing();
        tolerance();
        nonfinite();
        structure();
        vocabulary();
        independent_vocabulary();
        rounding();
        std::println("comparison: explicit gates, shapes, masks, stable full-vocabulary logprob passed");
        return 0;
    }
    catch (const std::exception& error) {
        std::println(stderr, "{}", error.what());
        return 1;
    }
}
