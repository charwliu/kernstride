/** @file
 * @brief 独立Decimal 500/800位一致的完整词表logprob冻结参考。
 */
#pragma once
#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <string_view>
namespace logprob_reference {
/** @brief 一组相同原始F32与完整期望F64。 */
struct Group {
    uint32_t bits;     ///< 原始F32位。
    std::size_t count; ///< 连续重复元素数。
    uint64_t expected; ///< 独立计算后最近偶数舍入的F64位。
};
/** @brief 独立词表及明确掩码策略。 */
struct Case {
    std::string_view name;         ///< 固定案例名。
    std::span<const Group> groups; ///< 覆盖完整词表的连续分组。
    std::span<const uint64_t> top; ///< 独立按分数及最小ID排序的最高候选。
    bool allow_masks;              ///< 是否明确允许负无穷。
};
/** @brief dominant-tail的完整分组参考。 */
inline constexpr std::array case_0{
    Group{0x00000000u, 1, 0xbc539792499b1a24ull},
    Group{0xc2200000u, 1, 0xc044000000000000ull},
};
/** @brief dominant-tail的独立最高候选ID。 */
inline constexpr std::array<uint64_t, 2> top_0{0, 1};
/** @brief dominant-tail-reversed的完整分组参考。 */
inline constexpr std::array case_1{
    Group{0xc2200000u, 1, 0xc044000000000000ull},
    Group{0x00000000u, 1, 0xbc539792499b1a24ull},
};
/** @brief dominant-tail-reversed的独立最高候选ID。 */
inline constexpr std::array<uint64_t, 2> top_1{1, 0};
/** @brief vocabulary-202048-tail的完整分组参考。 */
inline constexpr std::array case_2{
    Group{0x00000000u, 1, 0xbd6e337c14ed841eull},
    Group{0xc2200000u, 202047, 0xc044000000000079ull},
};
/** @brief vocabulary-202048-tail的独立最高候选ID。 */
inline constexpr std::array<uint64_t, 7> top_2{0, 1, 2, 3, 4, 5, 6};
/** @brief vocabulary-248320-tail的完整分组参考。 */
inline constexpr std::array case_3{
    Group{0x00000000u, 1, 0xbd728f0f2cd4cf19ull},
    Group{0xc2200000u, 248319, 0xc044000000000094ull},
};
/** @brief vocabulary-248320-tail的独立最高候选ID。 */
inline constexpr std::array<uint64_t, 7> top_3{0, 1, 2, 3, 4, 5, 6};
/** @brief vocabulary-248320-tail-reversed的完整分组参考。 */
inline constexpr std::array case_4{
    Group{0xc2200000u, 248319, 0xc044000000000094ull},
    Group{0x00000000u, 1, 0xbd728f0f2cd4cf19ull},
};
/** @brief vocabulary-248320-tail-reversed的独立最高候选ID。 */
inline constexpr std::array<uint64_t, 7> top_4{248319, 0, 1, 2, 3, 4, 5};
/** @brief uniform-202048的完整分组参考。 */
inline constexpr std::array case_5{
    Group{0x447a0000u, 202048, 0xc0286eb9b4a799ebull},
};
/** @brief uniform-202048的独立最高候选ID。 */
inline constexpr std::array<uint64_t, 7> top_5{0, 1, 2, 3, 4, 5, 6};
/** @brief uniform-248320的完整分组参考。 */
inline constexpr std::array case_6{
    Group{0x00000000u, 248320, 0xc028d84e72dd1839ull},
};
/** @brief uniform-248320的独立最高候选ID。 */
inline constexpr std::array<uint64_t, 7> top_6{0, 1, 2, 3, 4, 5, 6};
/** @brief equal-peaks-and-tail的完整分组参考。 */
inline constexpr std::array case_7{
    Group{0x00000000u, 2, 0xbfe62e42fefa3ed5ull},
    Group{0xc2200000u, 65535, 0xc04458b90bfbe8fbull},
};
/** @brief equal-peaks-and-tail的独立最高候选ID。 */
inline constexpr std::array<uint64_t, 7> top_7{0, 1, 2, 3, 4, 5, 6};
/** @brief mixed-scales的完整分组参考。 */
inline constexpr std::array case_8{
    Group{0xc3c80000u, 17, 0xc0790be61b174242ull},
    Group{0x00000000u, 1, 0xbfe7cc362e84843full},
    Group{0xc1a00000u, 10001, 0xc034be61b1742422ull},
    Group{0xbf800000u, 3, 0xbffbe61b1742421full},
    Group{0xc2200000u, 65537, 0xc0445f30d8ba1211ull},
};
/** @brief mixed-scales的独立最高候选ID。 */
inline constexpr std::array<uint64_t, 7> top_8{17, 10019, 10020, 10021, 18, 19, 20};
/** @brief near-unit-peaks的完整分组参考。 */
inline constexpr std::array case_9{
    Group{0x3f800000u, 1, 0xc0026bb1b94eeeb5ull},
    Group{0x3f800001u, 2, 0xc0026bb1a94eeeb5ull},
    Group{0x3f7fffffu, 7, 0xc0026bb1c14eeeb5ull},
};
/** @brief near-unit-peaks的独立最高候选ID。 */
inline constexpr std::array<uint64_t, 7> top_9{1, 2, 0, 3, 4, 5, 6};
/** @brief zero-and-f32-subnormal的完整分组参考。 */
inline constexpr std::array case_10{
    Group{0x00000000u, 1, 0xbff62e42fefa39efull},
    Group{0x80000000u, 1, 0xbff62e42fefa39efull},
    Group{0x00000001u, 1, 0xbff62e42fefa39efull},
    Group{0x80000001u, 1, 0xbff62e42fefa39efull},
};
/** @brief zero-and-f32-subnormal的独立最高候选ID。 */
inline constexpr std::array<uint64_t, 4> top_10{2, 0, 1, 3};
/** @brief f32-extremes的完整分组参考。 */
inline constexpr std::array case_11{
    Group{0x7f7fffffu, 1, 0x0000000000000000ull},
    Group{0xff7fffffu, 1, 0xc7ffffffe0000000ull},
    Group{0x00000000u, 1, 0xc7efffffe0000000ull},
};
/** @brief f32-extremes的独立最高候选ID。 */
inline constexpr std::array<uint64_t, 3> top_11{0, 2, 1};
/** @brief single的完整分组参考。 */
inline constexpr std::array case_12{
    Group{0x3f800000u, 1, 0x0000000000000000ull},
};
/** @brief single的独立最高候选ID。 */
inline constexpr std::array<uint64_t, 1> top_12{0};
/** @brief masked的完整分组参考。 */
inline constexpr std::array case_13{
    Group{0xff800000u, 3, 0xfff0000000000000ull},
    Group{0x00000000u, 1, 0xbcf39792499b1a18ull},
    Group{0xc2200000u, 1024, 0xc044000000000001ull},
};
/** @brief masked的独立最高候选ID。 */
inline constexpr std::array<uint64_t, 7> top_13{3, 4, 5, 6, 7, 8, 9};
/** @brief masked-equal-peaks的完整分组参考。 */
inline constexpr std::array case_14{
    Group{0xff800000u, 4, 0xfff0000000000000ull},
    Group{0x00000000u, 3, 0xbff9c041f7ed8d33ull},
    Group{0x80000000u, 2, 0xbff9c041f7ed8d33ull},
};
/** @brief masked-equal-peaks的独立最高候选ID。 */
inline constexpr std::array<uint64_t, 7> top_14{4, 5, 6, 7, 8, 0, 1};
/** @brief gap-80的完整分组参考。 */
inline constexpr std::array case_15{
    Group{0x00000000u, 1, 0xb8b7fd974d372e45ull},
    Group{0xc2a00000u, 1, 0xc054000000000000ull},
};
/** @brief gap-80的独立最高候选ID。 */
inline constexpr std::array<uint64_t, 2> top_15{0, 1};
/** @brief gap-100的完整分组参考。 */
inline constexpr std::array case_16{
    Group{0x00000000u, 1, 0xb6ea8c1f14e2af5dull},
    Group{0xc2c80000u, 1, 0xc059000000000000ull},
};
/** @brief gap-100的独立最高候选ID。 */
inline constexpr std::array<uint64_t, 2> top_16{0, 1};
/** @brief gap-700的完整分组参考。 */
inline constexpr std::array case_17{
    Group{0x00000000u, 1, 0x80d14f2b0fb9307full},
    Group{0xc42f0000u, 1, 0xc085e00000000000ull},
};
/** @brief gap-700的独立最高候选ID。 */
inline constexpr std::array<uint64_t, 2> top_17{0, 1};
/** @brief gap-740的完整分组参考。 */
inline constexpr std::array case_18{
    Group{0x00000000u, 1, 0x8000000000000055ull},
    Group{0xc4390000u, 1, 0xc087200000000000ull},
};
/** @brief gap-740的独立最高候选ID。 */
inline constexpr std::array<uint64_t, 2> top_18{0, 1};
/** @brief gap-744的完整分组参考。 */
inline constexpr std::array case_19{
    Group{0x00000000u, 1, 0x8000000000000002ull},
    Group{0xc43a0000u, 1, 0xc087400000000000ull},
};
/** @brief gap-744的独立最高候选ID。 */
inline constexpr std::array<uint64_t, 2> top_19{0, 1};
/** @brief gap-745的完整分组参考。 */
inline constexpr std::array case_20{
    Group{0x00000000u, 1, 0x8000000000000001ull},
    Group{0xc43a4000u, 1, 0xc087480000000000ull},
};
/** @brief gap-745的独立最高候选ID。 */
inline constexpr std::array<uint64_t, 2> top_20{0, 1};
/** @brief gap-746的完整分组参考。 */
inline constexpr std::array case_21{
    Group{0x00000000u, 1, 0x8000000000000000ull},
    Group{0xc43a8000u, 1, 0xc087500000000000ull},
};
/** @brief gap-746的独立最高候选ID。 */
inline constexpr std::array<uint64_t, 2> top_21{0, 1};
/** @brief gap-800的完整分组参考。 */
inline constexpr std::array case_22{
    Group{0x00000000u, 1, 0x8000000000000000ull},
    Group{0xc4480000u, 1, 0xc089000000000000ull},
};
/** @brief gap-800的独立最高候选ID。 */
inline constexpr std::array<uint64_t, 2> top_22{0, 1};
/** @brief 全部固定案例；每组的所有位置均验证。 */
inline constexpr std::array cases{
    Case{"dominant-tail", case_0, top_0, false},
    Case{"dominant-tail-reversed", case_1, top_1, false},
    Case{"vocabulary-202048-tail", case_2, top_2, false},
    Case{"vocabulary-248320-tail", case_3, top_3, false},
    Case{"vocabulary-248320-tail-reversed", case_4, top_4, false},
    Case{"uniform-202048", case_5, top_5, false},
    Case{"uniform-248320", case_6, top_6, false},
    Case{"equal-peaks-and-tail", case_7, top_7, false},
    Case{"mixed-scales", case_8, top_8, false},
    Case{"near-unit-peaks", case_9, top_9, false},
    Case{"zero-and-f32-subnormal", case_10, top_10, false},
    Case{"f32-extremes", case_11, top_11, false},
    Case{"single", case_12, top_12, false},
    Case{"masked", case_13, top_13, true},
    Case{"masked-equal-peaks", case_14, top_14, true},
    Case{"gap-80", case_15, top_15, false},
    Case{"gap-100", case_16, top_16, false},
    Case{"gap-700", case_17, top_17, false},
    Case{"gap-740", case_18, top_18, false},
    Case{"gap-744", case_19, top_19, false},
    Case{"gap-745", case_20, top_20, false},
    Case{"gap-746", case_21, top_21, false},
    Case{"gap-800", case_22, top_22, false},
};
} // namespace logprob_reference
