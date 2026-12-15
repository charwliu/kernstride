/** @file
 * @brief 模型无关夹具与独立原生Q5_K参考的Boost.UT测试；不访问SDK。 */
#include <boost/ut.hpp>
#include <cfenv>
#include "fixtures.hpp"
using namespace boost::ut;
using namespace pipeline_test;
namespace {
/** @brief 只读CPU合同；不是候选GPU通过证据。 */
suite fixture_tests = [] {
    "nearest-even-and-native-subnormal-contract"_test = [] {
        expect(eq(std::fegetround(), FE_TONEAREST));
        volatile float x = value(1), y = 1.f;
        expect(eq(bits(x * y), 1u));
        expect(eq(bits(std::fma(1.f + 0x1p-23f, 1.f - 0x1p-23f, -1.f)), bits(-0x1p-46f)));
    };
    "fixed-eight-expert-ABI-and-nontrivial-last-row"_test = [] {
        const auto f = finite("cpu");
        expect(eq(sizeof(Spec), size_t(48)));
        expect(eq(sizeof(f.parameters), size_t(384)));
        for (size_t s = 0; s < slots; ++s) {
            expect(eq(f.parameters[s][8], uint32_t(s)));
            expect(eq(f.parameters[s][9], 8u));
            expect(eq(f.parameters[s][10], 256u));
        }
        expect(eq(f.gates.size(), slots * hidden));
        expect(eq(f.ups.back(), bits(1.375f)));
        expect(eq(weights().size(), slots * rows * 2 * 176));
    };
    "Q5-independent-two-block-known-dot-and-minimum"_test = [] {
        auto w = weights();
        // 所有Q5码为1；scale/min各1。Q8码全1、scale1：
        // 每块256项，d*256-dmin*256；两块共1/32。
        for (size_t b = 0; b < 2; ++b) {
            auto* p = w.data() + b * 176;
            std::fill(p + 16, p + 48, std::byte{0});
            std::fill(p + 48, p + 176, std::byte{0x11});
        }
        Bytes q(quant_bytes);
        for (size_t b = 0; b < 2; ++b) {
            const uint32_t one = bits(1.f);
            std::memcpy(q.data() + b * 292, &one, 4);
            std::fill(q.begin() + b * 292 + 4, q.begin() + b * 292 + 260, std::byte{1});
            const int16_t sum = 16;
            for (size_t i = 0; i < 16; ++i) {
                std::memcpy(q.data() + b * 292 + 260 + i * 2, &sum, 2);
            }
        }
        expect(eq(native_down(w, q, 0, 0), bits(0.03125f)));
        // 最后一个Q8码改-1，分组和同步减2，净结果减少2*(d-dmin)。
        q[292 + 259] = std::byte{0xff};
        const int16_t last_sum = 14;
        std::memcpy(q.data() + 292 + 290, &last_sum, 2);
        expect(eq(native_down(w, q, 0, 0), bits(0.03125f - 0x1p-13f)));
    };
    "ordered-sum0-beats-gate1-independent-numbering"_test = [] {
        expect(eq(checkpoint(0, 7), 8u));
        expect(eq(checkpoint(1, 0), 9u));
        expect(eq(checkpoint(7, 7), 64u));
        expect(throws([] { (void)checkpoint(8, 0); }));
        expect(throws([] { (void)checkpoint(0, 8); }));
    };
    "fixtures-declare-math-and-control-injection-separately"_test = [] {
        const auto good = successes();
        const auto bad = failures();
        expect(eq(good.size(), size_t(6)));
        expect(std::ranges::all_of(good, [](const auto& f) { return f.mathematical_success && !f.consume_only; }));
        expect(std::ranges::all_of(bad, [](const auto& f) { return !f.mathematical_success && f.expected_first; }));
        expect(eq(std::ranges::count_if(good, [](const auto& f) { return f.fallback_required; }), 3L));
        expect(eq(std::ranges::count_if(bad, [](const auto& f) { return f.short_inputs; }), 2L));
    };
};
} // namespace
/** @brief 运行独立CPU夹具合同，不创建SDK对象。 @return Boost.UT实际失败状态。 */
int main() {
    return cfg<override>.run();
}
