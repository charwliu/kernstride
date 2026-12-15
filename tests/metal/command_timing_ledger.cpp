/** @file
 * @brief Boost.UT校验同步时间账本的覆盖及拒绝边界；不链接Metal、不创建设备。
 */
#include "command_timing_ledger.hpp"
#include <boost/ut.hpp>
#include <limits>

namespace {
using namespace boost::ut;
namespace timing = engine::test::command_timing;
constexpr int64_t ms = 1'000'000; ///< 夹具的主机毫秒换算，GPU仍使用独立秒epoch。
/** @brief 构造两条有序命令，第二条复用已完成对象地址。 @return 模型无关账本。 */
timing::State fixture() {
    timing::State state{.begin = 100 * ms, .end = 500 * ms};
    state.rows.push_back({.object = 1,
                          .factory_begin = 110 * ms,
                          .factory_end = 120 * ms,
                          .commit_begin = 150 * ms,
                          .commit_end = 160 * ms,
                          .wait_begin = 170 * ms,
                          .wait_end = 200 * ms,
                          .observed_end = 210 * ms,
                          .gpu_begin = 7.0,
                          .gpu_end = 7.03125,
                          .status = 4,
                          .committed = true,
                          .waited = true});
    auto second = state.rows.front();
    second.factory_begin += 150 * ms;
    second.factory_end += 150 * ms;
    second.commit_begin += 150 * ms;
    second.commit_end += 150 * ms;
    second.wait_begin += 150 * ms;
    second.wait_end += 150 * ms;
    second.observed_end += 150 * ms;
    second.gpu_begin = 20;
    second.gpu_end = 20.03125;
    state.rows.push_back(second);
    return state;
}
/** @brief 每项变异都必须在Release中真实拒绝。 @tparam F 变异函数。
 * @param mutate 对拥有型账本的独立变异。 */
template <class F>
void rejected(F mutate) {
    auto state = fixture();
    mutate(state);
    expect(throws<engine::Failure>([&] { (void)timing::summarize(state); }));
}
} // namespace
/** @brief 不访问任何模型、文件或SDK。 @return Boost.UT失败退出码。 */
int main() {
    "timing keeps overlapping GPU and CPU wait separate"_test = [] {
        auto state = fixture();
        const auto totals = timing::summarize(state);
        expect(eq(totals.commands, uint64_t{2}));
        expect(eq(totals.service_ns, 400 * ms));
        expect(eq(totals.factory_ns, 20 * ms));
        expect(eq(totals.preparation_encoding_ns, 60 * ms));
        expect(eq(totals.commit_ns, 20 * ms));
        expect(eq(totals.wait_ns, 60 * ms));
        expect(eq(totals.observation_ns, 20 * ms));
        expect(eq(totals.other_host_ns, 220 * ms));
        expect(eq(totals.gpu_seconds, 0.0625));
        // 主机和设备使用不同epoch，合成夹具刻意不将GPU秒与主机纳秒对齐。
    };
    "timing rejects incomplete success and host coverage"_test = [] {
        rejected([](auto& s) { s.rows.clear(); });
        rejected([](auto& s) { s.begin = 0; });
        rejected([](auto& s) { s.end = 99 * ms; });
        rejected([](auto& s) { s.rows[0].object = 0; });
        rejected([](auto& s) { s.rows[0].committed = false; });
        rejected([](auto& s) { s.rows[0].waited = false; });
        rejected([](auto& s) { s.rows[0].status = 5; });
        rejected([](auto& s) { s.rows[0].error = true; });
        rejected([](auto& s) { s.rows[0].factory_begin = 99 * ms; });
        rejected([](auto& s) { s.rows[0].factory_end = 151 * ms; });
        rejected([](auto& s) { s.rows[0].commit_end = 171 * ms; });
        rejected([](auto& s) { s.rows[0].wait_end = 211 * ms; });
        rejected([](auto& s) { s.rows[1].factory_begin = 209 * ms; });
        rejected([](auto& s) { s.rows[1].observed_end = 501 * ms; });
        rejected([](auto& s) { s.rows.resize(timing::command_bound + 1); });
    };
    "timing rejects unavailable or nonfinite GPU intervals"_test = [] {
        rejected([](auto& s) { s.rows[0].gpu_begin = 0; });
        rejected([](auto& s) { s.rows[0].gpu_end = s.rows[0].gpu_begin; });
        rejected([](auto& s) { s.rows[0].gpu_end = 1; });
        rejected([](auto& s) { s.rows[0].gpu_end = std::numeric_limits<double>::infinity(); });
        rejected([](auto& s) { s.rows[0].gpu_begin = std::numeric_limits<double>::quiet_NaN(); });
        rejected([](auto& s) {
            s.rows[1].gpu_begin = 7.01;
            s.rows[1].gpu_end = 7.04125;
        });
        rejected([](auto& s) { s.rows[0].gpu_end = 7.125; });
        rejected([](auto& s) { s.rows[0].gpu_end = 7.050001; });
        rejected([](auto& s) { s.rows[0].gpu_end = 7.000000001; });
    };
    "timing permits only stated clock representation rounding"_test = [] {
        auto state = fixture();
        // 50ms主机包围区间与GPU差1ns，在两端各1ns加double各一ULP范围内。
        state.rows[0].gpu_end = 7.050000001;
        expect(nothrow([&] { (void)timing::summarize(state); }));
    };
    "timing matches only active command identities"_test = [] {
        auto state = fixture();
        expect(throws<engine::Failure>([&] { (void)state.find(1); }));
        state.rows.back().waited = false;
        expect(eq(&state.find(1), &state.rows.back()));
        expect(throws<engine::Failure>([&] { (void)state.find(2); }));
    };
    return cfg<>.run();
}
