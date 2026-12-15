/** @file
 * @brief 在当前真实CPU测试进程核对运行库来源记录，不模拟dlsym或启动GPU。
 */
#include "runtime_diagnostics.hpp"
#include <boost/ut.hpp>
#include "runtime_provider.hpp"

namespace {
using namespace boost::ut;
/** @brief 验证实际提供者、往返JSON和非法阶段；不把CPU进程结果迁移为生产CLI证据。 */
suite<"runtime diagnostics CPU"> tests = [] {
    "actual-runtime-record-is-owned-and-json-roundtrips"_test = [] {
        engine::test::verify_runtime_providers(KS_EXPECTED_LLVM_ROOT, stderr, "test-runtime ");
        const auto before = engine::cli::runtime_diagnostics("before");
        const auto encoded = engine::json::dump(before);
        const auto decoded = engine::json::parse(encoded);
        expect(decoded.has_value()) << fatal;
        expect(decoded->at("phase").string() == "before" && decoded->at("pid").u64() == uint64_t(::getpid()) &&
               decoded->at("libcpp_version").u64() == _LIBCPP_VERSION && !decoded->at("loaded_images").array().empty())
            << fatal;
        expect(decoded->at("symbols").array().size() == 6_u) << fatal;
        const auto& direct = decoded->at("symbols").array().front();
        const auto expected =
            std::filesystem::canonical(std::filesystem::path(KS_EXPECTED_LLVM_ROOT) / "lib/c++/libc++.dylib");
        expect(direct.at("image").string() == expected.string() && direct.at("lookup").string() == "direct") << fatal;
    };
    "invalid-phase-is-rejected-before-observation"_test = [] {
        const auto result = engine::attempt([] { return engine::cli::runtime_diagnostics("success"); });
        expect(!result && result.error().code == engine::ErrorCode::invalid_argument) << fatal;
    };
};
} // namespace
/** @brief 执行无GPU的真实来源用例。 @return Boost.UT实际结果。 */
int main() {
    return boost::ut::cfg<>.run() ? 1 : 0;
}
