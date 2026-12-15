/** @file
 * @brief Boost.UT真实SDK时间探针：原blit、原commit和原wait，离线测试不创建设备。
 */
#include <boost/ut.hpp>
#include <filesystem>
#include <print>
#include "test_output.hpp"
#include "command_timing.hpp"
#include "command_timing_json.hpp"
#include "runtime.hpp"

namespace {
using namespace boost::ut;
namespace timing = engine::test::command_timing;
using V = engine::json::Value; ///< 只在服务时钟外格式化。
/** @brief 两条有真实写入的原命令，观察器不得改变共享缓冲结果。
 * @param output 事先不存在的输出目录。 */
void probe(const std::filesystem::path& output) {
    auto pool = NS::TransferPtr(NS::AutoreleasePool::alloc()->init());
    auto device = NS::TransferPtr(MTL::CreateSystemDefaultDevice());
    engine::require(bool(pool) && bool(device), engine::ErrorCode::unsupported, "Timing probe SDK device");
    auto queue = NS::TransferPtr(device->newCommandQueue());
    auto buffer = NS::TransferPtr(device->newBuffer(4096, MTL::ResourceStorageModeShared));
    engine::require(bool(queue) && bool(buffer), engine::ErrorCode::resource_limit, "Timing probe bounded resources");
    timing::Hooks hooks;
    timing::Window window(hooks);
    for (unsigned pass = 0; pass < 2; ++pass) {
        auto command = NS::RetainPtr(queue->commandBuffer());
        engine::require(bool(command), engine::ErrorCode::resource_limit, "Timing probe original command");
        auto blit = NS::RetainPtr(command->blitCommandEncoder());
        engine::require(bool(blit), engine::ErrorCode::resource_limit, "Timing probe original blit");
        blit->fillBuffer(buffer.get(), NS::Range::Make(0, 4096), uint8_t(0x41 + pass));
        blit->endEncoding();
        command->commit();
        command->waitUntilCompleted();
    }
    window.finish();
    const auto& state = window.state();
    const auto totals = timing::summarize(state);
    expect(eq(totals.commands, uint64_t{2}));
    const auto* bytes = static_cast<const unsigned char*>(buffer->contents());
    bool correct = bytes != nullptr;
    for (size_t i = 0; correct && i < 4096; ++i) {
        correct = bytes[i] == 0x42;
    }
    expect(correct);
    test_output::text(output / "timing.json", engine::json::dump(timing::record(state)));
}
} // namespace
/** @brief 只有--run才创建SDK对象；help及runtime不执行GPU。
 * @param argc 参数数。 @param argv 参数。 @return Boost.UT或前置失败退出码。 */
int main(int argc, char** argv) {
    try {
        if (argc == 2 && std::string_view(argv[1]) == "--help") {
            std::println("--help | --runtime-identity | --run NEW_OUTPUT");
            return 0;
        }
        if (argc == 2 && std::string_view(argv[1]) == "--runtime-identity") {
            engine::test::gpu_runtime_identity(KS_EXPECTED_LLVM_ROOT);
            return 0;
        }
        engine::require(argc == 3 && std::string_view(argv[1]) == "--run",
                        engine::ErrorCode::invalid_argument,
                        "Use --run NEW_OUTPUT");
        const std::filesystem::path output(argv[2]);
        engine::require(!std::filesystem::exists(output) && std::filesystem::is_directory(output.parent_path()),
                        engine::ErrorCode::invalid_argument,
                        "New probe output with existing parent required");
        engine::test::gpu_runtime_identity(KS_EXPECTED_LLVM_ROOT);
        engine::require(std::filesystem::create_directory(output), engine::ErrorCode::io, "New SDK probe directory");
        "original SDK command timestamps and complete blit output"_test = [&] { probe(output); };
        const bool failed = cfg<>.run();
        test_output::text(output / "manifest.json",
                              engine::json::dump(V(V::Object{{"schema", V(std::string("command-timing-sdk-probe-v1"))},
                                                             {"boost_ut_failed", V(failed)},
                                                             {"model_loaded", V(false)},
                                                             {"performance_acceptance", V(false)}})));
        return failed ? 1 : 0;
    }
    catch (const std::exception& error) {
        std::println(stderr, "Command timing SDK probe: {}", error.what());
        return 1;
    }
}
