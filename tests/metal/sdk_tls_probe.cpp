/** @file
 * @brief 无模型、无引擎链接的Metal单队列TLS最小复现；不添加抑制或退出等待。
 */
#define NS_PRIVATE_IMPLEMENTATION
#define MTL_PRIVATE_IMPLEMENTATION
#include <Foundation/Foundation.hpp>
#include <Metal/Metal.hpp>
#include <algorithm>
#include <array>
#include <boost/ut.hpp>
#include <charconv>
#include <cstdint>
#include <cstdio>
#include <dlfcn.h>
#include <filesystem>
#include <print>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <unistd.h>
#include <utility>

namespace {
using namespace boost::ut;
/** @brief 有界提交数解析；只接受预定0／1／16，拒绝符号、空白和尾随字节。
 * @param text 原参数。 @return 原整数，无效时抛参数错误。 */
uint32_t count(std::string_view text) {
    uint32_t value = 0;
    const auto result = std::from_chars(text.data(), text.data() + text.size(), value);
    if (result.ec != std::errc{} || result.ptr != text.data() + text.size() || text.empty() ||
        (value != 0 && value != 1 && value != 16)) {
        throw std::invalid_argument("Expected 0, 1 or 16 submissions");
    }
    return value;
}
/** @brief 输出本PID六个实际地址和canonical映像；TSV中禁止分隔符，不把加载映像当符号绑定。
 * @param phase before或after；after位于本探针拥有的SDK引用与pool释放后。
 * @note 本宿主不链接engine_core/ks_metal；仅此小函数观察标准运行库。 */
void runtime(std::string_view phase) {
    std::println(stderr, "sdk-tls-runtime\t{}\t{}\t{}", phase, ::getpid(), _LIBCPP_VERSION);
    const auto observe = [](std::string_view name, std::string_view kind, const void* address, bool optional) {
        if (!address) {
            if (!optional) {
                throw std::runtime_error("Required runtime symbol missing");
            }
            std::println(stderr, "sdk-tls-symbol\t{}\t{}\tnull\tnull", name, kind);
            return;
        }
        Dl_info info{};
        if (!::dladdr(address, &info) || !info.dli_fname) {
            throw std::runtime_error("Runtime provider unavailable");
        }
        const auto path = std::filesystem::canonical(info.dli_fname).string();
        if (path.find_first_of("\t\r\n") != std::string::npos) {
            throw std::runtime_error("Provider path contains TSV separator");
        }
        std::println(stderr, "sdk-tls-symbol\t{}\t{}\t{}\t{}", name, kind, address, path);
    };
    observe("std::generic_category", "direct", reinterpret_cast<const void*>(&std::generic_category), false);
    for (const auto* name : {"__cxa_throw", "__cxa_current_exception_type", "_Unwind_Resume"}) {
        observe(name, "RTLD_DEFAULT", ::dlsym(RTLD_DEFAULT, name), false);
    }
    for (const auto* name : {"__asan_init", "__ubsan_handle_type_mismatch_v1"}) {
        observe(name, "RTLD_DEFAULT", ::dlsym(RTLD_DEFAULT, name), true);
    }
    if (std::fflush(stderr) != 0) {
        throw std::runtime_error("Runtime diagnostic write failed");
    }
}
/** @brief 已完成的主机调用和完整读回证据；不是SDK拦截历史。 */
struct Observations {
    uint32_t commits = 0; ///< 原commit调用次数。
    uint32_t waits = 0;   ///< 原wait调用次数。
    uint64_t bytes = 0;   ///< 全部已校验字节。
    uint64_t device = 0;  ///< 0模式不创建设备。
};
uint32_t submissions = 0; ///< 当前独立进程的请求，suite保持无捕获。
Observations observed;    ///< 仅有整数的全局账本，不持有SDK引用。
/** @brief 单queue、单64B shared buffer、单blit encoder，逐案结束所有对象寿命。
 * @param submissions 1或16。 @param observed 持有纯数值的主机账本。 */
void submit(uint32_t submissions, Observations& observed) {
    auto pool = NS::TransferPtr(NS::AutoreleasePool::alloc()->init());
    expect(bool(pool)) << "autorelease pool" << fatal;
    auto device = NS::TransferPtr(MTL::CreateSystemDefaultDevice());
    expect(bool(device)) << "default device" << fatal;
    observed.device = device->registryID();
    expect(observed.device != 0_u) << fatal;
    auto queue = NS::TransferPtr(device->newCommandQueue());
    expect(bool(queue)) << "single queue" << fatal;
    const auto options = MTL::ResourceStorageModeShared | MTL::ResourceHazardTrackingModeTracked;
    auto buffer = NS::TransferPtr(device->newBuffer(64, options));
    expect(bool(buffer) && buffer->length() == 64_u && buffer->storageMode() == MTL::StorageModeShared) << fatal;
    for (uint32_t i = 0; i < submissions; ++i) {
        // 先释放每个command和encoder，再销毁其局部自动释放池。
        auto iteration = NS::TransferPtr(NS::AutoreleasePool::alloc()->init());
        expect(bool(iteration)) << fatal;
        auto command = NS::RetainPtr(queue->commandBuffer());
        expect(bool(command)) << fatal;
        auto encoder = NS::RetainPtr(command->blitCommandEncoder());
        expect(bool(encoder)) << fatal;
        const auto byte = static_cast<uint8_t>(i + 1);
        encoder->fillBuffer(buffer.get(), NS::Range{0, 64}, byte);
        encoder->endEncoding();
        command->commit();
        ++observed.commits;
        command->waitUntilCompleted();
        ++observed.waits;
        const auto status = command->status();
        const auto* error = command->error();
        const auto code = error ? error->code() : 0;
        try {
            std::println(stderr, "sdk-tls-command\t{}\t{}\t{}", i, std::to_underlying(status), code);
            std::fflush(stderr);
        }
        catch (...) {
        }
        expect(status == MTL::CommandBufferStatusCompleted && error == nullptr) << fatal;
        expect(buffer->contents() != nullptr) << fatal;
        const auto payload = std::span(static_cast<const uint8_t*>(buffer->contents()), size_t{64});
        std::print("sdk-tls-bytes\t{}\t", i);
        for (const auto actual : payload) {
            std::print("{:02x}", actual);
        }
        std::println();
        if (std::fflush(stdout) != 0) {
            throw std::runtime_error("Readback witness write failed");
        }
        expect(std::ranges::all_of(payload, [byte](uint8_t actual) { return actual == byte; })) << fatal;
        observed.bytes += payload.size();
    }
}
/** @brief 注册纯CPU参数拒绝，不创建设备或自动释放池。 */
void cpu_cases() {
    "only-declared-counts-have-complete-parses"_test = [] {
        expect(count("0") == 0_u && count("1") == 1_u && count("16") == 16_u) << fatal;
        for (auto invalid : {"", "-1", "+1", "1 ", " 1", "1x", "2", "17", "4294967296"}) {
            expect(throws<std::invalid_argument>([&] { (void)count(invalid); })) << fatal;
        }
    };
}
} // namespace
/** @brief 所有默认入口不启动GPU，显式--run才执行最小复现。
 * @param argc 参数数。 @param argv --help|--cpu-contract|--run 0|1|16。
 * @return Boost.UT或参数真实终态；进程退出期LSan可另外改为86。 */
int main(int argc, char** argv) {
    try {
        if (argc == 2 && std::string_view(argv[1]) == "--help") {
            std::println("--cpu-contract; --run 0|1|16; no model, shader or engine archive; no default GPU execution");
            return 0;
        }
        if (argc == 2 && std::string_view(argv[1]) == "--cpu-contract") {
            suite<"SDK TLS CPU contract"> tests = [] { cpu_cases(); };
            return cfg<>.run() ? 1 : 0;
        }
        if (argc != 3 || std::string_view(argv[1]) != "--run") {
            throw std::invalid_argument("Explicit --run 0|1|16 required");
        }
        submissions = count(argv[2]);
        runtime("before");
        if (submissions != 0) {
            suite<"SDK only blit lifetime"> tests = [] {
                "single-queue-complete-fill-and-release"_test = [] { submit(submissions, observed); };
            };
            if (cfg<>.run()) {
                return 1;
            }
        }
        // 已退出submit及其所有pool/device/queue/buffer/command/encoder作用域。
        runtime("after");
        std::println(
            "{{\"schema\":\"metal-sdk-tls-probe-v1\",\"pid\":{},\"submissions\":{},\"commits\":{},"
            "\"waits\":{},\"verified_bytes\":{},\"registry_id\":{},\"owned_references_released_before_after\":true,"
            "\"model\":false,\"shader\":false,\"engine_core_linked\":false,\"engine_metal_linked\":false}}",
            ::getpid(),
            submissions,
            observed.commits,
            observed.waits,
            observed.bytes,
            observed.device);
        if (std::fflush(stdout) != 0) {
            throw std::runtime_error("Probe output failed");
        }
        return 0;
    }
    catch (const std::exception& error) {
        try {
            std::println(stderr, "{}", error.what());
            std::fflush(stderr);
        }
        catch (...) {
        }
        return 2;
    }
}
