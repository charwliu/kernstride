/** @file
 * @brief 实际Metal工厂的路径预检；测试进程覆盖设备入口，永不创建真实GPU设备。
 */
#include <array>
#include <filesystem>
#include <print>
#include <string>
#include "kernstride/metal_matvec.hpp"

namespace MTL {
/** @brief 与固定metal-cpp SDK一致的设备前向声明；测试不解引用它。 */
class Device;
} // namespace MTL
namespace {
unsigned device_requests = 0; ///< 仅本测试程序的设备入口调用数。
}
/** @brief 覆盖测试程序的SDK设备符号，正控制确认实际工厂调用本入口。
 * @return 永远为空；既不调用原SDK入口，也不创建GPU设备。 */
extern "C" MTL::Device* MTLCreateSystemDefaultDevice() {
    ++device_requests;
    return nullptr;
}

/** @brief 执行真实工厂预检与正控制；无需文件、模型、离线库或GPU。
 * @return 全部通过0，否则1。 */
int main() {
    using namespace engine;
    try {
        // 空路径选择内置库。设备替身会在实际加载库之前返回空设备。
        const std::array valid_paths{"", "unused.metallib", "包含空格 的离线库.metallib"};
        for (const auto* valid : valid_paths) {
            const auto before = device_requests;
            const auto result = gpu::MetalMatvec::create(valid);
            require(!result && result.error().code == ErrorCode::unsupported &&
                        result.error().message == "Metal device unavailable" && device_requests == before + 1,
                    ErrorCode::numerical,
                    "Valid library path must reach only the test device stub");
        }
        std::println("positive controls: {} factory calls reached the no-device stub", valid_paths.size());
        const std::array invalid{std::string("unused.metallib\0hidden", 22),
                                 std::string(1, '\0'),
                                 std::string("\xc0\xaf", 2),
                                 std::string("\xed\xa0\x80", 3),
                                 std::string("\xf4\x90\x80\x80", 4)};
        for (size_t i = 0; i < invalid.size(); ++i) {
            const auto before = device_requests;
            const auto result = gpu::MetalMatvec::create(std::filesystem::path(invalid[i]));
            std::println("invalid case {}: rejected={} device_calls={}",
                         i,
                         !result && result.error().code == ErrorCode::invalid_argument,
                         device_requests - before);
            require(!result && result.error().code == ErrorCode::invalid_argument && device_requests == before,
                    ErrorCode::numerical,
                    "Invalid library path must fail before any device request");
        }
        const auto before = device_requests;
        const auto budget = gpu::MetalMatvec::create("unused.metallib", 0);
        require(!budget && budget.error().code == ErrorCode::invalid_argument && device_requests == before,
                ErrorCode::numerical,
                "Zero budget retains pre-device rejection");
        std::println("library path preflight passed; actual factory API, no GPU device created");
        return 0;
    }
    catch (const std::exception& error) {
        std::println(stderr, "{}", error.what());
        return 1;
    }
}
