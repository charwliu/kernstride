/** @file
 * @brief 真实生成进程内的只读运行库来源诊断，不改变加载策略或泄漏检测。
 */
#pragma once
#include <cstdio>
#include <dlfcn.h>
#include <filesystem>
#include <format>
#include <mach-o/dyld.h>
#include <print>
#include <system_error>
#include <unistd.h>
#include "kernstride/json.hpp"

namespace engine::cli {
/** @brief 收集关键符号的实际地址和提供者；映像列表只表示已加载，不证明符号绑定。
 * @param phase 调用阶段：before或after。 @return 拥有型JSON记录。
 * @details direct记录链接地址，RTLD_DEFAULT记录动态查找结果；不把动态查找外推为所有调用点。
 * sanitizer符号允许不存在；标准库、ABI和展开器符号必须可定位。仅观测，不强制安装路径。
 */
inline json::Value runtime_diagnostics(std::string_view phase) {
    require(phase == "before" || phase == "after", ErrorCode::invalid_argument, "Invalid runtime diagnostic phase");
    using V = json::Value;
    V::Array symbols;
    const auto observe = [&](std::string_view name, std::string_view lookup, const void* address, bool optional) {
        V::Object row{{"symbol", V(std::string(name))},
                      {"lookup", V(std::string(lookup))},
                      {"address", V()},
                      {"image", V()},
                      {"optional", V(optional)}};
        if (address) {
            Dl_info info{};
            require(::dladdr(address, &info) && info.dli_fname, ErrorCode::unsupported, "Runtime symbol image lookup");
            std::error_code error;
            const auto image = std::filesystem::canonical(info.dli_fname, error);
            require(!error, ErrorCode::io, "Runtime symbol image canonical path");
            row["address"] = V(std::format("{}", address));
            row["image"] = V(image.string());
        } else {
            require(optional, ErrorCode::unsupported, "Missing required runtime symbol");
        }
        symbols.emplace_back(std::move(row));
    };
    observe("std::generic_category", "direct", reinterpret_cast<const void*>(&std::generic_category), false);
    for (const auto name : {"__cxa_throw", "__cxa_current_exception_type", "_Unwind_Resume"}) {
        observe(name, "RTLD_DEFAULT", ::dlsym(RTLD_DEFAULT, name), false);
    }
    for (const auto name : {"__asan_init", "__ubsan_handle_type_mismatch_v1"}) {
        observe(name, "RTLD_DEFAULT", ::dlsym(RTLD_DEFAULT, name), true);
    }
    V::Array images;
    // dyld共享缓存中的系统映像可能没有磁盘文件，因此保留原加载名，不要求canonical。
    const auto count = ::_dyld_image_count();
    for (uint32_t i = 0; i < count; ++i) {
        const auto* name = ::_dyld_get_image_name(i);
        require(name, ErrorCode::unsupported, "Runtime image disappeared during observation");
        images.emplace_back(std::string(name));
    }
    return V(V::Object{{"schema", V(std::string("engine-runtime-diagnostics-v1"))},
                       {"phase", V(std::string(phase))},
                       {"pid", json::number(uint64_t(::getpid()))},
                       {"libcpp_version", json::number(uint64_t(_LIBCPP_VERSION))},
                       {"symbols", V(std::move(symbols))},
                       {"loaded_images", V(std::move(images))}});
}
/** @brief 将一条来源记录写到stderr并检查失败；成功清单必须在此之后发布。
 * @param phase 调用阶段，所有数据由当前进程实际收集。
 */
inline void print_runtime_diagnostics(std::string_view phase) {
    std::println(stderr, "{}", json::dump(runtime_diagnostics(phase)));
    require(std::fflush(stderr) == 0, ErrorCode::io, "Runtime diagnostic output failed");
}
} // namespace engine::cli
