/** @file
 * @brief 与engine/moe及MSL独立链接的固定LLVM23完整argsort采集oracle。 */
#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <dlfcn.h>
#include <filesystem>
#include <fstream>
#include <numeric>
#include <print>
#include <stdexcept>
#include <system_error>
#include <vector>
#if _LIBCPP_VERSION < 230000 || _LIBCPP_VERSION >= 240000 || __cplusplus < 202302L
#error Requires fixed LLVM23 libc++ and C++23
#endif
namespace {
/** @brief 失败即抛出。 @param ok 条件。 */
void check(bool ok) {
    if (!ok) {
        throw std::runtime_error("Qwen independent sort oracle protocol/runtime");
    }
}
/** @brief 检查本进程实际符号源。 @param p 符号。 @param component 路径片段。 */
void bound(const void* p, const char* component) {
    Dl_info info{};
    check(p && dladdr(p, &info) && info.dli_fname);
    const auto path = std::filesystem::canonical(info.dli_fname).string();
    check(path.starts_with("/opt/llvm/23.1.5/") && path.find(component) != std::string::npos);
    std::println(stderr, "sort-oracle runtime={}", path);
}
/** @brief 读取一个字。 @param f 输入流。 @return 字。 */
uint32_t read(std::ifstream& f) {
    uint32_t x;
    f.read(reinterpret_cast<char*>(&x), 4);
    return x;
}
/** @brief 写一个字。 @param f 输出流。 @param x 字。 */
void write(std::ofstream& f, uint32_t x) {
    f.write(reinterpret_cast<const char*>(&x), 4);
}
} // namespace
/** @brief 批量排序全部原始概率。 @param argc 参数数。 @param argv INPUT OUTPUT。 @return 成功零。 */
int main(int argc, char** argv) {
    try {
        check(argc == 3);
        check(std::endian::native == std::endian::little);
        bound(reinterpret_cast<const void*>(&std::generic_category), "/libc++.");
        bound(dlsym(RTLD_DEFAULT, "__cxa_throw"), "/libc++abi.");
        bound(dlsym(RTLD_DEFAULT, "_Unwind_Resume"), "/libunwind.");
        std::ifstream in(argv[1], std::ios::binary);
        in.exceptions(std::ios::badbit | std::ios::failbit);
        char magic[8];
        in.read(magic, 8);
        check(std::string_view(magic, 8) == "QWSORT01");
        const auto count = read(in);
        check(count > 0 && count < 100000);
        std::ofstream out(argv[2], std::ios::binary);
        out.exceptions(std::ios::badbit | std::ios::failbit);
        out.write("QWSORT01", 8);
        write(out, count);
        for (uint32_t row = 0; row < count; ++row) {
            const auto n = read(in);
            check(n > 0 && n <= 256);
            std::vector<float> p(n);
            in.read(reinterpret_cast<char*>(p.data()), n * 4);
            for (auto x : p) {
                check(std::isfinite(x) && x >= 0 && !std::signbit(x));
            }
            std::vector<uint32_t> ids(n);
            std::iota(ids.begin(), ids.end(), 0u);
            // 必须完整std::sort，不增加次级编号，不调用engine的任何路由函数。
            std::sort(ids.begin(), ids.end(), [&](uint32_t a, uint32_t b) { return p[a] > p[b]; });
            write(out, n);
            out.write(reinterpret_cast<const char*>(ids.data()), n * 4);
        }
        check(in.rdbuf()->sgetc() == std::char_traits<char>::eof());
        out.close();
        return 0;
    }
    catch (const std::exception& e) {
        std::println(stderr, "{}", e.what());
        return 1;
    }
}
