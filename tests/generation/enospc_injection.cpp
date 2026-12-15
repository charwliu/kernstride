/** @file
 * @brief 测试库的SDK调用包装和真实空间耗尽注入；不伪造返回值、errno或文件系统错误。
 */
#include "enospc_injection.hpp"
#include <algorithm>
#include <array>
#include <cerrno>
#include <cstring>
#include <unistd.h>
namespace engine::test::enospc {
thread_local OpenHook hook;
thread_local fsid_t allowed_volume{};
thread_local bool apfs_selected = false;
FillResult fill_raw(int fd, uint64_t bound) noexcept {
    const std::array<char, 65536> data{};
    FillResult result;
    uint64_t request = data.size();
    while (result.bytes < bound) {
        const auto amount = std::min(request, bound - result.bytes);
        errno = 0;
        const auto count = ::write(fd, data.data(), amount);
        if (count < 0 && errno == EINTR) {
            continue;
        }
        if (count < 0) {
            result.error = errno;
            if (errno != ENOSPC) {
                return result;
            }
            if (amount == 1) {
                result.one_byte_ENOSPC = true;
                return result;
            }
            request = std::max<uint64_t>(1, amount / 2);
            continue;
        }
        if (count == 0) {
            result.error = EIO;
            return result;
        }
        result.bytes += uint64_t(count);
    }
    result.safety_bound = true;
    return result;
}
FillResult fill_volume(int first, int second, uint64_t bound) noexcept {
    auto result = fill_raw(first, bound);
    if (apfs_selected && result.one_byte_ENOSPC && !result.safety_bound && result.bytes < bound) {
        const auto tail = fill_raw(second, bound - result.bytes);
        result.secondary_bytes = tail.bytes;
        result.secondary_one_byte_ENOSPC = tail.one_byte_ENOSPC;
        result.bytes += tail.bytes;
        result.error = tail.error;
        result.one_byte_ENOSPC = tail.one_byte_ENOSPC;
        result.safety_bound = tail.safety_bound;
    }
    return result;
}
bool same_volume(int first, int second, fsid_t expected) noexcept {
    struct statfs a{}, b{};
    const char* filesystem = apfs_selected ? "apfs" : "hfs";
    return ::fstatfs(first, &a) == 0 && ::fstatfs(second, &b) == 0 && a.f_fsid.val[0] == expected.val[0] &&
           a.f_fsid.val[1] == expected.val[1] && b.f_fsid.val[0] == expected.val[0] &&
           b.f_fsid.val[1] == expected.val[1] && std::strcmp(a.f_fstypename, filesystem) == 0 &&
           std::strcmp(b.f_fstypename, filesystem) == 0;
}
SdkOpen sdk_open() noexcept {
    return &::fopen;
}
} // namespace engine::test::enospc
namespace {
using namespace engine::test::enospc;
/** @brief 测试进程内包装；先调用真实fopen，仅对已武装的精确路径填充真实小卷。
 * @param path 原始SDK路径。 @param mode 原始模式，不修改。
 * @return 真实fopen返回的同一个FILE*；恢复其errno，由后续真实write/close报告ENOSPC。 */
static FILE* interposed_open(const char* path, const char* mode) {
    const auto real = sdk_open();
    if (!real || real == &interposed_open) {
        errno = ENOSYS;
        return nullptr;
    }
    FILE* file = real(path, mode);
    const int saved_errno = errno;
    if (file && hook.armed && path && mode && hook.path && std::strcmp(path, hook.path) == 0) {
        hook.armed = false;
        ++hook.calls;
        hook.exclusive_mode = std::strchr(mode, 'x') != nullptr;
        hook.target = file;
        if (hook.count_only) {
            // 自检只观察SDK真实打开，不触及填充描述符。
        } else if (!hook.exclusive_mode || !same_volume(::fileno(file), hook.filler, hook.expected) ||
                   (apfs_selected && !same_volume(hook.filler, hook.secondary_filler, hook.expected)) ||
                   hook.bound > maximum_volume_bytes || hook.bound < 4 * 1024 * 1024) {
            hook.hook_error = EINVAL;
        } else {
            hook.fill = fill_volume(hook.filler, hook.secondary_filler, hook.bound);
        }
    }
    errno = saved_errno;
    return file;
}
/** @brief 只观察目标真实SDK写入，返回值及errno保持。
 * @param data 原缓冲区。 @param size 原元素宽。 @param count 原元素数。 @param file 原SDK句柄。
 * @return SDK真实元素数。 */
static size_t interposed_write(const void* data, size_t size, size_t count, FILE* file) {
    const auto result = ::fwrite(data, size, count, file);
    const int saved_errno = errno;
    if (file && file == hook.target) {
        ++hook.write_calls;
        hook.write_requested += count;
        hook.write_returned += result;
        if (size != 1) {
            hook.hook_error = EINVAL;
        }
        if (result < count && !hook.write_failure_errno) {
            hook.write_failure_errno = saved_errno;
        }
    }
    errno = saved_errno;
    return result;
}
/** @brief 只观察目标真实SDK关闭，关闭后清空指针以防句柄重用。
 * @param file 原SDK句柄。 @return SDK真实返回值。 */
static int interposed_close(FILE* file) {
    const bool target = file && file == hook.target;
    const auto result = ::fclose(file);
    const int saved_errno = errno;
    if (target) {
        ++hook.close_calls;
        hook.close_result = result;
        hook.close_errno = saved_errno;
        hook.target = nullptr;
    }
    errno = saved_errno;
    return result;
}
/** @brief arm64测试进程的dyld替换元组，不需要外部库或注入环境变量。
 * @note 按Apple __DATA,__interpose格式登记；本映像内的原函数引用保留真实下一层入口。
 */
struct OpenInterpose {
    SdkOpen replacement; ///< 本测试包装。
    SdkOpen original;    ///< SDK fopen引用。
};
[[gnu::used, gnu::section("__DATA,__interpose,interposing")]]
static const OpenInterpose open_interpose{interposed_open, ::fopen}; ///< 仅本探针可执行文件携带该节。
/** @brief 真实fwrite的测试观察元组。 */
struct WriteInterpose {
    decltype(&::fwrite) replacement; ///< 测试观察器。
    decltype(&::fwrite) original;    ///< 原SDK入口。
};
[[gnu::used, gnu::section("__DATA,__interpose,interposing")]]
static const WriteInterpose write_interpose{interposed_write, ::fwrite}; ///< 只观察，不伪造写入结果。
/** @brief 真实fclose的测试观察元组。 */
struct CloseInterpose {
    decltype(&::fclose) replacement; ///< 测试观察器。
    decltype(&::fclose) original;    ///< 原SDK入口。
};
[[gnu::used, gnu::section("__DATA,__interpose,interposing")]]
static const CloseInterpose close_interpose{interposed_close, ::fclose}; ///< 只观察，不伪造关闭结果。
} // namespace
