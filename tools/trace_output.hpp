/** @file
 * @brief 诊断数组的独占SDK写出，直接保留原write/close的errno及完整进度。
 */
#pragma once
#include <algorithm>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <fcntl.h>
#include <format>
#include <limits>
#include <span>
#include <string>
#include <string_view>
#include <unistd.h>
#include "generation_output.hpp"
#include "kernstride/json.hpp"

namespace engine::cli_output {
namespace detail {
    /** @brief 实际失败的SDK阶段。 */
    enum class TraceOperation {
        open,
        write,
        close
    };
    /** @brief 在任何关闭、格式化及异常传播前保存的原始I/O事实。 */
    struct TraceIoFailure {
        TraceOperation operation = TraceOperation::open; ///< 原失败入口。
        int error = 0;                                   ///< 入口立即返回的errno；零进展另标EIO。
        uint64_t requested = 0;                          ///< 本文件期望总字节数。
        uint64_t completed = 0;                          ///< 已确认成功写入的字节数。
        int secondary_close_error = 0;                   ///< 写失败后关闭的次错，不覆盖原errno。
        std::string_view error_source = "sdk";           ///< sdk或显式零/无效进展诊断。
    };
    /** @brief 生产默认操作，所有调用直接进入macOS SDK，不插入错误或修改errno。
     * @note 无异常约束保证拥有FD后到关闭之间没有C++异常出口。
     */
    struct PosixTraceOperations {
        /** @brief 独占打开。 @param path 原生路径。 @param flags SDK标志。 @param mode 创建权限。
         * @return 原始SDK描述符或-1。 */
        static int open(const char* path, int flags, mode_t mode) noexcept {
            return ::open(path, flags, mode);
        }
        /** @brief 原始写出。 @param fd 已拥有描述符。 @param data 连续字节。 @param bytes 本次长度。
         * @return 原始SDK成功数或-1。 */
        static ssize_t write(int fd, const void* data, size_t bytes) noexcept {
            return ::write(fd, data, bytes);
        }
        /** @brief 一次关闭。 @param fd 已拥有描述符。 @return 原始SDK结果，不重试模糊失败。 */
        static int close(int fd) noexcept {
            return ::close(fd);
        }
    };
    /** @brief 固定阶段名称。 @param operation 原阶段。 @return 无分配名称。 */
    inline std::string_view trace_operation_name(TraceOperation operation) noexcept {
        switch (operation) {
        case TraceOperation::open:
            return "open";
        case TraceOperation::write:
            return "write";
        case TraceOperation::close:
            return "close";
        }
        return "unknown";
    }
    /** @brief 将原生路径字节编码为无歧义ASCII，包含非UTF-8文件名。
     * @param path 原生路径。 @return 完整小写十六进制。
     */
    inline std::string trace_path_hex(const std::filesystem::path& path) {
        constexpr std::string_view digits = "0123456789abcdef";
        std::string out;
        out.reserve(path.native().size() * 2);
        for (const unsigned char c : path.native()) {
            out.push_back(digits[c >> 4]);
            out.push_back(digits[c & 15]);
        }
        return out;
    }
    /** @brief 构造拥有型原错；诊断构造失败仍保留io类别，不用关闭错误替换主错。
     * @param path 实际目标。 @param failure 已复制的原始SDK事实。
     * @return io错误及可解析的trace-file-io-v1消息；诊断失败时说明为空。
     */
    inline Error trace_io_error(const std::filesystem::path& path, TraceIoFailure failure) noexcept {
        try {
            using V = json::Value;
            const auto display =
                json::valid_utf8(path.native()) ? path.native() : std::string("<non-UTF8 native path>");
            const V record(V::Object{{"schema", V(std::string("trace-file-io-v1"))},
                                     {"operation", V(std::string(trace_operation_name(failure.operation)))},
                                     {"errno", json::number(int64_t(failure.error))},
                                     {"errno_source", V(std::string(failure.error_source))},
                                     {"requested_bytes", json::number(failure.requested)},
                                     {"completed_bytes", json::number(failure.completed)},
                                     {"secondary_close_errno", json::number(int64_t(failure.secondary_close_error))},
                                     {"path", V(display)},
                                     {"path_native_hex", V(trace_path_hex(path))}});
            return {ErrorCode::io, std::format("Trace output failed: {}", json::dump(record))};
        }
        catch (...) {
            return {ErrorCode::io, {}};
        }
    }
    /** @brief 独占SDK写出；私有Ops只为无GPU故障单元测试提供确定调用结果。
     * @tparam Ops open/write/close必须无异常；生产使用PosixTraceOperations。
     * @param path 新文件。 @param bytes 完整拥有者在调用期间有效的连续字节。
     * @throws Failure 路径无效或I/O失败，后者包含原errno和成功字节数。
     */
    template <class Ops>
    void write_trace_using(const std::filesystem::path& path, std::span<const std::byte> bytes) {
        static_assert(noexcept(Ops::open(path.c_str(), 0, mode_t{})) &&
                      noexcept(Ops::write(0, bytes.data(), size_t{})) && noexcept(Ops::close(0)));
        static_assert(sizeof(size_t) <= sizeof(uint64_t));
        require_native_path(path);
        const int fd = Ops::open(path.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC | O_NOFOLLOW, 0666);
        const int open_error = errno;
        if (fd < 0) {
            fail_owned(trace_io_error(path, {TraceOperation::open, open_error, bytes.size(), 0, 0, "sdk"}));
        }
        TraceIoFailure failure{TraceOperation::write, 0, bytes.size(), 0, 0, "sdk"};
        bool failed = false;
        while (failure.completed < bytes.size()) {
            const auto amount =
                std::min(bytes.size() - size_t(failure.completed), size_t(std::numeric_limits<ssize_t>::max()));
            const ssize_t count = Ops::write(fd, bytes.data() + failure.completed, amount);
            const int write_error = errno; // 必须早于close、格式化或其他SDK调用。
            if (count < 0 && write_error == EINTR) {
                continue;
            }
            if (count <= 0 || uint64_t(count) > amount) {
                failed = true;
                failure.error = count < 0 ? write_error : EIO;
                failure.error_source = count < 0 ? "sdk" : count == 0 ? "zero-progress" : "invalid-progress";
                break;
            }
            failure.completed += uint64_t(count);
        }
        const int closed = Ops::close(fd); // 即使失败也不重试同一整数FD。
        const int close_error = errno;
        if (closed != 0) {
            if (failed) {
                failure.secondary_close_error = close_error;
            } else {
                failed = true;
                failure.operation = TraceOperation::close;
                failure.error = close_error;
            }
        }
        if (failed) {
            fail_owned(trace_io_error(path, failure));
        }
    }
} // namespace detail
/** @brief 写出完整诊断数组，保留部分文件及原SDK errno供失败定位，不回滚已写字节。
 * @param path 独占的新文件。 @param bytes 完整字节范围，允许空数组。
 * @throws Failure 无效路径或结构化I/O主错；目标已有对象时不覆盖。
 */
inline void write_trace_bytes(const std::filesystem::path& path, std::span<const std::byte> bytes) {
    detail::write_trace_using<detail::PosixTraceOperations>(path, bytes);
}
} // namespace engine::cli_output
