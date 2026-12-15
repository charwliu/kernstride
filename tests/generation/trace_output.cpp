/** @file
 * @brief Boost.UT验证Qwen诊断数组的独占POSIX写出、原errno和一次关闭；无模型或设备。
 */
#include "trace_output.hpp"
#include <array>
#include <boost/ut.hpp>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <print>
#include <string>

namespace {
using namespace engine;
using namespace boost::ut;
namespace fs = std::filesystem;

/** @brief 独占的小型临时目录，析构只清理自己创建的文件。 */
struct Directory {
    fs::path path; ///< 本测试独占的根。
    /** @brief 通过真实mkdtemp创建，不调用卷工具。 */
    Directory() {
        char pattern[] = "/private/tmp/trace-output-cpu-XXXXXX";
        const auto* created = ::mkdtemp(pattern);
        require(created != nullptr, ErrorCode::io, "Cannot create CPU trace fixture");
        path = created;
    }
    /** @brief 不抛出地清理测试拥有的小目录。 */
    ~Directory() noexcept {
        std::error_code error;
        fs::remove_all(path, error);
    }
};

/** @brief 一次注入的write返回值和立即errno；正值仍真正写入小文件。 */
struct Action {
    ssize_t result = 0; ///< 原调用返回值。
    int error = 0;      ///< 注入的立即errno。
};

/** @brief 固定容量、无分配的测试操作账本。 */
struct State {
    std::array<Action, 8> actions{};    ///< 预先准备的write脚本。
    size_t action_count = 0;            ///< 有效脚本长度。
    size_t opens = 0;                   ///< open调用次数。
    size_t writes = 0;                  ///< write调用次数。
    size_t closes = 0;                  ///< close调用次数。
    int open_flags = 0;                 ///< 实际传入open的标志。
    mode_t open_mode = 0;               ///< 实际传入open的权限。
    int open_error = 0;                 ///< 非零时模拟open失败，不创建文件。
    int close_error = 0;                ///< 真实关闭后返回该错误，模拟模糊关闭结果。
    int fd = -1;                        ///< 原open返回的描述符。
    const std::byte* base = nullptr;    ///< 原输入首字节，仅用于记录指针偏移。
    std::array<size_t, 8> amounts{};    ///< 每次write请求长度。
    std::array<ptrdiff_t, 8> offsets{}; ///< 每次write相对原输入的位置。
};

State* active = nullptr; ///< 当前单线程测试的私有注入状态，不影响生产默认Ops。

/** @brief 严格noexcept的私有Ops；所有拥有FD最后仍由真实close消耗。 */
struct Operations {
    /** @brief 打开真实临时文件，或返回预定open错误。
     * @param path 原路径。 @param flags 原标志。 @param mode 原权限。
     * @return 原SDK结果或注入的-1。
     */
    static int open(const char* path, int flags, mode_t mode) noexcept {
        ++active->opens;
        active->open_flags = flags;
        active->open_mode = mode;
        if (active->open_error != 0) {
            errno = active->open_error;
            return -1;
        }
        active->fd = ::open(path, flags, mode);
        return active->fd;
    }
    /** @brief 记录每次请求并执行有限脚本，正进度写入真实文件。
     * @param fd 已拥有FD。 @param data 当前源字节。 @param bytes 剩余请求长度。
     * @return 真实写入或预定故障结果。
     */
    static ssize_t write(int fd, const void* data, size_t bytes) noexcept {
        const size_t index = active->writes++;
        if (index < active->amounts.size()) {
            active->amounts[index] = bytes;
            active->offsets[index] = static_cast<const std::byte*>(data) - active->base;
        }
        if (index >= active->action_count) {
            return ::write(fd, data, bytes);
        }
        const auto action = active->actions[index];
        if (action.result <= 0 || uint64_t(action.result) > bytes) {
            errno = action.error;
            return action.result;
        }
        return ::write(fd, data, size_t(action.result));
    }
    /** @brief 只关闭一次；先真正释放再模拟错误，测试不会遗留FD。
     * @param fd 已拥有FD。 @return 原结果或注入的模糊失败。
     */
    static int close(int fd) noexcept {
        ++active->closes;
        const auto result = ::close(fd);
        if (active->close_error != 0) {
            errno = active->close_error;
            return -1;
        }
        return result;
    }
};

/** @brief 设置私有脚本并保证失败退出时也恢复注入指针。 */
struct Injection {
    State* previous; ///< 进入作用域前的注入指针。
    /** @brief 安装本次状态。 @param state 当前测试状态。 */
    explicit Injection(State& state) : previous(active) {
        active = &state;
    }
    /** @brief 无条件恢复，不访问SDK。 */
    ~Injection() noexcept {
        active = previous;
    }
};

constexpr std::array<std::byte, 8> payload{std::byte{0},
                                           std::byte{1},
                                           std::byte{0xff},
                                           std::byte{3},
                                           std::byte{4},
                                           std::byte{5},
                                           std::byte{0},
                                           std::byte{7}}; ///< 固定小字节数组。

/** @brief 读取本测试的小普通文件，不涉及模型或历史数组。
 * @param path 测试文件。 @return 完整原字节。
 */
std::string read(const fs::path& path) {
    std::ifstream stream(path, std::ios::binary);
    expect(stream.is_open()) << fatal;
    return {std::istreambuf_iterator<char>(stream), {}};
}

/** @brief 独立编码预期路径，不调用被测路径hex函数。
 * @param path 原生路径。 @return 小写十六进制。
 */
std::string hex(const fs::path& path) {
    std::string result;
    for (unsigned char byte : path.native()) {
        result += "0123456789abcdef"[byte / 16];
        result += "0123456789abcdef"[byte % 16];
    }
    return result;
}

/** @brief attempt边界获取原io错误，并解析其同一拥有型消息。
 * @tparam F 操作类型。 @param operation 被测操作。 @return 结构化原诊断。
 */
template <class F>
json::Value io_record(F&& operation) {
    const auto result = attempt([&] {
        operation();
        return true;
    });
    expect(!result.has_value()) << fatal;
    expect(result.error().code == ErrorCode::io) << fatal;
    constexpr std::string_view prefix = "Trace output failed: ";
    expect(result.error().message.starts_with(prefix)) << fatal;
    auto parsed = json::parse(std::string_view(result.error().message).substr(prefix.size()));
    expect(parsed.has_value()) << fatal;
    expect(parsed->at("schema").string() == "trace-file-io-v1") << fatal;
    expect(parsed->object().size() == 9_u) << fatal;
    return std::move(*parsed);
}

/** @brief 核对errno、进度和路径均来自原操作，没有被关闭错误替代。
 * @param row 原诊断。 @param path 原路径。 @param operation 原阶段。
 * @param error 原errno。 @param completed 实际成功数。 @param secondary 关闭次错。
 * @param source errno来源。 @param requested 原总长度。
 */
void check_record(const json::Value& row, const fs::path& path, std::string_view operation, int error,
                  uint64_t completed, int secondary = 0, std::string_view source = "sdk",
                  uint64_t requested = payload.size()) {
    expect(row.at("operation").string() == operation) << fatal;
    expect(row.at("errno").u64() == uint64_t(error)) << fatal;
    expect(row.at("errno_source").string() == source) << fatal;
    expect(row.at("requested_bytes").u64() == requested) << fatal;
    expect(row.at("completed_bytes").u64() == completed) << fatal;
    expect(row.at("secondary_close_errno").u64() == uint64_t(secondary)) << fatal;
    expect(row.at("path_native_hex").string() == hex(path)) << fatal;
    const auto display = json::valid_utf8(path.native()) ? path.native() : std::string("<non-UTF8 native path>");
    expect(row.at("path").string() == display) << fatal;
}

/** @brief 确认测试脚本真正消耗了原FD。 @param state 已完成操作的账本。 */
void closed_once(const State& state) {
    expect(state.closes == 1_u) << fatal;
    errno = 0;
    expect(::fcntl(state.fd, F_GETFD) == -1 && errno == EBADF) << fatal;
}

/** @brief 小型真实文件与私有Ops故障的完整Boost.UT测试组。 */
suite<"exclusive trace output CPU"> tests = [] {
    "real-exclusive-small-file-and-empty-array"_test = [] {
        Directory root;
        const auto full = root.path / "full", empty = root.path / "empty";
        cli_output::write_trace_bytes(full, payload);
        expect(read(full) == std::string(reinterpret_cast<const char*>(payload.data()), payload.size())) << fatal;
        State state;
        Injection inject(state);
        cli_output::detail::write_trace_using<Operations>(empty, {});
        expect(fs::file_size(empty) == 0_u && state.opens == 1_u && state.writes == 0_u) << fatal;
        closed_once(state);
        expect(state.open_flags == (O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC | O_NOFOLLOW)) << fatal;
        expect(state.open_mode == mode_t{0666}) << fatal;
    };
    "real-existing-file-and-links-never-overwritten"_test = [] {
        Directory root;
        const auto target = root.path / "target", link = root.path / "link", dangling = root.path / "dangling";
        cli_output::write_trace_bytes(target, payload);
        fs::create_symlink(target, link);
        fs::create_symlink(root.path / "absent", dangling);
        for (const auto& path : {target, link, dangling}) {
            const auto row = io_record([&] { cli_output::write_trace_bytes(path, payload); });
            check_record(row, path, "open", EEXIST, 0);
        }
        expect(read(target) == std::string(reinterpret_cast<const char*>(payload.data()), payload.size())) << fatal;
        expect(fs::read_symlink(link) == target && fs::read_symlink(dangling) == root.path / "absent") << fatal;
        expect(!fs::exists(root.path / "absent")) << fatal;
    };
    "native-NUL-rejected-before-any-Ops-or-prefix-file"_test = [] {
        Directory root;
        std::string native = (root.path / "prefix").native();
        native.push_back('\0');
        native += "hidden";
        State state;
        Injection inject(state);
        const auto result = attempt([&] {
            cli_output::detail::write_trace_using<Operations>(fs::path(native), payload);
            return true;
        });
        expect(!result && result.error().code == ErrorCode::invalid_argument) << fatal;
        expect(state.opens == 0_u && state.writes == 0_u && state.closes == 0_u) << fatal;
        expect(!fs::exists(root.path / "prefix")) << fatal;
    };
    "partial-write-and-EINTR-keep-exact-pointer-and-progress"_test = [] {
        Directory root;
        State state;
        state.base = payload.data();
        state.actions = {{{2, 0}, {-1, EINTR}, {1, 0}, {5, 0}}};
        state.action_count = 4;
        Injection inject(state);
        const auto path = root.path / "partial";
        cli_output::detail::write_trace_using<Operations>(path, payload);
        expect(state.writes == 4_u && state.opens == 1_u) << fatal;
        expect(state.amounts[0] == 8_u && state.amounts[1] == 6_u && state.amounts[2] == 6_u && state.amounts[3] == 5_u)
            << fatal;
        expect(state.offsets[0] == 0 && state.offsets[1] == 2 && state.offsets[2] == 2 && state.offsets[3] == 3)
            << fatal;
        expect(read(path) == std::string(reinterpret_cast<const char*>(payload.data()), payload.size())) << fatal;
        closed_once(state);
    };
    "write-ENOSPC-preserves-partial-file-and-secondary-close-errno"_test = [] {
        Directory root;
        State state;
        state.base = payload.data();
        state.actions = {{{3, 0}, {-1, ENOSPC}}};
        state.action_count = 2;
        state.close_error = EINTR;
        Injection inject(state);
        const auto path = root.path / "enospc";
        const auto row = io_record([&] { cli_output::detail::write_trace_using<Operations>(path, payload); });
        check_record(row, path, "write", ENOSPC, 3, EINTR);
        expect(row.at("errno").u64() == 28_u && state.writes == 2_u) << fatal;
        expect(read(path) == std::string(reinterpret_cast<const char*>(payload.data()), 3)) << fatal;
        closed_once(state);
    };
    "zero-and-invalid-progress-are-explicit-EIO-not-stale-errno"_test = [] {
        for (const auto count : {ssize_t{0}, ssize_t{9}}) {
            Directory root;
            State state;
            state.base = payload.data();
            state.actions[0] = {count, EACCES};
            state.action_count = 1;
            Injection inject(state);
            const auto path = root.path / "progress";
            const auto row = io_record([&] { cli_output::detail::write_trace_using<Operations>(path, payload); });
            check_record(row, path, "write", EIO, 0, 0, count == 0 ? "zero-progress" : "invalid-progress");
            expect(state.writes == 1_u && fs::file_size(path) == 0_u) << fatal;
            closed_once(state);
        }
    };
    "close-EINTR-is-once-and-cannot-publish-success"_test = [] {
        Directory root;
        State state;
        state.base = payload.data();
        state.close_error = EINTR;
        Injection inject(state);
        const auto path = root.path / "close";
        const auto row = io_record([&] { cli_output::detail::write_trace_using<Operations>(path, payload); });
        check_record(row, path, "close", EINTR, payload.size());
        expect(read(path).size() == payload.size() && state.writes == 1_u) << fatal;
        closed_once(state);
    };
    "failed-open-does-not-write-or-close"_test = [] {
        Directory root;
        State state;
        state.open_error = EACCES;
        Injection inject(state);
        const auto path = root.path / "open";
        const auto row = io_record([&] { cli_output::detail::write_trace_using<Operations>(path, payload); });
        check_record(row, path, "open", EACCES, 0);
        expect(state.opens == 1_u && state.writes == 0_u && state.closes == 0_u) << fatal;
        expect(!fs::exists(path)) << fatal;
    };
    "real-missing-parent-and-nonUTF8-path-retain-native-bytes"_test = [] {
        Directory root;
        const auto path = root.path / "absent-parent" / fs::path(std::string("raw-") + char(0xff));
        const auto row = io_record([&] { cli_output::write_trace_bytes(path, payload); });
        check_record(row, path, "open", ENOENT, 0);
        expect(row.at("path").string() == "<non-UTF8 native path>") << fatal;
    };
};
} // namespace

/** @brief 只执行CPU小文件及注入Ops测试，失败真实返回非零。 @return Boost.UT原终态。 */
int main() {
    const auto failed = boost::ut::cfg<>.run();
    std::println("Trace output CPU tests: {}", failed ? "FAIL" : "PASS");
    return failed ? 1 : 0;
}
