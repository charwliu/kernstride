/** @file
 * @brief 在显式临时小型HFS/APFS映像上验证生产输出助手的真实ENOSPC；默认不运行，也不访问模型或GPU。
 */
#include <algorithm>
#include <array>
#include <cerrno>
#include <cstdio>
#include <cstring>
#include <dlfcn.h>
#include <fcntl.h>
#include <format>
#include <fstream>
#include <iterator>
#include <optional>
#include <print>
#include <sys/mount.h>
#include <sys/resource.h>
#include <unistd.h>
#include "kernstride/json.hpp"
#include "enospc_injection.hpp"
#include "generation_output.hpp"
#include "runtime_provider.hpp"

namespace {
using namespace engine;
namespace fs = std::filesystem;
using V = json::Value; ///< 实际观察记录；失败尝试也必须先保存。
using namespace engine::test::enospc;
/** @brief 限定借用路径、描述符和stdio句柄的观察状态寿命，异常退出也解除武装。 */
struct HookReset {
    /** @brief 从空状态开始一个独占测试作用域。 */
    HookReset() noexcept {
        hook = {};
    }
    /** @brief 在被借用的路径和描述符销毁之前清空全部观察状态。 */
    ~HookReset() noexcept {
        hook = {};
    }
    /** @brief 禁止复制观察作用域。 @param other 原作用域。 */
    HookReset(const HookReset& other) = delete;
    /** @brief 禁止复制赋值。 @param other 原作用域。 @return 不可用。 */
    HookReset& operator=(const HookReset& other) = delete;
};
/** @brief SDK文件描述符的独占所有者。 */
struct Descriptor {
    int value = -1; ///< 已拥有的普通文件描述符。
    /** @brief 接管打开结果。 @param fd SDK打开结果。 */
    explicit Descriptor(int fd) : value(fd) {
    }
    /** @brief 关闭且不抛出。 */
    ~Descriptor() noexcept {
        if (value >= 0) {
            ::close(value);
        }
    }
    /** @brief 禁止复制所有权。 @param other 原对象。 */
    Descriptor(const Descriptor& other) = delete;
    /** @brief 禁止复制赋值。 @param other 原对象。 @return 不可用。 */
    Descriptor& operator=(const Descriptor& other) = delete;
    /** @brief 显式关闭，防止删除填充文件后仍持有其块。
     * @return SDK状态；失败时errno保持。 */
    int close() noexcept {
        return value >= 0 ? ::close(std::exchange(value, -1)) : 0;
    }
};
/** @brief 检查32个小写十六进制字符。 @param text 随机控制标记。 @return 是否严格匹配。 */
bool nonce_valid(std::string_view text) {
    return text.size() == 32 &&
           std::ranges::all_of(text, [](char c) { return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f'); });
}
/** @brief 读取有界的小控制文件或测试清单。
 * @param path 普通文件。 @param limit 最大允许字节。 @return 完整原字节。 */
std::string read(const fs::path& path, uint64_t limit) {
    std::error_code error;
    const auto size = fs::file_size(path, error);
    require(!error && size <= limit, ErrorCode::invalid_argument, "Unexpected control file size");
    std::ifstream file(path, std::ios::binary);
    require(file.is_open(), ErrorCode::io, "Cannot read ENOSPC control");
    std::string bytes{std::istreambuf_iterator<char>(file), {}};
    require(!file.bad() && bytes.size() == size, ErrorCode::io, "ENOSPC control read incomplete");
    return bytes;
}
/** @brief 在创建任何文件之前核对挂载根、设备、容量、文件系统和随机标记。
 * @param volume 控制器独占的/private/tmp/muser-output-enospc-NONCE/volume。
 * @param device 控制器从挂载结果取得的设备源。 @param nonce 新建映像的随机标记。
 * @return SDK文件系统信息；所有拒绝在写入之前发生。 */
struct statfs guard(const fs::path& volume, std::string_view device, std::string_view nonce) {
    require(nonce_valid(nonce) && device.starts_with("/dev/disk") && device.size() > 9 &&
                device.find('\0') == std::string_view::npos,
            ErrorCode::invalid_argument,
            "Expected explicit temporary image identity");
    const auto expected = fs::path("/private/tmp") / ("muser-output-enospc-" + std::string(nonce)) / "volume";
    require(volume == expected && volume.native().find('\0') == std::string::npos,
            ErrorCode::invalid_argument,
            "Expected nonce-bound temporary mount root");
    std::error_code error;
    const auto canonical = fs::canonical(volume, error);
    require(!error && canonical == volume, ErrorCode::invalid_argument, "Temporary mount root is absent or aliased");
    struct statfs info{}, host{};
    require(::statfs(volume.c_str(), &info) == 0 && ::statfs("/", &host) == 0,
            ErrorCode::invalid_argument,
            "Cannot inspect expected image mount");
    const auto total = checked_mul(info.f_blocks, info.f_bsize);
    require(fs::path(info.f_mntonname) == volume && std::string_view(info.f_mntfromname) == device &&
                std::string_view(info.f_fstypename) == (apfs_selected ? "apfs" : "hfs") &&
                !(info.f_flags & MNT_RDONLY) &&
                (info.f_fsid.val[0] != host.f_fsid.val[0] || info.f_fsid.val[1] != host.f_fsid.val[1]) &&
                total >= 4 * 1024 * 1024 && total <= (apfs_selected ? maximum_volume_bytes : 32 * 1024 * 1024),
            ErrorCode::invalid_argument,
            "Expected distinct writable bounded image of explicitly selected filesystem");
    const auto marker = volume / ".engine-output-enospc";
    require(fs::symlink_status(marker, error).type() == fs::file_type::regular && !error && read(marker, 32) == nonce,
            ErrorCode::invalid_argument,
            "Image control marker differs");
    struct rlimit limit{};
    require(::getrlimit(RLIMIT_FSIZE, &limit) == 0 && (limit.rlim_cur == RLIM_INFINITY || limit.rlim_cur >= 2 * total),
            ErrorCode::invalid_argument,
            "File-size budget would mask real ENOSPC");
    return info;
}
/** @brief 输出并刷出原始尝试记录，发生后续严格校验错误仍保留。
 * @param record 原始字段。 */
void emit(V record) {
    std::println("{}", json::dump(record));
    require(std::fflush(stdout) == 0, ErrorCode::io, "Cannot preserve ENOSPC observation");
}
/** @brief 自检实际libc++间接调用命中interpose；只创建自己的4字节文件，不填充任何卷。 */
void self_check() {
    char pattern[] = "/private/tmp/muser-enospc-hook-XXXXXX";
    const auto* created = ::mkdtemp(pattern);
    require(created, ErrorCode::io, "Cannot create private hook control");
    const fs::path root(created), target = root / "counter";
    const auto path = target.string();
    const HookReset reset;
    hook.count_only = true;
    hook.path = path.c_str();
    hook.armed = true;
    try {
        {
            auto file = cli_output::new_file(target);
            file.write("keep", 4);
            file.close();
        }
        hook.armed = false;
        const bool exact = read(target, 4) == "keep";
        const auto calls = hook.calls;
        const bool exclusive = hook.exclusive_mode;
        require(fs::remove_all(root) > 0, ErrorCode::io, "Cannot clean hook control");
        emit(V(V::Object{{"event", V(std::string("hook_self_check"))},
                         {"calls", json::number(calls)},
                         {"exclusive_mode", V(exclusive)},
                         {"exact_four_bytes", V(exact)},
                         {"write_calls", json::number(hook.write_calls)},
                         {"close_calls", json::number(hook.close_calls)},
                         {"no_fill", V(hook.fill.bytes == 0 && !hook.fill.one_byte_ENOSPC)}}));
        require(calls == 1 && exclusive && exact && hook.fill.bytes == 0 && hook.write_calls > 0 &&
                    hook.write_requested == 4 && hook.write_returned == 4 && hook.close_calls == 1 &&
                    hook.close_result == 0,
                ErrorCode::io,
                "Actual libc++ fopen interpose did not hit exactly once");
    }
    catch (...) {
        hook.armed = false;
        std::error_code error;
        fs::remove_all(root, error);
        throw;
    }
}
/** @brief 在空间充足时验证同一生产清单助手，避免把不支持的文件系统当作故障通过。
 * @param root 全新目录。 @param pending Qwen固定临时名。 */
void positive(const fs::path& root, std::string_view pending) {
    cli_output::reserve_directory(root);
    const std::string content = "{\"enospc_recovery\":true}\n";
    cli_output::publish_manifest(root, content, pending);
    require(read(root / "manifest.json", 128) == content && !fs::exists(root / pending),
            ErrorCode::io,
            "Normal manifest publication differs");
    require(fs::remove_all(root) > 0, ErrorCode::io, "Cannot remove owned positive control");
}
/** @brief 一种生产流或清单发布操作在真实空间耗尽时失败，并在回收空间后恢复。
 * @param volume 已严格核对的挂载根。 @param bytes 该卷总容量。 @param index 全新案例号。
 * @param kind 0直接大写、1缓冲关闭、2大清单、3小清单。 @param pending 实际CLI临时名称。
 * @return 本例完整记录；失败前也输出attempt事件。 */
V exercise(const fs::path& volume, uint64_t bytes, uint64_t index, unsigned kind, std::string_view pending) {
    const auto root = volume / std::format("case-{}", index);
    positive(volume / std::format("before-{}", index), pending);
    cli_output::reserve_directory(root);
    const auto sentinel = root / "sentinel";
    {
        auto file = cli_output::new_file(sentinel);
        file.write("keep", 4);
        file.close();
    }
    std::optional<std::ofstream> stream;
    if (kind < 2) {
        stream.emplace(cli_output::new_file(root / "output.bytes"));
    } else {
        // 预留并释放同名目录项空间；实际生产发布仍须自己独占创建临时文件。
        {
            auto reservation = cli_output::new_file(root / pending);
            reservation.close();
        }
        require(fs::remove(root / pending), ErrorCode::io, "Cannot release owned pending directory slot");
    }
    const auto filler_path = root / "filler";
    Descriptor filler(::open(filler_path.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW, 0600));
    require(filler.value >= 0, ErrorCode::io, "Cannot create owned filler");
    require(same_volume(filler.value, filler.value, allowed_volume), ErrorCode::io, "Filler volume identity changed");
    const auto secondary_path = root / "filler-secondary";
    Descriptor secondary(apfs_selected ? ::open(secondary_path.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW, 0600)
                                       : -1);
    require(!apfs_selected || (secondary.value >= 0 && same_volume(filler.value, secondary.value, allowed_volume)),
            ErrorCode::io,
            "Cannot create APFS secondary filler on expected volume");
    const std::string large(65536, 'x');
    FillResult filled;
    const auto pending_path = (root / pending).string();
    const HookReset reset;
    if (kind < 2) {
        filled = fill_volume(filler.value, secondary.value, bytes);
    } else {
        hook.path = pending_path.c_str();
        hook.filler = filler.value;
        hook.secondary_filler = secondary.value;
        hook.bound = bytes;
        hook.expected = allowed_volume;
        hook.armed = true;
    }
    bool ios_failure = false, buffered_good = false, unexpected_success = false;
    int observed = 0;
    std::string unexpected;
    try {
        errno = 0;
        if (kind == 0) {
            stream->write(large.data(), static_cast<std::streamsize>(large.size()));
        } else if (kind == 1) {
            stream->write("x", 1);
            buffered_good = stream->good();
            errno = 0;
            stream->close();
        } else {
            cli_output::publish_manifest(root, kind == 2 ? std::string_view(large) : std::string_view("{}\n"), pending);
        }
        unexpected_success = true;
    }
    catch (const std::ios_base::failure&) {
        observed = errno;
        ios_failure = true;
    }
    catch (const std::exception& error) {
        observed = errno;
        unexpected = error.what();
    }
    hook.armed = false;
    if (kind >= 2) {
        filled = hook.fill;
    }
    struct statfs full{};
    require(::statfs(volume.c_str(), &full) == 0, ErrorCode::io, "Cannot observe full image");
    V attempt(V::Object{{"event", V(std::string("attempt"))},
                        {"case", json::number(index)},
                        {"kind", json::number(uint64_t(kind))},
                        {"pending_name", V(std::string(pending))},
                        {"filler_ENOSPC", V(filled.error == ENOSPC)},
                        {"filler_one_byte_ENOSPC", V(filled.one_byte_ENOSPC)},
                        {"filler_bytes", json::number(filled.bytes)},
                        {"secondary_filler_bytes", json::number(filled.secondary_bytes)},
                        {"secondary_filler_one_byte_ENOSPC", V(filled.secondary_one_byte_ENOSPC)},
                        {"filler_safety_bound", V(filled.safety_bound)},
                        {"post_open_hook_calls", json::number(hook.calls)},
                        {"post_open_hook_error", json::number(int64_t(hook.hook_error))},
                        {"SDK_write_calls", json::number(hook.write_calls)},
                        {"SDK_write_requested", json::number(hook.write_requested)},
                        {"SDK_write_returned", json::number(hook.write_returned)},
                        {"SDK_write_failure_errno", json::number(int64_t(hook.write_failure_errno))},
                        {"SDK_close_calls", json::number(hook.close_calls)},
                        {"SDK_close_result", json::number(int64_t(hook.close_result))},
                        {"SDK_close_errno", json::number(int64_t(hook.close_errno))},
                        {"post_open_exclusive_mode", V(hook.exclusive_mode)},
                        {"available_blocks_after_fill", json::number(uint64_t(full.f_bavail))},
                        {"zero_available_blocks_required", V(!apfs_selected)},
                        {"helper_ios_failure", V(ios_failure)},
                        {"helper_errno", json::number(int64_t(observed))},
                        {"buffered_write_good", V(buffered_good)},
                        {"unexpected_success", V(unexpected_success)},
                        {"unexpected_error", V(unexpected)},
                        {"final_manifest_exists", V(fs::exists(root / "manifest.json"))}});
    emit(attempt);
    stream.reset();
    const bool manifest_phase =
        kind < 2 ||
        (kind == 2 ? hook.write_requested == large.size() && hook.write_returned < hook.write_requested &&
                         hook.write_failure_errno == ENOSPC
                   : hook.write_requested == 3 && hook.write_returned == 3 && hook.write_failure_errno == 0 &&
                         hook.close_calls == 1 && hook.close_result == EOF && hook.close_errno == ENOSPC);
    // APFS实测在f_bavail仍非零时一字节真实写入及生产输出均返回ENOSPC；不把统计块数等同可写承诺。
    // HFS原合同仍要求零可用块；两文件系统都必须实际观察一字节及助手的ENOSPC。
    require(manifest_phase && (apfs_selected ? filled.secondary_one_byte_ENOSPC : full.f_bavail == 0) &&
                filled.one_byte_ENOSPC && filled.error == ENOSPC && !filled.safety_bound && filled.bytes <= bytes &&
                (kind < 2 || (hook.calls == 1 && hook.hook_error == 0 && hook.exclusive_mode)) && ios_failure &&
                observed == ENOSPC && !unexpected_success && unexpected.empty() && (kind != 1 || buffered_good) &&
                !fs::exists(root / "manifest.json") && read(sentinel, 4) == "keep",
            ErrorCode::io,
            "Production output did not fail as required on real ENOSPC");
    require(filler.close() == 0 && fs::remove(filler_path), ErrorCode::io, "Cannot reclaim owned image space");
    require(!apfs_selected || (secondary.close() == 0 && fs::remove(secondary_path)),
            ErrorCode::io,
            "Cannot reclaim owned APFS secondary filler");
    positive(volume / std::format("recovery-{}", index), pending);
    require(fs::remove_all(root) > 0, ErrorCode::io, "Cannot clean owned completed case");
    auto& fields = std::get<V::Object>(attempt.data);
    fields["event"] = V(std::string("case_passed"));
    fields.emplace("reclaimed_space_and_published_again", V(true));
    emit(attempt);
    return attempt;
}
} // namespace
/** @brief 仅显式控制的小型临时映像可执行填满；--check只读核验。
 * @param argc 参数数。 @param argv [--apfs] [--check] VOLUME DEVICE NONCE；--help不读文件。
 * @return 全部八例零；身份/参数拒绝二，实际故障不符一。 */
int main(int argc, char** argv) {
    try {
        if (argc == 2 && std::string_view(argv[1]) == "--help") {
            std::println("ks_generation_enospc_probe [--apfs] [--check] "
                         "/private/tmp/muser-output-enospc-NONCE/volume DEVICE NONCE\n"
                         "Explicit bounded HFS image, or APFS with --apfs only; --check never creates or fills files. "
                         "No model/GPU.");
            return std::fflush(stdout) == 0 ? 0 : 1;
        }
        if (argc == 2 && std::string_view(argv[1]) == "--hook-self-check") {
            engine::test::verify_runtime_providers(KS_EXPECTED_LLVM_ROOT, stderr, "");
            self_check();
            return 0;
        }
        int base = 1;
        apfs_selected = argc > base && std::string_view(argv[base]) == "--apfs";
        base += int(apfs_selected);
        const bool check_only = argc > base && std::string_view(argv[base]) == "--check";
        base += int(check_only);
        require(argc == base + 3, ErrorCode::invalid_argument, "Expected explicit volume, device and nonce");
        const fs::path volume(argv[base]);
        require(sdk_open() && sdk_open() != nullptr, ErrorCode::unsupported, "Cannot resolve actual SDK fopen");
        const auto info = guard(volume, argv[base + 1], argv[base + 2]);
        engine::test::verify_runtime_providers(KS_EXPECTED_LLVM_ROOT, stderr, "");
        allowed_volume = info.f_fsid;
        Dl_info provider{};
        require(::dladdr(reinterpret_cast<const void*>(sdk_open()), &provider) != 0 && provider.dli_fname,
                ErrorCode::unsupported,
                "Cannot identify actual fopen provider");
        const auto bytes = checked_mul(info.f_blocks, info.f_bsize);
        emit(V(V::Object{{"event", V(std::string("guard_passed"))},
                         {"volume", V(volume.string())},
                         {"device", V(std::string(info.f_mntfromname))},
                         {"filesystem", V(std::string(info.f_fstypename))},
                         {"total_bytes", json::number(bytes)},
                         {"check_only", V(check_only)},
                         {"actual_fopen_provider", V(std::string(provider.dli_fname))},
                         {"post_open_fill_test_process_only", V(true)}}));
        if (check_only) {
            return 0;
        }
        V::Array cases;
        for (auto pending : {"manifest.pending", "manifest.json.pending"}) {
            for (unsigned kind = 0; kind < 4; ++kind) {
                cases.push_back(exercise(volume, bytes, cases.size(), kind, pending));
            }
        }
        emit(V(V::Object{{"event", V(std::string("complete"))},
                         {"cases", V(std::move(cases))},
                         {"model_or_GPU_execution", V(false)},
                         {"host_file_size_limit_modified", V(false)}}));
        return 0;
    }
    catch (const Failure& error) {
        std::println(stderr, "{}: {}", error_name(error.error.code), error.what());
        return error.error.code == ErrorCode::invalid_argument ? 2 : 1;
    }
    catch (const std::exception& error) {
        std::println(stderr, "{}", error.what());
        return 1;
    }
}
