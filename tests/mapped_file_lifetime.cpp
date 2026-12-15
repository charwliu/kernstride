/** @file
 * @brief 真实文件、fd和Mach映射枚举验证分配失败清理及成功读取不分配，不执行模型或GPU。
 */
#include <array>
#include <cerrno>
#include <charconv>
#include <chrono>
#include <climits>
#include <crt_externs.h>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <future>
#include <libproc.h>
#include <limits>
#include <mach/mach.h>
#include <mach/mach_vm.h>
#include <new>
#include <optional>
#include <print>
#include <spawn.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <thread>
#include <unistd.h>
#include "kernstride/mapped_file.hpp"

namespace {
thread_local unsigned allocation_countdown = UINT_MAX; ///< 指定普通分配次数后拒绝一次。
thread_local bool reject_all = false;                  ///< 成功读取期间拒绝所有普通分配。
thread_local unsigned rejected = 0;                    ///< 实际命中的拒绝次数。
} // namespace
/** @brief 只在本测试进程内拒绝真实普通堆分配。 @param size 字节数。 @return 拥有的存储。 */
void* operator new(std::size_t size) {
    if (reject_all || allocation_countdown == 0) {
        allocation_countdown = UINT_MAX;
        ++rejected;
        throw std::bad_alloc();
    }
    if (allocation_countdown != UINT_MAX) {
        --allocation_countdown;
    }
    if (auto* memory = std::malloc(size ? size : 1)) {
        return memory;
    }
    throw std::bad_alloc();
}
/** @brief 释放普通new存储。 @param memory 存储地址。 */
void operator delete(void* memory) noexcept {
    std::free(memory);
}
/** @brief 释放带大小的普通new存储。 @param memory 存储地址。 @param size 原字节数。 */
void operator delete(void* memory, std::size_t size) noexcept {
    (void)size;
    std::free(memory);
}
namespace {
using namespace engine;
/** @brief 拒绝模式结束后检查外部事实。 @param value 条件。 @param message 失败说明。 */
void check(bool value, std::string_view message) {
    require(!reject_all && allocation_countdown == UINT_MAX && value, ErrorCode::numerical, message);
}
/** @brief 测试进程独占的真实非空文件，使用规范/private/tmp路径便于VM路径核对。 */
struct Temporary {
    char name[64] = "/private/tmp/engine-mapped-lifetime-XXXXXX"; ///< 独占文件名。
    std::filesystem::path path;                                   ///< 在注入故障前构造的稳定路径。
    /** @brief 写入完整8192字节，构造失败时也归还fd并删除本次文件。 */
    Temporary() {
        const int fd = ::mkstemp(name);
        /** @brief 在构造阶段关闭fd，未完成时删除刚创建的文件。 */
        struct Creation {
            int fd;               ///< 创建时获得的fd。
            const char* name;     ///< 当前独占文件名。
            bool success = false; ///< 是否将文件移交Temporary。
            /** @brief 清理本次构造实际拥有的资源。 */
            ~Creation() noexcept {
                if (fd >= 0) {
                    ::close(fd);
                    if (!success) {
                        ::unlink(name);
                    }
                }
            }
        } creation{fd, name};
        check(fd >= 0, "Create exclusive mapping lifetime file");
        std::array<unsigned char, 8192> bytes;
        for (size_t i = 0; i < bytes.size(); ++i) {
            bytes[i] = static_cast<unsigned char>(i);
        }
        check(::write(fd, bytes.data(), bytes.size()) == ssize_t(bytes.size()), "Write complete mapping fixture");
        path = name;
        creation.success = true;
    }
    /** @brief 只删除本对象独占的临时文件。 */
    ~Temporary() noexcept {
        ::unlink(name);
    }
};
/** @brief 单个属于本测试文件的完整VM区间。 */
struct Region {
    mach_vm_address_t address; ///< 实际起点。
    mach_vm_size_t size;       ///< 实际长度。
};
/** @brief 固定存储的映射清单，枚举时不申请C++堆。 */
struct Regions {
    std::array<Region, 16> values{}; ///< 只收集本独占文件，最多16段。
    size_t count = 0;                ///< 实际段数。
};
/** @brief 用SDK查询本进程真实VM映射的文件路径，不推断虚拟内存总量。
 * @param target 独占文件。 @return 本文件的全部映射区间。
 */
Regions regions(const Temporary& target) {
    Regions result;
    mach_vm_address_t address = 0;
    std::array<char, PROC_PIDPATHINFO_MAXSIZE> name;
    natural_t depth = 0;
    for (;;) {
        mach_vm_size_t size = 0;
        vm_region_submap_short_info_data_64_t info{};
        mach_msg_type_number_t count = VM_REGION_SUBMAP_SHORT_INFO_COUNT_64;
        const auto status = ::mach_vm_region_recurse(
            mach_task_self(), &address, &size, &depth, reinterpret_cast<vm_region_recurse_info_t>(&info), &count);
        if (status == KERN_INVALID_ADDRESS) {
            break;
        }
        check(status == KERN_SUCCESS && size > 0, "Enumerate actual process VM regions");
        if (info.is_submap) {
            ++depth;
            continue;
        }
        name[0] = '\0';
        // 仅查询外部pager支持的文件对象，避免遍历ASan巨大匿名影子区的文件路径。
        if (info.external_pager && ::proc_regionfilename(::getpid(), address, name.data(), uint32_t(name.size())) > 0 &&
            std::string_view(name.data(), ::strnlen(name.data(), name.size())) == target.path.native()) {
            check(result.count < result.values.size(), "Bound exclusive file mapping inventory");
            result.values[result.count++] = {address, size};
        }
        check(address <= UINT64_MAX - size, "VM region enumeration must advance without overflow");
        address += size;
    }
    return result;
}
/** @brief 单个故障点的实际资源事实和子进程退出类别。 */
struct Case {
    bool succeeded;         ///< 是否完整创建映射。
    bool fd_leaked;         ///< 下层操作返回后是否遗留实际fd。
    size_t mappings_leaked; ///< 最后一个拥有者销毁后，仍报告本文件的VM区间数。
    unsigned exit_code;     ///< 0成功、10健康拒绝、11/12/13为fd/映射/两者泄漏。
};
/** @brief 在独立进程中拒绝指定分配；仅精确的已知mmap指针被主动解除。
 * @param ordinal 拒绝之前允许的普通分配次数。 @return 实际资源事实。
 */
Case allocation_case(unsigned ordinal) {
    Temporary target;
    check(regions(target).count == 0, "No fixture mapping before positive control");
    const int slot = ::open(target.name, O_RDONLY | O_CLOEXEC);
    check(slot >= 0, "Probe next free fd slot");
    struct stat expected{};
    check(::fstat(slot, &expected) == 0, "Observe own fd probe identity");
    void* control = ::mmap(nullptr, 8192, PROT_READ, MAP_PRIVATE, slot, 0);
    check(control != MAP_FAILED && regions(target).count > 0, "SDK identifies an actual known live file mapping");
    // VM枚举区间可能合并；只解除本次mmap返回的精确指针和长度。
    check(::munmap(control, 8192) == 0 && regions(target).count == 0, "Release exact positive-control mapping");
    check(::close(slot) == 0, "Release owned fd probe before injection");
    const auto before = rejected;
    allocation_countdown = ordinal;
    auto result = MappedFile::open(target.path);
    allocation_countdown = UINT_MAX;
    if (!result) {
        check(result.error().code == ErrorCode::resource_limit && rejected == before + 1,
              "Actual allocation rejection returns resource_limit");
    } else {
        check(rejected == before && (*result)->size() == 8192, "First no-rejection open succeeds completely");
        check(regions(target).count > 0, "SDK identifies the live owned fixture mapping");
        const auto data = (*result)->slice(0, 8192);
        for (size_t i = 0; i < data.size(); ++i) {
            check(std::to_integer<unsigned char>(data[i]) == static_cast<unsigned char>(i), "Mapped bytes unchanged");
        }
    }
    const bool succeeded = bool(result);
    errno = 0;
    const int flags = ::fcntl(slot, F_GETFD);
    const bool fd_leaked = flags >= 0;
    if (fd_leaked) {
        struct stat actual{};
        check(::fstat(slot, &actual) == 0 && actual.st_dev == expected.st_dev && actual.st_ino == expected.st_ino,
              "Observed leaked descriptor belongs to this exclusive test file");
    } else {
        check(errno == EBADF, "Successful or rejected open must close its fd");
    }
    result = std::shared_ptr<const MappedFile>{};
    const auto leaked = regions(target);
    const unsigned exit_code = fd_leaked || leaked.count ? 10 + unsigned(fd_leaked) + 2 * unsigned(leaked.count != 0)
                               : succeeded               ? 0
                                                         : 10;
    return {succeeded, fd_leaked, leaked.count, exit_code};
}
/** @brief 用posix_spawn隔离每个故障点，等待真实终态；遗留VM仅由子进程退出回收。
 * @param executable 当前测试程序。 @param ordinal 分配序号。 @return 指定子进程的实际退出码。
 */
unsigned run_case(char* executable, unsigned ordinal) {
    char mode[] = "--allocation";
    std::array<char, 16> number{};
    const auto parsed = std::to_chars(number.data(), number.data() + number.size() - 1, ordinal);
    check(parsed.ec == std::errc{}, "Encode child allocation ordinal");
    *parsed.ptr = '\0';
    char* arguments[]{executable, mode, number.data(), nullptr};
    pid_t child = 0;
    check(::posix_spawn(&child, executable, nullptr, nullptr, arguments, *_NSGetEnviron()) == 0,
          "Start isolated real allocation case");
    int status = 0;
    pid_t waited;
    do {
        waited = ::waitpid(child, &status, 0);
    }
    while (waited < 0 && errno == EINTR);
    check(waited == child && WIFEXITED(status), "Observe actual child exit, not a progress marker");
    return unsigned(WEXITSTATUS(status));
}
/** @brief 遍历到第一次没有拒绝的成功，核对所有实际故障点并保留每个子进程事实。
 * @param executable 当前测试程序。
 */
void allocation_lifetime(char* executable) {
    unsigned fd_leaks = 0, mapping_leaks = 0, attempts = 0;
    bool succeeded = false;
    for (unsigned ordinal = 0; ordinal < 64; ++ordinal) {
        const unsigned code = run_case(executable, ordinal);
        ++attempts;
        check(code == 0 || (code >= 10 && code <= 13), "Allocation child uses a specified exit category");
        fd_leaks += unsigned(code == 11 || code == 13);
        mapping_leaks += unsigned(code == 12 || code == 13);
        if (code == 0) {
            succeeded = true;
            break;
        }
    }
    std::println("mapped lifetime: attempts={} fd_leak_cases={} mapping_leak_cases={} success={}",
                 attempts,
                 fd_leaks,
                 mapping_leaks,
                 succeeded);
    check(succeeded && fd_leaks == 0 && mapping_leaks == 0, "Every allocation failure must release both fd and mmap");
}
/** @brief 真实映射与游标的成功切片在持续拒绝分配时仍保持字节和位置。 */
void allocation_free_reads() {
    Temporary target;
    auto file = MappedFile::open(target.path);
    check(bool(file), "Open fixture before read allocation rejection");
    const auto before = rejected;
    bool escaped = false;
    uint64_t position = 0;
    size_t length = 0;
    reject_all = true;
    try {
        const auto bytes = (*file)->slice(0, 8192);
        Cursor cursor(bytes);
        const auto part = cursor.take(16);
        const auto tail = (*file)->slice(8192, 0);
        position = cursor.position();
        length = part.size() + tail.size();
    }
    catch (const std::bad_alloc&) {
        escaped = true;
    }
    reject_all = false;
    check(!escaped && rejected == before && position == 16 && length == 16,
          "Successful mapped slice and Cursor take must not allocate a diagnostic");
}
/** @brief 核对实际越界错误、未推进位置及最大无符号长度，保持既有说明。 */
void bounds_regression() {
    Temporary target;
    auto file = MappedFile::open(target.path);
    check(bool(file), "Open file for original boundary contract");
    const auto expected = std::format("File slice out of bounds: {}", target.path.native());
    for (const auto [offset, length] :
         std::array<std::pair<uint64_t, uint64_t>, 4>{{{8193, 0}, {8192, 1}, {UINT64_MAX, 1}, {0, UINT64_MAX}}}) {
        auto result = attempt([&] { return (*file)->slice(offset, length); });
        check(!result && result.error().code == ErrorCode::bounds && result.error().message == expected,
              "Original mapped range error code/text preserved without unsigned wraparound");
    }
    Cursor cursor((*file)->slice(0, 4));
    check(cursor.take(3).size() == 3, "Read valid cursor prefix");
    for (const uint64_t length : {uint64_t{2}, UINT64_MAX}) {
        auto result = attempt([&] { return cursor.take(length); });
        check(!result && result.error().code == ErrorCode::bounds &&
                  result.error().message == "Truncated binary input at 3" && cursor.position() == 3,
              "Rejected Cursor take preserves original position and diagnostic");
    }
    check(cursor.take(1).size() == 1 && cursor.take(0).empty() && cursor.position() == 4,
          "Exact end and empty reads remain valid");
    const auto missing = target.path.native() + "-missing";
    auto unavailable = MappedFile::open(missing);
    check(!unavailable && unavailable.error().code == ErrorCode::io &&
              unavailable.error().message == std::format("open {}: {}", missing, std::strerror(ENOENT)),
          "Open error keeps actual ENOENT and original diagnostic format");
}
/** @brief FIFO及其符号链接在没有写端时必须返回错误；超时后用本FIFO写端解除旧实现阻塞。 */
void nonregular_inputs() {
    Temporary fifo;
    Temporary alias;
    check(::unlink(fifo.name) == 0 && ::mkfifo(fifo.name, 0600) == 0, "Create owned FIFO without writer");
    check(::unlink(alias.name) == 0 && ::symlink(fifo.name, alias.name) == 0, "Create owned link to FIFO");
    for (const auto* path : {&fifo.path, &alias.path}) {
        std::promise<Result<std::shared_ptr<const MappedFile>>> completion;
        auto result = completion.get_future();
        std::jthread reader([&] {
            try {
                completion.set_value(MappedFile::open(*path));
            }
            catch (...) {
                completion.set_exception(std::current_exception());
            }
        });
        bool ready = false;
        std::optional<Result<std::shared_ptr<const MappedFile>>> value;
        {
            /** @brief 只解除当前测试FIFO的阻塞并等待本线程，断言失败也不遗留后台任务。 */
            struct Join {
                std::jthread& reader;              ///< 当前唯一读取线程。
                const std::filesystem::path& fifo; ///< 本次创建且保持存在的FIFO。
                /** @brief 观察结束后提供本地写端，兼容未修复实现并正常join。 */
                ~Join() noexcept {
                    const int release = ::open(fifo.c_str(), O_RDWR | O_NONBLOCK | O_CLOEXEC);
                    if (release < 0) {
                        std::terminate();
                    }
                    reader.join();
                    ::close(release);
                }
            } join{reader, fifo.path};
            ready = result.wait_for(std::chrono::seconds(2)) == std::future_status::ready;
            if (ready) {
                value = result.get();
            }
        }
        check(ready && value && !*value && value->error().code == ErrorCode::invalid_format,
              "FIFO and its symlink must reject before any writer exists");
    }
    Temporary regular;
    check(::unlink(alias.name) == 0 && ::symlink(regular.name, alias.name) == 0,
          "Replace own link with regular target");
    auto mapped = MappedFile::open(alias.path);
    check(mapped && (*mapped)->size() == 8192 && (*mapped)->slice(0, 8192)[1] == std::byte{1},
          "Nonblocking open preserves ordinary file symlink and mapped bytes");
}
} // namespace
/** @brief 执行实际资源生命周期和成功读取检查。 @param argc 参数数。 @param argv 子进程测试模式。 @return 通过0，否则1。
 */
int main(int argc, char** argv) {
    try {
        if (argc == 3 && std::string_view(argv[1]) == "--allocation") {
            unsigned ordinal = UINT_MAX;
            const std::string_view text(argv[2]);
            const auto parsed = std::from_chars(text.data(), text.data() + text.size(), ordinal);
            check(parsed.ec == std::errc{} && parsed.ptr == text.data() + text.size() && ordinal < 64,
                  "Valid child allocation ordinal");
            const auto value = allocation_case(ordinal);
            std::println("mapped allocation {}: success={} fd_leaked={} mapping_regions={} exit={}",
                         ordinal,
                         value.succeeded,
                         value.fd_leaked,
                         value.mappings_leaked,
                         value.exit_code);
            check(std::fflush(stdout) == 0, "Flush actual child resource observation");
            std::_Exit(int(value.exit_code));
        }
        check(argc == 1 || (argc == 2 && std::string_view(argv[1]) == "--reads"), "Valid lifetime test mode");
        if (argc == 1) {
            allocation_lifetime(argv[0]);
        }
        allocation_free_reads();
        bounds_regression();
        nonregular_inputs();
        std::println("mapped file lifetime and allocation-free reads passed; no model/GPU execution");
        return 0;
    }
    catch (const std::exception& error) {
        reject_all = false;
        allocation_countdown = UINT_MAX;
        std::println(stderr, "{}", error.what());
        return 1;
    }
}
