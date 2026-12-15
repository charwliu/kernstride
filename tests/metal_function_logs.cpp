/** @file
 * @brief 纯CPU验证命令完成与首条函数日志合同，不导入SDK或初始化GPU。
 * @note 命令、枚举器均为CPU夹具；状态值与日志拒绝策略不证明真实GPU故障已发生。
 */
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <format>
#include <limits>
#include <new>
#include <print>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include "kernstride/error.hpp"
#include "metal/command_completion.hpp"
#include "metal/submission_isolation.hpp"

namespace {
thread_local bool reject_allocations = false;   ///< 仅在受测调用期间拒绝普通堆分配。
thread_local unsigned rejected_allocations = 0; ///< 核对真实operator new拒绝次数。
unsigned checks = 0;                            ///< 实际完成的合同断言数。
} // namespace

/** @brief 测试进程局部替换普通分配；不影响引擎或其他测试进程。
 * @param size 请求字节数。 @return malloc拥有的存储。
 * @throws std::bad_alloc 故障开关开启或实际内存不足。
 */
void* operator new(std::size_t size) {
    if (reject_allocations) {
        ++rejected_allocations;
        throw std::bad_alloc();
    }
    if (auto* memory = std::malloc(size ? size : 1)) {
        return memory;
    }
    throw std::bad_alloc();
}
/** @brief 配对释放普通分配，不注入释放故障。 @param memory 原存储。 */
void operator delete(void* memory) noexcept {
    std::free(memory);
}
/** @brief 配对释放已知大小的普通分配。 @param memory 原存储。 @param size 原大小。 */
void operator delete(void* memory, std::size_t size) noexcept {
    (void)size;
    std::free(memory);
}

namespace {
using engine::attempt;
using engine::ErrorCode;
using engine::Failure;
using engine::gpu::detail::first_command_log;
using engine::gpu::detail::require_completed_command;
using engine::gpu::detail::SubmissionIsolation;

/** @brief 保证故障开关在断言、异常报告和输出之前恢复。 */
struct AllocationRejection {
    /** @brief 开启本线程普通分配拒绝。 */
    AllocationRejection() {
        reject_allocations = true;
    }
    /** @brief 即使调用抛出未知异常，也恢复普通分配。 */
    ~AllocationRejection() {
        reject_allocations = false;
    }
};
/** @brief 记录合同断言；故障开关不得泄漏进断言本身。
 * @param condition 必须为真的条件。 @param message 失败原因。
 */
void check(bool condition, std::string_view message) {
    engine::require(!reject_allocations && condition, ErrorCode::numerical, message);
    ++checks;
}
/** @brief 仅作为输入数据的CPU状态；不调用或模拟Metal设备。 */
enum class Status : unsigned {
    initial = 0,   ///< 未排队输入。
    enqueued = 1,  ///< 已排队输入。
    committed = 2, ///< 已提交输入。
    scheduled = 3, ///< 已调度输入。
    completed = 4, ///< 完成输入。
    error = 5,     ///< 失败输入。
    unknown = 99   ///< 未知输入，必须保留原值。
};
/** @brief 原生错误描述器的可空CPU标记。 */
struct CommandError {};
/** @brief 记录状态与错误查询次数及先后顺序的CPU命令夹具。 */
struct Command {
    Status value = Status::completed;     ///< 指定状态。
    CommandError* native_error = nullptr; ///< 指定可空错误。
    unsigned status_queries = 0;          ///< 状态查询次数。
    unsigned error_queries = 0;           ///< 错误查询次数。
    unsigned order = 0;                   ///< 十进制事件轨迹：状态1、错误2、描述3、验证4。
    /** @brief 记录并返回状态。 @return 指定状态。 */
    Status status() {
        ++status_queries;
        order = order * 10 + 1;
        return value;
    }
    /** @brief 记录并返回底层错误。 @return 指定可空错误。 */
    CommandError* error() {
        ++error_queries;
        order = order * 10 + 2;
        return native_error;
    }
};
/** @brief 删除复制与移动，验证四参转发不产生描述器副本。 */
struct Describe {
    Command& command;   ///< 被描述的同一个命令。
    unsigned& calls;    ///< 调用计数。
    bool& same_pointer; ///< 收到的错误指针是否保持原值。
    /** @brief 借用记录器。 @param c 命令。 @param n 次数。 @param same 指针判定。 */
    Describe(Command& c, unsigned& n, bool& same) : command(c), calls(n), same_pointer(same) {
    }
    /** @brief 禁止复制。 @param other 原描述器。 */
    Describe(const Describe& other) = delete;
    /** @brief 禁止移动，转发必须只借用。 @param other 原描述器。 */
    Describe(Describe&& other) = delete;
    /** @brief 记录原生错误描述阶段。 @param error 原错误指针。 @return 静态说明。 */
    std::string_view operator()(CommandError* error) & {
        ++calls;
        same_pointer = error == command.native_error;
        command.order = command.order * 10 + 3;
        return error ? "native-error" : "no-native-error";
    }
};
/** @brief 完成与错误所有组合验证旧四参兼容、新验证器优先级及查询次数。 */
void completion_matrix() {
    CommandError error;
    constexpr std::array states{Status::initial,
                                Status::enqueued,
                                Status::committed,
                                Status::scheduled,
                                Status::completed,
                                Status::error,
                                Status::unknown};
    for (bool legacy : {false, true}) {
        for (auto status : states) {
            for (bool has_error : {false, true}) {
                Command command{status, has_error ? &error : nullptr};
                unsigned described = 0, verified = 0;
                bool same_error = false, same_command = false;
                Describe describe(command, described, same_error);
                const auto result = attempt([&] {
                    if (legacy) {
                        require_completed_command(&command, Status::completed, "CPU completion", describe);
                    } else {
                        require_completed_command(&command,
                                                  Status::completed,
                                                  "CPU completion",
                                                  describe,
                                                  [&](Command* original, Status observed) {
                                                      ++verified;
                                                      same_command = original == &command && observed == status;
                                                      command.order = command.order * 10 + 4;
                                                  });
                    }
                    return 23;
                });
                const bool success = status == Status::completed && !has_error;
                check(command.status_queries == 1 && command.error_queries == 1,
                      "Completion reads status and error exactly once");
                check(bool(result) == success, "Only completed without native error succeeds");
                check(described == (success ? 0U : 1U), "Native failure description is lazy and singular");
                check(verified == (success && !legacy ? 1U : 0U), "Verify runs only after native success");
                check(command.order == (success ? (legacy ? 12U : 124U) : 123U),
                      "Native failure takes priority over verification");
                if (success) {
                    check(*result == 23 && (legacy || same_command), "Verify receives original command and state");
                } else {
                    check(same_error && result.error().code == ErrorCode::io,
                          "Description receives original nullable error and preserves io");
                    check(result.error().message == std::format("CPU completion: status={}; {}",
                                                                std::to_underlying(status),
                                                                has_error ? "native-error" : "no-native-error"),
                          "Native error text retains actual state and operation");
                }
            }
        }
    }
    for (bool legacy : {false, true}) {
        Command command{Status::error, nullptr};
        unsigned described = 0;
        bool same_error = false;
        const auto result = attempt([&] {
            if (legacy) {
                require_completed_command(
                    &command, Status::completed, "temporary", Describe(command, described, same_error));
            } else {
                require_completed_command(&command,
                                          Status::completed,
                                          "temporary",
                                          Describe(command, described, same_error),
                                          [](Command*, Status) {});
            }
            return 0;
        });
        check(!result && described == 1 && same_error, "Noncopyable temporary descriptor is accepted without moving");
    }
    // completed是参数，不应在模板中硬编码为4。
    Command custom{Status::scheduled, nullptr};
    unsigned verified = 0;
    require_completed_command(
        &custom,
        Status::scheduled,
        "custom completed value",
        [](CommandError*) { return "unused"; },
        [&](Command*, Status status) { verified += status == Status::scheduled; });
    check(verified == 1 && custom.status_queries == 1 && custom.error_queries == 1,
          "Generic completion value is respected");
}
/** @brief 真实普通分配持续失败时，两种完成重载的成功路径都不能构造诊断。 */
void allocation_free_success() {
    for (bool legacy : {false, true}) {
        Command command;
        unsigned described = 0, verified = 0;
        const auto before = rejected_allocations;
        const auto result = [&] {
            AllocationRejection rejection;
            return attempt([&] {
                auto describe = [&](CommandError*) {
                    ++described;
                    return std::string(1024, 'd');
                };
                if (legacy) {
                    require_completed_command(&command, Status::completed, "allocation-free", describe);
                } else {
                    require_completed_command(
                        &command, Status::completed, "allocation-free", describe, [&](Command*, Status) {
                            ++verified;
                        });
                }
                return 7;
            });
        }();
        check(result && *result == 7 && described == 0 && verified == (legacy ? 0U : 1U),
              "Successful completion avoids diagnostic construction");
        check(rejected_allocations == before && command.status_queries == 1 && command.error_queries == 1,
              "Successful completion performs no ordinary allocation");
    }
}
/** @brief 首日志指针的CPU占位对象，无SDK行为或内存布局假设。 */
struct Log {
    unsigned marker; ///< 供测试区分首条和后续对象。
};
/** @brief 只提供模板实际借用的itemsPtr字段，避免伪造原生枚举ABI。 */
struct State {
    Log** itemsPtr = nullptr; ///< 首对象所在存储，可由枚举器自行提供。
};
/** @brief 记录单次枚举实参并返回指定元数据的CPU容器。 */
struct Logs {
    std::size_t count = 0;           ///< 枚举结果数量，不代表scratch写入数量。
    Log** external = nullptr;        ///< 非scratch模式的外部首对象存储。
    Log* first = nullptr;            ///< scratch模式的首条对象。
    bool scratch = false;            ///< 是否将首条对象写入调用方缓冲。
    unsigned calls = 0;              ///< 真实枚举调用次数。
    State* observed_state = nullptr; ///< 收到的原状态对象。
    Log** observed_buffer = nullptr; ///< 收到的原缓冲首地址。
    std::size_t observed_size = 0;   ///< 收到的缓冲长度。
    /** @brief 返回指定元数据，禁止测试把首条读取扩展为继续枚举。
     * @param state 原状态。 @param buffer 临时缓冲。 @param size 缓冲长度。
     * @return 指定结果数量。
     */
    std::size_t countByEnumerating(State* state, Log** buffer, std::size_t size) {
        ++calls;
        if (calls != 1) {
            throw std::runtime_error("First-log helper enumerated more than once");
        }
        observed_state = state;
        observed_buffer = buffer;
        observed_size = size;
        if (scratch) {
            buffer[0] = first;
            state->itemsPtr = buffer;
        } else {
            state->itemsPtr = external;
        }
        return count;
    }
};
/** @brief 验证枚举输入、首项借用、外部itemsPtr、超scratch计数及安全零条返回。 */
void first_log_matrix() {
    Log first{1}, later{2};
    std::array<Log*, 2> buffer{&later, nullptr};
    State state;
    auto* none = static_cast<Logs*>(nullptr);
    check(first_command_log(none, state, std::span(buffer)) == nullptr,
          "Null container returns no log without enumeration");
    check(first_command_log(none, state, std::span<Log*>{}) == nullptr, "Null container accepts empty scratch");
    check(first_command_log(none, state, std::span<Log*, 0>{}) == nullptr, "Null container accepts static zero extent");
    for (bool zero : {false, true}) {
        Logs logs;
        logs.count = zero ? 0 : 1;
        const auto result = attempt([&] { return first_command_log(&logs, state, std::span<Log*>{}); });
        check(!result && result.error().code == ErrorCode::io && logs.calls == 0,
              "Non-null container rejects empty scratch before enumeration even for zero logs");
    }
    Logs zero;
    // 不可解引用哨兵仅用于零计数分支；正确实现不读取itemsPtr指向的内存。
    zero.external = reinterpret_cast<Log**>(std::uintptr_t{1});
    state.itemsPtr = zero.external;
    check(first_command_log(&zero, state, std::span(buffer)) == nullptr && zero.calls == 1,
          "Zero enumeration returns without dereferencing poisoned itemsPtr");
    check(zero.observed_state == &state && zero.observed_buffer == buffer.data() && zero.observed_size == buffer.size(),
          "Enumerator receives original state, scratch and extent");
    Logs scratch;
    scratch.count = 1;
    scratch.scratch = true;
    scratch.first = &first;
    check(first_command_log(&scratch, state, std::span(buffer)) == &first && scratch.calls == 1,
          "Scratch-backed first object is returned without subsequent enumeration");
    std::array<Log*, 2> external{&first, nullptr};
    for (auto count : {std::size_t{1}, std::size_t{3}, std::numeric_limits<std::size_t>::max()}) {
        Logs logs;
        logs.count = count;
        logs.external = external.data();
        buffer[0] = &later;
        const auto result = first_command_log(&logs, state, std::span<Log*>(buffer.data(), 1));
        check(result == &first && logs.calls == 1 && logs.observed_size == 1 && buffer[0] == &later,
              "External itemsPtr is authoritative even when count exceeds scratch or later item is null");
    }
    for (bool missing_items : {false, true}) {
        Logs malformed;
        malformed.count = 1;
        std::array<Log*, 1> null_first{nullptr};
        malformed.external = missing_items ? nullptr : null_first.data();
        const auto result = attempt([&] { return first_command_log(&malformed, state, std::span(buffer)); });
        check(!result && result.error().code == ErrorCode::io && malformed.calls == 1,
              "Nonzero count without itemsPtr or first object fails io");
    }
    Logs no_log;
    const auto before = rejected_allocations;
    const auto result = [&] {
        AllocationRejection rejection;
        return attempt([&] { return first_command_log(&no_log, state, std::span(buffer)); });
    }();
    check(result && *result == nullptr && rejected_allocations == before,
          "Empty enumeration succeeds without ordinary allocations");
}
/** @brief 检查器故障模式；不等同于真实设备命令故障。 */
enum class Fault {
    none,          ///< 正常完成。
    failure,       ///< 结构化io错误。
    allocation,    ///< 检查器内真实普通堆分配失败。
    runtime,       ///< 未知标准异常。
    malformed_log, ///< 非零计数缺失首对象。
    present_log    ///< CPU适配策略拒绝非空函数日志。
};
/** @brief 检查器异常转换、未知异常传播及提交阶段隔离的有限矩阵。 */
void isolation_matrix() {
    for (bool submitted : {false, true}) {
        for (bool already_failed : {false, true}) {
            for (auto fault : {Fault::none,
                               Fault::failure,
                               Fault::allocation,
                               Fault::runtime,
                               Fault::malformed_log,
                               Fault::present_log}) {
                Command command;
                unsigned verified = 0, described = 0;
                bool failed = already_failed, escaped = false, returned_error = false;
                ErrorCode code = ErrorCode::numerical;
                const auto before = rejected_allocations;
                try {
                    SubmissionIsolation isolation(&failed, submitted);
                    auto result = attempt([&] {
                        require_completed_command(
                            &command,
                            Status::completed,
                            "CPU policy",
                            [&](CommandError*) {
                                ++described;
                                return "unused";
                            },
                            [&](Command*, Status) {
                                ++verified;
                                switch (fault) {
                                case Fault::none:
                                    return;
                                case Fault::failure:
                                    engine::fail(ErrorCode::io, "CPU checker rejected log");
                                case Fault::allocation:
                                {
                                    AllocationRejection rejection;
                                    const std::string text(1024, 'x');
                                    engine::require(text.size() == 1024,
                                                    ErrorCode::numerical,
                                                    "Allocation unexpectedly altered size");
                                    return;
                                }
                                case Fault::runtime:
                                    throw std::runtime_error("CPU checker unknown exception");
                                case Fault::malformed_log:
                                case Fault::present_log:
                                {
                                    State state;
                                    Log first{1};
                                    std::array<Log*, 1> entries{&first}, scratch{};
                                    Logs logs;
                                    logs.count = 1;
                                    logs.external = fault == Fault::present_log ? entries.data() : nullptr;
                                    auto* log = first_command_log(&logs, state, std::span(scratch));
                                    engine::require(!log, ErrorCode::io, "CPU policy rejects nonempty function log");
                                    return;
                                }
                                }
                            });
                        return 23;
                    });
                    returned_error = !result;
                    if (result) {
                        isolation.succeeded();
                    } else {
                        code = result.error().code;
                    }
                }
                catch (const std::runtime_error& error) {
                    escaped = std::string_view(error.what()) == "CPU checker unknown exception";
                }
                check(!reject_allocations && described == 0 && verified == 1 && command.status_queries == 1 &&
                          command.error_queries == 1,
                      "Checker runs once after one native query pair; fault switch is restored");
                check(failed == (already_failed || (submitted && fault != Fault::none)),
                      "Only unconfirmed submitted work adds isolation; existing failure is never cleared");
                check(escaped == (fault == Fault::runtime) &&
                          returned_error == (fault != Fault::none && fault != Fault::runtime),
                      "Known failures become Result; unknown runtime_error keeps type and text");
                if (returned_error) {
                    check(code == (fault == Fault::allocation ? ErrorCode::resource_limit : ErrorCode::io),
                          "Checker failure category is preserved or allocation maps to resource_limit");
                }
                check(rejected_allocations == before + (fault == Fault::allocation ? 1U : 0U),
                      "Allocation case hits exactly one real rejected ordinary allocation");
            }
        }
    }
}
/** @brief 描述器抛出时验证检查器不得执行，异常仍服从提交隔离。 */
void diagnostic_failure_priority() {
    for (bool submitted : {false, true}) {
        for (bool allocation : {false, true}) {
            Command command{Status::error, nullptr};
            bool failed = false;
            unsigned described = 0, verified = 0;
            const auto before = rejected_allocations;
            {
                SubmissionIsolation isolation(&failed, submitted);
                const auto result = attempt([&] {
                    require_completed_command(
                        &command,
                        Status::completed,
                        "native priority",
                        [&](CommandError*) -> std::string {
                            ++described;
                            if (allocation) {
                                AllocationRejection rejection;
                                return std::string(1024, 'd');
                            }
                            engine::fail(ErrorCode::io, "CPU native diagnostic failure");
                        },
                        [&](Command*, Status) { ++verified; });
                    return 1;
                });
                check(!result && result.error().code == (allocation ? ErrorCode::resource_limit : ErrorCode::io),
                      "Native diagnostic exception retains established conversion");
            }
            check(failed == submitted && described == 1 && verified == 0 && command.status_queries == 1 &&
                      command.error_queries == 1,
                  "Failing native diagnostic suppresses checker and isolates only submitted work");
            check(rejected_allocations == before + (allocation ? 1U : 0U),
                  "Diagnostic allocation failure is real and fault switch does not leak");
        }
    }
}
} // namespace

/** @brief 执行有限CPU合同矩阵。 @return 全部通过为0，否则为1。 */
int main() {
    try {
        completion_matrix();
        allocation_free_success();
        first_log_matrix();
        isolation_matrix();
        diagnostic_failure_priority();
        std::println(
            "PASS Metal function-log CPU contracts: {} checks; real allocation rejections={}; no SDK/GPU/model",
            checks,
            rejected_allocations);
        return 0;
    }
    catch (const std::exception& error) {
        reject_allocations = false;
        std::println(stderr, "FAIL Metal function-log CPU contracts: {}", error.what());
        return 1;
    }
}
