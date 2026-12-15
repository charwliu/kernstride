/** @file
 * @brief 使用真实错误字符串分配失败复现提交后隔离缺口；只执行CPU，不创建Metal设备。
 */
#include "metal/submission_isolation.hpp"
#include <array>
#include <cstdlib>
#include <exception>
#include <limits>
#include <memory>
#include <new>
#include <optional>
#include <print>
#include <stdexcept>
#include <type_traits>
#include "kernstride/attention.hpp"
#include "kernstride/error.hpp"
#include "kernstride/generation_selected.hpp"
#include "kernstride/quant.hpp"
#include "metal/command_completion.hpp"
#include "metal/sdk_creation.hpp"

namespace {
thread_local bool reject_next_allocation = false; ///< 只拒绝下一次普通分配，其他分配保持原语义。
thread_local bool reject_all_allocations = false; ///< 持续拒绝所有普通分配，验证降级错误路径不再分配。
thread_local unsigned rejected_allocations = 0;   ///< 验证故障实际命中，而非仅检查异常类型。
thread_local unsigned allocations_before_rejection =
    std::numeric_limits<unsigned>::max(); ///< 指定普通分配次数后拒绝一次。
} // namespace
/** @brief 测试进程局部替换，定点拒绝错误复制所需的一次真实堆分配。
 * @param size 申请字节数。 @return malloc拥有的存储。 @throws std::bad_alloc 指定分配或实际分配失败。 */
void* operator new(std::size_t size) {
    if (reject_next_allocation || reject_all_allocations || allocations_before_rejection == 0) {
        reject_next_allocation = false;
        allocations_before_rejection = std::numeric_limits<unsigned>::max();
        ++rejected_allocations;
        throw std::bad_alloc();
    }
    if (allocations_before_rejection != std::numeric_limits<unsigned>::max()) {
        --allocations_before_rejection;
    }
    if (auto* memory = std::malloc(size ? size : 1)) {
        return memory;
    }
    throw std::bad_alloc();
}
/** @brief 与普通new配对，不注入释放故障。 @param memory 分配存储。 */
void operator delete(void* memory) noexcept {
    std::free(memory);
}
/** @brief 与具有大小信息的普通new配对。 @param memory 分配存储。 @param size 原申请大小。 */
void operator delete(void* memory, std::size_t size) noexcept {
    (void)size;
    std::free(memory);
}
namespace {
using namespace engine;
using engine::gpu::detail::SubmissionIsolation;
/** @brief 验证实际语义，不允许故障注入遗留到检查或输出阶段。 @param value 条件。 @param message 原因。 */
void check(bool value, std::string_view message) {
    require(!reject_next_allocation && !reject_all_allocations && value, ErrorCode::numerical, message);
}
/** @brief 错误复制真实分配失败必须成为Result，且按提交阶段决定上下文隔离。
 * @param failed 上下文失败位。 @param submit 是否已标记提交。 */
void error_copy_failure(bool& failed, bool submit) {
    Failure original(ErrorCode::io, std::string(1024, 'x'));
    static_assert(std::is_nothrow_move_constructible_v<Failure>);
    bool submitted = false;
    bool escaped = false;
    try {
        SubmissionIsolation isolation(&failed, submitted);
        auto result = attempt([&]() -> int {
            submitted = submit;
            reject_next_allocation = true;
            throw std::move(original);
        });
        check(!result && result.error().code == ErrorCode::resource_limit && result.error().message.empty(),
              "Error-copy allocation failure returns resource_limit with unavailable diagnostic");
    }
    catch (const std::bad_alloc&) {
        escaped = true;
    }
    check(!escaped, "Error-copy bad_alloc must not escape the Result boundary");
}
/** @brief 验证单次与持续内存不足，且共享异常对象不被移动或破坏。 */
void allocation_regression() {
    const auto before = rejected_allocations;
    bool submitted_failed = false;
    error_copy_failure(submitted_failed, true);
    check(submitted_failed && rejected_allocations == before + 1,
          "Returned allocation error still isolates submitted context");
    bool preflight_failed = false;
    error_copy_failure(preflight_failed, false);
    check(!preflight_failed && rejected_allocations == before + 2, "Pre-submit error-copy failure preserves context");
    // 捕获前先构造完整消息；后续重复抛出同一异常对象，不能通过移走其Error省略复制。
    const std::string text(1024, 'z');
    const auto original = std::make_exception_ptr(Failure(ErrorCode::bounds, text));
    reject_all_allocations = true;
    auto exhausted = attempt([&]() -> int { std::rethrow_exception(original); });
    reject_all_allocations = false;
    check(!exhausted && exhausted.error().code == ErrorCode::resource_limit && exhausted.error().message.empty() &&
              rejected_allocations == before + 3,
          "Sustained allocation rejection uses an empty allocation-free error payload");
    auto restored = attempt([&]() -> int { std::rethrow_exception(original); });
    check(!restored && restored.error().code == ErrorCode::bounds && restored.error().message == text,
          "Shared original Failure remains complete after failed diagnostic copy");
    reject_all_allocations = true;
    auto direct = attempt([]() -> int { throw std::bad_alloc(); });
    reject_all_allocations = false;
    check(!direct && direct.error().code == ErrorCode::resource_limit &&
              direct.error().message == "Allocation failed" && rejected_allocations == before + 3,
          "Direct bad_alloc retains established text without heap allocation on LLVM23 libc++");
    auto owned = attempt([] { return std::make_unique<int>(23); });
    check(owned && **owned == 23, "Move-only successful Result still propagates");
}
/** @brief 返回错误保留类别，正常完成不隔离，未知异常仍隔离且原样传播。 */
void completion_paths() {
    bool failed = false, submitted = false;
    {
        SubmissionIsolation isolation(&failed, submitted);
        auto result = attempt([&]() -> int {
            submitted = true;
            fail(ErrorCode::numerical, "finite-domain failure");
        });
        check(!result && result.error().code == ErrorCode::numerical &&
                  result.error().message == "finite-domain failure",
              "Original structured failure unchanged");
    }
    check(failed, "Returned post-submit error isolates at method exit");
    failed = false;
    {
        SubmissionIsolation isolation(&failed, submitted);
        auto result = attempt([] { return 7; });
        check(result && *result == 7, "Normal completion value");
        isolation.succeeded();
    }
    check(!failed, "Successful result preserves healthy context");
    std::runtime_error original("unknown post-submit exception");
    try {
        SubmissionIsolation isolation(&failed, submitted);
        auto result = attempt([&]() -> int { throw original; });
        if (result) {
            isolation.succeeded();
        }
    }
    catch (const std::runtime_error& error) {
        check(std::string_view(error.what()) == original.what(), "Unknown exception type and message preserved");
    }
    check(failed, "Unknown exception cannot leave submitted context reusable");
    {
        SubmissionIsolation isolation(&failed, submitted);
        isolation.succeeded();
    }
    check(failed, "Guard never clears an already failed context");
    failed = false;
    bool input_rejected = false;
    {
        SubmissionIsolation isolation(&failed, submitted);
        auto result = attempt([&]() -> int {
            // GPU已完成并明确报告仅输入非法，沿用原来允许复用上下文的边界。
            submitted = true;
            input_rejected = true;
            fail(ErrorCode::invalid_argument, "completed input rejection");
        });
        if (result || input_rejected) {
            isolation.succeeded();
        }
        check(!result && result.error().code == ErrorCode::invalid_argument,
              "Recognized input rejection retains original category");
    }
    check(!failed && input_rejected, "Completed input rejection remains recoverable");
    {
        SubmissionIsolation empty(nullptr, submitted);
    }
}
/** @brief CPU命令替身的状态值，保持Metal实际枚举编号；不创建或模拟GPU执行。 */
enum class CommandStatus : unsigned {
    not_enqueued = 0,
    enqueued = 1,
    committed = 2,
    scheduled = 3,
    completed = 4,
    error = 5
};
/** @brief 用于核对底层描述器收到同一错误对象的标记。 */
struct CommandError {};
/** @brief 仅提供同步完成检查所借用的两个查询，并记录各自实际查询次数。 */
struct Command {
    CommandStatus state;         ///< 测试指定的命令状态。
    CommandError* failure;       ///< 可空的底层错误对象。
    unsigned status_queries = 0; ///< 状态查询次数。
    unsigned error_queries = 0;  ///< 错误查询次数。
    /** @brief 返回指定状态。 @return 状态原值。 */
    CommandStatus status() {
        ++status_queries;
        return state;
    }
    /** @brief 返回指定错误对象。 @return 借用错误指针。 */
    CommandError* error() {
        ++error_queries;
        return failure;
    }
};
/** @brief 成功时持续拒绝真实堆分配，失败时保留状态/描述并验证诊断失败后的提交隔离。 */
void command_completion_regression() {
    using engine::gpu::detail::require_completed_command;
    Command command{CommandStatus::completed, nullptr};
    unsigned descriptions = 0;
    const auto before = rejected_allocations;
    reject_all_allocations = true;
    auto success = attempt([&] {
        require_completed_command(&command, CommandStatus::completed, "Metal test command", [&](CommandError*) {
            ++descriptions;
            return std::string(1024, 'x');
        });
        return 23;
    });
    reject_all_allocations = false;
    check(success && *success == 23 && descriptions == 0 && rejected_allocations == before &&
              command.status_queries == 1 && command.error_queries == 1,
          "Completed command must not build or allocate an error diagnostic");
    CommandError original;
    for (unsigned state = 0; state <= 5; ++state) {
        for (bool has_error : {false, true}) {
            command = {static_cast<CommandStatus>(state), has_error ? &original : nullptr};
            descriptions = 0;
            auto result = attempt([&] {
                require_completed_command(
                    &command, CommandStatus::completed, "Metal test command", [&](CommandError* error) {
                        ++descriptions;
                        check(error == command.failure, "Diagnostic receives original nullable error object");
                        return error ? "domain=MTLCommandBufferErrorDomain code=3; page fault" : "no SDK error";
                    });
                return 23;
            });
            if (state == 4 && !has_error) {
                check(result && descriptions == 0, "Only completed command without error succeeds");
            } else {
                const auto expected =
                    std::format("Metal test command: status={}; {}",
                                state,
                                has_error ? "domain=MTLCommandBufferErrorDomain code=3; page fault" : "no SDK error");
                check(!result && result.error().code == ErrorCode::io && result.error().message == expected &&
                          descriptions == 1,
                      "Unfinished/error command preserves status and original underlying error description");
            }
            check(command.status_queries == 1 && command.error_queries == 1, "Command facts queried once");
        }
    }
    command = {CommandStatus::error, &original};
    bool failed = false;
    bool submitted = true;
    {
        SubmissionIsolation isolation(&failed, submitted);
        reject_all_allocations = true;
        auto result = attempt([&] {
            require_completed_command(&command, CommandStatus::completed, "Metal test command", [](CommandError*) {
                return std::string(1024, 'x');
            });
            return 23;
        });
        reject_all_allocations = false;
        check(!result && result.error().code == ErrorCode::resource_limit && rejected_allocations == before + 1,
              "Failed command diagnostic allocation returns resource_limit");
    }
    check(failed, "Diagnostic allocation failure still isolates submitted command context");
}
/** @brief 在真实公共CPU接口中允许构造错误及attempt复制，拒绝多余的第三次诊断分配。
 * @tparam F 返回Result<void>的实际公共调用。
 * @param action 公共操作。 @param code 原错误码。 @param message 原完整错误说明。
 */
template <class F>
void forwarded_error(F&& action, ErrorCode code, std::string_view message) {
    static_assert(std::is_nothrow_move_constructible_v<Error>);
    static_assert(std::is_nothrow_move_constructible_v<std::unexpected<Error>>);
    static_assert(std::is_nothrow_move_assignable_v<Result<void>>);
    const auto before = rejected_allocations;
    Result<void> result;
    bool escaped = false;
    allocations_before_rejection = 2;
    try {
        result = action();
    }
    catch (const std::bad_alloc&) {
        escaped = true;
    }
    const auto remaining = allocations_before_rejection;
    allocations_before_rejection = std::numeric_limits<unsigned>::max();
    check(!escaped && !result && result.error().code == code && result.error().message == message &&
              rejected_allocations == before && remaining == 0,
          "Owned Result error forwarding must not allocate or escape the public CPU boundary");
}
/** @brief 验证两个真实解码入口和移动后KV reset的完整长错误，不执行模型或GPU。 */
void error_forwarding_regression() {
    forwarded_error([] { return cpu::decode(DType::u32, {}, {}); },
                    ErrorCode::unsupported,
                    "Packed storage needs a typed quantization view");
    std::array<float, 1> output{};
    forwarded_error([&] { return cpu::decode_mxfp8({}, {}, output); },
                    ErrorCode::bounds,
                    "MXFP8 payload/scale/output shape mismatch");
    auto cache = cpu::AttentionCache::create({.query_heads = 1, .kv_heads = 1, .head_dim = 1, .context_capacity = 1});
    check(bool(cache), "Create actual one-element CPU KV cache before allocation rejection");
    auto moved = std::move(*cache);
    (void)moved;
    forwarded_error([&] { return cache->reset(); }, ErrorCode::invalid_argument, "Cannot reset moved-from KV cache");
}
/** @brief 拒绝真实分配时，诊断失败须返回空说明的resource_limit而不能逃出。
 * @tparam F 实际公共Result操作。 @param action 实际调用。
 * @param arm_before 是否在调用前拒绝分配；否则由已到达的观察器定点开启拒绝。
 */
template <class F>
void exhausted_diagnostic(F&& action, bool arm_before = true) {
    std::optional<decltype(action())> result;
    const auto before = rejected_allocations;
    bool escaped = false;
    reject_all_allocations = arm_before;
    try {
        result.emplace(action());
    }
    catch (const std::bad_alloc&) {
        escaped = true;
    }
    reject_all_allocations = false;
    check(!escaped && result && !*result && result->error().code == ErrorCode::resource_limit &&
              result->error().message.empty() && rejected_allocations > before,
          "Error diagnostic allocation must not escape the public Result boundary");
}
/** @brief 分块生成在前置拒绝说明分配失败时仍返回Result。 */
void immediate_diagnostic_regression() {
    const auto missing_prefix = [] { return generate_greedy_selected_chunked({}, {}, {}, {}, 1); };
    auto invalid = missing_prefix();
    check(!invalid && invalid.error().code == ErrorCode::invalid_argument &&
              invalid.error().message == "Chunk prefix callback required",
          "Missing chunk prefix callback rejected");
    exhausted_diagnostic(missing_prefix);
}
/** @brief 两种真实生成控制器的消费/观察、标准/未知异常，在诊断OOM前后均保持契约。 */
void callback_diagnostic_regression() {
    const std::string text(1024, 'd');
    const auto original = std::make_exception_ptr(std::runtime_error(text));
    const std::array<uint32_t, 1> prompt{0};
    const GenerationConfig config{2, 1, 1, {}};
    for (bool selected : {false, true}) {
        for (bool observer_site : {false, true}) {
            for (bool unknown : {false, true}) {
                unsigned consumed = 0, observed = 0;
                bool arm_in_observer = false;
                const auto raise = [&] {
                    if (unknown) {
                        throw 23;
                    }
                    std::rethrow_exception(original);
                };
                const GenerationConsumer consume = [&](uint32_t, bool) -> Result<GenerationStep> {
                    ++consumed;
                    if (!observer_site) {
                        raise();
                    }
                    return GenerationStep{{1.f, 0.f}, 1};
                };
                const SelectedGenerationConsumer select = [&](uint32_t, bool) -> Result<SelectedGenerationStep> {
                    ++consumed;
                    if (!observer_site) {
                        raise();
                    }
                    return SelectedGenerationStep{0, 1};
                };
                const auto observation = [&] {
                    ++observed;
                    if (arm_in_observer) {
                        reject_all_allocations = true;
                    }
                    raise();
                };
                const GenerationObserver observe = [&](const GenerationSelection&) { observation(); };
                const SelectedGenerationObserver selected_observe = [&](const SelectedGenerationSelection&) {
                    observation();
                };
                const auto action = [&] {
                    return selected ? generate_greedy_selected(prompt, config, select, selected_observe)
                                    : generate_greedy(prompt, config, consume, observe);
                };
                const auto expected = unknown ? (selected ? "Selected generation callback threw unknown exception"
                                                          : "Generation callback threw unknown exception")
                                              : std::string(selected ? "Selected generation callback failed: "
                                                                     : "Generation callback failed: ") +
                                                    text;
                auto normal = action();
                check(!normal && normal.error().code == ErrorCode::io && normal.error().message == expected &&
                          consumed == 1 && observed == unsigned(observer_site),
                      "Normal callback diagnostic preserves complete original text and execution counts");
                consumed = observed = 0;
                arm_in_observer = observer_site;
                exhausted_diagnostic(action, !observer_site);
                arm_in_observer = false;
                check(consumed == 1 && observed == unsigned(observer_site),
                      "Allocation rejection reached the actual consumer/observer rather than preflight");
                auto restored = action();
                check(!restored && restored.error().code == ErrorCode::io && restored.error().message == expected &&
                          consumed == 2 && observed == 2 * unsigned(observer_site),
                      "Callback original exception remains reusable after diagnostic allocation failure");
            }
        }
    }
}
/** @brief 借用含NUL的说明与惰性格式化均受保护；共享异常不移动，其他异常原样传播。 */
void diagnostic_builder_regression() {
    std::string text(1024, 'b');
    text[37] = '\0';
    const Error original{ErrorCode::bounds, text};
    auto normal = unexpected_error(original.code, original.message);
    check(normal.error().code == original.code && normal.error().message == text,
          "Borrowed diagnostic preserves complete embedded-NUL bytes");
    exhausted_diagnostic([&] { return Result<void>{unexpected_error(original.code, original.message)}; });
    check(original.code == ErrorCode::bounds && original.message == text,
          "Borrowed Error remains complete after failed diagnostic copy");
    const auto expected = std::format("diagnostic {} {}", 23, text);
    const auto format_error = [&] { return Error{ErrorCode::io, std::format("diagnostic {} {}", 23, text)}; };
    auto formatted = unexpected_error(format_error);
    check(formatted.error().code == ErrorCode::io && formatted.error().message == expected,
          "Lazy diagnostic preserves original formatted bytes");
    exhausted_diagnostic([&] { return Result<void>{unexpected_error(format_error)}; });
    const auto exception = std::make_exception_ptr(std::runtime_error("original builder exception"));
    bool propagated = false;
    try {
        (void)unexpected_error([&]() -> Error { std::rethrow_exception(exception); });
    }
    catch (const std::runtime_error& error) {
        propagated = std::string_view(error.what()) == "original builder exception";
    }
    check(propagated, "Unexpected non-allocation builder exceptions retain their original type and message");
}
/** @brief SDK创建拒绝保留执行错误；真实持续new拒绝时成功不构造说明，失败仍返回资源错误。 */
void sdk_creation_regression() {
    using engine::gpu::detail::require_sdk_creation;
    unsigned descriptions = 0;
    const std::string diagnostic = "Metal test pipeline: domain=TestCompiler code=2; " + std::string(1024, 'x');
    auto failure = attempt([&] {
        require_sdk_creation(static_cast<int*>(nullptr), [&] {
            ++descriptions;
            return diagnostic;
        });
        return 23;
    });
    check(!failure && failure.error().code == ErrorCode::io && failure.error().message == diagnostic &&
              descriptions == 1,
          "SDK creation failure preserves io and complete underlying error instead of a capability rejection");
    int object = 23;
    const auto before = rejected_allocations;
    reject_all_allocations = true;
    auto success = attempt([&] {
        require_sdk_creation(&object, [&] {
            ++descriptions;
            return std::string(1024, 'x');
        });
        return object;
    });
    reject_all_allocations = false;
    check(success && *success == 23 && rejected_allocations == before && descriptions == 1,
          "Successful SDK creation does not allocate a diagnostic");
    reject_all_allocations = true;
    auto exhausted = attempt([&] {
        require_sdk_creation(static_cast<int*>(nullptr), [] { return std::string(1024, 'x'); });
        return 23;
    });
    reject_all_allocations = false;
    check(!exhausted && exhausted.error().code == ErrorCode::resource_limit && rejected_allocations == before + 1,
          "Failed SDK diagnostic allocation remains a structured resource error");
}
} // namespace
/** @brief 运行真实分配故障和异常传播检查。 @return 通过0，否则1。 */
int main() {
    try {
        allocation_regression();
        completion_paths();
        command_completion_regression();
        error_forwarding_regression();
        callback_diagnostic_regression();
        immediate_diagnostic_regression();
        diagnostic_builder_regression();
        sdk_creation_regression();
        std::println("SDK creation: execution error classification and allocation-free success passed; CPU only");
        std::println("diagnostic allocation: eight real generation callback paths and one CPU factory passed");
        std::println(
            "owned error forwarding: three real CPU APIs preserve original long errors without a third allocation");
        std::println(
            "command completion: allocation-free success and original status/error diagnostics passed; CPU only");
        std::println("submission isolation: error-copy bad_alloc returns resource_limit; guarded failure, preflight, "
                     "success and unknown exceptions passed; no GPU/model execution");
        return 0;
    }
    catch (const std::exception& error) {
        reject_next_allocation = false;
        reject_all_allocations = false;
        std::println(stderr, "{}", error.what());
        return 1;
    }
}
