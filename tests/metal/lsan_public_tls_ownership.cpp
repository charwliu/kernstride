/** @file
 * @brief 公开pthread-key的128B所有权与默认LSan对照；不链接引擎或Metal。
 * @note 同步及移交方式改编自冻结lsan_gcd_runtime_v1/gcd_probe.cpp；旧文件保持不变。
 */
#include <algorithm>
#include <array>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <dispatch/dispatch.h>
#include <dlfcn.h>
#include <filesystem>
#include <print>
#include <pthread.h>
#include <sanitizer/lsan_interface.h>
#include <string>
#include <string_view>
#include <system_error>
#include <unistd.h>

namespace {
constexpr size_t bytes = 128; ///< 本探针唯一seed分配大小。
enum class Mechanism { invalid, pthread, gcd };
enum class Mode { invalid, clean, held, lost };
/** @brief 纯参数解析，不创建线程或TLS键。 @param text 原参数。 @return 显式机制。 */
constexpr Mechanism mechanism(std::string_view text) {
    return text == "pthread" ? Mechanism::pthread : text == "gcd" ? Mechanism::gcd : Mechanism::invalid;
}
/** @brief 纯参数解析。 @param text 原参数。 @return 显式所有权模式。 */
constexpr Mode mode(std::string_view text) {
    return text == "clean" ? Mode::clean : text == "held" ? Mode::held : text == "lost" ? Mode::lost : Mode::invalid;
}
static_assert(mechanism("pthread") == Mechanism::pthread && mechanism("gcd") == Mechanism::gcd);
static_assert(mechanism("") == Mechanism::invalid && mechanism("GCD") == Mechanism::invalid);
static_assert(mode("clean") == Mode::clean && mode("held") == Mode::held && mode("lost") == Mode::lost);
static_assert(mode("live-tls") == Mode::invalid && mode("held ") == Mode::invalid);
/** @brief 失败即结束整个自有进程，避免main返回后worker继续访问局部状态。
 * @param okay 必须成立。 @param message 固定失败说明。 */
void check(bool okay, const char* message) noexcept {
    if (!okay) {
        std::fprintf(stderr, "TLS_OWN_FAILURE %s\n", message);
        std::fflush(stderr);
        std::abort();
    }
}
/** @brief 仅保存同步、OSID、字节副本和布尔证据，不保存seed原始指针。 */
struct State {
    pthread_mutex_t mutex = PTHREAD_MUTEX_INITIALIZER;
    pthread_cond_t condition = PTHREAD_COND_INITIALIZER;
    pthread_key_t key{};
    Mechanism mechanism{};
    Mode mode{};
    const char* mechanism_name = nullptr;
    const char* mode_name = nullptr;
    bool ready = false;
    bool release = false;
    bool transferred = false;
    bool pre_present = false;
    bool post_present = false;
    bool cleared = false;
    bool freed = false;
    std::array<unsigned char, bytes> pre{};
    std::array<unsigned char, bytes> post{};
    std::atomic<bool> drained{false};
    uint64_t worker_osid = 0;
};
/** @brief 仅作为异常退出时TLS兜底；正常路径由worker显式清槽释放。 @param pointer 本键持有对象。 */
void destroy_tls(void* pointer) noexcept { std::free(pointer); }
} // namespace

/** @brief 唯一命名分配栈；held移交给公开TLS，lost真实丢失，不向State发布指针。
 * @param state 自有键和模式。 @note 本目标禁用malloc/free builtin并保留帧，防止O3消除lost分配。 */
extern "C" [[gnu::noinline]] void lsan_public_tls_seed_128(State& state) noexcept {
    auto* allocation = std::malloc(bytes);
    check(allocation != nullptr, "seed allocation");
    std::memset(allocation, 0x5a, bytes);
    if (state.mode == Mode::held) {
        check(pthread_setspecific(state.key, allocation) == 0 && pthread_getspecific(state.key) == allocation,
              "public key transfer and immediate equality");
        state.transferred = true;
    }
    asm volatile("" : : "r"(allocation) : "memory");
}

namespace {
/** @brief 只在worker中复制实际TLS载荷；辅助帧退出后才发布ready或drained。
 * @param state 同步及字节证据。 @param after 是否为live检查之后的副本。 */
[[gnu::noinline]] void snapshot(State& state, bool after) noexcept {
    const auto* pointer = static_cast<const unsigned char*>(pthread_getspecific(state.key));
    (after ? state.post_present : state.pre_present) = pointer != nullptr;
    if (state.mode == Mode::held) {
        check(pointer != nullptr, "public key still owns live allocation");
        auto& target = after ? state.post : state.pre;
        std::copy_n(pointer, bytes, target.begin());
        check(std::ranges::all_of(target, [](unsigned char value) { return value == 0x5a; }), "all128 TLS bytes");
    } else {
        check(pointer == nullptr, "clean/lost public key is empty");
    }
}
/** @brief worker回读后显式清槽并释放，辅助帧退出后才能做drained检查。 @param state 自有键及证据。 */
[[gnu::noinline]] void release_tls(State& state) noexcept {
    auto* pointer = pthread_getspecific(state.key);
    if (state.mode == Mode::held) {
        check(pointer != nullptr && pthread_setspecific(state.key, nullptr) == 0, "clear held key");
        std::free(pointer);
        state.freed = true;
    } else {
        check(pointer == nullptr, "no foreign ownership");
    }
    check(pthread_getspecific(state.key) == nullptr, "key empty after release");
    state.cleared = true;
}
/** @brief 两种入口共用一个worker；条件同步只固定对象存活期，不等待SDK清理。
 * @param argument main保留到join/group完成的无分配指针状态。 */
void worker(void* argument) noexcept {
    auto& state = *static_cast<State*>(argument);
    if (state.mode != Mode::clean) { lsan_public_tls_seed_128(state); }
    snapshot(state, false);
    check(pthread_threadid_np(nullptr, &state.worker_osid) == 0 && state.worker_osid != 0, "own public OSID");
    check(pthread_mutex_lock(&state.mutex) == 0, "worker lock");
    state.ready = true;
    check(pthread_cond_signal(&state.condition) == 0, "publish ready");
    while (!state.release) { check(pthread_cond_wait(&state.condition, &state.mutex) == 0, "hold live ownership"); }
    check(pthread_mutex_unlock(&state.mutex) == 0, "worker unlock");
    snapshot(state, true);
    release_tls(state);
    state.drained.store(true, std::memory_order_release);
}
/** @brief pthread公开入口适配到共同worker。 @param argument 状态。 @return 不发布分配地址。 */
void* pthread_worker(void* argument) noexcept { worker(argument); return nullptr; }
/** @brief 同一stderr流划定完整检查窗口，顺序flush，不按两条流抵达先后分组。
 * @param state 模式及机制。 @param ordinal 固定0/1。 @param phase live/drained。 @return 原API返回值。 */
int checkpoint(const State& state, unsigned ordinal, const char* phase) {
    std::println(stderr, "tls-own-check\tbegin\t{}\t{}\t{}\t{}\t{}", ::getpid(), state.mechanism_name,
                 state.mode_name, ordinal, phase);
    check(std::fflush(stderr) == 0, "flush begin marker");
    const int result = __lsan_do_recoverable_leak_check();
    std::println(stderr, "tls-own-check\tend\t{}\t{}\t{}\t{}\t{}\t{}", ::getpid(), state.mechanism_name,
                 state.mode_name, ordinal, phase, result);
    check(std::fflush(stderr) == 0, "flush end marker");
    check(result == 0 || result == 1, "recoverable API boolean result");
    return result;
}
/** @brief 本PID实际运行库观察；最后一个入口直接取公开LSan调用地址。 @param phase before/after。 */
void runtime(const char* phase) {
    std::println(stderr, "tls-own-runtime\t{}\t{}\t{}", phase, ::getpid(), _LIBCPP_VERSION);
    const auto observe = [](const char* name, const char* lookup, const void* address) {
        Dl_info info{};
        check(address && ::dladdr(address, &info) && info.dli_fname, "actual runtime provider");
        const auto image = std::filesystem::canonical(info.dli_fname).string();
        check(image.find_first_of("\t\r\n") == std::string::npos, "bounded TSV image name");
        std::println(stderr, "tls-own-symbol\t{}\t{}\t{}\t{}", name, lookup, address, image);
    };
    observe("std::generic_category", "direct", reinterpret_cast<const void*>(&std::generic_category));
    for (const auto* name : {"__cxa_throw", "__cxa_current_exception_type", "_Unwind_Resume", "__asan_init",
                             "__ubsan_handle_type_mismatch_v1"}) {
        observe(name, "RTLD_DEFAULT", ::dlsym(RTLD_DEFAULT, name));
    }
    observe("__lsan_do_recoverable_leak_check", "direct", reinterpret_cast<const void*>(&__lsan_do_recoverable_leak_check));
    check(std::fflush(stderr) == 0, "flush runtime witnesses");
}
/** @brief 输出真实字节副本，不输出或存储seed原始指针。 @param data 已由worker复制的完整128B。 */
void print_hex(const std::array<unsigned char, bytes>& data) {
    for (const auto value : data) { std::print("{:02x}", value); }
}
/** @brief 单次实际生命周期，两checkpoint均执行，所有分配判别留给独立读者。
 * @param state main自有无分配指针状态。 @return 主体成功0；退出期LSan终态仍可非零。 */
int run(State& state) {
    runtime("before");
    check(pthread_key_create(&state.key, destroy_tls) == 0, "create private public key");
    pthread_t thread{};
    dispatch_queue_t queue = nullptr;
    dispatch_group_t group = nullptr;
    if (state.mechanism == Mechanism::pthread) {
        check(pthread_create(&thread, nullptr, pthread_worker, &state) == 0, "create pthread worker");
    } else {
        queue = dispatch_queue_create("engine.lsan.public.tls.ownership", DISPATCH_QUEUE_CONCURRENT);
        group = dispatch_group_create();
        check(queue && group, "create dispatch group and queue");
        dispatch_group_async_f(group, queue, &state, worker);
    }
    check(pthread_mutex_lock(&state.mutex) == 0, "main ready lock");
    while (!state.ready) { check(pthread_cond_wait(&state.condition, &state.mutex) == 0, "worker ready"); }
    check(pthread_mutex_unlock(&state.mutex) == 0, "main ready unlock");
    const int live = checkpoint(state, 0, "live");
    check(pthread_mutex_lock(&state.mutex) == 0, "main release lock");
    state.release = true;
    check(pthread_cond_signal(&state.condition) == 0 && pthread_mutex_unlock(&state.mutex) == 0, "release worker");
    if (state.mechanism == Mechanism::pthread) {
        check(pthread_join(thread, nullptr) == 0, "join exact owned pthread");
    } else {
        check(dispatch_group_wait(group, DISPATCH_TIME_FOREVER) == 0, "one group completed");
        dispatch_release(group);
        dispatch_release(queue);
    }
    check(state.drained.load(std::memory_order_acquire), "worker callbacks and helpers completed");
    check(pthread_key_delete(state.key) == 0, "delete only drained key");
    check(pthread_cond_destroy(&state.condition) == 0 && pthread_mutex_destroy(&state.mutex) == 0, "destroy synchronization");
    const int drained = checkpoint(state, 1, "drained");
    runtime("after");
    std::print("{{\"schema\":\"lsan-public-tls-ownership-v1\",\"pid\":{},\"mechanism\":\"{}\",\"mode\":\"{}\","
               "\"worker_osid\":{},\"seed_bytes\":{},\"transferred\":{},\"pre_present\":{},\"post_present\":{},"
               "\"pre_hex\":\"", ::getpid(), state.mechanism_name, state.mode_name, state.worker_osid,
               state.mode == Mode::clean ? 0 : bytes, state.transferred, state.pre_present, state.post_present);
    print_hex(state.pre);
    std::print("\",\"post_hex\":\"");
    print_hex(state.post);
    std::println("\",\"cleared\":{},\"freed\":{},\"worker_drained\":true,\"key_deleted\":true,\"live_result\":{},"
                 "\"drained_result\":{},\"body_completed\":true,\"strictSAN_qualified\":false,\"Model_qualified\":false}}",
                 state.cleared, state.freed, live, drained);
    check(std::fflush(stdout) == 0, "flush complete body evidence");
    return 0;
}
} // namespace

/** @brief 只有显式--run才创建worker；参数拒绝早于任何诊断/线程/key操作。
 * @param argc 参数数。 @param argv --help|--cpu-contract|--run pthread|gcd clean|held|lost。
 * @return 参数错误2；主体0不覆盖退出期原LSan失败。 */
int main(int argc, char** argv) {
    if (argc == 2 && std::string_view(argv[1]) == "--help") {
        std::puts("--cpu-contract; --run pthread|gcd clean|held|lost; public TLS 128B; no engine or Metal");
        return 0;
    }
    if (argc == 2 && std::string_view(argv[1]) == "--cpu-contract") {
        std::puts("public TLS ownership CPU contract passed");
        return 0;
    }
    if (argc != 4 || std::string_view(argv[1]) != "--run" || mechanism(argv[2]) == Mechanism::invalid ||
        mode(argv[3]) == Mode::invalid) {
        std::fputs("Invalid public TLS ownership arguments\n", stderr);
        return 2;
    }
    State state;
    state.mechanism = mechanism(argv[2]);
    state.mode = mode(argv[3]);
    state.mechanism_name = argv[2];
    state.mode_name = argv[3];
    try { return run(state); }
    catch (...) { check(false, "unexpected exception while worker may exist"); }
    return 1;
}
