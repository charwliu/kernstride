/** @file
 * @brief QA通用SDK命令原件表，沿用冻结Qwen V4的代次、间接参数与首错合同。
 * 原Qwen采集器保持不变；此头供新模型诊断使用，不进入生产库。
 */
#pragma once
#include <array>
#include <atomic>
#include <bit>
#include <cfenv>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <format>
#include <fstream>
#include <limits>
#include <memory>
#include <print>
#include <span>
#include <string>
#include <tuple>
#include <type_traits>
#include <vector>
#include "../../src/metal/library_identity_internal.hpp"
#include "../metal/runtime.hpp"
#include "../metal/sdk_fault_source.hpp"
#include "generation_output.hpp"


/** @brief 独立GPU命令诊断的私有实现，仅供同一翻译单元使用。 */
namespace engine::test::sdk_profile {
namespace {
    using namespace engine;
    using V = json::Value;                   ///< 原始命令、映射及边界的结构化原件。
    using Clock = std::chrono::steady_clock; ///< 主机调用与公开wait共用的单调时钟。
    namespace fs = std::filesystem;          ///< 仅新输出目录及固定输入路径。
    constexpr size_t limit = 4096;           ///< 独立wait及命令代次表容量，越界拒绝成功。
    constexpr size_t per_command = 512;      ///< 每图独立容纳512个编码器及dispatch，越界拒绝。
    constexpr size_t missing = limit;        ///< 不会与有效数组下标混淆的缺失值。
    std::atomic<IMP> original_wait{};        ///< 原公开等待实现。
    std::atomic<IMP> original_command{};     ///< 原公开commandBuffer factory实现。
    std::atomic<IMP> original_commit{};      ///< 原公开commit实现。
    std::atomic<IMP> original_pipeline{};    ///< 原公开管线创建实现。
    std::atomic<IMP> original_blit{};        ///< 原公开blit编码器创建实现。
    std::atomic<IMP> original_encoder{};     ///< 原公开编码器创建实现。
    std::atomic<IMP> original_bind{};        ///< 原公开管线绑定实现。
    std::atomic<IMP> original_groups{};      ///< 原公开线程组dispatch实现。
    std::atomic<IMP> original_threads{};     ///< 原公开逐线程dispatch实现。
    std::atomic<IMP> original_indirect{};    ///< 原公开间接线程组dispatch实现。
    static_assert(sizeof(float) == 4 && sizeof(double) == 8 && std::numeric_limits<float>::is_iec559 &&
                  std::endian::native == std::endian::little);
    static_assert(sizeof(std::array<uint32_t, 3>) == 12);

    /** @brief 稳态时钟原始纳秒，GPU时钟只保留SDK原值，不混用两种epoch。 @return 单调时钟读数。 */
    uint64_t now_ns() {
        return uint64_t(std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now().time_since_epoch()).count());
    }
    /** @brief 有界UTF8副本；不在SDK转发中分配或抛出。 @tparam N 容量。
     * @param text SDK借用字符串。 @param buffer 拥有存储。 @return 是否完整复制。
     */
    template <size_t N>
    bool copy_text(const char* text, std::array<char, N>& buffer) {
        if (!text) {
            return false;
        }
        const auto length = strnlen(text, N);
        if (length == N) {
            return false;
        }
        std::memcpy(buffer.data(), text, length + 1);
        return true;
    }
    /** @brief 建会话及预热期间也保留真实function.name，解决延迟管线在采样前已缓存的问题。 */
    struct Pipeline {
        uintptr_t pointer = 0;        ///< 原SDK返回值，不额外retain管线。
        std::array<char, 192> name{}; ///< 原function.name的完整有界副本。
    };
    /** @brief 精确失效/缺映射原因；容量、等待及间接参数读取失败拒绝发布成功。 */
    enum class Reason : size_t {
        wait_capacity,     ///< 独立wait原件表满。
        command_capacity,  ///< 命令代次表满。
        encoder_capacity,  ///< 某命令编码器表满。
        dispatch_capacity, ///< 某命令dispatch表满。
        orphan_capacity,   ///< 无法关联命令的dispatch表满。
        pipeline_capacity, ///< 管线名称表满。
        nested_wait,       ///< 同线程嵌套wait造成主机区间重叠。
        pipeline_name,     ///< 原function.name缺失或超长，仅影响名称覆盖。
        encoder_nil,       ///< 原SDK确实返回nil，不伪装编码成功。
        encoder_unmapped,  ///< 绑定/dispatch编码器未被公开创建路由观察到。
        pipeline_unmapped, ///< 真实绑定管线未在名称登记表中找到。
        error_domain,      ///< 原NSError domain缺失或超出有界存储。
        indirect_snapshot, ///< 间接参数不能安全复制，保留原wait及具体拒绝原因。
        count              ///< 原因数组的固定长度。
    };
    /** @brief 某原因首次出现位置及完整次数。 */
    struct Issue {
        uint64_t count = 0;          ///< 所有事件次数，不靠最后一个bool推断原因。
        uint64_t first_waits = 0;    ///< 首次事件之前已进入的公开wait数。
        uintptr_t first_address = 0; ///< 首次事件关联的真实SDK地址。
    };
    /** @brief 无分配原因表；容量事件拒绝成功，映射不足另行报告。 */
    struct Issues {
        std::array<Issue, size_t(Reason::count)> rows{}; ///< 每种原因均独立保留。
        /** @brief 记一次真实观察问题。 @param reason 原因。 @param waits 当前wait数。 @param pointer 原地址。 */
        void add(Reason reason, size_t waits, uintptr_t pointer) {
            auto& row = rows[size_t(reason)];
            if (row.count++ == 0) {
                row.first_waits = waits;
                row.first_address = pointer;
            }
        }
        /** @brief 是否有容量、重入等待或间接参数读取合同错误。 @return 有则拒绝成功。 */
        bool fatal() const {
            for (size_t i = 0; i <= size_t(Reason::nested_wait); ++i) {
                if (rows[i].count) {
                    return true;
                }
            }
            return rows[size_t(Reason::indirect_snapshot)].count != 0;
        }
        /** @brief 是否存在任何记录问题。 @return 包括不使wait计量失效的缺映射。 */
        bool any() const {
            for (const auto& row : rows) {
                if (row.count) {
                    return true;
                }
            }
            return false;
        }
    };
    /** @brief 独立预分配管线登记表；初始化/预热登记不是计时样本。 */
    struct Registry {
        std::array<Pipeline, limit> rows{}; ///< 真实返回身份，含nil。
        size_t count = 0;                   ///< 已存创建请求数。
        Issues issues;                      ///< 精确管线容量和名称问题。
    };
    /** @brief 独立wait原件，不依赖编码器/管线是否能关联。 */
    struct Wait {
        uintptr_t pointer = 0;                ///< 原wait接收对象地址。
        size_t command = missing;             ///< 对应命令代次；缺失不丢弃wait原件。
        uint64_t host_begin = 0;              ///< 原wait调用前纳秒。
        uint64_t host_end = 0;                ///< 原wait返回后纳秒。
        double gpu_start = 0;                 ///< SDK原GPUStartTime。
        double gpu_end = 0;                   ///< SDK原GPUEndTime。
        uint64_t status = 0;                  ///< SDK原终态。
        bool error = false;                   ///< SDK原NSError是否存在。
        int64_t error_code = 0;               ///< 原NSError码，仅error为true时有意义。
        std::array<char, 192> error_domain{}; ///< 原domain的有界完整副本。
        bool retained_references = false;     ///< 原命令的公开retainedReferences，不改写其值。
    };
    /** @brief 间接网格快照状态；只有copied来自终态后完整12字节，零网格也是有效原件。 */
    enum class Snapshot : size_t {
        pending,            ///< 只记录了地址及offset，尚未读取参数。
        copied,             ///< 原wait终态后已复制三个小端uint32。
        command_unmapped,   ///< 没有所属命令，禁止猜测可读时刻。
        wait_not_terminal,  ///< 原wait返回但SDK不是Completed/Error。
        unretained_command, ///< 原命令不保留资源，不宣称满足本工具的读取合同。
        buffer_nil,         ///< 原间接参数buffer为nil。
        offset_alignment,   ///< offset没有按四字节对齐。
        buffer_range,       ///< offset后的完整12字节不在buffer内。
        storage_not_shared, ///< 未观察额外同步，只允许共享内存。
        contents_nil        ///< 原公开contents不可读。
    };
    /** @brief 快照原因的稳定字段值。 @param state 实际状态。 @return 只读名称。 */
    std::string_view snapshot_name(Snapshot state) {
        constexpr std::array names{"pending",
                                   "copied_after_terminal_wait",
                                   "command_unmapped",
                                   "wait_not_terminal",
                                   "command_does_not_retain_resources",
                                   "buffer_nil",
                                   "offset_not_aligned_4",
                                   "buffer_range_less_than_12_bytes",
                                   "storage_not_shared",
                                   "contents_nil"};
        return names[size_t(state)];
    }
    /** @brief 同一命令内一次原公开编码器返回，不保留SDK对象。 */
    struct Encoder {
        uintptr_t pointer = 0;         ///< 原返回地址，含真实nil。
        uintptr_t bound = 0;           ///< 最近公开绑定的原管线地址。
        bool binding_observed = false; ///< 即使原绑定为nil也不与从未观察绑定混淆。
        size_t pipeline = missing;     ///< 原名称登记序号，允许明确缺映射。
        bool blit = false;             ///< true仅表示实际观察到blitCommandEncoder返回。
    };
    /** @brief 每次原dispatch，即使管线名称缺失也保留参数。 */
    struct Dispatch {
        uintptr_t encoder_address = 0;           ///< 原dispatch接收对象地址。
        uintptr_t bound = 0;                     ///< 最近原公开绑定地址；binding_observed为false时不作nil推断。
        size_t encoder = missing;                ///< 本命令内编码器序号。
        size_t pipeline = missing;               ///< 原管线登记序号，允许缺失。
        MTL::Size grid{};                        ///< 原线程组或线程网格。
        MTL::Size threads{};                     ///< 原线程组尺寸。
        bool individual_threads = false;         ///< 区分两个公开dispatch selector。
        bool binding_observed = false;           ///< 是否确实观察过所属编码器的绑定。
        bool indirect = false;                   ///< true仅来自原间接dispatch公开selector。
        uintptr_t indirect_buffer = 0;           ///< 原buffer地址；释放拥有引用后也保留。
        uint64_t indirect_offset = 0;            ///< 原SDK请求的字节offset。
        uint64_t indirect_length = 0;            ///< 终态后原SDK报告的buffer长度。
        bool indirect_metadata_observed = false; ///< 只有终态后确实查询buffer才可报告其长度。
        NS::SharedPtr<MTL::Buffer> held_buffer;  ///< 编码时额外retain，复制结束才释放，不读取GPU参数。
        std::array<uint32_t, 3> groups{};        ///< 终态后完整复制的12字节，不将size_t布局当作SDK参数。
        Snapshot snapshot = Snapshot::pending;   ///< 读取成功或明确拒绝，未读不伪装成零网格。
    };
    /** @brief 单个命令代次的有界编码记录；与4096项独立wait表分开。 */
    struct Command {
        uintptr_t pointer = 0;                          ///< 原命令地址，完成后相同地址可生成下一代次。
        bool completed_wait = false;                    ///< 已观察到本代次原wait返回。
        bool retired = false;                           ///< 后续factory已在相同地址返回新代次。
        uint64_t factory_begin = 0, factory_end = 0;    ///< 实际factory调用前后宿主时间。
        uint64_t first_encoder_begin = 0;               ///< 首次实际encoder factory调用前时间。
        uint64_t encoder_factory_ns = 0;                ///< 原encoder factory调用区间之和，非CPU忙碌时间。
        size_t commit_calls = 0, wait_calls = 0;        ///< 每代次实际SDK API调用数，不折叠重复wait。
        std::array<Encoder, per_command> encoders{};    ///< 完整公开编码器返回原件，含blit。
        std::array<Dispatch, per_command> dispatches{}; ///< 完整公开dispatch原件，含未知名称。
        size_t encoder_count = 0;                       ///< 本命令已存编码器数。
        size_t dispatch_count = 0;                      ///< 本命令已存dispatch数。
    };
    /** @brief 独立有界SDK调用原件；未映射也保留地址和时间。 */
    struct HostCall {
        uintptr_t pointer = 0;       ///< 实际接收/返回对象地址；factory允许nil。
        size_t command = missing;    ///< 对应factory代次，缺失不创建新代次。
        uint64_t begin = 0, end = 0; ///< 原方法调用区间，包含SDK阻塞但不等于CPU忙碌。
    };
    /** @brief 采样前分配；4096条wait不会被更多次编码器或dispatch挤占。 */
    struct Trace {
        std::array<HostCall, limit> factories{}, commits{}; ///< 与wait/command容量独立的调用原件。
        size_t factory_calls = 0, factory_count = 0;        ///< 所有factory调用数及已保存数。
        size_t commit_calls = 0, commit_count = 0;          ///< 所有commit调用数及已保存数。
        std::array<Wait, limit> rows{};                     ///< 独立完整wait原件，映射失败也先保留。
        std::array<Command, limit> commands{};              ///< 命令代次及各自512项有界编码记录。
        std::array<Dispatch, limit> orphan_dispatches{};    ///< 未能关联命令的dispatch原件。
        size_t wait_count = 0;                              ///< 已保存wait原件数。
        size_t waits = 0;                                   ///< 所有实际进入原SDK wait的次数，溢出后仍继续计数。
        size_t command_count = 0;                           ///< 已存命令代次数。
        size_t encoder_count = 0;                           ///< 全部原公开编码器创建次数，可大于4096。
        size_t dispatch_count = 0;                          ///< 全部原公开dispatch次数，可大于4096。
        size_t orphan_count = 0;                            ///< 已存无法关联命令的dispatch数。
        size_t wait_depth = 0;                              ///< 原wait重入深度，重入仍记录但拒绝成功。
        Issues issues;                                      ///< 容量与缺映射的精确原因，不能混成一个invalid。
    };
    thread_local Registry* registry = nullptr; ///< 只登记本线程，不改变后台SDK行为。
    thread_local Trace* active = nullptr;      ///< 非采样阶段为空。

    /** @brief 获取尚未等待完成的代次；地址复用生成新记录。
     * @param trace 预分配表。 @param pointer 原命令地址。 @return 序号或missing。
     */
    size_t command_index(Trace& trace, uintptr_t pointer) {
        for (size_t i = trace.command_count; i > 0; --i) {
            if (trace.commands[i - 1].pointer == pointer && !trace.commands[i - 1].retired) {
                return i - 1;
            }
        }
        return missing;
    }
    /** @brief 只有实际factory返回事件创建代次；CPU自测仅传入不透明标识。
     * @param trace 表。 @param pointer 原返回，可为nil。 @param begin 调用前。 @param end 返回后。
     */
    void record_factory(Trace& trace, uintptr_t pointer, uint64_t begin, uint64_t end) {
        ++trace.factory_calls;
        if (trace.factory_count == limit) {
            trace.issues.add(Reason::command_capacity, trace.waits, pointer);
            return;
        }
        auto& call = trace.factories[trace.factory_count++];
        call = {pointer, missing, begin, end};
        if (!pointer) {
            return;
        }
        const auto old = command_index(trace, pointer);
        if (old != missing) {
            trace.commands[old].retired = true;
        }
        if (trace.command_count == limit) {
            trace.issues.add(Reason::command_capacity, trace.waits, pointer);
            return;
        }
        const auto index = trace.command_count++;
        trace.commands[index].pointer = pointer;
        trace.commands[index].factory_begin = begin;
        trace.commands[index].factory_end = end;
        call.command = index;
    }
    /** @brief 记录原commit，未知或重复均不创建合法新命令。
     * @param trace 表。 @param pointer 接收地址。 @param begin 调用前。 @param end 返回后。
     */
    void record_commit(Trace& trace, uintptr_t pointer, uint64_t begin, uint64_t end) {
        ++trace.commit_calls;
        if (trace.commit_count == limit) {
            trace.issues.add(Reason::command_capacity, trace.waits, pointer);
            return;
        }
        const auto index = command_index(trace, pointer);
        trace.commits[trace.commit_count++] = {pointer, index, begin, end};
        if (index != missing) {
            ++trace.commands[index].commit_calls;
        }
    }
    /** @brief 绑定或dispatch接收对象的代次定位结果。 */
    struct Location {
        size_t command = missing; ///< 所属命令代次。
        size_t encoder = missing; ///< 命令内部编码器序号。
    };
    /** @brief 最近未完成命令内的实际编码器；不拿已完成对象地址冒充新对象。
     * @param trace 命令表。 @param pointer 原编码器地址。 @return 可明确缺失的定位。
     */
    Location encoder_index(const Trace& trace, uintptr_t pointer) {
        for (size_t i = trace.command_count; i > 0; --i) {
            const auto& command = trace.commands[i - 1];
            if (!command.retired && !command.completed_wait) {
                for (size_t j = command.encoder_count; j > 0; --j) {
                    if (command.encoders[j - 1].pointer == pointer && !command.encoders[j - 1].blit) {
                        return {i - 1, j - 1};
                    }
                }
            }
        }
        return {};
    }
    /** @brief 登记真实编码器返回，不让全词元编码数消耗wait容量。
     * @param trace 命令表。 @param command 原命令地址。 @param encoder 原返回地址。 @param blit 原selector种类。
     */
    void record_encoder(Trace& trace, uintptr_t command, uintptr_t encoder, bool blit) {
        ++trace.encoder_count;
        const auto index = command_index(trace, command);
        if (!encoder) {
            trace.issues.add(Reason::encoder_nil, trace.waits, command);
        }
        if (index == missing) {
            trace.issues.add(Reason::encoder_unmapped, trace.waits, command);
            return;
        }
        auto& row = trace.commands[index];
        if (row.encoder_count == per_command) {
            trace.issues.add(Reason::encoder_capacity, trace.waits, command);
        } else {
            row.encoders[row.encoder_count++] = {encoder, 0, false, missing, blit};
        }
    }
    /** @brief 保存原dispatch，即使无法关联编码器也保留孤立记录。
     * @param trace 命令表。 @param pointer 原编码器地址。 @param event 原参数及间接buffer拥有引用。
     */
    void append_dispatch(Trace& trace, uintptr_t pointer, Dispatch event) {
        ++trace.dispatch_count;
        const auto where = encoder_index(trace, pointer);
        event.encoder_address = pointer;
        if (where.command == missing) {
            trace.issues.add(Reason::encoder_unmapped, trace.waits, pointer);
            if (event.indirect) {
                event.snapshot = Snapshot::command_unmapped;
                event.held_buffer.reset(); // 未知命令永不读取，不能等另一个命令的wait冒充同步。
                trace.issues.add(Reason::indirect_snapshot, trace.waits, event.indirect_buffer);
            }
            if (trace.orphan_count == limit) {
                trace.issues.add(Reason::orphan_capacity, trace.waits, pointer);
            } else {
                trace.orphan_dispatches[trace.orphan_count++] = std::move(event);
            }
            return;
        }
        auto& row = trace.commands[where.command];
        const auto& encoder = row.encoders[where.encoder];
        event.bound = encoder.bound;
        event.encoder = where.encoder;
        event.pipeline = encoder.pipeline;
        event.binding_observed = encoder.binding_observed;
        if (row.dispatch_count == per_command) {
            trace.issues.add(Reason::dispatch_capacity, trace.waits, row.pointer);
        } else {
            row.dispatches[row.dispatch_count++] = std::move(event);
        }
    }
    /** @brief 保存直接dispatch，保持旧的两个公开selector及网格语义。
     * @param trace 命令表。 @param pointer 原编码器地址。 @param grid 原网格。
     * @param threads 原线程组。 @param individual 是否逐线程网格。
     */
    void record_dispatch(Trace& trace, uintptr_t pointer, MTL::Size grid, MTL::Size threads, bool individual) {
        Dispatch event{};
        event.grid = grid;
        event.threads = threads;
        event.individual_threads = individual;
        append_dispatch(trace, pointer, std::move(event));
    }
    /** @brief 纯主机读取前置检查；使用减法避免offset+12溢出，绝不解引用参数内存。
     * @param row 原请求。 @param length 原buffer长度。 @param terminal 原wait是否终态。
     * @param retained 原命令是否保留资源。 @param shared 是否共享内存。 @return pending才允许复制。
     */
    Snapshot snapshot_preflight(const Dispatch& row, uint64_t length, bool terminal, bool retained, bool shared) {
        if (!terminal) {
            return Snapshot::wait_not_terminal;
        }
        if (!retained) {
            return Snapshot::unretained_command;
        }
        if (!row.indirect_buffer) {
            return Snapshot::buffer_nil;
        }
        if (row.indirect_offset % alignof(uint32_t)) {
            return Snapshot::offset_alignment;
        }
        if (row.indirect_offset > length || length - row.indirect_offset < sizeof(row.groups)) {
            return Snapshot::buffer_range;
        }
        return shared ? Snapshot::pending : Snapshot::storage_not_shared;
    }
    /** @brief 仅对已通过前置检查的内存复制完整12字节；CPU自测复用，不调用SDK。
     * @param row 当前dispatch。 @param contents buffer起始地址，可为nil以测试拒绝。
     */
    void copy_indirect_groups(Dispatch& row, const void* contents) {
        if (row.snapshot != Snapshot::pending) {
            return;
        }
        if (!contents) {
            row.snapshot = Snapshot::contents_nil;
            return;
        }
        std::memcpy(
            row.groups.data(), static_cast<const std::byte*>(contents) + row.indirect_offset, sizeof(row.groups));
        row.grid = MTL::Size(row.groups[0], row.groups[1], row.groups[2]);
        row.snapshot = Snapshot::copied;
    }
    /** @brief 原wait返回后读取；命令及间接buffer均仍被retain，错误命令也保留原状态而不重试。
     * @param trace 全部原件。 @param row 原wait。 @note 记录的是终态buffer快照，不证明同地址的历史版本。
     */
    void snapshot_command(Trace& trace, const Wait& row) {
        if (row.command == missing) {
            return;
        }
        auto& command = trace.commands[row.command];
        const bool terminal = row.status == uint64_t(MTL::CommandBufferStatusCompleted) ||
                              row.status == uint64_t(MTL::CommandBufferStatusError);
        for (size_t i = 0; i < command.dispatch_count; ++i) {
            auto& event = command.dispatches[i];
            if (!event.indirect || event.snapshot != Snapshot::pending) {
                continue;
            }
            // 每次dispatch只尝试一次快照。重复wait保留首份拥有型字节及拒绝原因，
            // 不能用已释放的held_buffer覆盖此前记录，也不重读可能已复用的参数。
            auto* buffer = event.held_buffer.get();
            // 即使wait异常非终态，也绝不调用contents。buffer地址只作为证据保留。
            event.indirect_length = terminal && buffer ? uint64_t(buffer->length()) : 0;
            event.indirect_metadata_observed = terminal && buffer;
            const bool shared = terminal && buffer && buffer->storageMode() == MTL::StorageModeShared;
            event.snapshot =
                snapshot_preflight(event, event.indirect_length, terminal, row.retained_references, shared);
            if (event.snapshot == Snapshot::pending) {
                copy_indirect_groups(event, buffer->contents());
            }
            if (event.snapshot != Snapshot::copied) {
                trace.issues.add(Reason::indirect_snapshot, trace.waits, event.indirect_buffer);
            }
            event.held_buffer.reset();
        }
    }
    /** @brief 原样调用公开SDK创建并登记真实函数及返回管线。
     * @param object 原设备。 @param selector 原选择器。 @param function 原函数。 @param error 原输出。
     * @return 原SDK返回值，包括nil。
     */
    MTL::ComputePipelineState* observe_pipeline(id object, SEL selector, MTL::Function* function, NS::Error** error) {
        using Call = MTL::ComputePipelineState* (*)(id, SEL, MTL::Function*, NS::Error**);
        auto* result = reinterpret_cast<Call>(original_pipeline.load())(object, selector, function, error);
        if (registry) {
            if (registry->count == limit) {
                registry->issues.add(
                    Reason::pipeline_capacity, active ? active->waits : 0, reinterpret_cast<uintptr_t>(result));
            } else {
                auto& row = registry->rows[registry->count++];
                row.pointer = reinterpret_cast<uintptr_t>(result);
                if (!function || !function->name() || !copy_text(function->name()->utf8String(), row.name)) {
                    registry->issues.add(Reason::pipeline_name, active ? active->waits : 0, row.pointer);
                }
            }
        }
        return result;
    }
    /** @brief 原样创建新命令，代次只由实际factory返回事件定义。
     * @param object 原queue。 @param selector 原selector。 @return 原SDK结果，包括nil。
     */
    void* observe_command(id object, SEL selector) {
        using Call = void* (*)(id, SEL);
        auto* trace = active;
        const auto begin = trace ? now_ns() : 0;
        auto* result = reinterpret_cast<Call>(original_command.load())(object, selector);
        if (trace) {
            record_factory(*trace, reinterpret_cast<uintptr_t>(result), begin, now_ns());
        }
        return result;
    }
    /** @brief 原commit恰好转发一次，记录缺映射及重复事件，不推断物理GPU执行。
     * @param object 原命令。 @param selector 原selector。
     */
    void observe_commit(id object, SEL selector) {
        using Call = void (*)(id, SEL);
        auto* trace = active;
        const auto begin = trace ? now_ns() : 0;
        reinterpret_cast<Call>(original_commit.load())(object, selector);
        if (trace) {
            record_commit(*trace, reinterpret_cast<uintptr_t>(object), begin, now_ns());
        }
    }
    /** @brief 原样创建compute或blit编码器，只在采样时登记原命令。
     * @tparam Blit 是否为blit公开selector。 @param object 原命令。 @param selector 原选择器。
     * @return 原SDK编码器，包括nil。
     */
    template <bool Blit>
    void* observe_encoder(id object, SEL selector) {
        using Call = void* (*)(id, SEL);
        auto& original = Blit ? original_blit : original_encoder;
        auto* trace = active;
        const auto begin = trace ? now_ns() : 0;
        auto* result = reinterpret_cast<Call>(original.load())(object, selector);
        if (trace) {
            const auto end = now_ns();
            record_encoder(*trace, reinterpret_cast<uintptr_t>(object), reinterpret_cast<uintptr_t>(result), Blit);
            const auto index = command_index(*trace, reinterpret_cast<uintptr_t>(object));
            if (index != missing) {
                auto& command = trace->commands[index];
                if (command.first_encoder_begin == 0) {
                    command.first_encoder_begin = begin;
                }
                command.encoder_factory_ns += end - begin;
            }
        }
        return result;
    }
    /** @brief 原样绑定，再关联真实返回地址；缺名称不丢后续dispatch。
     * @param object 原编码器。 @param selector 原选择器。 @param pipeline 原绑定管线。
     */
    void observe_bind(id object, SEL selector, MTL::ComputePipelineState* pipeline) {
        using Call = void (*)(id, SEL, MTL::ComputePipelineState*);
        reinterpret_cast<Call>(original_bind.load())(object, selector, pipeline);
        if (active) {
            const auto pointer = reinterpret_cast<uintptr_t>(object);
            const auto where = encoder_index(*active, pointer);
            if (where.command == missing) {
                active->issues.add(Reason::encoder_unmapped, active->waits, pointer);
                return;
            }
            auto& encoder = active->commands[where.command].encoders[where.encoder];
            encoder.bound = reinterpret_cast<uintptr_t>(pipeline);
            encoder.binding_observed = true;
            encoder.pipeline = missing;
            if (pipeline && registry) {
                for (size_t i = registry->count; i > 0; --i) {
                    if (registry->rows[i - 1].pointer == encoder.bound) {
                        encoder.pipeline = i - 1;
                        break;
                    }
                }
            }
            if (encoder.pipeline == missing) {
                active->issues.add(Reason::pipeline_unmapped, active->waits, encoder.bound);
            }
        }
    }
    /** @brief 原样转发两种公开dispatch，不生成SDK结果。
     * @tparam Individual 是否逐线程网格。 @param object 原编码器。 @param selector 原选择器。
     * @param grid 原网格。 @param threads 原线程组。
     */
    template <bool Individual>
    void observe_dispatch(id object, SEL selector, MTL::Size grid, MTL::Size threads) {
        using Call = void (*)(id, SEL, MTL::Size, MTL::Size);
        auto& original = Individual ? original_threads : original_groups;
        reinterpret_cast<Call>(original.load())(object, selector, grid, threads);
        if (active) {
            record_dispatch(*active, reinterpret_cast<uintptr_t>(object), grid, threads, Individual);
        }
    }
    /** @brief 原样转发间接dispatch，编码期间仅保存地址/offset并retain，不读取任何args。
     * @param object 原编码器。 @param selector 原选择器。 @param buffer 原间接buffer。
     * @param offset 原字节偏移。 @param threads 原线程组。
     */
    void observe_indirect(id object, SEL selector, const MTL::Buffer* buffer, NS::UInteger offset, MTL::Size threads) {
        using Call = void (*)(id, SEL, const MTL::Buffer*, NS::UInteger, MTL::Size);
        reinterpret_cast<Call>(original_indirect.load())(object, selector, buffer, offset, threads);
        if (active) {
            Dispatch event{};
            event.threads = threads;
            event.indirect = true;
            event.indirect_buffer = reinterpret_cast<uintptr_t>(buffer);
            event.indirect_offset = uint64_t(offset);
            event.held_buffer = NS::RetainPtr(const_cast<MTL::Buffer*>(buffer));
            append_dispatch(*active, reinterpret_cast<uintptr_t>(object), std::move(event));
        }
    }
    /** @brief 独立预留每次wait的位置；任何映射问题都不能删除wait。
     * @param trace 预分配表。 @param pointer 原wait接收地址。 @return 表内下标或missing。
     */
    size_t reserve_wait(Trace& trace, uintptr_t pointer) {
        ++trace.waits;
        if (trace.wait_count == limit) {
            trace.issues.add(Reason::wait_capacity, trace.waits, pointer);
            return missing;
        }
        const auto index = trace.wait_count++;
        trace.rows[index].pointer = pointer;
        trace.rows[index].command = command_index(trace, pointer);
        if (trace.rows[index].command != missing) {
            ++trace.commands[trace.rows[index].command].wait_calls;
        }
        return index;
    }
    /** @brief 原wait无条件调用一次，之后保留原SDK状态；重入也记录，不静默丢wait。
     * @param object 原命令。 @param selector 原选择器。
     */
    void observe_wait(id object, SEL selector) {
        using Call = void (*)(id, SEL);
        auto* trace = active;
        if (!trace) {
            reinterpret_cast<Call>(original_wait.load())(object, selector);
            return;
        }
        // 保留原命令；另有每次间接dispatch的独占buffer引用，避免终态释放SDK内部引用后悬空。
        auto retained_command = NS::RetainPtr(reinterpret_cast<MTL::CommandBuffer*>(object));
        const auto pointer = reinterpret_cast<uintptr_t>(object);
        const auto index = reserve_wait(*trace, pointer);
        if (trace->wait_depth++ > 0) {
            trace->issues.add(Reason::nested_wait, trace->waits, pointer);
        }
        const auto begin = now_ns();
        reinterpret_cast<Call>(original_wait.load())(object, selector);
        const auto end = now_ns();
        --trace->wait_depth;
        if (index == missing) {
            return;
        }
        auto& row = trace->rows[index];
        if (row.command != missing) {
            trace->commands[row.command].completed_wait = true;
        }
        auto* command = reinterpret_cast<MTL::CommandBuffer*>(object);
        row.host_begin = begin;
        row.host_end = end;
        row.gpu_start = command->GPUStartTime();
        row.gpu_end = command->GPUEndTime();
        row.status = uint64_t(command->status());
        row.retained_references = command->retainedReferences();
        auto* error = command->error();
        row.error = error != nullptr;
        if (error) {
            row.error_code = int64_t(error->code());
            if (!error->domain() || !copy_text(error->domain()->utf8String(), row.error_domain)) {
                trace->issues.add(Reason::error_domain, trace->waits, pointer);
            }
        }
        snapshot_command(*trace, row); // 原状态/error完整保存后再作无抛出诊断，不能覆盖模型的首错。
    }
    /** @brief 异常安全的登记或采样窗口，不接入模型observer。 */
    struct Window {
        /** @brief 切换一个线程局部观察地址。 @param value 预分配命令表。 */
        explicit Window(Trace& value) {
            require(!active, ErrorCode::invalid_argument, "Nested SDK trace window");
            active = &value;
        }
        /** @brief 退出采样，不改变SDK对象。 */
        ~Window() {
            active = nullptr;
        }
        Window(const Window&) = delete; ///< 禁止复制，避免提前结束采样。
    };
    /** @brief 整个初始化/预热/采样期间的函数名称登记窗口。 */
    struct Names {
        /** @brief 开启有界登记。 @param value 预分配管线表。 */
        explicit Names(Registry& value) {
            require(!registry, ErrorCode::invalid_argument, "Nested pipeline registry");
            registry = &value;
        }
        /** @brief 异常时也在恢复SDK方法之前清除地址。 */
        ~Names() {
            registry = nullptr;
        }
        Names(const Names&) = delete; ///< 禁止复制，避免地址悬空。
    };
    /** @brief 保留公共API原错误。 @tparam T 成功类型。 @param value 原结果。 @return 拥有值或void。 */
    template <class T>
    auto take(Result<T> value) {
        if (!value) {
            fail_owned(std::move(value).error());
        }
        if constexpr (!std::is_void_v<T>) {
            return std::move(*value);
        }
    }
    /** @brief 保存完整独占小数组。 @param path 新文件。 @param bytes 完整拥有载荷。 */
    void save(const fs::path& path, std::span<const std::byte> bytes) {
        auto file = cli_output::new_file(path);
        file.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
        file.close();
    }
    /** @brief 小型JSON取证。 @param path 新文件。 @param value 完整记录。 */
    void save_json(const fs::path& path, const V& value) {
        const auto text = json::dump(value) + "\n";
        save(path, std::as_bytes(std::span(text)));
    }
    /** @brief 完整摘要的小写十六进制。 @param digest SDK摘要。 @return SHA字符串。 */
    std::string hex(const gpu::detail::MetalLibraryDigest& digest) {
        std::string result;
        for (const auto byte : digest) {
            result += std::format("{:02x}", byte);
        }
        return result;
    }
    /** @brief MTL原三维参数。 @param size 原网格。 @return 三个整数。 */
    V shape(MTL::Size size) {
        return V(V::Array{json::number(uint64_t(size.width)),
                          json::number(uint64_t(size.height)),
                          json::number(uint64_t(size.depth))});
    }
    /** @brief 无效时间仍用原位保留；JSON数值绝不写NaN。 @param value SDK原值。 @return 有限数或null。 */
    V finite_number(double value) {
        return std::isfinite(value) ? json::number(value) : V();
    }
    /** @brief 完整原因数组，保留首次地址与事件次序。
     * @param issues 原因表。 @return 只包含实际发生的原因，不填假成功。
     */
    V issue_document(const Issues& issues) {
        constexpr std::array labels{"wait_capacity",
                                    "command_capacity",
                                    "encoders_per_command_capacity",
                                    "dispatches_per_command_capacity",
                                    "orphan_dispatch_capacity",
                                    "pipeline_capacity",
                                    "nested_wait",
                                    "pipeline_name_missing_or_truncated",
                                    "SDK_encoder_returned_nil",
                                    "encoder_unmapped",
                                    "pipeline_unmapped",
                                    "SDK_error_domain_missing_or_truncated",
                                    "indirect_snapshot_refused"};
        static_assert(labels.size() == size_t(Reason::count));
        V::Array rows;
        for (size_t i = 0; i < labels.size(); ++i) {
            const auto& row = issues.rows[i];
            if (row.count) {
                rows.emplace_back(
                    V::Object{{"reason", V(std::string(labels[i]))},
                              {"fatal", V(i <= size_t(Reason::nested_wait) || i == size_t(Reason::indirect_snapshot))},
                              {"count", json::number(row.count)},
                              {"first_wait_calls_entered", json::number(row.first_waits)},
                              {"first_SDK_address", json::number(uint64_t(row.first_address))}});
            }
        }
        return V(std::move(rows));
    }
    /** @brief 每个原dispatch原件，缺映射处使用null及明确标记。
     * @param row 原dispatch。 @param names 原名称表。 @return 不伪造函数名的记录。
     */
    V dispatch_document(const Dispatch& row, const Registry& names) {
        const bool named = row.pipeline < names.count && names.rows[row.pipeline].name[0] != '\0';
        const bool mapped = named && row.encoder != missing && row.binding_observed && row.bound != 0 &&
                            (!row.indirect || row.snapshot == Snapshot::copied);
        return V(V::Object{
            {"encoder_index_in_command", row.encoder == missing ? V() : json::number(uint64_t(row.encoder))},
            {"encoder_address", json::number(uint64_t(row.encoder_address))},
            {"binding_observed", V(row.binding_observed)},
            {"bound_pipeline_address", row.binding_observed ? json::number(uint64_t(row.bound)) : V()},
            {"pipeline_index", row.pipeline == missing ? V() : json::number(uint64_t(row.pipeline))},
            {"function_name", named ? V(std::string(names.rows[row.pipeline].name.data())) : V()},
            {"mapping", V(std::string(mapped ? "mapped" : "unmapped"))},
            {"dispatch_kind", V(std::string(row.indirect ? "indirect_threadgroups" : "direct"))},
            {"selector",
             V(std::string(row.indirect
                               ? "dispatchThreadgroupsWithIndirectBuffer:indirectBufferOffset:threadsPerThreadgroup:"
                           : row.individual_threads ? "dispatchThreads:threadsPerThreadgroup:"
                                                    : "dispatchThreadgroups:threadsPerThreadgroup:"))},
            {"grid", !row.indirect || row.snapshot == Snapshot::copied ? shape(row.grid) : V()},
            {"indirect_buffer_address", row.indirect ? json::number(uint64_t(row.indirect_buffer)) : V()},
            {"indirect_buffer_offset", row.indirect ? json::number(row.indirect_offset) : V()},
            {"indirect_buffer_length_after_wait",
             row.indirect_metadata_observed ? json::number(row.indirect_length) : V()},
            {"indirect_snapshot", row.indirect ? V(std::string(snapshot_name(row.snapshot))) : V()},
            {"indirect_groups_u32_le", row.indirect && row.snapshot == Snapshot::copied ? shape(row.grid) : V()},
            {"threads_per_threadgroup", shape(row.threads)}});
    }
    /** @brief 基于实际公开编码器返回分类，不从空kernel列表猜测blit。
     * @param command 该代次原件，允许缺映射。 @return compute/blit/mixed/unmapped。
     */
    std::string_view command_kind(const Command* command) {
        bool compute = false, blit = false;
        if (command) {
            for (size_t i = 0; i < command->encoder_count; ++i) {
                const auto& encoder = command->encoders[i];
                if (encoder.pointer) {
                    (encoder.blit ? blit : compute) = true;
                }
            }
        }
        return compute ? (blit ? "mixed" : "compute") : (blit ? "blit" : "unmapped");
    }
    /** @brief 编码器原返回和dispatch原件，blit不会成为kernel。
     * @param command 命令代次。 @param names 原函数登记表。 @return 独立编码原件。
     */
    V encoding_document(const Command& command, const Registry& names) {
        V::Array encoders, kernels;
        for (size_t i = 0; i < command.encoder_count; ++i) {
            const auto& row = command.encoders[i];
            encoders.emplace_back(
                V::Object{{"encoder_index_in_command", json::number(uint64_t(i))},
                          {"returned_encoder_address", json::number(uint64_t(row.pointer))},
                          {"SDK_returned_nil", V(row.pointer == 0)},
                          {"selector", V(std::string(row.blit ? "blitCommandEncoder" : "computeCommandEncoder"))}});
        }
        for (size_t i = 0; i < command.dispatch_count; ++i) {
            kernels.push_back(dispatch_document(command.dispatches[i], names));
        }
        return V(V::Object{{"kind", V(std::string(command_kind(&command)))},
                           {"encoders", V(std::move(encoders))},
                           {"kernels", V(std::move(kernels))}});
    }
    /** @brief 全部原wait逐项导出，编码容量不足也不影响wait原件表。
     * @param trace 命令及独立wait表。 @param names 名称表。 @return 含具体失效原因的原始JSON。
     */
    V raw_trace(const Trace& trace, const Registry& names) {
        V::Array pipelines, commands, pending, orphans;
        V::Array factories, commits, generations;
        const auto calls = [](const auto& rows, size_t count) {
            V::Array out;
            for (size_t i = 0; i < count; ++i) {
                const auto& row = rows[i];
                out.emplace_back(
                    V::Object{{"ordinal", json::number(uint64_t(i + 1))},
                              {"object_address", json::number(uint64_t(row.pointer))},
                              {"command_index", row.command == missing ? V() : json::number(uint64_t(row.command))},
                              {"host_begin_ns", json::number(row.begin)},
                              {"host_end_ns", json::number(row.end)}});
            }
            return out;
        };
        factories = calls(trace.factories, trace.factory_count);
        commits = calls(trace.commits, trace.commit_count);
        for (size_t i = 0; i < trace.command_count; ++i) {
            const auto& row = trace.commands[i];
            generations.emplace_back(V::Object{{"command_index", json::number(uint64_t(i))},
                                               {"object_address", json::number(uint64_t(row.pointer))},
                                               {"factory_begin_ns", json::number(row.factory_begin)},
                                               {"factory_end_ns", json::number(row.factory_end)},
                                               {"first_encoder_call_begin_ns", json::number(row.first_encoder_begin)},
                                               {"sum_encoder_factory_call_ns", json::number(row.encoder_factory_ns)},
                                               {"SDK_commit_calls", json::number(uint64_t(row.commit_calls))},
                                               {"SDK_wait_calls", json::number(uint64_t(row.wait_calls))},
                                               {"retired_by_later_factory", V(row.retired)}});
        }
        bool mapped = !trace.issues.any() && !names.issues.any();
        size_t saved_encoders = 0, saved_dispatches = 0;
        for (size_t i = 0; i < names.count; ++i) {
            const auto& row = names.rows[i];
            pipelines.emplace_back(V::Object{{"pipeline_index", json::number(uint64_t(i))},
                                             {"function_name", row.name[0] ? V(std::string(row.name.data())) : V()},
                                             {"returned_pipeline_address", json::number(uint64_t(row.pointer))},
                                             {"SDK_returned_nil", V(row.pointer == 0)}});
        }
        for (size_t i = 0; i < trace.command_count; ++i) {
            const auto& row = trace.commands[i];
            saved_encoders += row.encoder_count;
            saved_dispatches += row.dispatch_count;
            if (!row.completed_wait) {
                mapped = false;
                pending.emplace_back(V::Object{{"command_index", json::number(uint64_t(i))},
                                               {"command_address", json::number(uint64_t(row.pointer))},
                                               {"encoding", encoding_document(row, names)}});
            }
            for (size_t j = 0; j < row.dispatch_count; ++j) {
                const auto& dispatch = row.dispatches[j];
                const auto index = dispatch.pipeline;
                if (index >= names.count || names.rows[index].name[0] == '\0' || dispatch.encoder == missing ||
                    !dispatch.binding_observed || !dispatch.bound ||
                    (dispatch.indirect && dispatch.snapshot != Snapshot::copied)) {
                    mapped = false;
                }
            }
        }
        for (size_t i = 0; i < trace.orphan_count; ++i) {
            orphans.push_back(dispatch_document(trace.orphan_dispatches[i], names));
        }
        for (size_t i = 0; i < trace.wait_count; ++i) {
            const auto& row = trace.rows[i];
            const auto* command = row.command < trace.command_count ? &trace.commands[row.command] : nullptr;
            const auto kind = command_kind(command);
            if (kind == "unmapped" || (kind != "blit" && command && command->dispatch_count == 0)) {
                mapped = false;
            }
            auto encoding = command ? encoding_document(*command, names)
                                    : V(V::Object{{"kind", V(std::string("unmapped"))},
                                                  {"encoders", V(V::Array{})},
                                                  {"kernels", V(V::Array{})}});
            commands.emplace_back(V::Object{
                {"command_index", command ? json::number(uint64_t(row.command)) : V()},
                {"command_address", json::number(uint64_t(row.pointer))},
                {"wait_ordinal", json::number(uint64_t(i + 1))},
                {"host_wait_begin_ns", json::number(row.host_begin)},
                {"host_wait_end_ns", json::number(row.host_end)},
                {"host_wait_ns", json::number(row.host_end >= row.host_begin ? row.host_end - row.host_begin : 0)},
                {"GPU_start_seconds", finite_number(row.gpu_start)},
                {"GPU_end_seconds", finite_number(row.gpu_end)},
                {"GPU_start_f64_bits", json::number(std::bit_cast<uint64_t>(row.gpu_start))},
                {"GPU_end_f64_bits", json::number(std::bit_cast<uint64_t>(row.gpu_end))},
                {"SDK_status", json::number(row.status)},
                {"SDK_error_present", V(row.error)},
                {"SDK_error_code", row.error ? json::number(row.error_code) : V()},
                {"SDK_error_domain", row.error ? V(std::string(row.error_domain.data())) : V()},
                {"SDK_retained_references", V(row.retained_references)},
                {"observed_command_kind", V(std::string(kind))},
                {"encoding", std::move(encoding)}});
        }
        return V(V::Object{
            {"schema", V(std::string("gpu-SDK-command-trace-v1"))},
            {"factory_calls", json::number(uint64_t(trace.factory_calls))},
            {"saved_factory_calls", json::number(uint64_t(trace.factory_count))},
            {"SDK_commit_calls", json::number(uint64_t(trace.commit_calls))},
            {"saved_commit_calls", json::number(uint64_t(trace.commit_count))},
            {"command_generations", V(std::move(generations))},
            {"factories", V(std::move(factories))},
            {"commits", V(std::move(commits))},
            {"SDK_call_scope",
             V(std::string("current thread default commandBuffer and commit selectors; not physical GPU submissions"))},
            {"wait_capacity", json::number(uint64_t(limit))},
            {"command_capacity", json::number(uint64_t(limit))},
            {"encoders_per_command_capacity", json::number(uint64_t(per_command))},
            {"dispatches_per_command_capacity", json::number(uint64_t(per_command))},
            {"pipeline_capacity", json::number(uint64_t(limit))},
            {"orphan_dispatch_capacity", json::number(uint64_t(limit))},
            {"fatal_trace_error", V(trace.issues.fatal() || names.issues.fatal())},
            {"trace_issues", issue_document(trace.issues)},
            {"registry_issues", issue_document(names.issues)},
            {"kernel_mapping_complete", V(mapped)},
            {"indirect_dispatch_observed", V(true)},
            {"indirect_groups_snapshot_bytes", json::number(uint64_t(12))},
            {"indirect_groups_read_phase",
             V(std::string("after original terminal wait, command and buffers retained"))},
            {"indirect_snapshot_scope",
             V(std::string(
                 "final buffer bytes; not historical per-dispatch versions if GPU overwrites the same offset"))},
            {"indirect_per_dispatch_argument_history_verified", V(false)},
            {"blit_operation_methods_observed", V(false)},
            {"pipeline_names_include_initialization_and_warmup", V(true)},
            {"commands_include_warmup_or_reset", V(false)},
            {"public_wait_calls", json::number(uint64_t(trace.waits))},
            {"saved_wait_records", json::number(uint64_t(trace.wait_count))},
            {"command_records", json::number(uint64_t(trace.command_count))},
            {"encoder_creation_calls", json::number(uint64_t(trace.encoder_count))},
            {"saved_encoder_records", json::number(uint64_t(saved_encoders))},
            {"dispatch_calls", json::number(uint64_t(trace.dispatch_count))},
            {"saved_mapped_command_dispatch_records", json::number(uint64_t(saved_dispatches))},
            {"pipelines", V(std::move(pipelines))},
            {"commands", V(std::move(commands))},
            {"commands_without_observed_wait", V(std::move(pending))},
            {"orphan_dispatches", V(std::move(orphans))}});
    }
    /** @brief 保留模型首错的类别与完整消息；诊断失效不会替换它。
     * @param error 原异常。 @return error.json载荷，非引擎异常的类别明确为null。
     */
    V error_document(const std::exception& error) {
        const auto* failure = dynamic_cast<const Failure*>(&error);
        return V(V::Object{{"status", V(std::string("error"))},
                           {"error_code", failure ? V(std::string(error_name(failure->error.code))) : V()},
                           {"message", V(failure ? failure->error.message : std::string(error.what()))},
                           {"success_published", V(false)}});
    }
    /** @brief 纯CPU间接参数回归，只有普通字节数组和不透明主机标识，绝不构造SDK对象或状态。
     * @param trace 空的主机表；覆盖正常/零网格/边界/代次/未知映射及首错保留。
     */
    void self_test_indirect(Trace& trace) {
        const std::array<uint32_t, 5> bytes{0xdeadbeef, 7, 8, 9, 0xcafebabe};
        Dispatch row{};
        row.indirect = true;
        row.indirect_buffer = 333; // 仅CPU不透明标识，不可传给SDK。
        row.indirect_offset = 4;
        row.indirect_length = sizeof(bytes);
        row.snapshot = snapshot_preflight(row, sizeof(bytes), true, true, true);
        copy_indirect_groups(row, bytes.data());
        require(row.snapshot == Snapshot::copied && row.groups == std::array<uint32_t, 3>{7, 8, 9} &&
                    row.grid.width == 7 && row.grid.height == 8 && row.grid.depth == 9,
                ErrorCode::numerical,
                "CPU indirect complete 12 bytes at nonzero offset");
        const auto check_refusal = [&](Snapshot expected, uint64_t length, bool terminal, bool retained, bool shared) {
            row.snapshot = snapshot_preflight(row, length, terminal, retained, shared);
            const auto before = row.groups;
            copy_indirect_groups(row, nullptr); // 拒绝状态必须禁止读取，不将未知参数伪造为零。
            require(row.snapshot == expected && row.groups == before,
                    ErrorCode::numerical,
                    "CPU indirect refusal must retain original bytes");
        };
        check_refusal(Snapshot::wait_not_terminal, sizeof(bytes), false, true, true);
        check_refusal(Snapshot::unretained_command, sizeof(bytes), true, false, true);
        check_refusal(Snapshot::storage_not_shared, sizeof(bytes), true, true, false);
        check_refusal(Snapshot::buffer_range, 15, true, true, true); // offset4+12差一字节。
        row.indirect_offset = 24;
        check_refusal(Snapshot::buffer_range, sizeof(bytes), true, true, true);
        row.indirect_offset = std::numeric_limits<uint64_t>::max() - 3;
        check_refusal(Snapshot::buffer_range, std::numeric_limits<uint64_t>::max(), true, true, true);
        row.indirect_offset = 1;
        check_refusal(Snapshot::offset_alignment, sizeof(bytes), true, true, true);
        row.indirect_offset = 4;
        row.indirect_buffer = 0;
        check_refusal(Snapshot::buffer_nil, sizeof(bytes), true, true, true);
        row.indirect_buffer = 333;
        row.snapshot = snapshot_preflight(row, 16, true, true, true); // 完整边界正好12B。
        copy_indirect_groups(row, nullptr);
        require(row.snapshot == Snapshot::contents_nil, ErrorCode::numerical, "CPU nil contents refusal");
        const std::array<uint32_t, 5> zero{111, 0, 1, 1, 222};
        row.snapshot = snapshot_preflight(row, sizeof(zero), true, true, true);
        copy_indirect_groups(row, zero.data());
        require(row.snapshot == Snapshot::copied && row.groups == std::array<uint32_t, 3>{0, 1, 1},
                ErrorCode::numerical,
                "CPU actual zero grid must remain a copied zero grid");
        Registry names;
        names.count = 1;
        names.rows[0].pointer = 444;
        copy_text("CPU host-table fixture; not SDK", names.rows[0].name);
        for (size_t generation = 0; generation < 2; ++generation) {
            record_factory(trace, 100, 1, 2);
            record_encoder(trace, 100, 200, false);
            row.snapshot = Snapshot::pending;
            row.grid = {};
            row.groups = {};
            const auto& source = generation ? zero : bytes;
            append_dispatch(trace, 200, row);
            auto& command = trace.commands[generation];
            auto& event = command.dispatches[0];
            event.bound = 444;
            event.binding_observed = true;
            event.pipeline = 0;
            require(event.snapshot == Snapshot::pending && event.groups == std::array<uint32_t, 3>{} &&
                        std::holds_alternative<std::nullptr_t>(dispatch_document(event, names).at("grid").data),
                    ErrorCode::numerical,
                    "CPU encoding must not read indirect args or claim completeness");
            const auto wait = reserve_wait(trace, 100);
            require(wait == generation && trace.rows[wait].command == generation,
                    ErrorCode::numerical,
                    "CPU indirect command/buffer/encoder address reuse generations");
            // 仅测试纯主机复制函数的调用顺序，不构造或伪造任何SDK返回终态。
            event.snapshot = snapshot_preflight(event, sizeof(source), true, true, true);
            copy_indirect_groups(event, source.data());
            command.completed_wait = true;
            require(dispatch_document(event, names).at("mapping").string() == "mapped",
                    ErrorCode::numerical,
                    "CPU named and copied indirect dispatch mapping");
            event.indirect_length = sizeof(source);
            event.indirect_metadata_observed = true;
            const auto saved = event.groups;
            const auto issues = trace.issues.any();
            snapshot_command(trace, trace.rows[wait]); // 状态仍为默认值；已完成快照必须在任何SDK访问前跳过。
            require(event.snapshot == Snapshot::copied && event.groups == saved &&
                        event.indirect_length == sizeof(source) && event.indirect_metadata_observed &&
                        trace.issues.any() == issues,
                    ErrorCode::numerical,
                    "CPU duplicate snapshot preserves first owned bytes and metadata without SDK");
            event.snapshot = Snapshot::contents_nil;
            snapshot_command(trace, trace.rows[wait]);
            require(event.snapshot == Snapshot::contents_nil && event.groups == saved &&
                        event.indirect_length == sizeof(source) && event.indirect_metadata_observed &&
                        trace.issues.any() == issues,
                    ErrorCode::numerical,
                    "CPU duplicate snapshot preserves first refusal without SDK");
            event.snapshot = Snapshot::copied;
        }
        require(trace.commands[0].dispatches[0].groups == std::array<uint32_t, 3>{7, 8, 9} &&
                    trace.commands[1].dispatches[0].groups == std::array<uint32_t, 3>{0, 1, 1},
                ErrorCode::numerical,
                "CPU buffer address reuse must not overwrite prior owned snapshot");
        append_dispatch(trace, 999, row);
        const auto& orphan = trace.orphan_dispatches[0];
        require(orphan.snapshot == Snapshot::command_unmapped && trace.issues.fatal() &&
                    std::holds_alternative<std::nullptr_t>(dispatch_document(orphan, names).at("grid").data) &&
                    dispatch_document(orphan, names).at("mapping").string() == "unmapped" &&
                    !raw_trace(trace, names).at("kernel_mapping_complete").boolean(),
                ErrorCode::numerical,
                "CPU unknown indirect mapping must refuse completeness");
        std::string primary("Original SDK status5");
        primary.push_back('\0');
        primary += "owned suffix";
        try {
            take(Result<int>(std::unexpected(Error{ErrorCode::io, primary})));
            fail(ErrorCode::numerical, "CPU original model error was swallowed");
        }
        catch (const Failure& error) {
            require(error.error.code == ErrorCode::io && error.error.message == primary &&
                        error_document(error).at("message").string() == primary &&
                        error_document(error).at("error_code").string() == "io" && trace.wait_count == 2,
                    ErrorCode::numerical,
                    "CPU preserve first owned error despite trace refusal");
        }
    }
    /** @brief CPU纯记录回归：不调用SDK、不生成GPU状态/时间或数值成功收据。
     * @return 只有主机表容量、代次及缺映射合同均通过才0。
     */
    int self_test() {
        auto trace = std::make_unique<Trace>();
        for (size_t i = 0; i < 3395; ++i) {
            record_factory(*trace, 1, 1, 2);
            record_encoder(*trace, 1, 2, false); // 明确的CPU不透明标识，绝不是SDK返回对象。
            record_encoder(*trace, 1, 3, false);
            record_dispatch(*trace, 2, {1, 1, 1}, {32, 1, 1}, false);
            record_dispatch(*trace, 3, {1, 1, 1}, {64, 1, 1}, false);
            const auto wait = reserve_wait(*trace, 1);
            require(wait == i && trace->rows[i].command == i, ErrorCode::numerical, "CPU address reuse generation");
            trace->commands[i].completed_wait = true;
        }
        require(trace->wait_count == 3395 && trace->encoder_count == 6790 && trace->dispatch_count == 6790 &&
                    !trace->issues.any(),
                ErrorCode::numerical,
                "CPU multi-encoder table regression");
        record_factory(*trace, 1, 1, 2);
        record_encoder(*trace, 1, 4, true);
        const auto blit = reserve_wait(*trace, 1);
        require(command_kind(&trace->commands[trace->rows[blit].command]) == "blit",
                ErrorCode::numerical,
                "CPU blit classification");
        trace->commands[trace->rows[blit].command].completed_wait = true;
        record_factory(*trace, 1, 1, 2);
        const auto unknown = reserve_wait(*trace, 1);
        require(command_kind(&trace->commands[trace->rows[unknown].command]) == "unmapped",
                ErrorCode::numerical,
                "CPU unknown wait retained");
        trace->commands[trace->rows[unknown].command].completed_wait = true;
        record_dispatch(*trace, 999, {1, 1, 1}, {1, 1, 1}, true);
        require(
            trace->orphan_count == 1 && !trace->issues.fatal(), ErrorCode::numerical, "CPU orphan dispatch retained");
        const auto before = trace->wait_count;
        record_factory(*trace, 1, 1, 2);
        const auto test_command = command_index(*trace, 1);
        for (size_t i = 0; i <= per_command; ++i) {
            record_encoder(*trace, 1, 10 + i, false);
            record_dispatch(*trace, 10, {1, 1, 1}, {1, 1, 1}, false);
        }
        require(trace->issues.rows[size_t(Reason::encoder_capacity)].count == 1 &&
                    trace->issues.rows[size_t(Reason::dispatch_capacity)].count == 1,
                ErrorCode::numerical,
                "CPU exact per-command overflow reasons");
        require(reserve_wait(*trace, 1) == before && trace->rows[before].command == test_command,
                ErrorCode::numerical,
                "CPU encoder overflow must not discard wait");
        while (trace->wait_count < limit) {
            reserve_wait(*trace, 1);
        }
        require(reserve_wait(*trace, 1) == missing && trace->waits == limit + 1 &&
                    trace->issues.rows[size_t(Reason::wait_capacity)].count == 1,
                ErrorCode::numerical,
                "CPU wait overflow explicit refusal");
        const Registry empty;
        const auto document = raw_trace(*trace, empty);
        require(document.at("saved_wait_records").u64() == limit && document.at("commands").array().size() == limit &&
                    document.at("fatal_trace_error").boolean() && !document.at("kernel_mapping_complete").boolean(),
                ErrorCode::numerical,
                "CPU partial trace serialization retains all waits");
        trace.reset(); // 512项/命令需要数百MiB，CPU自测不同时保留两份大表。
        auto command_overflow = std::make_unique<Trace>();
        command_overflow->command_count = limit; // 仅主机表容量夹具，不构造任何SDK对象或GPU结果。
        record_factory(*command_overflow, 123, 1, 2);
        require(reserve_wait(*command_overflow, 123) == 0 && command_overflow->wait_count == 1 &&
                    command_overflow->rows[0].pointer == 123 && command_overflow->rows[0].command == missing &&
                    command_overflow->issues.rows[size_t(Reason::command_capacity)].count == 1,
                ErrorCode::numerical,
                "CPU command-map overflow must still preserve raw wait");
        command_overflow.reset();
        trace = std::make_unique<Trace>();
        self_test_indirect(*trace);
        trace.reset();
        trace = std::make_unique<Trace>();
        record_factory(*trace, 55, 1, 2);
        record_commit(*trace, 55, 3, 4);
        const auto first_wait = reserve_wait(*trace, 55);
        trace->commands[0].completed_wait = true;
        const auto duplicate_wait = reserve_wait(*trace, 55);
        require(trace->command_count == 1 && trace->rows[first_wait].command == 0 &&
                    trace->rows[duplicate_wait].command == 0 && trace->commands[0].wait_calls == 2,
                ErrorCode::numerical,
                "CPU repeated wait must not create a new command generation");
        record_commit(*trace, 55, 5, 6);
        require(trace->command_count == 1 && trace->commands[0].commit_calls == 2 && trace->commit_count == 2,
                ErrorCode::numerical,
                "CPU duplicate commit is two events, not a new generation");
        record_factory(*trace, 66, 7, 8);
        record_encoder(*trace, 66, 88, false);
        record_factory(*trace, 66, 9, 10); // 未wait地址复用必须由factory新事件分开。
        require(trace->command_count == 3 && trace->commands[1].retired && command_index(*trace, 66) == 2,
                ErrorCode::numerical,
                "CPU no-wait address reuse generation");
        require(encoder_index(*trace, 88).command == missing,
                ErrorCode::numerical,
                "CPU retired generation encoder must not map to a fresh command");
        record_commit(*trace, 55, 11, 12);
        record_commit(*trace, 66, 13, 14);
        require(trace->commits[2].command == 0 && trace->commits[3].command == 2,
                ErrorCode::numerical,
                "CPU interleaved command commits retain factory identity");
        record_commit(*trace, 777, 15, 16);
        record_factory(*trace, 0, 17, 18);
        require(trace->commits[4].command == missing && trace->command_count == 3 && trace->factories[3].pointer == 0 &&
                    trace->factories[3].command == missing,
                ErrorCode::numerical,
                "CPU unknown commit and nil factory remain explicit, never create valid generation");
        const auto waits_before = trace->wait_count;
        trace->commit_count = limit;
        record_commit(*trace, 66, 19, 20);
        require(trace->commit_calls == 6 && trace->commit_count == limit && trace->wait_count == waits_before,
                ErrorCode::numerical,
                "CPU commit overflow independent of wait table");
        trace->factory_count = limit;
        record_factory(*trace, 99, 21, 22);
        require(trace->factory_calls == 5 && trace->factory_count == limit && trace->command_count == 3,
                ErrorCode::numerical,
                "CPU factory overflow retains total without inventing command");
        std::println(
            "PASS CPU-only table regression: >4096 encoding events, 3395 reused command addresses, blit/unmapped, "
            "512 per-command capacities; indirect 12B/zero/offset/range/reuse/unmapped/first error; "
            "{} bytes preallocated; no SDK called",
            sizeof(Trace));
        return 0;
    }
} // namespace
} // namespace engine::test::sdk_profile
