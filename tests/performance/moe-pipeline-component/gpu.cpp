/** @file
 * @brief 八槽MoE独立Metal组件：原串行GPU流水逐位对照及PRIVATE完整读回。
 * @note 只在--run创建实际设备；不链接引擎、不改变默认工厂、不测试模型或性能。
 */
#define NS_PRIVATE_IMPLEMENTATION
#define MTL_PRIVATE_IMPLEMENTATION
#include <CoreFoundation/CoreFoundation.h>
#include <Metal/Metal.hpp>
#include <boost/ut.hpp>
#include <cerrno>
#include <cfenv>
#include <exception>
#include <fcntl.h>
#include <filesystem>
#include <format>
#include <map>
#include <memory>
#include <print>
#include <set>
#include <sys/stat.h>
#include <unistd.h>
#include "fixtures.hpp"

namespace {
using namespace pipeline_test;
using namespace boost::ut;
namespace fs = std::filesystem;
constexpr std::string_view revision = "a738eae2d62f2a899e8a28b6d7783c4d9163892c"; ///< 唯一父源码。
constexpr std::string_view producer =
    KS_REFERENCE_WORKSPACE "/.reference-artifacts/worktrees/engine-qwen-moe-pipeline-v5"; ///< 最终v5。
constexpr size_t padding = 128;   ///< 私有allocation两端字节保护区。
constexpr std::byte canary{0x6d}; ///< 可见越界写标记；不构成无读取证明。

/** @brief 收养SDK实际+1返回，空对象不调用成员。 */
struct Release {
    /** @brief 独占释放。 @tparam T SDK对象类型。 @param p 原对象。 */
    template <class T>
    void operator()(T* p) const noexcept {
        if (p) {
            p->release();
        }
    }
};
/** @brief SDK对象独占所有权。 @tparam T SDK类型。 */
template <class T>
using Owner = std::unique_ptr<T, Release>;
/** @brief JSON原字节转义。 @param s 原字符串。 @return JSON文字。 */
std::string quote(std::string_view s) {
    std::string out = "\"";
    for (unsigned char c : s) {
        if (c == '"' || c == '\\') {
            out += '\\';
            out += char(c);
        } else if (c < 32) {
            out += std::format("\\u{:04x}", unsigned(c));
        } else {
            out += char(c);
        }
    }
    return out + '"';
}
/** @brief CF读取SDK实际字符串，不对tagged NSString调用代理成员。
 * @param s 原对象。 @return 含嵌入NUL的完整UTF8字节。
 */
std::string sdk_string(const NS::String* s) {
    if (!s) {
        return {};
    }
    const auto cf = reinterpret_cast<CFStringRef>(s);
    const auto length = CFStringGetLength(cf);
    std::string out(size_t(CFStringGetMaximumSizeForEncoding(length, kCFStringEncodingUTF8)), '\0');
    CFIndex used = 0;
    const auto converted = CFStringGetBytes(cf,
                                            CFRangeMake(0, length),
                                            kCFStringEncodingUTF8,
                                            0,
                                            false,
                                            reinterpret_cast<UInt8*>(out.data()),
                                            CFIndex(out.size()),
                                            &used);
    need(converted == length, "complete SDK UTF8");
    out.resize(size_t(used));
    return out;
}
/** @brief 原NSError JSON；无错误固定为null。 @param e 实际返回。 @return 诊断。 */
std::string sdk_error(const NS::Error* e) {
    if (!e) {
        return "null";
    }
    return std::format("{{\"domain\":{},\"code\":{},\"description\":{}}}",
                       quote(sdk_string(e->domain())),
                       int64_t(e->code()),
                       quote(sdk_string(e->localizedDescription())));
}
/** @brief 原FD仅关闭一次；写/读首错优先。 @param fd 自有FD。 @param primary 先前异常。 */
void close_owned(int fd, std::exception_ptr primary) {
    if (::close(fd) < 0 && !primary) {
        primary = std::make_exception_ptr(std::runtime_error("artifact close"));
    }
    if (primary) {
        std::rethrow_exception(primary);
    }
}
/** @brief 文件完整身份，含内容变更时间。 @param a 前。 @param b 后。 @return 一致。 */
bool same(const struct stat& a, const struct stat& b) {
    return a.st_dev == b.st_dev && a.st_ino == b.st_ino && a.st_mode == b.st_mode && a.st_nlink == b.st_nlink &&
           a.st_size == b.st_size && a.st_mtimespec.tv_sec == b.st_mtimespec.tv_sec &&
           a.st_mtimespec.tv_nsec == b.st_mtimespec.tv_nsec && a.st_ctimespec.tv_sec == b.st_ctimespec.tv_sec &&
           a.st_ctimespec.tv_nsec == b.st_ctimespec.tv_nsec;
}
/** @brief 新输出目录的独占原件；不是正式外层采集器或完整输入SHA门。 */
class Artifacts {
    fs::path root_;                               ///< 独占根。
    std::map<fs::path, struct stat> files_;       ///< 已发布的全部叶节点。
    std::map<fs::path, struct stat> directories_; ///< 根及每层目录身份。
    /** @brief 拒绝普通目录祖先被替换或变为链接。 */
    void directory_guard() const {
        for (const auto& [path, old] : directories_) {
            struct stat now{};
            need(::lstat(path.c_str(), &now) == 0 && S_ISDIR(now.st_mode) && old.st_dev == now.st_dev &&
                     old.st_ino == now.st_ino && old.st_mode == now.st_mode,
                 "output directory identity");
        }
    }

public:
    /** @brief 唯一新根；不允许通过符号链接祖先或写入父冻结树。 @param path 新目录。 */
    explicit Artifacts(fs::path path) : root_(fs::absolute(path).lexically_normal()) {
        const auto parent = root_.parent_path();
        need(!root_.empty() && root_ != root_.root_path() && !fs::exists(root_), "new output root only");
        const auto forbidden = fs::path(producer);
        const auto rel = root_.lexically_relative(forbidden);
        need(rel.empty() || *rel.begin() == "..", "output outside frozen producer");
        for (fs::path p = parent;; p = p.parent_path()) {
            struct stat st{};
            need(::lstat(p.c_str(), &st) == 0 && S_ISDIR(st.st_mode), "ordinary existing output ancestors");
            directories_.emplace(p, st);
            if (p == p.root_path()) {
                break;
            }
        }
        need(::mkdir(root_.c_str(), 0700) == 0, "exclusive output mkdir");
        struct stat st{};
        need(::lstat(root_.c_str(), &st) == 0, "new root stat");
        directories_.emplace(root_, st);
    }
    /** @brief 创建本工具拥有的单层案例目录。 @param relative 相对目录。 */
    void mkdir(const fs::path& relative) {
        need(relative.has_filename() && relative.parent_path().empty(), "single component case directory");
        directory_guard();
        const auto p = root_ / relative;
        need(::mkdir(p.c_str(), 0700) == 0, "exclusive case mkdir");
        struct stat st{};
        need(::lstat(p.c_str(), &st) == 0 && S_ISDIR(st.st_mode), "case directory stat");
        directories_.emplace(p, st);
    }
    /** @brief 原FD完整写、同FD完整读回及FD/path读后guard，不遮盖首错。
     * @param relative 本工具案例内或根下的新文件。 @param data 完整原件。
     */
    void save(const fs::path& relative, std::span<const std::byte> data) {
        need(!relative.is_absolute() && relative.lexically_normal() == relative &&
                 std::ranges::none_of(relative, [](const auto& p) { return p == ".."; }),
             "artifact relative path");
        directory_guard();
        const auto p = root_ / relative;
        need(directories_.contains(p.parent_path()), "owned artifact parent");
        const int fd = ::open(p.c_str(), O_RDWR | O_CREAT | O_EXCL | O_NOFOLLOW | O_CLOEXEC, 0600);
        need(fd >= 0, "exclusive artifact open");
        std::exception_ptr primary;
        struct stat before{}, after{}, named{};
        try {
            need(::fstat(fd, &before) == 0 && S_ISREG(before.st_mode) && before.st_nlink == 1, "owned ordinary FD");
            size_t n = 0;
            while (n < data.size()) {
                const auto k = ::write(fd, data.data() + n, data.size() - n);
                if (k < 0 && errno == EINTR) {
                    continue;
                }
                need(k > 0, "complete artifact write");
                n += size_t(k);
            }
            need(::fstat(fd, &after) == 0 && after.st_size == off_t(data.size()), "written artifact size");
            std::array<std::byte, 65536> chunk{};
            for (size_t at = 0; at < data.size();) {
                const auto count = std::min(chunk.size(), data.size() - at);
                const auto k = ::pread(fd, chunk.data(), count, off_t(at));
                if (k < 0 && errno == EINTR) {
                    continue;
                }
                need(k > 0 && std::equal(chunk.begin(), chunk.begin() + k, data.begin() + at),
                     "same-FD complete bytes");
                at += size_t(k);
            }
            struct stat last{};
            need(::fstat(fd, &last) == 0 && ::lstat(p.c_str(), &named) == 0 && same(after, last) && same(last, named) &&
                     before.st_dev == last.st_dev && before.st_ino == last.st_ino,
                 "artifact read-after guard");
            directory_guard();
            files_.emplace(p, last);
        }
        catch (...) {
            primary = std::current_exception();
        }
        close_owned(fd, primary);
    }
    /** @brief 独占JSON。 @param p 路径。 @param s 原文字。 */
    void text(const fs::path& p, const std::string& s) {
        save(p, std::as_bytes(std::span(s)));
    }
    /** @brief 原件叶节点和闭集复核；祖先身份稳定，目录mtime允许自有发布。 */
    void guard() const {
        directory_guard();
        std::set<fs::path> observed;
        std::map<fs::path, struct stat> snapshots;
        for (const auto& [p, old] : directories_) {
            (void)old;
            if (p != root_ && p.parent_path() != root_) {
                continue;
            }
            struct stat st{};
            need(::lstat(p.c_str(), &st) == 0, "directory snapshot");
            snapshots.emplace(p, st);
        }
        for (const auto& e : fs::recursive_directory_iterator(root_)) {
            struct stat st{};
            need(::lstat(e.path().c_str(), &st) == 0, "closed node stat");
            if (S_ISDIR(st.st_mode)) {
                need(directories_.contains(e.path()), "no unexpected output directory");
            } else {
                need(S_ISREG(st.st_mode) && st.st_nlink == 1 && files_.contains(e.path()), "no unexpected output leaf");
                need(same(files_.at(e.path()), st), "published leaf unchanged");
                observed.insert(e.path());
            }
        }
        need(observed.size() == files_.size(), "complete output closed set");
        for (const auto& [p, old] : snapshots) {
            struct stat st{};
            need(::lstat(p.c_str(), &st) == 0 && same(old, st), "walk directory afterguard");
        }
        directory_guard();
    }
};

/** @brief 含保护区的真实PRIVATE allocation；拒绝夹具的4B标量／1B权重不添加保护区。
 * @note 满足SDK反射uint*至少4B要求；短绑定及canary均不构成零读取证明。
 */
struct Buffer {
    std::string name;            ///< 原件名及绑定身份。
    Bytes initial;               ///< 完整allocation初始位。
    size_t offset = 0;           ///< 绑定有效区偏移。
    size_t bytes = 0;            ///< 有效区长度。
    Owner<MTL::Buffer> device;   ///< 原PRIVATE +1返回。
    Owner<MTL::Buffer> staging;  ///< 上传共享+1返回。
    Owner<MTL::Buffer> readback; ///< PRIVATE probe唯一写入的共享+1返回。
};
/** @brief 已绑定范围；长度只作测试日志及主机范围检查，不伪称SDK设置length。 */
struct Binding {
    uint32_t index;    ///< Metal参数编号。
    Buffer* buffer;    ///< 非拥有allocation。
    size_t offset = 0; ///< 有效区内偏移。
    size_t bytes = 0;  ///< 零表示剩余完整有效区。
};
/** @brief 一份实际run完整读回。 */
struct Result {
    std::map<std::string, Bytes> arrays; ///< 完整有效区原字。
    uint32_t first = 0;                  ///< 实际首错编号。
};

/** @brief 独立设备、原库、PRIVATE probe库；同队列复用以验证success/fail/success。 */
class GPU {
    Owner<NS::AutoreleasePool> pool_{NS::AutoreleasePool::alloc()->init()}; ///< 最后销毁。
    Owner<MTL::Device> device_{MTL::CreateSystemDefaultDevice()};           ///< 真实+1。
    Owner<MTL::CommandQueue> queue_;                                        ///< 原队列。
    Owner<MTL::Library> library_;                                           ///< 父v5原metallib。
    Owner<MTL::Library> probe_;                                             ///< 只用于测试读回／注入。
    std::map<std::string, Owner<MTL::ComputePipelineState>> psos_;          ///< 预创建PSO。
    Artifacts& artifacts_;                                                  ///< 独占输出。
    std::vector<std::string> dispatches_;                                   ///< 实际派发及绑定／常量记录。
    std::vector<std::string> commands_;                                     ///< 实际上传、执行和读回命令。
    bool isolated_ = false;                                                 ///< 任何不成功SDK命令后禁止继续设备提交。

    /** @brief PSO预建；不把失败伪装为有效函数。 @param name 函数。 @param probe 测试库。 */
    void pipeline(std::string name, bool probe = false) {
        NS::Error* error = nullptr;
        Owner<MTL::Function> function(
            (probe ? probe_ : library_)->newFunction(NS::String::string(name.c_str(), NS::UTF8StringEncoding)));
        need(bool(function), "actual named function");
        Owner<MTL::ComputePipelineState> pso(device_->newComputePipelineState(function.get(), &error));
        need(bool(pso), "actual PSO creation");
        need(pso->threadExecutionWidth() == 32, "actual SIMD32 pipeline");
        psos_.emplace(std::move(name), std::move(pso));
    }
    /** @brief 一次原command实际commit/wait并保存SDK状态；无故障注入或ObjC代理。
     * @tparam F 编码器。 @param role 原命令用途。 @param body 编码函数。
     */
    template <class F>
    void command(std::string_view role, F&& body) {
        need(!isolated_, "SDK context isolated after command failure");
        auto* returned = queue_->commandBuffer();
        need(returned != nullptr, "actual command buffer");
        Owner<MTL::CommandBuffer> command(returned->retain());
        body(command.get());
        try {
            command->commit();
            command->waitUntilCompleted();
        }
        catch (...) {
            isolated_ = true;
            throw;
        }
        const auto status = command->status();
        const auto* error = command->error();
        isolated_ = status != MTL::CommandBufferStatusCompleted || error != nullptr;
        // 先保存实际返回，再拒绝SDK错误。失败不进入后续推理或伪报数学成功。
        commands_.push_back(
            std::format("{{\"role\":{},\"status\":{},\"error\":{}}}", quote(role), unsigned(status), sdk_error(error)));
        need(status == MTL::CommandBufferStatusCompleted && error == nullptr, "actual SDK command completion");
    }
    /** @brief 编码后只调用一次endEncoding，异常时不覆盖原错。
     * @tparam E 编码器类型。 @tparam F 编码函数。 @param e SDK返回。 @param body 编码体。
     */
    template <class E, class F>
    static void encoder(E* e, F&& body) {
        need(e != nullptr, "actual encoder factory");
        std::exception_ptr primary;
        try {
            body(e);
        }
        catch (...) {
            primary = std::current_exception();
        }
        try {
            e->endEncoding();
        }
        catch (...) {
            if (!primary) {
                primary = std::current_exception();
            }
        }
        if (primary) {
            std::rethrow_exception(primary);
        }
    }
    /** @brief 单独serial encoder派发，和原调度的encoder间依赖一致；不复用serial encoder。
     * @param cb 原命令。 @param name 函数。 @param bindings 完整buffer绑定。
     * @param constants 原拥有参数。 @param groups 几何。 @param threads 线程数。
     */
    void dispatch(MTL::CommandBuffer* cb, const std::string& name, std::initializer_list<Binding> bindings,
                  const std::map<uint32_t, Words>& constants, MTL::Size groups, size_t threads) {
        std::string record = std::format("{{\"function\":{},\"groups\":[{},{},{}],\"threads\":[{},1,1],"
                                         "\"max_threads\":{},\"simd_width\":{},\"bindings\":[",
                                         quote(name),
                                         groups.width,
                                         groups.height,
                                         groups.depth,
                                         threads,
                                         psos_.at(name)->maxTotalThreadsPerThreadgroup(),
                                         psos_.at(name)->threadExecutionWidth());
        need(threads > 0 && threads <= psos_.at(name)->maxTotalThreadsPerThreadgroup(),
             "actual dispatch thread capacity");
        encoder(cb->computeCommandEncoder(), [&](MTL::ComputeCommandEncoder* e) {
            e->setComputePipelineState(psos_.at(name).get());
            bool first = true;
            for (const auto& b : bindings) {
                need(b.buffer && b.offset <= b.buffer->bytes, "binding buffer range");
                const auto length = b.bytes ? b.bytes : b.buffer->bytes - b.offset;
                need(length <= b.buffer->bytes - b.offset, "binding length");
                e->setBuffer(b.buffer->device.get(), b.buffer->offset + b.offset, b.index);
                if (!first) {
                    record += ',';
                }
                first = false;
                record += std::format("{{\"index\":{},\"buffer\":{},\"offset\":{},\"bytes\":{}}}",
                                      b.index,
                                      quote(b.buffer->name),
                                      b.offset,
                                      length);
            }
            record += "],\"constants\":[";
            first = true;
            for (const auto& [index, words] : constants) {
                e->setBytes(words.data(), words.size() * 4, index);
                if (!first) {
                    record += ',';
                }
                first = false;
                record += std::format("{{\"index\":{},\"u32\":[", index);
                for (size_t i = 0; i < words.size(); ++i) {
                    if (i) {
                        record += ',';
                    }
                    record += std::to_string(words[i]);
                }
                record += "]}";
            }
            e->dispatchThreadgroups(groups, MTL::Size(threads, 1, 1));
        });
        dispatches_.push_back(record + "]}");
    }

public:
    /** @brief 仅--run调用，装载父原库及独立probe库。 @param original 原库。 @param probe 测试库。 @param artifacts
     * 输出。 */
    GPU(const fs::path& original, const fs::path& probe, Artifacts& artifacts) : artifacts_(artifacts) {
        need(bool(device_), "actual Metal device");
        queue_.reset(device_->newCommandQueue());
        need(bool(queue_), "actual command queue");
        const auto expected = fs::path(producer) / "build-moe-pipeline-v1/matvec.metallib";
        need(fs::absolute(original).lexically_normal() == expected, "only final v5 parent metallib");
        NS::Error* error = nullptr;
        library_.reset(device_->newLibrary(NS::String::string(original.c_str(), NS::UTF8StringEncoding), &error));
        need(bool(library_), "actual parent library");
        probe_.reset(device_->newLibrary(NS::String::string(probe.c_str(), NS::UTF8StringEncoding), &error));
        need(bool(probe_), "actual PRIVATE probe library");
        for (const auto* name : {"engine_qwen_moe_pipeline_activation_msl400_v1",
                                 "engine_qwen_moe_pipeline_down_native32_msl400_v1",
                                 "engine_qwen_moe_pipeline_down_fallback32_msl400_v1",
                                 "engine_qwen_moe_pipeline_consume_msl400_v1",
                                 "engine_qwen_joint_pair_consume_msl400_v1",
                                 "engine_reference_activation_table_f64_qwen_fused_msl400_v1",
                                 "engine_pointwise_f32_ieee_qwen_fused_msl400_v1",
                                 "engine_activation_q8_simd32_ieee_qwen_fused_msl400_v1",
                                 "engine_quantized_expert_native32_qwen_fused_msl400_v1",
                                 "engine_quantized_expert_exact_fallback32_qwen_fused_msl400_v1",
                                 "engine_routing_scale_f32_qwen_fused_msl400_v1"}) {
            pipeline(name);
        }
        pipeline("private_moe_pipeline_readback", true);
        pipeline("private_moe_pipeline_sum_failure", true);
    }
    /** @brief 完整执行；定义在下段。 @param f 夹具。 @param candidate 新批流水。 @param label 新目录。 @return 原件。
     */
    Result run(const Fixture& f, bool candidate, const std::string& label);
};

/** @brief 原参数数组转拥有U32。 @tparam N 原字段数。 @param x 原值。 @return 完整原字段。 */
template <size_t N>
Words words(const std::array<uint32_t, N>& x) {
    return {x.begin(), x.end()};
}

Result GPU::run(const Fixture& f, bool candidate, const std::string& label) {
    need(!isolated_, "no new component run after SDK failure");
    artifacts_.mkdir(label);
    dispatches_.clear();
    commands_.clear();
    std::map<std::string, std::unique_ptr<Buffer>> buffers;
    /** 创建PRIVATE及两个共享暂存租约；不接触设备contents。 */
    const auto add = [&](std::string name, Bytes initial, bool tiny = false) -> Buffer& {
        auto b = std::make_unique<Buffer>();
        b->name = name;
        b->bytes = initial.size();
        b->offset = tiny ? 0 : padding;
        b->initial.assign(initial.size() + (tiny ? 0 : 2 * padding), canary);
        std::copy(initial.begin(), initial.end(), b->initial.begin() + b->offset);
        b->device.reset(device_->newBuffer(b->initial.size(), MTL::ResourceStorageModePrivate));
        b->staging.reset(device_->newBuffer(b->initial.data(), b->initial.size(), MTL::ResourceStorageModeShared));
        b->readback.reset(device_->newBuffer(b->initial.size(), MTL::ResourceStorageModeShared));
        need(b->device && b->staging && b->readback && b->readback->contents(), "actual PRIVATE/shared buffer returns");
        auto* result = b.get();
        need(buffers.emplace(name, std::move(b)).second, "unique component buffer");
        artifacts_.save(fs::path(label) / (name + ".initial.bin"), initial);
        return *result;
    };
    const auto input = [&](std::string name, Bytes data) -> Buffer& {
        // uint*至少4B才能通过API参数验证；只有uchar*权重仍是实际1B。
        if (f.short_inputs) {
            data.assign(name == "weights-q5" ? 1 : 4, std::byte{0x79});
        }
        return add(std::move(name), std::move(data), f.short_inputs);
    };
    auto& gates = input("gate-input", raw(f.gates));
    auto& ups = input("up-input", raw(f.ups));
    auto weight_bytes = weights();
    if (f.name == "nonfinite-weight-last-slot-last-row" || f.name == "down0-before-future-slot1-silu") {
        const size_t slot = f.name == "nonfinite-weight-last-slot-last-row" ? 7 : 0;
        const auto at = (size_t(f.ids[slot]) * rows + rows - 1) * 2 * 176;
        weight_bytes[at] = std::byte{0};
        weight_bytes[at + 1] = std::byte{0x7c};
    }
    auto& weight = input("weights-q5", std::move(weight_bytes));
    auto& ids = input("expert-ids", raw(f.ids));
    auto& routing = input("routing", raw(f.routing));
    auto& pair = add("pair-status", raw(f.pair));
    auto& stages = add("stage-status", raw(f.stages));
    auto& root = add("first-error", raw(Words{f.root}));
    auto& predecessor = add("predecessor", raw(Words{f.previous}));
    auto& checkpoints = add("checkpoints", raw(Words(64)));
    auto& quantized = add("quantized", Bytes(slots * quant_bytes, std::byte{0xa5}));
    auto& domain = add("domain", raw(Words(slots * rows, 0xcccccccc)));
    auto& scaled = add("scaled", raw(Words(slots * rows, f.consume_only ? bits(0.25f) : poison)));
    auto& native_scaled = add("native-scaled-snapshot", raw(Words(slots * rows, poison)));
    auto& down = add("original-down", raw(Words(slots * rows, poison)));
    auto& silu = add("original-silu", raw(Words(slots * hidden, poison)));
    auto& product = add("original-product", raw(Words(slots * hidden, poison)));
    auto& published_gate = add("published-gate", raw(Words(slots * hidden, poison)));
    auto& published_up = add("published-up", raw(Words(slots * hidden, poison)));
    std::array<Buffer*, slots + 1> sums{};
    for (size_t s = 0; s <= slots; ++s) {
        sums[s] = &add("sum-" + std::to_string(s), raw(Words(rows, s == 0 ? 0 : poison)));
    }
    const auto parameters = raw(std::span<const Spec>(f.parameters));
    artifacts_.save(fs::path(label) / "specs.u32", parameters);
    Words batch_specs(parameters.size() / 4);
    std::memcpy(batch_specs.data(), parameters.data(), parameters.size());

    std::exception_ptr primary;
    Result result;
    bool completed_readback = false; ///< SDK已完成读回，不以部分已保存数组推断。
    bool all_arrays_saved = false;   ///< 全部allocation和有效区已独占落盘。
    try {
        // 全部待用allocation先上传，单一原队列的上传命令完成后才开始数学流水。
        command("upload", [&](MTL::CommandBuffer* cb) {
            encoder(cb->blitCommandEncoder(), [&](MTL::BlitCommandEncoder* e) {
                for (const auto& [name, b] : buffers) {
                    (void)name;
                    e->copyFromBuffer(b->staging.get(), 0, b->device.get(), 0, b->initial.size());
                }
            });
        });
        command(candidate ? "candidate-pipeline" : "original-serial", [&](MTL::CommandBuffer* cb) {
            const auto pred_buffer = [&](uint32_t slot) -> Binding {
                return slot ? Binding{21, &checkpoints, size_t(slot * 8 - 1) * 4, 4} : Binding{21, &predecessor, 0, 4};
            };
            const auto pred_number = [&](uint32_t slot) { return slot ? slot * 8 : f.previous_index; };
            const auto guard_constants = [](uint32_t number) { return Words{number, 0, 0, 0, 0, 0, 0, 0}; };
            if (candidate && !f.consume_only) {
                dispatch(cb,
                         "engine_qwen_moe_pipeline_activation_msl400_v1",
                         {{0, &gates},
                          {1, &ups},
                          {2, &pair},
                          {3, &stages},
                          {4, &quantized},
                          {20, &root},
                          {21, &predecessor}},
                         {{22, guard_constants(f.previous_index)}},
                         MTL::Size(2, 1, 8),
                         f.activation_threads);
                for (bool fallback : {false, true}) {
                    dispatch(cb,
                             fallback ? "engine_qwen_moe_pipeline_down_fallback32_msl400_v1"
                                      : "engine_qwen_moe_pipeline_down_native32_msl400_v1",
                             {{0, &weight},
                              {1, &quantized},
                              {2, &scaled},
                              {3, &stages},
                              {5, &domain},
                              {6, &ids},
                              {7, &routing},
                              {8, &pair},
                              {20, &root},
                              {21, &predecessor}},
                             {{4, batch_specs}, {22, guard_constants(f.previous_index)}},
                             MTL::Size(rows, 1, slots),
                             f.down_threads);
                    if (!fallback) {
                        // 原生域外行尚未写，保留真正fallback前的完整PRIVATE结果。
                        encoder(cb->blitCommandEncoder(), [&](MTL::BlitCommandEncoder* e) {
                            e->copyFromBuffer(scaled.device.get(),
                                              scaled.offset,
                                              native_scaled.device.get(),
                                              native_scaled.offset,
                                              scaled.bytes);
                        });
                    }
                }
            }
            if (candidate && f.name == "sum0-precedes-future-gate1") {
                dispatch(cb, "private_moe_pipeline_sum_failure", {{0, &scaled}}, {}, MTL::Size(1, 1, 1), 1);
            }
            for (uint32_t slot = 0; slot < slots; ++slot) {
                const uint32_t first = 1 + slot * 8;
                const size_t vector_offset = size_t(slot) * rows * 4;
                const size_t input_offset = size_t(slot) * hidden * 4;
                const size_t check_offset = size_t(slot) * 32;
                if (candidate) {
                    dispatch(cb,
                             "engine_qwen_moe_pipeline_consume_msl400_v1",
                             {{0, &pair},
                              {1, &stages},
                              {2, &scaled, vector_offset, rows * 4},
                              {3, sums[slot]},
                              {4, sums[slot + 1]},
                              {5, &checkpoints, check_offset, 32},
                              {20, &root},
                              pred_buffer(slot)},
                             {{6, {first, slot, 0, 0, 0, 0, 0, 0}}, {22, guard_constants(pred_number(slot))}},
                             MTL::Size(32, 1, 1),
                             64);
                    continue;
                }
                // 原GPU顺序：consume gate/up -> reference_silu(vector) -> mul -> Q8_K
                // -> down native/fallback -> 单独scale -> 从+0开始逐槽sum。
                // 每一步使用原checkpoint作为后继前序；不在CPU读回或分支。
                dispatch(cb,
                         "engine_qwen_joint_pair_consume_msl400_v1",
                         {{0, &pair, slot * 8, 8},
                          {1, &gates, f.short_inputs ? 0 : input_offset, f.short_inputs ? 4 : hidden * 4},
                          {2, &ups, f.short_inputs ? 0 : input_offset, f.short_inputs ? 4 : hidden * 4},
                          {3, &published_gate, input_offset, hidden * 4},
                          {4, &published_up, input_offset, hidden * 4},
                          {5, &checkpoints, check_offset, 4},
                          {6, &checkpoints, check_offset + 4, 4},
                          {20, &root},
                          pred_buffer(slot)},
                         {{7, {first, first + 1, 512, 0, 0, 0, 0, 0}}, {22, guard_constants(pred_number(slot))}},
                         MTL::Size(1, 1, 1),
                         64);
                dispatch(cb,
                         "engine_reference_activation_table_f64_qwen_fused_msl400_v1",
                         {{0, &published_gate, input_offset, hidden * 4},
                          {1, &silu, input_offset, hidden * 4},
                          {2, &checkpoints, check_offset + 8, 4},
                          {20, &root},
                          {21, &checkpoints, check_offset + 4, 4}},
                         {{3, {512, 2, 0, 0, 0, 0, 0, 0}}, {22, guard_constants(first + 1)}},
                         MTL::Size(8, 1, 1),
                         64);
                dispatch(cb,
                         "engine_pointwise_f32_ieee_qwen_fused_msl400_v1",
                         {{0, &published_up, input_offset, hidden * 4},
                          {1, &silu, input_offset, hidden * 4},
                          {2, &product, input_offset, hidden * 4},
                          {3, &checkpoints, check_offset + 12, 4},
                          {20, &root},
                          {21, &checkpoints, check_offset + 8, 4}},
                         {{4, {512, 1, 0, 0, 0, 0, 0, 0}}, {22, guard_constants(first + 2)}},
                         MTL::Size(8, 1, 1),
                         64);
                dispatch(cb,
                         "engine_activation_q8_simd32_ieee_qwen_fused_msl400_v1",
                         {{0, &product, input_offset, hidden * 4},
                          {1, &quantized, slot * quant_bytes, quant_bytes},
                          {2, &checkpoints, check_offset + 16, 4},
                          {20, &root},
                          {21, &checkpoints, check_offset + 12, 4}},
                         {{3, {0, 2, 0, 2, 0, 0, 0, 0}}, {22, guard_constants(first + 3)}},
                         MTL::Size(1, 1, 1),
                         64);
                // 两次down共用量化后的不可变前序，不让native本地失败改变fallback顺序。
                for (bool fallback : {false, true}) {
                    dispatch(cb,
                             fallback ? "engine_quantized_expert_exact_fallback32_qwen_fused_msl400_v1"
                                      : "engine_quantized_expert_native32_qwen_fused_msl400_v1",
                             {{0, &weight},
                              {1, &quantized, slot * quant_bytes, quant_bytes},
                              {2, &down, vector_offset, rows * 4},
                              {3, &checkpoints, check_offset + 20, 4},
                              {5, &domain, vector_offset, rows * 4},
                              {6, &ids},
                              {20, &root},
                              {21, &checkpoints, check_offset + 16, 4}},
                             {{4, words(f.parameters[slot])}, {22, guard_constants(first + 4)}},
                             MTL::Size(rows, 1, 1),
                             32);
                }
                dispatch(cb,
                         "engine_routing_scale_f32_qwen_fused_msl400_v1",
                         {{0, &down, vector_offset, rows * 4},
                          {1, &routing},
                          {2, &scaled, vector_offset, rows * 4},
                          {3, &checkpoints, check_offset + 24, 4},
                          {20, &root},
                          {21, &checkpoints, check_offset + 20, 4}},
                         {{4, {2048, 8, slot, 0, 0, 0, 0, 0}}, {22, guard_constants(first + 5)}},
                         MTL::Size(32, 1, 1),
                         64);
                dispatch(cb,
                         "engine_pointwise_f32_ieee_qwen_fused_msl400_v1",
                         {{0, sums[slot]},
                          {1, &scaled, vector_offset, rows * 4},
                          {2, sums[slot + 1]},
                          {3, &checkpoints, check_offset + 28, 4},
                          {20, &root},
                          {21, &checkpoints, check_offset + 24, 4}},
                         {{4, {2048, 0, 0, 0, 0, 0, 0, 0}}, {22, guard_constants(first + 6)}},
                         MTL::Size(32, 1, 1),
                         64);
            }
            // 末槽sum之后以零长度原pointwise只执行前序发布，不读计算输入。
            dispatch(cb,
                     "engine_pointwise_f32_ieee_qwen_fused_msl400_v1",
                     {{0, sums[8]},
                      {1, sums[8]},
                      {2, sums[8]},
                      {3, &predecessor},
                      {20, &root},
                      {21, &checkpoints, 63 * 4, 4}},
                     {{4, Words(8)}, {22, guard_constants(64)}},
                     MTL::Size(1, 1, 1),
                     32);
        });
        command("PRIVATE-full-readback", [&](MTL::CommandBuffer* cb) {
            need(psos_.at("private_moe_pipeline_readback")->maxTotalThreadsPerThreadgroup() >= 64,
                 "actual PRIVATE readback thread capacity");
            for (const auto& [name, b] : buffers) {
                (void)name;
                const uint32_t size = uint32_t(b->initial.size());
                encoder(cb->computeCommandEncoder(), [&](MTL::ComputeCommandEncoder* e) {
                    e->setComputePipelineState(psos_.at("private_moe_pipeline_readback").get());
                    e->setBuffer(b->device.get(), 0, 0);
                    e->setBuffer(b->readback.get(), 0, 1);
                    e->setBytes(&size, sizeof(size), 2);
                    e->dispatchThreadgroups(MTL::Size((size + 63) / 64, 1, 1), MTL::Size(64, 1, 1));
                });
            }
        });
        completed_readback = true;
        // 所有原始结果先完整保存，再执行数学或canary断言。
        for (const auto& [name, b] : buffers) {
            const auto complete = std::span(static_cast<const std::byte*>(b->readback->contents()), b->initial.size());
            artifacts_.save(fs::path(label) / (name + ".allocation.bin"), complete);
            const auto valid = complete.subspan(b->offset, b->bytes);
            result.arrays.emplace(name, Bytes(valid.begin(), valid.end()));
            artifacts_.save(fs::path(label) / (name + ".bin"), valid);
        }
        all_arrays_saved = true;
        result.first = word(result.arrays.at("first-error"), 0);
        for (const auto& [name, b] : buffers) {
            (void)name;
            const auto* data = static_cast<const std::byte*>(b->readback->contents());
            if (b->offset) {
                need(std::all_of(data, data + padding, [](auto x) { return x == canary; }) &&
                         std::all_of(
                             data + padding + b->bytes, data + b->initial.size(), [](auto x) { return x == canary; }),
                     "actual PRIVATE canaries unchanged");
            }
        }
        for (const auto* name :
             {"gate-input", "up-input", "weights-q5", "expert-ids", "routing", "pair-status", "predecessor"}) {
            const auto& b = *buffers.at(name);
            need(std::equal(result.arrays.at(name).begin(), result.arrays.at(name).end(), b.initial.begin() + b.offset),
                 "complete immutable input bits unchanged");
        }
    }
    catch (...) {
        primary = std::current_exception();
    }
    // 结果、SDK命令和参数日志尽力发布；日志次错不替换任何先前SDK/数学/守卫错误。
    try {
        const auto json_array = [](const auto& rows) {
            std::string s = "[";
            for (size_t i = 0; i < rows.size(); ++i) {
                if (i) {
                    s += ',';
                }
                s += rows[i];
            }
            return s + ']';
        };
        std::string arrays = "[";
        bool first = true;
        for (const auto& [name, b] : buffers) {
            if (!first) {
                arrays += ',';
            }
            first = false;
            arrays += std::format("{{\"name\":{},\"bytes\":{},\"allocation_bytes\":{},\"offset\":{}}}",
                                  quote(name),
                                  b->bytes,
                                  b->initial.size(),
                                  b->offset);
        }
        arrays += ']';
        artifacts_.text(
            fs::path(label) / "observed.json",
            std::format("{{\"schema\":\"moe-pipeline-component-run-v1\",\"case\":{},\"candidate\":{},"
                        "\"producer_revision\":{},\"device\":{},\"consume_groups\":32,\"consume_threads\":64,"
                        "\"first_error\":{},\"expected_first_error\":{},\"expected_code\":{},\"completed_readback\":{},"
                        "\"all_arrays_saved\":{},"
                        "\"mathematical_success_case\":{},\"synthetic_consume_only\":{},\"short_inputs\":{},"
                        "\"short_input_layout\":\"4B-uint-scalars-1B-uchar-weights-v2\","
                        "\"fallback_required\":{},\"commands\":{},\"dispatches\":{},\"arrays\":{},"
                        "\"sdk_callcounts_observed\":false,\"illegal_read_proven\":false,\"whole_model\":false}}",
                        quote(f.name),
                        candidate,
                        quote(revision),
                        quote(sdk_string(device_->name())),
                        result.first,
                        f.expected_first,
                        f.expected_code,
                        completed_readback,
                        all_arrays_saved,
                        f.mathematical_success,
                        f.consume_only,
                        f.short_inputs,
                        f.fallback_required,
                        json_array(commands_),
                        json_array(dispatches_),
                        arrays));
        artifacts_.guard();
    }
    catch (...) {
        if (!primary) {
            primary = std::current_exception();
        }
    }
    if (primary) {
        std::rethrow_exception(primary);
    }
    return result;
}

/** @brief 全原始位比较，不允许容差、抽样或只比较argmax。
 * @param a 实际数组。 @param b 原GPU／CPU参考。 @param label 失败上下文。
 */
void exact(std::span<const std::byte> a, std::span<const std::byte> b, std::string_view label) {
    need(a.size() == b.size(), std::string(label) + " size");
    const auto different = std::mismatch(a.begin(), a.end(), b.begin());
    need(different.first == a.end(), std::format("{} byte={}", label, size_t(different.first - a.begin())));
}
/** @brief 完整有限F32拒绝NaN/Inf，并保留零和次正规原位。 @param x 全数组。 */
void finite_array(const Bytes& x) {
    need(x.size() % 4 == 0, "full F32 array size");
    for (size_t at = 0; at < x.size(); at += 4) {
        need((word(x, at) & 0x7f800000u) != 0x7f800000u, "full F32 finite");
    }
}
/** @brief 首错编号和状态由输入语义固定，未从候选返回推导。 @param f 夹具。 @param result 原GPU数据。 */
void first_error(const Fixture& f, const Result& result) {
    expect(eq(result.first, f.expected_first));
    if (f.expected_first && f.expected_first <= 64) {
        expect(eq(word(result.arrays.at("checkpoints"), size_t(f.expected_first - 1) * 4), f.expected_code));
    }
}
/** @brief 成功全数组：原GPU流水、候选，以及独立CPU packed-dot/scale/有序sum。
 * @param f 完整有限输入。 @param original 原串行GPU。 @param candidate 批量GPU。 @param artifacts 独占原件。
 * @param label CPU数组的新目录。
 * @note CPU的Q8输入是完整已比较GPU量化原件；不是独立CPU SiLU/量化oracle。
 */
void compare_success(const Fixture& f, const Result& original, const Result& candidate, Artifacts& artifacts,
                     const std::string& label) {
    first_error(f, original);
    first_error(f, candidate);
    for (const auto* name : {"quantized", "domain", "scaled", "checkpoints", "pair-status"}) {
        exact(candidate.arrays.at(name), original.arrays.at(name), name);
    }
    need(std::ranges::all_of(candidate.arrays.at("stage-status"), [](auto b) { return b == std::byte{0}; }),
         "all forty local stages successful");
    for (size_t s = 0; s <= slots; ++s) {
        const auto name = "sum-" + std::to_string(s);
        exact(candidate.arrays.at(name), original.arrays.at(name), name);
        finite_array(candidate.arrays.at(name));
    }
    finite_array(candidate.arrays.at("scaled"));
    finite_array(original.arrays.at("original-down"));
    size_t fallback_rows = 0;
    for (size_t i = 0; i < slots * rows; ++i) {
        const auto domain = word(candidate.arrays.at("domain"), i * 4);
        need(domain <= 1, "complete native/fallback domain");
        if (f.name == "mixed-native-and-slot3-low-slot7-high-fallback") {
            const size_t slot = i / rows;
            need(domain == uint32_t(slot == 3 || slot == 7), "mixed per-slot complete domain mask");
        }
        if (domain) {
            ++fallback_rows;
            need(word(candidate.arrays.at("native-scaled-snapshot"), i * 4) == poison,
                 "unsafe native row not published before actual fallback");
        }
    }
    if (f.fallback_required) {
        need(fallback_rows > 0, "nonzero actual fallback required");
        need(std::ranges::any_of(candidate.arrays.at("scaled"), [](auto b) { return b != std::byte{0}; }),
             "fallback fixture not identically zero");
    }
    artifacts.mkdir(label);
    Words down(slots * rows), scaled(slots * rows), sum(rows, 0);
    const auto w = weights();
    const auto& q = candidate.arrays.at("quantized");
    for (size_t s = 0; s < slots; ++s) {
        const auto quant = std::span<const std::byte>(q).subspan(s * quant_bytes, quant_bytes);
        for (size_t row = 0; row < rows; ++row) {
            const size_t i = s * rows + row;
            down[i] = native_down(w, quant, f.ids[s], row);
            // 非融合缩放和非融合逐槽加法；编译禁fast-math/隐式FMA。
            const float product = pipeline_test::value(down[i]) * pipeline_test::value(f.routing[s]);
            scaled[i] = bits(product);
            const float next = pipeline_test::value(sum[row]) + product;
            sum[row] = bits(next);
        }
        const auto bytes = raw(sum);
        artifacts.save(fs::path(label) / ("sum-" + std::to_string(s + 1) + ".f32"), bytes);
        exact(bytes, candidate.arrays.at("sum-" + std::to_string(s + 1)), "independent CPU ordered sum");
    }
    const auto down_bytes = raw(down), scaled_bytes = raw(scaled);
    artifacts.save(fs::path(label) / "down.f32", down_bytes);
    artifacts.save(fs::path(label) / "scaled.f32", scaled_bytes);
    exact(down_bytes, original.arrays.at("original-down"), "independent CPU full down vs original GPU");
    exact(scaled_bytes, candidate.arrays.at("scaled"), "independent CPU full scaled vs candidate GPU");
}
/** @brief 注册测试，引用对象寿命由main覆盖；不使用捕获型Boost.UT suite。
 * @param gpu 实际原队列。 @param artifacts 新原件根。
 */
void gpu_cases(GPU& gpu, Artifacts& artifacts) {
    "full-eight-slot-quant-down-scaled-domain-and-every-ordered-sum"_test = [&] {
        size_t index = 0;
        for (const auto& f : successes()) {
            const auto name = "math-" + std::to_string(index++);
            const auto original = gpu.run(f, false, name + "-original");
            const auto candidate = gpu.run(f, true, name + "-candidate");
            compare_success(f, original, candidate, artifacts, name + "-cpu");
        }
    };
    "actual-math-and-independent-ordered-first-errors"_test = [&] {
        size_t index = 0;
        for (const auto& f : failures()) {
            const auto name = "failure-" + std::to_string(index++);
            const auto candidate = gpu.run(f, true, name + "-candidate");
            first_error(f, candidate);
            if (!f.consume_only) {
                const auto original = gpu.run(f, false, name + "-original");
                first_error(f, original);
                expect(eq(candidate.first, original.first));
            }
            if (f.short_inputs) {
                for (const auto* buffer : {"gate-input", "up-input", "expert-ids", "routing"}) {
                    expect(eq(candidate.arrays.at(buffer).size(), size_t(4)));
                }
                expect(eq(candidate.arrays.at("weights-q5").size(), size_t(1)));
                need(std::ranges::all_of(candidate.arrays.at("quantized"), [](auto b) { return b == std::byte{0xa5}; }),
                     "predecessor rejection leaves quantized output unchanged");
            }
            if (f.name == "sum0-precedes-future-gate1") {
                expect(eq(candidate.first, 8u));
                expect(eq(word(candidate.arrays.at("checkpoints"), 8 * 4), 0u));
            }
        }
    };
    "geometry-ABI-and-nonfinite-last-selected-weight"_test = [&] {
        auto bad_weight = finite("nonfinite-weight-last-slot-last-row");
        bad_weight.mathematical_success = false;
        bad_weight.expected_first = 62;
        bad_weight.expected_code = 1;
        const auto actual = gpu.run(bad_weight, true, "bad-weight-candidate");
        const auto original = gpu.run(bad_weight, false, "bad-weight-original");
        first_error(bad_weight, actual);
        first_error(bad_weight, original);
        auto competing = finite("down0-before-future-slot1-silu");
        competing.gates[hidden + 511] = 0x7fc12345;
        competing.mathematical_success = false;
        competing.expected_first = 6;
        competing.expected_code = 1;
        const auto ordered = gpu.run(competing, true, "down0-competing-candidate");
        first_error(competing, ordered);
        first_error(competing, gpu.run(competing, false, "down0-competing-original"));
        expect(eq(word(ordered.arrays.at("stage-status"), 1 * 4), 1u));  // 实际slot1 SiLU失败。
        expect(eq(word(ordered.arrays.at("stage-status"), 24 * 4), 1u)); // 实际slot0 down失败。
        expect(eq(word(ordered.arrays.at("checkpoints"), 10 * 4), 0u));  // 未来SiLU检查点未发布。
        for (size_t i = 0; i < 7; ++i) {
            auto f = finite("invalid-candidate-geometry-ABI-" + std::to_string(i));
            f.mathematical_success = false;
            f.expected_first = i == 0 ? 3 : 6;
            f.expected_code = 1;
            if (i == 0) {
                f.activation_threads = 128;
            }
            if (i == 1) {
                f.down_threads = 64;
            }
            if (i == 2) {
                f.parameters[0][0] = 2047;
            }
            if (i == 3) {
                f.parameters[0][1] = 1;
            }
            if (i == 4) {
                f.parameters[0][8] = 8;
            }
            if (i == 5) {
                f.parameters[0][9] = 9;
            }
            if (i == 6) {
                f.parameters[0][10] = 255;
            }
            first_error(f, gpu.run(f, true, "invalid-ABI-" + std::to_string(i)));
        }
    };
    "local-SIMD-stage-competition-repeat-and-same-queue-recovery"_test = [&] {
        const auto good = finite("same-queue-success");
        const auto first = gpu.run(good, true, "recovery-before");
        auto bad = finite("same-queue-failure");
        bad.gates[255] = 0x7fc12345;
        bad.mathematical_success = false;
        bad.expected_first = 3;
        bad.expected_code = 1;
        first_error(bad, gpu.run(bad, true, "recovery-failure"));
        const auto second = gpu.run(good, true, "recovery-after");
        first_error(good, first);
        first_error(good, second);
        for (const auto* name : {"quantized", "scaled", "domain", "sum-8", "stage-status"}) {
            exact(first.arrays.at(name), second.arrays.at(name), "same queue success-fail-success");
        }
        // 含两个SIMD的同时错误与两个256元素块；每轮都应按SiLU先于mul发布。
        auto race = finite("repeated-local-stage-competition");
        race.gates[31] = 0x7fc12345;
        race.ups[255] = 0x7f800000;
        race.gates[511] = 0x7fc12345;
        race.ups[256] = 0xff800000;
        race.mathematical_success = false;
        race.expected_first = 3;
        race.expected_code = 1;
        for (size_t i = 0; i < 3; ++i) {
            first_error(race, gpu.run(race, true, "race-" + std::to_string(i)));
        }
    };
}
} // namespace

/** @brief 仅显式--run执行SDK；stdout为Boost.UT及紧凑状态，所有完整数组写新目录。
 * @param argc 参数数。 @param argv 原参数。 @return 实际测试／异常状态，不伪造成功。
 */
int main(int argc, char** argv) {
    if (argc == 2 && std::string_view(argv[1]) == "--help") {
        std::println("--run V5_MATVEC_METALLIB PRIVATE_PROBE_METALLIB NEW_OUTPUT\n--runtime-identity\n"
                     "No device is created by --help or --runtime-identity. CPU tests are a separate executable.");
        return 0;
    }
    if (argc == 2 && std::string_view(argv[1]) == "--runtime-identity") {
        std::println("{{\"schema\":\"moe-pipeline-component-host-v1\",\"producer_revision\":{},\"compiler\":{},"
                     "\"cplusplus\":{},\"linked_engine\":false,\"model\":false}}",
                     quote(revision),
                     quote(__VERSION__),
                     __cplusplus);
        return 0;
    }
    if (argc != 5 || std::string_view(argv[1]) != "--run") {
        std::println(stderr, "Use --help; GPU execution requires explicit parent scheduling.");
        return 2;
    }
    try {
        need(std::numeric_limits<float>::is_iec559 && sizeof(float) == 4, "native IEEE F32");
        need(std::fegetround() == FE_TONEAREST, "CPU oracle nearest-even");
        volatile float tiny = pipeline_test::value(1), one = 1.f;
        need(bits(tiny * one) == 1, "CPU oracle gradual underflow");
        Artifacts artifacts(argv[4]);
        GPU gpu(argv[2], argv[3], artifacts);
        gpu_cases(gpu, artifacts);
        const int result = cfg<override>.run();
        artifacts.text(
            "manifest.json",
            std::format(
                "{{\"schema\":\"moe-pipeline-component-v1\",\"producer_revision\":{},\"producer_source\":{},"
                "\"matvec_metallib\":{},\"probe_metallib\":{},\"boost_ut_tests\":4,\"actual_test_exit\":{},"
                "\"all_assertions_passed\":{},\"actual_SDK_device_created\":true,\"private_full_readback\":true,"
                "\"original_GPU_serial_reference\":true,\"CPU_Q5_full_arrays_from_compared_GPU_Q8\":true,"
                "\"CPU_SiLU_or_quantization_oracle\":false,\"candidate_raw_down_observed\":false,"
                "\"synthetic_control_faults_are_SDK_faults\":false,\"success_failure_success_scope\":\"same queue; "
                "fresh allocations\","
                "\"actual_model\":false,\"performance_measured\":false,\"Session_reset_or_driver_recovery\":false,"
                "\"physical_expert_range\":[0,7],\"expert_parameter_count\":256,"
                "\"short_input_fixture\":{{\"uint_pointer_bytes\":4,\"uchar_weight_bytes\":1,\"zero_reads_proven\":"
                "false}},"
                "\"no_illegal_read_proof\":true,\"complete_input_runtime_closure\":false}}",
                quote(revision),
                quote(producer),
                quote(fs::absolute(argv[2]).lexically_normal().string()),
                quote(fs::absolute(argv[3]).lexically_normal().string()),
                result,
                result == 0));
        artifacts.guard();
        std::println("COMPONENT tests_exit={} model=false performance=false", result);
        return result;
    }
    catch (const std::exception& error) {
        std::println(stderr, "COMPONENT primary_error={}", quote(error.what()));
        return 1;
    }
    catch (...) {
        std::println(stderr, "COMPONENT primary_error=unknown C++ exception");
        return 1;
    }
}
