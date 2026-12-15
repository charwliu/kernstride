/** @file
 * @brief ordinary/F64 RMS与1..4 packed投影组的完整公共API回归、成功前缀及真实SDK故障。
 * @details 无模型、无计时；normal仅组件/预算/所有权，faults另行执行真实heap nil及driver status5。
 * setBuffer/commit/wait仅原样转发，原wait成功后复制实际状态；不伪造SDK返回或修改control。
 */
#include <atomic>
#include <cstdlib>
#include <limits>
#include "generation_output.hpp"
#include "qwen_moe_fixture.hpp"
#include "sdk_fault_source.hpp"

namespace {
using V = json::Value;                                 ///< 独占组件记录。
namespace fs = std::filesystem;                        ///< 单次新目录。
namespace sdk = test::sdk_fault;                       ///< 有界真实heap与事件故障来源。
constexpr uint64_t normal_budget = uint64_t{32} << 20; ///< 小组件预算，不加载模型。
constexpr uint64_t seed_norms = 7;                     ///< 非零activity初值，检验累计而非覆盖。
constexpr uint64_t seed_projections = 11;              ///< 非零投影计数初值。
std::atomic<IMP> original_binding{};                   ///< setBuffer原实现。
std::atomic<IMP> original_commit{};                    ///< commit原实现。
std::atomic<IMP> original_wait{};                      ///< wait原实现。
/** @brief 一次原wait的实际SDK终态及拥有型状态快照。 */
struct WaitRecord {
    uint64_t status = 0;              ///< 原SDK枚举，4正常，5错误。
    bool error = false;               ///< 原NSError是否存在。
    int64_t code = 0;                 ///< 原NSError code。
    bool retained = false;            ///< 原command资源保持属性。
    uint64_t bytes = 0;               ///< 成功wait后复制的实际状态字节数。
    std::array<uint32_t, 64> words{}; ///< group256B或serial4B原始字节。
};
/** @brief 当前线程一次API调用的有界观测。 */
struct Calls {
    bool group = false;               ///< 当前API是否为新分组。
    uint64_t factories = 0;           ///< 原公开commandBuffer调用数。
    uint64_t commits = 0;             ///< 原公开commit调用数，非独立物理提交测量。
    uint64_t waits = 0;               ///< 原公开wait调用数。
    bool invalid = false;             ///< 映射、容量或资源属性不满足，禁止自签成功。
    NS::SharedPtr<MTL::Buffer> held;  ///< 独立保持到原wait完成，之后立即释放。
    std::array<WaitRecord, 8> rows{}; ///< 最大串行1+4次，小于固定容量。
};
thread_local Calls* active_calls = nullptr; ///< 仅本测试线程目标窗口。
/** @brief 不读GPU内容的绑定观察；实际参数原样转发一次。
 * @param object 原encoder。 @param selector 原方法。 @param buffer 原buffer。
 * @param offset 原偏移。 @param index 原槽。
 */
void bind_buffer(id object, SEL selector, MTL::Buffer* buffer, NS::UInteger offset, NS::UInteger index) {
    using Call = void (*)(id, SEL, MTL::Buffer*, NS::UInteger, NS::UInteger);
    reinterpret_cast<Call>(original_binding.load())(object, selector, buffer, offset, index);
    auto* calls = active_calls;
    if (!calls || index != 3 || !buffer) {
        return;
    }
    // 当前冻结源码：group RMS绑定control+8；serial RMS/packed绑定独立4B status+0。
    if (calls->group && offset == 8) {
        if (buffer->length() != 256 || (calls->held && calls->held.get() != buffer)) {
            calls->invalid = true;
        } else {
            calls->held = NS::RetainPtr(buffer);
        }
    } else if (!calls->group && offset == 0 && buffer->length() == 4) {
        if (calls->held && calls->held.get() != buffer) {
            calls->invalid = true;
        }
        calls->held = NS::RetainPtr(buffer);
    }
}
/** @brief 公开commit调用观察，不改命令。 @param object 原命令。 @param selector 原方法。 */
void commit_command(id object, SEL selector) {
    if (active_calls) {
        ++active_calls->commits;
    }
    using Call = void (*)(id, SEL);
    reinterpret_cast<Call>(original_commit.load())(object, selector);
}
/** @brief 原wait只调用一次；保存SDK原终态后才复制成功命令的共享状态。
 * @param object 原命令。 @param selector 原方法。
 */
void wait_command(id object, SEL selector) {
    using Call = void (*)(id, SEL);
    auto* calls = active_calls;
    if (!calls) {
        reinterpret_cast<Call>(original_wait.load())(object, selector);
        return;
    }
    auto command = NS::RetainPtr(reinterpret_cast<MTL::CommandBuffer*>(object));
    reinterpret_cast<Call>(original_wait.load())(object, selector);
    const auto at = calls->waits++;
    if (at >= calls->rows.size()) {
        calls->invalid = true;
        calls->held.reset();
        return;
    }
    auto& row = calls->rows[at];
    row.status = uint64_t(command->status());
    row.retained = command->retainedReferences();
    auto* error = command->error();
    row.error = error != nullptr;
    row.code = error ? int64_t(error->code()) : 0;
    if (row.status == uint64_t(MTL::CommandBufferStatusCompleted) && !row.error) {
        auto* buffer = calls->held.get();
        const uint64_t expected = calls->group ? 256 : 4;
        if (!buffer || !row.retained || buffer->length() != expected ||
            buffer->storageMode() != MTL::StorageModeShared || !buffer->contents()) {
            calls->invalid = true;
        } else {
            row.bytes = expected;
            std::memcpy(row.words.data(), buffer->contents(), size_t(expected));
        }
    }
    // driver非成功终态不读未知计算状态，不猜测成功前缀。
    calls->held.reset();
}
/** @brief 安装本进程公开方法转发；未提交样本只用于取真实类。 */
class Methods {
    NS::SharedPtr<MTL::Device> device_;        ///< 真实SDK设备。
    NS::SharedPtr<MTL::CommandQueue> queue_;   ///< 同类真实队列。
    NS::SharedPtr<MTL::CommandBuffer> sample_; ///< 永不提交的样本。
    std::unique_ptr<sdk::Method> binding_;     ///< 先恢复方法再释放样本。
    std::unique_ptr<sdk::Method> commit_;      ///< commit原样观察。
    std::unique_ptr<sdk::Method> wait_;        ///< wait原样观察。
public:
    /** @brief 不执行GPU命令。 */
    Methods() {
        device_ = NS::TransferPtr(MTL::CreateSystemDefaultDevice());
        check(bool(device_), "Group SDK device");
        queue_ = NS::TransferPtr(device_->newCommandQueue());
        check(bool(queue_), "Group SDK queue");
        sample_ = NS::RetainPtr(queue_->commandBuffer());
        check(bool(sample_), "Group SDK sample command");
        auto* encoder = sample_->computeCommandEncoder();
        check(encoder, "Group SDK sample encoder");
        binding_ = std::make_unique<sdk::Method>(
            encoder, "setBuffer:offset:atIndex:", reinterpret_cast<IMP>(&bind_buffer), original_binding);
        commit_ = std::make_unique<sdk::Method>(
            sample_.get(), "commit", reinterpret_cast<IMP>(&commit_command), original_commit);
        wait_ = std::make_unique<sdk::Method>(
            sample_.get(), "waitUntilCompleted", reinterpret_cast<IMP>(&wait_command), original_wait);
        encoder->endEncoding();
    }
};
/** @brief 自动恢复TLS与请求统计，不跨SDK边界抛出测试异常。 */
struct Window {
    Calls& calls;                  ///< 当前拥有型记录。
    sdk::CommandRequests requests; ///< 原始factory路由，必须在Source安装之后使用。
    /** @brief 开启一个目标窗口。 @param value 记录。 @param group 是否分组。 */
    Window(Calls& value, bool group) : calls(value) {
        check(!active_calls, "Nested group observation");
        calls.group = group;
        active_calls = &calls;
    }
    /** @brief 原API返回后关闭，任何未提交失败也解除buffer引用。 */
    ~Window() {
        calls.factories = requests.count();
        active_calls = nullptr;
        calls.held.reset();
    }
};
/** @brief CPU拥有的小夹具，不复制其他会话资源。 */
struct GroupFixture {
    std::string name;          ///< 稳定场景名。
    std::vector<float> input;  ///< 完整F32输入。
    std::vector<float> gain;   ///< ordinary增益。
    std::vector<Raw> matrices; ///< 有序packed权重。
    uint32_t failed_stage = 0; ///< 0成功，1 RMS，2起为各投影。
    uint32_t flags = 0;        ///< 独立推导的首错完整flags。
    bool healthy = true;       ///< 原公开API故障后的健康状态。
};
/** @brief 生成固定小正常场景。 @return 完整夹具列表。 */
std::vector<GroupFixture> normal_fixtures() {
    std::vector<GroupFixture> all;
    uint32_t seed = 0x51a734c9;
    const auto append = [&](std::string name, uint32_t columns, std::span<const DType> types, bool zeros) {
        GroupFixture f;
        f.name = std::move(name);
        f.input.resize(columns);
        f.gain.resize(columns);
        for (size_t i = 0; i < columns; ++i) {
            f.input[i] = zeros ? (i % 2 ? -0.0f : 0.0f) : float(int((i * 29 + 7) % 37) - 18) / 64;
            f.gain[i] = 1.0f + float(int(i % 7) - 3) / 16;
        }
        constexpr std::array<uint32_t, 4> rows{1, 3, 33, 2};
        for (size_t i = 0; i < types.size(); ++i) {
            f.matrices.push_back(raw(types[i], rows[i], columns, seed));
        }
        all.push_back(std::move(f));
    };
    const std::array one{DType::q8_0};
    const std::array q8{DType::q8_0, DType::q8_0, DType::q8_0, DType::q8_0};
    const std::array mixed{DType::q8_0, DType::q4_k, DType::q5_k, DType::q6_k};
    const std::array three{DType::q6_k, DType::q4_k, DType::q5_k};
    append("q8-32-one", 32, one, false);
    append("q8-64-four", 64, q8, false);
    append("mixed-256-four", 256, mixed, false);
    append("mixed-512-three", 512, three, false);
    append("signed-zero-256-four", 256, mixed, true);
    return all;
}
/** @brief 合法有限half权重，Q4_K正项足以使大F32激活投影溢出。
 * @param columns 完整列数。 @param bad 是否制造数值溢出。 @return 原始权重。
 */
Raw k_matrix(uint32_t columns, bool bad) {
    Raw r{DType::q4_k, 1, columns, std::vector<std::byte>((columns / 256) * 144)};
    if (bad) {
        std::ranges::fill(r.bytes, std::byte{0xff});
        for (size_t at = 0; at < r.bytes.size(); at += 144) {
            half(r.bytes, at, 0x7bff);
            half(r.bytes, at + 2, 0);
        }
    }
    return r;
}
/** @brief RMS首错及投影首/中/尾的双错误优先级场景。 @return 数值拒绝夹具。 */
std::vector<GroupFixture> failure_fixtures() {
    std::vector<GroupFixture> all;
    GroupFixture rms;
    rms.name = "RMS-first";
    rms.input.assign(256, 1e30f);
    rms.gain.assign(256, 1);
    rms.matrices = {k_matrix(256, true), k_matrix(256, false)};
    rms.failed_stage = 1;
    rms.flags = 1;
    rms.healthy = false;
    all.push_back(std::move(rms));
    for (bool quantize : {false, true}) {
        for (uint32_t at = 0; at < 3; ++at) {
            GroupFixture f;
            f.name = std::format("{}-projection-{}", quantize ? "quantize" : "overflow", at);
            f.input.assign(256, 1);
            f.gain.assign(256, 1e35f);
            f.matrices.assign(3, k_matrix(256, false));
            Raw q8{DType::q8_0, 1, 256, std::vector<std::byte>(8 * 34)};
            f.matrices[at] = quantize ? q8 : k_matrix(256, true);
            if (at + 1 < 3) {
                f.matrices[at + 1] = quantize ? k_matrix(256, true) : q8;
            }
            f.failed_stage = at + 2;
            f.flags = quantize ? 2 : 1;
            f.healthy = quantize;
            all.push_back(std::move(f));
        }
    }
    // 257块使legacy原生选择明确关闭。首块K尺度倒数溢出OR2；后续有效大块精确投影OR1。
    GroupFixture both;
    both.name = "K-exact-full-flags3";
    constexpr uint32_t columns = 257 * 256;
    both.input.assign(columns, 1);
    both.gain.assign(columns, 1e35f);
    std::fill_n(both.gain.begin(), 256, std::numeric_limits<float>::denorm_min());
    auto weight = k_matrix(columns, false);
    auto bad = k_matrix(256, true);
    std::copy(bad.bytes.begin(), bad.bytes.end(), weight.bytes.begin() + 144);
    both.matrices.push_back(std::move(weight));
    both.failed_stage = 2;
    both.flags = 3;
    both.healthy = true;
    all.push_back(std::move(both));
    return all;
}
/** @brief 同上下文的公开拥有型句柄。 */
struct GroupUploaded {
    gpu::MetalVector input;                 ///< 保持到原wait后。
    gpu::MetalVector gain;                  ///< 同一普通增益。
    std::vector<gpu::MetalMatrix> matrices; ///< 固定权重，不借用临时句柄。
    /** @brief 建立有序指针列表。 @return 仅调用期间借用。 */
    std::vector<const gpu::MetalMatrix*> pointers() const {
        std::vector<const gpu::MetalMatrix*> result;
        for (const auto& m : matrices) {
            result.push_back(&m);
        }
        return result;
    }
};
/** @brief 上传完整有限公共输入。 @param device 上下文。 @param f 夹具。 @return 拥有句柄。 */
GroupUploaded upload_group(gpu::MetalMatvec& device, const GroupFixture& f) {
    GroupUploaded u;
    u.input = take(device.upload_vector(f.input));
    u.gain = take(device.upload_vector(f.gain));
    u.matrices.reserve(f.matrices.size());
    for (const auto& m : f.matrices) {
        u.matrices.push_back(take(device.upload(m.type, m.bytes, m.rows, m.columns)));
    }
    return u;
}
/** @brief 原公开串行链；只有真实成功的原调用才结算activity。
 * @param device 上下文。 @param u 资源。 @param activity 非零初值累计器。 @return 原API输出或首错。
 */
Result<gpu::MetalNormProjectionOutput>
serial(gpu::MetalMatvec& device, const GroupUploaded& u, gpu::MetalNormProjectionActivity& activity) {
    return attempt([&] {
        gpu::MetalNormProjectionOutput out;
        out.normalized = take(device.rms_norm(u.input, &u.gain, {1e-6f, tensor::RmsMath::f64_sum}));
        ++activity.norms;
        for (const auto& m : u.matrices) {
            out.projections.push_back(take(device.project_packed_gpu(m, out.normalized)));
            ++activity.projections;
        }
        return out;
    });
}
/** @brief 调用组并记录原SDK，接口保持同步。 @param device 上下文。 @param u 资源。
 * @param activity 前缀。 @param calls 原件。 @return 原Result。
 */
Result<gpu::MetalNormProjectionOutput>
grouped(gpu::MetalMatvec& device, const GroupUploaded& u, gpu::MetalNormProjectionActivity& activity, Calls& calls) {
    const auto pointers = u.pointers();
    Window window(calls, true);
    return device.rms_project_packed_group(u.input, u.gain, pointers, 1e-6f, &activity);
}
/** @brief 独占保存完整F32或原始状态字节。 @param p 新文件。 @param bytes 原件。 */
void save_payload(const fs::path& p, std::span<const std::byte> bytes) {
    auto file = cli_output::new_file(p);
    file.write(reinterpret_cast<const char*>(bytes.data()), std::streamsize(bytes.size()));
    file.close();
}
/** @brief 保存完整F32。 @param p 路径。 @param values 原词元数组。 */
void save_vector(const fs::path& p, std::span<const float> values) {
    save_payload(p, std::as_bytes(values));
}
/** @brief 发布单份JSON。 @param p 路径。 @param value 原件。 */
void publish(const fs::path& p, const V& value) {
    const auto text = json::dump(value) + "\n";
    save_payload(p, std::as_bytes(std::span(text)));
}
/** @brief 保存全部真实wait状态；原GPU故障不读取未知计算状态。
 * @param dir 独占目录。 @param phase 角色。 @param calls 原件。 @return JSON摘要。
 */
V observations(const fs::path& dir, std::string_view phase, const Calls& calls) {
    V::Array waits;
    for (size_t i = 0; i < std::min<uint64_t>(calls.waits, calls.rows.size()); ++i) {
        const auto& row = calls.rows[i];
        const auto file = std::format("{}-wait-{}.bin", phase, i);
        if (row.bytes) {
            save_payload(dir / file, std::as_bytes(std::span(row.words)).first(size_t(row.bytes)));
        }
        waits.emplace_back(V::Object{{"status", json::number(row.status)},
                                     {"error", V(row.error)},
                                     {"code", json::number(row.code)},
                                     {"retained_references", V(row.retained)},
                                     {"state_bytes", json::number(row.bytes)},
                                     {"file", row.bytes ? V(file) : V()}});
    }
    return V(V::Object{{"factory_calls", json::number(calls.factories)},
                       {"commit_calls", json::number(calls.commits)},
                       {"wait_calls", json::number(calls.waits)},
                       {"mapping_invalid", V(calls.invalid)},
                       {"waits", V(std::move(waits))},
                       {"physical_GPU_submissions_independently_verified", V(false)}});
}
/** @brief 分组成功终态及源布局独立状态检查。 @param c 原件。 @param f 夹具。 */
void check_group_trace(const Calls& c, const GroupFixture& f) {
    check(!c.invalid && c.factories == 1 && c.commits == 1 && c.waits == 1,
          "Group exactly one actual public factory/commit/wait");
    const auto& row = c.rows[0];
    check(row.status == 4 && !row.error && row.bytes == 256, "Group original completed SDK and owned full control");
    check(row.words[0] == f.failed_stage && row.words[1] == 0, "Group original root/zero slot");
    for (size_t i = 0; i <= f.matrices.size(); ++i) {
        check(row.words[2 + i] == (f.failed_stage == i + 1 ? f.flags : 0),
              "Group full original ordered RMS/projection flags");
    }
}
/** @brief 保存输入、增益与权重，便于独立复读，不依赖仅哈希自签。
 * @param dir 目录。 @param f 夹具。 @return 完整权重角色。
 */
V inputs(const fs::path& dir, const GroupFixture& f) {
    save_vector(dir / "input.f32", f.input);
    save_vector(dir / "gain.f32", f.gain);
    V::Array matrices;
    for (size_t i = 0; i < f.matrices.size(); ++i) {
        const auto& m = f.matrices[i];
        const auto file = std::format("matrix-{}.bin", i);
        save_payload(dir / file, m.bytes);
        matrices.emplace_back(V::Object{{"file", V(file)},
                                        {"dtype", json::number(uint64_t(m.type))},
                                        {"rows", json::number(m.rows)},
                                        {"columns", json::number(m.columns)}});
    }
    return V(std::move(matrices));
}
/** @brief 正常新旧完整归一化/输出逐位及资源生命周期。
 * @param lib 固定库。 @param dir 场景目录。 @param f 夹具。 @return 原证据。
 */
V normal_case(const fs::path& lib, const fs::path& dir, const GroupFixture& f) {
    const auto matrices = inputs(dir, f);
    std::vector<float> reference_norm;
    std::vector<std::vector<float>> reference;
    V::Array modes;
    for (bool group : {false, true}) {
        auto device = take(gpu::MetalMatvec::create(lib, normal_budget, 0));
        auto u = upload_group(device, f);
        const auto base = device.resident_bytes();
        Calls calls;
        gpu::MetalNormProjectionActivity activity{seed_norms, seed_projections};
        const auto invoke = [&]() -> Result<gpu::MetalNormProjectionOutput> {
            if (group) {
                return grouped(device, u, activity, calls);
            }
            Window window(calls, false);
            return serial(device, u, activity);
        };
        V sdk_record;
        const auto phase = group ? "group" : "serial";
        {
            auto result = invoke();
            sdk_record = observations(dir, phase, calls);
            publish(dir / std::format("{}-SDK.json", phase), sdk_record);
            auto out = take(std::move(result));
            check(!device.failed(), "Normal group context healthy");
            check(activity.norms == seed_norms + 1 && activity.projections == seed_projections + f.matrices.size(),
                  "Normal exact accumulated activity");
            const auto normalized = take(device.download(out.normalized));
            save_vector(dir / std::format("{}-normalized.f32", phase), normalized);
            if (group) {
                exact(normalized, reference_norm, "Group full normalized U32");
            } else {
                reference_norm = normalized;
            }
            check(out.projections.size() == f.matrices.size(), "All ordered output handles");
            uint64_t output_bytes = f.input.size() * 4;
            for (size_t i = 0; i < out.projections.size(); ++i) {
                auto values = take(device.download(out.projections[i]));
                check(values.size() == f.matrices[i].rows, "Complete projection row count");
                save_vector(dir / std::format("{}-projection-{}.f32", phase, i), values);
                output_bytes += values.size() * 4;
                if (group) {
                    exact(values, reference[i], "Group full projection U32");
                } else {
                    reference.push_back(std::move(values));
                }
            }
            check(device.resident_bytes() == base + output_bytes, "Only returned output owners remain charged");
        }
        check(device.resident_bytes() == base, "All returned output/scratch charges fully released");
        exact(take(device.download(u.input)), f.input, "Original input unchanged");
        exact(take(device.download(u.gain)), f.gain, "Original gain unchanged");
        if (group) {
            check_group_trace(calls, f);
        } else {
            check(!calls.invalid && calls.factories == f.matrices.size() + 1 && calls.commits == calls.factories &&
                      calls.waits == calls.factories,
                  "Original serial API count");
            for (size_t i = 0; i < calls.waits; ++i) {
                check(calls.rows[i].status == 4 && !calls.rows[i].error && calls.rows[i].bytes == 4 &&
                          calls.rows[i].words[0] == 0,
                      "Original full zero status");
            }
        }
        modes.emplace_back(V::Object{{"group", V(group)},
                                     {"activity_norms", json::number(activity.norms)},
                                     {"activity_projections", json::number(activity.projections)},
                                     {"resident_before", json::number(base)},
                                     {"resident_after_release", json::number(device.resident_bytes())},
                                     {"SDK", sdk_record}});
    }
    return V(V::Object{{"name", V(f.name)}, {"matrices", matrices}, {"modes", V(std::move(modes))}});
}
/** @brief 数值首错、完整2/3位、健康分类和已确认前缀。
 * @param lib 固定库。 @param dir 目录。 @param f 故障夹具。 @return 完整原件。
 */
V numerical_case(const fs::path& lib, const fs::path& dir, const GroupFixture& f) {
    const auto matrices = inputs(dir, f);
    V::Array modes;
    std::string original;
    const auto expected = f.failed_stage == 1 ? "Metal RMS nonfinite arithmetic/output"
                          : f.healthy         ? "GPU Q8 activation scale or code rejected"
                                              : "Metal resident packed nonfinite output";
    for (bool group : {false, true}) {
        auto device = take(gpu::MetalMatvec::create(lib, normal_budget, 0));
        auto u = upload_group(device, f);
        const auto base = device.resident_bytes();
        Calls calls;
        gpu::MetalNormProjectionActivity activity{seed_norms, seed_projections};
        const auto invoke = [&]() -> Result<gpu::MetalNormProjectionOutput> {
            if (group) {
                return grouped(device, u, activity, calls);
            }
            Window window(calls, false);
            return serial(device, u, activity);
        };
        auto result = invoke();
        const auto phase = group ? "group" : "serial";
        const auto sdk_record = observations(dir, phase, calls);
        publish(dir / std::format("{}-SDK.json", phase), sdk_record);
        publish(dir / std::format("{}-result.json", phase),
                V(V::Object{{"returned_success", V(bool(result))},
                            {"error_code", result ? V() : V(std::string(error_name(result.error().code)))},
                            {"error", result ? V() : V(result.error().message)},
                            {"failed", V(device.failed())},
                            {"resident_bytes", json::number(device.resident_bytes())},
                            {"activity_norms", json::number(activity.norms)},
                            {"activity_projections", json::number(activity.projections)}}));
        check(!result && result.error().code == ErrorCode::numerical && result.error().message == expected,
              "Exact original first numerical error");
        if (!group) {
            original = result.error().message;
        } else {
            check(original == result.error().message, "Group preserves original first error");
        }
        const uint64_t norms = f.failed_stage > 1 ? 1 : 0, projections = f.failed_stage > 1 ? f.failed_stage - 2 : 0;
        check(activity.norms == seed_norms + norms && activity.projections == seed_projections + projections,
              "Only original successful prefix accepted");
        check(device.failed() != f.healthy && device.resident_bytes() == base,
              "Numerical context health and full scratch rollback");
        if (group) {
            check_group_trace(calls, f);
        } else {
            check(!calls.invalid && calls.waits == f.failed_stage && calls.factories == calls.waits &&
                      calls.commits == calls.waits,
                  "Original failed serial prefix requests");
            for (size_t i = 0; i < calls.waits; ++i) {
                check(calls.rows[i].status == 4 && calls.rows[i].bytes == 4 &&
                          calls.rows[i].words[0] == (i + 1 == calls.waits ? f.flags : 0),
                      "Original exact complete status flags");
            }
        }
        const auto message = result.error().message;
        if (f.healthy) {
            auto gain = take(device.upload_vector(std::vector<float>(f.input.size(), 1)));
            const auto pointers = u.pointers();
            auto recovered = take(device.rms_project_packed_group(u.input, gain, pointers));
            auto normalized = take(device.rms_norm(u.input, &gain, {1e-6f, tensor::RmsMath::f64_sum}));
            exact(take(device.download(recovered.normalized)),
                  take(device.download(normalized)),
                  "Healthy refusal same-context RMS recovery");
            save_vector(dir / std::format("{}-recovery-normalized.f32", phase),
                        take(device.download(recovered.normalized)));
            for (size_t i = 0; i < u.matrices.size(); ++i) {
                auto old = take(device.project_packed_gpu(u.matrices[i], normalized));
                auto values = take(device.download(recovered.projections[i]));
                exact(values, take(device.download(old)), "Healthy refusal same-context projection recovery");
                save_vector(dir / std::format("{}-recovery-projection-{}.f32", phase, i), values);
            }
        }
        modes.emplace_back(V::Object{{"group", V(group)},
                                     {"error", V(message)},
                                     {"failed", V(device.failed())},
                                     {"activity_norms", json::number(activity.norms)},
                                     {"activity_projections", json::number(activity.projections)},
                                     {"resident_after_rejection", json::number(base)},
                                     {"SDK", sdk_record}});
    }
    return V(V::Object{{"name", V(f.name)},
                       {"failed_stage", json::number(uint64_t(f.failed_stage))},
                       {"expected_full_flags", json::number(uint64_t(f.flags))},
                       {"matrices", matrices},
                       {"modes", V(std::move(modes))}});
}
/** @brief 全部CPU预检拒绝均不提交，活动、账本和健康不变。
 * @param lib 固定库。 @return 原件。
 */
V rejections(const fs::path& lib) {
    auto f = normal_fixtures()[2];
    auto device = take(gpu::MetalMatvec::create(lib, normal_budget, 0));
    auto other = take(gpu::MetalMatvec::create(lib, normal_budget, 0));
    auto u = upload_group(device, f);
    auto foreign = upload_group(other, f);
    auto small = take(device.upload_vector(std::vector<float>(128, 1)));
    auto floating = take(device.upload(DType::f32, std::as_bytes(std::span(f.input)), 1, f.input.size()));
    uint32_t wrong_seed = 0x1634ab91;
    const auto wrong_raw = raw(DType::q8_0, 1, 128, wrong_seed);
    auto wrong_columns = take(device.upload(wrong_raw.type, wrong_raw.bytes, wrong_raw.rows, wrong_raw.columns));
    gpu::MetalVector empty;
    gpu::MetalMatrix empty_matrix;
    const auto base = device.resident_bytes();
    V::Array rows;
    for (uint32_t scenario = 0; scenario < 14; ++scenario) {
        auto matrices = u.pointers();
        const gpu::MetalVector* input = &u.input;
        const gpu::MetalVector* gain = &u.gain;
        float epsilon = 1e-6f;
        ErrorCode expected = ErrorCode::invalid_argument;
        if (scenario == 0) {
            matrices.clear();
        }
        if (scenario == 1) {
            matrices.resize(5, &u.matrices[0]);
        }
        if (scenario == 2) {
            matrices[1] = nullptr;
        }
        if (scenario == 3) {
            matrices[1] = &foreign.matrices[1];
        }
        if (scenario == 4) {
            input = &foreign.input;
        }
        if (scenario == 5) {
            gain = &foreign.gain;
        }
        if (scenario == 6) {
            gain = &small;
        }
        if (scenario == 7) {
            epsilon = 0;
        }
        if (scenario == 8) {
            epsilon = std::numeric_limits<float>::quiet_NaN();
        }
        if (scenario == 9) {
            matrices[1] = &floating;
            expected = ErrorCode::unsupported;
        }
        if (scenario == 10) {
            matrices[1] = &wrong_columns;
        }
        if (scenario == 11) {
            input = &empty;
        }
        if (scenario == 12) {
            gain = &empty;
        }
        if (scenario == 13) {
            matrices[1] = &empty_matrix;
        }
        Calls calls;
        gpu::MetalNormProjectionActivity activity{seed_norms, seed_projections};
        {
            Window window(calls, true);
            auto result = device.rms_project_packed_group(*input, *gain, matrices, epsilon, &activity);
            check(!result && result.error().code == expected, "Exact pre-submit rejection class");
            rows.emplace_back(
                V::Object{{"case", json::number(uint64_t(scenario))}, {"message", V(result.error().message)}});
        }
        check(!device.failed() && device.resident_bytes() == base && activity.norms == seed_norms &&
                  activity.projections == seed_projections,
              "Rejection preserves all activity/health/charges");
        check(calls.factories == 0 && calls.commits == 0 && calls.waits == 0,
              "Rejected group never creates/submits/waits command");
    }
    return V(std::move(rows));
}
/** @brief 两道预算边界分别拒绝，旧串行链在各自同预算仍成功。
 * @param lib 固定库。 @return lower峰值及native-domain峰值的两份有序原件。
 */
V budget_case(const fs::path& lib) {
    auto f = normal_fixtures()[2];
    uint64_t base = 8 * f.input.size();
    for (const auto& m : f.matrices) {
        base += m.bytes.size();
    }
    uint64_t peak = 4 * f.input.size() + 256 + sizeof(gpu::MetalRmsDiagnostics);
    uint64_t domain_bytes = 0;
    for (const auto& m : f.matrices) {
        peak += 4 * m.rows + (m.columns / (m.type == DType::q8_0 ? 32 : 256)) * (m.type == DType::q8_0 ? 34 : 292);
        domain_bytes += 4 * m.rows;
    }
    check(domain_bytes > 0, "Native budget discriminator requires nonzero domains");
    V::Array cases;
    for (bool native_gate : {false, true}) {
        const uint64_t budget = base + peak - (native_gate ? 0 : 1);
        const auto expected = native_gate ? "Metal input projection group native workspace budget"
                                          : "Metal input projection group workspace budget";
        auto device = take(gpu::MetalMatvec::create(lib, budget, 0));
        auto u = upload_group(device, f);
        check(device.resident_bytes() == base, "Budget fixture source-derived resident");
        Calls calls;
        gpu::MetalNormProjectionActivity a{seed_norms, seed_projections};
        auto result = grouped(device, u, a, calls);
        check(!result && result.error().code == ErrorCode::resource_limit && result.error().message == expected &&
                  !device.failed() && device.resident_bytes() == base && a.norms == seed_norms &&
                  a.projections == seed_projections,
              "Exact selected group budget gate transaction");
        check(calls.factories == 0 && calls.commits == 0 && calls.waits == 0,
              "Both budget gates reject before command");
        gpu::MetalNormProjectionActivity accepted;
        Calls serial_calls;
        {
            Window window(serial_calls, false);
            auto output = take(serial(device, u, accepted));
        }
        check(accepted.norms == 1 && accepted.projections == f.matrices.size() && !device.failed() &&
                  device.resident_bytes() == base,
              "Same budget original serial remains valid");
        check(!serial_calls.invalid && serial_calls.factories == 1 + f.matrices.size() &&
                  serial_calls.commits == serial_calls.factories && serial_calls.waits == serial_calls.factories,
              "Same-budget serial original command count");
        cases.emplace_back(V::Object{{"label", V(std::string(native_gate ? "native-domain-peak" : "lower-peak"))},
                                     {"budget", json::number(budget)},
                                     {"resident_before", json::number(base)},
                                     {"resident_after", json::number(device.resident_bytes())},
                                     {"group_lower_peak", json::number(peak)},
                                     {"native_domain_bytes", json::number(domain_bytes)},
                                     {"message", V(result.error().message)},
                                     {"group_factory_calls", json::number(calls.factories)},
                                     {"group_commit_calls", json::number(calls.commits)},
                                     {"group_wait_calls", json::number(calls.waits)},
                                     {"activity_norms", json::number(a.norms)},
                                     {"activity_projections", json::number(a.projections)},
                                     {"failed", V(device.failed())},
                                     {"serial_factory_calls", json::number(serial_calls.factories)},
                                     {"serial_success_after_group_refusal", V(true)}});
    }
    return V(std::move(cases));
}
/** @brief 真实heap零提交拒绝、同heap释放恢复及driver status5隔离，另模式串行执行。
 * @param lib 固定库。 @param root 输出目录。 @param source 已安装的SDK故障来源。 @return 原件。
 */
V sdk_failures(const fs::path& lib, const fs::path& root, sdk::Source& source) {
    auto f = normal_fixtures()[2];
    auto device = take(gpu::MetalMatvec::create(lib, normal_budget, 0));
    auto u = upload_group(device, f);
    const auto base = device.resident_bytes();
    const auto pointers = u.pointers();
    uint64_t allocations = 0;
    std::vector<float> warm_normalized;
    std::vector<std::vector<float>> warm_projections;
    Calls warm_calls;
    gpu::MetalNormProjectionActivity warm_activity{seed_norms, seed_projections};
    {
        auto result = grouped(device, u, warm_activity, warm_calls);
        publish(root / "pre-driver-warm-SDK.json", observations(root, "pre-driver-warm", warm_calls));
        auto warm = take(std::move(result));
        check_group_trace(warm_calls, f);
        check(warm.projections.size() == f.matrices.size(), "Complete pre-driver warm output handles");
        warm_normalized = take(device.download(warm.normalized));
        save_vector(root / "pre-driver-warm-normalized.f32", warm_normalized);
        for (size_t i = 0; i < warm.projections.size(); ++i) {
            warm_projections.push_back(take(device.download(warm.projections[i])));
            save_vector(root / std::format("pre-driver-warm-projection-{}.f32", i), warm_projections.back());
        }
    }
    check(warm_activity.norms == seed_norms + 1 && warm_activity.projections == seed_projections + f.matrices.size() &&
              device.resident_bytes() == base,
          "Warm full output and activity released before fault");
    {
        sdk::HeapFailure observe(source, std::numeric_limits<uint64_t>::max());
        auto out = take(device.rms_project_packed_group(u.input, u.gain, pointers));
        allocations = observe.report().at("calls").u64();
    }
    // 当前小夹具四个投影均native：control+diagnostic+normalized，以及每项output/activation/domain。
    check(allocations == 3 + 3 * f.matrices.size() && device.resident_bytes() == base,
          "Warm source-derived pre-command SDK allocation count");
    V::Array heaps;
    for (uint64_t ordinal : {uint64_t(1), allocations}) {
        sdk::HeapFailure fault(source, ordinal);
        Calls calls;
        gpu::MetalNormProjectionActivity a{seed_norms, seed_projections};
        auto result = grouped(device, u, a, calls);
        auto report = fault.report();
        publish(root / std::format("heap-{}.json", ordinal), report);
        check(!result && result.error().code == ErrorCode::resource_limit && report.at("actual_heap_call").boolean() &&
                  report.at("SDK_returned_nil").boolean() && !report.at("options_mismatch").boolean(),
              "Actual SDK heap nil, not synthetic refusal");
        check(!device.failed() && device.resident_bytes() == base && calls.factories == 0 && calls.commits == 0 &&
                  calls.waits == 0 && a.norms == seed_norms && a.projections == seed_projections,
              "Real heap pre-submit rollback");
        heaps.emplace_back(V::Object{{"ordinal", json::number(ordinal)},
                                     {"original_error", V(result.error().message)},
                                     {"actual_heap", report}});
    }
    const auto release = source.release_heap_fill();
    V recovered_heap;
    Calls heap_calls;
    gpu::MetalNormProjectionActivity heap_activity{seed_norms, seed_projections};
    V::Array heap_outputs;
    {
        sdk::HeapFailure route(source, 1);
        auto recovered_result = grouped(device, u, heap_activity, heap_calls);
        recovered_heap = route.report();
        publish(root / "same-heap-recovered-route.json", recovered_heap);
        publish(root / "same-heap-recovered-SDK.json", observations(root, "same-heap-recovered", heap_calls));
        auto out = take(std::move(recovered_result));
        check(recovered_heap.at("actual_heap_call").boolean() && !recovered_heap.at("SDK_returned_nil").boolean(),
              "Original same heap now actually returns buffer");
        check_group_trace(heap_calls, f);
        check(out.projections.size() == warm_projections.size(), "Same-heap recovery full output count");
        const auto normalized = take(device.download(out.normalized));
        save_vector(root / "same-heap-recovered-normalized.f32", normalized);
        exact(normalized, warm_normalized, "Same-heap recovery full normalized U32");
        for (size_t i = 0; i < out.projections.size(); ++i) {
            const auto values = take(device.download(out.projections[i]));
            const auto file = std::format("same-heap-recovered-projection-{}.f32", i);
            save_vector(root / file, values);
            exact(values, warm_projections[i], "Same-heap recovery full projection U32");
            heap_outputs.emplace_back(V::Object{{"file", V(file)},
                                                {"warm_file", V(std::format("pre-driver-warm-projection-{}.f32", i))},
                                                {"elements", json::number(uint64_t(values.size()))}});
        }
    }
    check(device.resident_bytes() == base && !device.failed() && heap_activity.norms == seed_norms + 1 &&
              heap_activity.projections == seed_projections + f.matrices.size(),
          "Recovered heap ledger and exact accepted activity");
    const V heap_bridge(V::Object{{"normalized_file", V(std::string("same-heap-recovered-normalized.f32"))},
                                  {"warm_normalized_file", V(std::string("pre-driver-warm-normalized.f32"))},
                                  {"normalized_elements", json::number(uint64_t(warm_normalized.size()))},
                                  {"projections", V(std::move(heap_outputs))},
                                  {"all_full_arrays_bitwise_equal", V(true)},
                                  {"public_session_reset_verified", V(false)}});
    publish(root / "same-heap-full-output-bridge.json", heap_bridge);
    Calls calls;
    gpu::MetalNormProjectionActivity activity{seed_norms, seed_projections};
    V driver;
    Result<gpu::MetalNormProjectionOutput> result;
    {
        sdk::DriverTimeout fault(source);
        result = grouped(device, u, activity, calls);
        fault.finish();
        driver = fault.report();
    }
    const auto observed = observations(root, "driver", calls);
    publish(root / "driver-SDK.json", observed);
    publish(root / "driver-fault.json", driver);
    check(!result && result.error().code == ErrorCode::io && device.failed() && device.resident_bytes() == base,
          "Original driver failure isolates without publishing result");
    check(driver.at("wait_encoded").boolean() && !driver.at("host_fallback_released").boolean() &&
              driver.at("status").u64() == 5 && driver.at("domain").string() == "MTLCommandBufferErrorDomain" &&
              driver.at("code").u64() == 2,
          "Real bounded SDK timeout status5 / exact Metal domain / code2");
    check(!calls.invalid && calls.factories == 1 && calls.commits == 1 && calls.waits == 1 &&
              calls.rows[0].status == 5 && calls.rows[0].error && calls.rows[0].code == 2 &&
              uint64_t(calls.rows[0].code) == driver.at("code").u64() && calls.rows[0].bytes == 0,
          "SDK timeout code agrees in original wait and Source report; no unknown control snapshot");
    check(activity.norms == seed_norms && activity.projections == seed_projections,
          "No unknown prefix accepted on SDK error");
    // command_completion.hpp拼接operation/status，sdk_diagnostics.hpp拼接完整domain/code/原说明。
    constexpr std::string_view driver_prefix =
        "Metal input projection group command: status=5; domain=MTLCommandBufferErrorDomain code=2; ";
    check(result.error().message.starts_with(driver_prefix), "Exact original public timeout error prefix");
    Calls blocked;
    auto refused = grouped(device, u, activity, blocked);
    check(!refused && refused.error().code == ErrorCode::invalid_argument && blocked.factories == 0 &&
              blocked.commits == 0 && blocked.waits == 0,
          "Failed context cannot retry without replacement");
    // 这是全新component executor及重新上传，绝不是使旧failed上下文复活或调用公共Session reset。
    auto fresh = take(gpu::MetalMatvec::create(lib, normal_budget, 0));
    auto fresh_input = upload_group(fresh, f);
    const auto fresh_base = fresh.resident_bytes();
    check(fresh_base == base, "Fresh executor same inputs and initial logical charge");
    Calls fresh_calls;
    gpu::MetalNormProjectionActivity fresh_activity{seed_norms, seed_projections};
    V::Array rebuilt_outputs;
    {
        auto rebuilt_result = grouped(fresh, fresh_input, fresh_activity, fresh_calls);
        publish(root / "fresh-executor-SDK.json", observations(root, "fresh-executor", fresh_calls));
        auto rebuilt = take(std::move(rebuilt_result));
        check_group_trace(fresh_calls, f);
        check(rebuilt.projections.size() == warm_projections.size(), "Fresh executor full output count");
        const auto normalized = take(fresh.download(rebuilt.normalized));
        save_vector(root / "fresh-executor-normalized.f32", normalized);
        exact(normalized, warm_normalized, "Fresh component executor full normalized U32 recovery");
        for (size_t i = 0; i < rebuilt.projections.size(); ++i) {
            const auto values = take(fresh.download(rebuilt.projections[i]));
            const auto file = std::format("fresh-executor-projection-{}.f32", i);
            save_vector(root / file, values);
            exact(values, warm_projections[i], "Fresh component executor full projection U32 recovery");
            rebuilt_outputs.emplace_back(
                V::Object{{"file", V(file)},
                          {"warm_file", V(std::format("pre-driver-warm-projection-{}.f32", i))},
                          {"elements", json::number(uint64_t(values.size()))}});
        }
    }
    check(!fresh.failed() && fresh.resident_bytes() == fresh_base && fresh_activity.norms == seed_norms + 1 &&
              fresh_activity.projections == seed_projections + f.matrices.size(),
          "Fresh executor accepted activity and complete owner/scratch release");
    exact(take(fresh.download(fresh_input.input)), f.input, "Fresh executor input unchanged");
    exact(take(fresh.download(fresh_input.gain)), f.gain, "Fresh executor gain unchanged");
    check(device.failed() && device.resident_bytes() == base && activity.norms == seed_norms &&
              activity.projections == seed_projections,
          "Old failed executor stays isolated after fresh success");
    const V rebuild(V::Object{{"recovery_kind", V(std::string("component-executor-rebuild"))},
                              {"public_session_reset_verified", V(false)},
                              {"old_executor_remains_failed", V(device.failed())},
                              {"fresh_executor_failed", V(fresh.failed())},
                              {"fixture", V(f.name)},
                              {"normalized_file", V(std::string("fresh-executor-normalized.f32"))},
                              {"warm_normalized_file", V(std::string("pre-driver-warm-normalized.f32"))},
                              {"normalized_elements", json::number(uint64_t(warm_normalized.size()))},
                              {"projections", V(std::move(rebuilt_outputs))},
                              {"all_full_arrays_bitwise_equal", V(true)},
                              {"activity_norms", json::number(fresh_activity.norms)},
                              {"activity_projections", json::number(fresh_activity.projections)},
                              {"resident_before", json::number(fresh_base)},
                              {"resident_after_release", json::number(fresh.resident_bytes())}});
    publish(root / "component-executor-rebuild.json", rebuild);
    return V(V::Object{{"heap_failures", V(std::move(heaps))},
                       {"same_heap_release", release},
                       {"same_heap_recovered", recovered_heap},
                       {"same_heap_full_output_bridge", heap_bridge},
                       {"driver", driver},
                       {"driver_error", V(result.error().message)},
                       {"driver_SDK", observed},
                       {"component_executor_rebuild", rebuild},
                       {"same_checkpoint_MoE_graph_OR_verified", V(false)}});
}
} // namespace

/** @brief 显式选择normal或faults；CPU自检及help不创建设备。
 * @param argc 参数数。 @param argv LIB NEW_OUT normal|faults，或--cpu-self-test/--help。
 * @return 全部所选真实组件合同成功为0。
 */
int main(int argc, char** argv) {
    fs::path output;
    bool owns = false;
    try {
        if (argc == 2 && std::string_view(argv[1]) == "--help") {
            std::println(
                "Usage: ks_metal_qwen_input_projection_group_tests LIB NEW_OUT normal|faults | --cpu-self-test");
            return 0;
        }
        if (argc == 2 && std::string_view(argv[1]) == "--cpu-self-test") {
            check(normal_fixtures().size() == 5 && failure_fixtures().size() == 8,
                  "Deterministic component fixture count");
            for (const auto& f : normal_fixtures()) {
                for (const auto& m : f.matrices) {
                    check(m.columns == f.input.size(), "CPU fixture legal columns");
                }
            }
            std::println("PASS CPU group fixture shapes; no SDK objects/model");
            return 0;
        }
        check(argc == 4, "Expected LIB NEW_OUT normal|faults");
        const std::string_view mode(argv[3]);
        check(mode == "normal" || mode == "faults", "Explicit component execution mode");
        const fs::path lib = fs::canonical(argv[1]);
        output = fs::absolute(argv[2]);
        cli_output::require_new_directory(output);
        check(fs::is_directory(output.parent_path()), "Existing output parent");
        cli_output::reserve_directory(output);
        owns = true;
        test::gpu_runtime_identity(KS_EXPECTED_LLVM_ROOT);
        auto pool = NS::TransferPtr(NS::AutoreleasePool::alloc()->init());
        check(bool(pool), "Component autorelease pool");
        sdk::Source source;
        Methods methods;
        V::Array normal, errors;
        V rejects, budget, faults;
        if (mode == "normal") {
            for (const auto& f : normal_fixtures()) {
                const auto dir = output / f.name;
                check(fs::create_directory(dir), "Exclusive fixture directory");
                normal.push_back(normal_case(lib, dir, f));
            }
            for (const auto& f : failure_fixtures()) {
                const auto dir = output / f.name;
                check(fs::create_directory(dir), "Exclusive failure fixture directory");
                errors.push_back(numerical_case(lib, dir, f));
            }
            rejects = rejections(lib);
            budget = budget_case(lib);
        } else {
            faults = sdk_failures(lib, output, source);
        }
        publish(output / "manifest.json",
                V(V::Object{{"schema", V(std::string("qwen-input-projection-group-component-v1"))},
                            {"status", V(std::string("complete"))},
                            {"library", V(lib.string())},
                            {"mode", V(std::string(mode))},
                            {"normal_cases", V(std::move(normal))},
                            {"numerical_cases", V(std::move(errors))},
                            {"preflight_rejections", rejects},
                            {"budget", budget},
                            {"SDK_faults", faults},
                            {"old64_exact_projection_path_verified", V(false)},
                            {"whole_model_acceptance", V(false)},
                            {"same_checkpoint_MoE_graph_OR_verified", V(false)},
                            {"performance_acceptance", V(false)}}));
        std::println("PASS input-projection group {} public component contracts; no performance claim", mode);
        return 0;
    }
    catch (const std::exception& error) {
        if (owns) {
            try {
                publish(output / "failure.json", V(V::Object{{"error", V(std::string(error.what()))}}));
            }
            catch (const std::exception& secondary) {
                std::println(stderr, "Secondary component publication: {}", secondary.what());
            }
        }
        std::println(stderr, "Input projection group test: {}", error.what());
        return 1;
    }
}
