/**
 * @file
 * @brief 与设备API无关的整图描述、依赖编译及有界临时存储计划。
 */
#pragma once
#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <variant>
#include <vector>
#include "kernstride/error.hpp"

namespace engine::graph {
using ResourceId = uint32_t; ///< 图内稳定资源编号，不是SDK地址。
using NodeId = uint32_t;     ///< 编译前稳定节点编号。

/** @brief 输出选择参与计划身份，prefix不隐式执行输出头。 */
enum class OutputMode {
    full_logits,
    selected,
    prefix
};

/** @brief 外部资源不进入临时arena，暂存资源依据完整图生命周期复用。 */
enum class ResourceKind {
    weight,
    state,
    input,
    output,
    temporary
};

/** @brief 每个绑定声明真实读写范围，编译器据此建立数据依赖。 */
enum class Access {
    read,
    write,
    read_write
};

/** @brief 整图复用身份；形状兼容不替代模型、数学及设备代际检查。 */
struct Key {
    std::string model_identity;                  ///< 后端定义的模型内容或所持不可变实例身份。
    std::string math_profile;                    ///< 原数学及舍入合同。
    std::string execution_profile;               ///< 图能力及编排版本。
    uint64_t device_generation = 0;              ///< SDK上下文重建后必须改变。
    uint64_t weight_generation = 0;              ///< 原始权重或绑定代际。
    uint64_t capacity = 0;                       ///< 编译缓存容量。
    OutputMode output = OutputMode::full_logits; ///< 本计划唯一输出合同。
    /** @brief 比较全部身份字段。 @param other 另一身份。 @return 是否完全兼容。 */
    bool operator==(const Key& other) const = default;
};

/** @brief 逻辑资源；相互独立的暂存资源可映射到同一arena区间。 */
struct Resource {
    std::string label;                           ///< 编译诊断名称。
    uint64_t bytes = 0;                          ///< 完整逻辑长度。
    uint64_t alignment = 256;                    ///< 非零2次幂对齐。
    ResourceKind kind = ResourceKind::temporary; ///< 所有权与初始化合同。
};

/** @brief 一次kernel绑定的可访问资源区间。 */
struct Binding {
    uint32_t index = 0;           ///< MSL buffer槽位。
    ResourceId resource = 0;      ///< 逻辑资源。
    uint64_t offset = 0;          ///< 区间起点。
    uint64_t bytes = 0;           ///< 非零完整区间长度。
    Access access = Access::read; ///< 保守且真实的访问方式。
};

/** @brief 编译时复制的小常量；运行时变化参数通过input资源传入。 */
struct Constant {
    uint32_t index = 0;           ///< MSL buffer槽位，不与资源绑定重叠。
    std::vector<std::byte> bytes; ///< 完整拥有型静态参数。
};

/** @brief GPU写入的间接线程组参数，编译器将其作为真实只读依赖。 */
struct Indirect {
    ResourceId resource = 0; ///< 至少含12字节的设备参数。
    uint64_t offset = 0;     ///< 4字节对齐偏移。
};

/** @brief 原MSL入口及派发；编译过程不改变数学kernel。 */
struct Kernel {
    std::string function;                     ///< 离线库中的完整入口名。
    std::vector<Binding> bindings;            ///< 完整资源绑定，不借用外部参数。
    std::vector<Constant> constants;          ///< 完整静态常量。
    std::array<uint32_t, 3> groups{1, 1, 1};  ///< 直接派发允许零网格。
    std::array<uint32_t, 3> threads{1, 1, 1}; ///< 非零线程组形状。
    std::optional<Indirect> indirect;         ///< 有值时使用设备内间接派发。
    bool concurrent = false; ///< 允许同段 GPU 派发重叠，仍遵守依赖及暂存复用屏障。
};

/** @brief 图内设备拷贝，不隐式创建CPU同步边界。 */
struct Copy {
    ResourceId source = 0;           ///< 源逻辑资源。
    ResourceId destination = 0;      ///< 目的逻辑资源。
    uint64_t source_offset = 0;      ///< 源偏移。
    uint64_t destination_offset = 0; ///< 目的偏移。
    uint64_t bytes = 0;              ///< 拷贝长度。
};
/** @brief 图内初始化，用于本轮状态／控制区清零。 */
struct Fill {
    ResourceId resource = 0; ///< 目标资源。
    uint64_t offset = 0;     ///< 区间起点。
    uint64_t bytes = 0;      ///< 非零完整区间长度。
    uint8_t value = 0;       ///< 重复填充字节。
};

/** @brief 原逻辑节点，显式控制依赖和资源依赖共同参与调度。 */
struct Node {
    std::string label;                          ///< 层／阶段诊断身份。
    std::variant<Kernel, Copy, Fill> operation; ///< 不含主机回调的设备操作。
    std::vector<NodeId> dependencies;           ///< 原始节点编号，可前向引用，禁止环。
};

/** @brief 首错编号对应的原始状态及明确输入拒绝合同。 */
struct FailurePolicy {
    ResourceId resource = 0;                     ///< 原始状态字资源。
    uint64_t offset = 0;                         ///< 原始4字节状态偏移。
    std::string message;                         ///< 一般数值错误原诊断。
    uint32_t input_required = 0;                 ///< 输入拒绝必须具备的位，零禁用。
    uint32_t input_allowed = 0;                  ///< 输入拒绝允许的完整位集合。
    ErrorCode input_code = ErrorCode::numerical; ///< 明确输入拒绝原错误类别。
    std::string input_message;                   ///< 明确输入拒绝原诊断。
};

/** @brief 命令终态后读取的有序状态字；模型图负责设备内首错传播和后续阻断。 */
struct Status {
    ResourceId resource = 0;                       ///< 固定输出或状态资源，不进入可复用arena。
    uint64_t offset = 0;                           ///< 4字节对齐原状态偏移。
    std::string message;                           ///< 非零时保留的原阶段诊断。
    std::vector<FailurePolicy> indexed_failures{}; ///< 正状态值为一基编号时，读取对应原始状态及诊断。
};

/** @brief 编译输入；节点成功与失败后的发布规则由模型图lowering提供。 */
struct Description {
    Key key;                             ///< 计划身份。
    std::vector<Resource> resources;     ///< 完整逻辑资源表。
    std::vector<Node> nodes;             ///< 数学定义的原顺序。
    std::vector<ResourceId> observables; ///< 本轮输出及需要发布的持久状态。
    std::vector<Status> statuses;        ///< 仅输出边界检查，不在图内读取主机状态。
    bool group_independent_kernels = false; ///< 允许按依赖层分组执行并减少暂存别名屏障。
};

/** @brief 一项完整生命周期及其arena地址；外部或未使用资源没有arena偏移。 */
struct Placement {
    std::optional<uint64_t> arena_offset; ///< 临时资源在唯一arena内的相对地址。
    std::optional<uint32_t> first_use;    ///< 编译后调度序号。
    std::optional<uint32_t> last_use;     ///< 含读者的最后一次使用。
};

/** @brief 编译后的单次编码步骤；屏障是GPU依赖，不是CPU等待。 */
struct Step {
    NodeId node = 0;             ///< 原节点编号。
    bool barrier_before = false; ///< 依赖或arena别名要求前序设备工作可见。
};

/** @brief 拥有型不可变编译结果，设备执行器消费时不得重新规划中间存储。 */
class Plan {
    Description description_;           ///< 完整原图及静态参数。
    std::vector<Placement> placements_; ///< 每个逻辑资源的地址与生命周期。
    std::vector<Step> steps_;           ///< 确定性拓扑调度。
    uint64_t arena_bytes_ = 0;          ///< 对齐后的暂存峰值，非物理内存统计。

    /**
     * @brief 仅编译器构造已验证结果。
     * @param description 原图。
     * @param placements 资源布局。
     * @param steps 调度。
     * @param bytes 实际arena预算。
     */
    Plan(Description description, std::vector<Placement> placements, std::vector<Step> steps, uint64_t bytes);

    /**
     * @brief 完整依赖和生命周期编译。
     * @param description 拥有型原图。
     * @param arena_budget 暂存上限。
     * @return 已验证计划或原错误。
     */
    friend Result<Plan> compile(Description description, uint64_t arena_budget);

public:
    /**
     * @brief 查询不可变图身份。
     * @return 完整复用键。
     */
    [[nodiscard]]
    const Key& key() const noexcept;

    /**
     * @brief 查询完整原描述，包含静态参数。
     * @return 借用只读图。
     */
    [[nodiscard]]
    const Description& description() const noexcept;

    /**
     * @brief 查询资源布局。
     * @return 与原资源编号一一对应。
     */
    [[nodiscard]]
    std::span<const Placement> placements() const noexcept;

    /**
     * @brief 查询确定性执行顺序。
     * @return 已编译的节点及GPU屏障。
     */
    [[nodiscard]]
    std::span<const Step> steps() const noexcept;

    /** @brief 查询唯一暂存arena的逻辑峰值。
     * @return 字节数。
     */
    [[nodiscard]]
    uint64_t arena_bytes() const noexcept;
};
/** @brief 编译整图依赖、检查范围并按生命周期复用有界临时存储，不创建SDK资源。
 * @param description 拥有型完整原图。 @param arena_budget 暂存字节上限。
 * @return 不可变计划；非法依赖、未初始化读取、溢出或预算不足均拒绝。
 */
Result<Plan> compile(Description description, uint64_t arena_budget);
} // namespace engine::graph
