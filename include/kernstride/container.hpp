/**
 * @file
 * @brief 模型容器的物理存储类型、张量视图与目录读取接口。
 */
#pragma once
#include <map>

#include "kernstride/json.hpp"
#include "kernstride/mapped_file.hpp"

namespace engine {

/** @brief 张量的物理存储类型；整数存储还需结合量化视图解释。 */
enum class DType {
    f32,  ///< 单精度浮点，每元素 4 字节。
    f16,  ///< IEEE 半精度浮点，每元素 2 字节。
    bf16, ///< BF16 浮点，每元素 2 字节。
    u32,  ///< 32 位无符号打包存储，不直接视作浮点权重。
    u8,   ///< 8 位无符号存储，可用于 MXFP8 分组尺度。
    q8_0, ///< 每块 32 个元素、34 字节的 GGML Q8_0。
    q4_k, ///< 每块 256 个元素、144 字节的 GGML Q4_K。
    q5_k, ///< 每块 256 个元素、176 字节的 GGML Q5_K。
    q6_k, ///< 每块 256 个元素、210 字节的 GGML Q6_K。
    q8_k, ///< 每块 256 个元素、292 字节的临时激活，包含 F32 尺度及分组和。
    q5_0, ///< 每块 32 个元素、22 字节的 GGML Q5_0。
    i64   ///< Safetensors 中的有符号 64 位整数。
};

/**
 * @brief 物理存储类型的块布局。
 */
struct TypeInfo {
    std::string_view name;   ///< 清单中使用的静态类型名称。
    uint32_t block_elements; ///< 每块逻辑元素数。
    uint32_t block_bytes;    ///< 每块物理存储字节数。
};

/**
 * @brief 查询类型名称与块大小。
 * @param type 物理存储类型。
 * @return 每块元素数、字节数及静态类型名。
 * @throws Failure 枚举值不受支持，错误类别为 unsupported。
 */
TypeInfo type_info(DType type);

/**
 * @brief 将 GGML 类型编号映射到当前支持的存储类型。
 * @param id GGUF 目录中的 GGML 类型编号。
 * @return 对应的 DType。
 * @throws Failure 未实现的类型编号，错误类别为 unsupported。
 */
DType ggml_type(uint32_t id);

struct AffineWeight;

/**
 * @brief 张量目录项与保留映射所有权的零复制数据视图。
 * @details shape 保留源格式的物理轴序，不自动转置或展开量化数据。
 */
struct Tensor {
    std::string name; ///< 容器内唯一的张量名称。
    DType dtype;      ///< 原始数据的物理存储类型。
    /// @brief 原始形状：GGUF 第 0 轴连续；Safetensors 最后一轴连续，U32 维度仍为打包维度。
    std::vector<uint64_t> shape;
    uint64_t offset,                         ///< 相对所属文件起点的字节偏移。
        bytes;                               ///< 数据的物理字节数。
    std::shared_ptr<const MappedFile> owner; ///< 数据所属的共享只读映射。
    std::shared_ptr<const AffineWeight> affine{}; ///< 绑定后的分组仿射权重参数。

    /**
     * @brief 取得原始存储字节，不进行解码或复制。
     * @pre owner 非空，且底层文件保持不可变。
     * @return 依赖 owner 生命周期的只读视图。
     * @throws Failure 数据范围超出所属映射。
     */
    [[nodiscard]]
    std::span<const std::byte> data() const {
        return owner->slice(offset, bytes);
    }
};

/** @brief MLX 仿射权重的独立尺度和偏置视图，按行及分组排列。 */
struct AffineWeight {
    uint32_t bits, group_size;
    Tensor scales, biases;
};

/**
 * @brief 单文件或分片模型的元数据、张量目录与映射集合。
 */
struct Container {
    std::string format;                                   ///< 格式标识：gguf-v3、safetensors 或 sharded-safetensors。
    json::Value metadata;                                 ///< GGUF 元数据、单文件 __metadata__ 或分片索引。
    std::map<std::string, Tensor, std::less<>> tensors;   ///< 按张量名称排序的目录。
    std::vector<std::shared_ptr<const MappedFile>> files; ///< 参与容器的权重文件映射。
    uint64_t data_offset = 0;                             ///< 单文件数据区起点；分片容器保持为零，使用各张量绝对偏移。
};

/**
 * @brief 读取小端 GGUF v3，校验目录、块对齐、张量范围和重叠。
 * @param path 非空 GGUF 普通文件。
 * @return 保留文件映射的容器，或 I/O、格式、范围、溢出、资源及不支持类型错误。
 * @note 仅解析目录和元数据，不展开权重；目录解析字节预算为 64 MiB。
 */
Result<Container> read_gguf(const std::filesystem::path& path);

/**
 * @brief 读取单个 Safetensors 文件，并检查数据区完整且无空洞、无重叠。
 * @param path 非空 Safetensors 普通文件。
 * @return 容器或结构化错误；支持 F32、F16、BF16、I64、U32 和 U8。
 * @note 头部预算为 32 MiB；shape 保留原始轴序和打包维度。
 */
Result<Container> read_safetensors(const std::filesystem::path& path);

/** @brief 判断是否为两段式 Hugging Face 仓库名，不接受路径穿越或版本后缀。 */
bool is_hub_model_id(std::string_view name);

/** @brief 只从本地 Hub 缓存解析仓库，不搜索当前工作目录。 */
Result<std::filesystem::path> resolve_cached_repository(const std::filesystem::path& id);

/** @brief 优先使用本地路径，离线解析组织名/模型名或缓存目录的 refs/main 快照。 */
Result<std::filesystem::path> resolve_model_directory(const std::filesystem::path& directory);

/**
 * @brief 读取分片索引并校验索引与全部分片的一一对应关系。
 * @param directory 含索引及其引用分片的目录。
 * @param index_name 目录内的 Safetensors 索引文件名。
 * @return 合并后的容器；路径、重复名称、缺失张量和 total_size 不一致均返回失败。
 * @note 分片名必须是单个文件名并以 .safetensors 结尾；最多读取 1024 个分片。
 */
Result<Container> read_safetensors_index(const std::filesystem::path& directory,
                                         std::string_view index_name = "model.safetensors.index.json");

/**
 * @brief 映射并解析不超过 64 MiB 的非空 JSON 文件。
 * @param path JSON 文件路径。
 * @return 独立持有数据的解析树，或文件、格式及资源错误。
 */
Result<json::Value> read_json_file(const std::filesystem::path& path);
} // namespace engine
