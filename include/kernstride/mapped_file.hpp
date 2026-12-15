/**
 * @file
 * @brief 只读文件映射与带边界检查的小端读取游标。
 */
#pragma once
#include <cstddef>
#include <filesystem>
#include <memory>
#include <span>

#include "kernstride/error.hpp"

namespace engine {

/**
 * @brief 通过共享所有权管理非空普通文件的只读私有映射。
 * @warning 映射及派生视图存活期间，调用方必须保证底层文件不被修改、截断或替换。
 * Tensor 持有映射所有权；单独取出的 span 不延长映射生命周期。
 */
class MappedFile final {
    void* address_ = nullptr;    ///< 映射首地址，成功映射后由析构函数解除。
    uint64_t size_ = 0;          ///< 打开文件时记录的字节数。
    std::filesystem::path path_; ///< 用于诊断和清单导出的原始路径。


    /**
     * @brief 仅允许 open() 创建映射管理对象。
     */
    MappedFile() = default;

public:
    /**
     * @brief 禁止复制，避免重复管理同一映射。
     */
    MappedFile(const MappedFile&) = delete;

    /**
     * @brief 禁止复制赋值；映射通过 shared_ptr 共享。
     */
    MappedFile& operator=(const MappedFile&) = delete;

    /**
     * @brief 解除本对象持有的映射。
     */
    ~MappedFile();

    /**
     * @brief 打开并映射一个非空普通文件，随后关闭文件描述符。
     * @param path 输入文件路径；含NUL时在系统调用前返回invalid_argument，避免路径被截断。
     * @return 共享只读映射；打开、stat、mmap、文件类型或地址空间校验失败时返回 Error。
     * @note fd在打开后立即交给守卫；成功mmap先无抛出接管，再发布共享对象，分配失败不会遗留资源。
     * 非阻塞打开后按实际fd检查类型，FIFO无写端时也会拒绝；保留指向普通文件的符号链接。
     */
    static Result<std::shared_ptr<const MappedFile>> open(const std::filesystem::path& path);

    /**
     * @brief 取得映射文件的字节数。
     * @return 映射建立时的文件大小。
     */
    [[nodiscard]]
    uint64_t size() const noexcept {
        return size_;
    }

    /**
     * @brief 取得打开时使用的路径。
     * @return 随本对象存活的路径引用。
     */
    [[nodiscard]]
    const std::filesystem::path& path() const noexcept {
        return path_;
    }

    /**
     * @brief 取得经过范围校验的零复制文件切片。
     * @param offset 相对文件起始位置的字节偏移。
     * @param length 切片字节数，可为零。
     * @return 依赖当前映射生命周期的只读视图。
     * @throws Failure 范围超出映射，错误类别为 bounds。
     * @note 成功切片不构造诊断字符串，也不分配存储。
     */
    [[nodiscard]]
    std::span<const std::byte> slice(uint64_t offset, uint64_t length) const;
};

/**
 * @brief 在外部字节视图上顺序读取小端二进制字段。
 * @details 不拥有底层数据；使用期间原始存储必须保持有效。
 * 读取失败通过 Failure 传播，调用方可使用 attempt() 转换为 Result。
 */
class Cursor {
    std::span<const std::byte> bytes_; ///< 借用的完整输入区域。
    uint64_t position_ = 0;            ///< 下一次读取相对输入起点的字节位置。

public:
    /**
     * @brief 从字节视图起点创建游标。
     * @param bytes 在游标使用期间保持有效的输入。
     */
    explicit Cursor(std::span<const std::byte> bytes) : bytes_(bytes) {
    }

    /**
     * @brief 取得已消耗的字节数。
     * @return 下一次读取的字节偏移。
     */
    [[nodiscard]]
    uint64_t position() const noexcept {
        return position_;
    }

    /**
     * @brief 取得尚未消耗的字节数。
     * @return 剩余输入长度。
     */
    [[nodiscard]]
    uint64_t remaining() const noexcept {
        return bytes_.size() - position_;
    }

    /**
     * @brief 读取连续字节并前移游标。
     * @param count 要消耗的字节数。
     * @return 借用输入存储的只读视图。
     * @throws Failure 剩余字节不足，错误类别为 bounds；此时游标不前移。
     */
    std::span<const std::byte> take(uint64_t count);

    /**
     * @brief 按小端字节序读取无符号整数，不要求输入地址对齐。
     * @tparam UInt 无符号整数类型，其字节数决定读取长度。
     * @return 解码后的整数。
     * @throws Failure 剩余输入不足。
     */
    template <class UInt>
    UInt integer() {
        static_assert(std::is_unsigned_v<UInt>);
        auto bytes = take(sizeof(UInt));
        UInt value = 0;
        for (size_t i = 0; i < bytes.size(); ++i) {
            value |= UInt(std::to_integer<unsigned>(bytes[i])) << (8 * i);
        }
        return value;
    }

    /**
     * @brief 读取 uint64_t 小端长度前缀及其后的 UTF-8 字符串。
     * @param max_length 字符串内容允许的最大字节数，不含长度前缀。
     * @return 拥有独立存储的字符串。
     * @throws Failure 长度超预算、内容截断或 UTF-8 非法；失败后不保证游标回滚。
     */
    std::string string64(size_t max_length = 16 * 1024 * 1024);
};
} // namespace engine
