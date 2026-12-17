/** @file
 * @brief 使用macOS SDK的完整metallib内容摘要，供同步后端创建和失败恢复共同使用。
 */
#pragma once
#include <CommonCrypto/CommonDigest.h>
#include <algorithm>
#include <array>
#include <dlfcn.h>
#include <mach-o/getsect.h>
#include "kernstride/mapped_file.hpp"

namespace engine::gpu::detail {
/** @brief 完整SHA-256内容身份，不依赖路径、文件时间或Metal库对象缓存。 */
using MetalLibraryDigest = std::array<unsigned char, CC_SHA256_DIGEST_LENGTH>;

/** @brief 读取由链接器放入当前可执行文件的只读 Metal 库。 */
inline std::span<const std::byte> embedded_metal_library() {
    unsigned long size = 0;
    Dl_info info{};
    require(dladdr(reinterpret_cast<const void*>(&embedded_metal_library), &info) && info.dli_fbase,
            ErrorCode::unsupported,
            "Cannot resolve Metal library owner");
    const auto* bytes =
        getsectiondata(static_cast<const mach_header_64*>(info.dli_fbase), "__TEXT", "__muser_metal", &size);
    require(bytes && size, ErrorCode::unsupported, "This executable does not contain an embedded Metal library");
    return {reinterpret_cast<const std::byte*>(bytes), size};
}

/** @brief 为空时保留内置库标记，否则固定磁盘路径供故障重建。 */
inline std::filesystem::path metal_library_path(const std::filesystem::path& path) {
    return path.empty() ? path : std::filesystem::absolute(path);
}

#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
/** @brief 计算内置库或完整普通文件的 SHA-256。
 * @param path 空路径选择内置库，否则为不可变文件。 @return 完整内容摘要。
 * @throws Failure 文件/映射或SDK摘要失败。
 */
inline MetalLibraryDigest metal_library_identity(const std::filesystem::path& path) {
    std::shared_ptr<const MappedFile> file;
    std::span<const std::byte> bytes;
    if (path.empty()) {
        bytes = embedded_metal_library();
    } else {
        auto mapped = MappedFile::open(path);
        if (!mapped) {
            fail_owned(std::move(mapped).error());
        }
        file = std::move(*mapped);
        bytes = file->slice(0, file->size());
    }
    CC_SHA256_CTX context;
    require(CC_SHA256_Init(&context) == 1, ErrorCode::io, "Metal library SHA-256 init");
    while (!bytes.empty()) {
        const auto chunk = std::min<size_t>(bytes.size(), 1u << 20);
        require(CC_SHA256_Update(&context, bytes.data(), static_cast<CC_LONG>(chunk)) == 1,
                ErrorCode::io,
                "Metal library SHA-256 update");
        bytes = bytes.subspan(chunk);
    }
    MetalLibraryDigest digest{};
    require(CC_SHA256_Final(digest.data(), &context) == 1, ErrorCode::io, "Metal library SHA-256 final");
    return digest;
}
#pragma clang diagnostic pop
} // namespace engine::gpu::detail
