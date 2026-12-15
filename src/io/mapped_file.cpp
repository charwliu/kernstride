/**
 * @file
 * @brief 只读 mmap 的资源管理、边界切片及小端游标读取实现。
 */

#include <cerrno>
#include <fcntl.h>
#include <format>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include "kernstride/json.hpp"
#include "kernstride/mapped_file.hpp"

namespace engine {
MappedFile::~MappedFile() {
    if (address_) {
        ::munmap(address_, size_);
    }
}

Result<std::shared_ptr<const MappedFile>> MappedFile::open(const std::filesystem::path& path) {
    return attempt([&]() -> std::shared_ptr<const MappedFile> {
        require(path.native().find('\0') == std::filesystem::path::string_type::npos,
                ErrorCode::invalid_argument,
                "Embedded NUL in mapped file path");
        /**
         * @brief 在退出打开流程时关闭文件描述符，映射由 MappedFile 独立管理。
         */
        struct Close {
            int fd;
            ~Close() noexcept {
                if (fd >= 0) {
                    ::close(fd);
                }
            }
        };
        // 先非阻塞打开再按实际fd分类，避免FIFO在fstat之前等待写端；普通文件映射语义不变。
        const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC | O_NONBLOCK);
        const int open_error = fd < 0 ? errno : 0;
        Close close{fd};
        if (fd < 0) {
            fail(ErrorCode::io, std::format("open {}: {}", path.string(), std::strerror(open_error)));
        }
        struct stat stat{};
        if (::fstat(fd, &stat) != 0) {
            fail(ErrorCode::io, std::format("fstat {}", path.string()));
        }
        if (!S_ISREG(stat.st_mode) || stat.st_size <= 0) {
            fail(ErrorCode::invalid_format, std::format("Expected nonempty regular file: {}", path.string()));
        }
        require(static_cast<uint64_t>(stat.st_size) <= SIZE_MAX, ErrorCode::bounds, "File too large for address space");
        auto out = std::shared_ptr<MappedFile>(new MappedFile);
        out->path_ = path;
        out->size_ = static_cast<uint64_t>(stat.st_size);
        void* address = ::mmap(nullptr, static_cast<size_t>(out->size_), PROT_READ, MAP_PRIVATE, fd, 0);
        if (address == MAP_FAILED) {
            const int mapping_error = errno;
            fail(ErrorCode::io, std::format("mmap {}: {}", path.string(), std::strerror(mapping_error)));
        }
        // 成功mmap后先无抛出接管地址，再执行任何可能需要分配的操作。
        out->address_ = address;
        return out;
    });
}

std::span<const std::byte> MappedFile::slice(uint64_t offset, uint64_t length) const {
    if (offset > size_ || length > size_ - offset) {
        fail(ErrorCode::bounds, std::format("File slice out of bounds: {}", path_.string()));
    }
    return {static_cast<const std::byte*>(address_) + offset, static_cast<size_t>(length)};
}

std::span<const std::byte> Cursor::take(uint64_t count) {
    if (count > remaining()) {
        fail(ErrorCode::bounds, std::format("Truncated binary input at {}", position_));
    }
    const auto result = bytes_.subspan(static_cast<size_t>(position_), static_cast<size_t>(count));
    position_ += count;
    return result;
}

std::string Cursor::string64(size_t max_length) {
    const auto n = integer<uint64_t>();
    require(n <= max_length, ErrorCode::resource_limit, "Binary string exceeds limit");
    const auto bytes = take(n);
    std::string s(reinterpret_cast<const char*>(bytes.data()), bytes.size());
    require(json::valid_utf8(s), ErrorCode::invalid_format, "Invalid UTF-8 in binary string");
    return s;
}
} // namespace engine
