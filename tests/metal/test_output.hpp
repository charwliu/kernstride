#pragma once
#include <array>
#include <bit>
#include <cerrno>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <fcntl.h>
#include <filesystem>
#include <format>
#include <fstream>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <unistd.h>
#include <vector>

namespace test_output {
namespace fs = std::filesystem;
/** @brief 独占完整写入，保留write首错及close次错。 @param path 新文件。 @param bytes 完整数据。 */
inline void save(const fs::path& path, std::span<const std::byte> bytes) {
    const int fd = ::open(path.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW | O_CLOEXEC, 0600);
    if (fd < 0) {
        throw std::system_error(errno, std::generic_category(), "create checkpoint");
    }
    size_t done = 0;
    while (done < bytes.size()) {
        const auto n = ::write(fd, bytes.data() + done, bytes.size() - done);
        if (n < 0 && errno == EINTR) {
            continue;
        }
        if (n <= 0) {
            const int error = n < 0 ? errno : EIO;
            const int closed = ::close(fd) == 0 ? 0 : errno;
            throw std::system_error(
                error, std::generic_category(), std::format("write checkpoint; close_errno={}", closed));
        }
        done += size_t(n);
    }
    if (::close(fd) != 0) {
        throw std::system_error(errno, std::generic_category(), "close checkpoint");
    }
}
/** @brief 写文本原件。 @param path 新文件。 @param text 完整UTF8。 */
inline void text(const fs::path& path, std::string_view text) {
    save(path, std::as_bytes(std::span(text.data(), text.size())));
}
} // namespace test_output
