#pragma once
#include <atomic>

namespace engine::cli {
// Only the image command installs a SIGINT handler. The worker must observe it
// even when the command is blocked in next() after the final progress event.
static_assert(std::atomic<bool>::is_always_lock_free);
inline std::atomic<bool> image_interrupted{false};
} // namespace engine::cli
