#pragma once
#include <functional>
#include <memory>
#include "kernstride/image.hpp"
namespace engine::image {
inline constexpr unsigned max_latent_tokens = 16384;
struct Result {
    std::filesystem::path png, manifest;
    unsigned width, height;
    bool rgba;
};
struct Callbacks {
    std::function<bool()> cancelled;
    std::function<void(unsigned, unsigned)> progress;
    std::function<void()> begin_publish;
};
using Verify = std::function<void(const std::function<void()>&)>;
struct Plan {
    unsigned tokens;
    uint64_t bytes;
    std::function<Result(Callbacks)> execute;
    Verify verify;
    unsigned steps, latent_tokens, references;
};
struct Model {
    std::string identity;
    bool quantized;
    std::function<Plan(kernstride::ImageEditingRequest, bool, const std::function<void()>&)> prepare;
};
Model open(const std::filesystem::path&, std::string, Verify, double);
} // namespace engine::image
