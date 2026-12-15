#pragma once
#include <filesystem>
#include <functional>
#include <span>
namespace engine::gpu {
void speech(const std::filesystem::path&, const std::string&, unsigned, unsigned, std::span<const float>,
            const std::string&, const std::function<void(std::span<const float>)>&);
}
