#pragma once
#include <array>
#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <vector>
namespace engine::gpu {
struct VisionInput {
    std::string file;
    unsigned h, w;
};
class PatchEncoder {
    struct Impl;
    std::unique_ptr<Impl> impl;

public:
    explicit PatchEncoder(uint64_t limit = UINT64_MAX, int lock = -1);
    struct DeviceLimit {};
    ~PatchEncoder();
    void* device() const;
    std::array<unsigned, 4> statistics(void* texture);
    void encode(const VisionInput&, void* first, void* second);
};
class VisionEncoder {
    struct Impl;
    std::unique_ptr<Impl> impl;

public:
    explicit VisionEncoder(const std::string& directory);
    ~VisionEncoder();
    std::vector<std::vector<float>> encode(std::span<const VisionInput> inputs);
};
} // namespace engine::gpu
