// Run on Apple Silicon. This checks packing math independently of Metal.
#include "../../src/metal/qwen/speech_int8.hpp"
#include <array>
#include <bit>
#include <cassert>

int main() {
    std::array<uint16_t, 3 * 128> bf{};
    for (int i = 0; i < 256; ++i) {
        float value = (i % 128 - 65) * (i < 128 ? 0.125f : 13.f);
        bf[i] = std::bit_cast<uint32_t>(value) >> 16;
    }
    std::array<int8_t, 384> q{};
    std::array<float, 3> scale{};
    auto bytes = std::as_bytes(std::span(bf));
    engine::gpu::pack_speech_int8(bytes, q.data(), scale.data());
    for (unsigned i = 0; i < bf.size(); ++i) {
        float original = std::bit_cast<float>(uint32_t(bf[i]) << 16);
        assert(std::abs(original - q[i] * scale[i / 128]) <= scale[i / 128] * 0.5001f);
    }
    assert(scale[0] < scale[1] && scale[2] == 1.f);
    auto rejects = [&](std::span<const std::byte> data) {
        try {
            engine::gpu::pack_speech_int8(data, q.data(), scale.data());
            return false;
        } catch (const std::runtime_error&) {
            return true;
        }
    };
    assert(rejects(bytes.subspan(1)));
    bf[3] = 0x7fc0;
    assert(rejects(bytes));
}
