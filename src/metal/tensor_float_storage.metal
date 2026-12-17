/** @file @brief F32/F16/BF16 存储到 F32 原始位的设备端特化。 */

uint half_expand_bits(uint h);

enum class TensorFloatStorage : uint {
    f32,
    f16,
    bf16
};

template <TensorFloatStorage Storage>
struct TensorFloat;

template <>
struct TensorFloat<TensorFloatStorage::f32> {
    using Word = uint;
    static constexpr Word exponent_mask() {
        return 0x7f800000u;
    }
    static uint bits(uint value) {
        return value;
    }
};

template <>
struct TensorFloat<TensorFloatStorage::f16> {
    using Word = ushort;
    static constexpr Word exponent_mask() {
        return 0x7c00u;
    }
    static uint bits(ushort value) {
        const uint h = value;
        if ((h & 0x7c00u) == 0x7c00u) {
            return ((h & 0x8000u) << 16) | 0x7f800000u | ((h & 0x03ffu) << 13);
        }
        return half_expand_bits(h);
    }
};

template <>
struct TensorFloat<TensorFloatStorage::bf16> {
    using Word = ushort;
    static constexpr Word exponent_mask() {
        return 0x7f80u;
    }
    static uint bits(ushort value) {
        return uint(value) << 16;
    }
};

using TensorF32 = TensorFloat<TensorFloatStorage::f32>;
using TensorF16 = TensorFloat<TensorFloatStorage::f16>;
using TensorBF16 = TensorFloat<TensorFloatStorage::bf16>;

template <typename Format>
inline uint tensor_float_load(const device uchar* data, ulong index) {
    return Format::bits(reinterpret_cast<const device typename Format::Word*>(data)[index]);
}
