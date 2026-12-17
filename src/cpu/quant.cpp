/**
 * @file
 * @brief 按小端位模式还原浮点数与 GGML 量化块的标量实现。
 */
#include "kernstride/quant.hpp"
#include <bit>
#include <cmath>
#include <limits>
namespace engine::cpu {
namespace {

    /**
     * @brief 将已校验块中的单个存储字节扩展为无符号整数。
     * @param s 完整块的字节视图。
     * @param i 块内字节索引，由调用方保证范围合法。
     * @return 对应的无符号字节值。
     */
    unsigned byte(std::span<const std::byte> s, size_t i) {
        return std::to_integer<unsigned>(s[i]);
    }

    /**
     * @brief 从不要求地址对齐的字节视图读取小端 16 位编码。
     * @param s 已校验长度的块视图。
     * @param i 起始字节偏移，调用方保证至少还剩 2 字节。
     * @return 小端解码的 16 位无符号值。
     */
    uint16_t u16(std::span<const std::byte> s, size_t i) {
        return static_cast<uint16_t>(byte(s, i) | (byte(s, i + 1) << 8));
    }

    /**
     * @brief 从字节视图读取小端 F32 位模式，避免未对齐浮点访问。
     * @param s 已校验长度的块视图。
     * @param i 起始字节偏移，调用方保证至少还剩 4 字节。
     * @return 按位还原的 F32。
     */
    float f32(std::span<const std::byte> s, size_t i) {
        return std::bit_cast<float>(byte(s, i) | (byte(s, i + 1) << 8) | (byte(s, i + 2) << 16) |
                                    (byte(s, i + 3) << 24));
    }

    /**
     * @brief 解码一个完整存储块，按 GGML 定义还原块内元素顺序。
     * @param type 已支持的浮点或 GGML 量化类型。
     * @param b 精确的单块原始数据。
     * @param[out] out 恰好容纳该块全部元素的输出视图。
     * @pre 输入和输出的块大小已经由 decode() 验证。
     */
    void block(DType type, std::span<const std::byte> b, std::span<float> out) {
        if (type == DType::f32) {
            out[0] = f32(b, 0);
            return;
        }
        if (type == DType::f16) {
            out[0] = f16_to_f32(u16(b, 0));
            return;
        }
        if (type == DType::bf16) {
            out[0] = bf16_to_f32(u16(b, 0));
            return;
        }
        if (type == DType::q8_0) {
            const float d = f16_to_f32(u16(b, 0));
            for (size_t i = 0; i < 32; ++i) {
                out[i] = d * static_cast<float>(std::bit_cast<int8_t>(static_cast<uint8_t>(byte(b, 2 + i))));
            }
            return;
        }
        if (type == DType::q5_0) {
            const float d = f16_to_f32(u16(b, 0));
            for (size_t i = 0; i < 32; ++i) {
                const unsigned low = (byte(b, 6 + i % 16) >> (i < 16 ? 0 : 4)) & 15;
                const unsigned high = (byte(b, 2 + i / 8) >> (i % 8)) & 1;
                out[i] = d * static_cast<float>(static_cast<int>(low | (high << 4)) - 16);
            }
            return;
        }
        if (type == DType::q4_k || type == DType::q5_k) {
            const float d = f16_to_f32(u16(b, 0)), dm = f16_to_f32(u16(b, 2));
            const auto scale_min = [&](size_t j) {
                if (j < 4) {
                    return std::pair{byte(b, 4 + j) & 63, byte(b, 8 + j) & 63};
                }
                return std::pair{(byte(b, 8 + j) & 15) | ((byte(b, j) >> 6) << 4),
                                 (byte(b, 8 + j) >> 4) | ((byte(b, 4 + j) >> 6) << 4)};
            };
            const size_t qs = type == DType::q4_k ? 16 : 48;
            for (size_t group = 0; group < 4; ++group) {
                const auto [s1, m1] = scale_min(2 * group);
                const auto [s2, m2] = scale_min(2 * group + 1);
                const float d1 = d * static_cast<float>(s1), d2 = d * static_cast<float>(s2),
                            min1 = dm * static_cast<float>(m1), min2 = dm * static_cast<float>(m2);
                for (size_t j = 0; j < 32; ++j) {
                    const unsigned q = byte(b, qs + 32 * group + j);
                    const unsigned high = type == DType::q5_k ? byte(b, 16 + j) : 0;
                    const unsigned low_q = (q & 15) | (((high >> (2 * group)) & 1) << 4);
                    const unsigned high_q = (q >> 4) | (((high >> (2 * group + 1)) & 1) << 4);
                    out[64 * group + j] = d1 * static_cast<float>(low_q) - min1;
                    out[64 * group + j + 32] = d2 * static_cast<float>(high_q) - min2;
                }
            }
            return;
        }
        if (type == DType::q6_k) {
            const float d = f16_to_f32(u16(b, 208));
            for (size_t half = 0; half < 2; ++half) {
                for (size_t j = 0; j < 32; ++j) {
                    const unsigned lo1 = byte(b, 64 * half + j), lo2 = byte(b, 64 * half + j + 32),
                                   hi = byte(b, 128 + 32 * half + j);
                    const int codes[4] = {static_cast<int>((lo1 & 15) | ((hi & 3) << 4)) - 32,
                                          static_cast<int>((lo2 & 15) | (((hi >> 2) & 3) << 4)) - 32,
                                          static_cast<int>((lo1 >> 4) | (((hi >> 4) & 3) << 4)) - 32,
                                          static_cast<int>((lo2 >> 4) | (((hi >> 6) & 3) << 4)) - 32};
                    for (size_t quarter = 0; quarter < 4; ++quarter) {
                        const auto scale =
                            std::bit_cast<int8_t>(static_cast<uint8_t>(byte(b, 192 + half * 8 + quarter * 2 + j / 16)));
                        out[half * 128 + quarter * 32 + j] =
                            d * static_cast<float>(scale) * static_cast<float>(codes[quarter]);
                    }
                }
            }
            return;
        }
        fail(ErrorCode::unsupported, "Packed integer tensors are not standalone numeric matrices");
    }
} // namespace
float f16_to_f32(uint16_t h) noexcept {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000) << 16;
    const uint32_t e = (h >> 10) & 31;
    uint32_t m = h & 1023;
    if (e == 0) {
        if (m == 0) {
            return std::bit_cast<float>(sign);
        }
        int exponent = -14;
        while ((m & 1024) == 0) {
            m <<= 1;
            --exponent;
        }
        return std::bit_cast<float>(sign | (static_cast<uint32_t>(exponent + 127) << 23) | ((m & 1023) << 13));
    }
    if (e == 31) {
        return std::bit_cast<float>(sign | 0x7f800000 | (m << 13));
    }
    return std::bit_cast<float>(sign | ((e + 112) << 23) | (m << 13));
}
uint16_t f32_to_f16(float value) noexcept {
    const uint32_t bits = std::bit_cast<uint32_t>(value);
    const uint16_t sign = uint16_t((bits >> 16) & 0x8000);
    const uint32_t exponent = (bits >> 23) & 255, mantissa = bits & 0x7fffff;
    if (exponent == 255) {
        return sign | 0x7c00 | (mantissa ? uint16_t((mantissa >> 13) | 0x200) : 0);
    }
    const int e = int(exponent) - 127;
    if (e > 15) {
        return sign | 0x7c00;
    }
    if (e < -25) {
        return sign;
    }
    const auto rounded = [](uint32_t n, unsigned shift) {
        const uint32_t truncated = n >> shift;
        const uint32_t tail = n & ((uint32_t(1) << shift) - 1);
        const uint32_t half = uint32_t(1) << (shift - 1);
        return truncated + uint32_t(tail > half || (tail == half && (truncated & 1)));
    };
    if (e < -14) {
        return sign | uint16_t(rounded(mantissa | 0x800000, unsigned(-e - 1)));
    }
    return sign | uint16_t(((e + 15) << 10) + rounded(mantissa, 13));
}
float bf16_to_f32(uint16_t bits) noexcept {
    return std::bit_cast<float>(static_cast<uint32_t>(bits) << 16);
}
uint16_t f32_to_bf16(float value) noexcept {
    const auto bits = std::bit_cast<uint32_t>(value);
    if ((bits & 0x7fffffff) > 0x7f800000) {
        return static_cast<uint16_t>((bits >> 16) | 0x40); // 保留 NaN 类别并设置静默位
    }
    return static_cast<uint16_t>((bits + 0x7fff + ((bits >> 16) & 1)) >> 16);
}

float mxfp8_to_f32(uint8_t code, uint8_t scale) noexcept {
    if (scale == 255) {
        return std::numeric_limits<float>::quiet_NaN();
    }
    const unsigned exponent = (code >> 3) & 15, mantissa = code & 7;
    const float value = exponent == 0 ? std::ldexp(static_cast<float>(mantissa), -9)
                                      : std::ldexp(static_cast<float>(8 + mantissa), static_cast<int>(exponent) - 10);
    return std::ldexp((code & 128) ? -value : value, static_cast<int>(scale) - 127);
}

Result<void> decode(DType type, std::span<const std::byte> input, std::span<float> output) {
    auto result = attempt([&] {
        require(type != DType::u32 && type != DType::u8 && type != DType::i64,
                ErrorCode::unsupported,
                "Packed storage needs a typed quantization view");
        const auto info = type_info(type);
        require(
            output.size() % info.block_elements == 0, ErrorCode::invalid_argument, "Decode output not block aligned");
        const auto count = output.size() / info.block_elements;
        require(checked_mul(count, info.block_bytes) == input.size(), ErrorCode::bounds, "Decode input size mismatch");
        for (size_t i = 0; i < count; ++i) {
            block(type,
                  input.subspan(i * info.block_bytes, info.block_bytes),
                  output.subspan(i * info.block_elements, info.block_elements));
        }
        return true;
    });
    if (!result) {
        return std::unexpected(std::move(result).error());
    }
    return {};
}
Result<void>
decode_mxfp8(std::span<const std::byte> packed, std::span<const std::byte> scales, std::span<float> output) {
    auto result = attempt([&] {
        require(output.size() % 32 == 0 && packed.size() == output.size() && scales.size() == output.size() / 32,
                ErrorCode::bounds,
                "MXFP8 payload/scale/output shape mismatch");
        for (size_t i = 0; i < output.size(); ++i) {
            output[i] = mxfp8_to_f32(static_cast<uint8_t>(byte(packed, i)), static_cast<uint8_t>(byte(scales, i / 32)));
        }
        return true;
    });
    if (!result) {
        return std::unexpected(std::move(result).error());
    }
    return {};
}
Result<void> decode_affine_row(const Tensor& weight, uint64_t row, std::span<float> output) {
    const auto result = attempt([&] {
        require(weight.affine && weight.dtype == DType::u32 && !output.empty(),
                ErrorCode::invalid_argument,
                "Invalid affine weight row");
        const auto& affine = *weight.affine;
        const auto bits = affine.bits, group = affine.group_size;
        const auto columns = output.size();
        require((bits == 4 || bits == 5 || bits == 6 || bits == 8) && (group == 32 || group == 64 || group == 128) &&
                    columns % group == 0 && weight.shape.size() >= 2 && weight.shape[0] == columns,
                ErrorCode::invalid_argument,
                "Invalid affine weight layout");
        const auto stride = checked_mul(columns, bits) / 8;
        require(row < weight.bytes / stride, ErrorCode::bounds, "Affine weight row index");
        const auto codes = weight.owner->slice(checked_add(weight.offset, checked_mul(row, stride)), stride);
        const auto groups = columns / group;
        const auto coefficient = [&](const Tensor& source, uint64_t i) {
            const auto bytes = type_info(source.dtype).block_bytes;
            const auto relative = checked_mul(checked_add(checked_mul(row, groups), i), bytes);
            require(checked_add(relative, bytes) <= source.bytes, ErrorCode::bounds, "Affine coefficient index");
            const auto data = source.owner->slice(checked_add(source.offset, relative), bytes);
            if (source.dtype == DType::bf16) {
                return bf16_to_f32(u16(data, 0));
            }
            if (source.dtype == DType::f16) {
                return f16_to_f32(u16(data, 0));
            }
            require(source.dtype == DType::f32, ErrorCode::invalid_argument, "Invalid affine coefficient type");
            return f32(data, 0);
        };
        for (size_t i = 0; i < groups; ++i) {
            const float scale = coefficient(affine.scales, i), bias = coefficient(affine.biases, i);
            for (size_t j = i * group; j < (i + 1) * group; ++j) {
                const size_t bit = j * bits, offset = bit / 8;
                unsigned packed = byte(codes, offset);
                if (bit % 8 + bits > 8) {
                    packed |= byte(codes, offset + 1) << 8;
                }
                const auto code = (packed >> (bit % 8)) & ((1u << bits) - 1);
                output[j] = std::fma(static_cast<float>(code), scale, bias);
            }
        }
        return true;
    });
    if (!result) {
        return std::unexpected(result.error());
    }
    return {};
}

} // namespace engine::cpu
