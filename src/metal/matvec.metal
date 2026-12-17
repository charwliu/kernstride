/** @file
 * @brief 自有MSL4投影：64路FMA/2048面板及严格IEEE的ARM16路归约。 */
#include <metal_stdlib>
using namespace metal;
#if __METAL_VERSION__ != 400
#error Requires MSL4.0
#endif
#pragma clang fp contract(off)
#include "embedding.metal"

/** @brief 与主机一致的32字节参数。 */
struct MatvecParams {
    uint rows;        ///< 本次输出行数。
    uint columns;     ///< 行内元素数。
    uint first_row;   ///< 权重首行。
    uint blocked;     ///< 是否采用2048项面板。
    uint storage;     ///< 零为F32，一为BF16，二为F16（静态精度特化）。
    uint reserved[3]; ///< 固定零。
};
/** @brief 从连续小端F32/BF16权重读取一个元素。 @param data 原始权重。 @param index 元素索引。
 * @param storage 格式。 @return F32值。 */
float matrix_value(const device uchar* data, ulong index, uint storage) {
    return storage == 0 ? reinterpret_cast<const device float*>(data)[index]
                        : as_type<float>(uint(reinterpret_cast<const device ushort*>(data)[index]) << 16);
}

/** @brief CPU/GPU共享的packed量化核参数，共32字节。 */
struct QuantizedParams {
    uint rows;        ///< 输出行数。
    uint blocks;      ///< 每行块数。
    uint first_row;   ///< 首个权重行。
    uint type;        ///< 零Q8_0、一Q4_K、二Q5_K、三Q6_K。
    uint reserved[4]; ///< 固定零。
};
/** @brief 与主机34字节布局一致的临时Q8_0激活块。 */
struct Activation8 {
    ushort scale;   ///< F16尺度原始位。
    char codes[32]; ///< 有符号激活码。
};
/** @brief 与主机292字节布局一致的临时Q8_K激活块。 */
struct ActivationK {
    float scale;     ///< 带符号F32尺度。
    char codes[256]; ///< 有符号激活码。
    short sums[16];  ///< 每16项的整数和。
};
static_assert(sizeof(Activation8) == 34 && sizeof(ActivationK) == 292, "Temporary activation ABI");
#include "activation_quant.metal"
#include "rms_norm.metal"

// RMS证书依赖前面定义的整数运算。
#include "rms_certified.metal"

#include "tensor_float_storage.metal"

// 半区RoPE复用前面定义的整数IEEE运算；单独包含组保持依赖顺序。
#include "rotary.metal"

// 融合乘加依赖RMS的整数舍入助手；保留独立包含组，避免排序破坏依赖。
#include "fma.metal"

// 注意力复用严格FMA；保持包含顺序。
#include "attention.metal"
#include "conv.metal"
#include "delta.metal"
#include "gdn_gates.metal"
#include "gdn_norm.metal"
#include "head_norm.metal"
#include "reference_math.metal"

// F16单次舍入依赖上方软件F64；独立分组阻止格式化改变包含顺序。
#include "half_fma.metal"

// 点积使用上方单次舍入F16，保持包含依赖顺序。
#include "half_dot.metal"

// 完整F16注意力依赖上方F16及参考向量exp算术。
#include "f16_attention.metal"
#include "tensor_attention.metal"

#include "routing.metal"
#include "silu.metal"

// 词表贪心选择复用上方有限性和有符号F32位比较，保留依赖顺序。
#include "argmax.metal"

// BF16阶段回写独立于F16注意力，不混用half转换。
#include "bf16.metal"
#include "tensor_precision.metal"

// 逐项内核复用 RMS 算术和 BF16 写回。
#include "pointwise.metal"

// MXFP8投影收尾复用原BF16回写，点积FMA和归约顺序保持原样。
#include "mxfp8.metal"

// 分组 RMSNorm 依赖软件 F64 和 BF16 回写。
#include "bf16_grouped_rms.metal"

// Eager BF16 RoPE 复用归一化的回写辅助函数。
#include "bf16_eager_rope.metal"

// Qwen全量排序独立成组，专用路由在其后包含。
#include "tensor_argsort.metal"

// 依赖上方RoutingParams、参考指数及全量排序，保持包含顺序。
#include "tensor_moe_dispatch.metal"
#include "tensor_routing.metal"
/** @brief 读取小端F16位，不进行可能清零半精度非正规数的half运算。 @param p 两字节存储。 @return 原始位。 */
uint half_bits(const device uchar* p) {
    return uint(p[0]) | (uint(p[1]) << 8);
}
/** @brief 用整数构造F32，精确展开包括非正规数在内的有限F16。 @param bits 原始位。 @return F32值。 */
float half_value(uint bits) {
    uint sign = (bits & 0x8000u) << 16;
    uint exponent = (bits >> 10) & 31u;
    uint fraction = bits & 1023u;
    if (exponent == 0) {
        if (fraction == 0) {
            return as_type<float>(sign);
        }
        uint shift = clz(fraction) - 21;
        return as_type<float>(sign | ((113u - shift) << 23) | (((fraction << shift) & 1023u) << 13));
    }
    return as_type<float>(sign | ((exponent + 112u) << 23) | (fraction << 13));
}
// Q8_0嵌入复用上方F16位解码与整数IEEE乘法，保持包含顺序。
#include "embedding_q8.metal"

/** @brief 精确合并64线程的有界I32值；额外同步保护下一轮覆盖。 @param scratch 共享数组。
 * @param value 本线程值。 @param lane 线程索引。 @return 全组整数和。 */
int integer_sum(threadgroup int* scratch, int value, uint lane) {
    scratch[lane] = value;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = 32; stride > 0; stride /= 2) {
        if (lane < stride) {
            scratch[lane] += scratch[lane + stride];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    int result = scratch[0];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return result;
}
/** @brief 解码Q4_K/Q5_K分组尺度/偏置。 @param b 块。 @param g 32项分组。 @return 整数尺度、偏置。 */
int2 quantized_scale_min(const device uchar* b, uint g) {
    if (g < 4) {
        return int2(b[4 + g] & 63, b[8 + g] & 63);
    }
    return int2((b[8 + g] & 15) | ((b[g] >> 6) << 4), (b[8 + g] >> 4) | ((b[4 + g] >> 6) << 4));
}
/** @brief packed投影共享的整数IEEE实现，保留Q8/Q4/Q5的块FMA及Q6乘后加。
 * @param weights packed权重。 @param activation Q8激活块。 @param output F32原始位。
 * @param status 数值错误。 @param p 投影范围。 @param row 逻辑输出行。 @param lane 组内线程。
 * @param partials 64项线程组整数归约区。 @param first_row 已校验的实际权重首行。 */
void packed_ieee_row(const device uchar* weights, const device uchar* activation, device uint* output,
                     device atomic_uint* status, constant QuantizedParams& p, uint row, uint lane,
                     threadgroup int* partials, uint first_row) {
    if (row >= p.rows) {
        return;
    }
    uint stride = p.type == 0 ? 34 : (p.type == 1 ? 144 : (p.type == 2 ? 176 : 210));
    ulong base = ulong(first_row + row) * p.blocks * stride;
    uint result = 0;
    bool valid = true;
    for (uint block = 0; block < p.blocks; ++block) {
        const device uchar* b = weights + base + ulong(block) * stride;
        if (p.type == 0) {
            const device Activation8& a = reinterpret_cast<const device Activation8*>(activation)[block];
            int value = lane < 32 ? int(as_type<char>(b[2 + lane])) * int(a.codes[lane]) : 0;
            int sum = integer_sum(partials, value, lane);
            if (lane == 0) {
                const uint scale =
                    rms_multiply(as_type<uint>(half_value(half_bits(b))), as_type<uint>(half_value(a.scale)), valid);
                result = attention_fma(as_type<uint>(float(sum)), scale, result, valid);
            }
        } else {
            const device ActivationK& a = reinterpret_cast<const device ActivationK*>(activation)[block];
            if (p.type == 3) {
                int value = 0;
                for (uint part = 0; part < 4; ++part) {
                    uint k = lane + part * 64, h = k / 128, q = (k % 128) / 32, j = k % 32;
                    uint lo = b[h * 64 + (q % 2) * 32 + j], hi = b[128 + h * 32 + j];
                    int code = int(((lo >> (q / 2 * 4)) & 15) | (((hi >> (q * 2)) & 3) << 4)) - 32;
                    value += code * int(as_type<char>(b[192 + k / 16])) * int(a.codes[k]);
                }
                int sum = integer_sum(partials, value, lane);
                if (lane == 0) {
                    const uint scale =
                        rms_multiply(as_type<uint>(half_value(half_bits(b + 208))), as_type<uint>(a.scale), valid);
                    const uint product = rms_multiply(scale, as_type<uint>(float(sum)), valid);
                    result = attention_add(result, product, valid);
                }
            } else {
                for (uint pair = 0; pair < 4; ++pair) {
                    uint g = pair * 2 + lane / 32, j = lane % 32;
                    uint offset = p.type == 1 ? 16 : 48;
                    uint code = (b[offset + (g / 2) * 32 + j] >> (g % 2 * 4)) & 15;
                    if (p.type == 2) {
                        code |= ((b[16 + j] >> g) & 1) << 4;
                    }
                    int value = int(code) * quantized_scale_min(b, g).x * int(a.codes[g * 32 + j]);
                    int sum = integer_sum(partials, value, lane);
                    if (lane == 0) {
                        const uint scale =
                            rms_multiply(as_type<uint>(half_value(half_bits(b))), as_type<uint>(a.scale), valid);
                        result = attention_fma(scale, as_type<uint>(float(sum)), result, valid);
                    }
                }
                if (lane == 0) {
                    int minimum = 0;
                    for (uint g = 0; g < 8; ++g) {
                        minimum += quantized_scale_min(b, g).y * (int(a.sums[2 * g]) + int(a.sums[2 * g + 1]));
                    }
                    const uint scale =
                        rms_multiply(as_type<uint>(half_value(half_bits(b + 2))), as_type<uint>(a.scale), valid);
                    result = attention_fma(scale ^ 0x80000000u, as_type<uint>(float(minimum)), result, valid);
                }
            }
        }
    }
    if (lane == 0) {
        output[row] = result;
        if (!valid || !rms_finite(result)) {
            atomic_fetch_or_explicit(status, 1u, memory_order_relaxed);
        }
    }
}
/** @brief 展开量化块中的 F16 尺度。通用张量入口同时检查外部输入的非有限位。 */
template <uint Format>
inline uint packed_scale_bits(uint bits) {
    if constexpr (Format == 4) {
        return as_type<uint>(half_value(bits));
    }
    return TensorF16::bits(ushort(bits));
}

/** @brief 单SIMD组的精确整数归约；块FMA、Q6乘后加及minimum顺序保持原实现。
 * @details Q6每项绝对值不超过32*128*128，256项和小于2^28；
 * Q4/Q5合并64项的绝对值和小于2^25，Q8小于2^20，所有整数重排均无溢出。
 * @param weights packed权重。 @param activation Q8激活块。 @param output F32原始位。
 * @param status 原数值错误位。 @param p 原投影范围。 @param row 输出行。
 * @param lane 单32路SIMD内编号。 @param first_row 已校验权重首行。
 */
template <uint Format = 4>
void packed_simd32_ieee_row(const device uchar* weights, const device uchar* activation, device uint* output,
                            device atomic_uint* status, constant QuantizedParams& p, uint row, uint lane,
                            uint first_row) {
    if (row >= p.rows) {
        return;
    }
    static_assert(Format <= 4, "Packed weight format");
    const uint type = Format == 4 ? p.type : Format;
    uint stride = type == 0 ? 34 : (type == 1 ? 144 : (type == 2 ? 176 : 210));
    ulong base = ulong(first_row + row) * p.blocks * stride;
    uint result = 0;
    bool valid = true;
    for (uint block = 0; block < p.blocks; ++block) {
        const device uchar* b = weights + base + ulong(block) * stride;
        if (type == 0) {
            const device Activation8& a = reinterpret_cast<const device Activation8*>(activation)[block];
            int value = int(as_type<char>(b[2 + lane])) * int(a.codes[lane]);
            int sum = simd_sum(value);
            if (lane == 0) {
                const uint scale =
                    rms_multiply(packed_scale_bits<Format>(half_bits(b)), packed_scale_bits<Format>(a.scale), valid);
                result = attention_fma(as_type<uint>(float(sum)), scale, result, valid);
            }
        } else {
            const device ActivationK& a = reinterpret_cast<const device ActivationK*>(activation)[block];
            if (type == 3) {
                int value = 0;
                for (uint part = 0; part < 8; ++part) {
                    uint k = lane + part * 32, h = k / 128, q = (k % 128) / 32, j = k % 32;
                    uint lo = b[h * 64 + (q % 2) * 32 + j], hi = b[128 + h * 32 + j];
                    int code = int(((lo >> (q / 2 * 4)) & 15) | (((hi >> (q * 2)) & 3) << 4)) - 32;
                    value += code * int(as_type<char>(b[192 + k / 16])) * int(a.codes[k]);
                }
                int sum = simd_sum(value);
                if (lane == 0) {
                    const uint scale =
                        rms_multiply(packed_scale_bits<Format>(half_bits(b + 208)), as_type<uint>(a.scale), valid);
                    const uint product = rms_multiply(scale, as_type<uint>(float(sum)), valid);
                    result = attention_add(result, product, valid);
                }
            } else {
                for (uint pair = 0; pair < 4; ++pair) {
                    int value = 0;
                    // 仅重排有界整数项；两组原64项之和保持精确，不重排块间浮点累计。
                    for (uint half_group = 0; half_group < 2; ++half_group) {
                        uint g = pair * 2 + half_group, j = lane;
                        uint offset = type == 1 ? 16 : 48;
                        uint code = (b[offset + pair * 32 + j] >> (half_group * 4)) & 15;
                        if (type == 2) {
                            code |= ((b[16 + j] >> g) & 1) << 4;
                        }
                        value += int(code) * quantized_scale_min(b, g).x * int(a.codes[g * 32 + j]);
                    }
                    int sum = simd_sum(value);
                    if (lane == 0) {
                        const uint scale =
                            rms_multiply(packed_scale_bits<Format>(half_bits(b)), as_type<uint>(a.scale), valid);
                        result = attention_fma(scale, as_type<uint>(float(sum)), result, valid);
                    }
                }
                if (lane == 0) {
                    int minimum = 0;
                    for (uint g = 0; g < 8; ++g) {
                        minimum += quantized_scale_min(b, g).y * (int(a.sums[2 * g]) + int(a.sums[2 * g + 1]));
                    }
                    const uint scale =
                        rms_multiply(packed_scale_bits<Format>(half_bits(b + 2)), as_type<uint>(a.scale), valid);
                    result = attention_fma(scale ^ 0x80000000u, as_type<uint>(float(minimum)), result, valid);
                }
            }
        }
    }
    if (lane == 0) {
        output[row] = result;
        if (!valid || !rms_finite(result)) {
            atomic_fetch_or_explicit(status, 1u, memory_order_relaxed);
        }
    }
}
/** @brief 可选单SIMD packed入口；只接受一个32线程的线程组，旧ABI入口不变。
 * @param weights 权重。 @param activation 激活。 @param output F32原始位。
 * @param status 原错误位。 @param p 参数。 @param group 输出行组。
 * @param lane 组内编号。 @param width 实际SIMD宽度。 @param size 实际线程组尺寸。
 */
kernel void engine_quantized_packed_simd32_ieee_msl400_v1(
    const device uchar* weights [[buffer(0)]], const device uchar* activation [[buffer(1)]],
    device uint* output [[buffer(2)]], device atomic_uint* status [[buffer(3)]],
    constant QuantizedParams& p [[buffer(4)]], uint3 group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]], uint width [[threads_per_simdgroup]],
    uint3 size [[threads_per_threadgroup]]) {
    if (width != 32 || size.x != 32 || size.y != 1 || size.z != 1) {
        if (lane == 0) {
            atomic_fetch_or_explicit(status, 1u, memory_order_relaxed);
        }
        return;
    }
    packed_simd32_ieee_row(weights, activation, output, status, p, group.x, lane, p.first_row);
}
/** @brief 兼容旧名称的packed入口，当前库复用修正后的整数IEEE算术。
 * @param weights 权重。 @param activation 激活。 @param output F32位。 @param status 错误标记。
 * @param p 参数。 @param group 输出行组。 @param lane 组内线程。 */
kernel void
engine_quantized_packed_msl400_v1(const device uchar* weights [[buffer(0)]],
                                  const device uchar* activation [[buffer(1)]], device uint* output [[buffer(2)]],
                                  device atomic_uint* status [[buffer(3)]], constant QuantizedParams& p [[buffer(4)]],
                                  uint3 group [[threadgroup_position_in_grid]],
                                  uint lane [[thread_index_in_threadgroup]]) {
    threadgroup int partials[64];
    packed_ieee_row(weights, activation, output, status, p, group.x, lane, partials, p.first_row);
}
/** @brief 显式声明整数IEEE尺度与累计的packed入口；新MoE要求此能力。
 * @param weights 权重。 @param activation 激活。 @param output F32位。 @param status 错误标记。
 * @param p 参数。 @param group 输出行组。 @param lane 组内线程。 */
kernel void
engine_quantized_packed_ieee_msl400_v2(const device uchar* weights [[buffer(0)]],
                                       const device uchar* activation [[buffer(1)]], device uint* output [[buffer(2)]],
                                       device atomic_uint* status [[buffer(3)]],
                                       constant QuantizedParams& p [[buffer(4)]],
                                       uint3 group [[threadgroup_position_in_grid]],
                                       uint lane [[thread_index_in_threadgroup]]) {
    threadgroup int partials[64];
    packed_ieee_row(weights, activation, output, status, p, group.x, lane, partials, p.first_row);
}
/** @brief 主机与MSL共同的48字节间接专家参数。 */
struct ExpertProjectionParams {
    QuantizedParams projection; ///< 原packed算术参数，rows为每专家输出行数。
    uint selected;              ///< 选中列表下标。
    uint count;                 ///< 列表长度。
    uint experts;               ///< 权重专家数。
    uint reserved;              ///< 固定零。
};
/** @brief 验证GPU产生的全部U32编号，禁止坏范围或重复编号进入后续投影。
 * @param ids 路由列表。 @param status 共享错误位。 @param counts 长度和专家总数。
 */
kernel void
engine_expert_indices_validate_msl400_v1(const device uint* ids [[buffer(0)]], device atomic_uint* status [[buffer(1)]],
                                         constant uint* counts [[buffer(2)]]) {
    if (atomic_load_explicit(status, memory_order_relaxed) != 0) {
        return;
    }
    if (counts[0] == 0 || counts[0] > counts[1] || counts[1] > 256) {
        atomic_fetch_or_explicit(status, 4u, memory_order_relaxed);
        return;
    }
    for (uint i = 0; i < counts[0]; ++i) {
        if (ids[i] >= counts[1]) {
            atomic_fetch_or_explicit(status, 4u, memory_order_relaxed);
            return;
        }
        for (uint j = 0; j < i; ++j) {
            if (ids[i] == ids[j]) {
                atomic_fetch_or_explicit(status, 4u, memory_order_relaxed);
                return;
            }
        }
    }
}
/** @brief 由设备U32编号选行，复用同一packed整数IEEE归约；坏ID先拒绝再寻址。
 * @param weights 全专家权重。 @param activation 原GPU量化激活。 @param output F32原始位。
 * @param status 错误位。 @param p 48字节参数。 @param ids 原设备路由。
 * @param group 输出行组。 @param lane 64线程组内编号。
 */
kernel void engine_quantized_expert_ieee_msl400_v1(
    const device uchar* weights [[buffer(0)]], const device uchar* activation [[buffer(1)]],
    device uint* output [[buffer(2)]], device atomic_uint* status [[buffer(3)]],
    constant ExpertProjectionParams& p [[buffer(4)]], const device uint* ids [[buffer(5)]],
    uint3 group [[threadgroup_position_in_grid]], uint lane [[thread_index_in_threadgroup]]) {
    if (p.selected >= p.count || p.count == 0 || p.count > p.experts || p.experts > 256 || p.projection.rows == 0) {
        if (lane == 0) {
            atomic_fetch_or_explicit(status, 4u, memory_order_relaxed);
        }
        return;
    }
    const uint id = ids[p.selected];
    const ulong first = ulong(id) * p.projection.rows;
    if (id >= p.experts || first + p.projection.rows > 0xfffffffful) {
        if (lane == 0) {
            atomic_fetch_or_explicit(status, 4u, memory_order_relaxed);
        }
        return;
    }
    threadgroup int partials[64];
    packed_ieee_row(weights, activation, output, status, p.projection, group.x, lane, partials, uint(first));
}
/** @brief gate/up波次的可选间接入口；共用量化/编号错误在任何激活及权重读取前拒绝。
 * @param weights 全专家权重。 @param activation 共用一次量化的激活。 @param output 独占F32出口。
 * @param status 本投影完整状态。 @param p 原48字节参数。 @param ids 设备编号。
 * @param common 先前激活量化/编号验证的原状态。 @param group 输出行组。 @param lane 64线程组内序号。 */
kernel void engine_quantized_expert_wave_ieee_msl400_v1(
    const device uchar* weights [[buffer(0)]], const device uchar* activation [[buffer(1)]],
    device uint* output [[buffer(2)]], device atomic_uint* status [[buffer(3)]],
    constant ExpertProjectionParams& p [[buffer(4)]], const device uint* ids [[buffer(5)]],
    const device atomic_uint* common [[buffer(6)]], uint3 group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]]) {
    const uint prior = atomic_load_explicit(common, memory_order_relaxed);
    if (prior != 0) {
        if (lane == 0) {
            atomic_fetch_or_explicit(status, prior, memory_order_relaxed);
        }
        return;
    }
    if (p.selected >= p.count || p.count == 0 || p.count > p.experts || p.experts > 256 || p.projection.rows == 0) {
        if (lane == 0) {
            atomic_fetch_or_explicit(status, 4u, memory_order_relaxed);
        }
        return;
    }
    const uint id = ids[p.selected];
    const ulong first = ulong(id) * p.projection.rows;
    if (id >= p.experts || first + p.projection.rows > 0xfffffffful) {
        if (lane == 0) {
            atomic_fetch_or_explicit(status, 4u, memory_order_relaxed);
        }
        return;
    }
    threadgroup int partials[64];
    packed_ieee_row(weights, activation, output, status, p.projection, group.x, lane, partials, uint(first));
}
#include "packed_native.metal"
#include "tensor_integer_projection.metal"
/** @brief 按原始位读取F32/BF16权重，不通过GPU浮点算术转换非正规数。
 * @param weights 权重存储。 @param index 元素号。 @param storage 零F32，一BF16。 @return F32原始位。 */
uint matvec16_weight(const device uchar* weights, ulong index, uint storage) {
    return storage == 0 ? tensor_float_load<TensorF32>(weights, index) : tensor_float_load<TensorBF16>(weights, index);
}

enum class DenseWeightStorage : uint {
    f32,
    bf16,
    f16,
    parameter
};

template <DenseWeightStorage Storage>
inline uint dense_weight_bits(const device uchar* weights, ulong index, uint storage) {
    if constexpr (Storage == DenseWeightStorage::f32) {
        return tensor_float_load<TensorF32>(weights, index);
    } else if constexpr (Storage == DenseWeightStorage::bf16) {
        // MLX Safetensors headers can leave the first BF16 at an odd byte address.
        return (uint(weights[2 * index]) << 16) | (uint(weights[2 * index + 1]) << 24);
    } else if constexpr (Storage == DenseWeightStorage::f16) {
        return tensor_float_load<TensorF16>(weights, index);
    } else {
        static_assert(Storage == DenseWeightStorage::parameter, "Unknown dense storage");
        return matvec16_weight(weights, index, storage);
    }
}
template <DenseWeightStorage Storage>
inline float dense_weight_value(const device uchar* weights, ulong index, uint storage) {
    if constexpr (Storage == DenseWeightStorage::parameter) {
        return matrix_value(weights, index, storage);
    } else {
        return as_type<float>(dense_weight_bits<Storage>(weights, index, storage));
    }
}

/** @brief 执行一个64路逻辑行，保持原面板、FMA和线程组归约顺序。
 * @param weights 权重。 @param input 输入。 @param output 出口。 @param status 数值状态。
 * @param p 逻辑行列与存储配置。 @param row 输出行。 @param lane 组内线程。
 * @param partials 64项共享归约区。 @param first_row 已校验的权重首行。 */
template <DenseWeightStorage Storage = DenseWeightStorage::parameter>
void matvec64_row(const device uchar* weights, const device float* input, device float* output,
                  device atomic_uint* status, constant MatvecParams& p, uint row, uint lane,
                  threadgroup float* partials, uint first_row) {
    if (row >= p.rows) {
        return;
    }
    ulong base = ulong(first_row + row) * p.columns;
    float result = 0;
    for (uint first = 0; first < p.columns;) {
        uint count = p.blocked ? min(2048u, p.columns - first) : p.columns - first;
        uint full = count - count % 64;
        float value = 0;
        for (uint i = lane; i < full; i += 64) {
            value = fma(dense_weight_value<Storage>(weights, base + first + i, p.storage), input[first + i], value);
        }
        partials[lane] = value;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint stride = 32; stride >= 4; stride /= 2) {
            if (lane < stride) {
                partials[lane] = partials[lane] + partials[lane + stride];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (lane == 0) {
            float sum = ((partials[0] + partials[1]) + partials[2]) + partials[3];
            for (uint i = full; i < count; ++i) {
                sum = fma(dense_weight_value<Storage>(weights, base + first + i, p.storage), input[first + i], sum);
            }
            result = result + sum;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        first += count;
    }
    if (lane == 0) {
        output[row] = result;
        if (!isfinite(result)) {
            atomic_fetch_or_explicit(status, 1u, memory_order_relaxed);
        }
    }
}
// Four tokens share each BF16 weight. A SIMD group owns one output row and
// carries both halves of the scalar kernel's 64 independent K accumulators.
kernel void
tensor_bf16_qkv_tile4_msl400_v1(const device uchar* weights [[buffer(0)]], const device float* input [[buffer(1)]],
                                device float* output [[buffer(2)]], device atomic_uint* status [[buffer(3)]],
                                constant MatvecParams& p [[buffer(4)]], constant uint& tokens [[buffer(5)]],
                                uint3 group [[threadgroup_position_in_grid]],
                                uint simd [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
                                uint width [[threads_per_simdgroup]], uint local [[thread_index_in_threadgroup]]) {
    threadgroup float partials[128];
    if (group.y * 4 >= tokens) {
        return;
    }
    if (width != 32) {
        // Two independent 64-lane reductions in each 128-thread group.
        for (uint t = group.y * 4; t < min(tokens, group.y * 4 + 4); ++t) {
            for (uint pair = 0; pair < 4; pair += 2) {
                matvec64_row<DenseWeightStorage::bf16>(weights,
                                                       input + t * 2048,
                                                       output + t * p.rows,
                                                       status,
                                                       p,
                                                       group.x * 4 + pair + local / 64,
                                                       local % 64,
                                                       partials + (local / 64) * 64,
                                                       0);
            }
        }
        return;
    }
    const uint row = group.x * 4 + simd, token = group.y * 4;
    const uint active = min(4u, tokens - token);
    const device float* x = input + token * 2048;
    float4 lo = 0, hi = 0;
    for (uint k = lane; k < 2048; k += 64) {
        uint index = row * 2048 + k;
        float a = dense_weight_value<DenseWeightStorage::bf16>(weights, index, 1);
        float b = dense_weight_value<DenseWeightStorage::bf16>(weights, index + 32, 1);
        for (uint t = 0; t < active; ++t) {
            uint offset = t * 2048 + k;
            lo[t] = fma(a, x[offset], lo[t]);
            hi[t] = fma(b, x[offset + 32], hi[t]);
        }
    }
    float4 sum = lo + hi;
    for (uint stride = 16; stride >= 4; stride /= 2) {
        sum += simd_shuffle_down(sum, stride);
    }
    float4 result = ((sum + simd_broadcast(sum, 1)) + simd_broadcast(sum, 2)) + simd_broadcast(sum, 3);
    if (lane == 0) {
        for (uint t = 0; t < active; ++t) {
            float y = 0.f + result[t];
            output[(token + t) * p.rows + row] = y;
            if (!isfinite(y)) {
                atomic_fetch_or_explicit(status, 1u, memory_order_relaxed);
            }
        }
    }
}

// A wider token tile shares the weight read across a packed prefill batch.
kernel void
tensor_bf16_k2048_tile16_msl400_v1(const device uchar* weights [[buffer(0)]], const device float* input [[buffer(1)]],
                                   device float* output [[buffer(2)]], device atomic_uint* status [[buffer(3)]],
                                   constant MatvecParams& p [[buffer(4)]], constant uint& tokens [[buffer(5)]],
                                   uint2 group [[threadgroup_position_in_grid]],
                                   uint simd [[simdgroup_index_in_threadgroup]],
                                   uint lane [[thread_index_in_simdgroup]], uint width [[threads_per_simdgroup]],
                                   uint local [[thread_index_in_threadgroup]]) {
    constexpr uint tile = 16, quartets = tile / 4;
    threadgroup float partials[128];
    const uint first = group.y * tile;
    if (width != 32) {
        for (uint t = first; t < min(tokens, first + tile); ++t) {
            for (uint pair = 0; pair < 4; pair += 2) {
                matvec64_row<DenseWeightStorage::bf16>(weights,
                                                       input + t * 2048,
                                                       output + t * p.rows,
                                                       status,
                                                       p,
                                                       group.x * 4 + pair + local / 64,
                                                       local % 64,
                                                       partials + (local / 64) * 64,
                                                       0);
            }
        }
        return;
    }
    const uint row = group.x * 4 + simd;
    uint4 offsets[quartets];
    float4 lo[quartets], hi[quartets];
#pragma clang loop unroll(full)
    for (uint q = 0; q < quartets; ++q) {
        offsets[q] = min(first + q * 4 + uint4(0, 1, 2, 3), tokens - 1) * 2048;
        lo[q] = hi[q] = 0.f;
    }
    for (uint k = lane; k < 2048; k += 64) {
        const uint index = row * 2048 + k;
        const float a = dense_weight_value<DenseWeightStorage::bf16>(weights, index, 1);
        const float b = dense_weight_value<DenseWeightStorage::bf16>(weights, index + 32, 1);
#pragma clang loop unroll(full)
        for (uint q = 0; q < quartets; ++q) {
            const uint4 x = offsets[q] + k;
            lo[q] = fma(float4(a), float4(input[x.x], input[x.y], input[x.z], input[x.w]), lo[q]);
            hi[q] = fma(float4(b), float4(input[x.x + 32], input[x.y + 32], input[x.z + 32], input[x.w + 32]), hi[q]);
        }
    }
#pragma clang loop unroll(full)
    for (uint q = 0; q < quartets; ++q) {
        float4 sum = lo[q] + hi[q];
        for (uint stride = 16; stride >= 4; stride /= 2) {
            sum += simd_shuffle_down(sum, stride);
        }
        const float4 result = ((sum + simd_broadcast(sum, 1)) + simd_broadcast(sum, 2)) + simd_broadcast(sum, 3);
        if (lane == 0) {
            for (uint t = 0; t < 4 && first + q * 4 + t < tokens; ++t) {
                const float y = 0.f + result[t];
                output[(first + q * 4 + t) * p.rows + row] = y;
                if (!isfinite(y)) {
                    atomic_fetch_or_explicit(status, 1u, memory_order_relaxed);
                }
            }
        }
    }
}
/** @brief 原64路投影入口，使用与设备专家相同的逐行算术。
 * @param weights 权重。 @param input 输入。 @param output 出口。 @param status 数值状态。
 * @param p 原32字节参数。 @param group 输出行组。 @param lane 组内线程。 */
kernel void
engine_matvec64_msl400_v1(const device uchar* weights [[buffer(0)]], const device float* input [[buffer(1)]],
                          device float* output [[buffer(2)]], device atomic_uint* status [[buffer(3)]],
                          constant MatvecParams& p [[buffer(4)]], uint3 group [[threadgroup_position_in_grid]],
                          uint lane [[thread_index_in_threadgroup]]) {
    threadgroup float partials[64];
    matvec64_row(weights, input, output, status, p, group.x, lane, partials, p.first_row);
}

template <DenseWeightStorage Storage>
kernel void tensor_dense64(const device uchar* weights [[buffer(0)]], const device float* input [[buffer(1)]],
                           device float* output [[buffer(2)]], device atomic_uint* status [[buffer(3)]],
                           constant MatvecParams& p [[buffer(4)]], uint3 group [[threadgroup_position_in_grid]],
                           uint lane [[thread_index_in_threadgroup]]) {
    threadgroup float partials[64];
    matvec64_row<Storage>(weights, input, output, status, p, group.x, lane, partials, p.first_row);
}

template [[host_name("tensor_dense64_f32_msl400_v1")]]
kernel void tensor_dense64<DenseWeightStorage::f32>(const device uchar*, const device float*, device float*,
                                                    device atomic_uint*, constant MatvecParams&, uint3, uint);
template [[host_name("tensor_dense64_bf16_msl400_v1")]]
kernel void tensor_dense64<DenseWeightStorage::bf16>(const device uchar*, const device float*, device float*,
                                                     device atomic_uint*, constant MatvecParams&, uint3, uint);
template [[host_name("tensor_dense64_f16_msl400_v1")]]
kernel void tensor_dense64<DenseWeightStorage::f16>(const device uchar*, const device float*, device float*,
                                                    device atomic_uint*, constant MatvecParams&, uint3, uint);
/** @brief 每线程计算一行，重现冻结CPU ARM16路FMA树和尾部运算。
 * @param weights 行主序F32/BF16原始权重。 @param input F32输入位。 @param output F32结果位。
 * @param status 任一输入或中间结果非有限时置位。 @param p 行范围和存储配置；不使用面板字段。
 * @param row 逻辑输出行号。 @param first_row 已校验的权重首行。
 * @details 16路FMA后按(0+8)+(4+12)合并四通道，再按相邻通道归约；尾部完整四项逐项乘后加，
 * 不足四项逐项FMA。所有运算均用整数IEEE助手最近偶数舍入，保留非正规数及有符号零，无原生FP64。 */
template <DenseWeightStorage Storage = DenseWeightStorage::parameter>
void matvec16_row(const device uchar* weights, const device uint* input, device uint* output,
                  device atomic_uint* status, constant MatvecParams& p, uint row, uint first_row) {
    if (row >= p.rows) {
        return;
    }
    const ulong base = ulong(first_row + row) * p.columns;
    const uint full = p.columns - p.columns % 16, tail_vectors = p.columns - p.columns % 4;
    uint lanes[16] = {};
    bool valid = true;
    for (uint i = 0; i < full; ++i) {
        lanes[i % 16] =
            attention_fma(dense_weight_bits<Storage>(weights, base + i, p.storage), input[i], lanes[i % 16], valid);
    }
    for (uint i = 0; i < 4; ++i) {
        lanes[i] = attention_add(
            attention_add(lanes[i], lanes[i + 8], valid), attention_add(lanes[i + 4], lanes[i + 12], valid), valid);
    }
    uint result =
        attention_add(attention_add(lanes[0], lanes[1], valid), attention_add(lanes[2], lanes[3], valid), valid);
    for (uint i = full; i < tail_vectors; ++i) {
        const uint weight = attention_checked(dense_weight_bits<Storage>(weights, base + i, p.storage), valid);
        const uint value = attention_checked(input[i], valid);
        const uint product = attention_checked(activation_multiply(weight, value), valid);
        result = attention_add(result, product, valid);
    }
    for (uint i = tail_vectors; i < p.columns; ++i) {
        result = attention_fma(dense_weight_bits<Storage>(weights, base + i, p.storage), input[i], result, valid);
    }
    output[row] = result;
    if (!valid) {
        atomic_fetch_or_explicit(status, 1u, memory_order_relaxed);
    }
}
/** @brief 原ARM16入口保留参数与线程分派，复用相同整数IEEE逐行实现。
 * @param weights 权重。 @param input 输入位。 @param output 出口位。 @param status 数值状态。
 * @param p 原32字节参数。 @param row 逻辑输出行号。 */
kernel void
engine_matvec16_ieee_msl400_v1(const device uchar* weights [[buffer(0)]], const device uint* input [[buffer(1)]],
                               device uint* output [[buffer(2)]], device atomic_uint* status [[buffer(3)]],
                               constant MatvecParams& p [[buffer(4)]], uint row [[thread_position_in_grid]]) {
    matvec16_row(weights, input, output, status, p, row, p.first_row);
}

template <DenseWeightStorage Storage>
kernel void tensor_dense_ieee(const device uchar* weights [[buffer(0)]], const device uint* input [[buffer(1)]],
                              device uint* output [[buffer(2)]], device atomic_uint* status [[buffer(3)]],
                              constant MatvecParams& p [[buffer(4)]], uint row [[thread_position_in_grid]]) {
    matvec16_row<Storage>(weights, input, output, status, p, row, p.first_row);
}

template [[host_name("tensor_dense_f32_msl400_v1")]]
kernel void tensor_dense_ieee<DenseWeightStorage::f32>(const device uchar*, const device uint*, device uint*,
                                                       device atomic_uint*, constant MatvecParams&, uint);
template [[host_name("tensor_dense_bf16_msl400_v1")]]
kernel void tensor_dense_ieee<DenseWeightStorage::bf16>(const device uchar*, const device uint*, device uint*,
                                                        device atomic_uint*, constant MatvecParams&, uint);
template [[host_name("tensor_dense_f16_msl400_v1")]]
kernel void tensor_dense_ieee<DenseWeightStorage::f16>(const device uchar*, const device uint*, device uint*,
                                                       device atomic_uint*, constant MatvecParams&, uint);

#include "arm16_native.metal"
#include "floating_expert.metal"
#include "tensor_embedding.metal"
#include "tensor_rotary.metal"

#include "tensor_fused_graph.metal"

// 流水入口依赖原精确数学和前序守卫；不替换原入口。
#include "tensor_moe_pipeline.metal"

// 参数更新依赖前面定义的图ABI。
#include "graph_parameters.metal"

#include "tensor_graph_ops.metal"
#include "tensor_sequence.metal"

#include "tensor_bf16_batch.metal"
#include "tensor_bf16_index.metal"

#include "qwen/qwen4_graph.metal"
