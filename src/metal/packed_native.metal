/** @file
 * @brief 正常数充分域内的原生F32 packed投影；域标志与原数值错误独立，域外由独立精确kernel执行。
 */
/** @brief 并行检查一行尺度；不执行half或F32算术，不访问输出。
 * @param weights packed权重。 @param activation 原Q8激活。 @param p 投影范围。
 * @param first 首个权重行。 @param row 输出行。 @param lane 单SIMD编号。
 * @param native 是否要求原生正常数域。 @return 全32路均通过。
 */
bool packed_scale_domain(const device uchar* weights, const device uchar* activation, constant QuantizedParams& p,
                         uint first, uint row, uint lane, bool native) {
    bool safe = p.blocks != 0 && (!native || p.blocks <= 256);
    uint stride = p.type == 0 ? 34 : (p.type == 1 ? 144 : (p.type == 2 ? 176 : 210));
    ulong base = ulong(first + row) * p.blocks * stride;
    for (uint block = lane; block < p.blocks; block += 32) {
        const device uchar* b = weights + base + ulong(block) * stride;
        const uint scale = half_bits(b + (p.type == 3 ? 208 : 0));
        safe = safe && (scale & 0x7c00u) != 0x7c00u;
        if (p.type == 1 || p.type == 2) {
            safe = safe && (half_bits(b + 2) & 0x7c00u) != 0x7c00u;
        }
        if (p.type == 0) {
            const device Activation8& a = reinterpret_cast<const device Activation8*>(activation)[block];
            safe = safe && (a.scale & 0x7c00u) != 0x7c00u;
        } else {
            const device ActivationK& a = reinterpret_cast<const device ActivationK*>(activation)[block];
            const uint bits = as_type<uint>(a.scale), exponent = (bits >> 23) & 255;
            safe =
                safe && (native ? ((bits & 0x7fffffffu) == 0 || (exponent >= 64 && exponent <= 190)) : exponent != 255);
        }
    }
    return simd_all(safe);
}
/** @brief 32路整数dot不变，只有lane0的尺度乘法/FMA改用域内原生F32。
 * @details 有限half和最多256块使Q8非零中间量位于2^-48格点；K型尺度指数64..190时，
 * Q4/Q5/Q6位于2^-110格点，绝对前缀均小于2^115。因此非零结果无次正规数且不溢出。
 * Q6先舍入乘积再相加；本翻译单元禁用隐式收缩，其他格式显式fma保持原顺序。
 * @param weights 权重。 @param activation 原Q8激活。 @param output F32位。
 * @param p 原参数。 @param first 已验证首行。 @param row 逻辑行。 @param lane 单SIMD编号。
 */
void packed_native_row(const device uchar* weights, const device uchar* activation, device uint* output,
                       constant QuantizedParams& p, uint first, uint row, uint lane) {
    uint stride = p.type == 0 ? 34 : (p.type == 1 ? 144 : (p.type == 2 ? 176 : 210));
    ulong base = ulong(first + row) * p.blocks * stride;
    float result = 0.0f;
    for (uint block = 0; block < p.blocks; ++block) {
        const device uchar* b = weights + base + ulong(block) * stride;
        if (p.type == 0) {
            const device Activation8& a = reinterpret_cast<const device Activation8*>(activation)[block];
            int sum = simd_sum(int(as_type<char>(b[2 + lane])) * int(a.codes[lane]));
            if (lane == 0) {
                const float scale = half_value(half_bits(b)) * half_value(a.scale);
                result = fma(float(sum), scale, result);
            }
        } else {
            const device ActivationK& a = reinterpret_cast<const device ActivationK*>(activation)[block];
            if (p.type == 3) {
                int value = 0;
                for (uint part = 0; part < 8; ++part) {
                    uint k = lane + part * 32, h = k / 128, q = (k % 128) / 32, j = k % 32;
                    uint lo = b[h * 64 + (q % 2) * 32 + j], hi = b[128 + h * 32 + j];
                    int code = int(((lo >> (q / 2 * 4)) & 15) | (((hi >> (q * 2)) & 3) << 4)) - 32;
                    value += code * int(as_type<char>(b[192 + k / 16])) * int(a.codes[k]);
                }
                int sum = simd_sum(value);
                if (lane == 0) {
                    const float scale = half_value(half_bits(b + 208)) * a.scale;
                    const float product = scale * float(sum);
                    result = result + product;
                }
            } else {
                for (uint pair = 0; pair < 4; ++pair) {
                    int value = 0;
                    for (uint half_group = 0; half_group < 2; ++half_group) {
                        uint g = pair * 2 + half_group;
                        uint offset = p.type == 1 ? 16 : 48;
                        uint code = (b[offset + pair * 32 + lane] >> (half_group * 4)) & 15;
                        if (p.type == 2) {
                            code |= ((b[16 + lane] >> g) & 1) << 4;
                        }
                        value += int(code) * quantized_scale_min(b, g).x * int(a.codes[g * 32 + lane]);
                    }
                    int sum = simd_sum(value);
                    if (lane == 0) {
                        const float scale = half_value(half_bits(b)) * a.scale;
                        result = fma(scale, float(sum), result);
                    }
                }
                if (lane == 0) {
                    int minimum = 0;
                    for (uint g = 0; g < 8; ++g) {
                        minimum += quantized_scale_min(b, g).y * (int(a.sums[2 * g]) + int(a.sums[2 * g + 1]));
                    }
                    const float scale = half_value(half_bits(b + 2)) * a.scale;
                    result = fma(as_type<float>(as_type<uint>(scale) ^ 0x80000000u), float(minimum), result);
                }
            }
        }
    }
    if (lane == 0) {
        output[row] = as_type<uint>(result);
    }
}
/** @brief 检查几何、格式与前序错误；每行域标志总是初始化，拒绝时不读推理数据。
 * @param status 原错误字。 @param domain 独立逐行域字。 @param p 参数。 @param row 行。
 * @param lane 组内编号。 @param width SIMD宽度。 @param size 线程组尺寸。 @return 是否可继续。
 */
bool packed_native_begin(device atomic_uint* status, device uint* domain, constant QuantizedParams& p, uint row,
                         uint lane, uint width, uint3 size) {
    if (row >= p.rows) {
        return false;
    }
    if (lane == 0) {
        domain[row] = 0;
    }
    if (width != 32 || size.x != 32 || size.y != 1 || size.z != 1 || p.type > 3 || p.blocks == 0) {
        if (lane == 0) {
            atomic_fetch_or_explicit(status, 1u, memory_order_relaxed);
        }
        return false;
    }
    return simd_all(atomic_load_explicit(status, memory_order_relaxed) == 0);
}
/** @brief 原生投影共用计算体；调用方预清X，仅不安全行原子开启完整精确回退网格。
 * @tparam Scheduled 是否生成GPU回退几何。
 * @param weights 原权重。 @param activation 原量化激活。
 * @param output 原输出。 @param status 原错误。 @param p 原参数。 @param domain 原逐行域。
 * @param group 原组号。 @param lane SIMD编号。 @param width SIMD宽度。 @param size 原几何。
 * @param geometry 已清零的X及本核写入的Y/Z；旧入口不访问。
 */
template <bool Scheduled>
void packed_native_dispatch(const device uchar* weights, const device uchar* activation, device uint* output,
                            device atomic_uint* status, constant QuantizedParams& p, device uint* domain, uint3 group,
                            uint lane, uint width, uint3 size, device atomic_uint* geometry) {
    if (Scheduled && group.x == 0 && lane == 0) {
        atomic_store_explicit(geometry + 1, 1u, memory_order_relaxed);
        atomic_store_explicit(geometry + 2, 1u, memory_order_relaxed);
    }

    if (!packed_native_begin(status, domain, p, group.x, lane, width, size)) {
        return;
    }
    bool safe = packed_scale_domain(weights, activation, p, p.first_row, group.x, lane, true);
    if (!safe) {
        if (lane == 0) {
            domain[group.x] = 1;
            if (Scheduled) {
                atomic_store_explicit(geometry, p.rows, memory_order_relaxed);
            }
        }
        return;
    }
    packed_native_row(weights, activation, output, p, p.first_row, group.x, lane);
}

/** @brief 普通packed原生入口；逐行先证明域，unsafe只写独立1标志，不制造数值错误。
 * @param weights 权重。 @param activation 激活。 @param output F32位。 @param status 原错误。
 * @param p 参数。 @param domain 0为原生完成，1为需精确回退。 @param group 行组。
 * @param lane 组内编号。 @param width SIMD宽度。 @param size 线程组尺寸。
 */
kernel void engine_quantized_packed_native32_msl400_v1(
    const device uchar* weights [[buffer(0)]], const device uchar* activation [[buffer(1)]],
    device uint* output [[buffer(2)]], device atomic_uint* status [[buffer(3)]],
    constant QuantizedParams& p [[buffer(4)]], device uint* domain [[buffer(5)]],
    uint3 group [[threadgroup_position_in_grid]], uint lane [[thread_index_in_threadgroup]],
    uint width [[threads_per_simdgroup]], uint3 size [[threads_per_threadgroup]]) {
    packed_native_dispatch<false>(weights,
                                  activation,
                                  output,
                                  status,
                                  p,
                                  domain,
                                  group,
                                  lane,
                                  width,
                                  size,
                                  reinterpret_cast<device atomic_uint*>(domain));
}
/** @brief 带条件回退几何的原生入口；完整参数同共用计算体，新增buffer6为独占12字节网格。
 * @copydetails packed_native_dispatch
 */
kernel void engine_quantized_packed_scheduled_native32_msl400_v1(
    const device uchar* weights [[buffer(0)]], const device uchar* activation [[buffer(1)]],
    device uint* output [[buffer(2)]], device atomic_uint* status [[buffer(3)]],
    constant QuantizedParams& p [[buffer(4)]], device uint* domain [[buffer(5)]],
    device atomic_uint* geometry [[buffer(6)]], uint3 group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]], uint width [[threads_per_simdgroup]],
    uint3 size [[threads_per_threadgroup]]) {
    packed_native_dispatch<true>(weights, activation, output, status, p, domain, group, lane, width, size, geometry);
}
/** @brief Q8块并行共用实现，普通／融合入口保持同一原生数学体。
 * @copydetails engine_quantized_q8_scheduled_native128_msl400_v1
 * @param initial_status 共享原错误。 @param safe_flags 四SIMD充分域。 @param dots 原整数块dot。 @param scales
 * 原尺度乘积。
 */
void packed_q8_native_dispatch128(const device uchar* weights, const device uchar* activation, device uint* output,
                                  device atomic_uint* status, constant QuantizedParams& p, device uint* domain,
                                  device atomic_uint* geometry, uint3 group, uint index, uint width, uint3 size,
                                  threadgroup uint& initial_status, threadgroup uint* safe_flags, threadgroup int* dots,
                                  threadgroup float* scales) {
    if (group.x >= p.rows) {
        return;
    }
    if (!index) {
        domain[group.x] = 0;
        if (!group.x) {
            atomic_store_explicit(geometry + 1, 1u, memory_order_relaxed);
            atomic_store_explicit(geometry + 2, 1u, memory_order_relaxed);
        }
    }
    if (width != 32 || size.x != 128 || size.y != 1 || size.z != 1 || p.type != 0 || !p.blocks) {
        if (!index) {
            atomic_fetch_or_explicit(status, 1u, memory_order_relaxed);
        }
        return;
    }
    if (!index) {
        initial_status = atomic_load_explicit(status, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (initial_status) {
        return;
    }
    const uint simd = index / 32, lane = index % 32;
    const ulong base = ulong(p.first_row + group.x) * p.blocks * 34;
    const device Activation8* input = reinterpret_cast<const device Activation8*>(activation);
    if (!lane) {
        bool safe = p.blocks <= 256;
        if (safe) {
            for (uint block = simd; block < p.blocks; block += 4) {
                safe = safe && (half_bits(weights + base + ulong(block) * 34) & 0x7c00u) != 0x7c00u &&
                       (input[block].scale & 0x7c00u) != 0x7c00u;
            }
        }
        safe_flags[simd] = uint(safe);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (!(safe_flags[0] & safe_flags[1] & safe_flags[2] & safe_flags[3])) {
        if (!index) {
            domain[group.x] = 1;
            atomic_store_explicit(geometry, p.rows, memory_order_relaxed);
        }
        return;
    }
    for (uint block = simd; block < p.blocks; block += 4) {
        const device uchar* b = weights + base + ulong(block) * 34;
        const int sum = simd_sum(int(as_type<char>(b[2 + lane])) * int(input[block].codes[lane]));
        if (!lane) {
            dots[block] = sum;
            scales[block] = half_value(half_bits(b)) * half_value(input[block].scale);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (!index) {
        float result = 0.0f;
        for (uint block = 0; block < p.blocks; ++block) {
            result = fma(float(dots[block]), scales[block], result);
        }
        output[group.x] = as_type<uint>(result);
    }
}

/** @brief 四SIMD并行生成Q8块点积，线程0仍按原块序执行逐条FMA。
 * @details 只改变块内整数dot/尺度的执行编排；充分域、零符号及块间FMA链保持。
 * @param weights 原Q8_0权重。 @param activation 原Q8_0激活。 @param output 原F32出口。
 * @param status 原数值错误。 @param p 原投影参数。 @param domain 逐行独立域。
 * @param geometry 调用方预清X的12字节条件回退网格。
 * @param group 行组。 @param index 128线程中的索引。 @param width SIMD宽度。 @param size 组几何。
 */
kernel void engine_quantized_q8_scheduled_native128_msl400_v1(
    const device uchar* weights [[buffer(0)]], const device uchar* activation [[buffer(1)]],
    device uint* output [[buffer(2)]], device atomic_uint* status [[buffer(3)]],
    constant QuantizedParams& p [[buffer(4)]], device uint* domain [[buffer(5)]],
    device atomic_uint* geometry [[buffer(6)]], uint3 group [[threadgroup_position_in_grid]],
    uint index [[thread_index_in_threadgroup]], uint width [[threads_per_simdgroup]],
    uint3 size [[threads_per_threadgroup]]) {
    threadgroup uint initial_status, safe_flags[4];
    threadgroup int dots[256];
    threadgroup float scales[256];
    packed_q8_native_dispatch128(weights,
                                 activation,
                                 output,
                                 status,
                                 p,
                                 domain,
                                 geometry,
                                 group,
                                 index,
                                 width,
                                 size,
                                 initial_status,
                                 safe_flags,
                                 dots,
                                 scales);
}
/** @brief 独立精确回退；域0完全跳过，未知域拒绝，非有限raw尺度不进入有限half解码。
 * @param weights 权重。 @param activation 激活。 @param output F32位。 @param status 原错误。
 * @param p 参数。 @param domain 原生入口写的逐行域。 @param first 已验证首行。 @param row 行。
 * @param lane SIMD编号。 @param width SIMD宽度。 @param size 线程组尺寸。
 */
void packed_native_fallback(const device uchar* weights, const device uchar* activation, device uint* output,
                            device atomic_uint* status, constant QuantizedParams& p, const device uint* domain,
                            uint first, uint row, uint lane, uint width, uint3 size) {
    if (row >= p.rows || domain[row] == 0) {
        return;
    }
    if (width != 32 || size.x != 32 || size.y != 1 || size.z != 1 || domain[row] != 1 || p.type > 3 || p.blocks == 0) {
        if (lane == 0) {
            atomic_fetch_or_explicit(status, 1u, memory_order_relaxed);
        }
        return;
    }
    if (!packed_scale_domain(weights, activation, p, first, row, lane, false)) {
        if (lane == 0) {
            atomic_fetch_or_explicit(status, 1u, memory_order_relaxed);
        }
        return;
    }
    packed_simd32_ieee_row(weights, activation, output, status, p, row, lane, first);
}
/** @brief 普通独立精确入口；原生核未通过充分域的行才执行原整数IEEE实现。
 * @param weights 权重。 @param activation 激活。 @param output F32位。 @param status 原错误。
 * @param p 参数。 @param domain 独立域。 @param group 行组。 @param lane 编号。
 * @param width SIMD宽度。 @param size 线程组尺寸。
 */
kernel void engine_quantized_packed_exact_fallback32_msl400_v1(
    const device uchar* weights [[buffer(0)]], const device uchar* activation [[buffer(1)]],
    device uint* output [[buffer(2)]], device atomic_uint* status [[buffer(3)]],
    constant QuantizedParams& p [[buffer(4)]], const device uint* domain [[buffer(5)]],
    uint3 group [[threadgroup_position_in_grid]], uint lane [[thread_index_in_threadgroup]],
    uint width [[threads_per_simdgroup]], uint3 size [[threads_per_threadgroup]]) {
    packed_native_fallback(weights, activation, output, status, p, domain, p.first_row, group.x, lane, width, size);
}
/** @brief 与原设备专家相同的编号/行寻址守卫；失败前不读取任何权重。
 * @param status 原数值状态。 @param p 专家参数。 @param ids 原GPU编号。 @param lane 线程。
 * @param first 已验证首行出口。 @return 是否有效。
 */
bool packed_native_expert(device atomic_uint* status, constant ExpertProjectionParams& p, const device uint* ids,
                          uint lane, thread uint& first) {
    if (p.selected >= p.count || p.count == 0 || p.count > p.experts || p.experts > 256 || p.projection.rows == 0) {
        if (lane == 0) {
            atomic_fetch_or_explicit(status, 4u, memory_order_relaxed);
        }
        return false;
    }
    const uint id = ids[p.selected];
    const ulong start = ulong(id) * p.projection.rows;
    if (id >= p.experts || start + p.projection.rows > 0xfffffffful) {
        if (lane == 0) {
            atomic_fetch_or_explicit(status, 4u, memory_order_relaxed);
        }
        return false;
    }
    first = uint(start);
    return true;
}
/** @brief 设备专家原生入口；与普通核共用充分域，不读回专家编号。
 * @param weights 权重。 @param activation 激活。 @param output F32位。 @param status 原错误。
 * @param p 参数。 @param domain 独立域。 @param ids 编号。 @param group 行组。 @param lane 编号。
 * @param width SIMD宽度。 @param size 线程组尺寸。
 */
kernel void engine_quantized_expert_native32_msl400_v1(
    const device uchar* weights [[buffer(0)]], const device uchar* activation [[buffer(1)]],
    device uint* output [[buffer(2)]], device atomic_uint* status [[buffer(3)]],
    constant ExpertProjectionParams& p [[buffer(4)]], device uint* domain [[buffer(5)]],
    const device uint* ids [[buffer(6)]], uint3 group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]], uint width [[threads_per_simdgroup]],
    uint3 size [[threads_per_threadgroup]]) {
    if (!packed_native_begin(status, domain, p.projection, group.x, lane, width, size)) {
        return;
    }
    uint first = 0;
    if (!packed_native_expert(status, p, ids, lane, first)) {
        return;
    }
    if (!packed_scale_domain(weights, activation, p.projection, first, group.x, lane, true)) {
        if (lane == 0) {
            domain[group.x] = 1;
        }
        return;
    }
    packed_native_row(weights, activation, output, p.projection, first, group.x, lane);
}
/** @brief 设备专家独立精确回退；域0不访问编号或权重。
 * @param weights 权重。 @param activation 激活。 @param output F32位。 @param status 原错误。
 * @param p 参数。 @param domain 独立域。 @param ids 编号。 @param group 行组。 @param lane 编号。
 * @param width SIMD宽度。 @param size 线程组尺寸。
 */
kernel void engine_quantized_expert_exact_fallback32_msl400_v1(
    const device uchar* weights [[buffer(0)]], const device uchar* activation [[buffer(1)]],
    device uint* output [[buffer(2)]], device atomic_uint* status [[buffer(3)]],
    constant ExpertProjectionParams& p [[buffer(4)]], const device uint* domain [[buffer(5)]],
    const device uint* ids [[buffer(6)]], uint3 group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]], uint width [[threads_per_simdgroup]],
    uint3 size [[threads_per_threadgroup]]) {
    if (group.x >= p.projection.rows || domain[group.x] == 0) {
        return;
    }
    uint first = 0;
    if (packed_native_expert(status, p, ids, lane, first)) {
        packed_native_fallback(
            weights, activation, output, status, p.projection, domain, first, group.x, lane, width, size);
    }
}
