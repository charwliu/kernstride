/** @file
 * @brief 每行单SIMD的原生ARM16 F32投影，保留原累积树和尾部顺序；域外独立整数IEEE回退。
 */
/** @brief 判断原始F32位是否为符号零或无偏指数-40到50的正常数。
 * @param bits 未经浮点转换的输入。 @return 是否满足充分域。
 */
bool arm16_native_value(uint bits) {
    const uint exponent = (bits >> 23) & 255;
    return (bits & 0x7fffffffu) == 0 || (exponent >= 87 && exponent <= 177);
}
/** @brief 独立域与前序数值状态分开；任何读取推理数据前验证几何和参数。
 * @param status 原错误。 @param domain 逐行域。 @param p 原参数。 @param row 行号。
 * @param lane 组内编号。 @param width SIMD宽度。 @param size 线程组尺寸。 @return 是否继续。
 */
bool arm16_native_begin(device atomic_uint* status, device uint* domain, constant MatvecParams& p, uint row, uint lane,
                        uint width, uint3 size) {
    if (row >= p.rows) {
        return false;
    }
    if (lane == 0) {
        domain[row] = 0;
    }
    if (width != 32 || size.x != 32 || size.y != 1 || size.z != 1 || p.columns == 0 || p.storage > 1) {
        if (lane == 0) {
            atomic_fetch_or_explicit(status, 1u, memory_order_relaxed);
        }
        return false;
    }
    return simd_all(atomic_load_explicit(status, memory_order_relaxed) == 0);
}
/** @brief 原生行；所有32路重汇合后才shuffle，16条FMA链与原CPU逐条对应。
 * @details 最多4096项且非零输入指数-40..50时，所有精确乘积位于2^-126格点，
 * 全部累加前缀绝对值小于2^115，排除非零次正规与溢出。四项尾部单独乘后加，禁止收缩。
 * @param weights F32/BF16原位。 @param input F32原位。 @param output 出口。
 * @param p 原参数。 @param row 行号。 @param lane 单SIMD编号。
 */
void arm16_native_row(const device uchar* weights, const device uint* input, device uint* output,
                      constant MatvecParams& p, uint row, uint lane) {
    const ulong base = ulong(p.first_row + row) * p.columns;
    const uint full = p.columns - p.columns % 16, tail_vectors = p.columns - p.columns % 4;
    float partial = 0.0f;
    if (lane < 16) {
        for (uint i = lane; i < full; i += 16) {
            partial =
                fma(as_type<float>(matvec16_weight(weights, base + i, p.storage)), as_type<float>(input[i]), partial);
        }
    }
    const uint channel = lane & 3;
    const float left = simd_shuffle(partial, channel) + simd_shuffle(partial, channel + 8);
    const float right = simd_shuffle(partial, channel + 4) + simd_shuffle(partial, channel + 12);
    const float reduced = left + right;
    const float first = simd_shuffle(reduced, 0) + simd_shuffle(reduced, 1);
    const float second = simd_shuffle(reduced, 2) + simd_shuffle(reduced, 3);
    float result = first + second;
    if (lane == 0) {
        for (uint i = full; i < tail_vectors; ++i) {
            const float product =
                as_type<float>(matvec16_weight(weights, base + i, p.storage)) * as_type<float>(input[i]);
            result = result + product;
        }
        for (uint i = tail_vectors; i < p.columns; ++i) {
            result =
                fma(as_type<float>(matvec16_weight(weights, base + i, p.storage)), as_type<float>(input[i]), result);
        }
        output[row] = as_type<uint>(result);
    }
}
/** @brief 原生投影共用计算体；调用方预清X，仅不安全行原子开启完整精确回退网格。
 * @tparam Scheduled 是否生成GPU回退几何。
 * @param weights 原权重。 @param input F32输入。
 * @param output 原输出。 @param status 原错误。 @param p 原参数。 @param domain 原逐行域。
 * @param group 原组号。 @param lane SIMD编号。 @param width SIMD宽度。 @param size 原几何。
 * @param geometry 已清零的X及本核写入的Y/Z；旧入口不访问。
 */
template <bool Scheduled>
void arm16_native_dispatch(const device uchar* weights, const device uint* input, device uint* output,
                           device atomic_uint* status, constant MatvecParams& p, device uint* domain, uint3 group,
                           uint lane, uint width, uint3 size, device atomic_uint* geometry) {
    if (Scheduled && group.x == 0 && lane == 0) {
        atomic_store_explicit(geometry + 1, 1u, memory_order_relaxed);
        atomic_store_explicit(geometry + 2, 1u, memory_order_relaxed);
    }

    if (!arm16_native_begin(status, domain, p, group.x, lane, width, size)) {
        return;
    }
    if (p.columns > 4096) {
        if (lane == 0) {
            domain[group.x] = 1;
            if (Scheduled) {
                atomic_store_explicit(geometry, p.rows, memory_order_relaxed);
            }
        }
        return;
    }
    const ulong base = ulong(p.first_row + group.x) * p.columns;
    bool safe = true;
    for (uint i = lane; i < p.columns; i += 32) {
        safe =
            safe && arm16_native_value(matvec16_weight(weights, base + i, p.storage)) && arm16_native_value(input[i]);
    }
    if (!simd_all(safe)) {
        if (lane == 0) {
            domain[group.x] = 1;
            if (Scheduled) {
                atomic_store_explicit(geometry, p.rows, memory_order_relaxed);
            }
        }
        return;
    }
    arm16_native_row(weights, input, output, p, group.x, lane);
}

/** @brief 先按位扫描充分域；unsafe仅写domain=1，原错误状态保持。
 * @param weights 权重。 @param input 输入。 @param output 出口。 @param status 原错误。
 * @param p 原参数。 @param domain 0为原生完成，1交给精确回退。 @param group 行组。
 * @param lane 单SIMD编号。 @param width SIMD宽度。 @param size 线程组尺寸。
 */
kernel void
engine_matvec16_native32_msl400_v1(const device uchar* weights [[buffer(0)]], const device uint* input [[buffer(1)]],
                                   device uint* output [[buffer(2)]], device atomic_uint* status [[buffer(3)]],
                                   constant MatvecParams& p [[buffer(4)]], device uint* domain [[buffer(5)]],
                                   uint3 group [[threadgroup_position_in_grid]],
                                   uint lane [[thread_index_in_threadgroup]], uint width [[threads_per_simdgroup]],
                                   uint3 size [[threads_per_threadgroup]]) {
    arm16_native_dispatch<false>(weights,
                                 input,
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
 * @copydetails arm16_native_dispatch
 */
kernel void engine_matvec16_scheduled_native32_msl400_v1(
    const device uchar* weights [[buffer(0)]], const device uint* input [[buffer(1)]],
    device uint* output [[buffer(2)]], device atomic_uint* status [[buffer(3)]], constant MatvecParams& p [[buffer(4)]],
    device uint* domain [[buffer(5)]], device atomic_uint* geometry [[buffer(6)]],
    uint3 group [[threadgroup_position_in_grid]], uint lane [[thread_index_in_threadgroup]],
    uint width [[threads_per_simdgroup]], uint3 size [[threads_per_threadgroup]]) {
    arm16_native_dispatch<true>(weights, input, output, status, p, domain, group, lane, width, size, geometry);
}
/** @brief 独立精确核只处理域1；lane0复用原整数IEEE行，避免改写任何舍入或有限性语义。
 * @param weights 权重。 @param input 输入。 @param output 出口。 @param status 原错误。
 * @param p 原参数。 @param domain 原生域字。 @param group 行组。 @param lane 组内编号。
 * @param width SIMD宽度。 @param size 线程组尺寸。
 */
kernel void engine_matvec16_exact_fallback32_msl400_v1(
    const device uchar* weights [[buffer(0)]], const device uint* input [[buffer(1)]],
    device uint* output [[buffer(2)]], device atomic_uint* status [[buffer(3)]], constant MatvecParams& p [[buffer(4)]],
    const device uint* domain [[buffer(5)]], uint3 group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]], uint width [[threads_per_simdgroup]],
    uint3 size [[threads_per_threadgroup]]) {
    if (group.x >= p.rows || domain[group.x] == 0) {
        return;
    }
    if (width != 32 || size.x != 32 || size.y != 1 || size.z != 1 || p.columns == 0 || p.storage > 1 ||
        domain[group.x] != 1) {
        if (lane == 0) {
            atomic_fetch_or_explicit(status, 1u, memory_order_relaxed);
        }
        return;
    }
    if (lane == 0) {
        matvec16_row(weights, input, output, status, p, group.x, p.first_row);
    }
}
