/** @file
 * @brief 参考量化投影的原始块点积；先累加整数码乘F32激活，再施加块尺度/偏置。
 * @details 算法改写自冻结ggml Metal mul_mv.metal的Q8_0/Q4_K/Q5_K/Q6_K实现及归约helper，
 * 版本8642541b255bfb5dc39cd351a178be09013a55d6；MIT许可及版权声明见tensor_reference_routing.metal。
 * 必须与参考数学TU一起使用冻结fast编译设置；不改变legacy核或重新量化激活。
 */
/** @brief 镜像冻结block_q4_K的144字节布局，保证原half及ushort读取位置和对齐。
 * @details 四字节对齐与原half2联合体相同；尺度在偏移4，量化码在偏移16。 */
struct alignas(4) QwenReferenceQ4Block {
    half d;           ///< 原全块尺度。
    half dmin;        ///< 原全块最小值尺度。
    uchar scales[12]; ///< 原紧凑6位子组尺度及最小值。
    uchar qs[128];    ///< 原低四位量化码。
};
static_assert(sizeof(QwenReferenceQ4Block) == 144);
/** @brief Q4_K每SIMD同时维护两行；原block→共享yl/yh→row→acc顺序及sc16/sc8布局。
 * @tparam FixedRows 固定输出行数或零。 @tparam FixedBlocks 固定 K 块数或零。
 * @tparam VectorWeights 用 ushort4 读取对齐的权重码。
 * @param weights 原packed权重。 @param input 原F32激活。 @param output 输出。
 * @param status 原独立错误槽。 @param p 原投影ABI。 @param first 已验证权重首行。
 * @param group 原两SIMD行组编号。 @param simd 组内SIMD编号。 @param lane SIMD内编号。
 * @details 保留原乘加表达式，不额外插入显式FMA；实际编译收缩仍由参考TU设置决定。
 */
template <uint FixedRows = 0, uint FixedBlocks = 0, bool VectorWeights = false>
void tensor_reference_q4_rows(const device uchar* weights, const device float* input, device float* output,
                              device atomic_uint* status, constant QuantizedParams& p, uint first, uint group,
                              uint simd, uint lane) {
    constexpr ushort kmask1 = 0x3f3f, kmask2 = 0x0f0f, kmask3 = 0xc0c0;
    const short ix = lane / 8, it = lane % 8, iq = it / 4, ir = it % 4;
    const uint rows = FixedRows ? FixedRows : p.rows, blocks = FixedBlocks ? FixedBlocks : p.blocks;
    constexpr bool fixed_even_rows = FixedRows != 0 && FixedRows % 2 == 0;
    const int nb = int(blocks), first_output = (int(group) * 2 + int(simd)) * 2;
    if (uint(first_output) >= rows) {
        return;
    }
    const ulong row_bytes = ulong(blocks) * sizeof(QwenReferenceQ4Block);
    const device QwenReferenceQ4Block* x =
        reinterpret_cast<const device QwenReferenceQ4Block*>(weights + (ulong(first) + uint(first_output)) * row_bytes);
    float yl[16], yh[16];
    float sumf[2] = {0.f};
    const device float* y4 = input + ix * 256 + 64 * iq + 8 * ir;
    ushort sc16[4];
    const thread uchar* sc8 = reinterpret_cast<const thread uchar*>(sc16);
    for (int ib = ix; ib < nb; ib += 4) {
        float4 sumy = {0.f, 0.f, 0.f, 0.f};
        for (short i = 0; i < 8; ++i) {
            yl[i + 0] = y4[i + 0];
            sumy[0] += yl[i + 0];
            yl[i + 8] = y4[i + 32];
            sumy[1] += yl[i + 8];
            yh[i + 0] = y4[i + 128];
            sumy[2] += yh[i + 0];
            yh[i + 8] = y4[i + 160];
            sumy[3] += yh[i + 8];
        }
        const device ushort* sc = reinterpret_cast<const device ushort*>(x[ib].scales) + iq;
        const device ushort* q1 = reinterpret_cast<const device ushort*>(x[ib].qs) + 16 * iq + 4 * ir;
        const device half* dh = &x[ib].d;
        for (short row = 0; row < 2 && (fixed_even_rows || uint(first_output + row) < rows); ++row) {
            sc16[0] = sc[0] & kmask1;
            sc16[1] = sc[2] & kmask1;
            sc16[2] = ((sc[4] >> 0) & kmask2) | ((sc[0] & kmask3) >> 2);
            sc16[3] = ((sc[4] >> 4) & kmask2) | ((sc[2] & kmask3) >> 2);
            const device ushort* q2 = q1 + 32;
            // 块和行步长、qs 起点及 lane 偏移均为 8 字节倍数。
            ushort4 qlo, qhi;
            if constexpr (VectorWeights) {
                qlo = *reinterpret_cast<const device ushort4*>(q1);
                qhi = *reinterpret_cast<const device ushort4*>(q2);
            }
            float4 acc1 = {0.f, 0.f, 0.f, 0.f};
            float4 acc2 = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
            for (short i = 0; i < 4; ++i) {
                const ushort lo = VectorWeights ? qlo[i] : q1[i];
                const ushort hi = VectorWeights ? qhi[i] : q2[i];
                acc1[0] += yl[2 * i + 0] * (lo & 0x000f);
                acc1[1] += yl[2 * i + 1] * (lo & 0x0f00);
                acc1[2] += yl[2 * i + 8] * (lo & 0x00f0);
                acc1[3] += yl[2 * i + 9] * (lo & 0xf000);
                acc2[0] += yh[2 * i + 0] * (hi & 0x000f);
                acc2[1] += yh[2 * i + 1] * (hi & 0x0f00);
                acc2[2] += yh[2 * i + 8] * (hi & 0x00f0);
                acc2[3] += yh[2 * i + 9] * (hi & 0xf000);
            }
            sumf[row] += dh[0] * ((acc1[0] + 1.f / 256.f * acc1[1]) * sc8[0] +
                                  (acc1[2] + 1.f / 256.f * acc1[3]) * sc8[1] * 1.f / 16.f +
                                  (acc2[0] + 1.f / 256.f * acc2[1]) * sc8[4] +
                                  (acc2[2] + 1.f / 256.f * acc2[3]) * sc8[5] * 1.f / 16.f) -
                         dh[1] * (sumy[0] * sc8[2] + sumy[1] * sc8[3] + sumy[2] * sc8[6] + sumy[3] * sc8[7]);
            q1 += row_bytes / 2;
            sc += row_bytes / 2;
            dh += row_bytes / 2;
        }
        y4 += 4 * 256;
    }
    for (int row = 0; row < 2 && (fixed_even_rows || uint(first_output + row) < rows); ++row) {
        const float result = simd_sum(sumf[row]);
        if (lane == 0) {
            output[first_output + row] = result;
            if (!tensor_reference_finite(result)) {
                atomic_fetch_or_explicit(status, 1u, memory_order_relaxed);
            }
        }
    }
}
/** @brief 冻结block_q5_K的176字节原始布局；四字节对齐与half2联合体一致。
 * @details d/dmin位于0/2，scales位于4，qh位于16，qs位于48。 */
struct alignas(4) QwenReferenceQ5Block {
    half d;           ///< 原全块尺度。
    half dmin;        ///< 原最小值尺度。
    uchar scales[12]; ///< 原6位子组尺度/最小值。
    uchar qh[32];     ///< 第五位。
    uchar qs[128];    ///< 低四位。
};
static_assert(sizeof(QwenReferenceQ5Block) == 176);
/** @brief Q5_K按冻结nr0=1的原始块、row及acc顺序计算，使用原sc16/sc8提取及算术表达式。
 * @param weights 已定位的完整输出行。 @param input 原F32激活。 @param blocks 256项块数。
 * @param lane SIMD内编号。 @return 尚未SIMD归约的单行累加值。
 */
float tensor_reference_q5_lane(const device uchar* weights, const device float* input, uint blocks, uint lane) {
    const int nb = int(blocks);
    const device QwenReferenceQ5Block* x = reinterpret_cast<const device QwenReferenceQ5Block*>(weights);
    const ulong row_bytes = ulong(blocks) * sizeof(QwenReferenceQ5Block);
    float sumf[1] = {0.f};
    float yl[16], yh[16];
    constexpr ushort kmask1 = 0x3f3f, kmask2 = 0x0f0f, kmask3 = 0xc0c0;
    const short tid = lane / 4, ix = lane % 4, iq = tid / 4, ir = tid % 4;
    const short l0 = 8 * ir, q_offset = 32 * iq + l0, y_offset = 64 * iq + l0;
    const uchar hm1 = 1u << (2 * iq), hm2 = hm1 << 1, hm3 = hm1 << 4, hm4 = hm2 << 4;
    ushort sc16[4];
    const thread uchar* sc8 = reinterpret_cast<const thread uchar*>(sc16);
    const device float* y1 = input + ix * 256 + y_offset;
    for (int i = ix; i < nb; i += 4) {
        const device uchar* q1 = x[i].qs + q_offset;
        const device uchar* qh = x[i].qh + l0;
        const device half* dh = &x[i].d;
        const device ushort* a = reinterpret_cast<const device ushort*>(x[i].scales) + iq;
        const device float* y2 = y1 + 128;
        float4 sumy = {0.f, 0.f, 0.f, 0.f};
        for (short l = 0; l < 8; ++l) {
            yl[l + 0] = y1[l + 0];
            sumy[0] += yl[l + 0];
            yl[l + 8] = y1[l + 32];
            sumy[1] += yl[l + 8];
            yh[l + 0] = y2[l + 0];
            sumy[2] += yh[l + 0];
            yh[l + 8] = y2[l + 32];
            sumy[3] += yh[l + 8];
        }
        for (short row = 0; row < 1; ++row) {
            const device uchar* q2 = q1 + 64;
            sc16[0] = a[0] & kmask1;
            sc16[1] = a[2] & kmask1;
            sc16[2] = ((a[4] >> 0) & kmask2) | ((a[0] & kmask3) >> 2);
            sc16[3] = ((a[4] >> 4) & kmask2) | ((a[2] & kmask3) >> 2);
            float4 acc1 = {0.f};
            float4 acc2 = {0.f};
#pragma unroll
            for (short l = 0; l < 8; ++l) {
                const uchar h = qh[l];
                acc1[0] += yl[l + 0] * (q1[l] & 0x0f);
                acc1[1] += yl[l + 8] * (q1[l] & 0xf0);
                acc1[2] += yh[l + 0] * (q2[l] & 0x0f);
                acc1[3] += yh[l + 8] * (q2[l] & 0xf0);
                acc2[0] += h & hm1 ? yl[l + 0] : 0.f;
                acc2[1] += h & hm2 ? yl[l + 8] : 0.f;
                acc2[2] += h & hm3 ? yh[l + 0] : 0.f;
                acc2[3] += h & hm4 ? yh[l + 8] : 0.f;
            }
            sumf[row] += dh[0] * (sc8[0] * (acc1[0] + 16.f * acc2[0]) + sc8[1] * (acc1[1] / 16.f + 16.f * acc2[1]) +
                                  sc8[4] * (acc1[2] + 16.f * acc2[2]) + sc8[5] * (acc1[3] / 16.f + 16.f * acc2[3])) -
                         dh[1] * (sumy[0] * sc8[2] + sumy[1] * sc8[3] + sumy[2] * sc8[6] + sumy[3] * sc8[7]);
            q1 += row_bytes;
            qh += row_bytes;
            dh += row_bytes / 2;
            a += row_bytes / 2;
        }
        y1 += 4 * 256;
    }
    return sumf[0];
}
/** @brief 冻结block_q6_K的210字节原始布局，half尺度位于偏移208。 */
struct QwenReferenceQ6Block {
    uchar ql[128];   ///< 低四位。
    uchar qh[64];    ///< 高两位。
    char scales[16]; ///< 有符号子组尺度。
    half d;          ///< 全块尺度。
};
static_assert(sizeof(QwenReferenceQ6Block) == 210);
/** @brief Q6_K按冻结block→共享激活→两行顺序计算，保留原始整数提取与half乘加表达式。
 * @param weights 原packed权重。 @param input 原F32激活。 @param output 输出。
 * @param status 本操作错误槽。 @param p 原投影ABI。 @param first 权重首行。
 * @param group 两SIMD行组。 @param simd 组内SIMD。 @param lane SIMD内线程。 */
void tensor_reference_q6_rows(const device uchar* weights, const device float* input, device float* output,
                              device atomic_uint* status, constant QuantizedParams& p, uint first, uint group,
                              uint simd, uint lane) {
    constexpr uchar kmask1 = 0x03, kmask2 = 0x0c, kmask3 = 0x30, kmask4 = 0xc0;
    const int nb = int(p.blocks), first_output = (int(group) * 2 + int(simd)) * 2;
    if (uint(first_output) >= p.rows) {
        return;
    }
    const ulong row_bytes = ulong(p.blocks) * sizeof(QwenReferenceQ6Block);
    const device QwenReferenceQ6Block* x =
        reinterpret_cast<const device QwenReferenceQ6Block*>(weights + (ulong(first) + uint(first_output)) * row_bytes);
    float sumf[2] = {0.f};
    float yl[16];
    const short tid = lane / 2, ix = lane % 2, ip = tid / 8, il = tid % 8, l0 = 4 * il, is = 8 * ip + l0 / 16;
    const short y_offset = 128 * ip + l0, q_offset_l = 64 * ip + l0, q_offset_h = 32 * ip + l0;
    for (int i = ix; i < nb; i += 2) {
        const device uchar* q1 = x[i].ql + q_offset_l;
        const device uchar* q2 = q1 + 32;
        const device uchar* qh = x[i].qh + q_offset_h;
        const device char* sc = x[i].scales + is;
        const device half* dh = &x[i].d;
        const device float* y = input + i * 256 + y_offset;
        for (short l = 0; l < 4; ++l) {
            yl[4 * l + 0] = y[l + 0];
            yl[4 * l + 1] = y[l + 32];
            yl[4 * l + 2] = y[l + 64];
            yl[4 * l + 3] = y[l + 96];
        }
        for (short row = 0; row < 2 && uint(first_output + row) < p.rows; ++row) {
            float4 sums = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
            for (short l = 0; l < 4; ++l) {
                sums[0] += yl[4 * l + 0] * (char((q1[l] & 0xf) | ((qh[l] & kmask1) << 4)) - 32);
                sums[1] += yl[4 * l + 1] * (char((q2[l] & 0xf) | ((qh[l] & kmask2) << 2)) - 32);
                sums[2] += yl[4 * l + 2] * (char((q1[l] >> 4) | ((qh[l] & kmask3) << 0)) - 32);
                sums[3] += yl[4 * l + 3] * (char((q2[l] >> 4) | ((qh[l] & kmask4) >> 2)) - 32);
            }
            sumf[row] += dh[0] * (sums[0] * sc[0] + sums[1] * sc[2] + sums[2] * sc[4] + sums[3] * sc[6]);
            q1 += row_bytes;
            q2 += row_bytes;
            qh += row_bytes;
            sc += row_bytes;
            dh += row_bytes / 2;
        }
    }
    for (int row = 0; row < 2 && uint(first_output + row) < p.rows; ++row) {
        const float result = simd_sum(sumf[row]);
        if (lane == 0) {
            output[first_output + row] = result;
            if (!tensor_reference_finite(result)) {
                atomic_fetch_or_explicit(status, 1u, memory_order_relaxed);
            }
        }
    }
}
/** @brief Q8_0的一个真实SIMD分区：每lane8码，先整数码点积，再块尺度FMA。
 * @param weights 一个输出行。 @param input F32激活。 @param blocks 32项块数。
 * @param lane SIMD编号。 @param simd 四个SIMD分区之一。 @return 未归约累加值。 */
float tensor_reference_q8_lane(const device uchar* weights, const device float* input, uint blocks, uint lane,
                               uint simd) {
    float total = 0.f;
    for (uint block = simd * 8 + lane / 4; block < blocks; block += 32) {
        const device uchar* b = weights + ulong(block) * 34;
        const uint start = (lane % 4) * 8;
        float dot = 0.f;
#pragma unroll
        for (uint i = 0; i < 8; ++i) {
            dot += float(as_type<char>(b[2 + start + i])) * input[block * 32 + start + i];
        }
        total += dot * tensor_reference_half_value(tensor_reference_half_bits(b));
    }
    return total;
}
/** @brief 与冻结host一致的真实行组；Q8四SIMD合并两行，Q4/Q6各SIMD两行，Q5各SIMD一行。
 * @param weights 原权重。 @param input F32激活。 @param output 输出。 @param status 独占操作状态。
 * @param p 原投影ABI。 @param first 已验证权重首行。 @param group 线程组编号。 @param tid 组内线程。
 * @param size 实际线程组尺寸。 @param width SIMD宽度。 @param shared Q8使用的64个共享F32槽。
 */
template <uint Packing>
void tensor_reference_packed_rows(const device uchar* weights, const device float* input, device float* output,
                                  device atomic_uint* status, constant QuantizedParams& p, uint first, uint group,
                                  uint tid, threadgroup float* shared) {
    static_assert(Packing < 4);
    const uint lane = tid % 32, simd = tid / 32;
    if constexpr (Packing == 1) {
        tensor_reference_q4_rows(weights, input, output, status, p, first, group, simd, lane);
    } else if constexpr (Packing == 3) {
        tensor_reference_q6_rows(weights, input, output, status, p, first, group, simd, lane);
    } else if constexpr (Packing == 0) {
        constexpr uint stride = 34;
        const uint first_output = group * 2;
        float partial[2] = {0.f, 0.f};
#pragma unroll
        for (uint row = 0; row < 2; ++row) {
            if (first_output + row < p.rows) {
                const ulong base = (ulong(first) + first_output + row) * p.blocks * stride;
                partial[row] = tensor_reference_q8_lane(weights + base, input, p.blocks, lane, simd);
            }
            if (simd == 0) {
                shared[row * 32 + lane] = 0.f;
            }
            partial[row] = simd_sum(partial[row]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
#pragma unroll
        for (uint row = 0; row < 2; ++row) {
            if (lane == 0) {
                shared[row * 32 + simd] = partial[row];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
#pragma unroll
        for (uint row = 0; row < 2; ++row) {
            const float result = simd_sum(shared[row * 32 + lane]);
            if (lane == 0 && simd == 0 && first_output + row < p.rows) {
                output[first_output + row] = result;
                if (!tensor_reference_finite(result)) {
                    atomic_fetch_or_explicit(status, 1u, memory_order_relaxed);
                }
            }
        }
    } else {
        constexpr uint stride = 176;
        const uint first_output = group * 2 + simd;
        if (first_output < p.rows) {
            const ulong base = (ulong(first) + first_output) * p.blocks * stride;
            const float partial = tensor_reference_q5_lane(weights + base, input, p.blocks, lane);
            const float result = simd_sum(partial);
            if (lane == 0) {
                output[first_output] = result;
                if (!tensor_reference_finite(result)) {
                    atomic_fetch_or_explicit(status, 1u, memory_order_relaxed);
                }
            }
        }
    }
}
