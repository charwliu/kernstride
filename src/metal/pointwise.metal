/** @file
 * @brief 常驻F32残差加法、逐项乘法与标量缩放；复用经过验证的整数IEEE最近偶数运算。
 * @details 由 matvec.metal 在 RMS 算术和 BF16 回写之后包含。
 */
/** @brief 固定32字节逐项参数，与主机布局一致。 */
struct PointwiseParams {
    uint count;       ///< 非空向量长度。
    uint operation;   ///< 零加法，一乘法，二标量缩放。
    uint scalar;      ///< 缩放因子的F32原始位。
    uint reserved[5]; ///< 固定零。
};
static_assert(sizeof(PointwiseParams) == 32, "Pointwise parameter ABI");

enum class PointwiseWriteback : uint {
    f32,
    bf16_in_f32
};

/** @brief 共用 F32 计算，按编译期选择输出舍入，分别保留算术和舍入错误。 */
template <PointwiseWriteback Writeback, bool Native = false>
inline void tensor_pointwise_store(const device uint* left, const device uint* right, device uint* output,
                                   device atomic_uint* status, constant PointwiseParams& p, ulong index,
                                   device atomic_uint* rounding = nullptr) {
    bool valid = p.operation <= 2;
    const uint a = left[index], b = p.operation == 2 ? p.scalar : right[index];
    uint value;
    if constexpr (Native) {
        value = p.operation == 0 ? rms_add_native(a, b, valid) : rms_multiply_native(a, b, valid);
    } else {
        value = p.operation == 0 ? rms_add(a, b, valid) : rms_multiply(a, b, valid);
    }
    if (!valid) {
        atomic_fetch_or_explicit(status, 1u, memory_order_relaxed);
        return;
    }
    if constexpr (Writeback == PointwiseWriteback::bf16_in_f32) {
        bool rounded = true;
        output[index] = bf16_stage_bits(value, rounded);
        if (!rounded) {
            atomic_fetch_or_explicit(rounding, 1u, memory_order_relaxed);
        }
    } else {
        output[index] = value;
    }
}

/** @brief 每线程计算一个独立输出，不改写任何输入；包含F32非正规数和有符号零。
 * @param left 左输入位。 @param right 右输入位，缩放模式不读取。
 * @param output 独立输出位。 @param status 非有限输入/运算标记。 @param p 参数。
 * @param i 元素索引。
 */
kernel void
engine_pointwise_f32_ieee_msl400_v1(const device uint* left [[buffer(0)]], const device uint* right [[buffer(1)]],
                                    device uint* output [[buffer(2)]], device atomic_uint* status [[buffer(3)]],
                                    constant PointwiseParams& p [[buffer(4)]], uint i [[thread_position_in_grid]]) {
    if (i >= p.count) {
        return;
    }
    tensor_pointwise_store<PointwiseWriteback::f32>(left, right, output, status, p, i);
}

/** @brief 固定32字节交错Q/G拆分参数。 */
struct HeadSplitParams {
    uint count;       ///< 每半输出元素数。
    uint width;       ///< 每头每半宽度。
    uint reserved[6]; ///< 固定零。
};
static_assert(sizeof(HeadSplitParams) == 32, "Head split parameter ABI");
/** @brief 同时拆出每头的两半，按整数位复制，不受F32舍入/次正规处理影响。
 * @param input [heads,2,width]源位。 @param first [heads,width]第一半。
 * @param second [heads,width]第二半。 @param status 非有限标记。
 * @param p 布局参数。 @param i 输出索引。 */
template <typename Format>
inline void tensor_split_halves_body(const device typename Format::Word* input, device typename Format::Word* first,
                                     device typename Format::Word* second, device atomic_uint* status,
                                     constant HeadSplitParams& p, uint i) {
    if (i >= p.count) {
        return;
    }
    uint offset = (i / p.width) * (2 * p.width) + i % p.width;
    const auto a = input[offset], b = input[offset + p.width];
    constexpr auto exponent = Format::exponent_mask();
    if ((a & exponent) == exponent || (b & exponent) == exponent) {
        atomic_fetch_or_explicit(status, 1u, memory_order_relaxed);
        return;
    }
    first[i] = a;
    second[i] = b;
}

kernel void
engine_split_interleaved_heads_msl400_v1(const device uint* input [[buffer(0)]], device uint* first [[buffer(1)]],
                                         device uint* second [[buffer(2)]], device atomic_uint* status [[buffer(3)]],
                                         constant HeadSplitParams& p [[buffer(4)]],
                                         uint i [[thread_position_in_grid]]) {
    tensor_split_halves_body<TensorF32>(input, first, second, status, p, i);
}

kernel void
tensor_split_halves_f16_msl400_v1(const device ushort* input [[buffer(0)]], device ushort* first [[buffer(1)]],
                                  device ushort* second [[buffer(2)]], device atomic_uint* status [[buffer(3)]],
                                  constant HeadSplitParams& p [[buffer(4)]], uint i [[thread_position_in_grid]]) {
    tensor_split_halves_body<TensorF16>(input, first, second, status, p, i);
}

kernel void
tensor_split_halves_bf16_msl400_v1(const device ushort* input [[buffer(0)]], device ushort* first [[buffer(1)]],
                                   device ushort* second [[buffer(2)]], device atomic_uint* status [[buffer(3)]],
                                   constant HeadSplitParams& p [[buffer(4)]], uint i [[thread_position_in_grid]]) {
    tensor_split_halves_body<TensorBF16>(input, first, second, status, p, i);
}

struct TensorRowScaleParams {
    uint count{};
    uint width{};
    uint stride{};
    uint reserved[5]{};
};
static_assert(sizeof(TensorRowScaleParams) == 32, "Tensor row scale ABI");

template <bool RoutingProbability>
inline uint tensor_scale_row_value(uint input, uint scale, thread bool& valid) {
    if constexpr (RoutingProbability) {
        valid = valid && scale <= 0x3f800000u;
    }
    return rms_multiply(input, scale, valid);
}

/** @brief 每行选取一个 F32 尺度，保持乘法边界及路由权重检查。 */
template <bool RoutingProbability>
kernel void tensor_scale_rows(const device uint* input [[buffer(0)]], const device uint* scales [[buffer(1)]],
                              device uint* output [[buffer(2)]], device atomic_uint* status [[buffer(3)]],
                              constant TensorRowScaleParams& p [[buffer(4)]], uint i [[thread_position_in_grid]]) {
    if (i >= p.count) {
        return;
    }
    bool valid = true;
    output[i] = tensor_scale_row_value<RoutingProbability>(input[i], scales[ulong(i / p.width) * p.stride], valid);
    if (!valid) {
        atomic_fetch_or_explicit(status, 1u, memory_order_relaxed);
    }
}

template [[host_name("tensor_scale_rows_f32_msl400_v1")]]
kernel void tensor_scale_rows<false>(const device uint*, const device uint*, device uint*, device atomic_uint*,
                                     constant TensorRowScaleParams&, uint);
template [[host_name("tensor_scale_routed_rows_f32_msl400_v1")]]
kernel void tensor_scale_rows<true>(const device uint*, const device uint*, device uint*, device atomic_uint*,
                                    constant TensorRowScaleParams&, uint);
