/** @file @brief 参考 F32 与整数张量投影共用的派发参数。 */
struct TensorPackedParams {
    QuantizedParams projection;
    uint tokens;
    uint slots;
    uint experts;
    uint activation_slots;
};
static_assert(sizeof(TensorPackedParams) == 48);
