#include "../tensor_vision.metal"

// Each SIMD group computes one dot product. All lanes use the same block scale.
kernel void audio_dense_int8(device const float4* x [[buffer(0)]], device const char4* w [[buffer(1)]],
                             device float* y [[buffer(2)]], device const float* scales [[buffer(3)]],
                             constant uint4& p [[buffer(7)]], uint i [[thread_position_in_grid]],
                             uint lane [[thread_index_in_simdgroup]]) {
    uint row = i / 32, c = row % p.y, width = p.x / 4;
    float sum = 0;
    for (uint j = lane; j < width; j += 32) {
        uint index = c * width + j;
        sum += dot(x[(row / p.y) * width + j], float4(w[p.z + index])) * scales[p.w + index / 32];
    }
    float value = simd_sum(sum);
    if (!lane) y[row] = value;
}

kernel void audio_dense_mapped(device const float4* x [[buffer(0)]], device const bfloat4* w [[buffer(1)]],
                               device float* y [[buffer(2)]], constant uint4& p [[buffer(7)]],
                               uint i [[thread_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    uint row = i / 32, c = row % p.y, width = p.x / 4;
    float4 sum = 0;
    for (uint j = lane; j < width; j += 32)
        sum += float4(w[p.z + c * width + j]) * x[(row / p.y) * width + j];
    float value = simd_sum(sum.x + sum.y + sum.z + sum.w);
    if (!lane) y[row] = value;
}
