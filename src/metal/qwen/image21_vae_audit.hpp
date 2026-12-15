#pragma once
// Independent FP32 audit of the single-frame Qwen Image decoder.
// Keep the Metal production kernels and their memory layout unchanged.
#include <Accelerate/Accelerate.h>
#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace engine::image21_audit {
using Data = std::vector<float>;
struct Plane {
    int side, channels;
    Data data;
    int area() const {
        return side * side;
    }
    Plane(int s, int c) : side(s), channels(c), data(size_t(s) * s * c) {
    }
};

// FP32 range reduction and Horner coefficients of SLEEF expf4_u10,
// as used by the ARM PyTorch SiLU vector path.
inline float activation_exp(float x) {
    if (std::abs(x) > 87.f) {
        return std::exp(x);
    }
    auto f = [](uint32_t bits) { return std::bit_cast<float>(bits); };
    float n = std::nearbyint(x * f(0x3fb8aa3b));
    float r = std::fma(n, f(0xb5bfbe8e), std::fma(n, f(0xbf317200), x));
    float a = f(0x39502bda);
    for (uint32_t bits : {0x3ab696c9u, 0x3c0888a6u, 0x3d2aaa7au, 0x3e2aaaabu, 0x3f000000u}) {
        a = std::fma(a, r, f(bits));
    }
    return std::ldexp(1.f + std::fma(a, r * r, r), int(n));
}

// ATen ARM exp_u20, see kernels/LICENSE.PyTorch. SDPA uses a
// different exponential approximation from the activation above.
inline float score_exp(float x) {
    if (std::abs(x) > 0x1.5d5e2ap+6f) {
        return activation_exp(x);
    }
    float n = std::round(x * 0x1.715476p+0f);
    float r = std::fma(-n, 0x1.7f7d1cp-20f, std::fma(-n, 0x1.62e4p-1f, x));
    float p = std::fma(r, 0x1.0e4020p-7f, 0x1.573e2ep-5f);
    float q = std::fma(r, 0x1.555e66p-3f, 0x1.fffdb6p-2f);
    q = std::fma(p, r * r, q);
    return std::ldexp(1.f + std::fma(q, r * r, 0x1.ffffecp-1f * r), int(n));
}

template <class Weights, class Trace>
struct Decoder {
    Weights weights;
    Trace trace;

    Plane conv(const std::string& name, const Plane& x, int out, int k = 3, bool up = false) {
        const int side = x.side * (up ? 2 : 1), depth = k * k * x.channels;
        Plane y(side, out);
        const int area = y.area();
        const float* w = weights(name + ".weight", {unsigned(out), unsigned(x.channels), unsigned(k), unsigned(k)});
        const float* b = weights(name + ".bias", {unsigned(out)});
        for (int c = 0; c < out; ++c) {
            std::fill_n(y.data.data() + c * area, area, b[c]);
        }
        Data columns;
        if (k > 1) {
            columns.resize(size_t(depth) * area);
            for (int j = 0; j < depth; ++j) {
                const float* src = x.data.data() + (j / (k * k)) * x.area();
                float* dst = columns.data() + j * area;
                for (int r = 0; r < side; ++r) {
                    int h = r + j / k % k - k / 2;
                    if (h < 0 || h >= side) {
                        continue;
                    }
                    for (int i = 0; i < side; ++i) {
                        int col = i + j % k - k / 2;
                        if (col >= 0 && col < side) {
                            dst[r * side + i] = up ? src[h / 2 * x.side + col / 2] : src[h * x.side + col];
                        }
                    }
                }
            }
        }
        cblas_sgemm(CblasRowMajor,
                    CblasNoTrans,
                    CblasNoTrans,
                    out,
                    area,
                    depth,
                    1.f,
                    w,
                    depth,
                    k == 1 ? x.data.data() : columns.data(),
                    area,
                    1.f,
                    y.data.data(),
                    area);
        trace(name, y);
        return y;
    }

    Plane norm(const std::string& name, const Plane& x, bool activate = true) {
        Plane y(x.side, x.channels);
        const unsigned c = x.channels;
        const float* g = activate ? weights(name + ".gamma", {c, 1, 1, 1}) : weights(name + ".gamma", {c, 1, 1});
        const int n = x.area();
        Data den(n);
        for (int i = 0; i < x.channels; ++i) {
            for (int j = 0; j < n; ++j) {
                float v = x.data[i * n + j];
                den[j] = std::fma(v, v, den[j]);
            }
        }
        for (float& d : den) {
            d = std::max(std::sqrt(d), 1e-12f);
        }
        float scale = float(std::sqrt(double(c)));
        for (int i = 0; i < x.channels; ++i) {
            for (int j = 0; j < n; ++j) {
                y.data[i * n + j] = x.data[i * n + j] / den[j] * scale * g[i];
            }
        }
        trace(name, y);
        if (activate) {
            for (float& v : y.data) {
                v /= 1.f + activation_exp(-v);
            }
        }
        return y;
    }

    static void add(Plane& x, const Plane& skip) {
        for (size_t i = 0; i < x.data.size(); ++i) {
            x.data[i] += skip.data[i];
        }
    }

    Plane residual(const std::string& name, const Plane& x, int c) {
        auto a = conv(name + ".conv1", norm(name + ".norm1", x), c);
        auto y = conv(name + ".conv2", norm(name + ".norm2", a), c);
        if (c == x.channels) {
            add(y, x);
        } else {
            add(y, conv(name + ".conv_shortcut", x, c, 1));
        }
        trace(name, y);
        return y;
    }

    Plane attention(const Plane& x) {
        const std::string p = "decoder.mid_block.attentions.0.";
        const int c = x.channels, n = x.area();
        auto qkv = conv(p + "to_qkv", norm(p + "norm", x, false), 3 * c, 1);
        Data rows(qkv.data.size()), scores(n * n), inv(n);
        for (int i = 0; i < n; ++i) {
            for (int j = 0; j < 3 * c; ++j) {
                rows[i * 3 * c + j] = qkv.data[j * n + i];
            }
        }
        cblas_sgemm(CblasRowMajor,
                    CblasNoTrans,
                    CblasTrans,
                    n,
                    n,
                    c,
                    1.f,
                    rows.data(),
                    3 * c,
                    rows.data() + c,
                    3 * c,
                    0.f,
                    scores.data(),
                    n);
        const float scale = float(1.0 / std::sqrt(double(c)));
        for (float& v : scores) {
            v *= scale;
        }
        for (int i = 0; i < n; ++i) {
            float* row = scores.data() + i * n;
            float peak = *std::max_element(row, row + n);
            float sum[4]{};
            for (int j = 0; j < n; ++j) {
                row[j] = score_exp(row[j] - peak);
                sum[j % 4] += row[j];
            }
            inv[i] = 1.f / ((sum[0] + sum[2]) + (sum[1] + sum[3]));
        }
        Data out(n * c);
        cblas_sgemm(CblasRowMajor,
                    CblasNoTrans,
                    CblasNoTrans,
                    n,
                    c,
                    n,
                    1.f,
                    scores.data(),
                    n,
                    rows.data() + 2 * c,
                    3 * c,
                    0.f,
                    out.data(),
                    c);
        Plane z(x.side, c);
        for (int i = 0; i < n; ++i) {
            for (int j = 0; j < c; ++j) {
                z.data[j * n + i] = out[i * c + j] * inv[i];
            }
        }
        trace(p + "proj.input", z);
        auto y = conv(p + "proj", z, c, 1);
        add(y, x);
        return y;
    }

    Plane decode(Plane x) {
        x = conv("post_quant_conv", x, 64, 1);
        x = conv("decoder.conv_in", x, 1152);
        x = residual("decoder.mid_block.resnets.0", x, 1152);
        x = attention(x);
        x = residual("decoder.mid_block.resnets.1", x, 1152);
        constexpr int dims[] = {1152, 1152, 576, 288, 144};
        for (int block = 0; block < 5; ++block) {
            const std::string p = "decoder.up_blocks." + std::to_string(block);
            int c = dims[block];
            auto y = residual(p + ".resnets.0", x, c);
            for (int j = 1; j < 3; ++j) {
                y = residual(p + ".resnets." + std::to_string(j), y, c);
            }
            if (block < 4) {
                y = conv(p + ".upsampler.resample.1", y, c, 3, true);
                int factor = block < 3 ? 8 : 4;
                for (int i = 0; i < c; ++i) {
                    for (int r = 0; r < y.side; ++r) {
                        for (int j = 0; j < y.side; ++j) {
                            int offset = factor - 4 + r % 2 * 2 + j % 2;
                            int chan = (i * factor + offset) / (c * factor / x.channels);
                            y.data[i * y.area() + r * y.side + j] += x.data[chan * x.area() + r / 2 * x.side + j / 2];
                        }
                    }
                }
            }
            trace(p, y);
            x = std::move(y);
        }
        return conv("decoder.conv_out", norm("decoder.norm_out", x), 4);
    }
};
} // namespace engine::image21_audit
