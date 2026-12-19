#include <CommonCrypto/CommonDigest.h>
#include <CoreGraphics/CoreGraphics.h>
#include <ImageIO/ImageIO.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <optional>
#include <random>
#include <sstream>
#include <unistd.h>
#include <zlib.h>
#include "../../model/image21_checkpoint.hpp"
#include "../tensor_vit.hpp"
#include "image21_vae_audit.hpp"
#include "image_runtime.hpp"
#include "kernstride/comparison_fixture.hpp"
#include "kernstride/generation_metrics.hpp"
#include "kernstride/qwen_tokenizer.hpp"

namespace engine {
namespace {
    namespace fs = std::filesystem;
    using namespace std;
    using gpu::ensure;
    using U = unsigned;
    using Shape = vector<uint64_t>;
    using Clock = chrono::steady_clock;
    template <class T>
    T take(Result<T> r) {
        if (!r) {
            fail_owned(std::move(r).error());
        }
        return std::move(*r);
    }
    uint16_t bf(float x) {
        auto bits = bit_cast<uint32_t>(x);
        return uint16_t((bits + 0x7fff + ((bits >> 16) & 1)) >> 16);
    }
    float rounded(float x) {
        return bit_cast<float>(uint32_t(bf(x)) << 16);
    }
    double elapsed(Clock::time_point start) {
        return chrono::duration<double>(Clock::now() - start).count();
    }
    void check(bool ok, string msg) {
        require(ok, ErrorCode::invalid_argument, msg);
    }
    struct ImageGenerationRequest : kernstride::ImageEditingRequest, image::Callbacks {};
    using ImageResult = image::Result;
    void cancel(const ImageGenerationRequest& q) {
        if (q.cancelled && q.cancelled()) {
            fail(ErrorCode::invalid_argument, "Image request cancelled");
        }
    }
    struct Checkpoint : image21::Weights {
        string identity;
        image::Verify verify;
        gpu::detail::TensorDispatchPlan dit_plan;
        double load_seconds = 0;
        Checkpoint(const fs::path& root, string id) : Weights(root), identity(std::move(id)) {}
    };
    vector<float> schedule(const ImageGenerationRequest& q) {
        if (!q.sigmas.empty()) {
            auto& s = q.sigmas;
            check(s.size() >= 2 && s.size() <= 1001 && s.front() <= 1 && s.back() == 0,
                  "Expected effective sigmas ending in zero");
            for (size_t i = 1; i < s.size(); ++i) {
                check(s[i - 1] > s[i], "Sigmas must decrease");
            }
            return s;
        }
        check(q.steps && q.steps <= 1000, "Invalid step count");
        // FlowMatch casts the linear grid to float before the shift. Preserve
        // the two float divisions in the terminal stretch as well.
        const float a = exp(0.5 + 0.4 * (double(q.width * q.height / 256) - 256) / 7936);
        vector<float> s;
        for (U i = 0; i < q.steps; ++i) {
            const float t = float(double(q.steps - i) / q.steps);
            s.push_back(a / (a + (1.f / t - 1.f)));
        }
        if (s.size() > 1) {
            const float scale = (1.f - s.back()) / 0.98f;
            for (auto& t : s) {
                t = 1.f - (1.f - t) / scale;
            }
        }
        s.push_back(0);
        return s;
    }
    struct Media {
        U w, h;
        vector<unsigned char> pixels;
        U slots() const {
            return w * h / 1024;
        }
    };
    template <class T>
    auto owned(T obj) {
        ensure(obj, "Failed to decode image");
        return unique_ptr<remove_pointer_t<T>, decltype(&CFRelease)>(obj, CFRelease);
    }
    Media load_image(const fs::path& file, U resolution, size_t index) {
        const auto field = "image[" + std::to_string(index) + "]";
        auto decoded = [&](auto value) {
            check(value != nullptr, field);
            return owned(value);
        };
        auto url = owned(CFURLCreateFromFileSystemRepresentation(
            nullptr, reinterpret_cast<const UInt8*>(file.c_str()), file.string().size(), false));
        auto src = decoded(CGImageSourceCreateWithURL(url.get(), nullptr));
        auto props = decoded(CGImageSourceCopyPropertiesAtIndex(src.get(), 0, nullptr));
        auto extent = [&](CFStringRef key) {
            auto number = static_cast<CFNumberRef>(CFDictionaryGetValue(props.get(), key));
            int n = 0;
            check(number && CFGetTypeID(number) == CFNumberGetTypeID() &&
                      CFNumberGetValue(number, kCFNumberIntType, &n) && n > 0,
                  field);
            return uint64_t(n);
        };
        check(extent(kCGImagePropertyPixelWidth) * extent(kCGImagePropertyPixelHeight) <= 64000000, field);
        auto img = decoded(CGImageSourceCreateImageAtIndex(src.get(), 0, nullptr));
        double w = CGImageGetWidth(img.get()), h = CGImageGetHeight(img.get());
        check(w * h <= 64000000 && w * h > 0, field);
        double ratio = sqrt(w / h);
        Media m{U(nearbyint(resolution * ratio / 32)) * 32, U(nearbyint(resolution / ratio / 32)) * 32, {}};
        check(m.w && m.h && m.w <= 4096 && m.h <= 4096 && m.slots() >= 64 && m.slots() <= 1800, field);
        m.pixels.resize(m.w * m.h * 4);
        auto space = owned(CGColorSpaceCreateWithName(kCGColorSpaceSRGB));
        auto ctx = owned(CGBitmapContextCreate(m.pixels.data(),
                                               m.w,
                                               m.h,
                                               8,
                                               m.w * 4,
                                               space.get(),
                                               U(kCGImageAlphaPremultipliedLast) | U(kCGBitmapByteOrder32Big)));
        CGContextSetInterpolationQuality(ctx.get(), kCGInterpolationHigh);
        CGContextDrawImage(ctx.get(), CGRectMake(0, 0, m.w, m.h), img.get());
        for (size_t i = 0; i < m.pixels.size(); i += 4) {
            U a = m.pixels[i + 3];
            if (a) {
                for (U c = 0; c < 3; c++) {
                    m.pixels[i + c] = min(255u, (m.pixels[i + c] * 255 + a / 2) / a);
                }
            }
        }
        return m;
    }
    string normalize_prompt(string_view s) {
        check(json::valid_utf8(s), "Expected UTF-8 prompt");
        if (s.empty()) {
            return {};
        }
        auto input = owned(CFStringCreateWithBytes(
            nullptr, reinterpret_cast<const UInt8*>(s.data()), s.size(), kCFStringEncodingUTF8, false));
        auto value = owned(CFStringCreateMutableCopy(nullptr, 0, input.get()));
        CFStringNormalize(value.get(), kCFStringNormalizationFormC);
        auto count = CFStringGetLength(value.get());
        string result(CFStringGetMaximumSizeForEncoding(count, kCFStringEncodingUTF8), 0);
        CFIndex written = 0;
        check(CFStringGetBytes(value.get(),
                               CFRangeMake(0, count),
                               kCFStringEncodingUTF8,
                               0,
                               false,
                               reinterpret_cast<UInt8*>(result.data()),
                               result.size(),
                               &written) == count,
              "Cannot normalize image prompt");
        result.resize(written);
        return result;
    }
    struct Prompt {
        vector<U> ids, offsets;
        U drop;
        unsigned rows() const {
            return ids.size() - drop;
        }
        Prompt(const QwenTokenizer& tok, string_view prompt, const vector<Media>& images) {
            auto append = [&](string_view s) {
                auto tokens = take(tok.encode(s, false));
                ids.insert(ids.end(), tokens.begin(), tokens.end());
            };
            ids.push_back(151644);
            append("system\nComprehend and analyze the provided prompt.");
            ids.push_back(151645);
            append("\n");
            drop = ids.size();
            ids.push_back(151644);
            string user = "user\n";
            for (U i = 0; i < images.size(); i++) {
                append((i ? " " : user) + "<image" + to_string(i + 1) + ">");
                ids.push_back(151652);
                offsets.push_back(ids.size());
                ids.insert(ids.end(), images[i].slots(), 151655);
                ids.push_back(151653);
            }
            append((images.empty() ? user : "") + normalize_prompt(prompt));
            ids.push_back(151645);
            append("\n");
            ids.push_back(151644);
            append("assistant\n");
            check(ids.size() <= image21::condition_limit, "Qwen3-VL condition exceeds 8192 tokens");
        }
    };
    struct Positions {
        vector<float> angles;
        vector<U> ends;
        U cursor = 0;
        bool ordered_phase = false;
        // Fixed DiT axes (16, 56, 56). Generate with the ARM vector power:
        // 1 / torch.pow(10000, torch.arange(n, dtype=torch.float32) / n).
        // Scalar powf differs by one ULP for a spatial frequency.
        static constexpr float temporal[8] = {1.f,
                                              0.316227764f,
                                              0.100000001f,
                                              0.0316227786f,
                                              0.00999999978f,
                                              0.00316227786f,
                                              0.00100000005f,
                                              0.000316227786f};
        static constexpr float spatial[28] = {1.f,
                                              0.719685674f,
                                              0.517947435f,
                                              0.372759372f,
                                              0.268269569f,
                                              0.193069771f,
                                              0.138949543f,
                                              0.100000001f,
                                              0.0719685555f,
                                              0.0517947488f,
                                              0.0372759365f,
                                              0.026826961f,
                                              0.0193069763f,
                                              0.0138949566f,
                                              0.00999999978f,
                                              0.00719685806f,
                                              0.0051794732f,
                                              0.00372759346f,
                                              0.0026826961f,
                                              0.00193069829f,
                                              0.00138949521f,
                                              0.00100000005f,
                                              0.000719685806f,
                                              0.000517947308f,
                                              0.000372759328f,
                                              0.000268269592f,
                                              0.000193069805f,
                                              0.00013894953f};
        void row(int t, int y, int x, bool vl, U end) {
            ends.push_back(end);
            for (U j = 0; j < 64; j++) {
                U axis = vl ? (j < 60 ? j % 3 : 0) : j < 8 ? 0 : j < 36 ? 1 : 2;
                U pair = vl ? j : j - (axis == 0 ? 0 : axis == 1 ? 8 : 36), dim = vl ? 64 : axis ? 28 : 8;
                // Qwen3-VL takes the reciprocal after the FP32 power.
                const float frequency = vl              ? 1.f / pow(5000000.f, float(pair) / dim)
                                        : ordered_phase ? (axis ? spatial[pair] : temporal[pair])
                                                        : pow(10000.f, -float(pair) / dim);
                float angle = (axis == 0 ? t : axis == 1 ? y : x) * frequency;
                angles.push_back(ordered_phase ? float(cos(double(angle))) : cos(angle));
                angles.push_back(ordered_phase ? float(sin(double(angle))) : sin(angle));
            }
        }
        void text(U n, bool vl) {
            for (U i = 0; i < n; i++, cursor++) {
                row(cursor, cursor, cursor, vl, ends.size() + 1);
            }
        }
        void image(U w, U h, bool vl) {
            U end = ends.size() + w * h;
            for (int y = 0; y < int(h); ++y) {
                for (int x = 0; x < int(w); ++x) {
                    row(cursor,
                        vl ? int(cursor) + y : y - int((h + 1) / 2),
                        vl ? int(cursor) + x : x - int((w + 1) / 2),
                        vl,
                        vl ? ends.size() + 1 : end);
                }
            }
            cursor += max(w, h);
        }
    };
    constexpr size_t audit_workspace = 512ull << 20;
    enum class VaeAudit { none, ordered, metal };

    struct Pipeline : gpu::ImageTensor {
        string_view dot_mode;
        VaeAudit vae_audit = VaeAudit::none;
        const ImageGenerationRequest& request;
        Checkpoint& model;
        const vector<Media>& images;
        const Container* component = nullptr;
        map<string, View> weights;
        map<string, ProjectionWeight> projections;
        bool calibrate = gpu::image_flag("KS_IMAGE_CALIBRATE");
        struct Moments {
            View sum;
            uint64_t rows = 0;
        };
        map<string, Moments> moments;
        void observe(const string& key, View input, U rows, U k) {
            if (!calibrate) {
                return;
            }
            auto& m = moments[key];
            if (!m.sum) {
                m.sum = upload(vector<float>(k, 0));
            }
            ensure(m.sum->length() == k * 4 && input->length() >= size_t(rows) * k * 2, "Calibration extent");
            run("tensor_image_moments", {input, m.sum}, {rows, k}, k);
            m.rows += rows;
        }
        void write_moments(const fs::path& path) {
            ostringstream records;
            records.exceptions(ios::failbit | ios::badbit);
            records.imbue(locale::classic());
            records << setprecision(9);
            for (const auto& [key, m] : moments) {
                records << key << ' ' << m.rows;
                auto data = static_cast<const float*>(m.sum->contents());
                for (size_t i = 0; i < m.sum->length() / 4; ++i) {
                    check(isfinite(data[i]) && data[i] >= 0, "Invalid calibration sum " + key);
                    records << ' ' << data[i];
                }
                records << '\n';
            }
            const auto payload = records.view();
            const auto digest = take(validation::content_sha256(as_bytes(span(payload))));
            ofstream f;
            f.exceptions(ios::failbit | ios::badbit);
            f.open(path, ios::binary);
            f.imbue(locale::classic());
            f << "# kernstride-image-moments-v2 " << model.identity << ' ' << moments.size() << ' ' << digest << '\n'
              << payload;
            f.close();
        }
        View stats;
        vector<double> step_times;
        bool plan_hit = false;
        U replay_steps = 0;
        bool audit = false;
        int shard = -1;
        fs::path reference;
        void dump(const string& key, const void* data, size_t bytes) const {
            if (reference.empty()) {
                return;
            }
            ofstream file;
            file.exceptions(ios::badbit | ios::failbit);
            file.open(reference / (key + ".raw"), ios::binary);
            file.write(static_cast<const char*>(data), bytes);
            file.close();
        }
        vector<pair<string, View>> taps;
        ostringstream hashes;
        size_t tap_bytes = 0;
        void digest(const string& key, View x) {
            if (!audit) {
                return;
            }
            auto bytes = span(static_cast<const byte*>(x->contents()), x->length());
            if (key == "vae.pixels") {
                for (float v : span(static_cast<const float*>(x->contents()), x->length() / 4)) {
                    ensure(isfinite(v), "Non-finite VAE audit output");
                }
            } else {
                for (auto v : span(static_cast<const uint16_t*>(x->contents()), x->length() / 2)) {
                    ensure((v & 0x7f80) != 0x7f80, "Non-finite BF16 audit output");
                }
            }
            dump(key, bytes.data(), bytes.size());
            hashes << key << " " << bytes.size() << " " << take(validation::content_sha256(bytes)) << "\n";
        }
        View snapshot(View x) {
            ensure(x->length() <= audit_workspace - tap_bytes, "Image audit workspace exceeded");
            tap_bytes += x->length();
            auto saved = temp(x->length());
            copy(x, saved, x->length() / 2);
            return saved;
        }
        void tap(const string& key, View x) {
            if (!audit) {
                return;
            }
            auto saved = snapshot(x);
            taps.emplace_back(key, saved);
        }
        void flush_taps(const string& stage, bool keep = false) {
            for (auto& [key, x] : taps) {
                digest(stage + key, x);
            }
            if (!keep) {
                taps.clear();
                tap_bytes = 0;
            }
        }
        Pipeline(const ImageGenerationRequest& q, Checkpoint& ck, const vector<Media>& refs) :
            request(q), model(ck), images(refs) {
            stats = upload(ck.stats);
        }
        void select(const Container& c) {
            mma_weights.clear();
            weights.clear();
            projections.clear();
            arena->clear();
            component = &c;
        }
        const Tensor& tensor(const string& key, const Shape& shape, DType type = DType::bf16) {
            auto it = component->tensors.find(key);
            require(it != component->tensors.end() && it->second.shape == shape &&
                        it->second.dtype == (component == &model.vae ? DType::f32 : type),
                    ErrorCode::invalid_format,
                    "Missing or incompatible tensor " + key);
            return it->second;
        }
        View get(const string& key, const Shape& shape) {
            const auto& t = tensor(key, shape);
            auto& v = weights[key];
            if (!v) {
                v = upload(t.data().data(), t.bytes);
            }
            return v;
        }
        const ProjectionWeight& projection(const string& key, U k, U n) {
            const bool packed = model.mlx && component->tensors.contains(key + ".scales");
            const auto& t = packed ? tensor(key + ".weight", {n, k / 8}, DType::u32) : tensor(key + ".weight", {n, k});
            auto& w = projections[key];
            if (!w.view) {
                w = projection_weight(t);
                if (packed) {
                    check(k % 64 == 0, "Unaligned MLX projection " + key);
                    w.scales = get(key + ".scales", {n, k / 64});
                    w.biases = get(key + ".biases", {n, k / 64});
                }
            }
            return w;
        }
        // Diagnostic replays must not contribute additional calibration rows.
        View audit_fc(const string& key, View x, U rows, U k, U n) {
            return project_weight(x, projection(key, k, n), rows, k, n);
        }
        View fc(const string& key, View x, U rows, U k, U n, U activation = 0, bool bias = false, View skip = {}) {
            observe(key, x, rows, k);
            return project_weight(
                x, projection(key, k, n), rows, k, n, activation, bias ? get(key + ".bias", {n}) : View{}, skip);
        }
        struct Geometry {
            View phase, ends;
            U rows;
        };
        Geometry geometry(const Positions& p) {
            return {upload(p.angles), upload(p.ends), U(p.ends.size())};
        }
        using Features = array<View, 4>;
        Features vision(const Media& m) {
            U w = m.w / 16, h = m.h / 16, n = w * h;
            vector<uint16_t> patch(n * 1536);
            for (U r = 0; r < n; r++) {
                U x = (r / 4 % (w / 2) * 2 + r % 2) * 16, y = (r / 4 / (w / 2) * 2 + r / 2 % 2) * 16;
                for (U j = 0; j < 1536; j++) {
                    auto p = &m.pixels[((y + j / 16 % 16) * m.w + x + j % 16) * 4];
                    float val = 255 - (255 - p[j / 512]) * p[3] / 255.f;
                    patch[r * 1536 + j] = bf(val / 127.5f - 1);
                }
            }
            const gpu::ViTConfig<3> config{model.mlx ? "vision_tower." : "model.visual.",
                                           {gpu::PatchOrder::CTHW, gpu::PatchOrder::CTHW},
                                           4096,
                                           {8, 16, 24},
                                           model.mlx};
            const gpu::PatchGrid grid{upload(patch), w, h, gpu::PatchOrder::CTHW};
            return gpu::encode_vit(*this, *this, config, std::span(&grid, 1));
        }
        // Condition once using the reference reduction order. Keep the large
        // repeated denoising GEMMs on the tiled Q4 path.
        bool calibrated_q4() const {
            return model.mlx && !model.panels && dot_mode.empty();
        }
        View encode(const Prompt& p, const vector<Features>& features, const string& branch) {
            U n = p.ids.size();
            const auto mode = std::getenv("KS_IMAGE_BF16_EXP");
            const bool bf16_exp = n <= 64 && (mode ? string_view(mode) == "1" : (default_ordered || calibrated_q4()));
            const string_view dot32 = n <= 64 ? dot_mode : string_view{};
            const bool all = (n <= 64 && (default_ordered || calibrated_q4())) || dot32 == "all" || dot32 == "dit" ||
                             dot32 == "dit_input" || dot32 == "dit_proj" || dot32 == "dit_mlp" || dot32 == "dit_reduce";
            const bool ordered_mlp = all || dot32 == "mlp";
            const U attention_layers = all || (model.mlx && !reference.empty()) ? 36 : 16;
            auto text_norm = [&](View input, const string& name) {
                auto gain = get(name, {4096});
                return all ? rms_ordered(input, gain, n, 4096) : norm(input, gain, n, 4096);
            };
            string base = model.mlx ? "language_model.model." : "model.language_model.";
            View x;
            if (!model.mlx) {
                const auto& emb = tensor(base + "embed_tokens.weight", {151936, 4096});
                x = {make_shared<gpu::Buffer>(buffer(n * 8192))};
                for (U i = 0; i < n; i++) {
                    check(p.ids[i] < 151936, "Invalid image token");
                    memcpy(static_cast<byte*>(x->contents()) + i * 8192, emb.data().data() + p.ids[i] * 8192, 8192);
                }
            }
            Positions pos;
            U at = 0;
            for (U i = 0; i < images.size(); i++) {
                pos.text(p.offsets[i] - at, true);
                pos.image(images[i].w / 32, images[i].h / 32, true);
                at = p.offsets[i] + images[i].slots();
            }
            pos.text(n - at, true);
            dump("ids", p.ids.data(), n * sizeof(U));
            dump("causal_ends", pos.ends.data(), n * sizeof(U));
            dump("phase", pos.angles.data(), pos.angles.size() * sizeof(float));
            auto g = geometry(pos);
            View out = temp(p.rows() * 8192);
            batch([&] {
                if (model.mlx) {
                    x = gather_q4(projection(base + "embed_tokens", 4096, 151936), 4096, 151936, p.ids);
                }
                for (U i = 0; i < features.size(); i++) {
                    copy(features[i][0], x, images[i].slots() * 4096, 0, p.offsets[i] * 4096);
                }
                tap("embedding", x);
                for (U i = 0; i < 36; i++) {
                    cancel(request);
                    auto b = base + "layers." + to_string(i) + ".", a = b + "self_attn.";
                    auto z = text_norm(x, b + "input_layernorm.weight");
                    // Observe the actual fused residual boundaries without splitting projections.
                    const bool inspect = !reference.empty();
                    const bool inspect_mlp = inspect && (i == 0 || i == 16 || i == 34 || ordered_mlp || model.mlx);
                    auto trace = [&](string_view op, const View& value) {
                        if (inspect &&
                            (i == 0 ||
                             (i < attention_layers && (op == "input_norm" || op == "q_proj" || op == "k_proj" ||
                                                       op == "q_norm" || op == "k_norm")) ||
                             (inspect_mlp && (op == "gate" || op == "up" || op == "down")) || op == "q_rope" ||
                             op == "k_rope" || op == "v_proj" || op == "attention" || op == "alternative" ||
                             op == "attention_residual" || op == "post_norm" || op == "swiglu")) {
                            tap("layer." + to_string(i) + "." + string(op), value);
                        }
                    };
                    if (inspect && i < attention_layers && !model.mlx) {
                        for (auto name : {"q", "k", "v", "o"}) {
                            const auto& w = tensor(a + name + "_proj.weight",
                                                   {name[0] == 'q' || name[0] == 'o' ? 4096u : 1024u, 4096});
                            auto hash = take(validation::content_sha256(w.data()));
                            dump("layer." + to_string(i) + "." + name + "_weight_sha256", hash.data(), hash.size());
                        }
                    }
                    trace("input_norm", z);
                    const bool ordered_down = ordered_mlp || (i == 0 && dot32 == "down0");
                    const bool ordered_output =
                        i < attention_layers && (dot32 == "qkvo" || dot32 == "mlp0" || dot32 == "down0" || ordered_mlp);
                    const bool qkv = ordered_output || (i < attention_layers && dot32 == "qkv");
                    auto proj = [&](string key, U heads) {
                        auto name = a + key + "_proj";
                        const bool ordered =
                            qkv || (i < attention_layers &&
                                    (key == "k" ? dot32 == "k" || dot32 == "kq" : key == "q" && dot32 == "kq"));
                        if (ordered) {
                            observe(name, z, n, 4096);
                        }
                        auto y = ordered ? project_dot32(z, projection(name, 4096, heads * 128), n, 4096, heads * 128)
                                         : fc(name, z, n, 4096, heads * 128);
                        if (inspect) {
                            trace(key + "_proj", y);
                        }
                        if (key == "v") {
                            return y;
                        }
                        auto gain = get(a + key + "_norm.weight", {128});
                        y = qkv ? rms_ordered(y, gain, n * heads, 128) : norm(y, gain, n * heads, 128);
                        if (inspect) {
                            trace(key + "_norm", y);
                        }
                        rotate(y, g.phase, n, heads, /*split=*/true, /*bf16_products=*/true);
                        if (inspect) {
                            trace(key + "_rope", y);
                        }
                        return y;
                    };
                    auto q = proj("q", 32), k = proj("k", 8), v = proj("v", 8);
                    auto attended = attention(q, {k, v}, g.ends, n, 32, 8, {}, 0, false, bf16_exp, qkv);
                    if (inspect && n <= 64) {
                        trace("alternative", attention(q, {k, v}, g.ends, n, 32, 8, {}, 0, false, !bf16_exp));
                    }
                    trace("attention", attended);
                    const auto output_name = a + "o_proj";
                    if (ordered_output) {
                        observe(output_name, attended, n, 4096);
                        auto w = projection(output_name, 4096, 4096);
                        if (inspect) {
                            tap("layer." + to_string(i) + ".o_proj", project_dot32(attended, w, n, 4096, 4096));
                        }
                        x = project_dot32(attended, w, n, 4096, 4096, x);
                    } else {
                        if (inspect && i < attention_layers) {
                            tap("layer." + to_string(i) + ".o_proj", audit_fc(output_name, attended, n, 4096, 4096));
                        }
                        x = fc(output_name, std::move(attended), n, 4096, 4096, 0, false, x);
                    }
                    trace("attention_residual", x);
                    z = text_norm(x, b + "post_attention_layernorm.weight");
                    trace("post_norm", z);
                    auto mlp_input = [&](const string& part) {
                        auto name = b + "mlp." + part + "_proj";
                        if (!ordered_down && (i != 0 || dot32 != "mlp0")) {
                            return fc(name, z, n, 4096, 12288);
                        }
                        observe(name, z, n, 4096);
                        return project_dot32(z, projection(name, 4096, 12288), n, 4096, 12288);
                    };
                    auto gate = mlp_input("gate");
                    trace("gate", gate);
                    {
                        auto up = mlp_input("up");
                        trace("up", up);
                        silu(gate, up, ordered_mlp);
                    }
                    trace("swiglu", gate);
                    if (inspect_mlp && !model.mlx) {
                        for (string name : {"gate", "up", "down"}) {
                            const auto& w = tensor(b + "mlp." + name + "_proj.weight",
                                                   name == "down" ? Shape{4096, 12288} : Shape{12288, 4096});
                            auto hash = take(validation::content_sha256(w.data()));
                            dump("layer." + to_string(i) + "." + name + "_sha256", hash.data(), hash.size());
                        }
                    }
                    const auto down_name = b + "mlp.down_proj";
                    if (ordered_down) {
                        observe(down_name, gate, n, 12288);
                        auto w = projection(down_name, 12288, 4096);
                        if (inspect_mlp) {
                            trace("down", project_dot32(gate, w, n, 12288, 4096));
                        }
                        x = project_dot32(gate, w, n, 12288, 4096, x);
                    } else {
                        if (inspect_mlp) {
                            trace("down", audit_fc(down_name, gate, n, 12288, 4096));
                        }
                        x = fc(down_name, gate, n, 12288, 4096, 0, false, x);
                    }
                    if (i < 3) {
                        for (U j = 0; j < features.size(); j++) {
                            add(x, features[j][i + 1], p.offsets[j] * 4096);
                        }
                    }
                    tap("layer." + to_string(i), x);
                }
                // Pre-final-norm hidden states, excluding only the system message.
                copy(x, out, p.rows() * 4096, p.drop * 4096);
            });
            flush_taps("text." + branch);
            digest("text." + branch + "condition", out);
            return out;
        }
        struct Condition {
            string branch;
            Geometry target;
            U count;
            array<KV, 32> layers;
        };
        struct Modulation {
            View blocks, final_scale;
        };
        View time_input;
        void update_time(float sigma) {
            float t = rounded(rounded(1000 * sigma) / 1000) * 1000;
            vector<uint16_t> times(256);
            for (U i = 0; i < 128; i++) {
                float u = t * exp(-log(10000.f) * i / 128);
                times[i] = bf(cos(u));
                times[128 + i] = bf(sin(u));
            }
            if (!time_input) {
                time_input = upload(times);
            } else {
                memcpy(time_input->contents(), times.data(), times.size() * 2);
            }
        }
        map<string, Dot32Matrix> mma_weights;
        map<string, ProjectionWeight> decoder_weights;
        NS::SharedPtr<MTL::ResidencySet> decoder_residency;
        uint64_t allocation_limit = 0;
        double vae_prepare_seconds = 0;
        ~Pipeline() {
            if (decoder_residency) {
                decoder_residency->endResidency();
            }
        }
        void prepare_decoder() {
            // Only use spare headroom in the existing plan. Never stage upload copies.
            if (!device->hasUnifiedMemory() || gpu::image_flag("KS_IMAGE_COPY_WEIGHTS")) {
                return;
            }
            if (auto mode = std::getenv("KS_IMAGE_VAE_PREFETCH"); mode && string_view(mode) == "0") {
                return;
            }
            if (vae_audit == VaeAudit::ordered) {
                return;
            }
            auto start = Clock::now();
            auto desc = NS::TransferPtr(MTL::ResidencySetDescriptor::alloc()->init());
            NS::Error* error = nullptr;
            auto set = NS::TransferPtr(device->newResidencySet(desc.get(), &error));
            if (!set || error) {
                return;
            }
            for (const auto& name : model.decoder_convolutions) {
                const auto& t = model.vae.tensors.at(name);
                if (t.bytes < (1u << 20)) {
                    continue;
                }
                if (device->currentAllocatedSize() + t.bytes + 2 * getpagesize() > allocation_limit) {
                    break;
                }
                auto w = try_map_weight(t);
                if (!w.mapped) {
                    continue;
                }
                set->addAllocation(w.view.storage->get());
                decoder_weights.emplace(name, std::move(w));
            }
            if (decoder_weights.empty()) {
                return;
            }
            set->commit();
            set->requestResidency();
            decoder_residency = std::move(set);
            vae_prepare_seconds = elapsed(start);
        }
        bool use_mma = false, default_ordered = false;
        double mma_prepare_seconds = 0;
        void prepare_mma() {
            auto start = Clock::now();
            batch(
                [&] {
                    image21::for_mma([&](const string& key, U n, U k) {
                        cancel(request);
                        mma_weights.emplace(key, pack_dot32_matrix(projection(key, k, n), k, n));
                    });
                },
                nullptr,
                [&] { prepare_decoder(); });
            mma_prepare_seconds = elapsed(start);
        }
        void include_target_weights() {
            // Prefix evaluation ends after K/V in the final block. Include the
            // remaining matrices in this submission so the first step need
            // not fault their pages. The command buffer owns the residency.
            auto desc = NS::TransferPtr(MTL::ResidencySetDescriptor::alloc()->init());
            NS::Error* error = nullptr;
            auto set = NS::TransferPtr(device->newResidencySet(desc.get(), &error));
            if (!set || error) {
                return;
            }
            for (const auto& [key, w] : mma_weights) {
                if (key.starts_with("transformer_blocks.31.") && !key.ends_with(".to_k") && !key.ends_with(".to_v")) {
                    set->addAllocation(w.packed.storage->get());
                }
            }
            set->commit();
            commands->useResidencySet(set.get());
        }
        void map_mma() {
            // Map even the last block's Q/O and MLP, which the prefix skips.
            image21::for_mma([&](const string& key, U n, U k) {
                cancel(request);
                const auto& t = model.dit.tensors.at(key + ".dot32");
                auto w = mapped_weight(t);
                mma_weights.emplace(key, Dot32Matrix{w.view, k, n, w.offset});
            });
        }
        struct ProjectionRows {
            Dot32Rows dot;
            Dot32MmaRows mma;
        };
        View prefix_fc(const string& key, View x, U rows, U k, U n, bool ordered, ProjectionRows* reuse = nullptr) {
            if (!ordered) {
                return fc(key, x, rows, k, n);
            }
            observe(key, x, rows, k);
            if (model.direct_mma || use_mma) {
                if (auto it = mma_weights.find(key); it != mma_weights.end()) {
                    return project_dot32_mma(x, it->second, rows, reuse ? &reuse->mma : nullptr);
                }
            }
            return project_dot32(
                x, projection(key, k, n), rows, k, n, {}, reuse ? &reuse->dot : nullptr, short_q4_target && rows <= 64);
        }
        string_view prefix_order(U rows) const {
            if (default_ordered) {
                return "dit_reduce";
            }
            if (model.panels || dot_mode.empty()) {
                return "";
            }
            if (rows <= 64 || (rows <= 4096 && dot_mode == "dit_reduce")) {
                return dot_mode;
            }
            return "";
        }
        string_view condition_order(U rows) const {
            return rows <= 64 && calibrated_q4() ? "dit_reduce" : prefix_order(rows);
        }
        Modulation modulate(float sigma, bool prefix, bool ordered = false) {
            update_time(sigma);
            string p = model.mlx ? "time_text_embed." : "time_text_embed.timestep_embedder.";
            auto trace = [&](const string& name, View v) {
                if (prefix && !reference.empty()) {
                    tap(name, v);
                }
            };
            trace("time", time_input);
            auto x = prefix_fc(p + "linear_1", time_input, 1, 256, 4096, ordered);
            trace("time_fc1", x);
            silu(x);
            trace("time_act1", x);
            x = prefix_fc(p + "linear_2", x, 1, 4096, 4096, ordered);
            trace("time_fc2", x);
            silu(x);
            trace("time_act2", x);
            return {prefix_fc(model.mlx ? "modulation.0" : "modulation.1", x, 1, 4096, 16384, ordered),
                    prefix ? View{} : prefix_fc("norm_out.linear", x, 1, 4096, 4096, ordered)};
        }
        View transform(View x, const Geometry& g, Condition& cache, const Modulation& scales,
                       bool ordered_target = false) {
            U n = g.rows;
            const auto& [mod, final_scale] = scales;
            const bool prefix = !final_scale;
            const auto mode = prefix            ? condition_order(n)
                              : short_q4_target ? string_view("dit_reduce")
                              : ordered_target  ? prefix_order(n)
                                                : string_view{};
            const bool calibrated = !prefix && calibrated_q4();
            const bool dot = mode == "dit_proj" || mode == "dit_mlp" || mode == "dit_reduce";
            const bool reduce = mode == "dit_reduce";
            const bool ordered = dot || mode == "dit" || mode == "dit_input";
            for (U i = 0; i < cache.layers.size(); i++) {
                auto b = "transformer_blocks." + to_string(i) + ".", a = b + "attn.";
                const bool inspect = i == 0 && !reference.empty() && (prefix || n <= 64);
                if (inspect) {
                    tap("input", x);
                    tap("modulation", mod);
                }
                auto z = (reduce || calibrated) ? layer_mod_ordered(x, mod, n) : norm(x, mod, n, 4096, true);
                if (inspect) {
                    tap("modulated", z);
                }
                ProjectionRows qkv_rows;
                auto proj = [&](string key, View input) {
                    // Q is the last reader of the normalized rows. Release
                    // their arena lease before allocating the rotary output.
                    auto y = prefix_fc(a + "to_" + key, std::move(input), n, 4096, 4096, dot, &qkv_rows);
                    if (key == "q") {
                        qkv_rows = {};
                    }
                    if (inspect) {
                        tap(key + "_proj", y);
                    }
                    auto gain = get(a + "norm_" + key + ".weight", {128});
                    View rotated;
                    if (reduce || calibrated) {
                        rotated = rms_ordered(y, gain, n * 32, 128);
                        if (inspect) {
                            tap(key + "_norm", rotated);
                        }
                        rotate_complex_ordered(rotated, g.phase, n, 32);
                    } else {
                        rotated = rms_rope128(y, gain, g.phase, n, 32);
                    }
                    if (inspect) {
                        tap(key + "_rope", rotated);
                    }
                    return rotated;
                };
                KV kv{proj("k", z), prefix_fc(a + "to_v", z, n, 4096, 4096, dot, &qkv_rows)};
                if (inspect) {
                    tap("v_proj", kv.v);
                }
                if (prefix) {
                    cache.layers[i] = kv;
                    // Only subsequent blocks consume the updated prefix hidden states.
                    if (i + 1 == cache.layers.size()) {
                        return {};
                    }
                }
                const bool short_sdpa = calibrated && n <= 64 && cache.count <= 64;
                auto att = attention(proj("q", std::move(z)),
                                     kv,
                                     g.ends,
                                     n,
                                     32,
                                     32,
                                     cache.layers[i],
                                     prefix ? 0 : cache.count,
                                     !prefix,
                                     ordered || short_sdpa,
                                     ordered || short_sdpa,
                                     reduce || short_sdpa);
                if (inspect) {
                    tap("sdpa", att);
                }
                if (ordered) {
                    auto projected = prefix_fc(a + "to_out.0", att, n, 4096, 4096, dot);
                    if (inspect) {
                        tap("out_proj", projected);
                    }
                    gated_add(x, projected, mod, 4096, 4096, true);
                } else {
                    if (inspect) {
                        tap("out_proj", audit_fc(a + "to_out.0", att, n, 4096, 4096));
                    }
                    observe(a + "to_out.0", att, n, 4096);
                    project_gated_add(x, att, projection(a + "to_out.0", 4096, 4096), mod, 4096, n, 4096);
                }
                z = (reduce || calibrated) ? layer_mod_ordered(x, mod, n, 8192)
                                           : norm(x, mod, n, 4096, true, false, 8192);
                // A 4096-row shard retains at most seven pairs of 32 MiB snapshots.
                const bool trace = prefix || shard < 0 || int(i % 5) == shard;
                if (trace) {
                    tap(cache.branch + b + "attention", x);
                }
                const bool inspect5 = prefix && i == 5 && !reference.empty();
                const bool inspect_mlp = !prefix && n == 64 && !reference.empty() && model.mlx;
                const bool ordered_mlp = mode == "dit_mlp" || reduce;
                // Separate projections observe in prefix_fc. Panel and fused
                // SwiGLU kernels consume both inputs without calling it.
                if (model.panels || !(ordered_mlp || inspect_mlp)) {
                    observe(b + "img_mlp.gate_layer", z, n, 4096);
                    observe(b + "img_mlp.proj", z, n, 4096);
                }
                if (model.panels) {
                    auto weight = [&](const string& part) {
                        auto key = b + "img_mlp." + part + ".panel32";
                        auto& w = projections[key];
                        if (!w.view) {
                            const auto& t = component->tensors.at(key);
                            w = projection_weight(t);
                        }
                        return w;
                    };
                    auto gate = panel_project(z, weight("gate_layer"), n, 4096, 12288, model.mlx);
                    panel_project(z, weight("proj"), n, 4096, 12288, model.mlx, gate);
                    observe(b + "img_mlp.out", gate, n, 12288);
                    if (model.mlx) {
                        project_gated_add(x, gate, projection(b + "img_mlp.out", 12288, 4096), mod, 12288, n, 12288);
                    } else {
                        panel_project(gate, weight("out"), n, 12288, 4096, false, x, mod);
                    }
                    if (trace) {
                        tap(cache.branch + b + "mlp", x);
                    }
                    continue;
                }
                if (ordered_mlp || inspect_mlp) {
                    // At 64 rows the fast MLP uses separate projections. Capture
                    // the gate before the in-place SiLU without rerunning GEMMs.
                    ProjectionRows mlp_rows;
                    auto gate = prefix_fc(b + "img_mlp.gate_layer", z, n, 4096, 12288, ordered_mlp, &mlp_rows);
                    if (!prefix && n == 1024 && !calibrate && mlp_rows.mma.packed) {
                        auto down = dot32_mma_swiglu_down(
                            mlp_rows.mma, gate, mma_weights.at(b + "img_mlp.proj"), mma_weights.at(b + "img_mlp.out"));
                        gated_add(x, down, mod, 4096, 12288, true);
                        if (trace) {
                            tap(cache.branch + b + "mlp", x);
                        }
                        continue;
                    }
                    auto up = prefix_fc(b + "img_mlp.proj", z, n, 4096, 12288, ordered_mlp, &mlp_rows);
                    mlp_rows = {};
                    const auto tag = inspect_mlp ? b + "mlp." : "mlp5.";
                    if (inspect5 || inspect_mlp) {
                        tap(tag + "input", z);
                        tap(tag + "gate", gate);
                        tap(tag + "up", up);
                    }
                    silu(gate, up, true);
                    auto down = prefix_fc(b + "img_mlp.out", gate, n, 12288, 4096, ordered_mlp);
                    if (inspect5 || inspect_mlp) {
                        tap(tag + "swiglu", gate);
                        tap(tag + "down", down);
                    }
                    gated_add(x, down, mod, 4096, 12288, true);
                    if (trace) {
                        tap(cache.branch + b + "mlp", x);
                    }
                    continue;
                }
                if (inspect5) {
                    tap("mlp5.input", z);
                    tap("mlp5.gate", audit_fc(b + "img_mlp.gate_layer", z, n, 4096, 12288));
                    tap("mlp5.up", audit_fc(b + "img_mlp.proj", z, n, 4096, 12288));
                }
                auto gate = project_swiglu(z,
                                           projection(b + "img_mlp.gate_layer", 4096, 12288),
                                           projection(b + "img_mlp.proj", 4096, 12288),
                                           n,
                                           4096,
                                           12288);
                if (inspect5) {
                    tap("mlp5.swiglu", gate);
                    tap("mlp5.down", audit_fc(b + "img_mlp.out", gate, n, 12288, 4096));
                }
                observe(b + "img_mlp.out", gate, n, 12288);
                if (ordered) {
                    gated_add(x,
                              project_weight(gate, projection(b + "img_mlp.out", 12288, 4096), n, 12288, 4096),
                              mod,
                              4096,
                              12288,
                              true);
                } else {
                    project_gated_add(x, gate, projection(b + "img_mlp.out", 12288, 4096), mod, 12288, n, 12288);
                }
                if (trace) {
                    tap(cache.branch + b + "mlp", x);
                }
            }
            if (reduce || calibrated) {
                return prefix_fc("proj_out", layer_mod_ordered(x, final_scale, n), n, 4096, 64, true);
            }
            return fc("proj_out", norm(x, final_scale, n, 4096, true), n, 4096, 64);
        }
        Condition prepare(const Prompt& p, View hidden, const vector<View>& latents, const string& branch) {
            Condition cache;
            cache.branch = branch;
            U n = p.rows();
            cache.count = n;
            for (auto& m : images) {
                cache.count += 3 * m.slots();
            }
            batch(
                [&] {
                    if (model.direct_mma) {
                        include_target_weights();
                    }
                    auto txt = norm(hidden, get("txt_in.text_norm.weight", {4096}), n, 4096, false, true);
                    const auto mode = condition_order(cache.count);
                    const bool dot = mode == "dit_proj" || mode == "dit_mlp" || mode == "dit_reduce";
                    const bool ordered = dot || mode == "dit_input";
                    if (!reference.empty()) {
                        tap("text_norm", txt);
                    }
                    if (ordered) {
                        observe("txt_in.in_layer", txt, n, 4096);
                        txt = project_dot32(txt, projection("txt_in.in_layer", 4096, 4096), n, 4096, 4096);
                        if (!reference.empty()) {
                            tap("in_proj", txt);
                        }
                        gelu_tanh_ordered(txt);
                        if (!reference.empty()) {
                            tap("gelu", txt);
                        }
                        observe("txt_in.out_layer", txt, n, 4096);
                        txt = project_dot32(txt, projection("txt_in.out_layer", 4096, 4096), n, 4096, 4096);
                    } else {
                        if (!reference.empty()) {
                            tap("in_proj", audit_fc("txt_in.in_layer", txt, n, 4096, 4096));
                        }
                        txt = fc("txt_in.in_layer", txt, n, 4096, 4096, 1);
                        if (!reference.empty()) {
                            tap("gelu", txt);
                        }
                        txt = fc("txt_in.out_layer", txt, n, 4096, 4096);
                    }
                    auto seq = temp(cache.count * 8192);
                    Positions pos;
                    pos.ordered_phase = mode == "dit_reduce";
                    U at = 0;
                    auto append = [&](U end) {
                        if (end > at) {
                            copy(txt, seq, (end - at) * 4096, at * 4096, pos.ends.size() * 4096);
                        }
                        pos.text(end - at, false);
                        at = end;
                    };
                    for (U i = 0; i < images.size(); i++) {
                        auto& m = images[i];
                        append(p.offsets[i] - p.drop);
                        auto y = fc("img_in", latents[i], m.slots() * 4, 64, 4096);
                        copy(y, seq, m.slots() * 4 * 4096, 0, pos.ends.size() * 4096);
                        pos.image(m.w / 16, m.h / 16, false);
                        at += m.slots();
                    }
                    append(n);
                    ensure(pos.ends.size() == cache.count, "Invalid condition layout");
                    dump("prefix_ends", pos.ends.data(), pos.ends.size() * sizeof(U));
                    if (mode == "dit_reduce") {
                        dump("prefix.phase", pos.angles.data(), pos.angles.size() * sizeof(float));
                    }
                    transform(seq, geometry(pos), cache, modulate(0, true, dot));
                    Positions target;
                    target.ordered_phase = pos.ordered_phase || calibrated_q4();
                    target.cursor = pos.cursor;
                    target.image(request.width / 16, request.height / 16, false);
                    dump("target_ends", target.ends.data(), target.ends.size() * sizeof(U));
                    cache.target = geometry(target);
                },
                nullptr,
                [&] {
                    if (model.direct_mma) {
                        prepare_decoder();
                    }
                });
            flush_taps("prefix.");
            return cache;
        }
        View denoise(View noise, vector<Condition>& branches, const vector<float>& steps) {
            const bool reduce =
                branches.size() == 1 && prefix_order(max(branches[0].count, branches[0].target.rows)) == "dit_reduce";
            // Short targets use the vectorized ordered projection. Keep the
            // original MPP path available for throughput comparisons.
            short_q4_target = calibrated_q4() && !gpu::image_flag("KS_IMAGE_FAST_MPP") &&
                              all_of(branches.begin(), branches.end(), [](const Condition& c) {
                                  return c.count <= 64 && c.target.rows <= 64;
                              });
            ordered_target_used = reduce || short_q4_target;
            use_mma = use_mma && ordered_target_used;
            if (use_mma && !model.direct_mma) {
                prepare_mma();
            }
            const bool ordered_edges = reduce || calibrated_q4();
            const bool planned = !calibrate && !gpu::image_flag("KS_IMAGE_DIRECT");
            gpu::detail::TensorDispatchPlan::Invocation invocation(model.dit_plan, device.get());
            digest("noise", noise);
            for (U i = 1; i < steps.size(); i++) {
                cancel(request);
                auto start = Clock::now();
                batch([&] {
                    bool cfg = branches.size() > 1;
                    array<U, 4> args{
                        bit_cast<U>(steps[i] - steps[i - 1]), bit_cast<U>(request.guidance), cfg, ordered_edges};
                    if (planned && i > 1) {
                        update_time(steps[i - 1]);
                        invocation.encode(commands, args);
                        ++replay_steps;
                        return;
                    }
                    if (planned) {
                        capture = &invocation;
                    }
                    // CFG branches share the timestep, but mutate independent hidden states.
                    const auto scales = modulate(steps[i - 1], false, ordered_edges);
                    auto predict = [&](Condition& c) {
                        return transform(prefix_fc("img_in", noise, c.target.rows, 64, 4096, ordered_edges),
                                         c.target,
                                         c,
                                         scales,
                                         reduce);
                    };
                    auto pos = predict(branches.front());
                    // Euler reads these outputs without modifying them. Keep their
                    // leases until readback instead of allocating audit copies.
                    if (audit) {
                        taps.emplace_back("positive", pos);
                    }
                    auto neg = cfg ? predict(branches.back()) : pos;
                    if (audit && cfg) {
                        taps.emplace_back("negative", neg);
                    }
                    run("tensor_euler_cfg", {noise, pos, neg}, args, noise->length() / 2);
                    if (planned) {
                        capture = nullptr;
                        invocation.encode(commands, args);
                        plan_hit = invocation.reused;
                    }
                });
                step_times.push_back(elapsed(start));
                auto tag = "step." + to_string(i) + ".";
                flush_taps(tag, planned && i + 1 < steps.size());
                digest(tag + "latent", noise);
                if (request.progress) {
                    request.progress(i, steps.size() - 1);
                }
            }
            cancel(request);
            return noise;
        }
        bool ordered_target_used = false;
        bool short_q4_target = false;
        bool audit_metal_vae = false;
        vector<pair<string, Raster>> vae_taps;
        void vae_trace(const string& key, Raster a) {
            if (!audit_metal_vae) {
                return;
            }
            a.x = snapshot(a.x);
            vae_taps.emplace_back(key, a);
        }
        void flush_vae() {
            for (auto& [key, a] : vae_taps) {
                auto* src = static_cast<const float*>(a.x->contents());
                vector<float> chw(a.rows() * a.c);
                for (U i = 0; i < a.rows(); ++i) {
                    for (U j = 0; j < a.c; ++j) {
                        chw[j * a.rows() + i] = src[i * a.c + j];
                    }
                }
                dump("vae." + key, chw.data(), chw.size() * sizeof(float));
            }
            vae_taps.clear();
            tap_bytes = 0;
        }
        template <bool Decode>
        Raster vae_norm(const string& key, Raster a, bool activate = true) {
            auto gain = get(key + ".gamma", model.mlx ? Shape{a.c} : activate ? Shape{a.c, 1, 1, 1} : Shape{a.c, 1, 1});
            if constexpr (!Decode) {
                return channel_norm(a, gain, activate);
            }
            auto y = ordered_channel_norm(a, gain);
            vae_trace(key, y);
            if (activate) {
                run("tensor_silu_ordered_f32", {y.x}, {}, y.rows() * y.c);
            }
            return y;
        }
        template <bool Decode>
        Raster convolution(string key, Raster a, U n, U k = 3, Sampling sampling = Sampling::same) {
            const Shape shape = model.mlx ? Shape{n, k, k, a.c} : Shape{n, a.c, k, k};
            if constexpr (Decode) {
                const auto& t = tensor(key + ".weight", shape);
                auto it = decoder_weights.find(key + ".weight");
                auto weight = it == decoder_weights.end() ? mapped_weight(t) : it->second;
                auto y = ordered_conv(a, weight, get(key + ".bias", {n}), n, k, sampling, model.mlx);
                vae_trace(key, y);
                return y;
            }
            return conv(a, get(key + ".weight", shape), get(key + ".bias", {n}), n, k, sampling, model.mlx);
        }
        template <bool Decode>
        Raster resnet(string p, Raster a, U n) {
            auto y = vae_norm<Decode>(p + "norm1", a);
            y = convolution<Decode>(p + "conv1", y, n);
            y = vae_norm<Decode>(p + "norm2", y);
            y = convolution<Decode>(p + "conv2", y, n);
            residual(y, a.c == n ? a : convolution<Decode>(p + "conv_shortcut", a, n, 1));
            if constexpr (Decode) {
                vae_trace(p.substr(0, p.size() - 1), y);
            }
            return y;
        }
        template <bool Decode>
        Raster middle(string p, Raster a) {
            p += "mid_block.";
            a = resnet<Decode>(p + "resnets.0.", a, a.c);
            auto b = p + "attentions.0.";
            auto y = vae_norm<Decode>(b + "norm", a, false);
            y = spatial_attention(convolution<Decode>(b + "to_qkv", y, a.c * 3, 1), Decode);
            vae_trace(b + "proj.input", y);
            y = convolution<Decode>(b + "proj", y, a.c, 1);
            residual(y, a);
            return resnet<Decode>(p + "resnets.1.", y, a.c);
        }
        template <bool Decode>
        Raster block(Raster a, string p, U i, U n) {
            constexpr bool up = Decode;
            auto skip = a;
            p += to_string(i) + ".";
            for (U j = 0; j < (up ? 3 : 2); j++) {
                a = resnet<Decode>(p + "resnets." + to_string(j) + ".", a, n);
            }
            if (i < 4) {
                a = convolution<Decode>(p + (up ? "upsampler" : "downsampler") + ".resample.1",
                                        a,
                                        n,
                                        3,
                                        up ? Sampling::up : Sampling::down);
            }
            // First-frame temporal upsampling keeps the last temporal plane.
            if (!up || i < 4) {
                residual(a, skip, up ? i < 3 : i > 0);
            }
            return a;
        }
        View encode_reference(const Media& m) {
            vector<float> pixels;
            pixels.reserve(m.pixels.size());
            for (auto b : m.pixels) {
                pixels.push_back(b / 127.5f - 1);
            }
            Raster a{upload(pixels), m.w, m.h, 4};
            View result = temp(size_t(m.slots()) * 4 * 64 * 2);
            batch([&] {
                a = convolution<false>("encoder.conv_in", a, 96);
                constexpr U dims[] = {96, 192, 384, 768, 768};
                for (U i = 0; i < 5; i++) {
                    a = block<false>(a, "encoder.down_blocks.", i, dims[i]);
                }
                a = middle<false>("encoder.", a);
                a = channel_norm(a, get("encoder.norm_out.gamma", model.mlx ? Shape{a.c} : Shape{a.c, 1, 1, 1}));
                a = convolution<false>("quant_conv", convolution<false>("encoder.conv_out", a, 128), 128, 1);
                run("tensor_channel_scale_bf16", {a.x, stats, result}, {64, 128}, a.rows() * 64);
            });
            return result;
        }
        Raster audit_decode(View latents) {
#pragma clang fp contract(off)
            auto data = [&](const string& key, const Shape& shape) {
                cancel(request);
                return static_cast<const float*>(get(key, shape)->contents());
            };
            auto trace = [&](const string& key, const image21_audit::Plane& a) {
                dump("vae." + key, a.data.data(), a.data.size() * sizeof(float));
            };
            image21_audit::Decoder decoder{data, trace};
            image21_audit::Plane x(8, 64);
            const auto* input = static_cast<const uint16_t*>(latents->contents());
            for (int i = 0; i < 64; ++i) {
                for (int j = 0; j < 64; ++j) {
                    float z = bit_cast<float>(unsigned(input[j * 64 + i]) << 16);
                    x.data[i * 64 + j] = z * model.stats[i + 64] + model.stats[i];
                }
            }
            trace("input", x);
            auto y = decoder.decode(std::move(x));
            vector<float> pixels(y.data.size());
            for (int i = 0; i < y.area(); ++i) {
                for (int j = 0; j < 4; ++j) {
                    pixels[4 * i + j] = y.data[j * y.area() + i];
                }
            }
            return {upload(pixels), 128, 128, 4};
        }
        unsigned vae_tiles = 0;
        Raster decode_tiles(const Raster& source) {
            // Blocks 2 and 3 each double resolution. Each has six 3x3
            // convolutions plus the upsample convolution. Block 4 and the
            // output head need seven pixels. Backwards: 7 -> 10 -> 12.
            // Round up to keep tile origins aligned for the MMA kernels.
            constexpr U scale = 4, core = 128, halo = 16;
            Raster pixels{
                temp(size_t(request.width) * request.height * 4 * sizeof(float)), request.width, request.height, 4};
            for (U y = 0; y < source.h; y += core) {
                for (U x = 0; x < source.w; x += core) {
                    cancel(request);
                    const U w = min(core, source.w - x), h = min(core, source.h - y);
                    const U left = min(x, halo), top = min(y, halo);
                    const U tw = left + min(w + halo, source.w - x);
                    const U th = top + min(h + halo, source.h - y);
                    // Drop cached buffers for the preceding shape. A single
                    // command buffer retains this tile until its crop is stored.
                    arena->clear();
                    batch([&] {
                        Raster a{temp(size_t(tw) * th * source.c * sizeof(float)), tw, th, source.c};
                        copy_rect(source, x - left, y - top, a, 0, 0, tw, th);
                        for (U i = 2; i < 5; ++i) {
                            a = block<true>(a, "decoder.up_blocks.", i, decoder_dims[i]);
                        }
                        a = vae_norm<true>("decoder.norm_out", a);
                        a = convolution<true>("decoder.conv_out", a, 4);
                        copy_rect(a, left * scale, top * scale, pixels, x * scale, y * scale, w * scale, h * scale);
                    });
                    ++vae_tiles;
                }
            }
            return pixels;
        }
        static constexpr U decoder_dims[] = {1152, 1152, 576, 288, 144};
        Raster decode(View latents) {
            // Bound extra live activations and device-turn length for larger images.
            const bool tiled = request.width * request.height > 512 * 512;
            std::optional<PendingBatch> pipeline;
            if (!tiled) {
                pipeline.emplace();
            }
            auto* ahead = pipeline ? &*pipeline : nullptr;
            Raster a{temp(latents->length() * 2), request.width / 16, request.height / 16, 64};
            batch(
                [&] {
                    run("tensor_unscale_ordered_f32", {latents, stats, a.x}, {64}, a.rows() * 64);
                    vae_trace("input", a);
                    a = convolution<true>("post_quant_conv", a, 64, 1);
                    a = convolution<true>("decoder.conv_in", a, 1152);
                    a = middle<true>("decoder.", a);
                },
                ahead);
            for (U i = 0; i < 5; i++) {
                if (i == 2 && tiled) {
                    return decode_tiles(a);
                }
                cancel(request);
                arena->clear();
                batch(
                    [&] {
                        a = block<true>(a, "decoder.up_blocks.", i, decoder_dims[i]);
                        vae_trace("decoder.up_blocks." + to_string(i), a);
                    },
                    ahead);
            }
            batch(
                [&] {
                    a = vae_norm<true>("decoder.norm_out", a);
                    a = convolution<true>("decoder.conv_out", a, 4);
                },
                ahead);
            if (pipeline) {
                pipeline->drain();
                pipeline.reset();
            }
            flush_vae();
            return a;
        }
    };

    vector<uint16_t> initial_noise(const ImageGenerationRequest& q) {
        size_t n = size_t(q.width) * q.height / 4;
        vector<float> values(n);
        if (!q.noise_f32.empty()) {
            ifstream f(q.noise_f32, ios::binary);
            check(f.read(reinterpret_cast<char*>(values.data()), n * 4) && f.peek() == EOF,
                  "Invalid FP32 noise extent");
        } else {
            mt19937_64 rng(q.seed);
            normal_distribution<float> normal;
            for (auto& x : values) {
                x = normal(rng);
            }
        }
        vector<uint16_t> out;
        out.reserve(n);
        for (auto v : values) {
            check(isfinite(rounded(v)) && abs(v) <= 100, "Invalid initial noise");
            out.push_back(bf(v));
        }
        return out;
    }
    void png(const fs::path& file, const float* pixels, U w, U h, bool alpha) {
        U channels = alpha ? 4 : 3;
        vector<Bytef> data;
        data.reserve(h * (w * channels + 1));
        for (U y = 0; y < h; y++) {
            data.push_back(0);
            for (U i = 0; i < w; i++, pixels += 4) {
                for (U c = 0; c < channels; ++c) {
                    require(isfinite(pixels[c]), ErrorCode::numerical, "Nonfinite VAE output");
                    data.push_back(Bytef(nearbyint((clamp(pixels[c], -1.f, 1.f) + 1) * 127.5f)));
                }
            }
        }
        ofstream f;
        f.exceptions(ios::badbit | ios::failbit);
        f.open(file, ios::binary);
        f.write("\x89PNG\r\n\x1a\n", 8);
        auto word = [&](U v) {
            for (int i = 24; i >= 0; i -= 8) {
                f.put(char(v >> i));
            }
        };
        auto chunk = [&](const char* type, vector<Bytef> bytes) {
            word(bytes.size());
            f.write(type, 4);
            uLong crc = crc32(0, reinterpret_cast<const Bytef*>(type), 4);
            if (!bytes.empty()) {
                f.write(reinterpret_cast<const char*>(bytes.data()), bytes.size());
                crc = crc32(crc, bytes.data(), bytes.size());
            }
            word(crc);
        };
        chunk("IHDR", {0, 0, Bytef(w >> 8), Bytef(w), 0, 0, Bytef(h >> 8), Bytef(h), 8, Bytef(alpha ? 6 : 2), 0, 0, 0});
        chunk("sRGB", {0});
        uLongf len = compressBound(data.size());
        vector<Bytef> compressed(len);
        ensure(compress2(compressed.data(), &len, data.data(), data.size(), Z_BEST_SPEED) == Z_OK,
               "PNG compression failed");
        compressed.resize(len);
        chunk("IDAT", std::move(compressed));
        chunk("IEND", {});
        f.close();
    }
    struct Publication {
        fs::path tmp;
        explicit Publication(fs::path path) {
            string name = path.string() + ".partial.XXXXXX";
            require(mkdtemp(name.data()) != nullptr, ErrorCode::io, "Cannot stage image output");
            tmp = name;
        }
        ~Publication() {
            if (!tmp.empty()) {
                error_code ec;
                fs::remove_all(tmp, ec);
            }
        }
        void publish(const fs::path& out) {
            require(
                renamex_np(tmp.c_str(), out.c_str(), RENAME_EXCL) == 0, ErrorCode::io, "Cannot publish new directory");
            tmp.clear();
        }
    };
    struct PreparedImage {
        shared_ptr<Checkpoint> checkpoint;
        ImageGenerationRequest prepared;
        vector<float> steps;
        vector<uint16_t> noise;
        vector<Media> images;
        vector<Prompt> prompts;
        uint64_t budget;
        double prepared_seconds;
        bool audit, reference, mma;
        string dot_mode;
        VaeAudit vae_audit;
        int shard;
        ImageResult operator()(image::Callbacks callbacks) const;
    };
    image::Plan prepare_image(shared_ptr<Checkpoint> checkpoint, const QwenTokenizer& tok,
                              kernstride::ImageEditingRequest request, bool editing, const std::function<void()>& probe) {
        auto selector = [](const char* name, initializer_list<string_view> allowed) {
            if (const auto value = std::getenv(name)) {
                check(find(allowed.begin(), allowed.end(), string_view(value)) != allowed.end(),
                      string("Invalid ") + name);
            }
        };
        selector("KS_IMAGE_DOT32", {"off", "k", "kq", "qkv", "qkvo", "mlp0", "down0", "mlp", "all", "dit",
                                    "dit_input", "dit_proj", "dit_mlp", "dit_reduce"});
        selector("KS_IMAGE_BF16_EXP", {"0", "1"});
        selector("KS_IMAGE_ORDERED_MMA", {"0", "1"});
        selector("KS_IMAGE_VAE_AUDIT", {"ordered", "metal"});
        ImageGenerationRequest q{std::move(request), {}};
        auto edit = editing ? &q : nullptr;
        auto& model = *checkpoint;
        auto start = Clock::now();
        check(!q.prompt.empty() && q.prompt.size() <= 32768 && q.negative_prompt.size() <= 32768,
              "Invalid image prompt or model");
        check(q.output.has_filename() && !fs::exists(fs::symlink_status(q.output)), "Expected new output directory");
        const auto parent = q.output.has_parent_path() ? q.output.parent_path() : fs::path(".");
        check(fs::is_directory(parent) && access(parent.c_str(), W_OK | X_OK) == 0, "Expected writable output parent");
        check(q.width >= 32 && q.height >= 32 && q.width <= 4096 && q.height <= 4096 &&
                  !(q.width % 32 || q.height % 32) && q.width * q.height <= image::max_latent_tokens * 256,
              "Expected dimensions divisible by 32 and at most 16384 latent tokens");
        check(isfinite(q.guidance) && q.guidance >= 1 && q.guidance <= 100 &&
                  (q.guidance > 1 || q.negative_prompt.empty()),
              "Use --guidance > 1 for negative prompts");
        if (edit) {
            check(!edit->images.empty() && edit->images.size() <= 8, "Expected 1-8 image references");
        }
        auto steps = schedule(q);
        auto noise = initial_noise(q);
        if (probe) probe();
        vector<Media> images;
        if (edit) {
            check(edit->reference_resolution >= 256 && edit->reference_resolution <= 1344,
                  "Expected 1-8 references and resolution 256-1344");
            for (auto& f : edit->images) {
                images.push_back(load_image(f, edit->reference_resolution, images.size()));
                if (probe) probe();
            }
        }
        vector<Prompt> prompts;
        prompts.emplace_back(tok, q.prompt, images);
        if (probe) probe();
        if (q.guidance > 1) {
            prompts.emplace_back(tok, q.negative_prompt, images);
        }
        uint64_t tokens = 0;
        for (auto& p : prompts) {
            tokens += p.rows();
            for (auto& m : images) {
                tokens += 3 * m.slots();
            }
        }
        // Weights are released on each component change. Include mapped pages,
        // the upload copy, all live prefix KV and the largest raster workspace.
        uint64_t pixels = q.width * q.height;
        for (auto& image : images) {
            pixels = max<uint64_t>(pixels, image.w * image.h);
        }
        uint64_t weight_budget = uint64_t(33) << 30;
        if (model.mlx) {
            weight_budget = 0;
            for (auto c : {&model.text, &model.dit, &model.vae}) {
                uint64_t bytes = 0;
                for (const auto& entry : c->tensors) {
                    bytes = checked_add(bytes, entry.second.bytes);
                }
                weight_budget = max(weight_budget, checked_add(bytes, bytes));
            }
        }
        const auto mode = std::getenv("KS_IMAGE_LAYER_AUDIT");
        const bool audit = mode != nullptr;
        const bool reference = audit && string_view(mode) == "reference";
        check(!reference || (!model.panels && !editing && q.guidance == 1 && q.width == 128 && q.height == 128 &&
                             steps.size() == 3),
              "Reference audit requires unpacked layout, 128x128, two steps and no guidance or editing");
        int shard = -1;
        if (audit && string_view(mode).starts_with("shard")) {
            check(string_view(mode).size() == 6 && mode[5] >= '0' && mode[5] <= '4', "Invalid image audit shard");
            shard = mode[5] - '0';
        } else {
            check(!audit || reference || string_view(mode) == "1", "Invalid image audit mode");
        }
        uint64_t budget =
            checked_add(weight_budget + (audit ? audit_workspace : 0), tokens * 32 * 2 * 8192 + pixels * 3600);
        // 32 blocks, four square and three triple-width BF16 matrices per block.
        constexpr uint64_t expanded = 32ull * 13 * 4096 * 4096 * 2;
        const auto mma_mode = std::getenv("KS_IMAGE_ORDERED_MMA");
        const auto requested_dot = std::getenv("KS_IMAGE_DOT32");
        string dot_mode = requested_dot ? requested_dot : "";
        // Only the explicit full reduction comparison also applies to Q4.
        if (model.mlx && dot_mode != "dit_reduce" && dot_mode != "off") {
            dot_mode.clear();
        }
        const bool dot = !dot_mode.empty();
        const bool native_ordered = !model.mlx && dot_mode == "dit_reduce" && prompts.size() == 1;
        const bool short_q4 = model.mlx && !dot && !gpu::image_flag("KS_IMAGE_FAST_MPP");
        const bool medium =
            !model.mlx && q.width == 256 && q.height == 256 && prompts.size() == 1 &&
            prompts.front().ids.size() <= 64 &&
            (native_ordered || (!dot && !gpu::image_flag("KS_IMAGE_FAST_MPP") && !std::getenv("KS_IMAGE_BF16_EXP")));
        bool mma = !model.panels && !editing && (medium || ((native_ordered || short_q4) && pixels == 64 * 256)) &&
                   (mma_mode ? string_view(mma_mode) == "1" : steps.size() > (short_q4 ? 10u : 2u)) &&
                   all_of(prompts.begin(), prompts.end(), [](const Prompt& p) { return p.rows() <= 64; });
        if (model.direct_mma) {
            auto device = NS::TransferPtr(MTL::CreateSystemDefaultDevice());
            check(device && device->supportsFamily(MTL::GPUFamilyApple9) && !editing && prompts.size() == 1 &&
                      prompts[0].rows() <= 64 && pixels <= 4096 * 256 && (!dot || native_ordered) &&
                      (!mma_mode || string_view(mma_mode) == "1"),
                  "Prepacked BF16 requires Apple9 ordered MMA, one short prompt and up to 4096 target rows");
            mma = true;
        } else if (mma) {
            auto device = NS::TransferPtr(MTL::CreateSystemDefaultDevice());
            mma = device && device->supportsFamily(MTL::GPUFamilyApple9) &&
                  budget + expanded <= device->recommendedMaxWorkingSetSize() / 2;
            if (mma) {
                budget += expanded;
            }
        }
        VaeAudit vae_audit = VaeAudit::none;
        if (const auto mode = std::getenv("KS_IMAGE_VAE_AUDIT"); reference && mode) {
            vae_audit = string_view(mode) == "ordered" ? VaeAudit::ordered : VaeAudit::metal;
            check((!model.mlx || vae_audit == VaeAudit::metal) && (model.direct_mma || dot_mode == "dit_reduce"),
                  "KS_IMAGE_VAE_AUDIT requires ordered DiT and BF16 weights for CPU decoding");
        }
        require(budget < uint64_t(sysconf(_SC_PHYS_PAGES)) * sysconf(_SC_PAGESIZE),
                ErrorCode::resource_limit,
                "Insufficient memory for image model");
        if (probe) probe();
        const auto prepared_seconds = elapsed(start);
        const auto step_count = unsigned(steps.size() - 1), latent_tokens = q.width * q.height / 256,
                   reference_count = unsigned(images.size());
        PreparedImage prepared{checkpoint,
                               std::move(q),
                               std::move(steps),
                               std::move(noise),
                               std::move(images),
                               std::move(prompts),
                               budget,
                               prepared_seconds,
                               audit,
                               reference,
                               mma,
                               std::move(dot_mode),
                               vae_audit,
                               shard};
        return {unsigned(tokens),
                budget,
                std::move(prepared),
                checkpoint->verify,
                step_count,
                latent_tokens,
                reference_count};
    }
    ImageResult PreparedImage::operator()(image::Callbacks callbacks) const {
        auto start = Clock::now();
        auto q = prepared;
        static_cast<image::Callbacks&>(q) = std::move(callbacks);
        auto& model = *checkpoint;
        cancel(q);
        check(!fs::exists(fs::symlink_status(q.output)), "Expected new output directory");
        Publication pub(q.output);
        Pipeline engine(q, model, images);
        engine.allocation_limit = budget;
        engine.default_ordered = model.direct_mma || (mma && !model.mlx && q.width == 256 && q.height == 256);
        engine.audit = audit;
        engine.dot_mode = dot_mode;
        engine.vae_audit = vae_audit;
        engine.shard = shard;
        if (reference) {
            engine.reference = pub.tmp;
        }
        require(budget <= engine.device->recommendedMaxWorkingSetSize(),
                ErrorCode::resource_limit,
                "Image plan exceeds Metal working set");
        auto loaded = Clock::now();
        vector<Pipeline::Condition> branches;
        auto branch = [&](size_t index) -> string {
            return prompts.size() == 1 ? "" : index == 0 ? "positive." : "negative.";
        };
        {
            vector<Pipeline::View> latents, hidden;
            if (!images.empty()) {
                engine.select(model.vae);
                for (auto& m : images) {
                    cancel(q);
                    engine.arena->clear();
                    latents.push_back(engine.encode_reference(m));
                }
            }
            engine.select(model.text);
            {
                vector<Pipeline::Features> vision;
                for (auto& m : images) {
                    cancel(q);
                    engine.arena->clear();
                    vision.push_back(engine.vision(m));
                }
                for (size_t i = 0; i < prompts.size(); ++i) {
                    hidden.push_back(engine.encode(prompts[i], vision, branch(i)));
                }
            }
            engine.select(model.dit);
            if (model.direct_mma) {
                engine.map_mma();
            }
            for (U i = 0; i < prompts.size(); i++) {
                cancel(q);
                engine.arena->clear();
                branches.push_back(engine.prepare(prompts[i], hidden[i], latents, branch(i)));
            }
        }
        double condition = elapsed(loaded);
        auto t = Clock::now();
        const auto condition_peak = engine.metal_sampled_peak_bytes;
        engine.metal_sampled_peak_bytes = 0;
        engine.use_mma = mma;
        auto z = engine.denoise(engine.upload(noise), branches, steps);
        const auto denoise_peak = engine.metal_sampled_peak_bytes;
        engine.metal_sampled_peak_bytes = max(condition_peak, denoise_peak);
        double denoise = elapsed(t);
        branches.clear();
        engine.select(model.vae);
        t = Clock::now();
        const bool ordered_vae = vae_audit == VaeAudit::ordered;
        engine.audit_metal_vae = vae_audit == VaeAudit::metal;
        const auto previous_peak = exchange(engine.metal_sampled_peak_bytes, 0);
        auto output = ordered_vae ? engine.audit_decode(z) : engine.decode(z);
        double decode = elapsed(t);
        const auto vae_peak = engine.metal_sampled_peak_bytes;
        engine.metal_sampled_peak_bytes = max(previous_peak, vae_peak);
        engine.digest("vae.pixels", output.x);
        cancel(q);
        ImageResult result{q.output / "image.png", q.output / "manifest.json", q.width, q.height, q.rgba};
        t = Clock::now();
        png(pub.tmp / "image.png", static_cast<const float*>(output.x->contents()), q.width, q.height, q.rgba);
        double write = elapsed(t);
        if (engine.audit) {
            ofstream report;
            report.exceptions(ios::failbit | ios::badbit);
            report.open(pub.tmp / "layers.sha256");
            report << engine.hashes.str();
            report.close();
        }
        if (engine.calibrate) {
            engine.write_moments(pub.tmp / "moments.tsv");
        }
        ofstream f;
        f.exceptions(ios::failbit | ios::badbit);
        f.imbue(locale::classic());
        f.open(pub.tmp / "manifest.json");
        f << setprecision(9) << R"({"model":"Qwen-Image-2.1","snapshot_id":")" << model.identity
          << R"(","backend":"Metal","precision":"bf16")"
          << (ordered_vae ? R"(,"vae_backend":"CPU-Accelerate-audit")" : R"(,"vae_backend":"Metal-ordered")")
          << (model.direct_mma ? R"(,"dit_layout":"dot32-mma-v1")" : "")
          << (model.panels ? R"(,"mlp_layout":"panel32-v1")" : "")
          << (model.mlx ? R"(,"weight_format":"mlx-affine","bits":4,"group_size":64)" : "")
          << R"(,"vae":"fp32","condition_kv":"per-branch","color":"sRGB","alpha":")" << (q.rgba ? "straight" : "none")
          << R"(","width":)" << q.width << R"(,"height":)" << q.height << R"(,"seed":)" << q.seed << R"(,"noise":")"
          << (q.noise_f32.empty() ? "mt19937_64" : "f32") << R"(","guidance":)" << q.guidance << R"(,"sigmas":[)";
        for (U i = 0; i < steps.size(); ++i) {
            f << (i ? "," : "") << steps[i];
        }
        f << R"(],"step_seconds":[)";
        for (U i = 0; i < engine.step_times.size(); i++) {
            f << (i ? "," : "") << engine.step_times[i];
        }
        f << R"(],"condition_tokens":[)";
        for (U i = 0; i < prompts.size(); i++) {
            f << (i ? "," : "") << prompts[i].rows();
        }
        f << R"(],"prefix_tokens":[)";
        for (U i = 0; i < prompts.size(); ++i) {
            U count = prompts[i].rows();
            for (auto& image : images) {
                count += 3 * image.slots();
            }
            f << (i ? "," : "") << count;
        }
        f << R"(],"references":[)";
        for (U i = 0; i < images.size(); i++) {
            f << (i ? "," : "") << "[" << images[i].w << "," << images[i].h << "]";
        }
        const auto memory = generation_process_memory();
        f << R"(],"dit_ordered":)" << (engine.ordered_target_used ? "true" : "false") << R"(,"dit_short_q4":)"
          << (engine.short_q4_target ? "true" : "false") << R"(,"dit_ordered_mma":)"
          << (engine.use_mma ? "true" : "false") << R"(,"mma_prepare_seconds":)" << engine.mma_prepare_seconds
          << R"(,"vae_prefetched_weights":)" << engine.decoder_weights.size() << R"(,"vae_prepare_seconds":)"
          << engine.vae_prepare_seconds << R"(,"dit_plan_hit":)" << (engine.plan_hit ? "true" : "false")
          << R"(,"dit_replays":)" << engine.replay_steps << R"(,"estimated_peak_bytes":)" << budget
          << R"(,"metal_sampled_peak_bytes":)" << engine.metal_sampled_peak_bytes
          << R"(,"denoise_metal_sampled_peak_bytes":)" << denoise_peak << R"(,"vae_tiles":)" << engine.vae_tiles
          << R"(,"vae_metal_sampled_peak_bytes":)" << vae_peak << R"(,"process_footprint_peak_bytes":)"
          << (memory.footprint_peak_bytes ? to_string(*memory.footprint_peak_bytes) : "null")
          << R"(,"process_resident_peak_bytes":)"
          << (memory.resident_peak_bytes ? to_string(*memory.resident_peak_bytes) : "null") << R"(,"seconds":{"load":)"
          << exchange(model.load_seconds, 0.) + prepared_seconds + chrono::duration<double>(loaded - start).count()
          << R"(,"condition":)" << condition << R"(,"denoise":)" << denoise << R"(,"vae":)" << decode << R"(,"png":)"
          << write << "}}\n";
        f.close();
        cancel(q);
        model.verify([&] { cancel(q); });
        q.begin_publish();
        pub.publish(q.output);
        return result;
    }
} // namespace
image::Model
image::open(const std::filesystem::path& root, std::string id, image::Verify verify, double hash_seconds) {
    auto start = Clock::now();
    auto checkpoint = std::make_shared<Checkpoint>(root, std::move(id));
    checkpoint->verify = verify;
    auto tok = std::make_shared<QwenTokenizer>(take(QwenTokenizer::load_qwen3_vl(root / "processor")));
    checkpoint->load_seconds = hash_seconds + elapsed(start);
    return {
        checkpoint->identity, checkpoint->mlx, [checkpoint, tok, verify](kernstride::ImageEditingRequest q, bool edit,
                                                                    const std::function<void()>& probe) {
            verify(probe);
            if (probe) probe();
            return prepare_image(checkpoint, *tok, std::move(q), edit, probe);
        }};
}
} // namespace engine
