/**
 * @file
 * @brief 容器解析、JSON、量化解码及标量算子的自包含回归测试。
 *
 * 可选基线目录用于固定 MXFP8 参考块验证；测试断言失败不会被当作跳过。
 */
#include <array>
#include <bit>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <functional>
#include <limits>
#include <print>
#include <unistd.h>
#include "kernstride/identity.hpp"
#include "kernstride/ops.hpp"

using namespace engine;
namespace {
/** @brief 已执行的断言数。 */
size_t assertions = 0;
/** @brief 累计断言并在失败时抛出异常。 @param v 条件。 @param message 失败说明。 */
void check(bool v, std::string_view message) {
    ++assertions;
    if (!v) {
        throw std::runtime_error(std::string(message));
    }
}
/** @brief 提取成功值，失败时报告引擎错误名和说明。
 * @tparam T 值类型。 @param r 结果。 @return 移出的成功值。 */
template <class T>
T must(Result<T> r) {
    if (!r) {
        throw std::runtime_error(std::string(error_name(r.error().code)) + ": " + r.error().message);
    }
    return std::move(*r);
}
/** @brief 检查无返回值操作是否成功。 @param r 结果。 */
void must(Result<void> r) {
    if (!r) {
        throw std::runtime_error(r.error().message);
    }
}
/** @brief 要求操作失败且错误码匹配。 @tparam T 结果类型。 @param r 结果。 @param code 期望错误码。 */
template <class T>
void rejected(Result<T> r, ErrorCode code) {
    check(!r, "Expected rejection");
    check(r.error().code == code, "Unexpected error code");
}
/** @brief 比较有限F32值的绝对误差。 @param a 实际值。 @param b 参考值。 @param tolerance 误差上限。 */
void near(float a, float b, float tolerance = 1e-6f) {
    check(std::isfinite(a) && std::isfinite(b) && std::abs(a - b) <= tolerance, "Numeric mismatch");
}
/** @brief 用于构造容器二进制夹具的字节数组。 */
using Bytes = std::vector<std::byte>;
/** @brief 以小端顺序追加整数的低n字节。 @param b 目标字节数组。 @param value 整数。 @param n 字节数。 */
void put(Bytes& b, uint64_t value, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        b.push_back(std::byte((value >> (8 * i)) & 255));
    }
}
/** @brief 追加GGUF字符串的64位长度及原始字符。 @param b 目标字节数组。 @param s 字符串。 */
void str(Bytes& b, std::string_view s) {
    put(b, s.size(), 8);
    for (char c : s) {
        b.push_back(std::byte(c));
    }
}
/** @brief 追加F32位模式的小端表示。 @param b 目标字节数组。 @param f 数值。 */
void f32(Bytes& b, float f) {
    put(b, std::bit_cast<uint32_t>(f), 4);
}
/** @brief 管理单次测试的临时夹具目录，在析构时清理文件。 */
struct Temp {
    std::filesystem::path path; ///< mkdtemp创建的专用目录。
    /** @brief 创建唯一临时目录，失败时抛出异常。 */
    Temp() {
        char name[] = "/tmp/kernstride-test-XXXXXX";
        auto p = ::mkdtemp(name);
        if (!p) {
            throw std::runtime_error("mkdtemp failed");
        }
        path = p;
    }
    /** @brief 尝试删除目录及夹具，析构时不抛出清理错误。 */
    ~Temp() {
        std::error_code ec;
        std::filesystem::remove_all(path, ec);
    }
    /** @brief 写入二进制夹具并检查写入结果。
     * @param name 目录内文件名。 @param bytes 完整数据。 @return 创建的文件路径。 */
    std::filesystem::path write(std::string_view name, const Bytes& bytes) {
        auto p = path / name;
        std::ofstream f(p, std::ios::binary);
        f.write(reinterpret_cast<const char*>(bytes.data()), std::streamsize(bytes.size()));
        if (!f) {
            throw std::runtime_error("Fixture write failed");
        }
        return p;
    }
    /** @brief 将字符串按原始字节写入夹具。
     * @param name 目录内文件名。 @param s 文本。 @return 创建的文件路径。 */
    std::filesystem::path text(std::string_view name, std::string_view s) {
        Bytes b;
        for (char c : s) {
            b.push_back(std::byte(c));
        }
        return write(name, b);
    }
};
/** @brief 构造包含两个张量的GGUF解析夹具。
 * @param second_offset 第二个张量的数据偏移。 @param type 第一个张量的GGUF类型编号。
 * @return 含头部、元数据、张量目录和负载的完整字节数组。 */
Bytes gguf(uint64_t second_offset = 64, uint32_t type = 8) {
    Bytes b;
    put(b, 0x46554747, 4);
    put(b, 3, 4);
    put(b, 2, 8);
    put(b, 1, 8);
    str(b, "general.architecture");
    put(b, 8, 4);
    str(b, "synthetic");
    str(b, "a");
    put(b, 1, 4);
    put(b, 32, 8);
    put(b, type, 4);
    put(b, 0, 8);
    str(b, "b");
    put(b, 1, 4);
    put(b, 1, 8);
    put(b, 0, 4);
    put(b, second_offset, 8);
    while (b.size() % 32) {
        b.push_back(std::byte{});
    }
    const size_t begin = b.size();
    b.resize(begin + 68);
    b[begin] = std::byte{0};
    b[begin + 1] = std::byte{0x3c};
    b[begin + 2] = std::byte{2};
    auto bits = std::bit_cast<uint32_t>(3.0f);
    for (size_t i = 0; i < 4; ++i) {
        b[begin + 64 + i] = std::byte((bits >> (8 * i)) & 255);
    }
    return b;
}
/** @brief 拼接Safetensors头部长度、JSON头和数据区。
 * @param header JSON头部。 @param data 数据区。 @return 完整容器字节数组。 */
Bytes safe(std::string_view header, Bytes data) {
    Bytes b;
    put(b, header.size(), 8);
    for (char c : header) {
        b.push_back(std::byte(c));
    }
    b.insert(b.end(), data.begin(), data.end());
    return b;
}
/** @brief 验证尺寸加乘和对齐计算的正常结果与溢出拒绝。 */
void integer_bounds() {
    check(checked_add(7, 9) == 16, "add");
    check(checked_mul(7, 9) == 63, "mul");
    check(align_up(33, 32) == 64, "align");
    rejected(attempt([] { return checked_add(UINT64_MAX, 1); }), ErrorCode::overflow);
    rejected(attempt([] { return checked_mul(UINT64_MAX, 2); }), ErrorCode::overflow);
    rejected(attempt([] { return align_up(UINT64_MAX, 32); }), ErrorCode::overflow);
    rejected(attempt([] { return align_up(0, 0); }), ErrorCode::invalid_format);
    rejected(attempt([] { return align_up(0, 3); }), ErrorCode::invalid_format);
}
/** @brief 验证严格 JSON 类型访问、数值精度、UTF-8、重复键及解析预算。 */
void json_parser() {
    const auto v = must(json::parse(R"({"i":18446744073709551615,"s":"\uD83D\uDE00","a":[true,null,-1,1.5e2]})"));
    check(v.at("i").u64() == UINT64_MAX, "exact uint64");
    check(v.at("s").string() == "😀", "surrogate pair");
    near(float(v.at("a").array()[3].real()), 150);
    check(must(json::parse(json::dump(v))).at("i").u64() == UINT64_MAX, "roundtrip");
    for (const auto s : {"{\"a\":1,\"a\":2}",
                         "[1,]",
                         "{\"a\":1,}",
                         "01",
                         "1.",
                         "1e+",
                         "true false",
                         "\"\\uD800\"",
                         "\"\\uDC00\"",
                         "\"\\x41\""}) {
        rejected(json::parse(s), ErrorCode::invalid_format);
    }
    const std::string invalid = "\"\xc0\xaf\"";
    rejected(json::parse(invalid), ErrorCode::invalid_format);
    rejected(json::parse("[[[]]]", {1024, 100, 1}), ErrorCode::resource_limit);
    rejected(json::parse("[1,2,3]", {1024, 3, 10}), ErrorCode::resource_limit);
    rejected(attempt([&] { return must(json::parse("18446744073709551616")).u64(); }), ErrorCode::invalid_format);
    rejected(attempt([&] { return must(json::parse("1e3")).u64(); }), ErrorCode::invalid_format);
    rejected(attempt([&] { return must(json::parse("-1")).u64(); }), ErrorCode::invalid_format);
    rejected(attempt([&] { return must(json::parse("1e999")).real(); }), ErrorCode::invalid_format);
    check(!json::valid_utf8("\xed\xa0\x80"), "surrogate UTF8 rejected");
    check(!json::valid_utf8("\xf4\x90\x80\x80"), "out of Unicode range");
}
/** @brief 验证映射生命周期、GGUF 布局以及逐字节截断输入的拒绝行为。 */
void mapped_and_gguf() {
    Temp temp;
    auto path = temp.write("tiny.gguf", gguf());
    auto c = must(read_gguf(path));
    check(c.tensors.size() == 2, "GGUF directory");
    check(c.metadata.at("general.architecture").string() == "synthetic", "GGUF metadata");
    const auto t = c.tensors.at("a");
    c = Container{};
    std::array<float, 32> out{};
    must(cpu::decode(t.dtype, t.data(), out));
    near(out[0], 2);
    near(out[1], 0);
    rejected(attempt([&] { return t.owner->slice(UINT64_MAX, 1); }), ErrorCode::bounds);
    rejected(read_gguf(temp.write("overlap.gguf", gguf(32))), ErrorCode::invalid_format);
    rejected(read_gguf(temp.write("unknown.gguf", gguf(64, 999))), ErrorCode::unsupported);
    rejected(read_gguf(temp.write("unaligned.gguf", gguf(1))), ErrorCode::invalid_format);
    auto bytes = gguf();
    for (size_t n = 1; n < bytes.size(); ++n) {
        Bytes prefix(bytes.begin(), bytes.begin() + n);
        auto r = read_gguf(temp.write("truncated.gguf", prefix));
        check(!r, "Every truncated GGUF must fail");
    }
    rejected(inspect_model(path), ErrorCode::unsupported);
    rejected(MappedFile::open(temp.text("empty", "")), ErrorCode::invalid_format);
}
/** @brief 验证 Safetensors 字节范围、数据空洞、分片索引和非法路径的拒绝。 */
void safetensors() {
    Temp temp;
    Bytes data;
    f32(data, 1);
    f32(data, -2);
    auto bytes = safe(R"({"x":{"dtype":"F32","shape":[2],"data_offsets":[0,8]}})", data);
    auto c = must(read_safetensors(temp.write("a.safetensors", bytes)));
    check(c.tensors.at("x").bytes == 8, "Safetensors bytes");
    std::array<float, 2> out{};
    must(cpu::decode(DType::f32, c.tensors.at("x").data(), out));
    near(out[1], -2);
    rejected(read_safetensors(temp.write("bad.safetensors",
                                         safe(R"({"x":{"dtype":"F32","shape":[3],"data_offsets":[0,8]}})", data))),
             ErrorCode::invalid_format);
    rejected(read_safetensors(temp.write("bad.safetensors",
                                         safe(R"({"x":{"dtype":"F32","shape":[1],"data_offsets":[4,8]}})", data))),
             ErrorCode::invalid_format);
    rejected(read_safetensors(temp.write("bad.safetensors",
                                         safe(R"({"x":{"dtype":"F32","shape":[2],"data_offsets":[8,0]}})", data))),
             ErrorCode::bounds);
    rejected(read_safetensors(temp.write(
                 "bad.safetensors",
                 safe(R"({"x":{"dtype":"F32","shape":[18446744073709551615,2],"data_offsets":[0,8]}})", data))),
             ErrorCode::overflow);
    temp.write("a.safetensors", bytes);
    temp.text("model.safetensors.index.json", R"({"metadata":{"total_size":8},"weight_map":{"x":"a.safetensors"}})");
    auto indexed = must(read_safetensors_index(temp.path));
    check(indexed.tensors.size() == 1, "shard index");
    temp.write("hash.safetensors", safe(R"({"hash":{"dtype":"I64","shape":[1],"data_offsets":[0,8]}})", Bytes(8)));
    temp.text("model.safetensors.index.json",
              R"({"metadata":{"total_size":16.0},"weight_map":{"hash":"hash.safetensors","x":"a.safetensors"}})");
    auto with_hash = must(read_safetensors_index(temp.path));
    check(with_hash.tensors.at("hash").dtype == DType::i64, "Safetensors index with I64 and integral decimal size");
    temp.text("model.safetensors.index.json", R"({"metadata":{"total_size":8.5},"weight_map":{"x":"a.safetensors"}})");
    rejected(read_safetensors_index(temp.path), ErrorCode::invalid_format);
    temp.text("model.safetensors.index.json", R"({"weight_map":{"x":"../a.safetensors"}})");
    rejected(read_safetensors_index(temp.path), ErrorCode::invalid_format);
    temp.text("model.safetensors.index.json", R"({"weight_map":{"y":"a.safetensors"}})");
    rejected(read_safetensors_index(temp.path), ErrorCode::invalid_format);
    temp.text("model.safetensors.index.json", R"({"metadata":{"total_size":9},"weight_map":{"x":"a.safetensors"}})");
    rejected(read_safetensors_index(temp.path), ErrorCode::invalid_format);
}
/** @brief 验证权重身份清单匹配及文件名、长度和哈希不一致时的拒绝。 */
void identity() {
    Temp temp;
    Model model;
    model.architecture = "qwen4exp";
    model.weights.format = "sharded-safetensors";
    model.weights.files.push_back(must(MappedFile::open(temp.text("weights.bin", "abc"))));
    const auto expected = must(json::parse(
        R"({"files":[{"path":"weights.bin","bytes":3,"sha256":"ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"}]})"));
    auto computed = model_manifest(model, true);
    must(verify_weight_identity(computed, expected));
    rejected(verify_weight_identity(model_manifest(model, false), expected), ErrorCode::invalid_argument);
    auto wrong = expected;
    std::get<json::Value::Object>(
        std::get<json::Value::Array>(std::get<json::Value::Object>(wrong.data).at("files").data)[0].data)["bytes"] =
        json::number(uint64_t(4));
    rejected(verify_weight_identity(computed, wrong), ErrorCode::invalid_format);
    auto bad_sha = expected;
    std::get<json::Value::Object>(
        std::get<json::Value::Array>(std::get<json::Value::Object>(bad_sha.data).at("files").data)[0].data)["sha256"] =
        json::Value(std::string(64, '0'));
    rejected(verify_weight_identity(computed, bad_sha), ErrorCode::invalid_format);
    auto with_sidecar = expected;
    std::get<json::Value::Array>(std::get<json::Value::Object>(with_sidecar.data).at("files").data)
        .push_back(json::Value(json::Value::Object{{"path", json::Value(std::string("config.json"))}}));
    must(verify_weight_identity(computed, with_sidecar));
    check(!computed.at("artifact_identity_verified").boolean(), "Weight hash does not imply sidecar identity");
}
/** @brief 验证 F16 特殊值、全部 BF16 位模式往返与 MXFP8 特定编码。 */
void float_formats() {
    near(cpu::f16_to_f32(0x3c00), 1);
    near(cpu::f16_to_f32(1), std::ldexp(1.0f, -24), 0);
    near(cpu::f16_to_f32(0x7bff), 65504, 0);
    check(std::signbit(cpu::f16_to_f32(0x8000)), "negative half zero");
    check(std::isinf(cpu::f16_to_f32(0x7c00)), "half inf");
    check(std::isnan(cpu::f16_to_f32(0x7e00)), "half NaN");
    check(cpu::f32_to_bf16(std::bit_cast<float>(0x3f808000u)) == 0x3f80, "BF16 even tie");
    check(cpu::f32_to_bf16(std::bit_cast<float>(0x3f818000u)) == 0x3f82, "BF16 odd tie");
    check(std::isnan(cpu::bf16_to_f32(cpu::f32_to_bf16(std::bit_cast<float>(0x7f800001u)))), "BF16 NaN not infinity");
    for (uint32_t bits = 0; bits <= 65535; ++bits) {
        auto x = cpu::bf16_to_f32(uint16_t(bits));
        if (!std::isnan(x)) {
            check(cpu::f32_to_bf16(x) == bits, "BF16 roundtrip");
        }
    }
    near(cpu::mxfp8_to_f32(0x7f, 127), 480, 0);
    near(cpu::mxfp8_to_f32(0xff, 127), -480, 0);
    near(cpu::mxfp8_to_f32(1, 127), std::ldexp(1.0f, -9), 0);
    near(cpu::mxfp8_to_f32(0x38, 127), 1, 0);
    check(std::signbit(cpu::mxfp8_to_f32(0x80, 127)), "MXFP8 negative zero");
    check(std::isnan(cpu::mxfp8_to_f32(0, 255)), "E8M0 reserved NaN");
}
/** @brief 验证 GGML 量化块的完整元素顺序、各位平面及输入长度约束。 */
void quantized_blocks() {
    // Construct independent encodings from chosen logical values, scales and minima.
    {
        Bytes b(22);
        b[1] = std::byte{0x38};
        std::array<float, 32> actual{}, expected{};
        for (size_t i = 0; i < expected.size(); ++i) {
            const unsigned code = static_cast<unsigned>((i * 13 + 7) % 32);
            b[2 + i / 8] |= std::byte((code >> 4) << (i % 8));
            b[6 + i % 16] |= std::byte((code & 15) << (i < 16 ? 0 : 4));
            expected[i] = (static_cast<float>(code) - 16.f) / 2.f;
        }
        check(ggml_type(6) == DType::q5_0, "GGUF Q5_0 type code");
        must(cpu::decode(DType::q5_0, b, actual));
        check(actual == expected, "Q5_0 split nibbles and high bits");
        check(!cpu::decode(DType::q5_0, std::span(b).first(21), actual), "Reject truncated Q5_0 block");
    }
    const unsigned sc[8] = {20, 12, 44, 8, 33, 25, 17, 9}, mn[8] = {4, 16, 8, 24, 12, 20, 28, 36};
    for (auto type : {DType::q4_k, DType::q5_k}) {
        const auto info = type_info(type);
        Bytes b(info.block_bytes);
        b[1] = std::byte{0x28};
        b[3] = std::byte{0x20};
        for (size_t j = 0; j < 4; ++j) {
            b[4 + j] = std::byte(sc[j] | ((sc[j + 4] >> 4) << 6));
            b[8 + j] = std::byte(mn[j] | ((mn[j + 4] >> 4) << 6));
            b[12 + j] = std::byte((sc[j + 4] & 15) | ((mn[j + 4] & 15) << 4));
        }
        const size_t qs = type == DType::q4_k ? 16 : 48;
        const unsigned mask = type == DType::q4_k ? 15 : 31;
        std::array<unsigned, 256> codes{};
        for (size_t j = 0; j < 256; ++j) {
            codes[j] = unsigned((j * 7 + 11) & mask);
        }
        for (size_t j = 0; j < 256; ++j) {
            const size_t group = j / 64, lane = j % 32, half = (j % 64) / 32;
            b[qs + group * 32 + lane] |= std::byte((codes[j] & 15) << (4 * half));
            if (type == DType::q5_k) {
                b[16 + lane] |= std::byte((codes[j] >> 4) << (2 * group + half));
            }
        }
        std::array<float, 256> out;
        must(cpu::decode(type, b, out));
        for (size_t j = 0; j < 256; ++j) {
            near(out[j], std::ldexp(float(sc[j / 32] * codes[j]), -5) - std::ldexp(float(mn[j / 32]), -7), 0);
        }
        rejected(cpu::decode(type, std::span(b).first(b.size() - 1), out), ErrorCode::bounds);
    }
    Bytes b(210);
    b[209] = std::byte{0x38}; // d=0.5
    std::array<int, 256> codes{};
    std::array<int, 16> scales{};
    for (size_t i = 0; i < 16; ++i) {
        scales[i] = int(i) - 8;
        b[192 + i] = std::byte(uint8_t(int8_t(scales[i])));
    }
    for (size_t i = 0; i < 256; ++i) {
        const int code = int((i * 13 + 9) % 64);
        codes[i] = code - 32;
        size_t half = i / 128, quarter = (i % 128) / 32, lane = i % 32;
        const size_t qlo = half * 64 + lane + (quarter % 2) * 32;
        b[qlo] |= std::byte((code & 15) << (quarter / 2 * 4));
        b[128 + half * 32 + lane] |= std::byte((code >> 4) << (quarter * 2));
    }
    std::array<float, 256> out;
    must(cpu::decode(DType::q6_k, b, out));
    for (size_t i = 0; i < 256; ++i) {
        near(out[i], 0.5f * float(scales[i / 16]) * float(codes[i]), 0);
    }
}
/** @brief 验证标量归一化、矩阵向量乘、softmax 与半区 RoPE 的数值及拒绝条件。 */
void operators() {
    const std::array<float, 2> x{3, 4}, ones{1, 1}, zeros{0, 0};
    auto n = must(cpu::rms_norm(x, {}, 0.5f, cpu::Gain::none));
    near(n[0], 3 / std::sqrt(13.0f));
    auto gain = must(cpu::rms_norm(x, ones, 0.5f, cpu::Gain::ordinary));
    auto centered = must(cpu::rms_norm(x, zeros, 0.5f, cpu::Gain::centered));
    check(gain == n && centered == n, "gain modes");
    rejected(cpu::rms_norm(x, ones, -1, cpu::Gain::ordinary), ErrorCode::invalid_argument);
    Bytes matrix;
    for (float v : {1, 2, 3, 4, 5, 6}) {
        f32(matrix, v);
    }
    const std::array<float, 3> vec{2, 0, -1};
    auto y = must(cpu::matvec(DType::f32, matrix, 2, 3, vec));
    near(y[0], -1, 0);
    near(y[1], 2, 0);
    rejected(cpu::matvec(DType::f32, matrix, 3, 3, vec), ErrorCode::bounds);
    Bytes packed(64, std::byte{0x38}), scales(2, std::byte{127});
    std::array<float, 32> input{};
    input.fill(1);
    auto mx = must(cpu::matvec_mxfp8(packed, scales, 2, 32, input));
    near(mx[0], 32, 0);
    near(mx[1], 32, 0);
    const std::array<float, 3> logits{1000, 1000, -INFINITY};
    auto s = must(cpu::softmax(logits));
    near(s[0], 0.5, 0);
    near(s[2], 0, 0);
    const std::array<float, 1> masked{-INFINITY};
    rejected(cpu::softmax(masked), ErrorCode::numerical);
    const std::array<float, 4> rope{1, 0, 0, 1};
    auto r = must(cpu::rope_half_split(rope, 1, 4, 2, 1, 10000));
    near(r[0], std::cos(1.0f));
    near(r[1], std::sin(1.0f));
    near(r[2], 0, 0);
    near(r[3], 1, 0);
    const std::array<float, 1> nan{NAN};
    rejected(cpu::rms_norm(nan, {}, 1e-5, cpu::Gain::none), ErrorCode::numerical);
}
/**
 * @brief 逐位比较固定 MXFP8 全数据码及真实分组的外部解码参考。
 * @param baseline 含 mxfp8-dequant-fixture.json 的保留基线目录。
 */
void fixture(const std::filesystem::path& baseline) {
    auto f = must(read_json_file(baseline / "mxfp8-dequant-fixture.json"));
    const auto& all = f.at("all_payload_codes_scale_127");
    const auto& codes = all.at("codes_u8").array();
    const auto& expected = all.at("output_f32_bits_le").array();
    check(codes.size() == 256 && expected.size() == 256, "full MXFP8 code fixture");
    for (size_t i = 0; i < 256; ++i) {
        check(std::bit_cast<uint32_t>(cpu::mxfp8_to_f32(uint8_t(codes[i].u64()), 127)) == expected[i].u64(),
              "MXFP8 fixed reference bits");
    }
    const auto& sample = f.at("artifact_sample");
    Bytes packed;
    for (const auto& n : sample.at("packed_u32_le").array()) {
        put(packed, n.u64(), 4);
    }
    Bytes scale{std::byte(sample.at("scale_u8").u64())};
    std::array<float, 32> out;
    must(cpu::decode_mxfp8(packed, scale, out));
    for (size_t i = 0; i < 32; ++i) {
        check(std::bit_cast<uint32_t>(out[i]) == sample.at("output_f32_bits_le").array()[i].u64(), "real MXFP8 group");
    }
}
} // namespace
/**
 * @brief 运行自包含回归，并在给出基线目录时追加外部 MXFP8 参考检查。
 * @param argc 参数数量；等于 2 时启用外部参考检查。
 * @param argv 可选第二项为基线目录。
 * @return 所有检查成功为 0，任一测试抛出异常为 1。
 */
int main(int argc, char** argv) {
    size_t cases = 0;
    auto run = [&](std::string_view name, auto fn) {
        try {
            fn();
            ++cases;
            std::println("PASS {}", name);
        }
        catch (const std::exception& e) {
            std::println(stderr, "FAIL {}: {}", name, e.what());
            throw;
        }
    };
    try {
        run("checked arithmetic", integer_bounds);
        run("strict JSON/UTF8", json_parser);
        run("mapped GGUF and all truncations", mapped_and_gguf);
        run("Safetensors and index rejection", safetensors);
        run("file SHA256 identity", identity);
        run("float formats exhaustive BF16 roundtrip", float_formats);
        run("all lanes Q5_0 Q4_K Q5_K Q6_K", quantized_blocks);
        run("scalar operators", operators);
        if (argc == 2) {
            run("fixed external MXFP8 fixture", [&] { fixture(argv[1]); });
        }
        std::println("{} cases, {} assertions; PASS", cases, assertions);
        return 0;
    }
    catch (const std::exception&) {
        return 1;
    }
}
