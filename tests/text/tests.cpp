/** @file
 * @brief 验证全部 Unicode 标量、畸形字节增量边界及固定 Qwen 完整词表。 */
#include <CommonCrypto/CommonDigest.h>
#include <bit>
#include <cstdio>
#include <fstream>
#include <print>
#include <stdexcept>
#include "kernstride/generation.hpp"
#include "kernstride/text_decoder.hpp"
namespace {
using namespace engine;
/** @brief 检查条件。 @param ok 条件。 @param text 错误信息。 */
void check(bool ok, std::string_view text) {
    if (!ok) {
        throw std::runtime_error(std::string(text));
    }
}
/** @brief 提取成功值。 @tparam T 值类型。 @param r 结果。 @return 成功值。 */
template <class T>
T take(Result<T> r) {
    if (!r) {
        throw std::runtime_error(r.error().message);
    }
    return std::move(*r);
}
/** @brief 将一个有效码点编码为测试字节。 @param cp Unicode 标量。 @return UTF-8 字节。 */
std::string scalar(uint32_t cp) {
    if (cp < 0x80) {
        return std::string(1, static_cast<char>(cp));
    }
    if (cp < 0x800) {
        return {static_cast<char>(0xc0 | (cp >> 6)), static_cast<char>(0x80 | (cp & 63))};
    }
    if (cp < 0x10000) {
        return {static_cast<char>(0xe0 | (cp >> 12)),
                static_cast<char>(0x80 | ((cp >> 6) & 63)),
                static_cast<char>(0x80 | (cp & 63))};
    }
    return {static_cast<char>(0xf0 | (cp >> 18)),
            static_cast<char>(0x80 | ((cp >> 12) & 63)),
            static_cast<char>(0x80 | ((cp >> 6) & 63)),
            static_cast<char>(0x80 | (cp & 63))};
}
/** @brief 验证字节字母表、全 Unicode 标量及重置/结束契约。 */
void unit() {
    uint32_t extra = 256;
    std::string glyphs, bytes;
    for (uint32_t b = 0; b < 256; ++b) {
        const bool direct = (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || b >= 174;
        const auto glyph = scalar(direct ? b : extra++);
        const auto expected = std::string(1, static_cast<char>(b));
        check(take(decode_bytelevel_piece(glyph)) == expected, "All 256 byte glyphs");
        glyphs += glyph;
        bytes += expected;
    }
    check(take(decode_bytelevel_piece(glyphs)) == bytes, "Concatenated byte alphabet including NUL");
    for (auto bad : {" ",
                     "\n",
                     "\xc0\x80",
                     "\xc2",
                     "\xc2"
                     "A",
                     "\xc2\xad",
                     "你",
                     "\xc5\x84",
                     "\xff"}) {
        check(!decode_bytelevel_piece(bad), "Reject unmapped/malformed glyph");
    }
    check(take(decode_bytelevel_piece("")).empty(), "Empty piece");
    IncrementalUtf8 d;
    size_t count = 0;
    for (uint32_t cp = 0; cp <= 0x10ffff; ++cp) {
        if (cp >= 0xd800 && cp <= 0xdfff) {
            continue;
        }
        d.reset();
        const auto encoded = scalar(cp);
        std::string decoded;
        for (size_t i = 0; i < encoded.size(); ++i) {
            const auto piece = take(d.push(std::string_view(encoded).substr(i, 1)));
            check(i + 1 == encoded.size() ? piece == encoded : piece.empty(), "Complete scalar emission timing");
            decoded += piece;
        }
        decoded += take(d.finish());
        check(decoded == encoded && d.finished() && d.pending_bytes() == 0,
              "All Unicode scalars including noncharacters");
        ++count;
    }
    check(count == 1112064, "Full scalar coverage");
    check(!d.push("a") && d.finished() && take(d.finish()).empty(),
          "Finished decoder rejects append; finish idempotent");
    d.reset();
    check(take(d.push("\xe4\xbd")).empty() && d.pending_bytes() == 2, "Pending incomplete sequence");
    check(take(d.push("")).empty() && d.pending_bytes() == 2, "Empty chunk does not flush");
    d.reset();
    check(!d.finished() && d.pending_bytes() == 0 && take(d.finish()).empty(), "Reset discards pending bytes");
    check(!QwenPieceDecoder::from_metadata(json::Value(json::Value::Object{})), "Reject absent profile");
    std::println("PASS 256 byte mappings and 1112064 Unicode scalars");
}
/** @brief 验证生成停止时 UTF-8 尾部收尾，EOG 不进入原始字节流。 */
void generation_output() {
    const std::array pieces{std::string("\xe4"), std::string("\xbd"), std::string("\xa0"), std::string("<EOG>")};
    for (int scenario = 0; scenario < 4; ++scenario) {
        const std::vector<uint32_t> choices =
            scenario == 3 ? std::vector<uint32_t>{0, 1, 2, 3} : std::vector<uint32_t>{0, 1, 3};
        IncrementalUtf8 decoder;
        std::string raw, visible;
        size_t consumed = 0;
        const auto result = take(generate_greedy(
            std::array{0u},
            {4, scenario == 1 ? 2u : 4u, scenario == 0 ? 2u : 4u, std::array{3u}},
            [&](uint32_t, bool) -> Result<GenerationStep> {
                std::vector<float> logits(4, -1);
                logits.at(choices.at(consumed)) = 1;
                return GenerationStep{std::move(logits), ++consumed};
            },
            [&](const GenerationSelection& selection) {
                if (!selection.is_eog) {
                    raw += pieces[selection.token];
                    visible += take(decoder.push(pieces[selection.token]));
                }
            }));
        visible += take(decoder.finish());
        check(result.stop == (scenario == 0   ? StopReason::max_tokens
                              : scenario == 1 ? StopReason::context_limit
                                              : StopReason::eos),
              "UTF-8 stop reason");
        check(raw == (scenario == 3 ? "\xe4\xbd\xa0" : "\xe4\xbd") && visible == (scenario == 3 ? "你" : "�"),
              "EOG excluded and partial tail replaced once");
        check(result.consumed_count == result.selected_ids.size(), "Final selection not consumed");
    }
}
/** @brief 加载并核验小型参考文件。 @param path 文件。 @param expected 固定 SHA-256。 @return 字节。 */
std::string fixture(const char* path, std::string_view expected) {
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    check(bool(in) && in.tellg() >= 0 && in.tellg() <= 64 * 1024 * 1024, "Missing/oversized fixture");
    const auto size = static_cast<size_t>(in.tellg());
    in.seekg(0);
    std::string bytes(size, '\0');
    in.read(bytes.data(), static_cast<std::streamsize>(size));
    check(bool(in), "Truncated fixture");
    std::array<unsigned char, CC_SHA256_DIGEST_LENGTH> hash{};
    CC_SHA256(bytes.data(), static_cast<CC_LONG>(bytes.size()), hash.data());
    std::string hex;
    for (auto b : hash) {
        hex += "0123456789abcdef"[b >> 4];
        hex += "0123456789abcdef"[b & 15];
    }
    check(hex == expected, "Fixture SHA-256 mismatch");
    return bytes;
}
/** @brief 有界的小端参考文件读取器。 */
struct Reader {
    std::string_view bytes; ///< 尚未消费的字节。
    /** @brief 读取 u32。 @return 数值。 */
    uint32_t u32() {
        check(bytes.size() >= 4, "Truncated u32");
        uint32_t x = 0;
        for (size_t i = 0; i < 4; ++i) {
            x |= uint32_t(static_cast<unsigned char>(bytes[i])) << (8 * i);
        }
        bytes.remove_prefix(4);
        return x;
    }
    /** @brief 读取长度前缀的字节串。 @return 借用片段。 */
    std::string_view string() {
        const auto n = u32();
        check(n <= bytes.size(), "Truncated string");
        const auto value = bytes.substr(0, n);
        bytes.remove_prefix(n);
        return value;
    }
};
/** @brief 对每个输入逐字节及全部二分位置比较固定 Python 参考。 @param path 夹具文件。 */
void utf8_reference(const char* path) {
    const auto bytes = fixture(path, "89676cac9c416f36f8839a3488ac7c2b25771f0f5ef1c0eebfb7e2cebfa6ad5d");
    check(bytes.starts_with("UTF80001"), "UTF-8 fixture magic");
    Reader r{std::string_view(bytes).substr(8)};
    const auto count = r.u32();
    check(count == 142853, "UTF-8 fixture coverage");
    for (uint32_t i = 0; i < count; ++i) {
        const auto input = r.string();
        IncrementalUtf8 d;
        std::string expected;
        for (size_t b = 0; b < input.size(); ++b) {
            const auto chunk = r.string();
            expected += chunk;
            check(take(d.push(input.substr(b, 1))) == chunk, "Incremental reference timing mismatch");
        }
        const auto tail = r.string();
        expected += tail;
        check(take(d.finish()) == tail, "Final maximal-subpart flush mismatch");
        for (size_t split = 0; split <= input.size(); ++split) {
            d.reset();
            std::string result = take(d.push(input.substr(0, split)));
            result += take(d.push(input.substr(split)));
            result += take(d.finish());
            check(result == expected && json::valid_utf8(result), "Chunk partition invariance");
        }
    }
    check(r.bytes.empty(), "Trailing UTF-8 reference bytes");
    std::println("PASS 142853 external UTF-8 cases and all two-chunk partitions");
}
/** @brief 解码样本中的十六进制。 @param text 小写十六进制。 @return 字节。 */
std::string unhex(std::string_view text) {
    check(text.size() % 2 == 0, "Odd hex");
    std::string out;
    const auto nibble = [](char c) {
        const auto p = std::string_view("0123456789abcdef").find(c);
        check(p != std::string_view::npos, "Invalid hex");
        return p;
    };
    for (size_t i = 0; i < text.size(); i += 2) {
        out.push_back(static_cast<char>(nibble(text[i]) * 16 + nibble(text[i + 1])));
    }
    return out;
}
/** @brief 比较已有 18 个显示样本；可同时核对 9 个真实 Qwen ID 字节。 @param path JSON。 @param decoder 可选 Qwen
 * 解码器。 */
void retained(const char* path, const QwenPieceDecoder* decoder = nullptr) {
    const auto data =
        take(json::parse(fixture(path, "ecfb9ed21c5dcaa43044b0da8a2169be8ad3c5d475a83688f244ced4c03e6b11")));
    size_t count = 0, qwen = 0;
    for (const auto& row : data.at("cases").array()) {
        const auto bytes = unhex(row.at("raw_bytes_hex").string());
        IncrementalUtf8 d;
        const auto& emitted = row.at("incremental_emissions_per_byte").array();
        check(emitted.size() == bytes.size(), "Retained shape");
        std::string output;
        for (size_t i = 0; i < bytes.size(); ++i) {
            const auto piece = take(d.push(std::string_view(bytes).substr(i, 1)));
            check(piece == emitted[i].string(), "Retained timing");
            output += piece;
        }
        const auto tail = take(d.finish());
        check(tail == row.at("expected_flush_utf8").string(), "Retained flush");
        output += tail;
        check(output == row.at("expected_decoded_utf8").string(), "Retained complete text");
        ++count;
        if (decoder && row.at("profile").string() == "qwen-gguf-bytelevel") {
            std::string raw;
            for (const auto& id : row.at("input_single_byte_token_ids").array()) {
                raw += take(decoder->piece(static_cast<uint32_t>(id.u64())));
            }
            check(raw == bytes, "Retained Qwen IDs to raw bytes");
            ++qwen;
        }
    }
    check(count == 18 && (!decoder || qwen == 9), "Retained decoder case count");
    std::println("PASS 18 retained display cases; Qwen ID cases={}", qwen);
}
/** @brief 全词表逐字节核对两种控制渲染策略。 @param path GGUF。 @param expected 参考片段。 @param digest 独立参考摘要。 @param cases 可选显示样本。
 */
void vocabulary(const char* path, const char* expected, const char* digest, const char* cases) {
    auto decoder = take(QwenPieceDecoder::load(path));
    const auto bytes = fixture(expected, digest);
    check(bytes.starts_with("QPIECE01"), "Piece fixture magic");
    Reader r{std::string_view(bytes).substr(8)};
    check(r.u32() == 248320, "Piece count");
    for (uint32_t id = 0; id < 248320; ++id) {
        check(take(decoder.piece(id, SpecialTokenRendering::literal)) == r.string(), "Full literal pieces mismatch");
        check(take(decoder.piece(id, SpecialTokenRendering::omit_control)) == r.string(),
              "Full omit-control pieces mismatch");
    }
    check(r.bytes.empty(), "Trailing piece bytes");
    check(!decoder.piece(248320) && !decoder.piece(UINT32_MAX) &&
              !decoder.piece(0, static_cast<SpecialTokenRendering>(99)),
          "Reject invalid piece arguments");
    check(take(decoder.piece(248068, SpecialTokenRendering::omit_control)).empty(),
          "Qwen4 control token is omitted");
    check(take(decoder.piece(248077)).empty(), "Unused token empty by fixed reference");
    check(decoder.model_end_tokens().size() == 2, "GGUF EOG cardinality");
    auto container = take(read_gguf(path));
    auto& meta = std::get<json::Value::Object>(container.metadata.data);
    auto& tokens = std::get<json::Value::Array>(meta.at("tokenizer.ggml.tokens").data);
    auto& types = std::get<json::Value::Array>(meta.at("tokenizer.ggml.token_type").data);
    const auto first = tokens[0];
    const auto eog = tokens[248046];
    for (auto bad : {std::string(""), std::string(" "), tokens[1].string()}) {
        tokens[0] = json::Value(bad);
        check(!QwenPieceDecoder::from_metadata(container.metadata), "Reject empty/unmapped/duplicate vocabulary token");
    }
    tokens[0] = first;
    types[0] = json::number(uint64_t(6));
    check(!QwenPieceDecoder::from_metadata(container.metadata), "Reject unexpected byte fallback profile");
    types[0] = json::number(uint64_t(1));
    tokens[248046] = json::Value(std::string("<|wrong_eog|>"));
    check(!QwenPieceDecoder::from_metadata(container.metadata), "Reject wrong EOG label");
    tokens[248046] = eog;
    meta["tokenizer.ggml.pre"] = json::Value(std::string("other"));
    check(!QwenPieceDecoder::from_metadata(container.metadata), "Reject different tokenizer profile");
    if (cases) {
        retained(cases, &decoder);
    }
    std::println("PASS 248320 token pieces in both rendering modes");
}
} // namespace
/** @brief 运行独立单元、字节夹具或真实词表测试。 @param argc 参数数。 @param argv 测试选项。 @return 成功为零。 */
int main(int argc, char** argv) {
    try {
        if (argc == 1) {
            unit();
            generation_output();
        } else if (argc == 3 && std::string_view(argv[1]) == "--utf8") {
            utf8_reference(argv[2]);
        } else if (argc == 3 && std::string_view(argv[1]) == "--retained") {
            retained(argv[2]);
        } else if ((argc == 5 || argc == 6) && std::string_view(argv[1]) == "--qwen4") {
            vocabulary(argv[2], argv[3], argv[4], argc == 6 ? argv[5] : nullptr);
        } else {
            throw std::runtime_error(
                "Usage: ks_text_tests [--utf8 FIXTURE | --retained CASES | --qwen4 GGUF PIECES SHA256 [CASES]]");
        }
        return 0;
    }
    catch (const std::exception& e) {
        std::println(stderr, "{}", e.what());
        return 1;
    }
}
