/** @file
 * @brief ByteLevel 逆映射、固定 Qwen 词元类型及增量 UTF-8 maximal-subpart 转换。 */
#include <algorithm>
#include <array>
#include <set>

#include "kernstride/text_decoder.hpp"

#include "qwen_mlx_vocab.hpp"
namespace engine {
namespace {
    /** @brief 提取成功值。 @tparam T 值类型。 @param r 结果。 @return 成功值。 */
    template <class T>
    T take(Result<T> r) {
        if (!r) {
            fail_owned(std::move(r).error());
        }
        return std::move(*r);
    }
    /** @brief GPT-2 字节字母表的逆映射；未映射码点为 -1。 */
    constexpr auto inverse = [] {
        std::array<int16_t, 324> table{};
        table.fill(-1);
        uint32_t extra = 256;
        for (uint32_t b = 0; b < 256; ++b) {
            const bool direct = (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || b >= 174;
            table[direct ? b : extra++] = static_cast<int16_t>(b);
        }
        return table;
    }();
    // Consecutive Qwen4 IDs 248044..248076, shared by GGUF and both directory layouts.
    constexpr std::array<std::string_view, 33> control_labels{
        "<|endoftext|>", "<|im_start|>", "<|im_end|>",
        "<|object_ref_start|>", "<|object_ref_end|>", "<|box_start|>", "<|box_end|>",
        "<|quad_start|>", "<|quad_end|>", "<|vision_start|>", "<|vision_end|>",
        "<|vision_pad|>", "<|image_pad|>", "<|video_pad|>", "<tool_call>", "</tool_call>",
        "<|fim_prefix|>", "<|fim_middle|>", "<|fim_suffix|>", "<|fim_pad|>", "<|repo_name|>", "<|file_sep|>",
        "<tool_response>", "</tool_response>", "<think>", "</think>", "<|audio_start|>", "<|audio_end|>",
        "<tts_pad>", "<tts_text_bos>", "<tts_text_eod>", "<tts_text_bos_single>", "<|audio_pad|>"};
} // namespace

Result<std::string> decode_bytelevel_piece(std::string_view encoded) {
    return attempt([&] {
        std::string result;
        result.reserve(encoded.size());
        for (size_t i = 0; i < encoded.size();) {
            uint32_t cp = static_cast<unsigned char>(encoded[i++]);
            if (cp >= 128) {
                require(cp >= 0xc2 && cp <= 0xc5 && i < encoded.size(),
                        ErrorCode::invalid_format,
                        "Invalid ByteLevel glyph");
                const auto next = static_cast<unsigned char>(encoded[i++]);
                require(next >= 0x80 && next <= 0xbf, ErrorCode::invalid_format, "Invalid ByteLevel continuation");
                cp = ((cp & 31) << 6) | (next & 63);
            }
            require(cp < inverse.size() && inverse[cp] >= 0, ErrorCode::invalid_format, "Unmapped ByteLevel glyph");
            result.push_back(static_cast<char>(inverse[cp]));
        }
        return result;
    });
}

Result<QwenPieceDecoder> QwenPieceDecoder::from_metadata(const json::Value& metadata) {
    return attempt([&] {
        const auto& pre = metadata.at("tokenizer.ggml.pre").string();
        require(metadata.at("tokenizer.ggml.model").string() == "gpt2" && pre == "qwen4",
                ErrorCode::unsupported,
                "Unsupported Qwen decoder profile");
        const auto& tokens = metadata.at("tokenizer.ggml.tokens").array();
        const auto& types = metadata.at("tokenizer.ggml.token_type").array();
        require(tokens.size() == 248320 && types.size() == tokens.size(),
                ErrorCode::unsupported,
                "Unsupported Qwen vocabulary shape");
        require(metadata.at("tokenizer.ggml.eos_token_id").u64() == 248046 &&
                    metadata.at("tokenizer.ggml.padding_token_id").u64() == 248044u,
                ErrorCode::unsupported,
                "Unsupported Qwen EOS/PAD profile");
        QwenPieceDecoder result;
        result.pieces_.reserve(tokens.size());
        std::set<std::string_view> unique;
        std::array<size_t, 6> counts{};
        std::array<bool, 256> alphabet{};
        for (size_t i = 0; i < tokens.size(); ++i) {
            const auto& text = tokens[i].string();
            const auto type = types[i].u64();
            require(!text.empty() && json::valid_utf8(text) && unique.insert(text).second,
                    ErrorCode::invalid_format,
                    "Invalid or duplicate vocabulary text");
            require(type == 1 || type == 3 || type == 5, ErrorCode::unsupported, "Unsupported Qwen token type");
            ++counts[type];
            result.pieces_.push_back({type == 1   ? take(decode_bytelevel_piece(text))
                                      : type == 5 ? std::string{}
                                                  : text,
                                      static_cast<uint32_t>(type)});
            const auto& bytes = result.pieces_.back().bytes;
            if (type == 1 && bytes.size() == 1) {
                alphabet[static_cast<uint8_t>(bytes.front())] = true;
            }
        }
        require(std::ranges::all_of(alphabet, [](bool found) { return found; }),
                ErrorCode::invalid_format,
                "Missing Qwen byte token");
        require(counts[1] == 248044 && counts[3] == 33u && counts[5] == 243,
                ErrorCode::unsupported,
                "Unsupported Qwen token type distribution");
        for (size_t i = 0; i < control_labels.size(); ++i) {
            const auto& token = result.pieces_[248044 + i];
            require(token.type == 3u && token.bytes == control_labels[i],
                    ErrorCode::unsupported,
                    "Qwen4 control token mismatch");
        }
        return result;
    });
}

Result<QwenPieceDecoder> QwenPieceDecoder::load(const std::filesystem::path& input) {
    auto resolved = resolve_model_directory(input);
    if (!resolved) {
        return std::unexpected(std::move(resolved).error());
    }
    const auto& path = *resolved;
    std::error_code ec;
    if (std::filesystem::is_directory(path, ec)) {
        auto tables = detail::read_qwen_directory_vocab(path);
        if (!tables) {
            return std::unexpected(std::move(tables).error());
        }
        return from_metadata(*tables);
    }
    auto container = read_gguf(path);
    if (!container) {
        return std::unexpected(std::move(container).error());
    }
    return from_metadata(container->metadata);
}

Result<std::string_view> QwenPieceDecoder::piece(uint32_t id, SpecialTokenRendering rendering) const {
    return attempt([&]() -> std::string_view {
        require(id < pieces_.size(), ErrorCode::invalid_argument, "Token ID out of range");
        require(rendering == SpecialTokenRendering::literal || rendering == SpecialTokenRendering::omit_control,
                ErrorCode::invalid_argument,
                "Unknown control rendering policy");
        const auto& token = pieces_[id];
        return token.type == 3 && rendering == SpecialTokenRendering::omit_control ? std::string_view{} : token.bytes;
    });
}

std::span<const uint32_t> QwenPieceDecoder::model_end_tokens() const noexcept {
    static constexpr std::array<uint32_t, 2> chat_end{248046, 248044};
    return chat_end;
}

Result<std::string> IncrementalUtf8::convert(std::string_view bytes, bool final) {
    return attempt([&] {
        require(!finished_, ErrorCode::invalid_argument, "UTF-8 decoder already finished");
        std::string input = pending_;
        require(bytes.size() <= (input.max_size() - input.size()) / 3,
                ErrorCode::resource_limit,
                "UTF-8 output size budget");
        input.append(bytes);
        std::string output;
        size_t i = 0;
        while (i < input.size()) {
            const auto lead = static_cast<unsigned char>(input[i]);
            if (lead < 0x80) {
                output.push_back(input[i++]);
                continue;
            }
            const size_t width = lead >= 0xc2 && lead <= 0xdf   ? 2
                                 : lead >= 0xe0 && lead <= 0xef ? 3
                                 : lead >= 0xf0 && lead <= 0xf4 ? 4
                                                                : 0;
            if (!width) {
                output.append("\xef\xbf\xbd");
                ++i;
                continue;
            }
            if (!final && lead == 0xed && input.size() - i == 2) {
                const auto second = static_cast<unsigned char>(input[i + 1]);
                if (second >= 0x80 && second <= 0xbf) {
                    break;
                }
            }
            size_t valid = 1;
            while (valid < width && i + valid < input.size()) {
                const auto b = static_cast<unsigned char>(input[i + valid]);
                const auto low = valid == 1 && lead == 0xe0 ? 0xa0 : valid == 1 && lead == 0xf0 ? 0x90 : 0x80;
                const auto high = valid == 1 && lead == 0xed ? 0x9f : valid == 1 && lead == 0xf4 ? 0x8f : 0xbf;
                if (b < low || b > high) {
                    break;
                }
                ++valid;
            }
            if (valid == width) {
                output.append(input, i, width);
                i += width;
            } else if (i + valid == input.size() && !final) {
                break;
            } else {
                output.append("\xef\xbf\xbd");
                i += valid;
            }
        }
        std::string pending = input.substr(i);
        require(pending.size() <= 3 && (!final || pending.empty()),
                ErrorCode::invalid_format,
                "Invalid UTF-8 pending state");
        pending_.swap(pending);
        finished_ = final;
        return output;
    });
}

Result<std::string> IncrementalUtf8::push(std::string_view bytes) {
    return convert(bytes, false);
}

Result<std::string> IncrementalUtf8::finish() {
    return finished_ ? Result<std::string>(std::string{}) : convert({}, true);
}

void IncrementalUtf8::reset() noexcept {
    pending_.clear();
    finished_ = false;
}

size_t IncrementalUtf8::pending_bytes() const noexcept {
    return pending_.size();
}

bool IncrementalUtf8::finished() const noexcept {
    return finished_;
}
} // namespace engine
