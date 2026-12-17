#include "qwen_mlx_vocab.hpp"
#include "kernstride/comparison_fixture.hpp"

#include <array>
#include <charconv>
#include <fstream>

namespace engine::detail {
namespace {
    constexpr std::string_view pattern =
        R"((?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+)";

    void validate_added_token(const json::Value& token, uint64_t id) {
        // FIM and repository markers are added tokens without the HF special flag.
        const bool special = id < 248060 || id > 248065;
        require(token.at("special").boolean() == special && !token.at("lstrip").boolean() &&
                    !token.at("rstrip").boolean() && !token.at("single_word").boolean() &&
                    !token.at("normalized").boolean(),
                ErrorCode::unsupported,
                "Unsupported Qwen4 added token properties");
    }

    void validate_tokenizer_config(const json::Value& config) {
        require(config.at("tokenizer_class").string() == "Qwen4Tokenizer" &&
                    config.at("pretokenize_regex").string() == pattern &&
                    config.at("eos_token").string() == "<|im_end|>" &&
                    config.at("pad_token").string() == "<|endoftext|>",
                ErrorCode::unsupported,
                "Unsupported Qwen4 tokenizer configuration");
        for (auto key : {"add_bos_token", "add_eos_token", "add_prefix_space", "split_special_tokens",
                         "clean_up_tokenization_spaces"}) {
            if (const auto* flag = config.find(key)) {
                require(!flag->boolean(), ErrorCode::unsupported, "Unsupported Qwen4 tokenizer policy");
            }
        }
        if (const auto* extra = config.find("extra_special_tokens")) {
            for (const auto& [key, label] : std::array<std::pair<std::string_view, std::string_view>, 7>{{
                     {"vision_bos_token", "<|vision_start|>"}, {"vision_eos_token", "<|vision_end|>"},
                     {"image_token", "<|image_pad|>"}, {"video_token", "<|video_pad|>"},
                     {"audio_bos_token", "<|audio_start|>"}, {"audio_eos_token", "<|audio_end|>"},
                     {"audio_token", "<|audio_pad|>"}}}) {
                require(extra->at(key).string() == label, ErrorCode::unsupported, "Qwen4 special token alias");
            }
        }
        if (const auto* errors = config.find("errors")) {
            require(errors->string() == "replace", ErrorCode::unsupported, "Unsupported Qwen4 decoding policy");
        }
    }

    std::string bytelevel_token(std::string_view encoded) {
        static constexpr auto alphabet = [] {
            std::array<uint16_t, 256> result{};
            uint16_t extra = 256;
            for (uint16_t i = 0; i < 256; ++i) {
                result[i] = ((i >= 33 && i <= 126) || (i >= 161 && i <= 172) || i >= 174) ? i : extra++;
            }
            return result;
        }();
        constexpr std::string_view base64 = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
        std::string token;
        uint32_t buffer = 0, bits = 0;
        require(!encoded.empty() && encoded.size() % 4 == 0, ErrorCode::invalid_format, "Qwen4 base64 token");
        require(!encoded.ends_with("==="), ErrorCode::invalid_format, "Qwen4 base64 padding");
        while (!encoded.empty() && encoded.back() == '=') {
            encoded.remove_suffix(1);
        }
        for (const char digit : encoded) {
            const auto value = base64.find(digit);
            require(value != base64.npos, ErrorCode::invalid_format, "Qwen4 base64 digit");
            buffer = (buffer << 6) | uint32_t(value);
            bits += 6;
            if (bits >= 8) {
                bits -= 8;
                const auto cp = alphabet[(buffer >> bits) & 255];
                if (cp >= 128) {
                    token.push_back(static_cast<char>(0xc0 | (cp >> 6)));
                    token.push_back(static_cast<char>(0x80 | (cp & 63)));
                } else {
                    token.push_back(static_cast<char>(cp));
                }
            }
        }
        require(!token.empty() && bits < 6 && !(buffer & ((1u << bits) - 1)),
                ErrorCode::invalid_format,
                "Qwen4 base64 padding");
        return token;
    }

    uint32_t token_id(std::string_view text) {
        require(text.size() <= 1 || text.front() != '0', ErrorCode::invalid_format, "Noncanonical Qwen4 token ID");
        uint32_t id;
        const auto [end, error] = std::from_chars(text.data(), text.data() + text.size(), id);
        require(error == std::errc{} && end == text.data() + text.size(), ErrorCode::invalid_format, "Qwen4 token ID");
        return id;
    }

    json::Value read_qwen4_tiktoken(const std::filesystem::path& directory) {
        constexpr uint32_t base_size = 248044, special_count = 33;
        using V = json::Value;
        V::Array tokens(248320), types(248320, json::number(uint64_t{5}));
        const auto path = directory / "tiktoken.model";
        std::error_code error;
        const auto bytes = std::filesystem::file_size(path, error);
        require(!error, ErrorCode::io, "Cannot stat Qwen4 tiktoken.model");
        require(bytes <= 16 * 1024 * 1024, ErrorCode::resource_limit, "Qwen4 vocabulary size");
        std::ifstream file(path);
        require(file.is_open(), ErrorCode::io, "Cannot open Qwen4 tiktoken.model");
        uint32_t count = 0;
        for (std::string line; std::getline(file, line); ++count) {
            if (!line.empty() && line.back() == '\r') {
                line.pop_back();
            }
            const auto pos = line.find(' ');
            require(pos != line.npos, ErrorCode::invalid_format, "Qwen4 vocabulary record");
            const std::string_view record(line);
            const auto id = token_id(record.substr(pos + 1));
            require(id < base_size && std::holds_alternative<std::nullptr_t>(tokens[id].data),
                    ErrorCode::invalid_format,
                    "Qwen4 vocabulary rank");
            tokens[id] = V(bytelevel_token(record.substr(0, pos)));
            types[id] = json::number(uint64_t{1});
        }
        require(file.eof() && count == base_size, ErrorCode::invalid_format, "Incomplete Qwen4 vocabulary");
        auto config = read_json_file(directory / "tokenizer_config.json");
        if (!config) {
            fail_owned(std::move(config).error());
        }
        validate_tokenizer_config(*config);
        const auto& added = config->at("added_tokens_decoder").object();
        require(added.size() == special_count, ErrorCode::unsupported, "Qwen4 special token count");
        for (const auto& [rank, token] : added) {
            const auto id = token_id(rank);
            require(id >= base_size && id < base_size + special_count &&
                        std::holds_alternative<std::nullptr_t>(tokens[id].data),
                    ErrorCode::invalid_format,
                    "Qwen4 special token rank");
            validate_added_token(token, id);
            tokens[id] = V(token.at("content").string());
            types[id] = json::number(uint64_t{3});
        }
        for (uint32_t id = base_size + special_count; id < tokens.size(); ++id) {
            tokens[id] = V("[PAD" + std::to_string(id) + "]");
        }
        return V(V::Object{{"tokenizer.ggml.model", V(std::string("gpt2"))},
                           {"tokenizer.ggml.pre", V(std::string("qwen4"))},
                           {"tokenizer.ggml.tokens", V(std::move(tokens))},
                           {"tokenizer.ggml.token_type", V(std::move(types))},
                           {"tokenizer.ggml.merges", V(V::Array{})},
                           {"tokenizer.ggml.eos_token_id", json::number(uint64_t{248046})},
                           {"tokenizer.ggml.padding_token_id", json::number(uint64_t{248044})}});
    }

    // The native BPE implementation uses vocabulary ranks. Accept only the Qwen4
    // compatibility merge table it was validated against, independent of JSON formatting.
    void validate_merges(const json::Value& model, const json::Value::Object& vocab) {
        const auto& rules = model.at("merges").array();
        require(rules.size() == 247587, ErrorCode::unsupported, "Qwen4 merge count");
        std::string canonical;
        uint64_t previous = 255;
        for (const auto& rule : rules) {
            const auto& pair = rule.string();
            const auto split = pair.find(' ');
            require(split != pair.npos && pair.find_first_of("\r\n") == pair.npos,
                    ErrorCode::invalid_format,
                    "Malformed Qwen4 merge");
            const auto left = pair.substr(0, split), right = pair.substr(split + 1);
            const auto merged = vocab.find(left + right);
            require(vocab.contains(left) && vocab.contains(right) && merged != vocab.end() &&
                        merged->second.u64() > previous,
                    ErrorCode::unsupported,
                    "Qwen4 merge disagrees with vocabulary");
            previous = merged->second.u64();
            canonical.append(pair).push_back('\n');
        }
        const auto digest = validation::content_sha256(std::as_bytes(std::span(canonical)));
        require(digest && *digest == "a9d356d7bdf1ef4949e3e748e95b8e10ad9d4e2e838eddc38a0a7b6b94d1db8d",
                ErrorCode::unsupported,
                "Unsupported Qwen4 merge table");
    }

    Result<json::Value> read_qwen_vocab(const std::filesystem::path& directory) {
        auto tokenizer = read_json_file(directory / "tokenizer-compat" / "tokenizer.json");
        if (!tokenizer) {
            return std::unexpected(std::move(tokenizer).error());
        }
        return attempt([&] {
            using V = json::Value;
            const auto& model = tokenizer->at("model");
            const auto& pre = tokenizer->at("pre_tokenizer");
            const auto& steps = pre.at("pretokenizers").array();
            auto unset = [](const V* v) { return !v || std::holds_alternative<std::nullptr_t>(v->data); };
            auto byte_level = [](const V& step) {
                return step.at("type").string() == "ByteLevel" && !step.at("add_prefix_space").boolean() &&
                       !step.at("use_regex").boolean() && !step.at("trim_offsets").boolean();
            };
            const auto* dropout = model.find("dropout");
            const auto* post = tokenizer->find("post_processor");
            require(unset(tokenizer->find("truncation")) && unset(tokenizer->find("padding")) &&
                        (unset(post) || byte_level(*post)) && byte_level(tokenizer->at("decoder")),
                    ErrorCode::unsupported,
                    "Unsupported Qwen tokenizer output policy");
            require((unset(dropout) || dropout->real() == 0) && unset(model.find("unk_token")) &&
                        (!model.find("fuse_unk") || !model.at("fuse_unk").boolean()),
                    ErrorCode::unsupported,
                    "Unsupported Qwen BPE policy");
            for (auto key : {"continuing_subword_prefix", "end_of_word_suffix"}) {
                const auto* affix = model.find(key);
                require(unset(affix) || affix->string().empty(), ErrorCode::unsupported, "Unsupported Qwen BPE affix");
            }
            require(
                model.at("type").string() == "BPE" && !model.at("byte_fallback").boolean() &&
                    model.at("ignore_merges").boolean() && unset(&tokenizer->at("normalizer")) &&
                    pre.at("type").string() == "Sequence" &&
                    steps.size() == 2 && steps[0].at("type").string() == "Split" &&
                    steps[0].at("pattern").at("Regex").string() == pattern &&
                    steps[0].at("behavior").string() == "Isolated" && !steps[0].at("invert").boolean() &&
                    byte_level(steps[1]),
                ErrorCode::unsupported,
                "Unsupported Qwen directory tokenizer");
            const auto& base = model.at("vocab").object();
            const auto& added = tokenizer->at("added_tokens").array();
            require(base.size() == 248044 && added.size() == 33, ErrorCode::unsupported, "MLX Qwen vocabulary size");
            validate_merges(model, base);
            V::Array tokens(248320), types(248320, json::number(uint64_t{5}));
            const auto put = [&](uint64_t id, const std::string& text, uint64_t type) {
                require(std::holds_alternative<std::nullptr_t>(tokens[id].data),
                        ErrorCode::invalid_format,
                        "Duplicate MLX token ID");
                tokens[id] = V(text);
                types[id] = json::number(type);
            };
            for (const auto& [token, value] : base) {
                const auto id = value.u64();
                require(id < base.size(), ErrorCode::invalid_format, "MLX BPE token ID");
                put(id, token, 1);
            }
            for (const auto& token : added) {
                const auto id = token.at("id").u64();
                require(id >= base.size() && id < base.size() + added.size(),
                        ErrorCode::invalid_format,
                        "MLX added token ID");
                validate_added_token(token, id);
                put(id, token.at("content").string(), 3);
            }
            for (auto id = base.size() + added.size(); id < tokens.size(); ++id) {
                tokens[id] = V("[PAD" + std::to_string(id) + "]");
            }
            return V(V::Object{{"tokenizer.ggml.model", V(std::string("gpt2"))},
                               {"tokenizer.ggml.pre", V(std::string("qwen4"))},
                               {"tokenizer.ggml.tokens", V(std::move(tokens))},
                               {"tokenizer.ggml.token_type", V(std::move(types))},
                               {"tokenizer.ggml.eos_token_id", json::number(uint64_t{248046})},
                               {"tokenizer.ggml.padding_token_id", json::number(uint64_t{248044})}});
        });
    }
} // namespace

bool has_qwen_tiktoken(const std::filesystem::path& directory) {
    const auto path = directory / "tiktoken.model";
    std::error_code error;
    const auto status = std::filesystem::symlink_status(path, error);
    if (status.type() == std::filesystem::file_type::not_found &&
        (!error || error == std::errc::no_such_file_or_directory)) {
        return false;
    }
    require(!error && std::filesystem::is_regular_file(path, error),
            ErrorCode::io,
            "Invalid Qwen4 tiktoken.model path");
    return true;
}

Result<json::Value> read_qwen_directory_vocab(const std::filesystem::path& directory) {
    return attempt([&] {
        auto resolved = resolve_model_directory(directory);
        if (!resolved) {
            fail_owned(std::move(resolved).error());
        }
        const auto config = read_json_file(*resolved / "config.json");
        const auto* type =
            config && std::holds_alternative<json::Value::Object>(config->data) ? config->find("model_type") : nullptr;
        const bool qwen4 = type && std::get_if<std::string>(&type->data) && type->string() == "qwen4_moe";
        require(qwen4, ErrorCode::unsupported, "Expected Qwen4 tokenizer configuration");
        if (has_qwen_tiktoken(*resolved)) {
            return read_qwen4_tiktoken(*resolved);
        }
        auto tables = read_qwen_vocab(*resolved);
        if (!tables) {
            fail_owned(std::move(tables).error());
        }
        return std::move(*tables);
    });
}
} // namespace engine::detail
