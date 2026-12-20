/** @file
 * @brief 验证 Qwen4 编码器、结束词元和聊天模板。
 */
#include <algorithm>
#include <array>
#include <fstream>
#include <print>
#include <unistd.h>
#include "kernstride/container.hpp"
#include "../metal/runtime.hpp"
#include "kernstride/qwen_tokenizer.hpp"
#include "kernstride/text_decoder.hpp"
namespace {
using namespace engine;
/** @brief 提取结果。 @tparam T 类型。 @param value 结果。 @return 值。 */
template <class T>
T take(Result<T> value) {
    if (!value) {
        fail(value.error().code, value.error().message);
    }
    return std::move(*value);
}
void preflight() {
    const json::Value wrong(json::Value::Object{{"tokenizer.ggml.model", json::Value(std::string("gpt2"))},
                                                {"tokenizer.ggml.pre", json::Value(std::string("qwen2"))}});
    auto rejected = QwenTokenizer::from_metadata(wrong);
    require(!rejected && rejected.error().code == ErrorCode::unsupported,
            ErrorCode::numerical,
            "Qwen input accepted wrong pretokenizer");
}
void tokenizer_config_regressions(const std::filesystem::path& source) {
    namespace fs = std::filesystem;
    using V = json::Value;
    using O = V::Object;
    auto name = (fs::temp_directory_path() / "ks-tokenizer-XXXXXX").string();
    require(::mkdtemp(name.data()) != nullptr, ErrorCode::io, "Tokenizer fixture directory");
    struct Scratch {
        fs::path path;
        ~Scratch() {
            std::error_code ec;
            fs::remove_all(path, ec);
        }
    } temp{name};
    for (auto file : {"config.json", "tiktoken.model"}) {
        fs::create_symlink(fs::absolute(source / file), temp.path / file);
    }
    const auto original = take(read_json_file(source / "tokenizer_config.json"));
    auto probe = [&](const V& config, bool valid, std::string_view reason) {
        std::ofstream out(temp.path / "tokenizer_config.json");
        out << json::dump(config);
        out.close();
        require(out.good(), ErrorCode::io, "Writing tokenizer fixture");
        require(bool(QwenTokenizer::load(temp.path)) == valid && bool(QwenPieceDecoder::load(temp.path)) == valid,
                ErrorCode::numerical, reason);
    };
    probe(original, true, "Unmodified tokenizer fixture");
    auto reject = [&](std::string_view reason, auto mutate) {
        auto config = original;
        mutate(std::get<O>(config.data));
        probe(config, false, reason);
    };
    auto added = [](O& config) -> O& { return std::get<O>(config.at("added_tokens_decoder").data); };
    for (int id : {248053, 248056, 248058, 248066, 248068}) {
        reject("Swapped Qwen4 control IDs", [&](O& config) {
            auto& tokens = added(config);
            std::swap(tokens.at(std::to_string(id)), tokens.at(std::to_string(id + 1)));
        });
    }
    for (auto key : {"eos_token", "pad_token", "pretokenize_regex", "tokenizer_class"}) {
        reject(key, [&](O& config) { config[key] = V(std::string(".")); });
    }
    for (auto key : {"add_bos_token", "add_eos_token", "add_prefix_space", "split_special_tokens",
                     "clean_up_tokenization_spaces"}) {
        reject(key, [&](O& config) { config[key] = V(true); });
    }
    for (auto key : {"special", "normalized", "single_word", "lstrip", "rstrip"}) {
        reject(key, [&](O& config) {
            auto& flag = std::get<O>(added(config).at("248053").data).at(key);
            flag = V(!flag.boolean());
        });
    }
    reject("FIM special flag", [&](O& config) {
        std::get<O>(added(config).at("248060").data)["special"] = V(true);
    });
    reject("Error handling", [](O& config) { config["errors"] = V(std::string("ignore")); });
    if (original.find("extra_special_tokens")) {
        reject("Conflicting image token", [](O& config) {
            std::get<O>(config.at("extra_special_tokens").data)["image_token"] = V(std::string("<|video_pad|>"));
        });
    }
    // Keep every rank but replace byte 0x21 with a unique multi-byte piece.
    const auto vocab = temp.path / "tiktoken.model";
    fs::remove(vocab);
    std::ifstream input(source / "tiktoken.model");
    std::ofstream output(vocab);
    for (std::string line; std::getline(input, line);) {
        if (line.starts_with("IQ== ")) {
            line.replace(0, 4, "bm90LWEtdmFsaWQtc2luZ2xlLWJ5dGU=");
        }
        output << line << '\n';
    }
    output.close();
    require(input.eof() && output.good(), ErrorCode::io, "Writing incomplete byte alphabet");
    probe(original, false, "Missing byte accepted by encoder or decoder");
}

/** @brief 对照官方 Qwen4 tokenizer 示例中的正文词元和非思考模板。 */
void qwen4_tokenizer(const std::filesystem::path& path) {
    if (std::filesystem::is_regular_file(path / "tiktoken.model")) {
        tokenizer_config_regressions(path);
    }
    const auto tokenizer = take(QwenTokenizer::load(path));
    const auto decoder = take(QwenPieceDecoder::load(path));
    constexpr std::string_view body{"Write a Python function to merge two sorted linked lists. <think>"};
    const std::vector<uint32_t> ordinary{7734, 264, 12654, 709, 310, 10562, 1330, 10300,
                                         10278, 11140, 13, 361, 26003, 29};
    require(take(tokenizer.encode(body)) == ordinary, ErrorCode::numerical, "Qwen4 tiktoken body IDs differ");
    std::vector<uint32_t> expected{248045, 846, 198};
    expected.insert(expected.end(), ordinary.begin(), ordinary.end());
    const std::array<uint32_t, 7> suffix{248046, 198, 248045, 74455, 198, 248068, 248069};
    expected.insert(expected.end(), suffix.begin(), suffix.end());
    require(take(tokenizer.encode_user_prompt(body)) == expected &&
                std::ranges::equal(decoder.model_end_tokens(), std::array<uint32_t, 2>{248046, 248044}),
            ErrorCode::numerical, "Qwen4 text template or EOS differs");
    require(take(tokenizer.encode("<think>", true)) == std::vector<uint32_t>{248068},
            ErrorCode::numerical, "Qwen4 explicit control token");
    for (std::string_view marker :
         {"<|vision_start|>", "<|vision_end|>", "<|vision_pad|>", "<|image_pad|>", "<|video_pad|>"}) {
        const auto ids = take(tokenizer.encode(marker, false));
        std::string text;
        for (auto id : ids) text += take(decoder.piece(id, SpecialTokenRendering::omit_control));
        require(ids.size() > 1 && text == marker, ErrorCode::numerical, "Tool result must use ordinary Qwen tokens");
    }
    // BPE yields err + aw + ing, but er + rawing is also a legal generation.
    QwenTokenizer::MinimumTokens minimum;
    minimum.push(tokenizer, "err");
    minimum.push(tokenizer, "awing");
    require(take(tokenizer.encode("errawing")).size() == 3 && minimum.count() == 2,
            ErrorCode::numerical, "Minimum generation count must consider noncanonical splits");
    minimum = {};
    for (int i = 0; i < 1025; ++i) minimum.push(tokenizer, "a");
    require(minimum.count() == 129, ErrorCode::numerical, "Minimum generation count across window compaction");
    minimum = {};
    minimum.push(tokenizer, std::string(1024, 'a') + "\xef");
    minimum.push(tokenizer, "\xbf\xbd");
    minimum.push(tokenizer, std::string(1024, 'a'));
    require(minimum.count() == 257, ErrorCode::numerical, "Local UTF-8 replacement bound");
    std::vector<std::string_view> fragments;
    for (uint32_t id = 0; id < 248320; ++id) {
        const auto literal = take(decoder.piece(id, SpecialTokenRendering::literal));
        const auto visible = take(decoder.piece(id, SpecialTokenRendering::omit_control));
        minimum = {};
        minimum.push(tokenizer, literal);
        if (std::ranges::contains(decoder.model_end_tokens(), id)) {
            require(minimum.count() > 1, ErrorCode::numerical, "End token rendered as a single piece");
        } else {
            require(minimum.count() == size_t(!literal.empty()), ErrorCode::numerical, "Single output piece split");
        }
        if (!json::valid_utf8(literal)) {
            fragments.push_back(literal);
            IncrementalUtf8 utf8;
            auto display = take(utf8.push(literal));
            display += take(utf8.finish());
            minimum = {};
            minimum.push(tokenizer, display);
            require(minimum.count() == 1, ErrorCode::numerical, "Lossy single token split");
        }
        require(literal.empty() == (id >= 248077) && (id < 248044 ? visible == literal : visible.empty()),
                ErrorCode::numerical, "Qwen4 token rendering");
    }
    // A continuation in the second piece can complete a scalar or share
    // the first piece's replacement. Neither case may require a third token.
    for (auto first : fragments) {
        for (auto second : fragments) {
            IncrementalUtf8 utf8;
            minimum = {};
            minimum.push(tokenizer, take(utf8.push(first)));
            minimum.push(tokenizer, take(utf8.push(second)));
            minimum.push(tokenizer, take(utf8.finish()));
            require(minimum.count() <= 2, ErrorCode::numerical, "UTF-8 pair overcounted");
        }
    }
    std::println("PASS Qwen4 reference body IDs, chat template, EOS and 248320 token rendering policies");
}

} // namespace
/** @brief 预检查或完整真实词表分词验证。 @param argc 参数数。 @param argv [--qwen4 MODEL]。
 * @return 成功零。 */
int main(int argc, char** argv) {
    try {
        if (argc == 3 && std::string_view(argv[1]) == "--qwen4") {
            qwen4_tokenizer(argv[2]);
            return 0;
        }
        require(argc == 1,
                ErrorCode::invalid_argument,
                "Expected [--qwen4 MODEL]");
        preflight();
        test::gpu_runtime_identity(KS_EXPECTED_LLVM_ROOT);
        return 0;
    }
    catch (const std::exception& e) {
        std::println(stderr, "{}", e.what());
        return 1;
    }
}
