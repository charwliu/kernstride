/** @file
 * @brief 验证 Qwen4 编码器、结束词元和聊天模板。
 */
#include <algorithm>
#include <array>
#include <print>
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
/** @brief 对照官方 Qwen4 tokenizer 示例中的正文词元和非思考模板。 */
void qwen4_tokenizer(const std::filesystem::path& path) {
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
