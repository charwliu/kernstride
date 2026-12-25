#include "speech_text.hpp"

#include <cstdio>
#include <string_view>
#include <utility>

int main() {
    using namespace std::literals;
    if (engine::gpu::speechContextReserve(24, 8704) != 512 ||
        engine::gpu::speechContextReserve(768, 8704) != 3072 ||
        engine::gpu::speechContextReserve(8192, 8704) != 8704) {
        std::fprintf(stderr, "Unexpected paragraph headroom\n");
        return 1;
    }
    constexpr auto letterText = "Press tee, then ‘zee’ or 'eff'."sv;
    constexpr auto contraction = "I don't, you can't."sv;
    if (engine::gpu::speechSamplingSeed(letterText, "english", "vivian", false, true) != 43 ||
        engine::gpu::speechSamplingSeed(letterText, "english", "vivian", false, false) != 42 ||
        engine::gpu::speechSamplingSeed(letterText, "english", "vivian", true, true) != 42 ||
        engine::gpu::speechSamplingSeed(letterText, "english", "serena", false, true) != 42 ||
        engine::gpu::speechSamplingSeed(letterText, "chinese", "vivian", false, true) != 42 ||
        engine::gpu::speechSamplingSeed(contraction, "english", "vivian", false, false) != 43) {
        std::fputs("Unexpected seed for reader letter expansion or contraction\n", stderr);
        return 1;
    }
    constexpr std::pair<std::string_view, bool> seedCases[] = {
        {"I don't, you can't."sv, true},
        {"I don't, you can’t."sv, true},
        {"I DON’T, YOU CAN'T."sv, false},
        {"I DON'T, YOU CAN'T."sv, true},
        {"I'm, well, ready."sv, true},
        {"It's, well, only a test."sv, true},
        {"It was John's, I think."sv, false},
        {"I don't. You can't."sv, false},
        {"I don't , you can't."sv, false},
        {"Press T, then ‘Z’ or 'F'."sv, false},
        {"Press 'T', then continue."sv, false},
        {"你好，今天我们来测试本地语音合成的推理速度。"sv, false},
    };
    for (const auto& [text, alternate] : seedCases) {
        if (engine::gpu::usesContractionSeed(text, "english", "vivian", false) != alternate ||
            engine::gpu::usesContractionSeed(text, "english", "vivian", true) ||
            engine::gpu::usesContractionSeed(text, "english", "serena", false) ||
            engine::gpu::usesContractionSeed(text, "chinese", "vivian", false)) {
            std::fprintf(stderr, "Unexpected speech seed selection for %.*s\n", int(text.size()), text.data());
            return 1;
        }
    }

    constexpr std::pair<std::string_view, std::string_view> cases[] = {
        {"“你说呢？"sv, "你说呢？"sv},
        {"这一点可少不了。”"sv, "这一点可少不了。"sv},
        {"  「你说呢？\n"sv, "  你说呢？\n"sv},
        {"『他说『对』吗？"sv, "他说『对』吗？"sv},
        {"‘Don’t you agree?"sv, "Don’t you agree?"sv},
        {"\"You think so?"sv, "You think so?"sv},
        {"You think so?\""sv, "You think so?"sv},
        {"“你说呢？”"sv, "“你说呢？”"sv},
        {"“你说呢？”乌龟说。"sv, "“你说呢？”乌龟说。"sv},
        {"“你说呢？右脚迈一步，”乌龟说。"sv, "“你说呢？右脚迈一步，”乌龟说。"sv},
        {"‘Don’t you agree?’"sv, "‘Don’t you agree?’"sv},
        {"The dogs’"sv, "The dogs’"sv},
        {"你说呢？\""sv, "你说呢？"sv},
        {"\"A\" and \"B"sv, "\"A\" and \"B"sv},
        {"Cut it to 6\""sv, "Cut it to 6\""sv},
        {"你说呢？"sv, "你说呢？"sv},
        {" “ "sv, " “ "sv},
        {""sv, ""sv},
    };
    for (auto [input, expected] : cases) {
        const auto stripped = engine::gpu::stripDanglingSpeechQuotes(input);
        if ((stripped ? std::string_view(*stripped) : input) != expected ||
            stripped.has_value() != (input != expected) ||
            engine::gpu::prepareSpeechConditioning(input, true) != expected) {
            std::fprintf(stderr, "Unexpected speech preprocessing for %.*s\n", int(input.size()), input.data());
            return 1;
        }
    }

    constexpr std::pair<std::string_view, std::string_view> ellipsisCases[] = {
        {"“我……没有账户？”"sv, "“我——没有账户？”"sv},
        {"「先等等⋯我想想。」"sv, "「先等等——我想想。」"sv},
        {"你 …⋯… 再说一次。"sv, "你——再说一次。"sv},
        {"“……我说完了……”"sv, "“我说完了”"sv},
        {"先等等，……再说。"sv, "先等等，再说。"sv},
        {"先等……\n再说。"sv, "先等\n再说。"sv},
        {"区间1...3。"sv, "区间1...3。"sv},
    };
    for (auto [input, expected] : ellipsisCases) {
        if (engine::gpu::prepareSpeechConditioning(input, true) != expected ||
            engine::gpu::prepareSpeechConditioning(input, false) != input) {
            std::fprintf(stderr, "Unexpected speech ellipsis handling for %.*s\n", int(input.size()), input.data());
            return 1;
        }
    }

    const auto segmented = engine::gpu::speechSegments(
        "  温度是3.14度。Dr. Li checked the meter.\r\n乌龟说：“先等等。听完再走！”他站了起来。 Ready?!  ");
    const std::vector<std::string_view> expected = {
        "温度是3.14度。", "Dr. Li checked the meter.", "乌龟说：“先等等。听完再走！”", "他站了起来。", "Ready?!"};
    if (segmented != expected) {
        std::fprintf(stderr, "Unexpected speech sentence boundaries\n");
        return 1;
    }
    const auto longText = std::string(engine::gpu::speech_segment_bytes - 2, 'a') + "界尾。";
    const auto fragmented = engine::gpu::speechSegments(longText);
    if (fragmented.size() != 2 || fragmented[0].size() != engine::gpu::speech_segment_bytes - 2 ||
        fragmented[1] != "界尾。") {
        std::fprintf(stderr, "Speech split broke a UTF-8 character\n");
        return 1;
    }
    const std::string prefix = "接着他说：";
    const auto dialogue = "“" + std::string(engine::gpu::speech_segment_bytes - 8, 'a') + "”";
    const auto combined = prefix + dialogue + "然后他走了。";
    const auto quoted = engine::gpu::speechSegments(combined);
    if (quoted != std::vector<std::string_view>{prefix, dialogue, "然后他走了。"}) {
        std::fprintf(stderr, "Speech split broke a paired quotation\n");
        return 1;
    }
}
