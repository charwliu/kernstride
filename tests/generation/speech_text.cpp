#include "speech_text.hpp"

#include <cstdio>
#include <string_view>
#include <utility>

int main() {
    using namespace std::literals;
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
            stripped.has_value() != (input != expected)) {
            std::fprintf(stderr, "Unexpected speech preprocessing for %.*s\n", int(input.size()), input.data());
            return 1;
        }
    }
}
