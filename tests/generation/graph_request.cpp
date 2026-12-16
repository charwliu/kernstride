/** @file @brief 正式设备后端和已移除选项的无 I/O 验收。 */
#include <boost/ut.hpp>
#include "generation_request.hpp"

namespace {
using namespace engine;
using namespace engine::cli;
using namespace boost::ut;

std::vector<std::string_view> arguments() {
    return {"bench", "qwen.gguf", "--output", "new-output", "--prompt", "你好"};
}

suite tests = [] {
    "Embedded Metal keeps chat, trace and metrics"_test = [] {
        auto args = arguments();
        args.insert(args.end(),
                    {"--input-mode", "chat", "--capacity", "256", "--max-tokens", "3", "--trace", "--metrics"});
        const auto result = parse_generation_request(args);
        expect(result.has_value()) << fatal;
        expect(result->backend == GenerationBackend::metal && result->input_mode == InputMode::chat &&
               result->capacity == 256 && result->max_tokens == 3 &&
               result->trace && result->metrics) << fatal;
        args.emplace_back("--runtime-diagnostics");
        expect(!parse_generation_request(args)) << fatal;
    };

    "Retired Qwen backend aliases and controls are rejected"_test = [] {
        for (const auto name : {"metal-graph", "metal-graph-moe", "metal-graph-joint", "metal-graph-pipeline",
                                "metal-graph-reference", "metal-graph-icb", "metal-graph-batch"}) {
            auto args = arguments();
            args.insert(args.end(), {"--backend", name});
            const auto result = parse_generation_request(args);
            expect(!result && result.error().code == ErrorCode::invalid_argument) << fatal;
        }
        auto args = arguments();
        args.emplace_back("--qwen-bf16-fused-w4096");
        expect(!parse_generation_request(args)) << fatal;
        args = arguments();
        args.insert(args.end(), {"--prefill-chunk", "128"});
        expect(!parse_generation_request(args)) << fatal;
    };
};
} // namespace

int main() {
    return cfg<>.run() ? 1 : 0;
}
