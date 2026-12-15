/** @file Compare fixed Qwen4 reference and capture bundles without loading a device. */
#include <print>
#include "comparison_run.hpp"
using namespace engine;
namespace {
validation::Fixture load(const char* path) {
    auto document = read_json_file(path);
    if (!document) {
        fail_owned(std::move(document).error());
    }
    auto fixture = validation::parse_fixture(*document, path);
    if (!fixture) {
        fail_owned(std::move(fixture).error());
    }
    return std::move(*fixture);
}
} // namespace
int main(int argc, char** argv) {
    if (argc != 3) {
        std::println(stderr, "Usage: ks_compare REFERENCE.json ACTUAL.json");
        return 2;
    }
    try {
        const auto report = cli_compare::compare_bundles(load(argv[1]), load(argv[2]));
        std::println("{}", json::dump(report));
        return report.at("status").string() == "passed" ? 0 : 1;
    }
    catch (const std::exception& e) {
        std::println(stderr, "{}", e.what());
        return 2;
    }
}
