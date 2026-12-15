/**
 * @file
 * @brief ks_inspect 命令行入口，负责结构诊断、可选哈希、权重及完整产物身份核验。
 */
#include <cerrno>
#include <cstdio>
#include <fcntl.h>
#include <format>
#include <print>
#include <unistd.h>
#include "kernstride/identity.hpp"

/**
 * @brief 检查固定模型结构，并按选项导出清单或验证权重身份。
 * @param argc 包含程序名的参数数量。
 * @param argv MODEL_PATH 及可选 --json、--sha256、--verify-weights 或 --verify-artifact 参数。
 * @return 成功或 --help 返回 0，缺少模型路径返回 2，检查或输出失败返回 1。
 * @note 导出文件以独占创建方式写入，不覆盖既有文件；未实现整模型推理。
 */
int main(int argc, char** argv) {
    if (argc == 2 && std::string_view(argv[1]) == "--help") {
        std::println("ks_inspect MODEL_PATH [--json FILE] [--sha256] [--verify-weights EXPECTED_JSON | "
                     "--verify-artifact EXPECTED_JSON]\nChecks the "
                     "Qwen4-35B-A3B structure.");
        return 0;
    }
    if (argc < 2) {
        std::println(stderr, "Expected MODEL_PATH; see --help");
        return 2;
    }
    try {
        std::string output, identity;
        bool hash = false, complete_identity = false;
        for (int i = 2; i < argc; ++i) {
            if (std::string_view(argv[i]) == "--sha256") {
                hash = true;
            } else if ((std::string_view(argv[i]) == "--verify-weights" ||
                        std::string_view(argv[i]) == "--verify-artifact") &&
                       i + 1 < argc) {
                engine::require(identity.empty(),
                                engine::ErrorCode::invalid_argument,
                                "Duplicate or conflicting identity verification option");
                complete_identity = std::string_view(argv[i]) == "--verify-artifact";
                identity = argv[++i];
                engine::require(!identity.empty(),
                                engine::ErrorCode::invalid_argument,
                                "Identity verification requires a nonempty expected manifest path");
                hash = true;
            } else if (std::string_view(argv[i]) == "--json" && i + 1 < argc) {
                engine::require(output.empty(), engine::ErrorCode::invalid_argument, "Duplicate --json");
                output = argv[++i];
            } else {
                engine::fail(engine::ErrorCode::invalid_argument,
                             std::format("Unknown or incomplete argument: {}", argv[i]));
            }
        }
        auto model = engine::inspect_model(argv[1]);
        if (!model) {
            engine::fail_owned(std::move(model).error());
        }
        engine::json::Value expected;
        if (!identity.empty()) {
            auto input = engine::read_json_file(identity);
            if (!input) {
                engine::fail_owned(std::move(input).error());
            }
            expected = std::move(*input);
        }
        engine::json::Value value;
        if (complete_identity) {
            auto result = engine::verify_artifact_identity(*model, expected);
            if (!result) {
                engine::fail_owned(std::move(result).error());
            }
            value = std::move(*result);
        } else {
            value = engine::model_manifest(*model, hash);
        }
        if (!identity.empty() && !complete_identity) {
            auto result = engine::verify_weight_identity(value, expected);
            if (!result) {
                engine::fail_owned(std::move(result).error());
            }
            std::get<engine::json::Value::Object>(value.data)["weight_file_identity_verified"] =
                engine::json::Value(true);
        }
        const auto manifest = engine::json::dump(value) + "\n";
        if (output.empty()) {
            std::print("{}", manifest);
        } else {
            // 诊断输出只允许创建新文件，防止覆盖输入模型、辅助文件或已有清单。
            const int fd = ::open(output.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC | O_NOFOLLOW, 0600);
            engine::require(fd >= 0, engine::ErrorCode::io, std::format("Cannot create new manifest file: {}", output));

            /**
             * @brief 在所有正常与异常退出路径上关闭诊断输出文件描述符。
             */
            struct Close {
                int fd;
                ~Close() {
                    ::close(fd);
                }
            } close{fd};
            size_t written = 0;
            while (written < manifest.size()) {
                const auto n = ::write(fd, manifest.data() + written, manifest.size() - written);
                if (n < 0 && errno == EINTR) {
                    continue;
                }
                engine::require(n > 0, engine::ErrorCode::io, "Cannot write manifest");
                written += static_cast<size_t>(n);
            }
            std::println("{}: {} tensors, {} files; structure PASS, inference UNVERIFIED",
                         model->architecture,
                         model->weights.tensors.size(),
                         model->weights.files.size());
        }
        return 0;
    }
    catch (const engine::Failure& e) {
        std::println(stderr, "{}: {}", engine::error_name(e.error.code), e.what());
        return 1;
    }
    catch (const std::bad_alloc&) {
        std::println(stderr, "resource_limit: allocation failed");
        return 1;
    }
    catch (const std::exception& error) {
        std::println(stderr, "io: {}", error.what());
        return 1;
    }
}
