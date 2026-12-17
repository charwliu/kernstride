// Serialized host-owned session. All callbacks run synchronously on the caller.
#include <cstdlib>
#include <unistd.h>
#include "artifact_inventory.hpp"
#include "decimal_order.hpp"
#include "generation_entrypoints.hpp"
#include "generation_request.hpp"
#include "kernstride/comparison_fixture.hpp"
#include "kernstride/container.hpp"
#include "kernstride/json.hpp"
#include "kernstride/qwen4_model.hpp"
#include "kernstride/qwen_tokenizer.hpp"
#include "kernstride/text_decoder.hpp"
#include "output_parser.hpp"
#include "server/sampling.hpp"
#include "vision.hpp"

namespace engine::cli {
gpu::VisionInput prepare_local_image(const std::string&, const std::string&);
namespace {
    template <class T>
    T unwrap(Result<T> value) {
        if (!value) {
            fail_owned(std::move(value).error());
        }
        if constexpr (!std::is_void_v<T>) {
            return std::move(*value);
        }
    }
    // Patches are shared with Metal only during this request, never with the source directory.
    struct ImageFiles {
        std::string root;
        std::string next(size_t index) {
            if (root.empty()) {
                auto path = (std::filesystem::temp_directory_path() / "ks-chat-XXXXXX").string();
                require(mkdtemp(path.data()) != nullptr, ErrorCode::io, "Image workspace");
                root = std::move(path);
            }
            return root + "/" + std::to_string(index) + ".patches";
        }
        ~ImageFiles() {
            std::error_code ec;
            if (!root.empty()) {
                std::filesystem::remove_all(root, ec);
            }
        }
    };

    void fields(const json::Value& value, std::initializer_list<std::string_view> allowed) {
        for (const auto& [key, _] : value.object()) {
            require(std::ranges::contains(allowed, key), ErrorCode::invalid_argument, "Unsupported chat field");
        }
    }
    const std::string& path_field(const json::Value& value) {
        const auto& path = value.string();
        require(!path.empty() && path.find('\0') == std::string::npos, ErrorCode::invalid_argument, "Invalid path");
        return path;
    }

    struct Chat {
        ArtifactFiles files;
        GenerationRequest request;
        QwenTokenizer tokenizer;
        QwenPieceDecoder decoder;
        Qwen4Session session;
        std::vector<uint32_t> committed;
        std::unique_ptr<gpu::VisionEncoder> vision;

        Chat(GenerationRequest r, QwenTokenizer tokens) :
            request(std::move(r)), tokenizer(std::move(tokens)), decoder(unwrap(QwenPieceDecoder::load(request.model))),
            session(open_qwen4_session(request)) {
        }
    };
    using Event = int (*)(void*, const char*, size_t, int64_t);
} // namespace

// A null request closes the session. Counters: prompt, reused, completion,
// proposed, accepted, EOS. Event zero polls cancellation during prefill.
extern "C" int ks_chat_run_v1(void** handle, const char* input, void* context, Event event, int64_t* stats, char* error,
                              size_t size) noexcept {
    if (error && size) {
        error[0] = '\0';
    }
    if (!handle) {
        return -1;
    }
    auto clear = [&] {
        delete static_cast<Chat*>(*handle);
        *handle = nullptr;
    };
    if (!input) {
        clear();
        return 0;
    }
    if (!event || !stats || (!error && size)) {
        return -1;
    }
    std::fill_n(stats, 6, int64_t{0});
    bool executing = false;
    try {
        auto body = unwrap(json::parse(input));
        fields(body, {"path", "temperature", "topP", "limit", "mtp", "reasoning", "reuse", "messages"});
        GenerationRequest r;
        r.model = path_field(body.at("path"));
        r.capacity = 65536;
        const auto& temp = body.at("temperature");
        const auto& probability = body.at("topP");
        const double temperature = temp.real(), top = probability.real();
        const auto limit = body.at("limit").u64();
        require(limit && limit < r.capacity && temperature >= 0 && top > 0 &&
                    ks::decimal_order(std::get<json::Number>(temp.data).text, 2) <= 0 &&
                    ks::decimal_order(std::get<json::Number>(probability.data).text, 1) <= 0,
                ErrorCode::invalid_argument,
                "Invalid output budget or sampling options");
        r.mtp = body.at("mtp").boolean() && !temperature;
        const bool reasoning = body.at("reasoning").boolean(), reuse = body.at("reuse").boolean();
        const auto& messages = body.at("messages").array();
        require(!messages.empty(), ErrorCode::invalid_argument, "Empty chat history");
        size_t count = 0;
        for (const auto& message : messages) {
            fields(message, {"role", "content", "image"});
            const auto& role = message.at("role").string();
            require(role == "system" || role == "user" || role == "assistant",
                    ErrorCode::invalid_argument,
                    "Unsupported chat role");
            (void)message.at("content").string();
            if (auto* image = message.find("image")) {
                require(role == "user" && ++count <= 8, ErrorCode::invalid_argument, "Invalid image request");
                (void)path_field(*image);
            }
        }

        auto* previous = static_cast<Chat*>(*handle);
        r.model = std::filesystem::canonical(unwrap(resolve_model_directory(r.model)));
        auto files = artifact_inventory(r.model);
        const bool replace = !previous || previous->request.model != r.model || previous->request.mtp != r.mtp ||
                             previous->files != files;
        std::optional<QwenTokenizer> fresh;
        if (replace) {
            fresh.emplace(unwrap(QwenTokenizer::load(r.model)));
        }
        auto& tokenizer = replace ? *fresh : previous->tokenizer;
        ImageFiles image_files;
        std::vector<uint32_t> ids;
        std::vector<Qwen4VisualSpan> spans;
        std::vector<gpu::VisionInput> images;
        size_t visual_tokens = 0;
        auto append = [&](std::string_view text, bool control) {
            if (!text.empty()) {
                ids.append_range(unwrap(tokenizer.encode(text, control)));
            }
        };
        for (const auto& message : messages) {
            const auto& role = message.at("role").string();
            append("<|im_start|>" + role + "\n", true);
            if (role == "assistant") {
                append("<think></think>", true);
            }
            if (auto* image = message.find("image")) {
                auto& v = images.emplace_back(prepare_local_image(image->string(), image_files.next(images.size())));
                visual_tokens += v.h * v.w / 4;
                require(visual_tokens <= 4096, ErrorCode::invalid_argument, "Visual token budget");
                append("<|vision_start|>", true);
                spans.push_back({uint32_t(ids.size()), v.h / 2, v.w / 2, {}});
                ids.insert(ids.end(), v.h * v.w / 4, 248056);
                append("<|vision_end|>", true);
            }
            append(message.at("content").string(), false);
            append("<|im_end|>\n", true);
        }
        append(reasoning ? "<|im_start|>assistant\n<think>" : "<|im_start|>assistant\n<think></think>", true);
        require(
            ids.size() <= r.capacity - limit, ErrorCode::invalid_argument, "KernStride context full (65536 tokens)");

        // Until preparation succeeds the old session is still usable, even for a mode change.
        std::unique_ptr<gpu::VisionEncoder> vision;
        if (!images.empty()) {
            auto* encoder = replace ? nullptr : previous->vision.get();
            if (!encoder) {
                vision = std::make_unique<gpu::VisionEncoder>(r.model.string());
                encoder = vision.get();
            }
            require(files == artifact_inventory(r.model), ErrorCode::io, "Model changed during vision setup");
            auto features = encoder->encode(images);
            for (size_t i = 0; i < spans.size(); ++i) {
                spans[i].features = std::move(features.at(i));
            }
        }
        if (replace) {
            auto ready = std::make_unique<Chat>(r, std::move(*fresh));
            require(files == artifact_inventory(r.model), ErrorCode::io, "Model changed during load");
            ready->files = std::move(files);
            clear();
            *handle = ready.release();
        }
        auto& chat = *static_cast<Chat*>(*handle);
        if (vision) {
            chat.vision = std::move(vision);
        }
        auto& session = chat.session;
        auto& prefix = chat.committed;
        executing = true;
        if (!images.empty() || !reuse || ids.size() <= prefix.size() || !std::ranges::starts_with(ids, prefix)) {
            unwrap(session.reset());
            prefix.clear();
        }
        stats[0] = ids.size();
        stats[1] = prefix.size();
        if (!images.empty()) {
            unwrap(session.set_visual_inputs(std::move(spans)));
        }
        auto remaining = std::span(ids).subspan(prefix.size());
        while (remaining.size() > 1) {
            if (event(context, nullptr, 0, 0)) {
                clear();
                return 1;
            }
            auto width = session.prefix_span_limit();
            auto chunk = remaining.first(std::min<size_t>(remaining.size() - 1, width ? width : 16));
            if (width) {
                unwrap(session.consume_prefix(chunk));
            } else {
                for (auto token : chunk) {
                    unwrap(session.consume_selected(token, false));
                }
            }
            remaining = remaining.subspan(chunk.size());
        }
        prefix = std::move(ids);
        const bool audit = !images.empty() && !temperature && std::getenv("KS_VISION_AUDIT");
        auto record = [](std::span<const float> logits) {
            require(logits.size() == 248320 && std::ranges::all_of(logits, [](float x) { return std::isfinite(x); }),
                    ErrorCode::numerical,
                    "Invalid vision logits");
            const auto best = std::ranges::max_element(logits) - logits.begin();
            std::fprintf(
                stderr, "fp32 %s top1=%td\n", unwrap(validation::content_sha256(std::as_bytes(logits))).c_str(), best);
            return uint32_t(best);
        };
        auto select = [&](uint32_t token) {
            if (audit) {
                return record(unwrap(session.consume(token, true)).logits);
            }
            if (!temperature) {
                return unwrap(session.consume_selected(token, true)).token;
            }
            return sample(unwrap(session.consume(token, true)).logits, temperature, top);
        };
        IncrementalUtf8 utf8;
        OutputParser parser;
        parser.thinking = reasoning;
        std::string visible;
        auto append_visible = [&](std::string_view piece) { visible += piece; };
        auto emit = [&](uint32_t token) {
            ++stats[2];
            stats[5] = std::ranges::contains(chat.decoder.model_end_tokens(), token);
            visible.clear();
            if (!stats[5]) {
                parser.push(unwrap(utf8.push(unwrap(chat.decoder.piece(token)))), append_visible);
            }
            require(parser.raw.empty(), ErrorCode::invalid_format, "Unexpected tool call in local chat");
            if (stats[5] || uint64_t(stats[2]) == limit) {
                parser.push(unwrap(utf8.finish()), append_visible);
                parser.finish(stats[5], append_visible);
            }
            // Keep token accounting and cancellation active even for hidden reasoning.
            return event(context, visible.data(), visible.size(), stats[2]);
        };
        auto next = select(prefix.back());
        int stop = emit(next);
        while (!stop && !stats[5] && uint64_t(stats[2]) < limit) {
            auto left = limit - stats[2];
            if (r.mtp && session.supports_verification() && left >= 2) {
                // Count only proposals inside verification, excluding the initial LM head.
                const auto before = session.mtp_stats();
                auto batch = unwrap(session.verify_adaptive(next, chat.decoder.model_end_tokens(), left));
                require(!batch.steps.empty(), ErrorCode::numerical, "Empty verification batch");
                const auto after = session.mtp_stats();
                stats[3] += after.proposed - before.proposed;
                stats[4] += after.accepted - before.accepted;
                for (auto& step : batch.steps) {
                    if (audit) {
                        require(record(step.logits) == step.selected, ErrorCode::numerical, "Visual MTP top-1");
                    }
                    prefix.push_back(next);
                    next = step.selected;
                    stop = emit(next);
                    if (stop || stats[5]) {
                        break;
                    }
                }
            } else {
                prefix.push_back(next);
                next = select(next);
                stop = emit(next);
            }
        }
        if (stop == 1) {
            clear();
            return 1;
        }
        if (stop || !images.empty() || !reuse) {
            unwrap(session.reset());
            prefix.clear();
        }
        return 0;
    }
    catch (const OutputParser::Invalid& e) {
        std::snprintf(error, size, "%s", e.message);
    }
    catch (const std::exception& e) {
        std::snprintf(error, size, "%s", e.what());
    }
    catch (...) {
        std::snprintf(error, size, "KernStride generation failed");
    }
    if (executing) {
        clear();
    }
    return -1;
}
} // namespace engine::cli
