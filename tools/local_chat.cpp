// Serialized host-owned session. All callbacks run synchronously on the caller.
#include "generation_entrypoints.hpp"
#include "generation_request.hpp"
#include "kernstride/qwen4_model.hpp"
#include "kernstride/qwen_tokenizer.hpp"
#include "kernstride/text_decoder.hpp"
#include "server/sampling.hpp"
#include "vision.hpp"

namespace engine::cli {
gpu::VisionInput prepare_local_image(const std::string&);
namespace {
template<class T> T unwrap(Result<T> value) {
    if (!value) fail_owned(std::move(value).error());
    if constexpr (!std::is_void_v<T>) return std::move(*value);
}
struct Chat {
    GenerationRequest request;
    QwenTokenizer tokenizer;
    QwenPieceDecoder decoder;
    Qwen4Session session;
    std::vector<uint32_t> committed;
    std::unique_ptr<gpu::VisionEncoder> vision;

    explicit Chat(GenerationRequest r) : request(std::move(r)), tokenizer(unwrap(QwenTokenizer::load(request.model))),
        decoder(unwrap(QwenPieceDecoder::load(request.model))), session(open_qwen4_session(request)) {}
};
using Event = int (*)(void*, const char*, size_t, int64_t);
}

// A null request closes the session. Counters: prompt, reused, completion,
// proposed, accepted, EOS. Event zero polls cancellation during prefill.
extern "C" int ks_chat_run_v1(void** handle, const char* input, void* context, Event event,
                              int64_t* stats, char* error, size_t size) noexcept {
    if (!handle) return -1;
    auto clear = [&] { delete static_cast<Chat*>(*handle); *handle = nullptr; };
    if (!input) { clear(); return 0; }
    if (!event || !stats || (!error && size)) return -1;
    std::fill_n(stats, 6, int64_t{0});
    try {
        auto body = unwrap(json::parse(input));
        GenerationRequest r;
        r.model = body.at("path").string();
        r.capacity = 65536;
        double temperature = body.at("temperature").real(), top = body.at("topP").real();
        auto limit = body.at("limit").u64();
        require(limit && temperature >= 0 && top > 0 && top <= 1, ErrorCode::invalid_argument, "Invalid sampling options");
        r.mtp = !temperature && body.at("mtp").boolean();
        auto* previous = static_cast<Chat*>(*handle);
        if (previous && (previous->request.model != r.model || previous->request.mtp != r.mtp)) clear();
        if (!*handle) *handle = new Chat(r);
        auto& chat = *static_cast<Chat*>(*handle);
        auto& session = chat.session;
        std::vector<uint32_t> ids;
        std::vector<Qwen4VisualSpan> spans;
        std::vector<gpu::VisionInput> images;
        auto append = [&](std::string_view text, bool control) {
            if (!text.empty()) ids.append_range(unwrap(chat.tokenizer.encode(text, control)));
        };
        for (auto& message : body.at("messages").array()) {
            const auto& role = message.at("role").string();
            require(role == "system" || role == "user" || role == "assistant" || role == "tool",
                    ErrorCode::invalid_argument, "Invalid role");
            append("<|im_start|>" + role + "\n", true);
            if (role == "assistant") append("<think></think>", true);
            if (auto* image = message.find("image")) {
                require(images.size() < 8, ErrorCode::invalid_argument, "Too many images");
                auto& v = images.emplace_back(prepare_local_image(image->string()));
                append("<|vision_start|>", true);
                spans.push_back({uint32_t(ids.size()), v.h / 2, v.w / 2, {}});
                ids.insert(ids.end(), v.h * v.w / 4, 248056);
                append("<|vision_end|>", true);
            }
            append(message.at("content").string(), false);
            append("<|im_end|>\n", true);
        }
        append(body.at("reasoning").boolean() ? "<|im_start|>assistant\n<think>" :
               "<|im_start|>assistant\n<think></think>", true);
        require(ids.size() < r.capacity, ErrorCode::invalid_argument, "KernStride context full (65536 tokens)");
        limit = std::min(limit, r.capacity - ids.size());
        auto& prefix = chat.committed;
        if (!images.empty() || !body.at("reuse").boolean() || ids.size() <= prefix.size() ||
            !std::ranges::starts_with(ids, prefix)) {
            unwrap(session.reset());
            prefix.clear();
        }
        stats[0] = ids.size();
        stats[1] = prefix.size();
        if (!images.empty()) {
            if (!chat.vision) chat.vision = std::make_unique<gpu::VisionEncoder>(r.model.string());
            auto features = chat.vision->encode(images);
            for (size_t i = 0; i < spans.size(); ++i) spans[i].features = std::move(features.at(i));
            unwrap(session.set_visual_inputs(std::move(spans)));
        }
        auto remaining = std::span(ids).subspan(prefix.size());
        while (remaining.size() > 1) {
            if (event(context, nullptr, 0, 0)) { clear(); return 1; }
            auto width = session.prefix_span_limit();
            auto chunk = remaining.first(std::min<size_t>(remaining.size()-1, width ? width : 16));
            if (width) unwrap(session.consume_prefix(chunk));
            else for (auto token : chunk) unwrap(session.consume_selected(token, false));
            remaining = remaining.subspan(chunk.size());
        }
        prefix = std::move(ids);
        auto select = [&](uint32_t token) {
            if (!temperature) return unwrap(session.consume_selected(token, true)).token;
            return sample(unwrap(session.consume(token, true)).logits, temperature, top);
        };
        IncrementalUtf8 utf8;
        auto emit = [&](uint32_t token) {
            ++stats[2];
            stats[5] = std::ranges::contains(chat.decoder.model_end_tokens(), token);
            auto text = stats[5] ? std::string{} : unwrap(utf8.push(unwrap(chat.decoder.piece(token))));
            return event(context, text.data(), text.size(), stats[2]);
        };
        auto before = session.mtp_stats();
        // Publish per-request counters before the first callback of each
        // verification batch. The caller reads them synchronously.
        auto publish_drafts = [&] {
            const auto after = session.mtp_stats();
            stats[3] = after.proposed - before.proposed;
            stats[4] = after.accepted - before.accepted;
        };
        publish_drafts();
        auto next = select(prefix.back());
        int stop = emit(next);
        while (!stop && !stats[5] && uint64_t(stats[2]) < limit) {
            auto left = limit - stats[2];
            if (r.mtp && session.supports_verification() && left >= 2) {
                auto batch = unwrap(session.verify_adaptive(next, chat.decoder.model_end_tokens(), left));
                require(!batch.steps.empty(), ErrorCode::numerical, "Empty verification batch");
                publish_drafts();
                for (auto& step : batch.steps) {
                    prefix.push_back(next);
                    next = step.selected;
                    stop = emit(next);
                    if (stop || stats[5]) break;
                }
            } else {
                prefix.push_back(next);
                next = select(next);
                stop = emit(next);
            }
        }
        if (!stop) {
            auto tail = unwrap(utf8.finish());
            if (!tail.empty()) stop = event(context, tail.data(), tail.size(), stats[2]);
        }
        if (stop == 1) { clear(); return 1; }
        if (stop || !images.empty() || !body.at("reuse").boolean()) {
            unwrap(session.reset());
            prefix.clear();
        }
        return 0;
    } catch (const std::exception& e) {
        std::snprintf(error, size, "%s", e.what());
    } catch (...) {
        std::snprintf(error, size, "KernStride generation failed");
    }
    clear();
    return -1;
}
} // namespace engine::cli
