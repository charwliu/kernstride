/** @file
 * @brief 终端聊天，复用模型会话并按轮追加原生模板词元。
 */
#include <array>
#include <cstdio>
#include <deque>
#include <iostream>
#include <print>
#include <type_traits>
#include <unistd.h>
#include "chat_interrupt.hpp"
#include "generation_entrypoints.hpp"
#include "generation_request.hpp"
#include "kernstride/generation_selected.hpp"
#include "kernstride/qwen4_model.hpp"
#include "kernstride/qwen_tokenizer.hpp"
#include "kernstride/text_decoder.hpp"
#include "output_parser.hpp"
#ifdef ENGINE_HAS_METAL_PROJECTION
#endif

namespace engine::cli {
namespace {
    /** @brief 取出结果或转交原始错误。 */
    template <class T>
    T take(Result<T> result) {
        if (!result) {
            fail_owned(std::move(result).error());
        }
        if constexpr (!std::is_void_v<T>) {
            return std::move(*result);
        }
    }

    /** @brief CLI 的即时显示输出，和交互提示使用不同的输出流。 */
    void emit(std::string_view bytes) {
        if (!bytes.empty()) {
            require(std::fwrite(bytes.data(), 1, bytes.size(), stdout) == bytes.size() && std::fflush(stdout) == 0,
                    ErrorCode::io,
                    "Chat output failed");
        }
    }

    /** @brief 一个已打开的会话提供给聊天控制层的绝对位置接口。 */
    struct ChatBackend {
        SelectedGenerationConsumer consume;
        std::function<Result<void>()> reset;
        PrefixGenerationConsumer prefix;
        ChunkPrefixGenerationConsumer batch;
        std::function<uint32_t(size_t)> batch_width;
        ChunkTailGenerationConsumer tail;
        std::function<Result<Qwen4VerificationBatch>(uint32_t, std::span<const uint32_t>, uint64_t)> verify;
    };

    /** @brief 将模型自己的选词结果转换到共享生成接口。 */
    template <class Session>
    ChatBackend selected_backend(Session& session) {
        ChatBackend backend;
        backend.consume = [&session](uint32_t id, bool) {
            return attempt([&] {
                const auto step = take(session.consume_selected(id));
                if constexpr (requires { step.argmax; }) {
                    return SelectedGenerationStep{step.argmax, step.next_position};
                } else {
                    return step;
                }
            });
        };
        backend.reset = [&session] { return session.reset(); };
        return backend;
    }

    constexpr const char* cancellation = "Chat turn interrupted";
    void check_interrupt() {
        if (ChatInterrupt::requested()) {
            fail(ErrorCode::io, cancellation);
        }
    }

    /** @brief 让原有逐轮生成控制器相对于本轮起点计数。 */
    GenerationResult generate_turn(const ChatBackend& backend, std::span<const uint32_t> prompt,
                                   GenerationConfig config, uint64_t start, const SelectedGenerationObserver& observe) {
        config.capacity -= start;
        const auto relative = [start](uint64_t position) {
            require(position > start, ErrorCode::numerical, "Chat backend did not advance");
            return position - start;
        };
        uint64_t consumed = 0, selections = 0;
        std::deque<std::pair<uint32_t, SelectedGenerationStep>> pending;
        const SelectedGenerationConsumer consume = [&](uint32_t id, bool select) {
            return attempt([&] {
                check_interrupt();
                SelectedGenerationStep step;
                if (!pending.empty()) {
                    require(select && id == pending.front().first,
                            ErrorCode::numerical,
                            "Chat committed verification consumer mismatch");
                    step = pending.front().second;
                    pending.pop_front();
                } else if (backend.verify && select && selections && consumed >= prompt.size() &&
                           config.capacity - consumed >= 2 && config.max_tokens - selections >= 2) {
                    const auto remaining = std::min(config.capacity - consumed, config.max_tokens - selections);
                    const auto batch = take(backend.verify(id, config.end_tokens, remaining));
                    require(!batch.steps.empty() && batch.next_position == start + consumed + batch.steps.size(),
                            ErrorCode::numerical,
                            "Chat verification position mismatch");
                    const auto first_position = batch.next_position - batch.steps.size() + 1;
                    step = {batch.steps.front().selected, first_position};
                    for (size_t i = 1; i < batch.steps.size(); ++i) {
                        pending.emplace_back(batch.steps[i - 1].selected,
                                             SelectedGenerationStep{batch.steps[i].selected, first_position + i});
                    }
                } else {
                    step = take(backend.consume(id, select));
                }
                step.next_position = relative(step.next_position);
                consumed = step.next_position;
                selections += select;
                return step;
            });
        };
        if (backend.batch) {
            const ChunkPrefixGenerationConsumer prefix = [&](std::span<const uint32_t> ids) {
                return attempt([&] {
                    check_interrupt();
                    consumed = relative(take(backend.batch(ids)));
                    return consumed;
                });
            };
            ChunkTailGenerationConsumer tail;
            if (backend.tail) {
                tail = [&](std::span<const uint32_t> ids) {
                    return attempt([&] {
                        check_interrupt();
                        auto step = take(backend.tail(ids));
                        step.next_position = relative(step.next_position);
                        consumed = step.next_position;
                        ++selections;
                        return step;
                    });
                };
            }
            return take(generate_greedy_selected_chunked(
                prompt, config, consume, prefix, backend.batch_width(prompt.size()), observe, tail));
        }
        PrefixGenerationConsumer prefix;
        if (backend.prefix) {
            prefix = [&](uint32_t id) { return attempt([&] { return relative(take(backend.prefix(id))); }); };
        }
        auto result = take(generate_greedy_selected(prompt, config, consume, observe, prefix));
        require(pending.empty(), ErrorCode::numerical, "Chat stopped with a pending committed position");
        return result;
    }

    /** @brief 单序列对话循环。失败的输入尚未消费，生成失败则终止会话。 */
    template <class Encode, class Observe, class Finish>
    int chat_loop(const GenerationRequest& request, const ChatBackend& backend, const GenerationConfig& config,
                  Encode encode, Observe observe, Finish finish) {
        uint64_t position = 0;
        std::optional<uint32_t> last_unconsumed;
        const bool terminal = !request.single_turn;
        ChatInterrupt interrupt(terminal);
        std::vector<uint32_t> history;
        std::string line;
        for (;;) {
            if (!terminal) {
                line = request.prompt;
            } else if (!ChatInterrupt::read(line)) {
                require(std::cin.eof() && !std::cin.bad(), ErrorCode::io, "Chat input failed");
                return 0;
            }
            if (terminal && line.ends_with('\r')) {
                line.pop_back();
            }
            if (terminal && (line == "/exit" || line == "/quit" || line == "/bye")) {
                return 0;
            }
            if (terminal && line == "/reset") {
                take(backend.reset());
                position = 0;
                history.clear();
                last_unconsumed.reset();
                continue;
            }
            if (terminal && line.empty()) {
                continue;
            }
            auto encoded = encode(line, position != 0 || !history.empty());
            if (!encoded) {
                if (!terminal || (encoded.error().code != ErrorCode::invalid_argument &&
                                  encoded.error().code != ErrorCode::resource_limit)) {
                    fail_owned(std::move(encoded).error());
                }
                std::println(stderr, "{}", encoded.error().message);
                continue;
            }
            auto& prompt = *encoded;
            if (last_unconsumed) {
                // The generation controller leaves its final non-EOG selection outside the device state.
                prompt.insert(prompt.begin(), *last_unconsumed);
            }
            // A cancelled turn reset the backend. Replay only the committed
            // prefix on the next turn, including the previous tail exactly once.
            if (!position && !history.empty()) {
                prompt.insert(prompt.begin(), history.begin(), history.end());
            }
            if (prompt.size() > config.capacity - position) {
                require(terminal, ErrorCode::invalid_argument, "Prompt exceeds chat capacity");
                std::println(stderr, "Chat context is full or the message is too long. Use /reset to start over.");
                continue;
            }
            GenerationResult result;
            try {
                result = generate_turn(backend, prompt, config, position, observe);
            }
            catch (const Failure& e) {
                if (!terminal || !ChatInterrupt::requested() || e.error.message != cancellation) {
                    throw;
                }
            }
            if (terminal && ChatInterrupt::requested()) {
                take(backend.reset());
                position = 0;
                finish(false, false);
                std::println(stderr, "\nCancelled");
                continue;
            }
            if (terminal) {
                if (!position) {
                    history.clear();
                }
                history.insert(history.end(), prompt.begin(), prompt.end());
                history.insert(history.end(), result.selected_ids.begin(), result.selected_ids.end() - 1);
            }
            position += result.consumed_count;
            last_unconsumed = result.stop == StopReason::eos ? std::nullopt : std::optional(result.selected_ids.back());
            finish(true, result.stop == StopReason::eos);
            emit("\n");
            if (!terminal) {
                return 0;
            }
        }
    }

    /** @brief ByteLevel 文本模型的显示层，每轮保持完整 UTF-8 边界。 */
    template <class Decoder, class Encode>
    int byte_chat(const GenerationRequest& request, const ChatBackend& backend, const Decoder& decoder,
                  std::span<const uint32_t> eog, uint32_t vocab, Encode encode) {
        IncrementalUtf8 display;
        OutputParser parser;
        auto publish = [&](std::string_view piece, bool final, bool stopped) {
            try {
                parser.push(piece, emit);
                if (final) {
                    parser.finish(stopped, emit);
                    require(parser.raw.empty(), ErrorCode::invalid_format, "Unexpected tool call in local chat");
                }
            }
            catch (const OutputParser::Invalid& error) {
                fail(ErrorCode::invalid_format, error.message);
            }
        };
        return chat_loop(
            request,
            backend,
            {vocab, request.capacity, request.max_tokens, eog},
            encode,
            [&](const SelectedGenerationSelection& step) {
                check_interrupt();
                if (!step.is_eog) {
                    publish(take(display.push(take(decoder.piece(step.token)))), false, false);
                }
            },
            [&](bool complete, bool stopped) {
                if (complete) {
                    publish(take(display.finish()), true, stopped);
                }
                parser = {};
                display = IncrementalUtf8{};
            });
    }

    /** @brief Qwen4 聊天复用同一原生文本会话。 */
    int qwen4_chat(const GenerationRequest& request) {
        const auto tokenizer = take(QwenTokenizer::load(request.model));
        const auto decoder = take(QwenPieceDecoder::load(request.model));
        auto session = open_qwen4_session(request);
        ChatBackend backend;
        backend.consume = [&](uint32_t id, bool select) { return session.consume_selected(id, select); };
        backend.reset = [&] { return session.reset(); };
        if (session.prefix_span_limit()) {
            backend.batch = [&](std::span<const uint32_t> ids) { return session.consume_prefix(ids); };
            backend.batch_width = [&](size_t) { return session.prefix_span_limit(); };
            backend.tail = [&](std::span<const uint32_t> ids) {
                return attempt([&] {
                    if (session.supports_prefill_tail(ids.size())) {
                        const auto next = session.prefill_position() + ids.size();
                        const auto step = take(session.consume_prefill_tail(ids, false));
                        return SelectedGenerationStep{step.selected, next};
                    }
                    if (ids.size() > 1) {
                        take(session.consume_prefix(ids.first(ids.size() - 1)));
                    }
                    return take(session.consume_selected(ids.back(), true));
                });
            };
        }
        if (session.supports_verification()) {
            backend.verify = [&](uint32_t id, std::span<const uint32_t> eog, uint64_t max_steps) {
                return session.verify_adaptive(
                    id, eog, max_steps, false, request.verify_rows.value_or(8), request.learn_lookup);
            };
        }
        return byte_chat(
            request, backend, decoder, decoder.model_end_tokens(), 248320, [&](std::string_view text, bool continuing) {
                return attempt([&] {
                    auto prompt = take(tokenizer.encode_user_prompt(text));
                    if (continuing) {
                        const auto close = take(tokenizer.encode("<|im_end|>\n", true));
                        prompt.insert(prompt.begin(), close.begin(), close.end());
                    }
                    return prompt;
                });
            });
    }

} // namespace

int run_chat(const GenerationRequest& request) {
    return qwen4_chat(request);
}
} // namespace engine::cli
