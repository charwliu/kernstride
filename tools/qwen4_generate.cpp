/** @file
 * @brief 统一命令的 Qwen4 文本生成适配器。
 */
#include <algorithm>
#include <cstdio>
#include <deque>
#include <format>
#include <print>

#include "generation_entrypoints.hpp"
#include "generation_output.hpp"
#include "generation_request.hpp"
#include "kernstride/generation_metrics.hpp"
#include "kernstride/qwen4_model.hpp"
#include "kernstride/qwen_tokenizer.hpp"
#include "kernstride/text_decoder.hpp"
#include "trace_output.hpp"
#ifdef ENGINE_HAS_METAL_PROJECTION
#include "qwen/qwen4_graph.hpp"
#include "qwen/qwen4_projection.hpp"
#endif

namespace engine::cli {
namespace {
    template <class T>
    T take(Result<T> value) {
        if (!value) {
            fail_owned(std::move(value).error());
        }
        return std::move(*value);
    }

    json::Value ids(std::span<const uint32_t> values) {
        json::Value::Array result;
        result.reserve(values.size());
        for (auto id : values) {
            result.push_back(json::number(uint64_t(id)));
        }
        return json::Value(std::move(result));
    }

} // namespace

Qwen4Session open_qwen4_session(const GenerationRequest& request) {
    std::unique_ptr<Qwen4ProjectionBackend> projection;
#ifdef ENGINE_HAS_METAL_PROJECTION
    if (request.backend == GenerationBackend::metal) {
        if (std::filesystem::is_directory(request.model)) {
            const auto config = take(read_json_file(request.model / "config.json"));
            if (config.find("quantization") || config.find("quantization_config")) {
                return take(Qwen4Session::create(
                    request.model,
                    request.capacity,
                    {},
                    request.mtp,
                    gpu::detail::create_qwen4_graph(
                        request.draft_model, request.kv_format.value_or(Qwen4KvFormat::bf16), request.trace)));
            }
        }
        require(request.draft_model.empty(), ErrorCode::unsupported, "DFlash2 requires Qwen4 MLX affine Safetensors");
        require(!request.kv_format, ErrorCode::unsupported, "KV format requires Qwen4 MLX affine Safetensors");
        projection = take(gpu::detail::create_qwen4_projection());
    }
#else
    require(request.draft_model.empty(), ErrorCode::unsupported, "DFlash2 requires the Qwen4 Metal graph");
    require(!request.kv_format, ErrorCode::unsupported, "KV format requires the Qwen4 Metal graph");
#endif
    return take(Qwen4Session::create(request.model, request.capacity, std::move(projection), request.mtp));
}

int run_qwen4(const GenerationRequest& request, GenerationMetrics* metrics) {
    const bool chat = request.input_mode == InputMode::chat;
    const auto tokenizer = take(QwenTokenizer::load(request.model));
    const auto prompt =
        chat ? take(tokenizer.encode_user_prompt(request.prompt)) : take(tokenizer.encode(request.prompt));
    require(!prompt.empty() && prompt.size() <= request.capacity,
            ErrorCode::invalid_argument,
            "Qwen4 encoded prompt is empty or exceeds capacity");
    const auto formatted = chat ? take(tokenizer.user_prompt(request.prompt)) : request.prompt;
    const auto decoder = take(QwenPieceDecoder::load(request.model));
    const auto eog = decoder.model_end_tokens();
    auto session = open_qwen4_session(request);
    const bool metal = request.backend == GenerationBackend::metal;

    cli_output::reserve_directory(request.output);
    auto raw = cli_output::new_file(request.output / "output.bytes");
    auto text = cli_output::new_file(request.output / "output.txt");
    IncrementalUtf8 display;
    uint64_t raw_bytes = 0, text_bytes = 0;
    const auto emit = [&](std::string_view bytes) {
        if (bytes.empty()) {
            return;
        }
        text.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
        text.flush();
        require(std::fwrite(bytes.data(), 1, bytes.size(), stdout) == bytes.size() && std::fflush(stdout) == 0,
                ErrorCode::io,
                "Qwen4 text output failed");
        text_bytes += bytes.size();
        if (metrics) {
            metrics->visible_output(bytes.size());
        }
    };

    const GenerationConfig config{248320, request.capacity, request.max_tokens, eog};
    uint64_t consumed = 0, selections = 0;
    uint32_t physical_rows = 0, valid_rows = 0;
    uint64_t proposed = 0, accepted = 0;
    std::deque<std::pair<uint32_t, Qwen4GraphStep>> pending;
    const auto feed = [&](uint32_t id, bool select) -> Result<Qwen4GraphStep> {
        return attempt([&] {
            Qwen4GraphStep step;
            if (!pending.empty()) {
                require(select && id == pending.front().first,
                        ErrorCode::invalid_argument,
                        "Qwen4 committed verification consumer mismatch");
                step = std::move(pending.front().second);
                pending.pop_front();
            } else if (select && session.supports_verification() && consumed >= prompt.size() &&
                       request.max_tokens - selections >= 2 && request.capacity - consumed >= 2) {
                const auto remaining = std::min(request.max_tokens - selections, request.capacity - consumed);
                const auto before = session.mtp_stats();
                auto batch = take(session.verify_adaptive(
                    id, eog, remaining, request.trace, request.verify_rows.value_or(8), request.learn_lookup));
                const auto after = session.mtp_stats();
                proposed += after.proposed - before.proposed;
                accepted += after.accepted - before.accepted;
                physical_rows = std::max(physical_rows, batch.physical_rows);
                valid_rows = std::max(valid_rows, batch.valid_rows);
                require(!batch.steps.empty() && batch.next_position == consumed + batch.steps.size(),
                        ErrorCode::numerical,
                        "Qwen4 verification position mismatch");
                for (size_t i = 1; i < batch.steps.size(); ++i) {
                    pending.emplace_back(batch.steps[i - 1].selected, std::move(batch.steps[i]));
                }
                step = std::move(batch.steps.front());
            } else if (request.trace || !session.uses_metal_graph()) {
                auto single = take(session.consume(id, select));
                require(single.next_position == consumed + 1, ErrorCode::numerical, "Qwen4 position mismatch");
                step.logits = std::move(single.logits);
            } else {
                const auto single = take(session.consume_selected(id, select));
                require(single.next_position == consumed + 1, ErrorCode::numerical, "Qwen4 position mismatch");
                step.selected = single.token;
            }
            ++consumed;
            selections += select;
            return step;
        });
    };
    const auto observe = [&](auto&& step) {
        if (!step.is_eog) {
            const auto piece = take(decoder.piece(step.token));
            raw.write(piece.data(), static_cast<std::streamsize>(piece.size()));
            raw.flush();
            raw_bytes += piece.size();
            emit(take(display.push(piece)));
        }
    };
    const auto write_trace = [&](uint64_t index, std::span<const float> logits) {
        const auto dir = request.output / std::format("step-{}", index);
        require(std::filesystem::create_directory(dir), ErrorCode::io, "Qwen4 trace directory failed");
        cli_output::write_trace_bytes(dir / "logits.f32", std::as_bytes(logits));
        using V = json::Value;
        auto state = cli_output::new_file(dir / "state.bin");
        V::Array arrays;
        uint64_t offset = 0;
        const bool graph = session.uses_metal_graph();
        auto result = session.trace_state(consumed, [&](std::string_view name, std::span<const std::byte> bytes) {
            std::string type = "f32";
            if (graph) {
                if (name.ends_with("bank")) {
                    type = "u32";
                }
                if (name.ends_with("QSA index keys") || name.ends_with("QSA index cache")) {
                    type = "bf16";
                }
                if (name.ends_with("QSA key cache") || name.ends_with("QSA value cache")) {
                    type = request.kv_format == Qwen4KvFormat::int8 ? "i8" : "bf16";
                }
            }
            arrays.emplace_back(V::Object{{"name", V(std::string(name))},
                                          {"dtype", V(type)},
                                          {"offset", json::number(offset)},
                                          {"bytes", json::number(uint64_t(bytes.size()))}});
            state.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
            offset += bytes.size();
        });
        if (!result) {
            fail_owned(std::move(result).error());
        }
        state.close();
        const auto metadata =
            json::dump(V(V::Object{{"position", json::number(consumed)}, {"arrays", V(std::move(arrays))}}));
        cli_output::write_trace_bytes(dir / "state.json", std::as_bytes(std::span(metadata)));
    };
    const auto select_id = [&](uint32_t id, bool select) {
        return attempt([&] {
            const auto step = take(feed(id, select));
            if (request.trace && select) {
                write_trace(selections - 1, step.logits);
                return SelectedGenerationStep{take(greedy_token(step.logits)), consumed};
            }
            return SelectedGenerationStep{step.selected, consumed};
        });
    };
    const auto run_selected = [&] {
        if (session.prefix_span_limit()) {
            const auto batch = [&](std::span<const uint32_t> tokens) {
                return session.consume_prefix(tokens).transform([&](uint64_t next) { return consumed = next; });
            };
            // The session splits the prefix into its supported device batches.
            const auto width = session.prefix_span_limit();
            ChunkTailGenerationConsumer tail;
            if (session.supports_prefill_tail(prompt.size())) {
                tail = [&](std::span<const uint32_t> tokens) {
                    return attempt([&] {
                        const auto step = take(session.consume_prefill_tail(tokens, request.trace));
                        consumed += tokens.size();
                        if (request.trace) {
                            write_trace(selections, step.logits);
                        }
                        ++selections;
                        return SelectedGenerationStep{step.selected, consumed};
                    });
                };
            }
            return metrics ? metrics->selected_chunked(prompt, config, select_id, batch, width, observe, tail)
                           : generate_greedy_selected_chunked(prompt, config, select_id, batch, width, observe, tail);
        }
        return generate_greedy_selected_measured(prompt, config, select_id, observe, metrics);
    };
    const auto result = session.uses_metal_graph()
                            ? take(run_selected())
                            : take(generate_greedy_measured(
                                  prompt,
                                  config,
                                  [&](uint32_t id, bool logits) {
                                      return feed(id, logits).transform([&](auto&& step) {
                                          return GenerationStep{std::move(step.logits), consumed};
                                      });
                                  },
                                  [&](const GenerationSelection& step) {
                                      if (request.trace) {
                                          write_trace(step.index, step.logits);
                                      }
                                      observe(step);
                                  },
                                  metrics));
    require(pending.empty(), ErrorCode::numerical, "Qwen4 stopped with a pending committed position");
    emit(take(display.finish()));
    raw.close();
    text.close();

    using V = json::Value;
    const bool graph = session.uses_metal_graph();
    const std::string profile = session.uses_affine_weights()                  ? "qwen4-safetensors-affine"
                                : std::filesystem::is_directory(request.model) ? "qwen4-safetensors-bf16"
                                                                               : "qwen4-gguf";
    const auto execution = graph ? "-metal-tensor-cpu-dispatch-v1" : metal ? "-metal-projection-v1" : "-cpu-v1";
    const auto mode = request.draft_model.empty() ? "" : "-dflash2";
    V::Object manifest{{"architecture", V(std::string("qwen4exp"))},
                       {"profile", V(profile + execution + mode)},
                       {"model", V(request.model.string())},
                       {"backend", V(std::string(metal ? "metal" : "cpu"))},
                       {"input_mode", V(std::string(chat ? "chat" : "raw"))},
                       {"formatted_prompt", V(formatted)},
                       {"prompt_ids", ids(prompt)},
                       {"selected_ids", ids(result.selected_ids)},
                       {"emitted_ids", ids(result.emitted_ids)},
                       {"eog_ids", ids(eog)},
                       {"capacity", json::number(request.capacity)},
                       {"max_tokens", json::number(request.max_tokens)},
                       {"selected_count", json::number(uint64_t(result.selected_ids.size()))},
                       {"consumed_count", json::number(result.consumed_count)},
                       {"stop_reason", V(std::string(stop_reason_name(result.stop)))},
                       {"raw_output_bytes", json::number(raw_bytes)},
                       {"display_output_bytes", json::number(text_bytes)},
                       {"diagnostic_export", V(request.trace)},
                       {"full_gpu_execution", V(false)},
                       {"tensor_graph_execution", V(graph)},
                       {"reference_numerical_acceptance", V(false)},
                       {"unified_entrypoint", V(std::string("engine-generate-v1"))}};
    std::string math = metal                           ? "metal-projection-arm_matrix_fma64"
                       : session.uses_affine_weights() ? "cpu-affine-sequential-fma-f32"
                                                       : "cpu-arm_matrix_fma64";
#ifdef ENGINE_HAS_METAL_PROJECTION
    if (graph) {
        math = gpu::detail::qwen4_graph_math;
    }
#endif
    manifest.emplace("math_profile", V(std::move(math)));
    manifest.emplace("gdn_state_dtype", V(std::string("f32")));
    if (!graph) {
        manifest.emplace("f16_projection_reduction", V(std::string("sequential_f32")));
        manifest.emplace("attention_dot_reduction", V(std::string("arm_fma16")));
    }
    if (graph) {
        manifest.emplace("kv_format",
                         V(std::string(qwen4_kv_format_name(request.kv_format.value_or(Qwen4KvFormat::bf16)))));
        manifest.emplace("prefill_span_limit", json::number(uint64_t(session.prefix_span_limit())));
    }
    if (request.mtp || !request.draft_model.empty()) {
        const auto stats = session.mtp_stats();
        // Backends without verification report their single-step draft comparisons.
        if (!session.supports_verification()) {
            proposed = stats.proposed;
            accepted = stats.accepted;
        }
        manifest.emplace(request.mtp ? "mtp" : "dflash2",
                         V(V::Object{{"proposed", json::number(proposed)},
                                     {"accepted", json::number(accepted)},
                                     {"rejected", json::number(proposed - accepted)},
                                     {"max_physical_rows", json::number(uint64_t(physical_rows))},
                                     {"max_valid_rows", json::number(uint64_t(valid_rows))},
                                     {"max_draft_depth", json::number(uint64_t(stats.max_draft_depth))},
                                     {"verification_batches", json::number(stats.verification_batches)},
                                     {"verified_tokens", json::number(stats.verified_tokens)}}));
    }
    if (!request.draft_model.empty()) {
        const auto stats = session.mtp_stats();
        manifest.emplace("verify_rows", json::number(uint64_t(request.verify_rows.value_or(8))));
        manifest.emplace("learn_lookup", V(request.learn_lookup));
        manifest.emplace("lookup_verified", json::number(stats.lookup_verified));
        manifest.emplace("lookup_accepted", json::number(stats.lookup_accepted));
        manifest.emplace("draft_model", V(request.draft_model.string()));
    }
    if (metrics) {
        manifest.emplace("performance", take(metrics->finish(request.trace)));
    }
    std::println(stderr,
                 "{}: selected={} consumed={}",
                 stop_reason_name(result.stop),
                 result.selected_ids.size(),
                 result.consumed_count);
    require(std::fflush(stderr) == 0, ErrorCode::io, "Qwen4 stop report failed");
    cli_output::publish_manifest(request.output, json::dump(V(std::move(manifest))) + "\n");
    return 0;
}
} // namespace engine::cli
