/** @file @brief Qwen4 text model lowered onto the Metal Tensor graph executor. */
#include "qwen4_graph.hpp"
#include "../../runtime/verification_trace.hpp"
#include "../../runtime/visual_position_audit.hpp"
#include "../../runtime/worker_memory.hpp"
#include "qwen4_dflash2.hpp"

#include <bit>
#include <cmath>
#include <cstring>
#include <format>
#include <map>
#include <numeric>
#include <unistd.h>
#include "../tensor_graph_builder.hpp"
#include "kernstride/model_config.hpp"

namespace engine::gpu::detail {
namespace {
    using Id = graph::ResourceId;
    using Kind = graph::ResourceKind;
    constexpr uint32_t hidden = 2048, residual_width = 8192, rank = 256, vocab = 248320;
    constexpr uint32_t layers = 40, expert_width = 512, experts = 256, routed = 8;
    constexpr uint32_t heads = 16, kv_width = 512, gdn_width = 4096, gdn_dim = 128, ple_history = 9;
    constexpr uint32_t ple_heads = 16, ple_columns = hidden / ple_heads, ple_shards = 128;
    constexpr uint32_t eog_words = (vocab + 31) / 32;
    constexpr auto short_prefix_width = Qwen4GraphBackend::short_prefix_width;
    constexpr auto batch_prefix_width = Qwen4GraphBackend::batch_prefix_width;
    constexpr auto mma_prefix_width = Qwen4GraphBackend::mma_prefix_width;
    constexpr auto prefill_chunk_width = Qwen4GraphBackend::prefill_chunk_width;
    constexpr uint32_t qsa_page_rows = 4, qsa_physical_page_rows = 32;
    constexpr uint32_t qsa_dense_limit = 512 * qsa_page_rows + qsa_page_rows - 1;
    constexpr uint64_t graph_budget = uint64_t{80} << 30, arena_budget = uint64_t{64} << 20;

    class Qwen4GraphPlan {
        struct Mixed {
            Id input;
            std::optional<Id> inject;
            bool bf16_activations = false;
            std::optional<MetalTensorGraphBuilder::AffineRegisterInput> register_input{};
        };

        const Model& model_;
        const uint32_t capacity_;
        const bool mtp_;
        const bool bf16_embedding_;
        MetalMatvec device_ = tensor_graph_take(MetalMatvec::create({}, graph_budget));
        MetalTensorGraphBuilder tensor_;
        Id position_, embedding_, ple_input_, status_, phases_, logits_, selected_;
        std::optional<Id> rope_inverse_frequencies_;
        std::optional<MetalTensorGraphBuilder::VectorGqaPages> qsa_pages_;
        std::optional<Id> previous_hidden_;
        std::vector<Id> state_;
        std::map<std::string, Id, std::less<>> named_state_;
        std::vector<std::pair<Id, Id>> checkpoints_;
        bool checkpoint_ = false;
        // Only a traced pair needs a separately readable first committed position.
        std::map<Id, Id> trace_anchor_;
        std::optional<uint32_t> anchor_cursor_;
        uint64_t status_bytes_ = 0;
        std::optional<MetalGraph> prefix_, decode_, reset_;
        std::optional<Id> decode_token_, decode_history_;
        struct GatherInputs {
            size_t begin, end;
            Id embedding, ngram;
            std::optional<MetalGraph> prefix, decode;
        };
        std::optional<GatherInputs> gathered_;

        // The raw-embedding API shares the same state and head. Materialize
        // its graph only when a caller supplies precomputed input vectors.
        MetalGraph& raw_input_graph(bool select) {
            auto& g = *gathered_;
            auto& variant = select ? g.decode : g.prefix;
            if (!variant) {
                auto desc = (select ? decode_ : prefix_)->plan().description();
                desc.key.execution_profile += "-host-input";
                desc.nodes.erase(desc.nodes.begin() + g.begin, desc.nodes.begin() + g.end);
                for (auto& node : desc.nodes) {
                    for (auto& dep : node.dependencies) {
                        require(dep < g.begin || dep >= g.end,
                                ErrorCode::invalid_argument,
                                "Unexpected explicit dependency on token gather");
                        if (dep >= g.end) {
                            dep -= static_cast<graph::NodeId>(g.end - g.begin);
                        }
                    }
                }
                desc.resources[g.embedding].kind = Kind::input;
                desc.resources[g.ngram].kind = Kind::input;
                variant.emplace(tensor_.compile(device_, std::move(desc), arena_budget));
            }
            return *variant;
        }
        std::optional<MetalGraph> propose_, continue_draft_, verify_;
        std::optional<Qwen4Dflash2> dflash2_;
        std::optional<Id> dflash_capture_;
        struct DraftProposalPlan {
            std::optional<MetalGraph> graph;
            Id anchor, selected;
            std::optional<Id> mask;
        };
        std::array<DraftProposalPlan, 3> dflash_proposals_;
        Id second_position_, second_embedding_, second_ple_, proposal_, allow_bonus_, accepted_;
        Id draft_selected_;
        bool device_mtp_head_ = false;
        std::array<Id, 2> verified_selected_, verified_logits_;
        using Wide = std::vector<Id>;
        bool affine_model_ = false;
        struct PrefillPlan {
            std::optional<Id> token_ids, predecessors, packed_ngrams, packed_embeddings;
            struct PackedNgrams {
                Id rows, indices, scale;
                uint32_t bits;
            };
            std::optional<MetalGraph> graph;
            Wide positions, embeddings, ngrams;
            bool tiled_qsa = false;
            bool sparse_qsa = false;
            bool dense_verification = false;
            bool use_first_position = false;
            std::optional<PackedNgrams> raw_ngrams;
            std::optional<Id> tree;
            std::optional<Id> tail_logits, tail_selected;
        };
        struct GdnWindow {
            Id history, old_history, qkv, qk, values, gates, memory, tentative, active_bank;
        };
        struct PleWindow {
            Id normalized, history, position;
        };
        struct QsaIndexWindow {
            Id projected, pending, blocks, position, norm;
            std::optional<Id> pooled{};
        };
        struct QsaCache {
            Id keys, values;
            std::optional<MetalTensorGraphBuilder::Int8KvScales> scales;
        };
        struct QsaKvWindow {
            MetalTensorGraphBuilder::Bf16KvTail tail;
            QsaCache cache;
            bool cache_slots = false;
            std::optional<MetalTensorGraphBuilder::PooledIndexCommit> pooled_index{};
        };
        struct TreeInput {
            Qwen4LookupChain lookup;
            uint32_t limit;
        };
        struct VerifyWindow {
            struct DeviceInputs {
                Id anchor, predecessors, eog, length, tokens, lookup;
            };
            PrefillPlan inputs;
            Id proposals, selected, committed;
            std::optional<Id> accepted_path, path_output, audit_logits;
            std::vector<std::pair<std::string, Id>> audit_state;
            std::optional<DeviceInputs> device;
            std::optional<graph::NodeId> draft_submit_before;
            std::optional<MetalGraph> ahead;
            Id first{}, next_anchor{}, residual{};
        };
        std::array<VerifyWindow, Qwen4GraphBackend::max_draft_depth + 1> verify_windows_;
        std::array<VerifyWindow, Qwen4GraphBackend::max_draft_depth + 1> dense_verify_windows_;
        using VerifyWindows = std::array<VerifyWindow, Qwen4GraphBackend::max_tree_rows>;
        std::array<std::array<VerifyWindows, 3>, 2> device_verify_windows_;
        struct PendingDraft {
            MetalGraphTicket ticket;
            VerifyWindow* window;
            uint32_t position, anchor;
        };
        std::optional<PendingDraft> pending_draft_;

        // A speculative tail writes only private scratch, never committed KV.
        // Drain it even when the caller changes decode mode or restores a prefix.
        void settle_draft() {
            if (auto pending = std::exchange(pending_draft_, std::nullopt)) {
                tensor_graph_take(pending->ticket.wait());
            }
        }

        struct DeviceNgrams {
            std::vector<Tensor> sources;
            std::array<std::array<uint64_t, 4>, ple_shards> entries;
            std::optional<Id> shard_table, hash;
            uint32_t bits = 0;
        };
        std::optional<DeviceNgrams> device_ngrams_;
        std::optional<Id> draft_hidden_;
        std::map<Id, Id> window_checkpoints_;
        std::optional<PleWindow> window_ple_;
        std::vector<QsaIndexWindow> window_qsa_indices_;
        struct DeferredIndexKey {
            Id input, weight, output;
        };
        std::vector<DeferredIndexKey> deferred_index_keys_;
        std::vector<QsaKvWindow> window_qsa_kv_;
        std::vector<GdnWindow> window_gdn_;
        std::vector<MetalTensorGraphBuilder::GdnVerification> pending_gdn_;
        uint32_t window_width_ = 0, window_row_ = 0;
        bool fast_verification_ = false;
        std::array<PrefillPlan, 3> prefill_plans_;

        Qwen4KvFormat kv_format_;

        std::string graph_profile(std::string_view name) const {
            return std::format("{}-{}-kv-cpu-dispatch-v1", name, qwen4_kv_format_name(kv_format_));
        }

        Id weight(const std::string& name) {
            return tensor_.weight(name, model_.qwen_text_views.at(name));
        }

        std::optional<DeviceNgrams> device_ngram_layout() const {
            const auto& views = model_.qwen_text_views;
            const auto& embedding = views.at("token_embd.weight");
            if (!embedding.affine || embedding.affine->scales.dtype != embedding.affine->biases.dtype) {
                return {};
            }
            const auto& config = model_.config;
            if (!config.ngram_shard_rows || config.ngram_shard_rows > UINT32_MAX / ple_shards) {
                return {};
            }
            DeviceNgrams layout;
            for (uint32_t i = 0; i < ple_shards; ++i) {
                const auto found = views.find("per_layer_token_embd." + std::to_string(i));
                if (found == views.end() || !found->second.affine) {
                    return {};
                }
                const auto& codes = found->second;
                const auto& affine = *codes.affine;
                if (i == 0) {
                    layout.bits = affine.bits;
                }
                if ((layout.bits != 4 && layout.bits != 8) || affine.bits != layout.bits || affine.group_size != 32 ||
                    affine.scales.dtype != DType::bf16 || affine.biases.dtype != DType::bf16 ||
                    codes.owner != affine.scales.owner || codes.owner != affine.biases.owner) {
                    return {};
                }
                const auto lower = std::min({codes.offset, affine.scales.offset, affine.biases.offset});
                const auto upper = std::max({codes.offset + codes.bytes,
                                             affine.scales.offset + affine.scales.bytes,
                                             affine.biases.offset + affine.biases.bytes});
                auto source =
                    std::ranges::find_if(layout.sources, [&](const Tensor& view) { return view.owner == codes.owner; });
                if (source == layout.sources.end()) {
                    layout.sources.push_back(
                        {"DFlash2 N-gram file range", DType::u8, {}, lower, upper - lower, codes.owner});
                    source = std::prev(layout.sources.end());
                } else {
                    const auto end = std::max(upper, source->offset + source->bytes);
                    source->offset = std::min(source->offset, lower);
                    source->bytes = end - source->offset;
                }
                layout.entries[i] = {codes.offset,
                                     affine.scales.offset,
                                     affine.biases.offset,
                                     static_cast<uint64_t>(source - layout.sources.begin())};
            }
            for (auto& entry : layout.entries) {
                for (uint32_t column = 0; column < 3; ++column) {
                    entry[column] -= layout.sources[entry[3]].offset;
                }
            }
            const auto page = static_cast<uint64_t>(::getpagesize());
            const auto max_buffer = device_.max_graph_buffer_bytes();
            for (const auto& source : layout.sources) {
                if ((source.offset % page + source.bytes + page - 1) / page > max_buffer / page) {
                    return {};
                }
            }
            return layout;
        }

        Id draft_ngram_rows(Id tokens, Id predecessors, uint32_t width, std::optional<Id> tree = {}) {
            auto& layout = *device_ngrams_;
            const auto& config = model_.config;
            if (!layout.hash) {
                std::array<uint64_t, 3 + 2 * ple_heads> hash;
                std::copy(config.ngram_multipliers.begin(), config.ngram_multipliers.end(), hash.begin());
                std::copy(config.ngram_offsets.begin(), config.ngram_offsets.end(), hash.begin() + 3);
                std::copy(config.ngram_sizes.begin(), config.ngram_sizes.end(), hash.begin() + 3 + ple_heads);
                layout.hash = tensor_.constant("DFlash2 N-gram hash parameters", std::as_bytes(std::span(hash)));
                layout.shard_table =
                    tensor_.constant("DFlash2 N-gram shard addresses", std::as_bytes(std::span(layout.entries)));
            }
            const auto indices =
                tensor_.resource("DFlash2 N-gram row IDs", uint64_t{width} * ple_heads * sizeof(uint32_t));
            tensor_.kernel("qwen4_draft_window_ngram",
                           {1, width, 1},
                           ple_heads,
                           {tensor_.read(tokens),
                            tensor_.read(predecessors),
                            tensor_.write(indices),
                            tensor_.read(*layout.hash),
                            tensor_.read(tree.value_or(predecessors))},
                           {tensor_.arg(5, uint32_t(tree.has_value()))});
            Wide sources;
            for (size_t i = 0; i < layout.sources.size(); ++i) {
                sources.push_back(tensor_.weight("DFlash2 N-gram file " + std::to_string(i), layout.sources[i]));
            }
            return tensor_.gather_sharded_affine_f32(sources,
                                                     *layout.shard_table,
                                                     indices,
                                                     numerical_status(),
                                                     static_cast<uint32_t>(config.ngram_shard_rows),
                                                     ple_columns,
                                                     32,
                                                     layout.bits,
                                                     width * ple_heads,
                                                     config.ngram_scale);
        }

        Id state(std::string name, uint64_t bytes, bool rollback = false) {
            auto [it, inserted] = named_state_.try_emplace(name);
            if (inserted) {
                it->second = tensor_.resource(std::move(name), bytes, Kind::state);
                state_.push_back(it->second);
            }
            const auto id = it->second;
            if (checkpoint_ && rollback) {
                const auto saved = reserve_checkpoint(id);
                tensor_.copy(id, saved, bytes);
            } else if (window_width_ && window_row_ && rollback) {
                auto [entry, created] = window_checkpoints_.try_emplace(id);
                if (created) {
                    entry->second = tensor_.resource("Verification window checkpoint", bytes * (window_width_ - 1));
                }
                tensor_.copy(id, entry->second, bytes, 0, bytes * (window_row_ - 1));
            }
            return id;
        }

        Id reserve_checkpoint(Id live) {
            const auto saved = tensor_.resource("Verification checkpoint", tensor_.description.resources[live].bytes);
            checkpoints_.emplace_back(live, saved);
            return saved;
        }

        void linear(std::string_view name, uint32_t count, std::initializer_list<graph::Binding> args,
                    std::vector<graph::Constant> params = {}, uint32_t width = 128) {
            tensor_.kernel(name, {(count + width - 1) / width, 1, 1}, width, args, std::move(params));
        }

        // Give independently scheduled kernels their own numerical status word.
        graph::Binding numerical_status() {
            const auto offset = status_bytes_;
            status_bytes_ += sizeof(uint32_t);
            auto& desc = tensor_.description;
            desc.resources[status_].bytes = status_bytes_;
            desc.statuses.push_back({status_, offset, "Qwen4 Metal graph nonfinite operation"});
            return tensor_.view(status_, graph::Access::read_write, offset, sizeof(uint32_t));
        }

        void start_dflash_capture(uint32_t tokens) {
            if (dflash2_) {
                dflash_capture_ =
                    tensor_.floats(uint64_t{tokens} * hidden * Qwen4Dflash2::depth, "DFlash2 captured HC rows");
                tensor_.zero(*dflash_capture_);
            }
        }

        void capture_dflash(uint32_t layer, Id input, uint32_t tokens) {
            if (!dflash_capture_) {
                return;
            }
            if (const auto slot = dflash2_->capture_slot(layer)) {
                tensor_.round_bf16_rows(
                    input, *dflash_capture_, tokens, hidden, hidden * Qwen4Dflash2::depth, hidden * *slot);
            }
        }

        void capture_dflash(uint32_t layer, std::span<const Id> inputs) {
            if (dflash_capture_ && dflash2_->capture_slot(layer)) {
                capture_dflash(layer, tensor_.pack_rows(inputs, hidden), static_cast<uint32_t>(inputs.size()));
            }
        }

        void append_dflash_context(Id first, uint32_t tokens, std::optional<Id> committed = {},
                                   std::optional<Id> path = {}) {
            if (dflash_capture_) {
                const auto rows =
                    path ? tensor_.select_accepted_rows(*dflash_capture_, *path, *committed, tokens) : *dflash_capture_;
                dflash2_->append(tensor_, device_, rows, first, tokens, committed, numerical_status());
                dflash_capture_.reset();
            }
        }

        Id project(const std::string& name, Id input, uint32_t rows, uint32_t columns, uint64_t offset = 0) {
            const auto output = tensor_.floats(rows, name + " output");
            const auto w = weight(name);
            const auto input_bytes = uint64_t{columns} * sizeof(float);
            if (!offset && rows % 32 == 0 && tensor_.supports_affine_q8_panel(w)) {
                const auto result = project_packed(w, input, rows, columns, 1);
                tensor_.copy(result, output, uint64_t{rows} * sizeof(float));
            } else if (!offset && tensor_.description.resources.at(input).bytes == input_bytes &&
                       tensor_.supports_short_affine_q8(w, rows, columns)) {
                project_short_q8(w, std::span(&input, 1), std::span(&output, 1), rows, columns);
            } else {
                tensor_.project(w,
                                tensor_.read(input, offset, input_bytes),
                                tensor_.write(output),
                                numerical_status(),
                                rows,
                                columns);
            }
            return output;
        }

        std::array<Id, 2>
        project_pair(const std::string& name, std::array<Id, 2> inputs, uint32_t rows, uint32_t columns) {
            const std::array outputs{tensor_.floats(rows), tensor_.floats(rows)};
            project_pair_into(name, inputs, outputs, rows, columns);
            return outputs;
        }

        void project_pair_into(const std::string& name, std::array<Id, 2> inputs, std::array<Id, 2> outputs,
                               uint32_t rows, uint32_t columns) {
            const auto w = weight(name);
            if (rows % 32 == 0 && tensor_.supports_affine_q8_panel(w)) {
                const auto result = project_packed(w, tensor_.pack_rows(inputs, columns), rows, columns, 2);
                tensor_.unpack_rows(result, outputs, rows);
            } else if (fast_verification_ && tensor_.supports_short_affine_q8(w, rows, columns)) {
                project_short_q8(w, inputs, outputs, rows, columns);
            } else {
                tensor_.project_pair(w, inputs, outputs, numerical_status(), rows, columns);
            }
        }

        void project_short_q8(Id w, std::span<const Id> inputs, std::span<const Id> outputs, uint32_t rows,
                              uint32_t columns) {
            std::array<graph::Binding, 3> x;
            MetalTensorGraphBuilder::ShortAffineOutput destination{w, rows, {}};
            for (size_t t = 0; t < inputs.size(); ++t) {
                x[t] = tensor_.read(inputs[t]);
                destination.outputs[t] = tensor_.write(outputs[t]);
            }
            tensor_.short_affine_q8(
                std::span(x).first(inputs.size()), std::span(&destination, 1), numerical_status(), columns);
        }

        Id affine_matrix(Id weight, Id input, uint32_t rows, uint32_t columns, uint32_t tokens, bool panel_silu = false,
                         std::optional<Id> packed_bf16 = {}) {
            const auto output = tensor_.floats(uint64_t{rows} * tokens);
            tensor_.affine_matmul(weight,
                                  tensor_.read(input),
                                  tensor_.write(output),
                                  numerical_status(),
                                  rows,
                                  columns,
                                  tokens,
                                  panel_silu,
                                  rows >= 32 && !window_width_ ? AffineMath::bf16_simd_mma : AffineMath::fp32_ordered,
                                  packed_bf16);
            return output;
        }

        Id tiled_prefill_project_q8(Id input,
                                    std::span<const MetalTensorGraphBuilder::AffineProjectionSegment> segments,
                                    uint32_t tokens, uint32_t columns, uint32_t stride, bool bf16 = true,
                                    Bf16ProjectionStorage storage = Bf16ProjectionStorage::compact) {
            return tensor_.tiled_project_q8(
                device_, input, segments, columns, tokens, stride, numerical_status(), bf16, storage);
        }

        Id project_packed(Id w, Id input, uint32_t rows, uint32_t columns, uint32_t tokens,
                          std::optional<Id> packed_bf16 = {}) {
            if (rows % 32 == 0 && tensor_.supports_affine_q8_panel(w)) {
                const auto packed = packed_bf16 ? *packed_bf16 : tensor_.pack_affine_bf16(tensor_.read(input));
                if (rows % 64 == 0 && columns % 128 == 0) {
                    using Segment = MetalTensorGraphBuilder::AffineProjectionSegment;
                    return tensor_.tiled_project_q8(device_,
                                                    packed,
                                                    std::array{Segment{w, rows, {}}},
                                                    columns,
                                                    tokens,
                                                    rows,
                                                    numerical_status(),
                                                    false);
                }
                return tokens <= 16
                           ? tensor_.affine_q8_fp16_weights_short(w, packed, numerical_status(), rows, columns, tokens)
                           : tensor_.affine_q8_fp16_weights(
                                 w, packed, numerical_status(), rows, columns, tokens, false);
            }
            if (tensor_.is_affine(w)) {
                return affine_matrix(w, input, rows, columns, tokens, false, packed_bf16);
            }
            const uint64_t input_bytes = uint64_t{columns} * sizeof(float);
            const uint64_t output_bytes = uint64_t{rows} * sizeof(float);
            const auto output = tensor_.floats(uint64_t{tokens} * rows);
            if (rows >= 256 && (columns == 512 || columns == 2048 || columns == 4096)) {
                tensor_.bf16_project_rows(w, input, output, numerical_status(), rows, columns, tokens);
            } else {
                for (uint32_t t = 0; t < tokens; ++t) {
                    tensor_.project(w,
                                    tensor_.read(input, t * input_bytes, input_bytes),
                                    tensor_.write(output, t * output_bytes, output_bytes),
                                    numerical_status(),
                                    rows,
                                    columns);
                }
            }
            return output;
        }

        Wide separate_rows(Id packed, uint32_t tokens, uint32_t width) {
            Wide rows(tokens);
            for (auto& row : rows) {
                row = tensor_.floats(width);
            }
            tensor_.unpack_rows(packed, rows, width);
            return rows;
        }

        Wide project_wide(const std::string& name, const Wide& inputs, uint32_t rows, uint32_t columns,
                          bool panel_silu = false, std::optional<Id> packed = {}) {
            const auto w = weight(name);
            if (!panel_silu && rows % 32 == 0 && tensor_.supports_affine_q8_panel(w)) {
                const auto canonical = packed ? *packed : tensor_.pack_rows(inputs, columns);
                const auto tokens = static_cast<uint32_t>(inputs.size());
                return separate_rows(project_packed(w, canonical, rows, columns, tokens), tokens, rows);
            }
            if (fast_verification_ && inputs.size() == 4 && !panel_silu &&
                tensor_.supports_short_affine_q8(w, rows, columns)) {
                const auto outputs = tensor_.short_affine_q8_four_rows(w,
                                                                       {tensor_.read(inputs[0]),
                                                                        tensor_.read(inputs[1]),
                                                                        tensor_.read(inputs[2]),
                                                                        tensor_.read(inputs[3])},
                                                                       numerical_status(),
                                                                       rows,
                                                                       columns);
                return {outputs.begin(), outputs.end()};
            }
            Wide outputs(inputs.size());
            if (tensor_.is_affine(w)) {
                for (auto& id : outputs) {
                    id = tensor_.floats(rows);
                }
                if (!window_width_ && !panel_silu &&
                    tensor_.supports_affine_register_tile(w, rows, columns, static_cast<uint32_t>(inputs.size()))) {
                    const auto x = packed ? *packed : tensor_.pack_rows(inputs, columns);
                    const auto y = affine_matrix(w, x, rows, columns, static_cast<uint32_t>(inputs.size()));
                    tensor_.unpack_rows(y, outputs, rows);
                } else if (fast_verification_ && inputs.size() >= 2 && inputs.size() <= 3 && !panel_silu &&
                           tensor_.supports_short_affine_q8(w, rows, columns)) {
                    project_short_q8(w, inputs, outputs, rows, columns);
                } else if (inputs.size() == short_prefix_width) {
                    std::array<Id, short_prefix_width> x, y;
                    std::ranges::copy(inputs, x.begin());
                    std::ranges::copy(outputs, y.begin());
                    tensor_.project_affine_batch(w, x, y, numerical_status(), rows, columns, panel_silu);
                } else if (inputs.size() == 3) {
                    tensor_.project_affine_batch(w,
                                                 std::array{inputs[0], inputs[1], inputs[2]},
                                                 std::array{outputs[0], outputs[1], outputs[2]},
                                                 numerical_status(),
                                                 rows,
                                                 columns,
                                                 panel_silu);
                } else {
                    const auto x = packed ? *packed : tensor_.pack_rows(inputs, columns);
                    const auto y = affine_matrix(w, x, rows, columns, static_cast<uint32_t>(inputs.size()), panel_silu);
                    tensor_.unpack_rows(y, outputs, rows);
                }
            } else if (panel_silu) {
                size_t i = 0;
                for (; i + 1 < outputs.size(); i += 2) {
                    outputs[i] = tensor_.floats(rows);
                    outputs[i + 1] = tensor_.floats(rows);
                    tensor_.project_panel_silu_pair(
                        w, {inputs[i], inputs[i + 1]}, {outputs[i], outputs[i + 1]}, numerical_status());
                }
                if (i < outputs.size()) {
                    outputs[i] = tensor_.floats(rows);
                    tensor_.project_panel_silu(w, inputs[i], outputs[i], numerical_status());
                }
            } else {
                for (size_t i = 0; i < outputs.size(); ++i) {
                    outputs[i] = project(name, inputs[i], rows, columns);
                }
            }
            return outputs;
        }

        Id norm(const std::string& name, Id x, uint32_t rows, uint32_t width, uint32_t gain_stride,
                uint32_t input_stride, bool centered = true, uint32_t batches = 1) {
            const auto output = tensor_.floats(uint64_t{rows} * width * batches, name + " normalized");
            tensor_.bf16_rms(x, weight(name), output, rows, width, input_stride, gain_stride, centered, {}, batches);
            return output;
        }

        Id norm(const std::string& name, Id x, uint32_t rows, uint32_t width) {
            return norm(name, x, rows, width, width, width);
        }

        Mixed mix_normalized(const std::string& name, Id normalized, bool inject) {
            if (affine_mix(name, inject)) {
                const auto reduced = tensor_.floats(rank);
                tensor_.project_panel_silu(weight(name + "_down.weight"), normalized, reduced, numerical_status());
                const auto output = tensor_.floats(hidden);
                tensor_.project_sigmoid_mean4(
                    weight(name + "_up.weight"), reduced, normalized, output, numerical_status());
                return {output,
                        inject ? std::optional(project(name + "_inject.weight", normalized, 4, residual_width))
                               : std::nullopt};
            }
            const auto reduced = tensor_.floats(rank);
            const auto injection = inject ? std::optional(tensor_.floats(4, name + " injection")) : std::nullopt;
            const auto down = weight(name + "_down.weight");
            tensor_.bf16_project_8192(down, normalized, reduced, numerical_status(), true);
            if (injection) {
                tensor_.bf16_project_8192(
                    weight(name + "_inject.weight"), normalized, *injection, numerical_status(), false);
            }
            const auto output = tensor_.floats(hidden);
            tensor_.bf16_project_sigmoid_mean4(
                weight(name + "_up.weight"), reduced, normalized, output, numerical_status());
            return {output, injection};
        }

        std::optional<std::vector<Mixed>>
        fused_mix(const std::string& name, std::span<const Id> residuals, bool inject = true,
                  std::span<const Id> branches = {}, std::span<const Id> gates = {}, bool next_register = false) {
            if (residuals.empty()) {
                return std::nullopt;
            }
            if (!mtp_ || panel_mix(name)) {
                const uint32_t tokens = static_cast<uint32_t>(residuals.size());
                const auto packed = tensor_.pack_rows(residuals, residual_width);
                const auto branch =
                    branches.empty()
                        ? std::nullopt
                        : std::optional(std::array{tensor_.pack_rows(branches, hidden), tensor_.pack_rows(gates, 4)});
                const auto normalized = tensor_.floats(uint64_t{tokens} * residual_width);
                const auto bf16 = bf16_rows(tokens, residual_width);
                const auto gain = weight(name + "_norm.weight");
                std::optional<Id> injection;
                if (inject) {
                    injection = tensor_.stream_rms_bf16_affine_q8_injection(device_,
                                                                            packed,
                                                                            gain,
                                                                            normalized,
                                                                            bf16,
                                                                            weight(name + "_inject.weight"),
                                                                            numerical_status(),
                                                                            hidden,
                                                                            tokens,
                                                                            branch);
                    if (branch && (residuals.size() > 1 || packed != residuals.front())) {
                        tensor_.unpack_rows(packed, residuals, residual_width);
                    }
                } else {
                    tensor_.stream_rms_bf16(packed, gain, normalized, bf16, 4, hidden, tokens, true);
                }
                const auto mixed =
                    mix_affine_packed(name, normalized, tokens, bf16, false, inject, injection, next_register);
                const auto outputs = separate_rows(mixed.input, tokens, hidden);
                const auto injections = inject ? separate_rows(mixed.inject, tokens, 4) : Wide{};
                std::vector<Mixed> result;
                for (uint32_t i = 0; i < tokens; ++i) {
                    result.push_back(
                        {outputs[i], inject ? std::optional(injections[i]) : std::nullopt, true, mixed.register_input});
                }
                return result;
            }
            const bool bf16 = true;
            const auto gain = weight(name + "_norm.weight"), down = weight(name + "_down.weight");
            const auto up = weight(name + "_up.weight");
            const auto injection = inject ? std::optional(weight(name + "_inject.weight")) : std::nullopt;
            if (!tensor_.supports_affine_hc_q8(gain, down, up, injection)) {
                return std::nullopt;
            }
            std::vector<Mixed> result;
            result.reserve(residuals.size());
            const bool fixed_hc_shape = dflash2_ && fast_verification_ && window_width_ == 4;
            auto* hc_device = fixed_hc_shape && policy().apple9_register() ? &device_ : nullptr;
            for (size_t first = 0; first < residuals.size(); first += 3) {
                const auto count = std::min(size_t{3}, residuals.size() - first);
                const auto block_branches = branches.empty() ? branches : branches.subspan(first, count);
                const auto block_gates = gates.empty() ? gates : gates.subspan(first, count);
                const auto rows = tensor_.affine_hc_q8(gain,
                                                       down,
                                                       up,
                                                       injection,
                                                       residuals.subspan(first, count),
                                                       numerical_status(),
                                                       block_branches,
                                                       block_gates,
                                                       bf16,
                                                       fixed_hc_shape,
                                                       hc_device);
                for (size_t i = 0; i < count; ++i) {
                    result.push_back({rows.mixed[i], inject ? std::optional(rows.injections[i]) : std::nullopt, bf16});
                }
            }
            return result;
        }

        Mixed mix(const std::string& name, Id residual, bool inject = true, bool next_register = false) {
            if (auto fused = fused_mix(name, std::span(&residual, 1), inject, {}, {}, next_register)) {
                return fused->front();
            }
            return mix_normalized(name, norm(name + "_norm.weight", residual, 4, hidden), inject);
        }

        bool affine_mix(const std::string& name, bool inject) const {
            return model_.qwen_text_views.at(name + "_down.weight").affine ||
                   model_.qwen_text_views.at(name + "_up.weight").affine ||
                   (inject && model_.qwen_text_views.at(name + "_inject.weight").affine);
        }

        std::array<Mixed, 2>
        mix_normalized_pair(const std::string& name, std::array<Id, 2> normalized, bool inject = true) {
            if (affine_mix(name, inject)) {
                const auto project_both =
                    [&](const std::string& suffix, std::array<Id, 2> inputs, uint32_t rows, uint32_t columns) {
                        if (model_.qwen_text_views.at(name + suffix).affine) {
                            return project_pair(name + suffix, inputs, rows, columns);
                        }
                        return std::array{project(name + suffix, inputs[0], rows, columns),
                                          project(name + suffix, inputs[1], rows, columns)};
                    };
                const std::array reduced{tensor_.floats(rank), tensor_.floats(rank)};
                tensor_.project_panel_silu_pair(weight(name + "_down.weight"), normalized, reduced, numerical_status());
                const std::array output{tensor_.floats(hidden), tensor_.floats(hidden)};
                tensor_.project_sigmoid_mean4_pair(
                    weight(name + "_up.weight"), reduced, normalized, output, numerical_status());
                std::array<Mixed, 2> result{{{output[0], {}}, {output[1], {}}}};
                if (inject) {
                    const auto gate = project_both("_inject.weight", normalized, 4, residual_width);
                    result[0].inject = gate[0];
                    result[1].inject = gate[1];
                }
                return result;
            }
            const std::array down{tensor_.floats(rank), tensor_.floats(rank)};
            const std::array output{tensor_.floats(hidden), tensor_.floats(hidden)};
            tensor_.bf16_panel_silu_pair(weight(name + "_down.weight"), normalized, down, numerical_status());
            std::array<Mixed, 2> mixed{{{output[0], {}}, {output[1], {}}}};
            if (inject) {
                const auto w = weight(name + "_inject.weight");
                for (size_t i = 0; i < mixed.size(); ++i) {
                    mixed[i].inject = tensor_.floats(4);
                    tensor_.bf16_project_8192(w, normalized[i], *mixed[i].inject, numerical_status(), false);
                }
            }
            tensor_.bf16_sigmoid_mean4_pair(weight(name + "_up.weight"), down, normalized, output, numerical_status());
            return mixed;
        }

        std::array<Mixed, 2> mix_pair(const std::string& name, std::array<Id, 2> residuals, bool inject = true) {
            if (auto fused = fused_mix(name, residuals, inject)) {
                return {(*fused)[0], (*fused)[1]};
            }
            const auto gain = name + "_norm.weight";
            return mix_normalized_pair(
                name, {norm(gain, residuals[0], 4, hidden), norm(gain, residuals[1], 4, hidden)}, inject);
        }

        bool can_mix_affine_wide(const std::string& name) const {
            return model_.qwen_text_views.at(name + "_down.weight").affine &&
                   model_.qwen_text_views.at(name + "_up.weight").affine &&
                   model_.qwen_text_views.at(name + "_inject.weight").affine;
        }

        struct PackedMix {
            Id input, inject;
            std::optional<Id> bf16;
            std::optional<MetalTensorGraphBuilder::AffineRegisterInput> register_input{};
        };

        Id bf16_rows(uint32_t tokens, uint32_t width) {
            return tensor_.resource("Packed affine BF16 activations", uint64_t{tokens} * width * sizeof(uint16_t));
        }

        bool panel_mix(const std::string& name) {
            return tensor_.supports_affine_q8_panel(weight(name + "_down.weight")) &&
                   tensor_.supports_affine_q8_panel(weight(name + "_up.weight"));
        }

        PackedMix mix_affine_packed(const std::string& name, std::optional<Id> packed, uint32_t tokens,
                                    std::optional<Id> norm_bf16 = {}, bool pack_result = false, bool inject = true,
                                    std::optional<Id> prepared_injection = {}, bool next_register = false,
                                    bool bf16_output = false) {
            const auto down = weight(name + "_down.weight"), up = weight(name + "_up.weight");
            require(packed || norm_bf16, ErrorCode::invalid_argument, "Missing HC activation");
            require(panel_mix(name), ErrorCode::unsupported, "Qwen4 requires Q8 G64 HC projections");
            const auto mixed = bf16_output ? bf16_rows(tokens, hidden) : tensor_.floats(uint64_t{tokens} * hidden);
            const auto packed_mixed = pack_result ? std::optional(bf16_rows(tokens, hidden)) : std::nullopt;
            std::optional<MetalTensorGraphBuilder::AffineRegisterInput> register_input;
            const auto bf16 = norm_bf16 ? *norm_bf16 : tensor_.pack_affine_bf16(tensor_.read(*packed));
            if (tokens <= GGUF_COLUMN_ROWS || batched_verification()) {
                using Segment = MetalTensorGraphBuilder::AffineProjectionSegment;
                const auto low = tensor_.tiled_q8_columns(
                    device_, bf16, std::array{Segment{down, rank, {}}}, tokens, residual_width, rank, false, true);
                tensor_.tiled_hc_column_mix(device_, up, low, bf16, mixed, tokens, hidden, rank, bf16_output);
                if (packed_mixed && !bf16_output) {
                    tensor_.pack_affine_bf16(tensor_.read(mixed), *packed_mixed);
                }
            } else if (tokens <= 4 * GGUF_TABLE16_ROWS && device_.apple_gpu_family() == 9) {
                using Segment = MetalTensorGraphBuilder::AffineProjectionSegment;
                const auto input = tensor_.tiled_q8_prepare(bf16, tokens, residual_width);
                const auto low = tensor_.tiled_q8_register(device_,
                                                           input,
                                                           std::array{Segment{down, rank, {}}},
                                                           policy().tiled_apple9_register_splits(rank, residual_width));
                const auto table = tensor_.tiled_q8_hc_low(low, tokens, rank, 4);
                const auto gates =
                    tensor_.tiled_q8_register(device_, table, std::array{Segment{up, residual_width, {}}}, 1);
                if (next_register) {
                    register_input = tensor_.tiled_q8_table(tokens, hidden);
                }
                tensor_.tiled_q8_hc_mix(bf16, gates, mixed, hidden, tokens, register_input, bf16_output);
                if (packed_mixed && !bf16_output) {
                    tensor_.pack_affine_bf16(tensor_.read(mixed), *packed_mixed);
                }
            } else if (tokens > GGUF_STAGED_ROWS) {
                using Segment = MetalTensorGraphBuilder::AffineProjectionSegment;
                const auto reduced = tensor_.tiled_prefill_q8(device_,
                                                              bf16,
                                                              std::array{Segment{down, rank, {}}},
                                                              residual_width,
                                                              tokens,
                                                              numerical_status(),
                                                              true);
                tensor_.tiled_prefill_hc_mix(device_, up, reduced, bf16, mixed, packed_mixed, hidden, rank, tokens);
            } else {
                using Segment = MetalTensorGraphBuilder::AffineProjectionSegment;
                const auto reduced = tensor_.tiled_project_q8(device_,
                                                              bf16,
                                                              std::array{Segment{down, rank, {}}},
                                                              residual_width,
                                                              tokens,
                                                              rank,
                                                              numerical_status());
                tensor_.tiled_hc_low_plain(reduced, tokens * rank);
                const auto gates = tensor_.tiled_project_q8(device_,
                                                            reduced,
                                                            std::array{Segment{up, residual_width, {}}},
                                                            rank,
                                                            tokens,
                                                            residual_width,
                                                            numerical_status());
                tensor_.tiled_q8_hc_mix(bf16, gates, mixed, hidden, tokens, {}, bf16_output);
                if (packed_mixed && !bf16_output) {
                    tensor_.pack_affine_bf16(tensor_.read(mixed), *packed_mixed);
                }
            }
            Id injection{};
            if (prepared_injection) {
                injection = *prepared_injection;
            } else if (inject) {
                const auto inject_w = weight(name + "_inject.weight");
                injection = tensor_.expanded_affine_q8_dot_rows_fp32(
                    device_, inject_w, bf16, numerical_status(), 4, residual_width, tokens);
            }
            return {mixed, injection, bf16_output ? std::optional(mixed) : packed_mixed, register_input};
        }

        std::vector<Mixed> mix_affine_wide(const std::string& name, Id packed, uint32_t tokens) {
            const auto mixed = mix_affine_packed(name, packed, tokens);
            const auto outputs = separate_rows(mixed.input, tokens, hidden);
            const auto injections = separate_rows(mixed.inject, tokens, 4);
            std::vector<Mixed> result(tokens);
            for (uint32_t i = 0; i < tokens; ++i) {
                result[i] = {outputs[i], injections[i]};
            }
            return result;
        }

        std::vector<Mixed> mix_normalized_wide(const std::string& name, const Wide& normalized) {
            const auto down_w = weight(name + "_down.weight");
            const auto up_w = weight(name + "_up.weight");
            if (normalized.size() >= batch_prefix_width && can_mix_affine_wide(name)) {
                return mix_affine_wide(
                    name, tensor_.pack_rows(normalized, residual_width), static_cast<uint32_t>(normalized.size()));
            }

            std::optional<Id> packed;
            if (normalized.size() > short_prefix_width && tensor_.is_affine(down_w) &&
                tensor_.is_affine(weight(name + "_inject.weight"))) {
                packed = tensor_.pack_rows(normalized, residual_width);
            }
            const auto down = project_wide(name + "_down.weight", normalized, rank, residual_width, true, packed);
            const auto gate = project_wide(name + "_inject.weight", normalized, 4, residual_width, false, packed);
            std::vector<Mixed> result(normalized.size());
            size_t i = 0;
            for (; i + 1 < result.size(); i += 2) {
                const std::array out{tensor_.floats(hidden), tensor_.floats(hidden)};
                tensor_.project_sigmoid_mean4_pair(
                    up_w, {down[i], down[i + 1]}, {normalized[i], normalized[i + 1]}, out, numerical_status());
                result[i] = {out[0], gate[i]};
                result[i + 1] = {out[1], gate[i + 1]};
            }
            if (i < result.size()) {
                const auto out = tensor_.floats(hidden);
                tensor_.project_sigmoid_mean4(up_w, down[i], normalized[i], out, numerical_status());
                result[i] = {out, gate[i]};
            }
            return result;
        }

        void ple(const std::string& p, Id residual) {
            {
                ple_packed(p, residual, ple_input_, position_, 1, false);
                return;
            }
        }

        void ple_packed(const std::string& p, Id residual, Id ngrams, Id first_position, uint32_t tokens,
                        bool gathered_bf16, bool defer_commit = false, std::optional<Id> tree = {}) {
            const auto key_weight = weight(p + "ple_key.weight");
            const auto value_weight = weight(p + "ple_value.weight");
            const auto packed = gathered_bf16 ? ngrams : tensor_.pack_affine_bf16(tensor_.read(ngrams));
            const bool short_register = !tree && tokens > GGUF_COLUMN_ROWS && tokens <= GGUF_TABLE16_ROWS &&
                                        device_.apple_gpu_family() == 9 &&
                                        tensor_.supports_tiled_q8_register(key_weight, residual_width, hidden) &&
                                        tensor_.supports_tiled_q8_register(value_weight, hidden, hidden);
            const auto register_input =
                short_register ? std::optional(tensor_.tiled_q8_prepare(packed, tokens, hidden)) : std::nullopt;
            const auto project_rows = [&](Id w, uint32_t rows) {
                using Segment = MetalTensorGraphBuilder::AffineProjectionSegment;
                if (!tensor_.supports_tiled_q8_register(w, rows, hidden)) {
                    const auto fp32 = project_packed(w, ngrams, rows, hidden, tokens, packed);
                    return tensor_.pack_affine_bf16(tensor_.read(fp32));
                }
                const std::array segments{Segment{w, rows, {}}};
                if (tree || tokens <= GGUF_COLUMN_ROWS) {
                    return tensor_.tiled_q8_columns(device_, packed, segments, tokens, hidden, rows);
                }
                if (register_input) {
                    return tensor_.tiled_q8_register(
                        device_, *register_input, segments, policy().tiled_apple9_register_splits(rows, hidden));
                }
                return tensor_.tiled_project_q8(device_,
                                                packed,
                                                segments,
                                                hidden,
                                                tokens,
                                                rows,
                                                numerical_status(),
                                                true,
                                                Bf16ProjectionStorage::retained);
            };
            const auto key = project_rows(key_weight, residual_width);
            const auto values = project_rows(value_weight, hidden);
            const auto gated = tensor_.floats(uint64_t{tokens} * residual_width);
            const auto normalized = tensor_.floats(uint64_t{tokens} * residual_width);
            // Materialize the three small unit-offset gains once per graph.
            // Keeping them out of the normalized dot avoids contracting 1 + gain.
            const auto gain = [&](const std::string& name) {
                const auto& view = model_.qwen_text_views.at(name);
                require(view.dtype == DType::bf16 && view.bytes == residual_width * sizeof(uint16_t),
                        ErrorCode::invalid_argument,
                        "Qwen4 PLE normalization gain");
                const auto raw = view.data();
                std::vector<float> factors(residual_width);
                for (size_t i = 0; i < factors.size(); ++i) {
                    uint16_t bits;
                    std::memcpy(&bits, raw.data() + i * sizeof(bits), sizeof(bits));
                    factors[i] = 1.f + std::bit_cast<float>(uint32_t{bits} << 16);
                }
                return tensor_.local_constant(name + ".gain", std::as_bytes(std::span(factors)));
            };
            tensor_.kernel("tensor_stream_gate_bf16",
                           {4, tokens, 1},
                           256,
                           {tensor_.read(residual),
                            tensor_.read(key),
                            tensor_.read(values),
                            tensor_.read(gain(p + "ple_norm_query.weight")),
                            tensor_.read(gain(p + "ple_norm_key.weight")),
                            tensor_.read(gain(p + "ple_norm_conv.weight")),
                            tensor_.write(gated),
                            tensor_.write(normalized)},
                           {tensor_.arg(8, hidden)});
            const auto history = state(p + "PLE ring", ple_history * residual_width * sizeof(float), !defer_commit);
            tensor_.kernel("tensor_stream_conv_inject",
                           {residual_width / 128, tokens, 1},
                           128,
                           {tensor_.update(residual),
                            tensor_.read(gated),
                            tensor_.read(normalized),
                            tensor_.read(weight(p + "ple_conv1d.weight")),
                            tensor_.read(history),
                            tensor_.read(first_position),
                            tensor_.read(tree.value_or(first_position))},
                           {tensor_.arg(7, uint32_t(tree.has_value()))});
            if (defer_commit) {
                window_ple_ = PleWindow{normalized, history, first_position};
            } else {
                tensor_.ring_write_rows(normalized, history, first_position, tokens, residual_width, ple_history);
            }
        }

        struct GdnInput {
            Id qk, conv, gates;
        };

        struct GdnProjections {
            std::array<Id, 3> qkv, z, alpha, beta;
        };

        static constexpr std::array gdn_projection_widths{8192u, gdn_width, 32u, 32u};

        DispatchPolicy policy() const {
            return {device_.device_name(), device_.gpu_core_count()};
        }

        bool batched_verification() const {
            return window_width_ && (dflash2_ || (mtp_ && policy().apple9_register()));
        }

        bool use_short_register_decode(uint32_t tokens) const {
            return policy().short_register(
                tokens, Qwen4GraphBackend::max_tree_rows, batched_verification() && window_width_ == tokens);
        }

        bool supports_tiled_gdn_projection(const std::array<Id, 4>& weights) const {
            for (size_t i = 0; i < weights.size(); ++i) {
                if (!tensor_.supports_tiled_q8_register(weights[i], gdn_projection_widths[i], hidden)) {
                    return false;
                }
            }
            return true;
        }

        std::optional<std::array<Id, 4>> gdn_short_weights(const std::string& p) {

            const std::array weights{weight(p + "attn_qkv.weight"),
                                     weight(p + "attn_gate.weight"),
                                     weight(p + "ssm_alpha.weight"),
                                     weight(p + "ssm_beta.weight")};
            for (size_t i = 0; i < weights.size(); ++i) {
                if (!tensor_.supports_short_affine_q8(weights[i], gdn_projection_widths[i], hidden)) {
                    return std::nullopt;
                }
            }
            return weights;
        }

        MetalTensorGraphBuilder::GdnProjectedRow
        tiled_gdn_projection(const std::array<Id, 4>& weights, std::span<const Id> input,
                             std::optional<MetalTensorGraphBuilder::AffineRegisterInput> register_input) {
            using Segment = MetalTensorGraphBuilder::AffineProjectionSegment;
            const auto tokens = static_cast<uint32_t>(input.size());
            constexpr uint32_t stride = 12544;
            const std::array segments{
                Segment{weights[0], 8192, {}}, Segment{weights[1], gdn_width, {}}, Segment{weights[3], 64, weights[2]}};
            const auto packed = [&] {
                return tensor_.pack_affine_bf16(tensor_.read(tensor_.pack_rows(input, hidden)));
            };
            const auto bf16 =
                tokens <= GGUF_COLUMN_ROWS
                    ? tensor_.tiled_q8_columns(device_, packed(), segments, tokens, hidden, stride, true)
                    : tensor_.tiled_q8_register(device_,
                                                register_input ? *register_input
                                                               : tensor_.tiled_q8_prepare(packed(), tokens, hidden),
                                                segments,
                                                policy().tiled_apple9_register_splits(12352, hidden),
                                                stride);
            return tensor_.unpack_tiled_gdn_projection(bf16, tokens, 8192, gdn_width, 32, stride);
        }

        std::optional<GdnProjections>
        gdn_short_input(const std::string& p, std::span<const Id> inputs, bool packed,
                        std::optional<MetalTensorGraphBuilder::AffineRegisterInput> register_input = {}) {
            if (inputs.empty() || inputs.size() > 3 || (inputs.size() > 1 && !fast_verification_)) {
                return std::nullopt;
            }
            const auto weights = gdn_short_weights(p);
            if (!weights) {
                return std::nullopt;
            }
            {
                const auto tokens = static_cast<uint32_t>(inputs.size());
                if ((packed || tokens == 1) && use_short_register_decode(tokens) &&
                    supports_tiled_gdn_projection(*weights)) {
                    const auto row = tiled_gdn_projection(*weights, inputs, register_input);
                    return GdnProjections{{row.qkv}, {row.z}, {row.alpha}, {row.beta}};
                }
                const auto x = tensor_.pack_rows(inputs, hidden);
                const auto bf16 = tensor_.pack_affine_bf16(tensor_.read(x));
                GdnProjections result{};
                const std::array outputs{&result.qkv, &result.z, &result.alpha, &result.beta};
                for (size_t i = 0; i < outputs.size(); ++i) {
                    const auto rows = gdn_projection_widths[i];
                    const auto projected = project_packed((*weights)[i], x, rows, hidden, tokens, bf16);
                    if (packed || tokens == 1) {
                        (*outputs[i])[0] = projected;
                    } else {
                        const auto separated = separate_rows(projected, tokens, rows);
                        std::ranges::copy(separated, outputs[i]->begin());
                    }
                }
                return result;
            }
        }

        GdnInput
        gdn_prepare(const std::string& p, Id x, Id qkv, std::optional<std::array<Id, 2>> projected_gates = {}) {
            const auto history = state(p + "GDN convolution history", 8192 * 3 * sizeof(float));
            const auto saved = checkpoint_ ? std::optional(reserve_checkpoint(history)) : std::nullopt;
            const auto conv = tensor_.conv4_silu_f32(qkv, weight(p + "ssm_conv1d.weight"), history, 1, 8192, saved);
            const auto qk = tensor_.l2_heads_f32(conv, 1, 8192, 32, gdn_dim);
            const auto gates = tensor_.floats(64);
            if (projected_gates || tensor_.is_affine(weight(p + "ssm_alpha.weight")) ||
                tensor_.is_affine(weight(p + "ssm_beta.weight"))) {
                const auto alpha =
                    projected_gates ? (*projected_gates)[0] : project(p + "ssm_alpha.weight", x, 32, hidden);
                const auto beta =
                    projected_gates ? (*projected_gates)[1] : project(p + "ssm_beta.weight", x, 32, hidden);
                tensor_.gdn_gates_f32(
                    alpha, beta, weight(p + "ssm_dt.bias"), weight(p + "ssm_a"), gates, numerical_status(), 1, 32);
            } else {
                tensor_.gdn_gates_f32(weight(p + "ssm_alpha.weight"),
                                      weight(p + "ssm_beta.weight"),
                                      weight(p + "ssm_dt.bias"),
                                      weight(p + "ssm_a"),
                                      gates,
                                      numerical_status(),
                                      1,
                                      32,
                                      x);
            }
            return {qk, conv, gates};
        }

        Id gdn_norm(const std::string& p, Id delta, Id z) {
            const auto activated = tensor_.floats(gdn_width);
            tensor_.bf16_rms(delta, weight(p + "ssm_norm.weight"), activated, 32, gdn_dim, gdn_dim, 0, false, z);
            return activated;
        }

        Id gdn_activation(const std::string& p, Id x, Id qkv, Id z,
                          std::optional<std::array<Id, 2>> projected_gates = {}) {
            const auto [qk, conv, gates] = gdn_prepare(p, x, qkv, projected_gates);
            const auto live = gdn_state(p);
            const auto memory = live.recurrent;
            const auto saved_memory = checkpoint_ ? reserve_checkpoint(memory) : memory;
            const auto delta = tensor_.floats(gdn_width);
            tensor_.kernel(checkpoint_ ? "qwen4_gdn_step_checkpoint" : "qwen4_gdn_step",
                           {gdn_width / 4, 1, 1},
                           128,
                           {tensor_.read(qk),
                            tensor_.read(conv, 4096 * sizeof(float)),
                            tensor_.read(gates),
                            tensor_.update(memory),
                            tensor_.write(delta),
                            numerical_status(),
                            tensor_.write(saved_memory),
                            tensor_.read(live.active_bank)});
            return gdn_norm(p, delta, z);
        }

        bool use_retained_gdn() const {
            return use_short_register_decode(1) && (dflash2_ || mtp_) && capacity_ >= 2;
        }

        Id gdn_decision() {
            return state("GDN accepted tree mask and tape bank", sizeof(uint32_t));
        }

        MetalTensorGraphBuilder::GdnTreeTape gdn_tape(const std::string& p) {
            using Tape = MetalTensorGraphBuilder::GdnTreeTape;
            static_assert(Tape::rows == Qwen4GraphBackend::max_tree_rows);
            return {state(p + "GDN tree tape", Tape::bytes(16, 32)), gdn_decision()};
        }

        void clear_gdn_decision() {
            if (use_retained_gdn()) {
                tensor_.zero(gdn_decision());
            }
        }

        MetalTensorGraphBuilder::GdnState gdn_state(const std::string& p, bool fold_retained = true) {
            const bool buffered =
                (mtp_ || dflash2_) && capacity_ >= 2 && affine_model_ && gdn_short_weights(p).has_value();
            const MetalTensorGraphBuilder::GdnState live{
                state(p + "GDN convolution history", 8192 * 3 * sizeof(float)),
                state(p + "GDN recurrent state", (buffered ? 2 : 1) * gdn_width * gdn_dim * sizeof(float)),
                state(buffered ? p + "GDN active bank" : "GDN fixed bank", 32 * sizeof(uint32_t))};
            if (buffered && use_retained_gdn() && fold_retained) {
                tensor_.materialize_gdn_tree(live, gdn_tape(p), 16, 32, numerical_status());
            }
            return live;
        }

        MetalTensorGraphBuilder::GdnWeights gdn_weights(const std::string& p) {
            return {weight(p + "ssm_conv1d.weight"),
                    weight(p + "ssm_dt.bias"),
                    weight(p + "ssm_a"),
                    weight(p + "ssm_norm.weight")};
        }

        Wide gdn_batch(const std::string& p, const Wide& input,
                       std::optional<MetalTensorGraphBuilder::AffineRegisterInput> register_input = {}) {
            const auto tokens = static_cast<uint32_t>(input.size());
            const auto short_input = gdn_short_input(p, input, true, register_input);

            if (window_width_ && affine_model_) {
                if (const auto weights = gdn_short_weights(p)) {
                    MetalTensorGraphBuilder::GdnProjectedRow projected;
                    if (short_input) {
                        projected = {
                            short_input->qkv[0], short_input->z[0], short_input->alpha[0], short_input->beta[0]};
                    } else if (use_short_register_decode(tokens) && supports_tiled_gdn_projection(*weights)) {
                        projected = tiled_gdn_projection(*weights, input, register_input);
                    } else {
                        const auto packed = tensor_.pack_rows(input, hidden);
                        const auto bf16 = std::optional(tensor_.pack_affine_bf16(tensor_.read(packed)));
                        const auto project = [&](size_t i) {
                            return project_packed(
                                (*weights)[i], packed, gdn_projection_widths[i], hidden, tokens, bf16);
                        };
                        projected = {project(0), project(1), project(2), project(3)};
                    }
                    // A non-tree window can follow an eight-row tree. Fold the
                    // entire accepted tape before using the packed chain scan.
                    const auto [output, pending] = tensor_.gdn_verify_packed(projected,
                                                                             gdn_state(p),
                                                                             gdn_weights(p),
                                                                             tokens,
                                                                             16,
                                                                             32,
                                                                             numerical_status(),
                                                                             true,
                                                                             true,
                                                                             {},
                                                                             true);
                    pending_gdn_.push_back(pending);
                    return gdn_project_batch_output(p, output, tokens);
                }
            }
            const auto packed = short_input ? Id{} : tensor_.pack_rows(input, hidden);
            const auto activation = gdn_batch_activation(p, packed, tokens, short_input);
            return gdn_project_batch_output(p, activation, tokens);
        }

        Id gdn_batch_activation(const std::string& p, Id packed, uint32_t tokens,
                                const std::optional<GdnProjections>& short_input = {},
                                std::optional<Id> input_bf16 = {}, bool output_bf16 = false,
                                bool use_tiled_prefill = false) {
            const bool pipelined = !window_width_ && (tokens >= mma_prefix_width || use_tiled_prefill);
            if (pipelined && !input_bf16) {
                input_bf16 = tensor_.pack_affine_bf16(tensor_.read(packed));
            }
            const auto project = [&](const std::string& suffix, uint32_t rows) {
                return project_packed(weight(p + suffix), packed, rows, hidden, tokens, input_bf16);
            };
            if (pipelined && !short_input && output_bf16) {
                if (const auto weights = gdn_short_weights(p); weights && supports_tiled_gdn_projection(*weights)) {
                    using Segment = MetalTensorGraphBuilder::AffineProjectionSegment;
                    constexpr uint32_t stride = 12544;
                    const auto fused = tiled_prefill_project_q8(*input_bf16,
                                                                std::array{Segment{(*weights)[0], 8192, {}},
                                                                           Segment{(*weights)[1], gdn_width, {}},
                                                                           Segment{(*weights)[3], 64, (*weights)[2]}},
                                                                tokens,
                                                                hidden,
                                                                stride,
                                                                true,
                                                                Bf16ProjectionStorage::retained);
                    return tensor_.tiled_gdn_prefill(
                        fused, gdn_state(p), gdn_weights(p), tokens, stride, numerical_status());
                }
            }
            const auto qkv = short_input ? short_input->qkv[0] : project("attn_qkv.weight", 8192);
            const auto z = short_input ? short_input->z[0] : project("attn_gate.weight", gdn_width);
            const auto live = gdn_state(p);
            const auto history = live.convolution;
            const auto gates = tensor_.floats(tokens * 64);
            const bool bf16_gates = pipelined;
            std::optional<Id> old_history;
            if (window_width_) {
                constexpr uint64_t bytes = 8192 * 3 * sizeof(float);
                old_history = tensor_.resource("Verification convolution state", bytes);
                tensor_.copy(history, *old_history, bytes);
            }
            Id conv, qk;
            if (pipelined) {
                {
                    const auto alpha = short_input ? short_input->alpha[0] : project("ssm_alpha.weight", 32);
                    const auto beta = short_input ? short_input->beta[0] : project("ssm_beta.weight", 32);
                    conv = tensor_.gdn_prefill_prepare_bf16(
                        {qkv, z, alpha, beta}, live, gdn_weights(p), gates, 16, 32, tokens, numerical_status(), true);
                }
            } else {
                conv = tensor_.conv4_silu_f32(qkv, weight(p + "ssm_conv1d.weight"), history, tokens, 8192);
                qk = tensor_.l2_heads_f32(conv, tokens, 8192, 32, gdn_dim);
            }
            if (!bf16_gates && (tensor_.is_affine(weight(p + "ssm_alpha.weight")) ||
                                tensor_.is_affine(weight(p + "ssm_beta.weight")))) {
                const auto alpha = short_input ? short_input->alpha[0] : project("ssm_alpha.weight", 32);
                const auto beta = short_input ? short_input->beta[0] : project("ssm_beta.weight", 32);
                const auto bias = weight(p + "ssm_dt.bias"), decay = weight(p + "ssm_a");
                tensor_.gdn_gates_f32(alpha, beta, bias, decay, gates, numerical_status(), tokens, 32);
            } else if (!bf16_gates) {
                tensor_.gdn_gates_f32(weight(p + "ssm_alpha.weight"),
                                      weight(p + "ssm_beta.weight"),
                                      weight(p + "ssm_dt.bias"),
                                      weight(p + "ssm_a"),
                                      gates,
                                      numerical_status(),
                                      tokens,
                                      32,
                                      packed);
            }
            const auto memory = live.recurrent;
            const auto delta = tensor_.floats(tokens * gdn_width);
            if (window_width_) {
                const auto tentative = tensor_.floats(gdn_width * gdn_dim, "Tentative GDN state");
                tensor_.kernel("qwen4_gdn_verify_window",
                               {gdn_width / 4, 1, 1},
                               128,
                               {tensor_.read(qk),
                                tensor_.read(conv),
                                tensor_.read(gates),
                                tensor_.read(memory),
                                tensor_.write(tentative),
                                tensor_.write(delta),
                                numerical_status(),
                                tensor_.read(live.active_bank)},
                               {tensor_.arg(8, tokens)});
                window_gdn_.push_back(
                    {history, *old_history, qkv, qk, conv, gates, memory, tentative, live.active_bank});
            } else if (pipelined) {
                tensor_.gdn_prefill_scan_bf16(conv, gates, qkv, live, delta, tokens, numerical_status());
            } else {
                tensor_.kernel("qwen4_gdn_step_batch",
                               {gdn_width / 4, 1, 1},
                               128,
                               {tensor_.read(qk),
                                tensor_.read(conv),
                                tensor_.read(gates),
                                tensor_.update(memory),
                                tensor_.write(delta),
                                numerical_status(),
                                tensor_.read(live.active_bank)},
                               {tensor_.arg(7, tokens)});
            }
            const auto activated = output_bf16 ? bf16_rows(tokens, gdn_width) : tensor_.floats(tokens * gdn_width);
            const auto gain = weight(p + "ssm_norm.weight");
            if (output_bf16) {
                tensor_.gdn_output_gate_bf16(delta, z, gain, activated, tokens * 32, true);
            } else {
                tensor_.bf16_rms(delta,
                                 gain,
                                 activated,
                                 tokens * 32,
                                 gdn_dim,
                                 gdn_dim,
                                 0,
                                 false,
                                 z,
                                 1,
                                 output_bf16 ? DType::bf16 : DType::f32);
            }
            return activated;
        }

        Wide gdn_project_batch_output(const std::string& p, Id activated, uint32_t tokens) {
            const auto w = weight(p + "ssm_out.weight");
            {
                return separate_rows(project_packed(w, activated, hidden, gdn_width, tokens), tokens, hidden);
            }
        }

        Id gdn(const std::string& p, Id x,
               std::optional<MetalTensorGraphBuilder::AffineRegisterInput> register_input = {}) {
            if (const auto input = gdn_short_input(p, std::span(&x, 1), false, register_input)) {
                const auto gated = tensor_.gdn_decode_row({input->qkv[0], input->z[0], input->alpha[0], input->beta[0]},
                                                          gdn_state(p),
                                                          gdn_weights(p),
                                                          16,
                                                          32,
                                                          numerical_status(),
                                                          true,
                                                          true,
                                                          true,
                                                          true);
                const auto out = weight(p + "ssm_out.weight");
                if (use_short_register_decode(1) && tensor_.supports_tiled_q8_register(out, hidden, gdn_width)) {
                    return tensor_.tiled_q8_column(
                        device_, out, tensor_.pack_affine_bf16(tensor_.read(gated)), hidden, gdn_width, 1);
                }
                return project(p + "ssm_out.weight", gated, hidden, gdn_width);
            }
            const auto qkv = project(p + "attn_qkv.weight", x, 8192, hidden);
            const auto z = project(p + "attn_gate.weight", x, gdn_width, hidden);
            return project(p + "ssm_out.weight", gdn_activation(p, x, qkv, z), hidden, gdn_width);
        }

        Id rope(Id x, uint32_t width, uint32_t count) {
            const auto output = tensor_.floats(width * count);
            tensor_.rope_split(x, phases_, position_, output, count, width, 64);
            return output;
        }

        Id sparse_index_pending(const std::string& p) {
            // Only append at or beyond the committed cursor. Rejected rows are overwritten on reuse.
            const auto bytes = uint64_t{(capacity_ + 3) / 4} * 4 * 128 * sizeof(uint16_t);
            return state(p + "QSA index keys", bytes);
        }

        Id sparse_index_blocks(const std::string& p) {
            return state(p + "QSA index cache", uint64_t{(capacity_ + 3) / 4} * 128 * sizeof(uint16_t));
        }

        void commit_tiled_index(const QsaIndexWindow& index, Id count, std::optional<Id> path = {}) {
            tensor_.bf16_index_commit(index.projected,
                                      index.norm,
                                      *rope_inverse_frequencies_,
                                      index.position,
                                      {index.pending, index.blocks},
                                      count,
                                      path,
                                      index.pooled);
        }

        struct QsaIndexProjection {
            Id key;
            std::optional<Id> query;
        };

        QsaIndexProjection tiled_index_project(const std::string& p, Id input, uint32_t rows, bool with_query,
                                               std::optional<Id> packed = {}) {
            const auto kw = weight(p + "indexer.k_proj.weight");
            const auto qw = with_query ? std::optional(weight(p + "indexer.q_proj.weight")) : std::nullopt;
            if (!tensor_.supports_tiled_float_af8g64(kw, 128, hidden) ||
                (qw && !tensor_.supports_tiled_float_af8g64(*qw, 512, hidden))) {
                return {project_packed(kw, input, 128, hidden, rows, packed),
                        qw ? std::optional(project_packed(*qw, input, 512, hidden, rows, packed)) : std::nullopt};
            }
            if (!packed) {
                packed = tensor_.pack_affine_bf16(tensor_.read(input));
            }
            const auto key = tensor_.floats(uint64_t{rows} * 128);
            const auto query = qw ? std::optional(tensor_.floats(uint64_t{rows} * 512)) : std::nullopt;
            if (query) {
                tensor_.tiled_float_af8g64(
                    device_, *packed, std::array{std::pair{*qw, *query}, std::pair{kw, key}}, hidden, rows);
            } else {
                tensor_.tiled_float_af8g64(device_, *packed, std::array{std::pair{kw, key}}, hidden, rows);
            }
            return {key, query};
        }

        Id tiled_index_scores(const std::string& p, Id query, Id index, Id first, uint32_t rows,
                              std::optional<Id> tree = {}, std::optional<Id> branch_keys = {}) {
            const auto rotated = tensor_.bf16_index_queries(
                query, weight(p + "indexer.q_norm.weight"), *rope_inverse_frequencies_, first, rows, tree);
            return tensor_.tiled_index_scores(rotated, index, first, (capacity_ + 3) / 4, rows, tree, branch_keys);
        }

        Id append_sparse_index(const std::string& p, Id x, std::optional<Id> projected = {}) {
            const auto k = projected ? *projected : tiled_index_project(p, x, 1, false).key;
            const auto pending = sparse_index_pending(p), index = sparse_index_blocks(p);
            {
                constexpr uint32_t one = 1;
                const auto count = tensor_.local_constant("Single QSA index row", std::as_bytes(std::span(&one, 1)));
                commit_tiled_index({k, pending, index, position_, weight(p + "indexer.k_norm.weight")}, count);
                return index;
            }
        }

        void append_sparse_index_rows(const std::string& p, Id projected, Id first, uint32_t tokens) {
            const auto pending = sparse_index_pending(p), index = sparse_index_blocks(p);
            tensor_.bf16_index_append(projected,
                                      weight(p + "indexer.k_norm.weight"),
                                      *rope_inverse_frequencies_,
                                      first,
                                      {pending, index},
                                      tokens);
        }

        Id sparse_tokens(const std::string& p, Id x, bool implicit_dense = false) {
            const auto scores = [&] {
                {
                    const auto projected = tiled_index_project(p, x, 1, true);
                    const auto index = append_sparse_index(p, x, projected.key);
                    return tiled_index_scores(p, *projected.query, index, position_, 1);
                }
            }();
            const auto tokens = tensor_.resource(p + "QSA selected positions", (capacity_ + 1) * sizeof(uint32_t));
            tensor_.kernel("qwen4_index_select",
                           {1, 1, 1},
                           256,
                           {tensor_.read(scores), tensor_.read(position_), tensor_.write(tokens)},
                           {tensor_.arg(3, uint32_t(implicit_dense))});
            return tokens;
        }

        QsaCache qsa_cache(const std::string& p) {
            const bool int8 = kv_format_ == Qwen4KvFormat::int8;
            const auto bytes = uint64_t{capacity_} * kv_width * (int8 ? 1 : sizeof(uint16_t));
            QsaCache cache{state(p + "QSA key cache", bytes), state(p + "QSA value cache", bytes), {}};
            if (int8) {
                const auto scale_bytes = uint64_t{capacity_} * 2 * sizeof(float);
                cache.scales = MetalTensorGraphBuilder::Int8KvScales{state(p + "QSA key scales", scale_bytes),
                                                                     state(p + "QSA value scales", scale_bytes)};
            }
            return cache;
        }

        QsaCache append_qsa_cache(const std::string& p, Id k, Id v, Id first, uint32_t tokens) {
            const auto cache = qsa_cache(p);
            if (cache.scales) {
                tensor_.append_int8_kv(k,
                                       v,
                                       first,
                                       cache.keys,
                                       cache.values,
                                       *cache.scales,
                                       numerical_status(),
                                       tokens,
                                       2,
                                       256,
                                       capacity_,
                                       true);
            } else {
                tensor_.append_bf16_kv(
                    k, v, first, cache.keys, cache.values, numerical_status(), tokens, kv_width, capacity_);
            }
            return cache;
        }

        QsaCache append_kv(const std::string& p, Id k, Id v) {
            const auto name = p + "attn_k_norm.weight";
            const auto rk = tensor_.rms_rope_bf16_256(k, weight(name), phases_, position_, 2, 256, 64, 1, true);
            return append_qsa_cache(p, rk, v, position_, 1);
        }

        bool sparse_history() const {
            // Sparse selection starts when the 513th four-token block is complete.
            return capacity_ > qsa_dense_limit;
        }

        Id qsa_query(const std::string& p, Id qg) {
            const auto gain = p + "attn_q_norm.weight";
            {
                return tensor_.rms_rope_bf16_256(qg, weight(gain), phases_, position_, heads, 512, 64, 1, true);
            }
        }

        Id qsa_attention(const std::string& p, Id x, Id qg, Id q, const QsaCache& cache) {
            const auto result = tensor_.floats(4096);
            {
                const bool indexed = sparse_history();
                const auto history = indexed ? sparse_tokens(p, x, true) : position_;
                const std::array rows{MetalTensorGraphBuilder::VectorGqaRow{q, history, result, qg}};
                tensor_.vector_gqa(cache.keys,
                                   cache.values,
                                   rows,
                                   heads,
                                   2,
                                   256,
                                   capacity_,
                                   indexed,
                                   true,
                                   cache.scales,
                                   cache.scales ? DType::f16 : DType::bf16,
                                   qsa_pages_,
                                   true,
                                   !cache.scales);
                return result;
            }
        }

        Id qsa_activation(const std::string& p, Id x, Id qg, Id k, Id v) {
            const auto q = qsa_query(p, qg);
            const auto cache = append_kv(p, k, v);
            return qsa_attention(p, x, qg, q, cache);
        }

        template <class SelectPosition>
        void qsa_vector_window(const std::string& p, std::span<const Id> x, std::span<const Id> qg,
                               std::span<const Id> k, std::span<const Id> v, std::span<Id> output,
                               SelectPosition select, bool dense_history = false) {
            std::array<MetalTensorGraphBuilder::VectorGqaRow, 4> rows;
            QsaCache cache{};
            const bool sparse_cache = sparse_history();
            const bool indexed = sparse_cache;
            if (kv_format_ == Qwen4KvFormat::bf16 && window_width_ && (dense_history || !sparse_cache)) {
                const auto tokens = static_cast<uint32_t>(x.size());
                select(0);
                const auto first = position_;
                const auto k_norm = weight(p + "attn_k_norm.weight");
                const auto q_norm = weight(p + "attn_q_norm.weight");
                const auto query = tensor_.rms_rope_bf16_256(
                    tensor_.pack_rows(qg, 8192), q_norm, phases_, first, heads, 512, 64, tokens, true);
                const auto k_rotated = tensor_.rms_rope_bf16_256(
                    tensor_.pack_rows(k, kv_width), k_norm, phases_, first, 2, 256, 64, tokens, true);
                const MetalTensorGraphBuilder::Bf16KvTail tail{
                    tensor_.pack_affine_bf16(tensor_.read(k_rotated)),
                    tensor_.pack_affine_bf16(tensor_.read(tensor_.pack_rows(v, kv_width))),
                    first,
                    tokens};
                cache = qsa_cache(p);
                window_qsa_kv_.push_back({tail, cache});
                if (sparse_cache) {
                    const auto projected = tiled_index_project(p, tensor_.pack_rows(x, hidden), tokens, false);
                    window_qsa_indices_.push_back({projected.key,
                                                   sparse_index_pending(p),
                                                   sparse_index_blocks(p),
                                                   first,
                                                   weight(p + "indexer.k_norm.weight")});
                }
                const auto queries = separate_rows(query, tokens, 4096);
                for (uint32_t i = 0; i < tokens; ++i) {
                    select(i);
                    output[i] = tensor_.floats(4096);
                    rows[i] = {queries[i], position_, output[i], qg[i]};
                }
                tensor_.vector_gqa(cache.keys,
                                   cache.values,
                                   std::span(rows).first(tokens),
                                   heads,
                                   2,
                                   256,
                                   capacity_,
                                   false,
                                   true,
                                   {},
                                   DType::bf16,
                                   qsa_pages_,
                                   true,
                                   true,
                                   tail);
                return;
            }

            for (size_t i = 0; i < x.size(); ++i) {
                select(i);
                const auto query = qsa_query(p, qg[i]);
                cache = append_kv(p, k[i], v[i]);
                const auto history = indexed ? sparse_tokens(p, x[i], true) : position_;
                output[i] = tensor_.floats(4096);
                rows[i] = {query, history, output[i], qg[i]};
            }
            // Each row still masks out later keys after the whole window has appended its KV.
            tensor_.vector_gqa(cache.keys,
                               cache.values,
                               std::span(rows).first(x.size()),
                               heads,
                               2,
                               256,
                               capacity_,
                               indexed,
                               true,
                               cache.scales,
                               cache.scales ? DType::f16 : DType::bf16,
                               qsa_pages_,
                               true,
                               !cache.scales);
        }

        std::optional<Id>
        qsa_paged_short(const std::string& p, std::span<const Id> x, Id first, bool dense,
                        std::optional<MetalTensorGraphBuilder::AffineRegisterInput> register_input,
                        std::span<const Id> positions = {}, std::optional<Id> packed_input = {},
                        std::optional<Id> tree = {}, bool bf16_output = false, std::optional<Id> bf16_input = {}) {
            const auto tokens =
                packed_input ? static_cast<uint32_t>(positions.size()) : static_cast<uint32_t>(x.size());
            if (!use_short_register_decode(tokens) || !qsa_pages_ || (tokens > 1 && !tree)) {
                return {};
            }
            const auto q = weight(p + "attn_q.weight"), k = weight(p + "attn_k.weight");
            const auto v = weight(p + "attn_v.weight"), out = weight(p + "attn_output.weight");
            if (!tensor_.supports_tiled_q8_register(q, 8192, hidden) ||
                !tensor_.supports_tiled_q8_register(k, kv_width, hidden) ||
                !tensor_.supports_tiled_q8_register(v, kv_width, hidden) ||
                !tensor_.supports_tiled_q8_register(out, hidden, 4096)) {
                return {};
            }
            using Segment = MetalTensorGraphBuilder::AffineProjectionSegment;
            const std::array segments{Segment{q, 8192, {}}, Segment{k, kv_width, {}}, Segment{v, kv_width, {}}};
            const auto packed_bf16 = [&] {
                if (bf16_input) {
                    return *bf16_input;
                }
                const auto input = packed_input ? *packed_input : tensor_.pack_rows(x, hidden);
                return tensor_.pack_affine_bf16(tensor_.read(input));
            };
            const auto packed =
                tree || tokens <= GGUF_COLUMN_ROWS
                    ? tensor_.tiled_q8_columns(
                          device_, packed_bf16(), segments, tokens, hidden, 8192 + 2 * kv_width, true)
                    : tensor_.tiled_q8_register(
                          device_,
                          register_input ? *register_input : tensor_.tiled_q8_prepare(packed_bf16(), tokens, hidden),
                          segments,
                          policy().tiled_apple9_register_splits(8192 + 2 * kv_width, hidden));
            const auto cache = qsa_cache(p);
            auto prepared = tensor_.tiled_qsa_prepare(packed,
                                                      weight(p + "attn_q_norm.weight"),
                                                      weight(p + "attn_k_norm.weight"),
                                                      *rope_inverse_frequencies_,
                                                      first,
                                                      tokens,
                                                      capacity_,
                                                      tree,
                                                      !cache.scales && (!window_width_ || tree)
                                                          ? std::optional(std::array{cache.keys, cache.values})
                                                          : std::nullopt);
            const auto tentative = prepared.tail;
            if (cache.scales) {
                // As with BF16 tree slots, tentative writes are beyond the committed
                // cursor. Attention reads raw cache codes; accepted rows are compacted
                // from the original BF16 tail after selection, without aliasing sources.
                tensor_.commit_int8_kv_bf16(
                    tentative, cache.keys, cache.values, *cache.scales, numerical_status(), 256, 2, capacity_);
                prepared.cache_slots = true;
            }
            std::optional<Id> masks, tail_mask;
            const uint32_t blocks = (capacity_ + qsa_page_rows - 1) / qsa_page_rows, words = (blocks + 31) / 32;
            if (tree) {
                std::optional<Id> scores;
                if (sparse_history()) {
                    const auto input = packed_input ? *packed_input : tensor_.pack_rows(x, hidden);
                    const auto projected = [&] {
                        // Dense attention only needs the index key for future windows.
                        if (dense && bf16_input) {
                            const auto kw = weight(p + "indexer.k_proj.weight");
                            if (tensor_.supports_tiled_float_af8g64(kw, 128, hidden)) {
                                const auto key = tensor_.floats(uint64_t{tokens} * 128);
                                deferred_index_keys_.push_back({*bf16_input, kw, key});
                                return QsaIndexProjection{key, {}};
                            }
                        }
                        return tiled_index_project(p, input, tokens, !dense, bf16_input);
                    }();
                    window_qsa_indices_.push_back({projected.key,
                                                   sparse_index_pending(p),
                                                   sparse_index_blocks(p),
                                                   first,
                                                   weight(p + "indexer.k_norm.weight")});
                    if (!dense) {
                        auto& index = window_qsa_indices_.back();
                        const auto pooled = tensor_.bf16_index_pool_tree(
                            projected.key, index.pending, index.norm, *rope_inverse_frequencies_, first, *tree, tokens);
                        index.pooled = pooled;
                        scores = tiled_index_scores(p, *projected.query, index.blocks, first, tokens, tree, pooled);
                    }
                }
                if (scores) {
                    masks = tensor_.resource("Tree QSA block masks", uint64_t{tokens} * words * 4);
                    tail_mask = tensor_.resource("Tree QSA attended ancestors", uint64_t{tokens} * 4);
                    tensor_.kernel("qwen4_index_select_tree_masks",
                                   {tokens, 1, 1},
                                   256,
                                   {tensor_.read(*scores),
                                    tensor_.read(first),
                                    tensor_.write(*masks),
                                    tensor_.read(*tree),
                                    tensor_.write(*tail_mask)},
                                   {tensor_.arg(5, std::array{blocks, words})});
                }
            } else if (sparse_history()) {
                require(tokens == 1 && !packed_input, ErrorCode::invalid_argument, "Paged QSA single-row shape");
                const auto projected = tiled_index_project(p, x.front(), 1, true);
                const auto index = append_sparse_index(p, x.front(), projected.key);
                const auto scores = tiled_index_scores(p, *projected.query, index, first, 1);
                masks = tensor_.resource("Short QSA block masks", uint64_t{words} * 4);
                tensor_.kernel("qwen4_index_select_prefill",
                               {1, 1, 1},
                               256,
                               {tensor_.read(scores), tensor_.read(first), tensor_.write(*masks)},
                               {tensor_.arg(3, std::array{blocks, words})});
            }
            const auto active = tensor_.tiled_qsa_attention(packed,
                                                            prepared,
                                                            cache.keys,
                                                            cache.values,
                                                            *qsa_pages_,
                                                            capacity_,
                                                            masks,
                                                            tree,
                                                            tail_mask,
                                                            cache.scales);
            const auto output =
                tree || tokens <= GGUF_COLUMN_ROWS
                    ? tensor_.tiled_q8_columns(
                          device_, *active.bf16, std::array{Segment{out, hidden, {}}}, tokens, gdn_width, hidden, true)
                    : tensor_.tiled_q8_register(device_,
                                                active.table,
                                                std::array{Segment{out, hidden, {}}},
                                                policy().tiled_apple9_register_splits(hidden, gdn_width));
            if (window_width_) {
                auto& kv = window_qsa_kv_.emplace_back(tentative, cache, prepared.cache_slots);
                if (tokens == 8 && tree && masks && prepared.cache_slots && !cache.scales) {
                    const auto& index = window_qsa_indices_.back();
                    kv.pooled_index.emplace(index.projected, *index.pooled, index.pending, index.blocks);
                    window_qsa_indices_.pop_back();
                }
            }
            return bf16_output ? output : tensor_.widen_tiled_q8_rows(output, tokens, hidden);
        }

        Id qsa(const std::string& p, Id x,
               std::optional<MetalTensorGraphBuilder::AffineRegisterInput> register_input = {}) {
            if (const auto output = qsa_paged_short(p, std::span(&x, 1), position_, false, register_input)) {
                return *output;
            }
            const auto qg = project(p + "attn_q.weight", x, 8192, hidden);
            const auto k = project(p + "attn_k.weight", x, kv_width, hidden);
            const auto v = project(p + "attn_v.weight", x, kv_width, hidden);
            return project(p + "attn_output.weight", qsa_activation(p, x, qg, k, v), hidden, 4096);
        }

        void append_prefill_qsa_index(const std::string& p, Id packed, Id first, uint32_t tokens,
                                      std::optional<Id> packed_bf16 = {}) {
            if (sparse_history()) {
                // Keep the index complete for later requests that cross the dense-to-sparse boundary.
                const auto w = weight(p + "indexer.k_proj.weight");
                if (tensor_.supports_tiled_float_af8g64(w, 128, hidden)) {
                    const auto projected = tiled_index_project(p, packed, tokens, false, packed_bf16);
                    append_sparse_index_rows(p, projected.key, first, tokens);
                    return;
                }
                const auto projected = tensor_.floats(uint64_t{tokens} * 128);
                if (tensor_.supports_short_affine_q8(w, 128, hidden)) {
                    tensor_.short_affine_q8_packed(w, packed, projected, numerical_status(), 128, hidden, tokens);
                } else if (tensor_.is_affine(w)) {
                    tensor_.affine_project_rows(w, packed, projected, numerical_status(), 128, hidden, tokens);
                } else {
                    for (uint32_t i = 0; i < tokens; ++i) {
                        tensor_.project(w,
                                        tensor_.read(packed, uint64_t{i} * hidden * 4, hidden * 4),
                                        tensor_.write(projected, uint64_t{i} * 128 * 4, 128 * 4),
                                        numerical_status(),
                                        128,
                                        hidden);
                    }
                }
                append_sparse_index_rows(p, projected, first, tokens);
            }
        }

        Id qsa_dense_packed(const std::string& p, Id packed, const PrefillPlan& prefill,
                            std::optional<Id> input_bf16 = {}) {
            constexpr uint32_t width = 256, kv_heads = kv_width / width;
            const auto tokens = static_cast<uint32_t>(prefill.positions.size());
            if (!input_bf16) {
                input_bf16 = tensor_.pack_affine_bf16(tensor_.read(packed));
            }
            const auto project = [&](const std::string& suffix, uint32_t rows) {
                return project_packed(weight(p + suffix), packed, rows, hidden, tokens, input_bf16);
            };
            const auto first = prefill.positions.front();
            {
                using Segment = MetalTensorGraphBuilder::AffineProjectionSegment;
                const std::array segments{Segment{weight(p + "attn_q.weight"), 8192, {}},
                                          Segment{weight(p + "attn_k.weight"), kv_width, {}},
                                          Segment{weight(p + "attn_v.weight"), kv_width, {}}};
                const auto out = weight(p + "attn_output.weight");
                if (std::ranges::all_of(
                        segments,
                        [&](const auto& w) { return tensor_.supports_tiled_q8_register(w.weight, w.rows, hidden); }) &&
                    tensor_.supports_tiled_q8_register(out, hidden, gdn_width)) {
                    const auto qkv = tiled_prefill_project_q8(*input_bf16,
                                                              segments,
                                                              tokens,
                                                              hidden,
                                                              8192 + 2 * kv_width,
                                                              true,
                                                              Bf16ProjectionStorage::retained);
                    const auto cache = qsa_cache(p);
                    std::optional<Id> masks;
                    if (prefill.sparse_qsa) {
                        const auto index = tiled_index_project(p, packed, tokens, true, input_bf16);
                        append_sparse_index_rows(p, index.key, first, tokens);
                        const auto blocks = (capacity_ + qsa_page_rows - 1) / qsa_page_rows;
                        const auto scores = tiled_index_scores(p, *index.query, sparse_index_blocks(p), first, tokens);
                        const auto words = (blocks + 31) / 32;
                        masks =
                            tensor_.resource("Prefill QSA block masks", uint64_t{tokens} * words * sizeof(uint32_t));
                        tensor_.kernel("qwen4_index_select_prefill",
                                       {tokens, 1, 1},
                                       256,
                                       {tensor_.read(scores), tensor_.read(first), tensor_.write(*masks)},
                                       {tensor_.arg(3, std::array{blocks, words})});
                    } else {
                        append_prefill_qsa_index(p, packed, first, tokens, input_bf16);
                    }
                    const auto gated =
                        tensor_.tiled_qsa_prefill(qkv,
                                                  weight(p + "attn_q_norm.weight"),
                                                  weight(p + "attn_k_norm.weight"),
                                                  *rope_inverse_frequencies_,
                                                  first,
                                                  cache.keys,
                                                  cache.values,
                                                  *qsa_pages_,
                                                  tokens,
                                                  capacity_,
                                                  masks,
                                                  cache.scales,
                                                  cache.scales ? std::optional(numerical_status()) : std::nullopt);
                    return tiled_prefill_project_q8(
                        gated, std::array{Segment{out, hidden, {}}}, tokens, gdn_width, hidden, false);
                }
            }
            const auto qg = project("attn_q.weight", 8192);
            const auto k = project("attn_k.weight", kv_width);
            const auto v = project("attn_v.weight", kv_width);
            const auto rotate = [&](Id input, const std::string& gain, uint32_t count, uint32_t stride) {
                {
                    return tensor_.rms_rope_bf16_256(
                        input, weight(p + gain), phases_, first, count, stride, 64, tokens, true);
                }
            };
            const auto q = rotate(qg, "attn_q_norm.weight", heads, 2 * width);
            const auto rk = rotate(k, "attn_k_norm.weight", kv_heads, width);
            const auto cache = append_qsa_cache(p, rk, v, first, tokens);
            const auto history = std::min(capacity_, prefill.tiled_qsa ? ordered_sdpa_capacity : qsa_dense_limit);
            const auto storage = cache.scales ? DType::f16 : DType::bf16;
            append_prefill_qsa_index(p, packed, first, tokens, input_bf16);
            const auto attended = tensor_.floats(uint64_t{tokens} * gdn_width);
            if (prefill.tiled_qsa) {
                tensor_.causal_sdpa(
                    q,
                    cache.keys,
                    cache.values,
                    first,
                    attended,
                    numerical_status(),
                    {tokens, heads, kv_heads, width, std::min(capacity_, ordered_sdpa_capacity), 1.f / 16},
                    CausalSdpaMath::ordered_bf16_probabilities,
                    cache.scales,
                    storage);
            } else {
                const auto [keys, values] =
                    cache.scales ? tensor_.unpack_int8_kv(
                                       cache.keys, cache.values, *cache.scales, first, tokens, kv_heads, width, history)
                                 : std::pair{cache.keys, cache.values};
                tensor_.causal_gqa(q,
                                   keys,
                                   values,
                                   first,
                                   attended,
                                   numerical_status(),
                                   tokens,
                                   heads,
                                   kv_heads,
                                   width,
                                   history,
                                   storage);
            }
            const auto w = weight(p + "attn_output.weight");
            const bool bf16 = tensor_.supports_affine_q8_wide_bf16(w, tokens);
            const auto gated = bf16 ? bf16_rows(tokens, gdn_width) : tensor_.floats(uint64_t{tokens} * gdn_width);
            tensor_.sigmoid_gate(attended,
                                 qg,
                                 gated,
                                 tokens * heads,
                                 width,
                                 2 * width,
                                 width,
                                 bf16 ? DType::bf16 : DType::f32,
                                 true,
                                 true);
            if (bf16) {
                using Segment = MetalTensorGraphBuilder::AffineProjectionSegment;
                return tensor_.tiled_prefill_q8(
                    device_, gated, std::array{Segment{w, hidden, {}}}, gdn_width, tokens, numerical_status());
            }
            return project_packed(w, gated, hidden, gdn_width, tokens);
        }

        Id swiglu(graph::Binding gate, graph::Binding up, uint32_t rows, uint32_t stride) {
            const auto result = tensor_.floats(rows * expert_width);
            tensor_.swiglu(gate, up, result, rows, expert_width, stride);
            return result;
        }

        struct ExpertRoute {
            Id ids, weights;
        };

        ExpertRoute route_experts(const std::string& p, const Mixed& mixed) {
            const auto input = mixed.bf16_activations ? mixed.input : tensor_.round_bf16(mixed.input);
            const auto logits = project(p + "ffn_gate_inp.weight", input, experts, hidden);
            const auto ids = tensor_.resource("Selected experts", routed * sizeof(uint32_t));
            const auto weights = tensor_.floats(routed);
            tensor_.normalized_topk(logits, ids, weights, experts, routed, 1, TopKMath::bf16_probabilities);
            return {ids, weights};
        }

        bool mtp_affine_moe(const std::string& p, Id residual, const Mixed& mixed) {
            if (!affine_experts(p)) {
                return false;
            }
            using ExpertWeights = MetalTensorGraphBuilder::AffineExpertWeights;
            const ExpertWeights routed_weights{weight(p + "ffn_gate_exps.weight"),
                                               weight(p + "ffn_up_exps.weight"),
                                               weight(p + "ffn_down_exps.weight")};
            const ExpertWeights shared{weight(p + "ffn_gate_shexp.weight"),
                                       weight(p + "ffn_up_shexp.weight"),
                                       weight(p + "ffn_down_shexp.weight")};
            const auto gate = weight(p + "ffn_gate_inp_shexp.weight");
            if (!tensor_.supports_affine_window_moe(routed_weights, shared, gate)) {
                return false;
            }
            const auto route = route_experts(p, mixed);
            const MetalTensorGraphBuilder::AffineWindowInputs row{mixed.input, route.ids, route.weights};
            const MetalTensorGraphBuilder::AffineWindowResidual output{*mixed.inject, residual};
            tensor_.affine_window_moe(routed_weights,
                                      shared,
                                      gate,
                                      std::span(&row, 1),
                                      numerical_status(),
                                      hidden,
                                      expert_width,
                                      routed,
                                      experts,
                                      mixed.bf16_activations,
                                      std::span(&output, 1));
            return true;
        }

        void moe_grouped_affine(const std::string& p, Id residual, const PackedMix& mixed, uint32_t tokens,
                                std::optional<Id> deferred = {}) {
            const auto input = mixed.bf16 ? *mixed.bf16 : tensor_.pack_affine_bf16(tensor_.read(mixed.input));
            const auto scores = tensor_.bf16_project_f32_eight_parts(
                weight(p + "ffn_gate_inp.weight"), input, numerical_status(), experts, hidden, tokens);
            const auto ids = tensor_.resource("Batched expert IDs", uint64_t{tokens} * routed * sizeof(uint32_t));
            const auto probabilities = tensor_.floats(uint64_t{tokens} * routed);
            const auto shared_gate = tensor_.topk_selected_softmax_gate_fp32(device_,
                                                                             scores,
                                                                             input,
                                                                             weight(p + "ffn_gate_inp_shexp.weight"),
                                                                             ids,
                                                                             probabilities,
                                                                             experts,
                                                                             routed,
                                                                             hidden,
                                                                             tokens);
            const std::array routed_weights{weight(p + "ffn_gate_exps.weight"),
                                            weight(p + "ffn_up_exps.weight"),
                                            weight(p + "ffn_down_exps.weight")};
            const std::array shared_weights{weight(p + "ffn_gate_shexp.weight"),
                                            weight(p + "ffn_up_shexp.weight"),
                                            weight(p + "ffn_down_shexp.weight")};
            const auto formats = tensor_.tiled_routed_expert_formats(routed_weights);
            if (auto* slots = std::getenv("KS_WORKER_EXPERT_SLOTS")) {
                tensor_.stream_experts(std::stoul(p.substr(4)), ids, routed_weights, std::stoul(slots));
            }
            const bool q8_experts = std::ranges::find(formats, GGUF_FMT_AF8G64) != formats.end();
            if ((batched_verification() && tokens <= Qwen4GraphBackend::max_tree_rows) || tokens <= 4 ||
                (device_.apple_gpu_family() == 9 && tokens <= 8)) {
                tensor_.short_affine_experts(device_,
                                             routed_weights,
                                             shared_weights,
                                             input,
                                             ids,
                                             probabilities,
                                             shared_gate,
                                             residual,
                                             mixed.inject,
                                             numerical_status(),
                                             tokens,
                                             routed,
                                             experts,
                                             hidden,
                                             expert_width,
                                             deferred,
                                             batched_verification());
                return;
            }
            const auto gate = routed_weights[0], up = routed_weights[1];
            const bool apple9 = device_.apple_gpu_family() == 9;
            const uint32_t tile_rows = apple9 || q8_experts ? (uint64_t{tokens} * routed <= experts ? 8u : 32u)
                                                            : std::min(32u, sorted_expert_tile_rows(gate, up, tokens));
            const auto groups = tensor_.group_expert_routes(ids,
                                                            tokens,
                                                            routed,
                                                            experts,
                                                            numerical_status(),
                                                            AffineMath::bf16_simd_mma,
                                                            true,
                                                            tile_rows,
                                                            (expert_width / 32 << 16) | (hidden / 64));
            const auto down = tensor_.tiled_prefill_experts(
                device_, routed_weights, shared_weights, input, groups, hidden, expert_width, true);
            tensor_.add_sorted_experts_bf16(down[0],
                                            *groups.inverse,
                                            probabilities,
                                            down[1],
                                            shared_gate,
                                            residual,
                                            mixed.inject,
                                            hidden,
                                            routed,
                                            4,
                                            tokens,
                                            numerical_status(),
                                            true,
                                            uint64_t{tokens} * routed * hidden * sizeof(uint16_t));
        }

        void moe_grouped_affine(const std::string& p, std::span<const Id> residuals, std::span<const Mixed> mixed) {
            const auto tokens = static_cast<uint32_t>(residuals.size());
            Wide inputs(tokens), injections(tokens);
            for (uint32_t i = 0; i < tokens; ++i) {
                inputs[i] = mixed[i].input;
                injections[i] = *mixed[i].inject;
            }
            const auto packed = tensor_.pack_rows(residuals, residual_width);
            moe_grouped_affine(
                p, packed, {tensor_.pack_rows(inputs, hidden), tensor_.pack_rows(injections, 4), std::nullopt}, tokens);
            tensor_.unpack_rows(packed, residuals, residual_width);
        }

        void moe(const std::string& p, Id residual, const Mixed& mixed) {
            if (p != std::format("blk.{}.", layers)) {
                moe_grouped_affine(p, residual, {mixed.input, *mixed.inject, std::nullopt}, 1);
                return;
            }
            if (mtp_affine_moe(p, residual, mixed)) {
                return;
            }
            const auto x = mixed.input;
            const auto [ids, weights] = route_experts(p, mixed);
            Id active;
            if (model_.qwen_text_views.contains(p + "ffn_gate_up_exps.weight")) {
                const auto both = tensor_.floats(routed * 2 * expert_width);
                tensor_.project_experts(weight(p + "ffn_gate_up_exps.weight"),
                                        x,
                                        both,
                                        ids,
                                        numerical_status(),
                                        {2 * expert_width, hidden, 1, routed, experts, false});
                active = swiglu(
                    tensor_.read(both), tensor_.read(both, expert_width * sizeof(float)), routed, 2 * expert_width);
            } else {
                const auto g = weight(p + "ffn_gate_exps.weight"), u = weight(p + "ffn_up_exps.weight");
                if (fast_verification_ && tensor_.supports_affine_swiglu(g, u)) {
                    const auto groups = tensor_.group_expert_routes(ids, 1, routed, experts, numerical_status());
                    active = tensor_.affine_swiglu(g, u, x, numerical_status(), expert_width, hidden, 1, &groups);
                } else {
                    const auto gate = tensor_.floats(routed * expert_width), up = tensor_.floats(routed * expert_width);
                    const Bf16ProjectionShape shape{expert_width, hidden, 1, routed, experts, false};
                    tensor_.project_experts(g, x, gate, ids, numerical_status(), shape);
                    tensor_.project_experts(u, x, up, ids, numerical_status(), shape);
                    active = swiglu(tensor_.read(gate), tensor_.read(up), routed, expert_width);
                }
            }
            const auto selected = tensor_.floats(routed * hidden);
            tensor_.project_experts(weight(p + "ffn_down_exps.weight"),
                                    active,
                                    selected,
                                    ids,
                                    numerical_status(),
                                    {hidden, expert_width, 1, routed, experts, true});
            Id shared_hidden;
            const auto shared_g = weight(p + "ffn_gate_shexp.weight"), shared_u = weight(p + "ffn_up_shexp.weight");
            if (fast_verification_ && tensor_.supports_affine_swiglu(shared_g, shared_u)) {
                shared_hidden =
                    tensor_.affine_swiglu(shared_g, shared_u, x, numerical_status(), expert_width, hidden, 1);
            } else if (tensor_.is_affine(shared_g) || tensor_.is_affine(shared_u)) {
                const auto gate = project(p + "ffn_gate_shexp.weight", x, expert_width, hidden);
                const auto up = project(p + "ffn_up_shexp.weight", x, expert_width, hidden);
                shared_hidden = swiglu(tensor_.read(gate), tensor_.read(up), 1, expert_width);
            } else {
                shared_hidden = tensor_.floats(expert_width);
                tensor_.bf16_project_swiglu2048(shared_g, shared_u, x, shared_hidden, numerical_status());
            }
            const auto shared = project(p + "ffn_down_shexp.weight", shared_hidden, hidden, expert_width);
            const auto gate = project(p + "ffn_gate_inp_shexp.weight", x, 1, hidden);
            tensor_.moe_stream_residual_f32(selected,
                                            weights,
                                            shared,
                                            gate,
                                            *mixed.inject,
                                            residual,
                                            numerical_status(),
                                            hidden,
                                            routed,
                                            residual_width / hidden);
        }

        bool affine_experts(const std::string& p) const {
            for (const auto suffix : {"ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight"}) {
                const auto found = model_.qwen_text_views.find(p + suffix);
                if (found == model_.qwen_text_views.end() || !found->second.affine) {
                    return false;
                }
            }
            return true;
        }

        uint32_t sorted_expert_tile_rows(Id gate, Id up, uint32_t tokens) const {
            return tensor_.supports_affine_swiglu(gate, up)
                       ? tensor_.affine_expert_tile_rows(tokens, routed, experts, device_.max_adaptive_expert_rows())
                       : 0;
        }

        void moe_wide(const std::string& p, const Wide& residuals, const std::vector<Mixed>& mixed) {
            if (window_width_ > 4) {
                for (size_t row = 0; row < residuals.size(); ++row) {
                    moe(p, residuals[row], mixed[row]);
                }
            } else {
                moe_grouped_affine(p, residuals, mixed);
            }
        }

        Id inject_norm(const std::string& p, Id residual, Id branch, Id gate) {
            return tensor_.stream_inject_norm_f32(residual,
                                                  branch,
                                                  gate,
                                                  weight(p + "hc_ffn_norm.weight"),
                                                  numerical_status(),
                                                  1,
                                                  residual_width / hidden,
                                                  hidden);
        }

        void finish_layer(const std::string& p, Id residual, Id branch, Id gate) {
            if (auto fused = fused_mix(
                    p + "hc_ffn", std::span(&residual, 1), true, std::span(&branch, 1), std::span(&gate, 1))) {
                moe(p, residual, fused->front());
                return;
            }
            const auto normalized = inject_norm(p, residual, branch, gate);
            moe(p, residual, mix_normalized(p + "hc_ffn", normalized, true));
        }

        void layer(uint32_t index, Id residual, bool sparse) {
            const auto p = std::format("blk.{}.", index);
            if (use_short_register_decode(1) && index < layers) {
                if (index == 1) {
                    ple(p, residual);
                }
                const auto attn = verification_mix(p + "hc_attn", residual, 1, true, true);
                capture_dflash(index, attn.input, 1);
                const Id branch =
                    sparse ? qsa(p, attn.input, attn.register_input) : gdn(p, attn.input, attn.register_input);
                const auto ffn = verification_mix(
                    p + "hc_ffn", residual, 1, true, false, std::array{branch, attn.inject}, false, true);
                moe_grouped_affine(p, residual, ffn, 1);
                return;
            }
            if (index == 1) {
                ple(p, residual);
            }
            const auto attention = mix(p + "hc_attn", residual, true, !sparse || use_short_register_decode(1));
            capture_dflash(index, attention.input, 1);
            const auto branch = sparse ? qsa(p, attention.input, attention.register_input)
                                       : gdn(p, attention.input, attention.register_input);
            finish_layer(p, residual, branch, *attention.inject);
        }

        void two_position_layer(uint32_t index, std::array<Id, 2> residuals, bool rollback) {
            const auto p = std::format("blk.{}.", index);
            const auto position = position_, ngram = ple_input_;
            const auto lane = [&](size_t i) {
                position_ = i ? second_position_ : position;
                ple_input_ = i ? second_ple_ : ngram;
                checkpoint_ = rollback && i == 1;
            };
            // Use the same one-row HC, QSA and grouped MoE as greedy decode.
            // The recurrent state still needs the two-row transactional GDN commit.
            const auto gdn_weights_pair = index % 4 == 3 ? std::nullopt : gdn_short_weights(p);
            if (rollback && use_short_register_decode(1) && affine_model_ &&
                (index % 4 == 3 || (gdn_weights_pair && supports_tiled_gdn_projection(*gdn_weights_pair)))) {
                std::array<Id, 2> inputs, branches, injections;
                for (size_t i = 0; i < 2; ++i) {
                    lane(i);
                    if (index == 1) {
                        ple(p, residuals[i]);
                    }
                    auto attn = verification_mix(p + "hc_attn", residuals[i], 1, true, true);
                    inputs[i] = attn.input;
                    injections[i] = attn.inject;
                    if (index % 4 == 3) {
                        branches[i] = qsa(p, inputs[i], attn.register_input);
                    }
                }
                lane(0);
                if (gdn_weights_pair) {
                    auto projected = tiled_gdn_projection(*gdn_weights_pair, inputs, {});
                    auto [out, pending] = tensor_.gdn_verify_packed(
                        projected, gdn_state(p), gdn_weights(p), 2, 16, 32, numerical_status(), true, true, {}, true);
                    pending_gdn_.push_back(pending);
                    auto rows = gdn_project_batch_output(p, out, 2);
                    std::ranges::copy(rows, branches.begin());
                }
                for (size_t i = 0; i < 2; ++i) {
                    auto ffn = verification_mix(p + "hc_ffn",
                                                residuals[i],
                                                1,
                                                true,
                                                false,
                                                std::array{branches[i], injections[i]},
                                                false,
                                                true);
                    moe_grouped_affine(p, residuals[i], ffn, 1);
                }
                return;
            }
            if (index == 1) {
                for (size_t i = 0; i < 2; ++i) {
                    lane(i);
                    ple(p, residuals[i]);
                }
            }
            lane(0);
            const auto attention = mix_pair(p + "hc_attn", residuals);
            const std::array inputs{attention[0].input, attention[1].input};
            capture_dflash(index, inputs);
            std::array<Id, 2> branches;
            if (index % 4 == 3) {
                const auto q = project_pair(p + "attn_q.weight", inputs, 8192, hidden);
                const auto k = project_pair(p + "attn_k.weight", inputs, kv_width, hidden);
                const auto v = project_pair(p + "attn_v.weight", inputs, kv_width, hidden);
                if (fast_verification_) {
                    qsa_vector_window(p, inputs, q, k, v, branches, lane);
                } else {
                    for (size_t i = 0; i < 2; ++i) {
                        lane(i);
                        branches[i] = qsa_activation(p, inputs[i], q[i], k[i], v[i]);
                    }
                }
                branches = project_pair(p + "attn_output.weight", branches, hidden, 4096);
            } else {
                const bool affine = affine_model_;
                const auto short_weights = rollback && affine ? gdn_short_weights(p) : std::nullopt;
                if (short_weights && use_short_register_decode(1) && supports_tiled_gdn_projection(*short_weights)) {
                    lane(0);
                    const auto projected = tiled_gdn_projection(*short_weights, inputs, {});
                    const auto [output, pending] = tensor_.gdn_verify_packed(
                        projected, gdn_state(p), gdn_weights(p), 2, 16, 32, numerical_status(), true, true, {}, true);
                    pending_gdn_.push_back(pending);
                    const auto rows = gdn_project_batch_output(p, output, 2);
                    std::ranges::copy(rows, branches.begin());
                } else {
                    for (size_t i = 0; i < branches.size(); ++i) {
                        lane(i);
                        branches[i] = gdn(p, inputs[i]);
                    }
                }
            }
            lane(0);
            const std::array gates{*attention[0].inject, *attention[1].inject};
            if (auto fused = fused_mix(p + "hc_ffn", residuals, true, branches, gates)) {
                moe_grouped_affine(p, residuals, *fused);
                return;
            }
            const std::array normalized{inject_norm(p, residuals[0], branches[0], gates[0]),
                                        inject_norm(p, residuals[1], branches[1], gates[1])};
            const auto experts = mix_normalized_pair(p + "hc_ffn", normalized);
            moe_grouped_affine(p, residuals, experts);
        }

        bool supports_packed_prefix() const {
            for (uint32_t layer = 0; layer < layers; ++layer) {
                const auto p = std::format("blk.{}.", layer);
                if (!can_mix_affine_wide(p + "hc_attn") || !can_mix_affine_wide(p + "hc_ffn") || !affine_experts(p)) {
                    return false;
                }
            }
            return true;
        }

        uint32_t packed_ngram_bits() const {
            uint32_t bits = 0;
            for (const auto& [name, value] : model_.qwen_text_views) {
                if (!name.starts_with("per_layer_token_embd.")) {
                    continue;
                }
                const auto& q = value.affine;
                if (name.ends_with(".weight") || !q || (q->bits != 4 && q->bits != 8) || (bits && bits != q->bits) ||
                    q->group_size != 32 || value.shape.size() != 2 || value.shape[0] != 128 ||
                    q->scales.dtype != DType::bf16 || q->biases.dtype != DType::bf16) {
                    return 0;
                }
                bits = q->bits;
            }
            return bits;
        }

        bool has_q8_ple_projections() const {
            const auto supported = [&](std::string_view name, uint32_t rows) {
                const auto& w = model_.qwen_text_views.at(std::string(name));
                const auto& q = w.affine;
                return q && q->bits == 8 && q->group_size == 64 && q->scales.dtype == DType::bf16 &&
                       w.shape.size() == 2 && w.shape[0] == hidden && w.shape[1] == rows;
            };
            return supported("blk.1.ple_key.weight", residual_width) && supported("blk.1.ple_value.weight", hidden);
        }

        Wide qsa_prefix_rows(const std::string& p, const Wide& inputs, const PrefillPlan& prefill,
                             std::optional<MetalTensorGraphBuilder::AffineRegisterInput> register_input = {}) {
            if (const auto output = qsa_paged_short(p,
                                                    inputs,
                                                    prefill.positions.front(),
                                                    prefill.dense_verification,
                                                    register_input,
                                                    prefill.positions)) {
                return separate_rows(*output, static_cast<uint32_t>(inputs.size()), hidden);
            }
            const auto position = position_;
            const auto at = [&](size_t i) {
                position_ = prefill.positions[i];
                if (window_width_) {
                    window_row_ = static_cast<uint32_t>(i);
                }
            };
            Wide branches(inputs.size());
            const bool dense_batch = inputs.size() >= batch_prefix_width && !sparse_history();
            const auto packed = dense_batch ? std::optional(tensor_.pack_rows(inputs, hidden)) : std::nullopt;
            const auto q = project_wide(p + "attn_q.weight", inputs, 8192, hidden, false, packed);
            const auto k = project_wide(p + "attn_k.weight", inputs, kv_width, hidden, false, packed);
            const auto v = project_wide(p + "attn_v.weight", inputs, kv_width, hidden, false, packed);
            if (fast_verification_ && (inputs.size() <= 3 || dflash2_)) {
                const size_t batch = inputs.size() == 4 ? 4 : 3;
                for (size_t i = 0; i < inputs.size(); i += batch) {
                    const auto count = std::min(batch, inputs.size() - i);
                    qsa_vector_window(
                        p,
                        std::span(inputs).subspan(i, count),
                        std::span(q).subspan(i, count),
                        std::span(k).subspan(i, count),
                        std::span(v).subspan(i, count),
                        std::span(branches).subspan(i, count),
                        [&](size_t row) { at(i + row); },
                        prefill.dense_verification);
                }
            } else if (dense_batch) {
                Wide rotated(k.size());
                for (size_t i = 0; i < k.size(); ++i) {
                    at(i);
                    rotated[i] = rope(norm(p + "attn_k_norm.weight", k[i], 2, 256, 0, 256), 256, 2);
                }
                const auto cache = append_qsa_cache(p,
                                                    tensor_.pack_rows(rotated, kv_width),
                                                    tensor_.pack_rows(v, kv_width),
                                                    prefill.positions.front(),
                                                    static_cast<uint32_t>(inputs.size()));
                for (size_t i = 0; i < inputs.size(); ++i) {
                    at(i);
                    branches[i] = qsa_attention(p, inputs[i], q[i], qsa_query(p, q[i]), cache);
                }
            } else {
                for (size_t i = 0; i < inputs.size(); ++i) {
                    at(i);
                    branches[i] = qsa_activation(p, inputs[i], q[i], k[i], v[i]);
                }
            }
            position_ = position;
            return project_wide(p + "attn_output.weight", branches, hidden, 4096);
        }

        void packed_prefix_layer(uint32_t index, Id residual, const PrefillPlan& prefill) {
            const auto p = std::format("blk.{}.", index);
            const auto tokens = static_cast<uint32_t>(prefill.positions.size());
            if (index == 1) {
                const auto ngrams = prefill.packed_ngrams ? *prefill.packed_ngrams
                                    : prefill.raw_ngrams  ? tensor_.gather_affine_g32_bf16(prefill.raw_ngrams->rows,
                                                                                           prefill.raw_ngrams->indices,
                                                                                           prefill.raw_ngrams->scale,
                                                                                           16 * tokens,
                                                                                           prefill.raw_ngrams->bits)
                                                          : tensor_.pack_rows(prefill.ngrams, hidden);
                ple_packed(p, residual, ngrams, prefill.positions.front(), tokens, prefill.raw_ngrams.has_value());
            }
            const auto normalized = tensor_.floats(uint64_t{tokens} * residual_width);
            const auto attn_name = p + "hc_attn", ffn_name = p + "hc_ffn";
            const auto attn_bf16 =
                panel_mix(attn_name) ? std::optional(bf16_rows(tokens, residual_width)) : std::nullopt;
            const auto attn_gain = weight(p + "hc_attn_norm.weight");
            require(attn_bf16.has_value(), ErrorCode::unsupported, "Qwen4 HC requires Q8 G64 projections");
            const auto attention_injection =
                tensor_.stream_rms_bf16_affine_q8_injection(device_,
                                                            residual,
                                                            attn_gain,
                                                            normalized,
                                                            *attn_bf16,
                                                            weight(attn_name + "_inject.weight"),
                                                            numerical_status(),
                                                            hidden,
                                                            tokens,
                                                            {},
                                                            false,
                                                            true);
            const auto attention =
                mix_affine_packed(attn_name, normalized, tokens, attn_bf16, true, true, attention_injection);
            capture_dflash(index, attention.input, tokens);
            Id branch;
            if (index % 4 != 3) {
                const auto w = weight(p + "ssm_out.weight");
                const bool bf16 = tensor_.supports_affine_q8_wide_bf16(w, tokens) ||
                                  (tensor_.supports_tiled_q8_register(w, hidden, gdn_width));
                const auto active = gdn_batch_activation(p, attention.input, tokens, {}, attention.bf16, bf16, true);
                if (bf16) {
                    using Segment = MetalTensorGraphBuilder::AffineProjectionSegment;
                    branch = tiled_prefill_project_q8(
                        active, std::array{Segment{w, hidden, {}}}, tokens, gdn_width, hidden, false);
                } else {
                    branch = project_packed(w, active, hidden, gdn_width, tokens);
                }
            } else {
                branch = qsa_dense_packed(p, attention.input, prefill, attention.bf16);
            }
            const auto ffn_norm = tensor_.floats(uint64_t{tokens} * residual_width);
            const auto gain = weight(p + "hc_ffn_norm.weight");
            const auto ffn_bf16 = panel_mix(ffn_name) ? std::optional(bf16_rows(tokens, residual_width)) : std::nullopt;
            require(ffn_bf16.has_value(), ErrorCode::unsupported, "Qwen4 HC requires Q8 G64 projections");
            const auto ffn_injection = tensor_.stream_rms_bf16_affine_q8_injection(device_,
                                                                                   residual,
                                                                                   gain,
                                                                                   ffn_norm,
                                                                                   *ffn_bf16,
                                                                                   weight(ffn_name + "_inject.weight"),
                                                                                   numerical_status(),
                                                                                   hidden,
                                                                                   tokens,
                                                                                   std::array{branch, attention.inject},
                                                                                   false,
                                                                                   false,
                                                                                   true);
            moe_grouped_affine(p,
                               residual,
                               mix_affine_packed(ffn_name, ffn_norm, tokens, ffn_bf16, false, true, ffn_injection),
                               tokens);
        }

        void verification_chain_layer(uint32_t index, const Wide& residuals, const PrefillPlan& prefill) {
            const auto p = std::format("blk.{}.", index);
            const auto position = position_, ngram = ple_input_;
            const auto at = [&](size_t i) {
                position_ = prefill.positions[i];
                ple_input_ = prefill.ngrams[i];
                if (window_width_) {
                    window_row_ = static_cast<uint32_t>(i);
                }
            };
            const auto tokens = static_cast<uint32_t>(residuals.size());
            if (index == 1 && window_width_) {
                const auto packed = tensor_.pack_rows(residuals, residual_width);
                ple_packed(p,
                           packed,
                           tensor_.pack_rows(prefill.ngrams, hidden),
                           prefill.positions.front(),
                           tokens,
                           false,
                           true);
                tensor_.unpack_rows(packed, residuals, residual_width);
            } else if (index == 1) {
                for (uint32_t i = 0; i < tokens; ++i) {
                    at(i);
                    ple(p, residuals[i]);
                }
            }
            Wide normalized(tokens);
            std::vector<Mixed> attention;
            if (auto fused = fused_mix(
                    p + "hc_attn", residuals, true, {}, {}, index % 4 != 3 || use_short_register_decode(tokens))) {
                attention = std::move(*fused);
            } else {
                for (uint32_t i = 0; i < tokens; ++i) {
                    normalized[i] = norm(p + "hc_attn_norm.weight", residuals[i], 4, hidden);
                }
                attention = mix_normalized_wide(p + "hc_attn", normalized);
            }
            Wide inputs(residuals.size()), branches(residuals.size());
            for (size_t i = 0; i < inputs.size(); ++i) {
                inputs[i] = attention[i].input;
            }
            capture_dflash(index, inputs);
            if (index % 4 == 3) {
                branches = qsa_prefix_rows(p, inputs, prefill, attention.front().register_input);
            } else if (window_width_ || residuals.size() >= batch_prefix_width) {
                branches = gdn_batch(p, inputs, attention.front().register_input);
            } else {
                for (uint32_t i = 0; i < tokens; ++i) {
                    at(i);
                    branches[i] = gdn(p, inputs[i]);
                }
            }
            std::vector<Mixed> expert;
            {
                Wide gates(tokens);
                for (uint32_t i = 0; i < tokens; ++i) {
                    gates[i] = *attention[i].inject;
                }
                if (auto fused = fused_mix(p + "hc_ffn", residuals, true, branches, gates)) {
                    expert = std::move(*fused);
                }
            }
            if (expert.empty()) {
                for (uint32_t i = 0; i < tokens; ++i) {
                    normalized[i] = inject_norm(p, residuals[i], branches[i], *attention[i].inject);
                }
                expert = mix_normalized_wide(p + "hc_ffn", normalized);
            }
            moe_wide(p, residuals, expert);
            position_ = position;
            ple_input_ = ngram;
        }

        Id draft_input(Id token_embedding, Id previous) {
            const auto embedding = norm("mtp.embedding_norm.weight", token_embedding, 1, hidden);
            const auto projected_embedding = project("mtp.embedding.weight", embedding, hidden, hidden);
            const auto prev = norm("mtp.hidden_norm.weight", previous, 4, hidden);
            const auto hidden_proj = tensor_.floats(residual_width);
            tensor_.project(weight("mtp.hidden.weight"),
                            tensor_.read(prev),
                            tensor_.write(hidden_proj),
                            numerical_status(),
                            hidden,
                            hidden,
                            4);
            return tensor_.broadcast_add_f32(projected_embedding, hidden_proj, 1, hidden, residual_width / hidden);
        }

        Id draft(std::optional<Id> previous = {}) {
            const auto residual = draft_input(embedding_, previous.value_or(*previous_hidden_));
            layer(layers, residual, true);
            return residual;
        }

        void append_draft_kv(Id embedding, Id previous) {
            const auto p = std::format("blk.{}.", layers);
            const auto x = mix(p + "hc_attn", draft_input(embedding, previous), false).input;
            const auto k = project(p + "attn_k.weight", x, kv_width, hidden);
            const auto v = project(p + "attn_v.weight", x, kv_width, hidden);
            append_kv(p, k, v);
            if (sparse_history()) {
                append_sparse_index(p, x);
            }
        }

        bool supports_packed_bf16_draft() const {

            const auto p = std::format("blk.{}.", layers);
            const std::array names{std::string("mtp.embedding.weight"),
                                   std::string("mtp.hidden.weight"),
                                   p + "hc_attn_down.weight",
                                   p + "hc_attn_up.weight",
                                   p + "attn_k.weight",
                                   p + "attn_v.weight",
                                   p + "indexer.k_proj.weight"};
            return std::ranges::none_of(names,
                                        [&](const auto& name) { return bool(model_.qwen_text_views.at(name).affine); });
        }

        void append_packed_bf16_draft(const PrefillPlan& prefill, Id embeddings, Id streams) {
            const auto tokens = static_cast<uint32_t>(prefill.positions.size());
            const auto first = prefill.positions.front();
            constexpr auto stream_bytes = uint64_t{residual_width} * sizeof(float);
            const auto predecessors = tensor_.floats(uint64_t{tokens} * residual_width);
            // Draft row t uses the main residual from t-1, including the state before this batch.
            tensor_.copy(*previous_hidden_, predecessors, stream_bytes);
            tensor_.copy(streams, predecessors, (tokens - 1) * stream_bytes, 0, stream_bytes);
            const auto project_rows = [&](const std::string& name, Id input, uint32_t rows, uint32_t count) {
                const auto output = tensor_.floats(uint64_t{count} * rows, name + " output");
                tensor_.bf16_project_2048_rows(
                    weight(name), tensor_.read(input), tensor_.write(output), numerical_status(), rows, count);
                return output;
            };
            const auto embedding_norm =
                norm("mtp.embedding_norm.weight", embeddings, 1, hidden, hidden, hidden, true, tokens);
            const auto hidden_norm =
                norm("mtp.hidden_norm.weight", predecessors, 4, hidden, hidden, hidden, true, tokens);
            const auto embedding = project_rows("mtp.embedding.weight", embedding_norm, hidden, tokens);
            const auto prev = project_rows("mtp.hidden.weight", hidden_norm, hidden, 4 * tokens);
            const auto seed = tensor_.broadcast_add_f32(embedding, prev, tokens, hidden, residual_width / hidden);

            const auto p = std::format("blk.{}.", layers);
            const auto normalized = norm(p + "hc_attn_norm.weight", seed, 4, hidden, hidden, hidden, true, tokens);
            const auto reduced = tensor_.floats(uint64_t{tokens} * rank);
            tensor_.bf16_project_8192(
                weight(p + "hc_attn_down.weight"), normalized, reduced, numerical_status(), true, tokens);
            const auto mixed = tensor_.floats(uint64_t{tokens} * hidden);
            tensor_.bf16_project_sigmoid_mean4(
                weight(p + "hc_attn_up.weight"), reduced, normalized, mixed, numerical_status(), tokens);
            const auto k = project_rows(p + "attn_k.weight", mixed, kv_width, tokens);
            const auto v = project_rows(p + "attn_v.weight", mixed, kv_width, tokens);
            const auto rotated =
                tensor_.rms_rope_bf16_256(k, weight(p + "attn_k_norm.weight"), phases_, first, 2, 256, 64, tokens);
            append_qsa_cache(p, rotated, v, first, tokens);
            if (sparse_history()) {
                const auto projected = project_rows(p + "indexer.k_proj.weight", mixed, 128, tokens);
                append_sparse_index_rows(p, projected, first, tokens);
            }
            tensor_.copy(streams, *previous_hidden_, stream_bytes, (tokens - 1) * stream_bytes);
        }

        void sync_draft_kv(Id previous) {
            const auto position = position_;
            position_ = second_position_;
            checkpoint_ = true;
            append_draft_kv(second_embedding_, previous);
            checkpoint_ = false;
            position_ = position;
        }

        Id residual_input(Id embedding, uint32_t rows = 1) {
            // The affine embedding gather rounds to its coefficient dtype before expanding the streams.
            return tensor_.repeat_row_f32(embedding, rows, hidden, residual_width / hidden, bf16_embedding_);
        }

        void begin_variant(std::string name, bool local_status = false) {
            auto& desc = tensor_.description;
            desc.nodes.clear();
            desc.statuses.clear();
            desc.observables.clear();
            desc.key.execution_profile = graph_profile(name);
            status_bytes_ = 0;
            // Prefill initializes the entire status buffer and never consumes it across runs.
            status_ = local_status ? tensor_.resource(name + " numerical status", sizeof(uint32_t), Kind::output)
                                   : state(name + " numerical status", sizeof(uint32_t));
            tensor_.zero(status_);
            desc.observables.push_back(status_);
        }

        void wide_prefix_plan(PrefillPlan& prefill, uint32_t width, bool tiled_qsa, uint32_t ngram_bits,
                              bool select_tail, bool device) {
            auto& desc = tensor_.description;
            MetalTensorGraphBuilder::VariantScope scope(tensor_);
            prefill.tiled_qsa = tiled_qsa;
            const auto attention = prefill.sparse_qsa ? "-paged-sparse" : "-paged";
            begin_variant(std::format("qwen4-prefix-{}{}{}{}",
                                      width,
                                      attention,
                                      device ? "-device" : "-host",
                                      select_tail ? "-head" : ""),
                          true);
            start_dflash_capture(width);
            desc.key.output = select_tail ? graph::OutputMode::full_logits : graph::OutputMode::prefix;
            prefill.use_first_position = !mtp_ || supports_packed_bf16_draft();
            if (device) {
                prefill.token_ids = tensor_.resource("Prefill tokens", width * sizeof(uint32_t), Kind::input);
                prefill.predecessors = tensor_.resource("Prefill history", 2 * sizeof(uint32_t), Kind::input);
            } else if (ngram_bits) {
                require(ngram_bits == packed_ngram_bits() && has_q8_ple_projections(),
                        ErrorCode::invalid_argument,
                        "Qwen4 packed N-gram format");
                const auto rows = uint64_t{width} * 16;
                prefill.raw_ngrams = PrefillPlan::PackedNgrams{
                    tensor_.resource(
                        "Prefill packed N-gram rows", rows * Qwen4PrefillNgrams::row_bytes(ngram_bits), Kind::input),
                    tensor_.resource("Prefill N-gram row indices", rows * sizeof(uint32_t), Kind::input),
                    tensor_.resource("Prefill N-gram scale", sizeof(float), Kind::input),
                    ngram_bits};
            } else {
                prefill.ngrams.resize(width);
            }
            prefill.positions.resize(width);
            prefill.embeddings.resize(width);
            for (uint32_t i = 0; i < width; ++i) {
                if (!prefill.use_first_position || !i) {
                    prefill.positions[i] = tensor_.resource("Prefill position", sizeof(uint32_t), Kind::input);
                }
                if (device) {
                    continue;
                }
                prefill.embeddings[i] = tensor_.floats(hidden, "Prefill embedding", Kind::input);
                if (!ngram_bits) {
                    prefill.ngrams[i] = tensor_.floats(hidden, "Prefill N-gram", Kind::input);
                }
            }
            Wide residual;
            const auto embeddings =
                device ? tensor_.gather_affine_rows_f32(
                             weight("token_embd.weight"), *prefill.token_ids, numerical_status(), vocab, hidden, width)
                       : tensor_.pack_rows(prefill.embeddings, hidden);
            if (device) {
                prefill.packed_ngrams = draft_ngram_rows(*prefill.token_ids, *prefill.predecessors, width);
            }
            const auto streams = residual_input(embeddings, width);
            for (uint32_t i = 0; i < layers; ++i) {
                packed_prefix_layer(i, streams, prefill);
            }
            if (select_tail) {
                const auto lm = weight("output.weight");
                const bool use_register =
                    use_short_register_decode(1) && tensor_.supports_affine_vocab_head(lm, vocab, hidden);
                const auto normalized = tensor_.floats(uint64_t{width} * residual_width);
                const auto bf16 = bf16_rows(width, residual_width);
                tensor_.stream_rms_bf16(
                    streams, weight("output_hc_norm.weight"), normalized, bf16, 4, hidden, width, true);
                const auto head = mix_affine_packed("output_hc", normalized, width, bf16, false, false);
                const auto packed_head =
                    tensor_.pack_affine_bf16(tensor_.view(head.input,
                                                          graph::Access::read,
                                                          uint64_t{width - 1} * hidden * sizeof(float),
                                                          hidden * sizeof(float)));
                const auto logits =
                    use_register
                        ? tensor_.affine_column_vocab_head(device_, lm, packed_head, vocab, hidden, 1)
                        : tensor_.affine_fp16_vocab_head(lm, packed_head, numerical_status(), vocab, hidden, 1);
                prefill.tail_logits = tensor_.export_output(logits, "Prefill vocabulary logits");
                prefill.tail_selected = tensor_.resource("Prefill selected token", 4, Kind::output);
                tensor_.argmax(tensor_.read(*prefill.tail_logits), tensor_.write(*prefill.tail_selected));
                desc.observables.push_back(*prefill.tail_selected);
            }
            if (mtp_) {
                if (supports_packed_bf16_draft()) {
                    append_packed_bf16_draft(prefill, embeddings, streams);
                } else {
                    residual = separate_rows(streams, width, residual_width);
                }
            }
            if (mtp_ && !residual.empty()) {
                const auto saved = position_;
                for (size_t i = 0; i < residual.size(); ++i) {
                    position_ = prefill.positions[i];
                    append_draft_kv(prefill.embeddings[i], i ? residual[i - 1] : *previous_hidden_);
                }
                position_ = saved;
                tensor_.copy(residual.back(), *previous_hidden_, residual_width * sizeof(float));
            }
            clear_gdn_decision();
            append_dflash_context(prefill.positions.front(), width);
            std::get<graph::Fill>(desc.nodes.front().operation).bytes = status_bytes_;
            const auto budget = std::max(2u, (width + 15) / 16) * arena_budget;
            prefill.graph.emplace(tensor_.compile(device_, desc, budget));
        }

        void verification_plans(graph::Description resources, bool trace) {
            tensor_.description = std::move(resources);
            tensor_.description.key.output = graph::OutputMode::selected;
            begin_variant("qwen4-mtp-draft");
            draft_selected_ = tensor_.resource("Draft selection", sizeof(uint32_t), Kind::output);
            {
                draft_hidden_ =
                    tensor_.resource("Speculative draft hidden state", residual_width * sizeof(float), Kind::state);
            }
            const auto build_draft = [&](std::optional<Id> previous) {
                fast_verification_ = true;
                const auto residual = draft(previous);
                fast_verification_ = false;
                const auto x = mix("mtp.output_hc", residual, false).input;
                const auto lm = weight("output.weight");
                const auto draft_logits =
                    use_short_register_decode(1) && tensor_.supports_affine_vocab_head(lm, vocab, hidden)
                        ? tensor_.affine_column_vocab_head(
                              device_, lm, tensor_.pack_affine_bf16(tensor_.read(x)), vocab, hidden, 1)
                        : project("output.weight", x, vocab, hidden);
                tensor_.argmax(tensor_.read(draft_logits), tensor_.write(draft_selected_));
                if (draft_hidden_) {
                    tensor_.copy(residual, *draft_hidden_, residual_width * sizeof(float));
                }
                tensor_.description.observables.push_back(draft_selected_);
                std::get<graph::Fill>(tensor_.description.nodes.front().operation).bytes = status_bytes_;
            };
            build_draft({});
            auto proposal = tensor_.description;
            if (draft_hidden_) {
                begin_variant("qwen4-mtp-continue-draft");
                build_draft(draft_hidden_);
                continue_draft_.emplace(tensor_.compile(device_, tensor_.description, arena_budget));
            }

            begin_variant("qwen4-mtp-verify-two");
            proposal_ = tensor_.resource("Proposed token", sizeof(uint32_t), Kind::input);
            allow_bonus_ = tensor_.resource("Allow second position", sizeof(uint32_t), Kind::input);
            accepted_ = tensor_.resource("Second position committed", sizeof(uint32_t), Kind::output);
            const std::array residuals{residual_input(embedding_), residual_input(second_embedding_)};
            fast_verification_ = true;
            for (uint32_t i = 0; i < layers; ++i) {
                two_position_layer(i, residuals, true);
            }
            fast_verification_ = false;
            clear_gdn_decision();
            sync_draft_kv(residuals[0]);
            const auto lm = weight("output.weight");
            const bool column = use_short_register_decode(1) && tensor_.supports_affine_vocab_head(lm, vocab, hidden);
            std::array<Id, 2> heads;
            if (column) {
                for (size_t i = 0; i < 2; ++i) {
                    heads[i] = mix("output_hc", residuals[i], false, true).input;
                }
            } else {
                const auto head = mix_pair("output_hc", residuals, false);
                heads = {head[0].input, head[1].input};
            }
            for (size_t i = 0; i < 2; ++i) {
                verified_selected_[i] = tensor_.resource("Verification selection", sizeof(uint32_t), Kind::output);
                if (column) {
                    auto input = tensor_.pack_affine_bf16(tensor_.read(heads[i]));
                    verified_logits_[i] = tensor_.export_output(
                        tensor_.affine_column_vocab_head(device_, lm, input, vocab, hidden, 1), "Verification logits");
                } else {
                    verified_logits_[i] = tensor_.floats(vocab, "Verification logits", Kind::output);
                }
            }
            if (!column) {
                project_pair_into("output.weight", heads, verified_logits_, vocab, hidden);
            }
            for (size_t i = 0; i < 2; ++i) {
                tensor_.argmax(tensor_.read(verified_logits_[i]), tensor_.write(verified_selected_[i]));
                tensor_.description.observables.push_back(verified_selected_[i]);
                if (!column) {
                    tensor_.description.observables.push_back(verified_logits_[i]);
                }
            }
            linear("qwen4_accept_draft",
                   1,
                   {tensor_.read(verified_selected_[0]),
                    tensor_.read(proposal_),
                    tensor_.read(allow_bonus_),
                    tensor_.write(accepted_)},
                   {},
                   32);
            tensor_.description.observables.push_back(accepted_);
            if (trace) {
                // Indexed KV writes can be sliced by cursor. Preserve the first row of
                // mutable state before the normal two-row commit overwrites it.
                auto shadow = [&](Id live, Id source) {
                    const auto bytes = tensor_.description.resources[live].bytes;
                    const auto copy = tensor_.resource("Trace anchor state", bytes, Kind::state);
                    tensor_.copy(source, copy, bytes);
                    trace_anchor_.emplace(live, copy);
                    return copy;
                };
                for (const auto [live, saved] : checkpoints_) {
                    shadow(live, saved);
                }
                shadow(*previous_hidden_, residuals[0]);
                if (!pending_gdn_.empty()) {
                    const auto reject = tensor_.resource("Trace anchor only", sizeof(uint32_t));
                    tensor_.zero(reject);
                    for (auto gdn : pending_gdn_) {
                        auto& state = gdn.state;
                        state.convolution = shadow(state.convolution, state.convolution);
                        state.recurrent = shadow(state.recurrent, state.recurrent);
                        state.active_bank = shadow(state.active_bank, state.active_bank);
                        tensor_.gdn_commit_f32(gdn, reject, 1, numerical_status());
                    }
                }
            }
            // Rejected indexed writes remain beyond the committed cursor. The next append
            // overwrites them before selection can read them. Recurrent and ring state require rollback.
            for (const auto [live, saved] : checkpoints_) {
                tensor_.restore_prefix(live, saved, accepted_, 1);
            }
            for (const auto& gdn : pending_gdn_) {
                tensor_.gdn_commit_f32(gdn, accepted_, 1, numerical_status());
            }
            pending_gdn_.clear();
            tensor_.select_state(residuals[0], accepted_, *previous_hidden_, 1, residuals[1]);
            std::get<graph::Fill>(tensor_.description.nodes.front().operation).bytes = status_bytes_;
            propose_.emplace(tensor_.compile(device_, std::move(proposal), arena_budget));
            verify_.emplace(tensor_.compile(device_, tensor_.description, 2 * arena_budget));
        }

        Id gdn_tree_window(const std::string& p, Id input, uint32_t width,
                           std::optional<MetalTensorGraphBuilder::AffineRegisterInput> register_input,
                           std::optional<Id> tree, bool& bf16_output, std::optional<Id> bf16_input) {
            const auto weights = gdn_short_weights(p);
            const auto out = weight(p + "ssm_out.weight");
            if (!weights || !supports_tiled_gdn_projection(*weights) ||
                !tensor_.supports_tiled_q8_register(out, hidden, gdn_width)) {
                require(!tree, ErrorCode::unsupported, "Tree verification requires Q8 GDN projections");
                return tensor_.pack_rows(gdn_batch(p, separate_rows(input, width, hidden), register_input), hidden);
            }
            using Segment = MetalTensorGraphBuilder::AffineProjectionSegment;
            constexpr uint32_t stride = 12544;
            const std::array segments{Segment{(*weights)[0], 8192, {}},
                                      Segment{(*weights)[1], gdn_width, {}},
                                      Segment{(*weights)[3], 64, (*weights)[2]}};
            const auto packed = [&] {
                return bf16_input ? *bf16_input : tensor_.pack_affine_bf16(tensor_.read(input));
            };
            const auto bf16 =
                tree || width <= GGUF_COLUMN_ROWS
                    ? tensor_.tiled_q8_columns(device_, packed(), segments, width, hidden, stride, true)
                    : tensor_.tiled_q8_register(device_,
                                                register_input ? *register_input
                                                               : tensor_.tiled_q8_prepare(packed(), width, hidden),
                                                segments,
                                                policy().tiled_apple9_register_splits(12352, hidden),
                                                stride);
            const MetalTensorGraphBuilder::GdnProjectedRow projected{bf16, bf16, bf16, bf16};
            require(tree.has_value(), ErrorCode::invalid_argument, "GDN tree input");
            const auto active = tensor_.gdn_tree_tape(
                projected, gdn_state(p, false), gdn_weights(p), width, 16, 32, numerical_status(), gdn_tape(p), *tree);
            bf16_output = true;
            return tensor_.tiled_q8_columns(
                device_, active, std::array{Segment{out, hidden, {}}}, width, gdn_width, hidden, true);
        }

        PackedMix verification_mix(const std::string& name, Id residual, uint32_t width, bool inject,
                                   bool next_register, std::optional<std::array<Id, 2>> branch = {},
                                   bool bf16_branch = false, bool bf16_output = false) {
            std::optional<Id> normalized;
            if (!(inject && branch && bf16_branch && (width == 8 || (mtp_ && width == 3)))) {
                normalized = tensor_.floats(uint64_t{width} * residual_width);
            }
            const auto bf16 = bf16_rows(width, residual_width);
            const auto gain = weight(name + "_norm.weight");
            std::optional<Id> injection;
            if (inject) {
                injection = tensor_.stream_rms_bf16_affine_q8_injection(device_,
                                                                        residual,
                                                                        gain,
                                                                        normalized,
                                                                        bf16,
                                                                        weight(name + "_inject.weight"),
                                                                        numerical_status(),
                                                                        hidden,
                                                                        width,
                                                                        branch,
                                                                        bf16_branch,
                                                                        next_register,
                                                                        branch.has_value() && !next_register);
            } else {
                tensor_.stream_rms_bf16(residual, gain, *normalized, bf16, 4, hidden, width, true);
            }
            return mix_affine_packed(
                name, normalized, width, bf16, false, inject, injection, next_register, bf16_output);
        }

        void verification_tree_layer(uint32_t index, Id residual, const PrefillPlan& inputs, uint32_t width,
                                     std::optional<std::array<Id, 2>>& previous) {
            const auto p = std::format("blk.{}.", index);
            if (index == 1) {
                ple_packed(
                    p, residual, *inputs.packed_ngrams, inputs.positions.front(), width, false, true, inputs.tree);
            }
            // The column mixer already rounds to BF16. Only draft capture and
            // non-native index projections still require the expanded row.
            const bool direct =
                (width == 8 || (mtp_ && width == 3)) && (!dflash2_ || !dflash2_->capture_slot(index)) &&
                (index % 4 != 3 || !sparse_history() ||
                 (tensor_.supports_tiled_float_af8g64(weight(p + "indexer.k_proj.weight"), 128, hidden) &&
                  (inputs.dense_verification ||
                   tensor_.supports_tiled_float_af8g64(weight(p + "indexer.q_proj.weight"), 512, hidden))));
            const auto attn =
                verification_mix(p + "hc_attn", residual, width, true, true, previous, previous.has_value(), direct);
            capture_dflash(index, attn.input, width);
            Id branch;
            bool bf16_branch = false;
            if (index % 4 == 3) {
                const auto projected = qsa_paged_short(p,
                                                       {},
                                                       inputs.positions.front(),
                                                       inputs.dense_verification,
                                                       attn.register_input,
                                                       inputs.positions,
                                                       attn.input,
                                                       inputs.tree,
                                                       true,
                                                       attn.bf16);
                if (projected) {
                    branch = *projected;
                    bf16_branch = true;
                } else {
                    require(!inputs.tree, ErrorCode::unsupported, "Tree verification requires BF16 Q8 QSA");
                    branch = tensor_.pack_rows(
                        qsa_prefix_rows(p, separate_rows(attn.input, width, hidden), inputs, attn.register_input),
                        hidden);
                }
            } else {
                branch =
                    gdn_tree_window(p, attn.input, width, attn.register_input, inputs.tree, bf16_branch, attn.bf16);
            }
            const auto ffn = verification_mix(
                p + "hc_ffn", residual, width, true, false, std::array{branch, attn.inject}, bf16_branch, true);
            // PLE at layer one and the output head consume materialized residuals.
            previous.reset();
            if (index && index + 1 < layers) {
                const auto branch_out = bf16_rows(std::max(width, GGUF_TABLE16_ROWS), hidden);
                previous = std::array{branch_out, ffn.inject};
            }
            moe_grouped_affine(p, residual, ffn, width, previous ? std::optional((*previous)[0]) : std::nullopt);
        }

        Id draft_layers(Id table, Id first, Id token_id) {
            const auto anchor = tensor_.gather_affine_rows_f32(table, token_id, numerical_status(), vocab, hidden, 1);
            std::optional<Id> mask;
            if (!dflash2_->has_mask()) {
                constexpr auto id = Qwen4GraphBackend::dflash2_mask_token;
                const auto token = tensor_.constant("DFlash2 mask token", std::as_bytes(std::span(&id, 1)));
                mask = tensor_.gather_affine_rows_f32(table, token, numerical_status(), vocab, hidden, 1);
            }
            return dflash2_->layers(tensor_, device_, first, anchor, mask, numerical_status());
        }

        void draft_ahead_plan(VerifyWindow& window, const std::string& name) {
            begin_variant(name + "-ahead");
            window.first = tensor_.resource("Next draft position", 4, Kind::state);
            window.next_anchor = tensor_.resource("Next draft anchor", 4, Kind::state);
            window.residual = draft_layers(weight("token_embd.weight"), window.first, window.next_anchor);
            auto& desc = tensor_.description;
            desc.resources[window.residual].kind = Kind::state;
            desc.observables.push_back(window.residual);
            std::get<graph::Fill>(desc.nodes.front().operation).bytes = status_bytes_;
            window.ahead.emplace(tensor_.compile(device_, desc, arena_budget));
        }

        // Project once. Siblings share the anchor, and lookup can extend a matching branch.
        void mtp_device_tree(PrefillPlan& inputs, const VerifyWindow::DeviceInputs& device, uint32_t width,
                             Qwen4DraftVocabulary mode) {
            using Bands = Qwen4DraftVocabularyBands;
            const auto saved_position = position_, saved_embedding = embedding_;
            window_width_ = 0;
            position_ = inputs.positions.front();
            embedding_ = tensor_.gather_affine_rows_f32(
                weight("token_embd.weight"), device.anchor, numerical_status(), vocab, hidden, 1);
            fast_verification_ = true;
            const auto previous = draft();
            fast_verification_ = false;
            const auto x = mix("mtp.output_hc", previous, false).input;
            position_ = saved_position;
            embedding_ = saved_embedding;
            window_width_ = width;
            const auto packed = tensor_.pack_affine_bf16(tensor_.read(x));
            const auto lm = weight("output.weight");
            const auto leading = mode == Qwen4DraftVocabulary::full ? vocab : Bands::leading(mode);
            const auto trailing = leading == vocab ? 0u : vocab - Bands::trailing;
            const auto logits = tensor_.affine_column_vocab_head(device_, lm, packed, vocab, hidden, 1, 0, leading);
            const auto special =
                trailing
                    ? tensor_.affine_column_vocab_head(device_, lm, packed, vocab, hidden, 1, Bands::trailing, trailing)
                    : logits;
            const auto [partial, shards] = tensor_.top16_shards(logits, special, 1, leading, trailing, vocab);
            static_assert((vocab + 2047) / 2048 <= 128);
            linear("qwen4_mtp_select_tree",
                   1,
                   {tensor_.read(partial),
                    tensor_.read(device.anchor),
                    tensor_.read(device.eog),
                    tensor_.write(device.tokens),
                    tensor_.write(*inputs.tree),
                    tensor_.write(device.length),
                    tensor_.read(device.lookup)},
                   {tensor_.arg(7, std::array{width, shards})},
                   32);
        }

        void verification_window_plan(VerifyWindow& window, uint32_t width, bool dense_history,
                                      std::optional<Qwen4DraftVocabulary> vocabulary = {}) {
            window_width_ = width;
            const auto name =
                std::format("qwen4-{}-verify-window-{}{}{}",
                            dflash2_ ? "dflash2" : "mtp",
                            width,
                            dense_history ? "-dense-qsa" : "",
                            vocabulary ? std::format("-gpu-draft-{}", static_cast<uint32_t>(*vocabulary)) : "");
            if (width == 8 && vocabulary && dflash2_ && use_short_register_decode(width)) {
                draft_ahead_plan(window, name);
            }
            begin_variant(name);
            start_dflash_capture(width);
            auto& desc = tensor_.description;
            desc.key.output = graph::OutputMode::selected;
            desc.key.math_profile = qwen4_graph_math;
            auto& inputs = window.inputs;
            inputs.dense_verification = dense_history;
            window.selected = tensor_.resource("Verified token IDs", width * sizeof(uint32_t), Kind::output);
            window.committed = tensor_.resource("Committed verification length", sizeof(uint32_t), Kind::output);
            Wide residuals(width), heads(width);
            const bool use_tree = use_short_register_decode(width) && vocabulary;
            const bool chain = mtp_ && !vocabulary && use_short_register_decode(width);
            if (chain) {
                // MTP proposals are a single path. Physical and logical rows coincide.
                std::vector<std::array<uint32_t, 4>> nodes(width);
                std::vector<uint32_t> path(width);
                for (uint32_t i = 0; i < width; ++i) {
                    nodes[i] = {(2u << i) - 1, i ? i - 1 : 0, i, 0};
                    path[i] = i;
                }
                inputs.tree = tensor_.constant("MTP ancestors", std::as_bytes(std::span(nodes)));
                window.accepted_path = tensor_.constant("MTP row order", std::as_bytes(std::span(path)));
            }
            if (use_tree) {
                inputs.tree = tensor_.resource("DFlash2 verify tree", width * 4 * sizeof(uint32_t));
                window.accepted_path = tensor_.resource("DFlash2 accepted row indices", width * sizeof(uint32_t));
                window.path_output =
                    tensor_.resource("DFlash2 accepted predictions", width * sizeof(uint32_t), Kind::output);
            }
            const auto input_kind = vocabulary ? Kind::temporary : Kind::input;
            for (uint32_t i = 0; i < width; ++i) {
                inputs.positions.push_back(tensor_.resource("Verification position", sizeof(uint32_t), Kind::input));
                inputs.embeddings.push_back(tensor_.floats(hidden, "Verification embedding", input_kind));
                inputs.ngrams.push_back(tensor_.floats(hidden, "Verification N-gram", input_kind));
            }
            if (vocabulary) {
                window.device = VerifyWindow::DeviceInputs{
                    tensor_.resource("DFlash2 anchor token", sizeof(uint32_t), Kind::input),
                    tensor_.resource("DFlash2 token predecessors", 2 * sizeof(uint32_t), Kind::input),
                    tensor_.resource("DFlash2 end of generation mask", eog_words * sizeof(uint32_t), Kind::input),
                    tensor_.resource("DFlash2 tree outcome", (use_tree ? 4u : 1u) * sizeof(uint32_t), Kind::output),
                    tensor_.resource("DFlash2 verification input tokens", width * sizeof(uint32_t)),
                    tensor_.resource("DFlash2 lookup and commit limit", sizeof(TreeInput), Kind::input)};
                const auto& device = *window.device;
                const auto table = weight("token_embd.weight");
                const auto tree =
                    use_tree ? std::optional(Qwen4Dflash2::VerifyTree{
                                   device.tokens, *inputs.tree, device.length, device.eog, device.lookup, width})
                             : std::nullopt;
                if (mtp_) {
                    mtp_device_tree(inputs, device, width, *vocabulary);
                } else {
                    const auto residual =
                        window.ahead ? window.residual : draft_layers(table, inputs.positions.front(), device.anchor);
                    window.proposals = dflash2_->select(tensor_,
                                                        device_,
                                                        residual,
                                                        device.anchor,
                                                        weight("output.weight"),
                                                        *vocabulary,
                                                        numerical_status(),
                                                        tree);
                }
                window.draft_submit_before = static_cast<graph::NodeId>(desc.nodes.size());
                if (!use_tree) {
                    linear("qwen4_draft_window_tokens",
                           1,
                           {tensor_.read(device.anchor),
                            tensor_.read(window.proposals),
                            tensor_.read(device.eog),
                            tensor_.write(device.tokens),
                            tensor_.write(device.length),
                            numerical_status()},
                           {tensor_.arg(6, std::array{width, vocab})},
                           32);
                }
                const auto embeddings =
                    tensor_.gather_affine_rows_f32(table, device.tokens, numerical_status(), vocab, hidden, width);
                const auto ngrams = draft_ngram_rows(device.tokens, device.predecessors, width, inputs.tree);
                if (use_tree) {
                    inputs.packed_embeddings = embeddings;
                    inputs.packed_ngrams = ngrams;
                } else {
                    tensor_.unpack_rows(embeddings, inputs.embeddings, hidden);
                    tensor_.unpack_rows(ngrams, inputs.ngrams, hidden);
                }
                desc.observables.push_back(device.length);
            } else {
                window.proposals =
                    tensor_.resource("Speculative proposals", std::max(1u, width - 1) * sizeof(uint32_t), Kind::input);
            }
            const auto lm = weight("output.weight");
            const auto row_bytes = uint64_t{vocab} * sizeof(float);
            fast_verification_ = true;
            if (chain) {
                inputs.packed_embeddings = tensor_.pack_rows(inputs.embeddings, hidden);
                inputs.packed_ngrams = tensor_.pack_rows(inputs.ngrams, hidden);
            }
            std::optional<Id> packed_residual;
            if (inputs.tree) {
                const auto residual = residual_input(*inputs.packed_embeddings, width);
                packed_residual = residual;
                std::optional<std::array<Id, 2>> previous;
                for (uint32_t i = 0; i < layers; ++i) {
                    verification_tree_layer(i, residual, inputs, width, previous);
                }
                if (chain && width > 1) {
                    residuals = separate_rows(residual, width, residual_width);
                }
                const bool register_head = tensor_.supports_affine_vocab_head(lm, vocab, hidden);
                const auto head = verification_mix("output_hc", residual, width, false, register_head);
                const auto logits =
                    register_head
                        ? (head.register_input
                               ? tensor_.affine_register_vocab_head(device_, lm, *head.register_input, vocab)
                               : tensor_.affine_column_vocab_head(device_,
                                                                  lm,
                                                                  tensor_.pack_affine_bf16(tensor_.read(head.input)),
                                                                  vocab,
                                                                  hidden,
                                                                  width))
                        : tensor_.affine_fp16_vocab_head(lm,
                                                         tensor_.pack_affine_bf16(tensor_.read(head.input)),
                                                         numerical_status(),
                                                         vocab,
                                                         hidden,
                                                         width);
                if (std::getenv("KS_VISION_AUDIT") || std::getenv("KS_WORKER_CAPTURE")) {
                    window.audit_logits = tensor_.export_output(logits, "Verification logits");
                }
                tensor_.argmax_rows(
                    tensor_.read(logits, 0, row_bytes * width), tensor_.write(window.selected), vocab, width);
            } else {
                for (uint32_t i = 0; i < width; ++i) {
                    residuals[i] = residual_input(inputs.embeddings[i]);
                }
                for (uint32_t i = 0; i < layers; ++i) {
                    verification_chain_layer(i, residuals, inputs);
                }
                {
                    const auto mixed = fused_mix("output_hc", residuals, false);
                    for (uint32_t i = 0; i < width; ++i) {
                        heads[i] = (*mixed)[i].input;
                    }
                }
                if (tensor_.is_affine(lm)) {
                    const auto packed = tensor_.pack_rows(heads, hidden);
                    const auto logits = tensor_.affine_fp16_vocab_head(
                        lm, tensor_.pack_affine_bf16(tensor_.read(packed)), numerical_status(), vocab, hidden, width);
                    if (std::getenv("KS_VISION_AUDIT") || std::getenv("KS_WORKER_CAPTURE")) {
                        window.audit_logits = tensor_.export_output(logits, "Verification logits");
                    }
                    tensor_.argmax_rows(tensor_.read(logits), tensor_.write(window.selected), vocab, width);
                } else {
                    for (uint32_t i = 0; i < width; ++i) {
                        const auto logits = project("output.weight", heads[i], vocab, hidden);
                        tensor_.argmax(tensor_.read(logits), tensor_.write(window.selected, i * 4, 4));
                    }
                }
            }
            fast_verification_ = false;
            if (!inputs.tree) {
                clear_gdn_decision();
            }
            if (use_tree) {
                linear("qwen4_accept_verify_tree",
                       1,
                       {tensor_.read(window.selected),
                        tensor_.read(window.device->tokens),
                        tensor_.read(*inputs.tree),
                        tensor_.read(window.device->length),
                        tensor_.write(window.committed),
                        tensor_.write(*window.accepted_path),
                        tensor_.write(*window.path_output),
                        tensor_.read(window.device->lookup, offsetof(TreeInput, limit), sizeof(uint32_t)),
                        tensor_.update(gdn_decision())},
                       {tensor_.arg(9, width)},
                       32);
                if (window.ahead) {
                    linear("qwen4_dflash2_next_input",
                           1,
                           {tensor_.read(inputs.positions.front()),
                            tensor_.read(window.committed),
                            tensor_.read(*window.path_output),
                            tensor_.write(window.first),
                            tensor_.write(window.next_anchor)},
                           {},
                           1);
                }
                desc.observables.push_back(*window.path_output);
                if (window.audit_logits) {
                    tensor_.export_output(*window.accepted_path, "Verification rows");
                }
            } else if (chain) {
                linear("qwen4_accept_chain",
                       1,
                       {tensor_.read(window.selected),
                        tensor_.read(window.proposals),
                        tensor_.write(window.committed),
                        tensor_.update(gdn_decision())},
                       {tensor_.arg(4, width)},
                       32);
            } else if (window.device) {
                linear("qwen4_accept_device_draft",
                       1,
                       {tensor_.read(window.selected),
                        tensor_.read(window.device->tokens),
                        tensor_.read(window.device->length),
                        tensor_.write(window.committed)},
                       {},
                       32);
            } else {
                linear("qwen4_accept_window",
                       1,
                       {tensor_.read(window.selected), tensor_.read(window.proposals), tensor_.write(window.committed)},
                       {tensor_.arg(3, width)},
                       32);
            }
            append_dflash_context(inputs.positions.front(), width, window.committed, window.accepted_path);

            if (mtp_ && use_tree) {
                // The accepted sibling need not be physical row one. Reconstruct the linear
                // draft history in logical order before publishing the next hidden state.
                packed_residual =
                    tensor_.select_accepted_rows(*packed_residual, *window.accepted_path, window.committed, width);
                residuals = separate_rows(*packed_residual, width, residual_width);
                const auto accepted = tensor_.select_accepted_rows(
                    *inputs.packed_embeddings, *window.accepted_path, window.committed, width);
                tensor_.unpack_rows(accepted, inputs.embeddings, hidden);
            }
            // Replace tentative draft KV with KV built from the verified backbone hidden states.
            if (mtp_) {
                const auto saved_position = position_;
                // The first proposal already wrote the anchor from the committed hidden state.
                for (uint32_t i = inputs.tree ? 1 : 0; i < width; ++i) {
                    position_ = inputs.positions[i];
                    window_row_ = i;
                    append_draft_kv(inputs.embeddings[i], i ? residuals[i - 1] : *previous_hidden_);
                }
                position_ = saved_position;
            }

            const auto commit_begin = desc.nodes.size();
            if (window_ple_) {
                const auto& ple = *window_ple_;
                tensor_.ring_write_rows(ple.normalized,
                                        ple.history,
                                        ple.position,
                                        width,
                                        residual_width,
                                        ple_history,
                                        window.committed,
                                        window.accepted_path);
                window_ple_.reset();
            }
            for (const auto& key : deferred_index_keys_) {
                tensor_.tiled_float_af8g64(
                    device_, key.input, std::array{std::pair{key.weight, key.output}}, hidden, width);
            }
            deferred_index_keys_.clear();
            for (const auto& index : window_qsa_indices_) {
                commit_tiled_index(index, window.committed, window.accepted_path);
            }
            window_qsa_indices_.clear();
            for (const auto& kv : window_qsa_kv_) {
                if (kv.cache.scales) {
                    tensor_.commit_int8_kv_bf16(kv.tail,
                                                kv.cache.keys,
                                                kv.cache.values,
                                                *kv.cache.scales,
                                                numerical_status(),
                                                256,
                                                2,
                                                capacity_,
                                                window.committed,
                                                window.accepted_path);
                } else if (kv.cache_slots) {
                    tensor_.commit_tiled_qsa_slots(kv.cache.keys,
                                                   kv.cache.values,
                                                   kv.tail.first,
                                                   window.committed,
                                                   *window.accepted_path,
                                                   kv_width,
                                                   capacity_,
                                                   kv.tail.rows,
                                                   kv.pooled_index);
                } else {
                    tensor_.commit_bf16_kv(kv.tail,
                                           window.committed,
                                           kv.cache.keys,
                                           kv.cache.values,
                                           numerical_status(),
                                           kv_width,
                                           capacity_,
                                           window.accepted_path);
                }
            }
            window_qsa_kv_.clear();
            for (const auto [live, saved] : window_checkpoints_) {
                tensor_.restore_prefix(live, saved, window.committed, width);
            }
            for (const auto& gdn : window_gdn_) {
                tensor_.conv4_restore_prefix(gdn.qkv, gdn.old_history, gdn.history, window.committed, width, 8192);
                tensor_.kernel("qwen4_gdn_commit_window",
                               {gdn_width / 4, 1, 1},
                               128,
                               {tensor_.read(gdn.qk),
                                tensor_.read(gdn.values),
                                tensor_.read(gdn.gates),
                                tensor_.read(gdn.tentative),
                                tensor_.update(gdn.memory),
                                tensor_.read(window.committed),
                                numerical_status(),
                                tensor_.read(gdn.active_bank)},
                               {tensor_.arg(8, width)});
            }
            for (const auto& gdn : pending_gdn_) {
                tensor_.gdn_commit_f32(gdn, window.committed, 0, numerical_status(), window.accepted_path);
            }
            pending_gdn_.clear();
            if (previous_hidden_) {
                const auto rows = packed_residual ? *packed_residual : tensor_.pack_rows(residuals, residual_width);
                tensor_.select_state(rows, window.committed, *previous_hidden_, width);
            }
            // Once the accepted path is visible, independent layers can publish
            // their state concurrently. The planner still guards arena reuse.
            if (use_tree && (width == 8 || mtp_)) {
                for (size_t i = commit_begin; i < desc.nodes.size(); ++i) {
                    if (auto* op = std::get_if<graph::Kernel>(&desc.nodes[i].operation)) {
                        op->concurrent = true;
                    }
                }
            }
            if (vocabulary && (window.audit_logits || std::getenv("KS_VISION_AUDIT_DIR"))) {
                tensor_.export_output(window.device->tokens, "Verification candidates");
                if (use_tree) {
                    tensor_.export_output(*inputs.tree, "Verification ancestors");
                }
            }
            if (inputs.tree && std::getenv("KS_WORKER_CAPTURE")) {
                // Retained tapes describe the accepted path but the recurrent
                // banks still contain the prior state. Fold into private copies
                // so observing this boundary never advances live state twice.
                for (uint32_t layer = 0; layer < layers; ++layer) {
                    if (layer % 4 == 3) {
                        continue;
                    }
                    const auto p = std::format("blk.{}.", layer);
                    auto shadow = gdn_state(p, false);
                    auto copy = [&](Id source, std::string name) {
                        const auto bytes = tensor_.description.resources[source].bytes;
                        const auto id = tensor_.resource("Audit " + name, bytes);
                        tensor_.copy(source, id, bytes);
                        window.audit_state.emplace_back(name, id);
                        return tensor_.export_output(id, "Audit " + name);
                    };
                    shadow.convolution = copy(shadow.convolution, p + "GDN convolution history");
                    shadow.recurrent = copy(shadow.recurrent, p + "GDN recurrent state");
                    tensor_.materialize_gdn_tree(shadow, gdn_tape(p), 16, 32, numerical_status());
                }
            }
            desc.observables.insert(desc.observables.end(), {window.selected, window.committed});
            std::get<graph::Fill>(desc.nodes.front().operation).bytes = status_bytes_;
            inputs.graph.emplace(tensor_.compile(device_, desc, 8 * arena_budget));
            window_width_ = window_row_ = 0;
            window_checkpoints_.clear();
            window_gdn_.clear();
        }

        void output(Id residual, std::optional<Id> draft_residual) {
            const auto lm = weight("output.weight");
            const bool register_head =
                use_short_register_decode(1) && tensor_.supports_affine_vocab_head(lm, vocab, hidden);
            const auto main = mix("output_hc", residual, false, register_head);
            auto head = main.input;
            if (draft_residual) {
                const auto other = mix("mtp.output_hc", *draft_residual, false).input;
                head = tensor_.floats(2 * hidden);
                tensor_.copy(main.input, head, hidden * sizeof(float));
                tensor_.copy(other, head, hidden * sizeof(float), 0, hidden * sizeof(float));
            }
            const uint32_t count = draft_residual ? 2 : 1;
            selected_ = tensor_.resource("Selected token IDs", count * sizeof(uint32_t), Kind::output);
            if (register_head) {
                const auto packed = tensor_.pack_affine_bf16(tensor_.read(head));
                const auto projected = tensor_.affine_column_vocab_head(device_, lm, packed, vocab, hidden, count);
                logits_ = tensor_.export_output(projected, "Vocabulary logits");
            } else {
                const auto projected = tensor_.affine_fp16_vocab_head(
                    lm, tensor_.pack_affine_bf16(tensor_.read(head)), numerical_status(), vocab, hidden, count);
                logits_ = tensor_.export_output(projected, "Vocabulary logits");
            }
            for (uint32_t i = 0; i < count; ++i) {
                tensor_.argmax(tensor_.read(logits_, uint64_t{i} * vocab * 4, vocab * 4),
                               tensor_.write(selected_, i * 4, 4));
            }
            tensor_.description.observables.push_back(selected_);
        }

    public:
        Qwen4GraphPlan(const Model& model, uint32_t capacity, bool mtp, const std::filesystem::path& dflash2,
                       Qwen4KvFormat kv_format, bool trace) :
            model_(model), capacity_(capacity), mtp_(mtp), bf16_embedding_([&] {
                const auto& affine = model.qwen_text_views.at("token_embd.weight").affine;
                return affine && affine->scales.dtype == DType::bf16 && affine->biases.dtype == DType::bf16;
            }()),
            kv_format_(kv_format) {
            tensor_.configure_affine_tiles(device_.gpu_core_count(), true, false);
            const auto gate = model.qwen_text_views.find("blk.0.ffn_gate_exps.weight");
            tensor_.stage_affine_repack_sources(gate != model.qwen_text_views.end() && gate->second.affine &&
                                                gate->second.affine->bits == 8);
            tensor_.description.key = {std::format("Qwen4 model {:p}", static_cast<const void*>(&model_)),
                                       qwen4_graph_math,
                                       graph_profile("qwen4-tensor"),
                                       device_.graph_device_generation(),
                                       1,
                                       capacity,
                                       graph::OutputMode::prefix};
            tensor_.description.group_independent_kernels = false;
            affine_model_ = bool(model.qwen_text_views.at("output.weight").affine);
            position_ = tensor_.resource("Token position", sizeof(uint32_t), Kind::input);
            embedding_ = tensor_.floats(hidden, "Token embedding", Kind::input);
            ple_input_ = tensor_.floats(hidden, "N-gram embedding", Kind::input);
            if (mtp && capacity > 1) {
                second_position_ = tensor_.resource("Second token position", sizeof(uint32_t), Kind::input);
                second_embedding_ = tensor_.floats(hidden, "Second token embedding", Kind::input);
                second_ple_ = tensor_.floats(hidden, "Second N-gram embedding", Kind::input);
            }
            status_ = state("Numerical status", sizeof(uint32_t));
            tensor_.zero(status_);
            tensor_.description.observables.push_back(status_);
            std::vector<float> phases(capacity * 64);
            for (uint32_t pos = 0; pos < capacity; ++pos) {
                for (uint32_t j = 0; j < 32; ++j) {
                    const double angle = double(pos) * std::pow(1e7, -2.0 * double(j) / 64);
                    phases[pos * 64 + 2 * j] = static_cast<float>(std::cos(angle));
                    phases[pos * 64 + 2 * j + 1] = static_cast<float>(std::sin(angle));
                }
            }
            phases_ = tensor_.position_table(device_, "RoPE phases", std::as_bytes(std::span(phases)));
            {
                std::vector<float> frequencies(32 + 3 * capacity);
                for (uint32_t i = 0; i < 32; ++i) {
                    frequencies[i] = std::pow(1e7f, -float(i) / 32);
                }
                rope_inverse_frequencies_ = tensor_.position_table(
                    device_, "Target RoPE inverse frequencies", std::as_bytes(std::span(frequencies)));
            }
            {
                // A single sequence owns its cache. Its logical pages currently map to consecutive physical pages.
                std::vector<uint32_t> pages((capacity - 1) / qsa_physical_page_rows + 1);
                std::iota(pages.begin(), pages.end(), 0u);
                qsa_pages_ = MetalTensorGraphBuilder::VectorGqaPages{
                    tensor_.constant("QSA page table", std::as_bytes(std::span(pages))), qsa_physical_page_rows};
            }
            if (!dflash2.empty()) {
                dflash2_.emplace(dflash2, policy().apple9_register());
                dflash2_->bind(tensor_, capacity);
            }
            device_ngrams_ = device_ngram_layout();
            device_mtp_head_ = mtp_ && capacity_ > 1 && use_retained_gdn() &&
                               tensor_.supports_affine_vocab_head(weight("output.weight"), vocab, hidden);
            // Bind the same N-gram shards to the initial graph so the first
            // verification window does not have to establish GPU residency.
            const auto host_embedding = embedding_, host_ngram = ple_input_;
            if (device_ngrams_ && (!mtp_ || device_mtp_head_)) {
                const auto begin = tensor_.description.nodes.size();
                decode_token_ = tensor_.resource("Decode token", 4, Kind::input);
                decode_history_ = tensor_.resource("Decode predecessors", 8, Kind::input);
                embedding_ = tensor_.gather_affine_rows_f32(
                    weight("token_embd.weight"), *decode_token_, numerical_status(), vocab, hidden, 1);
                ple_input_ = draft_ngram_rows(*decode_token_, *decode_history_, 1);
                gathered_.emplace(
                    GatherInputs{begin, tensor_.description.nodes.size(), embedding_, ple_input_, {}, {}});
            }
            std::optional<Id> draft_residual;
            if (mtp_) {
                previous_hidden_ = state("MTP previous residual", residual_width * sizeof(float));
                draft_residual = draft();
            }
            const auto residual = residual_input(embedding_);
            start_dflash_capture(1);
            for (uint32_t i = 0; i < layers; ++i) {
                layer(i, residual, i % 4 == 3);
            }
            embedding_ = host_embedding;
            ple_input_ = host_ngram;
            clear_gdn_decision();
            append_dflash_context(position_, 1);
            if (previous_hidden_) {
                tensor_.copy(residual, *previous_hidden_, residual_width * sizeof(float));
            }
            auto prefix = tensor_.description;
            output(residual, draft_residual);
            tensor_.description.key.output = graph::OutputMode::selected;
            prefix.resources[status_].bytes = status_bytes_;
            std::get<graph::Fill>(prefix.nodes.front().operation).bytes = status_bytes_;
            std::get<graph::Fill>(tensor_.description.nodes.front().operation).bytes = status_bytes_;
            auto reset = prefix;
            reset.key.execution_profile = "qwen4-tensor-reset-v1";
            reset.nodes.clear();
            reset.statuses.clear();
            reset.observables = state_;
            for (const auto id : state_) {
                reset.nodes.push_back({"Reset Qwen4 state", graph::Fill{id, 0, reset.resources[id].bytes, 0}, {}});
            }
            for (const auto& [label, id] : named_state_) {
                if (id != status_) {
                    persistent_.emplace_back(label, id);
                }
            }
            for (Id id = 0; id < prefix.resources.size(); ++id) {
                const auto& label = prefix.resources[id].label;
                if (label.starts_with("DFlash2 BF16 ") && prefix.resources[id].kind == Kind::state) {
                    persistent_.emplace_back(std::format("{} {}", label, id), id);
                }
            }
            prefix_.emplace(tensor_.compile(device_, std::move(prefix), arena_budget));
            decode_.emplace(tensor_.compile(device_, tensor_.description, arena_budget));
            reset_.emplace(tensor_.compile(device_, std::move(reset), arena_budget));

            if (mtp_ && capacity_ > 1) {
                verification_plans(std::move(tensor_.description), trace);
            }
        }

        uint32_t prefill_width() const noexcept {
            return std::min(capacity_, prefill_chunk_width);
        }

        bool supports_device_prefill() const {
            return device_ngrams_ && !mtp_ && supports_packed_prefix() && has_q8_ple_projections();
        }

        uint32_t prefill_ngram_bits(uint32_t) const {
            return supports_packed_prefix() && has_q8_ple_projections() ? packed_ngram_bits() : 0;
        }

        bool supports_prefill_tail(uint32_t rows) {
            return rows && rows <= capacity_ && supports_packed_prefix();
        }

        Qwen4GraphStep prefix_wide(uint32_t position, std::span<const Qwen4GraphInput> values,
                                   Qwen4PrefillNgrams ngrams, bool select_tail = false, bool capture = false) {
            settle_draft();
            const auto width = values.size();
            require(width && width <= prefill_chunk_width && supports_prefill_tail(static_cast<uint32_t>(width)) &&
                        position <= capacity_ && width <= capacity_ - position,
                    ErrorCode::invalid_argument,
                    "Qwen4 prefill block width");
            runtime::memory.dispatched_width(uint32_t(width));
            auto& prefill = prefill_plans_[select_tail ? 2 : width == prefill_chunk_width ? 0 : 1];
            const bool raw = !ngrams.rows.empty();
            const bool device = !ngrams.token_ids.empty();
            require(!device || (!raw && supports_device_prefill() && ngrams.token_ids.size() == width &&
                                std::ranges::all_of(ngrams.token_ids, [](auto id) { return id < vocab; })),
                    ErrorCode::invalid_argument,
                    "Qwen4 prefill token IDs");
            if (raw) {
                require(ngrams.bits == 4 || ngrams.bits == 8, ErrorCode::invalid_argument, "Qwen4 N-gram code width");
                const auto row_bytes = Qwen4PrefillNgrams::row_bytes(ngrams.bits);
                const auto count = ngrams.rows.size() / row_bytes;
                require(ngrams.rows.size() % row_bytes == 0 && count <= width * 16 &&
                            ngrams.indices.size() == width * 16 && std::isfinite(ngrams.scale) &&
                            std::ranges::all_of(ngrams.indices, [count](auto index) { return index < count; }),
                        ErrorCode::invalid_argument,
                        "Qwen4 packed N-gram inputs");
            }
            const bool sparse = DispatchPolicy::sparse(position, width, qsa_page_rows);
            if (prefill.positions.size() != width || prefill.sparse_qsa != sparse ||
                prefill.token_ids.has_value() != device) {
                prefill = {};
            }
            prefill.sparse_qsa = sparse;
            if (!prefill.graph) {
                wide_prefix_plan(prefill,
                                 static_cast<uint32_t>(width),
                                 position + width <= ordered_sdpa_capacity,
                                 raw ? ngrams.bits : 0u,
                                 select_tail,
                                 device);
            }
            DispatchPolicy::use(
                prefill.graph->plan().key(), position, static_cast<uint32_t>(width), static_cast<uint32_t>(width));
            require(raw == prefill.raw_ngrams.has_value() && (!raw || ngrams.bits == prefill.raw_ngrams->bits),
                    ErrorCode::invalid_argument,
                    "Qwen4 N-gram graph inputs");
            std::vector<uint32_t> positions(width);
            std::vector<MetalGraphInput> inputs;
            inputs.reserve(device ? 3 : 3 * width);
            if (device) {
                inputs.push_back({*prefill.token_ids, 0, std::as_bytes(ngrams.token_ids)});
                inputs.push_back({*prefill.predecessors, 0, std::as_bytes(std::span(ngrams.history))});
            }
            for (size_t i = 0; i < values.size(); ++i) {
                if (!prefill.use_first_position || !i) {
                    positions[i] = position + static_cast<uint32_t>(i);
                    inputs.push_back({prefill.positions[i], 0, std::as_bytes(std::span(&positions[i], 1))});
                }
                if (device) {
                    break;
                }
                inputs.push_back({prefill.embeddings[i], 0, std::as_bytes(values[i].embedding)});
                if (!raw) {
                    inputs.push_back({prefill.ngrams[i], 0, std::as_bytes(values[i].ngram)});
                }
            }
            if (raw) {
                const auto& packed = *prefill.raw_ngrams;
                inputs.push_back({packed.rows, 0, ngrams.rows});
                inputs.push_back({packed.indices, 0, std::as_bytes(ngrams.indices)});
                inputs.push_back({packed.scale, 0, std::as_bytes(std::span(&ngrams.scale, 1))});
            }
            Qwen4GraphStep result;
            if (select_tail) {
                const auto reads = std::array{MetalGraphRead{*prefill.tail_selected, 0, 4},
                                              MetalGraphRead{*prefill.tail_logits, 0, vocab * sizeof(float)}};
                const auto output = tensor_graph_take(prefill.graph->execute(
                    prefill.graph->plan().key(), inputs, std::span(reads).first(capture ? 2 : 1)));
                std::memcpy(&result.selected, output[0].data(), 4);
                if (capture) {
                    result.logits.resize(vocab);
                    std::memcpy(result.logits.data(), output[1].data(), vocab * sizeof(float));
                }
            } else {
                tensor_graph_take(prefill.graph->execute(prefill.graph->plan().key(), inputs, {}));
            }
            return result;
        }

        bool supports_verification() const noexcept {
            return dflash2_.has_value() || (propose_.has_value() && verify_.has_value());
        }

        bool supports_adaptive_verification() const noexcept {
            return dflash2_.has_value() || continue_draft_.has_value();
        }

        bool parallel_draft() const noexcept {
            return dflash2_.has_value();
        }

        uint32_t parallel_draft_depth_limit() const noexcept {
            return use_short_register_decode(1) && supports_device_draft_window()
                       ? Qwen4GraphBackend::max_tree_rows - 1
                       : Qwen4GraphBackend::dflash2_proposal_count;
        }

        bool supports_device_draft_window() const noexcept {
            return device_ngrams_ && (dflash2_ || device_mtp_head_);
        }

        Qwen4DeviceDraftBatch
        verify_device_draft_window(uint32_t position, uint32_t anchor, uint32_t width,
                                   std::array<uint32_t, 2> predecessors, std::span<const uint32_t> eog,
                                   Qwen4DraftVocabulary vocabulary, const Qwen4LookupChain& chain, uint32_t tree_rows) {
            const auto mode = static_cast<size_t>(vocabulary);
            const auto max_rows = mtp_ ? 3u : Qwen4GraphBackend::max_tree_rows;
            require(supports_device_draft_window() && width >= 2 && width <= max_rows && position <= capacity_ &&
                        width <= capacity_ - position && anchor < vocab && mode < 3,
                    ErrorCode::invalid_argument,
                    "Qwen4 device draft window shape");
            const bool dense_history = sparse_history() && position + width <= qsa_dense_limit;
            // Reuse an already warm verification tree for the tail. Bound
            // physical slots by KV capacity and keep the same QSA regime.
            const uint32_t limit = width;
            if (dflash2_ && tree_rows == 8 && width < tree_rows && capacity_ - position >= tree_rows &&
                dense_history == (sparse_history() && position + tree_rows <= qsa_dense_limit)) {
                const auto& full = device_verify_windows_[dense_history][mode][tree_rows - 1];
                if (full.inputs.graph && full.inputs.tree) {
                    width = tree_rows;
                }
            }
            runtime::memory.dispatched_width(width);
            auto& window = device_verify_windows_[dense_history][mode][width - 1];
            const bool reuse = pending_draft_ && pending_draft_->window == &window &&
                               pending_draft_->anchor == anchor && pending_draft_->position == position;
            if (!reuse) {
                settle_draft();
            }
            if (!window.inputs.graph) {
                verification_window_plan(window, width, dense_history, vocabulary);
            }
            if (window.ahead && !reuse) {
                std::memcpy(tensor_.idle_state(device_, window.first).data(), &position, 4);
                std::memcpy(tensor_.idle_state(device_, window.next_anchor).data(), &anchor, 4);
                tensor_graph_take(window.ahead->execute(window.ahead->plan().key(), {}, {}));
            }
            const bool tree = window.inputs.tree.has_value();
            const auto& device = *window.device;
            std::array<uint32_t, eog_words> eog_mask{};
            for (const auto id : eog) {
                if (id < vocab) {
                    eog_mask[id / 32] |= uint32_t{1} << (id % 32);
                }
            }
            std::array<uint32_t, Qwen4GraphBackend::max_tree_rows> positions;
            std::array<MetalGraphInput, Qwen4GraphBackend::max_tree_rows + 4> input;
            auto& graph = *window.inputs.graph;
            const auto placements = graph.plan().placements();
            uint32_t count = 0;
            for (uint32_t i = 0; i < width; ++i) {
                if (!placements[window.inputs.positions[i]].first_use) {
                    continue;
                }
                positions[i] = position + i;
                input[count++] = {window.inputs.positions[i], 0, std::as_bytes(std::span(&positions[i], 1))};
            }
            input[count++] = {device.anchor, 0, std::as_bytes(std::span(&anchor, 1))};
            input[count++] = {device.predecessors, 0, std::as_bytes(std::span(predecessors))};
            const TreeInput tree_input{chain, limit};
            if (tree) {
                input[count++] = {device.lookup, 0, std::as_bytes(std::span(&tree_input, 1))};
            }
            input[count++] = {device.eog, 0, std::as_bytes(std::span(eog_mask))};
            std::vector<MetalGraphRead> reads{
                MetalGraphRead{window.committed, 0, sizeof(uint32_t)},
                MetalGraphRead{window.path_output.value_or(window.selected), 0, width * sizeof(uint32_t)},
                MetalGraphRead{device.length, 0, (tree ? 4u : 1u) * sizeof(uint32_t)}};
            auto* trace = runtime::VerificationTrace::active;
            const bool read_logits = window.audit_logits && (trace || std::getenv("KS_VISION_AUDIT"));
            if (read_logits) {
                reads.push_back({*window.audit_logits, 0, size_t(width) * vocab * 4});
                if (tree) {
                    reads.push_back({*window.accepted_path, 0, width * 4});
                }
            }
            const auto capture_begin = reads.size();
            if (trace) {
                require(window.audit_logits.has_value(), ErrorCode::unsupported, "Missing verification head");
                reads.push_back({device.tokens, 0, width * 4});
                if (tree) {
                    reads.push_back({*window.inputs.tree, 0, width * 16});
                }
                for (auto& [label, id] : window.audit_state) {
                    reads.push_back({id, 0, tensor_.description.resources[id].bytes});
                }
            }
            auto ticket = tensor_graph_take(graph.submit(graph.plan().key(),
                                                         std::span(input).first(count),
                                                         reads,
                                                         window.draft_submit_before,
                                                         reuse ? &pending_draft_->ticket : nullptr));
            // The head is queued behind its draft. Retire the previous lease
            // only now, while the GPU can already start verification.
            if (reuse) {
                settle_draft();
            }
            std::optional<MetalGraphTicket> next;
            if (window.ahead && limit == width && capacity_ - position >= 2 * width) {
                auto& tail = *window.ahead;
                next.emplace(tensor_graph_take(tail.submit(tail.plan().key(), {}, {}, {}, &ticket)));
            }
            const auto raw = tensor_graph_take(ticket.wait());
            uint32_t committed, length;
            std::memcpy(&committed, raw[0].data(), sizeof(committed));
            std::memcpy(&length, raw[2].data(), sizeof(length));
            require(committed && committed <= limit && committed <= length && length <= width,
                    ErrorCode::numerical,
                    "Qwen4 invalid device draft commit length");
            DispatchPolicy::use(graph.plan().key(), position, width, length);
            if (std::getenv("KS_VISION_AUDIT_DIR")) {
                std::fprintf(stderr, "audit tree physical=%u valid=%u committed=%u\n", width, length, committed);
            }
            if (trace) {
                size_t cursor = capture_begin;
                trace->tokens.resize(length);
                std::memcpy(trace->tokens.data(), raw[cursor++].data(), length * 4);
                trace->append(std::span(raw[3]).first(size_t(length) * vocab * 4));
                require(trace->tokens.front() == anchor, ErrorCode::numerical, "Verification anchor");
                if (tree) {
                    const auto& nodes = raw[cursor++];
                    trace->parents.resize(length);
                    for (uint32_t i = 1; i < length; ++i) {
                        std::memcpy(&trace->parents[i], nodes.data() + 16 * i + 4, 4);
                    }
                    trace->accepted.resize(committed);
                    std::memcpy(trace->accepted.data(), raw[4].data(), 4 * committed);
                } else {
                    trace->chain({}, committed);
                }
                for (auto& [label, id] : window.audit_state) {
                    trace->shadow.emplace(label, raw[cursor++]);
                }
            }
            Qwen4DeviceDraftBatch result;
            result.proposed = length - 1;
            result.verification.physical_rows = width;
            result.verification.valid_rows = length;
            result.verification.draft_depth = length - 1;
            if (tree) {
                std::memcpy(&result.lookup_rows, raw[2].data() + 4, 4);
                std::memcpy(&result.lookup_agreements, raw[2].data() + 8, 4);
                std::memcpy(&result.verification.draft_depth, raw[2].data() + 12, 4);
                require(result.verification.draft_depth < length, ErrorCode::numerical, "Invalid verification depth");
            }
            result.verification.steps.resize(committed);
            for (uint32_t i = 0; i < committed; ++i) {
                if (read_logits) {
                    uint32_t index = i;
                    if (tree) {
                        std::memcpy(&index, raw[4].data() + 4 * i, 4);
                    }
                    require(index < width, ErrorCode::numerical, "Verification path index");
                    auto& logits = result.verification.steps[i].logits;
                    logits.resize(vocab);
                    std::memcpy(logits.data(), raw[3].data() + size_t(index) * vocab * 4, vocab * 4);
                }
                std::memcpy(
                    &result.verification.steps[i].selected, raw[1].data() + i * sizeof(uint32_t), sizeof(uint32_t));
            }
            if (next) {
                pending_draft_.emplace(
                    std::move(*next), &window, position + committed, result.verification.steps.back().selected);
            }
            return result;
        }

        std::array<uint32_t, Qwen4Dflash2::rows - 1>
        propose_block(uint32_t position, uint32_t anchor, std::span<const float> embedding, std::span<const float> mask,
                      Qwen4DraftVocabulary vocabulary) {
            settle_draft();
            const auto mode = static_cast<size_t>(vocabulary);
            require(dflash2_.has_value() && position < capacity_ && anchor < vocab && mode < dflash_proposals_.size(),
                    ErrorCode::invalid_argument,
                    "Qwen4 DFlash2 proposal input");
            auto& proposal = dflash_proposals_[mode];
            if (!proposal.graph) {
                constexpr std::array names{"full", "multilingual", "narrow"};
                begin_variant(std::format("qwen4-dflash2-propose-{}", names[mode]));
                proposal.anchor = tensor_.resource("DFlash2 anchor token", sizeof(uint32_t), Kind::input);
                if (!dflash2_->has_mask()) {
                    proposal.mask = tensor_.floats(hidden, "DFlash2 mask embedding", Kind::input);
                }
                proposal.selected = dflash2_->propose(tensor_,
                                                      device_,
                                                      position_,
                                                      proposal.anchor,
                                                      embedding_,
                                                      proposal.mask,
                                                      weight("output.weight"),
                                                      vocabulary,
                                                      numerical_status());
                auto& desc = tensor_.description;
                std::get<graph::Fill>(desc.nodes.front().operation).bytes = status_bytes_;
                proposal.graph.emplace(tensor_.compile(device_, desc, arena_budget));
            }
            const std::array inputs{MetalGraphInput{position_, 0, std::as_bytes(std::span(&position, 1))},
                                    MetalGraphInput{proposal.anchor, 0, std::as_bytes(std::span(&anchor, 1))},
                                    MetalGraphInput{embedding_, 0, std::as_bytes(embedding)},
                                    MetalGraphInput{proposal.mask.value_or(embedding_), 0, std::as_bytes(mask)}};
            std::array<uint32_t, Qwen4Dflash2::rows - 1> selected;
            const std::array reads{MetalGraphRead{proposal.selected, 0, sizeof(selected)}};
            const auto raw = tensor_graph_take(proposal.graph->execute(
                proposal.graph->plan().key(), std::span(inputs).first(proposal.mask ? 4 : 3), reads));
            std::memcpy(selected.data(), raw.front().data(), sizeof(selected));
            return selected;
        }

        uint32_t propose(uint32_t position, std::span<const float> embedding, bool continuation = false) {
            settle_draft();
            auto& plan = continuation ? *continue_draft_ : *propose_;
            const std::array inputs{MetalGraphInput{position_, 0, std::as_bytes(std::span(&position, 1))},
                                    MetalGraphInput{embedding_, 0, std::as_bytes(embedding)}};
            const std::array reads{MetalGraphRead{draft_selected_, 0, sizeof(uint32_t)}};
            const auto raw = tensor_graph_take(plan.execute(plan.plan().key(), inputs, reads));
            uint32_t token;
            std::memcpy(&token, raw[0].data(), sizeof(token));
            return token;
        }

        Qwen4VerificationBatch
        verify_window(uint32_t position, std::span<const Qwen4GraphInput> values, std::span<const uint32_t> proposals) {
            settle_draft();
            const auto width = static_cast<uint32_t>(values.size());
            require(supports_adaptive_verification() && width && width <= verify_windows_.size() &&
                        proposals.size() + 1 == width && position <= capacity_ && width <= capacity_ - position,
                    ErrorCode::invalid_argument,
                    "Qwen4 verification window shape");
            runtime::memory.dispatched_width(width);
            // The last tentative row determines whether this whole window can use contiguous attention.
            // Even the contiguous variant appends index keys for the eventual sparse windows.
            const bool dense_history = sparse_history() && position + width <= qsa_dense_limit;
            auto& windows = dense_history ? dense_verify_windows_ : verify_windows_;
            auto& window = windows[width - 1];
            if (!window.inputs.graph) {
                verification_window_plan(window, width, dense_history);
            }
            auto& prefill = window.inputs;
            uint32_t dummy = 0;
            if (proposals.empty()) {
                proposals = std::span(&dummy, 1);
            }
            std::array<uint32_t, Qwen4GraphBackend::max_draft_depth + 1> positions;
            std::vector<MetalGraphInput> input;
            input.reserve(3 * width + 1);
            for (uint32_t i = 0; i < width; ++i) {
                positions[i] = position + i;
                if (prefill.graph->plan().placements()[prefill.positions[i]].first_use) {
                    input.push_back({prefill.positions[i], 0, std::as_bytes(std::span(&positions[i], 1))});
                }
                input.push_back({prefill.embeddings[i], 0, std::as_bytes(values[i].embedding)});
                input.push_back({prefill.ngrams[i], 0, std::as_bytes(values[i].ngram)});
            }
            input.push_back({window.proposals, 0, std::as_bytes(proposals)});
            const std::array reads{MetalGraphRead{window.committed, 0, sizeof(uint32_t)},
                                   MetalGraphRead{window.selected, 0, width * sizeof(uint32_t)},
                                   MetalGraphRead{window.audit_logits.value_or(0), 0, size_t(width) * vocab * 4}};
            auto* trace = runtime::VerificationTrace::active;
            const bool audit = window.audit_logits && std::getenv("KS_VISION_AUDIT");
            if (trace || audit) {
                require(window.audit_logits.has_value(), ErrorCode::unsupported, "Missing MTP verification head");
            }
            std::span<const MetalGraphRead> outputs = std::span(reads).first(trace || audit ? 3 : 2);
            std::vector<MetalGraphRead> capture;
            if (trace && !window.audit_state.empty()) {
                capture.assign(outputs.begin(), outputs.end());
                for (const auto& [label, id] : window.audit_state) {
                    capture.push_back({id, 0, tensor_.description.resources[id].bytes});
                }
                outputs = capture;
            }
            auto raw = tensor_graph_take(prefill.graph->execute(prefill.graph->plan().key(), input, outputs));
            uint32_t committed;
            std::memcpy(&committed, raw[0].data(), sizeof(committed));
            require(committed && committed <= width, ErrorCode::numerical, "Qwen4 invalid device commit length");
            DispatchPolicy::use(prefill.graph->plan().key(), position, width, width);
            if (trace) {
                trace->chain(proposals.first(width - 1), committed);
                trace->append(raw[2]);
                size_t cursor = reads.size();
                for (const auto& [label, id] : window.audit_state) {
                    trace->shadow.emplace(label, std::move(raw[cursor++]));
                }
            }
            Qwen4VerificationBatch result;
            result.steps.resize(committed);
            for (uint32_t i = 0; i < committed; ++i) {
                std::memcpy(&result.steps[i].selected, raw[1].data() + i * sizeof(uint32_t), sizeof(uint32_t));
                if (audit) {
                    result.steps[i].logits.resize(vocab);
                    std::memcpy(result.steps[i].logits.data(), raw[2].data() + size_t(i) * vocab * 4, vocab * 4);
                }
            }
            return result;
        }

        Qwen4Verification verify(uint32_t position, std::array<Qwen4GraphInput, 2> values, uint32_t candidate,
                                 bool allow_bonus, bool capture) {
            settle_draft();
            runtime::memory.dispatched_width(2);
            if (allow_bonus && !capture && use_retained_gdn()) {
                auto batch = verify_window(position, values, std::span(&candidate, 1));
                return {std::move(batch.steps.front()),
                        batch.steps.size() == 2 ? std::optional(std::move(batch.steps.back())) : std::nullopt,
                        0};
            }
            const uint32_t second = position + 1, allow = allow_bonus;
            const auto word = [](const uint32_t& value) { return std::as_bytes(std::span(&value, 1)); };
            const std::array inputs{MetalGraphInput{position_, 0, word(position)},
                                    MetalGraphInput{embedding_, 0, std::as_bytes(values[0].embedding)},
                                    MetalGraphInput{ple_input_, 0, std::as_bytes(values[0].ngram)},
                                    MetalGraphInput{second_position_, 0, word(second)},
                                    MetalGraphInput{second_embedding_, 0, std::as_bytes(values[1].embedding)},
                                    MetalGraphInput{second_ple_, 0, std::as_bytes(values[1].ngram)},
                                    MetalGraphInput{proposal_, 0, word(candidate)},
                                    MetalGraphInput{allow_bonus_, 0, word(allow)}};
            const std::array reads{MetalGraphRead{accepted_, 0, sizeof(uint32_t)},
                                   MetalGraphRead{verified_selected_[0], 0, sizeof(uint32_t)},
                                   MetalGraphRead{verified_selected_[1], 0, sizeof(uint32_t)},
                                   MetalGraphRead{verified_logits_[0], 0, vocab * sizeof(float)},
                                   MetalGraphRead{verified_logits_[1], 0, vocab * sizeof(float)}};
            auto* trace = runtime::VerificationTrace::active;
            const bool audit_pair = std::getenv("KS_VISION_AUDIT");
            const auto raw = tensor_graph_take(verify_->execute(
                verify_->plan().key(), inputs, std::span(reads).first(capture || audit_pair || trace ? 5 : 3)));
            uint32_t accepted;
            std::memcpy(&accepted, raw[0].data(), sizeof(accepted));
            if (trace) {
                trace->chain(std::span(&candidate, 1), accepted ? 2 : 1);
                trace->append(raw[3]);
                trace->append(raw[4]);
            }
            const auto step = [&](size_t i) {
                Qwen4GraphStep result;
                std::memcpy(&result.selected, raw[1 + i].data(), sizeof(result.selected));
                if (capture || audit_pair) {
                    result.logits.resize(vocab);
                    std::memcpy(result.logits.data(), raw[3 + i].data(), reads[3 + i].bytes);
                }
                return result;
            };
            if (!trace_anchor_.empty()) {
                anchor_cursor_ = accepted ? std::optional(position + 1) : std::nullopt;
            }
            return {step(0), accepted ? std::optional(step(1)) : std::nullopt, 0};
        }

        bool supports_token_input() const {
            return decode_token_.has_value();
        }

        Qwen4GraphStep
        consume(uint32_t position, std::span<const float> embedding, std::span<const float> ple, bool select,
                bool capture, std::optional<uint32_t> token = {}, std::array<uint32_t, 2> history = {}) {
            settle_draft();
            require(!token || supports_token_input(), ErrorCode::invalid_argument, "Qwen4 decode input mode");
            const bool host_vectors = !token && gathered_.has_value();
            auto& graph = host_vectors ? raw_input_graph(select) : (select ? *decode_ : *prefix_);
            DispatchPolicy::use(graph.plan().key(), position, 1, 1);
            const std::array inputs{
                MetalGraphInput{position_, 0, std::as_bytes(std::span(&position, 1))},
                MetalGraphInput{host_vectors ? gathered_->embedding : decode_token_.value_or(embedding_),
                                0,
                                token ? std::as_bytes(std::span(&*token, 1)) : std::as_bytes(embedding)},
                MetalGraphInput{host_vectors ? gathered_->ngram : decode_history_.value_or(ple_input_),
                                0,
                                token ? std::as_bytes(std::span(history)) : std::as_bytes(ple)}};
            const std::array reads{MetalGraphRead{selected_, 0, (mtp_ ? 2u : 1u) * 4},
                                   MetalGraphRead{logits_, 0, vocab * 4}};
            auto raw = tensor_graph_take(graph.execute(graph.plan().key(),
                                                       inputs,
                                                       std::span(reads).first(capture  ? 2
                                                                              : select ? 1
                                                                                       : 0)));
            Qwen4GraphStep result;
            if (select) {
                std::array<uint32_t, 2> ids{};
                std::memcpy(ids.data(), raw[0].data(), reads[0].bytes);
                require(
                    ids[0] < vocab && (!mtp_ || ids[1] < vocab), ErrorCode::numerical, "Qwen4 invalid Metal argmax");
                result.selected = ids[0];
                if (mtp_) {
                    result.draft = ids[1];
                }
            }
            if (capture) {
                result.logits.resize(vocab);
                std::memcpy(result.logits.data(), raw[1].data(), reads[1].bytes);
            }
            return result;
        }

        // Freeze the list after initial binding. Later graphs add status buffers and
        // scratch counters, neither of which belongs to a committed sequence.
        std::vector<std::pair<std::string, Id>> persistent_;

        // Physical cache addresses stay linear. Only rotary phase lookups use the mixed grid.
        std::vector<float> scalar_phases_;
        void visual_positions(std::span<const Qwen4VisualSpan> spans) {
            settle_draft();
            auto* freq = reinterpret_cast<float*>(tensor_.idle_state(device_, *rope_inverse_frequencies_).data());
            auto* phases = reinterpret_cast<float*>(tensor_.idle_state(device_, phases_).data());
            if (scalar_phases_.empty()) {
                scalar_phases_.assign(phases, phases + size_t(capacity_) * 64);
            }
            freq[0] = spans.empty() ? 1.f : -1.f;
            uint32_t logical = 0, base = 0;
            auto row = [&](uint32_t t, uint32_t h, uint32_t w) {
                uint32_t coords[] = {t, h, w};
                for (int k = 0; k < 3; ++k) {
                    freq[32 + 3 * logical + k] = float(coords[k]);
                }
                for (unsigned j = 0; j < 32; ++j) {
                    const auto offset = coords[j % 3] * 64 + 2 * j;
                    std::memcpy(phases + logical * 64 + 2 * j, scalar_phases_.data() + offset, 2 * sizeof(float));
                }
                ++logical;
            };
            auto text_until = [&](uint32_t end) {
                std::memcpy(
                    phases + logical * 64, scalar_phases_.data() + base * 64, (end - logical) * 64 * sizeof(float));
                while (logical < end) {
                    std::fill_n(freq + 32 + logical * 3, 3, float(base));
                    ++logical;
                    ++base;
                }
            };
            for (const auto& v : spans) {
                text_until(v.start);
                for (unsigned h = 0; h < v.h; ++h) {
                    for (unsigned w = 0; w < v.w; ++w) {
                        row(base, base + h, base + w);
                    }
                }
                base += std::max(v.h, v.w);
            }
            text_until(capacity_);
            if (!spans.empty() && std::getenv("KS_VISION_AUDIT")) {
                runtime::check_visual_positions(
                    spans, {freq + 32, size_t(capacity_) * 3}, {phases, size_t(capacity_) * 64}, scalar_phases_);
            }
        }

        auto state_views(uint32_t cursor, bool anchor = false) {
            settle_draft();
            require(cursor && cursor <= capacity_, ErrorCode::bounds, "Qwen4 snapshot cursor");
            std::vector<std::pair<std::string, std::span<std::byte>>> views;
            for (const auto& [name, id] : persistent_) {
                const auto source = anchor && trace_anchor_.contains(id) ? trace_anchor_.at(id) : id;
                auto bytes = tensor_.idle_state(device_, source);
                size_t length = bytes.size();
                if (name.ends_with("QSA index keys")) {
                    length = size_t(cursor) * 128 * 2;
                } else if (name.ends_with("QSA index cache")) {
                    length = size_t((cursor + 3) / 4) * 128 * 2;
                } else if (name.ends_with("QSA key cache") || name.ends_with("QSA value cache") ||
                           name.ends_with("QSA key scales") || name.ends_with("QSA value scales")) {
                    length = bytes.size() / capacity_ * cursor;
                }
                require(length && length <= bytes.size(), ErrorCode::bounds, "Qwen4 checkpoint extent");
                views.emplace_back(name, bytes.first(length));
            }
            return views;
        }

        void trace_state(uint32_t cursor, bool anchor, const Qwen4TraceSink& sink) {
            require(!anchor || anchor_cursor_ == cursor, ErrorCode::invalid_argument, "No trace anchor");
            std::vector<std::byte> active;
            for (const auto& [name, bytes] : state_views(cursor, anchor)) {
                // Only complete groups have a pooled key. Unused rows may already belong to the bonus.
                if (name.ends_with("QSA index cache")) {
                    if (cursor >= 4) {
                        sink(name, bytes.first(size_t(cursor / 4) * 128 * 2));
                    }
                } else if (name.ends_with("GDN recurrent state") &&
                           bytes.size() == 2 * gdn_width * gdn_dim * sizeof(float)) {
                    // The inactive bank can contain a rejected proposal. Export only
                    // the live FP32 heads in the same order as single-bank decode.
                    const auto prefix = name.substr(0, name.size() - std::string_view("GDN recurrent state").size());
                    const auto bank = named_state_.at(prefix + "GDN active bank");
                    auto flags = tensor_.idle_state(
                        device_, anchor && trace_anchor_.contains(bank) ? trace_anchor_.at(bank) : bank);
                    constexpr size_t head_bytes = gdn_dim * gdn_dim * sizeof(float);
                    active.resize(bytes.size() / 2);
                    for (size_t head = 0; head < gdn_width / gdn_dim; ++head) {
                        uint32_t index;
                        std::memcpy(&index, flags.data() + head * sizeof(index), sizeof(index));
                        require(index < 2, ErrorCode::numerical, "Invalid GDN bank");
                        std::memcpy(active.data() + head * head_bytes,
                                    bytes.data() + index * active.size() + head * head_bytes,
                                    head_bytes);
                    }
                    sink(name, active);
                } else if (!name.ends_with("GDN tree tape") && name != "GDN accepted tree mask and tape bank") {
                    sink(name, bytes);
                }
            }
        }

        Qwen4State checkpoint(uint32_t cursor, uint64_t budget) {
            const auto views = state_views(cursor);
            for (const auto& item : views) {
                require(item.second.size() <= budget, ErrorCode::resource_limit, "Qwen4 snapshot budget");
                budget -= item.second.size();
            }
            Qwen4State blocks;
            for (const auto& [name, view] : views) {
                blocks.push_back({name, {view.begin(), view.end()}});
            }
            return blocks;
        }

        void restore(uint32_t cursor, std::span<const Qwen4StateBlock> blocks) {
            const auto views = state_views(cursor);
            require(views.size() == blocks.size(), ErrorCode::invalid_format, "Qwen4 checkpoint count");
            for (size_t i = 0; i < views.size(); ++i) {
                require(views[i].first == blocks[i].name && views[i].second.size() == blocks[i].data.size(),
                        ErrorCode::invalid_format,
                        "Qwen4 checkpoint layout");
            }
            // A restored sequence can reach the same cursor as an earlier trace pair.
            // Invalidate only after the layout checks so a rejected restore preserves live state.
            anchor_cursor_.reset();
            for (size_t i = 0; i < views.size(); ++i) {
                std::memcpy(views[i].second.data(), blocks[i].data.data(), blocks[i].data.size());
            }
        }

        void reset() {
            anchor_cursor_.reset();
            settle_draft();
            tensor_graph_take(reset_->execute(reset_->plan().key(), {}, {}));
        }

        bool failed() const noexcept {
            return device_.failed();
        }
    };

    class MetalQwen4Graph final : public Qwen4GraphBackend {
        const Model* model_ = nullptr;
        uint32_t capacity_ = 0;
        bool mtp_ = false;
        std::unique_ptr<Qwen4GraphPlan> plan_;
        std::filesystem::path dflash2_;
        Qwen4KvFormat kv_format_;
        bool trace_;

    public:
        MetalQwen4Graph(std::filesystem::path draft, Qwen4KvFormat kv_format, bool trace) :
            dflash2_(std::move(draft)), kv_format_(kv_format), trace_(trace) {
        }

        static void require_affine_weights(const Model& model) {
            const auto matches = [&](const std::string& name, uint32_t bits, uint32_t group) {
                const auto found = model.qwen_text_views.find(name);
                if (found == model.qwen_text_views.end()) {
                    return false;
                }
                const auto& q = found->second.affine;
                return q && q->bits == bits && q->group_size == group && q->scales.dtype == DType::bf16 &&
                       q->biases.dtype == DType::bf16;
            };
            require(matches("output.weight", 6, 64) || matches("output.weight", 8, 64),
                    ErrorCode::unsupported,
                    "Qwen4 requires an AF6G64 or AF8G64 vocabulary head with BF16 coefficients");
            for (uint32_t index = 0; index < layers; ++index) {
                const auto layer = std::format("blk.{}.", index);
                for (const auto* projection : {"ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight"}) {
                    const auto name = layer + projection;
                    require(matches(name, 4, 64) || matches(name, 8, 64),
                            ErrorCode::unsupported,
                            name + " requires AF4G64 or AF8G64");
                }
                require(matches(layer + "ffn_gate_shexp.weight", 8, 128) &&
                            matches(layer + "ffn_up_shexp.weight", 8, 128) &&
                            matches(layer + "ffn_down_shexp.weight", 8, 128),
                        ErrorCode::unsupported,
                        "Qwen4 requires an AF8G128 shared expert");
            }
        }

        Result<void> bind(const Model& model, uint64_t capacity, bool mtp) override {
            return attempt([&] {
                       require(capacity > 0 && capacity <= 131072 && model.weights.format == "sharded-safetensors",
                               ErrorCode::unsupported,
                               "Qwen4 Metal Tensor graph requires Safetensors and capacity up to 131072");
                       require(!mtp || dflash2_.empty(), ErrorCode::invalid_argument, "Choose MTP or DFlash2");
                       require_affine_weights(model);
                       capacity_ = static_cast<uint32_t>(capacity);
                       model_ = &model;
                       mtp_ = mtp;
                       plan_ = std::make_unique<Qwen4GraphPlan>(model, capacity_, mtp, dflash2_, kv_format_, trace_);
                       return true;
                   })
                .transform([](bool) {});
        }

        bool supports_token_input() const override {
            return plan_ && plan_->supports_token_input();
        }
        Result<Qwen4GraphStep> consume_token(uint32_t position, uint32_t token, std::array<uint32_t, 2> history,
                                             bool select, bool capture) override {
            return attempt([&] { return plan_->consume(position, {}, {}, select, capture, token, history); });
        }

        Result<Qwen4GraphStep> consume(uint32_t position, std::span<const float> embedding, std::span<const float> ple,
                                       bool select, bool capture) override {
            return attempt([&] { return plan_->consume(position, embedding, ple, select, capture); });
        }

        bool supports_verification() const noexcept override {
            return plan_ && plan_->supports_verification();
        }

        bool supports_adaptive_verification() const noexcept override {
            return plan_ && plan_->supports_adaptive_verification();
        }

        bool parallel_draft() const noexcept override {
            return plan_ && plan_->parallel_draft();
        }

        uint32_t parallel_draft_depth_limit() const noexcept override {
            return plan_ ? plan_->parallel_draft_depth_limit() : dflash2_proposal_count;
        }

        Result<std::array<uint32_t, dflash2_proposal_count>>
        propose_block(uint32_t position, uint32_t anchor, std::span<const float> embedding, std::span<const float> mask,
                      Qwen4DraftVocabulary vocabulary) override {
            return attempt([&] { return plan_->propose_block(position, anchor, embedding, mask, vocabulary); });
        }

        Result<uint32_t> propose_continuation(uint32_t position, std::span<const float> embedding) override {
            return attempt([&] { return plan_->propose(position, embedding, true); });
        }

        Result<Qwen4VerificationBatch> verify_window(uint32_t position, std::span<const Qwen4GraphInput> values,
                                                     std::span<const uint32_t> proposals) override {
            return attempt([&] { return plan_->verify_window(position, values, proposals); });
        }

        bool supports_device_draft_window() const noexcept override {
            return plan_ && plan_->supports_device_draft_window();
        }

        Result<Qwen4DeviceDraftBatch>
        verify_device_draft_window(uint32_t position, uint32_t anchor, uint32_t width,
                                   std::array<uint32_t, 2> predecessors, std::span<const uint32_t> eog,
                                   Qwen4DraftVocabulary vocabulary, const Qwen4LookupChain& chain,
                                   uint32_t tree_rows) override {
            return attempt([&] {
                return plan_->verify_device_draft_window(
                    position, anchor, width, predecessors, eog, vocabulary, chain, tree_rows);
            });
        }

        uint32_t prefix_width() const noexcept override {
            return plan_ ? plan_->prefill_width() : 0;
        }

        bool supports_device_prefill() const override {
            return plan_ && plan_->supports_device_prefill();
        }

        uint32_t prefill_ngram_bits(uint32_t width) const override {
            return plan_ ? plan_->prefill_ngram_bits(width) : 0;
        }

        Result<void> prefix_wide(uint32_t position, std::span<const Qwen4GraphInput> values) override {
            return prefix_wide(position, values, {});
        }

        Result<void>
        prefix_wide(uint32_t position, std::span<const Qwen4GraphInput> values, Qwen4PrefillNgrams ngrams) override {
            return attempt([&] {
                       plan_->prefix_wide(position, values, ngrams);
                       return true;
                   })
                .transform([](bool) {});
        }

        bool supports_prefill_tail(uint32_t position, uint32_t rows) const override {
            return plan_ && position <= capacity_ && rows <= capacity_ - position && plan_->supports_prefill_tail(rows);
        }

        Result<Qwen4GraphStep> prefill_tail(uint32_t position, std::span<const Qwen4GraphInput> values,
                                            Qwen4PrefillNgrams ngrams, bool capture) override {
            return attempt([&] { return plan_->prefix_wide(position, values, ngrams, true, capture); });
        }

        Result<uint32_t> propose(uint32_t position, std::span<const float> embedding) override {
            return attempt([&] { return plan_->propose(position, embedding); });
        }

        Result<Qwen4Verification> verify(uint32_t position, std::array<Qwen4GraphInput, 2> inputs, uint32_t candidate,
                                         bool allow_bonus, bool capture) override {
            return attempt([&] { return plan_->verify(position, inputs, candidate, allow_bonus, capture); });
        }

        Result<void> visual_positions(std::span<const Qwen4VisualSpan> spans) override {
            return attempt([&] {
                       plan_->visual_positions(spans);
                       return true;
                   })
                .transform([](bool) {});
        }
        Result<void> trace_state(uint32_t cursor, bool anchor, const Qwen4TraceSink& sink) override {
            return attempt([&] {
                       plan_->trace_state(cursor, anchor, sink);
                       return true;
                   })
                .transform([](bool) {});
        }
        Result<Qwen4State> checkpoint(uint32_t cursor, uint64_t budget) override {
            return attempt([&] { return plan_->checkpoint(cursor, budget); });
        }
        Result<void> restore(uint32_t cursor, std::span<const Qwen4StateBlock> blocks) override {
            return attempt([&] {
                       plan_->restore(cursor, blocks);
                       return true;
                   })
                .transform([](bool) {});
        }

        Result<void> reset() override {
            return attempt([&] {
                       if (plan_ && !plan_->failed()) {
                           plan_->reset();
                       } else {
                           plan_.reset();
                           plan_ =
                               std::make_unique<Qwen4GraphPlan>(*model_, capacity_, mtp_, dflash2_, kv_format_, trace_);
                       }
                       return true;
                   })
                .transform([](bool) {});
        }
    };
} // namespace

std::unique_ptr<Qwen4GraphBackend>
create_qwen4_graph(std::filesystem::path draft, Qwen4KvFormat kv_format, bool trace) {
    return std::make_unique<MetalQwen4Graph>(std::move(draft), kv_format, trace);
}
} // namespace engine::gpu::detail
