/** @file @brief Qwen4 DFlash2 BF16 checkpoint loading and Metal Tensor lowering. */
#pragma once

#include <cmath>
#include <cstring>
#include <fstream>
#include <unistd.h>

#include "../tensor_graph_builder.hpp"

namespace engine::gpu::detail {

class Qwen4Dflash2 {
    using Id = graph::ResourceId;
    using Table = MetalTensorGraphBuilder::AffineRegisterInput;
    using Kind = graph::ResourceKind;

public:
    static constexpr uint32_t hidden = 2048, vocab = 248320, depth = 5, rows = 8;
    static constexpr uint32_t heads = 16, kv_heads = 2, head_dim = 128, kv_width = kv_heads * head_dim;
    static constexpr uint32_t rank = 256, candidates = 16, intermediate = 6144, window = 2048;
    static constexpr uint32_t mask_id = Qwen4GraphBackend::dflash2_mask_token;
    static_assert(rows - 1 == Qwen4GraphBackend::dflash2_proposal_count);

private:
    struct Projection {
        std::string name;
        uint32_t inputs, outputs;
        uint64_t offset;
    };
    struct Cache {
        Id key, value;
    };

    std::map<std::string, Tensor, std::less<>> weights_;
    std::array<uint32_t, depth> capture_layers_{};
    std::array<Cache, depth> cache_;
    Id rotary_;
    uint32_t capacity_ = 0;
    bool register_tile_ = false;

    static const Tensor& lookup(const Container& container, std::string_view name) {
        const auto found = container.tensors.find(name);
        require(
            found != container.tensors.end(), ErrorCode::invalid_format, "Missing DFlash2 tensor " + std::string(name));
        return found->second;
    }

    void retain(const Container& container, const std::string& name, std::initializer_list<uint64_t> shape) {
        const auto& tensor = lookup(container, name);
        require(tensor.dtype == DType::bf16 && std::ranges::equal(tensor.shape, shape),
                ErrorCode::invalid_format,
                "DFlash2 tensor shape or precision: " + name);
        weights_.emplace(name, tensor);
    }

    static void quantize(std::span<const Tensor* const> tensors, const Projection& matrix, std::ostream& out) {
        const size_t elements = uint64_t{matrix.inputs} * matrix.outputs;
        std::vector<uint8_t> codes(elements / 2);
        std::vector<uint16_t> scales(elements / 64), biases(elements / 64);
        size_t g = 0;
        for (const auto* tensor : tensors) {
            const auto source = tensor->data();
            for (size_t offset = 0; offset < source.size(); offset += 128, ++g) {
                std::array<float, 64> values;
                float lo = INFINITY, hi = 0.f;
                for (size_t i = 0; i < values.size(); ++i) {
                    uint16_t bits;
                    std::memcpy(&bits, source.data() + offset + i * 2, 2);
                    const float value = cpu::bf16_to_f32(bits);
                    values[i] = value;
                    lo = std::min(lo, value);
                    hi = std::max(hi, value);
                }
                require(std::ranges::all_of(values, [](float x) { return std::isfinite(x); }),
                        ErrorCode::numerical,
                        "Nonfinite DFlash2 projection weight");
                // MLX affine group-64 rounding, as used by the Splash draft loader.
                const bool negative_edge = std::abs(lo) > std::abs(hi);
                const float edge = negative_edge ? lo : hi;
                const float step = std::copysign(std::max((hi - lo) / 15.f, 1e-7f), negative_edge ? 1.f : -1.f);
                const float zero = std::round(edge / step);
                const float scale = zero == 0.f ? step : edge / zero;
                const float bias = zero == 0.f ? 0.f : edge;
                scales[g] = cpu::f32_to_bf16(scale);
                biases[g] = cpu::f32_to_bf16(bias);
                const auto code = [&](float x) {
                    return static_cast<uint8_t>(std::clamp(std::round((x - bias) / scale), 0.f, 15.f));
                };
                for (size_t i = 0; i < values.size(); i += 2) {
                    codes[g * 32 + i / 2] = code(values[i]) | (code(values[i + 1]) << 4);
                }
            }
        }
        const auto write = [&](const auto& data) {
            const auto bytes = std::as_bytes(std::span(data));
            out.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
        };
        write(codes);
        write(scales);
        write(biases);
        require(bool(out), ErrorCode::io, "Cannot write DFlash2 affine weights");
    }

    Id weight(MetalTensorGraphBuilder& graph, const std::string& name) const {
        return graph.weight("DFlash2 " + name, weights_.at(name));
    }

    Id project(MetalTensorGraphBuilder& graph, MetalMatvec& device, const std::string& name, Id input, uint32_t tokens,
               graph::Binding status, uint32_t components = 1, bool round_output = true,
               std::optional<Table> prepared = {}) const {
        const auto& shape = weights_.at(name).shape;
        const auto in = static_cast<uint32_t>(shape[0]), out = static_cast<uint32_t>(shape[1]);
        const auto matrix = weight(graph, name);
        if (register_tile_ && tokens > GGUF_COLUMN_ROWS && tokens <= rows) {
            const auto table = prepared ? *prepared : graph.tiled_register_prepare_f32(graph.read(input), tokens, in);
            return graph.widen_tiled_q8_rows(graph.tiled_q4_register(device, matrix, table, out), tokens, out);
        }
        if (register_tile_ && tokens > GGUF_STAGED_ROWS) {
            return graph.tiled_q4_prefill(device, matrix, graph.read(input), in, tokens, out, status);
        }
        const auto y = graph.floats(uint64_t{tokens} * out);
        const bool round_in_projection =
            round_output && graph.supports_affine_register_tile(matrix, out, in, tokens, register_tile_);
        graph.affine_matmul(matrix,
                            graph.read(input),
                            graph.write(y),
                            status,
                            out,
                            in,
                            tokens,
                            false,
                            AffineMath::bf16_simd_mma,
                            {},
                            register_tile_,
                            out / components,
                            round_in_projection);
        return round_output && !round_in_projection ? graph.round_bf16(y) : y;
    }

    // The eight-row draft convolutions and attention preparation consume
    // register output directly. Other projections still have FP32 consumers.
    Id draft_project(MetalTensorGraphBuilder& graph, MetalMatvec& device, const std::string& name, Id input,
                     graph::Binding status, std::optional<Table> prepared = {}) const {
        if (!register_tile_) {
            return project(graph, device, name, input, rows, status);
        }
        const auto& shape = weights_.at(name).shape;
        const auto table =
            prepared ? *prepared : graph.tiled_register_prepare_f32(graph.read(input), rows, uint32_t(shape[0]));
        return graph.tiled_q4_register(device, weight(graph, name), table, uint32_t(shape[1]));
    }

    std::pair<Id, std::optional<Table>> norm(MetalTensorGraphBuilder& graph, const std::string& name, Id input,
                                             uint32_t tokens, bool prepare_tile = true) const {
        const auto y = graph.floats(uint64_t{tokens} * hidden);
        if (prepare_tile && register_tile_ && tokens == rows) {
            static_assert(rows == GGUF_TABLE16_ROWS && hidden == 2048);
            return {y, graph.rms_table16_2048(input, weight(graph, name), y)};
        }
        graph.bf16_rms(input, weight(graph, name), y, tokens, hidden, hidden, 0, false, {}, 1, DType::f32, {}, true);
        return {y, {}};
    }

    Id tiled_rotary(MetalTensorGraphBuilder& graph, Id first, uint32_t count) const {
        const auto table = graph.floats(uint64_t{count} * head_dim, "DFlash2 RoPE phases");
        graph.kernel("tensor_tiled_draft_rope",
                     {(count + 3) / 4, 1, 1},
                     256,
                     {graph.read(rotary_), graph.read(first), graph.write(table)},
                     {graph.arg(3, count)});
        return table;
    }

public:
    Qwen4Dflash2(const std::filesystem::path& path, bool register_tile) : register_tile_(register_tile) {
        const auto config = tensor_graph_take(read_json_file(path / "config.json"));
        const auto& draft = config.at("dflash_config");
        const auto* reduction = draft.find("target_hidden_reduction");
        const auto& architectures = config.at("architectures").array();
        require(architectures.size() == 1 && architectures.front().string() == "DFlash2DraftModel" &&
                    config.at("hidden_size").u64() == hidden && config.at("vocab_size").u64() == vocab &&
                    config.at("num_hidden_layers").u64() == depth &&
                    config.at("intermediate_size").u64() == intermediate &&
                    config.at("num_attention_heads").u64() == heads &&
                    config.at("num_key_value_heads").u64() == kv_heads && config.at("head_dim").u64() == head_dim &&
                    config.at("sliding_window").u64() == window && config.at("block_size").u64() == rows &&
                    config.at("is_causal").boolean() && config.at("rope_theta").real() == 1e7 &&
                    config.at("rms_norm_eps").real() == 1e-6 && draft.at("mask_token_id").u64() == mask_id &&
                    draft.at("conv_kernel_size").u64() == 2 && draft.at("conv_group_size").u64() == 16 &&
                    draft.at("selector_rank").u64() == rank && draft.at("selector_top_k").u64() == candidates &&
                    (!reduction || reduction->string() == "next_layer_mix"),
                ErrorCode::unsupported,
                "Expected a Qwen4-35B-A3B DFlash2 draft");
        const auto& taps = draft.at("target_layer_ids").array();
        require(taps.size() == depth, ErrorCode::invalid_format, "Qwen4 DFlash2 capture count");
        for (size_t i = 0; i < depth; ++i) {
            const auto tap = taps[i].u64();
            require(tap < 39 && (!i || tap + 1 > capture_layers_[i - 1]),
                    ErrorCode::invalid_format,
                    "Qwen4 DFlash2 capture layer");
            capture_layers_[i] = static_cast<uint32_t>(tap + 1);
        }

        auto source = std::filesystem::is_regular_file(path / "model.safetensors.index.json")
                          ? tensor_graph_take(read_safetensors_index(path))
                          : tensor_graph_take(read_safetensors(path / "model.safetensors"));
        if (std::filesystem::is_regular_file(path / "mask_embedding.safetensors")) {
            auto mask = tensor_graph_take(read_safetensors(path / "mask_embedding.safetensors"));
            if (!source.tensors.contains("mask_embedding")) {
                const auto& tensor = lookup(mask, "mask_embedding");
                source.tensors.emplace("mask_embedding", tensor);
            }
        }
        if (source.tensors.contains("mask_embedding")) {
            retain(source, "mask_embedding", {hidden});
        }
        retain(source, "hidden_norm.weight", {hidden});
        retain(source, "norm.weight", {hidden});
        retain(source, "candidate_selector.predecessor_codebook", {vocab, rank});
        retain(source, "candidate_selector.successor_codebook", {vocab, rank});

        auto temporary = (std::filesystem::temp_directory_path() / "kernstride-dflash2-XXXXXX").string();
        const int fd = mkstemp(temporary.data());
        require(fd >= 0, ErrorCode::io, "Cannot create DFlash2 affine weights file");
        struct RemoveFile {
            const std::string& path;
            ~RemoveFile() {
                unlink(path.c_str());
            }
        } remove{temporary};
        close(fd);
        std::ofstream out(temporary, std::ios::binary | std::ios::trunc);
        require(bool(out), ErrorCode::io, "Cannot open DFlash2 affine weights file");
        std::vector<Projection> projections;
        uint64_t size = 0;
        const auto pack_projections = [&](const std::string& name,
                                          uint32_t in,
                                          std::initializer_list<std::pair<std::string, uint32_t>>
                                              components) {
            std::vector<const Tensor*> tensors;
            uint32_t outputs = 0;
            for (const auto& [component, expected_rows] : components) {
                const auto& tensor = lookup(source, component);
                require(tensor.dtype == DType::bf16 && tensor.bytes == uint64_t{expected_rows} * in * 2 &&
                            tensor.shape == std::vector<uint64_t>{expected_rows, in},
                        ErrorCode::invalid_format,
                        "DFlash2 projection shape or precision: " + component);
                tensors.push_back(&tensor);
                outputs += expected_rows;
            }
            projections.push_back({name, in, outputs, size});
            quantize(tensors, projections.back(), out);
            size += uint64_t{in} * outputs * 36 / 64;
        };
        const auto pack = [&](const std::string& name, uint32_t in, uint32_t outputs) {
            pack_projections(name, in, {{name, outputs}});
        };
        pack("fc.weight", hidden * depth, hidden);
        pack("candidate_selector.hidden_projection.weight", hidden, rank);
        for (uint32_t i = 0; i < depth; ++i) {
            const auto p = std::format("layers.{}.", i);
            retain(source, p + "input_layernorm.weight", {hidden});
            retain(source, p + "post_attention_layernorm.weight", {hidden});
            retain(source, p + "self_attn.q_norm.weight", {head_dim});
            retain(source, p + "self_attn.k_norm.weight", {head_dim});
            for (const auto* conv : {"attention_conv", "mlp_conv"}) {
                retain(source, p + conv + ".base_kernel", {2, 2, hidden});
                pack(p + conv + ".kernel_projection.weight", hidden, hidden / 4);
            }
            {
                pack_projections(p + "self_attn.qkv_proj.weight",
                                 hidden,
                                 {{p + "self_attn.q_proj.weight", hidden},
                                  {p + "self_attn.k_proj.weight", kv_width},
                                  {p + "self_attn.v_proj.weight", kv_width}});
            }
            pack_projections(p + "self_attn.kv_proj.weight",
                             hidden,
                             {{p + "self_attn.k_proj.weight", kv_width}, {p + "self_attn.v_proj.weight", kv_width}});
            pack(p + "self_attn.o_proj.weight", hidden, hidden);
            if (register_tile_) {
                pack(p + "mlp.gate_proj.weight", hidden, intermediate);
                pack(p + "mlp.up_proj.weight", hidden, intermediate);
            } else {
                pack_projections(
                    p + "mlp.gate_up_proj.weight",
                    hidden,
                    {{p + "mlp.gate_proj.weight", intermediate}, {p + "mlp.up_proj.weight", intermediate}});
            }
            pack(p + "mlp.down_proj.weight", intermediate, hidden);
        }

        out.close();
        require(bool(out), ErrorCode::io, "Cannot finish DFlash2 affine weights");
        const auto storage = tensor_graph_take(MappedFile::open(temporary));
        require(storage->size() == size, ErrorCode::io, "DFlash2 affine weights size");
        for (const auto& matrix : projections) {
            const auto bytes = uint64_t{matrix.inputs} * matrix.outputs / 2;
            const auto coeff = bytes / 16;
            Tensor scale{matrix.name + ".scales", DType::bf16, {}, matrix.offset + bytes, coeff, storage};
            Tensor bias{matrix.name + ".biases", DType::bf16, {}, matrix.offset + bytes + coeff, coeff, storage};
            auto affine = std::make_shared<AffineWeight>(AffineWeight{4, 64, std::move(scale), std::move(bias)});
            weights_.emplace(matrix.name,
                             Tensor{matrix.name,
                                    DType::u32,
                                    {matrix.inputs, matrix.outputs},
                                    matrix.offset,
                                    bytes,
                                    storage,
                                    std::move(affine)});
        }
    }

    void bind(MetalTensorGraphBuilder& graph, uint32_t capacity) {
        capacity_ = capacity;
        for (auto& entry : cache_) {
            const auto bytes = uint64_t{window} * kv_width * sizeof(uint16_t);
            entry.key = graph.resource("DFlash2 BF16 key cache", bytes, Kind::state);
            entry.value = graph.resource("DFlash2 BF16 value cache", bytes, Kind::state);
        }
        {
            std::array<float, head_dim / 2> frequency;
            for (uint32_t i = 0; i < frequency.size(); ++i) {
                frequency[i] = std::pow(1e7f, -static_cast<float>(i) / (head_dim / 2));
            }
            rotary_ = graph.constant("DFlash2 FP32 inverse frequencies", std::as_bytes(std::span(frequency)));
        }
    }

    std::optional<uint32_t> capture_slot(uint32_t layer) const {
        const auto found = std::ranges::find(capture_layers_, layer);
        if (found == capture_layers_.end()) {
            return {};
        }
        return static_cast<uint32_t>(found - capture_layers_.begin());
    }

    bool has_mask() const {
        return weights_.contains("mask_embedding");
    }

    /** Append just the committed backbone rows. Context K/V do not traverse the draft's transformer layers. */
    void append(MetalTensorGraphBuilder& graph, MetalMatvec& device, Id capture, Id first, uint32_t tokens,
                std::optional<Id> committed, graph::Binding status) const {
        // Committed history must use the scalar consume reduction, even in a
        // verification batch. Register tiles change both FC and KV rounding.
        const auto context_projection =
            [&](const std::string& name, Id input, unsigned in, unsigned out, std::optional<Table> prepared = {}) {
                if (!committed) {
                    return project(graph, device, name, input, tokens, status, out == hidden ? 1 : 2, true, prepared);
                }
                const auto y = graph.floats(uint64_t{tokens} * out);
                graph.affine_matmul(weight(graph, name),
                                    graph.read(input),
                                    graph.write(y),
                                    status,
                                    out,
                                    in,
                                    tokens,
                                    false,
                                    AffineMath::bf16_consume);
                return graph.round_bf16(y);
            };
        const auto projected = context_projection("fc.weight", capture, hidden * depth, hidden);
        const auto [x, table] = norm(graph, "hidden_norm.weight", projected, tokens, !committed);
        const auto phases = tiled_rotary(graph, first, tokens);
        for (uint32_t layer = 0; layer < depth; ++layer) {
            const auto p = std::format("layers.{}.self_attn.", layer);
            const auto gain = weight(graph, p + "k_norm.weight");
            const auto kv = context_projection(p + "kv_proj.weight", x, hidden, 2 * kv_width, table);
            graph.kernel("tensor_tiled_draft_context",
                         {kv_heads, tokens, 1},
                         256,
                         {graph.read(kv),
                          graph.read(gain),
                          graph.read(phases),
                          graph.read(first),
                          graph.read(committed.value_or(first)),
                          graph.update(cache_[layer].key),
                          graph.update(cache_[layer].value)},
                         {graph.arg(7, std::array{capacity_, tokens, uint32_t(committed.has_value()), 0u})});
        }
    }

    struct VerifyTree {
        Id tokens, rows, length, eog, lookup;
        uint32_t width;
    };

    // These layers depend only on the anchor, position and committed draft KV.
    Id layers(MetalTensorGraphBuilder& graph, MetalMatvec& device, Id first, Id embedding, std::optional<Id> mask_input,
              graph::Binding status) const {
        const auto mask = mask_input ? *mask_input : weight(graph, "mask_embedding");
        auto x = graph.prefix_fill_bf16_rounded_f32(embedding, mask, rows, hidden);
        const auto phases = tiled_rotary(graph, first, rows);
        for (uint32_t layer = 0; layer < depth; ++layer) {
            const auto p = std::format("layers.{}.", layer), a = p + "self_attn.";
            const auto sublayer = [&](Id residual, const std::string& n, const std::string& stem, auto&& branch) {
                const auto [normalized, tile] = norm(graph, p + n, residual, rows);
                const auto dynamic =
                    draft_project(graph, device, p + stem + ".kernel_projection.weight", normalized, status, tile);
                const auto base = weight(graph, p + stem + ".base_kernel");
                const auto prepared = graph.dynamic_conv2(normalized, dynamic, base, residual, rows, hidden, false);
                return graph.dynamic_conv2(branch(prepared), dynamic, base, residual, rows, hidden, true);
            };
            x = sublayer(x, "input_layernorm.weight", "attention_conv", [&](Id prepared) {
                const auto attended = graph.floats(rows * hidden);
                {
                    constexpr uint32_t groups = heads / 4, splits = 4;
                    const auto qkv = draft_project(graph, device, a + "qkv_proj.weight", prepared, status);
                    const auto q = graph.resource("draft grouped queries", rows * hidden * 2);
                    const auto k = graph.resource("draft grouped keys", rows * kv_width * 2);
                    const auto v = graph.resource("draft transposed values", rows * kv_width * 2);
                    graph.kernel(register_tile_ ? "tensor_tiled_draft_prepare_bf16" : "tensor_tiled_draft_prepare",
                                 {rows * (heads + kv_heads), 1, 1},
                                 256,
                                 {graph.read(qkv),
                                  graph.read(weight(graph, a + "q_norm.weight")),
                                  graph.read(weight(graph, a + "k_norm.weight")),
                                  graph.read(phases),
                                  graph.write(q),
                                  graph.write(k),
                                  graph.write(v)});
                    const auto partial = graph.floats(rows * heads * splits * (head_dim + 2));
                    graph.kernel("tensor_tiled_draft_causal_attention",
                                 {groups, splits, 1},
                                 256,
                                 {graph.read(q),
                                  graph.read(cache_[layer].key),
                                  graph.read(cache_[layer].value),
                                  graph.read(k),
                                  graph.read(v),
                                  graph.read(first),
                                  graph.write(partial)},
                                 {graph.arg(7, window)});
                    graph.kernel("tensor_tiled_draft_attention_reduce",
                                 {groups, 1, 1},
                                 256,
                                 {graph.read(partial), graph.write(attended)});
                }
                return draft_project(graph, device, a + "o_proj.weight", attended, status);
            });
            x = sublayer(x, "post_attention_layernorm.weight", "mlp_conv", [&](Id prepared) {
                if (register_tile_) {
                    const auto table = graph.tiled_register_prepare_f32(graph.read(prepared), rows, hidden);
                    const auto gate =
                        graph.tiled_q4_register(device, weight(graph, p + "mlp.gate_proj.weight"), table, intermediate);
                    const auto active = graph.tiled_q4_register(
                        device, weight(graph, p + "mlp.up_proj.weight"), table, intermediate, gate);
                    const auto down_table = graph.tiled_q8_prepare(active, rows, intermediate);
                    return graph.tiled_q4_register(
                        device, weight(graph, p + "mlp.down_proj.weight"), down_table, hidden);
                }
                const auto gate_up =
                    project(graph, device, p + "mlp.gate_up_proj.weight", prepared, rows, status, 2, false);
                const auto active = graph.floats(rows * intermediate);
                graph.swiglu(graph.read(gate_up),
                             graph.read(gate_up, intermediate * sizeof(float)),
                             active,
                             rows,
                             intermediate,
                             2 * intermediate,
                             true);
                return project(graph, device, p + "mlp.down_proj.weight", active, rows, status);
            });
        }
        return x;
    }

    Id propose(MetalTensorGraphBuilder& graph, MetalMatvec& device, Id first, Id anchor_id, Id embedding,
               std::optional<Id> mask_input, Id head, Qwen4DraftVocabulary vocabulary, graph::Binding status,
               std::optional<VerifyTree> tree = {}) const {
        return select(graph,
                      device,
                      layers(graph, device, first, embedding, mask_input, status),
                      anchor_id,
                      head,
                      vocabulary,
                      status,
                      tree);
    }

    Id select(MetalTensorGraphBuilder& graph, MetalMatvec& device, Id x, Id anchor_id, Id head,
              Qwen4DraftVocabulary vocabulary, graph::Binding status, std::optional<VerifyTree> tree) const {
        const auto [last, selector_table] = norm(graph, "norm.weight", x, rows);
        const auto selector = project(
            graph, device, "candidate_selector.hidden_projection.weight", last, rows, status, 1, true, selector_table);
        using Bands = Qwen4DraftVocabularyBands;
        const bool full = vocabulary == Qwen4DraftVocabulary::full;
        const uint32_t leading = full ? vocab : Bands::leading(vocabulary);
        const uint32_t trailing = full ? 0u : vocab - Bands::trailing;
        const auto head_input = graph.read(last, hidden * sizeof(float));
        const auto math = register_tile_ ? AffineMath::bf16_simd_mma : AffineMath::fp32_ordered;
        const auto leading_weights = full ? head : graph.affine_weight_rows(head, 0, leading);
        const auto trailing_weights =
            full ? leading_weights : graph.affine_weight_rows(head, Bands::trailing, trailing);
        std::optional<MetalTensorGraphBuilder::AffineRegisterInput> head_table;
        if (register_tile_ && graph.supports_affine_vocab_head(leading_weights, leading, hidden) &&
            (full || graph.supports_affine_vocab_head(trailing_weights, trailing, hidden))) {
            head_table = graph.tiled_register_prepare_f32(head_input, rows - 1, hidden);
        }
        const auto project_head = [&](Id weights, uint32_t columns) {
            if (head_table) {
                return graph.affine_register_vocab_head(device, weights, *head_table, columns);
            }
            const auto logits = graph.floats((rows - 1) * columns, "DFlash2 vocabulary logits");
            const auto packed = register_tile_ && columns >= Bands::narrow
                                    ? std::optional(graph.pack_affine_bf16(head_input))
                                    : std::nullopt;
            graph.affine_matmul(weights,
                                head_input,
                                graph.write(logits),
                                status,
                                columns,
                                hidden,
                                rows - 1,
                                false,
                                math,
                                packed,
                                register_tile_);
            return logits;
        };
        const auto logits = project_head(leading_weights, leading);
        const auto special = full ? logits : project_head(trailing_weights, trailing);
        // Only the first width-1 depths can enter the verification tree.
        // The standalone proposal API still needs every draft position.
        const uint32_t positions = tree ? std::min(tree->width, rows) - 1 : rows - 1;
        const auto [partial, shards] = graph.top16_shards(logits, special, positions, leading, trailing, vocab);
        const auto merged = graph.resource("DFlash2 candidates", positions * candidates * 8ull);
        const auto edges = graph.floats(positions * candidates * candidates);
        const auto selected =
            tree ? tree->tokens : graph.resource("DFlash2 proposals", (rows - 1) * sizeof(uint32_t), Kind::output);
        static_assert((vocab + 2047) / 2048 <= 128);
        graph.kernel("qwen4_dflash2_edges",
                     {positions, 1, 1},
                     256,
                     {graph.read(partial),
                      graph.read(selector),
                      graph.read(anchor_id),
                      graph.read(weight(graph, "candidate_selector.predecessor_codebook")),
                      graph.read(weight(graph, "candidate_selector.successor_codebook")),
                      graph.write(edges),
                      graph.write(merged)},
                     {graph.arg(7, shards)});
        if (tree) {
            graph.kernel("qwen4_dflash2_select_tree",
                         {1, 1, 1},
                         32,
                         {graph.read(merged),
                          graph.read(edges),
                          graph.read(anchor_id),
                          graph.read(tree->eog),
                          graph.write(tree->tokens),
                          graph.write(tree->rows),
                          graph.write(tree->length),
                          graph.read(tree->lookup)},
                         {graph.arg(8, tree->width)});
        } else {
            graph.kernel(
                "qwen4_dflash2_select", {1, 1, 1}, 32, {graph.read(merged), graph.read(edges), graph.write(selected)});
            graph.description.observables.push_back(selected);
        }
        return selected;
    }
};

} // namespace engine::gpu::detail
