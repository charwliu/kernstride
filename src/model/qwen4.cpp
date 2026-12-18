/** @file
 * @brief Qwen4-35B-A3B 官方 Safetensors、GGUF 绑定与原生 CPU 文本前向。
 */
#include "kernstride/comparison_fixture.hpp"
#include "kernstride/json.hpp"
#include "kernstride/qwen4_model.hpp"
#include "qwen4_lookup.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstring>
#include <future>
#include <set>
#include <unordered_map>

#include "kernstride/activation_quant.hpp"
#include "kernstride/attention.hpp"
#include "kernstride/gated_delta.hpp"
#include "kernstride/moe_routing.hpp"
#include "kernstride/ops.hpp"
#include "qwen4.hpp"

namespace engine {
namespace {
    using Floats = std::vector<float>;
    constexpr size_t hidden = 2048, layers = 40, streams = 4, wide = hidden * streams, rank = 256;
    constexpr size_t vocab = 248320, experts = 256, active_experts = 8, expert_dim = 512;
    constexpr size_t heads = 16, kv_heads = 2, head_dim = 256, kv_width = kv_heads * head_dim, rotary = 64;
    constexpr size_t gdn_dim = 128, gdn_k_heads = 16, gdn_v_heads = 32, gdn_v_width = gdn_v_heads * gdn_dim;
    constexpr size_t gdn_qkv = 2 * gdn_k_heads * gdn_dim + gdn_v_width, conv_kernel = 4;
    constexpr size_t block_width = 4, block_budget = 512, index_heads = 4, index_dim = 128;
    constexpr size_t ple_heads = 16, ple_dim = hidden / ple_heads, ple_layer = 1;
    constexpr size_t ple_dilation = 3, ple_history = (conv_kernel - 1) * ple_dilation;
    constexpr uint32_t ple_eos = 248044;
    constexpr float eps = 1e-6f;
    constexpr double theta = 10000000;

    template <class T>
    T take(Result<T> result) {
        if (!result) {
            fail_owned(std::move(result).error());
        }
        if constexpr (!std::is_void_v<T>) {
            return std::move(*result);
        }
    }

    bool sparse_layer(size_t layer) {
        return layer % 4 == 3;
    }

    bool floating(DType type) {
        return type == DType::f32 || type == DType::f16 || type == DType::bf16;
    }

    bool packed_projection(DType type) {
        return type == DType::q4_k || type == DType::q5_k || type == DType::q6_k || type == DType::q8_0;
    }

    Floats rms(std::span<const float> x, std::span<const float> gain, size_t width) {
        Floats out(x.size());
        for (size_t offset = 0; offset < x.size(); offset += width) {
            const auto weights = gain.size() == width ? gain : gain.subspan(offset, width);
            auto row = take(
                cpu::rms_norm(x.subspan(offset, width), weights, eps, cpu::Gain::ordinary, cpu::RmsReduction::f64_sum));
            std::ranges::copy(row, out.begin() + static_cast<ptrdiff_t>(offset));
        }
        return out;
    }

    float sigmoid(float x) {
        const float z = std::exp(-std::abs(x));
        return x < 0 ? z / (1 + z) : 1 / (1 + z);
    }

    float round_f16(float value) {
        const float rounded = cpu::f16_to_f32(cpu::f32_to_f16(value));
        require(std::isfinite(rounded), ErrorCode::numerical, "Qwen4 F16 cache overflow");
        return rounded;
    }

    void multiply(std::span<float> output, std::span<const float> scales) {
        for (size_t i = 0; i < output.size(); ++i) {
            output[i] *= scales[i];
        }
    }
} // namespace

void detail::bind_qwen4(Model& model) {
    const auto& metadata = model.weights.metadata;
    const auto field = [&](std::string_view name) -> const json::Value& {
        return metadata.at("qwen4exp." + std::string(name));
    };
    using Number = std::pair<std::string_view, uint64_t>;
    for (const auto& [key, expected] :
         std::initializer_list<Number>{{"block_count", layers},
                                       {"embedding_length", hidden},
                                       {"attention.head_count", heads},
                                       {"attention.head_count_kv", kv_heads},
                                       {"attention.key_length", head_dim},
                                       {"attention.value_length", head_dim},
                                       {"expert_count", experts},
                                       {"expert_used_count", active_experts},
                                       {"expert_feed_forward_length", expert_dim},
                                       {"expert_shared_feed_forward_length", expert_dim},
                                       {"rope.dimension_count", rotary},
                                       {"ssm.conv_kernel", conv_kernel},
                                       {"ssm.state_size", gdn_dim},
                                       {"ssm.group_count", gdn_k_heads},
                                       {"ssm.time_step_rank", gdn_v_heads},
                                       {"ssm.inner_size", gdn_v_width},
                                       {"hyper_connection.count", streams},
                                       {"hyper_connection.low_rank", rank},
                                       {"attention.indexer.head_count", index_heads},
                                       {"attention.indexer.key_length", index_dim},
                                       {"attention.indexer.top_k", block_width * block_budget},
                                       {"embedding_length_per_layer_input", ple_dim},
                                       {"ple.ngram_size", ple_dilation},
                                       {"ple.heads_per_ngram", ple_heads / 2},
                                       {"ple.conv_kernel", conv_kernel},
                                       {"ple.eos_token_id", ple_eos},
                                       {"context_length", 1048576}}) {
        require(
            field(key).u64() == expected, ErrorCode::unsupported, "Unsupported Qwen4 parameter: " + std::string(key));
    }
    require(metadata.at("tokenizer.ggml.pre").string() == "qwen4" &&
                metadata.at("tokenizer.ggml.tokens").array().size() == vocab &&
                static_cast<float>(field("attention.layer_norm_rms_epsilon").real()) == eps &&
                field("rope.freq_base").real() == theta,
            ErrorCode::unsupported,
            "Unsupported Qwen4 tokenizer or numerical constants");
    const auto& sections = field("rope.dimension_sections").array();
    const auto& recurrent = field("attention.recurrent_layers").array();
    const auto& ratios = field("attention.compress_ratios").array();
    const auto& ple_layers = field("ple.layers").array();
    require(sections.size() == 4 && sections[0].u64() == 11 && sections[1].u64() == 11 && sections[2].u64() == 10 &&
                sections[3].u64() == 0 && recurrent.size() == layers && ratios.size() == layers &&
                ple_layers.size() == 1 && ple_layers[0].u64() == ple_layer,
            ErrorCode::unsupported,
            "Unsupported Qwen4 layer plan");

    size_t bound = 0;
    const auto tensor = [&](const std::string& name, std::initializer_list<uint64_t> shape, bool matrix = false) {
        const auto it = model.weights.tensors.find(name);
        require(it != model.weights.tensors.end(), ErrorCode::invalid_format, "Missing Qwen4 tensor: " + name);
        const auto& weight = it->second;
        require(std::ranges::equal(weight.shape, shape) &&
                    (floating(weight.dtype) || (matrix && packed_projection(weight.dtype))),
                ErrorCode::invalid_format,
                "Qwen4 tensor shape or type: " + name);
        ++bound;
    };
    const auto ple = model.weights.tensors.find("per_layer_token_embd.weight");
    require(ple != model.weights.tensors.end(), ErrorCode::invalid_format, "Missing Qwen4 N-gram embedding");
    const auto& ple_table = ple->second;
    require(ple_table.shape.size() == 2 && ple_table.shape[0] == ple_dim &&
                (floating(ple_table.dtype) || ple_table.dtype == DType::q5_0 || ple_table.dtype == DType::q8_0),
            ErrorCode::invalid_format,
            "Qwen4 N-gram embedding shape or type");
    ++bound;
    const auto& multipliers = field("ple.layer_multipliers").array();
    const auto& offsets = field("ple.head_offsets").array();
    const auto& sizes = field("ple.head_vocab_sizes").array();
    require(multipliers.size() == ple_dilation && offsets.size() == ple_heads && sizes.size() == ple_heads,
            ErrorCode::invalid_format,
            "Qwen4 N-gram hash dimensions");
    for (const auto& m : multipliers) {
        require(m.u64() != 0, ErrorCode::invalid_format, "Zero Qwen4 N-gram hash multiplier");
    }
    Qwen4MoeConfig config;
    for (size_t i = 0; i < multipliers.size(); ++i) {
        config.ngram_multipliers[i] = multipliers[i].u64();
    }
    uint64_t end = 0;
    for (size_t i = 0; i < ple_heads; ++i) {
        const auto offset = offsets[i].u64(), size = sizes[i].u64();
        require(offset >= end && size > 0, ErrorCode::invalid_format, "Qwen4 N-gram table ranges");
        end = checked_add(offset, size);
        require(end <= ple_table.shape[1], ErrorCode::bounds, "Qwen4 N-gram table range exceeds tensor");
        config.ngram_offsets[i] = offset;
        config.ngram_sizes[i] = size;
    }

    tensor("token_embd.weight", {hidden, vocab}, true);
    tensor("output.weight", {hidden, vocab}, true);
    tensor("output_hc_norm.weight", {wide});
    tensor("output_hc_down.weight", {wide, rank}, true);
    tensor("output_hc_up.weight", {rank, wide}, true);
    for (size_t i = 0; i < layers; ++i) {
        const bool sparse = sparse_layer(i);
        require(recurrent[i].boolean() == !sparse && ratios[i].u64() == (sparse ? block_width : 0),
                ErrorCode::unsupported,
                "Unsupported Qwen4 attention schedule");
        model.layer_plan.push_back(sparse ? LayerKind::sparse_attention : LayerKind::gated_delta);
        const auto p = "blk." + std::to_string(i) + ".";
        for (const std::string_view stage : {"hc_attn", "hc_ffn"}) {
            const auto hc = p + std::string(stage);
            tensor(hc + "_norm.weight", {wide});
            tensor(hc + "_up.weight", {rank, wide}, true);
            tensor(hc + "_down_inject.weight", {wide, rank + streams}, true);
        }
        tensor(p + "ffn_gate_inp.weight", {hidden, experts}, true);
        tensor(p + "ffn_gate_inp_shexp.weight", {hidden}, true);
        for (const std::string_view name : {"gate", "up", "down"}) {
            const bool down = name == "down";
            const auto in = down ? expert_dim : hidden, out = down ? hidden : expert_dim;
            const auto ffn = p + "ffn_" + std::string(name);
            tensor(ffn + "_exps.weight", {in, out, experts}, true);
            tensor(ffn + "_shexp.weight", {in, out}, true);
        }
        if (sparse) {
            tensor(p + "attn_q.weight", {hidden, 2 * heads * head_dim}, true);
            tensor(p + "attn_k.weight", {hidden, kv_width}, true);
            tensor(p + "attn_v.weight", {hidden, kv_width}, true);
            tensor(p + "attn_q_norm.weight", {head_dim});
            tensor(p + "attn_k_norm.weight", {head_dim});
            tensor(p + "attn_output.weight", {heads * head_dim, hidden}, true);
            tensor(p + "indexer.k_proj.weight", {hidden, index_dim}, true);
            tensor(p + "indexer.q_proj.weight", {hidden, index_heads * index_dim}, true);
            tensor(p + "indexer.k_norm.weight", {index_dim});
            tensor(p + "indexer.q_norm.weight", {index_dim});
        } else {
            tensor(p + "attn_qkv_gate.weight", {hidden, gdn_qkv + gdn_v_width}, true);
            tensor(p + "ssm_beta_alpha.weight", {hidden, 2 * gdn_v_heads}, true);
            tensor(p + "ssm_conv1d.weight", {conv_kernel, gdn_qkv});
            tensor(p + "ssm_dt.bias", {gdn_v_heads});
            tensor(p + "ssm_a", {gdn_v_heads});
            tensor(p + "ssm_norm.weight", {gdn_dim});
            tensor(p + "ssm_out.weight", {gdn_v_width, hidden}, true);
        }
        if (i == ple_layer) {
            tensor(p + "ple_key.weight", {hidden, wide}, true);
            tensor(p + "ple_value.weight", {hidden, hidden}, true);
            tensor(p + "ple_norm_key.weight", {wide});
            tensor(p + "ple_norm_query.weight", {wide});
            tensor(p + "ple_norm_conv.weight", {wide});
            tensor(p + "ple_conv1d.weight", {conv_kernel, wide});
        }
    }
    require(bound == model.weights.tensors.size(), ErrorCode::unsupported, "Unexpected Qwen4 GGUF tensors");
    model.architecture = "qwen4exp";
    model.config = config;
    model.text_tensors = bound;
}

void detail::bind_qwen4_safetensors(Model& model) {
    const auto& text = model.sidecar.at("text_config");
    const auto& rope = text.at("rope_parameters");
    const auto& plan = text.at("layer_types").array();
    constexpr uint64_t shards = 128;
    Qwen4MoeConfig config;
    const auto* quant = model.sidecar.find("quantization");
    if (!quant) {
        quant = model.sidecar.find("quantization_config");
    }
    const bool mlx = model.weights.tensors.contains("language_model.model.embed_tokens.weight");
    require(!quant || mlx, ErrorCode::unsupported, "Unsupported Qwen4 quantized tensor layout");
    require(text.at("model_type").string() == "qwen4_moe_text" && text.at("dtype").string() == "bfloat16" &&
                !text.at("tie_word_embeddings").boolean() && !text.at("attention_bias").boolean() &&
                text.at("output_gate_type").string() == "sigmoid" && text.at("hidden_act").string() == "silu" &&
                static_cast<float>(text.at("rms_norm_eps").real()) == eps && rope.at("rope_theta").real() == theta &&
                rope.at("partial_rotary_factor").real() == 0.25 &&
                rope.at(mlx && !rope.find("rope_type") ? "type" : "rope_type").string() == "default" &&
                rope.at("mrope_interleaved").boolean(),
            ErrorCode::unsupported,
            "Unsupported official Qwen4 text configuration");
    using Number = std::pair<std::string_view, uint64_t>;
    for (const auto& [key, expected] : std::initializer_list<Number>{{"hidden_size", hidden},
                                                                     {"num_hidden_layers", layers},
                                                                     {"vocab_size", vocab},
                                                                     {"num_attention_heads", heads},
                                                                     {"num_key_value_heads", kv_heads},
                                                                     {"head_dim", head_dim},
                                                                     {"num_experts", experts},
                                                                     {"num_experts_per_tok", active_experts},
                                                                     {"moe_intermediate_size", expert_dim},
                                                                     {"shared_expert_intermediate_size", expert_dim},
                                                                     {"hc_count", streams},
                                                                     {"hc_lowrank", rank},
                                                                     {"linear_key_head_dim", gdn_dim},
                                                                     {"linear_value_head_dim", gdn_dim},
                                                                     {"linear_num_key_heads", gdn_k_heads},
                                                                     {"linear_num_value_heads", gdn_v_heads},
                                                                     {"linear_conv_kernel_dim", conv_kernel},
                                                                     {"indexer_compress_ratio", block_width},
                                                                     {"indexer_n_heads", index_heads},
                                                                     {"indexer_kv_heads", 1},
                                                                     {"indexer_head_dim", index_dim},
                                                                     {"indexer_budget", block_width * block_budget},
                                                                     {"ngram_size", ple_dilation},
                                                                     {"heads_per_ngram", ple_heads / 2},
                                                                     {"ple_embed_dim", hidden},
                                                                     {"ple_conv_kernel_size", conv_kernel},
                                                                     {"split_ngram_parts", shards},
                                                                     {"eos_token_id", ple_eos},
                                                                     {"max_position_embeddings", config.context}}) {
        require(text.at(key).u64() == expected,
                ErrorCode::unsupported,
                "Unsupported official Qwen4 parameter: " + std::string(key));
    }
    const auto& sections = rope.at("mrope_section").array();
    const auto& ple_layers = text.at("ple_layer_ids").array();
    require(plan.size() == layers && sections.size() == 3 && sections[0].u64() == 11 && sections[1].u64() == 11 &&
                sections[2].u64() == 10 && ple_layers.size() == 1 && ple_layers[0].u64() == ple_layer + 1,
            ErrorCode::unsupported,
            "Unsupported official Qwen4 layer plan");

    std::set<std::string_view> used;
    const auto physical =
        [&](const std::string& name, std::span<const uint64_t> shape, DType type = DType::bf16) -> const Tensor& {
        const auto it = model.weights.tensors.find(name);
        require(it != model.weights.tensors.end(), ErrorCode::invalid_format, "Missing Qwen4 tensor: " + name);
        require(it->second.dtype == type && std::ranges::equal(it->second.shape, shape),
                ErrorCode::invalid_format,
                "Official Qwen4 tensor shape or type: " + name);
        used.insert(it->first);
        return it->second;
    };
    const auto tensor_view = [&](const std::string& name, std::initializer_list<uint64_t> shape) {
        const auto entry = model.weights.tensors.find(name);
        require(entry != model.weights.tensors.end(), ErrorCode::invalid_format, "Missing Qwen4 tensor: " + name);
        if (entry->second.dtype != DType::u32) {
            auto tensor = physical(name, shape);
            std::ranges::reverse(tensor.shape);
            return tensor;
        }
        require(quant && shape.size() >= 2 && name.ends_with(".weight"),
                ErrorCode::invalid_format,
                "Missing MLX affine descriptor: " + name);
        const auto prefix = name.substr(0, name.size() - 7);
        const auto* override = quant->find(prefix);
        if (!override && prefix.starts_with("mtp.")) {
            override = quant->find("language_model." + prefix);
        }
        const auto& spec = override ? *override : *quant;
        const auto bits = spec.at("bits").u64(), group = spec.at("group_size").u64();
        const auto* mode = spec.find("mode");
        require((!mode || mode->string() == "affine") && (bits == 4 || bits == 5 || bits == 6 || bits == 8) &&
                    (group == 32 || group == 64 || group == 128),
                ErrorCode::unsupported,
                "Unsupported MLX affine descriptor: " + name);
        std::vector<uint64_t> packed(shape);
        const auto columns = packed.back();
        require(columns % group == 0, ErrorCode::invalid_format, "MLX affine row width: " + name);
        packed.back() = columns * bits / 32;
        auto tensor = physical(name, packed, DType::u32);
        packed.back() = columns / group;
        const auto scale_type = model.weights.tensors.find(prefix + ".scales");
        require(scale_type != model.weights.tensors.end() && floating(scale_type->second.dtype),
                ErrorCode::invalid_format,
                "Missing MLX affine scales: " + name);
        const auto& scales = physical(prefix + ".scales", packed, scale_type->second.dtype);
        const auto& biases = physical(prefix + ".biases", packed, scales.dtype);
        tensor.affine = std::make_shared<AffineWeight>(AffineWeight{uint32_t(bits), uint32_t(group), scales, biases});
        tensor.shape.assign(shape.begin(), shape.end());
        std::ranges::reverse(tensor.shape);
        return tensor;
    };
    const auto bind = [&](std::string logical, const std::string& name, std::initializer_list<uint64_t> shape) {
        auto tensor = tensor_view(name, shape);
        model.qwen_text_views.emplace(std::move(logical), std::move(tensor));
    };

    const auto slice_rows = [](Tensor tensor, uint64_t start, uint64_t rows) {
        const auto total = tensor.shape[1];
        const auto trim = [&](Tensor& source) {
            const auto stride = source.bytes / total;
            source.offset += start * stride;
            source.bytes = rows * stride;
        };
        if (tensor.affine) {
            auto affine = std::make_shared<AffineWeight>(*tensor.affine);
            trim(affine->scales);
            trim(affine->biases);
            tensor.affine = std::move(affine);
        }
        trim(tensor);
        tensor.shape[1] = rows;
        return tensor;
    };
    const std::string root = mlx ? "language_model.model." : "model.language_model.";
    bind("token_embd.weight", root + "embed_tokens.weight", {vocab, hidden});
    bind("output.weight", mlx ? "language_model.lm_head.weight" : "lm_head.weight", {vocab, hidden});
    const auto hc = [&](const std::string& logical, const std::string& native, bool branch) {
        bind(logical + "_norm.weight", native + "hc_norm.weight", {wide});
        bind(logical + "_down.weight", native + "input_mix_weight_down.weight", {rank, wide});
        bind(logical + "_up.weight", native + "input_mix_weight_up.weight", {wide, rank});
        if (branch) {
            bind(logical + "_inject.weight", native + "block_inject_weight.weight", {streams, wide});
        }
    };
    hc("output_hc", root + "hyper_connection_mixer.", false);
    const bool mtp = model.weights.tensors.contains("mtp.fc_embedding.weight");
    if (mtp) {
        const auto& draft = text.at("mtp");
        const auto& draft_plan = draft.at("layer_types").array();
        require(draft.at("num_hidden_layers").u64() == 1 && draft.at("rope_theta").real() == theta &&
                    draft_plan.size() == 1 && draft_plan[0].string() == "full_attention" &&
                    std::holds_alternative<std::nullptr_t>(draft.at("mtp_use_hidden_state_from_layer").data),
                ErrorCode::unsupported,
                "Unsupported Qwen4 MTP profile");
        bind("mtp.embedding_norm.weight", "mtp.pre_fc_norm_embedding.weight", {hidden});
        bind("mtp.hidden_norm.weight", "mtp.pre_fc_norm_hidden.weight", {wide});
        bind("mtp.embedding.weight", "mtp.fc_embedding.weight", {hidden, hidden});
        bind("mtp.hidden.weight", "mtp.fc_hidden.weight", {hidden, hidden});
        hc("mtp.output_hc", "mtp.hyper_connection_mixer.", false);
    }
    for (size_t i = 0; i < layers + static_cast<size_t>(mtp); ++i) {
        const bool is_draft = i == layers;
        const bool sparse = is_draft || sparse_layer(i);
        if (!is_draft) {
            require(plan[i].string() == (sparse ? "full_attention" : "linear_attention"),
                    ErrorCode::unsupported,
                    "Unsupported official Qwen4 attention schedule");
            model.layer_plan.push_back(sparse ? LayerKind::sparse_attention : LayerKind::gated_delta);
        }
        const auto p = "blk." + std::to_string(i) + ".";
        const auto native = is_draft ? "mtp.layers.0." : root + "layers." + std::to_string(i) + ".";
        const auto layer =
            [&](const std::string& logical, const std::string& name, std::initializer_list<uint64_t> shape) {
                bind(p + logical, native + name, shape);
            };
        hc(p + "hc_attn", native + "attn_hyper_connection.", true);
        hc(p + "hc_ffn", native + "mlp_hyper_connection.", true);
        layer("ffn_gate_inp.weight", "mlp.gate.weight", {experts, hidden});
        layer("ffn_gate_inp_shexp.weight", "mlp.shared_expert_gate.weight", {1, hidden});
        if (mlx) {
            layer("ffn_gate_exps.weight", "mlp.switch_mlp.gate_proj.weight", {experts, expert_dim, hidden});
            layer("ffn_up_exps.weight", "mlp.switch_mlp.up_proj.weight", {experts, expert_dim, hidden});
            layer("ffn_down_exps.weight", "mlp.switch_mlp.down_proj.weight", {experts, hidden, expert_dim});
        } else {
            layer("ffn_gate_up_exps.weight", "mlp.experts.gate_up_proj", {experts, 2 * expert_dim, hidden});
            layer("ffn_down_exps.weight", "mlp.experts.down_proj", {experts, hidden, expert_dim});
        }
        for (const std::string projection : {"gate", "up", "down"}) {
            const bool down = projection == "down";
            layer("ffn_" + projection + "_shexp.weight",
                  "mlp.shared_expert." + projection + "_proj.weight",
                  {down ? hidden : expert_dim, down ? expert_dim : hidden});
        }
        if (sparse) {
            layer("attn_q.weight", "self_attn.q_proj.weight", {2 * heads * head_dim, hidden});
            layer("attn_k.weight", "self_attn.k_proj.weight", {kv_width, hidden});
            layer("attn_v.weight", "self_attn.v_proj.weight", {kv_width, hidden});
            layer("attn_q_norm.weight", "self_attn.q_norm.weight", {head_dim});
            layer("attn_k_norm.weight", "self_attn.k_norm.weight", {head_dim});
            layer("attn_output.weight", "self_attn.o_proj.weight", {hidden, heads * head_dim});
            const auto qk =
                tensor_view(native + "self_attn.indexer.index_qk_proj.weight", {(index_heads + 1) * index_dim, hidden});
            model.qwen_text_views.emplace(p + "indexer.q_proj.weight", slice_rows(qk, 0, index_heads * index_dim));
            model.qwen_text_views.emplace(p + "indexer.k_proj.weight",
                                          slice_rows(qk, index_heads * index_dim, index_dim));
            layer("indexer.k_norm.weight", "self_attn.indexer.k_layernorm.weight", {index_dim});
            layer("indexer.q_norm.weight", "self_attn.indexer.q_layernorm.weight", {index_dim});
        } else {
            layer("attn_qkv.weight", "linear_attn.in_proj_qkv.weight", {gdn_qkv, hidden});
            layer("attn_gate.weight", "linear_attn.in_proj_z.weight", {gdn_v_width, hidden});
            layer("ssm_alpha.weight", "linear_attn.in_proj_a.weight", {gdn_v_heads, hidden});
            layer("ssm_beta.weight", "linear_attn.in_proj_b.weight", {gdn_v_heads, hidden});
            layer("ssm_conv1d.weight",
                  "linear_attn.conv1d.weight",
                  {gdn_qkv, mlx ? conv_kernel : 1, mlx ? 1 : conv_kernel});
            layer("ssm_dt.bias", "linear_attn.dt_bias", {gdn_v_heads});
            layer("ssm_a", "linear_attn.A_log", {gdn_v_heads});
            layer("ssm_norm.weight", "linear_attn.norm.weight", {gdn_dim});
            layer("ssm_out.weight", "linear_attn.out_proj.weight", {hidden, gdn_v_width});
        }
        if (i == ple_layer) {
            layer("ple_key.weight", "ple.key_proj.weight", {wide, hidden});
            layer("ple_value.weight", "ple.value_proj.weight", {hidden, hidden});
            for (const std::string norm : {"key", "query", "conv"}) {
                layer("ple_norm_" + norm + ".weight", "ple.norm_" + norm + ".weight", {wide});
            }
            layer("ple_conv1d.weight", "ple.conv1d.weight", {wide, mlx ? conv_kernel : 1, mlx ? 1 : conv_kernel});
            const auto emb = native + "ple.ple_embedding.";
            const auto integers = [&](const std::string& key, auto& dest) {
                static_assert(std::endian::native == std::endian::little);
                const auto& source = physical(emb + key, std::array<uint64_t, 1>{dest.size()}, DType::i64);
                const auto data = source.data();
                std::memcpy(dest.data(), data.data(), data.size());
                require(std::ranges::all_of(dest, [](uint64_t value) { return value <= INT64_MAX; }),
                        ErrorCode::invalid_format,
                        "Negative Qwen4 N-gram parameter");
            };
            integers("layer_multipliers", config.ngram_multipliers);
            integers("ngram_heads_offsets", config.ngram_offsets);
            integers("ngram_heads_vocab_sizes", config.ngram_sizes);
            config.ngram_shard_rows = 1250028;
            if (mlx && model.weights.tensors.contains(emb + "ngram_embedding.weight_scale")) {
                const auto& scale = physical(emb + "ngram_embedding.weight_scale", std::array<uint64_t, 1>{1});
                take(cpu::decode(scale.dtype, scale.data(), std::span(&config.ngram_scale, 1)));
                require(std::isfinite(config.ngram_scale) && config.ngram_scale > 0,
                        ErrorCode::invalid_format,
                        "Invalid Qwen4 N-gram scale");
            }
            for (uint64_t shard = 0; shard < shards; ++shard) {
                const auto id = std::to_string(shard);
                bind("per_layer_token_embd." + id,
                     emb + (mlx ? "ngram_embedding.shards." : "ngram_embedding.shard_") + id + ".weight",
                     {config.ngram_shard_rows, ple_dim});
            }
        }
    }
    require(std::ranges::all_of(config.ngram_multipliers, [](uint64_t m) { return m > 0; }),
            ErrorCode::invalid_format,
            "Zero Qwen4 N-gram hash multiplier");
    uint64_t end = 0;
    for (size_t i = 0; i < ple_heads; ++i) {
        require(config.ngram_offsets[i] >= end && config.ngram_sizes[i] > 0,
                ErrorCode::invalid_format,
                "Qwen4 N-gram table ranges");
        end = checked_add(config.ngram_offsets[i], config.ngram_sizes[i]);
        require(end <= shards * config.ngram_shard_rows, ErrorCode::bounds, "Qwen4 N-gram table range exceeds tensor");
    }
    for (const auto& [name, tensor] : model.weights.tensors) {
        (void)tensor;
        require(used.contains(name) || name.starts_with(mlx ? "vision_tower." : "model.visual.") ||
                    name.starts_with("mtp."),
                ErrorCode::unsupported,
                "Unexpected official Qwen4 tensor: " + name);
    }
    model.architecture = "qwen4exp";
    model.config = config;
    model.text_tensors = used.size();
}

/** @brief 前向失败后隔离整个会话，直到调用者重置所有可变状态。 */
struct Qwen4Session::Impl {
    std::vector<Qwen4VisualSpan> visuals;
    bool visual_row(uint64_t pos, std::span<float> out) const {
        for (const auto& span : visuals) {
            if (pos < span.start) {
                break;
            }
            auto offset = (pos - span.start) * hidden;
            if (offset < span.features.size()) {
                std::copy_n(span.features.data() + offset, hidden, out.data());
                return true;
            }
        }
        return false;
    }
    struct LayerState {
        Floats conv, recurrent;
        Floats keys, values;
        std::array<float, index_dim> index_sum{};
        Floats index_blocks;
    };

    Model model;
    const Qwen4MoeConfig& config;
    bool safetensors;
    std::unique_ptr<Qwen4ProjectionBackend> backend;
    std::unique_ptr<Qwen4GraphBackend> graph;
    bool mtp;
    LayerState draft_state;
    Floats previous_hidden;
    Qwen4MtpStats draft_stats;
    uint32_t draft_depth = 1, full_draft_streak = 0;
    uint32_t draft_rounds = 0;
    struct DraftSample {
        double time_per_token = 0;
        uint32_t observations = 0;
    };
    std::array<DraftSample, Qwen4GraphBackend::max_draft_depth + 1> draft_samples{};
    std::array<LayerState, layers> state;
    std::array<uint32_t, ple_dilation - 1> predecessors{};
    qwen4_lookup::LookupIndex lookup;
    qwen4_lookup::LookupAcceptance lookup_acceptance;
    uint64_t narrow_draft_after = 0, multilingual_draft_after = 0;
    Floats ple_conv = Floats(ple_history * wide);
    uint64_t capacity, position = 0;
    bool failed = false;

    explicit Impl(Model&& weights, uint64_t limit, std::unique_ptr<Qwen4ProjectionBackend> projections, bool enable_mtp,
                  std::unique_ptr<Qwen4GraphBackend> device_graph) :
        model(std::move(weights)), config(model.config), safetensors(model.weights.format == "sharded-safetensors"),
        backend(std::move(projections)), graph(std::move(device_graph)), mtp(enable_mtp),
        previous_hidden(mtp && !graph ? wide : 0), capacity(limit) {
        if (graph) {
            take(graph->bind(model, capacity, mtp));
        } else {
            for (size_t i = 0; i < layers; ++i) {
                if (!sparse_layer(i)) {
                    state[i].conv.resize((conv_kernel - 1) * gdn_qkv);
                    state[i].recurrent.resize(gdn_v_width * gdn_dim);
                }
            }
        }
        reset();
    }

    void reset() {
        position = 0;
        draft_state = {};
        std::ranges::fill(previous_hidden, 0.f);
        draft_stats = {};
        draft_depth = graph && graph->parallel_draft() ? 3 : 1;
        full_draft_streak = 0;
        draft_rounds = 0;
        draft_samples = {};
        predecessors.fill(ple_eos);
        lookup = {};
        lookup_acceptance = {};
        narrow_draft_after = multilingual_draft_after = 0;
        std::ranges::fill(ple_conv, 0.f);
        for (auto& layer : state) {
            std::ranges::fill(layer.conv, 0.f);
            std::ranges::fill(layer.recurrent, 0.f);
            layer.keys.clear();
            layer.values.clear();
            layer.index_sum.fill(0.f);
            layer.index_blocks.clear();
        }
        failed = false;
    }

    const Tensor& tensor(const std::string& name) const {
        const auto& weights = safetensors ? model.qwen_text_views : model.weights.tensors;
        return weights.at(name);
    }

    Floats parameters(const std::string& name) const {
        const auto& t = tensor(name);
        const auto info = type_info(t.dtype);
        Floats out(t.bytes / info.block_bytes * info.block_elements);
        take(cpu::decode(t.dtype, t.data(), out));
        return out;
    }

    Floats norm(std::span<const float> x, const std::string& name, size_t width) const {
        auto gain = parameters(name);
        if (safetensors && !name.ends_with("ssm_norm.weight")) {
            for (auto& value : gain) {
                value += 1.f;
            }
        }
        return rms(x, gain, width);
    }

    void read_row(const Tensor& t, uint64_t row, std::span<float> out) const {
        if (t.affine) {
            take(cpu::decode_affine_row(t, row, out));
            return;
        }
        const auto stride = t.bytes / t.shape[1];
        take(cpu::decode(t.dtype, t.owner->slice(t.offset + row * stride, stride), out));
    }

    Floats project(const std::string& name, std::span<const float> x, size_t expert = 0) const {
        const auto& t = tensor(name);
        const auto rows = t.shape.size() > 1 ? t.shape[1] : 1;
        const auto stride = t.shape.size() == 3 ? t.bytes / t.shape[2] : t.bytes;
        if (t.affine) {
            Floats weights(x.size()), output(rows);
            for (size_t row = 0; row < rows; ++row) {
                take(cpu::decode_affine_row(t, expert * rows + row, weights));
                float sum = 0;
                for (size_t i = 0; i < x.size(); ++i) {
                    sum = std::fma(weights[i], x[i], sum);
                }
                output[row] = sum;
            }
            return output;
        }
        if (backend && t.dtype != DType::f16) {
            const auto key = t.shape.size() == 3 ? name + "#" + std::to_string(expert) : name;
            const Tensor view{key, t.dtype, {rows, t.shape[0]}, t.offset + expert * stride, stride, t.owner};
            auto result = take(backend->project(view, x, cpu::DotReduction::arm_matrix_fma64));
            require(result.size() == rows, ErrorCode::numerical, "Qwen4 Metal projection output shape");
            return result;
        }
        const auto bytes = t.owner->slice(t.offset + expert * stride, stride);
        if (packed_projection(t.dtype)) {
            return take(cpu::matvec_q8(t.dtype, bytes, rows, t.shape[0], x, cpu::Q8Reduction::packed));
        }
        const auto math =
            t.dtype == DType::f16 ? cpu::DotReduction::sequential_f32 : cpu::DotReduction::arm_matrix_fma64;
        return take(cpu::matvec(t.dtype, bytes, rows, t.shape[0], x, math));
    }

    struct Mixed {
        Floats values;
        std::array<float, streams> injection{};
    };

    Mixed mix(std::span<const float> residual, const std::string& prefix, bool branch = true) const {
        auto normalized = norm(residual, prefix + "_norm.weight", hidden);
        auto down = project(prefix + (branch && !safetensors ? "_down_inject.weight" : "_down.weight"), normalized);
        if (branch && safetensors) {
            const auto scatter = project(prefix + "_inject.weight", normalized);
            down.insert(down.end(), scatter.begin(), scatter.end());
        }
        // GGUF 将低秩投影和四路注入投影按行拼接，二者共用归一化输入。
        for (auto& value : down) {
            value /= streams;
        }
        auto reduced = take(cpu::activate(std::span(down).first(rank), cpu::Activation::silu));
        const auto gates = project(prefix + "_up.weight", reduced);
        Mixed mix{Floats(hidden)};
        for (size_t s = 0; s < streams; ++s) {
            for (size_t j = 0; j < hidden; ++j) {
                const auto i = s * hidden + j;
                mix.values[j] += normalized[i] * sigmoid(gates[i]);
            }
            if (branch) {
                mix.injection[s] = 2 * sigmoid(down[rank + s]);
            }
        }
        for (auto& x : mix.values) {
            x /= streams;
        }
        return mix;
    }

    static void inject(std::span<float> residual, std::span<const float> branch, const Mixed& mix) {
        for (size_t s = 0; s < streams; ++s) {
            for (size_t j = 0; j < hidden; ++j) {
                residual[s * hidden + j] += branch[j] * mix.injection[s];
            }
        }
        require(std::ranges::all_of(residual, [](float value) { return std::isfinite(value); }),
                ErrorCode::numerical,
                "Qwen4 residual overflow");
    }

    std::array<uint64_t, ple_heads>
    ngram_indices(uint32_t token, std::array<uint32_t, ple_dilation - 1> history) const {
        const auto& multipliers = config.ngram_multipliers;
        const uint64_t prev = history[0];
        const uint64_t older = prev == ple_eos ? ple_eos : history[1];
        const auto bigram = (token * multipliers[0]) ^ (prev * multipliers[1]);
        const auto trigram = bigram ^ (older * multipliers[2]);
        std::array<uint64_t, ple_heads> indices;
        for (size_t i = 0; i < ple_heads; ++i) {
            const auto hash = i < ple_heads / 2 ? bigram : trigram;
            const auto size = config.ngram_sizes[i];
            // Transformers 的张量哈希采用有符号 I64 和非负取模。
            const auto remainder =
                safetensors && (hash >> 63) ? (size - (uint64_t{0} - hash) % size) % size : hash % size;
            indices[i] = config.ngram_offsets[i] + remainder;
        }
        return indices;
    }

    const Tensor& ngram_shard(uint64_t row) const {
        return tensor("per_layer_token_embd." + std::to_string(row / config.ngram_shard_rows));
    }

    void stage_ngram_row(uint64_t row, std::vector<std::byte>& packed) const {
        const auto& shard = ngram_shard(row);
        const auto local = row % config.ngram_shard_rows;
        const auto append = [&](const Tensor& t, uint32_t stride) {
            const auto data = t.owner->slice(t.offset + local * stride, stride);
            packed.insert(packed.end(), data.begin(), data.end());
        };
        append(shard, ple_dim * shard.affine->bits / 8);
        append(shard.affine->scales, 8);
        append(shard.affine->biases, 8);
    }

    void lookup_ngram(uint32_t token, std::span<float> embedding,
                      std::array<uint32_t, ple_dilation - 1> history) const {
        const auto indices = ngram_indices(token, history);
        for (size_t i = 0; i < ple_heads; ++i) {
            const auto row = indices[i];
            const auto out = embedding.subspan(i * ple_dim, ple_dim);
            if (safetensors) {
                read_row(ngram_shard(row), row % config.ngram_shard_rows, out);
            } else {
                read_row(tensor("per_layer_token_embd.weight"), row, out);
            }
            if (config.ngram_scale != 1.f) {
                for (auto& value : out) {
                    value *= config.ngram_scale;
                }
            }
        }
    }

    void lookup_ngram(uint32_t token, std::span<float> embedding) const {
        lookup_ngram(token, embedding, predecessors);
    }

    void embed_ngram(std::span<float> residual, uint32_t token, const std::string& p) {
        Floats embedding(hidden);
        lookup_ngram(token, embedding);
        auto key = norm(project(p + "ple_key.weight", embedding), p + "ple_norm_key.weight", hidden);
        auto query = norm(residual, p + "ple_norm_query.weight", hidden);
        const auto value = project(p + "ple_value.weight", embedding);
        Floats gated(wide);
        for (size_t i = 0; i < streams; ++i) {
            const auto k = std::span(key).subspan(i * hidden, hidden);
            const auto q = std::span(query).subspan(i * hidden, hidden);
            const float score =
                take(cpu::dot_f32(k, q, cpu::DotReduction::arm_fma16)) / std::sqrt(static_cast<float>(hidden));
            const float magnitude = std::sqrt(std::max(std::abs(score), eps));
            const float gate = sigmoid(score == 0 ? 0.f : std::copysign(magnitude, score));
            for (size_t j = 0; j < hidden; ++j) {
                gated[i * hidden + j] = gate * value[j];
            }
        }

        auto normalized = norm(gated, p + "ple_norm_conv.weight", hidden);
        const auto weights = parameters(p + "ple_conv1d.weight");
        const size_t slot = position % ple_history;
        // 环槽保存前九个归一化词元，四个卷积采样点的间距为三。
        Floats conv(wide);
        for (size_t i = 0; i < wide; ++i) {
            const auto w = std::span(weights).subspan(i * conv_kernel, conv_kernel);
            float sum = 0.f;
            for (size_t tap = 0; tap < conv_kernel - 1; ++tap) {
                const size_t previous = (slot + tap * ple_dilation) % ple_history;
                sum += w[tap] * ple_conv[previous * wide + i];
            }
            conv[i] = sum + w.back() * normalized[i];
        }
        auto activated = take(cpu::activate(conv, cpu::Activation::silu));
        for (size_t i = 0; i < wide; ++i) {
            residual[i] += gated[i] + activated[i];
            ple_conv[slot * wide + i] = normalized[i];
        }
    }

    Floats gdn(std::span<const float> x, const std::string& p, LayerState& layer) const {
        const auto qkv = project(p + (safetensors ? "attn_qkv.weight" : "attn_qkv_gate.weight"), x);
        const auto ba = safetensors ? Floats{} : project(p + "ssm_beta_alpha.weight", x);
        const auto alpha = safetensors ? project(p + "ssm_alpha.weight", x) : Floats{};
        const auto beta = safetensors ? project(p + "ssm_beta.weight", x) : Floats{};
        auto decay = parameters(p + "ssm_a");
        if (safetensors) {
            for (auto& value : decay) {
                value = -std::exp(value);
            }
        }
        auto gates =
            take(cpu::delta_gates(safetensors ? std::span<const float>(alpha) : std::span(ba).last(gdn_v_heads),
                                  safetensors ? std::span<const float>(beta) : std::span(ba).first(gdn_v_heads),
                                  parameters(p + "ssm_dt.bias"),
                                  decay));
        auto conv = take(cpu::causal_conv1d(
            std::span(qkv).first(gdn_qkv), parameters(p + "ssm_conv1d.weight"), layer.conv, 1, gdn_qkv, conv_kernel));
        const auto y = std::span(conv.activated);
        constexpr size_t k_width = gdn_k_heads * gdn_dim;
        const auto q = take(cpu::gdn_l2_norm(y.first(k_width), gdn_dim, eps));
        const auto k = take(cpu::gdn_l2_norm(y.subspan(k_width, k_width), gdn_dim, eps));
        auto delta = take(cpu::gated_delta({1, gdn_k_heads, gdn_v_heads, gdn_dim, safetensors},
                                           q,
                                           k,
                                           y.last(gdn_v_width),
                                           gates.log_decay,
                                           gates.beta,
                                           layer.recurrent,
                                           cpu::DotReduction::arm_fma16));
        auto out = norm(delta.values, p + "ssm_norm.weight", gdn_dim);
        const auto z = safetensors ? project(p + "attn_gate.weight", x) : Floats{};
        const auto gate = safetensors ? std::span<const float>(z) : std::span(qkv).last(gdn_v_width);
        multiply(out, take(cpu::activate(gate, cpu::Activation::sigmoid)));
        auto projected = project(p + "ssm_out.weight", out);
        layer.conv = std::move(conv.history);
        layer.recurrent = std::move(delta.state);
        return projected;
    }

    void append_index(std::span<const float> x, const std::string& p, LayerState& layer) const {
        const auto key = project(p + "indexer.k_proj.weight", x);
        for (size_t i = 0; i < index_dim; ++i) {
            layer.index_sum[i] += round_f16(key[i]);
        }
        if ((position + 1) % block_width == 0) {
            // 完整块先平均原始键，再作归一化和首位置的 RoPE。
            for (auto& v : layer.index_sum) {
                v /= block_width;
            }
            const auto normalized = norm(layer.index_sum, p + "indexer.k_norm.weight", index_dim);
            const auto pooled =
                take(cpu::rope_half_split(normalized, 1, index_dim, rotary, position + 1 - block_width, theta));
            for (float value : pooled) {
                layer.index_blocks.push_back(round_f16(value));
            }
            layer.index_sum.fill(0.f);
        }
    }

    Floats
    attend(std::span<const float> q, std::span<const float> x, const std::string& p, const LayerState& layer) const {
        const auto attend_rows = [&](std::span<const float> keys, std::span<const float> values) {
            const auto count = keys.size() / kv_width;
            return take(cpu::causal_gqa(
                            {q, keys, values, 1, count, heads, kv_heads, head_dim, count - 1, 0, 0, 1.f / 16}))
                .values;
        };
        const size_t blocks = layer.index_blocks.size() / index_dim;
        if (blocks <= block_budget) {
            return attend_rows(layer.keys, layer.values);
        }

        const auto iq = norm(project(p + "indexer.q_proj.weight", x), p + "indexer.q_norm.weight", index_dim);
        const auto rq = take(cpu::rope_half_split(iq, index_heads, index_dim, rotary, position, theta));
        std::vector<std::pair<float, size_t>> scores;
        scores.reserve(blocks);
        for (size_t b = 0; b < blocks; ++b) {
            const auto key = std::span(layer.index_blocks).subspan(b * index_dim, index_dim);
            float sum = 0.f;
            for (size_t h = 0; h < index_heads; ++h) {
                const auto query = std::span(rq).subspan(h * index_dim, index_dim);
                sum += std::max(0.f, take(cpu::dot_f32(query, key, cpu::DotReduction::arm_fma16)));
            }
            scores.emplace_back(-sum, b);
        }
        std::nth_element(scores.begin(), scores.begin() + block_budget, scores.end());
        scores.resize(block_budget);
        std::ranges::sort(scores, {}, &std::pair<float, size_t>::second);

        Floats keys, values;
        keys.reserve((block_budget + 1) * block_width * kv_width);
        values.reserve(keys.capacity());
        const auto gather = [&](size_t first, size_t count) {
            const auto k = std::span(layer.keys).subspan(first * kv_width, count * kv_width);
            const auto v = std::span(layer.values).subspan(first * kv_width, count * kv_width);
            keys.insert(keys.end(), k.begin(), k.end());
            values.insert(values.end(), v.begin(), v.end());
        };
        for (const auto& score : scores) {
            gather(score.second * block_width, block_width);
        }
        // 尾部的未完成块始终可见，且不占完整块预算。
        gather(blocks * block_width, (position + 1) % block_width);
        return attend_rows(keys, values);
    }

    Floats qsa(std::span<const float> x, const std::string& p, LayerState& layer) const {
        const auto qg = project(p + "attn_q.weight", x);
        Floats q, gate;
        q.reserve(heads * head_dim);
        gate.reserve(heads * head_dim);
        for (size_t h = 0; h < heads; ++h) {
            const auto pair = std::span(qg).subspan(h * 2 * head_dim, 2 * head_dim);
            q.insert(q.end(), pair.begin(), pair.begin() + head_dim);
            gate.insert(gate.end(), pair.begin() + head_dim, pair.end());
        }
        q = norm(q, p + "attn_q_norm.weight", head_dim);
        const auto k = norm(project(p + "attn_k.weight", x), p + "attn_k_norm.weight", head_dim);
        const auto rq = take(cpu::rope_half_split(q, heads, head_dim, rotary, position, theta));
        const auto rk = take(cpu::rope_half_split(k, kv_heads, head_dim, rotary, position, theta));
        const auto value = project(p + "attn_v.weight", x);
        for (size_t j = 0; j < kv_width; ++j) {
            layer.keys.push_back(round_f16(rk[j]));
            layer.values.push_back(round_f16(value[j]));
        }
        append_index(x, p, layer);
        auto out = attend(rq, x, p, layer);
        multiply(out, take(cpu::activate(gate, cpu::Activation::sigmoid)));
        return project(p + "attn_output.weight", out);
    }

    Floats ffn(std::span<const float> x, const std::string& p) const {
        const auto expert = [&](std::string_view suffix, size_t id) {
            if (safetensors && suffix == "_exps.weight" &&
                model.qwen_text_views.contains(p + "ffn_gate_up_exps.weight")) {
                auto gate_up = project(p + "ffn_gate_up_exps.weight", x, id);
                auto up = std::span(gate_up).last(expert_dim);
                multiply(up, take(cpu::activate(std::span(gate_up).first(expert_dim), cpu::Activation::silu)));
                return project(p + "ffn_down_exps.weight", up, id);
            }
            auto up = project(p + "ffn_up" + std::string(suffix), x, id);
            const auto gate = project(p + "ffn_gate" + std::string(suffix), x, id);
            multiply(up, take(cpu::activate(gate, cpu::Activation::silu)));
            return project(p + "ffn_down" + std::string(suffix), up, id);
        };
        const auto routing = take(moe::route(project(p + "ffn_gate_inp.weight", x),
                                             active_experts,
                                             moe::RoutingMath::stable,
                                             moe::WeightPolicy::normalized_selected));
        Floats selected;
        selected.reserve(active_experts * hidden);
        for (const auto id : routing.experts) {
            const auto y = expert("_exps.weight", id);
            selected.insert(selected.end(), y.begin(), y.end());
        }
        auto out = take(moe::weighted_sum(selected, routing.weights, hidden));
        const auto shared = expert("_shexp.weight", 0);
        const float shared_gate = sigmoid(project(p + "ffn_gate_inp_shexp.weight", x)[0]);
        for (size_t j = 0; j < hidden; ++j) {
            out[j] += shared_gate * shared[j];
        }
        return out;
    }

    Floats draft(std::span<const float> embedding, bool logits) {
        const auto e = project("mtp.embedding.weight", norm(embedding, "mtp.embedding_norm.weight", hidden));
        const auto h = norm(previous_hidden, "mtp.hidden_norm.weight", hidden);
        Floats residual(wide);
        for (size_t stream = 0; stream < streams; ++stream) {
            const auto projected = project("mtp.hidden.weight", std::span(h).subspan(stream * hidden, hidden));
            for (size_t i = 0; i < hidden; ++i) {
                residual[stream * hidden + i] = e[i] + projected[i];
            }
        }
        const auto p = "blk." + std::to_string(layers) + ".";
        const auto attn = mix(residual, p + "hc_attn");
        inject(residual, qsa(attn.values, p, draft_state), attn);
        const auto experts = mix(residual, p + "hc_ffn");
        inject(residual, ffn(experts.values, p), experts);
        return logits ? mix(residual, "mtp.output_hc", false).values : Floats{};
    }

    void mark_draft_history(std::span<const uint32_t> tokens) {
        if (!graph->parallel_draft() && !mtp) {
            return;
        }
        // The current anchor was indexed before constructing the verification tree.
        if (graph->parallel_draft() || graph->supports_device_draft_window()) {
            lookup.append(tokens.subspan(lookup.tokens().size() > position ? 1 : 0));
        }
        using Bands = Qwen4DraftVocabularyBands;
        // Like Splash, consider the pending anchor and the preceding 63 committed tokens.
        for (size_t i = 0; i < tokens.size(); ++i) {
            const uint32_t token = tokens[i];
            if (token >= Bands::narrow && token < Bands::trailing) {
                const auto until = position + i + 64;
                narrow_draft_after = until;
                if (token >= Bands::multilingual) {
                    multilingual_draft_after = until;
                }
            }
        }
    }

    Qwen4DraftVocabulary draft_vocabulary(uint32_t anchor) const {
        using Bands = Qwen4DraftVocabularyBands;
        if (position >= narrow_draft_after && (anchor < Bands::narrow || anchor >= Bands::trailing)) {
            return Qwen4DraftVocabulary::narrow;
        }
        if (position >= multilingual_draft_after && (anchor < Bands::multilingual || anchor >= Bands::trailing)) {
            return Qwen4DraftVocabulary::multilingual;
        }
        return Qwen4DraftVocabulary::full;
    }

    Qwen4GraphStep advance_graph(uint32_t token, bool select, bool capture) {
        const auto cursor = static_cast<uint32_t>(position);
        auto step = [&] {
            if (visuals.empty() && graph->supports_token_input()) {
                return take(graph->consume_token(cursor, token, predecessors, select, capture));
            }
            std::array<float, hidden> embedding, ngram;
            if (!visual_row(cursor, embedding)) {
                read_row(tensor("token_embd.weight"), token, embedding);
            }
            lookup_ngram(token, ngram);
            return take(graph->consume(cursor, embedding, ngram, select, capture));
        }();
        if (step.draft) {
            ++draft_stats.proposed;
            draft_stats.accepted += *step.draft == step.selected;
        }
        predecessors = {token, predecessors[0]};
        mark_draft_history(std::span(&token, 1));
        ++position;
        return step;
    }

    template <class F>
    auto consume(uint32_t token, F&& forward) -> Result<decltype(forward())> {
        if (failed) {
            return unexpected_error(ErrorCode::invalid_argument, "Qwen4 session requires reset");
        }
        if (token >= vocab || position >= capacity) {
            return unexpected_error(ErrorCode::bounds, "Qwen4 token or position out of range");
        }
        auto result = attempt(std::forward<F>(forward));
        if (!result) {
            failed = true;
        }
        return result;
    }

    GenerationStep advance(uint32_t token, bool logits) {
        Floats residual(wide);
        const auto row = std::span(residual).first(hidden);
        read_row(tensor("token_embd.weight"), token, row);
        // 草稿只读取已确认词元和上一位置的主模型残差。任何被拒草稿都不会写进主模型状态。
        const auto draft_head = mtp ? draft(row, logits) : Floats{};
        for (size_t s = 1; s < streams; ++s) {
            std::ranges::copy(row, residual.begin() + static_cast<ptrdiff_t>(s * hidden));
        }
        for (size_t i = 0; i < layers; ++i) {
            const auto p = "blk." + std::to_string(i) + ".";
            if (i == ple_layer) {
                embed_ngram(residual, token, p);
            }
            const auto attn = mix(residual, p + "hc_attn");
            const auto branch = sparse_layer(i) ? qsa(attn.values, p, state[i]) : gdn(attn.values, p, state[i]);
            inject(residual, branch, attn);
            const auto expert_mix = mix(residual, p + "hc_ffn");
            inject(residual, ffn(expert_mix.values, p), expert_mix);
        }
        Floats output;
        if (logits) {
            const auto head = mix(residual, "output_hc", false).values;
            if (mtp) {
                Floats draft_logits;
                const auto& weight = tensor("output.weight");
                if (backend && !weight.affine) {
                    const Tensor view{
                        "output.weight", weight.dtype, {vocab, hidden}, weight.offset, weight.bytes, weight.owner};
                    auto pair = take(backend->project_pair(view, draft_head, head));
                    draft_logits = std::move(pair[0]);
                    output = std::move(pair[1]);
                } else {
                    draft_logits = project("output.weight", draft_head);
                    output = project("output.weight", head);
                }
                require(output.size() == vocab && draft_logits.size() == vocab,
                        ErrorCode::numerical,
                        "Qwen4 MTP vocabulary projection shape");
                ++draft_stats.proposed;
                if (take(greedy_token(draft_logits)) == take(greedy_token(output))) {
                    ++draft_stats.accepted;
                }
            } else {
                output = project("output.weight", head);
            }
        }
        if (mtp) {
            previous_hidden = std::move(residual);
        }
        predecessors = {token, predecessors[0]};
        return {std::move(output), ++position};
    }
};

Qwen4Session::Qwen4Session(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {
}
Qwen4Session::~Qwen4Session() = default;
Qwen4Session::Qwen4Session(Qwen4Session&&) noexcept = default;
Qwen4Session& Qwen4Session::operator=(Qwen4Session&&) noexcept = default;

Result<Qwen4Session> Qwen4Session::create(const std::filesystem::path& path, uint64_t capacity,
                                          std::unique_ptr<Qwen4ProjectionBackend> backend, bool mtp,
                                          std::unique_ptr<Qwen4GraphBackend> graph) {
    return attempt([&] {
        auto model = take(inspect_model(path));
        const auto descriptor = describe_model(model);
        require(descriptor.architecture == "qwen4exp", ErrorCode::unsupported, "Expected Qwen4-35B-A3B");
        require(capacity > 0 && capacity <= descriptor.context, ErrorCode::invalid_argument, "Qwen4 context capacity");
        require(!mtp || descriptor.mtp,
                ErrorCode::unsupported,
                "Qwen4 MTP requires a Safetensors checkpoint with MTP weights");
        require(!backend || (!backend->failed() && backend->supports(cpu::DotReduction::arm_matrix_fma64)),
                ErrorCode::invalid_argument,
                "Qwen4 projection backend cannot execute the required arithmetic");
        require(!backend || !std::ranges::any_of(model.qwen_text_views,
                                                 [](const auto& item) { return bool(item.second.affine); }),
                ErrorCode::unsupported,
                "Qwen4 affine weights require the Metal Tensor graph for GPU execution");
        require(!backend || !graph, ErrorCode::invalid_argument, "Choose one Qwen4 device backend");
        return Qwen4Session(
            std::make_unique<Impl>(std::move(model), capacity, std::move(backend), mtp, std::move(graph)));
    });
}

Result<GenerationStep> Qwen4Session::consume(uint32_t token, bool logits) {
    if (!impl_) {
        return unexpected_error(ErrorCode::invalid_argument, "Qwen4 session requires reset");
    }
    return impl_->consume(token, [&] {
        if (impl_->graph) {
            auto step = impl_->advance_graph(token, logits, logits);
            return GenerationStep{std::move(step.logits), impl_->position};
        }
        return impl_->advance(token, logits);
    });
}

Result<SelectedGenerationStep> Qwen4Session::consume_selected(uint32_t token, bool select) {
    if (!impl_) {
        return unexpected_error(ErrorCode::invalid_argument, "Moved Qwen4 session");
    }
    return impl_->consume(token, [&] {
        if (impl_->graph) {
            const auto step = impl_->advance_graph(token, select, false);
            return SelectedGenerationStep{step.selected, impl_->position};
        }
        const auto step = impl_->advance(token, select);
        return SelectedGenerationStep{select ? take(greedy_token(step.logits)) : 0, step.next_position};
    });
}

uint32_t Qwen4Session::prefix_span_limit() const noexcept {
    return impl_ && impl_->graph ? impl_->graph->prefix_width() : 0;
}

uint64_t Qwen4Session::prefill_position() const noexcept {
    return impl_ ? impl_->position : 0;
}

bool Qwen4Session::supports_prefill_tail(size_t rows) const {
    return impl_ && impl_->graph && rows <= impl_->capacity - impl_->position &&
           impl_->graph->supports_prefill_tail(static_cast<uint32_t>(impl_->position), static_cast<uint32_t>(rows));
}

Result<Qwen4GraphStep> Qwen4Session::consume_prefill_tail(std::span<const uint32_t> tokens, bool capture) {
    if (!supports_prefill_tail(tokens.size())) {
        return unexpected_error(ErrorCode::unsupported, "Qwen4 final prefill batch is unavailable");
    }
    Qwen4GraphStep last;
    auto result = consume_prompt_rows(tokens, &last, capture);
    if (!result) {
        return std::unexpected(result.error());
    }
    return last;
}

Result<uint64_t> Qwen4Session::consume_prefix(std::span<const uint32_t> tokens) {
    return consume_prompt_rows(tokens, nullptr, false);
}

Result<uint64_t>
Qwen4Session::consume_prompt_rows(std::span<const uint32_t> tokens, Qwen4GraphStep* last, bool capture) {
    if (!prefix_span_limit()) {
        return unexpected_error(ErrorCode::unsupported, "Qwen4 batched prefill is unavailable");
    }
    if (tokens.empty() || tokens.size() > impl_->capacity - impl_->position ||
        std::ranges::any_of(tokens, [](uint32_t token) { return token >= vocab; })) {
        return unexpected_error(ErrorCode::bounds, "Qwen4 prefill token or position out of range");
    }
    return impl_->consume(tokens.front(), [&] {
        struct HostBatch {
            std::vector<std::array<float, hidden>> embeddings, ngrams;
            std::vector<std::byte> packed;
            std::vector<uint32_t> lookup;
            std::vector<Qwen4GraphInput> inputs;
            std::array<uint32_t, ple_dilation - 1> history;
        };
        // No graph access on the staging thread. Spans refer to vector allocations
        // owned by the returned batch until the synchronous GPU call completes.
        auto prepare = [&](size_t start,
                           size_t width,
                           uint32_t bits,
                           uint64_t position,
                           std::array<uint32_t, ple_dilation - 1>
                               prior) {
            HostBatch batch;
            auto& [embeddings, ngrams, packed, lookup, inputs, history] = batch;
            history = prior;
            inputs.resize(width);
            embeddings.resize(width);
            if (!bits) {
                ngrams.resize(width);
            }
            const bool raw = bits != 0;
            std::unordered_map<uint64_t, uint32_t> staged;
            if (raw) {
                packed.reserve(width * ple_heads * Qwen4PrefillNgrams::row_bytes(bits));
                lookup.reserve(width * ple_heads);
                staged.reserve(width * ple_heads);
            }
            const auto& table = impl_->tensor("token_embd.weight");
            for (size_t i = 0; i < width; ++i) {
                const auto token = tokens[start + i];
                if (!impl_->visual_row(position + i, embeddings[i])) {
                    impl_->read_row(table, token, embeddings[i]);
                }
                if (raw) {
                    for (const auto row : impl_->ngram_indices(token, history)) {
                        const auto [it, inserted] = staged.try_emplace(row, static_cast<uint32_t>(staged.size()));
                        if (inserted) {
                            impl_->stage_ngram_row(row, packed);
                        }
                        lookup.push_back(it->second);
                    }
                    inputs[i] = {embeddings[i], {}};
                } else {
                    impl_->lookup_ngram(token, ngrams[i], history);
                    inputs[i] = {embeddings[i], ngrams[i]};
                }
                history = {token, history[0]};
            }
            return batch;
        };
        std::future<HostBatch> upcoming;
        const auto block = [&](size_t start, size_t width, bool select) {
            if (impl_->visuals.empty() && impl_->graph->supports_device_prefill()) {
                const auto ids = tokens.subspan(start, width);
                const auto position = static_cast<uint32_t>(impl_->position);
                const Qwen4PrefillNgrams batch{{}, {}, impl_->config.ngram_scale, 0, ids, impl_->predecessors};
                const std::vector<Qwen4GraphInput> inputs(width);
                if (select) {
                    *last = take(impl_->graph->prefill_tail(position, inputs, batch, capture));
                } else {
                    take(impl_->graph->prefix_wide(position, inputs, batch));
                }
                impl_->predecessors = {ids.back(), width > 1 ? ids[width - 2] : impl_->predecessors[0]};
                impl_->mark_draft_history(ids);
                impl_->position += width;
                return;
            }
            const auto bits = impl_->graph->prefill_ngram_bits(static_cast<uint32_t>(width));
            auto batch =
                upcoming.valid() ? upcoming.get() : prepare(start, width, bits, impl_->position, impl_->predecessors);
            auto& [embeddings, ngrams, packed, lookup, inputs, history] = batch;
            const size_t remaining = tokens.size() - start - width;
            if (remaining && std::getenv("KS_WORKER_OVERLAP")) {
                const auto next = uint32_t(std::min<size_t>(remaining, prefix_span_limit()));
                upcoming = std::async(std::launch::async,
                                      prepare,
                                      start + width,
                                      next,
                                      impl_->graph->prefill_ngram_bits(next),
                                      impl_->position + width,
                                      history);
            }
            const auto position = static_cast<uint32_t>(impl_->position);
            if (select) {
                *last = take(impl_->graph->prefill_tail(
                    position, inputs, {packed, lookup, impl_->config.ngram_scale, bits}, capture));
            } else {
                take(impl_->graph->prefix_wide(position, inputs, {packed, lookup, impl_->config.ngram_scale, bits}));
            }
            impl_->predecessors = history;
            impl_->mark_draft_history(tokens.subspan(start, width));
            impl_->position += width;
        };
        const auto chunk = prefix_span_limit();
        for (size_t i = 0; i < tokens.size(); i += chunk) {
            const auto width = std::min<size_t>(chunk, tokens.size() - i);
            block(i, width, last && i + width == tokens.size());
        }
        return impl_->position;
    });
}

bool Qwen4Session::supports_verification() const noexcept {
    return impl_ && impl_->graph && (impl_->mtp || impl_->graph->parallel_draft()) &&
           impl_->graph->supports_verification();
}

Result<Qwen4Verification> Qwen4Session::verify_next(uint32_t token, std::span<const uint32_t> eog, bool capture) {
    if (!supports_verification() || !impl_->mtp) {
        return unexpected_error(ErrorCode::unsupported, "Qwen4 two-position verification is unavailable");
    }
    if (impl_->capacity - impl_->position < 2) {
        return unexpected_error(ErrorCode::bounds, "Qwen4 verification needs two available positions");
    }
    return impl_->consume(token, [&] {
        std::array<float, hidden> input, input_ple, draft, draft_ple;
        impl_->read_row(impl_->tensor("token_embd.weight"), token, input);
        impl_->lookup_ngram(token, input_ple);
        const auto position = static_cast<uint32_t>(impl_->position);
        const auto candidate = take(impl_->graph->propose(position, input));
        require(candidate < vocab, ErrorCode::numerical, "Qwen4 draft ID outside vocabulary");
        impl_->read_row(impl_->tensor("token_embd.weight"), candidate, draft);
        impl_->lookup_ngram(candidate, draft_ple, {token, impl_->predecessors[0]});
        const auto inputs = std::array{Qwen4GraphInput{input, input_ple}, Qwen4GraphInput{draft, draft_ple}};
        const bool allow_bonus = std::ranges::find(eog, candidate) == eog.end();
        auto verified = take(impl_->graph->verify(position, inputs, candidate, allow_bonus, capture));
        require(verified.first.selected < vocab &&
                    (!verified.second ||
                     (allow_bonus && verified.first.selected == candidate && verified.second->selected < vocab)),
                ErrorCode::numerical,
                "Qwen4 invalid verification result");
        ++impl_->draft_stats.proposed;
        impl_->draft_stats.accepted += verified.first.selected == candidate;
        impl_->draft_stats.max_draft_depth = std::max(1u, impl_->draft_stats.max_draft_depth);
        ++impl_->draft_stats.verification_batches;
        const uint32_t committed = verified.second ? 2u : 1u;
        impl_->draft_stats.verified_tokens += committed;
        const std::array consumed{token, candidate};
        impl_->mark_draft_history(std::span(consumed).first(committed));
        impl_->predecessors =
            verified.second ? std::array{candidate, token} : std::array{token, impl_->predecessors[0]};
        impl_->position += committed;
        verified.next_position = impl_->position;
        return verified;
    });
}

Result<Qwen4VerificationBatch>
Qwen4Session::verify_adaptive(uint32_t token, std::span<const uint32_t> eog, uint64_t max_steps, bool capture,
                              uint32_t tree_rows, bool learn_lookup) {
    if (!supports_verification() || max_steps < 2 || impl_->capacity - impl_->position < 2) {
        return unexpected_error(ErrorCode::invalid_argument, "Qwen4 verification window has no draft position");
    }
    const bool parallel = impl_->graph->parallel_draft();
    if (parallel && capture) {
        return unexpected_error(ErrorCode::unsupported, "Qwen4 DFlash2 capture requires native token selection");
    }
    // Mixed prompts use the same two-position MTP graph as the resident worker.
    const bool adaptive = impl_->visuals.empty() && !capture && impl_->graph->supports_adaptive_verification();
    const bool tree = (parallel || adaptive) && impl_->graph->supports_device_draft_window();
    const bool mtp_tree = tree && !parallel;
    if (tree && (tree_rows < 2 || tree_rows > Qwen4GraphBackend::max_tree_rows)) {
        return unexpected_error(ErrorCode::invalid_argument, "Qwen4 verification tree width");
    }
    // One MTP projection supplies two siblings, or a child and its lookup continuation.
    if (mtp_tree) {
        tree_rows = std::min(tree_rows, 3u);
    }
    const auto min_depth = parallel ? 3u : 1u;
    const auto max_depth = parallel ? impl_->graph->parallel_draft_depth_limit() : Qwen4GraphBackend::max_draft_depth;
    const auto depth =
        std::min({uint64_t{tree ? std::min(max_depth, tree_rows - 1) : std::min(impl_->draft_depth, max_depth)},
                  max_steps - 1,
                  impl_->capacity - impl_->position - 1});
    const bool tune_depth = adaptive && !tree;
    using Clock = std::chrono::steady_clock;
    const auto started = tune_depth ? Clock::now() : Clock::time_point{};
    const auto observe = [&](uint32_t used, uint32_t accepted) {
        if (!tune_depth || !used || used < impl_->draft_depth) {
            return;
        }
        ++impl_->draft_rounds;
        auto& sample = impl_->draft_samples[used];
        const double per_token = std::chrono::duration<double>(Clock::now() - started).count() / (accepted + 1);
        // The first use can include graph construction. Estimate the marginal rate from warm rounds.
        if (++sample.observations > 1) {
            sample.time_per_token =
                sample.observations == 2 ? per_token : 0.75 * sample.time_per_token + 0.25 * per_token;
        }
        const auto pays = [&](uint32_t alternative, uint32_t reference) {
            const auto& a = impl_->draft_samples[alternative];
            const auto& b = impl_->draft_samples[reference];
            return a.observations < 3 || b.observations < 3 || a.time_per_token <= 1.05 * b.time_per_token ||
                   impl_->draft_rounds % 24 == 0;
        };
        if (used > min_depth && !pays(used, used - 1)) {
            impl_->draft_depth = used - 1;
            impl_->full_draft_streak = 0;
            return;
        }
        if (accepted < used) {
            impl_->full_draft_streak = 0;
            impl_->draft_depth = std::max(min_depth, std::min(used - 1, accepted + 1));
        } else if (++impl_->full_draft_streak >= (used == 1 ? 1u : 2u)) {
            const auto deeper = std::min(used + 1, max_depth);
            if (pays(deeper, used)) {
                impl_->draft_depth = deeper;
            }
            impl_->full_draft_streak = 0;
        }
    };
    if (!parallel && !mtp_tree && (!adaptive || depth == 1)) {
        auto paired = verify_next(token, eog, capture);
        if (!paired) {
            return std::unexpected(std::move(paired.error()));
        }
        observe(1, paired->second.has_value());
        Qwen4VerificationBatch result{{std::move(paired->first)}, paired->next_position, 2, 2, 1};
        if (paired->second) {
            result.steps.push_back(std::move(*paired->second));
        }
        return result;
    }
    return impl_->consume(token, [&] {
        constexpr uint32_t width = Qwen4GraphBackend::max_tree_rows;
        const auto start = static_cast<uint32_t>(impl_->position);
        const auto finish = [&](Qwen4VerificationBatch verified, std::span<const uint32_t> ids, uint32_t used) {
            const auto committed = static_cast<uint32_t>(verified.steps.size());
            require(committed && committed <= used + 1 && ids.size() >= committed,
                    ErrorCode::numerical,
                    "Qwen4 invalid window commit count");
            for (uint32_t i = 0; i < committed; ++i) {
                const auto selected = verified.steps[i].selected;
                require(selected < vocab && (i + 1 == committed || selected == ids[i + 1]),
                        ErrorCode::numerical,
                        "Qwen4 invalid speculative window result");
            }
            if (!tree) {
                verified.physical_rows = verified.valid_rows = used + 1;
                verified.draft_depth = used;
            }
            if (used || !parallel) {
                impl_->draft_stats.proposed += used;
                impl_->draft_stats.accepted += committed - 1;
                const auto levels = verified.draft_depth;
                impl_->draft_stats.max_draft_depth = std::max(impl_->draft_stats.max_draft_depth, levels);
                ++impl_->draft_stats.verification_batches;
                impl_->draft_stats.verified_tokens += committed;
                observe(used, committed - 1);
            }
            impl_->predecessors = {ids[committed - 1], committed > 1 ? ids[committed - 2] : impl_->predecessors[0]};
            impl_->mark_draft_history(ids.first(committed));
            impl_->position += committed;
            verified.next_position = impl_->position;
            return verified;
        };
        std::array<uint32_t, width> ids{};
        ids[0] = token;
        if (tree) {
            auto& lookup = impl_->lookup;
            if (lookup.tokens().size() == start) {
                lookup.append(std::span(&token, 1));
            }
            Qwen4LookupChain chain;
            const auto proposals = lookup.proposals(std::min<size_t>(depth, chain.tokens.size()));
            chain.count = static_cast<uint32_t>(proposals.size());
            std::ranges::copy(proposals, chain.tokens.begin());
            using Prior = qwen4_lookup::LookupAcceptance;
            for (uint32_t i = 0; i < chain.count; ++i) {
                const auto& rates = Prior::kPrior[Prior::lengthBucket(lookup.match().length)][Prior::depthBucket(i)];
                for (uint32_t a = 0; a < Prior::kAgreements; ++a) {
                    chain.rates[Prior::kAgreements * i + a] =
                        learn_lookup ? impl_->lookup_acceptance.rate(
                                           lookup.match().length, i, static_cast<qwen4_lookup::LookupAgreement>(a))
                                     : rates[a];
                }
            }
            auto round = take(impl_->graph->verify_device_draft_window(start,
                                                                       token,
                                                                       static_cast<uint32_t>(depth + 1),
                                                                       impl_->predecessors,
                                                                       eog,
                                                                       impl_->draft_vocabulary(token),
                                                                       chain,
                                                                       tree_rows));
            require(round.verification.steps.size() <= depth + 1 && round.proposed < width &&
                        (!mtp_tree || round.proposed <= depth),
                    ErrorCode::numerical,
                    "Qwen4 device draft window width");
            // Each accepted proposal equals the previous row's selected ID.
            for (size_t i = 1; i < round.verification.steps.size(); ++i) {
                ids[i] = round.verification.steps[i - 1].selected;
            }
            // The GPU reports only lookup nodes actually selected into the
            // tree. Label their accepted prefix and at most one rejection.
            require(round.lookup_rows <= chain.count, ErrorCode::numerical, "Invalid draft lookup outcome");
            const auto verified = std::min<size_t>(round.lookup_rows, round.verification.steps.size());
            std::array<qwen4_lookup::LookupAgreement, Qwen4LookupChain::capacity> labels;
            uint32_t accepted = 0, count = 0;
            for (uint32_t i = 0; i < verified; ++i) {
                labels[count++] = static_cast<qwen4_lookup::LookupAgreement>((round.lookup_agreements >> (2 * i)) & 3u);
                if (round.verification.steps[i].selected != chain.tokens[i]) {
                    break;
                }
                ++accepted;
            }
            const auto length = lookup.match().length;
            auto result = finish(std::move(round.verification), ids, round.proposed);
            if (learn_lookup && count) {
                impl_->lookup_acceptance.observe(length, std::span(labels).first(count), accepted);
            }
            impl_->draft_stats.lookup_verified += count;
            impl_->draft_stats.lookup_accepted += accepted;
            return result;
        }
        std::array<std::array<float, hidden>, width> embeddings, ngrams;
        std::array<Qwen4GraphInput, width> inputs;
        auto preceding = impl_->predecessors;
        const auto& table = impl_->tensor("token_embd.weight");
        std::array<uint32_t, Qwen4GraphBackend::dflash2_proposal_count> block;
        if (parallel) {
            std::array<float, hidden> mask;
            impl_->read_row(table, token, embeddings[0]);
            impl_->read_row(table, Qwen4GraphBackend::dflash2_mask_token, mask);
            block =
                take(impl_->graph->propose_block(start, token, embeddings[0], mask, impl_->draft_vocabulary(token)));
        }
        uint32_t used = 0;
        for (uint32_t i = 0; i <= depth; ++i) {
            impl_->read_row(table, ids[i], embeddings[i]);
            impl_->lookup_ngram(ids[i], ngrams[i], preceding);
            inputs[i] = {embeddings[i], ngrams[i]};
            preceding = {ids[i], preceding[0]};
            if (i == depth) {
                break;
            }
            const auto proposal = parallel ? block[i]
                                  : i == 0 ? take(impl_->graph->propose(start, embeddings[i]))
                                           : take(impl_->graph->propose_continuation(start + i, embeddings[i]));
            require(proposal < vocab, ErrorCode::numerical, "Qwen4 draft ID outside vocabulary");
            if (std::ranges::find(eog, proposal) != eog.end()) {
                break;
            }
            ids[++used] = proposal;
        }
        if (parallel && !used) {
            auto step = impl_->advance_graph(token, true, false);
            return Qwen4VerificationBatch{{std::move(step)}, impl_->position, 1, 1, 0};
        }
        const auto proposals = std::span(ids).subspan(1, used);
        return finish(
            take(impl_->graph->verify_window(start, std::span(inputs).first(used + 1), proposals)), ids, used);
    });
}

bool Qwen4Session::uses_metal_graph() const noexcept {
    return impl_ && impl_->graph;
}

bool Qwen4Session::uses_affine_weights() const noexcept {
    return impl_ && impl_->safetensors &&
           (impl_->model.sidecar.find("quantization") || impl_->model.sidecar.find("quantization_config"));
}

Result<void> Qwen4Session::set_visual_inputs(std::vector<Qwen4VisualSpan> spans) {
    if (impl_ && !impl_->failed && spans.empty() && impl_->visuals.empty()) {
        return {};
    }
    if (!impl_ || !impl_->graph || impl_->failed) {
        return unexpected_error(ErrorCode::unsupported, "Vision requires the Metal graph");
    }
    uint64_t end = 0;
    size_t consumed = 0;
    for (auto& v : spans) {
        const auto rows = uint64_t(v.h) * v.w;
        if (!rows || rows > impl_->capacity || v.start < end || v.start + rows > impl_->capacity ||
            (v.features.size() != rows * hidden && !(v.features.empty() && v.start + rows <= impl_->position)) ||
            !std::ranges::all_of(v.features, [](float x) { return std::isfinite(x); })) {
            return unexpected_error(ErrorCode::invalid_argument, "Invalid visual span");
        }
        if (!v.features.empty()) {
            auto hash = validation::content_sha256(std::as_bytes(std::span(v.features)));
            if (!hash) {
                return std::unexpected(hash.error());
            }
            v.digest = std::move(*hash);
        }
        if (v.start < impl_->position) {
            if (consumed >= impl_->visuals.size()) {
                return unexpected_error(ErrorCode::invalid_argument, "New visual span in committed prefix");
            }
            const auto& old = impl_->visuals[consumed++];
            if (v.features.empty()) {
                v.digest = old.digest;
            }
            if (v.start != old.start || v.h != old.h || v.w != old.w || v.digest != old.digest) {
                return unexpected_error(ErrorCode::invalid_argument, "Committed visual span changed");
            }
        }
        end = v.start + rows;
    }
    if (consumed < impl_->visuals.size() && impl_->visuals[consumed].start < impl_->position) {
        return unexpected_error(ErrorCode::invalid_argument, "Committed visual span omitted");
    }
    if (impl_->visuals.empty() && spans.empty()) {
        return {};
    }
    if (auto result = impl_->graph->visual_positions(spans); !result) {
        return result;
    }
    impl_->visuals = std::move(spans);
    return {};
}

Result<void> Qwen4Session::trace_state(uint64_t cursor, const Qwen4TraceSink& sink) {
    if (!impl_ || impl_->failed || !sink || !cursor || cursor > impl_->position || impl_->position - cursor > 1) {
        return unexpected_error(ErrorCode::invalid_argument, "Qwen4 trace cursor");
    }
    if (impl_->graph) {
        return impl_->graph->trace_state(uint32_t(cursor), cursor != impl_->position, sink);
    }
    if (cursor != impl_->position) {
        return unexpected_error(ErrorCode::invalid_argument, "Qwen4 CPU trace cursor");
    }
    return attempt([&] {
               auto emit = [&](const std::string& name, const auto& data) {
                   if (!data.empty()) {
                       sink(name, std::as_bytes(std::span(data)));
                   }
               };
               auto layer = [&](const std::string& prefix, const Impl::LayerState& state) {
                   emit(prefix + "GDN convolution history", state.conv);
                   emit(prefix + "GDN recurrent state", state.recurrent);
                   emit(prefix + "QSA key cache", state.keys);
                   emit(prefix + "QSA value cache", state.values);
                   if (!state.keys.empty()) {
                       emit(prefix + "QSA index sum", state.index_sum);
                   }
                   emit(prefix + "QSA index cache", state.index_blocks);
               };
               emit("blk.1.PLE ring", impl_->ple_conv);
               for (size_t i = 0; i < impl_->state.size(); ++i) {
                   layer("blk." + std::to_string(i) + ".", impl_->state[i]);
               }
               if (impl_->mtp) {
                   layer("mtp.", impl_->draft_state);
                   emit("MTP previous residual", impl_->previous_hidden);
               }
               return true;
           })
        .transform([](bool) {});
}

Result<Qwen4State> Qwen4Session::checkpoint(uint64_t byte_limit) {
    if (!impl_ || !impl_->graph || impl_->failed || !impl_->position) {
        return unexpected_error(ErrorCode::invalid_argument, "No committed Qwen4 graph state");
    }
    return attempt([&] {
        json::Value::Array plan;
        int64_t delta = 0;
        for (const auto& v : impl_->visuals) {
            if (v.start >= impl_->position) {
                break;
            }
            require(v.start + uint64_t(v.h) * v.w <= impl_->position,
                    ErrorCode::invalid_argument,
                    "Cannot checkpoint inside a visual span");
            delta += int64_t(std::max(v.h, v.w)) - int64_t(v.h) * v.w;
            plan.emplace_back(json::Value::Array{json::number(uint64_t(v.start)),
                                                 json::number(uint64_t(v.h)),
                                                 json::number(uint64_t(v.w)),
                                                 json::Value(v.digest)});
        }
        const auto manifest = json::dump(json::Value(json::Value::Array{
            json::number(uint64_t(impl_->position)), json::number(delta), json::Value(std::move(plan))}));
        require(byte_limit >= manifest.size(), ErrorCode::resource_limit, "Snapshot plan exceeds budget");
        auto blocks =
            take(impl_->graph->checkpoint(static_cast<uint32_t>(impl_->position), byte_limit - manifest.size()));
        auto bytes = std::as_bytes(std::span(manifest));
        blocks.push_back({"qwen4.position.v1", {bytes.begin(), bytes.end()}});
        return blocks;
    });
}

Result<void> Qwen4Session::restore(std::span<const uint32_t> history, const Qwen4State& blocks) {
    if (!impl_ || !impl_->graph || impl_->failed || history.empty() || history.size() > impl_->capacity ||
        std::ranges::any_of(history, [](uint32_t id) { return id >= vocab; })) {
        return unexpected_error(ErrorCode::invalid_argument, "Invalid Qwen4 restore position");
    }
    auto result =
        attempt([&] {
            require(!blocks.empty() && blocks.back().name == "qwen4.position.v1",
                    ErrorCode::invalid_format,
                    "Missing position plan");
            const auto& data = blocks.back().data;
            const auto plan = take(json::parse({reinterpret_cast<const char*>(data.data()), data.size()}));
            const auto& a = plan.array();
            require(
                a.size() == 3 && a[0].u64() == history.size(), ErrorCode::invalid_format, "Invalid position cursor");
            std::vector<Qwen4VisualSpan> spans;
            uint64_t end = 0;
            int64_t delta = 0;
            for (const auto& value : a[2].array()) {
                const auto& entry = value.array();
                require(entry.size() == 4, ErrorCode::invalid_format, "Visual plan fields");
                auto start = entry[0].u64(), h = entry[1].u64(), w = entry[2].u64();
                require(start >= end && start < history.size() && h && w && h <= history.size() &&
                            w <= history.size() && h * w <= history.size() - start && entry[3].string().size() == 64 &&
                            entry[3].string().find_first_not_of("0123456789abcdef") == std::string::npos,
                        ErrorCode::invalid_format,
                        "Invalid visual plan");
                spans.push_back({uint32_t(start), uint32_t(h), uint32_t(w), {}, entry[3].string()});
                end = start + h * w;
                delta += int64_t(std::max(h, w)) - int64_t(h * w);
            }
            require(json::dump(a[1]) == std::to_string(delta), ErrorCode::invalid_format, "Invalid RoPE delta");
            take(impl_->graph->restore(static_cast<uint32_t>(history.size()),
                                       std::span(blocks).first(blocks.size() - 1)));
            impl_->failed = true;
            if (!spans.empty() || !impl_->visuals.empty()) {
                take(impl_->graph->visual_positions(spans));
            }
            impl_->visuals = std::move(spans);
            impl_->reset();
            impl_->failed = true;
            impl_->mark_draft_history(history);
            impl_->predecessors[0] = history.back();
            if (history.size() > 1) {
                impl_->predecessors[1] = history[history.size() - 2];
            }
            impl_->position = history.size();
            impl_->failed = false;
            return true;
        }).transform([](bool) {});
    // Only a layout rejection before the first state write permits live fallback.
    if (!result && impl_->failed && result.error().code == ErrorCode::invalid_format) {
        return unexpected_error(ErrorCode::numerical, "Qwen4 restore failed after state write");
    }
    return result;
}

Result<void> Qwen4Session::reset() {
    if (!impl_) {
        return unexpected_error(ErrorCode::invalid_argument, "Moved Qwen4 session");
    }
    impl_->failed = true;
    if (impl_->graph) {
        if (auto recovered = impl_->graph->reset(); !recovered) {
            return recovered;
        }
    }
    if (impl_->backend) {
        auto recovered = impl_->backend->reset();
        if (!recovered) {
            return recovered;
        }
        if (impl_->backend->failed()) {
            return unexpected_error(ErrorCode::io, "Qwen4 projection backend reset failed");
        }
    }
    impl_->reset();
    if (!impl_->visuals.empty()) {
        return set_visual_inputs({});
    }
    return {};
}

Qwen4MtpStats Qwen4Session::mtp_stats() const noexcept {
    return impl_ ? impl_->draft_stats : Qwen4MtpStats{};
}

} // namespace engine
