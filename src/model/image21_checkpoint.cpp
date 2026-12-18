#include "image21_checkpoint.hpp"
#include <algorithm>
#include <cmath>
#include <set>

namespace engine::image21 {
using namespace std;
namespace {
    using U = unsigned;
    using Shape = vector<uint64_t>;
    template <class T>
    T take(Result<T> r) {
        if (!r) {
            fail_owned(std::move(r).error());
        }
        return std::move(*r);
    }
    void check(bool ok, const string& message) {
        require(ok, ErrorCode::invalid_argument, message);
    }
} // namespace

Weights::Weights(const filesystem::path& root, QuantizationPlan* plan) {
    auto read = [&](string name) { return take(read_json_file(root / name)); };
    auto index = read("model_index.json");
    check(index.at("_class_name").string() == "QwenImage21Pipeline", "Expected QwenImage21Pipeline");
    auto component = [&](string name, string kind, string config, string key) {
        auto& pair = index.at(name).array();
        const bool vl = name == "processor" || name == "text_encoder";
        check(pair.size() == 2 && pair[0].string() == (vl ? "transformers" : "diffusers") && pair[1].string() == kind,
              "Unsupported " + name);
        auto c = read(name + "/" + config);
        check((name == "text_encoder" ? c.at("architectures").array().at(0) : c.at(key)).string() == kind,
              "Invalid " + name + " configuration");
        return c;
    };
    auto special = read("processor/added_tokens.json");
    auto processor = component("processor", "Qwen3VLProcessor", "preprocessor_config.json", "processor_class");
    auto vl = component("text_encoder", "Qwen3VLForConditionalGeneration", "config.json", "");
    transformer = component("transformer", "QwenImage21Transformer2DModel", "config.json", "_class_name");
    auto ae = component("vae", "AutoencoderKLQwenImage21", "config.json", "_class_name");
    auto scheduler = component("scheduler", "FlowMatchEulerDiscreteScheduler", "scheduler_config.json", "_class_name");
    auto expect = [](const json::Value& c, initializer_list<pair<string, U>> fields) {
        for (auto& [k, n] : fields) {
            check(c.at(k).u64() == n, "Unsupported image model field " + k);
        }
    };
    auto expect_real = [](const json::Value& c, initializer_list<pair<string, double>> fields) {
        for (auto& [k, n] : fields) {
            check(c.at(k).real() == n, "Unsupported image model field " + k);
        }
    };
    expect(special,
           {{"<|im_start|>", 151644},
            {"<|im_end|>", 151645},
            {"<|vision_start|>", 151652},
            {"<|vision_end|>", 151653},
            {"<|image_pad|>", 151655}});
    expect(vl, {{"image_token_id", 151655}, {"vision_start_token_id", 151652}, {"vision_end_token_id", 151653}});
    const auto& language = vl.at("text_config");
    const auto& vision = vl.at("vision_config");
    const auto& rope = language.at("rope_scaling");
    check(vl.at("model_type").string() == "qwen3_vl" && language.at("model_type").string() == "qwen3_vl_text" &&
              vision.at("model_type").string() == "qwen3_vl",
          "Unsupported image encoder model type");
    check(language.at("max_position_embeddings").u64() >= condition_limit, "Insufficient encoder context");
    check(rope.at("mrope_interleaved").boolean() && rope.at("rope_type").string() == "default",
          "Unsupported image encoder RoPE");
    check(!language.at("attention_bias").boolean() && language.at("hidden_act").string() == "silu" &&
              vision.at("hidden_act").string() == "gelu_pytorch_tanh",
          "Unsupported encoder activation or bias");
    auto axes = [](const json::Value& a, initializer_list<U> values) {
        auto& array = a.array();
        check(array.size() == values.size() &&
                  equal(array.begin(), array.end(), values.begin(), [](auto& v, U n) { return v.u64() == n; }),
              "Unexpected model axes");
    };
    axes(transformer.at("axes_dims_rope"), {16, 56, 56});
    axes(rope.at("mrope_section"), {24, 20, 20});
    axes(vision.at("deepstack_visual_indexes"), {8, 16, 24});
    axes(ae.at("dim_mult"), {1, 2, 4, 8, 8});
    expect(processor, {{"patch_size", 16}, {"merge_size", 2}, {"temporal_patch_size", 2}});
    check(processor.at("data_format").string() == "channels_first", "Unsupported image channel layout");
    for (auto k : {"do_convert_rgb", "do_normalize", "do_rescale", "do_resize"}) {
        check(processor.at(k).boolean(), "Required image preprocessing step " + string(k));
    }
    expect_real(processor, {{"rescale_factor", 1.0 / 255}});
    for (auto k : {"image_mean", "image_std"}) {
        auto& a = processor.at(k).array();
        check(a.size() == 3 && all_of(a.begin(), a.end(), [](auto& n) { return n.real() == 0.5; }),
              "Invalid color normalization");
    }
    expect(language,
           {{"num_hidden_layers", 36},
            {"hidden_size", 4096},
            {"intermediate_size", 12288},
            {"num_attention_heads", 32},
            {"num_key_value_heads", 8},
            {"head_dim", 128},
            {"vocab_size", 151936}});
    expect_real(language, {{"rope_theta", 5000000}, {"rms_norm_eps", 1e-6}});
    expect(vision,
           {{"depth", 27},
            {"hidden_size", 1152},
            {"in_channels", 3},
            {"intermediate_size", 4304},
            {"num_position_embeddings", 2304},
            {"spatial_merge_size", 2},
            {"temporal_patch_size", 2},
            {"patch_size", 16},
            {"num_heads", 16},
            {"out_hidden_size", 4096}});
    expect(transformer,
           {{"num_layers", 32},
            {"attention_head_dim", 128},
            {"in_channels", 64},
            {"out_channels", 64},
            {"num_attention_heads", 32},
            {"context_in_dim", 4096},
            {"mlp_ratio", 3},
            {"patch_size", 1}});
    expect_real(transformer, {{"eps", 1e-6}});
    check(transformer.at("causal_condition").boolean(), "Condition KV reuse requires causal DiT");
    expect(ae,
           {{"z_dim", 64},
            {"in_channels", 4},
            {"out_channels", 4},
            {"scale_factor_spatial", 16},
            {"num_res_blocks", 2},
            {"base_dim", 96},
            {"decoder_base_dim", 144}});
    check(ae.at("is_residual").boolean(), "Expected residual image VAE");
    auto& temporal = ae.at("temperal_downsample").array();
    check(temporal.size() == 4 && !temporal[0].boolean() && temporal[1].boolean() && temporal[2].boolean() &&
              temporal[3].boolean(),
          "Unsupported VAE downsampling");
    for (auto k : {"latents_mean", "latents_std"}) {
        auto& a = ae.at(k).array();
        check(a.size() == 64, "Invalid latent statistics");
        for (auto& v : a) {
            float n = v.real();
            check(isfinite(n) && (stats.size() < 64 || n > 0), "Invalid latent statistics");
            stats.push_back(n);
        }
    }
    expect(scheduler, {{"base_image_seq_len", 256}, {"max_image_seq_len", 8192}, {"num_train_timesteps", 1000}});
    expect_real(scheduler, {{"base_shift", 0.5}, {"max_shift", 0.9}, {"shift_terminal", 0.02}});
    check(scheduler.at("use_dynamic_shifting").boolean() && scheduler.at("time_shift_type").string() == "exponential",
          "Unsupported Euler schedule");
    for (auto key :
         {"invert_sigmas", "stochastic_sampling", "use_beta_sigmas", "use_exponential_sigmas", "use_karras_sigmas"}) {
        check(!scheduler.at(key).boolean(), "Unsupported scheduler variant");
    }
    auto is_mlx = [](const json::Value& c) {
        auto flag = c.find("mlx_format");
        return flag && flag->boolean();
    };
    mlx = is_mlx(transformer);
    check(is_mlx(vl) == mlx && is_mlx(ae) == mlx, "Mixed image checkpoint layouts");
    check(!ae.find("quantization"), "Unexpected VAE quantization");
    check(mlx || (!vl.find("quantization") && !transformer.find("quantization")), "Unexpected BF16 quantization");
    if (mlx) {
        for (auto c : {&vl, &transformer}) {
            const auto& q = c->at("quantization");
            expect(q, {{"bits", 4}, {"group_size", 64}});
            check(q.at("mode").string() == "affine", "Expected MLX affine quantization");
        }
    }
    const string index_name = "model.safetensors.index.json";
    const string dit_index = mlx ? index_name : "diffusion_pytorch_model.safetensors.index.json";
    text = take(read_safetensors_index(root / "text_encoder"));
    dit = take(read_safetensors_index(root / "transformer", dit_index));
    vae = mlx ? take(read_safetensors_index(root / "vae"))
              : take(read_safetensors(root / "vae/diffusion_pytorch_model.safetensors"));
    if (mlx) {
        for (auto c : {&text, &dit}) {
            const auto& q = (c == &text ? vl : transformer).at("quantization");
            for (auto& [key, value] : q.object()) {
                if (key == "bits" || key == "mode" || key == "group_size") {
                    continue;
                }
                auto it = c->tensors.find(key + ".weight");
                check(!value.boolean() && it != c->tensors.end() && it->second.dtype == DType::bf16,
                      "Unsupported MLX quantization override " + key);
            }
        }
    }
    if (auto layout = transformer.find(layout_key)) {
        check(layout->string() == layout_name, "Unknown DiT panel layout");
        panels = true;
    }
    if (auto layout = transformer.find(mma_key)) {
        check(!mlx && !panels && layout->string() == mma_name, "Invalid ordered MMA layout");
        direct_mma = true;
    }
    validate_tensors(plan, &decoder_convolutions);
}

namespace {
    void tensor(const Container& c, const string& name, const Shape& shape, DType dtype = DType::bf16) {
        auto it = c.tensors.find(name);
        check(it != c.tensors.end() && it->second.dtype == dtype && it->second.shape == shape,
              "Missing or incompatible tensor " + name);
    }

    void validate_projection(const Container& c, const string& base, U n, U k, bool mlx, bool embedding = false) {
        auto it = c.tensors.find(base + ".weight");
        // Both embedding gathers require Q4 on MLX. Ordinary projections may
        // retain BF16, but a stray scale would switch their dispatch to Q4.
        if (mlx && (embedding || (it != c.tensors.end() && it->second.dtype == DType::u32))) {
            check(k % 64 == 0, "Unaligned MLX projection " + base);
            tensor(c, base + ".weight", {n, k / 8}, DType::u32);
        } else {
            tensor(c, base + ".weight", {n, k});
            check(!c.tensors.contains(base + ".scales") && !c.tensors.contains(base + ".biases"),
                  "Unexpected quantization coefficients " + base);
        }
    }

    void encoder(const Container& c, bool mlx, const auto& projection) {
        const string language = mlx ? "language_model.model." : "model.language_model.";
        projection(c, language + "embed_tokens", 151936, 4096, mlx, true);
        // Image conditioning takes the hidden state before final norm and lm_head.
        for (U i = 0; i < 36; ++i) {
            auto b = language + "layers." + to_string(i) + ".";
            for (auto name : {"input_layernorm", "post_attention_layernorm"}) {
                tensor(c, b + name + ".weight", {4096});
            }
            for (auto name : {"q_norm", "k_norm"}) {
                tensor(c, b + "self_attn." + name + ".weight", {128});
            }
            for (auto name : {"q_proj", "o_proj"}) {
                projection(c, b + "self_attn." + name, 4096, 4096, mlx);
            }
            for (auto name : {"k_proj", "v_proj"}) {
                projection(c, b + "self_attn." + name, 1024, 4096, mlx);
            }
            projection(c, b + "mlp.gate_proj", 12288, 4096, mlx);
            projection(c, b + "mlp.up_proj", 12288, 4096, mlx);
            projection(c, b + "mlp.down_proj", 4096, 12288, mlx);
        }
        const string vision = mlx ? "vision_tower." : "model.visual.";
        tensor(c, vision + "patch_embed.proj.weight", {1152, 3, 2, 16, 16});
        tensor(c, vision + "patch_embed.proj.bias", {1152});
        projection(c, vision + "pos_embed", 2304, 1152, mlx, true);
        auto linear = [&](const string& key, U n, U k) {
            projection(c, key, n, k, mlx);
            tensor(c, key + ".bias", {n});
        };
        auto norm = [&](const string& key, U n) {
            tensor(c, key + ".weight", {n});
            tensor(c, key + ".bias", {n});
        };
        for (U i = 0; i < 27; ++i) {
            auto b = vision + "blocks." + to_string(i) + ".";
            norm(b + "norm1", 1152);
            norm(b + "norm2", 1152);
            linear(b + "attn.qkv", 3456, 1152);
            linear(b + "attn.proj", 1152, 1152);
            linear(b + "mlp.linear_fc1", 4304, 1152);
            linear(b + "mlp.linear_fc2", 1152, 4304);
        }
        for (U i = 0; i < 4; ++i) {
            auto b = vision + (i == 3 ? "merger." : "deepstack_merger_list." + to_string(i) + ".");
            norm(b + "norm", i == 3 ? 1152 : 4608);
            linear(b + "linear_fc1", 4608, 4608);
            linear(b + "linear_fc2", 4096, 4608);
        }
    }

    void denoiser(const Container& c, bool mlx, bool panels, bool mma, const auto& projection) {
        auto linear = [&](const string& key, U n, U k) { projection(c, key, n, k, mlx); };
        linear("img_in", 4096, 64);
        linear("proj_out", 64, 4096);
        linear("norm_out.linear", 4096, 4096);
        linear("txt_in.in_layer", 4096, 4096);
        linear("txt_in.out_layer", 4096, 4096);
        tensor(c, "txt_in.text_norm.weight", {4096});
        linear(mlx ? "modulation.0" : "modulation.1", 16384, 4096);
        const string time = mlx ? "time_text_embed." : "time_text_embed.timestep_embedder.";
        linear(time + "linear_1", 4096, 256);
        linear(time + "linear_2", 4096, 4096);
        for (U i = 0; i < 32; ++i) {
            auto b = "transformer_blocks." + to_string(i) + ".attn.";
            tensor(c, b + "norm_k.weight", {128});
            tensor(c, b + "norm_q.weight", {128});
        }
        set<string> panel_keys;
        if (panels) {
            for_panels(mlx, [&](const string& key, U, U) { panel_keys.insert(key); });
        }
        for_mma([&](const string& key, U n, U k) {
            const bool panel = panel_keys.contains(key);
            check((mma || !c.tensors.contains(key + ".dot32")) && (panel || !c.tensors.contains(key + ".panel32")),
                  "Undeclared DiT layout " + key);
            if (!panel && !mma) {
                linear(key, n, k);
                return;
            }
            for (auto suffix : {".weight", ".scales", ".biases"}) {
                check(!c.tensors.contains(key + suffix), "Duplicate packed DiT tensor " + key + suffix);
            }
            if (panel) {
                tensor(c, key + ".panel32", panel_shape(mlx, n, k), mlx ? DType::u32 : DType::bf16);
            } else {
                tensor(c, key + ".dot32", mma_shape(n, k));
            }
        });
    }

    void autoencoder(const Container& c, bool mlx, QuantizationPlan* plan, vector<string>* decoder) {
        auto conv = [&](const string& name, U out, U in, U k = 3) {
            tensor(c, name + ".weight", mlx ? Shape{out, k, k, in} : Shape{out, in, k, k}, DType::f32);
            tensor(c, name + ".bias", {out}, DType::f32);
            if (decoder && (name.starts_with("decoder.") || name == "post_quant_conv")) {
                decoder->push_back(name + ".weight");
            }
            if (plan) {
                plan->vae[name + ".weight"] = "ohwi";
            }
        };
        auto norm = [&](const string& name, U channels, bool attention = false) {
            tensor(c,
                   name + ".gamma",
                   mlx         ? Shape{channels}
                   : attention ? Shape{channels, 1, 1}
                               : Shape{channels, 1, 1, 1},
                   DType::f32);
            if (plan) {
                plan->vae[name + ".gamma"] = "flatten";
            }
        };
        auto residual = [&](const string& b, U in, U out) {
            norm(b + "norm1", in);
            conv(b + "conv1", out, in);
            norm(b + "norm2", out);
            conv(b + "conv2", out, out);
            if (in != out) {
                conv(b + "conv_shortcut", out, in, 1);
            }
        };
        conv("quant_conv", 128, 128, 1);
        conv("post_quant_conv", 64, 64, 1);
        for (bool up : {false, true}) {
            const string prefix = up ? "decoder." : "encoder.";
            const U middle = up ? 1152 : 768;
            auto b = prefix + "mid_block.";
            residual(b + "resnets.0.", middle, middle);
            residual(b + "resnets.1.", middle, middle);
            norm(b + "attentions.0.norm", middle, true);
            conv(b + "attentions.0.to_qkv", 3 * middle, middle, 1);
            conv(b + "attentions.0.proj", middle, middle, 1);
            constexpr U down[] = {96, 192, 384, 768, 768}, reverse[] = {1152, 1152, 576, 288, 144};
            const auto dims = up ? reverse : down;
            U channels = dims[0];
            conv(prefix + "conv_in", channels, up ? 64 : 4);
            for (U i = 0; i < 5; ++i) {
                auto block = prefix + (up ? "up_blocks." : "down_blocks.") + to_string(i) + ".";
                for (U j = 0; j < (up ? 3u : 2u); ++j) {
                    residual(block + "resnets." + to_string(j) + ".", channels, dims[i]);
                    channels = dims[i];
                }
                // Still images only use spatial resampling.
                if (i < 4) {
                    const auto sampler = block + (up ? "upsampler." : "downsampler.");
                    conv(sampler + "resample.1", channels, channels);
                    // Preserve the optional video weights in official snapshots.
                    const auto time = sampler + "time_conv.weight";
                    if (plan && (up ? i < 3 : i > 0) && c.tensors.contains(time) &&
                        c.tensors.at(time).shape.size() == 4) {
                        plan->vae[time] = "ohwi";
                    }
                }
            }
            norm(prefix + "norm_out", channels);
            conv(prefix + "conv_out", up ? 4 : 128, channels);
        }
    }
} // namespace

void Weights::validate_tensors(QuantizationPlan* plan, vector<string>* decoder) const {
    if (decoder) {
        decoder->clear();
    }
    if (plan) {
        check(!mlx && !panels && !direct_mma, "Quantization requires unpacked BF16");
        *plan = {};
    }
    auto projection = [&](const Container& c, const string& base, U n, U k, bool quantized, bool embedding = false) {
        validate_projection(c, base, n, k, quantized, embedding);
        if (plan && k % 64 == 0) {
            plan->matrices[&c == &text ? "text_encoder" : "transformer"][base + ".weight"] = embedding;
        }
    };
    encoder(text, mlx, projection);
    denoiser(dit, mlx, panels, direct_mma, projection);
    if (plan && text.tensors.contains("lm_head.weight")) {
        plan->matrices["text_encoder"]["lm_head.weight"] = true;
    }
    autoencoder(vae, mlx, plan, decoder);
    // Optional MLX matrices (e.g. lm_head) may be omitted. If present as
    // packed weights, they still need a complete affine representation.
    if (mlx) {
        for (auto c : {&text, &dit}) {
            for (const auto& [name, t] : c->tensors) {
                if (t.dtype != DType::u32 || !name.ends_with(".weight")) {
                    continue;
                }
                check(t.shape.size() == 2 && t.shape[1] % 8 == 0, "Invalid packed MLX weight " + name);
                const auto base = name.substr(0, name.size() - 7);
                for (auto suffix : {".scales", ".biases"}) {
                    tensor(*c, base + suffix, {t.shape[0], t.shape[1] / 8});
                }
            }
        }
    }
}
} // namespace engine::image21
