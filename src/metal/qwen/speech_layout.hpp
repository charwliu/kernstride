#pragma once
#include <ranges>
#include "speech.hpp"
#include "kernstride/container.hpp"
#include <algorithm>

namespace engine::gpu {

// Qwen3-TTS 12Hz 1.7B. Check the checkpoint layout before any Metal
// allocation. Convolution dimensions follow the on-disk order.
template<class Error> struct SpeechLayout {
    using S = std::string;
    const engine::Container& weights;

    void expect(const S& name, std::initializer_list<uint64_t> shape) const {
        const auto it = weights.tensors.find(name);
        if (it == weights.tensors.end() || !std::ranges::equal(it->second.shape, shape)) {
            throw Error("missing or invalid Qwen3-TTS tensor: " + name);
        }
    }

    void conv(const S& name, uint64_t out, uint64_t in, uint64_t taps) const {
        expect(name + ".weight", {out, in, taps});
        expect(name + ".bias", {out});
    }

    void linear(const S& name, uint64_t out, uint64_t in) const {
        expect(name + ".weight", {out, in});
        expect(name + ".bias", {out});
    }

    void speaker() const {
        conv("speaker_encoder.blocks.0.conv", 512, 128, 5);
        for (unsigned i = 1; i <= 3; ++i) {
            const auto p = "speaker_encoder.blocks." + std::to_string(i) + ".";
            conv(p + "tdnn1.conv", 512, 512, 1);
            conv(p + "tdnn2.conv", 512, 512, 1);
            for (unsigned j = 0; j < 7; ++j) {
                conv(p + "res2net_block.blocks." + std::to_string(j) + ".conv", 64, 64, 3);
            }
            conv(p + "se_block.conv1", 128, 512, 1);
            conv(p + "se_block.conv2", 512, 128, 1);
        }
        conv("speaker_encoder.mfa.conv", 1536, 1536, 1);
        conv("speaker_encoder.asp.tdnn.conv", 128, 4608, 1);
        conv("speaker_encoder.asp.conv", 1536, 128, 1);
        conv("speaker_encoder.fc", engine::gpu::speech_talker.hidden, 3072, 1);
    }

    void codec_transformer(bool encoder) const {
        const S prefix = encoder ? "encoder.encoder_transformer" : "decoder.pre_transformer";
        const auto& spec = encoder ? engine::gpu::speech_encoder : engine::gpu::speech_decoder;
        const uint64_t width = spec.heads * spec.head_dim;
        for (unsigned i = 0; i < spec.layers; ++i) {
            const auto layer = prefix + ".layers." + std::to_string(i) + ".";
            for (auto norm : {"input_layernorm", "post_attention_layernorm"}) {
                expect(layer + norm + ".weight", {512});
                if (encoder) expect(layer + norm + ".bias", {512});
            }
            expect(layer + "self_attn_layer_scale.scale", {512});
            expect(layer + "mlp_layer_scale.scale", {512});
            for (auto proj : {"q", "k", "v"}) {
                expect(layer + "self_attn." + proj + "_proj.weight", {width, 512});
            }
            expect(layer + "self_attn.o_proj.weight", {512, width});
            if (encoder) {
                expect(layer + "mlp.fc1.weight", {2048, 512});
                expect(layer + "mlp.fc2.weight", {512, 2048});
            } else {
                expect(layer + "mlp.gate_proj.weight", {1024, 512});
                expect(layer + "mlp.up_proj.weight", {1024, 512});
                expect(layer + "mlp.down_proj.weight", {512, 1024});
            }
        }
    }

    void quantizer(const S& prefix, unsigned layers, bool encoder) const {
        expect(prefix + ".input_proj.weight", {256, 512, 1});
        expect(prefix + ".output_proj.weight", {512, 256, 1});
        for (unsigned i = 0; i < layers; ++i) {
            const auto codebook = prefix + (encoder ? ".layers." : ".vq.layers.") + std::to_string(i) +
                                  (encoder ? ".codebook." : "._codebook.");
            expect(codebook + "cluster_usage", {engine::gpu::speech_codebook_size});
            expect(codebook + (encoder ? "embed_sum" : "embedding_sum"), {engine::gpu::speech_codebook_size, 256});
            if (encoder) expect(codebook + "initialized", {1});
        }
    }

    void encoder() const {
        const S p = "encoder.encoder.layers.";
        conv(p + "0.conv", 64, 1, 7);
        unsigned i = 1;
        uint64_t c = 64;
        for (unsigned stride : std::views::reverse(engine::gpu::speech_encoder_ratios)) {
            const auto block = p + std::to_string(i) + ".block.";
            conv(block + "1.conv", c / 2, c, 3);
            conv(block + "3.conv", c, c / 2, 1);
            conv(p + std::to_string(i + 2) + ".conv", 2 * c, c, 2 * stride);
            i += 3;
            c *= 2;
        }
        conv(p + "14.conv", 512, 1024, 3);
        codec_transformer(true);
        expect("encoder.downsample.conv.weight", {512, 512, 4});
        constexpr auto semantic = engine::gpu::speech_semantic_quantizers;
        quantizer("encoder.quantizer.semantic_residual_vector_quantizer", semantic, true);
        quantizer("encoder.quantizer.acoustic_residual_vector_quantizer",
                  engine::gpu::speech_encoder_quantizers - semantic, true);
    }

    void snake(const S& name, uint64_t width) const {
        expect(name + ".alpha", {width});
        expect(name + ".beta", {width});
    }

    void decoder() const {
        constexpr auto semantic = engine::gpu::speech_semantic_quantizers;
        quantizer("decoder.quantizer.rvq_first", semantic, false);
        quantizer("decoder.quantizer.rvq_rest", engine::gpu::speech_code_groups - semantic, false);
        conv("decoder.pre_conv.conv", 1024, 512, 3);
        linear("decoder.pre_transformer.input_proj", 512, 1024);
        codec_transformer(false);
        expect("decoder.pre_transformer.norm.weight", {512});
        linear("decoder.pre_transformer.output_proj", 1024, 512);
        for (unsigned i = 0; i < engine::gpu::speech_decoder_ratios.size(); ++i) {
            const auto up = "decoder.upsample." + std::to_string(i) + ".";
            conv(up + "0.conv", 1024, 1024, engine::gpu::speech_decoder_ratios[i]);
            conv(up + "1.dwconv.conv", 1024, 1, 7);
            expect(up + "1.norm.weight", {1024});
            expect(up + "1.norm.bias", {1024});
            expect(up + "1.gamma", {1024});
            linear(up + "1.pwconv1", 4096, 1024);
            linear(up + "1.pwconv2", 1024, 4096);
        }
        conv("decoder.decoder.0.conv", 1536, 1024, 7);
        unsigned i = 1;
        uint64_t c = 1536;
        for (unsigned stride : engine::gpu::speech_decoder_rates) {
            const auto block = "decoder.decoder." + std::to_string(i++) + ".block.";
            snake(block + "0", c);
            // Transposed convolution stores input channels first.
            expect(block + "1.conv.weight", {c, c / 2, 2 * stride});
            c /= 2;
            expect(block + "1.conv.bias", {c});
            for (unsigned j = 2; j <= 4; ++j) {
                const auto residual = block + std::to_string(j) + ".";
                snake(residual + "act1", c);
                snake(residual + "act2", c);
                conv(residual + "conv1.conv", c, c, 7);
                conv(residual + "conv2.conv", c, c, 1);
            }
        }
        snake("decoder.decoder.5", 96);
        conv("decoder.decoder.6.conv", 1, 96, 7);
    }

    void packedTalker() const {
        const auto* format = weights.metadata.find("kernstride");
        if (!format || format->string() != speech_int8_format) {
            throw Error("Unsupported Qwen3-TTS INT8 format");
        }
        talker();
        size_t matrices = 0, tensors = 0;
        for (const auto& [key, t] : weights.tensors) {
            if (key.ends_with(".scales")) continue;
            ++tensors;
            if (!key.starts_with("talker.") || t.shape.size() != 2 || key.find("embedding") != S::npos) {
                if (t.dtype != DType::bf16) throw Error("Expected BF16 speech tensor: " + key);
                continue;
            }
            ++matrices;
            const auto scale = weights.tensors.find(key + ".scales");
            if (t.dtype != DType::u8 || t.offset % 4 || t.shape[1] % 128 || scale == weights.tensors.end() ||
                scale->second.dtype != DType::f32 || scale->second.offset % 4 ||
                scale->second.shape != std::vector<uint64_t>{t.shape[0], t.shape[1] / 128}) {
                throw Error("Invalid Qwen3-TTS INT8 projection or scale: " + key);
            }
        }
        if (tensors != 404 || weights.tensors.size() != tensors + matrices) {
            throw Error("Unexpected Qwen3-TTS INT8 tensors");
        }
    }

    void talker() const {
        auto transformer = [&](const S& prefix, const engine::gpu::SpeechTransformer& spec) {
            const auto width = spec.hidden;
            expect(prefix + ".norm.weight", {width});
            for (unsigned i = 0; i < spec.layers; ++i) {
                const auto layer = prefix + ".layers." + std::to_string(i) + ".";
                expect(layer + "input_layernorm.weight", {width});
                expect(layer + "post_attention_layernorm.weight", {width});
                expect(layer + "self_attn.q_norm.weight", {spec.head_dim});
                expect(layer + "self_attn.k_norm.weight", {spec.head_dim});
                expect(layer + "self_attn.q_proj.weight", {spec.heads * spec.head_dim, width});
                expect(layer + "self_attn.k_proj.weight", {spec.kv_heads * spec.head_dim, width});
                expect(layer + "self_attn.v_proj.weight", {spec.kv_heads * spec.head_dim, width});
                expect(layer + "self_attn.o_proj.weight", {width, spec.heads * spec.head_dim});
                expect(layer + "mlp.gate_proj.weight", {spec.intermediate, width});
                expect(layer + "mlp.up_proj.weight", {spec.intermediate, width});
                expect(layer + "mlp.down_proj.weight", {width, spec.intermediate});
            }
        };
        transformer("talker.model", engine::gpu::speech_talker);
        transformer("talker.code_predictor.model", engine::gpu::speech_predictor);
        constexpr auto hidden = engine::gpu::speech_talker.hidden;
        constexpr auto predictor = engine::gpu::speech_predictor.hidden;
        constexpr auto codes = engine::gpu::speech_codebook_size;
        expect("talker.model.text_embedding.weight", {engine::gpu::speech_text_vocab_size, hidden});
        expect("talker.model.codec_embedding.weight", {engine::gpu::speech_talker_vocab_size, hidden});
        expect("talker.codec_head.weight", {engine::gpu::speech_talker_vocab_size, hidden});
        for (const S prefix : {"talker.text_projection.linear_fc1", "talker.text_projection.linear_fc2"}) {
            expect(prefix + ".weight", {hidden, hidden});
            expect(prefix + ".bias", {hidden});
        }
        expect("talker.code_predictor.small_to_mtp_projection.weight", {predictor, hidden});
        expect("talker.code_predictor.small_to_mtp_projection.bias", {predictor});
        for (unsigned i = 0; i < engine::gpu::speech_code_groups - 1; ++i) {
            const auto suffix = std::to_string(i) + ".weight";
            expect("talker.code_predictor.lm_head." + suffix, {codes, predictor});
            expect("talker.code_predictor.model.codec_embedding." + suffix, {codes, hidden});
        }
    }
};
} // namespace engine::gpu
