// Pass local BF16, MLX, calibrated or packed snapshots. Only descriptors are mutated.
#include "model_lock.hpp"
#include "../../src/model/image21_checkpoint.hpp"
#include <iostream>

using namespace engine;
namespace {
void audit(const std::filesystem::path& root) {
    image21::Weights w(root);
    // Large decoder extensions and optional temporal convolutions look
    // mappable but the still-image decoder never consumes them.
    auto& vae = w.vae.tensors;
    const auto& decoder_sample = vae.at("decoder.mid_block.resnets.0.conv1.weight");
    std::vector<std::string> inserted;
    for (auto key : {"decoder.unused_extension.weight", "decoder.up_blocks.0.upsampler.time_conv.weight"}) {
        if (vae.try_emplace(key, decoder_sample).second) {
            inserted.emplace_back(key);
        }
    }
    std::vector<std::string> decoder;
    w.validate_tensors(nullptr, &decoder);
    if (decoder != w.decoder_convolutions || decoder.empty()) {
        throw std::runtime_error("Inconsistent decoder convolution list");
    }
    bool found = false;
    for (const auto& key : decoder) {
        if (key.contains("unused_extension") || key.contains("time_conv") || key.starts_with("encoder.")) {
            throw std::runtime_error("Unconsumed decoder weight " + key);
        }
        found |= key == "decoder.mid_block.resnets.0.conv1.weight";
    }
    if (!found) {
        throw std::runtime_error("Missing decoder convolution");
    }
    for (const auto& key : inserted) {
        vae.erase(key);
    }
    size_t rejected = 0;
    auto reject = [&](const std::string& key) {
        try {
            w.validate_tensors();
        }
        catch (const Failure& e) {
            if (std::string_view(e.what()).find(key) == std::string_view::npos) {
                throw;
            }
            ++rejected;
            return;
        }
        throw std::runtime_error("Accepted invalid " + key);
    };
    if (!w.mlx && !w.panels && !w.direct_mma) {
        // Shape and suffix lookalikes must not acquire the real matrix's policy.
        const auto& sample = w.dit.tensors.at("img_in.weight");
        for (auto c : {&w.text, &w.dit}) {
            for (auto key : {"extension.proj.weight", "extension.not_lm_head.weight",
                             "extension.other_pos_embed.weight", "extension.nonembed_tokens.weight"}) {
                c->tensors.try_emplace(key, sample);
            }
        }
        w.vae.tensors.try_emplace("extension.gamma", w.vae.tensors.at("encoder.norm_out.gamma"));
        w.vae.tensors.try_emplace("extension.weight", w.vae.tensors.at("encoder.conv_in.weight"));
        image21::QuantizationPlan plan;
        w.validate_tensors(&plan);
        for (const auto& component : plan.matrices) {
            for (const auto& matrix : component.second) {
                if (matrix.first.starts_with("extension.")) {
                    throw std::runtime_error("Unexpected quantization of " + matrix.first);
                }
            }
        }
        if (plan.vae.contains("extension.gamma") || plan.vae.contains("extension.weight") ||
            plan.vae.at("encoder.norm_out.gamma") != "flatten" || plan.vae.at("encoder.conv_in.weight") != "ohwi") {
            throw std::runtime_error("Incorrect VAE conversion policy");
        }
        if (plan.matrices.at("transformer").at("img_in.weight") ||
            !plan.matrices.at("text_encoder").at("model.visual.pos_embed.weight")) {
            throw std::runtime_error("Incorrect calibration policy");
        }
    }
    if (w.mlx) {
        const std::string key = "language_model.lm_head.scales";
        if (auto scale = w.text.tensors.extract(key); !scale.empty()) {
            reject(key);
            w.text.tensors.insert(std::move(scale));
        }
    }
    for (auto c : {&w.text, &w.dit, &w.vae}) {
        auto& ts = c->tensors;
        for (auto it = ts.begin(); it != ts.end();) {
            const auto key = it->first;
            auto node = ts.extract(it++);
            if (key.starts_with("extension.") || key.starts_with("decoder.unused_extension.")) {
                // Removing an unrelated fixture must leave a valid checkpoint.
                w.validate_tensors();
                continue;
            }
            if (key.contains("lm_head.") || key.ends_with("model.norm.weight") || key.contains(".time_conv.")) {
                // Neither the language output head nor video convolutions run on still images.
                continue;
            }
            reject(key);
            auto& t = ts.insert(std::move(node)).position->second;
            auto type = t.dtype;
            t.dtype = DType::f16;
            reject(key);
            t.dtype = type;
            ++t.shape.back();
            reject(key);
            --t.shape.back();
        }
        for (auto suffix : {".scales", ".biases", ".dot32", ".panel32"}) {
            ts.emplace(std::string("extension") + suffix, ts.begin()->second);
        }
        w.validate_tensors();
    }
    auto& dit = w.dit.tensors;
    const std::string base = "transformer_blocks.0.img_mlp.proj";
    auto extra = [&](const std::string& key, const std::string& suffix) {
        if (!dit.emplace(key + suffix, dit.begin()->second).second) {
            throw std::runtime_error("fixture collision");
        }
        reject(key);
        dit.erase(key + suffix);
    };
    if (w.direct_mma || w.panels) {
        extra(base, ".weight");
        extra(base, ".scales");
        extra(base, w.panels ? ".dot32" : ".panel32");
        w.direct_mma = w.panels = false;
        reject("Undeclared DiT layout");
    } else {
        extra(base, ".dot32");
        extra(base, ".panel32");
        const std::string img = "img_in";
        if (dit.at(img + ".weight").dtype == DType::bf16) {
            extra(img, ".scales");
            extra(img, ".biases");
        }
        // Simulate the offline conversion without writing gigabytes of matrix data.
        image21::for_panels(w.mlx, [&](const std::string& key, unsigned n, unsigned k) {
            auto t = dit.extract(key + ".weight");
            dit.erase(key + ".scales");
            dit.erase(key + ".biases");
            t.key() = key + ".panel32";
            t.mapped().shape = image21::panel_shape(w.mlx, n, k);
            dit.insert(std::move(t));
        });
        w.panels = true;
        w.validate_tensors();
        extra(base, ".weight");
        extra(base, ".biases");
        w.panels = false;
        reject("Undeclared DiT layout");
    }
    std::cout << root.filename() << " rejected " << rejected << " mutations\n";
}
} // namespace
int main(int argc, char** argv) try {
    if (argc < 2) {
        return 2;
    }
    ks_test::ModelLock model_lock;
    for (int i = 1; i < argc; ++i) {
        audit(argv[i]);
    }
}
catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
