// Offline DiT weight layout conversion. The source snapshot stays read-only.
#include <cstring>
#include <fstream>
#include <iostream>
#include "../src/model/image21_checkpoint.hpp"
#include "server/model.hpp"

namespace {
using namespace engine;
namespace fs = std::filesystem;
using V = json::Value;
void check(bool ok, const std::string& key) {
    if (!ok) {
        throw std::runtime_error("Invalid image checkpoint: " + key);
    }
}
std::string dtype(DType t) {
    if (t == DType::bf16) {
        return "BF16";
    }
    if (t == DType::u32) {
        return "U32";
    }
    if (t == DType::f32) {
        return "F32";
    }
    if (t == DType::f16) {
        return "F16";
    }
    throw std::runtime_error("Unsupported transformer dtype");
}
void write_json(const fs::path& file, const V& v) {
    std::ofstream out;
    out.exceptions(std::ios::badbit | std::ios::failbit);
    out.open(file);
    out << json::dump(v);
    out.close();
}
void panel(std::ofstream& out, const Container& src, const std::string& base, bool q4) {
    const auto& w = src.tensors.at(base + ".weight");
    const auto n = w.shape[0], k = w.shape[1] * (q4 ? 8 : 1);
    const auto* data = w.data().data();
    if (q4) {
        auto scale = src.tensors.at(base + ".scales").data();
        auto bias = src.tensors.at(base + ".biases").data();
        std::vector<std::byte> dst(n * k / 64 * 36);
        for (size_t c = 0; c < n; ++c) {
            for (size_t d = 0; d < k; d += 64) {
                auto g = c * (k / 64) + d / 64;
                auto* p = dst.data() + 36 * (((c / 32) * (k / 128) + d / 128) * 64 + c % 32 * 2 + (d / 64) % 2);
                std::memcpy(p, data + 32 * g, 32);
                std::memcpy(p + 32, scale.data() + 2 * g, 2);
                std::memcpy(p + 34, bias.data() + 2 * g, 2);
            }
        }
        out.write(reinterpret_cast<const char*>(dst.data()), dst.size());
    } else {
        std::vector<uint16_t> dst(n * k);
        for (size_t c = 0; c < n; c += 32) {
            for (size_t d = 0; d < k; ++d) {
                for (size_t j = 0; j < 32; ++j) {
                    std::memcpy(&dst[c * k + d * 32 + j], data + 2 * ((c + j) * k + d), 2);
                }
            }
        }
        out.write(reinterpret_cast<const char*>(dst.data()), dst.size() * 2);
    }
}
// Match dot32_weight_index without converting BF16 values through float.
void dot32(std::ofstream& out, const Tensor& w) {
    const auto n = w.shape[0], k = w.shape[1];
    const auto* data = w.data().data();
    std::vector<uint16_t> tile(8 * k);
    for (size_t c = 0; c < n; c += 8) {
        auto* dst = tile.data();
        for (size_t d = 0; d < k; d += 256) {
            for (size_t lane = 0; lane < 32; ++lane) {
                for (size_t step = 0; step < 8; ++step) {
                    for (size_t r = 0; r < 8; ++r) {
                        std::memcpy(dst++, data + 2 * ((c + r) * k + d + step * 32 + lane), 2);
                    }
                }
            }
        }
        out.write(reinterpret_cast<const char*>(tile.data()), tile.size() * 2);
    }
}
// Follow each hop before normalizing "..". A final target outside the
// tree can still depend on an intermediate link under the old root name.
void check_relocation(const fs::path& root, const fs::path& dest, const ks::Files& files) {
    check(!fs::is_symlink(root), "staging directory is a symlink");
    const auto base = fs::canonical(root);
    const bool same_parent = fs::equivalent(base.parent_path(), fs::absolute(dest).parent_path());
    auto verify = [&](const fs::path& path) {
        const auto error = "non-relocatable link " + path.string();
        unsigned hops = 0;
        auto follow = [&](auto& self, fs::path dir, const fs::path& link) -> fs::path {
            if (link.is_absolute()) {
                dir = link.root_path();
            }
            for (const auto& part : link.relative_path()) {
                if (part == "." || part.empty()) {
                    continue;
                }
                if (part == "..") {
                    check(dir != base || same_parent, error);
                    dir = dir.parent_path();
                    continue;
                }
                const auto next = dir / part;
                if (fs::is_symlink(next)) {
                    check(++hops <= 40, error);
                    dir = self(self, dir, fs::read_symlink(next));
                } else {
                    // Relative paths starting inside the tree need never
                    // look up the staging directory by its old name.
                    check(!fs::equivalent(next, base), error);
                    dir = next;
                }
            }
            return dir;
        };
        follow(follow, base, path);
    };
    for (const auto& entry : fs::recursive_directory_iterator(base)) {
        if (entry.is_symlink()) {
            verify(entry.path().lexically_relative(base));
        }
    }
    // recursive_directory_iterator does not descend into linked directories.
    for (const auto& file : files) {
        verify(file.first);
    }
}
std::string inventory_id(const ks::Files& files) {
    return ks::sha(serialize(ks::j::value_from(files)));
}
void check_tokenizer(const fs::path& root) {
    auto tokenizer = QwenTokenizer::load_qwen3_vl(root / "processor");
    if (!tokenizer) {
        fail_owned(std::move(tokenizer).error());
    }
}
void convert(const fs::path& root, const fs::path& dest, bool mma) {
    image21::Weights weights_in(root);
    check_tokenizer(root);
    auto& config = weights_in.transformer;
    auto& obj = std::get<V::Object>(config.data);
    check(!config.find(image21::layout_key) && !config.find(image21::mma_key), "already packed");
    obj.emplace(mma ? image21::mma_key : image21::layout_key,
                V(std::string(mma ? image21::mma_name : image21::layout_name)));
    const bool q4 = weights_in.mlx;
    check(!mma || !q4, "ordered MMA requires BF16 weights");
    auto index = q4 ? "model.safetensors.index.json" : "diffusion_pytorch_model.safetensors.index.json";
    const auto& src = weights_in.dit;
    auto entries = src.tensors;
    auto replace = [&](auto base, unsigned n, unsigned k) {
        auto remove = [&](std::string suffix, DType type, unsigned width) {
            auto key = base + suffix;
            auto t = entries.at(key);
            check(t.dtype == type && t.shape == std::vector<uint64_t>{n, width}, key);
            entries.erase(key);
            return t;
        };
        auto t = remove(".weight", q4 ? DType::u32 : DType::bf16, q4 ? k / 8 : k);
        if (q4) {
            for (auto suffix : {".scales", ".biases"}) {
                t.bytes += remove(suffix, DType::bf16, k / 64).bytes;
            }
        }
        t.shape = mma ? image21::mma_shape(n, k) : image21::panel_shape(q4, n, k);
        check(entries.emplace(base + (mma ? ".dot32" : ".panel32"), t).second, base);
    };
    if (mma) {
        image21::for_mma(replace);
    } else {
        image21::for_panels(q4, replace);
    }
    V::Object header, weights;
    uint64_t pos = 0;
    for (auto& [key, t] : entries) {
        V::Array shape;
        for (auto d : t.shape) {
            shape.push_back(json::number(d));
        }
        header[key] = V(V::Object{{"shape", V(shape)},
                                  {"dtype", V(dtype(t.dtype))},
                                  {"data_offsets", V(V::Array{json::number(pos), json::number(pos + t.bytes)})}});
        weights[key] = V(std::string("dit.safetensors"));
        pos += t.bytes;
    }
    auto bytes = json::dump(V(header));
    bytes.resize((bytes.size() + 8 + 16383) / 16384 * 16384 - 8, ' ');
    uint64_t len = bytes.size();
    if (!fs::create_directory(dest)) {
        throw std::runtime_error("Destination exists");
    }
    try {
        auto output = dest / "transformer";
        fs::create_directory(output);
        std::ofstream out;
        out.exceptions(std::ios::badbit | std::ios::failbit);
        out.open(output / "dit.safetensors", std::ios::binary);
        out.write(reinterpret_cast<const char*>(&len), 8);
        out.write(bytes.data(), len);
        for (auto& [key, t] : entries) {
            if (key != t.name) {
                if (mma) {
                    dot32(out, src.tensors.at(t.name));
                } else {
                    panel(out, src, t.name.substr(0, t.name.size() - 7), q4);
                }
            } else {
                out.write(reinterpret_cast<const char*>(t.data().data()), t.bytes);
            }
        }
        out.close();
        write_json(
            output / index,
            V(V::Object{{"weight_map", V(weights)}, {"metadata", V(V::Object{{"total_size", json::number(pos)}})}}));
        write_json(output / "config.json", config);
        for (auto part : {"processor", "scheduler", "text_encoder", "vae", "LICENSE", "model_index.json"}) {
            if (fs::exists(root / part)) {
                fs::create_symlink(root / part, dest / part);
            } else {
                check(std::string_view(part) == "LICENSE", part);
            }
        }
        check(image21::Weights(dest).dit.tensors.size() == entries.size(), "output");
        check_tokenizer(dest);
    }
    catch (...) {
        std::error_code ec;
        fs::remove_all(dest, ec);
        throw;
    }
    std::cout << pos << " transformer bytes\n";
}
} // namespace
int main(int argc, char** argv) {
    const std::string_view mode = argc >= 2 ? argv[1] : "";
    const bool publish = mode == "--publish-mlx";
    const bool validate = mode == "--check-bf16" || mode == "--check-mlx";
    const bool mma = argc == 4 && std::string_view(argv[3]) == "--ordered-mma";
    const bool stamped = argc == 4 && mode == "--check-bf16" && std::string_view(argv[3]) == "--with-stamp";
    const bool planning = argc == 4 && mode == "--check-bf16" && std::string_view(argv[3]) == "--quantization-plan";
    if (publish ? (argc != 4 && argc != 7) : argc != 3 && !stamped && !planning && (validate || !mma)) {
        std::cerr << "Usage: ks_pack_image21 SOURCE NEW_DIRECTORY [--ordered-mma]\n"
                     "       ks_pack_image21 --check-bf16 DIRECTORY [--with-stamp|--quantization-plan]\n"
                     "       ks_pack_image21 --check-mlx DIRECTORY\n"
                     "       ks_pack_image21 --publish-mlx TEMP_DIRECTORY NEW_DIRECTORY [SOURCE SNAPSHOT_ID STAMP]\n";
        return 2;
    }
    try {
        if (publish || validate) {
            const fs::path root = argv[2];
            check(fs::is_regular_file(root / "model_index.json"), "missing model_index.json");
            const auto files = ks::inventory(root);
            image21::QuantizationPlan plan;
            const image21::Weights weights(root, planning ? &plan : nullptr);
            check(!weights.panels && !weights.direct_mma && weights.mlx == (mode != "--check-bf16"),
                  "expected unpacked " + std::string(mode == "--check-bf16" ? "BF16" : "MLX") + " snapshot");
            check_tokenizer(root);
            if (mode == "--check-bf16") {
                std::cout << ks::sha(serialize(ks::seal(root, files)));
                if (stamped || planning) {
                    std::cout << ' ' << inventory_id(files);
                }
                if (planning) {
                    auto description = ks::j::value_from(plan.matrices);
                    description.as_object()["vae"] = ks::j::value_from(plan.vae);
                    std::cout << '\n' << serialize(description);
                }
                std::cout << '\n';
            } else if (publish) {
                if (argc == 7) {
                    // Seal again after the long Python conversion. seal also
                    // checks that the source inventory stayed stable while hashing.
                    const fs::path source = argv[4];
                    const auto current = ks::inventory(source);
                    // Detect in-place edits even if the original bytes were restored.
                    check(inventory_id(current) == argv[6] && ks::sha(serialize(ks::seal(source, current))) == argv[5],
                          "source snapshot changed during quantization");
                }
                check_relocation(root, argv[3], files);
                check(ks::inventory(root) == files, "changed during validation");
                if (renamex_np(root.c_str(), argv[3], RENAME_EXCL)) {
                    throw std::system_error(errno, std::generic_category(), "Cannot publish new snapshot");
                }
            }
            return 0;
        }
        convert(fs::canonical(argv[1]), argv[2], mma);
    }
    catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
