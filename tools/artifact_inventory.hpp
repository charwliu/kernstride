#pragma once
#include <array>
#include <filesystem>
#include <functional>
#include <map>
#include <stdexcept>
#include <string>
#include <sys/stat.h>
#include <vector>

namespace engine::cli {
using ArtifactStamp = std::array<int64_t, 7>;
using ArtifactFiles = std::map<std::string, ArtifactStamp>;

inline bool is_model_artifact(const std::filesystem::path& path) {
    const auto ext = path.extension();
    return ext == ".json" || ext == ".safetensors" || ext == ".jinja" || ext == ".model" || ext == ".tiktoken" ||
           ext == ".txt" || ext == ".tmpl";
}

inline std::vector<std::string> artifact_directories(bool image) {
    // A model_index.json may coexist with a language checkpoint. Never let
    // its presence hide the selected tokenizer or external draft.
    std::vector<std::string> dirs{"", "dflash2", "tokenizer-compat"};
    if (image) {
        dirs.insert(dirs.end(), {"processor", "text_encoder", "transformer", "vae", "scheduler"});
    }
    return dirs;
}

// Use lexical names in the manifest. HF snapshots may symlink into a blob store.
inline ArtifactFiles artifact_inventory(const std::filesystem::path& root, const std::function<void()>& probe = {}) {
    namespace fs = std::filesystem;
    if (probe) probe();
    ArtifactFiles files;
    auto add = [&](const fs::path& p, std::string name) {
        struct stat st{};
        if (stat(p.c_str(), &st) || !S_ISREG(st.st_mode) || st.st_size < 0) {
            throw std::runtime_error("artifact");
        }
        files.emplace(name,
                      ArtifactStamp{st.st_size,
                                    st.st_dev,
                                    static_cast<int64_t>(st.st_ino),
                                    st.st_mtimespec.tv_sec,
                                    st.st_mtimespec.tv_nsec,
                                    st.st_ctimespec.tv_sec,
                                    st.st_ctimespec.tv_nsec});
    };
    if (!fs::is_directory(root)) {
        add(root, root.filename().string());
    } else {
        const auto dirs = artifact_directories(fs::is_regular_file(root / "model_index.json"));
        for (const std::string& dir : dirs) {
            if (!fs::is_directory(root / dir)) {
                continue;
            }
            for (auto& f : fs::directory_iterator(root / dir)) {
                if (probe) probe();
                if (is_model_artifact(f.path()) && f.is_regular_file()) {
                    add(f.path(), f.path().lexically_relative(root).string());
                }
            }
        }
    }
    if (files.empty()) {
        throw std::runtime_error("empty artifact");
    }
    return files;
}
} // namespace engine::cli
