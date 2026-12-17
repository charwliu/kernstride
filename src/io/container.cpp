/**
 * @file
 * @brief GGUF v3、Safetensors 及分片索引的严格目录解析。
 */
#include <algorithm>
#include <bit>
#include <cstdlib>
#include <set>

#include "kernstride/container.hpp"

namespace engine {

namespace {

    /**
     * @brief 解包嵌套读取结果，失败时沿用原错误抛出 Failure。
     * @tparam T 被读取的值类型。
     * @param result 下层读取接口返回的结果。
     * @return 转移出的成功值。
     */
    template <class T>
    T unwrap(Result<T> result) {
        if (!result) {
            fail_owned(std::move(result).error());
        }
        return std::move(*result);
    }

    /**
     * @brief 带溢出检查地计算形状元素总数，空形状按标量计为 1。
     * @param shape 源格式的各轴维度。
     * @return 各轴维度的乘积。
     * @throws Failure 元素总数超出 uint64_t。
     */
    uint64_t elements(const std::vector<uint64_t>& shape) {
        uint64_t n = 1;
        for (auto d : shape) {
            n = checked_mul(n, d);
        }
        return n;
    }

    /**
     * @brief 校验张量范围互不重叠，并可要求数据区无空洞、无尾随字节。
     * @param container 待检查的单文件张量目录。
     * @param begin 数据区起始字节偏移。
     * @param end 数据区末尾后一字节偏移。
     * @param dense 为 true 时要求所有非空张量恰好覆盖整个数据区。
     * @throws Failure 张量越界、区间重叠，或稠密数据区存在空洞。
     */
    void ranges(const Container& container, uint64_t begin, uint64_t end, bool dense) {
        std::vector<std::pair<uint64_t, uint64_t>> intervals;
        for (const auto& [name, tensor] : container.tensors) {
            (void)name;
            require(tensor.offset >= begin && tensor.offset <= end && tensor.bytes <= end - tensor.offset,
                    ErrorCode::bounds,
                    "Tensor outside data region: " + tensor.name);
            if (tensor.bytes) {
                intervals.emplace_back(tensor.offset, checked_add(tensor.offset, tensor.bytes));
            }
        }
        std::ranges::sort(intervals);
        uint64_t previous = begin;
        for (const auto& [start, finish] : intervals) {
            require(start >= previous, ErrorCode::invalid_format, "Overlapping tensor ranges");
            if (dense) {
                require(start == previous, ErrorCode::invalid_format, "Safetensors contains a data hole");
            }
            previous = finish;
        }
        if (dense) {
            require(previous == end, ErrorCode::invalid_format, "Safetensors unindexed trailing bytes");
        }
    }

    /**
     * @brief 按 GGUF 类型标记读取元数据，并限制节点数和嵌套深度。
     */
    struct MetadataReader {
        Cursor& c;        ///< 借用目录区读取游标。
        size_t nodes = 0; ///< 已读取的元数据值节点总数，跨字段累计。

        /**
         * @brief 将单个 GGUF 元数据值转换为保留整数精度的 JSON 值。
         * @param type GGUF 元数据类型编号。
         * @param depth 当前递归深度，根值为零。
         * @return 对应 JSON 值；数组不允许嵌套数组。
         * @throws Failure 类型不支持、内容截断、数值非法或预算耗尽。
         */
        json::Value value(uint32_t type, size_t depth = 0) {
            require(++nodes <= 4'000'000 && depth < 8, ErrorCode::resource_limit, "GGUF metadata node/depth limit");
            switch (type) {
            case 0:
                return json::number(static_cast<uint64_t>(c.integer<uint8_t>()));
            case 1:
                return json::number(static_cast<int64_t>(std::bit_cast<int8_t>(c.integer<uint8_t>())));
            case 2:
                return json::number(static_cast<uint64_t>(c.integer<uint16_t>()));
            case 3:
                return json::number(static_cast<int64_t>(std::bit_cast<int16_t>(c.integer<uint16_t>())));
            case 4:
                return json::number(static_cast<uint64_t>(c.integer<uint32_t>()));
            case 5:
                return json::number(static_cast<int64_t>(std::bit_cast<int32_t>(c.integer<uint32_t>())));
            case 6:
                return json::number(std::bit_cast<float>(c.integer<uint32_t>()));
            case 7:
            {
                const auto b = c.integer<uint8_t>();
                require(b <= 1, ErrorCode::invalid_format, "Invalid GGUF bool");
                return json::Value(b != 0);
            }
            case 8:
                return json::Value(c.string64());
            case 9:
            {
                const auto element_type = c.integer<uint32_t>();
                const auto count = c.integer<uint64_t>();
                require(element_type <= 12 && element_type != 9, ErrorCode::invalid_format, "Invalid GGUF array type");
                require(
                    count <= 1'000'000 && count <= c.remaining(), ErrorCode::resource_limit, "GGUF array count limit");
                json::Value::Array array;
                array.reserve(static_cast<size_t>(count));
                for (uint64_t i = 0; i < count; ++i) {
                    array.push_back(value(element_type, depth + 1));
                }
                return json::Value(std::move(array));
            }
            case 10:
                return json::number(c.integer<uint64_t>());
            case 11:
                return json::number(std::bit_cast<int64_t>(c.integer<uint64_t>()));
            case 12:
                return json::number(std::bit_cast<double>(c.integer<uint64_t>()));
            default:
                fail(ErrorCode::unsupported, "Unknown GGUF metadata type: " + std::to_string(type));
            }
        }
    };
} // namespace

TypeInfo type_info(DType type) {
    switch (type) {
    case DType::f32:
        return {"F32", 1, 4};
    case DType::f16:
        return {"F16", 1, 2};
    case DType::bf16:
        return {"BF16", 1, 2};
    case DType::u32:
        return {"U32", 1, 4};
    case DType::i64:
        return {"I64", 1, 8};
    case DType::u8:
        return {"U8", 1, 1};
    case DType::q5_0:
        return {"Q5_0", 32, 22};
    case DType::q8_0:
        return {"Q8_0", 32, 34};
    case DType::q4_k:
        return {"Q4_K", 256, 144};
    case DType::q5_k:
        return {"Q5_K", 256, 176};
    case DType::q6_k:
        return {"Q6_K", 256, 210};
    case DType::q8_k:
        return {"Q8_K", 256, 292};
    }
    fail(ErrorCode::unsupported, "Unknown storage type");
}
DType ggml_type(uint32_t id) {
    switch (id) {
    case 0:
        return DType::f32;
    case 1:
        return DType::f16;
    case 6:
        return DType::q5_0;
    case 8:
        return DType::q8_0;
    case 12:
        return DType::q4_k;
    case 13:
        return DType::q5_k;
    case 14:
        return DType::q6_k;
    case 30:
        return DType::bf16;
    default:
        fail(ErrorCode::unsupported, "Unsupported GGML type: " + std::to_string(id));
    }
}
Result<json::Value> read_json_file(const std::filesystem::path& path) {
    return attempt([&] {
        const auto file = unwrap(MappedFile::open(path));
        require(file->size() <= 64 * 1024 * 1024, ErrorCode::resource_limit, "JSON file exceeds size limit");
        const auto data = file->slice(0, file->size());
        return unwrap(json::parse({reinterpret_cast<const char*>(data.data()), data.size()}));
    });
}

Result<Container> read_gguf(const std::filesystem::path& path) {
    return attempt([&] {
        auto file = unwrap(MappedFile::open(path));
        // 目录解析独立限制为 64 MiB，不将多 GiB 权重数据计入解析预算。
        Cursor c(file->slice(0, std::min<uint64_t>(file->size(), 64 * 1024 * 1024)));
        require(c.integer<uint32_t>() == 0x46554747, ErrorCode::invalid_format, "Expected little-endian GGUF magic");
        require(c.integer<uint32_t>() == 3, ErrorCode::unsupported, "Only GGUF v3 is supported");
        const auto tensor_count = c.integer<uint64_t>(), metadata_count = c.integer<uint64_t>();
        require(tensor_count > 0 && tensor_count <= 100'000 && metadata_count <= 100'000,
                ErrorCode::resource_limit,
                "GGUF directory count limit");
        Container out;
        out.format = "gguf-v3";
        out.files.push_back(file);
        json::Value::Object meta;
        MetadataReader reader{c};
        for (uint64_t i = 0; i < metadata_count; ++i) {
            auto key = c.string64(4096);
            auto v = reader.value(c.integer<uint32_t>());
            require(meta.emplace(std::move(key), std::move(v)).second,
                    ErrorCode::invalid_format,
                    "Duplicate GGUF metadata key");
        }
        out.metadata = json::Value(std::move(meta));
        const auto* align = out.metadata.find("general.alignment");
        const uint64_t alignment = align ? align->u64() : 32;
        require(alignment <= 1024 * 1024, ErrorCode::resource_limit, "GGUF alignment limit");
        (void)align_up(0, alignment);
        for (uint64_t i = 0; i < tensor_count; ++i) {
            Tensor t;
            t.name = c.string64(4096);
            t.owner = file;
            require(!t.name.empty(), ErrorCode::invalid_format, "Empty GGUF tensor name");
            auto rank = c.integer<uint32_t>();
            require(rank >= 1 && rank <= 4, ErrorCode::invalid_format, "GGUF tensor rank");
            for (uint32_t j = 0; j < rank; ++j) {
                auto n = c.integer<uint64_t>();
                require(n > 0, ErrorCode::invalid_format, "Zero GGUF dimension");
                t.shape.push_back(n);
            }
            t.dtype = ggml_type(c.integer<uint32_t>());
            auto type = type_info(t.dtype);
            require(t.shape[0] % type.block_elements == 0,
                    ErrorCode::invalid_format,
                    "Quantized row not block aligned: " + t.name);
            t.bytes = checked_mul(elements(t.shape) / type.block_elements, type.block_bytes);
            t.offset = c.integer<uint64_t>();
            require(t.offset % alignment == 0, ErrorCode::invalid_format, "Misaligned GGUF tensor: " + t.name);
            auto name = t.name;
            require(out.tensors.emplace(name, std::move(t)).second,
                    ErrorCode::invalid_format,
                    "Duplicate GGUF tensor: " + name);
        }
        out.data_offset = align_up(c.position(), alignment);
        require(out.data_offset <= file->size(), ErrorCode::bounds, "GGUF directory exceeds file");
        for (auto& [name, tensor] : out.tensors) {
            (void)name;
            tensor.offset = checked_add(out.data_offset, tensor.offset);
        }
        ranges(out, out.data_offset, file->size(), false);
        return out;
    });
}

Result<Container> read_safetensors(const std::filesystem::path& path) {
    return attempt([&] {
        auto file = unwrap(MappedFile::open(path));
        Cursor c(file->slice(0, file->size()));
        const auto header_length = c.integer<uint64_t>();
        require(header_length >= 2 && header_length <= 32 * 1024 * 1024,
                ErrorCode::resource_limit,
                "Safetensors header size limit");
        const auto raw = c.take(header_length);
        require(
            raw.front() == std::byte{'{'}, ErrorCode::invalid_format, "Safetensors header must start with an object");
        auto header = unwrap(json::parse({reinterpret_cast<const char*>(raw.data()), raw.size()}));
        Container out;
        out.format = "safetensors";
        out.files.push_back(file);
        out.data_offset = c.position();
        out.metadata = json::Value(json::Value::Object{});
        for (const auto& [name, value] : header.object()) {
            if (name == "__metadata__") {
                for (const auto& [k, v] : value.object()) {
                    (void)k;
                    (void)v.string();
                }
                out.metadata = value;
                continue;
            }
            require(!name.empty(), ErrorCode::invalid_format, "Empty Safetensors tensor name");
            require(value.object().size() == 3, ErrorCode::invalid_format, "Unexpected Safetensors tensor fields");
            Tensor t;
            t.name = name;
            t.owner = file;
            const auto& dtype = value.at("dtype").string();
            if (dtype == "F32") {
                t.dtype = DType::f32;
            } else if (dtype == "F16") {
                t.dtype = DType::f16;
            } else if (dtype == "BF16") {
                t.dtype = DType::bf16;
            } else if (dtype == "U32") {
                t.dtype = DType::u32;
            } else if (dtype == "I64") {
                t.dtype = DType::i64;
            } else if (dtype == "U8") {
                t.dtype = DType::u8;
            } else {
                fail(ErrorCode::unsupported, "Unsupported Safetensors dtype: " + dtype);
            }
            const auto& shape = value.at("shape").array();
            require(shape.size() <= 8, ErrorCode::resource_limit, "Safetensors rank limit");
            for (const auto& dim : shape) {
                t.shape.push_back(dim.u64());
            }
            const auto& offsets = value.at("data_offsets").array();
            require(offsets.size() == 2, ErrorCode::invalid_format, "Expected two Safetensors offsets");
            auto begin = offsets[0].u64(), end = offsets[1].u64();
            require(end >= begin, ErrorCode::bounds, "Reversed Safetensors offsets");
            t.bytes = checked_mul(elements(t.shape), type_info(t.dtype).block_bytes);
            require(
                end - begin == t.bytes, ErrorCode::invalid_format, "Safetensors dtype/shape/size mismatch: " + name);
            t.offset = checked_add(out.data_offset, begin);
            out.tensors.emplace(name, std::move(t));
        }
        ranges(out, out.data_offset, file->size(), true);
        return out;
    });
}

bool is_hub_model_id(std::string_view name) {
    auto valid = [](std::string_view part) {
        return !part.empty() && part.size() <= 96 && !part.starts_with('.') && !part.ends_with('.') &&
               !part.starts_with('-') && !part.ends_with('-') && !part.contains("..") && !part.contains("--") &&
               part.find_first_not_of("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789._-") ==
                   std::string_view::npos;
    };
    const auto slash = name.find('/');
    return slash != name.npos && valid(name.substr(0, slash)) && valid(name.substr(slash + 1));
}

static Result<std::filesystem::path> resolve_directory(const std::filesystem::path& input, bool cache_only) {
    return attempt([&] {
        namespace fs = std::filesystem;
        auto directory = input;
        if (cache_only || (is_hub_model_id(input.native()) && !fs::exists(input) && !fs::is_symlink(input))) {
            auto env = [](const char* key) {
                const auto* value = std::getenv(key);
                return fs::path(value ? value : "");
            };
            auto hub = env("HF_HUB_CACHE");
            if (hub.empty()) {
                auto home = env("HF_HOME");
                if (home.empty()) {
                    auto cache = env("XDG_CACHE_HOME");
                    if (cache.empty()) {
                        cache = env("HOME");
                        require(!cache.empty(), ErrorCode::io, "Set HF_HOME to locate the local model cache");
                        cache /= ".cache";
                    }
                    home = cache / "huggingface";
                }
                hub = home / "hub";
            }
            directory = hub / ("models--" + input.parent_path().string() + "--" + input.filename().string());
            require(fs::is_regular_file(directory / "refs/main"),
                    ErrorCode::io,
                    "Local Hub model has no refs/main: " + directory.string());
        } else if (!fs::is_directory(directory) || !fs::exists(directory / "refs/main")) {
            return input;
        }
        auto ref = unwrap(MappedFile::open(directory / "refs" / "main"));
        require(ref->size() == 40 || ref->size() == 41, ErrorCode::invalid_format, "Invalid Hub revision length");
        const auto bytes = ref->slice(0, ref->size());
        const std::string revision(reinterpret_cast<const char*>(bytes.data()), 40);
        require(revision.find_first_not_of("0123456789abcdef") == std::string::npos &&
                    (bytes.size() == 40 || bytes.back() == std::byte{'\n'}),
                ErrorCode::invalid_format,
                "Invalid Hub revision");
        auto snapshot = directory / "snapshots" / revision;
        require(fs::is_directory(snapshot), ErrorCode::io, "Missing local Hub snapshot: " + snapshot.string());
        return snapshot;
    });
}

Result<std::filesystem::path> resolve_model_directory(const std::filesystem::path& input) {
    return resolve_directory(input, false);
}

Result<std::filesystem::path> resolve_cached_repository(const std::filesystem::path& id) {
    if (!is_hub_model_id(id.native())) {
        return unexpected_error(ErrorCode::invalid_argument, "Invalid Hub model ID");
    }
    return resolve_directory(id, true);
}

Result<Container> read_safetensors_index(const std::filesystem::path& directory, std::string_view index_name) {
    return attempt([&] {
        require(std::filesystem::path(index_name).filename() == index_name &&
                    index_name.ends_with(".safetensors.index.json"),
                ErrorCode::invalid_argument,
                "Invalid shard index filename");
        auto index = unwrap(read_json_file(directory / index_name));
        const auto& map = index.at("weight_map").object();
        require(!map.empty() && map.size() <= 100'000, ErrorCode::resource_limit, "Shard index count limit");
        std::set<std::string> shards;
        for (const auto& [name, value] : map) {
            (void)name;
            const auto& s = value.string();
            std::filesystem::path path(s);
            require(!s.empty() && path.filename() == path && s.ends_with(".safetensors"),
                    ErrorCode::invalid_format,
                    "Unsafe shard path");
            shards.insert(s);
        }
        require(shards.size() <= 1024, ErrorCode::resource_limit, "Too many shards");
        Container out;
        out.format = "sharded-safetensors";
        out.metadata = index;
        for (const auto& shard : shards) {
            auto part = unwrap(read_safetensors(directory / shard));
            out.files.insert(out.files.end(), part.files.begin(), part.files.end());
            for (auto& [name, tensor] : part.tensors) {
                auto found = map.find(name);
                require(found != map.end() && found->second.string() == shard,
                        ErrorCode::invalid_format,
                        "Shard/index disagreement: " + name);
                require(out.tensors.emplace(name, std::move(tensor)).second,
                        ErrorCode::invalid_format,
                        "Duplicate tensor across shards: " + name);
            }
        }
        require(out.tensors.size() == map.size(), ErrorCode::invalid_format, "Missing indexed tensor");
        uint64_t bytes = 0;
        for (const auto& [name, t] : out.tensors) {
            (void)name;
            bytes = checked_add(bytes, t.bytes);
        }
        if (auto* meta = index.find("metadata")) {
            if (auto* total = meta->find("total_size")) {
                // Transformers 也以带 .0 的十进制数写入字节数。保留整数解析的精确性。
                auto number = *total;
                if (auto* literal = std::get_if<json::Number>(&number.data)) {
                    const auto dot = literal->text.find('.');
                    if (dot != std::string::npos &&
                        literal->text.find_first_not_of('0', dot + 1) == std::string::npos) {
                        literal->text.resize(dot);
                    }
                }
                uint64_t file_bytes = 0;
                for (const auto& file : out.files) {
                    file_bytes = checked_add(file_bytes, file->size());
                }
                const auto declared = number.u64();
                require(declared == bytes || declared == file_bytes,
                        ErrorCode::invalid_format,
                        "Index total_size disagrees with payloads and shard sizes");
            }
        }
        return out;
    });
}
} // namespace engine
