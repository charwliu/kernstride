/**
 * @file
 * @brief Common Metal Tensor graph bindings and BF16 lowering.
 */
#pragma once

#include <bit>
#include <cmath>
#include <cstring>
#include <map>
#include <optional>
#include <set>
#include <string_view>
#include "dispatch_policy.hpp"
#include "kernels/Gguf.h"
#include "kernels/HyperConnection.h"
#include "kernels/MoE.h"
#include "kernstride/metal_matvec.hpp"
#include "model_tensor_bindings.hpp"
#include "streamed_experts.hpp"
#include "tensor_bf16_projection_internal.hpp"
#include "tensor_causal_sdpa_internal.hpp"
#include "tensor_dispatch_internal.hpp"

namespace engine::gpu::detail {

enum class AffineMath {
    fp32_ordered,
    bf16_simd_mma,
    bf16_consume // Match a single-token projection even when several rows are submitted.
};
enum class TopKMath {
    f32,
    bf16_probabilities,
    bf16_ordered,
    bf16_ascending_sum
};
enum class Bf16ProjectionStorage {
    compact,
    retained
};

/** @brief Pack Q4 G64 for the short register projection, with each K fragment contiguous across 16 columns. */
inline std::vector<uint32_t>
pack_affine_register_q4_g64(std::span<const uint8_t> codes, std::span<const uint16_t> scales,
                            std::span<const uint16_t> biases, uint32_t rows, uint32_t columns) {
    constexpr size_t tile_rows = 16, group_size = 64, fragments = group_size / 8;
    const auto groups = columns / group_size;
    require(rows && columns && rows % tile_rows == 0 && columns % group_size == 0 &&
                codes.size() == uint64_t{rows} * columns / 2 && scales.size() == uint64_t{rows} * groups &&
                biases.size() == scales.size(),
            ErrorCode::invalid_argument,
            "Metal Q4 register weight layout");
    std::vector<uint32_t> packed(scales.size() * (fragments + 1));
    for (size_t row = 0; row < rows; ++row) {
        const auto stripe = row % tile_rows;
        for (size_t group = 0; group < groups; ++group) {
            const auto coefficient = row * groups + group;
            auto* panel = packed.data() + (row / tile_rows * groups + group) * tile_rows * (fragments + 1);
            const auto* source = codes.data() + coefficient * (group_size / 2);
            for (size_t fragment = 0; fragment < fragments; ++fragment) {
                std::memcpy(panel + fragment * tile_rows + stripe, source + 4 * fragment, sizeof(uint32_t));
            }
            panel[fragments * tile_rows + stripe] =
                static_cast<uint32_t>(scales[coefficient]) | (static_cast<uint32_t>(biases[coefficient]) << 16);
        }
    }
    return packed;
}

/** @brief Pack a prefix of Q6 G64 rows into 16-column tiles without changing codes or coefficients. */
inline std::vector<uint32_t> pack_affine_register_q6_g64(const Tensor& matrix, uint32_t rows) {
    const auto& affine = matrix.affine;
    require(affine && affine->bits == 6 && affine->group_size == 64 && matrix.shape.size() == 2 && rows &&
                rows % 16 == 0 && rows <= matrix.shape[1] && matrix.shape[0] && matrix.shape[0] % 64 == 0 &&
                affine->scales.dtype == DType::bf16 && affine->biases.dtype == DType::bf16,
            ErrorCode::invalid_argument,
            "Metal Q6 register weight layout");
    const auto groups = matrix.shape[0] / 64;
    const auto count = uint64_t{rows} * groups;
    const auto codes = matrix.data();
    const auto scales = affine->scales.data();
    const auto biases = affine->biases.data();
    require(codes.size() >= count * 48 && scales.size() >= count * 2 && biases.size() >= count * 2,
            ErrorCode::invalid_argument,
            "Metal Q6 register weight storage");
    std::vector<uint32_t> packed(count * 13);
    for (uint32_t row = 0; row < rows; ++row) {
        const uint32_t column = row % 16;
        for (uint64_t group = 0; group < groups; ++group) {
            const auto coefficient = row * groups + group;
            auto* panel = packed.data() + (row / 16 * groups + group) * 208;
            const auto* source = codes.data() + coefficient * 48;
            for (uint32_t fragment = 0; fragment < 8; ++fragment) {
                // Six bytes hold eight Q6 codes. The packed fragment stores
                // all low nibbles together, followed by pairs of high-bit words.
                uint64_t bits = 0;
                std::memcpy(&bits, source + fragment * 6, 6);
                uint32_t lows = 0, highs = 0;
                for (uint32_t k = 0; k < 8; ++k) {
                    const uint32_t code = (bits >> (k * 6)) & 63u;
                    lows |= (code & 15u) << (k * 4);
                    highs |= (code >> 4) << (k * 2);
                }
                auto* out = panel + fragment * 24;
                out[column] = lows;
                out[16 + column / 2] |= highs << (16 * (column % 2));
            }
            uint16_t scale, bias;
            std::memcpy(&scale, scales.data() + coefficient * 2, 2);
            std::memcpy(&bias, biases.data() + coefficient * 2, 2);
            panel[192 + column] = static_cast<uint32_t>(scale) | (static_cast<uint32_t>(bias) << 16);
        }
    }
    return packed;
}

template <class T>
T tensor_graph_take(Result<T> result) {
    if (!result) {
        fail_owned(std::move(result).error());
    }
    return *std::move(result);
}

class MetalTensorGraphBuilder {
    using Id = graph::ResourceId;
    using Kind = graph::ResourceKind;

    std::map<std::string, Id, std::less<>> names_;
    std::map<Id, const Tensor*> weights_;
    std::map<std::string, Tensor, std::less<>> affine_slices_;
    std::set<Id> copied_weights_;
    std::map<Id, Id> packed_q8_coefficients_;
    std::map<Id, Id> expanded_affine_q8_;
    std::map<Id, Id> gdn_decay_scales_;
    std::map<Id, Id> short_expert_planes_;
    struct StreamBank {
        std::shared_ptr<ExpertBank> pool = std::make_shared<ExpertBank>();
        std::array<Id, 3> planes;
        Id missing{};
    };
    std::map<unsigned, StreamBank> banks_;
    std::map<Id, uint64_t> expert_offsets_;
    struct Route {
        unsigned layer, bank;
        ExpertBank::Matrices matrices;
        Id pending{};
    };
    std::map<Id, Route> routes_;
    std::map<Id, Id> streamed_gate_ids_;
    std::map<Id, Id> tiled_affine_planes_;
    std::map<Id, Id> tiled_affine_q8_rows_;
    std::map<std::array<Id, 2>, Id> q8_register_paired_planes_;
    std::map<Id, Id> packed_q8_k2048_weights_;
    std::map<Id, std::vector<std::byte>> initial_;
    std::map<Id, MetalGraphBuffer> external_;
    uint32_t affine_cores_ = 0;
    bool affine_m128_ = false;
    bool affine_register_ = false;
    bool stage_repack_sources_ = false;

    // Import only the current matrix into the short-lived repack graph.
    // Large checkpoints can otherwise pin mapped source pages alongside
    // the packed GPU image. The inference graph retains only the latter.
    Id repack_source(MetalTensorGraphBuilder& cold, Id id) const {
        const auto source = cold.weight(description.resources[id].label, *weights_.at(id));
        if (stage_repack_sources_) {
            cold.copied_weights_.insert(source);
        }
        return source;
    }

    [[nodiscard]]
    uint64_t size(Id id) const {
        return description.resources.at(id).bytes;
    }

    [[nodiscard]]
    bool aligned(const graph::Binding& binding, uint64_t alignment) const {
        const auto file = weights_.find(binding.resource);
        const auto origin = file != weights_.end() ? file->second->offset : 0;
        return (origin % alignment + binding.offset % alignment) % alignment == 0;
    }

    Id align_weight(Id id, uint64_t alignment) {
        if (aligned(read(id), alignment)) {
            return id;
        }
        const auto copy = weight(description.resources[id].label + ".aligned", *weights_.at(id));
        copied_weights_.insert(copy);
        return copy;
    }

    void bf16_tile(Bf16ProjectionShape shape, tensor::ProjectionOrder order, graph::Binding weight,
                   graph::Binding input, graph::Binding output, graph::Binding status,
                   std::optional<graph::Binding> ids) {
        auto op =
            bf16_matmul_kernel(shape, order, weight, input, output, status, ids, aligned(weight, 2), aligned(input, 8));
        auto label = op.function;
        description.nodes.push_back({std::move(label), std::move(op), {}});
    }

    struct AffineMatrix {
        Id scale, bias;
        uint32_t bits, group_size, format;
    };

    Id pack_q8_coefficients(MetalMatvec& device, Id matrix, const AffineMatrix& affine) {
        if (const auto cached = packed_q8_coefficients_.find(matrix); cached != packed_q8_coefficients_.end()) {
            return cached->second;
        }
        const auto scales = weights_.at(affine.scale)->data();
        const auto biases = weights_.at(affine.bias)->data();
        std::vector<uint32_t> coefficients(scales.size() / sizeof(uint16_t));
        for (size_t i = 0; i < coefficients.size(); ++i) {
            uint16_t scale, bias;
            std::memcpy(&scale, scales.data() + i * sizeof(scale), sizeof(scale));
            std::memcpy(&bias, biases.data() + i * sizeof(bias), sizeof(bias));
            coefficients[i] = static_cast<uint32_t>(scale) | static_cast<uint32_t>(bias) << 16;
        }
        const auto bytes = std::as_bytes(std::span(coefficients));
        auto buffer = tensor_graph_take(device.create_graph_buffer(Kind::weight, bytes.size(), bytes));
        const auto id =
            resource(description.resources[matrix].label + ".packed_coefficients", bytes.size(), Kind::weight);
        external_.emplace(id, std::move(buffer));
        return packed_q8_coefficients_.emplace(matrix, id).first->second;
    }

    Id pack_q8_k2048_weights(MetalMatvec& device, Id matrix, const AffineMatrix& affine) {
        if (const auto cached = packed_q8_k2048_weights_.find(matrix); cached != packed_q8_k2048_weights_.end()) {
            return cached->second;
        }
        constexpr size_t code_bytes = 256, groups = 4, record_bytes = code_bytes + groups * sizeof(uint32_t);
        const auto codes = weights_.at(matrix)->data();
        const auto scales = weights_.at(affine.scale)->data();
        const auto biases = weights_.at(affine.bias)->data();
        const auto records = codes.size() / code_bytes;
        std::vector<std::byte> packed(checked_mul(records, record_bytes));
        for (size_t record = 0; record < records; ++record) {
            auto* destination = packed.data() + record * record_bytes;
            std::memcpy(destination, codes.data() + record * code_bytes, code_bytes);
            for (size_t g = 0; g < groups; ++g) {
                const auto source = (record * groups + g) * sizeof(uint16_t);
                auto* coefficient = destination + code_bytes + g * sizeof(uint32_t);
                std::memcpy(coefficient, scales.data() + source, sizeof(uint16_t));
                std::memcpy(coefficient + sizeof(uint16_t), biases.data() + source, sizeof(uint16_t));
            }
        }
        auto buffer = tensor_graph_take(device.create_graph_buffer(Kind::weight, packed.size(), packed));
        const auto id = resource(description.resources[matrix].label + ".packed_q8_k2048", packed.size(), Kind::weight);
        external_.emplace(id, std::move(buffer));
        return packed_q8_k2048_weights_.emplace(matrix, id).first->second;
    }

    AffineMatrix affine_matrix(Id weights, uint32_t rows, uint32_t columns, uint32_t experts) {
        const auto& source = *weights_.at(weights);
        require(source.affine && rows && columns && experts && (source.shape.size() == 2 || source.shape.size() == 3) &&
                    source.shape[0] == columns && source.shape[1] == rows &&
                    (source.shape.size() == 3 ? source.shape[2] : 1) == experts,
                ErrorCode::invalid_argument,
                "Metal affine matrix shape");
        const auto& q = *source.affine;
        require((q.bits == 4 || q.bits == 5 || q.bits == 6 || q.bits == 8) && q.group_size >= 8 &&
                    (q.group_size & (q.group_size - 1)) == 0 && columns % q.group_size == 0 &&
                    (q.scales.dtype == DType::bf16 || q.scales.dtype == DType::f16 || q.scales.dtype == DType::f32) &&
                    q.scales.dtype == q.biases.dtype,
                ErrorCode::invalid_argument,
                "Metal affine matrix coefficients");
        const auto matrix_rows = uint64_t{rows} * experts;
        const auto coefficients = checked_mul(matrix_rows, columns / q.group_size);
        require(source.bytes == checked_mul(matrix_rows, uint64_t{columns / 8} * q.bits) &&
                    q.scales.bytes == checked_mul(coefficients, type_info(q.scales.dtype).block_bytes) &&
                    q.biases.bytes == q.scales.bytes,
                ErrorCode::invalid_argument,
                "Metal affine matrix storage");
        const auto label = description.resources[weights].label;
        return {weight(label + ".scales", q.scales),
                weight(label + ".biases", q.biases),
                q.bits,
                q.group_size,
                q.scales.dtype == DType::bf16  ? 0u
                : q.scales.dtype == DType::f16 ? 1u
                                               : 2u};
    }

    struct ShortExpertPlanes {
        graph::Binding codes, metadata;
    };

    ShortExpertPlanes pack_short_expert_planes(MetalMatvec& device, Id matrix, uint32_t rows, uint32_t columns,
                                               uint32_t experts, uint32_t bits, uint32_t group) {
        const auto q = affine_matrix(matrix, rows, columns, experts);
        require(q.bits == bits && q.group_size == group && q.format == 0 && rows % QUANT_TILE_ROWS == 0 &&
                    uint64_t{rows} * experts * (columns / 32) <= UINT32_MAX,
                ErrorCode::unsupported,
                "Metal short affine expert weight format");
        const auto code_bytes = size(matrix);
        const auto packed_bytes = checked_add(code_bytes, checked_mul(size(q.scale), 2));
        auto found = short_expert_planes_.find(matrix);
        if (found == short_expert_planes_.end()) {
            // Compile a cold graph with only the weight's raw planes. Keep the GPU buffer
            // after repacking, without reading back the matrix or keeping its cold bindings.
            MetalTensorGraphBuilder cold;
            cold.description.key = description.key;
            cold.description.key.execution_profile = "affine-expert-plane-repack";
            cold.description.key.output = graph::OutputMode::selected;
            const auto copy = [&](Id id) { return repack_source(cold, id); };
            const auto packed = cold.resource("Packed affine expert planes", packed_bytes, Kind::output);
            cold.description.observables.push_back(packed);
            const auto groups = rows * experts * (columns / 32);
            cold.kernel(
                "tensor_repack_affine_expert_planes",
                {(groups - 1) / 256 + 1, 1, 1},
                256,
                {cold.read(copy(matrix)), cold.read(copy(q.scale)), cold.read(copy(q.bias)), cold.write(packed)},
                {arg(4, std::array{rows * experts, columns, bits, group})});
            auto graph = cold.compile(device, cold.description, 0);
            tensor_graph_take(graph.execute(graph.plan().key(), {}, {}));
            const auto id =
                resource(description.resources[matrix].label + ".affine_expert_planes", packed_bytes, Kind::weight);
            external_.emplace(
                id, tensor_graph_take(device.read_only_graph_output(cold.external_.at(packed), 0, packed_bytes)));
            found = short_expert_planes_.emplace(matrix, id).first;
        }
        if (expert_offsets_.contains(found->second)) {
            const auto total = size(found->second);
            const auto codes = (total / (packed_bytes / experts)) * (code_bytes / experts);
            return {read(found->second, 0, codes), read(found->second, codes, total - codes)};
        }
        return {read(found->second, 0, code_bytes), read(found->second, code_bytes, packed_bytes - code_bytes)};
    }

    struct AffineTilePlanes {
        graph::Binding codes, metadata;
    };

    AffineTilePlanes pack_tiled_affine_planes(MetalMatvec& device, Id matrix, uint32_t rows, uint32_t columns) {
        const auto q = affine_matrix(matrix, rows, columns, 1);
        require(q.bits == 8 && q.group_size == 64 && q.format == 0 && rows % QUANT_TILE_ROWS == 0 &&
                    uint64_t{rows} * (columns / 32) <= UINT32_MAX,
                ErrorCode::unsupported,
                "Metal short affine expert weight format");
        const auto code_bytes = size(matrix);
        const auto packed_bytes = checked_add(code_bytes, checked_mul(size(q.scale), 2));
        auto found = tiled_affine_planes_.find(matrix);
        if (found == tiled_affine_planes_.end()) {
            // Compile a cold graph with only the weight's raw planes. Keep the GPU buffer
            // after repacking, without reading back the matrix or keeping its cold bindings.
            MetalTensorGraphBuilder cold;
            cold.description.key = description.key;
            cold.description.key.execution_profile = "tiled-q8-plane-repack";
            cold.description.key.output = graph::OutputMode::selected;
            const auto copy = [&](Id id) { return repack_source(cold, id); };
            const auto packed = cold.resource("affine Q8 planes", packed_bytes, Kind::output);
            cold.description.observables.push_back(packed);
            const auto groups = rows * (columns / 32);
            cold.kernel(
                "tensor_repack_tiled_q8_planes",
                {(groups - 1) / 256 + 1, 1, 1},
                256,
                {cold.read(copy(matrix)), cold.read(copy(q.scale)), cold.read(copy(q.bias)), cold.write(packed)},
                {arg(4, std::array{rows, columns})});
            auto graph = cold.compile(device, cold.description, 0);
            tensor_graph_take(graph.execute(graph.plan().key(), {}, {}));
            const auto id =
                resource(description.resources[matrix].label + ".tiled_q8_planes", packed_bytes, Kind::weight);
            external_.emplace(
                id, tensor_graph_take(device.read_only_graph_output(cold.external_.at(packed), 0, packed_bytes)));
            found = tiled_affine_planes_.emplace(matrix, id).first;
        }
        return {read(found->second, 0, code_bytes), read(found->second, code_bytes, packed_bytes - code_bytes)};
    }

    Id pack_tiled_affine_q8_rows(MetalMatvec& device, Id weights, uint32_t rows, uint32_t columns) {
        if (const auto found = tiled_affine_q8_rows_.find(weights); found != tiled_affine_q8_rows_.end()) {
            return found->second;
        }
        const auto q = affine_matrix(weights, rows, columns, 1);
        constexpr size_t codes_per_group = 64, coefficient_bytes = sizeof(uint16_t);
        constexpr size_t block_bytes = 2 * coefficient_bytes + codes_per_group;
        const auto codes = weights_.at(weights)->data();
        const auto scale = weights_.at(q.scale)->data(), bias = weights_.at(q.bias)->data();
        std::vector<std::byte> packed((codes.size() / codes_per_group) * block_bytes);
        for (size_t group = 0; group < codes.size() / codes_per_group; ++group) {
            auto* block = packed.data() + group * block_bytes;
            std::memcpy(block, scale.data() + group * coefficient_bytes, coefficient_bytes);
            std::memcpy(block + coefficient_bytes, bias.data() + group * coefficient_bytes, coefficient_bytes);
            std::memcpy(block + 2 * coefficient_bytes, codes.data() + group * codes_per_group, codes_per_group);
        }
        auto buffer = tensor_graph_take(device.create_graph_buffer(Kind::weight, packed.size(), packed));
        const auto id =
            resource(description.resources[weights].label + ".tiled_affine_q8_rows", packed.size(), Kind::weight);
        external_.emplace(id, std::move(buffer));
        return tiled_affine_q8_rows_.emplace(weights, id).first->second;
    }

    Id expand_affine_q8_fp32(MetalMatvec& device, Id weights, uint32_t rows, uint32_t columns) {
        if (const auto found = expanded_affine_q8_.find(weights); found != expanded_affine_q8_.end()) {
            return found->second;
        }
        const auto q = affine_matrix(weights, rows, columns, 1);
        require(q.bits == 8 && q.format == 0, ErrorCode::unsupported, "Metal affine Q8 expansion format");
        const auto codes = weights_.at(weights)->data();
        const auto scales = weights_.at(q.scale)->data();
        const auto biases = weights_.at(q.bias)->data();
        const auto bf16 = [](std::span<const std::byte> bytes, size_t index) {
            uint16_t value;
            std::memcpy(&value, bytes.data() + index * sizeof(value), sizeof(value));
            return std::bit_cast<float>(uint32_t{value} << 16);
        };
        std::vector<float> values(codes.size());
        for (size_t first = 0; first < values.size(); first += q.group_size) {
            const auto index = first / q.group_size;
            const auto scale = bf16(scales, index), bias = bf16(biases, index);
            for (size_t i = first; i < first + q.group_size; ++i) {
                values[i] = std::fma(static_cast<float>(std::to_integer<uint8_t>(codes[i])), scale, bias);
            }
        }
        const auto bytes = std::as_bytes(std::span(values));
        auto buffer = tensor_graph_take(device.create_graph_buffer(Kind::weight, bytes.size(), bytes));
        const auto id = resource(description.resources[weights].label + ".expanded_fp32", bytes.size(), Kind::weight);
        external_.emplace(id, std::move(buffer));
        return expanded_affine_q8_.emplace(weights, id).first->second;
    }

    void transfer_rows(Id matrix, std::span<const Id> rows, uint32_t columns, bool pack) {
        const auto stride = uint64_t{columns} * sizeof(uint32_t);
        require(!rows.empty() && columns && size(matrix) == checked_mul(rows.size(), stride),
                ErrorCode::invalid_argument,
                "Metal Tensor packed rows shape");
        for (size_t base = 0; base < rows.size(); base += 8) {
            const auto count = static_cast<uint32_t>(std::min<size_t>(8, rows.size() - base));
            const auto access = pack ? graph::Access::read : graph::Access::write;
            std::array<graph::Binding, 9> bindings;
            bindings[0] =
                view(matrix, pack ? graph::Access::write : graph::Access::read, base * stride, count * stride);
            for (size_t index = 0; index < 8; ++index) {
                const auto id = rows[base + std::min<size_t>(index, count - 1)];
                require(size(id) == stride, ErrorCode::invalid_argument, "Metal Tensor row width");
                bindings[index + 1] = view(id, access);
            }
            kernel(pack ? "tensor_pack_rows" : "tensor_unpack_rows",
                   {(columns - 1) / 128 + 1, count, 1},
                   128,
                   bindings,
                   {arg(9, columns)});
        }
    }

public:
    graph::Description description;

private:
    std::optional<ModelTensorBindings> semantics_{std::in_place, description};
    std::vector<Id> variant_slots_;
    std::optional<size_t> variant_cursor_;

    Id allocate(std::string name, uint64_t bytes, Kind kind, bool local) {
        auto id = static_cast<Id>(description.resources.size());
        if (local && variant_cursor_) {
            auto& cursor = *variant_cursor_;
            if (cursor == variant_slots_.size()) {
                variant_slots_.push_back(id);
            }
            id = variant_slots_[cursor++];
        }
        graph::Resource res{std::move(name), bytes, 256, kind};
        if (id == description.resources.size()) {
            description.resources.push_back(std::move(res));
        } else {
            description.resources[id] = std::move(res);
        }
        return id;
    }

    Id counters_resource(std::string name, uint64_t bytes) {
        const auto id = allocate(std::move(name), bytes, Kind::state, true);
        initial_.emplace(id, std::vector<std::byte>(bytes));
        return id;
    }

public:
    // Compiled graphs own their descriptions and retain their Metal buffers.
    // Only reuse builder slots for graph-local data, never shared state or packed weights.
    class VariantScope {
        MetalTensorGraphBuilder& builder_;

    public:
        explicit VariantScope(MetalTensorGraphBuilder& builder) : builder_(builder) {
            require(!builder_.variant_cursor_, ErrorCode::invalid_argument, "Nested graph variant");
            builder_.variant_cursor_ = 0;
        }
        VariantScope(const VariantScope&) = delete;
        VariantScope& operator=(const VariantScope&) = delete;
        ~VariantScope() {
            auto& b = builder_;
            for (size_t i = 0; i < *b.variant_cursor_; ++i) {
                const auto id = b.variant_slots_[i];
                b.external_.erase(id);
                b.initial_.erase(id);
                b.routes_.erase(id);
            }
            std::erase_if(b.streamed_gate_ids_, [&](const auto& entry) { return !b.routes_.contains(entry.second); });
            b.semantics_.emplace(b.description);
            b.variant_cursor_.reset();
        }
    };

    Id resource(std::string name, uint64_t bytes, Kind kind = Kind::temporary) {
        return allocate(std::move(name), bytes, kind, kind != Kind::state && kind != Kind::weight);
    }

    Id local_constant(std::string name, std::span<const std::byte> bytes) {
        const auto id = allocate(std::move(name), bytes.size(), Kind::weight, true);
        initial_.emplace(id, std::vector<std::byte>(bytes.begin(), bytes.end()));
        return id;
    }

    Id floats(uint64_t count, std::string name = "F32 workspace", Kind kind = Kind::temporary) {
        return resource(std::move(name), checked_mul(count, sizeof(float)), kind);
    }

    /** @brief Publish a computed buffer directly, without an output staging copy. */
    Id export_output(Id id, std::string name) {
        require(id < description.resources.size() && (description.resources[id].kind == Kind::temporary ||
                                                      description.resources[id].kind == Kind::output),
                ErrorCode::invalid_argument,
                "Metal Tensor computed output ownership");
        auto& output = description.resources[id];
        output.kind = Kind::output;
        output.label = std::move(name);
        if (std::ranges::find(description.observables, id) == description.observables.end()) {
            description.observables.push_back(id);
        }
        return id;
    }

    Id weight(const std::string& name, const Tensor& value) {
        auto [it, inserted] = names_.try_emplace(name);
        if (inserted) {
            it->second = resource(name, value.bytes, Kind::weight);
            weights_.emplace(it->second, &value);
        } else {
            const auto& bound = *weights_.at(it->second);
            require(bound.owner == value.owner && bound.offset == value.offset && bound.bytes == value.bytes &&
                        bound.dtype == value.dtype && bound.shape == value.shape,
                    ErrorCode::invalid_argument,
                    "Metal Tensor graph weight identity");
        }
        return it->second;
    }

    /** @brief Bind contiguous affine output rows without copying packed codes or coefficients. */
    Id affine_weight_rows(Id id, uint32_t first, uint32_t count) {
        const auto& t = *weights_.at(id);
        require(t.affine && t.shape.size() == 2 && count && first <= t.shape[1] && count <= t.shape[1] - first &&
                    t.shape[0] <= UINT32_MAX && t.shape[1] <= UINT32_MAX,
                ErrorCode::invalid_argument,
                "Metal affine output row view");
        const auto name =
            description.resources[id].label + ".rows." + std::to_string(first) + "." + std::to_string(count);
        if (const auto found = affine_slices_.find(name); found != affine_slices_.end()) {
            return weight(name, found->second);
        }
        affine_matrix(id, static_cast<uint32_t>(t.shape[1]), static_cast<uint32_t>(t.shape[0]), 1);
        const auto slice = [&](Tensor value) {
            const auto stride = value.bytes / t.shape[1];
            value.offset += uint64_t{first} * stride;
            value.bytes = uint64_t{count} * stride;
            return value;
        };
        auto view = slice(t);
        auto q = std::make_shared<AffineWeight>(*t.affine);
        q->scales = slice(q->scales);
        q->biases = slice(q->biases);
        view.shape[1] = count;
        view.affine = std::move(q);
        return weight(name, affine_slices_.emplace(name, std::move(view)).first->second);
    }

    /** @brief Bind a prefix of a packed Q6 panel, sharing the full panel's mapped storage. */
    [[nodiscard]]
    graph::Binding affine_q6_panel_prefix(Id panel, uint32_t rows, uint32_t columns) const {
        require(rows && rows % 16 == 0 && columns && columns % 64 == 0,
                ErrorCode::invalid_argument,
                "Metal Q6 register panel prefix shape");
        return view(panel, graph::Access::read, 0, uint64_t{rows} * (columns / 64) * 52);
    }

    // The original scalar table is 32 FP32 values. A mixed grid adds three
    // coordinates per logical row and is always a session-owned resource.
    [[nodiscard]]
    bool rotary_table(Id id) const {
        const auto n = size(id);
        return n == 128 || (description.resources.at(id).kind == Kind::state && n > 128 && (n - 128) % 12 == 0);
    }

    Id position_table(MetalMatvec& device, std::string name, std::span<const std::byte> bytes) {
        auto id = resource(std::move(name), bytes.size(), Kind::state);
        external_.emplace(id, tensor_graph_take(device.create_graph_buffer(Kind::state, bytes.size(), bytes)));
        return id;
    }

    Id constant(std::string name, std::span<const std::byte> bytes) {
        const auto id = resource(std::move(name), bytes.size(), Kind::weight);
        initial_.emplace(id, std::vector<std::byte>(bytes.begin(), bytes.end()));
        return id;
    }

    [[nodiscard]]
    graph::Binding view(Id id, graph::Access access, uint64_t offset = 0, uint64_t bytes = 0) const {
        const auto size = description.resources.at(id).bytes;
        require(offset < size && bytes <= size - offset, ErrorCode::bounds, "Metal Tensor graph view");
        return {0, id, offset, bytes ? bytes : size - offset, access};
    }

    [[nodiscard]]
    graph::Binding read(Id id, uint64_t offset = 0, uint64_t bytes = 0) const {
        return view(id, graph::Access::read, offset, bytes);
    }

    [[nodiscard]]
    graph::Binding write(Id id, uint64_t offset = 0, uint64_t bytes = 0) const {
        return view(id, graph::Access::write, offset, bytes);
    }

    [[nodiscard]]
    graph::Binding update(Id id) const {
        return view(id, graph::Access::read_write);
    }

    void kernel(std::string_view function, std::array<uint32_t, 3> groups, uint32_t threads,
                std::initializer_list<graph::Binding> args, std::vector<graph::Constant> constants = {}) {
        kernel(function, groups, threads, std::span(args.begin(), args.size()), std::move(constants));
    }

    void kernel(std::string_view function, std::array<uint32_t, 3> groups, uint32_t threads,
                std::span<const graph::Binding> args, std::vector<graph::Constant> constants = {}) {
        graph::Kernel op;
        op.function = function;
        op.groups = groups;
        op.threads = {threads, 1, 1};
        op.bindings.assign(args.begin(), args.end());
        for (uint32_t slot = 0; slot < op.bindings.size(); ++slot) {
            op.bindings[slot].index = slot;
        }
        op.constants = std::move(constants);
        description.nodes.push_back({std::string(function), std::move(op), {}});
    }

    /** @brief Repeat each row along the feature axis, optionally rounding its values through BF16. */
    Id repeat_row_f32(Id input, uint32_t rows, uint32_t width, uint32_t repeats, bool round_bf16) {
        require(rows && width && repeats && repeats <= UINT32_MAX / width &&
                    size(input) == uint64_t{rows} * width * sizeof(float),
                ErrorCode::invalid_argument,
                "Metal Tensor row repeat shape");
        const uint32_t columns = width * repeats;
        const auto output = floats(uint64_t{rows} * columns);
        kernel(round_bf16 ? "tensor_repeat_row_bf16_rounded_f32" : "tensor_repeat_row_f32",
               {(width - 1) / 128 + 1, repeats, rows},
               128,
               {read(input), write(output)},
               {arg(2, std::array{width, repeats})});
        return output;
    }

    Id broadcast_add_f32(Id input, Id residual, uint32_t rows, uint32_t width, uint32_t streams) {
        require(rows && width && streams && streams <= UINT32_MAX / width &&
                    size(input) == checked_mul(uint64_t{rows} * width, sizeof(float)) &&
                    size(residual) == checked_mul(size(input), streams),
                ErrorCode::invalid_argument,
                "Metal row broadcast shape");
        const auto columns = width * streams;
        const auto output = floats(uint64_t{rows} * columns);
        kernel("tensor_broadcast_add_f32",
               {(columns - 1) / 128 + 1, rows, 1},
               128,
               {read(input), read(residual), write(output)},
               {arg(3, std::array{width, columns})});
        return output;
    }

    Id prefix_fill_bf16_rounded_f32(Id first, Id fill, uint32_t rows, uint32_t width) {
        const bool fp32 = size(fill) == size(first);
        require(rows && width && size(first) == width * sizeof(float) &&
                    (fp32 || size(fill) == width * sizeof(uint16_t)),
                ErrorCode::invalid_argument,
                "Metal prefix fill shape");
        const auto output = floats(uint64_t{rows} * width);
        kernel("tensor_prefix_fill_bf16_rounded_f32",
               {(width - 1) / 128 + 1, rows, 1},
               128,
               {read(first), read(fill), write(output)},
               {arg(3, std::array{width, uint32_t(fp32)})});
        return output;
    }

    /** Write 32-bit rows in logical order, optionally following a GPU-selected prefix. */
    void ring_write_rows(Id input, Id history, Id position, uint32_t rows, uint32_t width, uint32_t capacity,
                         std::optional<Id> count = {}, std::optional<Id> path = {}) {
        require(rows && width && capacity && input != history && size(position) == sizeof(uint32_t) &&
                    size(input) == checked_mul(uint64_t{rows} * width, sizeof(uint32_t)) &&
                    size(history) == checked_mul(uint64_t{capacity} * width, sizeof(uint32_t)) &&
                    (!count || size(*count) == sizeof(uint32_t)) &&
                    (!path || (count && size(*path) == rows * sizeof(uint32_t))),
                ErrorCode::invalid_argument,
                "Metal ring buffer shape");
        const uint32_t mode = path ? 2 : count ? 1 : 0;
        kernel("tensor_ring_write_rows",
               {(width - 1) / 128 + 1, std::min(rows, capacity), 1},
               128,
               {read(input),
                update(history),
                read(position),
                read(count.value_or(position)),
                read(path.value_or(position))},
               {arg(5, std::array{width, capacity, rows, mode})});
    }

    /** Select between two states or take the last accepted row of a packed window. */
    void select_state(Id input, Id choice, Id output, uint32_t rows, std::optional<Id> second = {}) {
        require(rows && size(output) && size(output) % 4 == 0 && size(output) / 4 <= UINT32_MAX &&
                    size(input) == checked_mul(size(output), rows) && size(choice) == 4 &&
                    (!second || (rows == 1 && size(*second) == size(output))),
                ErrorCode::invalid_argument,
                "Metal state selection shape");
        const auto words = static_cast<uint32_t>(size(output) / 4);
        kernel("tensor_select_state",
               {(words - 1) / 128 + 1, 1, 1},
               128,
               {read(input), read(second.value_or(input)), read(choice), write(output)},
               {arg(4, std::array{words, second ? 0u : rows})});
    }

    /** Top 16 (FP32 score, U32 index) pairs per 2048 columns, allowing a gap between vocabulary bands. */
    std::pair<Id, uint32_t>
    top16_shards(Id logits, Id tail, uint32_t rows, uint32_t leading, uint32_t trailing, uint32_t vocabulary) {
        require(rows && leading && leading <= vocabulary && trailing <= vocabulary - leading &&
                    size(logits) >= checked_mul(uint64_t{rows} * leading, sizeof(float)) &&
                    size(tail) >= checked_mul(uint64_t{rows} * trailing, sizeof(float)),
                ErrorCode::invalid_argument,
                "Metal Top-16 score bands");
        const uint32_t shards = (leading + trailing - 1) / 2048 + 1;
        const auto output = resource("Top-16 shard candidates", checked_mul(uint64_t{rows} * shards, 16 * 8));
        kernel("tensor_top16_shard",
               {shards, rows, 1},
               128,
               {read(logits), read(tail), write(output)},
               {arg(3, std::array{leading, trailing, shards, vocabulary - trailing})});
        return {output, shards};
    }

    /** A binary decision saves the initial state. A window saves states after rows 1..rows-1. */
    void restore_prefix(Id state, Id saved, Id count, uint32_t rows) {
        const uint32_t first = rows == 1 ? 0 : 1;
        require(rows && size(state) && size(state) % 4 == 0 && size(state) / 4 <= UINT32_MAX &&
                    size(saved) == checked_mul(rows - first, size(state)) && size(count) == 4 && state != saved,
                ErrorCode::invalid_argument,
                "Metal prefix checkpoint shape");
        const auto words = static_cast<uint32_t>(size(state) / 4);
        const auto groups = std::min(128u, (words - 1) / 128 + 1);
        kernel("tensor_restore_prefix",
               {groups, 1, 1},
               128,
               {update(state), read(saved), read(count)},
               {arg(3, std::array{words, groups * 128, rows, first})});
    }

    /** Two-tap dynamic depthwise convolution, one dynamic coefficient per 16 channels. */
    Id dynamic_conv2(Id input, Id dynamic, Id base, Id residual, uint32_t rows, uint32_t width, bool finish) {
        const auto elements = uint64_t{rows} * width;
        const bool packed = size(dynamic) == elements / 4 * sizeof(uint16_t);
        require(rows && width && width % 16 == 0 && size(base) == width * 4ull * sizeof(uint16_t) &&
                    (packed || size(dynamic) == elements / 4 * sizeof(float)) &&
                    size(input) == checked_mul(elements, finish && packed ? sizeof(uint16_t) : sizeof(float)) &&
                    size(residual) == checked_mul(elements, sizeof(float)),
                ErrorCode::invalid_argument,
                "Metal dynamic convolution shape");
        const auto output = floats(elements);
        const bool vectorized = width >= 512 && aligned(read(base), 8) &&
                                aligned(read(input), finish && packed ? 8 : 16) && aligned(read(residual), 16);
        const auto name = !packed  ? (vectorized ? "tensor_dynamic_conv2_f32x4" : "tensor_dynamic_conv2_f32")
                          : finish ? (vectorized ? "tensor_dynamic_conv2_bf16x4" : "tensor_dynamic_conv2_bf16")
                                   : (vectorized ? "tensor_dynamic_conv2_f32x4_bf16" : "tensor_dynamic_conv2_f32_bf16");
        kernel(name,
               {(width - 1) / (vectorized ? 512 : 128) + 1, rows, 1},
               128,
               {read(input), read(dynamic), read(base), read(residual), write(output)},
               {arg(5, std::array{width, uint32_t(finish)})});
        return output;
    }

    Id conv4_silu_f32(Id input, Id weights, Id history, uint32_t rows, uint32_t width, std::optional<Id> saved = {}) {
        require(rows && width && size(input) == checked_mul(uint64_t{rows} * width, sizeof(float)) &&
                    size(weights) == width * 4ull * sizeof(uint16_t) && size(history) == width * 3ull * sizeof(float) &&
                    (!saved || (*saved != history && size(*saved) == size(history))),
                ErrorCode::invalid_argument,
                "Metal four-tap convolution shape");
        const auto output = floats(uint64_t{rows} * width);
        kernel(saved ? "tensor_conv4_silu_checkpoint_f32" : "tensor_conv4_silu_f32",
               {(width - 1) / 128 + 1, 1, 1},
               128,
               {read(input), read(weights), update(history), write(output), saved ? write(*saved) : read(input)},
               {arg(5, std::array{width, rows})});
        return output;
    }

    void conv4_restore_prefix(Id input, Id prior, Id history, Id count, uint32_t rows, uint32_t width) {
        require(rows && width && size(input) == checked_mul(uint64_t{rows} * width, sizeof(float)) &&
                    size(history) == width * 3ull * sizeof(float) && size(prior) == size(history) && prior != history &&
                    size(count) == sizeof(uint32_t),
                ErrorCode::invalid_argument,
                "Metal four-tap convolution checkpoint shape");
        kernel("tensor_conv4_restore_prefix",
               {(width - 1) / 128 + 1, 1, 1},
               128,
               {read(input), read(prior), update(history), read(count)},
               {arg(4, std::array{width, rows})});
    }

    Id l2_heads_f32(Id input, uint32_t rows, uint32_t stride, uint32_t heads, uint32_t width) {
        require(rows && heads && width && heads <= stride / width &&
                    size(input) == checked_mul(uint64_t{rows} * stride, sizeof(float)),
                ErrorCode::invalid_argument,
                "Metal L2 head shape");
        const auto output = floats(uint64_t{rows} * heads * width);
        kernel("tensor_l2_heads_f32",
               {heads, rows, 1},
               32,
               {read(input), write(output)},
               {arg(2, std::array{stride, heads * width, width, 0u})});
        return output;
    }

    /** Consume FP32 projections, or fuse both BF16 matrix projections when input is supplied. */
    void gdn_gates_f32(Id alpha, Id beta, Id bias, Id decay, Id gates, graph::Binding status, uint32_t rows,
                       uint32_t heads, std::optional<Id> input = {}) {
        require(rows && heads && size(bias) == heads * sizeof(uint16_t) && size(decay) == size(bias) &&
                    size(gates) == checked_mul(uint64_t{rows} * heads, 2 * sizeof(float)) &&
                    size(alpha) == size(beta) && status.bytes == 4,
                ErrorCode::invalid_argument,
                "Metal FP32 GDN gates shape");
        if (input) {
            const auto width = size(*input) / rows / sizeof(float);
            require(width && width <= UINT32_MAX && width % 64 == 0 && size(*input) == width * rows * sizeof(float) &&
                        size(alpha) == checked_mul(width * heads, sizeof(uint16_t)),
                    ErrorCode::invalid_argument,
                    "Metal GDN gate matrix shape");
            kernel("tensor_gdn_project_gates_f32",
                   {(heads - 1) / 4 + 1, rows, 1},
                   128,
                   {read(alpha), read(beta), read(*input), read(bias), read(decay), write(gates), status},
                   {arg(7, std::array{uint32_t(width), heads})});
        } else {
            require(size(alpha) == size(gates) / 2, ErrorCode::invalid_argument, "Metal projected GDN gate shape");
            kernel("tensor_gdn_finish_gates_f32",
                   {(heads - 1) / 32 + 1, rows, 1},
                   32,
                   {read(alpha), read(beta), read(bias), read(decay), write(gates), status},
                   {arg(6, heads)});
        }
    }

    Id stream_inject_norm_f32(Id residual, Id branch, Id gate, Id gain, graph::Binding status, uint32_t rows,
                              uint32_t streams, uint32_t width) {
        require(rows && streams && width && streams <= UINT32_MAX / width &&
                    size(branch) == checked_mul(uint64_t{rows} * width, sizeof(float)) &&
                    size(residual) == checked_mul(size(branch), streams) &&
                    size(gate) == uint64_t{rows} * streams * 4 && size(gain) == uint64_t{streams} * width * 2 &&
                    status.bytes == 4,
                ErrorCode::invalid_argument,
                "Metal stream injection shape");
        const auto output = floats(size(residual) / sizeof(float));
        kernel("tensor_stream_inject_norm_f32",
               {streams, rows, 1},
               32,
               {update(residual), read(branch), read(gate), read(gain), write(output), status},
               {arg(6, std::array{streams, width})});
        return output;
    }

    void moe_stream_residual_f32(Id experts, Id weights, Id shared, Id gate, Id injection, Id residual,
                                 graph::Binding status, uint32_t width, uint32_t slots, uint32_t streams) {
        require(width && slots && streams && slots <= UINT32_MAX / width && size(shared) == width * sizeof(float) &&
                    size(experts) == size(shared) * slots && size(weights) == slots * sizeof(float) &&
                    size(gate) == sizeof(float) && size(injection) == streams * sizeof(float) &&
                    size(residual) == checked_mul(size(shared), streams) && status.bytes == 4,
                ErrorCode::invalid_argument,
                "Metal expert stream residual shape");
        kernel("tensor_moe_stream_residual_f32",
               {(width - 1) / 128 + 1, 1, 1},
               128,
               {read(experts), read(weights), read(shared), read(gate), read(injection), update(residual), status},
               {arg(7, std::array{width, slots, streams, 0u})});
    }

    template <class T>
    static graph::Constant arg(uint32_t slot, const T& value) {
        const auto bytes = std::as_bytes(std::span(&value, 1));
        return {slot, {bytes.begin(), bytes.end()}};
    }

    void copy(Id src, Id dst, uint64_t bytes, uint64_t src_offset = 0, uint64_t dst_offset = 0) {
        description.nodes.push_back({"Metal Tensor copy", graph::Copy{src, dst, src_offset, dst_offset, bytes}, {}});
    }

    void zero(Id id) {
        description.nodes.push_back(
            {"Metal Tensor zero", graph::Fill{id, 0, description.resources.at(id).bytes, 0}, {}});
    }

    [[nodiscard]]
    bool is_affine(Id weights) const {
        return static_cast<bool>(weights_.at(weights)->affine);
    }

    /** @brief BF16 weight and activation panels with FP32 split-K accumulation. */
    Id bf16_matmul_split_k(Id weights, Id input, graph::Binding status, uint32_t rows, uint32_t columns,
                           uint32_t tokens, uint32_t partitions) {
        const auto& weight = *weights_.at(weights);
        const uint64_t elements = uint64_t{tokens} * rows;
        require(weight.dtype == DType::bf16 && !weight.affine && weight.shape == std::vector<uint64_t>{columns, rows} &&
                    rows && rows % 32 == 0 && columns && partitions && columns % partitions == 0 &&
                    columns / partitions % 32 == 0 && tokens && elements <= UINT32_MAX &&
                    size(input) == uint64_t{tokens} * columns * 4 && aligned(read(input), 16) && status.bytes == 4,
                ErrorCode::invalid_argument,
                "Metal BF16 split-K matrix layout");
        const auto partial = floats(elements * partitions, "Dense split-K FP32 partials");
        const auto output = floats(elements);
        kernel("tensor_matmul_bf16_split_k",
               {rows / 32, (tokens - 1) / 32 + 1, partitions},
               128,
               {read(weights), read(input), write(partial), status},
               {arg(4, std::array{rows, columns, 64u, tokens, 1u, partitions, 0u, 0u, 0u, 0u})});
        const auto count = static_cast<uint32_t>(elements);
        kernel("tensor_affine_splitk_sum_bf16",
               {(count - 1) / 128 + 1, 1, 1},
               128,
               {read(partial), write(output), status},
               {arg(3, std::array{count, partitions, 0u})});
        return output;
    }

    /** @brief Pack equally sized 32-bit rows into one contiguous matrix. */
    Id pack_rows(std::span<const Id> rows, uint32_t columns) {
        const auto matrix = floats(checked_mul(rows.size(), columns), "Packed tensor rows");
        transfer_rows(matrix, rows, columns, true);
        return matrix;
    }

    void unpack_rows(Id matrix, std::span<const Id> rows, uint32_t columns) {
        transfer_rows(matrix, rows, columns, false);
    }

    /** @brief Write the original BF16 rounding directly into a consumer's buffer. */
    void pack_affine_bf16(graph::Binding input, Id packed) {
        const auto vectors = input.bytes / 16;
        require(vectors && vectors <= UINT32_MAX && input.bytes % 16 == 0 && aligned(input, 16) &&
                    packed < description.resources.size() &&
                    (description.resources[packed].kind == Kind::temporary ||
                     description.resources[packed].kind == Kind::output ||
                     description.resources[packed].kind == Kind::state) &&
                    size(packed) == input.bytes / 2,
                ErrorCode::invalid_argument,
                "Metal affine BF16 input pack layout");
        kernel("tensor_affine_pack_bf16",
               {static_cast<uint32_t>((vectors - 1) / 128 + 1), 1, 1},
               128,
               {input, write(packed)},
               {arg(2, static_cast<uint32_t>(vectors))});
    }

    /** @brief Materialize BF16 activations once for multiple affine matrix consumers. */
    Id pack_affine_bf16(graph::Binding input) {
        require(input.bytes && input.bytes / 16 <= UINT32_MAX && input.bytes % 16 == 0 && aligned(input, 16),
                ErrorCode::invalid_argument,
                "Metal affine BF16 input pack layout");
        const auto packed = resource("Packed affine BF16 activations", input.bytes / 2);
        pack_affine_bf16(input, packed);
        return packed;
    }

    /** @brief Gather 128-wide affine G32 rows packed as codes, BF16 scales and BF16 biases. */
    Id gather_affine_g32_bf16(Id rows, Id indices, Id scale, uint32_t count, uint32_t bits) {
        require((bits == 4 || bits == 8) && count && size(rows) % (16 * bits + 16) == 0 &&
                    size(indices) == uint64_t{count} * 4 && size(scale) == 4,
                ErrorCode::invalid_argument,
                "Metal affine row gather layout");
        const auto output = resource("Gathered BF16 affine input", uint64_t{count} * 128 * 2);
        kernel("tensor_affine_gather_g32_bf16",
               {count, 1, 1},
               32,
               {read(rows), read(indices), read(scale), write(output)},
               {arg(4, bits)});
        return output;
    }

    /** @brief Decode affine embedding rows selected on the device, preserving FP32 values. */
    Id gather_affine_rows_f32(Id weights, Id indices, graph::Binding status, uint32_t rows, uint32_t columns,
                              uint32_t count) {
        require(count && size(indices) == uint64_t{count} * sizeof(uint32_t) && status.bytes == sizeof(uint32_t),
                ErrorCode::invalid_argument,
                "Metal affine embedding indices");
        const auto affine = affine_matrix(weights, rows, columns, 1);
        const auto output = floats(uint64_t{count} * columns);
        kernel("tensor_gather_affine_rows_f32",
               {(columns - 1) / 128 + 1, count, 1},
               128,
               {read(weights), read(affine.scale), read(affine.bias), read(indices), write(output), status},
               {arg(6, std::array{rows, columns, affine.group_size, affine.bits}), arg(7, affine.format)});
        return output;
    }

    /** @brief Gather logical affine rows from equally sized BF16-coefficient shards. */
    Id gather_sharded_affine_f32(std::span<const Id> sources, Id shards, Id indices, graph::Binding status,
                                 uint32_t shard_rows, uint32_t columns, uint32_t group, uint32_t bits, uint32_t count,
                                 float scale) {
        const auto shards_bytes = size(shards);
        require(!sources.empty() && shard_rows && columns && group && columns % group == 0 &&
                    (bits == 4 || bits == 8) && count && size(indices) == uint64_t{count} * sizeof(uint32_t) &&
                    status.bytes == sizeof(uint32_t) && shards_bytes % 32 == 0 && shards_bytes / 32 <= UINT32_MAX,
                ErrorCode::invalid_argument,
                "Metal sharded affine embedding shape");
        const auto output = floats(uint64_t{count} * columns);
        for (uint32_t source = 0; source < sources.size(); ++source) {
            kernel("tensor_gather_sharded_affine_f32",
                   {(columns - 1) / 128 + 1, count, 1},
                   128,
                   {read(sources[source]), read(shards), read(indices), write(output), status},
                   {arg(5, std::array{shard_rows, columns, group, bits}),
                    arg(6, std::array{source, static_cast<uint32_t>(shards_bytes / 32)}),
                    arg(7, scale)});
        }
        return output;
    }

    void stage_affine_repack_sources(bool enabled) {
        stage_repack_sources_ = enabled;
    }

    void configure_affine_tiles(uint32_t gpu_cores, bool wide_prefill, bool register_mma) {
        affine_cores_ = gpu_cores;
        affine_m128_ = wide_prefill;
        affine_register_ = register_mma;
    }

    [[nodiscard]]
    bool supports_affine_q8_panel(Id weights) const {
        const auto& tensor = *weights_.at(weights);
        return tensor.affine && tensor.affine->bits == 8 && tensor.affine->group_size == 64 &&
               tensor.affine->scales.dtype == DType::bf16 && tensor.shape.size() == 2 && tensor.shape[0] % 64 == 0 &&
               tensor.shape[1] % 32 == 0;
    }

    /**
     * @brief Whether a wide affine projection uses a pre-rounded BF16 input panel.
     */
    [[nodiscard]]
    bool supports_affine_q8_wide_bf16(Id weights, uint32_t tokens) const {
        return tokens >= 512 && supports_affine_q8_panel(weights) && weights_.at(weights)->shape[1] >= 2048 &&
               weights_.at(weights)->shape[1] % 64 == 0;
    }

    [[nodiscard]]
    bool affine_prefill_m128(uint32_t rows, uint32_t tokens) const {
        return affine_m128_ && rows % 64 == 0 && tokens >= 512 &&
               uint64_t{rows / 64} * ((tokens - 1) / 128 + 1) >= std::max(8u, affine_cores_);
    }

    [[nodiscard]]
    bool supports_affine_register_tile(Id weights, uint32_t rows, uint32_t columns, uint32_t tokens,
                                       bool prefer_register = false) const {
        const auto& q = weights_.at(weights)->affine;
        return (affine_register_ || prefer_register) && q &&
               (q->bits == 4 || q->bits == 8 || (q->bits == 6 && q->group_size == 64 && tokens <= 8)) && tokens >= 2 &&
               tokens <= 16 && rows >= 32 && columns >= 256 && uint64_t{tokens} * rows <= UINT32_MAX;
    }

    void affine_prefill_q8_m128(Id weights, const AffineMatrix& affine, Id packed, graph::Binding output,
                                graph::Binding status, uint32_t rows, uint32_t columns, uint32_t tokens, bool silu) {
        kernel("tensor_affine_q8_prefill_m128",
               {rows / 64, (tokens - 1) / 128 + 1, 1},
               128,
               {read(weights), read(affine.scale), read(affine.bias), read(packed), output, status},
               {arg(6, std::array{rows, columns, tokens, static_cast<uint32_t>(silu)})});
    }

    /** @brief Project a packed BF16 panel, keeping intermediate results in BF16 where requested. */
    Id affine_q8_panel(Id weights, Id packed, graph::Binding status, uint32_t rows, uint32_t columns, uint32_t tokens,
                       bool scaled_silu, bool compact, DType silu_math = DType::f32, uint32_t partitions = 1) {
        const uint32_t tile = compact ? 32u : 64u;
        const uint64_t elements = uint64_t{tokens} * rows;
        require(supports_affine_q8_panel(weights) && tokens && rows && rows % tile == 0 && partitions &&
                    size(packed) == uint64_t{tokens} * columns * 2 && aligned(read(packed), 8) && status.bytes == 4 &&
                    (silu_math == DType::f32 || (silu_math == DType::bf16 && scaled_silu && compact)) &&
                    (partitions == 1 || (compact && elements <= UINT32_MAX && columns % partitions == 0 &&
                                         columns / partitions % 64 == 0 && columns / partitions >= 64)),
                ErrorCode::invalid_argument,
                "Metal affine Q8 panel layout");
        const auto affine = affine_matrix(weights, rows, columns, 1);
        const auto output = resource("Affine Q8 panel output", elements * (compact ? 2u : 4u));
        if (!compact && partitions == 1 && affine_prefill_m128(rows, tokens)) {
            affine_prefill_q8_m128(weights, affine, packed, write(output), status, rows, columns, tokens, scaled_silu);
            return output;
        }
        const uint32_t activation = silu_math == DType::bf16 ? 2u : static_cast<uint32_t>(scaled_silu);
        const auto params =
            std::array{rows, columns, affine.group_size, tokens, 1u, partitions, 0u, affine.format, 0u, activation};
        const auto groups = std::array{rows / tile, (tokens - 1) / tile + 1, partitions};
        if (partitions > 1) {
            const auto partial = floats(elements * partitions, "Split-K FP32 affine partials");
            kernel("tensor_affine_matmul_mma_bf16_q8_splitk",
                   groups,
                   128,
                   {read(weights), read(affine.scale), read(affine.bias), read(packed), write(partial), status},
                   {arg(6, params)});
            kernel("tensor_affine_splitk_sum_bf16_compact",
                   {static_cast<uint32_t>((elements - 1) / 128 + 1), 1, 1},
                   128,
                   {read(partial), write(output), status},
                   {arg(3, std::array{static_cast<uint32_t>(elements), partitions, activation})});
        } else {
            kernel(compact ? "tensor_affine_matmul_mma_bf16_q8_compact" : "tensor_affine_matmul_mma_bf16_q8_m64",
                   groups,
                   128,
                   {read(weights), read(affine.scale), read(affine.bias), read(packed), write(output), status},
                   {arg(6, params)});
        }
        return output;
    }

    /** @brief Group-64 affine projection with FP16 dequantization and optional scaled SiLU. */
    Id affine_q8_fp16_weights(Id weights, Id packed, graph::Binding status, uint32_t rows, uint32_t columns,
                              uint32_t tokens, bool scaled_silu) {
        const bool narrow = rows % 64 != 0;
        const uint32_t tile = scaled_silu || narrow ? 32 : 64;
        require(supports_affine_q8_panel(weights) && rows && rows % tile == 0 && tokens &&
                    size(packed) == uint64_t{tokens} * columns * sizeof(uint16_t) && aligned(read(packed), 8) &&
                    status.bytes == sizeof(uint32_t),
                ErrorCode::invalid_argument,
                "Metal affine Q8 FP16 weights panel layout");
        const auto affine = affine_matrix(weights, rows, columns, 1);
        const auto output =
            resource("Affine Q8 FP16 weight panel output", uint64_t{tokens} * rows * (scaled_silu ? 2 : 4));
        kernel(scaled_silu ? "tensor_affine_q8_fp16_weights_silu"
               : narrow    ? "tensor_affine_q8_fp16_weights_n32"
                           : "tensor_affine_q8_fp16_weights",
               {rows / tile, (tokens - 1) / 128 + 1, 1},
               128,
               {read(weights), read(affine.scale), read(affine.bias), read(packed), write(output), status},
               {arg(6, std::array{rows, columns, tokens})});
        return output;
    }

    Id affine_q8_fp16_weights_short(Id weights, Id input, graph::Binding status, uint32_t rows, uint32_t columns,
                                    uint32_t tokens, bool scaled_silu = false) {
        require(supports_affine_q8_panel(weights) && rows && tokens && tokens <= 16 && status.bytes == 4 &&
                    size(input) == uint64_t{tokens} * columns * sizeof(uint16_t),
                ErrorCode::unsupported,
                "Metal short affine Q8 FP16 weight projection");
        const auto affine = affine_matrix(weights, rows, columns, 1);
        const auto output = floats(uint64_t{tokens} * rows);
        // Safetensors may place Q8 codes at any byte offset. Use packed loads
        // in the parallel kernel for unaligned weights instead of serializing K.
        const bool parallel = columns <= 8192;
        // The long-K variant assigns more lanes to each output column. Its
        // partial sums also fit in a smaller threadgroup allocation.
        const uint32_t tile = parallel ? (columns > 4096 ? 2 : 8) : 128;
        const auto kernel_name = parallel ? std::format("tensor_affine_q8_fp16_ordered_groups_{}{}",
                                                        columns <= 256    ? 8
                                                        : columns <= 2048 ? 64
                                                        : columns <= 4096 ? 128
                                                                          : 256,
                                                        aligned(read(weights), 4) ? "" : "_unaligned")
                                          : "tensor_affine_q8_fp16_weights_short";
        kernel(kernel_name,
               {(rows - 1) / tile + 1, (tokens - 1) / 4 + 1, 1},
               128,
               {read(weights), read(affine.scale), read(affine.bias), read(input), write(output), status},
               {arg(6, std::array{rows, columns, tokens, static_cast<uint32_t>(scaled_silu)})});
        return output;
    }

    Id affine_q6_fp16_head(Id weights, Id input, graph::Binding status, uint32_t rows, uint32_t columns,
                           uint32_t tokens) {
        const auto affine = affine_matrix(weights, rows, columns, 1);
        require(affine.bits == 6 && affine.group_size == 64 && affine.format == 0 && tokens && tokens <= 9 &&
                    status.bytes == 4 && size(input) == uint64_t{tokens} * columns * sizeof(uint16_t),
                ErrorCode::unsupported,
                "Metal short affine Q6 G64 FP16 vocabulary projection");
        const auto output = floats(uint64_t{tokens} * rows);
        kernel("tensor_affine_q6_fp16_weights_short",
               {(rows - 1) / 128 + 1, (tokens - 1) / 4 + 1, 1},
               128,
               {read(weights), read(affine.scale), read(affine.bias), read(input), write(output), status},
               {arg(6, std::array{rows, columns, tokens, 0u})});
        return output;
    }

    Id affine_fp16_vocab_head(Id weights, Id input, graph::Binding status, uint32_t rows, uint32_t columns,
                              uint32_t tokens) {
        return supports_affine_q8_panel(weights)
                   ? affine_q8_fp16_weights_short(weights, input, status, rows, columns, tokens)
                   : affine_q6_fp16_head(weights, input, status, rows, columns, tokens);
    }

    /** @brief Dense affine projection with F32 IO and an explicitly selected accumulation path. */
    void affine_matmul(Id weights, graph::Binding input, graph::Binding output, graph::Binding status, uint32_t rows,
                       uint32_t columns, uint32_t tokens, bool scaled_silu = false,
                       AffineMath math = AffineMath::fp32_ordered, std::optional<Id> packed_bf16 = {},
                       bool prefer_register = false, uint32_t register_partition_rows = 0,
                       bool round_register_output = false, std::optional<Id> q4_register_panel = {},
                       std::optional<graph::Binding> q6_register_panel = {}) {
        require(tokens && input.bytes == checked_mul(uint64_t{tokens} * columns, sizeof(float)) &&
                    output.bytes == checked_mul(uint64_t{tokens} * rows, sizeof(float)) && aligned(input, 16) &&
                    aligned(output, 4) && status.bytes == sizeof(uint32_t),
                ErrorCode::invalid_argument,
                "Metal affine batch activation shape");
        const auto affine = affine_matrix(weights, rows, columns, 1);
        auto params = std::array{rows,
                                 columns,
                                 affine.group_size,
                                 tokens,
                                 1u,
                                 1u,
                                 0u,
                                 affine.format,
                                 0u,
                                 static_cast<uint32_t>(scaled_silu)};
        const bool mma = math == AffineMath::bf16_simd_mma || math == AffineMath::bf16_consume;
        const bool registers = math == AffineMath::bf16_simd_mma && !scaled_silu &&
                               supports_affine_register_tile(weights, rows, columns, tokens, prefer_register);
        require(!round_register_output || registers,
                ErrorCode::invalid_argument,
                "Metal affine BF16-rounded output requires the register tile");
        require(!q4_register_panel ||
                    (registers && tokens <= 8 && affine.bits == 4 && affine.group_size == 64 && affine.format == 0 &&
                     rows % 16 == 0 && aligned(output, 8) && aligned(read(*q4_register_panel), 8) &&
                     size(*q4_register_panel) == uint64_t{rows} * (columns / 64) * 9 * sizeof(uint32_t)),
                ErrorCode::invalid_argument,
                "Metal packed Q4 G64 register projection");
        if (registers) {
            const auto cores = std::max(affine_cores_, 8u);
            // Keep the original split-K boundaries when concatenating equal projections.
            const uint32_t partition_rows = register_partition_rows ? register_partition_rows : rows;
            require(rows % partition_rows == 0, ErrorCode::invalid_argument, "Metal affine component rows");
            const uint32_t row_tiles = partition_rows >= 16 * cores ? 4 : 2;
            const uint32_t m = (tokens - 1) / 8 + 1;
            const uint32_t partition_tiles = (partition_rows - 1) / (8 * row_tiles) + 1;
            const uint32_t k_groups = columns / affine.group_size;
            uint32_t parts = 1;
            while (parts < 8 && uint64_t{m} * partition_tiles * parts < uint64_t{cores} * 3 &&
                   k_groups % (2 * parts) == 0 && k_groups / (2 * parts) >= 4) {
                parts *= 2;
            }
            params[5] = parts;
            const auto elements = rows * tokens;
            const bool local_split = q4_register_panel && parts > 1 && parts <= row_tiles;
            const bool merge = parts > 1 && !local_split;
            const auto partial = merge ? write(floats(uint64_t{elements} * parts, "Affine FP32 split-K")) : output;
            const uint32_t output_tiles = local_split ? row_tiles / parts : row_tiles;
            const std::array config{output_tiles, static_cast<uint32_t>(round_register_output && !merge)};
            const bool wide_q6 = affine.bits == 6 && affine.format == 0 && rows % 16 == 0 &&
                                 rows >= uint64_t{cores} * 256 && aligned(output, 8) && aligned(read(weights), 2) &&
                                 aligned(read(affine.scale), 2) && aligned(read(affine.bias), 2);
            require(!q6_register_panel || (wide_q6 && packed_bf16 && !q4_register_panel &&
                                           q6_register_panel->bytes == uint64_t{rows} * (columns / 64) * 52 &&
                                           aligned(*q6_register_panel, 8)),
                    ErrorCode::invalid_argument,
                    "Metal packed Q6 G64 register projection");
            if (q4_register_panel) {
                kernel(local_split ? "tensor_affine_register_q4_g64_local" : "tensor_affine_register_q4_g64_packed",
                       {(rows - 1) / (16 * output_tiles) + 1, m, local_split ? 1u : parts},
                       row_tiles * 32,
                       {read(*q4_register_panel), input, partial, status},
                       {arg(4, params), arg(5, config)});
            } else {
                const uint32_t tile = wide_q6 ? 16 : 8;
                const auto grid = std::array{(rows - 1) / (tile * row_tiles) + 1, m, parts};
                if (wide_q6) {
                    const auto packed = packed_bf16 ? read(*packed_bf16) : input;
                    require(!packed_bf16 || (packed.bytes == input.bytes / 2 && aligned(packed, 4)),
                            ErrorCode::invalid_argument,
                            "Metal wide Q6 BF16 input layout");
                    if (q6_register_panel) {
                        kernel("tensor_affine_register_q6_wide_panel",
                               grid,
                               row_tiles * 32,
                               {*q6_register_panel, packed, partial, status},
                               {arg(4, params), arg(5, config)});
                    } else {
                        kernel(packed_bf16 ? "tensor_affine_register_q6_wide_bf16" : "tensor_affine_register_q6_wide",
                               grid,
                               row_tiles * 32,
                               {read(weights), read(affine.scale), read(affine.bias), packed, partial, status},
                               {arg(6, params), arg(7, config)});
                    }
                } else {
                    kernel("tensor_affine_register_q" + std::to_string(affine.bits),
                           grid,
                           row_tiles * 32,
                           {read(weights), read(affine.scale), read(affine.bias), input, partial, status},
                           {arg(6, params), arg(7, config)});
                }
            }
            if (merge) {
                auto summed = partial;
                summed.access = graph::Access::read;
                kernel("tensor_affine_register_merge",
                       {(elements - 1) / 128 + 1, 1, 1},
                       128,
                       {summed, output, status},
                       {arg(3, std::array{elements, parts, static_cast<uint32_t>(round_register_output)})});
            }
            return;
        }
        const uint32_t tile_tokens = mma ? 32 : 8;
        const bool aligned_bf16 = mma && tokens >= 512 && rows % 32 == 0 && affine.format == 0 &&
                                  affine.group_size == 64 && aligned(output, 8);
        const bool wide_q8 = aligned_bf16 && affine.bits == 8 && rows >= 2048 && rows % 64 == 0;
        const bool m128 = aligned_bf16 && affine.bits == 8 && affine_prefill_m128(rows, tokens);
        const bool narrow_q8 = !mma && affine.bits == 8 && tokens <= 4 && columns >= 4096 && rows <= 256;
        const uint32_t tile_rows = wide_q8 ? 64 : mma ? 32 : narrow_q8 ? 4 : affine.bits == 8 || tokens <= 4 ? 16 : 8;
        const auto token_tiles = (tokens - 1) / tile_tokens + 1;
        uint32_t partitions = 1;
        if (aligned_bf16 && affine.bits == 8 && rows == 32 && columns >= 1024) {
            while (uint64_t{partitions} * token_tiles < 512 && columns % (partitions * 128) == 0) {
                partitions *= 2;
            }
        }
        if (m128 || wide_q8 || partitions > 1) {
            const auto packed = packed_bf16 ? *packed_bf16 : pack_affine_bf16(input);
            require(size(packed) == input.bytes / 2 && aligned(read(packed), 8),
                    ErrorCode::invalid_argument,
                    "Metal affine BF16 packed shape");
            if (m128) {
                affine_prefill_q8_m128(weights, affine, packed, output, status, rows, columns, tokens, scaled_silu);
            } else if (partitions > 1) {
                const auto elements = uint64_t{tokens} * rows;
                const auto partial = floats(elements * partitions, "Split-K FP32 affine partials");
                params[5] = partitions;
                kernel("tensor_affine_matmul_mma_bf16_q8_splitk",
                       {1, token_tiles, partitions},
                       128,
                       {read(weights), read(affine.scale), read(affine.bias), read(packed), write(partial), status},
                       {arg(6, params)});
                kernel(
                    "tensor_affine_splitk_sum_bf16",
                    {static_cast<uint32_t>((elements - 1) / 128 + 1), 1, 1},
                    128,
                    {read(partial), output, status},
                    {arg(3,
                         std::array{static_cast<uint32_t>(elements), partitions, static_cast<uint32_t>(scaled_silu)})});
            } else {
                kernel("tensor_affine_matmul_mma_bf16_q8_m64",
                       {rows / 64, (tokens - 1) / 64 + 1, 1},
                       128,
                       {read(weights), read(affine.scale), read(affine.bias), read(packed), output, status},
                       {arg(6, params)});
            }
            return;
        }
        const std::string_view name = aligned_bf16 ? "tensor_affine_matmul_mma_bf16_q"
                                      : mma        ? "tensor_affine_matmul_mma_q"
                                                   : "tensor_affine_matmul_q";
        kernel(std::string(name) + std::to_string(affine.bits) + (narrow_q8 ? "_narrow" : ""),
               {(rows - 1) / tile_rows + 1, token_tiles, 1},
               128,
               {read(weights), read(affine.scale), read(affine.bias), input, output, status},
               {arg(6, params)});
    }

    /** @brief Project a short FP32 panel through a full Q6 affine vocabulary head. */
    Id short_q6_head(Id weights, Id input, graph::Binding status, uint32_t rows, uint32_t columns, uint32_t tokens) {
        const auto output = floats(uint64_t{rows} * tokens);
        const auto affine = affine_matrix(weights, rows, columns, 1);
        if (affine.bits == 6 && affine.format == 0 && affine.group_size == 64 && columns == 2048 && tokens >= 2 &&
            tokens <= 8) {
            require(size(input) == uint64_t{tokens} * columns * sizeof(float) && aligned(read(input), 16) &&
                        status.bytes == sizeof(uint32_t),
                    ErrorCode::invalid_argument,
                    "Metal short Q6 input layout");
            const uint32_t tile_rows = tokens <= 4 ? 16 : 8;
            const std::array p{rows, columns, affine.group_size, tokens, 1u, 1u, 0u, affine.format, 0u, 0u};
            const bool aligned_four = tokens == 4 && aligned(read(weights), 2) && aligned(read(affine.scale), 2) &&
                                      aligned(read(affine.bias), 2);
            kernel(aligned_four ? "tensor_affine_q6_ordered_four_aligned" : "tensor_affine_short_q6_ordered",
                   {(rows - 1) / tile_rows + 1, 1, 1},
                   128,
                   {read(weights), read(affine.scale), read(affine.bias), read(input), write(output), status},
                   {arg(6, p)});
        } else {
            affine_matmul(weights, read(input), write(output), status, rows, columns, tokens);
        }
        return output;
    }

    struct ExpertGroups {
        Id indices, tiles;
        uint32_t tokens, slots, experts, tile_limit;
        AffineMath math;
        uint32_t tile_width;
        std::optional<Id> inverse;
        bool specialized_tiles = false;
        std::optional<Id> grid{};
        uint32_t grid_columns = 0;

        [[nodiscard]]
        bool uses_staged_q4_tiles() const noexcept {
            return specialized_tiles && (tile_width == 16 || tile_width == 32);
        }
    };

    static uint32_t affine_expert_tile_rows(uint32_t tokens, uint32_t slots, uint32_t experts, uint32_t hardware_max) {
        require(experts && (hardware_max == 32 || hardware_max == 64),
                ErrorCode::invalid_argument,
                "Metal affine expert tile policy");
        const auto routes = uint64_t{tokens} * slots;
        return std::min(hardware_max,
                        routes > uint64_t{48} * experts   ? 64u
                        : routes > uint64_t{16} * experts ? 32u
                        : routes > uint64_t{8} * experts  ? 16u
                                                          : 8u);
    }

    /** @brief Group a whole batch of routes by expert. The same table serves gate, up and down. */
    ExpertGroups group_expert_routes(Id ids, uint32_t tokens, uint32_t slots, uint32_t experts, graph::Binding status,
                                     AffineMath math = AffineMath::fp32_ordered, bool sorted_bf16 = false,
                                     uint32_t sorted_tile_rows = 0, uint32_t grid_columns = 0) {
        const auto routes = uint64_t{tokens} * slots;
        const bool mma = math == AffineMath::bf16_simd_mma;
        const uint32_t tile_width = sorted_tile_rows ? sorted_tile_rows : sorted_bf16 ? 32 : mma ? 16 : 4;
        // The inverse scatter does not hold per-thread route ranks and can
        // group all eight routes of a 2048-row prefill in one dispatch.
        const auto max_routes = sorted_bf16 ? 16384u : mma ? 8192u : 1024u;
        require(routes && routes <= max_routes && experts && experts <= 256 && size(ids) == routes * sizeof(uint32_t) &&
                    status.bytes == sizeof(uint32_t) && (!sorted_bf16 || mma) &&
                    (sorted_tile_rows == 0 ||
                     (sorted_bf16 && (tile_width == 8 || tile_width == 16 || tile_width == 32 || tile_width == 64))),
                ErrorCode::invalid_argument,
                "Metal Tensor expert route shape");
        const auto route_count = static_cast<uint32_t>(routes);
        const auto tile_limit = std::min(route_count, (route_count + (tile_width - 1) * experts) / tile_width);
        const auto indices = resource("Expert group route indices", routes * sizeof(uint32_t));
        require(!grid_columns || (sorted_bf16 && (tile_width == 8 || tile_width == 32)),
                ErrorCode::invalid_argument,
                "Metal expert grid tile width");
        const auto bound = tile_limit + (tokens - 1) / tile_width + 1;
        const auto tiles =
            resource("Expert group tiles",
                     grid_columns ? uint64_t{bound} * sizeof(MoeTileDescriptor) : uint64_t{tile_limit + 1} * 16);
        const auto shape = std::array{route_count, experts, tile_width, grid_columns ? tokens : 0u};
        std::optional<Id> inverse, grid;
        if (sorted_bf16) {
            inverse = resource("Inverse expert route indices", routes * sizeof(uint32_t));
            if (grid_columns) {
                grid = resource("Expert grid dimensions", sizeof(MoeTileCount));
            }
            kernel(grid ? "tensor_group_expert_routes_grid" : "tensor_group_expert_routes_inverse",
                   {1, 1, 1},
                   256,
                   {read(ids), write(indices), write(tiles), status, write(*inverse), grid ? write(*grid) : read(ids)},
                   {arg(6, shape), arg(7, grid_columns)});
        } else if (!mma && route_count <= 32) {
            kernel("tensor_group_small_expert_routes",
                   {1, 1, 1},
                   32,
                   {read(ids), write(indices), write(tiles), status},
                   {arg(4, shape)});
        } else {
            kernel("tensor_group_expert_routes",
                   {1, 1, 1},
                   256,
                   {read(ids), write(indices), write(tiles), status},
                   {arg(4, shape)});
        }
        return {indices,
                tiles,
                tokens,
                slots,
                experts,
                tile_limit,
                math,
                tile_width,
                inverse,
                sorted_tile_rows != 0,
                grid,
                grid_columns};
    }

    /** @brief Project an expert group, writing each result back to its original route slot. */
    void affine_grouped_matmul(Id weights, Id input, Id output, const ExpertGroups& groups, graph::Binding status,
                               uint32_t rows, uint32_t columns, bool per_slot_input) {
        const auto routes = uint64_t{groups.tokens} * groups.slots;
        const auto input_rows = per_slot_input ? routes : groups.tokens;
        require(size(input) == checked_mul(input_rows * columns, sizeof(float)) &&
                    size(output) == checked_mul(routes * rows, sizeof(float)) && aligned(read(input), 16) &&
                    status.bytes == sizeof(uint32_t) &&
                    groups.tile_width == (groups.math == AffineMath::bf16_simd_mma ? 16u : 4u),
                ErrorCode::invalid_argument,
                "Metal affine grouped activation shape");
        const auto affine = affine_matrix(weights, rows, columns, groups.experts);
        const auto params = std::array{rows,
                                       columns,
                                       affine.group_size,
                                       groups.tokens,
                                       groups.slots,
                                       groups.experts,
                                       static_cast<uint32_t>(per_slot_input),
                                       affine.format,
                                       1u,
                                       0u};
        const bool mma = groups.math == AffineMath::bf16_simd_mma;
        kernel((mma ? "tensor_affine_grouped_mma_q" : "tensor_affine_grouped_q") + std::to_string(affine.bits),
               {(rows - 1) / (mma ? 32u : 16u) + 1, groups.tile_limit, 1},
               mma ? 64 : 128,
               {read(weights),
                read(affine.scale),
                read(affine.bias),
                read(input),
                write(output),
                status,
                read(groups.indices),
                read(groups.tiles)},
               {arg(8, params)});
    }

    [[nodiscard]]
    bool supports_affine_swiglu(Id gate, Id up) const {
        const auto& g = *weights_.at(gate);
        const auto& u = *weights_.at(up);
        return g.affine && u.affine && g.shape == u.shape && g.affine->bits == u.affine->bits &&
               g.affine->group_size == u.affine->group_size && g.affine->scales.dtype == u.affine->scales.dtype;
    }

    /** @brief Fuse ordered FP32 gate/up affine projections for two separately bound rows. */
    std::array<Id, 2>
    affine_swiglu_pair(Id gate, Id up, std::array<Id, 2> inputs, graph::Binding status, uint32_t rows, uint32_t columns,
                       uint32_t experts = 1, uint32_t slots = 1, std::optional<std::array<Id, 2>> ids = {}) {
        require(supports_affine_swiglu(gate, up) && slots && status.bytes == sizeof(uint32_t) &&
                    (ids ? size((*ids)[0]) == uint64_t{slots} * 4 && size((*ids)[1]) == uint64_t{slots} * 4
                         : slots == 1 && experts == 1),
                ErrorCode::invalid_argument,
                "Metal affine paired SwiGLU routes");
        for (const auto x : inputs) {
            require(size(x) == uint64_t{columns} * 4 && aligned(read(x), 16),
                    ErrorCode::invalid_argument,
                    "Metal affine paired SwiGLU input");
        }
        const auto g = affine_matrix(gate, rows, columns, experts);
        const auto u = affine_matrix(up, rows, columns, experts);
        const std::array output{floats(uint64_t{slots} * rows), floats(uint64_t{slots} * rows)};
        const std::array params{
            rows, columns, g.group_size, 2u, slots, experts, 0u, g.format, static_cast<uint32_t>(ids.has_value()), 0u};
        kernel("tensor_affine_swiglu_pair_q" + std::to_string(g.bits),
               {(rows - 1) / 8 + 1, ids ? 2u : 1u, slots},
               128,
               {read(gate),
                read(g.scale),
                read(g.bias),
                read(up),
                read(u.scale),
                read(u.bias),
                read(inputs[0]),
                read(inputs[1]),
                write(output[0]),
                write(output[1]),
                read(ids ? (*ids)[0] : inputs[0]),
                read(ids ? (*ids)[1] : inputs[1]),
                status},
               {arg(13, params)});
        return output;
    }

    /** @brief Fuse FP32 gate/up and SwiGLU for dense rows or grouped expert routes in original slot order. */
    Id affine_swiglu(Id gate, Id up, Id input, graph::Binding status, uint32_t rows, uint32_t columns, uint32_t tokens,
                     const ExpertGroups* groups = nullptr) {
        const uint32_t experts = groups ? groups->experts : 1, slots = groups ? groups->slots : 1;
        require(supports_affine_swiglu(gate, up) && tokens &&
                    (groups ? groups->tokens == tokens && groups->math == AffineMath::fp32_ordered &&
                                  groups->tile_width == 4
                            : tokens <= 4) &&
                    size(input) == checked_mul(uint64_t{tokens} * columns, sizeof(float)) && aligned(read(input), 16) &&
                    status.bytes == sizeof(uint32_t),
                ErrorCode::invalid_argument,
                "Metal affine SwiGLU activation layout");
        const auto g = affine_matrix(gate, rows, columns, experts);
        const auto u = affine_matrix(up, rows, columns, experts);
        const auto output = floats(checked_mul(uint64_t{tokens} * slots, rows));
        const std::array params{rows,
                                columns,
                                g.group_size,
                                tokens,
                                slots,
                                experts,
                                0u,
                                g.format,
                                static_cast<uint32_t>(groups != nullptr),
                                0u};
        kernel("tensor_affine_swiglu_grouped_q" + std::to_string(g.bits),
               {(rows - 1) / 8 + 1, groups ? groups->tile_limit : 1u, 1},
               128,
               {read(gate),
                read(g.scale),
                read(g.bias),
                read(up),
                read(u.scale),
                read(u.bias),
                read(input),
                write(output),
                read(groups ? groups->indices : input),
                read(groups ? groups->tiles : input),
                status},
               {arg(11, params)});
        return output;
    }

    struct AffineWindowInputs {
        Id activations;
        Id ids = {};
        Id probabilities = {};
    };

    struct AffineExpertWeights {
        Id gate, up, down;
    };

    [[nodiscard]]
    bool supports_affine_window_moe(AffineExpertWeights routed, AffineExpertWeights shared, Id shared_gate) const {
        const auto q8 = [&](Id id) {
            const auto& w = *weights_.at(id);
            return w.affine && w.affine->bits == 8;
        };
        return supports_affine_q4_window(routed.gate) && supports_affine_swiglu(routed.gate, routed.up) &&
               supports_affine_q4_window(routed.down) && q8(shared.gate) &&
               supports_affine_swiglu(shared.gate, shared.up) && q8(shared.down) && q8(shared_gate);
    }

    static constexpr size_t affine_window_moe_rows = 4;

    struct AffineWindowResidual {
        Id gates, residual;
    };

    struct AffineWindowRouter {
        std::array<Id, affine_window_moe_rows> logits;
        TopKMath math;
    };

    /** @brief Short-window Q4/Q8 MoE with optional four-stream residual writeback.
     * Supply a router to select experts from four logits rows in place of preselected IDs and probabilities. */
    std::array<Id, affine_window_moe_rows>
    affine_window_moe(AffineExpertWeights routed, AffineExpertWeights shared, Id shared_gate,
                      std::span<const AffineWindowInputs> rows, graph::Binding status, uint32_t width,
                      uint32_t intermediate, uint32_t slots, uint32_t experts, bool bf16_activations = false,
                      std::span<const AffineWindowResidual> residuals = {},
                      const AffineWindowRouter* router = nullptr) {
        require(!rows.empty() && rows.size() <= affine_window_moe_rows && slots && slots < 16 && experts >= slots &&
                    (residuals.empty() || residuals.size() == rows.size()) &&
                    (!router || rows.size() == affine_window_moe_rows) && width && width % 512 == 0 && intermediate &&
                    intermediate % 512 == 0 && status.bytes == sizeof(uint32_t) &&
                    supports_affine_window_moe(routed, shared, shared_gate),
                ErrorCode::invalid_argument,
                "Metal affine window MoE shape");
        const auto tokens = static_cast<uint32_t>(rows.size());
        std::array<Id, affine_window_moe_rows> outputs{};
        std::array<graph::Binding, affine_window_moe_rows> x, ids{}, scores, y, injection;
        const auto g = affine_matrix(routed.gate, intermediate, width, experts);
        const auto u = affine_matrix(routed.up, intermediate, width, experts);
        const auto d = affine_matrix(routed.down, width, intermediate, experts);
        const bool grouped = tokens == 4 && slots <= 8 && width == 2048 && intermediate == 512 && g.group_size == 64 &&
                             u.group_size == 64 && d.group_size == 64 && g.format == 0 && u.format == 0 &&
                             d.format == 0;
        std::array<TopKRow, affine_window_moe_rows> candidates{};
        const bool inject = !residuals.empty();
        for (size_t i = 0; i < rows.size(); ++i) {
            const auto& row = rows[i];
            require(size(row.activations) == uint64_t{width} * 4 && aligned(read(row.activations), 16),
                    ErrorCode::invalid_argument,
                    "Metal affine window MoE row layout");
            auto expert_ids = row.ids;
            auto probabilities = row.probabilities;
            if (router) {
                probabilities = floats(slots, "Window route weights");
                if (!grouped) {
                    expert_ids = resource("Window expert IDs", slots * sizeof(uint32_t));
                }
                candidates[i] = {router->logits[i], expert_ids, probabilities};
            }
            require((router && grouped) || size(expert_ids) == uint64_t{slots} * sizeof(uint32_t),
                    ErrorCode::invalid_argument,
                    "Metal affine window MoE expert IDs");
            require(size(probabilities) == uint64_t{slots} * sizeof(float),
                    ErrorCode::invalid_argument,
                    "Metal affine window MoE route weights");
            outputs[i] = inject ? residuals[i].residual : floats(width);
            x[i] = read(row.activations);
            if (!router || !grouped) {
                ids[i] = read(expert_ids);
            }
            scores[i] = read(probabilities);
            y[i] = inject ? update(outputs[i]) : write(outputs[i]);
            injection[i] = inject ? read(residuals[i].gates) : scores[i];
            if (inject) {
                require(y[i].bytes == uint64_t{4} * width * sizeof(float) && injection[i].bytes == 4 * sizeof(float),
                        ErrorCode::invalid_argument,
                        "Metal affine window MoE residual layout");
            }
        }
        for (size_t i = tokens; i < outputs.size(); ++i) {
            outputs[i] = outputs[tokens - 1];
            x[i] = x[tokens - 1];
            ids[i] = ids[tokens - 1];
            scores[i] = scores[tokens - 1];
            y[i] = y[tokens - 1];
            injection[i] = injection[tokens - 1];
        }
        if (router && !grouped) {
            normalized_topk_rows(candidates, experts, slots, router->math);
        }
        const auto active = floats(checked_mul(uint64_t{tokens} * (slots + 1), intermediate));
        const auto gates = floats(tokens);
        const auto sg = affine_matrix(shared.gate, intermediate, width, 1);
        const auto su = affine_matrix(shared.up, intermediate, width, 1);
        const auto sd = affine_matrix(shared.down, width, intermediate, 1);
        const auto r = affine_matrix(shared_gate, 1, width, 1);
        const std::array gate_params{intermediate, width, g.group_size, 1u, slots, experts, 0u, g.format, 1u, 0u};
        const std::array shared_params{intermediate, width, sg.group_size, 1u, 1u, 1u, 0u, sg.format, 0u, 0u};
        const std::array scalar_params{1u, width, r.group_size, 1u, 1u, 1u, 0u, r.format, 0u, 0u};
        const std::array down_params{width, intermediate, d.group_size, 1u, slots, experts, 1u, d.format, 1u, 0u};
        const std::array shared_down_params{width, intermediate, sd.group_size, 1u, 1u, 1u, 0u, sd.format, 0u, 0u};
        if (grouped) {
            const uint32_t routes = tokens * slots;
            const auto [indices, tiles] =
                router ? topk_group_window_routes(candidates, experts, slots, status, router->math)
                       : group_window_routes(ids, experts, slots, status);
            const auto partial = floats(uint64_t{routes + tokens} * width, "Window expert outputs in route order");
            // Reuse the immutable copies across verification graphs. Already
            // aligned coefficients keep their original no-copy weight binding.
            const auto gate_scale = align_weight(g.scale, 2), gate_bias = align_weight(g.bias, 2);
            const auto up_scale = align_weight(u.scale, 2), up_bias = align_weight(u.bias, 2);
            kernel("tensor_affine_grouped_window_moe_swiglu_aligned",
                   {1 + intermediate / 4, routes + tokens, 1},
                   64,
                   {read(routed.gate),
                    read(gate_scale),
                    read(gate_bias),
                    read(routed.up),
                    read(up_scale),
                    read(up_bias),
                    read(shared.gate),
                    read(sg.scale),
                    read(sg.bias),
                    read(shared.up),
                    read(su.scale),
                    read(su.bias),
                    read(shared_gate),
                    read(r.scale),
                    read(r.bias),
                    x[0],
                    x[1],
                    x[2],
                    x[3],
                    read(indices),
                    read(tiles),
                    write(active),
                    write(gates),
                    status},
                   {arg(24, gate_params),
                    arg(25, shared_params),
                    arg(26, scalar_params),
                    arg(27, static_cast<uint32_t>(bf16_activations))});
            const bool aligned_down = aligned(read(d.scale), 2) && aligned(read(d.bias), 2);
            kernel(
                aligned_down ? "tensor_affine_grouped_window_moe_down_aligned"
                             : "tensor_affine_grouped_window_moe_down",
                {width / 16, routes + tokens, 1},
                128,
                {read(routed.down),
                 read(d.scale),
                 read(d.bias),
                 read(shared.down),
                 read(sd.scale),
                 read(sd.bias),
                 read(active),
                 read(indices),
                 read(tiles),
                 write(partial),
                 status},
                {arg(11, down_params), arg(12, shared_down_params), arg(13, static_cast<uint32_t>(bf16_activations))});
            kernel("tensor_affine_grouped_window_moe_merge",
                   {width / 128, tokens, 1},
                   128,
                   {read(partial),
                    read(gates),
                    scores[0],
                    scores[1],
                    scores[2],
                    scores[3],
                    y[0],
                    y[1],
                    y[2],
                    y[3],
                    injection[0],
                    injection[1],
                    injection[2],
                    injection[3],
                    status},
                   {arg(15,
                        std::array{
                            width, slots, static_cast<uint32_t>(bf16_activations), static_cast<uint32_t>(inject)})});
            return outputs;
        }
        kernel("tensor_affine_window_moe_swiglu",
               {tokens, 1 + (slots + 1) * (intermediate / 4), 1},
               64,
               {read(routed.gate),
                read(g.scale),
                read(g.bias),
                read(routed.up),
                read(u.scale),
                read(u.bias),
                read(shared.gate),
                read(sg.scale),
                read(sg.bias),
                read(shared.up),
                read(su.scale),
                read(su.bias),
                read(shared_gate),
                read(r.scale),
                read(r.bias),
                x[0],
                x[1],
                x[2],
                ids[0],
                ids[1],
                ids[2],
                write(active),
                write(gates),
                status,
                x[3],
                ids[3]},
               {arg(26, gate_params),
                arg(27, shared_params),
                arg(28, scalar_params),
                arg(29, static_cast<uint32_t>(bf16_activations))});
        kernel("tensor_affine_window_moe_down",
               {tokens, width / 4, 1},
               (slots + 1) * 32,
               {read(routed.down),
                read(d.scale),
                read(d.bias),
                read(shared.down),
                read(sd.scale),
                read(sd.bias),
                read(active),
                read(gates),
                ids[0],
                ids[1],
                ids[2],
                scores[0],
                scores[1],
                scores[2],
                y[0],
                y[1],
                y[2],
                status,
                ids[3],
                scores[3],
                y[3],
                injection[0],
                injection[1],
                injection[2],
                injection[3]},
               {arg(25, down_params),
                arg(26, shared_down_params),
                arg(27, std::array{static_cast<uint32_t>(bf16_activations), static_cast<uint32_t>(inject)})});
        return outputs;
    }

    [[nodiscard]]
    bool supports_affine_q4_window(Id weights) const {
        const auto& w = *weights_.at(weights);
        return w.affine && w.affine->bits == 4 && w.affine->group_size >= 16 && w.shape.size() == 3 &&
               w.shape[0] % 512 == 0 && w.shape[1] % 4 == 0;
    }

    /** @brief Position-local Q4 gate/up with a SIMD reduction over contiguous 16-value blocks. */
    std::array<Id, 2>
    affine_q4_window_swiglu(Id gate, Id up, AffineWindowInputs first, graph::Binding status, Bf16ProjectionShape shape,
                            std::optional<AffineWindowInputs> second = {}) {
        require(supports_affine_q4_window(gate) && supports_affine_swiglu(gate, up) && !shape.per_slot_input,
                ErrorCode::invalid_argument,
                "Metal Q4 window SwiGLU weights");
        const auto tokens = validate_affine_q4_window(first, status, shape, second);
        const auto g = affine_matrix(gate, shape.rows, shape.columns, shape.experts);
        const auto u = affine_matrix(up, shape.rows, shape.columns, shape.experts);
        const auto count = uint64_t{tokens} * shape.slots * shape.rows;
        const auto y0 = floats(count), y1 = second ? floats(count) : y0;
        const auto last = second.value_or(first);
        const std::array params{
            shape.rows, shape.columns, g.group_size, shape.tokens, shape.slots, shape.experts, 0u, g.format, 1u, 0u};
        kernel("tensor_affine_q4_window_swiglu",
               {shape.tokens, shape.rows / 4, shape.slots},
               64,
               {read(gate),
                read(g.scale),
                read(g.bias),
                read(up),
                read(u.scale),
                read(u.bias),
                read(first.activations),
                read(last.activations),
                write(y0),
                write(y1),
                read(first.ids),
                read(last.ids),
                status},
               {arg(13, params), arg(14, static_cast<uint32_t>(second.has_value()))});
        return {y0, y1};
    }

    /** @brief Q4 down projection and FP32 expert weighting in the original route-slot order. */
    std::array<Id, 2> affine_q4_window_down(Id weights, AffineWindowInputs first, graph::Binding status,
                                            Bf16ProjectionShape shape, std::optional<AffineWindowInputs> second = {}) {
        require(supports_affine_q4_window(weights) && shape.per_slot_input && shape.slots <= 16,
                ErrorCode::invalid_argument,
                "Metal Q4 window down weights");
        const auto tokens = validate_affine_q4_window(first, status, shape, second);
        const auto last = second.value_or(first);
        const auto score_bytes = uint64_t{tokens} * shape.slots * sizeof(float);
        require(size(first.probabilities) == score_bytes && size(last.probabilities) == score_bytes,
                ErrorCode::invalid_argument,
                "Metal Q4 window down probabilities");
        const auto a = affine_matrix(weights, shape.rows, shape.columns, shape.experts);
        const auto count = uint64_t{tokens} * shape.rows;
        const auto y0 = floats(count), y1 = second ? floats(count) : y0;
        const std::array params{
            shape.rows, shape.columns, a.group_size, shape.tokens, shape.slots, shape.experts, 1u, a.format, 1u, 0u};
        kernel("tensor_affine_q4_window_down",
               {shape.tokens, shape.rows / 4, 1},
               shape.slots * 32,
               {read(weights),
                read(a.scale),
                read(a.bias),
                read(first.activations),
                read(first.ids),
                read(first.probabilities),
                write(y0),
                read(last.activations),
                read(last.ids),
                read(last.probabilities),
                write(y1),
                status},
               {arg(12, params), arg(13, static_cast<uint32_t>(second.has_value()))});
        return {y0, y1};
    }

    [[nodiscard]]
    uint32_t validate_affine_q4_window(AffineWindowInputs first, graph::Binding status, Bf16ProjectionShape shape,
                                       std::optional<AffineWindowInputs> second) const {
        require(shape.tokens && shape.slots && (!second || shape.tokens == 2) && status.bytes == sizeof(uint32_t),
                ErrorCode::invalid_argument,
                "Metal Q4 window shape");
        const auto tokens = second ? 1u : shape.tokens;
        const auto routes = uint64_t{tokens} * shape.slots;
        const auto input = uint64_t{tokens} * (shape.per_slot_input ? shape.slots : 1u) * shape.columns;
        const auto valid = [&](AffineWindowInputs view) {
            return size(view.activations) == checked_mul(input, sizeof(float)) &&
                   size(view.ids) == routes * sizeof(uint32_t) && aligned(read(view.activations), 16);
        };
        require(
            valid(first) && (!second || valid(*second)), ErrorCode::invalid_argument, "Metal Q4 window activations");
        return tokens;
    }

    enum class SortedExpertInput {
        token_f32,
        grouped_bf16
    };

    Id bf16_project_f32_eight_parts(Id weights, Id input, graph::Binding status, uint32_t rows, uint32_t columns,
                                    uint32_t tokens) {
        const auto& w = *weights_.at(weights);
        require(w.dtype == DType::bf16 && !w.affine && w.shape == std::vector<uint64_t>{columns, rows} && rows &&
                    rows % 8 == 0 && columns && columns % 64 == 0 && tokens &&
                    size(input) == uint64_t{columns} * tokens * sizeof(uint16_t) && status.bytes == 4,
                ErrorCode::invalid_argument,
                "Metal BF16 FP32 partitioned projection shape");
        const auto out = floats(uint64_t{rows} * tokens);
        kernel(tokens == 8 ? "tensor_bf16_project_f32_eight_parts_short" : "tensor_bf16_project_f32_eight_parts",
               {rows / 8, (tokens - 1) / 32 + 1, 1},
               256,
               {read(input), read(tokens == 8 ? weights : align_weight(weights, 16)), write(out), status},
               {arg(4, std::array{rows, columns, tokens})});
        return out;
    }

    Id affine_q8_dot_rows_fp32(Id weights, Id input, graph::Binding status, uint32_t rows, uint32_t columns,
                               uint32_t tokens, bool bf16_input = false) {
        const auto q = affine_matrix(weights, rows, columns, 1);
        require(q.bits == 8 && q.format == 0 && columns % 256 == 0 && tokens &&
                    size(input) == uint64_t{tokens} * columns * (bf16_input ? sizeof(uint16_t) : sizeof(float)) &&
                    status.bytes == 4,
                ErrorCode::unsupported,
                "Metal affine Q8 FP32 dot shape");
        const auto out = floats(uint64_t{tokens} * rows);
        kernel(bf16_input ? "tensor_affine_q8_dot_rows_bf16" : "tensor_affine_q8_dot_rows_fp32",
               {rows, tokens, 1},
               256,
               {read(weights), read(q.scale), read(q.bias), read(input), write(out), status},
               {arg(6, std::array{rows, columns, q.group_size})});
        return out;
    }

    /** @brief Cached FP32 image of affine Q8 message or scalar weights. */
    Id affine_q8_fp32_image(MetalMatvec& device, Id weights, uint32_t rows, uint32_t columns) {
        return expand_affine_q8_fp32(device, weights, rows, columns);
    }

    /** @brief Expand affine scalar/message weights once, then reduce their FP32 rows over BF16 activations.
     * Uses the same 256-lane, ordered eight-SIMD reduction as the shared expert gate.
     * The expansion is shared with the fused stream RMS/injection operation.
     */
    Id expanded_affine_q8_dot_rows_fp32(MetalMatvec& device, Id weights, Id input, graph::Binding status, uint32_t rows,
                                        uint32_t columns, uint32_t tokens) {
        require(rows && columns && columns % 256 == 0 && tokens &&
                    size(input) == uint64_t{tokens} * columns * sizeof(uint16_t) && status.bytes == 4,
                ErrorCode::invalid_argument,
                "Metal expanded FP32 weight dot shape");
        const auto expanded = expand_affine_q8_fp32(device, weights, rows, columns);
        const auto out = floats(uint64_t{tokens} * rows);
        kernel("tensor_fp32_dot_rows_bf16",
               {rows, tokens, 1},
               256,
               {read(expanded), read(input), write(out), status},
               {arg(4, std::array{rows, columns})});
        return out;
    }

    void topk_selected_softmax_fp32(Id scores, Id ids, Id weights, uint32_t count, uint32_t selected, uint32_t tokens) {
        require(tokens && selected && selected <= 8 && selected <= count && count <= 256 &&
                    size(scores) == uint64_t{tokens} * count * sizeof(float) &&
                    size(ids) == uint64_t{tokens} * selected * sizeof(uint32_t) && size(weights) == size(ids),
                ErrorCode::invalid_argument,
                "Metal FP32 selected softmax shape");
        kernel("tensor_topk_selected_softmax_fp32",
               {tokens, 1, 1},
               32,
               {read(scores), write(ids), write(weights)},
               {arg(3, std::array{count, selected})});
    }

    /** @brief Native MoE selection: Top-K and the independent FP32-image scalar gate in one pass. */
    Id topk_selected_softmax_gate_fp32(MetalMatvec& device, Id scores, Id input, Id gate, Id ids, Id weights,
                                       uint32_t count, uint32_t selected, uint32_t columns, uint32_t tokens) {
        require(tokens && count == 256 && selected && selected <= 8 && columns % 256 == 0 &&
                    size(scores) == uint64_t{tokens} * count * 4 && size(ids) == uint64_t{tokens} * selected * 4 &&
                    size(weights) == size(ids) && size(input) == uint64_t{tokens} * columns * 2,
                ErrorCode::invalid_argument,
                "Metal MoE selected scalar gate shape");
        const auto expanded = expand_affine_q8_fp32(device, gate, 1, columns);
        const auto scalar = floats(tokens, "MoE shared scalar gate");
        kernel("tensor_topk_selected_softmax_gate_fp32",
               {tokens, 1, 1},
               256,
               {read(scores), read(input), read(expanded), write(ids), write(weights), write(scalar)},
               {arg(6, std::array{count, selected, columns})});
        return scalar;
    }

    void stream_experts(unsigned layer, Id ids, std::array<Id, 3> matrices, unsigned slots) {
        require(
            slots && slots <= ExpertBank::keys && layer < 40, ErrorCode::invalid_argument, "Expert bank configuration");
        constexpr unsigned index = 0;
        auto [it, created] = banks_.try_emplace(index);
        if (created) {
            it->second.pool->slots = slots;
            it->second.missing = resource("Expert physical slots", 256 * sizeof(uint32_t), Kind::state);
        }
        streamed_gate_ids_[matrices[0]] = ids;
        Route route{layer, index, {}};
        for (size_t i = 0; i < 3; ++i) {
            auto m = matrices[i];
            auto t = weights_.at(m);
            require(t->affine && (t->affine->bits == 4 || t->affine->bits == 8) &&
                        t->affine->bits == weights_.at(matrices[0])->affine->bits && t->affine->group_size == 64 &&
                        t->shape.size() == 3 && t->shape[2] == 256 && t->bytes == ((32ULL * t->affine->bits) << 20) &&
                        t->affine->scales.bytes == (8ULL << 20) && t->affine->biases.bytes == (8ULL << 20),
                    ErrorCode::unsupported,
                    "Streamed experts require Q4/Q8 G64");
            if (created) {
                auto bytes = (t->bytes + (16ULL << 20)) / 256 * slots;
                it->second.planes[i] = resource("Routed expert cache", bytes, Kind::state);
                expert_offsets_[it->second.planes[i]] = (3 * index + i) * bytes;
            }
            short_expert_planes_[m] = it->second.planes[i];
            route.matrices[i].bind(t);
        }
        routes_.emplace(ids, route);
    }
    struct ExpertGrid {
        Id tiles, count;
        bool second;
    };
    std::vector<ExpertGrid> expert_grids(Id gate, Id tiles, Id count, bool chained) {
        auto found = streamed_gate_ids_.find(gate);
        if (found == streamed_gate_ids_.end()) {
            return {{tiles, count, false}};
        }
        auto& route = routes_.at(found->second);
        const auto resident = resource("Resident expert tiles", size(tiles));
        const auto ready = resource("Resident expert grid", size(count));
        const auto loaded = resource("Loaded expert tiles", size(tiles));
        route.pending = resource("Loaded expert grid", size(count));
        kernel("tensor_partition_expert_tiles",
               {1, 1, 1},
               32,
               {read(tiles),
                read(count),
                read(banks_.at(route.bank).missing),
                write(resident),
                write(ready),
                write(loaded),
                write(route.pending)},
               {arg(7, uint32_t(chained))});
        return {{resident, ready, false}, {loaded, route.pending, true}};
    }
    static constexpr uint32_t tiled_shared_expert_format = GGUF_FMT_AF8G128;

    [[nodiscard]]
    std::array<uint32_t, 3> tiled_routed_expert_formats(const std::array<Id, 3>& routed) const {
        std::array<uint32_t, 3> formats{};
        std::ranges::transform(routed, formats.begin(), [&](Id id) {
            const auto& q = weights_.at(id)->affine;
            require(q && q->group_size == 64 && (q->bits == 4 || q->bits == 8) && q->scales.dtype == DType::bf16 &&
                        q->biases.dtype == DType::bf16,
                    ErrorCode::unsupported,
                    "routed experts require AF4G64 or AF8G64 with BF16 coefficients");
            return q->bits == 8 ? GGUF_FMT_AF8G64 : GGUF_FMT_AF4G64;
        });
        return formats;
    }

    /** @brief Decode-sized affine experts, packed once and shared by all graph variants. */
    void short_affine_experts(MetalMatvec& device, std::array<Id, 3> routed, std::array<Id, 3> shared, Id input, Id ids,
                              Id probabilities, Id shared_gate, Id residual, Id injection, graph::Binding status,
                              uint32_t tokens, uint32_t slots, uint32_t experts, uint32_t hidden, uint32_t intermediate,
                              std::optional<Id> deferred = {}, bool serial_math = false) {
        require(tokens && tokens <= (serial_math ? 16u : 8u) && slots && slots <= 8 && experts && experts <= 256 &&
                    hidden && hidden % 128 == 0 && intermediate && intermediate % 128 == 0 &&
                    hidden / 64 <= UINT16_MAX && intermediate / 32 <= UINT16_MAX &&
                    size(input) == uint64_t{tokens} * hidden * 2 && size(ids) == uint64_t{tokens} * slots * 4 &&
                    size(probabilities) == size(ids) && size(shared_gate) == uint64_t{tokens} * 4 &&
                    size(injection) == uint64_t{tokens} * 4 * 4 &&
                    size(residual) == uint64_t{tokens} * hidden * 4 * 4 && status.bytes == 4 &&
                    (!deferred ||
                     size(*deferred) == uint64_t{std::max(tokens, GGUF_TABLE16_ROWS)} * hidden * sizeof(uint16_t)),
                ErrorCode::invalid_argument,
                "Metal short affine experts shape");
        const uint32_t routes = tokens * slots, total_routes = routes + tokens;
        const auto formats = tiled_routed_expert_formats(routed);
        const auto bits = [&](size_t i) { return formats[i] == GGUF_FMT_AF8G64 ? 8u : 4u; };
        const bool verify8 = serial_math && tokens == 8;
        const bool column = verify8 || (serial_math && tokens == 3);
        const bool column_q4 = column && bits(0) == 4 && bits(1) == 4 && bits(2) == 4;
        const bool column_q8 = column && bits(0) == 8 && bits(1) == 8 && bits(2) == 8;
        const bool chained =
            (column_q4 || (column_q8 && tokens == 3)) && device.apple_gpu_family() == 9 && hidden / 64 <= 64;
        const bool mpp_q8 = verify8 && column_q8 && device.apple_gpu_family() == 9;
        // Bound both indirect grids even when every route is distinct.
        const uint32_t tile_rows =
            (serial_math && !mpp_q8) || tokens <= GGUF_COLUMN_ROWS ? GGUF_COLUMN_ROWS : GGUF_TABLE16_ROWS;
        const uint32_t max_tiles = routes + (tokens + tile_rows - 1) / tile_rows;
        const auto tiles = resource("Short affine expert tiles", uint64_t{max_tiles} * sizeof(MoeTileDescriptor));
        const auto state_bytes = chained ? max_tiles * (1 + hidden / 64) * sizeof(uint32_t) : 0;
        const auto count = resource("Short affine expert dispatch arguments", sizeof(MoeTileCount) + state_bytes);
        const auto grouped = resource("Short affine expert grouped routes", uint64_t{total_routes} * 4);
        const auto inverse = resource("Short affine expert inverse routes", uint64_t{total_routes} * 4);
        kernel("tensor_group_short_affine_experts",
               {1, 1, 1},
               32,
               {read(ids), write(tiles), write(count), write(grouped), write(inverse), status},
               {arg(6, std::array{tokens, slots, experts, (intermediate / 32 << 16) | (hidden / 64)}),
                arg(7, tile_rows),
                arg(8, uint32_t(chained))});
        const auto g = pack_short_expert_planes(device, routed[0], intermediate, hidden, experts, bits(0), 64);
        const auto u = pack_short_expert_planes(device, routed[1], intermediate, hidden, experts, bits(1), 64);
        const auto d = pack_short_expert_planes(device, routed[2], hidden, intermediate, experts, bits(2), 64);
        const auto sg = pack_short_expert_planes(device, shared[0], intermediate, hidden, 1, 8, 128);
        const auto su = pack_short_expert_planes(device, shared[1], intermediate, hidden, 1, 8, 128);
        const auto sd = pack_short_expert_planes(device, shared[2], hidden, intermediate, 1, 8, 128);
        // M8 may load seven bounded padding rows, but each MMA output row is
        // independent and down stores only tile.rows. Gate/up writes every
        // live row; padding is deliberately left dirty, as in the native pass.
        const auto active =
            resource("Short affine expert BF16 intermediate", uint64_t{total_routes + 7} * intermediate * 2);
        const auto output = resource("Short affine expert BF16 output", uint64_t{total_routes} * hidden * 2);
        // Staged M8 reads eight rows even when the final prefill chunk is shorter.
        if (!serial_math && tokens > GGUF_COLUMN_ROWS && tokens < GGUF_TABLE16_ROWS) {
            const auto padded = resource("M8 expert input", uint64_t{GGUF_TABLE16_ROWS} * hidden * 2);
            kernel("tensor_pad_expert_rows",
                   {hidden / 128, GGUF_TABLE16_ROWS, 1},
                   128,
                   {read(input), write(padded)},
                   {arg(2, std::array{hidden, tokens})});
            input = padded;
        }
        const MoeGgufGateUpParams gate_params{hidden,
                                              intermediate,
                                              experts,
                                              formats[0],
                                              tiled_shared_expert_format,
                                              formats[1],
                                              tiled_shared_expert_format,
                                              0,
                                              0,
                                              MOE_TILES_ALL,
                                              tokens,
                                              slots + 1};
        const MoeAffineDownParams down_params{hidden, intermediate, experts, formats[2], tiled_shared_expert_format};
        const auto grids = expert_grids(routed[0], tiles, count, chained);
        for (auto [tile_list, grid, second] : grids) {
            if (chained) {
                kernel(column_q4 ? "tensor_affine_column_moe_chained_q4" : "tensor_affine_column_moe_chained_q8",
                       {max_tiles * (intermediate / 32 + hidden / 64), 1, 1},
                       64,
                       {read(input),
                        read(tile_list),
                        read(grid, 0, sizeof(MoeTileCount)),
                        g.codes,
                        g.metadata,
                        u.codes,
                        u.metadata,
                        sg.codes,
                        sg.metadata,
                        su.codes,
                        su.metadata,
                        write(active),
                        read(grouped),
                        d.codes,
                        d.metadata,
                        sd.codes,
                        sd.metadata,
                        second ? update(output) : write(output),
                        view(grid, graph::Access::read_write, sizeof(MoeTileCount))},
                       {arg(19, gate_params), arg(20, down_params)});
                std::get<graph::Kernel>(description.nodes.back().operation).indirect =
                    graph::Indirect{grid, offsetof(MoeTileCount, chained_grid)};
            } else {
                kernel(mpp_q8                          ? "tensor_affine_mpp_moe_gate_q8"
                       : column_q8                     ? "tensor_affine_column_moe_gate_q8"
                       : column_q4                     ? "tensor_affine_column_moe_gate_q4"
                       : formats[0] != formats[1]      ? "tensor_affine_short_moe_gate"
                       : formats[0] == GGUF_FMT_AF8G64 ? "tensor_affine_short_moe_gate_q8"
                                                       : "tensor_affine_short_moe_gate_q4",
                       {intermediate / 32, max_tiles, 1},
                       64,
                       {read(input),
                        read(tile_list),
                        read(grid),
                        g.codes,
                        g.metadata,
                        u.codes,
                        u.metadata,
                        sg.codes,
                        sg.metadata,
                        su.codes,
                        su.metadata,
                        write(active),
                        read(grouped)},
                       {arg(13, gate_params)});
                std::get<graph::Kernel>(description.nodes.back().operation).indirect =
                    graph::Indirect{grid, offsetof(MoeTileCount, gate_up_grid)};
                kernel(mpp_q8                          ? "tensor_affine_mpp_moe_down_q8"
                       : column_q8                     ? "tensor_affine_column_moe_down_q8"
                       : column_q4                     ? "tensor_affine_column_moe_down_q4"
                       : formats[2] == GGUF_FMT_AF8G64 ? "tensor_affine_short_moe_down_q8"
                                                       : "tensor_affine_short_moe_down_q4",
                       {hidden / 64, max_tiles, 1},
                       64,
                       {read(active),
                        read(tile_list),
                        read(grid),
                        d.codes,
                        d.metadata,
                        sd.codes,
                        sd.metadata,
                        second ? update(output) : write(output)},
                       {arg(8, down_params)});
                std::get<graph::Kernel>(description.nodes.back().operation).indirect =
                    graph::Indirect{grid, offsetof(MoeTileCount, down_grid)};
            }
        }
        // Accumulate in route order with FP32 FMA for both scalar and tree rows.
        kernel("tensor_add_short_affine_experts_fp32",
               {hidden / 128, tokens, 1},
               128,
               {read(output),
                read(inverse),
                read(probabilities),
                read(shared_gate),
                deferred ? write(*deferred) : update(residual),
                read(injection),
                status},
               {arg(7, std::array{hidden, slots, static_cast<uint32_t>(deferred.has_value()), 0u})});
    }

    std::array<Id, 2> tiled_prefill_experts(MetalMatvec& device, std::array<Id, 3> routed, std::array<Id, 3> shared,
                                            Id input, const ExpertGroups& groups, uint32_t hidden,
                                            uint32_t intermediate, bool native_indirect = true) {
        const uint32_t routes = groups.tokens * groups.slots;
        const uint32_t rows = routes + groups.tokens;
        const uint32_t tile_rows = groups.tile_width;
        require((tile_rows == 8 || tile_rows == 32) && groups.specialized_tiles && hidden % 128 == 0 &&
                    intermediate % 128 == 0 && size(input) == uint64_t{groups.tokens} * hidden * 2 &&
                    hidden / 64 <= UINT16_MAX && intermediate / 32 <= UINT16_MAX,
                ErrorCode::invalid_argument,
                "Metal prefill expert tile shape");
        const uint32_t bound = groups.tile_limit + (groups.tokens - 1) / tile_rows + 1;
        const auto tiles =
            groups.grid ? groups.tiles : resource("prefill expert tiles", uint64_t{bound} * sizeof(MoeTileDescriptor));
        const auto count =
            groups.grid ? *groups.grid : resource("prefill expert grid dimensions", sizeof(MoeTileCount));
        require(!groups.grid || groups.grid_columns == ((intermediate / 32 << 16) | (hidden / 64)),
                ErrorCode::invalid_argument,
                "Metal expert grid column mismatch");
        if (!groups.grid) {
            kernel(
                "tensor_tiled_prefill_moe_grid",
                {(bound - 1) / 128 + 1, 1, 1},
                128,
                {read(groups.tiles), write(tiles), write(count)},
                {arg(3, std::array{groups.tokens, groups.experts, routes, (intermediate / 32 << 16) | (hidden / 64)}),
                 arg(4, tile_rows)});
        }
        const auto gathered = resource("staged expert input", uint64_t{rows + 31} * hidden * 2);
        kernel("tensor_tiled_prefill_moe_gather",
               {(hidden - 1) / (128 * 8) + 1, rows + 31, 1},
               128,
               {read(input), read(groups.indices), write(gathered)},
               {arg(3, std::array{hidden, groups.slots, routes, groups.tokens})});
        const auto active = resource("staged expert BF16 activation", uint64_t{rows + 31} * intermediate * 2);
        // M8/M32 loads are bounded by the 31-row suffix. Only live rows reach
        // down's stores, so clearing the full intermediate adds no semantics.
        const auto formats = tiled_routed_expert_formats(routed);
        const auto bits = [&](size_t i) { return formats[i] == GGUF_FMT_AF8G64 ? 8u : 4u; };
        const auto g = pack_short_expert_planes(device, routed[0], intermediate, hidden, groups.experts, bits(0), 64);
        const auto u = pack_short_expert_planes(device, routed[1], intermediate, hidden, groups.experts, bits(1), 64);
        const auto d = pack_short_expert_planes(device, routed[2], hidden, intermediate, groups.experts, bits(2), 64);
        const auto sg = pack_short_expert_planes(device, shared[0], intermediate, hidden, 1, 8, 128);
        const auto su = pack_short_expert_planes(device, shared[1], intermediate, hidden, 1, 8, 128);
        const auto sd = pack_short_expert_planes(device, shared[2], hidden, intermediate, 1, 8, 128);
        const auto output = resource("staged expert output", uint64_t{rows} * hidden * 2);
        for (auto [tile_list, grid, second] : expert_grids(routed[0], tiles, count, false)) {
            kernel(formats[0] != formats[1]        ? "tensor_tiled_prefill_moe_gate"
                   : formats[0] == GGUF_FMT_AF8G64 ? "tensor_tiled_prefill_moe_gate_q8"
                                                   : "tensor_tiled_prefill_moe_gate_q4",
                   {intermediate / 32, bound, 1},
                   64,
                   {read(gathered),
                    read(tile_list),
                    read(grid),
                    g.codes,
                    g.metadata,
                    u.codes,
                    u.metadata,
                    sg.codes,
                    sg.metadata,
                    su.codes,
                    su.metadata,
                    write(active),
                    read(groups.indices)},
                   {arg(13,
                        MoeGgufGateUpParams{hidden,
                                            intermediate,
                                            groups.experts,
                                            formats[0],
                                            tiled_shared_expert_format,
                                            formats[1],
                                            tiled_shared_expert_format,
                                            0,
                                            0,
                                            MOE_TILES_ALL,
                                            0,
                                            0})});
            if (native_indirect) {
                std::get<graph::Kernel>(description.nodes.back().operation).indirect =
                    graph::Indirect{grid, offsetof(MoeTileCount, gate_up_grid)};
            }
            kernel(formats[2] == GGUF_FMT_AF8G64 ? "tensor_tiled_prefill_moe_down_q8"
                                                 : "tensor_tiled_prefill_moe_down_q4",
                   {hidden / 64, bound, 1},
                   64,
                   {read(active),
                    read(tile_list),
                    read(grid),
                    d.codes,
                    d.metadata,
                    sd.codes,
                    sd.metadata,
                    second ? update(output) : write(output)},
                   {arg(8,
                        MoeAffineDownParams{
                            hidden, intermediate, groups.experts, formats[2], tiled_shared_expert_format})});
            if (native_indirect) {
                std::get<graph::Kernel>(description.nodes.back().operation).indirect =
                    graph::Indirect{grid, offsetof(MoeTileCount, down_grid)};
            }
        }
        // Routed rows followed by shared rows are one native down destination.
        // The consumer binds the shared suffix directly, without a GPU copy.
        return {output, output};
    }

    /** @brief Fuse grouped Q4 and shared Q8 projections with FP16 weight panels and BF16 SwiGLU writeback. */
    std::optional<std::array<Id, 2>>
    affine_expert_swiglu_fp16(Id gate, Id up, Id shared_gate, Id shared_up, Id input, std::optional<Id> packed,
                              const ExpertGroups& groups, graph::Binding status, uint32_t rows, uint32_t columns,
                              bool all_batch_widths = false) {
        const auto matches = [&](Id id, uint32_t bits, uint32_t group) {
            const auto& q = weights_.at(id)->affine;
            return q && q->bits == bits && q->group_size == group && q->scales.dtype == DType::bf16 &&
                   q->biases.dtype == DType::bf16;
        };
        if ((!all_batch_widths && (groups.tokens < 512 || !groups.uses_staged_q4_tiles())) ||
            (all_batch_widths && (!groups.specialized_tiles || groups.tile_width > 32)) || rows % 32 || columns % 128 ||
            !matches(gate, 4, 64) || !matches(up, 4, 64) || !matches(shared_gate, 8, 128) ||
            !matches(shared_up, 8, 128)) {
            return {};
        }
        const auto g = affine_matrix(gate, rows, columns, groups.experts);
        const auto u = affine_matrix(up, rows, columns, groups.experts);
        const auto sg = affine_matrix(shared_gate, rows, columns, 1);
        const auto su = affine_matrix(shared_up, rows, columns, 1);
        const bool aligned_weights = aligned(read(gate), 4) && aligned(read(up), 4) && aligned(read(g.scale), 2) &&
                                     aligned(read(g.bias), 2) && aligned(read(u.scale), 2) && aligned(read(u.bias), 2);
        const auto grouped = gather_expert_rows_bf16(input, groups, status, columns);
        const auto dense = packed ? *packed : pack_affine_bf16(read(input));
        require(size(dense) == uint64_t{groups.tokens} * columns * sizeof(uint16_t) && aligned(read(dense), 8),
                ErrorCode::invalid_argument,
                "Metal packed shared expert input shape");
        const auto routed = resource("Sorted BF16 affine SwiGLU output",
                                     uint64_t{groups.tokens} * groups.slots * rows * sizeof(uint16_t));
        const auto shared = floats(uint64_t{groups.tokens} * rows, "Shared expert SwiGLU output");
        kernel("tensor_affine_expert_swiglu_q4_q8_fp16",
               {rows / 32, groups.tile_limit + (groups.tokens - 1) / 32 + 1, 1},
               64,
               {read(gate),
                read(g.scale),
                read(g.bias),
                read(up),
                read(u.scale),
                read(u.bias),
                read(align_weight(shared_gate, 4)),
                read(sg.scale),
                read(sg.bias),
                read(align_weight(shared_up, 4)),
                read(su.scale),
                read(su.bias),
                read(grouped),
                read(dense),
                read(groups.tiles),
                write(routed),
                write(shared),
                status},
               {arg(18,
                    std::array{rows,
                               columns,
                               groups.tokens,
                               static_cast<uint32_t>(aligned_weights) |
                                   (static_cast<uint32_t>(all_batch_widths && groups.tokens <= 4) << 1)})});
        return std::array{routed, shared};
    }

    std::array<Id, 2>
    affine_expert_down_fp16(Id routed, Id shared, std::array<Id, 2> active, const ExpertGroups& groups,
                            graph::Binding status, uint32_t rows, uint32_t columns) {
        const auto r = affine_matrix(routed, rows, columns, groups.experts);
        const auto s = affine_matrix(shared, rows, columns, 1);
        const auto elements = uint64_t{rows} * groups.tokens;
        require(groups.specialized_tiles && groups.tile_width <= 32 && rows % 64 == 0 && r.bits == 4 &&
                    r.group_size == 64 && r.format == 0 && s.bits == 8 && s.group_size == 128 && s.format == 0 &&
                    size(active[0]) == uint64_t{groups.tokens} * groups.slots * columns * 2 &&
                    size(active[1]) == uint64_t{groups.tokens} * columns * 4 && status.bytes == 4,
                ErrorCode::unsupported,
                "Metal grouped Q4 G64 and shared Q8 G128 FP16 down projection");
        const auto packed = pack_affine_bf16(read(active[1]));
        const auto out = resource("Routed BF16 down output", elements * groups.slots * 2);
        const auto dense = resource("Shared BF16 down output", elements * 2);
        const bool aligned_weights = aligned(read(routed), 4) && aligned(read(r.scale), 2) && aligned(read(r.bias), 2);
        kernel("tensor_affine_expert_down_q4_q8_fp16",
               {rows / 64, groups.tile_limit + (groups.tokens - 1) / 32 + 1, 1},
               64,
               {read(routed),
                read(r.scale),
                read(r.bias),
                read(align_weight(shared, 4)),
                read(s.scale),
                read(s.bias),
                read(active[0]),
                read(packed),
                read(groups.tiles),
                write(out),
                write(dense),
                status},
               {arg(12,
                    std::array{rows,
                               columns,
                               groups.tokens,
                               static_cast<uint32_t>(aligned_weights) |
                                   (static_cast<uint32_t>(groups.tokens <= 4) << 1)})});
        return {out, dense};
    }

    /** @brief Gather each sorted route's token activation and store it in BF16. */
    Id gather_expert_rows_bf16(Id input, const ExpertGroups& groups, graph::Binding status, uint32_t columns) {
        const auto routes = groups.tokens * groups.slots;
        require(routes && columns && columns % 4 == 0 &&
                    size(input) == uint64_t{groups.tokens} * columns * sizeof(float) &&
                    size(groups.indices) == uint64_t{routes} * sizeof(uint32_t) && status.bytes == sizeof(uint32_t),
                ErrorCode::invalid_argument,
                "Metal expert row gathering shape");
        const auto gathered = resource("Grouped BF16 expert inputs", uint64_t{routes} * columns * sizeof(uint16_t));
        kernel("tensor_gather_expert_rows_bf16",
               {routes, 1, 1},
               128,
               {read(input), read(groups.indices), write(gathered), status},
               {arg(4, std::array{columns, groups.slots, routes})});
        return gathered;
    }

    /** @brief Project gate and up from one gathered input tile and write only the BF16 SwiGLU result. */
    Id affine_sorted_swiglu_bf16(Id gate, Id up, Id input, const ExpertGroups& groups, graph::Binding status,
                                 uint32_t rows, uint32_t columns, bool bf16_activations) {
        const auto routes = uint64_t{groups.tokens} * groups.slots;
        require(groups.specialized_tiles && supports_affine_swiglu(gate, up) && rows && columns && columns % 8 == 0 &&
                    size(input) == checked_mul(uint64_t{groups.tokens} * columns, sizeof(float)) &&
                    status.bytes == sizeof(uint32_t),
                ErrorCode::invalid_argument,
                "Metal sorted affine SwiGLU shape");
        const auto g = affine_matrix(gate, rows, columns, groups.experts);
        const auto u = affine_matrix(up, rows, columns, groups.experts);
        const auto output = resource("Sorted BF16 affine SwiGLU output", checked_mul(routes * rows, 2));
        if (groups.uses_staged_q4_tiles() && g.bits == 4 && g.format == 0 && g.group_size == 64 && rows % 32 == 0 &&
            columns % 64 == 0) {
            const auto gathered = gather_expert_rows_bf16(input, groups, status, columns);
            const bool aligned_weights = aligned(read(gate), 4) && aligned(read(up), 4) && aligned(read(g.scale), 2) &&
                                         aligned(read(g.bias), 2) && aligned(read(u.scale), 2) &&
                                         aligned(read(u.bias), 2);
            kernel(aligned_weights ? "tensor_affine_expert_swiglu_q4_m32_staged_aligned"
                                   : "tensor_affine_expert_swiglu_q4_m32_staged",
                   {rows / 32, groups.tile_limit, 1},
                   64,
                   {read(gate),
                    read(g.scale),
                    read(g.bias),
                    read(up),
                    read(u.scale),
                    read(u.bias),
                    read(gathered),
                    write(output),
                    status,
                    read(groups.tiles)},
                   {arg(10, std::array{rows, columns}), arg(11, static_cast<uint32_t>(bf16_activations))});
            return output;
        }
        const auto name = std::format("tensor_affine_expert_swiglu_q{}_m{}", g.bits, groups.tile_width);
        kernel(name,
               {(rows - 1) / 32 + 1, groups.tile_limit, 1},
               128,
               {read(gate),
                read(g.scale),
                read(g.bias),
                read(up),
                read(u.scale),
                read(u.bias),
                read(input),
                write(output),
                status,
                read(groups.tiles),
                read(groups.indices)},
               {arg(11, std::array{rows, columns, g.group_size, g.format}),
                arg(12, std::array{groups.slots, static_cast<uint32_t>(bf16_activations)})});
        return output;
    }

    /** @brief Project into sorted BF16 route rows. Token inputs are gathered as each tile is loaded. */
    Id affine_sorted_matmul_bf16(Id weights, Id input, const ExpertGroups& groups, graph::Binding status, uint32_t rows,
                                 uint32_t columns, SortedExpertInput layout) {
        const auto routes = uint64_t{groups.tokens} * groups.slots;
        const bool gather = layout == SortedExpertInput::token_f32;
        const auto input_rows = gather ? groups.tokens : routes;
        require((groups.tile_width == 32 || groups.specialized_tiles) && groups.math == AffineMath::bf16_simd_mma &&
                    rows && columns && columns % 8 == 0 &&
                    size(input) == checked_mul(input_rows * columns, gather ? sizeof(float) : 2) &&
                    status.bytes == sizeof(uint32_t) && (!groups.specialized_tiles || !gather),
                ErrorCode::invalid_argument,
                "Metal sorted affine grouped activation shape");
        const auto affine = affine_matrix(weights, rows, columns, groups.experts);
        const auto output = resource("Sorted BF16 affine output", checked_mul(routes * rows, 2));
        const auto params = std::array{rows, columns, affine.group_size, affine.format};
        const bool aligned_q4 =
            affine.bits == 4 && affine.group_size == 64 && affine.format == 0 && rows % 64 == 0 && columns % 32 == 0;
        if (aligned_q4 && groups.uses_staged_q4_tiles()) {
            kernel("tensor_affine_expert_down_q4_m32_staged",
                   {rows / 64, groups.tile_limit, 1},
                   64,
                   {read(weights),
                    read(affine.scale),
                    read(affine.bias),
                    read(input),
                    write(output),
                    status,
                    read(groups.tiles)},
                   {arg(7, params)});
            return output;
        }
        if (groups.specialized_tiles && groups.tile_width != 32) {
            kernel(std::format("tensor_affine_expert_down_q{}_m{}", affine.bits, groups.tile_width),
                   {(rows - 1) / 64 + 1, groups.tile_limit, 1},
                   128,
                   {read(weights),
                    read(affine.scale),
                    read(affine.bias),
                    read(input),
                    write(output),
                    status,
                    read(groups.tiles)},
                   {arg(7, params)});
            return output;
        }
        const auto name = "tensor_affine_sorted_bf16_q" + std::to_string(affine.bits) + (aligned_q4 ? "_aligned" : "");
        if (gather) {
            kernel(name + "_gather",
                   {(rows - 1) / 64 + 1, groups.tile_limit, 1},
                   128,
                   {read(weights),
                    read(affine.scale),
                    read(affine.bias),
                    read(input),
                    write(output),
                    status,
                    read(groups.tiles),
                    read(groups.indices)},
                   {arg(8, params), arg(9, groups.slots)});
            return output;
        }
        kernel(name,
               {(rows - 1) / 64 + 1, groups.tile_limit, 1},
               128,
               {read(weights),
                read(affine.scale),
                read(affine.bias),
                read(input),
                write(output),
                status,
                read(groups.tiles)},
               {arg(7, params)});
        return output;
    }

    struct AffineRegisterInput {
        Id table, sums;
        uint32_t tokens, columns;
    };

    AffineRegisterInput tiled_q8_table(uint32_t tokens, uint32_t columns) {
        require(tokens && tokens <= 4 * GGUF_TABLE16_ROWS && columns && columns % 64 == 0,
                ErrorCode::invalid_argument,
                "Metal Q8 register input shape");
        const auto tiles = (tokens - 1) / GGUF_TABLE16_ROWS + 1;
        return {resource("Q8 register BF16 table", uint64_t{columns} * tiles * GGUF_TABLE16_ROWS * 2),
                floats(tiles * table16_sums_per_tile(columns), "Q8 register FP32 sums"),
                tokens,
                columns};
    }

    AffineRegisterInput tiled_q8_prepare(Id input, uint32_t tokens, uint32_t columns) {
        require(size(input) == uint64_t{tokens} * columns * 2,
                ErrorCode::invalid_argument,
                "Metal Q8 register BF16 input size");
        const auto table = tiled_q8_table(tokens, columns);
        kernel("tensor_tiled_q8_table16",
               {columns / 32, (tokens - 1) / GGUF_TABLE16_ROWS + 1, 1},
               GGUF_REGISTER_THREADS,
               {read(input), write(table.table), write(table.sums)},
               {arg(3, std::array{columns, tokens})});
        return table;
    }

    AffineRegisterInput tiled_q8_hc_low(Id low, uint32_t tokens, uint32_t rank, uint32_t streams) {
        const auto padded = ((tokens - 1) / GGUF_TABLE16_ROWS + 1) * GGUF_TABLE16_ROWS;
        require(size(low) >= uint64_t{tokens} * rank * 2 && streams,
                ErrorCode::invalid_argument,
                "Metal Q8 register HC low size");
        const auto table = tiled_q8_table(tokens, rank);
        kernel("tensor_tiled_hc_low_table16",
               {padded, 1, 1},
               256,
               {read(low), write(table.table), write(table.sums)},
               {arg(3, HyperConnectionParams{tokens, 0, streams, rank, 0})});
        return table;
    }

    void tiled_q8_hc_mix(Id normalized, Id gates, Id mixed, uint32_t width, uint32_t tokens,
                         std::optional<AffineRegisterInput> next = {}, bool bf16_output = false) {
        constexpr uint32_t streams = 4, group_width = 256;
        const auto padded = ((tokens - 1) / GGUF_TABLE16_ROWS + 1) * GGUF_TABLE16_ROWS;
        require(width && width % group_width == 0 && tokens &&
                    size(normalized) == uint64_t{tokens} * streams * width * 2 &&
                    size(gates) >= uint64_t{tokens} * streams * width * 2 &&
                    size(mixed) == uint64_t{tokens} * width * (bf16_output ? 2 : 4) &&
                    (!next || (!bf16_output && next->tokens == tokens && next->columns == width)),
                ErrorCode::invalid_argument,
                "Metal Q8 register HC mix shape");
        const HyperConnectionParams p{tokens, width, streams, 0, 0};
        if (next) {
            kernel("tensor_tiled_hc_mix_table16",
                   {padded, width / group_width, 1},
                   group_width,
                   {read(normalized), read(gates), write(mixed), write(next->table), write(next->sums)},
                   {arg(5, p)});
        } else {
            kernel(bf16_output ? "tensor_tiled_hc_mix_bf16" : "tensor_tiled_hc_mix",
                   {tokens, width / group_width, 1},
                   group_width,
                   {read(normalized), read(gates), write(mixed)},
                   {arg(3, p)});
        }
    }

    void tiled_hc_low_plain(Id low, uint32_t elements) {
        require(
            elements && size(low) >= uint64_t{elements} * 2, ErrorCode::invalid_argument, "Metal BF16 HC low shape");
        kernel("tensor_tiled_hc_low_plain", {(elements - 1) / 256 + 1, 1, 1}, 256, {update(low)}, {arg(1, elements)});
    }

    struct AffineProjectionSegment {
        Id weight;
        uint32_t rows;
        std::optional<Id> second_half;
    };

    [[nodiscard]]
    bool supports_tiled_q8_register(Id id, uint32_t rows, uint32_t columns) const {
        return supports_affine_q8_panel(id) && weights_.at(id)->shape[0] == columns &&
               weights_.at(id)->shape[1] == rows && columns % quant_register_unit(GGUF_FMT_AF8G64) == 0;
    }

    [[nodiscard]]
    bool supports_tiled_float_af8g64(Id id, uint32_t rows, uint32_t columns) const {
        const auto& w = *weights_.at(id);
        return rows && rows % 8 == 0 && columns >= 8 * 64 && w.affine && w.affine->bits == 8 &&
               w.affine->group_size == 64 && columns % 64 == 0 && w.affine->scales.dtype == DType::bf16 &&
               w.affine->biases.dtype == DType::bf16 && w.shape.size() == 2 && w.shape[0] == columns &&
               w.shape[1] == rows;
    }

    /** @brief Apply Splash's native affine row projection with FP32 dequantization, MMA and output. */
    void tiled_float_af8g64(MetalMatvec& device, Id input, std::span<const std::pair<Id, Id>> projections,
                            uint32_t columns, uint32_t tokens) {
        require(tokens && columns % 64 == 0 && size(input) == uint64_t{tokens} * columns * sizeof(uint16_t) &&
                    aligned(read(input), 16) && !projections.empty() && projections.size() <= 2,
                ErrorCode::invalid_argument,
                "Metal FP32 affine input shape");
        GgufFloatParams p{tokens, columns, {}, {}, {}};
        std::array<graph::Binding, 5> bindings;
        bindings[0] = read(input);
        uint32_t tiles = 0;
        for (size_t slot = 0; slot < projections.size(); ++slot) {
            const auto [weights, output] = projections[slot];
            const auto row_bytes = uint64_t{tokens} * sizeof(float);
            const auto rows = static_cast<uint32_t>(size(output) / row_bytes);
            require(size(output) == rows * row_bytes && supports_tiled_float_af8g64(weights, rows, columns),
                    ErrorCode::unsupported,
                    "Metal FP32 affine projection shape");
            p.output_size[slot] = p.out_stride[slot] = rows;
            bindings[1 + 2 * slot] = read(pack_tiled_affine_q8_rows(device, weights, rows, columns));
            bindings[2 + 2 * slot] = write(output);
            tiles += rows / 8;
        }
        if (projections.size() == 1) {
            bindings[3] = bindings[1];
            bindings[4] = bindings[0];
        }
        kernel("tensor_tiled_float_af8g64_f32", {tiles, (tokens - 1) / 32 + 1, 1}, 256, bindings, {arg(5, p)});
    }

private:
    AffineTilePlanes
    tiled_q8_register_planes(MetalMatvec& device, const AffineProjectionSegment& segment, uint32_t columns) {
        require(supports_tiled_q8_register(
                    segment.weight, segment.second_half ? segment.rows / 2 : segment.rows, columns) &&
                    segment.rows % GGUF_TILE_COLUMNS == 0,
                ErrorCode::unsupported,
                "Metal register Q8 G64 weight format");
        if (!segment.second_half) {
            return pack_tiled_affine_planes(device, segment.weight, segment.rows, columns);
        }
        require(segment.rows == GGUF_TILE_COLUMNS &&
                    supports_tiled_q8_register(*segment.second_half, segment.rows / 2, columns),
                ErrorCode::unsupported,
                "Metal register Q8 paired half tile");
        const std::array key{segment.weight, *segment.second_half};
        const auto bytes = uint64_t{segment.rows} * columns;
        const auto packed_bytes = bytes + bytes / 64 * 4;
        auto found = q8_register_paired_planes_.find(key);
        if (found == q8_register_paired_planes_.end()) {
            const auto copy_plane = [](std::byte* dest, const std::byte* source, size_t bytes) {
                std::memcpy(dest, source, bytes);
            };
            const auto& a = *weights_.at(key[0]);
            const auto& b = *weights_.at(key[1]);
            std::vector<std::byte> data(packed_bytes);
            const auto groups = columns / 32, blocks = columns / 64, half = segment.rows / 2;
            for (uint32_t row = 0; row < segment.rows; ++row) {
                const auto& source = row < half ? a : b;
                const auto codes = source.data();
                const auto scales = source.affine->scales.data(), biases = source.affine->biases.data();
                const auto from = row % half;
                for (uint32_t g = 0; g < groups; ++g) {
                    auto* dst = data.data() + quant_tile_index(row, g, groups) * 32;
                    const auto* src = codes.data() + (from * groups + g) * 32;
                    for (uint32_t k = 0; k < 32; ++k) {
                        dst[quant_slot(k)] = src[k];
                    }
                }
                for (uint32_t g = 0; g < blocks; ++g) {
                    auto* dst = data.data() + bytes + quant_tile_index(row, g, blocks) * 4;
                    const auto offset = (from * blocks + g) * 2;
                    copy_plane(dst, scales.data() + offset, 2);
                    copy_plane(dst + 2, biases.data() + offset, 2);
                }
            }
            auto buffer = tensor_graph_take(device.create_graph_buffer(Kind::weight, packed_bytes, data));
            const auto id = resource("Q8 register paired affine planes", packed_bytes, Kind::weight);
            external_.emplace(id, std::move(buffer));
            found = q8_register_paired_planes_.emplace(key, id).first;
        }
        return {read(found->second, 0, bytes), read(found->second, bytes)};
    }

public:
    Id tiled_q8_register(MetalMatvec& device, AffineRegisterInput input,
                         std::span<const AffineProjectionSegment> segments, uint32_t splits,
                         uint32_t output_stride = 0) {
        require((segments.size() == 1 || segments.size() == 3) && splits && std::has_single_bit(splits) &&
                    input.columns / quant_register_unit(GGUF_FMT_AF8G64) >= splits,
                ErrorCode::invalid_argument,
                "Metal Q8 register partition layout");
        GgufDecodeFusedParams p{};
        p.input_size = input.columns;
        p.splits = splits;
        uint32_t cols = 0;
        std::vector<graph::Binding> bindings{read(input.table), read(input.sums)};
        for (size_t i = 0; i < segments.size(); ++i) {
            const auto& segment = segments[i];
            p.cols[i] = segment.rows;
            p.fmt[i] = GGUF_FMT_AF8G64;
            p.offset[i] = cols;
            require(segment.rows <= UINT32_MAX - cols, ErrorCode::bounds, "Metal Q8 register output columns");
            cols += segment.rows;
            const auto planes = tiled_q8_register_planes(device, segment, input.columns);
            bindings.insert(bindings.end(), {planes.codes, planes.metadata});
        }
        p.out_stride = output_stride ? output_stride : cols;
        require(p.out_stride >= cols && p.out_stride % GGUF_TILE_COLUMNS == 0,
                ErrorCode::invalid_argument,
                "Metal Q8 register output stride");
        const uint32_t lanes = (input.tokens - 1) / GGUF_TABLE16_ROWS + 1;
        require(lanes <= 4, ErrorCode::invalid_argument, "Metal Q8 register lane count");
        const uint64_t elements = uint64_t{lanes} * GGUF_TABLE16_ROWS * p.out_stride;
        const auto output = resource("Q8 register BF16 output", elements * 2);
        bindings.push_back(write(output));
        if (splits > 1) {
            bindings.push_back(write(floats(elements * splits, "Q8 register split-K partials")));
            // Each dispatch owns its counters. The last threadgroup resets each tile before dispatch completion.
            const auto tiles = p.out_stride / GGUF_TILE_COLUMNS;
            const auto counter = counters_resource("Q8 register split-K counters", uint64_t{tiles} * sizeof(uint32_t));
            bindings.push_back(update(counter));
        } else {
            // Scratch operands are unused in the unsplit kernel.
            bindings.insert(bindings.end(), {read(input.sums), read(input.sums)});
        }
        const std::array grid{cols / GGUF_TILE_COLUMNS, splits, 1u};
        if (segments.size() == 1) {
            kernel(lanes == 1 ? "tensor_tiled_q8_register" : "tensor_tiled_q8_register_l" + std::to_string(lanes),
                   grid,
                   GGUF_REGISTER_THREADS,
                   bindings,
                   {arg(7, GgufDecodeParams{p.input_size, splits, p.out_stride, 0, 0})});
        } else {
            kernel(lanes == 1 ? "tensor_tiled_q8_register_fused"
                              : "tensor_tiled_q8_register_fused_l" + std::to_string(lanes),
                   grid,
                   GGUF_REGISTER_THREADS,
                   bindings,
                   {arg(11, p)});
        }
        return output;
    }

    Id tiled_q4_register(MetalMatvec& device, Id weights, AffineRegisterInput input, uint32_t rows,
                         std::optional<Id> gate = {}) {
        const uint32_t columns = input.columns, unit = quant_register_unit(GGUF_FMT_AF4G64);
        require(rows && rows % GGUF_TILE_COLUMNS == 0 && columns % unit == 0,
                ErrorCode::unsupported,
                "Metal register Q4 G64 weight format");
        const auto planes = pack_short_expert_planes(device, weights, rows, columns, 1, 4, 64);
        const uint64_t tiles = rows / GGUF_TILE_COLUMNS, elements = uint64_t{GGUF_TABLE16_ROWS} * rows;
        const uint32_t splits =
            DispatchPolicy{device.device_name(), device.gpu_core_count()}.tiled_apple9_register_splits(rows, columns);

        const auto output = resource("Q4 register BF16 output", elements * 2);
        const auto partials = splits > 1 ? write(floats(elements * splits)) : read(input.sums);
        auto counter = read(input.sums);
        if (splits > 1) {
            const uint64_t count_bytes = tiles * sizeof(uint32_t);
            const auto id = counters_resource("Q4 register split-K counters", count_bytes);
            counter = update(id);
        }
        require(!gate || size(*gate) == elements * 2, ErrorCode::invalid_argument, "Metal Q4 register gate shape");
        kernel(gate ? "tensor_tiled_q4_register_up" : "tensor_tiled_q4_register",
               {static_cast<uint32_t>(tiles), splits, 1},
               GGUF_REGISTER_THREADS,
               {read(input.table),
                read(input.sums),
                planes.codes,
                planes.metadata,
                write(output),
                partials,
                counter,
                read(gate.value_or(input.table))},
               {arg(8, GgufDecodeParams{columns, splits, rows, 0, 0})});
        return output;
    }

    // A full Table16 tile, shared uncentered BF16 gain and rounded FP32 side output.
    AffineRegisterInput rms_table16_2048(Id input, Id gain, Id output) {
        constexpr uint32_t width = 2048, rows = GGUF_TABLE16_ROWS;
        require(size(input) == rows * width * sizeof(float) && size(output) == size(input) &&
                    size(gain) == width * sizeof(uint16_t),
                ErrorCode::invalid_argument,
                "Metal Table16 RMS shape");
        const auto tile = tiled_q8_table(rows, width);
        kernel("tensor_rms_table16_2048",
               {rows, 1, 1},
               256,
               {read(input), read(gain), write(output), write(tile.table), write(tile.sums)},
               {});
        return tile;
    }

    AffineRegisterInput tiled_register_prepare_f32(graph::Binding input, uint32_t tokens, uint32_t columns) {
        require(input.bytes == uint64_t{tokens} * columns * sizeof(float),
                ErrorCode::invalid_argument,
                "Metal register FP32 input size");
        const auto table = tiled_q8_table(tokens, columns);
        kernel("tensor_tiled_table16_f32",
               {columns / 32, 1, 1},
               GGUF_REGISTER_THREADS,
               {input, write(table.table), write(table.sums)},
               {arg(3, std::array{columns, tokens})});
        return table;
    }

    Id tiled_q4_prefill(MetalMatvec& device, Id weights, graph::Binding input, uint32_t columns, uint32_t tokens,
                        uint32_t rows, graph::Binding status) {
        require(tokens && rows && rows % GGUF_TILE_COLUMNS == 0 && columns && columns % GGUF_PREFILL_STEP == 0 &&
                    input.bytes == uint64_t{tokens} * columns * sizeof(float) && aligned(input, 16),
                ErrorCode::invalid_argument,
                "Metal prefill Q4 shape");
        constexpr uint32_t block = GGUF_PREFILL_SIMDGROUP_ROWS;
        const uint64_t padded = ((uint64_t{tokens} - 1) / block + 1) * block;
        const auto vectors = padded * columns / 4;
        require(vectors <= UINT32_MAX, ErrorCode::bounds, "Metal prefill Q4 padded input");
        auto packed = padded == tokens ? pack_affine_bf16(input)
                                       : resource("prefill Q4 padded BF16 activations", vectors * 4 * sizeof(uint16_t));
        if (padded != tokens) {
            kernel("tensor_tiled_pack_padded_bf16",
                   {static_cast<uint32_t>((vectors - 1) / 128 + 1), 1, 1},
                   128,
                   {input, write(packed)},
                   {arg(2, std::array{static_cast<uint32_t>(input.bytes / 16), static_cast<uint32_t>(vectors)})});
        }
        const auto planes = pack_short_expert_planes(device, weights, rows, columns, 1, 4, 64);
        const auto output = floats(uint64_t{tokens} * rows, "prefill Q4 projection");
        kernel("tensor_tiled_prefill_q4",
               {(tokens - 1) / GGUF_PREFILL_ROWS + 1, rows / GGUF_TILE_COLUMNS, 1},
               GGUF_PREFILL_THREADS,
               {read(packed), planes.codes, planes.metadata, write(output), status},
               {arg(5, std::array{columns, tokens, rows, 0u})});
        return output;
    }

    void tiled_column(MetalMatvec& device, std::string_view kernel_name, Id input, graph::Binding codes,
                      graph::Binding high, graph::Binding metadata, graph::Binding output, uint32_t tokens,
                      uint32_t rows, uint32_t columns, uint32_t stride, uint32_t bits16) {
        require(tokens && rows && rows % GGUF_TILE_COLUMNS == 0 && columns % 64 == 0 && stride >= rows &&
                    size(input) == uint64_t{tokens} * columns * sizeof(uint16_t),
                ErrorCode::invalid_argument,
                "Metal column projection shape");
        const uint32_t tiles = rows / GGUF_COLUMN_COLUMNS;
        const bool wide = tokens >= 8 && rows >= 8192;
        const bool full = tokens == 8 && rows >= 2048;
        const uint32_t panels =
            (full || tokens == 3) ? 1 : (tokens - 1) / (wide ? GGUF_WIDE_COLUMN_ROWS : GGUF_COLUMN_ROWS) + 1;
        const uint32_t splits =
            DispatchPolicy{device.device_name(), device.gpu_core_count()}.tiled_column_splits(rows, columns, bits16);
        const uint64_t elements = uint64_t{tokens} * rows;
        const auto partials = splits > 1 ? write(floats(elements * splits)) : metadata;
        auto counters = metadata;
        if (splits > 1) {
            const uint64_t bytes = uint64_t{tiles} * panels * sizeof(uint32_t);
            const auto id = counters_resource("column split-K counters", bytes);
            counters = update(id);
        }
        kernel(std::string(kernel_name) + (tokens == 3 ? "_r3"
                                           : full      ? "_r8"
                                           : wide      ? "_wide"
                                                       : ""),
               {tiles, splits, panels},
               GGUF_COLUMN_THREADS,
               {read(input), codes, high, metadata, output, partials, counters},
               {arg(7, std::array{tokens, columns, rows, splits}), arg(8, stride)});
    }

    Id tiled_q8_columns(MetalMatvec& device, Id input, std::span<const AffineProjectionSegment> segments,
                        uint32_t tokens, uint32_t columns, uint32_t stride, bool pad = false, bool hyper_low = false) {
        require(!segments.empty() && stride, ErrorCode::invalid_argument, "Metal Q8 column segments");
        const uint64_t elements = uint64_t{pad ? std::max(tokens, GGUF_TABLE16_ROWS) : tokens} * stride;
        const auto output = resource("Q8 column BF16 output", elements * sizeof(uint16_t));
        // The MPP tile matches the column kernel's eight equal K partitions.
        // Keep other widths, split-K and fused activation epilogues on their original paths.
        const bool mpp = tokens == 8 && !hyper_low && device.apple_gpu_family() == 9 &&
                         size(input) == uint64_t{tokens} * columns * sizeof(uint16_t) &&
                         ((segments.size() == 1 && columns == 4096 && stride == 2048) ||
                          (segments.size() == 3 && columns == 2048 && (stride == 12544 || stride == 9216)));
        if (segments.size() == 1) {
            const auto& segment = segments.front();
            require(segment.rows <= stride, ErrorCode::invalid_argument, "Metal Q8 column stride");
            const auto planes = tiled_q8_register_planes(device, segment, columns);
            if (mpp && segment.rows == stride &&
                DispatchPolicy{device.device_name(), device.gpu_core_count()}.tiled_column_splits(
                    stride, columns, 136) == 1) {
                GgufColumnFusedParams p{};
                p.rows = tokens;
                p.input_size = columns;
                p.out_stride = p.cols[0] = stride;
                p.splits = 1;
                kernel("tensor_q8_mpp_r8",
                       {stride / 16, 1, 1},
                       256,
                       {read(input),
                        planes.codes,
                        planes.metadata,
                        planes.codes,
                        planes.metadata,
                        planes.codes,
                        planes.metadata,
                        write(output)},
                       {arg(8, p)});
                return output;
            }
            tiled_column(device,
                         hyper_low ? "tensor_tiled_q8_column_low" : "tensor_tiled_q8_column_bf16",
                         input,
                         planes.codes,
                         planes.codes,
                         planes.metadata,
                         write(output),
                         tokens,
                         segment.rows,
                         columns,
                         stride,
                         136);
            return output;
        }
        require(segments.size() == 3 && !hyper_low && stride % GGUF_TILE_COLUMNS == 0,
                ErrorCode::invalid_argument,
                "Metal Q8 fused column shape");
        GgufColumnFusedParams p{};
        p.rows = tokens;
        p.input_size = columns;
        p.out_stride = stride;
        std::vector<graph::Binding> bindings{read(input)};
        uint32_t offset = 0;
        for (size_t i = 0; i < segments.size(); ++i) {
            const auto& segment = segments[i];
            require(segment.rows <= stride - offset && segment.rows % GGUF_TILE_COLUMNS == 0,
                    ErrorCode::invalid_argument,
                    "Metal Q8 fused column stride");
            p.cols[i] = segment.rows;
            p.offset[i] = offset;
            offset += segment.rows;
            const auto planes = tiled_q8_register_planes(device, segment, columns);
            bindings.insert(bindings.end(), {planes.codes, planes.metadata});
        }
        p.splits =
            DispatchPolicy{device.device_name(), device.gpu_core_count()}.tiled_column_splits(offset, columns, 136);
        if (mpp && p.splits == 1) {
            bindings.push_back(write(output));
            kernel("tensor_q8_mpp_r8", {offset / 16, 1, 1}, 256, bindings, {arg(8, p)});
            return output;
        }
        const bool wide = tokens >= 8;
        const auto panels = tokens == 8 ? 1 : (tokens - 1) / (wide ? GGUF_WIDE_COLUMN_ROWS : GGUF_COLUMN_ROWS) + 1;
        const auto tiles = stride / GGUF_COLUMN_COLUMNS;
        auto partials = read(input), counters = read(input);
        if (p.splits > 1) {
            const auto bytes = uint64_t{panels} * tiles * 4;
            const auto counter = counters_resource("fused column split-K counters", bytes);
            partials = write(floats(uint64_t{tokens} * stride * p.splits));
            counters = update(counter);
        }
        bindings.insert(bindings.end(), {write(output), partials, counters});
        kernel(tokens == 8 ? "tensor_tiled_q8_column_fused_r8"
               : wide      ? "tensor_tiled_q8_column_fused_wide"
                           : "tensor_tiled_q8_column_fused",
               {offset / GGUF_COLUMN_COLUMNS, p.splits, panels},
               GGUF_COLUMN_THREADS,
               bindings,
               {arg(10, p)});
        return output;
    }

    void tiled_hc_column_mix(MetalMatvec& device, Id weights, Id input, Id normalized, Id output, uint32_t tokens,
                             uint32_t hidden, uint32_t rank, bool bf16_output) {
        require(tokens && tokens <= 16 && hidden % GGUF_COLUMN_COLUMNS == 0 &&
                    size(input) == uint64_t{tokens} * rank * 2 && size(normalized) == uint64_t{tokens} * hidden * 8 &&
                    size(output) == uint64_t{tokens} * hidden * (bf16_output ? 2 : 4),
                ErrorCode::invalid_argument,
                "Metal HC column shape");
        const auto planes = tiled_q8_register_planes(device, {weights, 4 * hidden, {}}, rank);
        const bool four_rows = tokens == 8 && rank == 32 * GGUF_COLUMN_SPLITS;
        const bool three_rows = tokens == 3 && rank == 32 * GGUF_COLUMN_SPLITS && hidden == 2048;
        const auto panel = three_rows ? 3u : four_rows ? 4u : GGUF_COLUMN_ROWS;
        const auto name =
            three_rows
                ? (bf16_output ? "tensor_tiled_hc_column_mix_bf16_r3_w2048" : "tensor_tiled_hc_column_mix_r3_w2048")
            : four_rows && hidden == 2048
                ? (bf16_output ? "tensor_tiled_hc_column_mix_bf16_r8_w2048" : "tensor_tiled_hc_column_mix_r8_w2048")
            : four_rows ? (bf16_output ? "tensor_tiled_hc_column_mix_bf16_r8" : "tensor_tiled_hc_column_mix_r8")
                        : (bf16_output ? "tensor_tiled_hc_column_mix_bf16" : "tensor_tiled_hc_column_mix");
        kernel(name,
               {hidden / GGUF_COLUMN_COLUMNS, (tokens + panel - 1) / panel, 1},
               GGUF_COLUMN_THREADS,
               {read(input), planes.codes, planes.metadata, read(normalized), write(output)},
               {arg(5, std::array{rank, hidden, tokens})});
    }

    Id tiled_q8_column(MetalMatvec& device, Id weights, Id input, uint32_t rows, uint32_t columns, uint32_t tokens) {
        const auto bf16 = tiled_q8_columns(
            device, input, std::array{AffineProjectionSegment{weights, rows, {}}}, tokens, columns, rows);
        const auto output = floats(uint64_t{tokens} * rows, "Widened column output");
        kernel("tensor_tiled_qsa_widen",
               {(tokens * rows - 1) / 128 + 1, 1, 1},
               128,
               {read(bf16), write(output)},
               {arg(2, tokens * rows)});
        return output;
    }

    /** @brief Apple9's calibrated staged plan for 33--128 BF16 rows.
     * Two row groups share one dispatch beyond 64 rows, each with independent split counters.
     */
    Id tiled_staged_q8(MetalMatvec& device, Id input, std::span<const AffineProjectionSegment> segments,
                       uint32_t columns, uint32_t tokens, uint32_t stride) {
        require(tokens && tokens <= GGUF_STAGED_ROWS && !segments.empty() && segments.size() <= 3 &&
                    size(input) == uint64_t{tokens} * columns * 2,
                ErrorCode::invalid_argument,
                "Metal staged Q8 shape");
        const uint32_t groups = tokens <= 64 ? 1 : 2;
        const uint32_t half = (tokens + groups - 1) / groups;
        const uint32_t tile = half <= 8 ? 8 : half <= 16 ? 16 : half <= 32 ? 32 : half <= 48 ? 48 : 64;
        const uint32_t padded = groups * tile;
        const auto x = padded == tokens ? input : resource("Padded staged BF16 rows", uint64_t{padded} * columns * 2);
        if (x != input) {
            zero(x);
            copy(input, x, size(input));
        }
        GgufDecodeFusedParams p{};
        p.input_size = columns;
        p.out_stride = stride;
        const auto first = tiled_q8_register_planes(device, segments.front(), columns);
        std::array<AffineTilePlanes, 3> planes{first, first, first};
        uint32_t projected = 0;
        for (size_t i = 0; i < segments.size(); ++i) {
            require(
                segments[i].rows && segments[i].rows % 64 == 0, ErrorCode::invalid_argument, "Metal staged Q8 columns");
            p.cols[i] = segments[i].rows;
            p.fmt[i] = GGUF_FMT_AF8G64;
            p.offset[i] = projected;
            projected += p.cols[i];
            planes[i] = tiled_q8_register_planes(device, segments[i], columns);
        }
        require(stride >= projected && stride % 64 == 0, ErrorCode::invalid_argument, "Metal staged output stride");
        p.splits = DispatchPolicy{device.device_name(), device.gpu_core_count()}.staged_splits(
            uint64_t{groups} * projected / 64, columns);
        const auto output = resource("Staged Q8 BF16 output", uint64_t{padded} * stride * 2);
        const auto partials = p.splits > 1 ? write(floats(uint64_t{padded} * stride * p.splits)) : read(input);
        auto counter = read(input);
        if (p.splits > 1) {
            const uint64_t bytes = uint64_t{groups} * (stride / 64) * 4;
            const auto counters = counters_resource("Staged Q8 split counters", bytes);
            counter = update(counters);
        }
        kernel("tensor_tiled_q8_staged_m" + std::to_string(tile),
               {projected / 64, p.splits, groups},
               64,
               {read(x),
                planes[0].codes,
                planes[0].metadata,
                planes[1].codes,
                planes[1].metadata,
                planes[2].codes,
                planes[2].metadata,
                write(output),
                partials,
                counter},
               {arg(10, p)});
        return output;
    }

    /** @brief Shared affine Q8 plan, including prompt tails and ordinary decode batches. */
    Id tiled_project_q8(MetalMatvec& device, Id input, std::span<const AffineProjectionSegment> segments,
                        uint32_t columns, uint32_t tokens, uint32_t stride, graph::Binding status,
                        bool bf16_output = true, Bf16ProjectionStorage storage = Bf16ProjectionStorage::compact) {
        require(tokens && !segments.empty() && (bf16_output || storage == Bf16ProjectionStorage::compact),
                ErrorCode::invalid_argument,
                "Metal Q8 projection plan");
        uint32_t rows = 0;
        for (const auto& segment : segments) {
            rows += segment.rows;
        }
        Id output;
        if (tokens <= GGUF_COLUMN_ROWS) {
            output = tiled_q8_columns(device, input, segments, tokens, columns, stride);
        } else if (tokens <= 32 && device.apple_gpu_family() == 9) {
            output = tiled_q8_register(
                device,
                tiled_q8_prepare(input, tokens, columns),
                segments,
                DispatchPolicy{device.device_name(), device.gpu_core_count()}.tiled_apple9_register_splits(rows,
                                                                                                           columns),
                stride);
        } else if (tokens <= GGUF_STAGED_ROWS && device.apple_gpu_family() == 9) {
            output = tiled_staged_q8(device, input, segments, columns, tokens, stride);
        } else {
            return tiled_prefill_q8(device, input, segments, columns, tokens, status, false, bf16_output, stride);
        }
        // A row-count-aware consumer can read the live prefix directly from
        // the padded allocation; retain its capacity instead of copying it.
        return bf16_output
                   ? (storage == Bf16ProjectionStorage::retained ? output : trim_tiled_bf16(output, tokens, stride))
                   : widen_tiled_q8_rows(output, tokens, stride);
    }

    Id tiled_prefill_q8(MetalMatvec& device, Id input, std::span<const AffineProjectionSegment> segments,
                        uint32_t columns, uint32_t rows, graph::Binding status, bool low = false, bool bf16 = false,
                        uint32_t stride = 0) {
        require(rows && !segments.empty() && segments.size() <= 3 && columns % 128 == 0 &&
                    size(input) == uint64_t{rows} * columns * 2,
                ErrorCode::invalid_argument,
                "Metal prefill Q8 input shape");
        GgufPrefillSegmentsParams params{};
        params.input_size = columns;
        params.rows = rows;
        const auto first = tiled_q8_register_planes(device, segments.front(), columns);
        std::array<AffineTilePlanes, 3> planes{first, first, first};
        for (size_t i = 0; i < segments.size(); ++i) {
            const auto& segment = segments[i];
            require(
                segment.rows && segment.rows % 64 == 0, ErrorCode::invalid_argument, "Metal prefill Q8 segment shape");
            if (i) {
                planes[i] = tiled_q8_register_planes(device, segment, columns);
            }
            params.cols[i] = segment.rows;
            params.offset[i] = params.out_stride;
            params.out_stride += segment.rows;
        }
        const uint32_t projected = params.out_stride;
        const uint32_t row_tiles = (rows - 1) / GGUF_PREFILL_ROWS + 1;
        const bool narrow = DispatchPolicy{device.device_name(), device.gpu_core_count()}.narrow_prefill(
            device.apple_gpu_family(), rows, columns, projected, low);
        const auto tile = narrow ? GGUF_PREFILL_NARROW_COLUMNS : GGUF_TILE_COLUMNS;
        if (stride) {
            require(
                stride >= projected && stride % 64 == 0, ErrorCode::invalid_argument, "Metal prefill Q8 output stride");
            params.out_stride = stride;
        }
        const auto output =
            resource("prefill Q8 projection", uint64_t{rows} * params.out_stride * (low || bf16 ? 2 : 4));
        const char* kernel_name = low ? (narrow ? "tensor_tiled_prefill_q8_low_n32" : "tensor_tiled_prefill_q8_low")
                                  : bf16
                                      ? (narrow ? "tensor_tiled_prefill_q8_bf16_n32" : "tensor_tiled_prefill_q8_bf16")
                                      : (narrow ? "tensor_tiled_prefill_q8_n32" : "tensor_tiled_prefill_q8");
        kernel(kernel_name,
               {row_tiles, projected / tile, 1},
               GGUF_PREFILL_THREADS,
               {read(input),
                planes[0].codes,
                planes[0].metadata,
                planes[1].codes,
                planes[1].metadata,
                planes[2].codes,
                planes[2].metadata,
                write(output),
                status},
               {arg(9, params)});
        return output;
    }

    void tiled_prefill_hc_mix(MetalMatvec& device, Id weights, Id low, Id normalized, Id output,
                              std::optional<Id> packed, uint32_t hidden, uint32_t rank, uint32_t tokens) {
        require(tokens && hidden && hidden % 64 == 0 && rank % 64 == 0 && size(low) >= uint64_t{tokens} * rank * 2 &&
                    size(normalized) == uint64_t{tokens} * hidden * 8 &&
                    size(output) == uint64_t{tokens} * hidden * 4 &&
                    (!packed || size(*packed) == uint64_t{tokens} * hidden * 2),
                ErrorCode::invalid_argument,
                "Metal prefill HC mix shape");
        const auto planes = pack_tiled_affine_planes(device, weights, hidden * 4, rank);
        kernel("tensor_tiled_prefill_hyper_mix",
               {(tokens - 1) / GGUF_PREFILL_ROWS + 1, hidden / 16, 1},
               GGUF_PREFILL_THREADS,
               {read(low),
                planes.codes,
                planes.metadata,
                read(normalized),
                write(output),
                packed ? write(*packed) : read(normalized)},
               {arg(6, std::array{rank, tokens, hidden * 4, static_cast<uint32_t>(packed.has_value())})});
    }

    Id swiglu_bf16(Id gate, Id up, bool bf16_activations = false) {
        const auto bytes = size(gate);
        require(bytes == size(up) && bytes % 2 == 0 && bytes / 2 <= UINT32_MAX,
                ErrorCode::invalid_argument,
                "Metal BF16 SwiGLU shape");
        const auto output = resource("BF16 SwiGLU output", bytes);
        const auto elements = static_cast<uint32_t>(bytes / 2);
        kernel("tensor_swiglu_bf16",
               {(elements - 1) / 128 + 1, 1, 1},
               128,
               {read(gate), read(up), write(output)},
               {arg(3, elements), arg(4, static_cast<uint32_t>(bf16_activations))});
        return output;
    }

    /** @brief Lower dense or routed MLX affine projections without materializing decoded weights. */
    void affine_project(Id weights, graph::Binding input, graph::Binding output, graph::Binding status,
                        Bf16ProjectionShape shape, std::optional<Id> ids = {},
                        std::optional<std::array<graph::Binding, 2>> second = {}, bool scaled_silu = false,
                        std::optional<Id> second_ids = {}) {
        const auto& source = *weights_.at(weights);
        const auto& q = *source.affine;
        const auto rows = uint64_t{shape.rows} * shape.experts;
        const auto slots = shape.slots;
        const auto coefficient_size = type_info(q.scales.dtype).block_bytes;
        const auto inputs = second ? 1u : shape.tokens;
        require(shape.tokens && (ids || shape.tokens == 1 || shape.tokens == 2 || shape.tokens == 4) &&
                    aligned(input, 16) && shape.columns == source.shape[0] && shape.rows == source.shape[1] &&
                    (source.shape.size() == 3 ? source.shape[2] : 1) == shape.experts &&
                    source.bytes == rows * shape.columns * q.bits / 8 &&
                    q.scales.bytes == rows * (shape.columns / q.group_size) * coefficient_size &&
                    q.biases.bytes == q.scales.bytes && q.scales.dtype == q.biases.dtype &&
                    input.bytes == uint64_t{inputs} * shape.columns * 4 * (shape.per_slot_input ? slots : 1) &&
                    output.bytes == uint64_t{inputs} * slots * shape.rows * 4 &&
                    (!second || (shape.tokens == 2 && static_cast<bool>(second_ids) == static_cast<bool>(ids) &&
                                 aligned((*second)[0], 16) && (*second)[0].bytes == input.bytes &&
                                 (*second)[1].bytes == output.bytes)) &&
                    (!ids || size(*ids) == uint64_t{inputs} * slots * 4) &&
                    (!second_ids || (second && size(*second_ids) == uint64_t{slots} * 4)) &&
                    (ids || (slots == 1 && shape.experts == 1)),
                ErrorCode::invalid_argument,
                "Metal Tensor affine projection layout");
        const auto scale = weight(description.resources[weights].label + ".scales", q.scales);
        const auto bias = weight(description.resources[weights].label + ".biases", q.biases);
        const auto format = q.scales.dtype == DType::bf16 ? 0u : q.scales.dtype == DType::f16 ? 1u : 2u;
        const auto params = std::array{shape.rows,
                                       shape.columns,
                                       q.group_size,
                                       shape.tokens,
                                       slots,
                                       shape.experts,
                                       static_cast<uint32_t>(shape.per_slot_input),
                                       format,
                                       static_cast<uint32_t>(ids.has_value()),
                                       static_cast<uint32_t>(scaled_silu)};
        if (second_ids) {
            kernel("tensor_affine_routed_pair_q" + std::to_string(q.bits),
                   {(shape.rows + 15) / 16, 2, slots},
                   128,
                   {read(weights),
                    read(scale),
                    read(bias),
                    input,
                    output,
                    status,
                    (*second)[0],
                    (*second)[1],
                    read(*ids),
                    read(*second_ids)},
                   {arg(10, params)});
            return;
        }
        if (second) {
            const bool narrow_q8 = q.bits == 8 && shape.columns >= 4096 && shape.rows <= 256;
            const uint32_t tile_rows = narrow_q8 ? 4 : 16;
            kernel("tensor_affine_pair_q" + std::to_string(q.bits) + (narrow_q8 ? "_narrow" : ""),
                   {(shape.rows - 1) / tile_rows + 1, 1, 1},
                   128,
                   {read(weights), read(scale), read(bias), input, output, status, (*second)[0], (*second)[1]},
                   {arg(8, params)});
            return;
        }
        kernel("tensor_affine_project_q" + std::to_string(q.bits),
               {(shape.rows + 15) / 16, ids ? shape.tokens : 1u, slots},
               128,
               {read(weights), read(scale), read(bias), input, output, status, ids ? read(*ids) : input},
               {arg(7, params)});
    }

    void project_pair(Id weights, std::array<Id, 2> inputs, std::array<Id, 2> outputs, graph::Binding status,
                      uint32_t rows, uint32_t columns) {
        if (is_affine(weights)) {
            affine_project(weights,
                           read(inputs[0]),
                           write(outputs[0]),
                           status,
                           {rows, columns, 2, 1, 1, false},
                           {},
                           std::array{read(inputs[1]), write(outputs[1])});
        } else {
            bf16_project_pair(weights, inputs, outputs, status, rows, columns);
        }
    }

    struct ShortAffineOutput {
        Id weights{};
        uint32_t rows{};
        std::array<graph::Binding, 3> outputs;
        DType result_precision = DType::f32;
    };

    [[nodiscard]]
    bool supports_short_affine_q8(Id id, uint32_t rows, uint32_t columns) const {
        const auto& w = *weights_.at(id);
        return (columns == 2048 || columns == 4096) && rows && rows % 8 == 0 && rows <= UINT32_MAX / columns &&
               w.shape.size() == 2 && w.shape[0] == columns && w.shape[1] == rows && w.affine && w.affine->bits == 8 &&
               w.affine->group_size == 64 && w.affine->scales.dtype == DType::bf16 &&
               w.affine->biases.dtype == DType::bf16;
    }

    /** @brief Project one to three rows through up to four Q8 affine matrices in one dispatch.
     * Buffers and accumulators use FP32. A projection can round its result to BF16 on write.
     */
    void short_affine_q8(std::span<const graph::Binding> inputs, std::span<const ShortAffineOutput> projections,
                         graph::Binding status, uint32_t columns) {
        require(!inputs.empty() && inputs.size() <= 3 && !projections.empty() && projections.size() <= 4 &&
                    status.bytes == sizeof(uint32_t),
                ErrorCode::invalid_argument,
                "Metal short affine projection count");
        const auto tokens = static_cast<uint32_t>(inputs.size());
        std::array<graph::Binding, 28> resources;
        for (size_t i = 0; i < 3; ++i) {
            const auto input = inputs[std::min(i, inputs.size() - 1)];
            require(input.bytes == uint64_t{columns} * sizeof(float) && aligned(input, 16),
                    ErrorCode::invalid_argument,
                    "Metal short affine input layout");
            resources[i] = input;
        }
        resources[3] = status;
        std::array<uint32_t, 4> boundaries{}, tiles{};
        uint32_t groups = 0, bf16_results = 0;
        for (size_t i = 0; i < projections.size(); ++i) {
            const auto& projection = projections[i];
            require(supports_short_affine_q8(projection.weights, projection.rows, columns) &&
                        (projection.result_precision == DType::f32 || projection.result_precision == DType::bf16),
                    ErrorCode::invalid_argument,
                    "Metal short affine matrix layout");
            if (projection.result_precision == DType::bf16) {
                bf16_results |= uint32_t{1} << i;
            }
            const auto a = affine_matrix(projection.weights, projection.rows, columns, 1);
            const auto slot = 4 + 6 * i;
            resources[slot] = read(align_weight(projection.weights, 4));
            resources[slot + 1] = read(align_weight(a.scale, 2));
            resources[slot + 2] = read(align_weight(a.bias, 2));
            for (size_t t = 0; t < 3; ++t) {
                const auto output = projection.outputs[std::min(t, inputs.size() - 1)];
                require(output.bytes == uint64_t{projection.rows} * sizeof(float) && aligned(output, 4),
                        ErrorCode::invalid_argument,
                        "Metal short affine output layout");
                resources[slot + 3 + t] = output;
            }
            const uint32_t tile = projection.rows <= 256 ? 2 : columns == 4096 && tokens == 2 ? 4 : 8;
            tiles[i] = tile;
            groups += projection.rows / tile;
            boundaries[i] = groups;
        }
        for (size_t i = projections.size(); i < 4; ++i) {
            std::copy_n(resources.begin() + 4, 6, resources.begin() + 4 + 6 * i);
            boundaries[i] = groups;
            tiles[i] = tiles[0];
        }
        const std::array shape{columns, tokens, bf16_results, 0u};
        kernel("tensor_affine_short_q8",
               {groups, 1, 1},
               64,
               resources,
               {arg(28, boundaries), arg(29, tiles), arg(30, shape)});
    }

    /** @brief Apply the single-row Q8 reduction to a packed activation batch. */
    void short_affine_q8_packed(Id weights, Id input, Id output, graph::Binding status, uint32_t rows, uint32_t columns,
                                uint32_t tokens) {
        require(supports_short_affine_q8(weights, rows, columns) && tokens &&
                    size(input) == uint64_t{tokens} * columns * sizeof(float) && aligned(read(input), 16) &&
                    size(output) == uint64_t{tokens} * rows * sizeof(float) && status.bytes == sizeof(uint32_t),
                ErrorCode::invalid_argument,
                "Metal short affine packed layout");
        const auto a = affine_matrix(weights, rows, columns, 1);
        kernel("tensor_affine_short_q8_packed",
               {rows / 4, tokens, 1},
               128,
               {read(align_weight(weights, 4)),
                read(align_weight(a.scale, 2)),
                read(align_weight(a.bias, 2)),
                read(input),
                write(output),
                status},
               {arg(6, std::array{columns, rows})});
    }

    struct ShortAffineMatrix {
        Id weights;
        uint32_t rows;
        Id output;
    };

    /** @brief Project four FP32 rows through up to four Q8 matrices with packed FP32 outputs.
     * With a device, cache combined BF16 scale/bias, interleaved with Q8 codes for K2048.
     */
    void short_affine_q8_four(const std::array<graph::Binding, 4>& inputs,
                              std::span<const ShortAffineMatrix> projections, graph::Binding status, uint32_t columns,
                              MetalMatvec* device = nullptr) {
        require(!projections.empty() && projections.size() <= 4 && status.bytes == sizeof(uint32_t),
                ErrorCode::invalid_argument,
                "Metal four-row affine projection count");
        const bool packed_weights = device && columns == 2048;
        std::array<graph::Binding, 21> resources;
        for (size_t t = 0; t < inputs.size(); ++t) {
            require(inputs[t].bytes == uint64_t{columns} * sizeof(float) && aligned(inputs[t], 16),
                    ErrorCode::invalid_argument,
                    "Metal four-row affine input layout");
            resources[t] = inputs[t];
        }
        resources[4] = status;
        std::array<uint32_t, 4> boundaries{}, widths{}, tiles{};
        uint32_t groups = 0;
        for (size_t i = 0; i < projections.size(); ++i) {
            const auto& [weights, rows, output] = projections[i];
            require(supports_short_affine_q8(weights, rows, columns) &&
                        size(output) == uint64_t{rows} * inputs.size() * sizeof(float),
                    ErrorCode::invalid_argument,
                    "Metal four-row affine matrix layout");
            const auto a = affine_matrix(weights, rows, columns, 1);
            const auto slot = 5 + 4 * i;
            if (packed_weights) {
                const auto packed = read(pack_q8_k2048_weights(*device, weights, a));
                std::fill_n(resources.begin() + slot, 3, packed);
            } else if (device) {
                resources[slot] = read(align_weight(weights, 8));
                const auto coefficients = read(pack_q8_coefficients(*device, weights, a));
                resources[slot + 1] = coefficients;
                resources[slot + 2] = coefficients;
            } else {
                resources[slot] = read(align_weight(weights, 4));
                resources[slot + 1] = read(align_weight(a.scale, 2));
                resources[slot + 2] = read(align_weight(a.bias, 2));
            }
            resources[slot + 3] = write(output);
            widths[i] = rows;
            tiles[i] = rows <= 256 ? 2 : 8;
            groups += rows / tiles[i];
            boundaries[i] = groups;
        }
        for (size_t i = projections.size(); i < boundaries.size(); ++i) {
            std::copy_n(resources.begin() + 5, 4, resources.begin() + 5 + 4 * i);
            boundaries[i] = groups;
            widths[i] = widths[0];
            tiles[i] = tiles[0];
        }
        auto function = "tensor_affine_short_q8_four";
        uint32_t threads = 64;
        if (packed_weights) {
            if (const bool two_wide_two_narrow = projections.size() == 4 && tiles == std::array{8u, 8u, 2u, 2u};
                two_wide_two_narrow) {
                groups *= 2;
                for (size_t i = 0; i < tiles.size(); ++i) {
                    boundaries[i] *= 2;
                    tiles[i] /= 2;
                }
                if (DispatchPolicy{device->device_name(), device->gpu_core_count()}.apple9_register()) {
                    // Each SIMD group handles two activation rows over the same output tile.
                    function = "tensor_affine_short_q8_four_packed_coefficients_k2048_ordered_dot";
                } else {
                    threads = 32;
                    function = "tensor_affine_short_q8_four_packed_coefficients_k2048_simd32";
                }
            } else {
                function = "tensor_affine_short_q8_four_packed_coefficients_k2048";
            }
        } else if (device) {
            function = "tensor_affine_short_q8_four_packed_coefficients";
        }
        kernel(function,
               {groups, 1, 1},
               threads,
               resources,
               {arg(21, boundaries), arg(22, widths), arg(23, tiles), arg(24, columns)});
    }

    /** @brief Project four packed FP32 rows directly into independent FP32 output rows. */
    std::array<Id, 4>
    short_affine_q8_four_rows(Id weights, Id input, graph::Binding status, uint32_t rows, uint32_t columns) {
        const auto bytes = uint64_t{columns} * sizeof(float);
        require(size(input) == 4 * bytes, ErrorCode::invalid_argument, "Metal packed four-row affine layout");
        return short_affine_q8_four_rows(weights,
                                         {read(input, 0, bytes),
                                          read(input, bytes, bytes),
                                          read(input, 2 * bytes, bytes),
                                          read(input, 3 * bytes, bytes)},
                                         status,
                                         rows,
                                         columns);
    }

    /** @brief Apply one ordered Q8 projection to four independent FP32 rows. */
    std::array<Id, 4> short_affine_q8_four_rows(Id weights, std::array<graph::Binding, 4> inputs, graph::Binding status,
                                                uint32_t rows, uint32_t columns) {
        require(supports_short_affine_q8(weights, rows, columns) && status.bytes == sizeof(uint32_t),
                ErrorCode::invalid_argument,
                "Metal four-row affine shape");
        for (const auto& input : inputs) {
            require(input.bytes == uint64_t{columns} * sizeof(float) && aligned(input, 16),
                    ErrorCode::invalid_argument,
                    "Metal four-row affine input layout");
        }
        const auto affine = affine_matrix(weights, rows, columns, 1);
        const std::array outputs{floats(rows), floats(rows), floats(rows), floats(rows)};
        const uint32_t tile = rows <= 256 ? 2 : columns == 4096 ? 4 : 8;
        kernel("tensor_affine_short_q8_four_rows",
               {rows / tile, 1, 1},
               64,
               {read(align_weight(weights, 4)),
                read(align_weight(affine.scale, 2)),
                read(align_weight(affine.bias, 2)),
                inputs[0],
                inputs[1],
                inputs[2],
                inputs[3],
                status,
                write(outputs[0]),
                write(outputs[1]),
                write(outputs[2]),
                write(outputs[3])},
               {arg(12, std::array{columns, tile})});
        return outputs;
    }

    struct GdnProjectedRow {
        Id qkv, z, alpha, beta;
    };

    GdnProjectedRow
    unpack_tiled_gdn_projection(Id bf16, uint32_t tokens, uint32_t qkv, uint32_t z, uint32_t gates, uint32_t stride) {
        const uint32_t columns = qkv + z + 2 * gates;
        require(columns <= stride && tokens <= GGUF_TABLE16_ROWS && qkv && z && gates && tokens &&
                    size(bf16) == uint64_t{GGUF_TABLE16_ROWS} * stride * 2,
                ErrorCode::invalid_argument,
                "Metal packed GDN BF16 projection shape");
        const GdnProjectedRow output{floats(uint64_t{tokens} * qkv),
                                     floats(uint64_t{tokens} * z),
                                     floats(uint64_t{tokens} * gates),
                                     floats(uint64_t{tokens} * gates)};
        kernel("tensor_tiled_q8_unpack_gdn",
               {(columns - 1) / 128 + 1, tokens, 1},
               128,
               {read(bf16), write(output.qkv), write(output.z), write(output.alpha), write(output.beta)},
               {arg(5, std::array{qkv, z, gates, stride})});
        return output;
    }

    struct GdnState {
        Id convolution, recurrent, active_bank;
    };

    struct GdnWeights {
        Id convolution, dt_bias, log_decay, norm;
    };

    struct GdnTreeTape {
        Id storage, decision;
        static constexpr uint32_t rows = 16;
        static constexpr uint64_t bytes(uint64_t q, uint64_t v) {
            const auto channels = (2 * q + v) * 128;
            // Match tensor_gdn_tree_slot: history, BF16 input, normalized K/V and gates.
            return 2 * (3 * channels * 4 + rows * (channels * 2 + (q + v) * 128 * 2 + 2 * v * 4));
        }
    };

    Id gdn_tree_tape(GdnProjectedRow input, GdnState state, GdnWeights weights, uint32_t tokens, uint32_t q, uint32_t v,
                     graph::Binding status, GdnTreeTape tape, Id tree) {
        validate_gdn_state(state, weights, q, v, status, true, true);
        const auto stride = ((uint64_t{q} + v) * 256 + 2 * v + 255) & ~uint64_t{255};
        require(tokens && tokens <= GdnTreeTape::rows && size(tree) == tokens * 16 &&
                    size(input.qkv) == std::max(tokens, GGUF_TABLE16_ROWS) * stride * sizeof(uint16_t) &&
                    size(tape.storage) == GdnTreeTape::bytes(q, v) && size(tape.decision) == 4,
                ErrorCode::invalid_argument,
                "Metal GDN tree tape shape");
        const auto output = resource("GDN tree BF16 output", uint64_t{tokens} * v * 128 * sizeof(uint16_t));
        kernel(tokens <= 8 ? "tensor_gdn_tree_tape_8" : "tensor_gdn_tree_tape_16",
               {v, 1, 1},
               512,
               {read(input.qkv),
                read(weights.convolution),
                read(state.convolution),
                read(weights.dt_bias),
                read(tiled_gdn_decay(weights.log_decay, v)),
                read(weights.norm),
                update(state.recurrent),
                read(state.active_bank),
                status,
                write(output),
                update(tape.storage),
                read(tape.decision),
                read(tree)},
               {arg(13, std::array{q, v / q, v, tokens})});
        return output;
    }

    // The caller clears the shared decision once all layers have consumed it.
    void materialize_gdn_tree(GdnState state, GdnTreeTape tape, uint32_t q, uint32_t v, graph::Binding status) {
        require(q && v && v % q == 0 && size(tape.storage) == GdnTreeTape::bytes(q, v) && size(tape.decision) == 4 &&
                    size(state.convolution) == (2ull * q + v) * 128 * 12 &&
                    size(state.recurrent) == 2ull * v * 128 * 128 * 4 && size(state.active_bank) == v * 4,
                ErrorCode::invalid_argument,
                "Metal GDN tree state shape");
        kernel("tensor_gdn_materialize_tree",
               {v, 1, 1},
               512,
               {read(tape.storage),
                read(tape.decision),
                update(state.convolution),
                update(state.recurrent),
                read(state.active_bank),
                status},
               {arg(6, std::array{q, v / q, v})});
    }

    struct GdnRetained {
        Id keys, values, gates, count;
        uint32_t capacity;
    };

    struct GdnVerification {
        GdnState state;
        std::array<graph::Binding, 3> projected_qkv;
        Id keys, values, gates;
        uint32_t query_heads, value_heads, width;
        bool bf16_math;
        std::optional<Id> packed_qkv;
        std::optional<GdnRetained> retained;
        bool fused_bf16 = false;
        bool simd_scan = false;
    };

    void validate_gdn_state(GdnState state, GdnWeights weights, uint32_t query_heads, uint32_t value_heads,
                            graph::Binding status, bool double_bank, bool tiled_decay = false) const {
        const uint64_t values = uint64_t{value_heads} * 128;
        const uint64_t channels = (uint64_t{query_heads} * 2 + value_heads) * 128;
        const uint64_t bank_bytes = values * 128 * sizeof(float);
        const auto state_bytes = size(state.recurrent);
        require(query_heads && value_heads && value_heads % query_heads == 0 && values * 128 <= UINT32_MAX &&
                    size(weights.convolution) == channels * 8 && size(state.convolution) == channels * 12 &&
                    ((!double_bank && state_bytes == bank_bytes) || state_bytes == 2 * bank_bytes) &&
                    aligned(update(state.recurrent), 16) && size(state.active_bank) == value_heads * sizeof(uint32_t) &&
                    size(weights.dt_bias) == value_heads * 2ull &&
                    (size(weights.log_decay) == value_heads * 2ull ||
                     (tiled_decay && size(weights.log_decay) == value_heads * 4ull)) &&
                    size(weights.norm) == 256 && status.bytes == sizeof(uint32_t),
                ErrorCode::invalid_argument,
                "Metal GDN verification state layout");
    }

    GdnVerification gdn_verification_f32(GdnState state, GdnWeights weights, uint32_t query_heads, uint32_t value_heads,
                                         uint32_t width, graph::Binding status, bool bf16_math,
                                         bool save_full_window = false, bool tiled_decay = false) {
        validate_gdn_state(state, weights, query_heads, value_heads, status, true, tiled_decay);
        const uint64_t values = uint64_t{value_heads} * 128;
        const auto replay_rows = save_full_window ? width : std::max(1u, width - 1);
        return {state,
                {},
                floats(replay_rows * uint64_t{query_heads} * 128),
                floats(replay_rows * values),
                floats(replay_rows * uint64_t{value_heads} * 2),
                query_heads,
                value_heads,
                width,
                bf16_math,
                {},
                {}};
    }

    /** @brief Materialize the retained FP32 recurrence before a graph variant that does not read the tape. */
    void fold_retained_gdn(GdnState state, GdnRetained retained, uint32_t query_heads, uint32_t value_heads,
                           graph::Binding status, bool simd = false) {
        kernel(simd ? "tensor_tiled_gdn_fold_retained" : "tensor_gdn_fold_retained",
               {value_heads, 1, 1},
               512,
               {read(retained.keys),
                read(retained.values),
                read(retained.gates),
                update(state.recurrent),
                read(state.active_bank),
                read(retained.count),
                status},
               {arg(7, std::array{query_heads, value_heads, retained.capacity})});
        zero(retained.count);
    }

    void validate_gdn_row_f32(GdnProjectedRow row, uint32_t tokens, uint32_t query_heads, uint32_t value_heads) const {
        require(size(row.qkv) == tokens * (uint64_t{query_heads} * 2 + value_heads) * 128 * sizeof(float) &&
                    size(row.z) == tokens * uint64_t{value_heads} * 128 * sizeof(float) &&
                    size(row.alpha) == tokens * uint64_t{value_heads} * sizeof(float) &&
                    size(row.beta) == size(row.alpha),
                ErrorCode::invalid_argument,
                "Metal GDN verification activation layout");
    }

private:
    /** @brief Cache Splash's per-head FP32 scale, rounded once after evaluating -exp(A_log) in FP64. */
    Id tiled_gdn_decay(Id log_decay, uint32_t heads) {
        if (const auto found = gdn_decay_scales_.find(log_decay); found != gdn_decay_scales_.end()) {
            require(size(found->second) == uint64_t{heads} * sizeof(float),
                    ErrorCode::invalid_argument,
                    "Metal GDN cached decay shape");
            return found->second;
        }
        if (const auto source = initial_.find(log_decay);
            source != initial_.end() && size(log_decay) == uint64_t{heads} * sizeof(float)) {
            return log_decay;
        }
        const auto& source = *weights_.at(log_decay);
        const auto bytes = source.data();
        require(heads && ((source.dtype == DType::bf16 && bytes.size() == uint64_t{heads} * sizeof(uint16_t)) ||
                          (source.dtype == DType::f32 && bytes.size() == uint64_t{heads} * sizeof(float))),
                ErrorCode::invalid_argument,
                "Metal GDN decay shape");
        std::vector<float> scales(heads);
        for (size_t i = 0; i < scales.size(); ++i) {
            float logarithm;
            if (source.dtype == DType::bf16) {
                uint16_t bits;
                std::memcpy(&bits, bytes.data() + i * sizeof(bits), sizeof(bits));
                logarithm = std::bit_cast<float>(uint32_t{bits} << 16);
            } else {
                std::memcpy(&logarithm, bytes.data() + i * sizeof(logarithm), sizeof(logarithm));
            }
            scales[i] = static_cast<float>(-std::exp(static_cast<double>(logarithm)));
            require(std::isfinite(scales[i]), ErrorCode::numerical, "Metal GDN non-finite decay scale");
        }
        const auto id = constant("GDN FP32 decay scales", std::as_bytes(std::span(scales)));
        gdn_decay_scales_.emplace(log_decay, id);
        return id;
    }

public:
    /** @brief Prepare convolution, normalized Q/K and recurrent coefficients for a BF16 prefill scan. */
    Id tiled_gdn_prefill(Id input, GdnState state, GdnWeights weights, uint32_t tokens, uint32_t stride,
                         graph::Binding status) {
        constexpr uint32_t channels = 8192, values = 4096;
        const auto bytes = uint64_t{tokens} * stride * 2;
        require(tokens && stride >= channels + values + 64 && size(input) >= bytes,
                ErrorCode::invalid_argument,
                "Metal prefill GDN projection shape");
        const auto decay = tiled_gdn_decay(weights.log_decay, 32);
        const auto qkv = resource("GDN prefill QKV", uint64_t{tokens} * channels * 2);
        const auto coefficients = floats(uint64_t{tokens} * 64, "GDN prefill coefficients");
        const auto delta = resource("GDN prefill recurrent output", uint64_t{tokens} * values * 2);
        const auto result = resource("GDN prefill gated output", size(delta));
        kernel("tensor_tiled_gdn_prefill_prepare",
               {16, tokens, 1},
               128,
               {view(input, graph::Access::read, 0, bytes),
                read(state.convolution),
                read(weights.convolution),
                read(weights.dt_bias),
                read(decay),
                write(qkv),
                write(coefficients)},
               {arg(7, stride)});
        kernel("tensor_tiled_gdn_prefill_scan",
               {256, 1, 1},
               128,
               {read(qkv),
                read(coefficients),
                update(state.recurrent),
                read(state.active_bank),
                write(delta),
                status,
                view(input, graph::Access::read, 0, bytes),
                update(state.convolution)},
               {arg(8, std::array{tokens, stride})});
        kernel("tensor_tiled_gdn_prefill_gate",
               {32, tokens, 1},
               128,
               {read(delta), view(input, graph::Access::read, 0, bytes), read(weights.norm), write(result)},
               {arg(4, stride)});
        return result;
    }

    Id gdn_prefill_prepare_bf16(GdnProjectedRow row, GdnState state, GdnWeights weights, Id gates, uint32_t query_heads,
                                uint32_t value_heads, uint32_t tokens, graph::Binding status, bool fp32_norm = false) {
        validate_gdn_state(state, weights, query_heads, value_heads, status, false);
        validate_gdn_row_f32(row, tokens, query_heads, value_heads);
        const auto heads = 2 * query_heads + value_heads;
        const auto channels = heads * 128;
        require(tokens && size(gates) == uint64_t{tokens} * value_heads * 2 * sizeof(float),
                ErrorCode::invalid_argument,
                "Metal BF16 GDN prefill coefficients");
        const auto prepared = resource("GDN prepared BF16 QKV", uint64_t{tokens} * channels * sizeof(uint16_t));
        kernel("tensor_gdn_prep_bf16",
               {heads, tokens, 1},
               32,
               {read(row.qkv),
                read(state.convolution),
                read(weights.convolution),
                write(prepared),
                read(row.alpha),
                read(row.beta),
                read(weights.dt_bias),
                read(weights.log_decay),
                write(gates),
                status},
               {arg(10, std::array{query_heads, channels, value_heads, static_cast<uint32_t>(fp32_norm)})});
        return prepared;
    }

    /** @brief Scan prepared BF16 QKV with banked FP32 state and publish the convolution tail. */
    void gdn_prefill_scan_bf16(Id qkv, Id gates, Id projected, GdnState state, Id output, uint32_t tokens,
                               graph::Binding status) {
        constexpr uint64_t value_heads = 32, head_width = 128, values = value_heads * head_width, channels = 2 * values;
        require(tokens >= 3 && size(qkv) == tokens * channels * sizeof(uint16_t) &&
                    size(gates) == tokens * value_heads * 2 * sizeof(float) &&
                    size(projected) == tokens * channels * sizeof(float) &&
                    size(output) == tokens * values * sizeof(float) &&
                    (size(state.recurrent) == values * head_width * sizeof(float) ||
                     size(state.recurrent) == 2 * values * head_width * sizeof(float)) &&
                    size(state.active_bank) == value_heads * sizeof(uint32_t) &&
                    size(state.convolution) == 3 * channels * sizeof(float) && status.bytes == sizeof(uint32_t),
                ErrorCode::invalid_argument,
                "Metal BF16 GDN prefill scan shape");
        kernel("tensor_gdn_scan_bf16",
               {head_width / 16, value_heads, 1},
               128,
               {read(qkv),
                read(gates),
                update(state.recurrent),
                write(output),
                status,
                read(state.active_bank),
                read(projected),
                write(state.convolution)},
               {arg(8, tokens)});
    }

    void gdn_output_gate_bf16(Id delta, Id z, Id gain, Id output, uint32_t rows, bool fp32_norm = false) {
        const auto elements = uint64_t{rows} * 128;
        require(rows && size(delta) == elements * sizeof(float) && size(z) == size(delta) &&
                    size(gain) == 128 * sizeof(uint16_t) && size(output) == elements * sizeof(uint16_t),
                ErrorCode::invalid_argument,
                "Metal BF16 GDN output gate shape");
        kernel("tensor_gdn_output_gate_bf16",
               {rows, 1, 1},
               32,
               {read(delta), read(z), read(gain), write(output)},
               {arg(4, static_cast<uint32_t>(fp32_norm))});
    }

    /** @brief Run one row with the same activation arithmetic as verification and an FP32 recurrent state. */
    Id gdn_decode_row(GdnProjectedRow row, GdnState state, GdnWeights weights, uint32_t query_heads,
                      uint32_t value_heads, graph::Binding status, bool bf16_math, bool fp32_norm = false,
                      bool tiled_decay = false, bool simd_scan = false) {
        validate_gdn_state(state, weights, query_heads, value_heads, status, false, tiled_decay);
        require(
            !tiled_decay || (bf16_math && fp32_norm), ErrorCode::invalid_argument, "Metal GDN decode activation math");
        validate_gdn_row_f32(row, 1, query_heads, value_heads);
        const auto output = floats(uint64_t{value_heads} * 128);
        const std::array params{query_heads, value_heads / query_heads, value_heads, 0u};
        require(!simd_scan || tiled_decay, ErrorCode::invalid_argument, "Metal GDN decode scale");
        const auto decode = simd_scan     ? "tensor_tiled_gdn_decode_simd"
                            : tiled_decay ? "tensor_tiled_gdn_decode"
                            : fp32_norm   ? "tensor_gdn_decode_fp32_norm"
                            : bf16_math   ? "tensor_gdn_decode_bf16"
                                          : "tensor_gdn_decode_f32";
        const auto decay = tiled_decay ? tiled_gdn_decay(weights.log_decay, value_heads) : weights.log_decay;
        kernel(decode,
               {value_heads, 1, 1},
               512,
               {read(row.qkv),
                read(row.z),
                read(row.alpha),
                read(row.beta),
                read(weights.convolution),
                read(state.convolution),
                read(weights.dt_bias),
                read(decay),
                read(weights.norm),
                update(state.recurrent),
                read(state.active_bank),
                status,
                write(output)},
               {arg(13, params)});
        const auto channels = (2 * query_heads + value_heads) * 128;
        const auto commit = bf16_math ? "tensor_gdn_commit_history_bf16" : "tensor_gdn_commit_history_f32";
        kernel(commit,
               {(channels + 127) / 128, 1, 1},
               128,
               {read(row.qkv), update(state.convolution)},
               {arg(2, channels)});
        return output;
    }

    /** @brief Verify two causal rows into the inactive FP32 recurrent state bank. */
    std::pair<std::array<Id, 2>, GdnVerification>
    gdn_verify_pair_f32(std::array<GdnProjectedRow, 2> inputs, GdnState state, GdnWeights weights, uint32_t query_heads,
                        uint32_t value_heads, graph::Binding status, bool bf16_math = false) {
        auto pending = gdn_verification_f32(state, weights, query_heads, value_heads, 2, status, bf16_math);
        for (const auto& row : inputs) {
            validate_gdn_row_f32(row, 1, query_heads, value_heads);
        }
        const uint64_t values = uint64_t{value_heads} * 128;
        const std::array output{floats(values), floats(values)};
        const auto& first = inputs[0];
        const auto& second = inputs[1];
        const std::array params{query_heads, value_heads / query_heads, value_heads, static_cast<uint32_t>(bf16_math)};
        kernel("tensor_gdn_verify_pair_f32",
               {value_heads, 1, 1},
               512,
               {read(first.qkv),
                read(first.z),
                read(first.alpha),
                read(first.beta),
                write(output[0]),
                read(second.qkv),
                read(second.z),
                read(second.alpha),
                read(second.beta),
                write(output[1]),
                read(weights.convolution),
                read(state.convolution),
                read(weights.dt_bias),
                read(weights.log_decay),
                read(weights.norm),
                update(state.recurrent),
                read(state.active_bank),
                status,
                write(pending.keys),
                write(pending.values),
                write(pending.gates)},
               {arg(21, params)});
        pending.projected_qkv = {read(first.qkv), read(second.qkv), read(second.qkv)};
        return {output, pending};
    }

    /** @brief Verify three causal rows with packed projections into the inactive bank. */
    std::pair<Id, GdnVerification>
    gdn_verify_three_f32(GdnProjectedRow input, GdnState state, GdnWeights weights, uint32_t query_heads,
                         uint32_t value_heads, graph::Binding status, bool bf16_math = false) {
        constexpr uint32_t tokens = 3;
        auto pending = gdn_verification_f32(state, weights, query_heads, value_heads, tokens, status, bf16_math);
        validate_gdn_row_f32(input, tokens, query_heads, value_heads);
        const auto output = floats(tokens * uint64_t{value_heads} * 128);
        const auto row_bytes = size(input.qkv) / tokens;
        for (uint32_t t = 0; t < tokens; ++t) {
            pending.projected_qkv[t] = read(input.qkv, t * row_bytes, row_bytes);
        }
        const std::array params{query_heads, value_heads / query_heads, value_heads, static_cast<uint32_t>(bf16_math)};
        kernel("tensor_gdn_verify_three_f32",
               {value_heads, 1, 1},
               512,
               {read(input.qkv),
                read(input.z),
                read(input.alpha),
                read(input.beta),
                read(weights.convolution),
                read(state.convolution),
                read(weights.dt_bias),
                read(weights.log_decay),
                read(weights.norm),
                update(state.recurrent),
                read(state.active_bank),
                status,
                write(output),
                write(pending.keys),
                write(pending.values),
                write(pending.gates)},
               {arg(16, params)});
        return {output, pending};
    }

    /** @brief Verify a packed activation window into the inactive FP32 state bank. */
    std::pair<Id, GdnVerification>
    gdn_verify_packed(GdnProjectedRow input, GdnState state, GdnWeights weights, uint32_t tokens, uint32_t query_heads,
                      uint32_t value_heads, graph::Binding status, bool bf16_math, bool fp32_norm = false,
                      std::optional<GdnRetained> retained = {}, bool simd_scan = false) {
        require(tokens && tokens <= 9, ErrorCode::invalid_argument, "Metal packed GDN verification width");
        require(!simd_scan || (bf16_math && fp32_norm && !retained),
                ErrorCode::invalid_argument,
                "Metal GDN packed scan arithmetic");
        auto pending = gdn_verification_f32(
            state, weights, query_heads, value_heads, tokens, status, bf16_math, retained.has_value(), simd_scan);
        pending.simd_scan = simd_scan;
        validate_gdn_row_f32(input, tokens, query_heads, value_heads);
        pending.packed_qkv = input.qkv;
        const auto output = floats(tokens * uint64_t{value_heads} * 128);
        const std::array params{query_heads, value_heads / query_heads, value_heads, tokens};
        if (retained) {
            require(tokens == retained->capacity && tokens == 4 && bf16_math && fp32_norm &&
                        size(retained->keys) == uint64_t{tokens} * query_heads * 128 * sizeof(float) &&
                        size(retained->values) == uint64_t{tokens} * value_heads * 128 * sizeof(float) &&
                        size(retained->gates) == uint64_t{tokens} * value_heads * 2 * sizeof(float) &&
                        size(retained->count) == sizeof(uint32_t),
                    ErrorCode::invalid_argument,
                    "Metal GDN retained activation layout");
            pending.retained = retained;
            kernel("tensor_gdn_verify_four_retained",
                   {value_heads, 1, 1},
                   512,
                   {read(input.qkv),
                    read(input.z),
                    read(input.alpha),
                    read(input.beta),
                    read(weights.convolution),
                    read(state.convolution),
                    read(weights.dt_bias),
                    read(weights.log_decay),
                    read(weights.norm),
                    update(state.recurrent),
                    read(state.active_bank),
                    status,
                    write(output),
                    write(pending.keys),
                    write(pending.values),
                    write(pending.gates),
                    read(retained->keys),
                    read(retained->values),
                    read(retained->gates),
                    read(retained->count)},
                   {arg(20, params)});
            return {output, pending};
        }
        const auto verify = simd_scan                  ? "tensor_tiled_gdn_verify_packed"
                            : fp32_norm                ? "tensor_gdn_verify_packed_fp32_norm"
                            : bf16_math && tokens == 4 ? "tensor_gdn_verify_four_bf16"
                            : bf16_math                ? "tensor_gdn_verify_packed_bf16"
                                                       : "tensor_gdn_verify_packed_f32";
        const auto decay = simd_scan ? tiled_gdn_decay(weights.log_decay, value_heads) : weights.log_decay;
        kernel(verify,
               {value_heads, 1, 1},
               512,
               {read(input.qkv),
                read(input.z),
                read(input.alpha),
                read(input.beta),
                read(weights.convolution),
                read(state.convolution),
                read(weights.dt_bias),
                read(decay),
                read(weights.norm),
                update(state.recurrent),
                read(state.active_bank),
                status,
                write(output),
                write(pending.keys),
                write(pending.values),
                write(pending.gates)},
               {arg(16, params)});
        return {output, pending};
    }

    struct PackedGdnOutput {
        Id bf16;
        std::optional<AffineRegisterInput> register_input;
    };

    std::pair<PackedGdnOutput, GdnVerification>
    tiled_gdn_verify_table16(GdnProjectedRow input, GdnState state, GdnWeights weights, uint32_t tokens,
                             uint32_t query_heads, uint32_t value_heads, graph::Binding status,
                             std::optional<GdnRetained> retained = {}, std::optional<Id> tree = {},
                             bool fused_bf16 = false) {
        require(tokens && tokens <= (tree && fused_bf16 ? 16u : GGUF_TABLE16_ROWS) &&
                    (!retained || retained->capacity >= tokens) && (!tree || (retained && size(*tree) == tokens * 16u)),
                ErrorCode::invalid_argument,
                "Metal short GDN Table16 width");
        auto pending = gdn_verification_f32(
            state, weights, query_heads, value_heads, tokens, status, true, retained.has_value(), true);
        if (fused_bf16) {
            const uint64_t stride =
                (uint64_t{2 * query_heads + 2 * value_heads} * 128 + 2 * value_heads + 255) & ~uint64_t{255};
            require(size(input.qkv) == std::max(tokens, GGUF_TABLE16_ROWS) * stride * sizeof(uint16_t),
                    ErrorCode::invalid_argument,
                    "Metal short GDN fused BF16 projection shape");
        } else {
            validate_gdn_row_f32(input, tokens, query_heads, value_heads);
        }
        pending.fused_bf16 = fused_bf16;
        pending.simd_scan = true;
        pending.packed_qkv = input.qkv;
        pending.retained = retained;
        const auto params = std::array{query_heads, value_heads / query_heads, value_heads, tokens};
        const auto kernel_name = tokens > 8 ? "tensor_gdn_verify_tree_table16_r16"
                                 : tree     ? "tensor_gdn_verify_tree_table16"
                                 : retained ? "tensor_gdn_verify_short_retained_table16"
                                            : "tensor_gdn_verify_short_table16";
        const auto decay = tiled_gdn_decay(weights.log_decay, value_heads);
        const bool plain = tree || tokens <= GGUF_COLUMN_ROWS;
        const auto table = plain ? std::nullopt : std::optional(tiled_q8_table(tokens, value_heads * 128));
        const auto output =
            table ? table->table : resource("GDN BF16 output", uint64_t{tokens} * value_heads * 128 * sizeof(uint16_t));
        kernel(fused_bf16 ? std::string(kernel_name) + "_bf16" : std::string(kernel_name),
               {value_heads, 1, 1},
               512,
               {read(input.qkv),
                read(input.z),
                read(input.alpha),
                read(input.beta),
                read(weights.convolution),
                read(state.convolution),
                read(weights.dt_bias),
                read(decay),
                read(weights.norm),
                update(state.recurrent),
                read(state.active_bank),
                status,
                write(output),
                table ? write(table->sums) : read(input.qkv),
                write(pending.keys),
                write(pending.values),
                write(pending.gates),
                read(retained ? retained->keys : input.qkv),
                read(retained ? retained->values : input.z),
                read(retained ? retained->gates : input.alpha),
                read(retained ? retained->count : state.active_bank),
                read(tree.value_or(state.active_bank))},
               {arg(22, params), arg(23, static_cast<uint32_t>(plain))});
        return {{output, table}, pending};
    }

    /** @brief Commit a verified prefix, adopting the tentative bank on full acceptance.
     * The decision stores the committed length minus decision_offset. For paired verification
     * it may store a Boolean for the second row, with the first row always committed.
     */
    void gdn_commit_f32(const GdnVerification& pending, Id decision, uint32_t decision_offset, graph::Binding status,
                        std::optional<Id> path = {}) {
        require(size(decision) == sizeof(uint32_t) && decision_offset < pending.width &&
                    status.bytes == sizeof(uint32_t),
                ErrorCode::invalid_argument,
                "Metal GDN verification decision layout");
        require(!path || (pending.retained && size(*path) == pending.width * sizeof(uint32_t)),
                ErrorCode::invalid_argument,
                "Metal GDN accepted tree layout");
        const auto& state = pending.state;
        const std::array params{pending.query_heads, pending.value_heads, pending.width, decision_offset};
        if (pending.retained) {
            require(!decision_offset && pending.packed_qkv,
                    ErrorCode::invalid_argument,
                    "Metal retained GDN decision layout");
            const auto& retained = *pending.retained;
            const auto values = pending.value_heads * 128;
            const auto channels = (2 * pending.query_heads + pending.value_heads) * 128;
            kernel(pending.fused_bf16 ? "tensor_gdn_publish_retained_bf16" : "tensor_gdn_publish_retained",
                   {(channels + 127) / 128, pending.width, 1},
                   128,
                   {read(*pending.packed_qkv),
                    read(pending.keys),
                    read(pending.values),
                    read(pending.gates),
                    update(state.convolution),
                    write(retained.keys),
                    write(retained.values),
                    write(retained.gates),
                    write(retained.count),
                    read(decision),
                    read(path.value_or(decision))},
                   {arg(11, std::array{channels, values, pending.width, static_cast<uint32_t>(path.has_value())})});
            return;
        }
        if (pending.packed_qkv) {
            const auto commit = pending.fused_bf16  ? "tensor_gdn_commit_fused_bf16"
                                : pending.simd_scan ? "tensor_tiled_gdn_commit_packed"
                                : pending.bf16_math ? "tensor_gdn_commit_packed_bf16"
                                                    : "tensor_gdn_commit_packed_f32";
            kernel(commit,
                   {pending.value_heads, 1, 1},
                   512,
                   {read(*pending.packed_qkv),
                    read(pending.keys),
                    read(pending.values),
                    read(pending.gates),
                    update(state.convolution),
                    update(state.recurrent),
                    update(state.active_bank),
                    read(decision),
                    status},
                   {arg(9, params)});
            return;
        }
        const auto& qkv = pending.projected_qkv;
        kernel("tensor_gdn_commit_f32",
               {pending.value_heads, 1, 1},
               512,
               {qkv[0],
                qkv[1],
                qkv[2],
                read(pending.keys),
                read(pending.values),
                read(pending.gates),
                update(state.convolution),
                update(state.recurrent),
                update(state.active_bank),
                read(decision),
                status},
               {arg(11, params), arg(12, static_cast<uint32_t>(pending.bf16_math))});
    }

    /** @brief Read one affine weight tile for independent activation rows. */
    template <size_t Tokens>
    void project_affine_batch(Id weights, const std::array<Id, Tokens>& inputs, const std::array<Id, Tokens>& outputs,
                              graph::Binding status, uint32_t rows, uint32_t columns, bool scaled_silu = false) {
        static_assert(Tokens == 3 || Tokens == 8);
        const auto affine = affine_matrix(weights, rows, columns, 1);
        const auto params = std::array{rows,
                                       columns,
                                       affine.group_size,
                                       static_cast<uint32_t>(Tokens),
                                       1u,
                                       1u,
                                       0u,
                                       affine.format,
                                       0u,
                                       static_cast<uint32_t>(scaled_silu)};
        std::array<graph::Binding, 4 + 2 * Tokens> resources{
            read(weights), read(affine.scale), read(affine.bias), status};
        for (size_t i = 0; i < inputs.size(); ++i) {
            require(size(inputs[i]) == uint64_t{columns} * 4 && size(outputs[i]) == uint64_t{rows} * 4 &&
                        aligned(read(inputs[i]), 16),
                    ErrorCode::invalid_argument,
                    "Metal affine projection batch activation layout");
            resources[4 + i] = read(inputs[i]);
            resources[4 + Tokens + i] = write(outputs[i]);
        }
        const bool narrow_q8 = affine.bits == 8 && columns >= 4096 && rows <= 256;
        const uint32_t tile_rows = Tokens == 8 ? 8 : narrow_q8 ? 4 : 16;
        kernel("tensor_affine_batch" + std::to_string(Tokens) + "_q" + std::to_string(affine.bits),
               {(rows - 1) / tile_rows + 1, 1, 1},
               128,
               resources,
               {arg(static_cast<uint32_t>(resources.size()), params)});
    }

    void project(Id weights, graph::Binding input, graph::Binding output, graph::Binding status, uint32_t rows,
                 uint32_t columns, uint32_t batches = 1) {
        if (is_affine(weights)) {
            affine_project(weights, input, output, status, {rows, columns, batches, 1, 1, false});
        } else {
            bf16_project(weights, input, output, status, rows, columns, batches);
        }
    }

    /** @brief Apply the ordered affine dot to contiguous token rows, sharing weights across four inputs. */
    void affine_project_rows(Id weights, Id input, Id output, graph::Binding status, uint32_t rows, uint32_t columns,
                             uint32_t tokens) {
        const auto affine = affine_matrix(weights, rows, columns, 1);
        require(tokens && size(input) == uint64_t{tokens} * columns * sizeof(float) &&
                    size(output) == uint64_t{tokens} * rows * sizeof(float) && aligned(read(input), 16) &&
                    status.bytes == sizeof(uint32_t),
                ErrorCode::invalid_argument,
                "Metal ordered affine projection rows");
        const auto params = std::array{rows, columns, affine.group_size, tokens, 1u, 1u, 0u, affine.format, 0u, 0u};
        kernel("tensor_affine_project_rows_q" + std::to_string(affine.bits),
               {(rows - 1) / 16 + 1, (tokens - 1) / 4 + 1, 1},
               128,
               {read(weights), read(affine.scale), read(affine.bias), read(input), write(output), status},
               {arg(6, params)});
    }

    /** @brief Project contiguous token rows with the scalar BF16 projection's FMA64 reduction order. */
    void bf16_project_rows(Id weights, Id input, Id output, graph::Binding status, uint32_t rows, uint32_t columns,
                           uint32_t tokens) {
        bf16_tile({rows, columns, tokens, 1, 1, false},
                  tensor::ProjectionOrder::arm_matrix_fma64,
                  read(weights),
                  read(input),
                  write(output),
                  status,
                  {});
    }

    /** @brief Share BF16 weights across contiguous 2048-wide F32 inputs in FMA64 order. */
    void bf16_project_2048_rows(Id weights, graph::Binding input, graph::Binding output, graph::Binding status,
                                uint32_t rows, uint32_t tokens) {
        constexpr uint32_t columns = 2048;
        require(rows && rows % 4 == 0 && tokens && input.bytes == uint64_t{tokens} * columns * sizeof(float) &&
                    output.bytes == uint64_t{tokens} * rows * sizeof(float) &&
                    size(weights) == uint64_t{rows} * columns * sizeof(uint16_t) && status.bytes == sizeof(uint32_t),
                ErrorCode::invalid_argument,
                "Metal Tensor BF16 2048-wide projection shape");
        const auto p =
            dense_projection_parameters(DType::bf16, {0, rows, columns}, tensor::ProjectionOrder::arm_matrix_fma64);
        const uint32_t tile = tokens >= 32 ? 16 : 4;
        kernel(tile == 16 ? "tensor_bf16_k2048_tile16_msl400_v1" : "tensor_bf16_qkv_tile4_msl400_v1",
               {rows / 4, (tokens - 1) / tile + 1, 1},
               128,
               {read(weights), input, output, status},
               {arg(4, p), arg(5, tokens)});
    }

    /** Round dense FP32 rows into a column range of a wider FP32 matrix. */
    void round_bf16_rows(Id input, Id output, uint32_t rows, uint32_t width, uint32_t stride, uint32_t offset) {
        require(rows && width && width <= stride && offset <= stride - width && input != output &&
                    size(input) == checked_mul(uint64_t{rows} * width, sizeof(float)) &&
                    size(output) == checked_mul(uint64_t{rows} * stride, sizeof(float)),
                ErrorCode::invalid_argument,
                "Metal BF16 rounding shape");
        const auto dst =
            stride == width ? write(output) : view(output, graph::Access::read_write, offset * sizeof(float));
        kernel("tensor_round_bf16_f32",
               {(width - 1) / 128 + 1, rows, 1},
               128,
               {read(input), dst},
               {arg(2, std::array{width, stride})});
    }

    Id round_bf16(Id input) {
        const auto bytes = size(input);
        require(bytes && bytes % sizeof(float) == 0 && bytes / sizeof(float) <= UINT32_MAX,
                ErrorCode::invalid_argument,
                "Metal BF16 rounding shape");
        const auto count = static_cast<uint32_t>(bytes / sizeof(float));
        const auto output = floats(count);
        round_bf16_rows(input, output, 1, count, count, 0);
        return output;
    }

    void project_experts(Id weights, Id input, Id output, Id ids, graph::Binding status, Bf16ProjectionShape shape) {
        if (is_affine(weights)) {
            affine_project(weights, read(input), write(output), status, shape, ids);
        } else {
            bf16_matmul_id(weights, input, output, ids, status, shape);
        }
    }

    /** @brief Reuse an expert tile when routed by both rows, including different slot indices. */
    void project_expert_pair(Id weights, std::array<Id, 2> input, std::array<Id, 2> output, std::array<Id, 2> ids,
                             graph::Binding status, Bf16ProjectionShape shape) {
        require(
            shape.tokens == 2 && is_affine(weights), ErrorCode::invalid_argument, "Metal affine expert pair layout");
        affine_project(weights,
                       read(input[0]),
                       write(output[0]),
                       status,
                       shape,
                       ids[0],
                       std::array{read(input[1]), write(output[1])},
                       false,
                       ids[1]);
    }

    void bf16_project(Id weights, graph::Binding input, graph::Binding output, graph::Binding status, uint32_t rows,
                      uint32_t columns, uint32_t batches = 1) {
        require(batches >= 1 && batches <= 4 && input.bytes == uint64_t{columns} * batches * 4 &&
                    output.bytes == uint64_t{rows} * batches * 4 &&
                    description.resources.at(weights).bytes == uint64_t{rows} * columns * 2,
                ErrorCode::invalid_argument,
                "Metal Tensor BF16 projection shape");
        constexpr auto order = tensor::ProjectionOrder::arm_matrix_fma64;
        const Bf16ProjectionShape shape{rows, columns, batches, 1, 1, false};
        if (aligned(input, 8) && supports_bf16_paired_matmul(shape, order)) {
            bf16_tile(shape, order, read(weights), input, output, status, {});
            return;
        }
        if (columns == 2048 && rows % 4 == 0) {
            bf16_project_2048_rows(weights, input, output, status, rows, batches);
        } else {
            require(batches == 1, ErrorCode::unsupported, "Metal Tensor BF16 projection batch");
            const auto p = dense_projection_parameters(DType::bf16, {0, rows, columns}, order);
            kernel(
                "tensor_dense64_bf16_msl400_v1", {rows, 1, 1}, 64, {read(weights), input, output, status}, {arg(4, p)});
        }
    }

    void bf16_matmul_id(Id weights, Id input, Id output, Id ids, graph::Binding status, Bf16ProjectionShape shape) {
        const auto op = semantics_->project_experts(weights,
                                                    input,
                                                    ids,
                                                    DType::bf16,
                                                    shape.tokens,
                                                    shape.rows,
                                                    shape.columns,
                                                    shape.experts,
                                                    shape.slots,
                                                    shape.per_slot_input,
                                                    DType::f32,
                                                    {.order = tensor::ProjectionOrder::arm_matrix_fma64});
        semantics_->assign(op.output, output);
        bf16_tile(
            shape, op.arithmetic.order, read(op.weights), read(op.activation), write(output), status, read(op.indices));
    }

    /** @brief Two independent FMA64 projections sharing the BF16 weight load. */
    void bf16_project_pair(Id weights, std::array<Id, 2> inputs, std::array<Id, 2> outputs, graph::Binding status,
                           uint32_t rows, uint32_t columns) {
        const auto first = read(inputs[0]), second = read(inputs[1]);
        require(rows && (columns == 2048 || columns == 4096) && first.bytes == uint64_t{columns} * sizeof(float) &&
                    second.bytes == first.bytes && aligned(first, 8) && aligned(second, 8) &&
                    size(outputs[0]) == uint64_t{rows} * sizeof(float) && size(outputs[1]) == size(outputs[0]) &&
                    size(weights) == uint64_t{rows} * columns * sizeof(uint16_t) && status.bytes == sizeof(uint32_t),
                ErrorCode::invalid_argument,
                "Metal Tensor BF16 two-position projection shape");
        constexpr auto order = tensor::ProjectionOrder::arm_matrix_fma64;
        kernel(columns == 2048 ? "tensor_bf16_project_two_k2048_msl400_v1" : "tensor_bf16_project_two_k4096_msl400_v1",
               {(rows - 1) / 8 + 1, 1, 1},
               128,
               {read(weights), first, second, write(outputs[0]), write(outputs[1]), status},
               {arg(6, std::array{rows, static_cast<uint32_t>(dense_blocked(order, rows, columns))})});
    }

    [[nodiscard]]
    bool supports_bf16_project_four(Id weights, uint32_t rows, uint32_t columns) const {
        const auto& w = *weights_.at(weights);
        return !w.affine && w.dtype == DType::bf16 && rows && (columns == 2048 || columns == 4096) &&
               size(weights) == uint64_t{rows} * columns * sizeof(uint16_t);
    }

    /** @brief Four independent FMA64 projections sharing BF16 weight loads. */
    void bf16_project_four(Id weights, const std::array<Id, 4>& inputs, const std::array<Id, 4>& outputs,
                           graph::Binding status, uint32_t rows, uint32_t columns) {
        require(supports_bf16_project_four(weights, rows, columns) && status.bytes == sizeof(uint32_t),
                ErrorCode::invalid_argument,
                "Metal Tensor BF16 four-position projection shape");
        std::array<graph::Binding, 10> bindings{read(weights)};
        for (size_t i = 0; i < inputs.size(); ++i) {
            const auto input = read(inputs[i]);
            require(input.bytes == uint64_t{columns} * sizeof(float) && aligned(input, 8) &&
                        size(outputs[i]) == uint64_t{rows} * sizeof(float),
                    ErrorCode::invalid_argument,
                    "Metal Tensor BF16 four-position projection row layout");
            bindings[1 + i] = input;
            bindings[5 + i] = write(outputs[i]);
        }
        bindings.back() = status;
        constexpr auto order = tensor::ProjectionOrder::arm_matrix_fma64;
        kernel(columns == 2048 ? "tensor_bf16_project_four_k2048" : "tensor_bf16_project_four_k4096",
               {(rows - 1) / 4 + 1, 1, 1},
               64,
               bindings,
               {arg(10, std::array{rows, static_cast<uint32_t>(dense_blocked(order, rows, columns))})});
    }

    /** @brief Project BF16 [4, width, 256], gate F32 [4, width], then average in stream order. */
    void bf16_project_sigmoid_mean4(Id weights, Id input, Id values, Id output, graph::Binding status,
                                    uint32_t tokens = 1) {
        require(tokens, ErrorCode::invalid_argument, "Metal Tensor BF16 four-stream token count");
        const auto width = size(output) / (uint64_t{tokens} * sizeof(float));
        const auto x = read(input);
        require(width && width <= UINT32_MAX / 4 && size(output) == tokens * width * sizeof(float) &&
                    x.bytes == uint64_t{tokens} * 256 * sizeof(float) && aligned(x, 16) &&
                    size(weights) == width * 4 * 256 * sizeof(uint16_t) && size(values) == 4 * size(output) &&
                    status.bytes == sizeof(uint32_t),
                ErrorCode::invalid_argument,
                "Metal Tensor BF16 projection and four-stream mean shape");
        kernel("tensor_bf16_project_sigmoid_mean4_k256_msl400_v1",
               {static_cast<uint32_t>((width + 1) / 2), tokens, 1},
               64,
               {read(weights), x, read(values), write(output), status},
               {arg(5, static_cast<uint32_t>(width))});
    }

    /** @brief Apply four sigmoid-weighted affine streams without storing their gate matrix. */
    void affine_sigmoid_mean4(Id weights, std::array<Id, 2> input, std::array<Id, 2> values, std::array<Id, 2> output,
                              graph::Binding status, bool paired) {
        const auto& w = *weights_.at(weights);
        const auto& q = *w.affine;
        const auto width = size(output[0]) / sizeof(float);
        const auto coefficients = 4 * width * (256 / q.group_size) * type_info(q.scales.dtype).block_bytes;
        require(width && width <= UINT32_MAX / 4 && w.shape == std::vector<uint64_t>{256, 4 * width} &&
                    w.bytes == 4 * width * 32 * q.bits && q.scales.bytes == coefficients &&
                    q.biases.bytes == coefficients && q.scales.dtype == q.biases.dtype,
                ErrorCode::invalid_argument,
                "Metal affine four-stream projection layout");
        for (unsigned i = 0; i < (paired ? 2u : 1u); ++i) {
            require(size(input[i]) == 256 * sizeof(float) && size(values[i]) == 4 * width * sizeof(float) &&
                        size(output[i]) == width * sizeof(float),
                    ErrorCode::invalid_argument,
                    "Metal affine four-stream activation layout");
        }
        const auto scale = weight(description.resources[weights].label + ".scales", q.scales);
        const auto bias = weight(description.resources[weights].label + ".biases", q.biases);
        const auto format = q.scales.dtype == DType::bf16 ? 0u : q.scales.dtype == DType::f16 ? 1u : 2u;
        const auto params = std::array{static_cast<uint32_t>(width), q.group_size, format};
        const auto groups = static_cast<uint32_t>((width + 3) / 4);
        if (paired) {
            kernel("tensor_affine_mix4_pair_q" + std::to_string(q.bits),
                   {groups, 1, 1},
                   128,
                   {read(weights),
                    read(scale),
                    read(bias),
                    read(input[0]),
                    read(values[0]),
                    write(output[0]),
                    read(input[1]),
                    read(values[1]),
                    write(output[1]),
                    status},
                   {arg(10, params)});
        } else {
            kernel("tensor_affine_mix4_q" + std::to_string(q.bits),
                   {groups, 1, 1},
                   128,
                   {read(weights), read(scale), read(bias), read(input[0]), read(values[0]), write(output[0]), status},
                   {arg(7, params)});
        }
    }

    void project_sigmoid_mean4(Id weights, Id input, Id values, Id output, graph::Binding status) {
        if (is_affine(weights)) {
            affine_sigmoid_mean4(weights, {input, 0}, {values, 0}, {output, 0}, status, false);
        } else {
            bf16_project_sigmoid_mean4(weights, input, values, output, status);
        }
    }

    /** @brief Mean of four sigmoid-weighted streams for each packed row. */
    void sigmoid_mean4(Id gates, Id values, Id output, uint32_t tokens, uint32_t width, std::optional<Id> packed = {}) {
        const auto elements = uint64_t{tokens} * width;
        require(tokens && width && elements <= UINT32_MAX / 4 && size(output) == elements * sizeof(float) &&
                    size(values) == 4 * size(output) && size(gates) == size(values) &&
                    (!packed || size(*packed) == elements * sizeof(uint16_t)),
                ErrorCode::invalid_argument,
                "Metal Tensor batched four-stream mean shape");
        const std::array groups{(width - 1) / 128 + 1, tokens, 1u};
        if (packed) {
            kernel("tensor_sigmoid_mean4_f32_bf16",
                   groups,
                   128,
                   {read(gates), read(values), write(output), write(*packed)},
                   {arg(4, width)});
        } else {
            kernel(
                "tensor_sigmoid_mean4_f32", groups, 128, {read(gates), read(values), write(output)}, {arg(3, width)});
        }
    }

    void stream_rms_bf16(Id input, Id gain, Id output, Id packed, uint32_t streams, uint32_t width, uint32_t tokens,
                         bool fp32_streams = false) {
        const auto row = uint64_t{streams} * width;
        const auto elements = uint64_t{tokens} * row;
        require(streams && width && width % 256 == 0 && tokens && size(gain) == row * sizeof(uint16_t) &&
                    size(input) == elements * sizeof(float) && size(output) == size(input) &&
                    size(packed) == elements * sizeof(uint16_t),
                ErrorCode::invalid_argument,
                "Metal BF16 stream RMS shape");
        kernel(fp32_streams && width == 2048 ? "tensor_stream_norm_2048" : "tensor_stream_rms_bf16",
               {streams, tokens, 1},
               256,
               {read(input), read(gain), write(output), write(packed)},
               {arg(4, std::array{streams, width, static_cast<uint32_t>(fp32_streams)})});
    }

    /** @brief Normalize four FP32 streams and reduce four injection dots from the same normalized registers. */
    Id stream_rms_bf16_affine_q8_injection(MetalMatvec& device, Id input, Id gain, std::optional<Id> output, Id packed,
                                           Id injection, graph::Binding status, uint32_t width, uint32_t tokens,
                                           std::optional<std::array<Id, 2>> branch = {}, bool bf16_branch = false,
                                           bool write_coefficients = false, bool read_coefficients = false) {
        constexpr uint32_t streams = 4;
        const auto row = uint64_t{streams} * width;
        require(width && width % 256 == 0 && tokens && size(gain) == row * sizeof(uint16_t) &&
                    size(input) == tokens * row * sizeof(float) && (!output || size(*output) == size(input)) &&
                    size(packed) == tokens * row * sizeof(uint16_t) && status.bytes == sizeof(uint32_t),
                ErrorCode::invalid_argument,
                "Metal stream RMS and affine injection shape");
        const auto weights = expand_affine_q8_fp32(device, injection, streams, streams * width);
        const auto dots = floats(uint64_t{tokens} * streams);
        if (branch) {
            require(size((*branch)[0]) ==
                            uint64_t{width} * (bf16_branch ? std::max(tokens, GGUF_TABLE16_ROWS) * sizeof(uint16_t)
                                                           : tokens * sizeof(float)) &&
                        size((*branch)[1]) == uint64_t{streams} * tokens * sizeof(float),
                    ErrorCode::invalid_argument,
                    "Metal stream residual RMS shape");
        }
        const auto residual_kernel = bf16_branch ? "tensor_stream_residual_bf16_rms_affine_injection"
                                                 : "tensor_stream_residual_rms_bf16_affine_injection";
        const bool loaded = tokens > 64 && width == 2048;
        const uint32_t mode = static_cast<uint32_t>(write_coefficients) |
                              (static_cast<uint32_t>(read_coefficients) << 1) | (static_cast<uint32_t>(loaded) << 2);
        if (!output) {
            require(branch && bf16_branch && width == 2048 && (tokens == 8 || tokens == 3),
                    ErrorCode::unsupported,
                    "Packed-only stream RMS requires three or eight BF16 branch rows and four 2048-wide streams");
            const auto parts = floats(tokens * streams * streams);
            const auto bytes = tokens * sizeof(uint32_t);
            const auto counters = counters_resource("stream injection arrivals", bytes);
            kernel("tensor_stream_residual_bf16_rms_inject_packed",
                   {streams, tokens, 1},
                   256,
                   {update(input),
                    read(gain),
                    read(weights),
                    write(packed),
                    write(dots),
                    status,
                    read((*branch)[0]),
                    read((*branch)[1]),
                    write(parts),
                    update(counters)},
                   {arg(10, mode)});
            return dots;
        }
        kernel(branch ? residual_kernel : "tensor_stream_rms_bf16_affine_injection",
               {tokens, 1, 1},
               loaded ? 256u : 1024u,
               {branch ? update(input) : read(input),
                read(gain),
                read(weights),
                write(*output),
                write(packed),
                write(dots),
                status,
                read(branch ? (*branch)[0] : gain),
                read(branch ? (*branch)[1] : gain)},
               {arg(9, std::array{width, mode})});
        return dots;
    }

    void project_sigmoid_mean4_pair(Id weights, std::array<Id, 2> input, std::array<Id, 2> values,
                                    std::array<Id, 2> output, graph::Binding status) {
        if (is_affine(weights)) {
            affine_sigmoid_mean4(weights, input, values, output, status, true);
        } else {
            bf16_sigmoid_mean4_pair(weights, input, values, output, status);
        }
    }

    struct AffineHcRows {
        std::array<Id, 3> mixed{}, injections{};
    };

    [[nodiscard]]
    bool supports_affine_hc_q8(Id gain, Id down, Id up, std::optional<Id> inject = {}) const {
        const auto q8 = [&](Id id) {
            const auto& t = *weights_.at(id);
            return t.shape.size() == 2 && t.affine && t.affine->bits == 8 && t.affine->group_size == 64 &&
                   t.affine->scales.dtype == DType::bf16 && t.affine->biases.dtype == DType::bf16;
        };
        if (!q8(down) || !q8(up) || (inject && !q8(*inject))) {
            return false;
        }
        const auto& d = weights_.at(down)->shape;
        const auto& u = weights_.at(up)->shape;
        const auto rank = d[1], width = d[0];
        const auto& norm = *weights_.at(gain);
        return width >= 512 && width <= 8192 && width % 512 == 0 && rank >= 64 && rank <= 256 &&
               (rank & (rank - 1)) == 0 && u[0] == rank && u[1] == width && norm.dtype == DType::bf16 &&
               norm.bytes == width * sizeof(uint16_t) &&
               (!inject || weights_.at(*inject)->shape == std::vector<uint64_t>{width, 4});
    }

    /** @brief Q8 four-stream norm/down/inject and up/mix for up to three independent residual rows.
     * The fixed BF16 geometry uses cached scale/bias pairs when supplied a device.
     */
    AffineHcRows
    affine_hc_q8(Id gain, Id down, Id up, std::optional<Id> inject, std::span<const Id> residuals,
                 graph::Binding status, std::span<const Id> branches = {}, std::span<const Id> pending_gates = {},
                 bool bf16_activations = false, bool prefer_fixed_shape = false, MetalMatvec* device = nullptr) {
        const bool pending = !branches.empty();
        require(supports_affine_hc_q8(gain, down, up, inject) && !residuals.empty() && residuals.size() <= 3 &&
                    (pending ? branches.size() == residuals.size() && pending_gates.size() == residuals.size()
                             : pending_gates.empty()) &&
                    status.bytes == sizeof(uint32_t),
                ErrorCode::invalid_argument,
                "Metal Tensor affine HC layout");
        const auto tokens = static_cast<uint32_t>(residuals.size());
        const auto width = static_cast<uint32_t>(weights_.at(down)->shape[0]);
        const auto rank = static_cast<uint32_t>(weights_.at(down)->shape[1]);
        const uint32_t hidden = width / 4;
        const auto d = affine_matrix(down, rank, width, 1);
        const auto u = affine_matrix(up, width, rank, 1);
        const auto i = inject ? affine_matrix(*inject, 4, width, 1) : d;
        const auto i_weight = inject.value_or(down);
        const auto params = std::array{hidden,
                                       rank,
                                       static_cast<uint32_t>(inject.has_value()),
                                       static_cast<uint32_t>(pending),
                                       static_cast<uint32_t>(bf16_activations)};
        const auto normalized = floats(uint64_t{tokens} * width, "Affine HC normalized rows");
        const auto partial = floats(uint64_t{tokens} * 4 * (rank + 4), "Affine HC stream partials");

        AffineHcRows outputs;
        std::array<graph::Binding, 3> x_read, x_update, branch, gate, mix, raw_inject;
        for (size_t t = 0; t < tokens; ++t) {
            require(size(residuals[t]) == width * sizeof(float) &&
                        (!pending ||
                         (size(branches[t]) == hidden * sizeof(float) && size(pending_gates[t]) == 4 * sizeof(float))),
                    ErrorCode::invalid_argument,
                    "Metal Tensor affine HC activation shape");
            outputs.mixed[t] = floats(hidden);
            if (inject) {
                outputs.injections[t] = floats(4);
            }
        }
        for (size_t t = 0; t < x_read.size(); ++t) {
            const auto src = std::min<size_t>(t, tokens - 1);
            const auto x = residuals[src];
            x_read[t] = read(x);
            x_update[t] = pending ? update(x) : read(x);
            branch[t] = read(pending ? branches[src] : x);
            gate[t] = read(pending ? pending_gates[src] : x);
            mix[t] = write(outputs.mixed[src]);
            raw_inject[t] = write(inject ? outputs.injections[src] : outputs.mixed[src]);
        }
        const bool fixed_shape = prefer_fixed_shape && bf16_activations && hidden == 2048 && rank == 256;
        const auto down_kernel =
            fixed_shape ? "tensor_affine_hc_norm_down_q8_bf16_r256" : "tensor_affine_hc_norm_down_q8";
        kernel(down_kernel,
               {4, rank / (fixed_shape ? 16u : 8u) + params[2], tokens},
               bf16_activations ? 256 : 128,
               {x_read[0],
                x_read[1],
                x_read[2],
                read(gain),
                read(down),
                read(d.scale),
                read(d.bias),
                read(i_weight),
                read(i.scale),
                read(i.bias),
                branch[0],
                branch[1],
                branch[2],
                gate[0],
                gate[1],
                gate[2],
                write(normalized),
                write(partial),
                status},
               {arg(19, params)});
        const bool packed = fixed_shape && device;
        const auto mix_kernel = packed        ? "tensor_affine_hc_up_mix_q8_bf16_r256_packed"
                                : fixed_shape ? "tensor_affine_hc_up_mix_q8_bf16_r256"
                                              : "tensor_affine_hc_up_mix_q8";
        const auto scales = packed ? pack_q8_coefficients(*device, up, u) : u.scale;
        const auto biases = packed ? scales : u.bias;
        kernel(mix_kernel,
               {hidden / 16, tokens, 1},
               packed ? 256 : 128,
               {read(partial), read(normalized), read(up),      read(scales),  read(biases), mix[0],      mix[1],
                mix[2],        raw_inject[0],    raw_inject[1], raw_inject[2], x_update[0],  x_update[1], x_update[2],
                branch[0],     branch[1],        branch[2],     gate[0],       gate[1],      gate[2],     status},
               {arg(21, params)});
        return outputs;
    }

    void bf16_project_8192(Id weights, Id input, Id output, graph::Binding status, bool panel_silu,
                           uint32_t tokens = 1) {
        require(tokens && (tokens == 1 || panel_silu),
                ErrorCode::invalid_argument,
                "Metal Tensor BF16 8192-wide projection token count");
        const auto rows = size(output) / (uint64_t{tokens} * sizeof(float));
        const auto x = read(input);
        require(rows && rows <= UINT32_MAX && size(output) == tokens * rows * sizeof(float) && aligned(x, 8) &&
                    x.bytes == uint64_t{tokens} * 8192 * sizeof(float) &&
                    size(weights) == rows * 8192 * sizeof(uint16_t) && status.bytes == sizeof(uint32_t),
                ErrorCode::invalid_argument,
                "Metal Tensor BF16 8192-wide projection shape");
        const uint32_t tile = panel_silu ? 2 : 8;
        kernel(panel_silu ? "tensor_bf16_project_panel_silu_4x2048_msl400_v1"
                          : "tensor_bf16_project_unblocked_k8192_msl400_v1",
               {static_cast<uint32_t>((rows + tile - 1) / tile), tokens, 1},
               panel_silu ? 64 : 128,
               {read(weights), x, write(output), status},
               {arg(4, static_cast<uint32_t>(rows))});
    }

    void project_panel_silu(Id weights, Id input, Id output, graph::Binding status) {
        if (is_affine(weights)) {
            const auto rows = static_cast<uint32_t>(size(output) / sizeof(float));
            affine_project(weights, read(input), write(output), status, {rows, 8192, 1, 1, 1, false}, {}, {}, true);
        } else {
            bf16_project_8192(weights, input, output, status, true);
        }
    }

    void project_panel_silu_pair(Id weights, std::array<Id, 2> inputs, std::array<Id, 2> outputs,
                                 graph::Binding status) {
        if (is_affine(weights)) {
            const auto rows = static_cast<uint32_t>(size(outputs[0]) / sizeof(float));
            affine_project(weights,
                           read(inputs[0]),
                           write(outputs[0]),
                           status,
                           {rows, 8192, 2, 1, 1, false},
                           {},
                           std::array{read(inputs[1]), write(outputs[1])},
                           true);
        } else {
            bf16_panel_silu_pair(weights, inputs, outputs, status);
        }
    }

    void bf16_panel_silu_pair(Id weights, std::array<Id, 2> inputs, std::array<Id, 2> outputs, graph::Binding status) {
        const auto rows = size(outputs[0]) / sizeof(float);
        const auto x0 = read(inputs[0]), x1 = read(inputs[1]);
        require(rows && rows <= UINT32_MAX && size(outputs[0]) == rows * sizeof(float) &&
                    size(outputs[1]) == size(outputs[0]) && x0.bytes == 8192 * sizeof(float) && x1.bytes == x0.bytes &&
                    aligned(x0, 8) && aligned(x1, 8) && size(weights) == rows * 8192 * sizeof(uint16_t) &&
                    status.bytes == sizeof(uint32_t),
                ErrorCode::invalid_argument,
                "Metal Tensor BF16 paired panel projection shape");
        kernel("tensor_bf16_project_panel_silu_two_4x2048_msl400_v1",
               {static_cast<uint32_t>((rows + 1) / 2), 1, 1},
               64,
               {read(weights), x0, x1, write(outputs[0]), write(outputs[1]), status},
               {arg(6, static_cast<uint32_t>(rows))});
    }

    void bf16_sigmoid_mean4_pair(Id weights, std::array<Id, 2> inputs, std::array<Id, 2> values,
                                 std::array<Id, 2> outputs, graph::Binding status) {
        const auto width = size(outputs[0]) / sizeof(float);
        const auto x0 = read(inputs[0]), x1 = read(inputs[1]);
        require(width && width <= UINT32_MAX / 4 && size(outputs[0]) == width * sizeof(float) &&
                    size(outputs[1]) == size(outputs[0]) && x0.bytes == 256 * sizeof(float) && x1.bytes == x0.bytes &&
                    aligned(x0, 16) && aligned(x1, 16) && size(weights) == width * 4 * 256 * sizeof(uint16_t) &&
                    size(values[0]) == 4 * size(outputs[0]) && size(values[1]) == size(values[0]) &&
                    status.bytes == sizeof(uint32_t),
                ErrorCode::invalid_argument,
                "Metal Tensor BF16 paired four-stream mean shape");
        kernel("tensor_bf16_project_sigmoid_mean4_two_k256_msl400_v1",
               {static_cast<uint32_t>((width + 1) / 2), 1, 1},
               64,
               {read(weights), x0, x1, read(values[0]), read(values[1]), write(outputs[0]), write(outputs[1]), status},
               {arg(8, static_cast<uint32_t>(width))});
    }

    void bf16_rms(Id input, Id gain, Id output, uint32_t rows, uint32_t width, uint32_t input_stride,
                  uint32_t gain_stride, bool centered, std::optional<Id> sigmoid_gate = {}, uint32_t batches = 1,
                  DType output_type = DType::f32, std::optional<Id> packed = {}, bool round_f32_to_bf16 = false) {
        const auto input_elements = uint64_t{rows - 1} * input_stride + width;
        const auto gain_elements = uint64_t{rows - 1} * gain_stride + width;
        const auto elements = uint64_t{batches} * rows * width;
        const bool bf16 = output_type == DType::bf16;
        require(rows && width && batches && input_stride >= width && (!gain_stride || gain_stride >= width) &&
                    (output_type == DType::f32 || (bf16 && sigmoid_gate)) &&
                    size(input) >= (uint64_t{batches - 1} * rows * input_stride + input_elements) * 4 &&
                    size(gain) >= gain_elements * 2 && size(output) == elements * (bf16 ? 2 : 4) &&
                    (!packed || (!sigmoid_gate && size(*packed) == elements * 2)) &&
                    (!round_f32_to_bf16 || !sigmoid_gate),
                ErrorCode::invalid_argument,
                "Metal Tensor BF16 RMS shape");
        const std::array p{width,
                           input_stride,
                           gain_stride,
                           static_cast<uint32_t>(centered) | (static_cast<uint32_t>(round_f32_to_bf16) << 1)};
        if (sigmoid_gate) {
            require(batches == 1 && size(*sigmoid_gate) == elements * sizeof(float),
                    ErrorCode::invalid_argument,
                    "Metal Tensor RMS gate shape");
            kernel(bf16 ? "tensor_rms_bf16_gain_sigmoid_bf16" : "tensor_rms_bf16_gain_sigmoid_msl400_v1",
                   {rows, 1, 1},
                   32,
                   {read(input), read(gain), read(*sigmoid_gate), write(output)},
                   {arg(4, p)});
        } else if (packed) {
            kernel("tensor_rms_bf16_gain_f32_bf16",
                   {rows, batches, 1},
                   32,
                   {read(input), read(gain), write(output), write(*packed)},
                   {arg(4, p), arg(5, rows)});
        } else {
            kernel("tensor_rms_bf16_gain_msl400_v1",
                   {rows, batches, 1},
                   32,
                   {read(input), read(gain), write(output)},
                   {arg(3, p), arg(4, rows)});
        }
    }

    void swiglu(graph::Binding gate, graph::Binding up, Id output, uint32_t rows, uint32_t width, uint32_t stride,
                bool bf16_activations = false) {
        const auto elements = uint64_t{rows - 1} * stride + width;
        const auto count = uint64_t{rows} * width;
        require(rows && width && stride >= width && gate.bytes >= elements * 4 && up.bytes >= elements * 4 &&
                    size(output) == count * 4 && count <= UINT32_MAX,
                ErrorCode::invalid_argument,
                "Metal Tensor SwiGLU shape");
        kernel("tensor_swiglu_split_f32_msl400_v1",
               {static_cast<uint32_t>((count + 127) / 128), 1, 1},
               128,
               {gate, up, write(output)},
               {arg(3, std::array{width, rows, stride, static_cast<uint32_t>(bf16_activations)})});
    }

    void bf16_project_swiglu2048(Id gate, Id up, Id input, Id output, graph::Binding status) {
        const auto rows = size(output) / 4;
        require(rows && rows <= UINT32_MAX && size(output) == rows * 4 && size(input) == 2048 * 4 &&
                    size(gate) == rows * 2048 * 2 && size(up) == size(gate),
                ErrorCode::invalid_argument,
                "Metal Tensor BF16 SwiGLU projection shape");
        kernel("tensor_bf16_matvec_swiglu2048_msl400_v1",
               {static_cast<uint32_t>((rows + 3) / 4), 1, 1},
               128,
               {read(gate), read(up), read(input), write(output), status},
               {arg(5, static_cast<uint32_t>(rows))});
    }

    void normalized_topk(Id scores, Id ids, Id weights, uint32_t count, uint32_t selected, uint32_t tokens = 1,
                         TopKMath math = TopKMath::f32) {
        const bool bf16_probabilities = math != TopKMath::f32;
        require(tokens && selected && selected <= count && count <= 256 &&
                    (!bf16_probabilities || ((count == 128 || count == 256) && selected <= 8)) &&
                    size(scores) == uint64_t{tokens} * count * 4 && size(ids) == uint64_t{tokens} * selected * 4 &&
                    size(weights) == size(ids),
                ErrorCode::invalid_argument,
                "Metal Tensor normalized top-k shape");
        kernel(math == TopKMath::bf16_ascending_sum ? "tensor_topk_softmax_bf16_ascending_sum"
               : math == TopKMath::bf16_ordered     ? "tensor_topk_softmax_bf16_ordered"
               : bf16_probabilities                 ? "tensor_topk_softmax_bf16"
               : selected <= 8                      ? "tensor_topk_softmax_simd8_f32_msl400_v1"
                                                    : "tensor_topk_softmax_f32_msl400_v1",
               {tokens, 1, 1},
               32,
               {read(scores), write(ids), write(weights)},
               {arg(3, std::array{count, selected})});
    }

    struct TopKRow {
        Id scores, ids, weights;
    };

    struct WindowRouteGroups {
        Id indices, tiles;
    };

    WindowRouteGroups window_route_storage(uint32_t selected) {
        const uint32_t routes = affine_window_moe_rows * selected;
        return {resource("Window expert route indices", uint64_t{routes} * sizeof(uint32_t)),
                resource("Window expert tiles", uint64_t{routes + 1} * 4 * sizeof(uint32_t))};
    }

    WindowRouteGroups group_window_routes(std::span<const graph::Binding, affine_window_moe_rows> ids, uint32_t count,
                                          uint32_t selected, graph::Binding status) {
        require(selected && selected <= 8 && count >= selected && status.bytes == sizeof(uint32_t) &&
                    std::ranges::all_of(ids, [&](const auto& row) { return row.bytes == selected * sizeof(uint32_t); }),
                ErrorCode::invalid_argument,
                "Metal Tensor window expert grouping shape");
        const auto result = window_route_storage(selected);
        kernel("tensor_group_window_expert_routes",
               {1, 1, 1},
               32,
               {ids[0], ids[1], ids[2], ids[3], write(result.indices), write(result.tiles), status},
               {arg(7, std::array{selected, count})});
        return result;
    }

    /** @brief Select and group four rows, retaining probabilities in original route order. */
    WindowRouteGroups topk_group_window_routes(std::span<const TopKRow, affine_window_moe_rows> rows, uint32_t count,
                                               uint32_t selected, graph::Binding status, TopKMath math) {
        require(selected && selected <= count && selected <= 8 && count <= 256 &&
                    (math == TopKMath::f32 || count == 128 || count == 256) && status.bytes == sizeof(uint32_t),
                ErrorCode::invalid_argument,
                "Metal Tensor grouped Top-K shape");
        std::array<graph::Binding, 2 * affine_window_moe_rows + 3> bindings;
        for (size_t i = 0; i < rows.size(); ++i) {
            require(size(rows[i].scores) == uint64_t{count} * sizeof(float) &&
                        size(rows[i].weights) == uint64_t{selected} * sizeof(float),
                    ErrorCode::invalid_argument,
                    "Metal Tensor grouped Top-K row layout");
            bindings[i] = read(rows[i].scores);
            bindings[i + rows.size()] = write(rows[i].weights);
        }
        const auto result = window_route_storage(selected);
        bindings[8] = write(result.indices);
        bindings[9] = write(result.tiles);
        bindings[10] = status;
        kernel(math == TopKMath::bf16_ascending_sum   ? "tensor_topk_group_window_bf16_ascending_sum"
               : math == TopKMath::bf16_ordered       ? "tensor_topk_group_window_bf16_ordered"
               : math == TopKMath::bf16_probabilities ? "tensor_topk_group_window_bf16"
                                                      : "tensor_topk_group_window_f32",
               {1, 1, 1},
               128,
               bindings,
               {arg(11, std::array{count, selected})});
        return result;
    }

    /** @brief Run normalized Top-K on independently allocated rows in one dispatch. */
    void normalized_topk_rows(std::span<const TopKRow> rows, uint32_t count, uint32_t selected, TopKMath math) {
        constexpr size_t max_rows = 4;
        require(!rows.empty() && rows.size() <= max_rows && selected && selected <= count && selected <= 8 &&
                    count <= 256 && (math == TopKMath::f32 || count == 128 || count == 256),
                ErrorCode::invalid_argument,
                "Metal Tensor normalized Top-K row count");
        std::array<graph::Binding, 3 * max_rows> bindings;
        for (size_t i = 0; i < max_rows; ++i) {
            const auto& row = rows[std::min(i, rows.size() - 1)];
            require(size(row.scores) == uint64_t{count} * sizeof(float) &&
                        size(row.ids) == uint64_t{selected} * sizeof(uint32_t) &&
                        size(row.weights) == uint64_t{selected} * sizeof(float),
                    ErrorCode::invalid_argument,
                    "Metal Tensor normalized Top-K row layout");
            bindings[i] = read(row.scores);
            bindings[i + max_rows] = write(row.ids);
            bindings[i + 2 * max_rows] = write(row.weights);
        }
        kernel(math == TopKMath::bf16_ascending_sum   ? "tensor_topk_softmax_rows_bf16_ascending_sum"
               : math == TopKMath::bf16_ordered       ? "tensor_topk_softmax_rows_bf16_ordered"
               : math == TopKMath::bf16_probabilities ? "tensor_topk_softmax_rows_bf16"
                                                      : "tensor_topk_softmax_rows_f32",
               {static_cast<uint32_t>(rows.size()), 1, 1},
               32,
               bindings,
               {arg(12, std::array{count, selected})});
    }

    // Route slots must follow the order returned by the router. The BF16 sum is order-sensitive.
    void add_sorted_experts_bf16(Id experts, Id inverse, Id weights, Id shared, Id gate, Id residual, Id injection,
                                 uint32_t width, uint32_t slots, uint32_t streams, uint32_t tokens,
                                 graph::Binding status, bool fp32_accumulation = false, uint64_t shared_offset = 0) {
        const auto elements = uint64_t{tokens} * width;
        const auto routes = uint64_t{tokens} * slots;
        require(width && slots && streams && tokens && size(experts) >= routes * width * sizeof(uint16_t) &&
                    size(inverse) == routes * sizeof(uint32_t) && size(weights) == routes * sizeof(float) &&
                    shared_offset <= size(shared) &&
                    size(shared) - shared_offset >= elements * (fp32_accumulation ? sizeof(uint16_t) : sizeof(float)) &&
                    size(gate) == uint64_t{tokens} * sizeof(float) &&
                    size(residual) == elements * sizeof(float) * streams && size(injection) == size(gate) * streams &&
                    status.bytes == sizeof(uint32_t),
                ErrorCode::invalid_argument,
                "Metal sorted BF16 expert reduction shape");
        kernel(fp32_accumulation ? "tensor_add_sorted_experts_fp32" : "tensor_add_sorted_experts_bf16",
               {(width - 1) / 128 + 1, tokens, 1},
               128,
               {read(experts),
                read(inverse),
                read(weights),
                read(shared, shared_offset, elements * (fp32_accumulation ? sizeof(uint16_t) : sizeof(float))),
                read(gate),
                update(residual),
                read(injection),
                status},
               {arg(8, std::array{width, slots, streams})});
    }

    void argmax(graph::Binding input, graph::Binding output) {
        const auto count = input.bytes / 4;
        require(count && input.bytes % 4 == 0 && count <= UINT32_MAX && output.bytes == 4,
                ErrorCode::invalid_argument,
                "Metal Tensor argmax shape");
        kernel("tensor_argmax_f32_msl400_v1", {1, 1, 1}, 256, {input, output}, {arg(2, static_cast<uint32_t>(count))});
    }

    /** @brief Select the first maximum in each contiguous FP32 row. */
    void argmax_rows(graph::Binding input, graph::Binding output, uint32_t columns, uint32_t rows) {
        require(columns && rows && input.bytes == checked_mul(uint64_t{columns} * rows, sizeof(float)) &&
                    output.bytes == uint64_t{rows} * sizeof(uint32_t),
                ErrorCode::invalid_argument,
                "Metal Tensor batched argmax shape");
        const uint32_t tiles = (columns - 1) / 1024 + 1;
        const auto candidates = resource("Argmax tile candidates", uint64_t{rows} * tiles * 2 * sizeof(uint32_t));
        kernel("tensor_argmax_row_tiles",
               {tiles, rows, 1},
               128,
               {input, write(candidates)},
               {arg(2, std::array{columns, tiles})});
        kernel("tensor_argmax_row_merge", {rows, 1, 1}, 128, {read(candidates), output}, {arg(2, tiles)});
    }

    void sigmoid_gate(Id x, Id gates, Id output, uint32_t rows, uint32_t width, uint32_t stride, uint32_t offset,
                      DType output_type = DType::f32, bool bf16_math = false, bool fp32_gate = false) {
        const auto count = uint64_t{rows} * width;
        const bool bf16 = output_type == DType::bf16;
        require(rows && width && count <= UINT32_MAX && offset <= stride && width <= stride - offset &&
                    (bf16 || output_type == DType::f32) && size(x) == count * 4 &&
                    size(output) == count * (bf16 ? 2 : 4) &&
                    size(gates) / 4 >= uint64_t{rows - 1} * stride + offset + width,
                ErrorCode::invalid_argument,
                "Metal Tensor sigmoid gate shape");
        const auto elements = static_cast<uint32_t>(count);
        const auto operation =
            fp32_gate   ? (bf16 ? "tensor_sigmoid_gate_bf16_fp32_math" : "tensor_sigmoid_gate_f32_fp32_math")
            : bf16_math ? (bf16 ? "tensor_sigmoid_gate_bf16_bf16_math" : "tensor_sigmoid_gate_f32_bf16_math")
                        : (bf16 ? "tensor_sigmoid_gate_bf16" : "tensor_sigmoid_gate_f32_msl400_v1");
        kernel(operation,
               {(elements - 1) / 128 + 1, 1, 1},
               128,
               {read(x), read(gates), write(output)},
               {arg(3, std::array{elements, width, stride, offset})});
    }

    void rope_split(Id input, Id phases, Id position, Id output, uint32_t rows, uint32_t width, uint32_t rotary,
                    uint32_t tokens = 1) {
        const auto count = uint64_t{rows} * width;
        require(tokens && rows && width && rotary && rotary % 2 == 0 && rotary <= width && count <= UINT32_MAX &&
                    size(input) == checked_mul(count * 4, tokens) && size(output) == size(input) &&
                    size(position) == 4 && size(phases) >= uint64_t{rotary} * 4 &&
                    size(phases) % (uint64_t{rotary} * 4) == 0,
                ErrorCode::invalid_argument,
                "Metal Tensor split RoPE shape");
        kernel("tensor_rope_split_f32_msl400_v1",
               {static_cast<uint32_t>((count + 127) / 128), tokens, 1},
               128,
               {read(input), read(phases), read(position), write(output)},
               {arg(4, std::array{width, rows, rotary, static_cast<uint32_t>(size(phases) / (uint64_t{rotary} * 4))})});
    }

    Id rms_rope_bf16_256(Id input, Id gain, Id phases, Id position, uint32_t heads, uint32_t stride, uint32_t rotary,
                         uint32_t tokens = 1, bool fp32_norm = false) {
        constexpr uint32_t width = 256;
        const uint64_t phase_bytes = uint64_t{rotary} * sizeof(float);
        require(heads && tokens && stride >= width && rotary && rotary % 2 == 0 && rotary <= width &&
                    size(input) == uint64_t{tokens} * heads * stride * sizeof(float) &&
                    size(gain) == width * sizeof(uint16_t) && size(position) == sizeof(uint32_t) &&
                    size(phases) >= phase_bytes && size(phases) % phase_bytes == 0 &&
                    size(phases) / phase_bytes <= UINT32_MAX,
                ErrorCode::invalid_argument,
                "Metal BF16 Q/K RMS and RoPE shape");
        const auto output = floats(uint64_t{tokens} * heads * width);
        kernel(fp32_norm ? "tensor_rms_rope_bf16_256_fp32" : "tensor_rms_rope_bf16_256",
               {heads, tokens, 1},
               fp32_norm ? 256 : 64,
               {read(input), read(gain), read(phases), read(position), write(output)},
               {arg(5, std::array{heads, stride, rotary, static_cast<uint32_t>(size(phases) / phase_bytes)})});
        return output;
    }

    struct Int8KvScales {
        Id keys, values;
    };

    /** @brief Normalize and rotate four Q/K rows and write BF16 K/V in a single dispatch. */
    std::array<Id, 4>
    qkv_rms_rope_bf16_four(std::span<const Id, 4> queries, std::span<const Id, 4> input_keys,
                           std::span<const Id, 4> input_values, std::span<const Id, 4> positions, Id query_gain,
                           Id key_gain, Id phases, Id keys, Id values, graph::Binding status, uint32_t heads,
                           uint32_t kv_heads, uint32_t rotary, uint32_t capacity) {
        constexpr uint32_t width = 256;
        const uint64_t query_bytes = uint64_t{heads} * width * sizeof(float);
        const uint64_t kv_bytes = uint64_t{kv_heads} * width * sizeof(float);
        const uint64_t phase_bytes = uint64_t{rotary} * sizeof(float);
        const auto cache_bytes = checked_mul(kv_bytes / 2, capacity);
        require(heads && kv_heads && heads <= UINT32_MAX - kv_heads && capacity && rotary && rotary % 2 == 0 &&
                    rotary <= width && size(query_gain) == width * sizeof(uint16_t) &&
                    size(key_gain) == size(query_gain) && size(phases) >= checked_mul(phase_bytes, capacity) &&
                    size(keys) == cache_bytes && size(values) == cache_bytes && status.bytes == sizeof(uint32_t),
                ErrorCode::invalid_argument,
                "Metal BF16 QKV preparation shape");
        std::array<Id, 4> output{};
        std::array<graph::Binding, 26> bindings;
        for (size_t row = 0; row < output.size(); ++row) {
            require(size(queries[row]) == 2 * query_bytes && size(input_keys[row]) == kv_bytes &&
                        size(input_values[row]) == kv_bytes && size(positions[row]) == sizeof(uint32_t),
                    ErrorCode::invalid_argument,
                    "Metal BF16 QKV preparation rows");
            output[row] = floats(query_bytes / sizeof(float));
            bindings[row] = read(queries[row]);
            bindings[4 + row] = read(input_keys[row]);
            bindings[8 + row] = read(input_values[row]);
            bindings[12 + row] = read(positions[row]);
            bindings[19 + row] = write(output[row]);
        }
        bindings[16] = read(query_gain);
        bindings[17] = read(key_gain);
        bindings[18] = read(phases);
        bindings[23] = update(keys);
        bindings[24] = update(values);
        bindings[25] = status;
        kernel("tensor_qkv_rms_rope_bf16_four",
               {heads + kv_heads, 4, 1},
               64,
               bindings,
               {arg(26, std::array{heads, kv_heads, rotary, capacity})});
        return output;
    }

    /** @brief Round F32 projections once as they are written into the BF16 cache. */
    void append_bf16_kv(Id input_keys, Id input_values, Id first, Id keys, Id values, graph::Binding status,
                        uint32_t tokens, uint32_t width, uint32_t capacity) {
        const auto entries = uint64_t{tokens} * width;
        const auto bytes = uint64_t{capacity} * width * sizeof(uint16_t);
        require(tokens && tokens <= capacity && width && size(input_keys) == entries * sizeof(float) &&
                    size(input_values) == size(input_keys) && size(first) == sizeof(uint32_t) && size(keys) == bytes &&
                    size(values) == bytes && status.bytes == sizeof(uint32_t),
                ErrorCode::invalid_argument,
                "Metal Tensor BF16 KV append shape");
        kernel("tensor_append_bf16_kv",
               {(width - 1) / 128 + 1, tokens, 1},
               128,
               {read(input_keys), read(input_values), read(first), update(keys), update(values), status},
               {arg(6, std::array{width, capacity})});
    }

    struct Bf16KvTail {
        Id keys, values, first;
        uint32_t rows;
    };

    void commit_int8_kv_bf16(Bf16KvTail tail, Id keys, Id values, Int8KvScales scales, graph::Binding status,
                             uint32_t width, uint32_t heads, uint32_t capacity, std::optional<Id> committed = {},
                             std::optional<Id> path = {}) {
        const auto columns = uint64_t{width} * heads;
        require((width == 128 || width == 256) && heads && tail.rows && tail.rows <= capacity &&
                    size(tail.keys) == tail.rows * columns * sizeof(uint16_t) && size(tail.values) == size(tail.keys) &&
                    size(tail.first) == sizeof(uint32_t) && size(keys) == capacity * columns &&
                    size(values) == size(keys) && size(scales.keys) == uint64_t{capacity} * heads * sizeof(float) &&
                    size(scales.values) == size(scales.keys) && status.bytes == sizeof(uint32_t) &&
                    (!committed || size(*committed) == sizeof(uint32_t)) &&
                    (!path || (committed && size(*path) == tail.rows * sizeof(uint32_t))),
                ErrorCode::invalid_argument,
                "Metal Tensor INT8 KV commit shape");
        kernel(
            "tensor_commit_int8_kv_bf16",
            {heads, tail.rows, 1},
            32,
            {read(tail.keys),
             read(tail.values),
             read(tail.first),
             update(keys),
             update(values),
             update(scales.keys),
             update(scales.values),
             status,
             read(committed.value_or(tail.first)),
             read(path.value_or(tail.first))},
            {arg(10, std::array{width, heads, capacity, tail.rows}),
             arg(11, static_cast<uint32_t>(committed.has_value()) | (static_cast<uint32_t>(path.has_value()) << 1))});
    }

    /** @brief Publish the retained prefix of a tentative BF16 K/V tail to a contiguous cache. */
    void commit_bf16_kv(Bf16KvTail tail, Id committed, Id keys, Id values, graph::Binding status, uint32_t width,
                        uint32_t capacity, std::optional<Id> path = {}) {
        const auto row_bytes = uint64_t{width} * sizeof(uint16_t);
        require(width && tail.rows && tail.rows <= capacity && size(tail.keys) == tail.rows * row_bytes &&
                    size(tail.values) == size(tail.keys) && size(tail.first) == sizeof(uint32_t) &&
                    size(committed) == sizeof(uint32_t) && size(keys) == capacity * row_bytes &&
                    size(values) == size(keys) && status.bytes == sizeof(uint32_t) &&
                    (!path || size(*path) == tail.rows * sizeof(uint32_t)),
                ErrorCode::invalid_argument,
                "Metal Tensor BF16 KV commit shape");
        kernel("tensor_commit_bf16_kv",
               {(width - 1) / 128 + 1, tail.rows, 1},
               128,
               {read(tail.keys),
                read(tail.values),
                read(tail.first),
                read(committed),
                update(keys),
                update(values),
                status,
                read(path.value_or(committed))},
               {arg(8, std::array{width, capacity, tail.rows, static_cast<uint32_t>(path.has_value())})});
    }

    struct PooledIndexCommit {
        Id projected, pooled, pending, blocks;
    };

    void commit_tiled_qsa_slots(Id keys, Id values, Id first, Id committed, Id path, uint32_t width, uint32_t capacity,
                                uint32_t rows, std::optional<PooledIndexCommit> index = {}) {
        const auto bytes = uint64_t{capacity} * width * sizeof(uint16_t);
        require(rows <= 16 && rows <= capacity && size(keys) == bytes && size(values) == bytes && size(first) == 4 &&
                    size(committed) == 4 && size(path) == rows * 4,
                ErrorCode::invalid_argument,
                "Paged QSA accepted slot layout");
        if (index) {
            constexpr auto dim = Bf16BlockIndex::width, block = Bf16BlockIndex::block_rows;
            const auto blocks = (uint64_t{capacity} + block - 1) / block;
            require(size(index->projected) == rows * dim * sizeof(float) &&
                        size(index->pooled) == rows * dim * sizeof(uint16_t) &&
                        size(index->blocks) == blocks * dim * sizeof(uint16_t) &&
                        size(index->pending) == block * size(index->blocks),
                    ErrorCode::invalid_argument,
                    "Paged QSA pooled index layout");
            kernel("tensor_tiled_qsa_commit_indexed_slots",
                   {(width - 1) / 128 + 2, 1, 1},
                   128,
                   {update(keys),
                    update(values),
                    read(first),
                    read(committed),
                    read(path),
                    read(index->projected),
                    read(index->pooled),
                    update(index->pending),
                    update(index->blocks)},
                   {arg(9, std::array{width, capacity, rows})});
            return;
        }
        kernel("tensor_tiled_qsa_commit_slots",
               {(width - 1) / 128 + 1, 1, 1},
               128,
               {update(keys), update(values), read(first), read(committed), read(path)},
               {arg(5, std::array{width, capacity, rows})});
    }

    /** @brief Store symmetric INT8 K/V with a separate F32 scale per token and KV head. */
    void append_int8_kv(Id input_keys, Id input_values, Id first, Id keys, Id values, Int8KvScales scales,
                        graph::Binding status, uint32_t tokens, uint32_t kv_heads, uint32_t width, uint32_t capacity,
                        bool bf16_values) {
        const auto entries = uint64_t{capacity} * kv_heads;
        const auto input_bytes = uint64_t{tokens} * kv_heads * width * sizeof(float);
        require(tokens && tokens <= capacity && kv_heads && (width == 128 || width == 256) &&
                    size(input_keys) == input_bytes && size(input_values) == input_bytes &&
                    size(first) == sizeof(uint32_t) && size(keys) == entries * width && size(values) == size(keys) &&
                    size(scales.keys) == entries * sizeof(float) && size(scales.values) == size(scales.keys) &&
                    status.bytes == sizeof(uint32_t),
                ErrorCode::invalid_argument,
                "Metal Tensor INT8 KV append shape");
        kernel("tensor_append_int8_kv",
               {kv_heads, tokens, 1},
               32,
               {read(input_keys),
                read(input_values),
                read(first),
                update(keys),
                update(values),
                update(scales.keys),
                update(scales.values),
                status},
               {arg(8, std::array{width, kv_heads, capacity, static_cast<uint32_t>(bf16_values)})});
    }

    /** @brief Expand the visible INT8 history for the split causal GQA matrix kernels. */
    std::pair<Id, Id> unpack_int8_kv(Id keys, Id values, Int8KvScales scales, Id first, uint32_t tokens,
                                     uint32_t kv_heads, uint32_t width, uint32_t history) {
        const auto entries = uint64_t{history} * kv_heads;
        require(tokens && tokens <= history && kv_heads && (width == 128 || width == 256) &&
                    size(keys) >= entries * width && size(values) == size(keys) &&
                    size(scales.keys) >= entries * sizeof(float) && size(scales.values) == size(scales.keys) &&
                    size(first) == sizeof(uint32_t),
                ErrorCode::invalid_argument,
                "Metal Tensor INT8 KV unpack shape");
        const auto bytes = entries * width * sizeof(uint16_t);
        const auto unpacked_keys = resource("Causal GQA unpacked keys", bytes);
        const auto unpacked_values = resource("Causal GQA unpacked values", bytes);
        kernel("tensor_unpack_int8_kv",
               {kv_heads, history, 1},
               32,
               {read(keys),
                read(values),
                read(scales.keys),
                read(scales.values),
                read(first),
                write(unpacked_keys),
                write(unpacked_values)},
               {arg(7, std::array{width, kv_heads, history, tokens})});
        return {unpacked_keys, unpacked_values};
    }

    /** @brief Batched causal attention over F16 or BF16 KV, with BF16 matrix operands and F32 softmax. */
    void causal_gqa(Id q, Id keys, Id values, Id first_position, Id output, graph::Binding status, uint32_t tokens,
                    uint32_t heads, uint32_t kv_heads, uint32_t width, uint32_t history_limit,
                    DType cache_type = DType::f16) {
        const auto kv_width = uint64_t{kv_heads} * width;
        const auto queries = uint64_t{tokens} * heads * width;
        require(tokens && heads && kv_heads && heads % kv_heads == 0 && width && width <= 256 && width % 32 == 0 &&
                    history_limit >= tokens && size(q) == checked_mul(queries, sizeof(float)) &&
                    size(output) == size(q) && size(first_position) == sizeof(uint32_t) && size(keys) == size(values) &&
                    size(keys) >= checked_mul(kv_width * history_limit, 2) && status.bytes == sizeof(uint32_t) &&
                    (cache_type == DType::f16 || cache_type == DType::bf16),
                ErrorCode::invalid_argument,
                "Metal Tensor causal GQA shape");
        const auto shape = std::array{tokens, heads, kv_heads, width, history_limit};
        const auto scores = floats(checked_mul(uint64_t{tokens} * heads, history_limit), "Causal GQA scores");
        const auto token_tiles = (tokens - 1) / 16 + 1;
        kernel(cache_type == DType::bf16 ? "tensor_causal_gqa_qk_bf16" : "tensor_causal_gqa_qk_f16",
               {(history_limit - 1) / 32 + 1, token_tiles, heads},
               64,
               {read(q), read(keys), read(first_position), write(scores)},
               {arg(4, shape)});
        kernel("tensor_causal_gqa_softmax_f32",
               {heads, tokens, 1},
               32,
               {update(scores), read(first_position), status},
               {arg(3, shape)});
        kernel(cache_type == DType::bf16 ? "tensor_causal_gqa_pv_bf16" : "tensor_causal_gqa_pv_f16",
               {width / 32, token_tiles, heads},
               64,
               {read(scores), read(values), read(first_position), write(output), status},
               {arg(5, shape)});
    }

    /** @brief Fused causal SDPA. BF16 and INT8 caches use the ordered BF16 tile pack. */
    void causal_sdpa(Id query, Id keys, Id values, Id first, Id output, graph::Binding status, CausalSdpaShape shape,
                     CausalSdpaMath math = CausalSdpaMath::online, std::optional<Int8KvScales> scales = {},
                     DType cache_type = DType::f16) {
        require((cache_type == DType::f16 || (cache_type == DType::bf16 && !scales)) &&
                    ((!scales && cache_type == DType::f16) || math == CausalSdpaMath::ordered_bf16_probabilities),
                ErrorCode::unsupported,
                "INT8 or BF16 tiled SDPA requires the ordered BF16 pack");
        if (math == CausalSdpaMath::ordered_bf16_probabilities) {
            const auto [tokens, heads, kv_heads, width, capacity, scale] = shape;
            const auto stride = uint64_t{kv_heads} * width * sizeof(uint16_t);
            require(capacity && capacity <= ordered_sdpa_capacity && width == 256 && size(keys) == size(values) &&
                        size(keys) >= checked_mul(capacity, scales ? stride / 2 : stride) &&
                        (!scales || (size(scales->keys) >= uint64_t{capacity} * kv_heads * sizeof(float) &&
                                     size(scales->values) == size(scales->keys))),
                    ErrorCode::unsupported,
                    "Ordered tiled SDPA requires a populated 256-wide KV cache");
            const auto blocks = (capacity - 1) / ordered_sdpa_kv_tile + 1;
            const auto bytes = checked_mul(uint64_t{blocks} * ordered_sdpa_kv_tile, stride);
            const auto packed_keys = resource("SDPA tiled BF16 keys", bytes);
            const auto packed_values = resource("SDPA BF16 values", bytes);
            const auto params = std::array{tokens, heads, kv_heads, width, capacity, std::bit_cast<uint32_t>(scale)};
            const std::array grid{width / ordered_sdpa_kv_tile, blocks, kv_heads};
            if (scales) {
                kernel("tensor_causal_sdpa_pack_int8_kv",
                       grid,
                       128,
                       {read(keys),
                        read(values),
                        read(first),
                        write(packed_keys),
                        write(packed_values),
                        read(scales->keys),
                        read(scales->values)},
                       {arg(7, params)});
            } else {
                kernel(cache_type == DType::bf16 ? "tensor_causal_sdpa_pack_bf16_kv" : "tensor_causal_sdpa_pack_kv",
                       grid,
                       128,
                       {read(keys), read(values), read(first), write(packed_keys), write(packed_values)},
                       {arg(5, params)});
            }
            keys = packed_keys;
            values = packed_values;
        }
        auto attention = causal_sdpa_f16_kernel(
            shape, {read(query), read(keys), read(values), read(first), write(output), status}, {}, math);
        description.nodes.push_back({"Tiled causal SDPA", std::move(attention), {}});
    }

    struct VectorGqaRow {
        Id query, history, output;
        std::optional<Id> gates;
    };

    struct VectorGqaPages {
        Id table;
        uint32_t rows_per_page;
    };

    struct PagedQsaInput {
        Id queries;
        Bf16KvTail tail;
        bool cache_slots;
        Id dispatch_plan;
    };

    // Q and gate are interleaved by head. BF16 K and V follow the Q/gate segment.
    PagedQsaInput
    tiled_qsa_prepare(Id packed, Id q_gain, Id k_gain, Id frequencies, Id first, uint32_t rows, uint32_t capacity,
                      std::optional<Id> tree = {}, std::optional<std::array<Id, 2>> cache = {}) {
        constexpr uint64_t head = 256, kv_width = 2 * head, packed_width = 36 * head;
        const uint32_t padded = rows > 8 ? 16 : 8;
        require(rows && rows <= (tree ? 16u : 8u) && rows <= capacity &&
                    size(packed) == std::max(rows, 8u) * packed_width * sizeof(uint16_t) &&
                    size(q_gain) == head * sizeof(uint16_t) && size(k_gain) == size(q_gain) &&
                    rotary_table(frequencies) && size(first) == sizeof(uint32_t),
                ErrorCode::invalid_argument,
                "Metal Tensor short QSA preparation shape");
        const auto queries = resource("Short QSA queries", padded * 16 * head * sizeof(uint16_t));
        // Dense eight-row verification may split the query tile in half.
        // Keep the original grid for sparse paths and the common reduction.
        const auto dispatch = resource("QSA paged dispatch plan", (tree && rows == 8 ? 8 : 4) * sizeof(uint32_t));
        const Bf16KvTail tail =
            cache ? Bf16KvTail{(*cache)[0], (*cache)[1], first, rows}
                  : Bf16KvTail{resource("Short QSA tentative keys", rows * kv_width * sizeof(uint16_t)),
                               resource("Short QSA tentative values", rows * kv_width * sizeof(uint16_t)),
                               first,
                               rows};
        kernel("tensor_tiled_qsa_prepare",
               {18, padded, 1},
               256,
               {read(packed),
                read(q_gain),
                read(k_gain),
                read(frequencies),
                read(first),
                write(queries),
                cache ? update(tail.keys) : write(tail.keys),
                cache ? update(tail.values) : write(tail.values),
                read(tree.value_or(first)),
                write(dispatch)},
               {arg(9,
                    std::array{rows,
                               capacity,
                               static_cast<uint32_t>(tree.has_value()),
                               static_cast<uint32_t>(cache.has_value())}),
                arg(11, static_cast<uint32_t>(size(frequencies)))});
        // Binding 9 is the ABI constant; the plan is buffer 10.
        auto& prepare = std::get<graph::Kernel>(description.nodes.back().operation);
        prepare.bindings.back().index = 10;
        return {queries, tail, cache.has_value(), dispatch};
    }

    struct PagedQsaOutput {
        AffineRegisterInput table;
        std::optional<Id> bf16;
    };

    PagedQsaOutput tiled_qsa_attention(Id packed, const PagedQsaInput& input, Id keys, Id values, VectorGqaPages pages,
                                       uint32_t capacity, std::optional<Id> masks = {}, std::optional<Id> tree = {},
                                       std::optional<Id> tail_mask = {}, std::optional<Int8KvScales> scales = {}) {
        constexpr uint32_t kv_heads = 2, tile_rows = 64, width = 256;
        // The device chooses the live grid from the cursor. Bound scratch by
        // the maximum number of 16-page partitions reachable in this cache.
        const uint32_t splits = std::clamp((capacity + 511u) / 512u, 32u, 128u);
        const auto& tail = input.tail;
        constexpr auto row_bytes = kv_heads * width * sizeof(uint16_t);
        require(
            capacity && pages.rows_per_page == 32 && tail.rows && tail.rows <= (tree ? 16u : 8u) &&
                tail.rows <= capacity && size(pages.table) == ((capacity - 1) / 32 + 1) * sizeof(uint32_t) &&
                size(keys) == capacity * row_bytes / (scales ? 2 : 1) && size(values) == size(keys) &&
                (!scales || (input.cache_slots && size(scales->keys) == uint64_t{capacity} * kv_heads * sizeof(float) &&
                             size(scales->values) == size(scales->keys))) &&
                size(tail.keys) == (input.cache_slots && !scales ? capacity : tail.rows) * row_bytes &&
                size(tail.values) == size(tail.keys) &&
                size(input.queries) == (tail.rows > 8 ? 2 : 1) * kv_heads * tile_rows * width * sizeof(uint16_t) &&
                size(packed) == std::max(tail.rows, 8u) * 36 * width * sizeof(uint16_t) &&
                size(tail.first) == sizeof(uint32_t) &&
                (!tree || (masks.has_value() == tail_mask.has_value() &&
                           (!tail_mask || size(*tail_mask) == tail.rows * sizeof(uint32_t)))),
            ErrorCode::invalid_argument,
            "Metal Tensor short paged QSA shape");
        const auto blocks = (capacity - 1) / 4 + 1, words = (blocks + 31) / 32;
        const auto partitions = tree ? tail.rows : 1u;
        auto selection = tail.first;
        if (masks) {
            require(size(*masks) == uint64_t{tail.rows} * words * 4,
                    ErrorCode::invalid_argument,
                    "Short QSA block masks shape");
            selection = resource("Short QSA tile block list", (uint64_t{blocks} + 1) * 4 * partitions);
            kernel("tensor_tiled_qsa_prefill_lists",
                   {partitions, 1, 1},
                   256,
                   {read(*masks), read(tail.first), write(selection)},
                   {arg(3, std::array{tail.rows | (partitions > 1 ? 0x80000000u : 0u), words, blocks + 1})});
        }
        const bool single_path = tree && masks && input.cache_slots && !scales && tail.rows == 8;
        const bool halves = tree && !masks && input.cache_slots && !scales && tail.rows == 8;
        const uint32_t partial_rows = single_path ? tile_rows / 8 : tile_rows;
        const auto partials = floats(partitions * splits * kv_heads * partial_rows * width, "Short QSA partials");
        const auto statistics =
            floats(partitions * splits * kv_heads * partial_rows * 2, "Short QSA softmax statistics");
        const auto table = tiled_q8_table(tail.rows, 16 * width);
        const auto bf16 = tree || tail.rows <= GGUF_COLUMN_ROWS
                              ? std::optional(resource("Short QSA BF16 output", tail.rows * 16 * width * 2))
                              : std::nullopt;
        const auto params = std::array{tail.rows,
                                       capacity,
                                       masks ? blocks + 1 : 0u,
                                       static_cast<uint32_t>(tree.has_value()) | (input.cache_slots ? 2u : 0u)};
        kernel(halves        ? "tensor_tiled_qsa_half_attention"
               : single_path ? "tensor_tiled_qsa_path_attention"
               : scales      ? "tensor_tiled_qsa_attention_int8"
                             : "tensor_tiled_qsa_attention",
               {splits * kv_heads * (halves ? 2u : 1u), partitions, 1},
               single_path ? 64u : 256u,
               {read(input.queries),
                read(keys),
                read(values),
                read(pages.table),
                read(tail.keys),
                read(tail.values),
                read(tail.first),
                write(partials),
                write(statistics),
                read(selection),
                read(tree.value_or(tail.first)),
                read(tail_mask.value_or(tail.first)),
                read(scales ? scales->keys : tail.first),
                read(scales ? scales->values : tail.first),
                read(input.dispatch_plan)},
               {arg(14, params)});
        auto& attention = std::get<graph::Kernel>(description.nodes.back().operation);
        attention.bindings.back().index = 15;
        attention.indirect = graph::Indirect{input.dispatch_plan, halves ? 4u * sizeof(uint32_t) : 0u};
        kernel(single_path ? "tensor_tiled_qsa_path_reduce_bf16"
               : bf16      ? "tensor_tiled_qsa_reduce_bf16"
                           : "tensor_tiled_qsa_reduce",
               {kv_heads, tile_rows * (tail.rows > 8 ? 2u : 1u), 1},
               256,
               {read(partials),
                read(statistics),
                read(packed),
                read(tail.first),
                write(bf16.value_or(table.table)),
                bf16 ? read(packed) : write(table.sums),
                read(selection),
                read(input.dispatch_plan),
                read(tree.value_or(tail.first))},
               {arg(7, std::array{tail.rows, capacity, params[2]})});
        auto& reduce = std::get<graph::Kernel>(description.nodes.back().operation);
        reduce.bindings[7].index = 8;
        reduce.bindings[8].index = 9;
        return {table, bf16};
    }

    struct Bf16BlockIndex {
        static constexpr uint32_t width = 128, block_rows = 4, query_heads = 4, rotary_pairs = 32;
        Id pending, blocks;
    };

    /** @brief Normalize and rotate four 128-wide query heads at each row's logical position. */
    Id bf16_index_queries(Id input, Id gain, Id frequencies, Id first, uint32_t rows, std::optional<Id> tree = {}) {
        constexpr auto width = Bf16BlockIndex::width, heads = Bf16BlockIndex::query_heads;
        require(rows && size(input) == uint64_t{rows} * heads * width * sizeof(float) &&
                    size(gain) == width * sizeof(uint16_t) && rotary_table(frequencies) &&
                    size(first) == sizeof(uint32_t) && (!tree || size(*tree) == uint64_t{rows} * 16),
                ErrorCode::invalid_argument,
                "Metal Tensor BF16 index query shape");
        const auto queries = resource("BF16 index queries", uint64_t{rows} * heads * width * sizeof(uint16_t));
        kernel("tensor_index_queries_bf16",
               {heads, rows, 1},
               width,
               {read(input), read(gain), read(frequencies), read(first), read(tree.value_or(first)), write(queries)},
               {arg(6, static_cast<uint32_t>(tree.has_value())), arg(7, static_cast<uint32_t>(size(frequencies)))});
        return queries;
    }

    /** @brief Pool completed blocks along each candidate's ancestor path. */
    Id bf16_index_pool_tree(Id input, Id pending, Id gain, Id frequencies, Id first, Id tree, uint32_t rows) {
        constexpr auto width = Bf16BlockIndex::width, block_rows = Bf16BlockIndex::block_rows;
        require(rows && size(input) == uint64_t{rows} * width * sizeof(float) &&
                    size(pending) % (block_rows * width * sizeof(uint16_t)) == 0 &&
                    size(gain) == width * sizeof(uint16_t) && rotary_table(frequencies) &&
                    size(first) == sizeof(uint32_t) && size(tree) == uint64_t{rows} * 16,
                ErrorCode::invalid_argument,
                "Metal Tensor BF16 index tree shape");
        const auto pooled = resource("BF16 index branch blocks", uint64_t{rows} * width * sizeof(uint16_t));
        kernel("tensor_index_pool_tree_bf16",
               {rows, 1, 1},
               width,
               {read(input), read(pending), read(gain), read(frequencies), read(first), read(tree), write(pooled)},
               {arg(7, static_cast<uint32_t>(size(frequencies)))});
        return pooled;
    }

    /** @brief Append a contiguous batch and retain the incomplete BF16 block for the next batch. */
    void bf16_index_append(Id input, Id gain, Id frequencies, Id first, Bf16BlockIndex index, uint32_t rows) {
        constexpr auto width = Bf16BlockIndex::width, block_rows = Bf16BlockIndex::block_rows;
        require(rows && size(input) == uint64_t{rows} * width * sizeof(float) &&
                    size(index.pending) == block_rows * size(index.blocks) &&
                    size(index.blocks) % (width * sizeof(uint16_t)) == 0 && size(gain) == width * sizeof(uint16_t) &&
                    rotary_table(frequencies) && size(first) == sizeof(uint32_t),
                ErrorCode::invalid_argument,
                "Metal Tensor BF16 index append shape");
        // The first row can start three rows into a block.
        const auto groups = (rows - 1) / block_rows + 1 + static_cast<uint32_t>((rows - 1) % block_rows != 0);
        kernel("tensor_index_append_batch_bf16",
               {groups, 1, 1},
               width,
               {read(input), read(gain), read(frequencies), read(first), update(index.pending), update(index.blocks)},
               {arg(6, rows), arg(7, static_cast<uint32_t>(size(frequencies)))});
    }

    /** @brief Publish the accepted rows, optionally in tree order with precomputed complete blocks. */
    void bf16_index_commit(Id input, Id gain, Id frequencies, Id first, Bf16BlockIndex index, Id committed,
                           std::optional<Id> path = {}, std::optional<Id> pooled = {}) {
        constexpr auto width = Bf16BlockIndex::width, block_rows = Bf16BlockIndex::block_rows;
        const auto rows = size(input) / (width * sizeof(float));
        require(rows && size(input) == rows * width * sizeof(float) &&
                    size(index.pending) == block_rows * size(index.blocks) &&
                    size(index.blocks) % (width * sizeof(uint16_t)) == 0 && size(gain) == width * sizeof(uint16_t) &&
                    rotary_table(frequencies) && size(first) == sizeof(uint32_t) &&
                    size(committed) == sizeof(uint32_t) && (!path || size(*path) == rows * sizeof(uint32_t)) &&
                    (!pooled || size(*pooled) == rows * width * sizeof(uint16_t)),
                ErrorCode::invalid_argument,
                "Metal Tensor BF16 index commit shape");
        kernel("tensor_index_commit_bf16",
               {1, 1, 1},
               width,
               {read(input),
                read(gain),
                read(frequencies),
                read(first),
                update(index.pending),
                update(index.blocks),
                read(committed),
                read(path.value_or(committed)),
                read(pooled.value_or(input))},
               {arg(9, std::array{static_cast<uint32_t>(path.has_value()), static_cast<uint32_t>(pooled.has_value())}),
                arg(10, static_cast<uint32_t>(size(frequencies)))});
    }

    /** @brief Score a single sequence's committed BF16 index, with optional branch-local blocks. */
    Id tiled_index_scores(Id queries, Id index, Id first, uint32_t blocks, uint32_t rows, std::optional<Id> tree = {},
                          std::optional<Id> branch_keys = {}) {
        constexpr uint32_t dim = 128, heads = 4, tile = 32;
        require(blocks && rows && size(first) == sizeof(uint32_t) &&
                    size(index) == uint64_t{blocks} * dim * sizeof(uint16_t) &&
                    size(queries) == uint64_t{rows} * heads * dim * sizeof(uint16_t) &&
                    (tree ? (rows <= 16 && branch_keys && size(*tree) == rows * 16u &&
                             size(*branch_keys) == uint64_t{rows} * dim * sizeof(uint16_t))
                          : !branch_keys),
                ErrorCode::invalid_argument,
                "Metal BF16 sparse index score shape");
        const auto scores = floats(uint64_t{blocks} * rows, "BF16 sparse index scores");
        const bool prefill = !tree && rows > 1;
        kernel(prefill ? "tensor_tiled_index_prefill_scores" : "tensor_tiled_index_scores",
               {(blocks - 1) / tile + 1 + static_cast<uint32_t>(tree.has_value()), (rows + 7) / 8, 1},
               256,
               {read(queries),
                read(index),
                read(first),
                read(tree.value_or(first)),
                read(branch_keys.value_or(index)),
                write(scores)},
               {arg(6, std::array{blocks, rows, static_cast<uint32_t>(tree.has_value())})});
        return scores;
    }

    Id tiled_qsa_prefill(Id qkv, Id q_gain, Id k_gain, Id frequencies, Id first, Id keys, Id values,
                         VectorGqaPages pages, uint32_t rows, uint32_t capacity, std::optional<Id> masks = {},
                         std::optional<Int8KvScales> scales = {}, std::optional<graph::Binding> status = {}) {
        constexpr uint64_t head = 256, kv = 2 * head, packed = 36 * head, output = 16 * head;
        require(rows && rows <= capacity && pages.rows_per_page == 32 &&
                    size(qkv) >= rows * packed * sizeof(uint16_t) && size(q_gain) == head * 2 &&
                    size(k_gain) == size(q_gain) && size(first) == 4 && rotary_table(frequencies) &&
                    size(keys) == capacity * kv * (scales ? 1 : 2) && size(values) == size(keys) &&
                    (!scales || status) && size(pages.table) >= uint64_t{(capacity + 31) / 32} * sizeof(uint32_t),
                ErrorCode::invalid_argument,
                "Metal prefill QSA shape");
        const auto tiles = (rows - 1) / 8 + 1;
        // Splash's sparse plan shares 32 splits across the tiles. At the
        // supported history sizes a single tile also uses 32 splits.
        const auto splits = std::max(1u, 32 / tiles);
        const uint32_t blocks = (capacity + 3) / 4, words = (blocks + 31) / 32;
        const auto list_stride = masks ? blocks + 1 : 0;
        auto lists = first;
        if (masks) {
            require(size(*masks) == uint64_t{rows} * words * sizeof(uint32_t),
                    ErrorCode::invalid_argument,
                    "Metal prefill QSA block masks");
            lists = resource("prefill QSA block lists", uint64_t{tiles} * list_stride * sizeof(uint32_t));
            kernel("tensor_tiled_qsa_prefill_lists",
                   {tiles, 1, 1},
                   256,
                   {read(*masks), read(first), write(lists)},
                   {arg(3, std::array{rows, words, list_stride})});
        }
        const auto queries = resource("prefill QSA BF16 queries", tiles * 8 * output * 2);
        const auto projected = view(qkv, graph::Access::read, 0, rows * packed * sizeof(uint16_t));
        const auto dispatch = resource("Prefill QSA paged dispatch plan", 4 * sizeof(uint32_t));
        const auto params = std::array{rows, capacity, list_stride, splits};
        const auto temp_keys = scales ? resource("Prefill BF16 keys for INT8 cache", rows * kv * 2) : keys;
        const auto temp_values = scales ? resource("Prefill BF16 values for INT8 cache", rows * kv * 2) : values;
        kernel(scales ? "tensor_tiled_qsa_prefill_prepare_linear_kv" : "tensor_tiled_qsa_prefill_prepare",
               {18, tiles * 8, 1},
               256,
               {projected,
                read(q_gain),
                read(k_gain),
                read(frequencies),
                read(first),
                write(queries),
                scales ? write(temp_keys) : update(keys),
                scales ? write(temp_values) : update(values),
                read(pages.table),
                write(dispatch)},
               {arg(9, params), arg(11, static_cast<uint32_t>(size(frequencies)))});
        std::get<graph::Kernel>(description.nodes.back().operation).bindings.back().index = 10;
        if (scales) {
            commit_int8_kv_bf16(
                {temp_keys, temp_values, first, rows}, keys, values, *scales, *status, head, 2, capacity);
        }
        const auto slots = uint64_t{tiles} * splits * 2 * 64;
        const auto partials = floats(slots * head, "prefill QSA FP32 partials");
        const auto statistics = floats(slots * 2, "prefill QSA softmax statistics");
        const auto out = resource("prefill QSA BF16 output", rows * output * 2);
        kernel(scales ? "tensor_tiled_qsa_prefill_attention_int8" : "tensor_tiled_qsa_prefill_attention",
               {splits * 2, tiles, 1},
               256,
               {read(queries),
                read(keys),
                read(values),
                read(pages.table),
                read(first),
                read(first),
                read(first),
                write(partials),
                write(statistics),
                read(lists),
                read(first),
                read(first),
                read(scales ? scales->keys : first),
                read(scales ? scales->values : first),
                read(dispatch)},
               {arg(14, params)});
        auto& attention = std::get<graph::Kernel>(description.nodes.back().operation);
        attention.bindings.back().index = 15;
        attention.indirect = graph::Indirect{dispatch, 0};
        kernel("tensor_tiled_qsa_prefill_reduce",
               {2, 64, tiles},
               256,
               {read(partials), read(statistics), projected, read(first), write(out), read(lists), read(dispatch)},
               {arg(6, params)});
        std::get<graph::Kernel>(description.nodes.back().operation).bindings.back().index = 7;
        return out;
    }

    [[nodiscard]]
    bool supports_affine_vocab_head(Id weights, uint32_t rows, uint32_t columns) const {
        const auto& matrix = *weights_.at(weights);
        return matrix.affine && (matrix.affine->bits == 6 || matrix.affine->bits == 8) &&
               matrix.affine->group_size == 64 && matrix.affine->scales.dtype == DType::bf16 &&
               matrix.affine->biases.dtype == DType::bf16 && matrix.shape.size() == 2 && matrix.shape[0] == columns &&
               matrix.shape[1] == rows && rows % 64 == 0 && columns % 256 == 0;
    }

    std::array<graph::Binding, 3>
    tiled_q6_head_planes(MetalMatvec& device, Id weights, uint32_t rows, uint32_t columns) {
        const auto q = affine_matrix(weights, rows, columns, 1);
        const uint64_t low = uint64_t{rows} * columns / 2, high = low / 2;
        const uint64_t meta = uint64_t{rows} * (columns / 64) * 4;
        auto found = tiled_affine_planes_.find(weights);
        if (found == tiled_affine_planes_.end()) {
            MetalTensorGraphBuilder cold;
            cold.description.key = description.key;
            cold.description.key.execution_profile = "tiled-q6-head-repack";
            cold.description.key.output = graph::OutputMode::selected;
            const auto raw = [&](Id id) {
                return cold.read(cold.weight(description.resources[id].label, *weights_.at(id)));
            };
            const auto packed = cold.resource("vocabulary head planes", low + high + meta, Kind::output);
            cold.description.observables.push_back(packed);
            const auto groups = rows * (columns / 32);
            cold.kernel("tensor_tiled_repack_q6",
                        {(groups - 1) / 256 + 1, 1, 1},
                        256,
                        {raw(weights),
                         raw(q.scale),
                         raw(q.bias),
                         cold.write(packed, 0, low),
                         cold.write(packed, low, high),
                         cold.write(packed, low + high, meta)},
                        {arg(6, std::array{rows, columns})});
            auto graph = cold.compile(device, cold.description, 0);
            tensor_graph_take(graph.execute(graph.plan().key(), {}, {}));
            const auto id = resource("vocabulary head planes", low + high + meta, Kind::weight);
            external_.emplace(
                id, tensor_graph_take(device.read_only_graph_output(cold.external_.at(packed), 0, low + high + meta)));
            found = tiled_affine_planes_.emplace(weights, id).first;
        }
        const auto planes = found->second;
        return {read(planes, 0, low), read(planes, low, high), read(planes, low + high, meta)};
    }


    Id affine_column_vocab_head(MetalMatvec& device, Id weights, Id input, uint32_t rows, uint32_t columns,
                                uint32_t tokens, uint32_t first = 0, uint32_t count = 0) {
        require(
            supports_affine_vocab_head(weights, rows, columns), ErrorCode::unsupported, "Metal Q6/Q8 G64 column head");
        const bool q6 = weights_.at(weights)->affine->bits == 6;
        auto planes = [&] {
            if (q6) {
                return tiled_q6_head_planes(device, weights, rows, columns);
            }
            const auto q8 = pack_tiled_affine_planes(device, weights, rows, columns);
            return std::array{q8.codes, q8.codes, q8.metadata};
        }();
        // Aligned row ranges share the prepacked code and coefficient planes.
        if (count || first) {
            require(first <= rows && count && count <= rows - first && first % QUANT_TILE_ROWS == 0 &&
                        count % GGUF_TILE_COLUMNS == 0,
                    ErrorCode::invalid_argument,
                    "Column head row range");
            for (auto& plane : planes) {
                const auto stride = plane.bytes / rows;
                plane.offset += stride * first;
                plane.bytes = stride * count;
            }
            rows = count;
        }
        const auto result = floats(uint64_t{tokens} * rows, "column logits", Kind::output);
        if (tokens == 8 && columns == 2048 && rows >= 8192 && device.apple_gpu_family() == 9 &&
            DispatchPolicy{device.device_name(), device.gpu_core_count()}.tiled_column_splits(
                rows, columns, q6 ? 104 : 136) == 1) {
            require(size(input) == uint64_t{tokens} * columns * sizeof(uint16_t),
                    ErrorCode::invalid_argument,
                    "Metal Q6/Q8 MPP input shape");
            kernel(q6 ? "tensor_q6_mpp_logits_r8" : "tensor_q8_mpp_logits_r8",
                   {rows / 32, 1, 1},
                   256,
                   {read(input), planes[0], planes[1], planes[2], write(result)},
                   {arg(5, std::array{columns, rows})});
            return result;
        }
        tiled_column(device,
                     q6 ? "tensor_tiled_q6_column_logits" : "tensor_tiled_q8_column_logits",
                     input,
                     planes[0],
                     planes[1],
                     planes[2],
                     write(result),
                     tokens,
                     rows,
                     columns,
                     rows,
                     q6 ? 104 : 136);
        return result;
    }

    Id affine_register_vocab_head(MetalMatvec& device, Id weights, AffineRegisterInput input, uint32_t rows) {
        const auto columns = input.columns;
        require(supports_affine_vocab_head(weights, rows, columns),
                ErrorCode::unsupported,
                "Metal Q6/Q8 G64 register head");
        if (weights_.at(weights)->affine->bits == 8) {
            const auto planes = pack_tiled_affine_planes(device, weights, rows, columns);
            const auto output = floats(uint64_t{GGUF_TABLE16_ROWS} * rows, "Vocabulary logits", Kind::output);
            kernel("tensor_tiled_q8_register_logits",
                   {rows / 64, 1, 1},
                   GGUF_REGISTER_THREADS,
                   {read(input.table), read(input.sums), planes.codes, planes.codes, planes.metadata, write(output)},
                   {arg(6, GgufDecodeParams{columns, 1, rows, 0, 0})});
            return output;
        }
        const auto planes = tiled_q6_head_planes(device, weights, rows, columns);
        const auto output = floats(uint64_t{8} * rows, "Vocabulary logits", Kind::output);
        kernel("tensor_tiled_q6_register_logits",
               {rows / 64, 1, 1},
               GGUF_REGISTER_THREADS,
               {read(input.table), read(input.sums), planes[0], planes[1], planes[2], write(output)},
               {arg(6, GgufDecodeParams{columns, 1, rows, 0, 0})});
        return output;
    }

    Id select_accepted_rows(Id input, Id path, Id count, uint32_t rows) {
        require(rows && size(input) % rows == 0 && size(input) / rows <= UINT32_MAX &&
                    size(path) == rows * sizeof(uint32_t) && size(count) == sizeof(uint32_t),
                ErrorCode::invalid_argument,
                "Metal accepted branch row layout");
        const auto row_bytes = static_cast<uint32_t>(size(input) / rows);
        const auto output = resource("Accepted branch rows", size(input));
        kernel("tensor_select_accepted_rows",
               {(row_bytes - 1) / 2048 + 1, rows, 1},
               128,
               {read(input), read(path), read(count), write(output)},
               {arg(4, row_bytes)});
        return output;
    }

    Id trim_tiled_bf16(Id input, uint32_t rows, uint32_t columns) {
        const auto bytes = uint64_t{rows} * columns * sizeof(uint16_t);
        require(rows && columns && size(input) >= bytes, ErrorCode::invalid_argument, "Metal BF16 live row extent");
        if (size(input) == bytes) {
            return input;
        }
        const auto output = resource("Live BF16 rows", bytes);
        copy(input, output, bytes);
        return output;
    }

    Id widen_tiled_q8_rows(Id input, uint32_t rows, uint32_t columns) {
        const auto elements = uint64_t{rows} * columns;
        require(rows && columns && elements <= UINT32_MAX && size(input) >= elements * sizeof(uint16_t),
                ErrorCode::invalid_argument,
                "Metal Tensor Q8 register output shape");
        const auto output = floats(elements);
        kernel("tensor_tiled_qsa_widen",
               {static_cast<uint32_t>((elements - 1) / 128 + 1), 1, 1},
               128,
               {read(input), write(output)},
               {arg(2, static_cast<uint32_t>(elements))});
        return output;
    }

    /** @brief Short-window F32 vector attention over F16, BF16 or INT8 KV.
     * Each history binding holds the inclusive causal position, or a count followed by indices.
     * Indexed history can set the high bit of its count to denote an implicit contiguous range.
     * When present, gates are interleaved with the query projection, one query/gate pair per head.
     * BF16 gating rounds the attention result, gate, sigmoid and final product.
     */
    void vector_gqa_f16(Id keys, Id values, std::span<const VectorGqaRow> rows, uint32_t heads, uint32_t kv_heads,
                        uint32_t width, uint32_t capacity, bool indexed, bool bf16_gate = false) {
        vector_gqa(keys, values, rows, heads, kv_heads, width, capacity, indexed, bf16_gate);
    }

    void vector_gqa(Id keys, Id values, std::span<const VectorGqaRow> rows, uint32_t heads, uint32_t kv_heads,
                    uint32_t width, uint32_t capacity, bool indexed, bool bf16_gate,
                    std::optional<Int8KvScales> scales = {}, DType cache_type = DType::f16,
                    std::optional<VectorGqaPages> pages = {}, bool fp32_gate = false, bool page_softmax = false,
                    std::optional<Bf16KvTail> tail = {}) {
        const auto query_width = checked_mul(heads, width), kv_width = checked_mul(kv_heads, width);
        const auto cache_bytes = checked_mul(checked_mul(kv_width, capacity), scales ? 1 : 2);
        const auto query_bytes = checked_mul(query_width, sizeof(float));
        require(!rows.empty() && rows.size() <= 4 && heads && kv_heads && heads % kv_heads == 0 &&
                    (width == 128 || width == 256) && capacity && query_width <= UINT32_MAX &&
                    size(keys) == cache_bytes && size(values) == cache_bytes && aligned(read(keys), 8) &&
                    aligned(read(values), 8) && (cache_type == DType::f16 || (cache_type == DType::bf16 && !scales)) &&
                    (!scales || (size(scales->keys) == uint64_t{capacity} * kv_heads * sizeof(float) &&
                                 size(scales->values) == size(scales->keys))),
                ErrorCode::invalid_argument,
                "Metal Tensor vector GQA shape");
        require(!pages ||
                    (std::has_single_bit(pages->rows_per_page) &&
                     size(pages->table) == uint64_t{(capacity - 1) / pages->rows_per_page + 1} * sizeof(uint32_t) &&
                     aligned(read(pages->table), sizeof(uint32_t))),
                ErrorCode::invalid_argument,
                "Metal Tensor vector GQA page table");
        const bool gated = rows.front().gates.has_value();
        require((!bf16_gate && !fp32_gate) || gated, ErrorCode::invalid_argument, "Metal Tensor GQA requires gates");
        const uint64_t history_bytes = indexed ? (uint64_t{capacity} + 1) * 4 : 4;
        for (const auto& row : rows) {
            require(size(row.query) == query_bytes && size(row.output) == query_bytes &&
                        size(row.history) == history_bytes && aligned(read(row.query), 16) &&
                        row.gates.has_value() == gated &&
                        (!gated || (size(*row.gates) == 2 * query_bytes && aligned(read(*row.gates), 16))),
                    ErrorCode::invalid_argument,
                    "Metal Tensor vector GQA row layout");
        }
        require(!page_softmax || (width == 256 && cache_type == DType::bf16),
                ErrorCode::unsupported,
                "Metal page softmax requires 256-wide BF16 KV");
        if (tail) {
            require(page_softmax && !indexed && capacity <= 0x80000000u && tail->rows == rows.size() &&
                        size(tail->first) == sizeof(uint32_t) &&
                        size(tail->keys) == tail->rows * kv_width * sizeof(uint16_t) &&
                        size(tail->values) == size(tail->keys),
                    ErrorCode::invalid_argument,
                    "Metal contiguous paged GQA tentative tail shape");
        }
        constexpr uint32_t max_parts = 128;
        const uint32_t minimum = (capacity - 1) / max_parts + 1;
        const uint32_t keys_per_part = page_softmax ? std::max(128u, (minimum + 31) / 32 * 32) : std::max(32u, minimum);
        const uint32_t parts = (capacity - 1) / keys_per_part + 1;
        const auto groups = uint64_t{heads} * rows.size() * parts;
        const auto partial = floats(checked_mul(groups, width), "Vector GQA value numerators");
        const auto statistics = floats(checked_mul(groups, 2), "Vector GQA softmax statistics");
        const std::array p{capacity, width, static_cast<uint32_t>(kv_width), heads / kv_heads};
        const std::array split{keys_per_part,
                               parts,
                               heads,
                               static_cast<uint32_t>(indexed) | (static_cast<uint32_t>(gated) << 1) |
                                   (static_cast<uint32_t>(bf16_gate) << 2) | (static_cast<uint32_t>(fp32_gate) << 3) |
                                   (static_cast<uint32_t>(page_softmax) << 4)};
        std::array<graph::Binding, 4> q, h, y, g;
        for (size_t i = 0; i < q.size(); ++i) {
            const auto& row = rows[std::min(i, rows.size() - 1)];
            q[i] = read(row.query);
            h[i] = read(row.history);
            y[i] = write(row.output);
            g[i] = read(row.gates.value_or(row.query));
        }
        const auto tokens = static_cast<uint32_t>(rows.size());
        const std::array grid{heads, (parts - 1) / 4 + 1, tokens};
        const auto page_table = read(pages ? pages->table : rows.front().history);
        const auto page_shift = pages ? static_cast<uint32_t>(std::countr_zero(pages->rows_per_page)) : 0u;
        if (tail) {
            kernel("tensor_vector_gqa_partial_bf16_tail",
                   grid,
                   128,
                   {q[0],
                    q[1],
                    q[2],
                    q[3],
                    read(keys),
                    read(values),
                    h[0],
                    h[1],
                    h[2],
                    h[3],
                    write(partial),
                    write(statistics),
                    page_table,
                    read(tail->keys),
                    read(tail->values),
                    read(tail->first)},
                   {arg(16, p), arg(17, split), arg(18, std::array{pages ? page_shift + 1 : 0u, tail->rows})});
        } else if (scales) {
            kernel("tensor_vector_gqa_partial_int8",
                   grid,
                   128,
                   {q[0],
                    q[1],
                    q[2],
                    q[3],
                    read(keys),
                    read(values),
                    h[0],
                    h[1],
                    h[2],
                    h[3],
                    write(partial),
                    write(statistics),
                    read(scales->keys),
                    read(scales->values),
                    page_table},
                   {arg(15, p), arg(16, split), arg(17, pages ? page_shift + 1 : 0u)});
        } else {
            kernel(cache_type == DType::bf16 ? "tensor_vector_gqa_partial_bf16" : "tensor_vector_gqa_partial",
                   grid,
                   128,
                   {q[0],
                    q[1],
                    q[2],
                    q[3],
                    read(keys),
                    read(values),
                    h[0],
                    h[1],
                    h[2],
                    h[3],
                    write(partial),
                    write(statistics),
                    page_table},
                   {arg(13, p), arg(14, split), arg(15, pages ? page_shift + 1 : 0u)});
        }
        kernel(
            "tensor_vector_gqa_merge",
            {heads, tokens, 1},
            64,
            {read(partial), read(statistics), h[0], h[1], h[2], h[3], y[0], y[1], y[2], y[3], g[0], g[1], g[2], g[3]},
            {arg(14, p), arg(15, split)});
    }

    /** @brief Indexed attention with an optional partitioned FP32 value reduction. */
    void indexed_gqa_f16(Id q, Id keys, Id values, Id tokens, Id output, uint32_t heads, uint32_t kv_heads,
                         uint32_t width, uint32_t capacity, bool partition_values = false) {
        const auto query_width = checked_mul(heads, width), kv_width = checked_mul(kv_heads, width);
        require(heads && kv_heads && heads % kv_heads == 0 && width && capacity && query_width <= UINT32_MAX &&
                    uint64_t{width} * kv_heads <= UINT32_MAX && size(q) / 4 == query_width && size(output) == size(q) &&
                    size(keys) / 2 == checked_mul(kv_width, capacity) && size(values) == size(keys) &&
                    size(tokens) == (uint64_t{capacity} + 1) * 4,
                ErrorCode::invalid_argument,
                "Metal Tensor indexed GQA shape");
        const auto scores = floats(checked_mul(heads, capacity));
        const std::array p{capacity, width, static_cast<uint32_t>(kv_width), heads / kv_heads};
        kernel("tensor_indexed_gqa_qk_msl400_v1",
               {(capacity - 1) / 128 + 1, heads, 1},
               128,
               {read(q), read(keys), read(tokens), write(scores)},
               {arg(4, p)});
        kernel("tensor_indexed_gqa_softmax_msl400_v1",
               {heads, 1, 1},
               32,
               {update(scores), read(tokens)},
               {arg(2, capacity)});
        if (partition_values && width % 4 == 0 && capacity >= 256) {
            constexpr uint32_t max_parts = 64;
            const uint32_t keys_per_part = std::max(64u, (capacity - 1) / max_parts + 1);
            const uint32_t parts = (capacity - 1) / keys_per_part + 1;
            const std::array split{keys_per_part, parts};
            const auto partial = floats(checked_mul(query_width, parts), "Indexed GQA FP32 value partials");
            kernel("tensor_indexed_gqa_pv_partials",
                   {(width - 1) / 256 + 1, heads, parts},
                   64,
                   {read(scores), read(values), read(tokens), write(partial)},
                   {arg(4, p), arg(5, split)});
            kernel("tensor_indexed_gqa_pv_merge",
                   {static_cast<uint32_t>((query_width - 1) / 512 + 1), 1, 1},
                   128,
                   {read(partial), read(tokens), write(output)},
                   {arg(3, p), arg(4, split)});
            return;
        }
        kernel("tensor_indexed_gqa_pv_msl400_v1",
               {static_cast<uint32_t>((query_width + 127) / 128), 1, 1},
               128,
               {read(scores), read(values), read(tokens), write(output)},
               {arg(4, p)});
    }

    // ReSharper disable once CppMemberFunctionMayBeConst
    std::span<std::byte> idle_state(MetalMatvec& device, Id id) {
        return tensor_graph_take(device.idle_graph_state(external_.at(id)));
    }

    MetalGraph compile(MetalMatvec& device, graph::Description desc, uint64_t arena_budget) {
        auto plan = tensor_graph_take(graph::compile(std::move(desc), arena_budget));
        if (std::getenv("KS_WORKER_PLANS")) {
            DispatchPolicy{device.device_name(), device.gpu_core_count()}.record(plan.description());
        }
        std::vector<MetalGraphBinding> bindings;
        for (Id id = 0; id < plan.description().resources.size(); ++id) {
            const auto& res = plan.description().resources[id];
            if (res.kind == Kind::temporary || !plan.placements()[id].first_use) {
                continue;
            }
            auto found = external_.find(id);
            if (found == external_.end()) {
                auto buffer = [&] {
                    if (auto off = expert_offsets_.find(id); off != expert_offsets_.end()) {
                        return tensor_graph_take(device.mapped_expert_buffer(off->second, res.bytes));
                    }
                    if (const auto weight = weights_.find(id); weight != weights_.end()) {
                        if (copied_weights_.contains(id)) {
                            return tensor_graph_take(
                                device.create_graph_buffer(res.kind, res.bytes, weight->second->data()));
                        }
                        return tensor_graph_take(device.create_graph_mapped_weight(*weight->second));
                    }
                    const auto initial = initial_.find(id);
                    const auto bytes = initial == initial_.end() ? std::span<const std::byte>{}
                                                                 : std::span<const std::byte>(initial->second);
                    return tensor_graph_take(device.create_graph_buffer(res.kind, res.bytes, bytes));
                }();
                found = external_.emplace(id, std::move(buffer)).first;
            }
            bindings.push_back({id, found->second});
        }
        auto compiled = tensor_graph_take(device.compile_graph(std::move(plan), bindings));
        if (!routes_.empty()) {
            const auto& graph = compiled.plan();
            size_t index = 0;
            for (auto step : graph.steps()) {
                auto* op = std::get_if<graph::Kernel>(&graph.description().nodes[step.node].operation);
                if (op && op->function == "tensor_topk_selected_softmax_gate_fp32") {
                    auto ids = op->bindings.at(3).resource;
                    auto found = routes_.find(ids);
                    if (found != routes_.end()) {
                        auto& bank = banks_.at(found->second.bank);
                        compiled.route_handoff(
                            index,
                            ids,
                            bank.planes,
                            bank.missing,
                            found->second.pending,
                            [pool = bank.pool, r = found->second](auto routes, auto planes, auto missing) {
                                return pool->load(r.layer, r.matrices, routes, planes, missing);
                            });
                    }
                }
                ++index;
            }
        }
        return compiled;
    }
};

} // namespace engine::gpu::detail
