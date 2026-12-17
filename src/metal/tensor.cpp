/**
 * @file
 * @brief 将语义张量图映射到现有 Metal 图执行器。
 */
#include "kernstride/metal_tensor.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <concepts>
#include <format>
#include <limits>
#include <map>
#include <ranges>
#include <tuple>

#include "../math/reference_tables.hpp"
#include "../runtime/tensor_routing_internal.hpp"
#include "kernstride/metal_matvec.hpp"
#include "tensor_bf16_projection_internal.hpp"
#include "tensor_causal_sdpa_internal.hpp"
#include "tensor_dispatch_internal.hpp"

namespace engine::gpu {
namespace {

    template <class T>
    T take(Result<T> result) {
        if (!result) {
            fail_owned(std::move(result).error());
        }
        return std::move(*result);
    }

    uint32_t kernel_dimension(uint64_t count) {
        require(count && count <= std::numeric_limits<uint32_t>::max(),
                ErrorCode::unsupported,
                "Tensor exceeds kernel dimension");
        return static_cast<uint32_t>(count);
    }

    // 语义张量与真实 GPU 资源分别编号。别名的对齐验证包含底层映射或设备输出的起点。
    struct LoweringResources {
        std::span<const graph::ResourceId> ids;
        std::span<const uint64_t> origins;

        graph::ResourceId operator[](size_t index) const noexcept {
            return ids[index];
        }

        [[nodiscard]]
        bool aligned(const tensor::Value& value, uint64_t alignment) const noexcept {
            return (value.offset_bytes % alignment + origins[value.storage.index()] % alignment) % alignment == 0;
        }
    };

    graph::ResourceKind kind(const tensor::Value& value) {
        switch (value.kind) {
        case tensor::Storage::input:
            return graph::ResourceKind::input;
        case tensor::Storage::weight:
            return graph::ResourceKind::weight;
        case tensor::Storage::temporary:
            return graph::ResourceKind::temporary;
        }
        fail(ErrorCode::invalid_argument, "Unknown tensor storage");
    }

    template <class Op>
        requires(std::same_as<Op, tensor::Matmul> || std::same_as<Op, tensor::MatmulId>)
    void lower_operation(graph::Description& description, const tensor::Graph& tensors, const Op& op,
                         LoweringResources resources, graph::ResourceId status, bool clear_status = true) {
        constexpr bool routed = std::same_as<Op, tensor::MatmulId>;
        const auto& x = take(tensors.value(op.input)).get();
        const auto& w = take(tensors.value(op.weight)).get();
        const auto& y = take(tensors.value(op.output)).get();
        const bool integer = tensor::detail::packed_activation_type(w.layout.dtype()) == x.layout.dtype();
        require(x.layout.is_contiguous() && w.layout.is_contiguous() && y.layout.is_contiguous() &&
                    (x.layout.dtype() == DType::f32 || integer) && y.layout.dtype() == DType::f32 &&
                    op.projection.accumulation == tensor::Accumulation::f32,
                ErrorCode::unsupported,
                "Metal matrix projection layout or arithmetic");
        const auto tokens = kernel_dimension(x.layout.axes()[0].extent);
        const auto rows = kernel_dimension(y.layout.axes().back().extent);
        const auto columns = kernel_dimension(w.layout.axes().back().extent);
        const auto dtype = w.layout.dtype();
        const bool dense = dtype == DType::f32 || dtype == DType::bf16 || dtype == DType::f16;
        const uint64_t alignment = dtype == DType::f32 ? 4 : dtype == DType::bf16 ? 1 : 2;
        require(resources.aligned(w, alignment) && resources.aligned(x, x.layout.dtype() == DType::q8_0 ? 2 : 4),
                ErrorCode::unsupported,
                "Metal projection weight alignment");
        const auto bind = [&](uint32_t slot, const tensor::Value& value, graph::Access access = graph::Access::read) {
            return graph::Binding{
                slot, resources[value.storage.index()], value.offset_bytes, value.layout.byte_span(), access};
        };
        const auto label = std::format("tensor.matmul.{}", op.output.index());
        const graph::Binding status_binding{3, status, 0, 4, graph::Access::read_write};
        if (clear_status) {
            description.nodes.push_back({label + ".clear", graph::Fill{status, 0, 4, 0}, {}});
            description.statuses.push_back({status, 0, "Metal tensor projection produced an invalid value"});
        }

        if (dense) {
            const auto order = op.projection.order;
            const bool arm16 =
                order == tensor::ProjectionOrder::backend_default || order == tensor::ProjectionOrder::arm_fma16;
            constexpr std::array plain16{
                "tensor_dense_f32_msl400_v1", "tensor_dense_bf16_msl400_v1", "tensor_dense_f16_msl400_v1"};
            constexpr std::array plain64{
                "tensor_dense64_f32_msl400_v1", "tensor_dense64_bf16_msl400_v1", "tensor_dense64_f16_msl400_v1"};
            constexpr std::array indexed16{"tensor_dense16_id_f32_msl400_v1",
                                           "tensor_dense16_id_bf16_msl400_v1",
                                           "tensor_dense16_id_f16_msl400_v1"};
            constexpr std::array indexed64{"tensor_dense64_id_f32_msl400_v1",
                                           "tensor_dense64_id_bf16_msl400_v1",
                                           "tensor_dense64_id_f16_msl400_v1"};
            const auto& functions = arm16 ? (routed ? indexed16 : plain16) : (routed ? indexed64 : plain64);
            uint32_t slots = 1;
            const tensor::Value* ids = nullptr;
            detail::DenseExpertProjectionParameters words{
                detail::dense_projection_parameters(dtype, {0, rows, columns}, order), 0, 1, 1};
            if constexpr (routed) {
                ids = &take(tensors.value(op.experts)).get();
                const auto experts = kernel_dimension(w.layout.axes()[0].extent);
                require(ids->layout.is_contiguous() && resources.aligned(*ids, 4) && experts <= 256 &&
                            static_cast<uint64_t>(experts) * rows <= std::numeric_limits<uint32_t>::max(),
                        ErrorCode::unsupported,
                        "Metal floating expert projection layout or row range");
                slots = kernel_dimension(ids->layout.axes()[1].extent);
                words.experts = experts;
            }
            const detail::Bf16ProjectionShape tile_shape{
                rows, columns, tokens, slots, words.experts, x.layout.axes().size() == 3};
            const bool aligned_input = resources.aligned(x, 8);
            if (dtype == DType::bf16 &&
                (ids ? detail::supports_bf16_matmul_id(tile_shape, order)
                     : aligned_input && detail::supports_bf16_paired_matmul(tile_shape, order))) {
                auto kernel = detail::bf16_matmul_kernel(tile_shape,
                                                         order,
                                                         bind(0, w),
                                                         bind(1, x),
                                                         bind(2, y, graph::Access::write),
                                                         status_binding,
                                                         ids ? std::optional{bind(5, *ids)} : std::nullopt,
                                                         resources.aligned(w, 2),
                                                         aligned_input);
                description.nodes.push_back({label, std::move(kernel), {}});
                return;
            }
            const auto params =
                std::as_bytes(std::span(&words, 1)).first(routed ? sizeof(words) : sizeof(words.projection));
            require(static_cast<uint64_t>(description.nodes.size()) + static_cast<uint64_t>(tokens) * slots <
                        (1u << 20),
                    ErrorCode::resource_limit,
                    "Metal tensor graph node limit");
            if (!routed && dtype == DType::bf16 && !arm16 && tokens > 1 && tokens <= 128 && columns == 2048 &&
                rows == 8192) {
                const auto count = std::as_bytes(std::span(&tokens, 1));
                graph::Kernel tile{"tensor_bf16_qkv_tile4_msl400_v1",
                                   {bind(0, w), bind(1, x), bind(2, y, graph::Access::write), status_binding},
                                   {{4, {params.begin(), params.end()}}, {5, {count.begin(), count.end()}}},
                                   {rows / 4, (tokens + 3) / 4, 1},
                                   {128, 1, 1},
                                   {}};
                description.nodes.push_back({label, std::move(tile), {}});
                return;
            }
            const auto activation_slots = x.layout.axes().size() == 3 ? slots : 1u;
            const auto x_bytes = static_cast<uint64_t>(columns) * sizeof(float),
                       y_bytes = static_cast<uint64_t>(rows) * sizeof(float);
            for (uint32_t token = 0; token < tokens; ++token) {
                for (uint32_t slot = 0; slot < slots; ++slot) {
                    auto in = bind(1, x);
                    auto out = bind(2, y, graph::Access::write);
                    const uint64_t index = static_cast<uint64_t>(token) * slots + slot;
                    in.offset +=
                        (static_cast<uint64_t>(token) * activation_slots + (activation_slots == 1 ? 0 : slot)) *
                        x_bytes;
                    in.bytes = x_bytes;
                    out.offset += index * y_bytes;
                    out.bytes = y_bytes;
                    graph::Kernel kernel{functions[words.projection.storage],
                                         {bind(0, w), in, out, status_binding},
                                         {{4, {params.begin(), params.end()}}},
                                         {arm16 ? (rows - 1) / 64 + 1 : rows, 1, 1},
                                         {64, 1, 1},
                                         {}};
                    if constexpr (routed) {
                        auto selected = bind(5, *ids);
                        selected.offset += index * sizeof(uint32_t);
                        selected.bytes = sizeof(uint32_t);
                        kernel.bindings.push_back(selected);
                    }
                    description.nodes.push_back({label, std::move(kernel), {}});
                }
            }
            return;
        }

        // 部分参考格式在块迭代时使用有符号索引。保持原索引域。
        require(rows <= static_cast<uint32_t>(std::numeric_limits<int32_t>::max()) &&
                    columns <= static_cast<uint32_t>(std::numeric_limits<int32_t>::max()),
                ErrorCode::unsupported,
                "Metal packed projection dimension limit");
        const auto dispatch = detail::packed_f32_dispatch(dtype, rows, columns);
        const auto activation_slots = x.layout.axes().size() == 3 ? kernel_dimension(x.layout.axes()[1].extent) : 1u;
        uint32_t slots = 1, experts = 1;
        auto ids_binding = bind(6, x);
        if constexpr (routed) {
            const auto& ids = take(tensors.value(op.experts)).get();
            require(ids.layout.is_contiguous() && resources.aligned(ids, 4),
                    ErrorCode::unsupported,
                    "Metal expert ID layout");
            slots = kernel_dimension(ids.layout.axes()[1].extent);
            experts = kernel_dimension(w.layout.axes()[0].extent);
            require(static_cast<uint64_t>(experts) * rows <= std::numeric_limits<uint32_t>::max(),
                    ErrorCode::unsupported,
                    "Metal expert projection row range");
            ids_binding = bind(6, ids);
        }
        const std::array<uint32_t, 12> words{dispatch.parameters[0],
                                             dispatch.parameters[1],
                                             dispatch.parameters[2],
                                             dispatch.parameters[3],
                                             dispatch.parameters[4],
                                             dispatch.parameters[5],
                                             dispatch.parameters[6],
                                             dispatch.parameters[7],
                                             tokens,
                                             slots,
                                             experts,
                                             activation_slots};
        const auto params = std::as_bytes(std::span(words));
        constexpr std::array plain{
            "tensor_q8_f32_msl400_v1", "tensor_q4_f32_msl400_v1", "tensor_q5_f32_msl400_v1", "tensor_q6_f32_msl400_v1"};
        constexpr std::array indexed{"tensor_q8_id_f32_msl400_v1",
                                     "tensor_q4_id_f32_msl400_v1",
                                     "tensor_q5_id_f32_msl400_v1",
                                     "tensor_q6_id_f32_msl400_v1"};
        constexpr std::array integer_plain{"tensor_q8_q8_0_msl400_v1",
                                           "tensor_q4_q8_k_msl400_v1",
                                           "tensor_q5_q8_k_msl400_v1",
                                           "tensor_q6_q8_k_msl400_v1"};
        constexpr std::array integer_indexed{"tensor_q8_id_q8_0_msl400_v1",
                                             "tensor_q4_id_q8_k_msl400_v1",
                                             "tensor_q5_id_q8_k_msl400_v1",
                                             "tensor_q6_id_q8_k_msl400_v1"};
        const auto& functions = integer ? (routed ? integer_indexed : integer_plain) : (routed ? indexed : plain);
        graph::Kernel kernel{functions[dispatch.parameters[3]],
                             {bind(0, w), bind(1, x), bind(2, y, graph::Access::write), status_binding, ids_binding},
                             {{4, {params.begin(), params.end()}}},
                             {integer ? rows : dispatch.groups, slots, tokens},
                             {integer ? 32 : dispatch.threads, 1, 1},
                             {}};
        description.nodes.push_back({label, std::move(kernel), {}});
    }

    void lower_operation(graph::Description& description, const tensor::Graph& tensors,
                         const tensor::QuantizeActivation& op, LoweringResources resources, graph::ResourceId status) {
        const auto& input = take(tensors.value(op.input)).get();
        const auto& output = take(tensors.value(op.output)).get();
        require(input.layout.is_contiguous() && resources.aligned(input, 4),
                ErrorCode::unsupported,
                "Metal activation quantization layout");
        const auto dtype = output.layout.dtype();
        const auto blocks = kernel_dimension(output.layout.byte_span() / type_info(dtype).block_bytes);
        const auto dispatch = detail::activation_quant_dispatch(dtype, blocks);
        const auto params = std::as_bytes(std::span(dispatch.parameters));
        const auto label = std::format("tensor.quantize_activation.{}", op.output.index());
        description.nodes.push_back({label + ".clear", graph::Fill{status, 0, 4, 0}, {}});
        graph::Kernel kernel{
            dtype == DType::q8_0 ? "tensor_quantize_q8_0_msl400_v1" : "tensor_quantize_q8_k_msl400_v1",
            {{0, resources[input.storage.index()], input.offset_bytes, input.layout.byte_span(), graph::Access::read},
             {1,
              resources[output.storage.index()],
              output.offset_bytes,
              output.layout.byte_span(),
              graph::Access::write},
             {2, status, 0, 4, graph::Access::read_write}},
            {{3, {params.begin(), params.end()}}},
            {dispatch.groups, 1, 1},
            {dispatch.threads, 1, 1},
            {}};
        description.nodes.push_back({label, std::move(kernel), {}});
        description.statuses.push_back({status, 0, "Metal activation quantization produced an invalid block"});
    }

    void lower_operation(graph::Description& description, const tensor::Graph& tensors, const tensor::ScaleRows& op,
                         LoweringResources resources, graph::ResourceId status) {
        const auto& output = take(tensors.value(op.output)).get();
        const auto& scales = take(tensors.value(op.scales)).get();
        const auto width = kernel_dimension(output.layout.axes().back().extent);
        const auto count = kernel_dimension(output.layout.byte_span() / sizeof(float));
        uint64_t stride_bytes = sizeof(float), rows = 1;
        for (const auto& axis : std::views::reverse(scales.layout.axes())) {
            if (axis.extent == 1) {
                continue;
            }
            if (rows == 1) {
                stride_bytes = axis.stride_bytes;
            }
            require(axis.stride_bytes == checked_mul(rows, stride_bytes) && stride_bytes % sizeof(float) == 0,
                    ErrorCode::unsupported,
                    "Metal row scaling requires a uniform element stride");
            rows = checked_mul(rows, axis.extent);
        }
        const auto stride = kernel_dimension(stride_bytes / sizeof(float));
        const auto bind = [&](uint32_t slot, tensor::TensorId id, graph::Access access = graph::Access::read) {
            const auto& value = take(tensors.value(id)).get();
            require((slot == 1 || value.layout.is_contiguous()) && resources.aligned(value, 4),
                    ErrorCode::unsupported,
                    "Metal row scaling layout");
            return graph::Binding{
                slot, resources[value.storage.index()], value.offset_bytes, value.layout.byte_span(), access};
        };
        const std::array<uint32_t, 8> words{count, width, stride};
        const auto params = std::as_bytes(std::span(words));
        const auto label = std::format("tensor.scale_rows.{}", op.output.index());
        description.nodes.push_back({label + ".clear", graph::Fill{status, 0, 4, 0}, {}});
        const auto function = op.math == tensor::RowScaleMath::routing_probability
                                  ? "tensor_scale_routed_rows_f32_msl400_v1"
                                  : "tensor_scale_rows_f32_msl400_v1";
        graph::Kernel kernel{function,
                             {bind(0, op.input),
                              bind(1, op.scales),
                              bind(2, op.output, graph::Access::write),
                              {3, status, 0, 4, graph::Access::read_write}},
                             {{4, {params.begin(), params.end()}}},
                             {(count - 1) / 64 + 1, 1, 1},
                             {64, 1, 1},
                             {}};
        description.nodes.push_back({label, std::move(kernel), {}});
        description.statuses.push_back({status, 0, "Metal row scaling produced an invalid value"});
    }

    void lower_operation(graph::Description& description, const tensor::Graph& tensors, const tensor::MatmulMxfp8& op,
                         LoweringResources resources, graph::ResourceId status) {
        const auto& x = take(tensors.value(op.input)).get();
        const auto& codes = take(tensors.value(op.codes)).get();
        const auto& scales = take(tensors.value(op.scales)).get();
        const auto& y = take(tensors.value(op.output)).get();
        const auto tokens = kernel_dimension(x.layout.axes()[0].extent);
        const auto columns = kernel_dimension(x.layout.axes()[1].extent);
        const auto rows = kernel_dimension(y.layout.axes()[1].extent);
        require(x.layout.dtype() == DType::f32 && y.layout.dtype() == DType::f32 && x.layout.is_contiguous() &&
                    codes.layout.is_contiguous() && scales.layout.is_contiguous() && resources.aligned(x, 4) &&
                    columns % 256 == 0 && op.projection.accumulation == tensor::Accumulation::f32,
                ErrorCode::unsupported,
                "Metal MXFP8 projection layout or arithmetic");
        const bool round = op.writeback == tensor::Mxfp8Writeback::bf16_rounded_f32;
        require(static_cast<uint64_t>(description.nodes.size()) + tokens + (round ? 2 : 0) < (1u << 20),
                ErrorCode::resource_limit,
                "Metal tensor graph node limit");
        const auto bind = [&](uint32_t slot, const tensor::Value& value, graph::Access access = graph::Access::read) {
            return graph::Binding{
                slot, resources[value.storage.index()], value.offset_bytes, value.layout.byte_span(), access};
        };
        constexpr auto mode = detail::Mxfp8Kernel::exact;
        const auto dispatch = detail::mxfp8_dispatch({0, rows, columns}, mode);
        const auto params = std::as_bytes(std::span(dispatch.parameters));
        const auto label = std::format("tensor.mxfp8.{}", op.output.index());
        description.nodes.push_back({label + ".clear", graph::Fill{status, 0, 4, 0}, {}});
        for (uint32_t token = 0; token < tokens; ++token) {
            auto in = bind(2, x);
            auto out = bind(3, y, graph::Access::write);
            in.offset += static_cast<uint64_t>(token) * x.layout.axes()[0].stride_bytes;
            in.bytes = static_cast<uint64_t>(columns) * 4;
            out.offset += static_cast<uint64_t>(token) * y.layout.axes()[0].stride_bytes;
            out.bytes = static_cast<uint64_t>(rows) * 4;
            graph::Kernel kernel{
                detail::mxfp8_function(mode),
                {bind(0, codes), bind(1, scales), in, out, {4, status, 0, 4, graph::Access::read_write}},
                {{5, {params.begin(), params.end()}}},
                {dispatch.groups, 1, 1},
                {dispatch.threads, 1, 1},
                {}};
            description.nodes.push_back({label, std::move(kernel), {}});
        }
        description.statuses.push_back({status, 0, "Metal MXFP8 tensor projection produced an invalid value"});
        if (round) {
            const auto count = kernel_dimension(y.layout.byte_span() / sizeof(float));
            const auto rounding = detail::elementwise_dispatch(count, 32);
            const auto words = std::as_bytes(std::span(rounding.parameters));
            const auto round_status = static_cast<graph::ResourceId>(description.resources.size());
            description.resources.push_back({label + ".round.status", 4, 4, graph::ResourceKind::state});
            description.nodes.push_back({label + ".round.clear", graph::Fill{round_status, 0, 4, 0}, {}});
            graph::Kernel kernel{
                "engine_bf16_round_inplace_rne_f32_msl400_v1",
                {bind(0, y, graph::Access::read_write), {1, round_status, 0, 4, graph::Access::read_write}},
                {{2, {words.begin(), words.end()}}},
                {rounding.groups, 1, 1},
                {rounding.threads, 1, 1},
                {}};
            description.nodes.push_back({label + ".round", std::move(kernel), {}});
            description.statuses.push_back({round_status, 0, "Metal MXFP8 tensor BF16 writeback failed"});
        }
    }

    void lower_operation(graph::Description& description, const tensor::Graph& tensors, const tensor::Binary& op,
                         LoweringResources resources, graph::ResourceId status) {
        const auto& left = take(tensors.value(op.left)).get();
        const auto& right = take(tensors.value(op.right)).get();
        const auto& output = take(tensors.value(op.output)).get();
        require(left.layout.dtype() == DType::f32 && left.layout.is_contiguous() && right.layout.is_contiguous() &&
                    resources.aligned(left, 4) && resources.aligned(right, 4),
                ErrorCode::unsupported,
                "Metal binary operation requires contiguous F32 tensors");
        const auto dispatch =
            detail::binary_f32_dispatch(kernel_dimension(output.layout.byte_span() / 4), op.operation);
        const auto bind = [&](uint32_t index, const tensor::Value& value, graph::Access access) {
            return graph::Binding{
                index, resources[value.storage.index()], value.offset_bytes, value.layout.byte_span(), access};
        };
        const auto params = std::as_bytes(std::span(dispatch.parameters));
        const auto label = std::format("tensor.binary.{}", op.output.index());
        description.nodes.push_back({label + ".clear", graph::Fill{status, 0, 4, 0}, {}});
        graph::Kernel kernel{"engine_pointwise_f32_ieee_msl400_v1",
                             {bind(0, left, graph::Access::read),
                              bind(1, right, graph::Access::read),
                              bind(2, output, graph::Access::write),
                              {3, status, 0, 4, graph::Access::read_write}},
                             {{4, {params.begin(), params.end()}}},
                             {dispatch.groups, 1, 1},
                             {dispatch.threads, 1, 1},
                             {}};
        description.nodes.push_back({label, std::move(kernel), {}});
        description.statuses.push_back({status, 0, "Metal tensor binary operation produced an invalid value"});
    }

    void lower_operation(graph::Description& description, const tensor::Graph& tensors, const tensor::SplitHalves& op,
                         LoweringResources resources, graph::ResourceId status) {
        const auto& input = take(tensors.value(op.input)).get();
        const auto& first = take(tensors.value(op.output.first)).get();
        const auto& second = take(tensors.value(op.output.second)).get();
        const auto dtype = input.layout.dtype();
        const uint64_t word_bytes = dtype == DType::f32 ? 4 : 2;
        require(input.layout.is_contiguous() && resources.aligned(input, word_bytes),
                ErrorCode::unsupported,
                "Metal tensor split halves layout");
        const auto total = kernel_dimension(input.layout.byte_span() / word_bytes);
        const auto count = total / 2;
        const auto width = kernel_dimension(first.layout.axes().back().extent);
        const auto words = detail::split_halves_parameters(count, width);
        const auto params = std::as_bytes(std::span(words));
        const auto bind = [&](uint32_t slot, const tensor::Value& value, graph::Access access) {
            return graph::Binding{
                slot, resources[value.storage.index()], value.offset_bytes, value.layout.byte_span(), access};
        };
        const auto* function = dtype == DType::f32   ? "engine_split_interleaved_heads_msl400_v1"
                               : dtype == DType::f16 ? "tensor_split_halves_f16_msl400_v1"
                                                     : "tensor_split_halves_bf16_msl400_v1";
        const auto label = std::format("tensor.split_halves.{}", op.output.first.index());
        description.nodes.push_back({label + ".clear", graph::Fill{status, 0, 4, 0}, {}});
        graph::Kernel split{function,
                            {bind(0, input, graph::Access::read),
                             bind(1, first, graph::Access::write),
                             bind(2, second, graph::Access::write),
                             {3, status, 0, 4, graph::Access::read_write}},
                            {{4, {params.begin(), params.end()}}},
                            {(count - 1) / 64 + 1, 1, 1},
                            {64, 1, 1},
                            {}};
        description.nodes.push_back({label, std::move(split), {}});
        description.statuses.push_back({status, 0, "Metal tensor split halves requires finite input"});
    }

    void lower_operation(graph::Description& description, const tensor::Graph& tensors, const tensor::RmsNorm& op,
                         LoweringResources resources, graph::ResourceId status) {
        const auto& input = take(tensors.value(op.input)).get();
        const auto& gain = op.gain ? take(tensors.value(*op.gain)).get() : input;
        const auto& output = take(tensors.value(op.output)).get();
        require(input.layout.dtype() == DType::f32 && gain.layout.dtype() == DType::f32 &&
                    input.layout.is_contiguous() && gain.layout.is_contiguous() && resources.aligned(input, 4) &&
                    resources.aligned(gain, 4),
                ErrorCode::unsupported,
                "Metal tensor RMS layout");
        const auto width = kernel_dimension(input.layout.axes().back().extent);
        const auto count = kernel_dimension(input.layout.byte_span() / sizeof(float));
        const auto rows = count / width;
        const auto mode = detail::rms_gain_code(op.gain.has_value(), op.options.gain);
        const auto math = op.options.math;
        auto dispatch = detail::F32Dispatch{{}, rows, 64};
        const char* function;
        using enum tensor::RmsMath;
        switch (math) {
        case qwen_f32:
        case qwen_compensated:
            require(resources.aligned(input, 16) &&
                        (math == qwen_compensated ? width == 256 || width == 2048 : width % 128 == 0 && width <= 4096),
                    ErrorCode::unsupported,
                    "Metal Qwen RMS width or alignment");
            dispatch = {{width, rows, 0, std::bit_cast<uint32_t>(op.options.epsilon), 0, 0, 0, 0}, rows, width / 4};
            if (math == qwen_compensated) {
                function =
                    width == 256 ? "tensor_rms_qwen_compensated256_msl400_v1" : "tensor_rms_qwen_compensated_msl400_v1";
            } else {
                function = op.gain ? "tensor_rms_weighted_f32_msl400_v1" : "tensor_rms_f32_msl400_v1";
            }
            break;
        case grouped_bf16:
            dispatch = detail::bf16_rms_dispatch(rows, width, op.gain.has_value(), op.options);
            function = "tensor_rms_group4_bf16_msl400_v1";
            break;
        case sequential_f32:
        case arm_cascade_f32:
        case f64_sum:
            dispatch.parameters = detail::ieee_rms_parameters(width, mode, op.options);
            function = math == sequential_f32    ? "tensor_rms_sequential_msl400_v1"
                       : math == arm_cascade_f32 ? "tensor_rms_cascade_msl400_v1"
                                                 : "tensor_rms_f64_sum_msl400_v1";
            break;
        default:
            fail(ErrorCode::invalid_argument, "Unknown Metal RMS arithmetic");
        }
        const auto bind = [&](uint32_t slot, const tensor::Value& value, graph::Access access) {
            return graph::Binding{
                slot, resources[value.storage.index()], value.offset_bytes, value.layout.byte_span(), access};
        };
        const auto params = std::as_bytes(std::span(dispatch.parameters));
        const auto label = std::format("tensor.rms_norm.{}", op.output.index());
        description.nodes.push_back({label + ".clear", graph::Fill{status, 0, 4, 0}, {}});
        graph::Kernel kernel{function,
                             {bind(0, input, graph::Access::read),
                              bind(1, gain, graph::Access::read),
                              bind(2, output, graph::Access::write),
                              {3, status, 0, 4, graph::Access::read_write}},
                             {{4, {params.begin(), params.end()}}},
                             {dispatch.groups, 1, 1},
                             {dispatch.threads, 1, 1},
                             {}};
        description.nodes.push_back({label, std::move(kernel), {}});
        description.statuses.push_back({status, 0, "Metal tensor RMS produced an invalid value"});
    }

    void lower_operation(graph::Description& description, const tensor::Graph& tensors, const tensor::Cast& op,
                         LoweringResources resources, graph::ResourceId status) {
        const auto& input = take(tensors.value(op.input)).get();
        const auto& output = take(tensors.value(op.output)).get();
        require(input.layout.is_contiguous() && resources.aligned(input, 4),
                ErrorCode::unsupported,
                "Metal tensor cast requires contiguous aligned F32");
        const auto count = kernel_dimension(input.layout.byte_span() / sizeof(float));
        const auto function = [&] {
            switch (op.conversion) {
            case tensor::FloatCast::f16_storage:
                return "tensor_cast_f16_msl400_v1";
            case tensor::FloatCast::bf16_storage:
                return "tensor_cast_bf16_msl400_v1";
            case tensor::FloatCast::bf16_rounded_f32:
                return "engine_bf16_round_rne_f32_msl400_v1";
            }
            fail(ErrorCode::invalid_argument, "Unknown Metal tensor cast");
        }();
        const auto dispatch = detail::elementwise_dispatch(count, 64);
        const auto params = std::as_bytes(std::span(dispatch.parameters));
        const auto label = std::format("tensor.cast.{}", op.output.index());
        description.nodes.push_back({label + ".clear", graph::Fill{status, 0, 4, 0}, {}});
        graph::Kernel kernel{
            function,
            {{0, resources[input.storage.index()], input.offset_bytes, input.layout.byte_span(), graph::Access::read},
             {1,
              resources[output.storage.index()],
              output.offset_bytes,
              output.layout.byte_span(),
              graph::Access::write},
             {2, status, 0, 4, graph::Access::read_write}},
            {{3, {params.begin(), params.end()}}},
            {dispatch.groups, 1, 1},
            {dispatch.threads, 1, 1},
            {}};
        description.nodes.push_back({label, std::move(kernel), {}});
        description.statuses.push_back({status, 0, "Metal tensor cast produced an invalid value"});
    }

    void lower_operation(graph::Description& description, const tensor::Graph& tensors, const tensor::Embedding& op,
                         LoweringResources resources, graph::ResourceId status) {
        const auto& weights = take(tensors.value(op.weights)).get();
        const auto& indices = take(tensors.value(op.indices)).get();
        const auto& output = take(tensors.value(op.output)).get();
        const auto& scales = op.scales ? take(tensors.value(*op.scales)).get() : weights;
        const auto dtype = weights.layout.dtype();
        const uint64_t alignment = dtype == DType::f32 ? 4 : (dtype == DType::f16 || dtype == DType::bf16 ? 2 : 1);
        require(weights.layout.is_contiguous() && indices.layout.is_contiguous() && scales.layout.is_contiguous() &&
                    resources.aligned(weights, alignment) && resources.aligned(indices, 4),
                ErrorCode::unsupported,
                "Metal tensor embedding layout");
        const char* function = [&] {
            switch (dtype) {
            case DType::f32:
                return "tensor_embed_f32_msl400_v1";
            case DType::bf16:
                return "tensor_embed_bf16_msl400_v1";
            case DType::f16:
                return "tensor_embed_f16_msl400_v1";
            case DType::q8_0:
                return "tensor_embed_q8_msl400_v1";
            case DType::u32:
                return "tensor_embed_mxfp8_msl400_v1";
            default:
                fail(ErrorCode::unsupported, "Metal tensor embedding weight format");
            }
        }();
        const auto count = kernel_dimension(indices.layout.axes()[0].extent);
        const auto width = kernel_dimension(output.layout.axes()[1].extent);
        const auto vocab = kernel_dimension(weights.layout.axes()[0].extent);
        const auto bind = [&](uint32_t slot, const tensor::Value& value, graph::Access access = graph::Access::read) {
            return graph::Binding{
                slot, resources[value.storage.index()], value.offset_bytes, value.layout.byte_span(), access};
        };
        const std::array<uint32_t, 4> words{width, vocab, count};
        const auto params = std::as_bytes(std::span(words));
        const auto label = std::format("tensor.embedding.{}", op.output.index());
        description.nodes.push_back({label + ".clear", graph::Fill{status, 0, 4, 0}, {}});
        graph::Kernel kernel{function,
                             {bind(0, weights),
                              bind(1, indices),
                              bind(2, scales),
                              bind(3, output, graph::Access::write),
                              {4, status, 0, 4, graph::Access::read_write}},
                             {{5, {params.begin(), params.end()}}},
                             {(width - 1) / 64 + 1, count, 1},
                             {64, 1, 1},
                             {}};
        description.nodes.push_back({label, std::move(kernel), {}});
        description.statuses.push_back({status, 0, "Metal embedding token or value is invalid"});
    }

    void lower_operation(graph::Description& description, const tensor::Graph& tensors, const tensor::Rope& op,
                         LoweringResources resources, graph::ResourceId status) {
        const auto& x = take(tensors.value(op.input)).get();
        const auto& positions = take(tensors.value(op.positions)).get();
        const auto& y = take(tensors.value(op.output)).get();
        require(x.layout.dtype() == DType::f32 && x.layout.is_contiguous() && positions.layout.is_contiguous() &&
                    resources.aligned(x, 4) && resources.aligned(positions, 4),
                ErrorCode::unsupported,
                "Metal tensor RoPE layout");
        const auto dims = x.layout.axes();
        const auto tokens = kernel_dimension(dims[0].extent);
        const auto label = std::format("tensor.rope.{}", op.output.index());
        const auto bind = [&](uint32_t slot, const tensor::Value& value, graph::Access access = graph::Access::read) {
            return graph::Binding{
                slot, resources[value.storage.index()], value.offset_bytes, value.layout.byte_span(), access};
        };
        description.nodes.push_back({label + ".clear", graph::Fill{status, 0, 4, 0}, {}});
        description.statuses.push_back({status, 0, "Metal tensor RoPE position or value is invalid"});
        if (op.options.math != tensor::RotaryMath::standard) {
            const auto heads = kernel_dimension(dims[1].extent);
            const auto words = detail::bf16_rotary_parameters(heads, op.options.consecutive_positions);
            const auto bytes = std::as_bytes(std::span(words));
            std::vector<std::byte> params(bytes.begin(), bytes.end());
            const bool eager = detail::bf16_eager_rotary(op.options.math);
            if (eager) {
                static constexpr std::array<uint32_t, 64> frequencies{
#include "bf16_eager_rope_frequencies.inc"


                };
                const auto table = std::as_bytes(std::span(frequencies));
                params.insert(params.end(), table.begin(), table.end());
            }
            const char* function = eager ? "tensor_bf16_rope_eager_msl400_v1" : "tensor_bf16_rope_native_msl400_v1";
            graph::Kernel kernel{function,
                                 {bind(0, x),
                                  bind(1, positions),
                                  bind(2, y, graph::Access::write),
                                  {3, status, 0, 4, graph::Access::read_write}},
                                 {{4, std::move(params)}},
                                 {1, heads, tokens},
                                 {64, 1, 1},
                                 {}};
            description.nodes.push_back({label, std::move(kernel), {}});
            return;
        }
        const auto* table = std::get_if<tensor::TensorId>(&op.options.phase);
        require(table, ErrorCode::unsupported, "Metal tensor RoPE requires a phase table for standard arithmetic");
        const auto& phase = take(tensors.value(*table)).get();
        require(phase.layout.is_contiguous() && resources.aligned(phase, 4),
                ErrorCode::unsupported,
                "Metal tensor RoPE phase table layout");
        const auto head_width = kernel_dimension(dims[2].extent);
        const auto width = kernel_dimension(checked_mul(dims[1].extent, dims[2].extent));
        const auto capacity = kernel_dimension(phase.layout.axes()[0].extent);
        constexpr const char* functions[2][2] = {
            {"tensor_rope_split_msl400_v1", "tensor_rope_split_fma_msl400_v1"},
            {"tensor_rope_interleaved_msl400_v1", "tensor_rope_interleaved_fma_msl400_v1"}};
        const auto* function = functions[op.options.pairing == tensor::RotaryPairing::interleaved]
                                        [op.options.products == tensor::RotaryProducts::fused];
        const std::array<uint32_t, 8> words{head_width,
                                            op.options.width,
                                            width,
                                            tokens,
                                            capacity,
                                            static_cast<uint32_t>(op.options.consecutive_positions)};
        const auto params = std::as_bytes(std::span(words));
        graph::Kernel kernel{function,
                             {bind(0, x),
                              bind(1, positions),
                              bind(2, phase),
                              bind(3, y, graph::Access::write),
                              {4, status, 0, 4, graph::Access::read_write}},
                             {{5, {params.begin(), params.end()}}},
                             {(width - 1) / 64 + 1, tokens, 1},
                             {64, 1, 1},
                             {}};
        description.nodes.push_back({label, std::move(kernel), {}});
    }

    graph::ResourceId attention_scratch(graph::Description& description, const std::string& label,
                                        std::string_view role, uint64_t bytes) {
        const auto id = static_cast<graph::ResourceId>(description.resources.size());
        description.resources.push_back({label + std::string(role), bytes, 256, graph::ResourceKind::temporary});
        return id;
    }

    graph::Binding attention_tensor(const tensor::Graph& tensors, LoweringResources resources, uint32_t slot,
                                    tensor::TensorId id, graph::Access access) {
        const auto& value = take(tensors.value(id)).get();
        const auto alignment = value.layout.dtype() == DType::f32 || value.layout.dtype() == DType::u32 ? 4 : 2;
        require(value.layout.is_contiguous() && resources.aligned(value, alignment),
                ErrorCode::unsupported,
                "Metal tensor attention layout");
        return {slot, resources[value.storage.index()], value.offset_bytes, value.layout.byte_span(), access};
    }

    void emit_bf16_attention(graph::Description& description, const std::string& label, uint32_t blocks,
                             graph::ResourceId args, graph::ResourceId status, std::array<graph::Binding, 5> qkv,
                             graph::Binding out, std::optional<graph::Binding> pre_cast = {}) {
        constexpr uint32_t heads = 32;
        const uint64_t scalar_bytes = static_cast<uint64_t>(heads) * blocks * sizeof(float);
        const auto partial = attention_scratch(description, label, ".partial", scalar_bytes * 128);
        const auto maxima = attention_scratch(description, label, ".maxima", scalar_bytes);
        const auto sums = attention_scratch(description, label, ".sums", scalar_bytes);
        const auto bind = [&](uint32_t slot, graph::ResourceId id, graph::Access access = graph::Access::read) {
            return graph::Binding{slot, id, 0, description.resources[id].bytes, access};
        };
        if (!pre_cast) {
            pre_cast = bind(4, attention_scratch(description, label, ".precast", out.bytes), graph::Access::write);
        }
        graph::Kernel score{"tensor_bf16_sdpa_partial_msl400_v1",
                            {qkv[0],
                             qkv[1],
                             qkv[2],
                             qkv[3],
                             qkv[4],
                             bind(5, partial, graph::Access::write),
                             bind(6, maxima, graph::Access::write),
                             bind(7, sums, graph::Access::write),
                             bind(8, status, graph::Access::read_write),
                             bind(9, args)},
                            {},
                            {heads, blocks, 1},
                            {32, 1, 1},
                            {}};
        description.nodes.push_back({label + ".partial", std::move(score), {}});
        graph::Kernel merge{"tensor_bf16_sdpa_merge_msl400_v1",
                            {bind(0, partial),
                             bind(1, maxima),
                             bind(2, sums),
                             out,
                             *pre_cast,
                             bind(5, status, graph::Access::read_write),
                             bind(6, args)},
                            {},
                            {heads, 1, 1},
                            {1024, 1, 1},
                            {}};
        description.nodes.push_back({label + ".merge", std::move(merge), {}});
        description.statuses.push_back({status, 0, "Metal BF16 SDPA position or value is invalid"});
    }

    void lower_operation(graph::Description& description, const tensor::Graph& tensors,
                         const tensor::SnapshotAttention& op, LoweringResources resources, graph::ResourceId status) {
        const auto label = std::format("tensor.snapshot_attention.{}", op.output.values.index());
        const auto& ports = op.input;
        const auto capacity = kernel_dimension(take(tensors.value(ports.keys)).get().layout.axes()[0].extent);
        const auto blocks = detail::bf16_attention_blocks(capacity);
        const auto binding = [&](uint32_t slot, tensor::TensorId id, graph::Access access = graph::Access::read) {
            return attention_tensor(tensors, resources, slot, id, access);
        };
        const auto args = attention_scratch(description, label, ".parameters", 32);
        const auto query = attention_scratch(description, label, ".packed_q", 4096 * sizeof(uint16_t));
        const auto keys = attention_scratch(
            description, label, ".packed_k", static_cast<uint64_t>(capacity) * 256 * sizeof(uint16_t));
        const auto values = attention_scratch(
            description, label, ".packed_v", static_cast<uint64_t>(capacity) * 256 * sizeof(uint16_t));
        const auto bind = [&](uint32_t slot, graph::ResourceId id, graph::Access access = graph::Access::read) {
            return graph::Binding{slot, id, 0, description.resources[id].bytes, access};
        };
        const auto shape = std::as_bytes(std::span(&capacity, 1));
        description.nodes.push_back({label + ".clear", graph::Fill{status, 0, 4, 0}, {}});
        graph::Kernel prepare{"tensor_bf16_snapshot_parameters_msl400_v1",
                              {binding(0, ports.count),
                               binding(1, ports.scale),
                               bind(2, args, graph::Access::write),
                               bind(3, status, graph::Access::read_write)},
                              {{4, {shape.begin(), shape.end()}}},
                              {1, 1, 1},
                              {1, 1, 1},
                              {}};
        description.nodes.push_back({label + ".prepare", std::move(prepare), {}});
        graph::Kernel pack{"tensor_bf16_snapshot_pack_msl400_v1",
                           {binding(0, ports.query),
                            binding(1, ports.keys),
                            binding(2, ports.values),
                            bind(3, query, graph::Access::write),
                            bind(4, keys, graph::Access::write),
                            bind(5, values, graph::Access::write),
                            bind(6, status, graph::Access::read_write),
                            bind(7, args)},
                           {},
                           {64, 1, 1},
                           {64, 1, 1},
                           {}};
        description.nodes.push_back({label + ".pack", std::move(pack), {}});
        emit_bf16_attention(description,
                            label,
                            blocks,
                            args,
                            status,
                            {bind(0, query), bind(1, keys), bind(2, values), bind(3, keys), bind(4, values)},
                            binding(3, op.output.values, graph::Access::write),
                            binding(4, op.output.pre_cast, graph::Access::write));
    }

    void lower_qwen_f16_attention(graph::Description& description, const tensor::Graph& tensors,
                                  const tensor::CausalAttention& op, LoweringResources resources,
                                  graph::ResourceId status) {
        const auto query = take(tensors.value(op.query)).get().layout.axes();
        const auto keys = take(tensors.value(op.cache.keys)).get().layout.axes();
        const auto heads = kernel_dimension(query[1].extent);
        const auto kv_heads = kernel_dimension(keys[1].extent);
        const auto capacity = kernel_dimension(keys[0].extent);
        const auto score_count = static_cast<uint32_t>(heads * capacity);
        const auto out_count = heads * 256;
        const auto padded = detail::qwen_f16_attention_padded(capacity);
        const auto label = std::format("tensor.qwen_f16_attention.{}", op.output.index());
        const auto params = attention_scratch(description, label, ".parameters", 32);
        const auto scores =
            attention_scratch(description, label, ".scores", static_cast<uint64_t>(score_count) * sizeof(float));
        const auto probability =
            attention_scratch(description, label, ".probability", static_cast<uint64_t>(score_count) * sizeof(float));
        const auto rounded =
            attention_scratch(description, label, ".rounded", static_cast<uint64_t>(heads) * padded * sizeof(uint16_t));
        const auto bind_tensor = [&](uint32_t slot, tensor::TensorId id, graph::Access access = graph::Access::read) {
            return attention_tensor(tensors, resources, slot, id, access);
        };
        const auto bind = [&](uint32_t slot, graph::ResourceId id, graph::Access access = graph::Access::read) {
            return graph::Binding{slot, id, 0, description.resources[id].bytes, access};
        };
        const std::array<uint32_t, 4> shape{heads, kv_heads, capacity};
        const auto constants = std::as_bytes(std::span(shape));
        description.nodes.push_back({label + ".clear", graph::Fill{status, 0, 4, 0}, {}});
        graph::Kernel prepare{"tensor_attention_f16_parameters_msl400_v1",
                              {bind_tensor(0, op.cache.positions),
                               bind(1, params, graph::Access::write),
                               bind(2, status, graph::Access::read_write)},
                              {{3, {constants.begin(), constants.end()}}},
                              {1, 1, 1},
                              {1, 1, 1},
                              {}};
        description.nodes.push_back({label + ".prepare", std::move(prepare), {}});
        const auto run =
            [&](const char* stage, const char* function, uint32_t width, std::vector<graph::Binding> bindings) {
                graph::Kernel kernel{function, std::move(bindings), {}, {(width - 1) / 64 + 1, 1, 1}, {64, 1, 1}, {}};
                description.nodes.push_back({label + stage, std::move(kernel), {}});
            };
        run(".qk",
            "tensor_attention_qk256_f16_msl400_v1",
            score_count,
            {bind_tensor(0, op.query),
             bind_tensor(1, op.cache.keys),
             bind_tensor(2, op.cache.pending_keys),
             bind(3, scores, graph::Access::write),
             bind(4, status, graph::Access::read_write),
             bind(5, params)});
        run(".softmax",
            "tensor_attention_softmax_f16_arm_msl400_v1",
            heads,
            {bind(0, scores),
             bind(1, probability, graph::Access::write),
             bind(2, rounded, graph::Access::write),
             bind(3, status, graph::Access::read_write),
             bind(4, params)});
        run(".pv",
            "tensor_attention_pv256_f16_msl400_v1",
            out_count,
            {bind(0, rounded),
             bind_tensor(1, op.cache.values),
             bind_tensor(2, op.cache.pending_values),
             bind_tensor(3, op.output, graph::Access::write),
             bind(4, status, graph::Access::read_write),
             bind(5, params)});
        description.statuses.push_back({status, 0, "Qwen ARM F16 attention position or value is invalid"});
    }

    void lower_operation(graph::Description& description, const tensor::Graph& tensors,
                         const tensor::CausalAttention& op, LoweringResources resources, graph::ResourceId status) {
        if (op.math == tensor::AttentionMath::qwen_arm_f16) {
            lower_qwen_f16_attention(description, tensors, op, resources, status);
            return;
        }
        const auto& query = take(tensors.value(op.query)).get();
        const auto& keys = take(tensors.value(op.cache.keys)).get();
        const auto& values = take(tensors.value(op.cache.values)).get();
        const auto& output = take(tensors.value(op.output)).get();
        if (op.math == tensor::AttentionMath::tiled_sdpa_bf16) {
            const auto bind = [&](tensor::TensorId id, graph::Access access = graph::Access::read) {
                return attention_tensor(tensors, resources, 0, id, access);
            };
            require(resources.aligned(query, 16) && resources.aligned(keys, 8) && resources.aligned(values, 8) &&
                        resources.aligned(take(tensors.value(op.cache.pending_keys)).get(), 8) &&
                        resources.aligned(take(tensors.value(op.cache.pending_values)).get(), 8),
                    ErrorCode::unsupported,
                    "Metal tiled SDPA vector alignment");
            const auto q = query.layout.axes(), k = keys.layout.axes();
            const detail::CausalSdpaShape shape{kernel_dimension(q[0].extent),
                                                kernel_dimension(q[1].extent),
                                                kernel_dimension(k[1].extent),
                                                kernel_dimension(q[2].extent),
                                                kernel_dimension(k[0].extent),
                                                op.scale};
            const graph::Binding flag{5, status, 0, sizeof(uint32_t), graph::Access::read_write};
            auto kernel =
                detail::causal_sdpa_f16_kernel(shape,
                                               {bind(op.query),
                                                bind(op.cache.keys),
                                                bind(op.cache.values),
                                                bind(op.cache.positions),
                                                bind(op.output, graph::Access::write),
                                                flag},
                                               std::array{bind(op.cache.pending_keys), bind(op.cache.pending_values)});
            description.nodes.push_back({"Tiled SDPA status", graph::Fill{status, 0, sizeof(uint32_t), 0}, {}});
            description.nodes.push_back({"Tiled causal SDPA", std::move(kernel), {}});
            description.statuses.push_back({status, 0, "Metal tiled SDPA position or value is invalid"});
            return;
        }
        require(query.layout.axes()[2].extent == 128 && output.layout.axes()[2].extent == 128 &&
                    output.layout.dtype() == DType::f32,
                ErrorCode::unsupported,
                "Metal tensor attention requires 128-wide heads and F32 output");
        const auto storage_name = [](DType dtype) -> const char* {
            switch (dtype) {
            case DType::f32:
                return "f32";
            case DType::f16:
                return "f16";
            case DType::bf16:
                return "bf16";
            default:
                fail(ErrorCode::unsupported, "Metal tensor attention storage type");
            }
        };
        const auto binding = [&](uint32_t slot, tensor::TensorId id, graph::Access access = graph::Access::read) {
            return attention_tensor(tensors, resources, slot, id, access);
        };
        const auto dims = query.layout.axes();
        const auto tokens = kernel_dimension(dims[0].extent);
        const auto heads = kernel_dimension(dims[1].extent);
        const auto kv_heads = kernel_dimension(keys.layout.axes()[1].extent);
        const auto capacity = kernel_dimension(keys.layout.axes()[0].extent);
        const auto label = std::format("tensor.attention.{}", op.output.index());
        if (op.math == tensor::AttentionMath::split_sdpa_bf16) {
            const auto blocks = detail::bf16_attention_blocks(capacity);
            const auto args = attention_scratch(description, label, ".parameters", 32);
            const auto bind = [&](uint32_t slot, graph::ResourceId id, graph::Access access = graph::Access::read) {
                return graph::Binding{slot, id, 0, description.resources[id].bytes, access};
            };
            const std::array shape{capacity,
                                   static_cast<uint32_t>(op.cache.layout == tensor::KvLayout::ring),
                                   std::bit_cast<uint32_t>(op.scale),
                                   blocks};
            const auto params = std::as_bytes(std::span(shape));
            description.nodes.push_back({label + ".clear", graph::Fill{status, 0, 4, 0}, {}});
            graph::Kernel prepare{"tensor_bf16_sdpa_parameters_msl400_v1",
                                  {binding(0, op.cache.positions),
                                   bind(1, args, graph::Access::write),
                                   bind(2, status, graph::Access::read_write)},
                                  {{3, {params.begin(), params.end()}}},
                                  {1, 1, 1},
                                  {1, 1, 1},
                                  {}};
            description.nodes.push_back({label + ".prepare", std::move(prepare), {}});
            emit_bf16_attention(description,
                                label,
                                blocks,
                                args,
                                status,
                                {binding(0, op.query),
                                 binding(1, op.cache.keys),
                                 binding(2, op.cache.values),
                                 binding(3, op.cache.pending_keys),
                                 binding(4, op.cache.pending_values)},
                                binding(3, op.output, graph::Access::write));
            return;
        }
        const bool sdk128 = op.math == tensor::AttentionMath::sdk_f32_128;
        const auto max_rows =
            sdk128 ? capacity
                   : (op.cache.window ? op.cache.window : kernel_dimension(static_cast<uint64_t>(capacity) + tokens));
        const auto score_width = kernel_dimension(static_cast<uint64_t>(heads) * max_rows);
        const auto output_width = kernel_dimension(static_cast<uint64_t>(heads) * 128);
        const auto bytes = checked_mul(static_cast<uint64_t>(tokens) * score_width, sizeof(uint32_t));
        const auto scratch = static_cast<graph::ResourceId>(description.resources.size());
        description.resources.push_back({label + ".scores", bytes, 256, graph::ResourceKind::temporary});
        const std::array words{heads,
                               kv_heads,
                               capacity,
                               max_rows,
                               op.cache.window,
                               std::bit_cast<uint32_t>(op.scale),
                               static_cast<uint32_t>(op.cache.consecutive_positions),
                               static_cast<uint32_t>(op.cache.layout == tensor::KvLayout::ring) | (sdk128 ? 2u : 0u)};
        const auto params = std::as_bytes(std::span(words));
        const auto emit = [&](const char* operation,
                              std::string function,
                              uint32_t width,
                              uint32_t constant_slot,
                              std::vector<graph::Binding>
                                  bindings) {
            graph::Kernel kernel{std::move(function),
                                 std::move(bindings),
                                 {{constant_slot, {params.begin(), params.end()}}},
                                 {(width - 1) / 64 + 1, tokens, 1},
                                 {64, 1, 1},
                                 {}};
            description.nodes.push_back({label + operation, std::move(kernel), {}});
        };
        description.nodes.push_back({label + ".clear", graph::Fill{status, 0, 4, 0}, {}});
        emit(".qk",
             sdk128 ? "tensor_attention_qk_sdk128_f32_msl400_v1"
                    : std::format("tensor_attention_qk_{}_{}_msl400_v1",
                                  storage_name(query.layout.dtype()),
                                  storage_name(keys.layout.dtype())),
             score_width,
             6,
             {binding(0, op.query),
              binding(1, op.cache.keys),
              binding(2, op.cache.pending_keys),
              binding(3, op.cache.positions),
              {4, scratch, 0, bytes, graph::Access::write},
              {5, status, 0, 4, graph::Access::read_write}});
        emit(".softmax",
             "tensor_attention_softmax_msl400_v1",
             heads,
             3,
             {{0, scratch, 0, bytes, graph::Access::read_write},
              binding(1, op.cache.positions),
              {2, status, 0, 4, graph::Access::read_write}});
        emit(".pv",
             std::format("tensor_attention_pv_{}_msl400_v1", storage_name(values.layout.dtype())),
             output_width,
             6,
             {{0, scratch, 0, bytes, graph::Access::read},
              binding(1, op.cache.values),
              binding(2, op.cache.pending_values),
              binding(3, op.cache.positions),
              binding(4, op.output, graph::Access::write),
              {5, status, 0, 4, graph::Access::read_write}});
        description.statuses.push_back({status, 0, "Metal tensor attention position or value is invalid"});
    }

    void lower_operation(graph::Description& description, const tensor::Graph& tensors, const tensor::CausalConv1d& op,
                         LoweringResources resources, graph::ResourceId status) {
        const auto& weight = take(tensors.value(op.weight)).get();
        const auto& input = take(tensors.value(op.input)).get();
        require(weight.layout.axes()[1].extent == 4, ErrorCode::unsupported, "Metal convolution requires four taps");
        const auto bind = [&](uint32_t slot, tensor::TensorId id, graph::Access access = graph::Access::read) {
            const auto& value = take(tensors.value(id)).get();
            const auto alignment = id == op.weight && weight.layout.dtype() == DType::bf16           ? 1
                                   : id == op.weight && op.math == tensor::CausalConvMath::qwen_silu ? 16
                                                                                                     : 4;
            require(value.layout.is_contiguous() && resources.aligned(value, alignment),
                    ErrorCode::unsupported,
                    "Metal causal convolution layout");
            return graph::Binding{
                slot, resources[value.storage.index()], value.offset_bytes, value.layout.byte_span(), access};
        };
        const auto dims = input.layout.axes();
        const auto dispatch =
            detail::causal_conv4_dispatch(kernel_dimension(dims[0].extent), kernel_dimension(dims[1].extent), 64);
        const auto params = std::as_bytes(std::span(dispatch.parameters));
        const auto label = std::format("tensor.causal_conv.{}", op.output.values.index());
        description.nodes.push_back({label + ".clear", graph::Fill{status, 0, 4, 0}, {}});
        graph::Kernel kernel{weight.layout.dtype() == DType::bf16 ? "engine_conv4_bf16_separate_msl400_v1"
                                                                  : detail::causal_conv4_function(op.math),
                             {bind(0, op.input),
                              bind(1, op.weight),
                              bind(2, op.initial_history),
                              bind(3, op.output.values, graph::Access::write),
                              bind(4, op.output.next_history, graph::Access::write),
                              {5, status, 0, 4, graph::Access::read_write}},
                             {{6, {params.begin(), params.end()}}},
                             {dispatch.groups, 1, 1},
                             {dispatch.threads, 1, 1},
                             {}};
        description.nodes.push_back({label, std::move(kernel), {}});
        description.statuses.push_back({status, 0, "Metal causal convolution produced an invalid value"});
    }

    void lower_operation(graph::Description& description, const tensor::Graph& tensors, const tensor::GdnGates& op,
                         LoweringResources resources, graph::ResourceId status) {
        const auto axes = take(tensors.value(op.input.alpha)).get().layout.axes();
        const auto dispatch = detail::gdn_gate_dispatch(
            kernel_dimension(axes[0].extent), kernel_dimension(axes[1].extent), op.input.storage);
        const auto params = std::as_bytes(std::span(dispatch.parameters));
        const auto bind = [&](uint32_t slot, tensor::TensorId id, graph::Access access = graph::Access::read) {
            const auto& value = take(tensors.value(id)).get();
            require(value.layout.is_contiguous() && resources.aligned(value, 4),
                    ErrorCode::unsupported,
                    "Metal GDN gates layout");
            return graph::Binding{
                slot, resources[value.storage.index()], value.offset_bytes, value.layout.byte_span(), access};
        };
        const auto label = std::format("tensor.gdn_gates.{}", op.output.log_decay.index());
        const char* function = detail::gdn_gate_function(op.input.math);
        std::vector<graph::Constant> constants{{8, {params.begin(), params.end()}}};
        if (op.input.math == tensor::GdnGateMath::arm_reference) {
            function = "tensor_gdn_gates_arm_table_f64_msl400_v1";
            const auto exp_table = std::as_bytes(std::span(reference_scalar_exp_table));
            const auto log_table = std::as_bytes(std::span(reference_scalar_log_table));
            auto& table = constants.emplace_back(graph::Constant{9, {exp_table.begin(), exp_table.end()}}).bytes;
            table.insert(table.end(), log_table.begin(), log_table.end());
        } else if (op.input.storage == tensor::DecayStorage::compensated_f32) {
            function = "tensor_gdn_gates_paired_msl400_v1";
        }
        description.nodes.push_back({label + ".clear", graph::Fill{status, 0, 4, 0}, {}});
        graph::Kernel kernel{function,
                             {bind(0, op.input.alpha),
                              bind(1, op.input.beta_logits),
                              bind(2, op.input.dt_bias),
                              bind(3, op.input.negative_a),
                              bind(4, op.output.log_decay, graph::Access::write),
                              bind(5, op.output.beta, graph::Access::write),
                              bind(6, op.output.decay, graph::Access::write),
                              {7, status, 0, 4, graph::Access::read_write}},
                             std::move(constants),
                             {dispatch.groups, 1, 1},
                             {dispatch.threads, 1, 1},
                             {}};
        description.nodes.push_back({label, std::move(kernel), {}});
        description.statuses.push_back({status, 0, "Metal GDN gates require finite operands and strictly negative A"});
    }

    void lower_operation(graph::Description& description, const tensor::Graph& tensors, const tensor::GdnQkvNorm& op,
                         LoweringResources resources, graph::ResourceId status) {
        const auto& input = take(tensors.value(op.input)).get();
        const auto tokens = kernel_dimension(input.layout.axes()[0].extent);
        const bool qwen = op.options.math == tensor::GdnNormMath::qwen_reference;
        const auto dispatch = detail::gdn_norm_dispatch(tokens, op.options);
        const auto params = std::as_bytes(std::span(dispatch.parameters));
        const auto bind = [&](uint32_t slot, tensor::TensorId id, graph::Access access = graph::Access::read) {
            const auto& value = take(tensors.value(id)).get();
            require(value.layout.is_contiguous() && resources.aligned(value, qwen && slot == 0 ? 16 : 4),
                    ErrorCode::unsupported,
                    "Metal GDN QKV normalization layout");
            return graph::Binding{
                slot, resources[value.storage.index()], value.offset_bytes, value.layout.byte_span(), access};
        };
        const auto label = std::format("tensor.gdn_qkv_norm.{}", op.output.query.index());
        description.nodes.push_back({label + ".clear", graph::Fill{status, 0, 4, 0}, {}});
        graph::Kernel kernel{qwen ? "tensor_gdn_qkv_qwen_msl400_v1" : "engine_gdn_qkv_norm128_msl400_v1",
                             {bind(0, op.input),
                              bind(1, op.output.query, graph::Access::write),
                              bind(2, op.output.key, graph::Access::write),
                              bind(3, op.output.value, graph::Access::write),
                              {4, status, 0, 4, graph::Access::read_write}},
                             {{5, {params.begin(), params.end()}}},
                             {dispatch.groups, qwen ? tokens : 1u, 1},
                             {dispatch.threads, 1, 1},
                             {}};
        description.nodes.push_back({label, std::move(kernel), {}});
        description.statuses.push_back({status, 0, "Metal GDN QKV normalization produced an invalid value"});
    }

    void lower_operation(graph::Description& description, const tensor::Graph& tensors, const tensor::GatedDelta& op,
                         LoweringResources resources, graph::ResourceId status) {
        const auto& q = take(tensors.value(op.input.query)).get();
        const auto& y = take(tensors.value(op.output.values)).get();
        const auto tokens = kernel_dimension(q.layout.axes()[0].extent);
        const bool paired = op.input.decay_storage == tensor::DecayStorage::compensated_f32;
        const auto math = op.input.math;
        require(q.layout.axes()[2].extent == 128 && y.layout.axes()[2].extent == 128 &&
                    (!paired || math == tensor::GatedDeltaMath::qwen_reference) &&
                    (math != tensor::GatedDeltaMath::qwen_reference_vector || tokens == 1),
                ErrorCode::unsupported,
                "Metal tensor delta geometry or decay precision");
        const auto binding = [&](uint32_t slot, tensor::TensorId id, graph::Access access = graph::Access::read) {
            const auto& value = take(tensors.value(id)).get();
            const bool vector = math == tensor::GatedDeltaMath::qwen_reference_vector &&
                                (slot == 0 || slot == 1 || slot == 5 || slot == 7);
            require(value.layout.is_contiguous() && resources.aligned(value, vector ? 16 : 4),
                    ErrorCode::unsupported,
                    "Metal tensor delta layout");
            (void)kernel_dimension(value.layout.byte_span() / sizeof(float));
            return graph::Binding{
                slot, resources[value.storage.index()], value.offset_bytes, value.layout.byte_span(), access};
        };
        const auto key_heads = kernel_dimension(q.layout.axes()[1].extent);
        const auto value_heads = kernel_dimension(y.layout.axes()[1].extent);
        const auto dispatch =
            detail::gated_delta_dispatch(tokens, key_heads, value_heads, op.input.decay_storage, math);
        const auto params = std::as_bytes(std::span(dispatch.parameters));
        const auto label = std::format("tensor.gated_delta.{}", op.output.values.index());
        const auto* function = paired ? "tensor_delta128_reference32_paired_msl400_v1"
                               : math == tensor::GatedDeltaMath::qwen_reference && tokens > 1
                                   ? "tensor_delta128_reference32_sequence_msl400_v1"
                                   : detail::delta_function(math);
        description.nodes.push_back({label + ".clear", graph::Fill{status, 0, 4, 0}, {}});
        graph::Kernel kernel{function,
                             {binding(0, op.input.query),
                              binding(1, op.input.key),
                              binding(2, op.input.value),
                              binding(3, op.input.decay),
                              binding(4, op.input.beta),
                              binding(5, op.input.initial_state),
                              binding(6, op.output.values, graph::Access::write),
                              binding(7, op.output.next_state, graph::Access::write),
                              {8, status, 0, 4, graph::Access::read_write}},
                             {{9, {params.begin(), params.end()}}},
                             {dispatch.groups, 1, 1},
                             {dispatch.threads, 1, 1},
                             {}};
        description.nodes.push_back({label, std::move(kernel), {}});
        description.statuses.push_back({status, 0, "Metal tensor gated delta produced an invalid value"});
    }

    void lower_operation(graph::Description& description, const tensor::Graph& tensors, const tensor::Argmax& op,
                         LoweringResources resources, graph::ResourceId status) {
        const auto& x = take(tensors.value(op.input)).get();
        const auto& y = take(tensors.value(op.output)).get();
        require(x.layout.dtype() == DType::f32 && x.layout.is_contiguous() && resources.aligned(x, 4),
                ErrorCode::unsupported,
                "Metal argmax requires contiguous F32");
        const auto width = kernel_dimension(x.layout.axes().back().extent);
        const auto rows = kernel_dimension(y.layout.byte_span() / sizeof(uint32_t));
        const auto tiles = (width - 1) / 256 + 1;
        require(static_cast<uint64_t>(description.nodes.size()) + static_cast<uint64_t>(rows) * 2 < (1u << 20),
                ErrorCode::resource_limit,
                "Metal tensor graph node limit");
        const std::array<uint32_t, 8> words{width};
        const auto bytes = std::as_bytes(std::span(words));
        const std::vector<graph::Constant> constants{{3, {bytes.begin(), bytes.end()}}};
        const auto label = std::format("tensor.argmax.{}", op.output.index());
        const auto scratch = static_cast<graph::ResourceId>(description.resources.size());
        const auto tile_bytes = static_cast<uint64_t>(tiles) * 8;
        description.resources.push_back({label + ".partials", tile_bytes, 256, graph::ResourceKind::temporary});
        description.nodes.push_back({label + ".clear", graph::Fill{status, 0, 4, 0}, {}});
        const graph::Binding flags{2, status, 0, 4, graph::Access::read_write};
        const auto input_row_bytes = static_cast<uint64_t>(width) * sizeof(float);
        for (uint32_t row = 0; row < rows; ++row) {
            graph::Kernel scan{"engine_argmax_tiles_f32_bits_msl400_v1",
                               {{0,
                                 resources[x.storage.index()],
                                 x.offset_bytes + row * input_row_bytes,
                                 input_row_bytes,
                                 graph::Access::read},
                                {1, scratch, 0, tile_bytes, graph::Access::write},
                                flags},
                               constants,
                               {tiles, 1, 1},
                               {64, 1, 1},
                               {}};
            description.nodes.push_back({label + ".tiles", std::move(scan), {}});
            graph::Kernel select{"engine_argmax_final_f32_bits_msl400_v1",
                                 {{0, scratch, 0, tile_bytes, graph::Access::read},
                                  {1,
                                   resources[y.storage.index()],
                                   y.offset_bytes + static_cast<uint64_t>(row) * 4,
                                   4,
                                   graph::Access::write},
                                  flags},
                                 constants,
                                 {1, 1, 1},
                                 {1, 1, 1},
                                 {}};
            description.nodes.push_back({label + ".final", std::move(select), {}});
        }
        description.statuses.push_back({status, 0, "Metal tensor argmax input is invalid"});
    }

    void lower_operation(graph::Description& description, const tensor::Graph& tensors, const tensor::Route& op,
                         LoweringResources resources, graph::ResourceId status) {
        const auto& input = take(tensors.value(op.logits)).get();
        require(input.layout.is_contiguous() && resources.aligned(input, 4),
                ErrorCode::unsupported,
                "Metal routing requires contiguous F32 logits");
        const auto rows = kernel_dimension(input.layout.axes()[0].extent);
        const auto experts = kernel_dimension(input.layout.axes()[1].extent);
        const auto top_k = op.routing.top_k;
        require(static_cast<uint64_t>(description.nodes.size()) + rows < (1u << 20),
                ErrorCode::resource_limit,
                "Metal tensor graph node limit");
        const auto profile = op.routing.profile;
        const auto threads = profile == tensor::RoutingProfile::qwen_reference    ? 32u
                             : profile == tensor::RoutingProfile::qwen_arm_vector ? 128u
                                                                                  : 1u;
        const char* function = profile == tensor::RoutingProfile::qwen_reference ? "tensor_qwen_routing_f32_msl400_v1"
                               : profile == tensor::RoutingProfile::qwen_arm_vector
                                   ? "engine_qwen_routing_parallel128_arm_llvm23_msl400_v1"
                                   : "engine_routing_f32_msl400_v1";
        const auto words = detail::routing_parameters(experts, op.routing);
        const auto bytes = std::as_bytes(std::span(words));
        const std::vector<graph::Constant> params{{5, {bytes.begin(), bytes.end()}}};
        const auto label = std::format("tensor.route.{}", op.output.experts.index());
        description.nodes.push_back({label + ".clear", graph::Fill{status, 0, 4, 0}, {}});
        for (uint32_t row = 0; row < rows; ++row) {
            const auto bind = [&](uint32_t slot, tensor::TensorId id, uint32_t width, graph::Access access) {
                const auto& v = take(tensors.value(id)).get();
                const auto stride = static_cast<uint64_t>(width) * 4;
                return graph::Binding{
                    slot, resources[v.storage.index()], v.offset_bytes + row * stride, stride, access};
            };
            graph::Kernel kernel{function,
                                 {bind(0, op.logits, experts, graph::Access::read),
                                  bind(1, op.output.probabilities, experts, graph::Access::write),
                                  bind(2, op.output.weights, top_k, graph::Access::write),
                                  bind(3, op.output.experts, top_k, graph::Access::write),
                                  {4, status, 0, 4, graph::Access::read_write}},
                                 params,
                                 {1, 1, 1},
                                 {threads, 1, 1},
                                 {}};
            description.nodes.push_back({label, std::move(kernel), {}});
        }
        description.statuses.push_back({status, 0, "Metal tensor routing produced an invalid value"});
    }

    void lower_operation(graph::Description& description, const tensor::Graph& tensors, const tensor::Activate& op,
                         LoweringResources resources, graph::ResourceId status) {
        const auto binding = [&](uint32_t slot, tensor::TensorId id, graph::Access access = graph::Access::read) {
            const auto& v = take(tensors.value(id)).get();
            require(v.layout.is_contiguous() && resources.aligned(v, alignof(float)),
                    ErrorCode::unsupported,
                    "Metal tensor activation layout");
            return graph::Binding{slot, resources[v.storage.index()], v.offset_bytes, v.layout.byte_span(), access};
        };
        const auto& input = take(tensors.value(op.input)).get();
        const auto count = kernel_dimension(input.layout.byte_span() / sizeof(float));
        const auto math = op.spec.math;
        const auto operation = op.spec.operation;
        std::vector bindings{binding(0, op.input)};
        uint32_t next_slot = 1;
        auto dispatch = detail::elementwise_dispatch(count, 64);
        const char* function;
        if (op.other) {
            function = "tensor_qwen_swiglu_msl400_v1";
            bindings.push_back(binding(next_slot++, *op.other));
        } else {
            function = math == tensor::ActivationMath::stable_bits ? "engine_silu_stable_f32_msl400_v1"
                       : math == tensor::ActivationMath::arm_reference
                           ? "engine_reference_activation_table_f64_msl400_v1"
                           : "engine_qwen_reference_activation_msl400_v1";
            dispatch.parameters[1] = math == tensor::ActivationMath::stable_bits  ? 0u
                                     : operation == tensor::ActivationOp::sigmoid ? 3u
                                                                                  : 2u;
        }
        bindings.push_back(binding(next_slot++, op.output, graph::Access::write));
        bindings.push_back({next_slot++, status, 0, 4, graph::Access::read_write});
        const auto params = std::as_bytes(std::span(dispatch.parameters));
        const auto label = std::format("tensor.activation.{}", op.output.index());
        description.nodes.push_back({label + ".clear", graph::Fill{status, 0, 4, 0}, {}});
        graph::Kernel kernel{function,
                             std::move(bindings),
                             {{next_slot, {params.begin(), params.end()}}},
                             {dispatch.groups, 1, 1},
                             {dispatch.threads, 1, 1},
                             {}};
        description.nodes.push_back({label, std::move(kernel), {}});
        description.statuses.push_back({status, 0, "Metal tensor activation produced an invalid value"});
    }

} // namespace

struct MetalTensorOutput::Impl {
    tensor::Layout layout;
    MetalGraphBuffer buffer;
    uint64_t offset;
    std::shared_ptr<const bool> published;
};

struct MetalTensorPlan::Impl {
    MetalGraph executable;
    std::vector<graph::ResourceId> inputs;
    std::vector<MetalGraphRead> outputs;
    std::vector<MetalTensorOutput> output_ports;
    std::vector<std::shared_ptr<const bool>> dependencies;
    std::shared_ptr<bool> published;

    std::vector<std::vector<std::byte>> run(std::span<const std::span<const std::byte>> source, bool readback) {
        require(source.size() == inputs.size(), ErrorCode::invalid_argument, "Metal tensor input count");
        require(std::ranges::all_of(dependencies, [](const auto& ready) { return *ready; }),
                ErrorCode::invalid_argument,
                "Metal tensor device input has no published value");
        const auto& plan = executable.plan();
        std::vector<MetalGraphInput> updates;
        updates.reserve(inputs.size());
        for (size_t i = 0; i < inputs.size(); ++i) {
            const auto resource = inputs[i];
            require(source[i].size() == plan.description().resources[resource].bytes,
                    ErrorCode::invalid_argument,
                    "Metal tensor input size");
            updates.push_back({resource, 0, source[i]});
        }
        *published = false;
        const auto reads = readback ? std::span<const MetalGraphRead>(outputs) : std::span<const MetalGraphRead>{};
        auto result = take(executable.execute(plan.key(), updates, reads));
        *published = true;
        return result;
    }
};

struct MetalTensorDevice::Impl {
    MetalMatvec executor;
    // The retained buffer owns its MappedFile, so its address identifies a live immutable mapping.
    std::map<std::tuple<const MappedFile*, uint64_t, uint64_t>, MetalGraphBuffer> mapped_weights{};
};

MetalTensorOutput::MetalTensorOutput(std::shared_ptr<const Impl> impl) : impl_(std::move(impl)) {
}

const tensor::Layout& MetalTensorOutput::layout() const noexcept {
    return impl_->layout;
}

MetalTensorPlan::MetalTensorPlan(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {
}
MetalTensorPlan::MetalTensorPlan(MetalTensorPlan&&) noexcept = default;
MetalTensorPlan& MetalTensorPlan::operator=(MetalTensorPlan&&) noexcept = default;
MetalTensorPlan::~MetalTensorPlan() = default;

MetalTensorDevice::MetalTensorDevice(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {
}
MetalTensorDevice::MetalTensorDevice(MetalTensorDevice&&) noexcept = default;
MetalTensorDevice& MetalTensorDevice::operator=(MetalTensorDevice&&) noexcept = default;
MetalTensorDevice::~MetalTensorDevice() = default;

Result<MetalTensorDevice> MetalTensorDevice::create(const std::filesystem::path& library, uint64_t buffer_budget) {
    return attempt([&] {
        return MetalTensorDevice(std::make_unique<Impl>(Impl{take(MetalMatvec::create(library, buffer_budget))}));
    });
}

Result<MetalTensorPlan> MetalTensorDevice::compile(const tensor::Graph& tensors, MetalTensorCompileOptions options,
                                                   std::span<const MetalTensorInputBinding> resident_inputs) {
    return attempt([&] {
        require(
            impl_ && !tensors.outputs().empty(), ErrorCode::invalid_argument, "Metal tensor graph requires an output");
        require(tensors.values().size() + 2 * tensors.operations().size() <
                    std::numeric_limits<graph::ResourceId>::max(),
                ErrorCode::resource_limit,
                "Metal tensor graph resource limit");
        auto& executor = impl_->executor;
        graph::Description description;
        description.key = {"tensor-graph",
                           "tensor-f32-projection-v1",
                           "tensor-direct-v1",
                           executor.graph_device_generation(),
                           1,
                           1,
                           graph::OutputMode::full_logits};
        std::vector<graph::ResourceId> inputs;
        std::vector<MetalGraphRead> outputs;
        std::vector<std::shared_ptr<const bool>> dependencies;
        const auto values = tensors.values();
        std::vector<graph::ResourceId> resources(values.size());
        std::vector<uint64_t> origins(values.size());
        std::vector<const MetalTensorOutput::Impl*> linked(values.size());
        for (const auto& binding : resident_inputs) {
            const auto& target = take(tensors.value(binding.input)).get();
            const auto& source = *binding.source.impl_;
            const auto index = binding.input.index();
            require(binding.input == target.storage && target.kind == tensor::Storage::input && !linked[index],
                    ErrorCode::invalid_argument,
                    "Metal tensor binding requires an unbound input root");
            require(target.layout.dtype() == source.layout.dtype() &&
                        target.layout.block_axis() == source.layout.block_axis() &&
                        target.layout.byte_span() == source.layout.byte_span() &&
                        std::ranges::equal(target.layout.axes(), source.layout.axes()),
                    ErrorCode::invalid_argument,
                    "Metal tensor device input layout");
            linked[index] = &source;
            origins[index] = source.offset;
            dependencies.push_back(source.published);
        }
        std::vector<const tensor::Value*> roots;
        std::vector<const MetalTensorOutput::Impl*> bound;
        for (size_t i = 0; i < values.size(); ++i) {
            const auto& value = values[i];
            if (i != value.storage.index()) {
                resources[i] = resources[value.storage.index()];
                continue;
            }
            const auto id = static_cast<graph::ResourceId>(description.resources.size());
            resources[i] = id;
            roots.push_back(&value);
            bound.push_back(linked[i]);
            if (value.weight) {
                origins[i] = value.weight->offset;
            }
            description.resources.push_back({std::format("tensor.{}", i),
                                             value.layout.byte_span(),
                                             256,
                                             linked[i] ? graph::ResourceKind::weight : kind(value)});
            if (value.kind == tensor::Storage::input && !linked[i]) {
                inputs.push_back(id);
            }
        }
        for (const auto id : tensors.outputs()) {
            const auto& value = take(tensors.value(id)).get();
            require(value.kind == tensor::Storage::temporary && value.layout.is_contiguous(),
                    ErrorCode::unsupported,
                    "Metal tensor output requires a contiguous computed value");
            const auto resource = resources[value.storage.index()];
            if (description.resources[resource].kind == graph::ResourceKind::temporary) {
                description.resources[resource].kind = graph::ResourceKind::output;
                description.observables.push_back(resource);
            }
            outputs.push_back({resource, value.offset_bytes, value.layout.byte_span()});
        }
        // Independent BF16 projections only OR failures into the same status word.
        // A single clear lets the direct encoder keep all selected expert dispatches together.
        const bool grouped =
            tensors.operations().size() > 1 && std::ranges::all_of(tensors.operations(), [&](const auto& op) {
                const auto* mm = std::get_if<tensor::Matmul>(&op);
                return mm && values[mm->input.index()].kind == tensor::Storage::input &&
                       values[mm->weight.index()].layout.dtype() == DType::bf16;
            });
        const auto first_status = static_cast<graph::ResourceId>(description.resources.size());
        for (const auto& operation : tensors.operations()) {
            const auto status = grouped ? first_status : static_cast<graph::ResourceId>(description.resources.size());
            const bool clear_status = status == description.resources.size();
            if (clear_status) {
                description.resources.push_back(
                    {std::format("tensor.status.{}", status), 4, 4, graph::ResourceKind::state});
            }
            std::visit(
                [&](const auto& op) {
                    using Op = std::remove_cvref_t<decltype(op)>;
                    if constexpr (std::same_as<Op, tensor::Rope>) {
                        require(op.options.math == tensor::RotaryMath::standard ||
                                    impl_->executor.device_name() == "Apple M4 Max",
                                ErrorCode::unsupported,
                                "BF16 RoPE requires Apple M4 Max");
                    } else if constexpr (std::same_as<Op, tensor::CausalAttention> ||
                                         std::same_as<Op, tensor::SnapshotAttention>) {
                        require(op.math != tensor::AttentionMath::split_sdpa_bf16 ||
                                    impl_->executor.device_name() == "Apple M4 Max",
                                ErrorCode::unsupported,
                                "BF16 SDPA requires Apple M4 Max");
                    }
                    if constexpr (std::same_as<Op, tensor::Matmul>) {
                        lower_operation(description, tensors, op, {resources, origins}, status, clear_status);
                    } else {
                        lower_operation(description, tensors, op, {resources, origins}, status);
                    }
                },
                operation);
        }

        auto plan = take(graph::compile(std::move(description), options.arena_budget));
        std::vector<MetalGraphBinding> bindings;
        std::vector<MetalGraphBuffer> output_buffers(roots.size());
        for (graph::ResourceId id = 0; id < plan.description().resources.size(); ++id) {
            const auto& resource = plan.description().resources[id];
            if (resource.kind == graph::ResourceKind::temporary) {
                continue;
            }
            auto buffer = [&] {
                if (resource.kind == graph::ResourceKind::weight) {
                    if (const auto* source = bound[id]) {
                        return take(executor.read_only_graph_output(source->buffer, source->offset, resource.bytes));
                    }
                    const auto& weight = *roots[id]->weight;
                    if (!options.retain_mapped_weights) {
                        return take(executor.create_graph_mapped_weight(weight));
                    }
                    const auto key = std::tuple{weight.owner.get(), weight.offset, weight.bytes};
                    auto it = impl_->mapped_weights.find(key);
                    if (it == impl_->mapped_weights.end()) {
                        auto mapped = take(executor.create_graph_mapped_weight(weight));
                        it = impl_->mapped_weights.emplace(key, std::move(mapped)).first;
                    }
                    return it->second;
                }
                return take(executor.create_graph_buffer(resource.kind, resource.bytes));
            }();
            if (resource.kind == graph::ResourceKind::output) {
                output_buffers[id] = buffer;
            }
            bindings.push_back({id, std::move(buffer)});
        }
        auto published = std::make_shared<bool>(false);
        std::vector<MetalTensorOutput> output_ports;
        output_ports.reserve(outputs.size());
        for (size_t i = 0; i < outputs.size(); ++i) {
            const auto& value = take(tensors.value(tensors.outputs()[i])).get();
            const auto& read = outputs[i];
            output_ports.push_back(MetalTensorOutput(std::make_shared<MetalTensorOutput::Impl>(
                MetalTensorOutput::Impl{value.layout, output_buffers[read.resource], read.offset, published})));
        }
        auto executable = take(executor.compile_graph(std::move(plan), bindings));
        return MetalTensorPlan(std::make_unique<MetalTensorPlan::Impl>(MetalTensorPlan::Impl{std::move(executable),
                                                                                             std::move(inputs),
                                                                                             std::move(outputs),
                                                                                             std::move(output_ports),
                                                                                             std::move(dependencies),
                                                                                             std::move(published)}));
    });
}

// ReSharper disable once CppMemberFunctionMayBeConst
Result<std::vector<std::vector<std::byte>>>
MetalTensorPlan::execute(std::span<const std::span<const std::byte>> inputs) {
    return attempt([&] {
        require(!!impl_, ErrorCode::invalid_argument, "Metal tensor plan moved");
        return impl_->run(inputs, true);
    });
}

// ReSharper disable once CppMemberFunctionMayBeConst
Result<void> MetalTensorPlan::execute_resident(std::span<const std::span<const std::byte>> inputs) {
    return attempt([&] {
               require(!!impl_, ErrorCode::invalid_argument, "Metal tensor plan moved");
               return impl_->run(inputs, false);
           })
        .transform([](auto&&) {});
}

Result<MetalTensorOutput> MetalTensorPlan::output(size_t index) const {
    return attempt([&] {
        require(!!impl_, ErrorCode::invalid_argument, "Metal tensor plan moved");
        require(index < impl_->output_ports.size(), ErrorCode::bounds, "Metal tensor output index");
        return impl_->output_ports[index];
    });
}

} // namespace engine::gpu
