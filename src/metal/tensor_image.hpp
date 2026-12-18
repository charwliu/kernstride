#pragma once
#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdlib>
#include <memory>
#include <optional>
#include <string_view>
#include <type_traits>
#include <unistd.h>
#include <utility>
#include <vector>
#include "kernstride/container.hpp"
#include "tensor_vision.hpp"

namespace engine::gpu {
inline bool image_flag(const char* name) {
    const auto value = std::getenv(name);
    return value && std::string_view(value) == "1";
}

// A lease is returned to the arena after its final encoded read. Reuse is
// GPU-only and ordered by tracked hazards on this serial queue. Host uploads
// always get distinct storage, including while a step is still being encoded.
struct ImageTensor : VisionTensor {
    struct View {
        std::shared_ptr<Buffer> storage;
        operator const Buffer&() const {
            return *storage;
        }
        MTL::Buffer* operator->() const {
            return storage->get();
        }
        explicit operator bool() const {
            return bool(storage);
        }
    };
    using Arena = std::map<size_t, std::vector<Buffer>>;
    std::shared_ptr<Arena> arena = std::make_shared<Arena>();
    std::map<unsigned, Buffer> zeros;
    View temp(size_t bytes) {
        auto& free = (*arena)[bytes];
        auto b = free.empty() ? buffer(bytes) : std::move(free.back());
        if (!free.empty()) {
            free.pop_back();
        }
        return {std::shared_ptr<Buffer>(new Buffer(std::move(b)), [a = arena, bytes](Buffer* p) noexcept {
            try {
                (*a)[bytes].push_back(std::move(*p));
            }
            catch (const std::bad_alloc&) {
                // A pool miss is safe. Drop this buffer instead of throwing from a deleter.
            }
            delete p;
        })};
    }
    View upload(const void* p, size_t bytes) {
        auto b = buffer(bytes);
        memcpy(b->contents(), p, bytes);
        return {std::make_shared<Buffer>(std::move(b))};
    }
    template <class T>
    View upload(const std::vector<T>& data) {
        return upload(data.data(), data.size() * sizeof(T));
    }
    // Sample before command completion can release in-flight buffers.
    uint64_t metal_sampled_peak_bytes = 0;
    // Submit the next batch before waiting on its predecessor. The queue
    // retains the encoded resources and orders their tracked GPU accesses.
    struct PendingBatch {
        // Keep the device turn through the final wait, including unwinding.
        runtime::DeviceTurn turn;
        NS::SharedPtr<MTL::CommandBuffer> pending;
        PendingBatch() = default;
        PendingBatch(const PendingBatch&) = delete;
        ~PendingBatch() {
            // Cancellation or a failed predecessor must still drain the queue.
            if (pending.get()) {
                pending->waitUntilCompleted();
            }
        }
        void submit(MTL::CommandBuffer* next) {
            auto previous = std::exchange(pending, NS::RetainPtr(next));
            next->commit();
            if (previous.get()) {
                wait_for_completion(previous.get());
            }
        }
        void drain() {
            if (pending.get()) {
                wait_for_completion(pending.get());
                pending.reset();
            }
        }
    };
    template <class F, class Prepare = std::nullptr_t>
    void batch(F&& encode, PendingBatch* ahead = nullptr, Prepare prepare = nullptr) {
        auto pool = NS::TransferPtr(NS::AutoreleasePool::alloc()->init());
        std::optional<runtime::DeviceTurn> turn;
        if (!ahead) {
            turn.emplace();
        }
        begin();
        encode();
        metal_sampled_peak_bytes = std::max<uint64_t>(metal_sampled_peak_bytes, device->currentAllocatedSize());
        if constexpr (!std::is_same_v<Prepare, std::nullptr_t>) {
            // Keep the device turn and the autorelease pool until both tasks finish.
            ensure(!ahead, "Cannot overlap host preparation with a pending batch");
            auto* submitted = std::exchange(commands, nullptr);
            submitted->commit();
            try {
                prepare();
            }
            catch (...) {
                submitted->waitUntilCompleted();
                throw;
            }
            metal_sampled_peak_bytes = std::max<uint64_t>(metal_sampled_peak_bytes, device->currentAllocatedSize());
            wait_for_completion(submitted);
        } else if (ahead) {
            ahead->submit(std::exchange(commands, nullptr));
        } else {
            finish();
        }
    }
    struct ProjectionWeight {
        View view;
        size_t offset = 0;
        bool mapped = false;
        View scales{}, biases{};
    };
    ProjectionWeight projection_weight(const Tensor& t) {
        ensure(t.owner && (t.dtype == DType::bf16 || t.dtype == DType::u32) && t.bytes, "Invalid projection weight");
        return mapped_weight(t);
    }
    // Offset is relative to the page-aligned Metal buffer, not the logical
    // tensor. Consumers must bind it and exclude page padding from the grid.
    ProjectionWeight try_map_weight(const Tensor& t) {
        ensure(t.owner && t.bytes, "Invalid mapped weight");
        (void)t.data(); // Validate the logical range before extending the mapping to page boundaries.
        if (device->hasUnifiedMemory() && t.bytes >= (1u << 20) && t.offset % 4 == 0 &&
            !image_flag("KS_IMAGE_COPY_WEIGHTS")) {
            const auto page = uint64_t(getpagesize());
            const auto offset = t.offset % page;
            const auto length = align_up(checked_add(t.bytes, offset), page);
            if (length <= device->maxBufferLength()) {
                const auto owner = t.owner;
                const auto start = owner->slice(t.offset - offset, 0).data();
                // Retain the file through the buffer's last GPU use, even if
                // a component switch releases the host-side weight cache.
                auto release = ^(void*, NS::UInteger) {
                  (void)owner;
                };
                auto mapped = NS::TransferPtr(budgeted_buffer(device.get(), length, [&] {
                    return device->newBuffer(start, length, MTL::ResourceStorageModeShared, release);
                }));
                if (mapped.get()) {
                    return {{std::make_shared<Buffer>(std::move(mapped))}, offset, true};
                }
            }
        }
        return {};
    }
    ProjectionWeight mapped_weight(const Tensor& t) {
        if (auto w = try_map_weight(t); w.mapped) {
            return w;
        }
        return {upload(t.data().data(), t.bytes), 0};
    }
    View project(View x, View weight, unsigned m, unsigned k, unsigned n, unsigned act = 0, View bias = {},
                 View residual = {}, size_t weightOffset = 0) {
        auto y = temp(size_t(m) * n * 2);
        auto& zero = zeros[n];
        if (!zero.get()) {
            zero = buffer(n * 2);
            memset(zero->contents(), 0, n * 2);
        }
        linear(x,
               weight,
               bias ? *bias.storage : zero,
               y,
               m,
               k,
               n,
               act,
               residual ? *residual.storage : Buffer{},
               0,
               weightOffset);
        return y;
    }
    // Scope this scratch to projections that read the same immutable activation.
    struct Dot32Rows {
        View input, packed;
        unsigned width = 0;
    };
    struct Dot32Matrix {
        View packed;
        unsigned k, n;
        size_t offset = 0;
    };
    // Encode once outside the replayed step. The caller owns the expanded
    // weights for the duration of the repeated projections.
    Dot32Matrix pack_dot32_matrix(const ProjectionWeight& w, unsigned k, unsigned n) {
        ensure(k && n && k % 256 == 0 && n % 16 == 0 && size_t(k) * n <= UINT32_MAX, "Invalid ordered MMA weight tile");
        if (w.scales) {
            check_q4(w, k, n);
        } else {
            ensure(w.view && !w.biases && w.offset % 4 == 0 && w.offset <= w.view->length() &&
                       size_t(k) * n * 2 <= w.view->length() - w.offset,
                   "Invalid BF16 MMA weight extent");
        }
        auto packed = temp(size_t(k) * n * 2);
        if (w.scales) {
            run("tensor_q4_dot32_pack_b",
                {w.view, w.scales, w.biases, packed},
                {0, k, n, 0},
                size_t(k) * n,
                128,
                0,
                0,
                {},
                0,
                w.offset);
        } else {
            run("tensor_bf16_dot32_pack_b", {w.view, packed}, {0, k, n, 0}, size_t(k) * n, 128, 0, 0, {}, 0, w.offset);
        }
        return {packed, k, n};
    }
    struct Dot32MmaRows {
        View input, packed;
        unsigned width = 0, rows = 0;
    };
    View project_dot32_mma(View x, const Dot32Matrix& w, unsigned m, Dot32MmaRows* reuse = nullptr) {
        const auto& [matrix, k, n, offset] = w;
        const size_t padded = (size_t(m) + 7) & ~size_t(7);
        ensure(m && k && k % 256 == 0 && n && n % 16 == 0 && padded * k <= UINT32_MAX && padded * n <= UINT32_MAX &&
                   size_t(n) * k <= UINT32_MAX && x && x->length() >= size_t(m) * k * 2 && matrix && offset % 4 == 0 &&
                   offset <= matrix->length() && size_t(n) * k * 2 <= matrix->length() - offset,
               "Invalid ordered MMA projection");
        Dot32MmaRows local;
        auto& rows = reuse ? *reuse : local;
        if (rows.input.storage != x.storage || rows.width != k || rows.rows != m) {
            rows = {x, temp(padded * k * 2), k, m};
            run("tensor_dot32_pack_a", {x, rows.packed}, {m, k, 0, 0}, padded * k);
        }
        auto y = temp(size_t(m) * n * 2);
        if (m == 1024 && k == 4096 && n == 12288) {
            run("tensor_dot32_mma_16x24",
                {rows.packed, matrix, y},
                {m, k, n, m},
                padded / 16 * (n / 24) * 256,
                256,
                0,
                0,
                {},
                offset);
            return y;
        }
        const bool square = m == 1024 && (k == 4096 || k == 12288) && (n == 4096 || n == 12288);
        const bool large = m >= 256;
        run(square  ? "tensor_dot32_mma_16x16"
            : large ? "tensor_dot32_mma_8sg"
                    : "tensor_dot32_mma",
            {rows.packed, matrix, y},
            {unsigned(padded), k, n, m},
            padded * n *
                (square  ? 1
                 : large ? 2
                         : 4),
            large ? 256 : 512,
            0,
            0,
            {},
            offset);
        return y;
    }
    // A packed input can feed both projections. The intermediate is never
    // exposed as row-major and remains leased until down has consumed it.
    View dot32_mma_swiglu_down(const Dot32MmaRows& rows, View gate, const Dot32Matrix& up, const Dot32Matrix& down) {
        unsigned m = rows.rows, k = rows.width, n = up.n;
        auto valid = [](const Dot32Matrix& w) {
            return w.packed && w.offset % 4 == 0 && w.offset <= w.packed->length() &&
                   size_t(w.n) * w.k * 2 <= w.packed->length() - w.offset;
        };
        ensure(m == 1024 && k == 4096 && n == 12288 && up.k == k && down.k == n && down.n == k && valid(up) &&
                   valid(down) && rows.packed && rows.packed->length() == size_t(m) * k * 2 && gate &&
                   gate->length() == size_t(m) * n * 2,
               "Invalid ordered SwiGLU projection");
        prepare_silu_table();
        auto packed = temp(size_t(m) * n * 2);
        run("tensor_dot32_mma_swiglu_pack",
            {rows.packed, up.packed, packed, gate, silu_table},
            {m, k, n, m},
            m / 16 * (n / 24) * 256,
            256,
            0,
            0,
            {},
            up.offset);
        auto y = temp(size_t(m) * k * 2);
        run("tensor_dot32_mma_16x16", {packed, down.packed, y}, {m, n, k, m}, m * k, 256, 0, 0, {}, down.offset);
        return y;
    }
    View project_dot32(View x, const ProjectionWeight& w, unsigned m, unsigned k, unsigned n, View skip = {},
                       Dot32Rows* reuse = nullptr, bool wide_rows = false) {
        if (w.scales) {
            check_q4(w, k, n);
        }
        ensure(m && k && n && x && w.view && w.offset % 4 == 0 && size_t(m) * k <= UINT32_MAX &&
                   size_t(n) * k <= UINT32_MAX && size_t(m) * n <= UINT32_MAX && x->length() >= size_t(m) * k * 2 &&
                   w.offset <= w.view->length() && (w.scales || w.view->length() - w.offset >= size_t(n) * k * 2) &&
                   (!skip || skip->length() >= size_t(m) * n * 2),
               "Invalid ordered dot projection");
        auto y = temp(size_t(m) * n * 2);
        const bool m16 =
            wide_rows && w.scales && m % 16 == 0 && m >= 64 && n >= 4096 && n % 2 == 0 && (k == 4096 || k == 12288);
        const unsigned rows = m16 ? 16 : w.scales ? 8 : 4;
        const bool paired = w.scales && m % rows == 0 && n % 2 == 0;
        const char* kernel = w.scales ? "tensor_q4_dot32" : "tensor_bf16_dot32";
        const unsigned cols = m16 ? 3 : paired ? 2 : 1;
        const size_t groups = ((size_t(m) + rows - 1) / rows) * ((size_t(n) + cols - 1) / cols);
        if (paired) {
            kernel = "tensor_q4_dot32_x2";
        }
        if (paired && m >= 64 && (k == 4096 || k == 12288) && n >= 4096) {
            Dot32Rows local;
            auto& rows4 = reuse ? *reuse : local;
            if (rows4.input.storage != x.storage || rows4.width != k || rows4.packed->length() != size_t(m) * k * 2) {
                rows4 = {x, temp(size_t(m) * k * 2), k};
                run("tensor_pack_rows4", {x, rows4.packed}, {m, k, 0, 0}, size_t(m) * k / 4);
            }
            x = rows4.packed;
            kernel = m16 ? "tensor_q4_dot32_m16" : "tensor_q4_dot32_rows4";
        }
        run(kernel,
            {x, w.view, y, skip ? skip : x, w.scales ? w.scales : x, w.biases ? w.biases : x},
            {m, k, n, unsigned(bool(skip))},
            groups * 32,
            32,
            0,
            0,
            {},
            w.offset);
        return y;
    }
    static void check_q4(const ProjectionWeight& w, unsigned k, unsigned n) {
        const size_t count = size_t(k) * n;
        ensure(k && n && k % 64 == 0 && count <= UINT32_MAX && w.view && w.scales && w.biases && w.offset % 4 == 0 &&
                   w.offset <= w.view->length() && count / 2 <= w.view->length() - w.offset &&
                   w.scales->length() == count / 32 && w.biases->length() == count / 32,
               "MLX Q4 weight extent");
    }
    View gather_q4(const ProjectionWeight& w, unsigned k, unsigned n, const std::vector<unsigned>& ids = {}) {
        check_q4(w, k, n);
        for (auto id : ids) {
            ensure(id < n, "MLX Q4 embedding index");
        }
        size_t rows = ids.empty() ? n : ids.size();
        ensure(rows <= UINT32_MAX / k, "MLX Q4 embedding extent");
        auto y = temp(rows * k * 2);
        run("tensor_image_q4_gather",
            {ids.empty() ? w.view : upload(ids), w.view, w.scales, w.biases, y},
            {k / 4, n, unsigned(!ids.empty())},
            rows * k / 4,
            128,
            0,
            0,
            {},
            w.offset);
        return y;
    }
    // Only plain projections support a single 64-row MPP tile. Fused
    // epilogues and offline panels still require full stripes of 128-row tiles.
    static bool use_q4_tiles(unsigned m, unsigned k, unsigned n, bool allow_single = false) {
        const auto mode = std::getenv("KS_VISION_MPP");
        return ((allow_single && m == 64) || (m >= 1024 && m % 512 == 0)) && (k == 4096 || k == 12288) &&
               (n == 4096 || n == 12288) && (!mode || *mode == '1') && !std::getenv("KS_VISION_TILE");
    }
    void q4_tile(const char* kernel, View x, const ProjectionWeight& w, View y, unsigned m, unsigned k, unsigned n,
                 View gate = {}, unsigned offset = 0) {
        check_q4(w, k, n);
        ensure(x && y && size_t(m) * k <= UINT32_MAX && size_t(m) * n <= UINT32_MAX &&
                   x->length() >= size_t(m) * k * 2 && y->length() == size_t(m) * n * 2 &&
                   (!gate || gate->length() >= (size_t(offset) + n) * 2),
               "MLX Q4 tile extent");
        // Both layouts use four threads per output column.
        const unsigned tile_rows = m == 64 ? 64 : 128;
        const unsigned threads = m == 64 ? 64 : 128;
        run(kernel,
            {x, w.view, w.scales, w.biases, y, gate ? gate : x},
            {m, k, n, offset},
            size_t(m / tile_rows) * n * 4,
            threads,
            0,
            0,
            {},
            w.offset);
    }
    // Panel32 stores one copy of each projection. The output operand selects
    // plain projection, in-place SwiGLU, or the modulated residual update.
    View panel_project(View x, const ProjectionWeight& w, unsigned m, unsigned k, unsigned n, bool q4, View dest = {},
                       View mod = {}) {
        const size_t count = size_t(m) * n;
        const size_t bytes = q4 ? size_t(n) * k / 64 * 36 : size_t(n) * k * 2;
        ensure(m && ((k == 4096 && n == 12288 && !mod) || (k == 12288 && n == 4096 && !q4 && mod && dest)) &&
                   size_t(m) * k <= UINT32_MAX && count <= UINT32_MAX && x && x->length() >= size_t(m) * k * 2 &&
                   w.view && w.offset <= w.view->length() && bytes <= w.view->length() - w.offset &&
                   (!dest || (dest->length() == count * 2 && dest.storage != x.storage)) &&
                   (!mod || mod->length() >= (12288 + n) * 2),
               "Invalid panel32 projection");
        auto y = dest ? dest : temp(count * 2);
        if (use_q4_tiles(m, k, n)) {
            if (q4) {
                run(dest ? "image_panel_q4_swiglu" : "image_panel_q4",
                    {x, w.view, x, x, y, x},
                    {m, k, n, 0},
                    size_t(m / 128) * (n / 32) * 128,
                    128,
                    0,
                    0,
                    {},
                    w.offset);
            } else {
                run(mod ? "image_panel12288" : "image_panel4096",
                    {x, w.view, y, mod ? mod : x},
                    {k,
                     n,
                     mod    ? 2u
                     : dest ? 1u
                            : 0u,
                     0},
                    size_t(m / 64) * (n / 32) * 128,
                    128,
                    0,
                    0,
                    {},
                    w.offset);
            }
        } else {
            auto tmp = dest ? temp(count * 2) : y;
            run("tensor_image_q4",
                {x, w.view, x, x, x, x, tmp},
                {m, k, n, q4 ? 32u : 16u},
                size_t((m + 63) / 64) * (n / 32) * 128,
                128,
                0,
                0,
                {},
                w.offset);
            if (mod) {
                gated_add(y, tmp, mod, n, 12288);
            } else if (dest) {
                silu(y, tmp, q4);
            }
        }
        return y;
    }
    View project_weight(View x, const ProjectionWeight& w, unsigned m, unsigned k, unsigned n, unsigned act = 0,
                        View bias = {}, View skip = {}) {
        if (!w.scales) {
            return project(x, w.view, m, k, n, act, bias, skip, w.offset);
        }
        check_q4(w, k, n);
        ensure(m && size_t(m) * k <= UINT32_MAX && size_t(m) * n <= UINT32_MAX && x &&
                   x->length() >= size_t(m) * k * 2 && act <= 2 && (!bias || bias->length() == n * 2) &&
                   (!skip || skip->length() >= size_t(m) * n * 2),
               "MLX Q4 projection extent");
        auto y = temp(size_t(m) * n * 2);
        if (!act && !bias && !skip && use_q4_tiles(m, k, n, true)) {
            q4_tile(m == 64 ? "image_q4_project64" : "image_q4_project", x, w, y, m, k, n);
            return y;
        }
        run("tensor_image_q4",
            {x, w.view, w.scales, w.biases, bias ? bias : x, skip ? skip : x, y},
            {m, k, n, act | (skip ? 4u : 0u) | (bias ? 8u : 0u)},
            size_t((m + 63) / 64) * ((n + 31) / 32) * 128,
            128,
            0,
            0,
            {},
            w.offset);
        return y;
    }
    void project_gated_add(View x, View input, const ProjectionWeight& w, View gate, unsigned offset, unsigned m,
                           unsigned k) {
        constexpr unsigned n = 4096;
        if (w.scales) {
            if (use_q4_tiles(m, k, n) && gate && x.storage != input.storage && x.storage != gate.storage &&
                x.storage != w.view.storage && x.storage != w.scales.storage && x.storage != w.biases.storage) {
                q4_tile("image_q4_gated", input, w, x, m, k, n, gate, offset);
                return;
            }
            gated_add(x, project_weight(input, w, m, k, n), gate, n, offset, true);
            return;
        }
        ensure(m && (k == 4096 || k == 12288) && size_t(m) * k <= UINT32_MAX && x && input && gate && w.view &&
                   x->length() == size_t(m) * n * 2 && input->length() >= size_t(m) * k * 2 &&
                   gate->length() / 2 >= size_t(offset) + n && w.offset % 4 == 0 && w.offset <= w.view->length() &&
                   size_t(n) * k <= (w.view->length() - w.offset) / 2,
               "Gated projection extent");
        const auto mode = std::getenv("KS_VISION_MPP");
        if (m % 256 == 0 && (!mode || *mode == '1') && !std::getenv("KS_VISION_TILE") && x.storage != input.storage &&
            x.storage != gate.storage && x.storage != w.view.storage) {
            const unsigned cols = k == 4096 ? 64 : 32;
            run(k == 4096 ? "tensor_gated_mpp4096" : "tensor_gated_mpp12288",
                {input, w.view, gate, x},
                {offset},
                size_t(m / 64) * (n / cols) * 128,
                128,
                0,
                0,
                {},
                w.offset);
            return;
        }
        gated_add(x, project(input, w.view, m, k, n, 0, {}, {}, w.offset), gate, n, offset);
    }
    View project_swiglu(View x, const ProjectionWeight& gate, const ProjectionWeight& up, unsigned m, unsigned k,
                        unsigned n) {
        if (gate.scales || up.scales) {
            // Opt in per workload. The fused tile trades intermediate traffic for local storage.
            if (gate.scales && up.scales && image_flag("KS_IMAGE_Q4_SWIGLU") && use_q4_tiles(m, k, n)) {
                check_q4(gate, k, n);
                check_q4(up, k, n);
                ensure(x && size_t(m) * k <= UINT32_MAX && size_t(m) * n <= UINT32_MAX &&
                           x->length() >= size_t(m) * k * 2 && up.offset / 4 + size_t(n) * k / 8 <= UINT32_MAX,
                       "Q4 SwiGLU extent");
                auto y = temp(size_t(m) * n * 2);
                run("tensor_q4_swiglu",
                    {x, gate.view, gate.scales, gate.biases, up.view, up.scales, up.biases, y},
                    {m, k, n, unsigned(up.offset / 4)},
                    size_t(m / 128) * (n / 16) * 128,
                    128,
                    0,
                    0,
                    {},
                    gate.offset);
                return y;
            }
            auto y = project_weight(x, gate, m, k, n);
            if (up.scales && use_q4_tiles(m, k, n)) {
                q4_tile("image_q4_swiglu", x, up, y, m, k, n);
            } else {
                silu(y, project_weight(x, up, m, k, n), true);
            }
            return y;
        }
        auto valid = [&](const ProjectionWeight& w) {
            return w.view && w.offset % 4 == 0 && w.offset <= w.view->length() &&
                   size_t(n) * k <= (w.view->length() - w.offset) / 2;
        };
        ensure(m && k && n && x && size_t(m) * k <= x->length() / 2 && valid(gate) && valid(up),
               "SwiGLU projection extent");
        const auto mode = std::getenv("KS_VISION_MPP");
        if (k == 4096 && m % 256 == 0 && n % 32 == 0 && n >= 4096 && (!mode || *mode == '1') &&
            !std::getenv("KS_VISION_TILE") && size_t(m) * n <= UINT32_MAX &&
            up.offset / 2 + size_t(n) * k <= UINT32_MAX) {
            auto y = temp(size_t(m) * n * 2);
            run("tensor_swiglu_mpp4096",
                {x, gate.view, up.view, y},
                {n, unsigned(up.offset / 2)},
                size_t(m / 64) * (n / 32) * 128,
                128,
                0,
                0,
                {},
                gate.offset);
            return y;
        }
        auto y = project(x, gate.view, m, k, n, 0, {}, {}, gate.offset);
        silu(y, project(x, up.view, m, k, n, 0, {}, {}, up.offset));
        return y;
    }
    View norm(View x, View gain, unsigned m, unsigned d, bool center = false, bool unit = false, unsigned offset = 0) {
        ensure(m && d && x->length() >= size_t(m) * d * 2 && gain->length() >= (size_t(offset) + d) * 2,
               "Row normalization extent");
        auto y = temp(size_t(m) * d * 2);
        run("tensor_row_scale", {x, gain, y}, {d, offset, center, unit}, m * 32, 32);
        return y;
    }
    View layer_mod_ordered(View x, View gain, unsigned rows, unsigned offset = 0) {
        ensure(x && gain && rows && rows <= UINT32_MAX / 4096 && offset <= UINT32_MAX - 4096 &&
                   x->length() >= size_t(rows) * 8192 && gain->length() >= (size_t(offset) + 4096) * 2,
               "Ordered LayerNorm modulation extent");
        auto y = temp(size_t(rows) * 8192);
        run("tensor_layer_mod_ordered", {x, gain, y}, {offset}, size_t(rows) * 256, 256);
        return y;
    }
    View rms_ordered(View x, View gain, unsigned rows, unsigned width) {
        ensure((width == 128 || width == 4096) && x && gain && rows && rows <= UINT32_MAX / width &&
                   x->length() >= size_t(rows) * width * 2 && gain->length() >= width * 2,
               "Ordered RMS extent");
        auto y = temp(size_t(rows) * width * 2);
        const unsigned threads = width == 128 ? 32 : 256;
        run("tensor_rms_ordered", {x, gain, y}, {width, threads}, size_t(rows) * threads, threads);
        return y;
    }
    View rms_rope128(View x, View gain, View phase, unsigned m, unsigned heads) {
        const size_t rows = size_t(m) * heads;
        ensure(rows && rows <= UINT32_MAX / 128 && x->length() >= rows * 256 && gain->length() >= 256 &&
                   phase->length() >= size_t(m) * 512,
               "Rotary RMS normalization extent");
        auto y = temp(rows * 256);
        run("tensor_rms_rope128", {x, gain, phase, y}, {heads}, rows * 32, 32);
        return y;
    }
    void rotate(View x, View phase, unsigned m, unsigned heads, bool split, bool bf16_products = false) {
        ensure(x->length() >= size_t(m) * heads * 256 && phase->length() >= size_t(m) * 512, "Rotary extent");
        run("tensor_axis_rotate", {x, phase}, {64, heads, split, bf16_products}, m * heads * 64);
    }
    void rotate_complex_ordered(View x, View phase, unsigned rows, unsigned heads) {
        ensure(rows && heads && rows <= UINT32_MAX / 128 / heads && x && phase &&
                   x->length() >= size_t(rows) * heads * 256 && phase->length() >= size_t(rows) * 512,
               "Ordered complex rotary extent");
        run("tensor_axis_rotate", {x, phase}, {64, heads, 0, 2}, rows * heads * 64);
    }
    void copy(View from, View to, unsigned count, unsigned src = 0, unsigned dst = 0) {
        ensure((size_t(src) + count) * 2 <= from->length() && (size_t(dst) + count) * 2 <= to->length(),
               "BF16 copy extent");
        run("tensor_copy_range", {from, to}, {src, dst}, count);
    }
    View gelu_table;
    void gelu_tanh_ordered(View x) {
        if (!gelu_table) {
            std::vector<uint16_t> values(1u << 16);
            for (unsigned i = 0; i < values.size(); ++i) {
                float a = std::bit_cast<float>(i << 16);
                if (!std::isfinite(a)) {
                    values[i] = a > 0 ? 0x7f80 : 0x7fc0;
                    continue;
                }
                // ARM vector tanh saturates at atanh(1 - 2^-24).
                float v = std::clamp(a, -10.f, 10.f);
                float t = 0.7978845608028654f * (v + 0.044715f * v * v * v);
                float h = std::abs(t) >= 8.66434f ? std::copysign(1.f, t) : std::tanh(t);
                unsigned bits = std::bit_cast<unsigned>(0.5f * a * (1.f + h));
                values[i] = (bits + 0x7fffu + ((bits >> 16) & 1u)) >> 16;
            }
            gelu_table = upload(values);
        }
        run("tensor_gate_rows", {x, x, gelu_table}, {6}, x->length() / 2);
    }
    View silu_table;
    void prepare_silu_table() {
        // BF16 SiLU is unary. Materialize its rounded values once per device
        // session to avoid the GPU reciprocal flushing small results to zero.
        if (!silu_table) {
            std::vector<uint16_t> values(1u << 16);
            for (unsigned i = 0; i < values.size(); ++i) {
                float a = std::bit_cast<float>(i << 16);
                if (!std::isfinite(a)) {
                    values[i] = a > 0 ? 0x7f80 : 0x7fc0;
                    continue;
                }
                float y = a < -88.5f ? -0.f : a / (1.f + std::exp(-a));
                unsigned bits = std::bit_cast<unsigned>(y);
                values[i] = (bits + 0x7fffu + ((bits >> 16) & 1u)) >> 16;
            }
            silu_table = upload(values);
        }
    }
    void silu(View x, View multiplier = {}, bool ordered = false) {
        ensure(!multiplier || x->length() == multiplier->length(), "SwiGLU extent");
        if (ordered && multiplier) {
            prepare_silu_table();
            run("tensor_gate_rows", {x, multiplier, silu_table}, {4}, x->length() / 2);
            return;
        }
        run("tensor_gate_rows", {x, multiplier ? multiplier : x, x}, {unsigned(bool(multiplier))}, x->length() / 2);
    }
    void add(View x, View v, unsigned offset = 0) {
        ensure(x->length() >= size_t(offset) * 2 + v->length(), "Residual extent");
        run("tensor_gate_rows", {x, v, x}, {3, offset}, v->length() / 2);
    }
    void gated_add(View x, View v, View gate, unsigned d, unsigned offset, bool ordered = false) {
        ensure(d && x->length() == v->length() && gate->length() >= (size_t(offset) + d) * 2, "Gated residual extent");
        run("tensor_gate_rows", {x, v, gate}, {ordered ? 5u : 2u, offset, d}, x->length() / 2);
    }
    struct KV {
        View k, v;
    };
    View attention(View q, KV kv, View ends, unsigned m, unsigned heads, unsigned kvheads, KV prefix = {},
                   unsigned cached = 0, bool dense = false, bool bf16_exp = false, bool ordered = false,
                   bool four_lane = false) {
        auto valid = [&](KV values, unsigned rows) {
            auto bytes = size_t(rows) * kvheads * 256;
            return values.k && values.v && values.k->length() >= bytes && values.v->length() >= bytes;
        };
        ensure(m && heads && kvheads && heads % kvheads == 0 && ends->length() >= size_t(m) * 4 &&
                   q->length() >= size_t(m) * heads * 256 && valid(kv, m) && (!cached || valid(prefix, cached)),
               "Prefix attention extent");
        auto y = temp(size_t(m) * heads * 128 * 2);
        if (ordered && bf16_exp && ((m <= 64 && !cached) || four_lane)) {
            ensure(m <= 4096 && cached <= 4096, "Ordered attention extent");
            if (dense && m >= 256 && cached) {
                const size_t bytes = size_t(m + cached) * kvheads * 256;
                auto keys = temp(bytes), values = temp(bytes);
                run("tensor_sdpa128_pack_kv",
                    {kv.k, kv.v, prefix.k, prefix.v, keys, values},
                    {cached, kvheads, m + cached, 0},
                    bytes / 8);
                const bool pair = m == 1024;
                run(pair ? "tensor_sdpa128_ordered_pair" : "tensor_sdpa128_ordered_dense",
                    {q, keys, values, y},
                    {heads, kvheads, m + cached, m},
                    m * heads * (pair ? 16 : 32),
                    32);
                return y;
            }
            run(m + cached > 128 ? "tensor_sdpa128_ordered_long" : "tensor_sdpa128_ordered",
                {q, kv.k, kv.v, ends, y, cached ? prefix.k : kv.k, cached ? prefix.v : kv.v},
                {heads, kvheads, m + cached, (cached << 1) | unsigned(four_lane)},
                m * heads * 32,
                32);
            return y;
        }
        // Opt-in only. QK and block softmax reduce in a different order than dense4.
        if (dense && m % 32 == 0 && image_flag("KS_IMAGE_MMA")) {
            run("tensor_prefix_sdpa128_mma",
                {q, kv.k, kv.v, cached ? prefix.k : kv.k, cached ? prefix.v : kv.v, y},
                {heads, kvheads, cached, m},
                m / 32 * heads * 128,
                128);
            return y;
        }
        if (dense && m % 4 == 0) {
            run("tensor_prefix_sdpa128_dense4",
                {q, kv.k, kv.v, cached ? prefix.k : kv.k, cached ? prefix.v : kv.v, y},
                {heads, kvheads, cached, m},
                m / 4 * heads * 32,
                32);
            return y;
        }
        run("tensor_prefix_sdpa128",
            {q, kv.k, kv.v, cached ? prefix.k : kv.k, cached ? prefix.v : kv.v, ends, y},
            {heads, kvheads, cached, bf16_exp && !cached && m <= 64},
            m * heads * 32,
            32);
        return y;
    }
    struct Raster {
        View x;
        unsigned w, h, c;
        unsigned rows() const {
            return w * h;
        }
    };
    void copy_rect(const Raster& src, unsigned sx, unsigned sy, const Raster& dst, unsigned dx, unsigned dy, unsigned w,
                   unsigned h) {
        auto fits = [&](const Raster& a, unsigned x, unsigned y) {
            return a.x && w && h && a.c && w <= a.w && h <= a.h && x <= a.w - w && y <= a.h - h &&
                   size_t(a.w) * a.h <= UINT32_MAX / a.c && size_t(a.rows()) * a.c * 4 == a.x->length();
        };
        ensure(fits(src, sx, sy) && fits(dst, dx, dy) && src.c == dst.c && src.x.storage != dst.x.storage,
               "Invalid raster copy");
        run("tensor_copy_rect_u32",
            {src.x, dst.x},
            {w * src.c, src.w * src.c, dst.w * dst.c},
            w * h * src.c,
            128,
            0,
            size_t(dy * dst.w + dx) * dst.c * 4,
            {},
            0,
            size_t(sy * src.w + sx) * src.c * 4);
    }
    enum class Sampling : unsigned {
        same,
        down,
        up
    };
    Raster
    conv(Raster a, View weight, View bias, unsigned n, unsigned k, Sampling mode = Sampling::same, bool ohwi = false) {
        ensure(k && k < 16 && n && n < 65536 && weight->length() == size_t(n) * a.c * k * k * 4 &&
                   bias->length() == n * 4 && a.x->length() == size_t(a.w) * a.h * a.c * 4,
               "Conv2D extent");
        unsigned w = a.w, h = a.h;
        if (mode == Sampling::down) {
            w /= 2;
            h /= 2;
        }
        if (mode == Sampling::up) {
            w *= 2;
            h *= 2;
        }
        auto y = temp(size_t(w) * h * n * 4);
        // Amortize the layout conversion over the output pixels. Keep the
        // direct path for narrow rasters and unaligned channel tails.
        const bool pack = a.c % 8 == 0 && n % 2 == 0 && n >= 32 && w * h >= 256;
        if (pack) {
            auto packed = temp(weight->length());
            run("tensor_pack_hwio_f32", {weight, packed}, {a.c, n, k * k, ohwi}, weight->length() / 4);
            weight = packed;
        }
        run(pack ? "tensor_conv2d_hwio_f32" : "tensor_conv2d_f32",
            {a.x, weight, bias, y},
            {a.w, a.h, a.c, n | (k << 16) | (unsigned(mode) << 20) | (unsigned(ohwi) << 24)},
            size_t((w * h + 15) / 16) * ((n + 15) / 16) * 32,
            32);
        return {y, w, h, n};
    }
    Raster ordered_conv(Raster a, View weight, View bias, unsigned n, unsigned k, Sampling mode, bool ohwi = false) {
        return ordered_conv(a, ProjectionWeight{weight}, bias, n, k, mode, ohwi);
    }
    Raster ordered_conv(Raster a, const ProjectionWeight& binding, View bias, unsigned n, unsigned k, Sampling mode,
                        bool ohwi = false) {
        const auto& weight = binding.view;
        const size_t offset = binding.offset;
        const size_t bytes = size_t(n) * a.c * k * k * sizeof(float);
        ensure(a.w && a.h && a.h <= 65535 && a.c && n && n % 4 == 0 && (k == 1 || k == 3) &&
                   (mode == Sampling::same || mode == Sampling::up) && weight && !binding.scales &&
                   offset % sizeof(float) == 0 && offset <= weight->length() &&
                   (binding.mapped ? bytes <= weight->length() - offset : bytes == weight->length() - offset) &&
                   bias->length() == n * 4 && a.x->length() == size_t(a.w) * a.h * a.c * 4,
               "Ordered Conv2D extent");
        const unsigned up = mode == Sampling::up, w = a.w << up, h = a.h << up;
        auto y = temp(size_t(w) * h * n * 4);
        const bool wide = a.c == 1152 && n == 1152 && (a.rows() == 64 || a.rows() == 256);
        const bool small = (n == 576 || n == 288 || n == 144) && (a.c == n || a.c == 2 * n);
        const bool same_mma = !up && (wide || (small && a.rows() >= 1024 && a.rows() % 16 == 0));
        const bool up_mma = up && a.c == n && (n == 1152 || n == 576) && a.rows() >= 64 && a.rows() % 4 == 0;
        // The 288-channel upsampler can also use OIHW directly. Keep its
        // sliding-window fallback for OHWI and incomplete spatial tiles.
        const bool up288 = up && a.c == 288 && n == 288 && a.rows() >= 64;
        const bool direct = !ohwi && k == 3 && (same_mma || up_mma || up288) && (w * h) % 32 == 0;
        if (direct && up && w % 16 == 0) {
            const bool narrow = n == 1152 && w == 16;
            const unsigned simds = n == 1152 ? 4 : 6;
            const unsigned outputs = (narrow ? 32 : 48) * simds;
            run(narrow      ? "tensor_conv3_up_1152_small_ordered_f32"
                : n == 1152 ? "tensor_conv3_up_1152_ordered_f32"
                : n == 576  ? "tensor_conv3_up_576_ordered_f32"
                            : "tensor_conv3_up_288_ordered_f32",
                {a.x, weight, bias, y},
                {w, h, a.c},
                size_t(w) * h / 16 * (n / outputs) * simds * 32,
                simds * 32,
                0,
                0,
                {},
                offset);
            return {y, w, h, n};
        }
        if (direct && !up && wide && w == h) {
            // Each of four SIMD groups computes 2*w outputs for one scanline.
            run(w == 8 ? "tensor_conv3_1152_8_ordered_f32" : "tensor_conv3_1152_16_ordered_f32",
                {a.x, weight, bias, y},
                {w, h, a.c},
                size_t(h) * (n / (8 * w)) * 128,
                128,
                0,
                0,
                {},
                offset);
            return {y, w, h, n};
        }
        if (direct && !up && small && w % 16 == 0) {
            const unsigned outputs = n == 576 ? 192 : 144;
            const unsigned threads = n == 576 ? 256 : 96;
            run(n == 576   ? "tensor_conv3_576_ordered_f32"
                : n == 288 ? "tensor_conv3_288_ordered_f32"
                           : "tensor_conv3_144_ordered_f32",
                {a.x, weight, bias, y},
                {w, h, a.c},
                size_t(w) * h / 16 * (n / outputs) * threads,
                threads,
                0,
                0,
                {},
                offset);
            return {y, w, h, n};
        }
        auto packed = weight;
        if (!direct) {
            packed = temp(bytes);
            run(ohwi && k > 1 ? "tensor_pack_ohwi_ordered_f32" : "tensor_pack_hwio_f32",
                {weight, packed},
                {a.c * k * k, n, 1, 0},
                bytes / 4,
                128,
                0,
                0,
                {},
                0,
                offset);
        }
        // Pointwise inputs are already dense NHWC rows. No lowering is needed.
        if (!up && k == 1 && a.c % 8 == 0 && n % 16 == 0 && n < 65536 && a.rows() % 16 == 0) {
            run("tensor_conv2d_ordered_mma_f32",
                {a.x, packed, bias, y},
                {w, h, a.c, n | (1u << 16)},
                size_t(a.rows()) * n / 8,
                32);
            return {y, w, h, n};
        }
        // Only split the spatial axis. Each MMA tile sees the full OIHW reduction
        // starting at the bias. Reuse one 10.125 MiB scratch buffer across slabs.
        if (k == 3 && (same_mma || up_mma || direct)) {
            const unsigned depth = a.c * 9;
            const unsigned pixels = w * h;
            const unsigned slab = std::min(pixels, 256u * 1152 / a.c);
            const bool pair = direct && !up && w % 2 == 0;
            auto rows = temp(size_t(slab) * depth * sizeof(float));
            for (unsigned start = 0; start < pixels; start += slab) {
                const unsigned count = std::min(slab, pixels - start);
                run(pair ? "tensor_conv_lower3_pair_f32"
                    : up ? "tensor_conv_lower3_up_f32"
                         : "tensor_conv_lower3_f32",
                    {a.x, rows},
                    {w, h, a.c, start},
                    count * a.c / (pair ? 2 : 1));
                if (direct) {
                    const bool small_output = !up && n == 144;
                    const bool k96 = (up && (n == 288 || n == 576)) || (small_output && a.c == 288);
                    run(small_output && depth == 1296 ? "tensor_conv_ordered_oihw_k1296_f32"
                        : k96                         ? "tensor_conv_ordered_oihw_k96_f32"
                                                      : "tensor_conv_ordered_oihw_f32",
                        {rows, weight, bias, y},
                        {depth, n},
                        size_t(count) * n / 8,
                        64,
                        0,
                        size_t(start) * n * sizeof(float),
                        {},
                        offset);
                    continue;
                }
                run("tensor_conv2d_ordered_mma_f32",
                    {rows, packed, bias, y},
                    {count, 1, depth, n | (1u << 16)},
                    size_t(count) * n / 8,
                    32,
                    0,
                    size_t(start) * n * sizeof(float));
            }
            return {y, w, h, n};
        }
        const bool window = k == 3 && w >= 16 && w % 8 == 0;
        const char* kernel = up ? "tensor_conv_window_up_f32" : "tensor_conv_window_f32";
        run(window ? kernel : "tensor_conv2d_ordered_f32",
            {a.x, packed, bias, y},
            {a.w, a.c, n, k | (up << 4) | (a.h << 16)},
            y->length() / (window ? (up ? 128 : 64) : 16));
        return {y, w, h, n};
    }
    Raster ordered_channel_norm(Raster a, View gain) {
        ensure(a.c && gain->length() == a.c * 4 && a.x->length() == size_t(a.rows()) * a.c * 4, "Ordered channel norm");
        auto y = temp(a.x->length());
        const bool cooperative = a.c >= 256 && a.c % 32 == 0;
        run(cooperative ? "tensor_channel_norm_ordered_simd_f32" : "tensor_channel_norm_ordered_f32",
            {a.x, gain, y},
            {a.c, std::bit_cast<unsigned>(float(std::sqrt(double(a.c))))},
            a.rows() * (cooperative ? 32 : 1),
            cooperative ? 32 : 128);
        return {y, a.w, a.h, a.c};
    }
    Raster channel_norm(Raster a, View gain, bool activate = true) {
        auto y = temp(a.x->length());
        run("tensor_channel_norm_f32", {a.x, gain, y}, {a.c, activate}, a.rows() * 32, 32);
        return {y, a.w, a.h, a.c};
    }
    void residual(Raster a, Raster skip, bool temporal = false) {
        unsigned mode = a.w == skip.w ? 0 : a.w > skip.w ? (temporal ? 4 : 1) : temporal ? 3 : 2;
        unsigned factor = temporal ? 8 : 4;
        ensure(a.c && skip.c &&
                   ((mode == 0 && a.c == skip.c && a.h == skip.h) ||
                    (a.w == skip.w * 2 && a.h == skip.h * 2 && (a.c * factor) % skip.c == 0) ||
                    (a.w * 2 == skip.w && a.h * 2 == skip.h && (skip.c * factor) % a.c == 0)),
               "Resample shortcut extent");
        run("tensor_resample_add_f32", {a.x, skip.x}, {a.w, skip.c, a.c, mode}, a.rows() * a.c);
    }
    Raster spatial_attention(Raster qkv, bool ordered = false) {
        unsigned d = qkv.c / 3, n = qkv.rows();
        auto y = temp(size_t(n) * d * 4);
        if (size_t(n) * 4 > device->maxThreadgroupMemoryLength()) {
            // Slab only the query dimension. Every row retains the entire key
            // sequence and the original FP32 softmax and PV reduction order.
            ensure(ordered, "Spatial attention exceeds threadgroup limit");
            constexpr unsigned slab = 256;
            auto scores = temp(size_t(slab) * n * 4);
            for (unsigned start = 0; start < n; start += slab) {
                run("tensor_spatial_slab_f32",
                    {qkv.x, y, scores},
                    {n, d, std::bit_cast<unsigned>(float(1.0 / std::sqrt(double(d)))), start},
                    std::min(slab, n - start) * 32,
                    32);
            }
        } else if (ordered) {
            run("tensor_spatial_ordered_f32",
                {qkv.x, y},
                {n, d, std::bit_cast<unsigned>(float(1.0 / std::sqrt(double(d))))},
                n * 32,
                32,
                n * 4);
        } else {
            run("tensor_spatial_sdpa_f32", {qkv.x, y}, {n, d}, n * 32, 32, n * 4);
        }
        return {y, qkv.w, qkv.h, d};
    }
};
} // namespace engine::gpu
