#pragma once
#include <Metal/Metal.hpp>
#include <array>
#include <cstdlib>
#include <cstring>
#include <map>
#include <stdexcept>
#include <string>
#include <string_view>
#include "device_budget.hpp"
#include "library_identity_internal.hpp"
#include "tensor_dispatch_plan.hpp"

namespace engine::gpu {
using Buffer = NS::SharedPtr<MTL::Buffer>;
inline void ensure(bool ok, const char* msg) {
    if (!ok) {
        throw std::runtime_error(msg);
    }
}

// Unrecognized overrides leave the workload-specific default intact.
inline bool vision_mpp(bool automatic) {
    const auto value = std::getenv("KS_VISION_MPP");
    const std::string_view mode = value ? value : "";
    return mode == "1" || (mode != "0" && automatic);
}

inline std::string_view vision_tile() {
    const auto value = std::getenv("KS_VISION_TILE");
    const std::string_view tile = value ? value : "";
    for (auto supported : {"64x64", "128x64", "64x128", "32x64", "64x32"}) {
        if (tile == supported) {
            return tile;
        }
    }
    return {};
}

struct VisionTensor {
    NS::SharedPtr<MTL::Device> device = NS::TransferPtr(MTL::CreateSystemDefaultDevice());
    NS::SharedPtr<MTL::CommandQueue> queue;
    NS::SharedPtr<MTL::Library> library;
    MTL::CommandBuffer* commands = nullptr; // Borrowed within the per-encode pool.
    using Matrix = NS::SharedPtr<MTL::Tensor>;
    // Metal's first extent is the contiguous dimension. A buffer-backed
    // tensor shares storage with the pointer ABI of our SIMD kernels.
    Matrix matrix(const Buffer& b, unsigned rows, unsigned cols, size_t offset = 0) {
        ensure(offset <= b->length() && b->length() - offset >= size_t(rows) * cols * 2, "Tensor extent");
        NS::Integer shape[] = {NS::Integer(cols), NS::Integer(rows)}, stride[] = {1, NS::Integer(cols)};
        auto dims = NS::TransferPtr(MTL::TensorExtents::alloc()->init(2, shape));
        auto steps = NS::TransferPtr(MTL::TensorExtents::alloc()->init(2, stride));
        auto desc = NS::TransferPtr(MTL::TensorDescriptor::alloc()->init());
        desc->setDimensions(dims.get());
        desc->setStrides(steps.get());
        desc->setDataType(MTL::TensorDataTypeBFloat16);
        desc->setUsage(MTL::TensorUsageCompute);
        desc->setStorageMode(MTL::StorageModeShared);
        NS::Error* err = nullptr;
        auto view = NS::TransferPtr(b->newTensor(desc.get(), offset, &err));
        ensure(view.get(), err ? err->localizedDescription()->utf8String() : "MTLTensor allocation failed");
        ensure(view->bufferOffset() == offset && view->buffer() == b.get(), "Tensor backing mismatch");
        return view;
    }
    std::map<std::string, NS::SharedPtr<MTL::ComputePipelineState>> pipelines;
    VisionTensor() {
        auto pool = NS::TransferPtr(NS::AutoreleasePool::alloc()->init());
        ensure(device.get(), "Metal unavailable");
        queue = NS::TransferPtr(device->newCommandQueue());
        ensure(queue.get(), "No command queue");
        NS::Error* error = nullptr;
        const auto bytes = detail::embedded_metal_library();
        auto data = dispatch_data_create(bytes.data(),
                                         bytes.size(),
                                         nullptr,
                                         ^{
                                         });
        ensure(data, "Vision library data");
        library = NS::TransferPtr(device->newLibrary(data, &error));
        dispatch_release(data);
        ensure(library.get(), error ? error->localizedDescription()->utf8String() : "Missing vision library");
    }
    Buffer buffer(size_t bytes) {
        auto b = NS::TransferPtr(budgeted_buffer<BudgetFailure::signal>(
            device.get(), bytes, [&] { return device->newBuffer(bytes, MTL::ResourceStorageModeShared); }));
        ensure(b.get(), "Vision buffer allocation failed");
        return b;
    }
    std::array<unsigned, 4> image_statistics(MTL::Texture* texture, Buffer out = {}) {
        ensure(texture && texture->width() && texture->height() && texture->width() <= UINT32_MAX / texture->height(),
               "Invalid statistics texture");
        auto pool = NS::TransferPtr(NS::AutoreleasePool::alloc()->init());
        std::array<unsigned, 4> counts{};
        if (!out) out = buffer(sizeof(counts));
        ensure(out->length() >= sizeof(counts) && out->contents(), "Invalid statistics output");
        std::memcpy(out->contents(), counts.data(), sizeof(counts));
        begin();
        run("image_statistics",
            {out},
            {unsigned(texture->width()), unsigned(texture->height())},
            texture->width() * texture->height(),
            128,
            0,
            0,
            {texture});
        finish();
        std::memcpy(counts.data(), out->contents(), sizeof(counts));
        return counts;
    }
    void begin() {
        commands = queue->commandBuffer();
        ensure(commands, "No command buffer");
    }
    double gpu_ms = 0;
    void finish() {
        commands->commit();
        wait_for_completion(commands);
        if (std::getenv("KS_VISION_AUDIT")) {
            gpu_ms = 1000 * (commands->GPUEndTime() - commands->GPUStartTime());
        }
        commands = nullptr;
    }
    static void wait_for_completion(MTL::CommandBuffer* commands) {
        commands->waitUntilCompleted();
        ensure(commands->status() == MTL::CommandBufferStatusCompleted, "Vision command failed");
    }
    detail::TensorDispatchPlan::Invocation* capture = nullptr;
    void run(const char* name, std::initializer_list<Buffer> buffers, std::array<unsigned, 4> params, size_t threads,
             size_t group = 128, size_t scratch = 0, size_t outputOffset = 0,
             std::initializer_list<MTL::Texture*> textures = {}, size_t weightOffset = 0, size_t inputOffset = 0) {
        auto& pipeline = pipelines[name];
        if (capture && !pipeline.get()) {
            pipeline = capture->cached(name);
        }
        if (!pipeline.get()) {
            auto fn = NS::TransferPtr(library->newFunction(NS::String::string(name, NS::UTF8StringEncoding)));
            ensure(fn.get(), "Missing tensor kernel");
            NS::Error* error = nullptr;
            pipeline = NS::TransferPtr(device->newComputePipelineState(fn.get(), &error));
            ensure(pipeline.get(), "Vision pipeline failed");
        }
        if (capture) {
            ensure(!textures.size(), "Texture in buffer plan");
            capture->bind(
                name, pipeline, buffers, params, threads, group, scratch, outputOffset, weightOffset, inputOffset);
            return;
        }
        auto enc = commands->computeCommandEncoder();
        ensure(enc, "Vision command encoder unavailable");
        enc->setComputePipelineState(pipeline.get());
        size_t i = 0;
        for (const auto& b : buffers) {
            const auto offset = i + 1 == buffers.size() ? outputOffset
                                : i == 1                ? weightOffset
                                : i == 0                ? inputOffset
                                                        : 0;
            enc->setBuffer(b.get(), offset, i);
            ++i;
        }
        i = 0;
        for (auto t : textures) {
            enc->setTexture(t, i++);
        }
        enc->setBytes(params.data(), sizeof(params), std::max<size_t>(7, buffers.size()));
        if (scratch) {
            enc->setThreadgroupMemoryLength((scratch + 15) & ~size_t(15), 0);
        }
        enc->dispatchThreads({threads, 1, 1}, {group, 1, 1});
        enc->endEncoding();
    }
    std::string linear(const Buffer& input, const Buffer& weights, const Buffer& bias, const Buffer& output, unsigned rows,
                unsigned k, unsigned n, unsigned activation, const Buffer& residual, size_t outputOffset = 0,
                size_t weightOffset = 0) {
        ensure(outputOffset <= output->length() && size_t(rows) * n * 2 <= output->length() - outputOffset && rows &&
                   k && n && k % 8 == 0 && n % 16 == 0 && activation <= 2 && bias->length() == n * 2 &&
                   (!residual.get() || residual->length() >= size_t(rows) * n * 2),
               "Unsupported projection");
        auto x = matrix(input, rows, k), y = matrix(output, rows, n, outputOffset);
        ensure(weightOffset % 4 == 0 && weightOffset <= weights->length() &&
                   size_t(n) * k * 2 <= weights->length() - weightOffset,
               "Projection weight extent");
        const bool vision =
            rows >= 32 && n >= 32 && (k == 1152 || k == 1536 || k == 4304 || k == 4608) &&
            vision_mpp(rows >= 128 && (k == 1152 || k == 4304 || (k == 4608 && n == 4608)));
        // A 64x64 tile needs enough independent groups. Keep narrow outputs
        // (including the 64-channel noise prediction) on the SIMD path.
        const bool wide =
            (k == 4096 || k == 12288) && rows >= 64 && n >= 64 && vision_mpp(rows >= 128 && n >= 4096);
        const bool mpp = vision || wide;
        const unsigned block = wide ? 64 : mpp ? 32 : 16;
        const unsigned threads = mpp ? 128 : 32;
        auto name = mpp ? "dense_mpp_" + std::to_string(k) : std::string("dense_bf16");
        unsigned bm = block, bn = block;
        if (wide) {
            const auto tile = vision_tile();
            if (tile == "128x64") {
                bm = 128;
            }
            if (tile == "64x128") {
                bn = 128;
            }
            if (tile == "32x64") {
                bm = 32;
            }
            if (tile == "64x32" || (tile.empty() && k == 12288 && n == 4096)) {
                bn = 32;
            }
            if (bm != bn) {
                name += "_" + std::to_string(bm) + "x" + std::to_string(bn);
            }
        }
        run(name.c_str(),
            {NS::RetainPtr(x->buffer()), weights, bias, residual.get() ? residual : input, NS::RetainPtr(y->buffer())},
            {rows, k, n, activation | (residual.get() ? 4u : 0u)},
            size_t((rows + bm - 1) / bm) * ((n + bn - 1) / bn) * threads,
            threads,
            0,
            y->bufferOffset(),
            {},
            weightOffset);
        return name;
    }
};
} // namespace engine::gpu
