/** @file
 * @brief 三类原SDK缓冲请求的实机校准，以及纯CPU容量/窗口测试；不提交GPU计算。
 */
#include <algorithm>
#include <cstring>
#include <filesystem>
#include <memory>
#include <print>
#include <sys/mman.h>
#include "../metal/runtime.hpp"
#include "generation_output.hpp"
#include "gpu_resource_observer.hpp"

namespace {
using namespace engine;
using namespace engine::test::resource_observer;
std::atomic<uint64_t> callback_count = 0;   ///< 原SDK释放no-copy对象时的实际block调用数。
std::atomic<int> callback_unmap_result = 0; ///< 原block实际munmap结果；只有回调发生后才有意义。

/** @brief 保留原错误。 @tparam T 成功类型。 @param result 原结果。 @return 拥有值。 */
template <class T>
auto take(Result<T> result) {
    if (!result) {
        fail_owned(std::move(result).error());
    }
    if constexpr (!std::is_void_v<T>) {
        return std::move(*result);
    }
}
/** @brief 独占发布小型原始JSON。 @param path 新文件。 @param value 拥有型原件。 */
void save(const std::filesystem::path& path, const V& value) {
    const auto text = json::dump(value) + "\n";
    auto file = cli_output::new_file(path);
    file.write(text.data(), std::streamsize(text.size()));
    file.close();
}
/** @brief 纯CPU记录表和TLS测试，不创建设备或伪造SDK结果。 @return 全部通过为0。 */
int cpu_test() {
    auto trace = std::make_unique<Trace>();
    {
        Window outer(*trace);
        bool rejected = false;
        try {
            Window nested(*trace);
        }
        catch (const Failure& error) {
            rejected = error.error.code == ErrorCode::invalid_argument;
        }
        require(rejected && active == trace.get(), ErrorCode::numerical, "CPU nested window preserves original TLS");
    }
    require(!active && !recursion, ErrorCode::numerical, "CPU window restored");
    for (size_t i = 0; i <= capacity; ++i) {
        append(*trace, Event{}); // 仅主机表容量夹具；绝不作为SDK采集原件发布。
    }
    const auto value = document(*trace);
    require(trace->count == capacity && trace->calls == capacity + 1 && trace->overflow &&
                value.at("overflow").boolean() && !value.at("complete_current_thread_requests").boolean() &&
                value.at("events").array().size() == capacity,
            ErrorCode::numerical,
            "CPU overflow retains count and explicitly refuses completeness");
    const auto* field = value.find("complete_instantaneous_physical_peak_bytes");
    require(field && std::holds_alternative<std::nullptr_t>(field->data),
            ErrorCode::numerical,
            "CPU unmeasured physical peak remains null");
    std::println("PASS CPU resource table capacity/TLS/overflow; no SDK or process-memory methods called");
    return 0;
}
} // namespace

/** @brief 真实SDK方法与原返回值校准，资源释放后保存读数；不运行模型或GPU命令。
 * @param argc 数量。 @param argv NEW_OUTPUT或--self-test。 @return 校准和原件发布成功为0。
 */
int main(int argc, char** argv) {
    std::filesystem::path output;
    bool owns_output = false;
    try {
        if (argc == 2 && std::string_view(argv[1]) == "--self-test") {
            return cpu_test();
        }
        require(argc == 2, ErrorCode::invalid_argument, "Expected NEW_OUTPUT or --self-test");
        output = std::filesystem::absolute(argv[1]);
        cli_output::require_new_directory(output);
        require(
            std::filesystem::is_directory(output.parent_path()), ErrorCode::invalid_argument, "Existing output parent");
        test::gpu_runtime_identity(KS_EXPECTED_LLVM_ROOT);
        cli_output::reserve_directory(output);
        owns_output = true;
        auto trace = std::make_unique<Trace>();
        auto pool = NS::TransferPtr(NS::AutoreleasePool::alloc()->init());
        auto device = NS::TransferPtr(MTL::CreateSystemDefaultDevice());
        require(pool && device, ErrorCode::unsupported, "SDK pool/device required");
        require(std::string_view(device->name()->utf8String()) == "Apple M4 Max",
                ErrorCode::unsupported,
                "Fixed M4 Max device");
        const auto before = process_memory();
        const auto allocated_before = device->currentAllocatedSize();
        const auto page = sysconf(_SC_PAGESIZE);
        require(page > 0, ErrorCode::unsupported, "Actual OS page size required");
        void* memory = mmap(nullptr, size_t(page), PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
        require(memory != MAP_FAILED, ErrorCode::resource_limit, "No-copy calibration memory");
        std::memset(memory, 0xa7, size_t(page));
        /** @brief 只有原SDK成功接受block后才交出映射；预提交失败仍回收。 */
        struct Mapping {
            void* value;  ///< 尚未交给SDK的映射。
            size_t bytes; ///< 实际系统页大小。
            /** @brief 未交出所有权才释放，避免异常路径泄漏。 */
            ~Mapping() noexcept {
                if (value) {
                    munmap(value, bytes);
                }
            }
        } mapping{memory, size_t(page)};
        const std::array<uint8_t, 32> input{1, 3, 5, 7, 9};
        NS::SharedPtr<MTL::Buffer> length_buffer, copy_buffer, alias_buffer;
        uint64_t begin = 0, end = 0;
        {
            Installation methods(device.get());
            bool nested_rejected = false;
            try {
                Installation nested(device.get());
            }
            catch (const Failure& error) {
                nested_rejected = error.error.code == ErrorCode::invalid_argument;
            }
            require(
                nested_rejected, ErrorCode::numerical, "Duplicate observer must reject before replacing SDK methods");
            Window window(*trace);
            begin = now();
            length_buffer = NS::TransferPtr(device->newBuffer(NS::UInteger{64}, MTL::ResourceStorageModeShared));
            copy_buffer =
                NS::TransferPtr(device->newBuffer(input.data(), input.size(), MTL::ResourceStorageModeShared));
            alias_buffer = NS::TransferPtr(device->newBuffer(
                memory, NS::UInteger(page), MTL::ResourceStorageModeShared, ^(void* bytes, NS::UInteger count) {
                  callback_unmap_result.store(munmap(bytes, count), std::memory_order_relaxed);
                  callback_count.fetch_add(1, std::memory_order_release);
                }));
            if (alias_buffer) {
                mapping.value = nullptr; // 真实SDK对象持有原block；回调负责回收。
            }
            end = now();
        }
        require(length_buffer && copy_buffer && alias_buffer,
                ErrorCode::resource_limit,
                "Original three SDK buffers required");
        require(!trace->overflow && trace->calls == 3 && trace->count == 3 && begin < end,
                ErrorCode::numerical,
                "Exactly three top-level actual calls");
        const std::array expected{uint64_t{64}, uint64_t(input.size()), uint64_t(page)};
        for (size_t i = 0; i < 3; ++i) {
            const auto& row = trace->rows[i];
            require(uint32_t(row.kind) == i && row.requested == expected[i] && row.returned_length == expected[i] &&
                        row.returned != 0 && row.device == reinterpret_cast<uintptr_t>(device.get()) &&
                        row.host_begin >= begin && row.host_end >= row.host_begin && row.host_end <= end,
                    ErrorCode::numerical,
                    "Actual selector/order/parameters/return and bounded original method span");
        }
        require(copy_buffer->contents() && std::memcmp(copy_buffer->contents(), input.data(), input.size()) == 0 &&
                    alias_buffer->contents() == memory && static_cast<uint8_t*>(alias_buffer->contents())[0] == 0xa7,
                ErrorCode::numerical,
                "Original copy and no-copy alias behavior preserved");
        const auto allocated_alive = device->currentAllocatedSize();
        const auto while_alive = process_memory();
        length_buffer.reset();
        copy_buffer.reset();
        alias_buffer.reset();
        const auto after = process_memory();
        const auto callbacks = callback_count.load(std::memory_order_acquire);
        const auto unmap_result = callbacks ? callback_unmap_result.load(std::memory_order_relaxed) : 0;
        const auto report =
            V(V::Object{{"schema", V(std::string("GPU-resource-observer-calibration-v1"))},
                        {"status", V(std::string("complete"))},
                        {"requests", document(*trace)},
                        {"process_before", before},
                        {"process_while_alive", while_alive},
                        {"process_after_release", after},
                        {"device_allocated_before", json::number(uint64_t(allocated_before))},
                        {"device_allocated_while_alive", json::number(uint64_t(allocated_alive))},
                        {"device_allocated_after_release", json::number(uint64_t(device->currentAllocatedSize()))},
                        {"window_begin_ns", json::number(begin)},
                        {"window_end_ns", json::number(end)},
                        {"OS_page_bytes", json::number(uint64_t(page))},
                        {"original_copy_and_alias_verified", V(true)},
                        {"original_deallocator_callbacks_by_capture_end", json::number(callbacks)},
                        {"original_deallocator_munmap_result", callbacks ? json::number(int64_t(unmap_result)) : V()},
                        {"models_loaded", V(false)},
                        {"GPU_compute_commands_submitted", json::number(uint64_t{0})},
                        {"performance_acceptance", V(false)}});
        save(output / "manifest.json", report);
        std::println("PASS three original SDK buffer selectors; copy/alias preserved; no GPU compute submitted");
        return 0;
    }
    catch (const std::exception& error) {
        if (owns_output) {
            try {
                save(output / "failure.json", V(V::Object{{"error", V(std::string(error.what()))}}));
            }
            catch (const std::exception& secondary) {
                std::println(stderr, "Secondary resource report: {}", secondary.what());
            }
        }
        std::println(stderr, "Resource observer calibration: {}", error.what());
        return 1;
    }
}
