/** @file
 * @brief Q8量化旧核与块内SIMD核的真实SDK完整字节、状态和首尾守卫采集。
 */
#define NS_PRIVATE_IMPLEMENTATION
#define MTL_PRIVATE_IMPLEMENTATION
#include <Metal/Metal.hpp>
#include <array>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <print>
#include <span>
#include "../runtime_provider.hpp"
#include "kernstride/json.hpp"
#include "generation_output.hpp"

namespace {
using namespace engine;
using V = json::Value;          ///< 拥有型原SDK元数据。
namespace fs = std::filesystem; ///< 只创建新的输出目录。
constexpr size_t guard = 64;    ///< 完整首尾0xa5保护区。
/** @brief 提取成功拥有值。 @tparam T 值类型。 @param result 原结果。 @return 拥有值。 */
template <class T>
T take(Result<T> result) {
    if (!result) {
        fail_owned(std::move(result).error());
    }
    return std::move(*result);
}
/** @brief 有界读取普通完整文件。 @param path 输入。 @return 拥有字节。 */
std::vector<std::byte> read(const fs::path& path) {
    const auto bytes = fs::file_size(path);
    require(fs::is_regular_file(path) && bytes && bytes <= (16u << 20), ErrorCode::invalid_format, "Bounded fixture");
    std::vector<std::byte> result(static_cast<size_t>(bytes));
    std::ifstream file(path, std::ios::binary);
    file.read(reinterpret_cast<char*>(result.data()), std::streamsize(result.size()));
    require(bool(file), ErrorCode::io, "Complete fixture read");
    file.close();
    require(!file.fail(), ErrorCode::io, "Fixture close");
    return result;
}
/** @brief 排他保存完整载荷。 @param path 新文件。 @param bytes 原字节。 */
void save(const fs::path& path, std::span<const std::byte> bytes) {
    auto file = cli_output::new_file(path);
    file.write(reinterpret_cast<const char*>(bytes.data()), std::streamsize(bytes.size()));
    file.close();
}
/** @brief 排他保存JSON。 @param path 新文件。 @param value 拥有元数据。 */
void document(const fs::path& path, const V& value) {
    auto raw = json::dump(value) + "\n";
    save(path, std::as_bytes(std::span(raw)));
}
/** @brief 原NSError原值，nil保持null。 @param error SDK错误。 @return 拥有型错误。 */
V error_info(NS::Error* error) {
    const auto text = [](NS::String* value) {
        return value && value->utf8String() ? V(std::string(value->utf8String())) : V{};
    };
    return error ? V(V::Object{{"domain", text(error->domain())},
                               {"code", json::number(int64_t(error->code()))},
                               {"description", text(error->localizedDescription())}})
                 : V{};
}
/** @brief Shared/Tracked资源，前后各64字节guard。 */
struct Buffer {
    NS::SharedPtr<MTL::Buffer> value; ///< 原SDK引用保留到终态。
    std::vector<std::byte> initial;   ///< 首尾与payload完整初值。
    /** @brief 分配并初始化。 @param device 原设备。 @param bytes payload。 */
    Buffer(MTL::Device* device, std::span<const std::byte> bytes) : initial(bytes.size() + 2 * guard, std::byte{0xa5}) {
        std::memcpy(initial.data() + guard, bytes.data(), bytes.size());
        value = NS::TransferPtr(device->newBuffer(
            initial.data(), initial.size(), MTL::ResourceStorageModeShared | MTL::ResourceHazardTrackingModeTracked));
        require(bool(value), ErrorCode::resource_limit, "SDK guarded buffer allocation");
    }
    /** @brief 原成功wait之后访问完整字节。 @return 含两侧guard。 */
    std::span<const std::byte> raw() const {
        require(value->contents(), ErrorCode::resource_limit, "SDK shared contents");
        return {static_cast<const std::byte*>(value->contents()), initial.size()};
    }
};
/** @brief 新建真实管线，SDK错误不回退。 @param device 原设备。 @param library 原库。
 * @param name 入口。 @return 新管线。 */
NS::SharedPtr<MTL::ComputePipelineState> pipeline(MTL::Device* device, MTL::Library* library, const char* name) {
    auto function = NS::TransferPtr(library->newFunction(NS::String::string(name, NS::UTF8StringEncoding)));
    require(bool(function), ErrorCode::unsupported, "Required activation entry missing");
    NS::Error* error = nullptr;
    auto result = NS::TransferPtr(device->newComputePipelineState(function.get(), &error));
    require(result && !error, ErrorCode::resource_limit, json::dump(error_info(error)));
    require(result->maxTotalThreadsPerThreadgroup() >= 64 && result->threadExecutionWidth() == 32,
            ErrorCode::unsupported,
            "Activation SIMD geometry");
    return result;
}
/** @brief 原64线程核及两SIMD新核各一命令。 @param device 原设备。 @param queue 原队列。
 * @param pso 两份管线。 @param fixture 输入目录。 @param root 新捕获目录。 @param item 夹具描述。
 */
void run(MTL::Device* device, MTL::CommandQueue* queue,
         const std::array<NS::SharedPtr<MTL::ComputePipelineState>, 2>& pso, const fs::path& fixture,
         const fs::path& root, const V& item) {
    const auto name = item.at("name").string(), kind = item.at("kind").string();
    require(!name.empty() &&
                name.find_first_not_of("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_") ==
                    std::string::npos,
            ErrorCode::invalid_argument,
            "Safe case name");
    const auto input_file = item.at("input_file").string();
    require(!input_file.empty() && fs::path(input_file).filename() == fs::path(input_file),
            ErrorCode::invalid_argument,
            "Safe fixture leaf");
    const auto blocks = item.at("blocks").u64(), status = item.at("initial_status").u64();
    const bool q8 = kind == "q8_0";
    require((q8 || kind == "q8_k") && blocks && blocks <= 65536 && status <= UINT32_MAX,
            ErrorCode::invalid_format,
            "Fixture shape/status");
    const auto payload = read(fixture / input_file);
    require(payload.size() == blocks * (q8 ? 32 : 256) * 4, ErrorCode::invalid_format, "Input exact shape");
    const auto output = root / name;
    cli_output::reserve_directory(output);
    Buffer input(device, payload);
    V::Array terminals;
    for (size_t mode = 0; mode < 2; ++mode) {
        const std::string label = mode ? "simd" : "scalar";
        const std::vector<std::byte> blank(blocks * (q8 ? 34 : 292), std::byte{0xa5});
        const std::array<uint32_t, 1> initial_status{uint32_t(status)};
        Buffer y(device, blank), flag(device, std::as_bytes(std::span(initial_status)));
        auto command = NS::RetainPtr(queue->commandBuffer());
        require(bool(command), ErrorCode::resource_limit, "SDK command nil");
        auto* encoder = command->computeCommandEncoder();
        require(encoder, ErrorCode::resource_limit, "SDK encoder nil");
        encoder->setComputePipelineState(pso[mode].get());
        encoder->setBuffer(input.value.get(), guard, 0);
        encoder->setBuffer(y.value.get(), guard, 1);
        encoder->setBuffer(flag.value.get(), guard, 2);
        const std::array<uint32_t, 8> params{0, uint32_t(blocks), 0, q8 ? 0u : 1u, 0, 0, 0, 0};
        encoder->setBytes(params.data(), sizeof(params), 3);
        const uint64_t per_group = mode ? 2 : 64, groups = (blocks + per_group - 1) / per_group;
        encoder->dispatchThreadgroups(MTL::Size(groups, 1, 1), MTL::Size(64, 1, 1));
        encoder->endEncoding();
        command->commit();
        command->waitUntilCompleted();
        const auto actual_status = uint64_t(command->status());
        const auto error = error_info(command->error()); // 先保存原SDK终态，失败时不读未知缓冲。
        const auto retained = command->retainedReferences();
        terminals.emplace_back(V::Object{
            {"mode", V(label)},
            {"status", json::number(actual_status)},
            {"error", error},
            {"retained", V(retained)},
            {"commit_calls", json::number(uint64_t(1))},
            {"wait_calls", json::number(uint64_t(1))},
            {"groups", V(V::Array{json::number(groups), json::number(uint64_t(1)), json::number(uint64_t(1))})},
            {"threads", V(V::Array{json::number(uint64_t(64)), json::number(uint64_t(1)), json::number(uint64_t(1))})},
            {"function_name",
             V(std::string(mode ? "engine_activation_q8_simd32_ieee_msl400_v1"
                                : "engine_activation_q8_ieee_msl400_v1"))}});
        if (actual_status != 4 || !std::holds_alternative<std::nullptr_t>(error.data) || !retained) {
            document(output / "terminal.json",
                     V(V::Object{{"schema", V("activation-simd-terminal-v1")}, {"commands", V(terminals)}}));
            fail(ErrorCode::resource_limit, "Actual activation command failed; no output read");
        }
        save(output / (label + "-output.bin"), y.raw());
        save(output / (label + "-status.bin"), flag.raw());
    }
    save(output / "input-final.bin", input.raw());
    document(output / "terminal.json",
             V(V::Object{{"schema", V("activation-simd-terminal-v1")}, {"commands", V(std::move(terminals))}}));
}
} // namespace
/** @brief 采集完整组件原件。 @param argc 参数数。 @param argv LIB FIXTURE_ROOT NEW_ROOT或--help。
 * @return 全部原SDK命令成功时0；数值由独立CPU读者验收。 */
int main(int argc, char** argv) {
    try {
        if (argc == 2 && std::string_view(argv[1]) == "--help") {
            std::println("LIB FIXTURE_ROOT NEW_ROOT: capture scalar/SIMD full bytes and guards; no model/performance "
                         "acceptance");
            return 0;
        }
        require(argc == 4, ErrorCode::invalid_argument, "Expected LIB FIXTURE_ROOT NEW_ROOT");
        test::verify_runtime_providers(KS_EXPECTED_LLVM_ROOT, stderr, "runtime ");
        const fs::path fixture = fs::absolute(argv[2]), root = fs::absolute(argv[3]);
        const auto bytes = read(fixture / "manifest.json");
        const auto manifest = take(json::parse({reinterpret_cast<const char*>(bytes.data()), bytes.size()}));
        require(manifest.at("schema").string() == "activation-simd-fixtures-v1",
                ErrorCode::invalid_format,
                "Fixture schema");
        cli_output::reserve_directory(root);
        auto pool = NS::TransferPtr(NS::AutoreleasePool::alloc()->init());
        require(bool(pool), ErrorCode::resource_limit, "SDK autorelease pool");
        auto device = NS::TransferPtr(MTL::CreateSystemDefaultDevice());
        require(bool(device), ErrorCode::unsupported, "SDK device unavailable");
        auto queue = NS::TransferPtr(device->newCommandQueue());
        require(bool(queue), ErrorCode::resource_limit, "SDK queue unavailable");
        NS::Error* error = nullptr;
        auto library = NS::TransferPtr(
            device->newLibrary(NS::URL::fileURLWithPath(NS::String::string(argv[1], NS::UTF8StringEncoding)), &error));
        require(library && !error, ErrorCode::resource_limit, json::dump(error_info(error)));
        const std::array pso{pipeline(device.get(), library.get(), "engine_activation_q8_ieee_msl400_v1"),
                             pipeline(device.get(), library.get(), "engine_activation_q8_simd32_ieee_msl400_v1")};
        const auto& cases = manifest.at("cases").array();
        require(!cases.empty() && cases.size() <= 1024, ErrorCode::resource_limit, "Bounded fixture cases");
        for (const auto& item : cases) {
            run(device.get(), queue.get(), pso, fixture, root, item);
        }
        document(root / "manifest.json",
                 V(V::Object{{"schema", V("activation-simd-capture-v1")},
                             {"complete", V(true)},
                             {"cases", json::number(uint64_t(cases.size()))},
                             {"performance_acceptance", V(false)}}));
        std::println("PASS activation scalar/SIMD SDK captures: {} cases; independent byte oracle pending",
                     cases.size());
        return 0;
    }
    catch (const std::exception& error) {
        std::println(stderr, "Activation SIMD: {}", error.what());
        return 1;
    }
}
