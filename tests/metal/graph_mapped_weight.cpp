/** @file
 * @brief NoCopy权重的页内偏移及映射租约回归；仅显式--run执行小数组GPU操作。
 */
#include <array>
#include <boost/ut.hpp>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <optional>
#include <print>
#include "kernstride/metal_matvec.hpp"
#include "runtime.hpp"

namespace {
using namespace engine;
using boost::ut::expect;
using boost::ut::fatal;
using boost::ut::operator""_test;
namespace g = engine::graph;
/** @brief 传播真实SDK错误并终止当前案例。 @tparam T 值类型。 @param value 结果。 @return 拥有值。 */
template <class T>
T take(Result<T> value) {
    expect(value.has_value()) << (value ? "" : value.error().message) << fatal;
    return std::move(*value);
}
} // namespace
/** @brief 显式运行一次小数组GPU及映射释放验证。 @param argc 参数数。 @param argv 库和新临时路径。
 * @return 正常0，参数错误2；断言失败由Boost.UT报告。
 */
int main(int argc, char** argv) {
    if (argc != 4 || std::string_view(argv[1]) != "--run") {
        std::println("Usage: ks_graph_mapped_weight_tests --run LIBRARY NEW_TEMP_FILE");
        return argc == 1 ? 0 : 2;
    }
    "mapped weight offset and ownership"_test = [&] {
        test::gpu_runtime_identity(KS_EXPECTED_LLVM_ROOT);
        constexpr std::array<float, 8> values{-4, -3, -2, -1, 0, 1, 2, 3};
        constexpr uint64_t offset = 260, bytes = sizeof(values), budget = 1 << 20;
        {
            std::ofstream file(argv[3], std::ios::binary | std::ios::noreplace);
            expect(file.is_open()) << fatal;
            file.exceptions(std::ios::failbit | std::ios::badbit);
            file.seekp(offset);
            file.write(reinterpret_cast<const char*>(values.data()), bytes);
            file.close();
        }
        auto mapping = take(MappedFile::open(argv[3]));
        std::weak_ptr<const MappedFile> lease = mapping;
        Tensor tensor{"non-page-aligned", DType::f32, {8}, offset, bytes, mapping};
        auto gpu = take(gpu::MetalMatvec::create(argv[2], budget));
        auto weight = take(gpu.create_graph_mapped_weight(tensor));
        expect(weight.bytes() == bytes && weight.kind() == g::ResourceKind::weight) << fatal;
        mapping.reset();
        tensor.owner.reset();
        expect(std::filesystem::remove(argv[3]) && !lease.expired()) << fatal;
        g::Description description;
        description.key = {
            "mapped", "F32", "offset-and-lease", gpu.graph_device_generation(), 1, 1, g::OutputMode::full_logits};
        description.resources = {{"weight", bytes, 256, g::ResourceKind::weight},
                                 {"output", bytes, 256, g::ResourceKind::output},
                                 {"status", 4, 4, g::ResourceKind::output}};
        g::Kernel add;
        add.function = "engine_pointwise_f32_ieee_msl400_v1";
        add.bindings = {{0, 0, 0, bytes, g::Access::read},
                        {1, 0, 0, bytes, g::Access::read},
                        {2, 1, 0, bytes, g::Access::write},
                        {3, 2, 0, 4, g::Access::read_write}};
        const std::array<uint32_t, 8> parameters{8, 0, 0, 0, 0, 0, 0, 0};
        const auto raw = std::as_bytes(std::span(parameters));
        add.constants = {{4, {raw.begin(), raw.end()}}};
        add.threads = {64, 1, 1};
        description.nodes = {{"clear", g::Fill{2, 0, 4, 0}, {}}, {"add", std::move(add), {}}};
        description.observables = {1};
        description.statuses = {{2, 0, "mapped weight addition"}};
        auto output = take(gpu.create_graph_buffer(g::ResourceKind::output, bytes));
        auto status = take(gpu.create_graph_buffer(g::ResourceKind::output, 4));
        std::optional<gpu::MetalGraph> graph;
        {
            const std::array<gpu::MetalGraphBinding, 3> bindings{{{0, weight}, {1, output}, {2, status}}};
            graph.emplace(take(gpu.compile_graph(take(g::compile(std::move(description), budget)), bindings)));
        }
        weight = {};
        expect(!lease.expired()) << fatal;
        const std::array<gpu::MetalGraphRead, 1> reads{{{1, 0, bytes}}};
        const auto result = take(graph->execute(graph->plan().key(), {}, reads));
        std::array<float, 8> actual;
        std::memcpy(actual.data(), result[0].data(), bytes);
        for (size_t i = 0; i < values.size(); ++i) {
            expect(actual[i] == values[i] * 2) << fatal;
        }
        graph.reset();
        expect(lease.expired()) << fatal;
    };
}
