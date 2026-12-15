/** @file
 * @brief 用真实小文件映射验证浮点专家来源、完整有序身份及拥有型快照寿命；仅执行CPU代码。
 * @note 不伪造大span，不上传权重，不验证GPU缓存、预算或会话调度。
 */
#include "metal/floating_expert_sources.hpp"
#include <algorithm>
#include <array>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <format>
#include <limits>
#include <memory>
#include <print>
#include <string>
#include <string_view>
#include <unistd.h>
#include <utility>
#include <vector>
#include "runtime_provider.hpp"

namespace {
using namespace engine;
using gpu::detail::floating_expert_sources;
using gpu::detail::same_floating_expert_sources;
using Sources = std::span<const Tensor* const>;
using Owner = std::shared_ptr<const MappedFile>;
size_t checks = 0; ///< 实际执行并通过的断言数，Release模式也执行。

/** @brief 验证条件并计数。 @param good 条件。 @param label 失败定位。 */
void check(bool good, std::string_view label) {
    require(good, ErrorCode::numerical, label);
    ++checks;
}

/** @brief 不可变小文件；映射均由测试中的Tensor持有，析构时只删除临时路径。 */
class TempFile {
    std::array<char, 48> name_{};  ///< mkstemp使用的独立路径缓冲。
    std::vector<std::byte> bytes_; ///< 独立的预期字节，绝不从被测映射推导预期值。

public:
    /** @brief 写完全部真实字节后才允许映射。 @param size 文件长度。 @param seed 区分分片的内容。 */
    explicit TempFile(size_t size, unsigned seed) : bytes_(size) {
        constexpr std::string_view pattern = "/tmp/engine-expert-sources-XXXXXX";
        std::copy(pattern.begin(), pattern.end(), name_.begin());
        const int fd = ::mkstemp(name_.data());
        require(fd >= 0, ErrorCode::io, "Create expert source fixture");
        /** @brief 构造失败时同时关闭文件并删除路径，成功后路径交给TempFile。 */
        struct Guard {
            int fd;
            const char* path;
            bool keep = false;
            ~Guard() {
                ::close(fd);
                if (!keep) {
                    ::unlink(path);
                }
            }
        } guard{fd, name_.data()};
        for (size_t i = 0; i < bytes_.size(); ++i) {
            bytes_[i] = std::byte((seed + i * 37) % 256);
        }
        size_t done = 0;
        while (done < bytes_.size()) {
            const auto count = ::write(fd, bytes_.data() + done, bytes_.size() - done);
            if (count < 0 && errno == EINTR) {
                continue;
            }
            require(count > 0, ErrorCode::io, "Write complete expert source fixture");
            done += static_cast<size_t>(count);
        }
        guard.keep = true;
    }
    TempFile(const TempFile&) = delete;
    TempFile& operator=(const TempFile&) = delete;
    ~TempFile() {
        ::unlink(name_.data());
    }
    /** @brief 每次建立独立真实映射，允许检验同路径但不同owner的身份。 */
    Owner map() const {
        auto result = MappedFile::open(name_.data());
        require(bool(result), ErrorCode::io, "Map expert source fixture");
        check((*result)->size() == bytes_.size(), "actual mapped file length");
        return std::move(*result);
    }
    /** @brief 返回独立预期内容的真实切片。 @param offset 字节偏移。 @param count 字节数。 */
    std::span<const std::byte> expected(size_t offset, size_t count) const {
        return std::span(bytes_).subspan(offset, count);
    }
};

/** @brief 构造小的真实映射张量；大尺寸拒绝用例随后只修改元数据，不伪造span。 */
Tensor
tensor(std::string name, DType type, const Owner& owner, uint64_t offset = 1, uint64_t rows = 2, uint64_t columns = 3) {
    return {std::move(name), type, {rows, columns}, offset, rows * columns * (type == DType::bf16 ? 2u : 4u), owner};
}

/** @brief 从仍存活的真实Tensor数组建立有界指针视图，调用期间不改变数组容量。 */
std::vector<const Tensor*> pointers(const std::vector<Tensor>& values) {
    std::vector<const Tensor*> result;
    result.reserve(values.size());
    for (const auto& value : values) {
        result.push_back(&value);
    }
    return result;
}

/** @brief 核对四个独立布局字段。 @param sources 真实指针数组。 @param rows 单专家行数。
 * @param columns 正列数。 @param width 每元素字节数。 */
void accept(Sources sources, uint64_t rows, uint64_t columns, uint64_t width) {
    const auto result = floating_expert_sources(sources, columns);
    check(result.rows == rows * sources.size(), "layout total rows");
    check(result.columns == columns, "layout columns");
    check(result.part_bytes == rows * columns * width, "layout part bytes");
    check(result.total_bytes == rows * columns * width * sources.size(), "layout complete bytes");
}

/** @brief 精确验证错误类别；不把失败或异常当作跳过。 */
void reject(Sources sources, uint64_t columns, ErrorCode code, std::string_view label) {
    const auto result = attempt([&] { return floating_expert_sources(sources, columns); });
    check(!result && result.error().code == code, label);
}

/** @brief 验证映射字节与独立文件内容一致，包括尾字节。 */
void mapped_bytes(const Tensor& value, const TempFile& file) {
    const auto actual = value.data();
    const auto expected = file.expected(value.offset, value.bytes);
    check(std::ranges::equal(actual, expected), "complete real mapped bytes unchanged");
}

/** @brief 逐个覆盖1至256专家，两种格式、跨分片及真正未对齐的完整小映射。 */
void valid_counts(const TempFile& first, const TempFile& second) {
    auto a = first.map();
    auto b = second.map();
    check(a != b, "two shard owners are distinct");
    for (const auto type : {DType::f32, DType::bf16}) {
        const uint64_t width = type == DType::f32 ? 4 : 2;
        std::vector<Tensor> values;
        values.reserve(256);
        for (size_t i = 0; i < 256; ++i) {
            values.push_back(tensor(std::format("专家.{}", i), type, i % 2 ? b : a, 1 + (i / 2) * 6 * width));
        }
        const auto request = pointers(values);
        for (size_t count = 1; count <= 256; ++count) {
            const auto view = Sources(request).first(count);
            accept(view, 2, 3, width);
            check(same_floating_expert_sources(std::span<const Tensor>(values).first(count), view),
                  "all counts preserve ordered identity");
        }
        check(reinterpret_cast<uintptr_t>(values.front().data().data()) % width != 0,
              "actual source data is unaligned; no typed load is required");
        for (size_t i = 0; i < values.size(); ++i) {
            mapped_bytes(values[i], i % 2 ? second : first);
        }
        // 重叠但名称不同是合法身份；不额外发明不相交或地址唯一约束。
        std::vector<Tensor> overlap{tensor("a", type, a), tensor("b", type, a)};
        accept(pointers(overlap), 2, 3, width);
        auto minimal = tensor("one", type, a, 0, 1, 1);
        const std::array one{&minimal};
        accept(one, 1, 1, width);
        auto at_end = tensor("last", type, b, b->size() - 6 * width);
        const std::array end{&at_end};
        accept(end, 2, 3, width);
        mapped_bytes(at_end, second);
    }
}

/** @brief 空指针、owner、重复名、类型/形状/字节数及整个映射范围的拒绝。 */
void invalid_sources(const TempFile& first, const TempFile& second) {
    auto a = first.map();
    auto b = second.map();
    for (const auto type : {DType::f32, DType::bf16}) {
        std::vector<Tensor> original{tensor("first", type, a), tensor("middle", type, b), tensor("last", type, a)};
        const auto original_request = pointers(original);
        reject({}, 3, ErrorCode::invalid_argument, "zero sources");
        reject(original_request, 0, ErrorCode::invalid_argument, "zero input columns");
        std::array<const Tensor*, 257> excessive;
        excessive.fill(&original.front());
        reject(excessive, 3, ErrorCode::invalid_argument, "257 real source pointers");
        for (size_t i = 0; i < original.size(); ++i) {
            auto request = original_request;
            request[i] = nullptr;
            reject(request, 3, ErrorCode::invalid_argument, "null first middle or last source");
            auto changed = original;
            changed[i].owner.reset();
            reject(pointers(changed), 3, ErrorCode::invalid_argument, "missing owner at every position");
            changed = original;
            changed[i].name.clear();
            reject(pointers(changed), 3, ErrorCode::invalid_argument, "empty name at every position");
            for (const auto bytes : {uint64_t{0}, original[i].bytes - 1, original[i].bytes + 1}) {
                changed = original;
                changed[i].bytes = bytes;
                reject(pointers(changed), 3, ErrorCode::bounds, "exact byte size required at every position");
            }
            for (const auto offset : {a->size() - original[i].bytes + 1,
                                      a->size() - original[i].bytes / 2,
                                      a->size(),
                                      a->size() + 1,
                                      UINT64_MAX}) {
                changed = original;
                changed[i].offset = offset;
                reject(pointers(changed), 3, ErrorCode::bounds, "full tensor range, not just first row");
            }
            changed = original;
            changed[i].shape = {2, 4};
            reject(pointers(changed), 3, ErrorCode::invalid_argument, "mismatched input width");
            changed = original;
            changed[i].dtype = type == DType::f32 ? DType::bf16 : DType::f32;
            changed[i].bytes = 6 * (changed[i].dtype == DType::bf16 ? 2u : 4u);
            reject(pointers(changed), 3, ErrorCode::invalid_argument, "mixed F32 and BF16");
        }
        for (const auto& shape : {std::vector<uint64_t>{},
                                  std::vector<uint64_t>{6},
                                  std::vector<uint64_t>{1, 2, 3},
                                  std::vector<uint64_t>{0, 3},
                                  std::vector<uint64_t>{2, 0}}) {
            auto changed = original;
            changed.front().shape = shape;
            reject(pointers(changed), 3, ErrorCode::invalid_argument, "rank-2 positive shape required");
        }
        for (const size_t i : {size_t{1}, size_t{2}}) {
            auto changed = original;
            changed[i].shape = {1, 3};
            reject(pointers(changed), 3, ErrorCode::invalid_argument, "later rows must match first source");
            changed = original;
            changed[i].name = changed.front().name;
            reject(pointers(changed), 3, ErrorCode::invalid_argument, "duplicate name even across distinct owners");
        }
        auto repeated = original_request;
        repeated.back() = repeated.front();
        reject(repeated, 3, ErrorCode::invalid_argument, "repeated Tensor pointer repeats its name");
    }
    for (const auto type : {DType::f16,
                            DType::u32,
                            DType::u8,
                            DType::q8_0,
                            DType::q4_k,
                            DType::q5_k,
                            DType::q6_k,
                            static_cast<DType>(999)}) {
        auto value = tensor("unsupported", DType::f32, a);
        value.dtype = type;
        const std::array one{&value};
        reject(one, 3, ErrorCode::unsupported, "unsupported or invalid first dtype");
        auto valid = tensor("valid", DType::f32, a);
        const std::array later{&valid, &value};
        reject(later, 3, ErrorCode::invalid_argument, "unsupported later dtype cannot match first");
    }
}

/** @brief U32行/列上界及U64字节溢出；真实映射始终只有4096字节。 */
void arithmetic_boundaries(const TempFile& file) {
    constexpr uint64_t u32 = UINT32_MAX;
    auto owner = file.map();
    for (const auto type : {DType::f32, DType::bf16}) {
        std::vector<Tensor> values{tensor("a", type, owner), tensor("b", type, owner), tensor("c", type, owner)};
        const auto request = pointers(values);
        const auto probe = [&](uint64_t rows,
                               uint64_t columns,
                               size_t count,
                               ErrorCode code,
                               std::string_view label,
                               uint64_t bytes = 0) {
            for (auto& value : values) {
                value.shape = {rows, columns};
                value.bytes = bytes;
            }
            reject(Sources(request).first(count), columns, code, label);
        };
        probe(u32 + 1, 1, 1, ErrorCode::unsupported, "rows exceed U32");
        probe(1, u32 + 1, 1, ErrorCode::unsupported, "columns exceed U32");
        probe(UINT64_MAX, 1, 1, ErrorCode::unsupported, "U64 maximum rows");
        probe(1, UINT64_MAX, 1, ErrorCode::unsupported, "U64 maximum columns");
        probe(u32, 1, 1, ErrorCode::bounds, "exact U32 rows reaches byte validation");
        probe(1, u32, 1, ErrorCode::bounds, "exact U32 columns reaches byte validation");
        probe(u32 / 3, 1, 3, ErrorCode::bounds, "exact U32 total rows reaches byte validation");
        probe(u32 / 3 + 1, 1, 3, ErrorCode::unsupported, "next aggregate row exceeds U32");
        probe(u32, u32, 1, ErrorCode::overflow, "single part bytes overflow U64");
        const uint64_t last_safe_columns = type == DType::f32 ? uint64_t{1} << 30 : uint64_t{1} << 31;
        probe(u32, last_safe_columns, 1, ErrorCode::bounds, "last safe column before byte overflow");
        probe(u32, last_safe_columns + 1, 1, ErrorCode::overflow, "next column overflows bytes");
        const uint64_t rows = type == DType::f32 ? uint64_t{1} << 30 : u32 / 2;
        const uint64_t columns = type == DType::f32 ? uint64_t{1} << 31 : u32;
        probe(rows, columns, 2, ErrorCode::overflow, "aggregate overflow after individually safe part bytes");
        // 尺寸字节数一致仍需校验真实映射，不能凭伪大的Tensor.bytes越过slice。
        probe(u32,
              1,
              1,
              ErrorCode::bounds,
              "large consistent metadata still exceeds actual file",
              u32 * (type == DType::f32 ? 4u : 2u));
    }
}

/** @brief 独立改变快照的每一身份字段；请求始终是已通过校验的真实张量。 */
void ordered_identity(const TempFile& first, const TempFile& second) {
    auto a = first.map();
    auto reopened = first.map();
    auto b = second.map();
    check(a != reopened && a->path() == reopened->path(), "same path reopened as a distinct real owner");
    std::vector<Tensor> original{
        tensor("first", DType::f32, a), tensor("middle", DType::f32, b, 25), tensor("last", DType::f32, a, 49)};
    const auto request = pointers(original);
    accept(request, 2, 3, 4);
    auto stored = original;
    check(same_floating_expert_sources(stored, request), "copied snapshot matches different Tensor addresses");
    const auto differs = [&](auto mutate, std::string_view label) {
        auto changed = stored;
        mutate(changed[1]);
        check(!same_floating_expert_sources(changed, request), label);
    };
    differs([&](Tensor& value) { value.owner = a; }, "same name with different shard owner misses");
    auto first_owner = stored;
    first_owner.front().owner = reopened;
    check(!same_floating_expert_sources(first_owner, request), "same file content and path but new mapping misses");
    differs([](Tensor& value) { value.name += ".changed"; }, "name participates in identity");
    differs([](Tensor& value) { ++value.offset; }, "offset participates in identity");
    differs([](Tensor& value) { ++value.bytes; }, "byte count participates in stale snapshot identity");
    differs([](Tensor& value) { value.dtype = DType::bf16; }, "dtype participates in stale snapshot identity");
    differs([](Tensor& value) { value.shape = {1, 6}; }, "shape participates despite equal element count");
    differs([](Tensor& value) { value.shape = {2, 3, 1}; }, "shape rank participates in stale snapshot identity");
    differs([](Tensor& value) { value.owner.reset(); }, "null stored owner cannot match owned request");
    auto reordered = request;
    std::swap(reordered.front(), reordered.back());
    accept(reordered, 2, 3, 4);
    check(!same_floating_expert_sources(stored, reordered), "expert request order participates in identity");
    std::swap(stored.front(), stored.back());
    check(same_floating_expert_sources(stored, reordered), "same reordering on both sides matches");
    check(!same_floating_expert_sources(stored, Sources(reordered).first(2)), "requested count participates");
    check(!same_floating_expert_sources(std::span<const Tensor>(stored).first(2), reordered),
          "stored count participates");
    reordered[1] = nullptr;
    check(!same_floating_expert_sources(stored, reordered), "identity safely rejects null request entry");

    // 嵌入NUL之后的名称字节仍有身份意义，不能退化成C字符串前缀比较。
    using namespace std::literals;
    std::vector<Tensor> names{tensor(std::string("name\0a"sv), DType::bf16, a),
                              tensor(std::string("name\0b"sv), DType::bf16, b)};
    const auto named_request = pointers(names);
    accept(named_request, 2, 3, 2);
    auto name_copy = names;
    check(same_floating_expert_sources(name_copy, named_request), "complete NUL names are distinct and preserved");
    name_copy[1].name.back() = 'c';
    check(!same_floating_expert_sources(name_copy, named_request), "identity compares name suffix after NUL");
    names[1].name = names.front().name;
    reject(pointers(names), 3, ErrorCode::invalid_argument, "duplicate full NUL name rejected");
}

/** @brief 复制Tensor元数据形成拥有型快照；原Tensor及其外部owner销毁后验证数据和身份。 */
void owned_lifetime(const TempFile& first, const TempFile& second) {
    std::vector<Tensor> owned;
    std::array<std::weak_ptr<const MappedFile>, 2> weak;
    {
        auto a = first.map();
        auto b = second.map();
        weak = {a, b};
        std::vector<Tensor> originals{tensor("owned.first", DType::bf16, a, 7),
                                      tensor("owned.second", DType::bf16, b, 19)};
        accept(pointers(originals), 2, 3, 2);
        owned = originals;
        originals.front().name.clear();
        originals.front().shape.clear();
        originals.front().owner.reset();
    }
    check(!weak[0].expired() && !weak[1].expired(), "snapshot retains both shard mappings after original destruction");
    check(owned[0].name == "owned.first" && owned[0].shape == std::vector<uint64_t>{2, 3} && owned[0].offset == 7,
          "snapshot owns independent name shape and offset");
    mapped_bytes(owned[0], first);
    mapped_bytes(owned[1], second);
    {
        auto requested = owned;
        const auto request = pointers(requested);
        accept(request, 2, 3, 2);
        check(same_floating_expert_sources(owned, request),
              "owned snapshot remains reusable after original destruction");
    }
    owned.clear();
    check(weak[0].expired() && weak[1].expired(), "last snapshot release relinquishes both mappings");
}
} // namespace

/** @brief 无参数执行独立CPU回归，输出真实断言数，不进入SDK、GPU或模型路径。
 * @return 全部通过为0，任何夹具或功能失败为1。 */
int main() {
    try {
#ifdef KS_EXPECTED_LLVM_ROOT
        test::verify_runtime_providers(KS_EXPECTED_LLVM_ROOT, stderr, "runtime ");
#endif
        const TempFile first(4096, 17);
        const TempFile second(4096, 211);
        valid_counts(first, second);
        invalid_sources(first, second);
        arithmetic_boundaries(first);
        ordered_identity(first, second);
        owned_lifetime(first, second);
        std::println("PASS floating expert mapped sources: {} assertions; CPU only; GPU cache UNVERIFIED", checks);
        require(std::fflush(stdout) == 0 && std::fflush(stderr) == 0, ErrorCode::io, "Flush source test evidence");
        return 0;
    }
    catch (const std::exception& error) {
        std::println(stderr, "FAIL floating expert mapped sources after {} assertions: {}", checks, error.what());
        return 1;
    }
}
