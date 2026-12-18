/** @file
 * @brief 固定检查点账本：完整实际捕获先于比较，漏项/缺门限保持未验证。
 */
#include "comparison_run.hpp"
#include <algorithm>
#include <bit>
#include <cmath>
#include <format>
#include "generation_output.hpp"
#include "kernstride/generation.hpp"
#include "kernstride/quant.hpp"

namespace engine::cli_compare {
namespace {
    using V = json::Value; ///< 自有结构化报告。
    using namespace validation;
    /** @brief 提取成功值。 @tparam T 成功类型。 @param value 下层结果。 @return 成功值。 */
    template <class T>
    T take(Result<T> value) {
        if (!value) {
            fail_owned(std::move(value).error());
        }
        return std::move(*value);
    }
    /** @brief 返回原始存储名称。 @param type 实际类型。 @return 小端名称或unsupported。 */
    std::string_view dtype_name(DType type) {
        return type == DType::u8     ? "I8"
               : type == DType::f32  ? "F32LE"
               : type == DType::f16  ? "F16LE"
               : type == DType::bf16 ? "BF16LE"
                                     : "unsupported";
    }
    /** @brief 序列化完整逻辑形状。 @param values 维度。 @return 数组。 */
    V shape_json(std::span<const uint64_t> values) {
        V::Array result;
        for (const auto value : values) {
            result.emplace_back(json::number(value));
        }
        return V(std::move(result));
    }
    /** @brief 序列化原生轴名称。 @param values 轴。 @return 数组。 */
    V axes_json(const std::vector<std::string>& values) {
        V::Array result;
        for (const auto& value : values) {
            result.emplace_back(value);
        }
        return V(std::move(result));
    }
    /** @brief 返回明确的原生边界名称。 @param kind 检查边界。 @return 稳定文本。 */
    std::string_view kind_name(CheckKind kind) {
        switch (kind) {
        case CheckKind::ple:
            return "ple";
        case CheckKind::verification:
            return "verification";
        case CheckKind::logits:
            return "logits";
        case CheckKind::stage:
            return "stage";
        case CheckKind::key:
            return "key";
        case CheckKind::value:
            return "value";
        case CheckKind::convolution:
            return "convolution";
        case CheckKind::recurrent:
            return "recurrent";
        }
        return "unknown";
    }
    /** @brief 独占写入并完整关闭证据，不覆盖先前文件或伪造比较终态。
     * @param path 新证据路径。 @param value 原始事实。 */
    void save_descriptor(const std::filesystem::path& path, const V& value) {
        const auto text = json::dump(value) + "\n";
        auto file = cli_output::new_file(path);
        file.write(text.data(), std::streamsize(text.size()));
        file.close();
    }
    /** @brief 返回可选精确索引。 @param value 索引。 @return 整数或null。 */
    V index_json(std::optional<size_t> value) {
        return value ? json::number(uint64_t(*value)) : V();
    }
    /** @brief 返回可选有限误差。 @param value 误差。 @return 数值或null。 */
    V number_json(std::optional<double> value) {
        return value ? json::number(*value) : V();
    }
    /** @brief 完整序列化判定核心结果，失败计数不与未验证混淆。 @param r 数值报告。 @return 自有报告。 */
    V metrics(const Report& r) {
        V first;
        if (r.first_failure) {
            const auto reason = r.first_failure->reason;
            first = V(V::Object{{"index", json::number(uint64_t(r.first_failure->index))},
                                {"reason",
                                 V(std::string(reason == Reason::bits        ? "bits"
                                               : reason == Reason::tolerance ? "tolerance"
                                                                             : "nonfinite"))}});
        }
        return V(V::Object{{"status", V(std::string(status_name(r.status)))},
                           {"elements", json::number(uint64_t(r.elements))},
                           {"finite_pairs", json::number(uint64_t(r.finite_pairs))},
                           {"actual_nan", json::number(uint64_t(r.actual_nan))},
                           {"reference_nan", json::number(uint64_t(r.reference_nan))},
                           {"actual_infinity", json::number(uint64_t(r.actual_infinity))},
                           {"reference_infinity", json::number(uint64_t(r.reference_infinity))},
                           {"failed_elements", json::number(uint64_t(r.failed_elements))},
                           {"first_bit_difference", index_json(r.first_bit_difference)},
                           {"first_failure", std::move(first)},
                           {"maximum_absolute_index", index_json(r.maximum_absolute_index)},
                           {"maximum_absolute_error", number_json(r.maximum_absolute_error)},
                           {"maximum_relative_error", number_json(r.maximum_relative_error)},
                           {"rmse", number_json(r.rmse)}});
    }
    /** @brief 将最高候选的位和logprob编码为合法JSON，负无穷明确用字符串。
     * @param values 最高候选。 @return 数组。 */
    V candidates(const std::vector<Candidate>& values) {
        V::Array result;
        for (const auto& value : values) {
            result.emplace_back(V::Object{
                {"token", json::number(value.token)},
                {"logit_bits", V(std::format("{:08x}", std::bit_cast<uint32_t>(value.logit)))},
                {"logprob", std::isfinite(value.logprob) ? json::number(value.logprob) : V(std::string("-inf"))}});
        }
        return V(std::move(result));
    }
    /** @brief 对完整词表计算logprob和候选诊断，不用候选截断归一化。
     * @param actual 全词表实际值。 @param reference 全词表参考。 @param policy 明确掩码策略。
     * @return 诊断；不支持的词表不能被当作已完成诊断。
     */
    Result<V> vocabulary(std::span<const float> actual, std::span<const float> reference, const Policy& policy) {
        return attempt([&] {
            const bool masks = policy.infinity == Infinity::matching_masks;
            const auto a = take(log_softmax(actual, masks)), r = take(log_softmax(reference, masks));
            require(a.size() == r.size(), ErrorCode::invalid_argument, "Vocabulary diagnostic size differs");
            double maximum = 0;
            size_t matched_masks = 0;
            for (size_t i = 0; i < a.size(); ++i) {
                if (std::isfinite(a[i]) && std::isfinite(r[i])) {
                    maximum = std::max(maximum, std::abs(a[i] - r[i]));
                } else {
                    require(a[i] == r[i], ErrorCode::numerical, "Logprob mask positions differ");
                    ++matched_masks;
                }
            }
            const auto top_a = take(top_candidates(actual, std::min(size_t{5}, actual.size()), masks));
            const auto top_r = take(top_candidates(reference, std::min(size_t{5}, reference.size()), masks));
            return V(V::Object{{"profile", V(std::string(log_softmax_math_profile))},
                               {"maximum_logprob_difference", json::number(maximum)},
                               {"matched_negative_infinity_masks", json::number(uint64_t(matched_masks))},
                               {"actual_top", candidates(top_a)},
                               {"reference_top", candidates(top_r)},
                               {"greedy_ids_equal", V(top_a.front().token == top_r.front().token)},
                               {"diagnostic_only", V(true)}});
        });
    }
} // namespace

std::string_view status_name(validation::Status status) noexcept {
    return status == Status::passed ? "passed" : status == Status::failed ? "failed" : "unverified";
}
V compare_bundles(const Fixture& reference, const Fixture& actual) {
    require(reference.input_ids == actual.input_ids && reference.chunks == actual.chunks &&
                reference.architecture == actual.architecture && reference.capacity == actual.capacity &&
                reference.execution_profile == actual.execution_profile &&
                json::dump(reference.model_artifact) == json::dump(actual.model_artifact),
            ErrorCode::invalid_argument,
            "Model, execution or token history differs");
    std::map<std::string, const Checkpoint*> lookup;
    for (const auto& p : actual.checkpoints) {
        lookup.emplace(p.id, &p);
    }
    V::Array rows;
    Status overall = Status::passed;
    for (const auto& p : reference.checkpoints) {
        const auto found = lookup.extract(p.id);
        V::Object row{{"id", V(p.id)},
                      {"position", json::number(p.position)},
                      {"kind", V(std::string(kind_name(p.kind)))},
                      {"boundary", V(std::string(p.kind == CheckKind::verification ? "pre_commit" : "post_commit"))}};
        auto status = Status::unverified;
        auto ref = take(load_reference(p));
        if (found.empty() || !ref) {
            row.emplace("reason", V(std::string("missing_checkpoint")));
        } else {
            const auto& a = *found.mapped();
            if (a.position != p.position || a.layer != p.layer || a.stage != p.stage || a.kind != p.kind ||
                a.shape != p.shape || a.axes != p.axes || a.dtype != p.dtype ||
                json::dump(a.metadata) != json::dump(p.metadata)) {
                status = Status::failed;
                row.emplace("reason", V(std::string("native_contract_differs")));
            } else if (auto observed = take(load_reference(a))) {
                std::vector<std::string_view> axes(p.axes.begin(), p.axes.end());
                Policy policy = p.policy;
                if (p.kind != CheckKind::logits) policy.infinity = Infinity::reject;
                const auto report = take(compare({*observed, a.shape, axes}, {*ref, p.shape, axes}, policy));
                status = report.status;
                row.emplace("metrics", metrics(report));
                if (p.kind == CheckKind::logits && status != Status::unverified) {
                    auto diagnostic = vocabulary(*observed, *ref, policy);
                    if (diagnostic) {
                        row.emplace("vocabulary", std::move(*diagnostic));
                    } else {
                        row.emplace("vocabulary_error", V(diagnostic.error().message));
                        if (status == Status::passed) status = Status::unverified;
                    }
                }
            } else {
                row.emplace("reason", V(std::string("missing_actual")));
            }
        }
        if (status == Status::failed || overall == Status::passed) {
            overall = status;
        }
        row.emplace("status", V(std::string(status_name(status))));
        rows.emplace_back(std::move(row));
    }
    // Every declared checkpoint is required. Extra actual rows have no reference policy.
    for (const auto& [id, point] : lookup) {
        if (overall == Status::passed) {
            overall = Status::unverified;
        }
        rows.emplace_back(V::Object{{"id", V(id)},
                                    {"position", json::number(point->position)},
                                    {"kind", V(std::string(kind_name(point->kind)))},
                                    {"boundary", V(std::string(point->kind == CheckKind::verification
                                                                  ? "pre_commit" : "post_commit"))},
                                    {"status", V(std::string("unverified"))},
                                    {"reason", V(std::string("missing_reference"))}});
    }
    return V(V::Object{{"status", V(std::string(status_name(overall)))},
                       {"reference", reference.reference},
                       {"actual", actual.reference},
                       {"execution_profile", V(actual.execution_profile)},
                       {"chunk_ends", shape_json(actual.chunks)},
                       {"checks", V(std::move(rows))}});
}
ComparisonRun::ComparisonRun(validation::Fixture fixture, const std::filesystem::path& output) :
    fixture_(std::move(fixture)), output_(output), rows_(fixture_.checkpoints.size()),
    statuses_(fixture_.checkpoints.size(), validation::Status::unverified) {
    require(!fixture_.checkpoints.empty(), ErrorCode::invalid_argument, "Comparison requires checkpoints");
    cli_output::require_new_directory(output_);
    for (size_t i = 0; i < fixture_.checkpoints.size(); ++i) {
        const auto& p = fixture_.checkpoints[i];
        require(indices_.emplace(Key{p.position, p.kind, p.layer.value_or(UINT32_MAX), p.stage}, i).second,
                ErrorCode::invalid_argument,
                "Duplicate comparison boundary");
        references_.push_back(take(validation::load_reference(p)));
    }
    cli_output::reserve_directory(output_);
}
bool ComparisonRun::references_ready() const noexcept {
    return std::ranges::all_of(references_, [](const auto& value) { return value.has_value(); });
}
bool ComparisonRun::wants_stages(uint64_t position) const {
    const auto it = indices_.lower_bound(Key{position, validation::CheckKind::stage, 0, {}});
    return it != indices_.end() && std::get<0>(it->first) == position &&
           std::get<1>(it->first) == validation::CheckKind::stage;
}
bool ComparisonRun::wants_stage(uint64_t position, int32_t layer, std::string_view name) const {
    require(layer >= -1, ErrorCode::invalid_argument, "Invalid public observer layer");
    return indices_.contains(
        Key{position, CheckKind::stage, layer < 0 ? UINT32_MAX : uint32_t(layer), std::string(name)});
}
bool ComparisonRun::wants_state(uint64_t position, uint32_t layer) const {
    for (const auto kind : {CheckKind::ple,
                            CheckKind::verification,
                            CheckKind::key,
                            CheckKind::value,
                            CheckKind::convolution,
                            CheckKind::recurrent}) {
        if (indices_.contains(Key{position, kind, layer, {}})) {
            return true;
        }
    }
    return false;
}
void ComparisonRun::observe(uint64_t position, int32_t layer, std::string_view name, std::span<const float> values) {
    require(layer >= -1, ErrorCode::invalid_argument, "Invalid public observer layer");
    const auto it =
        indices_.find(Key{position, CheckKind::stage, layer < 0 ? UINT32_MAX : uint32_t(layer), std::string(name)});
    if (it != indices_.end()) {
        record(it->second, {DType::f32, std::as_bytes(values), {values.size()}, {"element"}, {}});
    }
}
void ComparisonRun::logits(uint64_t position, std::span<const float> values) {
    const auto it = indices_.find(Key{position, CheckKind::logits, UINT32_MAX, {}});
    if (it != indices_.end()) {
        record(it->second, {DType::f32, std::as_bytes(values), {values.size()}, {"vocabulary"}, {}});
    }
}
void ComparisonRun::verify_step(uint64_t expected_position, uint64_t session_position, uint64_t output_position,
                                bool healthy, std::optional<uint32_t> selected, uint64_t vocabulary_size,
                                std::span<const float> values) {
    logits(expected_position, values);
    const auto greedy = greedy_token(values);
    if (healthy && session_position == expected_position && output_position == expected_position &&
        values.size() == vocabulary_size && greedy && (!selected || *greedy == *selected)) {
        return;
    }
    const auto requested = indices_.find(Key{expected_position, CheckKind::logits, UINT32_MAX, {}});
    const auto payload = requested == indices_.end() ? std::format("unexpected-logits-{}.f32", expected_position)
                                                     : std::format("actual-{}.f32", requested->second);
    if (requested == indices_.end()) {
        require(values.size_bytes() <= uint64_t{1} << 30,
                ErrorCode::resource_limit,
                "Unexpected vocabulary capture budget");
        const auto total = checked_add(captured_bytes_, values.size_bytes());
        require(total <= uint64_t{8} << 30, ErrorCode::resource_limit, "Unexpected vocabulary cumulative budget");
        auto file = cli_output::new_file(output_ / payload);
        if (!values.empty()) {
            file.write(reinterpret_cast<const char*>(values.data()), std::streamsize(values.size_bytes()));
        }
        file.close();
        captured_bytes_ = total;
    }
    save_descriptor(output_ / std::format("unexpected-logits-{}.json", expected_position),
                    V(V::Object{{"schema", V(std::string("engine-comparison-native-contract-v1"))},
                                {"comparison_completed", V(false)},
                                {"expected_position", json::number(expected_position)},
                                {"session_position", json::number(session_position)},
                                {"output_position", json::number(output_position)},
                                {"healthy", V(healthy)},
                                {"returned_selection", selected ? json::number(uint64_t(*selected)) : V()},
                                {"host_selection", greedy ? json::number(uint64_t(*greedy)) : V()},
                                {"host_selection_error", greedy ? V() : V(greedy.error().message)},
                                {"expected_vocabulary", json::number(vocabulary_size)},
                                {"actual_vocabulary", json::number(uint64_t(values.size()))},
                                {"actual_file", V(payload)},
                                {"actual_bytes", json::number(uint64_t(values.size_bytes()))},
                                {"actual_sha256", V(take(validation::content_sha256(std::as_bytes(values))))}}));
    fail(ErrorCode::numerical,
         std::format("Comparison native contract: expected_position={} session_position={} output_position={} "
                     "healthy={} selected={} host_selected={} vocabulary={} expected_vocabulary={}",
                     expected_position,
                     session_position,
                     output_position,
                     healthy,
                     selected ? std::to_string(*selected) : "not_returned",
                     greedy ? std::to_string(*greedy) : greedy.error().message,
                     values.size(),
                     vocabulary_size));
}
void ComparisonRun::state(uint64_t position, uint32_t layer, validation::CheckKind kind, const ActualTensor& actual) {
    require(
        kind != CheckKind::stage && kind != CheckKind::logits, ErrorCode::invalid_argument, "Expected state boundary");
    const auto it = indices_.find(Key{position, kind, layer, {}});
    if (it != indices_.end()) {
        record(it->second, actual);
    }
}
void ComparisonRun::record(size_t index, const ActualTensor& actual) {
    static_assert(std::endian::native == std::endian::little);
    require(std::holds_alternative<std::nullptr_t>(rows_.at(index).data),
            ErrorCode::invalid_argument,
            "Required checkpoint observed twice");
    require(actual.bytes.size() <= uint64_t{1} << 30, ErrorCode::resource_limit, "Actual checkpoint capture budget");
    const auto total = checked_add(captured_bytes_, actual.bytes.size());
    require(total <= uint64_t{8} << 30, ErrorCode::resource_limit, "Actual cumulative capture budget");
    const auto& p = fixture_.checkpoints[index];
    const auto filename = std::format("actual-{}.{}",
                                      index,
                                      actual.dtype == DType::f32    ? "f32"
                                      : actual.dtype == DType::f16  ? "f16"
                                      : actual.dtype == DType::bf16 ? "bf16"
                                                                    : "bin");
    auto file = cli_output::new_file(output_ / filename);
    if (!actual.bytes.empty()) {
        file.write(reinterpret_cast<const char*>(actual.bytes.data()), std::streamsize(actual.bytes.size()));
    }
    file.close();
    captured_bytes_ = total;
    const bool contract = actual.dtype == p.dtype && actual.shape == p.shape && actual.axes == p.axes &&
                          json::dump(actual.metadata) == json::dump(p.metadata) &&
                          actual.bytes.size() == p.source.bytes;
    V::Object row{{"id", V(p.id)},
                  {"position", json::number(p.position)},
                  {"native_contract_matches", V(contract)},
                  {"reference_available", V(references_[index].has_value())},
                  {"actual_file", V(filename)},
                  {"actual_bytes", json::number(uint64_t(actual.bytes.size()))},
                  {"actual_sha256", V(take(validation::content_sha256(actual.bytes)))},
                  {"actual_dtype", V(std::string(dtype_name(actual.dtype)))},
                  {"actual_shape", shape_json(actual.shape)},
                  {"actual_axes", axes_json(actual.axes)},
                  {"actual_metadata", actual.metadata},
                  {"metrics", V()}};
    row.emplace("reference_path", V(p.source.path.string()));
    row.emplace("reference_sha256", V(p.source.sha256));
    row.emplace("reference_bytes", json::number(p.source.bytes));
    row.emplace("expected_dtype", V(std::string(dtype_name(p.dtype))));
    row.emplace("expected_shape", shape_json(p.shape));
    row.emplace("expected_axes", axes_json(p.axes));
    row.emplace("expected_metadata", p.metadata);
    // 即使后续解码、数值判定或模型调用失败，也能从落盘事实解释实际原始数组。
    auto capture = row;
    capture.emplace("schema", V(std::string("engine-comparison-capture-v1")));
    capture.emplace("capture_only", V(true));
    capture.emplace("comparison_completed", V(false));
    capture.emplace("kind", V(std::string(kind_name(p.kind))));
    capture.emplace("layer", p.layer ? json::number(uint64_t(*p.layer)) : V());
    capture.emplace("stage", p.kind == CheckKind::stage ? V(p.stage) : V());
    const auto descriptor = std::format("actual-{}.json", index);
    save_descriptor(output_ / descriptor, V(std::move(capture)));
    row.emplace("actual_descriptor", V(descriptor));
    auto status = Status::unverified;
    if (!contract) {
        status = Status::failed;
        row.emplace("reason", V(std::string("native_contract_differs")));
    } else if (!references_[index]) {
        row.emplace("reason", V(std::string("missing_reference")));
    } else {
        std::vector<float> values(references_[index]->size());
        if (actual.dtype == DType::u8) {
            for (size_t i = 0; i < values.size(); ++i) {
                values[i] = float(std::to_integer<int8_t>(actual.bytes[i]));
            }
        } else {
            auto decoded = cpu::decode(actual.dtype, actual.bytes, values);
            if (!decoded) {
                fail_owned(std::move(decoded).error());
            }
        }
        std::vector<std::string_view> axes;
        for (const auto& axis : actual.axes) {
            axes.emplace_back(axis);
        }
        const auto result =
            take(validation::compare({values, actual.shape, axes}, {*references_[index], p.shape, axes}, p.policy));
        status = result.status;
        row["metrics"] = metrics(result);
        if (p.kind == CheckKind::logits) {
            const auto diagnostic = vocabulary(values, *references_[index], p.policy);
            if (diagnostic) {
                row.emplace("vocabulary", *diagnostic);
            } else {
                row.emplace("vocabulary_error", V(diagnostic.error().message));
                if (status == Status::passed) {
                    status = Status::unverified;
                }
            }
        }
    }
    row.emplace("status", V(std::string(status_name(status))));
    if (status == Status::failed && !first_failure_) {
        first_failure_ = p.id;
    }
    statuses_[index] = status;
    rows_[index] = V(std::move(row));
}
void ComparisonRun::verify_reference_post() const {
    for (size_t i = 0; i < references_.size(); ++i) {
        if (references_[i]) {
            require(take(validation::load_reference(fixture_.checkpoints[i])).has_value(),
                    ErrorCode::io,
                    "Reference disappeared after execution");
        }
    }
}
validation::Status ComparisonRun::status() const noexcept {
    if (std::ranges::find(statuses_, Status::failed) != statuses_.end()) {
        return Status::failed;
    }
    return std::ranges::all_of(statuses_, [](auto value) { return value == Status::passed; }) ? Status::passed
                                                                                              : Status::unverified;
}
json::Value ComparisonRun::summary() const {
    V::Array rows;
    uint64_t observed = 0, passed = 0, failed = 0;
    for (size_t i = 0; i < rows_.size(); ++i) {
        if (std::holds_alternative<std::nullptr_t>(rows_[i].data)) {
            rows.emplace_back(
                V::Object{{"id", V(fixture_.checkpoints[i].id)},
                          {"status", V(std::string("unverified"))},
                          {"reason", V(std::string(references_[i] ? "not_observed" : "missing_reference"))}});
        } else {
            ++observed;
            rows.push_back(rows_[i]);
        }
        passed += statuses_[i] == Status::passed;
        failed += statuses_[i] == Status::failed;
    }
    return V(V::Object{{"status", V(std::string(status_name(status())))},
                       {"chunk_ends", shape_json(fixture_.chunks)},
                       {"required_checkpoints", json::number(uint64_t(rows_.size()))},
                       {"observed_checkpoints", json::number(observed)},
                       {"passed_checkpoints", json::number(passed)},
                       {"failed_checkpoints", json::number(failed)},
                       {"unverified_checkpoints", json::number(uint64_t(rows_.size()) - passed - failed)},
                       {"actual_captured_bytes", json::number(captured_bytes_)},
                       {"first_observed_failure", first_failure_ ? V(*first_failure_) : V()},
                       {"checks", V(std::move(rows))}});
}
} // namespace engine::cli_compare
