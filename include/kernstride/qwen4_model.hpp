/** @file
 * @brief Qwen4-35B-A3B Safetensors 与 GGUF 文本模型的原生 CPU 会话。
 */
#pragma once

#include <array>
#include <filesystem>
#include <functional>
#include <memory>
#include "kernstride/generation_selected.hpp"
#include "kernstride/projection.hpp"

namespace engine {

struct Model;

enum class Qwen4KvFormat { bf16, int8 };

constexpr std::string_view qwen4_kv_format_name(Qwen4KvFormat format) noexcept {
    return format == Qwen4KvFormat::int8 ? "int8" : "bf16";
}

struct Qwen4MtpStats {
    uint64_t proposed = 0;
    uint64_t accepted = 0;
    uint64_t verification_batches = 0;
    uint64_t verified_tokens = 0;
    uint32_t max_draft_depth = 0;
    uint64_t lookup_verified = 0, lookup_accepted = 0;
};

/** @brief Qwen4 投影后端可在一次权重遍历中计算草稿与主模型词表。 */
class Qwen4ProjectionBackend : public ProjectionBackend {
public:
    virtual Result<std::array<std::vector<float>, 2>>
    project_pair(const Tensor& weight, std::span<const float> first, std::span<const float> second) = 0;
};

struct Qwen4GraphStep {
    std::vector<float> logits;
    uint32_t selected = 0;
    std::optional<uint32_t> draft;
};

struct Qwen4Verification {
    Qwen4GraphStep first;
    std::optional<Qwen4GraphStep> second;
    uint64_t next_position = 0;
};

struct Qwen4VerificationBatch {
    // Both row counts include the anchor. Depth excludes it and ignores sibling breadth.
    std::vector<Qwen4GraphStep> steps;
    uint64_t next_position = 0;
    uint32_t physical_rows = 0, valid_rows = 0, draft_depth = 0;
};

struct Qwen4DeviceDraftBatch {
    Qwen4VerificationBatch verification;
    uint32_t proposed = 0;
    uint32_t lookup_rows = 0, lookup_agreements = 0;
};

// Positions are measured in the rendered token stream. Features are row-major [h*w,2048].
struct Qwen4VisualSpan {
    uint32_t start, h, w;
    std::vector<float> features;
    std::string digest{}; ///< 已消费的视觉行使用完整特征摘要。
};
struct Qwen4GraphInput {
    std::span<const float> embedding, ngram;
};

struct Qwen4PrefillNgrams {
    /// 128 packed codes, four BF16 scales and four BF16 biases.
    static constexpr uint32_t row_bytes(uint32_t bits) { return 16 * bits + 16; }
    std::span<const std::byte> rows;
    std::span<const uint32_t> indices;
    float scale = 1.f;
    uint32_t bits = 0;
    std::span<const uint32_t> token_ids{};
    std::array<uint32_t, 2> history{};
};

/** @brief Contiguous leading and trailing token bands used by DFlash2 and MTP. */
enum class Qwen4DraftVocabulary : uint32_t { full, multilingual, narrow };

struct Qwen4LookupChain {
    static constexpr uint32_t capacity = 15;
    std::array<uint32_t, capacity> tokens{};
    uint32_t count = 0;
    std::array<float, 4 * capacity> rates{};
};
static_assert(sizeof(Qwen4LookupChain) == 304);

struct Qwen4DraftVocabularyBands {
    static constexpr uint32_t trailing = 248000;
    static constexpr uint32_t narrow = 95744;
    static constexpr uint32_t multilingual = 148288;

    static constexpr uint32_t leading(Qwen4DraftVocabulary mode) {
        return mode == Qwen4DraftVocabulary::narrow ? narrow
            : mode == Qwen4DraftVocabulary::multilingual ? multilingual : trailing;
    }
};

/** @brief Device execution state at a committed text boundary. No weights, staging or draft candidates. */
struct Qwen4StateBlock {
    std::string name;
    std::vector<std::byte> data;
};
using Qwen4State = std::vector<Qwen4StateBlock>;
/** @brief The byte span is borrowed only for the synchronous diagnostic callback. */
using Qwen4TraceSink = std::function<void(std::string_view, std::span<const std::byte>)>;

/** @brief Device-side text forward. The host supplies the two sparse lookup results. */
class Qwen4GraphBackend {
public:
    static constexpr uint32_t short_prefix_width = 8;
    static constexpr uint32_t batch_prefix_width = 128;
    static constexpr uint32_t mma_prefix_width = 512;
    static constexpr uint32_t prefill_chunk_width = 2048;
    static constexpr uint32_t max_draft_depth = 8;
    static constexpr uint32_t max_tree_rows = Qwen4LookupChain::capacity + 1;
    static constexpr uint32_t dflash2_proposal_count = 7, dflash2_mask_token = 248077;

    virtual ~Qwen4GraphBackend() = default;
    virtual Result<void> bind(const Model& model, uint64_t capacity, bool mtp) = 0;
    virtual Result<Qwen4GraphStep> consume(uint32_t position, std::span<const float> embedding,
                                           std::span<const float> ngram, bool select, bool capture) = 0;
    virtual Result<void> visual_positions(std::span<const Qwen4VisualSpan>) {
        return unexpected_error(ErrorCode::unsupported, "Three-axis positions unavailable");
    }
    virtual bool supports_token_input() const { return false; }
    virtual Result<Qwen4GraphStep> consume_token(uint32_t, uint32_t, std::array<uint32_t, 2>, bool, bool) {
        return unexpected_error(ErrorCode::unsupported, "Qwen4 device token input");
    }
    virtual uint32_t prefix_width() const noexcept { return 0; }
    virtual bool supports_device_prefill() const { return false; }
    virtual uint32_t prefill_ngram_bits(uint32_t) const { return 0; }
    virtual Result<void> prefix_wide(uint32_t, std::span<const Qwen4GraphInput>) {
        return unexpected_error(ErrorCode::unsupported, "Qwen4 batched prefill");
    }
    virtual Result<void> prefix_wide(uint32_t position, std::span<const Qwen4GraphInput> inputs,
                                    Qwen4PrefillNgrams ngrams) {
        if (!ngrams.rows.empty()) {
            return unexpected_error(ErrorCode::unsupported, "Qwen4 packed N-gram prefill");
        }
        return prefix_wide(position, inputs);
    }
    virtual bool supports_prefill_tail(uint32_t, uint32_t) const { return false; }
    virtual Result<Qwen4GraphStep> prefill_tail(uint32_t, std::span<const Qwen4GraphInput>,
                                               Qwen4PrefillNgrams, bool) {
        return unexpected_error(ErrorCode::unsupported, "Qwen4 prefill tail");
    }
    virtual bool supports_verification() const noexcept { return false; }
    virtual bool parallel_draft() const noexcept { return false; }
    virtual uint32_t parallel_draft_depth_limit() const noexcept { return dflash2_proposal_count; }
    virtual Result<std::array<uint32_t, dflash2_proposal_count>>
    propose_block(uint32_t, uint32_t, std::span<const float>, std::span<const float>, Qwen4DraftVocabulary) {
        return unexpected_error(ErrorCode::unsupported, "Qwen4 parallel draft proposal");
    }
    virtual bool supports_device_draft_window() const noexcept { return false; }
    virtual Result<Qwen4DeviceDraftBatch>
    verify_device_draft_window(uint32_t, uint32_t, uint32_t, std::array<uint32_t, 2>,
                               std::span<const uint32_t>, Qwen4DraftVocabulary, const Qwen4LookupChain&, uint32_t) {
        return unexpected_error(ErrorCode::unsupported, "Qwen4 device draft verification");
    }
    /** @brief Advance the draft state for the current input, followed by verification of that same input. */
    virtual Result<uint32_t> propose(uint32_t, std::span<const float>) {
        return unexpected_error(ErrorCode::unsupported, "Qwen4 graph draft proposal");
    }
    /** @brief Return the second selection only when its proposed input was committed. */
    virtual Result<Qwen4Verification> verify(uint32_t, std::array<Qwen4GraphInput, 2>, uint32_t, bool, bool) {
        return unexpected_error(ErrorCode::unsupported, "Qwen4 graph two-position verification");
    }
    virtual bool supports_adaptive_verification() const noexcept { return false; }
    virtual Result<uint32_t> propose_continuation(uint32_t, std::span<const float>) {
        return unexpected_error(ErrorCode::unsupported, "Qwen4 graph draft continuation");
    }
    virtual Result<Qwen4VerificationBatch> verify_window(uint32_t, std::span<const Qwen4GraphInput>,
                                                          std::span<const uint32_t>) {
        return unexpected_error(ErrorCode::unsupported, "Qwen4 graph verification window");
    }
    virtual Result<void> trace_state(uint32_t, bool, const Qwen4TraceSink&) {
        return unexpected_error(ErrorCode::unsupported, "Qwen4 trace backend");
    }
    virtual Result<Qwen4State> checkpoint(uint32_t, uint64_t) {
        return unexpected_error(ErrorCode::unsupported, "Qwen4 checkpoint backend");
    }
    virtual Result<void> restore(uint32_t, std::span<const Qwen4StateBlock>) {
        return unexpected_error(ErrorCode::unsupported, "Qwen4 restore backend");
    }
    virtual Result<void> reset() = 0;
};

/** @brief 单序列文本会话，拥有只读权重映射、GDN、QSA 与 N-gram 历史。 */
class Qwen4Session {
    struct Impl;
    std::unique_ptr<Impl> impl_;
    explicit Qwen4Session(std::unique_ptr<Impl> impl);

    Result<uint64_t> consume_prompt_rows(std::span<const uint32_t> tokens, Qwen4GraphStep* last, bool capture);

public:
    ~Qwen4Session();
    Qwen4Session(Qwen4Session&&) noexcept;
    Qwen4Session& operator=(Qwen4Session&&) noexcept;

    /** @brief 校验本地官方快照或文本 GGUF 并创建空会话。 */
    static Result<Qwen4Session>
    create(const std::filesystem::path& path, uint64_t capacity, std::unique_ptr<Qwen4ProjectionBackend> backend = {},
           bool mtp = false, std::unique_ptr<Qwen4GraphBackend> graph = {});

    /** @brief 消费一个词元。前缀调用可跳过输出头，位置仍然推进。 */
    Result<GenerationStep> consume(uint32_t token, bool logits);
    Result<SelectedGenerationStep> consume_selected(uint32_t token, bool select);
    /** @brief 连续消费无需选词的前缀，复用批量矩阵投影。 */
    Result<uint64_t> consume_prefix(std::span<const uint32_t> tokens);
    Result<Qwen4GraphStep> consume_prefill_tail(std::span<const uint32_t> tokens, bool capture);
    bool supports_prefill_tail(size_t rows) const;
    uint64_t prefill_position() const noexcept;
    /** @brief Export the current selection or the first row of the just accepted trace pair. */
    Result<void> trace_state(uint64_t cursor, const Qwen4TraceSink& sink);

    [[nodiscard]]
    [[nodiscard]]
    uint32_t prefix_span_limit() const noexcept;
    /** @brief Verify the current token and at most one draft, committing only matching continuations. */
    Result<Qwen4Verification> verify_next(uint32_t token, std::span<const uint32_t> eog, bool capture);
    /** @brief Choose a speculative depth and commit the matching prefix in one window. */
    Result<Qwen4VerificationBatch> verify_adaptive(uint32_t token, std::span<const uint32_t> eog,
                                                   uint64_t max_steps, bool capture = false, uint32_t tree_rows = 8,
                                                   bool learn_lookup = false);
    [[nodiscard]]
    bool supports_verification() const noexcept;
    [[nodiscard]]
    bool uses_metal_graph() const noexcept;
    [[nodiscard]]
    bool uses_affine_weights() const noexcept;

    /** @brief 绑定完整视觉位置计划。已提交段不得替换，恢复过的段可省略特征。 */
    Result<void> set_visual_inputs(std::vector<Qwen4VisualSpan> spans);
    /** @brief 导出设备状态和已消费视觉段。调用方须同时保存完整的已消费词元。 */
    Result<Qwen4State> checkpoint(uint64_t byte_limit = UINT64_MAX);
    /** @brief 只接收已验证且与本会话模型、布局、容量和给定历史匹配的可信快照。 */
    Result<void> restore(std::span<const uint32_t> history, const Qwen4State& blocks);
    /** @brief 清空上下文。保留只读权重，允许从计算失败中重新开始。 */
    Result<void> reset();
    /** @brief 返回当前会话的 MTP 草稿验证计数。 */
    Qwen4MtpStats mtp_stats() const noexcept;
};

} // namespace engine
