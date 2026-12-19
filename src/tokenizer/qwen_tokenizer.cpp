/** @file
 * @brief 固定Qwen4行为表、特殊标记、ByteLevel按秩BPE与单轮模板的自有实现。
 */
#include <algorithm>
#include <array>
#include <map>
#include <optional>
#include <queue>
#include <set>
#include <unordered_map>

#include "kernstride/qwen_tokenizer.hpp"
#include "kernstride/text_decoder.hpp"
#include "qwen_unicode.hpp"

#include "qwen_mlx_vocab.hpp"
namespace engine {
namespace {
    constexpr size_t text_budget = 16 * 1024 * 1024; ///< 总输入字节预算。
    constexpr size_t no_node = SIZE_MAX;             ///< 符号链哨兵。
    constexpr std::string_view user_prefix = "<|im_start|>user\n";
    constexpr std::string_view qwen4_suffix = "<|im_end|>\n<|im_start|>assistant\n<think></think>";
    /** @brief 提取结果。 @tparam T 类型。 @param r 结果。 @return 值。 */
    template <class T>
    T take(Result<T> r) {
        if (!r) {
            fail_owned(std::move(r).error());
        }
        return std::move(*r);
    }
    // A single word can contain a million bytes. Poll across work phases
    // without changing the pre-tokenization or BPE merge boundaries.
    struct Poll {
        const std::function<void()>& probe;
        size_t remaining = 4096;
        void step() {
            if (--remaining == 0) {
                remaining = 4096;
                if (probe) probe();
            }
        }
    };
    /** @brief 标量与原始字节范围。 */
    struct Rune {
        uint32_t cp;   ///< Unicode标量。
        size_t first;  ///< 原始UTF-8半开字节区间的起点。
        size_t last;   ///< 原始UTF-8半开字节区间的终点。
        uint8_t flags; ///< 固定参考分类及模板空白标志。
    };
    void validate_text(std::string_view text, Poll& poll) {
        require(text.size() <= text_budget, ErrorCode::resource_limit, "Qwen text exceeds16MiB");
        // Validate complete UTF-8 scalars before runes() indexes continuation bytes.
        for (size_t first = 0; first < text.size();) {
            if (poll.probe && text.size() > 65536) poll.probe();
            size_t end = std::min(text.size(), first + 65536);
            if (end < text.size()) {
                const auto limit = end - 3;
                while (end > limit && (uint8_t(text[end]) & 0xc0) == 0x80) --end;
            }
            require(end > first && json::valid_utf8(text.substr(first, end - first)),
                    ErrorCode::invalid_argument, "Invalid Qwen UTF-8 input");
            first = end;
        }
    }
    /** @brief 验证并解析全部UTF-8。 @param text 原始文本。 @return 标量。 */
    std::vector<Rune> runes(std::string_view text, Poll& poll) {
        validate_text(text, poll);
        std::vector<Rune> out;
        for (size_t i = 0; i < text.size();) {
            poll.step();
            const size_t first = i;
            const auto head = uint8_t(text[i++]);
            uint32_t cp = head;
            size_t count = 1;
            if (head >= 0xf0) {
                cp = head & 7;
                count = 4;
            } else if (head >= 0xe0) {
                cp = head & 15;
                count = 3;
            } else if (head >= 0xc0) {
                cp = head & 31;
                count = 2;
            }
            for (size_t j = 1; j < count; ++j) {
                cp = (cp << 6) | (uint8_t(text[i++]) & 63);
            }
            out.push_back({cp, first, i, qwen_unicode::properties(cp)});
        }
        return out;
    }
    /** @brief CR/LF判断。 @param cp 码点。 @return 是否换行。 */
    bool newline(uint32_t cp) {
        return cp == 10 || cp == 13;
    }
    /** @brief 根据有序正则分支求片段末端。 @param rs 标量。 @param i 起点。 @return 非空片段末端。 */
    size_t word_end(const std::vector<Rune>& rs, size_t i, Poll& poll) {
        const size_t end = rs.size();
        const auto cp = rs[i].cp;
        if (cp == '\'' && i + 1 < end) {
            const auto a = qwen_unicode::contraction_lower(rs[i + 1].cp);
            if (a == 's' || a == 't' || a == 'm' || a == 'd') {
                return i + 2;
            }
            if (i + 2 < end) {
                const auto b = qwen_unicode::contraction_lower(rs[i + 2].cp);
                if ((a == 'r' && b == 'e') || (a == 'v' && b == 'e') || (a == 'l' && b == 'l')) {
                    return i + 3;
                }
            }
        }
        size_t first = i;
        if (!newline(cp) && !(rs[i].flags & 5)) {
            ++first; // 可选非L/N前缀，不排除组合标记。
        }
        size_t j = first;
        while (j < end && (rs[j].flags & 3)) {
            poll.step();
            ++j;
        }
        if (j > first) {
            return j;
        }
        if (first != i && (rs[i].flags & 3)) {
            j = i + 1;
            while (j < end && (rs[j].flags & 3)) {
                poll.step();
                ++j;
            }
            return j;
        }
        if (rs[i].flags & 4) {
            return i + 1;
        }
        first = i + size_t(cp == ' ');
        j = first;
        while (j < end && !(rs[j].flags & 15) && (rs[j].flags & 16)) {
            poll.step();
            ++j;
        }
        if (j > first) {
            while (j < end && newline(rs[j].cp)) {
                poll.step();
                ++j;
            }
            return j;
        }
        j = i;
        size_t last_newline = i;
        while (j < end && (rs[j].flags & 8)) {
            if (newline(rs[j].cp)) {
                last_newline = j + 1;
            }
            poll.step();
            ++j;
        }
        if (last_newline > i) {
            return last_newline;
        }
        if (j > i) {
            return j < end && j - i > 1 ? j - 1 : j;
        }
        return i + 1;
    }
    /** @brief 固定预分词，保留原始字节。 @param text 文本。 @return 借用片段。 */
    std::vector<std::string_view> split(std::string_view text, Poll& poll) {
        const auto rs = runes(text, poll);
        std::vector<std::string_view> out;
        for (size_t i = 0; i < rs.size();) {
            poll.step();
            const auto end = word_end(rs, i, poll);
            out.push_back(text.substr(rs[i].first, rs[end - 1].last - rs[i].first));
            i = end;
        }
        return out;
    }
} // namespace
/** @brief 不可变字节词表、BPE合并和特殊标记字节树。 */
struct QwenTokenizer::Impl {
    /** @brief 标记扫描节点。 */
    struct Trie {
        std::map<uint8_t, size_t> next; ///< 按原始字节索引的后继。
        std::optional<uint32_t> id;     ///< 完整特殊标记的词元ID。
    };
    std::array<uint32_t, 256> byte_ids{};                 ///< 全字节字母表。
    std::vector<std::string> byte_pieces;                 ///< 保持原始字节词表的存储地址。
    std::unordered_map<std::string_view, uint32_t> ranks; ///< Qwen4 字节片段的词表秩。
    std::vector<Trie> trie{1};                            ///< 显式启用时匹配控制标记。
    // Decoding can emit control pieces even when ordinary BPE cannot.
    std::set<std::string, std::less<>> display, after_replacement;
    std::array<std::vector<size_t>, 256> ending_lengths;
    size_t longest = 1;
    void index_output() {
        auto index = [&](std::string_view piece) {
            if (piece.size() <= 1) return;
            longest = std::max(longest, piece.size());
            auto& lengths = ending_lengths[uint8_t(piece.back())];
            if (std::ranges::find(lengths, piece.size()) == lengths.end()) lengths.push_back(piece.size());
        };
        for (std::string_view piece : byte_pieces) {
            index(piece);
            if (json::valid_utf8(piece)) continue;
            // Leading continuation bytes can complete an earlier scalar.
            // Keep them for valid joins, or charge a shared replacement to
            // the first token of an invalid maximal subpart (at most 3 bytes).
            for (size_t n = 0;; ++n) {
                IncrementalUtf8 decoder;
                auto body = take(decoder.push(piece.substr(n)));
                auto pending = piece.substr(piece.size() - decoder.pending_bytes());
                auto add = [&](const std::string& rendered) {
                    display.emplace(std::string(piece.substr(0, n)) + rendered);
                    if (n && n <= 2 && !rendered.empty()) after_replacement.emplace(rendered);
                };
                if (!pending.empty()) add(body + std::string(pending));
                add(body + take(decoder.finish()));
                if (n == 3 || n == piece.size() || (uint8_t(piece[n]) & 0xc0) != 0x80) break;
            }
        }
        for (const auto& piece : display) index(piece);
        for (const auto& piece : after_replacement) index(piece);
        for (auto& lengths : ending_lengths) std::ranges::sort(lengths);
    }
    /** @brief 对一个普通片段合并。 @param word 原始字节。 @param out 输出追加位置。 */
    void bpe(std::string_view word, std::vector<uint32_t>& out, Poll& poll) const {
        require(word.size() <= 1024 * 1024, ErrorCode::resource_limit, "Qwen BPE piece exceeds1MiB");
        if (word.empty()) {
            return;
        }
        if (const auto it = ranks.find(word); it != ranks.end()) {
            out.push_back(it->second);
            return;
        }
        /** @brief 单次调用的符号节点。 */
        struct Node {
            uint32_t id, version = 0; ///< 当前符号及使旧候选失效的版本。
            size_t prev, next;        ///< 存活符号的前后索引。
            bool alive = true;        ///< 是否尚未被相邻合并消费。
        };
        /** @brief 有版本的候选，较小秩与左位置优先。 */
        struct Candidate {
            uint32_t rank, id, lv, rv; ///< 规则秩、输出ID及两端版本快照。
            size_t left, right;        ///< 原始左位置及相邻右节点。
        };
        const auto later = [](const Candidate& a, const Candidate& b) {
            return a.rank != b.rank ? a.rank > b.rank : a.left > b.left;
        };
        std::vector<Node> nodes;
        nodes.reserve(word.size());
        for (size_t i = 0; i < word.size(); ++i) {
            poll.step();
            nodes.push_back(
                {byte_ids[uint8_t(word[i])], 0, i ? i - 1 : no_node, i + 1 < word.size() ? i + 1 : no_node, true});
        }
        std::priority_queue<Candidate, std::vector<Candidate>, decltype(later)> pending(later);
        const auto push = [&](size_t left) {
            if (left == no_node || !nodes[left].alive || nodes[left].next == no_node) {
                return;
            }
            const size_t right = nodes[left].next;
            const auto end = nodes[right].next == no_node ? word.size() : nodes[right].next;
            if (const auto it = ranks.find(word.substr(left, end - left)); it != ranks.end()) {
                pending.push({it->second, it->second, nodes[left].version, nodes[right].version, left, right});
            }
        };
        for (size_t i = 0; i + 1 < nodes.size(); ++i) {
            poll.step();
            push(i);
        }
        while (!pending.empty()) {
            poll.step();
            const auto best = pending.top();
            pending.pop();
            auto& a = nodes[best.left];
            auto& b = nodes[best.right];
            if (!a.alive || !b.alive || a.next != best.right || a.version != best.lv || b.version != best.rv) {
                continue;
            }
            a.id = best.id;
            ++a.version;
            a.next = b.next;
            b.alive = false;
            ++b.version;
            if (a.next != no_node) {
                nodes[a.next].prev = best.left;
            }
            push(a.prev);
            push(best.left);
        }
        for (const auto& n : nodes) {
            poll.step();
            if (n.alive) {
                out.push_back(n.id);
            }
        }
    }
    /** @brief 普通文本切分并合并。 @param text UTF-8普通段。 @param out 追加IDs。 */
    void plain(std::string_view text, std::vector<uint32_t>& out, Poll& poll) const {
        for (auto word : split(text, poll)) {
            poll.step();
            bpe(word, out, poll);
        }
    }
};
QwenTokenizer::QwenTokenizer(std::shared_ptr<const Impl> impl) : impl_(std::move(impl)) {
}
Result<QwenTokenizer> QwenTokenizer::load_qwen3_vl(const std::filesystem::path& processor) {
    return attempt([&] {
        auto vocab = take(read_json_file(processor / "vocab.json"));
        auto impl = std::make_shared<Impl>();
        require(vocab.object().size() == 151643, ErrorCode::unsupported, "Expected Qwen3-VL byte vocabulary");
        impl->byte_pieces.resize(vocab.object().size());
        for (auto& [token, value] : vocab.object()) {
            auto id = value.u64();
            require(id < impl->byte_pieces.size() && impl->byte_pieces[id].empty() && !token.empty(),
                    ErrorCode::invalid_format,
                    "Invalid Qwen3-VL vocabulary");
            auto& piece = impl->byte_pieces[id];
            piece = take(decode_bytelevel_piece(token));
            require(impl->ranks.emplace(piece, id).second, ErrorCode::invalid_format, "Duplicate BPE piece");
        }
        for (unsigned i = 0; i < 256; ++i) {
            auto it = impl->ranks.find(std::string(1, char(i)));
            require(it != impl->ranks.end(), ErrorCode::invalid_format, "Incomplete BPE alphabet");
            impl->byte_ids[i] = it->second;
        }
        impl->index_output();
        return QwenTokenizer(impl);
    });
}
Result<QwenTokenizer> QwenTokenizer::load(const std::filesystem::path& input) {
    auto resolved = resolve_model_directory(input);
    if (!resolved) {
        return std::unexpected(std::move(resolved).error());
    }
    const auto& path = *resolved;
    std::error_code ec;
    if (std::filesystem::is_directory(path, ec)) {
        auto tables = detail::read_qwen_directory_vocab(path);
        if (!tables) {
            return std::unexpected(std::move(tables).error());
        }
        return from_metadata(*tables);
    }
    auto file = read_gguf(path);
    if (!file) {
        return std::unexpected(std::move(file).error());
    }
    return from_metadata(file->metadata);
}
Result<QwenTokenizer> QwenTokenizer::from_metadata(const json::Value& metadata) {
    return attempt([&] {
        auto decoder = take(QwenPieceDecoder::from_metadata(metadata)); // 同时验证全部词表、类型和固定EOG/PAD。
        for (auto key :
             {"tokenizer.ggml.add_bos_token", "tokenizer.ggml.add_eos_token", "tokenizer.ggml.add_space_prefix"}) {
            if (const auto* value = metadata.find(key)) {
                require(!value->boolean(), ErrorCode::unsupported, "Unsupported Qwen input insertion policy");
            }
        }
        const auto& tokens = metadata.at("tokenizer.ggml.tokens").array();
        const auto& types = metadata.at("tokenizer.ggml.token_type").array();
        auto impl = std::make_shared<Impl>();
        impl->byte_pieces.resize(tokens.size());
        impl->ranks.reserve(248044);
        std::vector<std::string_view> special;
        for (uint32_t id = 0; id < tokens.size(); ++id) {
            const auto& text = tokens[id].string();
            const auto type = types[id].u64();
            if (type == 1) {
                auto& piece = impl->byte_pieces[id];
                piece = std::move(decoder.pieces_[id].bytes);
                if (piece.size() == 1) {
                    impl->byte_ids[static_cast<uint8_t>(piece.front())] = id;
                }
                impl->ranks.emplace(piece, id);
            }
            if (type != 3) {
                continue;
            }
            special.push_back(text);
            // The worker counts an end token but never emits its literal bytes.
            if (!std::ranges::contains(decoder.model_end_tokens(), id)) {
                impl->byte_pieces[id] = text;
                impl->display.emplace(text);
            }
            size_t node = 0;
            for (uint8_t byte : text) {
                auto it = impl->trie[node].next.find(byte);
                if (it == impl->trie[node].next.end()) {
                    const size_t next = impl->trie.size();
                    impl->trie[node].next.emplace(byte, next);
                    impl->trie.emplace_back();
                    node = next;
                } else {
                    node = it->second;
                }
            }
            impl->trie[node].id = id;
        }
        // 固定产物标记不相互覆盖，故最长字节匹配与参考的长度优先分区等价。
        for (size_t i = 0; i < special.size(); ++i) {
            for (size_t j = 0; j < special.size(); ++j) {
                if (i != j) {
                    require(special[i].find(special[j]) == std::string_view::npos,
                            ErrorCode::unsupported,
                            "Overlapping Qwen special labels");
                }
                for (size_t n = 1; n < std::min(special[i].size(), special[j].size()); ++n) {
                    require(special[i].substr(special[i].size() - n) != special[j].substr(0, n),
                            ErrorCode::unsupported,
                            "Overlapping Qwen special suffix/prefix");
                }
            }
        }
        impl->index_output();
        return QwenTokenizer(std::move(impl));
    });
}
void QwenTokenizer::MinimumTokens::push(const QwenTokenizer& tokenizer, std::string_view bytes) {
    const auto& vocab = *tokenizer.impl_;
    const auto window = vocab.longest + 3; // Keep a possible preceding U+FFFD.
    for (char byte : bytes) {
        suffix_ += byte;
        // Every byte has a token. Try all longer pieces ending here, even
        // across transport boundaries, without imposing canonical BPE merges.
        size_t best = costs_.back() + 1;
        for (auto length : vocab.ending_lengths[uint8_t(byte)]) {
            if (length > suffix_.size()) break;
            const auto start = suffix_.size() - length;
            if (costs_[start] + 1 >= best) continue;
            const auto piece = std::string_view(suffix_).substr(start);
            if (vocab.ranks.contains(piece) || vocab.display.contains(piece) ||
                (std::string_view(suffix_).substr(0, start).ends_with("\xef\xbf\xbd") &&
                 vocab.after_replacement.contains(piece))) {
                best = costs_[start] + 1;
            }
        }
        costs_.push_back(best);
        const auto end = suffix_.size();
        // Amortize compaction while retaining every possible unfinished piece.
        if (end >= 2 * window) {
            suffix_.erase(0, window);
            costs_.erase(costs_.begin(), costs_.begin() + window);
        }
    }
}

Result<std::vector<uint32_t>> QwenTokenizer::encode(std::string_view text, bool recognize_control) const {
    return encode_interruptibly(text, recognize_control, {});
}

Result<std::vector<uint32_t>> QwenTokenizer::encode_interruptibly(
    std::string_view text, bool recognize_control, const std::function<void()>& probe) const {
    Poll poll{probe};
    return attempt([&] {
        require(bool(impl_), ErrorCode::invalid_argument, "Moved Qwen tokenizer");
        validate_text(text, poll);
        std::vector<uint32_t> out;
        size_t pending = 0, i = 0;
        while (recognize_control && i < text.size()) {
            poll.step();
            size_t node = 0, j = i, last = i;
            std::optional<uint32_t> id;
            while (j < text.size()) {
                const auto it = impl_->trie[node].next.find(uint8_t(text[j]));
                if (it == impl_->trie[node].next.end()) {
                    break;
                }
                node = it->second;
                ++j;
                const auto& n = impl_->trie[node];
                if (n.id) {
                    id = n.id;
                    last = j;
                }
            }
            if (id) {
                impl_->plain(text.substr(pending, i - pending), out, poll);
                out.push_back(*id);
                i = last;
                pending = i;
            } else {
                ++i;
            }
        }
        impl_->plain(text.substr(pending), out, poll);
        return out;
    });
}
Result<std::vector<std::string>> QwenTokenizer::pretokenize(std::string_view text) const {
    return attempt([&] {
        require(bool(impl_), ErrorCode::invalid_argument, "Moved Qwen tokenizer");
        std::vector<std::string> out;
        const std::function<void()> probe;
        Poll poll{probe};
        for (auto s : split(text, poll)) {
            out.emplace_back(s);
        }
        return out;
    });
}
Result<std::string> QwenTokenizer::user_prompt(std::string_view content) const {
    return attempt([&] {
        require(bool(impl_), ErrorCode::invalid_argument, "Moved Qwen tokenizer");
        require(json::valid_utf8(content), ErrorCode::invalid_argument, "Invalid Qwen4 user text");
        require(content.size() <= text_budget - user_prefix.size() - qwen4_suffix.size(),
                ErrorCode::resource_limit,
                "Qwen rendered prompt exceeds16MiB");
        return std::string(user_prefix) + std::string(content) + std::string(qwen4_suffix);
    });
}
Result<std::vector<uint32_t>> QwenTokenizer::encode_user_prompt(std::string_view content) const {
    return attempt([&] {
        require(bool(impl_), ErrorCode::invalid_argument, "Moved Qwen tokenizer");
        require(content.size() <= text_budget - user_prefix.size() - qwen4_suffix.size(),
                ErrorCode::resource_limit,
                "Qwen rendered prompt exceeds16MiB");
        auto ids = take(encode(user_prefix, true));
        const auto body = take(encode(content));
        const auto end = take(encode(qwen4_suffix, true));
        ids.insert(ids.end(), body.begin(), body.end());
        ids.insert(ids.end(), end.begin(), end.end());
        return ids;
    });
}
} // namespace engine
