/** @file @brief Qwen4 residual mixing, recurrent state, PLE and sparse attention. */

inline float qwen4_reduce16(float x) {
    const float lo = x + simd_shuffle_down(x, 8);
    const float hi = simd_shuffle_down(lo, 4);
    const float v = lo + hi;
    return (simd_broadcast(v, 0) + simd_broadcast(v, 1)) + (simd_broadcast(v, 2) + simd_broadcast(v, 3));
}

kernel void qwen4_accept_draft(const device uint& selected [[buffer(0)]], const device uint& proposed [[buffer(1)]],
                               const device uint& allow [[buffer(2)]], device uint& accepted [[buffer(3)]],
                               uint i [[thread_position_in_grid]]) {
    if (i == 0) {
        accepted = allow && selected == proposed;
    }
}

inline uint qwen4_accepted_prefix(const device uint* selected, const device uint* proposals, uint width) {
    uint count = 1;
    while (count < width && selected[count - 1] == proposals[count - 1]) {
        ++count;
    }
    return count;
}

kernel void qwen4_accept_window(const device uint* selected [[buffer(0)]], const device uint* proposals [[buffer(1)]],
                                device uint& committed [[buffer(2)]], constant uint& width [[buffer(3)]],
                                uint lane [[thread_index_in_simdgroup]]) {
    if (!lane) {
        committed = qwen4_accepted_prefix(selected, proposals, width);
    }
}

kernel void qwen4_accept_chain(const device uint* selected [[buffer(0)]], const device uint* proposals [[buffer(1)]],
                               device uint& committed [[buffer(2)]], device uint& decision [[buffer(3)]],
                               constant uint& length [[buffer(4)]], uint lane [[thread_index_in_simdgroup]]) {
    if (lane) {
        return;
    }
    const uint count = qwen4_accepted_prefix(selected, proposals, length);
    committed = count;
    // A linear path always accepts the low 'count' rows of the newly written tape.
    decision = ((decision ^ 0x80000000u) & 0x80000000u) | ((1u << count) - 1);
}

kernel void
qwen4_draft_window_tokens(const device uint& anchor [[buffer(0)]], const device uint* proposals [[buffer(1)]],
                          const device uint* eog [[buffer(2)]], device uint* tokens [[buffer(3)]],
                          device uint& length [[buffer(4)]], device atomic_uint* status [[buffer(5)]],
                          constant uint2& shape [[buffer(6)]], uint lane [[thread_index_in_simdgroup]]) {
    if (lane != 0) {
        return;
    }
    tokens[0] = anchor;
    uint count = 1;
    for (; count < shape.x; ++count) {
        const uint token = proposals[count - 1];
        if (token >= shape.y) {
            tensor_graph_check(NAN, status);
            break;
        }
        if (eog[token / 32] & (1u << (token % 32))) {
            break;
        }
        tokens[count] = token;
    }
    length = count;
    for (uint row = count; row < shape.x; ++row) {
        tokens[row] = anchor;
    }
}

kernel void qwen4_draft_window_ngram(const device uint* tokens [[buffer(0)]], const device uint2& history [[buffer(1)]],
                                     device uint* rows [[buffer(2)]], constant ulong* hash [[buffer(3)]],
                                     const device uint4* tree [[buffer(4)]], constant uint& branched [[buffer(5)]],
                                     uint2 i [[thread_position_in_grid]]) {
    constexpr uint eos = 248044;
    const uint depth = branched ? tree[i.y].z : i.y;
    const uint parent = branched ? tree[i.y].y : max(i.y, 1u) - 1;
    const uint grandparent = branched ? tree[parent].y : max(i.y, 2u) - 2;
    const ulong previous = depth ? tokens[parent] : history.x;
    const ulong earlier = depth >= 2 ? tokens[grandparent] : depth ? history.x : history.y;
    const ulong bigram = (ulong(tokens[i.y]) * hash[0]) ^ (previous * hash[1]);
    const ulong code = i.x < 8 ? bigram : bigram ^ ((previous == eos ? eos : earlier) * hash[2]);
    const ulong size = hash[19 + i.x];
    const ulong remainder = code >> 63 ? (size - (0ul - code) % size) % size : code % size;
    rows[i.y * 16 + i.x] = uint(hash[3 + i.x] + remainder);
}

kernel void qwen4_accept_device_draft(const device uint* selected [[buffer(0)]],
                                      const device uint* tokens [[buffer(1)]], const device uint& length [[buffer(2)]],
                                      device uint& committed [[buffer(3)]], uint lane [[thread_index_in_simdgroup]]) {
    if (lane != 0) {
        return;
    }
    uint count = 1;
    while (count < length && selected[count - 1] == tokens[count]) {
        ++count;
    }
    committed = count;
}

template <bool Save>
inline void qwen4_gdn_recur(const device float* qk, const device float* values, const device float2* gates,
                            device float* memory, device float* output, device atomic_uint* status,
                            device uint* checkpoint, uint group, uint simd, uint lane) {
    const uint row = group * 4 + simd, head = row / 128, key_head = head / 2;
    const device float* query = qk + key_head * 128;
    const device float* key = query + 2048;
    device float* state = memory + row * 128;
    const float2 gate = gates[head];
    float decayed[8];
    float pred = 0.f;
    if (lane < 16) {
        for (uint i = 0; i < 8; ++i) {
            const uint d = lane + i * 16;
            if constexpr (Save) {
                checkpoint[row * 128 + d] = as_type<uint>(state[d]);
            }
            decayed[i] = state[d] * gate.x;
            pred = fma(decayed[i], key[d], pred);
        }
    }
    const float delta = (values[row] - qwen4_reduce16(pred)) * gate.y;
    float result = 0.f;
    if (lane < 16) {
        for (uint i = 0; i < 8; ++i) {
            const uint d = lane + i * 16;
            const float y = fma(key[d], delta, decayed[i]);
            state[d] = y;
            tensor_graph_check(y, status);
            result = fma(y, query[d], result);
        }
    }
    result = qwen4_reduce16(result);
    if (lane == 0) {
        output[row] = result * 0x1.6a09e6p-4f;
    }
}

template <typename T>
inline device T* qwen4_gdn_active(device T* banks, const device uint* active, uint head, uint elements_per_row) {
    return banks + active[head] * (4096 * elements_per_row);
}

#define QWEN4_GDN_STEP(Name, Save)                                                                                     \
    kernel void Name(const device float* qk [[buffer(0)]],                                                             \
                     const device float* values [[buffer(1)]],                                                         \
                     const device float2* gates [[buffer(2)]],                                                         \
                     device float* banks [[buffer(3)]],                                                                \
                     device float* output [[buffer(4)]],                                                               \
                     device atomic_uint* status [[buffer(5)]],                                                         \
                     device uint* checkpoint [[buffer(6)]],                                                            \
                     const device uint* active [[buffer(7)]],                                                          \
                     uint group [[threadgroup_position_in_grid]],                                                      \
                     uint simd [[simdgroup_index_in_threadgroup]],                                                     \
                     uint lane [[thread_index_in_simdgroup]]) {                                                        \
        auto memory = qwen4_gdn_active(banks, active, group / 32, 128);                                                \
        qwen4_gdn_recur<Save>(qk, values, gates, memory, output, status, checkpoint, group, simd, lane);               \
    }
QWEN4_GDN_STEP(qwen4_gdn_step, false)
QWEN4_GDN_STEP(qwen4_gdn_step_checkpoint, true)
#undef QWEN4_GDN_STEP

inline float qwen4_gdn_advance(thread float (&current)[8], const device float* query, float input, float2 gate,
                               device atomic_uint* status, uint lane) {
    const auto key = query + 2048;
    float pred = 0.f;
    if (lane < 16) {
        for (uint i = 0; i < 8; ++i) {
            const uint d = lane + i * 16;
            current[i] *= gate.x;
            pred = fma(current[i], key[d], pred);
        }
    }
    const float delta = (input - qwen4_reduce16(pred)) * gate.y;
    float result = 0.f;
    if (lane < 16) {
        for (uint i = 0; i < 8; ++i) {
            const uint d = lane + i * 16;
            const float value = fma(key[d], delta, current[i]);
            current[i] = value;
            tensor_graph_check(value, status);
            result = fma(value, query[d], result);
        }
    }
    return qwen4_reduce16(result) * 0x1.6a09e6p-4f;
}

inline void qwen4_gdn_advance_batch(const device float* qk, const device float* conv, const device float2* gates,
                                    const device float* initial, device float* memory, device float* output,
                                    device atomic_uint* status, uint tokens, uint group, uint simd, uint lane) {
    const uint row = group * 4 + simd, head = row / 128, key_head = head / 2;
    float current[8];
    if (lane < 16) {
        for (uint i = 0; i < 8; ++i) {
            current[i] = initial[row * 128 + lane + i * 16];
        }
    }
    for (uint t = 0; t < tokens; ++t) {
        const auto query = qk + t * 4096 + key_head * 128;
        const float result =
            qwen4_gdn_advance(current, query, conv[t * 8192 + 4096 + row], gates[t * 32 + head], status, lane);
        if (lane == 0 && output) {
            output[t * 4096 + row] = result;
        }
    }
    if (lane < 16) {
        for (uint i = 0; i < 8; ++i) {
            memory[row * 128 + lane + i * 16] = current[i];
        }
    }
}

kernel void
qwen4_gdn_step_batch(const device float* qk [[buffer(0)]], const device float* conv [[buffer(1)]],
                     const device float2* gates [[buffer(2)]], device float* banks [[buffer(3)]],
                     device float* output [[buffer(4)]], device atomic_uint* status [[buffer(5)]],
                     const device uint* active [[buffer(6)]], constant uint& tokens [[buffer(7)]],
                     uint group [[threadgroup_position_in_grid]], uint simd [[simdgroup_index_in_threadgroup]],
                     uint lane [[thread_index_in_simdgroup]]) {
    auto memory = qwen4_gdn_active(banks, active, group / 32, 128);
    qwen4_gdn_advance_batch(qk, conv, gates, memory, memory, output, status, tokens, group, simd, lane);
}

kernel void
qwen4_gdn_verify_window(const device float* qk [[buffer(0)]], const device float* conv [[buffer(1)]],
                        const device float2* gates [[buffer(2)]], const device float* banks [[buffer(3)]],
                        device float* tentative [[buffer(4)]], device float* output [[buffer(5)]],
                        device atomic_uint* status [[buffer(6)]], const device uint* active [[buffer(7)]],
                        constant uint& width [[buffer(8)]], uint group [[threadgroup_position_in_grid]],
                        uint simd [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    auto initial = qwen4_gdn_active(banks, active, group / 32, 128);
    qwen4_gdn_advance_batch(qk, conv, gates, initial, tentative, output, status, width, group, simd, lane);
}

kernel void
qwen4_gdn_commit_window(const device float* qk [[buffer(0)]], const device float* conv [[buffer(1)]],
                        const device float2* gates [[buffer(2)]], const device float* tentative [[buffer(3)]],
                        device float* banks [[buffer(4)]], const device uint& committed [[buffer(5)]],
                        device atomic_uint* status [[buffer(6)]], const device uint* active [[buffer(7)]],
                        constant uint& width [[buffer(8)]], uint group [[threadgroup_position_in_grid]],
                        uint simd [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    auto memory = qwen4_gdn_active(banks, active, group / 32, 128);
    if (committed != width) {
        qwen4_gdn_advance_batch(qk, conv, gates, memory, memory, nullptr, status, committed, group, simd, lane);
    } else if (lane < 16) {
        const uint row = (group * 4 + simd) * 128;
        for (uint d = lane; d < 128; d += 16) {
            memory[row + d] = tentative[row + d];
        }
    }
}

kernel void qwen4_index_select(const device float* scores [[buffer(0)]], const device uint& pos [[buffer(1)]],
                               device uint* tokens [[buffer(2)]], constant uint& implicit_dense [[buffer(3)]],
                               uint lane [[thread_index_in_threadgroup]]) {
    const uint count = (pos + 1) / 4;
    if (count <= 512) {
        if (lane == 0) {
            tokens[0] = (pos + 1) | (implicit_dense ? 0x80000000u : 0u);
        }
        if (!implicit_dense) {
            for (uint i = lane; i <= pos; i += 256) {
                tokens[i + 1] = i;
            }
        }
        return;
    }
    threadgroup float keys[1024];
    threadgroup uint ids[1024];
    threadgroup uint keep[1024];
    for (uint i = lane; i < 1024; i += 256) {
        keys[i] = i < count ? scores[i] : -INFINITY;
        ids[i] = i;
        keep[i] = 0;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    tensor_sort_scores_desc<1024, 256>(keys, ids, lane);
    for (uint i = lane; i < 512; i += 256) {
        keep[ids[i]] = 1;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane == 0) {
        uint written = 0;
        for (uint i = 0; i < count; ++i) {
            if (keep[i]) {
                for (uint j = 0; j < 4; ++j) {
                    tokens[++written] = 4 * i + j;
                }
            }
        }
        for (uint i = 4 * count; i <= pos; ++i) {
            tokens[++written] = i;
        }
        tokens[0] = written;
    }
}

kernel void
qwen4_index_select_prefill(const device float* scores [[buffer(0)]], const device uint& first [[buffer(1)]],
                           device uint* masks [[buffer(2)]], constant uint2& p [[buffer(3)]],
                           uint row [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                           uint lane [[thread_index_in_simdgroup]], uint simd [[simdgroup_index_in_threadgroup]]) {
    const uint count = (first + row + 1) / 4;
    auto mask = masks + ulong(row) * p.y;
    if (count <= 512) {
        if (tid < p.y) {
            const uint base = tid * 32, end = count + 1;
            mask[tid] = base >= end ? 0u : end - base >= 32 ? ~0u : (1u << (end - base)) - 1;
        }
        return;
    }

    // Find the 512th score by its FP32 bits. Indexer scores are nonnegative,
    // and equal scores retain the earlier block, as in Splash.
    scores += ulong(row) * p.x;
    threadgroup uint counts[8];
    threadgroup uint threshold, wanted;
    if (tid == 0) {
        threshold = 0;
        wanted = 512;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint bit = 1u << 30; bit; bit >>= 1) {
        const uint prefix = threshold | bit, mask_bits = ~(bit - 1);
        uint matches = 0;
        for (uint i = tid; i < count; i += 256) {
            matches += (as_type<uint>(scores[i]) & mask_bits) == prefix;
        }
        const uint sum = simd_sum(matches);
        if (lane == 0) {
            counts[simd] = sum;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0) {
            uint total = 0;
            for (uint s = 0; s < 8; ++s) {
                total += counts[s];
            }
            if (total >= wanted) {
                threshold = prefix;
            } else {
                wanted -= total;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (uint word = simd; word < p.y; word += 8) {
        const uint block = word * 32 + lane;
        const uint score = block < count ? as_type<uint>(scores[block]) : 0;
        uint before = 0;
        for (uint i = lane; i < word * 32 && i < count; i += 32) {
            before += as_type<uint>(scores[i]) == threshold;
        }
        before = simd_sum(before);
        const bool equal = block < count && score == threshold;
        const uint equals = uint(static_cast<simd_vote::vote_t>(simd_ballot(equal)));
        const bool take = block == count || (block < count && score > threshold) ||
                          (equal && before + popcount(equals & ((1u << lane) - 1)) < wanted);
        const uint bits = uint(static_cast<simd_vote::vote_t>(simd_ballot(take)));
        if (lane == 0) {
            mask[word] = bits;
        }
    }
}

kernel void
qwen4_index_select_tree_masks(const device float* scores [[buffer(0)]], const device uint& pos [[buffer(1)]],
                              device uint* masks [[buffer(2)]], const device uint4* tree [[buffer(3)]],
                              device uint* tail_mask [[buffer(4)]], constant uint2& p [[buffer(5)]],
                              uint row [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                              uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
    const uint current = pos + tree[row].z;
    const uint count = (current + 1) / 4;
    scores += ulong(row) * p.x;
    masks += ulong(row) * p.y;
    if (count <= 512) {
        for (uint i = tid; i < p.y; i += 256) {
            const uint end = current / 4 + 1, base = i * 32;
            masks[i] = base >= end ? 0u : end - base >= 32 ? ~0u : (1u << (end - base)) - 1;
        }
        if (!tid) {
            tail_mask[row] = tree[row].x;
        }
        return;
    }

    // Scores are nonnegative. Resolve the 512th largest FP32 key one byte
    // at a time. Reverse bins so that prefix sums count higher scores.
    threadgroup atomic_uint bins[256];
    threadgroup uint totals[8], threshold, wanted;
    uint prefix = 0, rank = 512, prefix_mask = 0;
    for (int shift = 24; shift >= 0; shift -= 8) {
        atomic_store_explicit(bins + tid, 0u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = tid; i < count; i += 256) {
            const uint key = as_type<uint>(scores[i]);
            if ((key & prefix_mask) == prefix) {
                atomic_fetch_add_explicit(bins + ((~key >> shift) & 255), 1u, memory_order_relaxed);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint n = atomic_load_explicit(bins + tid, memory_order_relaxed);
        const uint sum = simd_sum(n);
        if (!lane) {
            totals[sg] = sum;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint before = simd_sum(lane < sg ? totals[lane] : 0u) + simd_prefix_exclusive_sum(n);
        if (before < rank && rank <= before + n) {
            threshold = prefix | ((255u - tid) << shift);
            wanted = rank - before;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        prefix = threshold;
        rank = wanted;
        prefix_mask |= 255u << shift;
    }

    // Equal scores prefer earlier logical blocks. Emit one bitmap word per
    // SIMD group, including the unfinished block only if it has a token.
    for (uint word = sg; word < p.y; word += 8) {
        const uint block = 32 * word + lane;
        const uint key = block < count ? as_type<uint>(scores[block]) : 0;
        bool take = block == count && block * 4 <= current;
        take |= block < count && key > prefix;
        const bool equal = block < count && key == prefix;
        if (simd_any(equal)) {
            uint prior = 0;
            for (uint i = lane; i < word * 32; i += 32) {
                prior += as_type<uint>(scores[i]) == prefix;
            }
            const uint ordinal = simd_sum(prior) + simd_prefix_exclusive_sum(uint(equal));
            take |= equal && ordinal < rank;
        }
        const uint bits = uint(static_cast<simd_vote::vote_t>(simd_ballot(take)));
        if (!lane) {
            masks[word] = bits;
        }
    }
    threadgroup_barrier(mem_flags::mem_device);
    if (!tid) {
        uint visible = 0;
        for (uint ancestors = tree[row].x; ancestors; ancestors &= ancestors - 1) {
            const uint slot = ctz(ancestors);
            const uint block = (pos + tree[slot].z) / 4;
            if (masks[block / 32] & (1u << (block % 32))) {
                visible |= 1u << slot;
            }
        }
        tail_mask[row] = visible;
    }
}

#include "qwen4_dflash2.metal"

// Only the anchor and absolute position cross the GPU round boundary.
kernel void qwen4_dflash2_next_input(const device uint& first [[buffer(0)]], const device uint& committed [[buffer(1)]],
                                     const device uint* path [[buffer(2)]], device uint& position [[buffer(3)]],
                                     device uint& anchor [[buffer(4)]]) {
    position = first + committed;
    anchor = path[committed - 1];
}

// One SIMD merges the same sorted vocabulary shards used by DFlash2.
// Only the root has MTP logits. Deeper predictions require a matching history.
kernel void qwen4_mtp_select_tree(const device TensorCandidate* partial [[buffer(0)]],
                                  const device uint& anchor [[buffer(1)]], const device uint* eog [[buffer(2)]],
                                  device uint* tokens [[buffer(3)]], device uint4* tree [[buffer(4)]],
                                  device uint* outcome [[buffer(5)]], const device DflashLookup& lookup [[buffer(6)]],
                                  constant uint2& shape [[buffer(7)]], uint lane [[thread_index_in_simdgroup]]) {
    uint ids[16] = {anchor};
    uint4 nodes[16];
    nodes[0] = uint4(1, 0, 0, 0);
    uint live = 1, parent = 0, matched = 0, agreements = 0;
    uint cursor[4] = {};
    for (uint rank = 0; rank < 16 && live < shape.x; ++rank) {
        TensorCandidate best{-INFINITY, UINT_MAX};
        uint stream = 0;
        for (uint i = 0; i < 4; ++i) {
            const uint shard = lane + i * 32;
            if (shard >= shape.y) {
                break;
            }
            const auto item = partial[shard * 16 + cursor[i]];
            if (tensor_candidate_precedes(item, best)) {
                best = item;
                stream = i;
            }
        }
        const float high = simd_max(best.score);
        const uint token = simd_min(best.score == high ? best.token : UINT_MAX);
        if (best.token == token) {
            ++cursor[stream];
        }
        if (token >= dflash_vocab) {
            break;
        }
        if (eog[token / 32] & (1u << (token % 32))) {
            continue;
        }
        ids[live] = token;
        nodes[live] = uint4(1u | (1u << live), 0, 1, 0);
        if (lookup.count && token == lookup.tokens[0]) {
            parent = live;
            matched = 1;
            agreements = rank ? 1 : 0;
        }
        ++live;
        if (parent && lookup.count > 1) {
            break;
        }
    }
    while (parent && live < shape.x && matched < lookup.count) {
        const uint token = lookup.tokens[matched];
        if (token >= dflash_vocab || (eog[token / 32] & (1u << (token % 32)))) {
            break;
        }
        ids[live] = token;
        nodes[live] = uint4(nodes[parent].x | (1u << live), parent, matched + 1, 0);
        agreements |= 3u << (2 * matched);
        ++matched;
        parent = live++;
    }
    if (lane) {
        return;
    }
    for (uint i = 0; i < shape.x; ++i) {
        tokens[i] = i < live ? ids[i] : anchor;
        tree[i] = i < live ? nodes[i] : nodes[0];
    }
    outcome[0] = live;
    outcome[1] = matched;
    outcome[2] = agreements;
    outcome[3] = nodes[live - 1].z;
}

kernel void qwen4_accept_verify_tree(const device uint* selected [[buffer(0)]], const device uint* tokens [[buffer(1)]],
                                     const device uint4* tree [[buffer(2)]], const device uint& length [[buffer(3)]],
                                     device uint& committed [[buffer(4)]], device uint* path [[buffer(5)]],
                                     device uint* output [[buffer(6)]], const device uint& limit [[buffer(7)]],
                                     device uint& decision [[buffer(8)]], constant uint& width [[buffer(9)]],
                                     uint lane [[thread_index_in_simdgroup]]) {
    if (lane) {
        return;
    }
    uint row = 0;
    uint steps = 0;
    while (true) {
        path[steps] = row;
        output[steps++] = selected[row];
        if (steps == limit) {
            break;
        }
        uint child = length;
        for (uint candidate = row + 1; candidate < length; ++candidate) {
            if (tree[candidate].y == row && tokens[candidate] == selected[row]) {
                child = candidate;
                break;
            }
        }
        if (child == length) {
            break;
        }
        row = child;
    }
    // Physical row IDs increase along every accepted path. The next GDN
    // dispatch reads those rows from the bank just written by verification.
    decision = ((decision ^ 0x80000000u) & 0x80000000u) | (tree[row].x & 0xffffu);
    committed = steps;
    for (uint i = steps; i < width; ++i) {
        path[i] = 0;
        output[i] = 0;
    }
}
