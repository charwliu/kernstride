/** @file @brief Qwen4 DFlash2 candidate selection. */

constant uint dflash_vocab = 248320;
constant uint dflash_k = 16;
constant uint dflash_rank = 256;

// Splash draft_select_edges: one group per position. The first two SIMD
// groups merge the current and preceding rows. Each lane owns up to four
// sorted shards (ceil(248320 / 2048) <= 128), advancing only the winner.
kernel void qwen4_dflash2_edges(const device TensorCandidate* partial [[buffer(0)]],
                                const device float* hidden [[buffer(1)]], const device uint& anchor [[buffer(2)]],
                                const device bfloat* pred [[buffer(3)]], const device bfloat* succ [[buffer(4)]],
                                device float* edges [[buffer(5)]], device TensorCandidate* merged [[buffer(6)]],
                                constant uint& shards [[buffer(7)]], uint row [[threadgroup_position_in_grid]],
                                uint lane [[thread_index_in_simdgroup]], uint simd [[simdgroup_index_in_threadgroup]]) {
    threadgroup TensorCandidate next[dflash_k];
    threadgroup uint previous[dflash_k];
    if (simd == 1 && !row) {
        if (!lane) {
            previous[0] = anchor;
        }
    } else if (simd < 2) {
        const auto lists = partial + (row - simd) * shards * dflash_k;
        constexpr uint streams = 4;
        TensorCandidate heads[streams];
        uint cursor[streams] = {};
        for (uint i = 0; i < streams; ++i) {
            const uint shard = lane + 32 * i;
            heads[i] = shard < shards ? lists[shard * dflash_k] : TensorCandidate{-INFINITY, UINT_MAX};
        }
        for (uint rank = 0; rank < dflash_k; ++rank) {
            uint best = 0;
            for (uint i = 1; i < streams; ++i) {
                if (tensor_candidate_precedes(heads[i], heads[best])) {
                    best = i;
                }
            }
            const auto top = heads[best];
            const float high = simd_max(top.score);
            const uint token = simd_min(top.score == high ? top.token : UINT_MAX);
            if (lane == rank) {
                if (simd) {
                    previous[rank] = token;
                } else {
                    next[rank] = {high, token};
                    merged[row * dflash_k + rank] = {high, token};
                }
            }
            if (top.token == token && token != UINT_MAX) {
                const uint offset = ++cursor[best];
                heads[best] = offset < dflash_k ? lists[(lane + 32 * best) * dflash_k + offset]
                                                : TensorCandidate{-INFINITY, UINT_MAX};
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    constexpr uint batch = 8, dims = dflash_rank / 32;
    const uint tasks = (row ? dflash_k : 1u) * (dflash_k / batch);
    for (uint task = simd; task < tasks; task += 8) {
        const uint parent = task / (dflash_k / batch), first = task % (dflash_k / batch) * batch;
        const uint before = previous[parent];
        const uint edge = (row * dflash_k + parent) * dflash_k + first;
        float context[dims], successor[batch][dims];
        for (uint i = 0; i < dims; ++i) {
            const uint d = i * 32 + lane;
            context[i] =
                float(pred[min(before, dflash_vocab - 1) * dflash_rank + d]) * hidden[(row + 1) * dflash_rank + d];
        }
        for (uint j = 0; j < batch; ++j) {
            const uint id = min(next[first + j].token, dflash_vocab - 1);
            for (uint i = 0; i < dims; ++i) {
                successor[j][i] = float(succ[id * dflash_rank + i * 32 + lane]);
            }
        }
        for (uint j = 0; j < batch; ++j) {
            float sum = 0.f;
            for (uint i = 0; i < dims; ++i) {
                sum = fma(context[i], successor[j][i], sum);
            }
            sum = simd_sum(sum);
            const auto after = next[first + j];
            if (!lane) {
                edges[edge + j] = before < dflash_vocab && after.token < dflash_vocab ? after.score + sum : -INFINITY;
            }
        }
    }
}

kernel void
qwen4_dflash2_select(const device TensorCandidate* tokens [[buffer(0)]], const device float* edges [[buffer(1)]],
                     device uint* output [[buffer(2)]], uint lane [[thread_index_in_simdgroup]]) {
    uint predecessor = 0;
    for (uint row = 0; row < 7; ++row) {
        const float score = lane < dflash_k ? edges[(row * dflash_k + predecessor) * dflash_k + lane] : -INFINITY;
        const float best = simd_max(score);
        const uint token = lane < dflash_k ? tokens[row * dflash_k + lane].token : UINT_MAX;
        const uint chosen = simd_min(score == best ? token : UINT_MAX);
        predecessor = min(simd_min(token == chosen && lane < dflash_k ? lane : UINT_MAX), dflash_k - 1);
        if (lane == 0) {
            output[row] = chosen;
        }
    }
}

// Splash draft_select_tree and draft_verify_rows for one greedy lane. Each
// parent contributes up to four ordered candidates with the Splash prior.
struct DflashLookup {
    uint tokens[15], count;
    float rates[60];
};

kernel void qwen4_dflash2_select_tree(const device TensorCandidate* candidates [[buffer(0)]],
                                      const device float* edges [[buffer(1)]], const device uint& anchor [[buffer(2)]],
                                      const device uint* eog [[buffer(3)]], device uint* tokens [[buffer(4)]],
                                      device uint4* tree [[buffer(5)]], device uint* outcome [[buffer(6)]],
                                      const device DflashLookup& lookup [[buffer(7)]],
                                      constant uint& width [[buffer(8)]], uint lane [[thread_index_in_simdgroup]]) {
#pragma clang fp reassociate(off)
    constexpr uint Rows = 16, Children = 5, Positions = 7;
    constexpr float intercept[Positions] = {0.f, -0.35f, -0.8f, -0.75f, -0.75f, -0.85f, -0.45f};
    uint4 nodes[Rows];
    uint ids[Rows];
    bool chained[Rows] = {true};
    nodes[0] = uint4(1, 0, 0, 0);
    ids[0] = anchor;
    // Each row can expand once from the draft and once from lookup.
    // Append-only slots keep earlier edges first on tied scores.
    threadgroup float estimates[Rows * Children];
    threadgroup uint3 pending[Rows * Children];
    uint live = 1, parent = 0, index = 0, queued = 0, agreements = 0;
    float score = 1.f;
    while (live < width) {
        const uint depth = nodes[parent].z;
        if (depth + 1 < width) {
            const bool has_chain = chained[parent] && depth < lookup.count;
            const uint next = has_chain ? lookup.tokens[depth] : dflash_vocab;
            const uint at = depth * dflash_k;
            const uint tok = depth < Positions && lane < dflash_k ? candidates[at + lane].token : dflash_vocab;
            const uint match = simd_min(tok == next ? lane : dflash_k);
            const uint agreement = depth >= Positions ? 3 : match == 0 ? 0 : match < dflash_k ? 1 : 2;
            if (has_chain) {
                agreements |= agreement << (2 * depth);
            }
            const float rate = has_chain ? lookup.rates[4 * depth + agreement] : 0.f;
            if (depth < Positions && index < dflash_k) {
                float edge = lane < dflash_k ? edges[(at + index) * dflash_k + lane] : -INFINITY;
                const float best = simd_max(edge);
                // Temper overconfident draft edges before allocating the seven
                // speculative rows. Target logits and greedy acceptance stay unchanged.
                const float inv_temperature = width == 8 ? 0.8f : 1.f;
                const float weight = isfinite(edge) ? exp((edge - best) * inv_temperature) : 0.f;
                float mass = 0.f;
                for (uint j = 0; j < dflash_k; ++j) {
                    mass += simd_shuffle(weight, j);
                }
                const float q0 = mass > 0.f ? weight / mass : 0.f;
                const float q = q0 / max(simd_sum(q0), 1.e-20f);
                float left = 1.f - rate, reserved = rate, bound = score;
                for (uint i = 0; i < Children - 1; ++i) {
                    const float top = simd_max(edge);
                    if (!isfinite(top)) {
                        break;
                    }
                    const uint pick = simd_min(edge == top ? lane : dflash_k);
                    if (!(simd_shuffle(q0, pick) > 0.f)) {
                        break;
                    }
                    const float prob = clamp(simd_shuffle(q, pick), 1e-6f, 1.f - 1e-6f);
                    const uint token = simd_shuffle(tok, pick);
                    const bool joins = has_chain && token == next;
                    const float cap = left + (joins ? reserved : 0.f);
                    const float own =
                        min(1.f / (1.f + exp(-(0.7f * log(prob / (1.f - prob)) + intercept[depth]))), cap);
                    left = cap - (joins ? max(own, reserved) : own);
                    if (joins) {
                        reserved = 0.f;
                    }
                    bound = min(bound, score * own);
                    if (token < dflash_vocab && !(eog[token / 32] & (1u << (token % 32)))) {
                        if (!lane) {
                            estimates[queued] = bound;
                            pending[queued] = uint3(parent, token, pick);
                        }
                        ++queued;
                    }
                    if (lane == pick) {
                        edge = -INFINITY;
                    }
                }
            }
            if (has_chain && (!depth || index == dflash_k) && next < dflash_vocab &&
                !(eog[next / 32] & (1u << (next % 32)))) {
                if (!lane) {
                    estimates[queued] = score * rate;
                    pending[queued] = uint3(parent, next, dflash_k);
                }
                ++queued;
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        float best = -INFINITY;
        uint at = UINT_MAX;
        for (uint i = lane; i < queued; i += 32) {
            if (estimates[i] > best) {
                best = estimates[i];
                at = i;
            }
        }
        score = simd_max(best);
        if (!isfinite(score)) {
            break;
        }
        const uint pick = simd_min(best == score ? at : UINT_MAX);
        const auto chosen = pending[pick];
        if (!lane) {
            estimates[pick] = -INFINITY;
        }
        const uint from = chosen.x, token = chosen.y;
        index = chosen.z;
        parent = 1;
        while (parent < live && (nodes[parent].y != from || ids[parent] != token)) {
            ++parent;
        }
        if (parent == live) {
            const uint d = nodes[from].z + 1;
            ids[live] = token;
            chained[live] = chained[from] && d <= lookup.count && token == lookup.tokens[d - 1];
            nodes[live] = uint4(nodes[from].x | (1u << live), from, d, 0);
            ++live;
        }
    }
    if (lane) {
        return;
    }

    // Lay the selected rows out in preorder, retaining earlier siblings'
    // precedence. All consumers still use the physical-to-logical map.
    uint placed[Rows] = {};
    uint chain_rows = 0, max_depth = 0;
    for (uint row = 0; row < live; ++row) {
        const uint path = nodes[row].x;
        for (uint other = 0; other < live; ++other) {
            const uint other_path = nodes[other].x;
            if (other_path & (1u << row)) {
                continue;
            }
            if (path & (1u << other)) {
                ++placed[row];
                continue;
            }
            const uint common = 31u - clz(path & other_path);
            const uint below = ~((2u << common) - 1u);
            placed[row] += ctz(other_path & below) < ctz(path & below);
        }
    }
    for (uint row = 0; row < live; ++row) {
        uint ancestors = 0;
        for (uint rest = nodes[row].x; rest; rest &= rest - 1) {
            ancestors |= 1u << placed[ctz(rest)];
        }
        max_depth = max(max_depth, nodes[row].z);
        if (chained[row]) {
            chain_rows = max(chain_rows, nodes[row].z);
        }
        const uint at = placed[row];
        tokens[at] = ids[row];
        tree[at] = uint4(ancestors, placed[nodes[row].y], nodes[row].z, 0);
    }
    // First word is also the effective width consumed by GPU acceptance.
    outcome[0] = live;
    outcome[1] = chain_rows;
    outcome[2] = agreements;
    outcome[3] = max_depth;
    for (uint row = live; row < width; ++row) {
        tokens[row] = anchor;
        tree[row] = uint4(1, 0, 0, 0);
    }
}
