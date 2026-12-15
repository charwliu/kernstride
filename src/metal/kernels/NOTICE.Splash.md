# Splash short affine projections and MoE

`../graph_residency_internal.hpp` adapts the 500 ms residency heartbeat,
600 seconds of awake-time retention and detached residency-set policy from
`runtime/metal/Residency.hpp` and `runtime/AwakeClock.hpp` at the revision below.
Kernstride reference-counts allocations across compiled Metal Tensor graphs,
uses a stoppable C++ worker, and applies idle release with a separate blit queue.

The Metal register and expert tiles and their affine plane layout are adapted from
[Splash](https://github.com/incoai/splash/tree/9075511356aaa9e16cd5efcc52b75aff50b16e06)
at revision `9075511356aaa9e16cd5efcc52b75aff50b16e06`. The reference
`splash.metallib` used for the M4 Max comparison had SHA-256
`2036519e9271b7c7bc98fff6dd38eccb06f32b0993cd24ee096d50835fa64fe1`.

`../tensor_tiled_moe.metal` adapts `runtime/metal/kernels/shared/moe_gguf.metal`
and the affine portion of `gguf_repack.metal`. The included ABI and tile
headers retain the corresponding Splash filenames. Kernstride specializes
the port to routed AF4G64 or AF8G64 and shared AF8G128, binds immutable consecutive
expert planes directly, and supplies Metal Tensor route grouping and graph
bindings. See the adjacent LICENSE.Splash and THIRD_PARTY_NOTICES.Splash.

The eight-row AF4G64 Column path adapts the bounded producer/consumer
handoff from `moe_expert_gguf_chained` in Splash
[2589261f](https://github.com/incoai/splash/blob/2589261feaeb32d6b50e64ae95ca90ea1c9f4e4d/runtime/metal/kernels/shared/moe_gguf.metal).
It uses the existing KernStride column dot and two-row expert tiles.

Qwen4's affine Metal graph uses a CPU-encoded serial compute pass.
GPU-written grid arguments launch only live expert tiles. The short expert
kernels select their arithmetic from the number of live rows.

`../tensor_tiled_affine.metal` adapts the Q8 G64 register tile in
`runtime/metal/kernels/decode/linear_gguf_sgmatrix.metal` together with
Table16, the split-K reduction, and the low and mix epilogues from
`runtime/metal/kernels/shared/hyper_connection.metal`. On M4, short AF8 projections select the column kernel or
Table16 register tile by row count and use the reference split-K tiers.
The same column reduction writes FP32 logits for AF6 and AF8 vocabulary
heads. See the adjacent LICENSE.Splash and THIRD_PARTY_NOTICES.Splash.

The short QSA kernels adapt the BF16 sparse tile, split reduction, QKV
normalization, RoPE, and gate epilogues from
`runtime/metal/kernels/common/sparse_attention_tile.h`,
`paged_attention_tile.h`, `attention_qkv_prepare.h`, and `attention_gate.h`.
The short and prefill paths compute target RoPE from FP32 frequencies in
Metal. Verification writes candidate K/V to cache slots, then compacts the
accepted rows in depth order. The Q6 and Q8 G64 vocabulary heads write
FP32 directly and use the affine bit planes from `gguf_repack.metal`.

Greedy DFlash2 subtree selection follows the probability ranking and
acceptance prior of Splash's `runtime/metal/kernels/decode/sampling.metal`
and `runtime/model/VerifyBudget.hpp`, including preorder placement of
selected rows. The graph uses per-row ancestor masks and commits accepted
rows in causal order. Kernstride retains its fixed single-lane graph
and supports up to sixteen target rows for this path. Each SIMD group
reuses one predecessor across eight successor scores.

`draft_attention.h` adapts Q/K normalization and the causal draft attention in
`runtime/metal/kernels/decode/draft.metal` with Splash's 2,048-token BF16
ring, transposed values, four splits, 128-token tiles and FP32 probability
products. Its RoPE table uses the FP32 inverse frequencies and Metal
trigonometric functions from `runtime/metal/kernels/shared/rope.metal`.
On M4 the combined QKV, convolution coefficients, output projection,
gate/up and down use the AF4 G64 register tile, Table16, and Splash's
shape-based split tiers. Long draft context captures use the staged Q4
prefill tile. The draft vocabulary uses the native AF6 G64 register tile.
Draft operators widen BF16 rows where Kernstride's graph expects FP32 storage.
Sparse target verification builds a shared block list with row masks and
restricts candidate slots to each row's selected ancestors.

The W128 staged Q8 tiles and fused HC epilogues use the affine planes,
prefetch and matrix tiles from `runtime/metal/kernels/shared/gguf_linear.metal`.
Kernstride masks the final partial tile's output rows and can emit widened
BF16 values for existing FP32 consumers. The prefill and short projections
round to BF16 before SiLU.

Short PLE K/V uses the AF8 G64 column dot from
`runtime/metal/kernels/decode/linear_gguf_column.metal` and
`runtime/metal/kernels/common/gguf_column_tile.h`. Kernstride uses the
column tile for one or two rows and the calibrated register tile for four
verification rows on Apple9. Each row panel owns its split-K scratch.

Four-row verification keeps the fused GDN projection, attention branch and
HC-to-MoE activations in BF16. Recurrent state, normalization reductions
and residual accumulation retain their FP32 arithmetic.

The long-block GDN path in `tensor_graph_ops.metal` adapts the prepare, scan
and gate code from `runtime/metal/kernels/prefill/gdn.metal` and
`runtime/metal/kernels/common/gdn_primitives.h`. It generates the FP32
decay scales as in `runtime/model/WeightImages.cpp` and writes the
convolution carry during the scan. Ordinary MTP uses
the SIMD recurrence adapted from `runtime/metal/kernels/decode/gdn.metal`,
including the order used to replay a partially accepted prefix. Tree
verification adapts the alternating tape slots, accepted row mask and
pending-row staging from `runtime/metal/kernels/common/gdn_decode.h` at
[Splash 2589261f](https://github.com/incoai/splash/tree/2589261feaeb32d6b50e64ae95ca90ea1c9f4e4d).
KernStride folds the accepted path in the next verification and advances
each branch from its parent's FP32 state. All these variants
share the cached FP32 decay scales. The Q8 prefill tile threshold follows
`runtime/ops/KernelSelection.cpp` and `KernelCalibration.hpp`.

Sparse QSA adapts the BF16 key pooling, RMS/RoPE and tiled BF16 score
product from `runtime/metal/kernels/shared/block_indexer.metal`. The tree
uses Kernstride's contiguous block-key cache and selected block lists.
Pending keys are stored individually, and only the accepted path reaches
the live index and KV cache. The long QSA projection writes BF16 directly
for the normalization, KV write and attention gate kernels. Prefill uses the
eight-row block list, 16-token BF16 tile and split-order FP32 combine from
`runtime/metal/kernels/shared/sparse_attention.metal` and
`runtime/metal/kernels/common/sparse_attention_tile.h`. Its block selector
uses the same score ordering and earlier-block tie break.

The QSA indexer uses the AF8 G64 simdgroup specialization of
`runtime/metal/kernels/shared/gguf_float.metal`, with native blocks from
`runtime/metal/kernels/common/gguf_embedding_formats.h`. The shared Metal
Tensor binding interleaves the original BF16 scale/bias and Q8 codes once
per weight and groups query and key projections in one dispatch. It keeps
Splash's FP32 FMA dequantization, two MMA chains per split and FP32 output.

The Qwen4 lookup index, priors and optional online calibration in `../../model/qwen4_lookup.{hpp,cpp}` adapt
`runtime/model/LookupProposals.{hpp,cpp}` at 90755113 for fixed-width greedy trees.
