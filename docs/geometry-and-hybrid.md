# Geometry, hybrid encoders, and quantization

Reference and empirical record for `simeon::geom`, `simeon::embed`, 4-bit packed
FastScan PQ, split-block SQ8, and BM25 z-score union cascades.

## Public headers

Geometry primitives (`include/simeon/geom/`):

- `<simeon/geom/manifold.hpp>`: `Manifold` and `BlockedManifold` concepts, `SphericalManifold`, `EuclideanManifold`, `LorentzHyperboloid` (`kMaxTheta = 4.0f`), and `product_similarity`.
- `<simeon/geom/calibration.hpp>`: `IsotropyStats` (streaming Welford anisotropy and effective dimension) and `SubspaceWhitener` (`CenterOnly`, `AllButTheTop`, `LowRankSoftZca`).
- `<simeon/geom/rotation.hpp>`: zero-allocation orthonormal signed-FWHT `fwht_rotate_inplace`, `fwht_unrotate_inplace`, and block variants. Pre-validates non-null, power-of-two `dim <= 2^24`, and finite lanes before mutating.
- `<simeon/geom/sq8.hpp>`: `SplitBlockSQ8` (`kMaxBlocks = 8`, `kMaxTotalDim = 131072`) with symmetric `[-127, 127]` per-block `absmax / 127` quantization, ties-to-even rounding, `dot_asymmetric`, `dot_symmetric`, `score_batch_asymmetric`, `score_batch_symmetric`, `score_gather_asymmetric`, and canonical little-endian `SMQ8` v1 wire format (`to_bytes`, `to_bytes_batch`, `from_bytes`). Rejects `-0.0f`, subnormal/negative/non-finite scales, `scale > 0x7c010203` (`127 * scale <= FLT_MAX`), and reserved `-128` (`0x80`) code bytes before allocating.

Embedding composition (`include/simeon/embed/`):

- `<simeon/embed/concepts.hpp>`: `TextEncoder` and `TokenTable` concepts.
- `<simeon/embed/token_table.hpp>`: `TokenFrequencies` (SIF weights), `StaticTokenTableAdapter`, and `PmiTokenTableAdapter`.
- `<simeon/embed/hashed_encoder.hpp>`: `HashedEncoderAdapter` exposing `simeon::Encoder` as a `TextEncoder` on `SphericalManifold`. Rejects non-finite outputs.
- `<simeon/embed/hybrid.hpp>`: `HybridConcatEncoder<First, Second>` computing `normalize([sqrt(1 - alpha) * h_hat(x); sqrt(alpha) * s_hat(x)])` on `S^{d_1-1} x S^{d_2-1}` for single-dot scoring. Rvalue constructors are deleted on all non-owning adapters.

SIMD, PQ, and fusion additions:

- `<simeon/simd.hpp>`: `dot_i8`, `dot4_i8` (ARM64 `vdotq_s32` SDOT + baseline NEON + unaligned AVX2 + scalar; exact `int32_t` without wraparound up to `n <= 131071` on `[-128, 127]`, `n <= 133144` on `[-127, 127]`), `dot_f32_i8`, `dot4_f32_i8`, `fwht_inplace`, and `pq_fastscan_lut16_packed4` across scalar, NEON, and AVX2.
- `<simeon/pq.hpp>`: `pack_pq_codes_4bit` and `PQInnerProductQuery::inner_product_batch_fastscan_packed4` (two 4-bit codes per byte; 50% code RAM reduction).
- `<simeon/fusion.hpp>`: zero-allocation `noexcept` `convex_fuse_z` and sparse `Ranking`-based `fuse_zscore` (per-channel `doc_id` deduplication, zero-weight leg filtering, finite-only stats, zero-variance fallback).

## Product-sphere hybrid retrieval

`HybridConcatEncoder` concatenates L2-normalized hashed-IDF FWHT (`corpus-adaptive`,
128 KiB) with an int8 static embedding table (`SMSTAT01`, MIT-licensed
`minishlab/potion-*`).

### Frozen evaluation on BEIR `test` (`scifact`, `nfcorpus`, `fiqa`, n = 1,271)

20,000-resample paired bootstrap and sign-flip permutation with Holm-Bonferroni
correction. `potion-base-8M` was read on `test` first; `potion-base-2M` and
`potion-retrieval-32M` constitute a reused-holdout evaluation on these three splits.

| Variant | Regime | Dim | Artifact | Macro nDCG@10 | Macro R@100 | SciFact | NFCorpus | FiQA |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `base-384` | `corpus-adaptive` | 384 | 128 KiB | 0.3198 | 0.4875 | 0.5535 | 0.2642 | 0.1416 |
| `static-2m-64` | `pretrained-static` | 64 | 2.65 MiB | 0.2159 | 0.4211 | 0.3575 | 0.1890 | 0.1012 |
| `hyb-384-2m-64s-cw` | `hybrid-static-adaptive` | 384 | 2.78 MiB | 0.3377 | 0.5249 | 0.5688 | 0.2763 | 0.1679 |
| `hyb-384-8m-128s-cw` | `hybrid-static-adaptive` | 384 | 4.63 MiB | 0.3455 | 0.5351 | 0.5828 | 0.2806 | 0.1731 |
| `static-32m-128` | `pretrained-static` | 128 | 9.61 MiB | 0.3332 | 0.5399 | 0.5536 | 0.2895 | 0.1566 |
| `hyb-384-32m-128s-cw` | `hybrid-static-adaptive` | 384 | 9.74 MiB | 0.3692 | 0.5752 | 0.6288 | 0.3023 | 0.1765 |
| `base-768` | `corpus-adaptive` | 768 | 128 KiB | 0.3375 | 0.5159 | 0.5819 | 0.2763 | 0.1543 |
| `hyb-768-8m-256s-cw` | `hybrid-static-adaptive` | 768 | 8.10 MiB | 0.3603 | 0.5563 | 0.6019 | 0.2876 | 0.1914 |
| `static-32m-256` | `pretrained-static` | 256 | 17.50 MiB | 0.3633 | 0.5626 | 0.6090 | 0.2985 | 0.1824 |
| `hyb-768-32m-256s-cw` | `hybrid-static-adaptive` | 768 | 17.63 MiB | 0.3852 | 0.5871 | 0.6469 | 0.3109 | 0.1979 |

`hyb-384-32m-128s-cw` clears 3/3 Holm-Bonferroni against both `base-384`
(`+0.0494` Macro nDCG@10, `p_adj = 0.00015` on all 3) and standalone
`static-32m-128` (`+0.0360`, `p_adj = 0.00015 / 0.04275 / 0.00880`).

### First-use zero-shot holdout (`arguana` + `scidocs`, n = 2,401)

Frozen manifests evaluated once with no tuning on two previously unseen BEIR
corpora (`arguana` 8,674 docs / 1,401 queries after filtering 5 dangling upstream
qrels; `scidocs` 25,657 docs / 1,000 queries).

| Variant | Macro nDCG@10 | Macro R@100 | ArguAna (`R@100`) | SCIDOCS (`R@100`) |
|---|---:|---:|---:|---:|
| `base-384` | 0.2145 | 0.6076 | 0.3022 (0.9129) | 0.1268 (0.3022) |
| `base-768` | 0.2277 | 0.6384 | 0.3254 (0.9522) | 0.1300 (0.3246) |
| `static-2m-64` | 0.1631 | 0.5376 | 0.2446 (0.8415) | 0.0816 (0.2336) |
| `static-32m-128` | 0.2082 | 0.6181 | 0.2973 (0.9258) | 0.1192 (0.3105) |
| `static-32m-256` | 0.2261 | 0.6412 | 0.3177 (0.9486) | 0.1345 (0.3338) |
| `hyb-384-2m-64s-cw` | 0.2306 | 0.6413 | 0.3246 (0.9522) | 0.1367 (0.3305) |
| `hyb-384-32m-128s-cw` | 0.2374 | 0.6568 | 0.3296 (0.9565) | 0.1452 (0.3571) |
| `hyb-768-32m-256s-cw` | 0.2493 | 0.6708 | 0.3487 (0.9736) | 0.1499 (0.3680) |

All 8 hybrid-vs-constituent comparisons clear 2/2 Holm-Bonferroni at the
20,000-resample floor (`p_adj = 0.00010`).

## Integrated compressed + BM25 union cascade

`simeon_integrated_cascade_bench` combines `SplitBlockSQ8::split2(256, 128)`
(`392 B/doc`), optional 4-bit packed FastScan PQ (`48 B/doc` actual RAM for
`m = 96`), and `Bm25Index` (`Bm25Variant::Atire`, `k1 = 1.2, b = 0.75`) via
top-100 union with SQ8 cross-rescoring and public `simeon::convex_fuse_z`
(`w = 0.45`). `E4`..`E8` free all FP32 document vectors before scoring.

5-corpus macro (`scifact`, `nfcorpus`, `fiqa` `dev`; `arguana`, `scidocs` `test`),
Apple Silicon ARM64 NEON, end-to-end latency includes live query encoding,
10,000-resample paired non-inferiority `L_05 > -0.005` vs `E3`:

| Config | Dense B/d | Macro nDCG@10 | Macro R@100 | Worst `L_05` vs `E3` | FiQA e2e p50 (tot MiB) | SCIDOCS e2e p50 (tot MiB) |
|---|---:|---:|---:|---:|---:|---:|
| `E3-fp32+P2-union` | 1536 | 0.3560 | 0.6229 | base | 1926.0 us (137.04) | 706.7 us (73.62) |
| `E6-C5d+P2-union` | 440 | 0.3552 | 0.6169 | -0.0041 (5/5 PASS) | 708.6 us (76.82) | 291.2 us (46.82) |
| `E8-SQ8-SDOT+P2-union` | 392 | 0.3559 | 0.6229 | -0.0018 (5/5 PASS) | 816.4 us (74.16) | 323.8 us (45.63) |

Total MiB includes vector index, `Bm25Index`, and `9.96 MiB` static + IDF tables.

- Default up to ~50K-100K docs on SDOT-capable ARM64: `E8-SQ8-SDOT+P2-union` (`392 B/doc`, 3.92x vector compression, zero PQ training/codebook, 99.97% of `E3` nDCG@10, exact R@100 parity).
- Scale path at 100K-1M docs: `E6-C5d+P2-union` (`440 B/doc`, packed4 FastScan + SQ8 rerank).

Synthetic scan-scaling crossover (`simeon_hybrid_pq_bench --scale-crossover`,
384d, 50 queries, ARM64 NEON; bandwidth/latency only, not retrieval quality):

| Docs | `B2b-SQ8-SDOT` scan | `B2b+top100` | `C1c-packed4` scan | `C5d-packed4+SQ8` | `B2b100 / C5d` |
|---:|---:|---:|---:|---:|---:|
| 50,000 | 240.9 us/q | 337.0 us/q | 150.8 us/q | 255.7 us/q | 1.32x |
| 100,000 | 528.9 us/q | 690.3 us/q | 302.3 us/q | 480.6 us/q | 1.44x |
| 250,000 | 1,428.1 us/q | 1,834.9 us/q | 756.3 us/q | 1,143.3 us/q | 1.60x |
| 500,000 | 2,845.3 us/q | 3,514.3 us/q | 1,521.1 us/q | 2,236.9 us/q | 1.57x |
| 1,000,000 | 5,814.9 us/q | 7,145.9 us/q | 3,006.5 us/q | 4,485.5 us/q | 1.59x |

## Encoding and SIMD throughput

Measured on Apple Silicon ARM64 NEON (`build-release/`, median of 3 runs):

| Workload | Before | After | Speedup |
|---|---:|---:|---:|
| `B2` asym SQ8 -> `B2b` SDOT SQ8 (57.6K FiQA, 392 B/d) | 1,382.0 us/q | 309.6 us/q | 4.46x |
| `pq_fastscan_lut16` -> `packed4` (57.6K docs, `m = 96`) | 545.0 us/q (96 B/d) | 173.3 us/q (48 B/d) | 3.15x |
| `simeon_microbench` `none 1024` (2K x 512 B) | 7.68 us/doc | 2.55 us/doc | 3.01x |
| `simeon_microbench` `fwht 384` (sketch 4096) | 15.92 us/doc | 9.66 us/doc | 1.65x |
| `StaticEmbedding::encode` doc (`scifact`, `32m-128`) | 30.37 us/doc | 15.04 us/doc | 2.02x |
| `StaticEmbedding::encode` query (`scifact`, `32m-128`) | 2.48 us/q | 1.06 us/q | 2.34x |
| Hybrid 384d doc encode (`scifact`, `32m-128`) | 478.5 ms | 217.5 ms | 2.20x |
| `HashedIdf::learn` (`scifact`) | 263.3 ms | 111.4 ms | 2.36x |

## Rejected hypotheses

Do not re-implement without a different mechanism:

- Whitening / ABTT / Soft-ZCA on `hashed-idf-fwht` (`EffDim = 99.8%`) or on the `potion-retrieval-32m-128` semantic block (`EffDim = 93%`): hurt 3/3 `dev` corpora (`-0.014` to `-0.018`).
- BM25 TF saturation (`bm25-*-l2`) and DF-stratified FWHT (`strat-*-obs`) inside the 128 KiB `corpus-adaptive` sketch: failed 0/3 even after fixing `FeatureCountSink` collisions and `df == 0` filtering. Plain `hashed-idf-fwht` remains Pareto-optimal at 128 KiB.
- `sqrt_tf` at 768d: missed Holm-Bonferroni (`nfcorpus p_adj = 0.096`, `fiqa p = 0.74`) and dropped R@100 on 3/3 corpora.
- Compact MUVERA FDE (`384..1024d`) on unlearned FWHT fragments, naive `exp_map_zero` Lorentz / `S x H` on unnormalized norms, and Grassmannian `k = 4, d = 96`: 3x-5x below baseline.
- Product-sphere Rocchio PRF (`P3`): degraded nDCG@10 on SciFact and FiQA.
- Pre-encoded passage MaxSim (`P5e`, `+0.0056` Macro nDCG@10 over `P2`): requires up to 8x 384d FP32 fragment vectors (`12.3 KiB/doc`, 27.9x `C5d`); kept experimental.

## Caveats

- `hybrid-static-adaptive` uses 2.78-17.63 MiB of static model memory versus 128 KiB for `corpus-adaptive`; they are separate deployment regimes.
- Pretrained BEIR overlap of `minishlab/potion-*` (distilled from `bge-base-en-v1.5`) is unknown.
- Index RAM numbers in `E0`..`E7` exclude the ~10 MiB static table and runtime scratch in process RSS.
- `E6` vs `E1` on FiQA (`+0.0096`, `p = 0.185`) is directionally positive but not individually significant.
- High-level split-block PQ index orchestration stays in `benchmarks/` rather than public headers until cross-platform wire/scale testing completes.
