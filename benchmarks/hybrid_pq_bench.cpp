// Subspace-Aligned PQ, Split-Block Dual-FastScan, and SQ8/FP16 Rerank Ablation
// on hybrid-384 (256d hashed-IDF FWHT lexical + 128d static semantic).
//
// Evaluates:
//   - Exhaustive baselines: C0-exact-fp32, B1-exact-fp16, B2-exact-sq8, B2b-exact-sq8-sdot
//   - Matched-byte m=48 isolation: C1a-mono-m48-fp32lut, C1b-mono-m48-fastscan,
//     C2-split-m48-fastscan, C3-split-m48-rot-fs
//   - Matched-byte m=96 isolation: C1c-mono-m96-fastscan, C4a-split-m96-unrot-fs,
//     C4b-split-m96-rot-fs
//   - Compressed-rerank Pareto points & cascade attribution controls:
//     C5d-mono-m96+sq8-rr100, C5e-split-m96-unrot+sq8-rr100,
//     C5a-rr50, C5a-split-m96-rot+sq8-rr100, C5a-rr200,
//     C5b-split-m96-rot+fp16-rr100, C5c-split-m96-rot+fp32-rr100

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#if defined(SIMEON_HAS_NEON) && defined(__aarch64__)
#include <arm_neon.h>
#endif

#include "simeon/embed/hashed_encoder.hpp"
#include "simeon/embed/hybrid.hpp"
#include "simeon/embed/token_table.hpp"
#include "simeon/geom/rotation.hpp"
#include "simeon/geom/sq8.hpp"
#include "simeon/hashed_idf.hpp"
#include "simeon/pq.hpp"
#include "simeon/simd.hpp"
#include "simeon/simeon.hpp"
#include "simeon/static_embedding.hpp"
#include "experiment_support.hpp"

namespace {

using Clock = std::chrono::steady_clock;

constexpr std::uint32_t kFp32PayloadBytes = 384u * 4u;

bool score_better(const std::pair<float, std::uint32_t>& a,
                  const std::pair<float, std::uint32_t>& b) noexcept {
    const bool fa = std::isfinite(a.first);
    const bool fb = std::isfinite(b.first);
    if (fa != fb)
        return fa;
    if (fa && a.first != b.first)
        return a.first > b.first;
    return a.second < b.second;
}

// Portable IEEE-754 binary16 (round-to-nearest-even) conversion helpers.
std::uint16_t float_to_fp16_scalar(float f) noexcept {
    std::uint32_t bits = 0;
    std::memcpy(&bits, &f, sizeof(bits));
    const std::uint32_t sign = (bits >> 16) & 0x8000u;
    const std::uint32_t exp = (bits >> 23) & 0xFFu;
    const std::uint32_t mant = bits & 0x007FFFFFu;

    if (exp == 255u) {
        if (mant != 0u)
            return static_cast<std::uint16_t>(sign | 0x7E00u | (mant >> 13));
        return static_cast<std::uint16_t>(sign | 0x7C00u);
    }

    const int unb_exp = static_cast<int>(exp) - 127 + 15;
    if (unb_exp >= 31)
        return static_cast<std::uint16_t>(sign | 0x7C00u);
    if (unb_exp <= 0) {
        if (unb_exp < -10)
            return static_cast<std::uint16_t>(sign);
        const std::uint32_t m = mant | 0x00800000u;
        const int shift = 14 - unb_exp;
        const std::uint32_t round_bit = 1u << (shift - 1);
        const std::uint32_t sticky = (m & (round_bit - 1u)) != 0u ? 1u : 0u;
        std::uint32_t h_mant = m >> shift;
        if ((m & round_bit) != 0u && (sticky != 0u || (h_mant & 1u) != 0u))
            ++h_mant;
        return static_cast<std::uint16_t>(sign | h_mant);
    }

    std::uint32_t h = sign | (static_cast<std::uint32_t>(unb_exp) << 10) | (mant >> 13);
    const std::uint32_t rem = mant & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (h & 1u) != 0u))
        ++h;
    return static_cast<std::uint16_t>(h);
}

float fp16_to_float_scalar(std::uint16_t h) noexcept {
    const std::uint32_t sign = static_cast<std::uint32_t>(h & 0x8000u) << 16;
    const std::uint32_t exp = (h >> 10) & 0x1Fu;
    const std::uint32_t mant = h & 0x03FFu;
    std::uint32_t bits = 0;

    if (exp == 0u) {
        if (mant == 0u) {
            bits = sign;
        } else {
            std::uint32_t m = mant;
            int e = -14;
            while ((m & 0x0400u) == 0u) {
                m <<= 1;
                --e;
            }
            m &= 0x03FFu;
            bits = sign | (static_cast<std::uint32_t>(e + 127) << 23) | (m << 13);
        }
    } else if (exp == 31u) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 112u) << 23) | (mant << 13);
    }

    float out = 0.0f;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
}

void fp16_pack_vec(const float* src, std::uint16_t* dst, std::uint32_t n) noexcept {
    std::uint32_t i = 0;
#if defined(SIMEON_HAS_NEON) && defined(__aarch64__)
    for (; i + 4u <= n; i += 4u) {
        const float16x4_t h = vcvt_f16_f32(vld1q_f32(src + i));
        vst1_u16(dst + i, vreinterpret_u16_f16(h));
    }
#endif
    for (; i < n; ++i)
        dst[i] = float_to_fp16_scalar(src[i]);
}

float dot_f32_fp16(const float* q, const std::uint16_t* d, std::uint32_t n) noexcept {
    std::uint32_t i = 0;
    float sum = 0.0f;
#if defined(SIMEON_HAS_NEON) && defined(__aarch64__)
    float32x4_t acc0 = vdupq_n_f32(0.0f);
    float32x4_t acc1 = vdupq_n_f32(0.0f);
    for (; i + 8u <= n; i += 8u) {
        const uint16x8_t raw = vld1q_u16(d + i);
        const float32x4_t d0 = vcvt_f32_f16(vreinterpret_f16_u16(vget_low_u16(raw)));
        const float32x4_t d1 = vcvt_f32_f16(vreinterpret_f16_u16(vget_high_u16(raw)));
        acc0 = vfmaq_f32(acc0, vld1q_f32(q + i), d0);
        acc1 = vfmaq_f32(acc1, vld1q_f32(q + i + 4u), d1);
    }
    sum = vaddvq_f32(vaddq_f32(acc0, acc1));
#endif
    for (; i < n; ++i)
        sum += q[i] * fp16_to_float_scalar(d[i]);
    return sum;
}

std::vector<simeon::experiment::Ranking> rank_from_scores(const std::vector<float>& scores,
                                                          std::size_t n_queries, std::size_t n_docs,
                                                          std::size_t depth) {
    std::vector<simeon::experiment::Ranking> out(n_queries);
    const std::size_t k = std::min(depth, n_docs);
    for (std::size_t q = 0; q < n_queries; ++q) {
        auto& r = out[q];
        r.resize(n_docs);
        const float* row = scores.data() + q * n_docs;
        for (std::size_t d = 0; d < n_docs; ++d)
            r[d] = {row[d], static_cast<std::uint32_t>(d)};
        std::partial_sort(r.begin(), r.begin() + static_cast<std::ptrdiff_t>(k), r.end(),
                          score_better);
        r.resize(k);
    }
    return out;
}

void report(const char* name, std::uint32_t ram_bytes, std::uint32_t packed_bytes,
            const simeon::experiment::Metrics& m, double score_us_per_q, double exact_ndcg,
            double train_ms = -1.0, std::size_t codebook_bytes = 0) {
    const double pct = exact_ndcg > 0.0 ? (100.0 * m.ndcg_at_10 / exact_ndcg) : 0.0;
    const double comp =
        packed_bytes > 0u ? static_cast<double>(kFp32PayloadBytes) / packed_bytes : 0.0;
    if (train_ms >= 0.0) {
        std::printf("%-28s  ram=%4u B (4b=%4u B, %5.2fx)  nDCG@10=%.4f (%5.1f%%)  R@100=%.4f  "
                    "score=%7.1f us/q  train=%6.1f ms  cb=%zu B\n",
                    name, ram_bytes, packed_bytes, comp, m.ndcg_at_10, pct, m.recall_at_100,
                    score_us_per_q, train_ms, codebook_bytes);
    } else {
        std::printf("%-28s  ram=%4u B (4b=%4u B, %5.2fx)  nDCG@10=%.4f (%5.1f%%)  R@100=%.4f  "
                    "score=%7.1f us/q\n",
                    name, ram_bytes, packed_bytes, comp, m.ndcg_at_10, pct, m.recall_at_100,
                    score_us_per_q);
    }
}

int run_scale_crossover() {
    constexpr std::uint32_t kLexDim = 256;
    constexpr std::uint32_t kSemDim = 128;
    constexpr std::uint32_t kTotalDim = kLexDim + kSemDim;
    constexpr std::size_t kQueries = 50;
    constexpr std::size_t kPoolDocs = 4096;
    constexpr std::size_t kMaxDocs = 1000000;
    constexpr std::size_t kTopK = 100;
    constexpr std::size_t kScales[] = {50000, 100000, 250000, 500000, 1000000};

    auto next_u64 = [](std::uint64_t& s) noexcept {
        std::uint64_t z = (s += 0x9E3779B97F4A7C15ULL);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31);
    };
    auto rand_unit_vec = [&](std::uint64_t& rng, float* out) {
        for (std::uint32_t i = 0; i < kTotalDim; ++i) {
            const double u = static_cast<double>(next_u64(rng) >> 11) * (1.0 / 9007199254740992.0);
            out[i] = static_cast<float>(u * 2.0 - 1.0);
        }
        simeon::simd::l2_normalize(out, kTotalDim);
    };

    std::uint64_t rng = 0x5CA1EC0550E20001ULL;
    std::vector<float> pool_f32(kPoolDocs * kTotalDim);
    for (std::size_t i = 0; i < kPoolDocs; ++i)
        rand_unit_vec(rng, pool_f32.data() + i * kTotalDim);

    std::vector<float> queries_f32(kQueries * kTotalDim);
    for (std::size_t q = 0; q < kQueries; ++q)
        rand_unit_vec(rng, queries_f32.data() + q * kTotalDim);

    const auto sq8 = simeon::geom::SplitBlockSQ8::split2(kLexDim, kSemDim);
    std::vector<std::int8_t> pool_sq8_codes(kPoolDocs * kTotalDim);
    std::vector<float> pool_sq8_scales(kPoolDocs * sq8.num_blocks());
    for (std::size_t i = 0; i < kPoolDocs; ++i) {
        sq8.encode(
            std::span<const float>(pool_f32.data() + i * kTotalDim, kTotalDim),
            std::span<std::int8_t>(pool_sq8_codes.data() + i * kTotalDim, kTotalDim),
            std::span<float>(pool_sq8_scales.data() + i * sq8.num_blocks(), sq8.num_blocks()));
    }

    simeon::ProductQuantizer pq_mono({.dim = kTotalDim, .m = 96, .k = 16});
    pq_mono.train(pool_f32.data(), static_cast<std::uint32_t>(kPoolDocs), 5);
    std::vector<std::uint8_t> pool_pq_codes(kPoolDocs * 96u);
    pq_mono.encode_batch(pool_f32.data(), static_cast<std::uint32_t>(kPoolDocs),
                         pool_pq_codes.data());
    std::vector<std::uint8_t> pool_packed4(kPoolDocs * 48u);
    simeon::pack_pq_codes_4bit(pool_pq_codes.data(), pool_packed4.data(), 96, kPoolDocs);

    // Tile encoded pool into contiguous 1M-doc stores (440 MB total, 0 FP32 doc RAM).
    std::vector<std::int8_t> d_sq8_codes(kMaxDocs * kTotalDim);
    std::vector<float> d_sq8_scales(kMaxDocs * sq8.num_blocks());
    std::vector<std::uint8_t> d_packed4(kMaxDocs * 48u);
    for (std::size_t d = 0; d < kMaxDocs; ++d) {
        const std::size_t src = (d * 2654435761ULL) & (kPoolDocs - 1u);
        std::memcpy(d_sq8_codes.data() + d * kTotalDim, pool_sq8_codes.data() + src * kTotalDim,
                    kTotalDim);
        std::memcpy(d_sq8_scales.data() + d * sq8.num_blocks(),
                    pool_sq8_scales.data() + src * sq8.num_blocks(),
                    sq8.num_blocks() * sizeof(float));
        std::memcpy(d_packed4.data() + d * 48u, pool_packed4.data() + src * 48u, 48u);
    }

    std::vector<float> score_buf(kMaxDocs, 0.0f);
    std::vector<std::pair<float, std::uint32_t>> scratch(kMaxDocs);
    std::vector<std::int8_t> q_codes(kTotalDim, 0);
    std::vector<float> q_scales(sq8.num_blocks(), 0.0f);
    std::vector<std::uint32_t> cand_ids(kTopK);
    std::vector<float> cand_scores(kTopK);
    volatile float sink = 0.0f;

    std::printf("\n==============================================================================="
                "====================\n");
    std::printf("Synthetic Scan-Scaling Crossover Microbenchmark (bandwidth/latency ONLY, NOT "
                "retrieval quality)\n");
    std::printf("  dim=%u  queries=%zu  topK=%zu  B2b=392 B/doc  C1c=48 B/doc  C5d=440 B/doc\n",
                kTotalDim, kQueries, kTopK);
    std::printf("-------------------------------------------------------------------------------"
                "--------------------\n");
    std::printf("%9s  %12s  %14s  %12s  %14s  %11s  %11s\n", "N_docs", "B2b_scan_us",
                "B2b+top100_us", "C1c_scan_us", "C5d_rr100_us", "B2b/C1c", "B2b100/C5d");
    std::printf("-------------------------------------------------------------------------------"
                "--------------------\n");

    for (const std::size_t n : kScales) {
        const std::span<const std::int8_t> sq8_c(d_sq8_codes.data(), n * kTotalDim);
        const std::span<const float> sq8_s(d_sq8_scales.data(), n * sq8.num_blocks());
        const std::span<float> scores_n(score_buf.data(), n);

        // Warmup 2 queries per path.
        for (std::size_t w = 0; w < 2; ++w) {
            const float* qv = queries_f32.data() + w * kTotalDim;
            sq8.encode(std::span<const float>(qv, kTotalDim), q_codes, q_scales);
            sq8.score_batch_symmetric(q_codes, q_scales, sq8_c, sq8_s, scores_n);
            simeon::PQInnerProductQuery ipq(pq_mono, qv);
            ipq.inner_product_batch_fastscan_packed4(d_packed4.data(), n, score_buf.data());
            sink = score_buf[0];
        }

        // 1. B2b-SQ8-SDOT scan only (encode query + score_batch_symmetric).
        auto t0 = Clock::now();
        for (std::size_t q = 0; q < kQueries; ++q) {
            const float* qv = queries_f32.data() + q * kTotalDim;
            sq8.encode(std::span<const float>(qv, kTotalDim), q_codes, q_scales);
            sq8.score_batch_symmetric(q_codes, q_scales, sq8_c, sq8_s, scores_n);
            sink = score_buf[q % n];
        }
        const double b2b_scan_us =
            std::chrono::duration<double, std::micro>(Clock::now() - t0).count() / kQueries;

        // 2. B2b-SQ8-SDOT + top-100 partial_sort.
        t0 = Clock::now();
        for (std::size_t q = 0; q < kQueries; ++q) {
            const float* qv = queries_f32.data() + q * kTotalDim;
            sq8.encode(std::span<const float>(qv, kTotalDim), q_codes, q_scales);
            sq8.score_batch_symmetric(q_codes, q_scales, sq8_c, sq8_s, scores_n);
            for (std::size_t d = 0; d < n; ++d)
                scratch[d] = {score_buf[d], static_cast<std::uint32_t>(d)};
            std::partial_sort(scratch.begin(), scratch.begin() + static_cast<std::ptrdiff_t>(kTopK),
                              scratch.begin() + static_cast<std::ptrdiff_t>(n), score_better);
            sink = scratch[0].first;
        }
        const double b2b_top100_us =
            std::chrono::duration<double, std::micro>(Clock::now() - t0).count() / kQueries;

        // 3. C1c-mono-m96-packed4 scan only (PQInnerProductQuery LUT + FastScan packed4).
        t0 = Clock::now();
        for (std::size_t q = 0; q < kQueries; ++q) {
            const float* qv = queries_f32.data() + q * kTotalDim;
            simeon::PQInnerProductQuery ipq(pq_mono, qv);
            ipq.inner_product_batch_fastscan_packed4(d_packed4.data(), n, score_buf.data());
            sink = score_buf[q % n];
        }
        const double c1c_scan_us =
            std::chrono::duration<double, std::micro>(Clock::now() - t0).count() / kQueries;

        // 4. C5d-mono-m96+SQ8-rr100 (FastScan packed4 + top-100 partial_sort + SQ8 gather rerank).
        t0 = Clock::now();
        for (std::size_t q = 0; q < kQueries; ++q) {
            const float* qv = queries_f32.data() + q * kTotalDim;
            simeon::PQInnerProductQuery ipq(pq_mono, qv);
            ipq.inner_product_batch_fastscan_packed4(d_packed4.data(), n, score_buf.data());
            for (std::size_t d = 0; d < n; ++d)
                scratch[d] = {score_buf[d], static_cast<std::uint32_t>(d)};
            std::partial_sort(scratch.begin(), scratch.begin() + static_cast<std::ptrdiff_t>(kTopK),
                              scratch.begin() + static_cast<std::ptrdiff_t>(n), score_better);
            for (std::size_t i = 0; i < kTopK; ++i)
                cand_ids[i] = scratch[i].second;
            sq8.score_gather_asymmetric(std::span<const float>(qv, kTotalDim), sq8_c, sq8_s,
                                        cand_ids, cand_scores);
            for (std::size_t i = 0; i < kTopK; ++i)
                scratch[i].first = cand_scores[i];
            std::sort(scratch.begin(), scratch.begin() + static_cast<std::ptrdiff_t>(kTopK),
                      score_better);
            sink = scratch[0].first;
        }
        const double c5d_rr100_us =
            std::chrono::duration<double, std::micro>(Clock::now() - t0).count() / kQueries;

        std::printf("%9zu  %12.1f  %14.1f  %12.1f  %14.1f  %10.2fx  %10.2fx\n", n, b2b_scan_us,
                    b2b_top100_us, c1c_scan_us, c5d_rr100_us, b2b_scan_us / c1c_scan_us,
                    b2b_top100_us / c5d_rr100_us);
    }
    (void)sink;
    return 0;
}

} // namespace

int main(int argc, char** argv) {
    if (argc > 1 && std::string_view(argv[1]) == "--scale-crossover")
        return run_scale_crossover();

    const std::string fixture_dir = argc > 1 ? argv[1] : "fixtures/scifact";
    const std::string split = argc > 2 ? argv[2] : "dev";
    const std::string model_path = argc > 3 ? argv[3] : "fixtures/potion-base-8m-128.smstat";
    float alpha = 0.45f;
    if (argc > 4) {
        char* end = nullptr;
        const float parsed = std::strtof(argv[4], &end);
        if (end == argv[4] || (end != nullptr && *end != '\0') || !std::isfinite(parsed) ||
            parsed < 0.0f || parsed > 1.0f) {
            std::fprintf(stderr, "Invalid alpha '%s' (expected finite value in [0, 1])\n", argv[4]);
            return 1;
        }
        alpha = parsed;
    }

    constexpr std::uint32_t kLexDim = 256;
    constexpr std::uint32_t kSemDim = 128;
    constexpr std::uint32_t kTotalDim = kLexDim + kSemDim;
    constexpr std::size_t kDepth = 100;
    constexpr std::uint32_t kFp16DocBytes = kTotalDim * sizeof(std::uint16_t);
    const auto sq8 = simeon::geom::SplitBlockSQ8::split2(kLexDim, kSemDim);
    const std::uint32_t kSq8DocBytes =
        kTotalDim + sq8.num_blocks() * static_cast<std::uint32_t>(sizeof(float));

    const auto fixture = simeon::experiment::load_fixture(fixture_dir, split);
    const std::size_t n_docs = fixture.doc_texts.size();
    const std::size_t n_queries = fixture.query_texts.size();
    if (n_docs == 0 || n_queries == 0) {
        std::fprintf(stderr, "Empty fixture: docs=%zu queries=%zu\n", n_docs, n_queries);
        return 1;
    }

    // Build lexical 256d hashed-IDF FWHT + static 128d table.
    simeon::EncoderConfig ecfg = simeon::compact_retrieval_config();
    ecfg.output_dim = kLexDim;
    std::vector<std::string_view> doc_views(n_docs);
    for (std::size_t i = 0; i < n_docs; ++i)
        doc_views[i] = fixture.doc_texts[i];
    const auto idf = simeon::HashedIdf::learn(
        doc_views, ecfg, {.hash_dim = 65536, .scope = simeon::HashedIdfScope::All});
    ecfg.hashed_idf = &idf;
    simeon::Encoder lex_raw(ecfg);
    simeon::embed::HashedEncoderAdapter lex(lex_raw);

    const auto static_tbl = simeon::StaticEmbedding::load(model_path);
    simeon::embed::StaticTokenTableAdapter sem(static_tbl);
    simeon::embed::HybridConcatEncoder hybrid(lex, sem, alpha);

    // Encode both monolithic hybrid vectors AND separate unit-norm channels.
    std::vector<float> d_hyb(n_docs * kTotalDim, 0.0f);
    std::vector<float> q_hyb(n_queries * kTotalDim, 0.0f);
    std::vector<float> d_lex(n_docs * kLexDim, 0.0f);
    std::vector<float> d_sem(n_docs * kSemDim, 0.0f);
    std::vector<float> q_lex(n_queries * kLexDim, 0.0f);
    std::vector<float> q_sem(n_queries * kSemDim, 0.0f);

    for (std::size_t i = 0; i < n_docs; ++i) {
        hybrid.encode(fixture.doc_texts[i],
                      std::span<float>(d_hyb.data() + i * kTotalDim, kTotalDim));
        lex.encode(fixture.doc_texts[i], std::span<float>(d_lex.data() + i * kLexDim, kLexDim));
        sem.encode(fixture.doc_texts[i], std::span<float>(d_sem.data() + i * kSemDim, kSemDim));
    }
    for (std::size_t i = 0; i < n_queries; ++i) {
        hybrid.encode(fixture.query_texts[i],
                      std::span<float>(q_hyb.data() + i * kTotalDim, kTotalDim));
        lex.encode(fixture.query_texts[i], std::span<float>(q_lex.data() + i * kLexDim, kLexDim));
        sem.encode(fixture.query_texts[i], std::span<float>(q_sem.data() + i * kSemDim, kSemDim));
    }

    // Precompute FP16 and SplitBlockSQ8(256, 128) compressed document stores.
    std::vector<std::uint16_t> d_fp16(n_docs * kTotalDim);
    std::vector<std::int8_t> d_sq8_codes(n_docs * kTotalDim);
    std::vector<float> d_sq8_scales(n_docs * sq8.num_blocks());
    for (std::size_t i = 0; i < n_docs; ++i) {
        const float* dv = d_hyb.data() + i * kTotalDim;
        fp16_pack_vec(dv, d_fp16.data() + i * kTotalDim, kTotalDim);
        sq8.encode(std::span<const float>(dv, kTotalDim),
                   std::span<std::int8_t>(d_sq8_codes.data() + i * kTotalDim, kTotalDim),
                   std::span<float>(d_sq8_scales.data() + i * sq8.num_blocks(), sq8.num_blocks()));
    }

    // Subsample up to 16,384 docs for PQ k-means training (deterministic prefix).
    const std::uint32_t n_train = static_cast<std::uint32_t>(std::min<std::size_t>(n_docs, 16384u));
    std::printf("Hybrid PQ Bench: fixture=%s split=%s docs=%zu queries=%zu model=%s alpha=%.2f "
                "n_train=%u\n",
                fixture.name.c_str(), split.c_str(), n_docs, n_queries, model_path.c_str(), alpha,
                n_train);

    // C0: Exact FP32
    std::vector<float> scores(n_queries * n_docs, 0.0f);
    auto t0 = Clock::now();
    for (std::size_t q = 0; q < n_queries; ++q) {
        const float* qv = q_hyb.data() + q * kTotalDim;
        float* srow = scores.data() + q * n_docs;
        std::size_t d = 0;
        for (; d + 4 <= n_docs; d += 4) {
            const float* base = d_hyb.data() + d * kTotalDim;
            simeon::simd::dot4(qv, base, base + kTotalDim, base + 2 * kTotalDim,
                               base + 3 * kTotalDim, srow + d, kTotalDim);
        }
        for (; d < n_docs; ++d)
            srow[d] = simeon::simd::dot(qv, d_hyb.data() + d * kTotalDim, kTotalDim);
    }
    const double t_exact =
        std::chrono::duration<double, std::micro>(Clock::now() - t0).count() / n_queries;
    const auto m_exact = simeon::experiment::evaluate_rankings(
        rank_from_scores(scores, n_queries, n_docs, kDepth), fixture);
    report("C0-exact-fp32", kTotalDim * 4u, kTotalDim * 4u, m_exact, t_exact, m_exact.ndcg_at_10);

    // B1: Exhaustive IEEE-754 FP16 baseline (768 B/doc = 2.00x compression)
    {
        t0 = Clock::now();
        for (std::size_t q = 0; q < n_queries; ++q) {
            const float* qv = q_hyb.data() + q * kTotalDim;
            float* srow = scores.data() + q * n_docs;
            for (std::size_t d = 0; d < n_docs; ++d)
                srow[d] = dot_f32_fp16(qv, d_fp16.data() + d * kTotalDim, kTotalDim);
        }
        const double t_fp16 =
            std::chrono::duration<double, std::micro>(Clock::now() - t0).count() / n_queries;
        report("B1-exact-fp16", kFp16DocBytes, kFp16DocBytes,
               simeon::experiment::evaluate_rankings(
                   rank_from_scores(scores, n_queries, n_docs, kDepth), fixture),
               t_fp16, m_exact.ndcg_at_10);
    }

    // B2: Exhaustive SplitBlockSQ8(256, 128) baseline (384 B + 8 B = 392 B/doc = 3.92x)
    // Uses 1x4 blocked simd::dot4_f32_i8 via SplitBlockSQ8::score_batch_asymmetric.
    {
        t0 = Clock::now();
        for (std::size_t q = 0; q < n_queries; ++q) {
            sq8.score_batch_asymmetric(
                std::span<const float>(q_hyb.data() + q * kTotalDim, kTotalDim), d_sq8_codes,
                d_sq8_scales, std::span<float>(scores.data() + q * n_docs, n_docs));
        }
        const double t_sq8 =
            std::chrono::duration<double, std::micro>(Clock::now() - t0).count() / n_queries;
        report("B2-exact-sq8", kSq8DocBytes, kSq8DocBytes,
               simeon::experiment::evaluate_rankings(
                   rank_from_scores(scores, n_queries, n_docs, kDepth), fixture),
               t_sq8, m_exact.ndcg_at_10);
    }

    // B2b: Exhaustive SplitBlockSQ8(256, 128) symmetric INT8xINT8 SDOT baseline (392 B/doc = 3.92x)
    // Uses 1x4 blocked simd::dot4_i8 (ARMv8.2 SDOT / AVX2) via
    // SplitBlockSQ8::score_batch_symmetric.
    {
        std::vector<std::int8_t> q_codes(kTotalDim);
        std::vector<float> q_scales(sq8.num_blocks());
        t0 = Clock::now();
        for (std::size_t q = 0; q < n_queries; ++q) {
            sq8.encode(std::span<const float>(q_hyb.data() + q * kTotalDim, kTotalDim), q_codes,
                       q_scales);
            sq8.score_batch_symmetric(q_codes, q_scales, d_sq8_codes, d_sq8_scales,
                                      std::span<float>(scores.data() + q * n_docs, n_docs));
        }
        const double t_sq8_sdot =
            std::chrono::duration<double, std::micro>(Clock::now() - t0).count() / n_queries;
        report("B2b-exact-sq8-sdot", kSq8DocBytes, kSq8DocBytes,
               simeon::experiment::evaluate_rankings(
                   rank_from_scores(scores, n_queries, n_docs, kDepth), fixture),
               t_sq8_sdot, m_exact.ndcg_at_10);
    }

    // Shared SQ8 rerank helper using 1x4 blocked SplitBlockSQ8::score_gather_asymmetric.
    auto run_sq8_rerank = [&](const char* rr_label, std::size_t rr_k, std::uint32_t pq_ram_b,
                              std::uint32_t pq_packed_b, double t_fs, double train_ms,
                              std::size_t cb_bytes) {
        const auto tr0 = Clock::now();
        auto rankings = rank_from_scores(scores, n_queries, n_docs, rr_k);
        std::vector<std::uint32_t> cand_ids;
        std::vector<float> cand_scores;
        cand_ids.reserve(rr_k);
        cand_scores.reserve(rr_k);
        for (std::size_t q = 0; q < n_queries; ++q) {
            auto& rq = rankings[q];
            const std::size_t k_eff = rq.size();
            cand_ids.resize(k_eff);
            cand_scores.resize(k_eff);
            for (std::size_t i = 0; i < k_eff; ++i)
                cand_ids[i] = rq[i].second;
            sq8.score_gather_asymmetric(
                std::span<const float>(q_hyb.data() + q * kTotalDim, kTotalDim), d_sq8_codes,
                d_sq8_scales, cand_ids, cand_scores);
            for (std::size_t i = 0; i < k_eff; ++i)
                rq[i].first = cand_scores[i];
            std::sort(rq.begin(), rq.end(), score_better);
        }
        const double t_rr =
            std::chrono::duration<double, std::micro>(Clock::now() - tr0).count() / n_queries;
        report(rr_label, pq_ram_b + kSq8DocBytes, pq_packed_b + kSq8DocBytes,
               simeon::experiment::evaluate_rankings(rankings, fixture), t_fs + t_rr,
               m_exact.ndcg_at_10, train_ms, cb_bytes);
    };

    // C1a/C1b: Monolithic Aligned PQ (m=48, k=16, dsub=8 -> 48B unpacked FP32 LUT, 24B 4-bit
    // FastScan)
    {
        simeon::ProductQuantizer pq({.dim = kTotalDim, .m = 48, .k = 16});
        const auto tt0 = Clock::now();
        pq.train(d_hyb.data(), n_train, 15);
        const double train_ms =
            std::chrono::duration<double, std::milli>(Clock::now() - tt0).count();
        const std::size_t cb_bytes = pq.codebooks().size() * sizeof(float);

        std::vector<std::uint8_t> codes(n_docs * 48);
        pq.encode_batch(d_hyb.data(), static_cast<std::uint32_t>(n_docs), codes.data());
        std::vector<std::uint8_t> packed(n_docs * 24);
        simeon::pack_pq_codes_4bit(codes.data(), packed.data(), 48, n_docs);

        t0 = Clock::now();
        for (std::size_t q = 0; q < n_queries; ++q) {
            simeon::PQInnerProductQuery ipq(pq, q_hyb.data() + q * kTotalDim);
            ipq.inner_product_batch(codes.data(), n_docs, scores.data() + q * n_docs);
        }
        const double t_lut =
            std::chrono::duration<double, std::micro>(Clock::now() - t0).count() / n_queries;
        report("C1a-mono-m48-fp32lut", 48, 24,
               simeon::experiment::evaluate_rankings(
                   rank_from_scores(scores, n_queries, n_docs, kDepth), fixture),
               t_lut, m_exact.ndcg_at_10, train_ms, cb_bytes);

        t0 = Clock::now();
        for (std::size_t q = 0; q < n_queries; ++q) {
            simeon::PQInnerProductQuery ipq(pq, q_hyb.data() + q * kTotalDim);
            ipq.inner_product_batch_fastscan_packed4(packed.data(), n_docs,
                                                     scores.data() + q * n_docs);
        }
        const double t_fs =
            std::chrono::duration<double, std::micro>(Clock::now() - t0).count() / n_queries;
        report("C1b-mono-m48-fastscan", 24, 24,
               simeon::experiment::evaluate_rankings(
                   rank_from_scores(scores, n_queries, n_docs, kDepth), fixture),
               t_fs, m_exact.ndcg_at_10, train_ms, cb_bytes);
    }

    // C1c + C5d: Monolithic Aligned PQ matched-byte control (m=96, k=16 -> 48B true 4-bit RAM)
    {
        simeon::ProductQuantizer pq({.dim = kTotalDim, .m = 96, .k = 16});
        const auto tt0 = Clock::now();
        pq.train(d_hyb.data(), n_train, 15);
        const double train_ms =
            std::chrono::duration<double, std::milli>(Clock::now() - tt0).count();
        const std::size_t cb_bytes = pq.codebooks().size() * sizeof(float);

        std::vector<std::uint8_t> codes(n_docs * 96);
        pq.encode_batch(d_hyb.data(), static_cast<std::uint32_t>(n_docs), codes.data());
        std::vector<std::uint8_t> packed(n_docs * 48);
        simeon::pack_pq_codes_4bit(codes.data(), packed.data(), 96, n_docs);

        t0 = Clock::now();
        for (std::size_t q = 0; q < n_queries; ++q) {
            simeon::PQInnerProductQuery ipq(pq, q_hyb.data() + q * kTotalDim);
            ipq.inner_product_batch_fastscan_packed4(packed.data(), n_docs,
                                                     scores.data() + q * n_docs);
        }
        const double t_fs =
            std::chrono::duration<double, std::micro>(Clock::now() - t0).count() / n_queries;
        report("C1c-mono-m96-fastscan", 48, 48,
               simeon::experiment::evaluate_rankings(
                   rank_from_scores(scores, n_queries, n_docs, kDepth), fixture),
               t_fs, m_exact.ndcg_at_10, train_ms, cb_bytes);
        run_sq8_rerank("C5d-mono-m96+sq8-rr100", 100, 48, 48, t_fs, train_ms, cb_bytes);
    }

    // Helper for Split-Block Dual-FastScan (true 4-bit packed RAM, optional semantic FWHT rotation,
    // and optional SQ8/FP16/FP32 rerank controls).
    auto run_split = [&](const char* label, std::uint32_t m_lex, std::uint32_t m_sem,
                         bool rotate_sem, bool do_rerank_suite,
                         const char* sq8_rr100_control_label = nullptr) {
        std::vector<float> ds = d_sem;
        if (rotate_sem) {
            for (std::size_t i = 0; i < n_docs; ++i) {
                simeon::geom::fwht_rotate_inplace(ds.data() + i * kSemDim, kSemDim,
                                                  0x5EED123456789ABCULL);
            }
        }
        simeon::ProductQuantizer pq_l({.dim = kLexDim, .m = m_lex, .k = 16});
        simeon::ProductQuantizer pq_s({.dim = kSemDim, .m = m_sem, .k = 16});
        const auto tt0 = Clock::now();
        pq_l.train(d_lex.data(), n_train, 15);
        pq_s.train(ds.data(), n_train, 15);
        const double train_ms =
            std::chrono::duration<double, std::milli>(Clock::now() - tt0).count();
        const std::size_t cb_bytes =
            (pq_l.codebooks().size() + pq_s.codebooks().size()) * sizeof(float);

        std::vector<std::uint8_t> c_l(n_docs * m_lex);
        std::vector<std::uint8_t> c_s(n_docs * m_sem);
        pq_l.encode_batch(d_lex.data(), static_cast<std::uint32_t>(n_docs), c_l.data());
        pq_s.encode_batch(ds.data(), static_cast<std::uint32_t>(n_docs), c_s.data());

        std::vector<std::uint8_t> p_l(n_docs * (m_lex / 2u));
        std::vector<std::uint8_t> p_s(n_docs * (m_sem / 2u));
        simeon::pack_pq_codes_4bit(c_l.data(), p_l.data(), m_lex, n_docs);
        simeon::pack_pq_codes_4bit(c_s.data(), p_s.data(), m_sem, n_docs);

        std::vector<float> tmp_l(n_docs), tmp_s(n_docs), q_rot(kSemDim);
        t0 = Clock::now();
        for (std::size_t q = 0; q < n_queries; ++q) {
            const float* qsv = q_sem.data() + q * kSemDim;
            if (rotate_sem) {
                std::copy(qsv, qsv + kSemDim, q_rot.data());
                simeon::geom::fwht_rotate_inplace(q_rot.data(), kSemDim, 0x5EED123456789ABCULL);
                qsv = q_rot.data();
            }
            simeon::PQInnerProductQuery ql(pq_l, q_lex.data() + q * kLexDim);
            simeon::PQInnerProductQuery qsem(pq_s, qsv);
            ql.inner_product_batch_fastscan_packed4(p_l.data(), n_docs, tmp_l.data());
            qsem.inner_product_batch_fastscan_packed4(p_s.data(), n_docs, tmp_s.data());
            float* out = scores.data() + q * n_docs;
            for (std::size_t d = 0; d < n_docs; ++d)
                out[d] = (1.0f - alpha) * tmp_l[d] + alpha * tmp_s[d];
        }
        const double t_fs =
            std::chrono::duration<double, std::micro>(Clock::now() - t0).count() / n_queries;
        const std::uint32_t packed_b = (m_lex + m_sem) / 2u;
        const auto base_rankings = rank_from_scores(scores, n_queries, n_docs, kDepth);
        report(label, packed_b, packed_b,
               simeon::experiment::evaluate_rankings(base_rankings, fixture), t_fs,
               m_exact.ndcg_at_10, train_ms, cb_bytes);

        if (sq8_rr100_control_label != nullptr) {
            run_sq8_rerank(sq8_rr100_control_label, 100, packed_b, packed_b, t_fs, train_ms,
                           cb_bytes);
        }

        if (!do_rerank_suite)
            return;

        // Rerank helper for FP16/FP32 stores.
        auto run_rerank = [&](const char* rr_label, std::size_t rr_k, std::uint32_t store_bytes,
                              auto&& rescore_doc) {
            const auto tr0 = Clock::now();
            auto rankings = rank_from_scores(scores, n_queries, n_docs, rr_k);
            for (std::size_t q = 0; q < n_queries; ++q) {
                for (auto& [sc, did] : rankings[q])
                    sc = rescore_doc(q, static_cast<std::size_t>(did));
                std::sort(rankings[q].begin(), rankings[q].end(), score_better);
            }
            const double t_rr =
                std::chrono::duration<double, std::micro>(Clock::now() - tr0).count() / n_queries;
            report(rr_label, packed_b + store_bytes, packed_b + store_bytes,
                   simeon::experiment::evaluate_rankings(rankings, fixture), t_fs + t_rr,
                   m_exact.ndcg_at_10, train_ms, cb_bytes);
        };

        auto rescore_fp16 = [&](std::size_t q, std::size_t did) noexcept {
            return dot_f32_fp16(q_hyb.data() + q * kTotalDim, d_fp16.data() + did * kTotalDim,
                                kTotalDim);
        };
        auto rescore_fp32 = [&](std::size_t q, std::size_t did) noexcept {
            return simeon::simd::dot(q_hyb.data() + q * kTotalDim, d_hyb.data() + did * kTotalDim,
                                     kTotalDim);
        };

        run_sq8_rerank("C5a-rr50", 50, packed_b, packed_b, t_fs, train_ms, cb_bytes);
        run_sq8_rerank("C5a-split-m96-rot+sq8-rr100", 100, packed_b, packed_b, t_fs, train_ms,
                       cb_bytes);
        run_sq8_rerank("C5a-rr200", 200, packed_b, packed_b, t_fs, train_ms, cb_bytes);
        run_rerank("C5b-split-m96-rot+fp16-rr100", 100, kFp16DocBytes, rescore_fp16);
        run_rerank("C5c-split-m96-rot+fp32-rr100", 100, kTotalDim * 4u, rescore_fp32);
    };

    run_split("C2-split-m48-fastscan", 32, 16, false, false);
    run_split("C3-split-m48-rot-fs", 32, 16, true, false);
    run_split("C4a-split-m96-unrot-fs", 64, 32, false, false, "C5e-split-m96-unrot+sq8-rr100");
    run_split("C4b-split-m96-rot-fs", 64, 32, true, true);
    return 0;
}
