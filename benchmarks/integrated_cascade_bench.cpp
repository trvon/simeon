// Phase 9 Integrated Quality x Latency x Memory Cascade Benchmark.
//
// Evaluates the compressed retrieval pillar (C5d-mono-m96+SQ8 and
// C5a-split-m96-rot+SQ8, using true 4-bit nibble-packed FastScan +
// geom::SplitBlockSQ8) integrated end-to-end with the precision pillar
// (P2 exact BM25 + public simeon::convex_fuse_z fusion, both top-100
// shortlist rerank and top-100 union with exact SQ8 cross-rescoring).
//
// Configurations (hyb-384-32m-128s-cw, alpha=0.55, BM25 k1=1.2 b=0.75, w=0.45):
//   E0-exact-fp32    : Exact FP32 hybrid cosine (1536 B/doc vector RAM)
//   E1-bm25-only     : Standalone simeon::Bm25Index
//   E2-fp32+P2-rr100 : Exact FP32 top-100 reranked with BM25 convex_fuse_z
//   E3-fp32+P2-union : Exact FP32 top-100 U BM25 top-100 + exact cross-rescore
//   E4-C5d+P2-rr100  : mono-m96 packed4 (48B) + SplitBlockSQ8 (392B) + BM25 rr100 (0 FP32)
//   E5-C5a+P2-rr100  : split-m96-rot packed4 (48B) + SplitBlockSQ8 (392B) + BM25 rr100 (0 FP32)
//   E6-C5d+P2-union  : C5d top-100 U BM25 top-100 + SQ8 cross-rescore + convex_fuse_z (0 FP32)
//   E7-C5a+P2-union  : C5a top-100 U BM25 top-100 + SQ8 cross-rescore + convex_fuse_z (0 FP32)
//   E8-SQ8-SDOT+P2-union : Exhaustive symmetric SplitBlockSQ8 (392B, 0 FP32, 0 PQ) top-100 U
//                          BM25 top-100 + exact SQ8 symmetric cross-rescore + convex_fuse_z

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#if defined(__APPLE__) || defined(__linux__)
#include <sys/resource.h>
#endif

#include "simeon/bm25.hpp"
#include "simeon/embed/hashed_encoder.hpp"
#include "simeon/embed/hybrid.hpp"
#include "simeon/embed/token_table.hpp"
#include "simeon/fusion.hpp"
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
using simeon::experiment::Fixture;
using simeon::experiment::Metrics;
using simeon::experiment::QueryMetrics;
using simeon::experiment::Ranking;

constexpr std::uint32_t kLexDim = 256;
constexpr std::uint32_t kSemDim = 128;
constexpr std::uint32_t kTotalDim = kLexDim + kSemDim;
constexpr std::size_t kDepth = 100;
constexpr std::uint64_t kSemRotSeed = 0x5EED123456789ABCULL;
constexpr double kMiB = 1024.0 * 1024.0;
constexpr double kNonInferiorityMargin = -0.005;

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

void top_k_from_row(const float* row, std::size_t n_docs, std::size_t depth,
                    std::vector<std::pair<float, std::uint32_t>>& scratch, Ranking& out) {
    const std::size_t k = std::min(depth, n_docs);
    scratch.resize(n_docs);
    for (std::size_t d = 0; d < n_docs; ++d)
        scratch[d] = {row[d], static_cast<std::uint32_t>(d)};
    std::partial_sort(scratch.begin(), scratch.begin() + static_cast<std::ptrdiff_t>(k),
                      scratch.end(), score_better);
    out.assign(scratch.begin(), scratch.begin() + static_cast<std::ptrdiff_t>(k));
}

void fuse_two_legs_z(std::span<const float> vec_scores, std::span<const float> bm25_scores,
                     float bm25_w, std::vector<float>& fused_out) {
    const std::size_t m = vec_scores.size();
    fused_out.resize(m);
    const std::array<std::span<const float>, 2> legs = {vec_scores, bm25_scores};
    const std::array<float, 2> weights = {1.0f - bm25_w, bm25_w};
    simeon::convex_fuse_z(legs, weights, std::span<float>(fused_out.data(), m));
}

void score_fp32_query(const float* qv, const float* d_hyb, std::size_t n_docs,
                      float* out_scores) noexcept {
    std::size_t d = 0;
    for (; d + 4 <= n_docs; d += 4) {
        const float* base = d_hyb + d * kTotalDim;
        simeon::simd::dot4(qv, base, base + kTotalDim, base + 2 * kTotalDim, base + 3 * kTotalDim,
                           out_scores + d, kTotalDim);
    }
    for (; d < n_docs; ++d)
        out_scores[d] = simeon::simd::dot(qv, d_hyb + d * kTotalDim, kTotalDim);
}

// Single-pass split-channel query encoding matching HybridConcatEncoder::encode exactly.
void encode_split_and_hybrid(const simeon::embed::HashedEncoderAdapter& lex,
                             const simeon::embed::StaticTokenTableAdapter& sem,
                             std::string_view text, float scale_lex, float scale_sem,
                             std::span<float> q_lex, std::span<float> q_sem,
                             std::span<float> q_hyb) {
    std::memset(q_lex.data(), 0, q_lex.size() * sizeof(float));
    std::memset(q_sem.data(), 0, q_sem.size() * sizeof(float));
    std::memset(q_hyb.data(), 0, q_hyb.size() * sizeof(float));

    const bool ok1 = lex.encode(text, q_lex);
    if (ok1) {
        for (std::uint32_t i = 0; i < kLexDim; ++i)
            q_hyb[i] = q_lex[i] * scale_lex;
    }
    const bool ok2 = sem.encode(text, q_sem);
    if (ok2) {
        for (std::uint32_t i = 0; i < kSemDim; ++i)
            q_hyb[kLexDim + i] = q_sem[i] * scale_sem;
    }
    if (ok1 || ok2)
        simeon::simd::l2_normalize(q_hyb.data(), kTotalDim);
}

std::size_t peak_rss_bytes() noexcept {
#if defined(__APPLE__) || defined(__linux__)
    struct rusage ru{};
    if (getrusage(RUSAGE_SELF, &ru) != 0)
        return 0;
#if defined(__APPLE__)
    return static_cast<std::size_t>(ru.ru_maxrss);
#else
    return static_cast<std::size_t>(ru.ru_maxrss) * 1024u;
#endif
#else
    return 0;
#endif
}

std::size_t estimate_static_table_ram_bytes(const simeon::StaticEmbedding& tbl,
                                            std::size_t file_bytes) noexcept {
    const std::size_t vocab = tbl.vocab_size();
    std::size_t hash_cap = 16;
    const std::size_t target = vocab * 2u;
    while (hash_cap < target)
        hash_cap <<= 1u;
    // FlatVocabMap::Slot is {uint32_t hash; uint32_t id;} = 8 bytes; token_offsets_ is (vocab+1)*4.
    const std::size_t hash_bytes = hash_cap * 8u;
    const std::size_t offsets_bytes = (vocab + 1u) * sizeof(std::uint32_t);
    return file_bytes + hash_bytes + offsets_bytes;
}

double percentile_sorted(const std::vector<double>& sorted, double p) noexcept {
    if (sorted.empty())
        return 0.0;
    const std::size_t n = sorted.size();
    const std::size_t rank = static_cast<std::size_t>(std::ceil(p * static_cast<double>(n)));
    const std::size_t idx = (rank == 0) ? 0u : std::min(n - 1u, rank - 1u);
    return sorted[idx];
}

// Deterministic SplitMix64 PRNG for paired bootstrap.
struct SplitMix64 {
    std::uint64_t state;
    explicit SplitMix64(std::uint64_t seed) noexcept : state(seed) {}
    std::uint64_t next() noexcept {
        std::uint64_t z = (state += 0x9E3779B97F4A7C15ULL);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31);
    }
};

struct BootstrapStats {
    double delta_ndcg = 0.0;
    double ci_lo = 0.0;
    double ci_hi = 0.0;
    double l05 = 0.0; // One-sided 95% lower bound (5th percentile) for non-inferiority.
    double p_value = 1.0;
};

// Two-sided paired bootstrap test (shift-to-null) + 95% percentile CI + one-sided L_05.
BootstrapStats paired_bootstrap_ndcg(const std::vector<QueryMetrics>& base,
                                     const std::vector<QueryMetrics>& cand,
                                     std::uint32_t n_resamples, std::uint64_t seed) {
    BootstrapStats out;
    const std::size_t n = base.size();
    if (n == 0 || cand.size() != n)
        return out;

    std::vector<double> diffs(n);
    double sum = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        diffs[i] = cand[i].ndcg_at_10 - base[i].ndcg_at_10;
        sum += diffs[i];
    }
    const double obs = sum / static_cast<double>(n);
    out.delta_ndcg = obs;
    if (n_resamples == 0) {
        out.ci_lo = obs;
        out.ci_hi = obs;
        out.l05 = obs;
        out.p_value = 1.0;
        return out;
    }

    std::vector<double> boot_means(n_resamples);
    SplitMix64 rng(seed);
    std::uint32_t extreme = 0;
    const double abs_obs = std::abs(obs);
    for (std::uint32_t b = 0; b < n_resamples; ++b) {
        double b_sum = 0.0;
        for (std::size_t i = 0; i < n; ++i) {
            const std::size_t idx = static_cast<std::size_t>(rng.next() % n);
            b_sum += diffs[idx];
        }
        const double b_mean = b_sum / static_cast<double>(n);
        boot_means[b] = b_mean;
        if (abs_obs > 1e-12 && std::abs(b_mean - obs) >= abs_obs - 1e-15)
            ++extreme;
    }

    std::sort(boot_means.begin(), boot_means.end());
    const std::size_t lo_idx =
        static_cast<std::size_t>(std::floor(0.025 * static_cast<double>(n_resamples)));
    const std::size_t l05_idx =
        static_cast<std::size_t>(std::floor(0.05 * static_cast<double>(n_resamples)));
    const std::size_t hi_idx = std::min<std::size_t>(
        n_resamples - 1u,
        static_cast<std::size_t>(std::floor(0.975 * static_cast<double>(n_resamples))));
    out.ci_lo = boot_means[lo_idx];
    out.l05 = boot_means[l05_idx];
    out.ci_hi = boot_means[hi_idx];
    out.p_value = abs_obs <= 1e-12
                      ? 1.0
                      : static_cast<double>(extreme + 1u) / static_cast<double>(n_resamples + 1u);
    return out;
}

struct LatencySummary {
    double retr_mean_us = 0.0;
    double e2e_mean_us = 0.0;
    double e2e_p50_us = 0.0;
    double e2e_p95_us = 0.0;
};

LatencySummary summarize_latencies(const std::vector<double>& retr_us,
                                   const std::vector<double>& e2e_us) {
    LatencySummary out;
    if (e2e_us.empty())
        return out;
    double sum_r = 0.0;
    double sum_e = 0.0;
    for (double v : retr_us)
        sum_r += v;
    for (double v : e2e_us)
        sum_e += v;
    out.retr_mean_us = sum_r / static_cast<double>(retr_us.size());
    out.e2e_mean_us = sum_e / static_cast<double>(e2e_us.size());
    std::vector<double> sorted_e = e2e_us;
    std::sort(sorted_e.begin(), sorted_e.end());
    out.e2e_p50_us = percentile_sorted(sorted_e, 0.50);
    out.e2e_p95_us = percentile_sorted(sorted_e, 0.95);
    return out;
}

struct RunOutput {
    std::vector<Ranking> rankings;
    LatencySummary lat;
    double avg_union_size = 0.0;
};

struct ConfigResult {
    std::string name;
    Metrics metrics;
    std::vector<QueryMetrics> per_query;
    LatencySummary lat;
    double avg_union_size = 0.0;
    std::size_t vec_bytes = 0;
    std::size_t bm25_bytes = 0;
    std::size_t table_bytes = 0;
    std::size_t index_bytes() const noexcept { return vec_bytes + bm25_bytes; }
    std::size_t total_bytes() const noexcept { return vec_bytes + bm25_bytes + table_bytes; }
};

using HybridEncoder = simeon::embed::HybridConcatEncoder<simeon::embed::HashedEncoderAdapter,
                                                         simeon::embed::StaticTokenTableAdapter>;

// E0: Exact FP32 hybrid cosine.
RunOutput run_e0_exact_fp32(const HybridEncoder& hybrid, const std::vector<float>& d_hyb,
                            const std::vector<std::string>& query_texts, std::size_t n_docs,
                            std::uint32_t warmup) {
    const std::size_t n_queries = query_texts.size();
    RunOutput res;
    res.rankings.resize(n_queries);
    std::vector<float> q_vec(kTotalDim, 0.0f);
    std::vector<float> score_buf(n_docs, 0.0f);
    std::vector<std::pair<float, std::uint32_t>> scratch(n_docs);
    std::vector<double> retr_us(n_queries, 0.0);
    std::vector<double> e2e_us(n_queries, 0.0);

    auto exec_once = [&](bool record_time) {
        for (std::size_t q = 0; q < n_queries; ++q) {
            const auto t0 = Clock::now();
            hybrid.encode(query_texts[q], std::span<float>(q_vec.data(), kTotalDim));
            const auto t1 = Clock::now();
            score_fp32_query(q_vec.data(), d_hyb.data(), n_docs, score_buf.data());
            top_k_from_row(score_buf.data(), n_docs, kDepth, scratch, res.rankings[q]);
            if (record_time) {
                const auto t2 = Clock::now();
                retr_us[q] = std::chrono::duration<double, std::micro>(t2 - t1).count();
                e2e_us[q] = std::chrono::duration<double, std::micro>(t2 - t0).count();
            }
        }
    };

    for (std::uint32_t w = 0; w < warmup; ++w)
        exec_once(false);
    exec_once(true);
    res.lat = summarize_latencies(retr_us, e2e_us);
    return res;
}

// E1: Standalone exact BM25.
RunOutput run_e1_bm25_only(const simeon::Bm25Index& bm25,
                           const std::vector<std::string>& query_texts, std::size_t n_docs,
                           std::uint32_t warmup) {
    const std::size_t n_queries = query_texts.size();
    RunOutput res;
    res.rankings.resize(n_queries);
    std::vector<float> bm25_buf(n_docs, 0.0f);
    std::vector<std::pair<float, std::uint32_t>> scratch(n_docs);
    std::vector<double> retr_us(n_queries, 0.0);
    std::vector<double> e2e_us(n_queries, 0.0);

    auto exec_once = [&](bool record_time) {
        for (std::size_t q = 0; q < n_queries; ++q) {
            const auto t0 = Clock::now();
            bm25.score(query_texts[q], bm25_buf);
            top_k_from_row(bm25_buf.data(), n_docs, kDepth, scratch, res.rankings[q]);
            if (record_time) {
                const auto t1 = Clock::now();
                const double dt = std::chrono::duration<double, std::micro>(t1 - t0).count();
                retr_us[q] = dt;
                e2e_us[q] = dt;
            }
        }
    };

    for (std::uint32_t w = 0; w < warmup; ++w)
        exec_once(false);
    exec_once(true);
    res.lat = summarize_latencies(retr_us, e2e_us);
    return res;
}

// E2: Exact FP32 top-100 reranked with BM25 convex_fuse_z.
RunOutput run_e2_fp32_p2_rr100(const HybridEncoder& hybrid, const std::vector<float>& d_hyb,
                               const simeon::Bm25Index& bm25,
                               const std::vector<std::string>& query_texts, std::size_t n_docs,
                               float bm25_w, std::uint32_t warmup) {
    const std::size_t n_queries = query_texts.size();
    RunOutput res;
    res.rankings.resize(n_queries);
    std::vector<float> q_vec(kTotalDim, 0.0f);
    std::vector<float> vec_buf(n_docs, 0.0f);
    std::vector<float> bm25_buf(n_docs, 0.0f);
    std::vector<std::pair<float, std::uint32_t>> scratch(n_docs);
    Ranking vec_top;
    std::vector<float> v_cand;
    std::vector<float> b_cand;
    std::vector<float> fused_cand;
    v_cand.reserve(kDepth);
    b_cand.reserve(kDepth);
    fused_cand.reserve(kDepth);
    std::vector<double> retr_us(n_queries, 0.0);
    std::vector<double> e2e_us(n_queries, 0.0);

    auto exec_once = [&](bool record_time) {
        for (std::size_t q = 0; q < n_queries; ++q) {
            const auto t0 = Clock::now();
            hybrid.encode(query_texts[q], std::span<float>(q_vec.data(), kTotalDim));
            const auto t1 = Clock::now();

            score_fp32_query(q_vec.data(), d_hyb.data(), n_docs, vec_buf.data());
            top_k_from_row(vec_buf.data(), n_docs, kDepth, scratch, vec_top);
            bm25.score(query_texts[q], bm25_buf);

            const std::size_t m = vec_top.size();
            v_cand.resize(m);
            b_cand.resize(m);
            for (std::size_t i = 0; i < m; ++i) {
                v_cand[i] = vec_top[i].first;
                b_cand[i] = bm25_buf[vec_top[i].second];
            }
            fuse_two_legs_z(v_cand, b_cand, bm25_w, fused_cand);

            auto& out = res.rankings[q];
            out.resize(m);
            for (std::size_t i = 0; i < m; ++i)
                out[i] = {fused_cand[i], vec_top[i].second};
            std::sort(out.begin(), out.end(), score_better);

            if (record_time) {
                const auto t2 = Clock::now();
                retr_us[q] = std::chrono::duration<double, std::micro>(t2 - t1).count();
                e2e_us[q] = std::chrono::duration<double, std::micro>(t2 - t0).count();
            }
        }
    };

    for (std::uint32_t w = 0; w < warmup; ++w)
        exec_once(false);
    exec_once(true);
    res.lat = summarize_latencies(retr_us, e2e_us);
    return res;
}

// E3: Exact FP32 top-100 U BM25 top-100 (<= 200 docs) with exact cross-rescoring + convex_fuse_z.
RunOutput run_e3_fp32_p2_union(const HybridEncoder& hybrid, const std::vector<float>& d_hyb,
                               const simeon::Bm25Index& bm25,
                               const std::vector<std::string>& query_texts, std::size_t n_docs,
                               float bm25_w, std::uint32_t warmup) {
    const std::size_t n_queries = query_texts.size();
    RunOutput res;
    res.rankings.resize(n_queries);
    std::vector<float> q_vec(kTotalDim, 0.0f);
    std::vector<float> vec_buf(n_docs, 0.0f);
    std::vector<float> bm25_buf(n_docs, 0.0f);
    std::vector<std::pair<float, std::uint32_t>> scratch(n_docs);
    Ranking vec_top;
    Ranking bm25_top;
    std::vector<std::uint32_t> seen_stamp(n_docs, 0);
    std::uint32_t stamp = 0;
    std::vector<std::uint32_t> union_ids;
    std::vector<float> v_cand;
    std::vector<float> b_cand;
    std::vector<float> fused_cand;
    union_ids.reserve(kDepth * 2u);
    v_cand.reserve(kDepth * 2u);
    b_cand.reserve(kDepth * 2u);
    fused_cand.reserve(kDepth * 2u);
    std::vector<double> retr_us(n_queries, 0.0);
    std::vector<double> e2e_us(n_queries, 0.0);

    std::size_t total_union = 0;
    auto exec_once = [&](bool record_time) {
        total_union = 0;
        for (std::size_t q = 0; q < n_queries; ++q) {
            const auto t0 = Clock::now();
            hybrid.encode(query_texts[q], std::span<float>(q_vec.data(), kTotalDim));
            const auto t1 = Clock::now();

            score_fp32_query(q_vec.data(), d_hyb.data(), n_docs, vec_buf.data());
            top_k_from_row(vec_buf.data(), n_docs, kDepth, scratch, vec_top);
            bm25.score(query_texts[q], bm25_buf);
            top_k_from_row(bm25_buf.data(), n_docs, kDepth, scratch, bm25_top);

            ++stamp;
            union_ids.clear();
            for (const auto& [sc, did] : vec_top) {
                (void)sc;
                if (seen_stamp[did] != stamp) {
                    seen_stamp[did] = stamp;
                    union_ids.push_back(did);
                }
            }
            for (const auto& [sc, did] : bm25_top) {
                (void)sc;
                if (seen_stamp[did] != stamp) {
                    seen_stamp[did] = stamp;
                    union_ids.push_back(did);
                }
            }

            const std::size_t m = union_ids.size();
            total_union += m;
            v_cand.resize(m);
            b_cand.resize(m);
            for (std::size_t i = 0; i < m; ++i) {
                const std::uint32_t did = union_ids[i];
                v_cand[i] = vec_buf[did];
                b_cand[i] = bm25_buf[did];
            }
            fuse_two_legs_z(v_cand, b_cand, bm25_w, fused_cand);

            auto& out = res.rankings[q];
            out.resize(m);
            for (std::size_t i = 0; i < m; ++i)
                out[i] = {fused_cand[i], union_ids[i]};
            const std::size_t k = std::min(kDepth, m);
            std::partial_sort(out.begin(), out.begin() + static_cast<std::ptrdiff_t>(k), out.end(),
                              score_better);
            out.resize(k);

            if (record_time) {
                const auto t2 = Clock::now();
                retr_us[q] = std::chrono::duration<double, std::micro>(t2 - t1).count();
                e2e_us[q] = std::chrono::duration<double, std::micro>(t2 - t0).count();
            }
        }
    };

    for (std::uint32_t w = 0; w < warmup; ++w)
        exec_once(false);
    exec_once(true);
    res.lat = summarize_latencies(retr_us, e2e_us);
    res.avg_union_size = static_cast<double>(total_union) / static_cast<double>(n_queries);
    return res;
}

// E4: C5d (mono-m96 packed4 + SplitBlockSQ8) top-100 rerank + BM25 convex_fuse_z (ZERO FP32 docs).
RunOutput run_e4_c5d_p2_rr100(const HybridEncoder& hybrid, const simeon::ProductQuantizer& pq_mono,
                              const std::vector<std::uint8_t>& packed_mono,
                              const simeon::geom::SplitBlockSQ8& sq8,
                              const std::vector<std::int8_t>& d_sq8_codes,
                              const std::vector<float>& d_sq8_scales, const simeon::Bm25Index& bm25,
                              const std::vector<std::string>& query_texts, std::size_t n_docs,
                              float bm25_w, std::uint32_t warmup) {
    const std::size_t n_queries = query_texts.size();
    RunOutput res;
    res.rankings.resize(n_queries);
    std::vector<float> q_vec(kTotalDim, 0.0f);
    std::vector<float> pq_buf(n_docs, 0.0f);
    std::vector<float> bm25_buf(n_docs, 0.0f);
    std::vector<std::pair<float, std::uint32_t>> scratch(n_docs);
    Ranking pq_top;
    std::vector<std::uint32_t> cand_ids;
    std::vector<float> sq8_cand;
    std::vector<float> b_cand;
    std::vector<float> fused_cand;
    cand_ids.reserve(kDepth);
    sq8_cand.reserve(kDepth);
    b_cand.reserve(kDepth);
    fused_cand.reserve(kDepth);
    std::vector<double> retr_us(n_queries, 0.0);
    std::vector<double> e2e_us(n_queries, 0.0);

    auto exec_once = [&](bool record_time) {
        for (std::size_t q = 0; q < n_queries; ++q) {
            const auto t0 = Clock::now();
            hybrid.encode(query_texts[q], std::span<float>(q_vec.data(), kTotalDim));
            const auto t1 = Clock::now();

            const float* qv = q_vec.data();
            simeon::PQInnerProductQuery ipq(pq_mono, qv);
            ipq.inner_product_batch_fastscan_packed4(packed_mono.data(), n_docs, pq_buf.data());
            top_k_from_row(pq_buf.data(), n_docs, kDepth, scratch, pq_top);

            const std::size_t m = pq_top.size();
            cand_ids.resize(m);
            sq8_cand.resize(m);
            b_cand.resize(m);
            for (std::size_t i = 0; i < m; ++i)
                cand_ids[i] = pq_top[i].second;

            sq8.score_gather_asymmetric(std::span<const float>(qv, kTotalDim), d_sq8_codes,
                                        d_sq8_scales, cand_ids, sq8_cand);
            bm25.score(query_texts[q], bm25_buf);
            for (std::size_t i = 0; i < m; ++i)
                b_cand[i] = bm25_buf[cand_ids[i]];

            fuse_two_legs_z(sq8_cand, b_cand, bm25_w, fused_cand);

            auto& out = res.rankings[q];
            out.resize(m);
            for (std::size_t i = 0; i < m; ++i)
                out[i] = {fused_cand[i], cand_ids[i]};
            std::sort(out.begin(), out.end(), score_better);

            if (record_time) {
                const auto t2 = Clock::now();
                retr_us[q] = std::chrono::duration<double, std::micro>(t2 - t1).count();
                e2e_us[q] = std::chrono::duration<double, std::micro>(t2 - t0).count();
            }
        }
    };

    for (std::uint32_t w = 0; w < warmup; ++w)
        exec_once(false);
    exec_once(true);
    res.lat = summarize_latencies(retr_us, e2e_us);
    return res;
}

// E5: C5a (split-m96-rot packed4 + SplitBlockSQ8) top-100 rerank + BM25 convex_fuse_z (0 FP32).
RunOutput run_e5_c5a_p2_rr100(
    const simeon::embed::HashedEncoderAdapter& lex,
    const simeon::embed::StaticTokenTableAdapter& sem, const simeon::ProductQuantizer& pq_l,
    const simeon::ProductQuantizer& pq_s, const std::vector<std::uint8_t>& packed_l,
    const std::vector<std::uint8_t>& packed_s, const simeon::geom::SplitBlockSQ8& sq8,
    const std::vector<std::int8_t>& d_sq8_codes, const std::vector<float>& d_sq8_scales,
    const simeon::Bm25Index& bm25, const std::vector<std::string>& query_texts, std::size_t n_docs,
    float alpha, float bm25_w, std::uint32_t warmup) {
    const std::size_t n_queries = query_texts.size();
    const float scale_lex = std::sqrt(1.0f - alpha);
    const float scale_sem = std::sqrt(alpha);
    RunOutput res;
    res.rankings.resize(n_queries);
    std::vector<float> q_lex(kLexDim, 0.0f);
    std::vector<float> q_sem(kSemDim, 0.0f);
    std::vector<float> q_hyb(kTotalDim, 0.0f);
    std::vector<float> q_rot(kSemDim, 0.0f);
    std::vector<float> tmp_l(n_docs, 0.0f);
    std::vector<float> tmp_s(n_docs, 0.0f);
    std::vector<float> pq_buf(n_docs, 0.0f);
    std::vector<float> bm25_buf(n_docs, 0.0f);
    std::vector<std::pair<float, std::uint32_t>> scratch(n_docs);
    Ranking pq_top;
    std::vector<std::uint32_t> cand_ids;
    std::vector<float> sq8_cand;
    std::vector<float> b_cand;
    std::vector<float> fused_cand;
    cand_ids.reserve(kDepth);
    sq8_cand.reserve(kDepth);
    b_cand.reserve(kDepth);
    fused_cand.reserve(kDepth);
    std::vector<double> retr_us(n_queries, 0.0);
    std::vector<double> e2e_us(n_queries, 0.0);

    auto exec_once = [&](bool record_time) {
        for (std::size_t q = 0; q < n_queries; ++q) {
            const auto t0 = Clock::now();
            encode_split_and_hybrid(lex, sem, query_texts[q], scale_lex, scale_sem, q_lex, q_sem,
                                    q_hyb);
            const auto t1 = Clock::now();

            std::copy(q_sem.begin(), q_sem.end(), q_rot.begin());
            simeon::geom::fwht_rotate_inplace(q_rot.data(), kSemDim, kSemRotSeed);

            simeon::PQInnerProductQuery ql(pq_l, q_lex.data());
            simeon::PQInnerProductQuery qs(pq_s, q_rot.data());
            ql.inner_product_batch_fastscan_packed4(packed_l.data(), n_docs, tmp_l.data());
            qs.inner_product_batch_fastscan_packed4(packed_s.data(), n_docs, tmp_s.data());
            for (std::size_t d = 0; d < n_docs; ++d)
                pq_buf[d] = (1.0f - alpha) * tmp_l[d] + alpha * tmp_s[d];
            top_k_from_row(pq_buf.data(), n_docs, kDepth, scratch, pq_top);

            const std::size_t m = pq_top.size();
            cand_ids.resize(m);
            sq8_cand.resize(m);
            b_cand.resize(m);
            for (std::size_t i = 0; i < m; ++i)
                cand_ids[i] = pq_top[i].second;

            sq8.score_gather_asymmetric(std::span<const float>(q_hyb.data(), kTotalDim),
                                        d_sq8_codes, d_sq8_scales, cand_ids, sq8_cand);
            bm25.score(query_texts[q], bm25_buf);
            for (std::size_t i = 0; i < m; ++i)
                b_cand[i] = bm25_buf[cand_ids[i]];

            fuse_two_legs_z(sq8_cand, b_cand, bm25_w, fused_cand);

            auto& out = res.rankings[q];
            out.resize(m);
            for (std::size_t i = 0; i < m; ++i)
                out[i] = {fused_cand[i], cand_ids[i]};
            std::sort(out.begin(), out.end(), score_better);

            if (record_time) {
                const auto t2 = Clock::now();
                retr_us[q] = std::chrono::duration<double, std::micro>(t2 - t1).count();
                e2e_us[q] = std::chrono::duration<double, std::micro>(t2 - t0).count();
            }
        }
    };

    for (std::uint32_t w = 0; w < warmup; ++w)
        exec_once(false);
    exec_once(true);
    res.lat = summarize_latencies(retr_us, e2e_us);
    return res;
}

// E6: C5d top-100 U BM25 top-100 with exact SplitBlockSQ8 cross-rescore + convex_fuse_z (0 FP32).
RunOutput run_e6_c5d_p2_union(const HybridEncoder& hybrid, const simeon::ProductQuantizer& pq_mono,
                              const std::vector<std::uint8_t>& packed_mono,
                              const simeon::geom::SplitBlockSQ8& sq8,
                              const std::vector<std::int8_t>& d_sq8_codes,
                              const std::vector<float>& d_sq8_scales, const simeon::Bm25Index& bm25,
                              const std::vector<std::string>& query_texts, std::size_t n_docs,
                              float bm25_w, std::uint32_t warmup) {
    const std::size_t n_queries = query_texts.size();
    RunOutput res;
    res.rankings.resize(n_queries);
    std::vector<float> q_vec(kTotalDim, 0.0f);
    std::vector<float> pq_buf(n_docs, 0.0f);
    std::vector<float> bm25_buf(n_docs, 0.0f);
    std::vector<std::pair<float, std::uint32_t>> scratch(n_docs);
    Ranking pq_top;
    Ranking bm25_top;
    std::vector<std::uint32_t> seen_stamp(n_docs, 0);
    std::uint32_t stamp = 0;
    std::vector<std::uint32_t> union_ids;
    std::vector<float> sq8_cand;
    std::vector<float> b_cand;
    std::vector<float> fused_cand;
    union_ids.reserve(kDepth * 2u);
    sq8_cand.reserve(kDepth * 2u);
    b_cand.reserve(kDepth * 2u);
    fused_cand.reserve(kDepth * 2u);
    std::vector<double> retr_us(n_queries, 0.0);
    std::vector<double> e2e_us(n_queries, 0.0);

    std::size_t total_union = 0;
    auto exec_once = [&](bool record_time) {
        total_union = 0;
        for (std::size_t q = 0; q < n_queries; ++q) {
            const auto t0 = Clock::now();
            hybrid.encode(query_texts[q], std::span<float>(q_vec.data(), kTotalDim));
            const auto t1 = Clock::now();

            const float* qv = q_vec.data();
            simeon::PQInnerProductQuery ipq(pq_mono, qv);
            ipq.inner_product_batch_fastscan_packed4(packed_mono.data(), n_docs, pq_buf.data());
            top_k_from_row(pq_buf.data(), n_docs, kDepth, scratch, pq_top);

            bm25.score(query_texts[q], bm25_buf);
            top_k_from_row(bm25_buf.data(), n_docs, kDepth, scratch, bm25_top);

            ++stamp;
            union_ids.clear();
            for (const auto& [sc, did] : pq_top) {
                (void)sc;
                if (seen_stamp[did] != stamp) {
                    seen_stamp[did] = stamp;
                    union_ids.push_back(did);
                }
            }
            for (const auto& [sc, did] : bm25_top) {
                (void)sc;
                if (seen_stamp[did] != stamp) {
                    seen_stamp[did] = stamp;
                    union_ids.push_back(did);
                }
            }

            const std::size_t m = union_ids.size();
            total_union += m;
            sq8_cand.resize(m);
            b_cand.resize(m);
            sq8.score_gather_asymmetric(std::span<const float>(qv, kTotalDim), d_sq8_codes,
                                        d_sq8_scales, union_ids, sq8_cand);
            for (std::size_t i = 0; i < m; ++i)
                b_cand[i] = bm25_buf[union_ids[i]];

            fuse_two_legs_z(sq8_cand, b_cand, bm25_w, fused_cand);

            auto& out = res.rankings[q];
            out.resize(m);
            for (std::size_t i = 0; i < m; ++i)
                out[i] = {fused_cand[i], union_ids[i]};
            const std::size_t k = std::min(kDepth, m);
            std::partial_sort(out.begin(), out.begin() + static_cast<std::ptrdiff_t>(k), out.end(),
                              score_better);
            out.resize(k);

            if (record_time) {
                const auto t2 = Clock::now();
                retr_us[q] = std::chrono::duration<double, std::micro>(t2 - t1).count();
                e2e_us[q] = std::chrono::duration<double, std::micro>(t2 - t0).count();
            }
        }
    };

    for (std::uint32_t w = 0; w < warmup; ++w)
        exec_once(false);
    exec_once(true);
    res.lat = summarize_latencies(retr_us, e2e_us);
    res.avg_union_size = static_cast<double>(total_union) / static_cast<double>(n_queries);
    return res;
}

// E7: C5a top-100 U BM25 top-100 with exact SplitBlockSQ8 cross-rescore + convex_fuse_z (0 FP32).
RunOutput run_e7_c5a_p2_union(
    const simeon::embed::HashedEncoderAdapter& lex,
    const simeon::embed::StaticTokenTableAdapter& sem, const simeon::ProductQuantizer& pq_l,
    const simeon::ProductQuantizer& pq_s, const std::vector<std::uint8_t>& packed_l,
    const std::vector<std::uint8_t>& packed_s, const simeon::geom::SplitBlockSQ8& sq8,
    const std::vector<std::int8_t>& d_sq8_codes, const std::vector<float>& d_sq8_scales,
    const simeon::Bm25Index& bm25, const std::vector<std::string>& query_texts, std::size_t n_docs,
    float alpha, float bm25_w, std::uint32_t warmup) {
    const std::size_t n_queries = query_texts.size();
    const float scale_lex = std::sqrt(1.0f - alpha);
    const float scale_sem = std::sqrt(alpha);
    RunOutput res;
    res.rankings.resize(n_queries);
    std::vector<float> q_lex(kLexDim, 0.0f);
    std::vector<float> q_sem(kSemDim, 0.0f);
    std::vector<float> q_hyb(kTotalDim, 0.0f);
    std::vector<float> q_rot(kSemDim, 0.0f);
    std::vector<float> tmp_l(n_docs, 0.0f);
    std::vector<float> tmp_s(n_docs, 0.0f);
    std::vector<float> pq_buf(n_docs, 0.0f);
    std::vector<float> bm25_buf(n_docs, 0.0f);
    std::vector<std::pair<float, std::uint32_t>> scratch(n_docs);
    Ranking pq_top;
    Ranking bm25_top;
    std::vector<std::uint32_t> seen_stamp(n_docs, 0);
    std::uint32_t stamp = 0;
    std::vector<std::uint32_t> union_ids;
    std::vector<float> sq8_cand;
    std::vector<float> b_cand;
    std::vector<float> fused_cand;
    union_ids.reserve(kDepth * 2u);
    sq8_cand.reserve(kDepth * 2u);
    b_cand.reserve(kDepth * 2u);
    fused_cand.reserve(kDepth * 2u);
    std::vector<double> retr_us(n_queries, 0.0);
    std::vector<double> e2e_us(n_queries, 0.0);

    std::size_t total_union = 0;
    auto exec_once = [&](bool record_time) {
        total_union = 0;
        for (std::size_t q = 0; q < n_queries; ++q) {
            const auto t0 = Clock::now();
            encode_split_and_hybrid(lex, sem, query_texts[q], scale_lex, scale_sem, q_lex, q_sem,
                                    q_hyb);
            const auto t1 = Clock::now();

            std::copy(q_sem.begin(), q_sem.end(), q_rot.begin());
            simeon::geom::fwht_rotate_inplace(q_rot.data(), kSemDim, kSemRotSeed);

            simeon::PQInnerProductQuery ql(pq_l, q_lex.data());
            simeon::PQInnerProductQuery qs(pq_s, q_rot.data());
            ql.inner_product_batch_fastscan_packed4(packed_l.data(), n_docs, tmp_l.data());
            qs.inner_product_batch_fastscan_packed4(packed_s.data(), n_docs, tmp_s.data());
            for (std::size_t d = 0; d < n_docs; ++d)
                pq_buf[d] = (1.0f - alpha) * tmp_l[d] + alpha * tmp_s[d];
            top_k_from_row(pq_buf.data(), n_docs, kDepth, scratch, pq_top);

            bm25.score(query_texts[q], bm25_buf);
            top_k_from_row(bm25_buf.data(), n_docs, kDepth, scratch, bm25_top);

            ++stamp;
            union_ids.clear();
            for (const auto& [sc, did] : pq_top) {
                (void)sc;
                if (seen_stamp[did] != stamp) {
                    seen_stamp[did] = stamp;
                    union_ids.push_back(did);
                }
            }
            for (const auto& [sc, did] : bm25_top) {
                (void)sc;
                if (seen_stamp[did] != stamp) {
                    seen_stamp[did] = stamp;
                    union_ids.push_back(did);
                }
            }

            const std::size_t m = union_ids.size();
            total_union += m;
            sq8_cand.resize(m);
            b_cand.resize(m);
            sq8.score_gather_asymmetric(std::span<const float>(q_hyb.data(), kTotalDim),
                                        d_sq8_codes, d_sq8_scales, union_ids, sq8_cand);
            for (std::size_t i = 0; i < m; ++i)
                b_cand[i] = bm25_buf[union_ids[i]];

            fuse_two_legs_z(sq8_cand, b_cand, bm25_w, fused_cand);

            auto& out = res.rankings[q];
            out.resize(m);
            for (std::size_t i = 0; i < m; ++i)
                out[i] = {fused_cand[i], union_ids[i]};
            const std::size_t k = std::min(kDepth, m);
            std::partial_sort(out.begin(), out.begin() + static_cast<std::ptrdiff_t>(k), out.end(),
                              score_better);
            out.resize(k);

            if (record_time) {
                const auto t2 = Clock::now();
                retr_us[q] = std::chrono::duration<double, std::micro>(t2 - t1).count();
                e2e_us[q] = std::chrono::duration<double, std::micro>(t2 - t0).count();
            }
        }
    };

    for (std::uint32_t w = 0; w < warmup; ++w)
        exec_once(false);
    exec_once(true);
    res.lat = summarize_latencies(retr_us, e2e_us);
    res.avg_union_size = static_cast<double>(total_union) / static_cast<double>(n_queries);
    return res;
}

// E8: Exhaustive symmetric SplitBlockSQ8 (392 B/doc, 0 FP32, 0 PQ) top-100 U BM25 top-100
// with exact symmetric SQ8 cross-rescoring + public simeon::convex_fuse_z.
RunOutput run_e8_sq8_sdot_p2_union(const HybridEncoder& hybrid,
                                   const simeon::geom::SplitBlockSQ8& sq8,
                                   const std::vector<std::int8_t>& d_sq8_codes,
                                   const std::vector<float>& d_sq8_scales,
                                   const simeon::Bm25Index& bm25,
                                   const std::vector<std::string>& query_texts, std::size_t n_docs,
                                   float bm25_w, std::uint32_t warmup) {
    const std::size_t n_queries = query_texts.size();
    RunOutput res;
    res.rankings.resize(n_queries);
    std::vector<float> q_vec(kTotalDim, 0.0f);
    std::vector<std::int8_t> q_codes(kTotalDim, 0);
    std::vector<float> q_scales(sq8.num_blocks(), 0.0f);
    std::vector<float> sq8_buf(n_docs, 0.0f);
    std::vector<float> bm25_buf(n_docs, 0.0f);
    std::vector<std::pair<float, std::uint32_t>> scratch(n_docs);
    Ranking vec_top;
    Ranking bm25_top;
    std::vector<std::uint32_t> seen_stamp(n_docs, 0);
    std::uint32_t stamp = 0;
    std::vector<std::uint32_t> union_ids;
    std::vector<float> v_cand;
    std::vector<float> b_cand;
    std::vector<float> fused_cand;
    union_ids.reserve(kDepth * 2u);
    v_cand.reserve(kDepth * 2u);
    b_cand.reserve(kDepth * 2u);
    fused_cand.reserve(kDepth * 2u);
    std::vector<double> retr_us(n_queries, 0.0);
    std::vector<double> e2e_us(n_queries, 0.0);

    std::size_t total_union = 0;
    auto exec_once = [&](bool record_time) {
        total_union = 0;
        for (std::size_t q = 0; q < n_queries; ++q) {
            const auto t0 = Clock::now();
            hybrid.encode(query_texts[q], std::span<float>(q_vec.data(), kTotalDim));
            const auto t1 = Clock::now();

            sq8.encode(std::span<const float>(q_vec.data(), kTotalDim), q_codes, q_scales);
            sq8.score_batch_symmetric(q_codes, q_scales, d_sq8_codes, d_sq8_scales, sq8_buf);
            top_k_from_row(sq8_buf.data(), n_docs, kDepth, scratch, vec_top);

            bm25.score(query_texts[q], bm25_buf);
            top_k_from_row(bm25_buf.data(), n_docs, kDepth, scratch, bm25_top);

            ++stamp;
            union_ids.clear();
            for (const auto& [sc, did] : vec_top) {
                (void)sc;
                if (seen_stamp[did] != stamp) {
                    seen_stamp[did] = stamp;
                    union_ids.push_back(did);
                }
            }
            for (const auto& [sc, did] : bm25_top) {
                (void)sc;
                if (seen_stamp[did] != stamp) {
                    seen_stamp[did] = stamp;
                    union_ids.push_back(did);
                }
            }

            const std::size_t m = union_ids.size();
            total_union += m;
            v_cand.resize(m);
            b_cand.resize(m);
            for (std::size_t i = 0; i < m; ++i) {
                const std::uint32_t did = union_ids[i];
                v_cand[i] = sq8_buf[did];
                b_cand[i] = bm25_buf[did];
            }
            fuse_two_legs_z(v_cand, b_cand, bm25_w, fused_cand);

            auto& out = res.rankings[q];
            out.resize(m);
            for (std::size_t i = 0; i < m; ++i)
                out[i] = {fused_cand[i], union_ids[i]};
            const std::size_t k = std::min(kDepth, m);
            std::partial_sort(out.begin(), out.begin() + static_cast<std::ptrdiff_t>(k), out.end(),
                              score_better);
            out.resize(k);

            if (record_time) {
                const auto t2 = Clock::now();
                retr_us[q] = std::chrono::duration<double, std::micro>(t2 - t1).count();
                e2e_us[q] = std::chrono::duration<double, std::micro>(t2 - t0).count();
            }
        }
    };

    for (std::uint32_t w = 0; w < warmup; ++w)
        exec_once(false);
    exec_once(true);
    res.lat = summarize_latencies(retr_us, e2e_us);
    res.avg_union_size = static_cast<double>(total_union) / static_cast<double>(n_queries);
    return res;
}

bool configure_bm25_variant(std::string_view name, simeon::Bm25Config& cfg,
                            std::string& canonical_label) {
    cfg.k1 = 1.2f;
    cfg.b = 0.75f;
    cfg.delta = 1.0f;
    cfg.subword_gamma = 0.0f;
    if (name == "bm25" || name == "atire") {
        cfg.variant = simeon::Bm25Variant::Atire;
        canonical_label = "Atire(k1=1.2,b=0.75)";
        return true;
    }
    if (name == "sab" || name == "sabsmooth") {
        cfg.variant = simeon::Bm25Variant::SubwordAwareBackoff;
        cfg.delta = 1.0f;
        cfg.subword_gamma = 5.0f;
        canonical_label = "SubwordAwareBackoff(k1=1.2,b=0.75,delta=1.0,gamma=5.0)";
        return true;
    }
    if (name == "bm25plus" || name == "plus") {
        cfg.variant = simeon::Bm25Variant::BM25Plus;
        cfg.delta = 1.0f;
        canonical_label = "BM25Plus(k1=1.2,b=0.75,delta=1.0)";
        return true;
    }
    if (name == "bm25l") {
        cfg.variant = simeon::Bm25Variant::BM25L;
        cfg.delta = 1.0f;
        canonical_label = "BM25L(k1=1.2,b=0.75,delta=1.0)";
        return true;
    }
    if (name == "dlh13") {
        cfg.variant = simeon::Bm25Variant::DLH13;
        canonical_label = "DLH13";
        return true;
    }
    if (name == "atire_ltd") {
        cfg.variant = simeon::Bm25Variant::AtireLTD;
        cfg.ltd_alpha = 0.5f;
        canonical_label = "AtireLTD(k1=1.2,b=0.75,alpha=0.5)";
        return true;
    }
    return false;
}

const char* sig_stars(double p) noexcept {
    if (p < 0.001)
        return "***";
    if (p < 0.01)
        return "**";
    if (p < 0.05)
        return "*";
    return "ns";
}

} // namespace

int main(int argc, char** argv) {
    std::string fixture_dir = "fixtures/scifact";
    std::string split = "dev";
    std::string model_path = "fixtures/potion-retrieval-32m-128.smstat";
    std::string bm25_variant_arg = "bm25";
    float alpha = 0.55f;
    float bm25_w = 0.45f;
    std::uint32_t n_boot = 10000;
    std::uint32_t warmup = 1;

    auto parse_unit_float = [](const char* flag, const char* val, float& out) -> bool {
        char* end = nullptr;
        const float parsed = std::strtof(val, &end);
        if (end == val || (end != nullptr && *end != '\0') || !std::isfinite(parsed) ||
            parsed < 0.0f || parsed > 1.0f) {
            std::fprintf(stderr, "Invalid %s '%s' (expected finite value in [0, 1])\n", flag, val);
            return false;
        }
        out = parsed;
        return true;
    };

    for (int i = 1; i < argc; ++i) {
        const std::string_view arg = argv[i];
        if (arg == "--split" && i + 1 < argc) {
            split = argv[++i];
        } else if (arg == "--model" && i + 1 < argc) {
            model_path = argv[++i];
        } else if (arg == "--alpha" && i + 1 < argc) {
            if (!parse_unit_float("--alpha", argv[++i], alpha))
                return 1;
        } else if (arg == "--bm25-weight" && i + 1 < argc) {
            if (!parse_unit_float("--bm25-weight", argv[++i], bm25_w))
                return 1;
        } else if (arg == "--bm25-variant" && i + 1 < argc) {
            bm25_variant_arg = argv[++i];
        } else if (arg == "--bootstrap" && i + 1 < argc) {
            n_boot = static_cast<std::uint32_t>(std::strtoul(argv[++i], nullptr, 10));
        } else if (arg == "--warmup" && i + 1 < argc) {
            warmup = static_cast<std::uint32_t>(std::strtoul(argv[++i], nullptr, 10));
        } else if (arg.rfind("--", 0) != 0) {
            fixture_dir = std::string(arg);
        } else {
            std::fprintf(stderr, "Unknown argument: %s\n", argv[i]);
            return 1;
        }
    }

    simeon::Bm25Config bm25_cfg{};
    std::string bm25_label;
    if (!configure_bm25_variant(bm25_variant_arg, bm25_cfg, bm25_label)) {
        std::fprintf(stderr,
                     "Unknown --bm25-variant '%s' (expected: bm25, atire, sab, bm25plus, bm25l, "
                     "dlh13, atire_ltd)\n",
                     bm25_variant_arg.c_str());
        return 1;
    }

    const Fixture fixture = simeon::experiment::load_fixture(fixture_dir, split);
    const std::size_t n_docs = fixture.doc_texts.size();
    const std::size_t n_queries = fixture.query_texts.size();
    if (n_docs == 0 || n_queries == 0) {
        std::fprintf(stderr, "Empty fixture: docs=%zu queries=%zu\n", n_docs, n_queries);
        return 1;
    }

    // Build hyb-384-32m-128s-cw (256d hashed-IDF FWHT + 128d static, alpha=0.55).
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

    std::error_code fs_ec;
    const std::size_t smstat_file_bytes =
        static_cast<std::size_t>(std::filesystem::file_size(model_path, fs_ec));
    const auto static_tbl = simeon::StaticEmbedding::load(model_path);
    const std::size_t static_table_bytes =
        estimate_static_table_ram_bytes(static_tbl, fs_ec ? 0u : smstat_file_bytes);
    const std::size_t idf_bytes = 65536u * sizeof(float);
    simeon::embed::StaticTokenTableAdapter sem(static_tbl);
    HybridEncoder hybrid(lex, sem, alpha);

    // Encode documents (hybrid + separate lexical/semantic channels for C5a training).
    std::vector<float> d_hyb(n_docs * kTotalDim, 0.0f);
    std::vector<float> d_lex(n_docs * kLexDim, 0.0f);
    std::vector<float> d_sem(n_docs * kSemDim, 0.0f);

    for (std::size_t i = 0; i < n_docs; ++i) {
        hybrid.encode(fixture.doc_texts[i],
                      std::span<float>(d_hyb.data() + i * kTotalDim, kTotalDim));
        lex.encode(fixture.doc_texts[i], std::span<float>(d_lex.data() + i * kLexDim, kLexDim));
        sem.encode(fixture.doc_texts[i], std::span<float>(d_sem.data() + i * kSemDim, kSemDim));
    }

    // Build promoted SplitBlockSQ8(256, 128) store (384B codes + 8B scales = 392 B/doc).
    const auto sq8 = simeon::geom::SplitBlockSQ8::split2(kLexDim, kSemDim);
    std::vector<std::int8_t> d_sq8_codes(n_docs * kTotalDim);
    std::vector<float> d_sq8_scales(n_docs * sq8.num_blocks());
    for (std::size_t i = 0; i < n_docs; ++i) {
        const float* dv = d_hyb.data() + i * kTotalDim;
        sq8.encode(std::span<const float>(dv, kTotalDim),
                   std::span<std::int8_t>(d_sq8_codes.data() + i * kTotalDim, kTotalDim),
                   std::span<float>(d_sq8_scales.data() + i * sq8.num_blocks(), sq8.num_blocks()));
    }
    const std::size_t sq8_bytes =
        d_sq8_codes.size() * sizeof(std::int8_t) + d_sq8_scales.size() * sizeof(float);

    // Build exact BM25 index with configured variant.
    simeon::Bm25Index bm25(bm25_cfg);
    bm25.reserve_docs(n_docs);
    for (std::size_t i = 0; i < n_docs; ++i)
        bm25.add_doc(fixture.doc_texts[i]);
    bm25.finalize();
    const auto bm25_mem = bm25.memory_breakdown();
    const std::size_t bm25_bytes = bm25.memory_bytes();

    // Train C5d (mono-m96, k=16 -> 48 B/doc packed4 + 24 KiB codebook).
    const std::uint32_t n_train = static_cast<std::uint32_t>(std::min<std::size_t>(n_docs, 16384u));
    simeon::ProductQuantizer pq_mono({.dim = kTotalDim, .m = 96, .k = 16});
    const auto tm0 = Clock::now();
    pq_mono.train(d_hyb.data(), n_train, 15);
    const double c5d_train_ms =
        std::chrono::duration<double, std::milli>(Clock::now() - tm0).count();
    std::vector<std::uint8_t> packed_mono(n_docs * 48u);
    {
        std::vector<std::uint8_t> codes_mono(n_docs * 96u);
        pq_mono.encode_batch(d_hyb.data(), static_cast<std::uint32_t>(n_docs), codes_mono.data());
        simeon::pack_pq_codes_4bit(codes_mono.data(), packed_mono.data(), 96, n_docs);
    }
    const std::size_t c5d_cb_bytes = pq_mono.codebooks().size() * sizeof(float);
    const std::size_t c5d_vec_bytes = packed_mono.size() + sq8_bytes + c5d_cb_bytes;

    // Train C5a (split-m96-rot: m_lex=64, m_sem=32, k=16 -> 48 B/doc packed4 + 24 KiB codebook).
    simeon::ProductQuantizer pq_l({.dim = kLexDim, .m = 64, .k = 16});
    simeon::ProductQuantizer pq_s({.dim = kSemDim, .m = 32, .k = 16});
    std::vector<std::uint8_t> packed_l(n_docs * 32u);
    std::vector<std::uint8_t> packed_s(n_docs * 16u);
    double c5a_train_ms = 0.0;
    {
        std::vector<float> d_sem_rot = d_sem;
        for (std::size_t i = 0; i < n_docs; ++i)
            simeon::geom::fwht_rotate_inplace(d_sem_rot.data() + i * kSemDim, kSemDim, kSemRotSeed);

        const auto ts0 = Clock::now();
        pq_l.train(d_lex.data(), n_train, 15);
        pq_s.train(d_sem_rot.data(), n_train, 15);
        c5a_train_ms = std::chrono::duration<double, std::milli>(Clock::now() - ts0).count();

        std::vector<std::uint8_t> c_l(n_docs * 64u);
        std::vector<std::uint8_t> c_s(n_docs * 32u);
        pq_l.encode_batch(d_lex.data(), static_cast<std::uint32_t>(n_docs), c_l.data());
        pq_s.encode_batch(d_sem_rot.data(), static_cast<std::uint32_t>(n_docs), c_s.data());
        simeon::pack_pq_codes_4bit(c_l.data(), packed_l.data(), 64, n_docs);
        simeon::pack_pq_codes_4bit(c_s.data(), packed_s.data(), 32, n_docs);
    }
    const std::size_t c5a_cb_bytes =
        (pq_l.codebooks().size() + pq_s.codebooks().size()) * sizeof(float);
    const std::size_t c5a_vec_bytes = packed_l.size() + packed_s.size() + sq8_bytes + c5a_cb_bytes;

    const std::size_t fp32_vec_bytes = d_hyb.size() * sizeof(float);

    std::vector<ConfigResult> results;
    results.reserve(9);

    auto record = [&](std::string name, RunOutput&& run, std::size_t vec_b, std::size_t bm25_b,
                      std::size_t tbl_b) {
        ConfigResult r;
        r.name = std::move(name);
        r.metrics = simeon::experiment::evaluate_rankings(run.rankings, fixture, &r.per_query);
        r.lat = run.lat;
        r.avg_union_size = run.avg_union_size;
        r.vec_bytes = vec_b;
        r.bm25_bytes = bm25_b;
        r.table_bytes = tbl_b;
        results.push_back(std::move(r));
    };

    const std::size_t shared_tbl_bytes = static_table_bytes + idf_bytes;

    record("E0-exact-fp32", run_e0_exact_fp32(hybrid, d_hyb, fixture.query_texts, n_docs, warmup),
           fp32_vec_bytes, 0, shared_tbl_bytes);
    record("E1-bm25-only", run_e1_bm25_only(bm25, fixture.query_texts, n_docs, warmup), 0,
           bm25_bytes, 0);
    record("E2-fp32+P2-rr100",
           run_e2_fp32_p2_rr100(hybrid, d_hyb, bm25, fixture.query_texts, n_docs, bm25_w, warmup),
           fp32_vec_bytes, bm25_bytes, shared_tbl_bytes);
    record("E3-fp32+P2-union",
           run_e3_fp32_p2_union(hybrid, d_hyb, bm25, fixture.query_texts, n_docs, bm25_w, warmup),
           fp32_vec_bytes, bm25_bytes, shared_tbl_bytes);

    // Release FP32 document vectors before running E4..E8 to prove zero FP32 doc RAM dependency.
    d_hyb.clear();
    d_hyb.shrink_to_fit();
    d_lex.clear();
    d_lex.shrink_to_fit();
    d_sem.clear();
    d_sem.shrink_to_fit();

    record("E4-C5d+P2-rr100",
           run_e4_c5d_p2_rr100(hybrid, pq_mono, packed_mono, sq8, d_sq8_codes, d_sq8_scales, bm25,
                               fixture.query_texts, n_docs, bm25_w, warmup),
           c5d_vec_bytes, bm25_bytes, shared_tbl_bytes);
    record("E5-C5a+P2-rr100",
           run_e5_c5a_p2_rr100(lex, sem, pq_l, pq_s, packed_l, packed_s, sq8, d_sq8_codes,
                               d_sq8_scales, bm25, fixture.query_texts, n_docs, alpha, bm25_w,
                               warmup),
           c5a_vec_bytes, bm25_bytes, shared_tbl_bytes);
    record("E6-C5d+P2-union",
           run_e6_c5d_p2_union(hybrid, pq_mono, packed_mono, sq8, d_sq8_codes, d_sq8_scales, bm25,
                               fixture.query_texts, n_docs, bm25_w, warmup),
           c5d_vec_bytes, bm25_bytes, shared_tbl_bytes);
    record("E7-C5a+P2-union",
           run_e7_c5a_p2_union(lex, sem, pq_l, pq_s, packed_l, packed_s, sq8, d_sq8_codes,
                               d_sq8_scales, bm25, fixture.query_texts, n_docs, alpha, bm25_w,
                               warmup),
           c5a_vec_bytes, bm25_bytes, shared_tbl_bytes);
    record("E8-SQ8-SDOT+P2-union",
           run_e8_sq8_sdot_p2_union(hybrid, sq8, d_sq8_codes, d_sq8_scales, bm25,
                                    fixture.query_texts, n_docs, bm25_w, warmup),
           sq8_bytes, bm25_bytes, shared_tbl_bytes);

    const std::size_t rss_bytes = peak_rss_bytes();

    // Print header & summary table.
    std::printf("\n==============================================================================="
                "========================================================================\n");
    std::printf("Phase 9 Integrated Cascade Bench: fixture=%s split=%s docs=%zu queries=%zu "
                "eval_q=%zu\n",
                fixture.name.c_str(), split.c_str(), n_docs, n_queries,
                results[0].metrics.evaluated_queries);
    std::printf("  model=%s alpha=%.2f bm25=%s w=%.2f fusion=simeon::convex_fuse_z n_train=%u "
                "boot=%u warmup=%u\n",
                model_path.c_str(), alpha, bm25_label.c_str(), bm25_w, n_train, n_boot, warmup);
    std::printf("  PQ train: C5d=%.1f ms (cb=%zu B)  C5a=%.1f ms (cb=%zu B)\n", c5d_train_ms,
                c5d_cb_bytes, c5a_train_ms, c5a_cb_bytes);
    std::printf(
        "  Memory: static_table=%.2f MiB (disk=%.2f MiB)  idf=%.2f MiB  "
        "BM25=%.2f MiB (doc_len=%.2f, word=%.2f, aux_ng=%.2f)  peak_RSS=%.2f MiB\n",
        static_cast<double>(static_table_bytes) / kMiB,
        static_cast<double>(smstat_file_bytes) / kMiB, static_cast<double>(idf_bytes) / kMiB,
        static_cast<double>(bm25_bytes) / kMiB, static_cast<double>(bm25_mem.doc_lengths) / kMiB,
        static_cast<double>(bm25_mem.word) / kMiB, static_cast<double>(bm25_mem.aux_ngram) / kMiB,
        static_cast<double>(rss_bytes) / kMiB);
    std::printf("-------------------------------------------------------------------------------"
                "------------------------------------------------------------------------\n");
    std::printf("%-20s %7s %7s %7s %8s %8s %8s %8s %7s %7s %7s %7s %7s %6s %6s\n", "Config",
                "nDCG@10", "MRR@10", "R@100", "retr_us", "e2e_us", "e2e_p50", "e2e_p95", "vecMiB",
                "bm25MiB", "tblMiB", "totMiB", "idxB/d", "vsE0", "avgU");
    std::printf("-------------------------------------------------------------------------------"
                "------------------------------------------------------------------------\n");

    const double e0_idx = static_cast<double>(results[0].index_bytes());
    const double nd = static_cast<double>(n_docs);
    for (const auto& r : results) {
        const double v_mib = static_cast<double>(r.vec_bytes) / kMiB;
        const double b_mib = static_cast<double>(r.bm25_bytes) / kMiB;
        const double tbl_mib = static_cast<double>(r.table_bytes) / kMiB;
        const double t_mib = static_cast<double>(r.total_bytes()) / kMiB;
        const double idx_bd = static_cast<double>(r.index_bytes()) / nd;
        const double vs_e0 =
            r.index_bytes() > 0 ? e0_idx / static_cast<double>(r.index_bytes()) : 0.0;
        if (r.avg_union_size > 0.0) {
            std::printf("%-20s %7.4f %7.4f %7.4f %8.1f %8.1f %8.1f %8.1f %7.2f %7.2f %7.2f "
                        "%7.2f %7.1f %5.2fx %6.1f\n",
                        r.name.c_str(), r.metrics.ndcg_at_10, r.metrics.mrr_at_10,
                        r.metrics.recall_at_100, r.lat.retr_mean_us, r.lat.e2e_mean_us,
                        r.lat.e2e_p50_us, r.lat.e2e_p95_us, v_mib, b_mib, tbl_mib, t_mib, idx_bd,
                        vs_e0, r.avg_union_size);
        } else {
            std::printf("%-20s %7.4f %7.4f %7.4f %8.1f %8.1f %8.1f %8.1f %7.2f %7.2f %7.2f "
                        "%7.2f %7.1f %5.2fx %6s\n",
                        r.name.c_str(), r.metrics.ndcg_at_10, r.metrics.mrr_at_10,
                        r.metrics.recall_at_100, r.lat.retr_mean_us, r.lat.e2e_mean_us,
                        r.lat.e2e_p50_us, r.lat.e2e_p95_us, v_mib, b_mib, tbl_mib, t_mib, idx_bd,
                        vs_e0, "-");
        }
    }

    // Paired bootstrap table: E4/E5/E6/E7/E8 vs E0, E1, E2, E3, plus E8 vs E6.
    std::printf("\nPaired Bootstrap ΔnDCG@10 (resamples=%u, two-sided shift-to-null p, 95%% CI, "
                "one-sided L_05 vs margin Δ=%.3f):\n",
                n_boot, kNonInferiorityMargin);
    std::printf("%-42s %9s  %-21s  %8s  %8s  %4s  %s\n", "Comparison", "ΔnDCG@10", "95% CI", "L_05",
                "p-value", "sig", "NI(>-0.005)");
    std::printf("-------------------------------------------------------------------------------"
                "-----------------------------------\n");

    struct PairSpec {
        std::size_t cand_idx;
        std::size_t base_idx;
    };
    const PairSpec pairs[] = {
        {4, 0}, {5, 0}, {6, 0}, {7, 0}, {8, 0}, // vs E0-exact-fp32
        {4, 1}, {5, 1}, {6, 1}, {7, 1}, {8, 1}, // vs E1-bm25-only
        {4, 2}, {5, 2}, {6, 2}, {7, 2}, {8, 2}, // vs E2-fp32+P2-rr100
        {4, 3}, {5, 3}, {6, 3}, {7, 3}, {8, 3}, // vs E3-fp32+P2-union
        {8, 6},                                 // E8-SQ8-SDOT+P2-union vs E6-C5d+P2-union
    };
    BootstrapStats e6_vs_e3_bs{};
    BootstrapStats e8_vs_e3_bs{};
    for (std::size_t pi = 0; pi < sizeof(pairs) / sizeof(pairs[0]); ++pi) {
        const auto& cand = results[pairs[pi].cand_idx];
        const auto& base = results[pairs[pi].base_idx];
        const auto bs = paired_bootstrap_ndcg(base.per_query, cand.per_query, n_boot,
                                              0x8007CAFE12345678ULL ^ (pi * 0x9E3779B97F4A7C15ULL));
        if (pairs[pi].cand_idx == 6 && pairs[pi].base_idx == 3)
            e6_vs_e3_bs = bs;
        if (pairs[pi].cand_idx == 8 && pairs[pi].base_idx == 3)
            e8_vs_e3_bs = bs;
        const std::string label = cand.name + " vs " + base.name;
        const char* ni_verdict =
            (pairs[pi].base_idx == 3) ? (bs.l05 > kNonInferiorityMargin ? "PASS" : "FAIL") : "-";
        std::printf("%-42s %+9.4f  [%+8.4f, %+8.4f]  %+8.4f  %8.4f  %4s  %s\n", label.c_str(),
                    bs.delta_ndcg, bs.ci_lo, bs.ci_hi, bs.l05, bs.p_value, sig_stars(bs.p_value),
                    ni_verdict);
    }

    std::printf("\nNon-Inferiority Gate (E6-C5d+P2-union vs E3-fp32+P2-union, %u resamples): "
                "Δ=%+.4f  L_05=%+.4f  margin=%.3f  => %s\n",
                n_boot, e6_vs_e3_bs.delta_ndcg, e6_vs_e3_bs.l05, kNonInferiorityMargin,
                e6_vs_e3_bs.l05 > kNonInferiorityMargin ? "PASS" : "FAIL");
    std::printf("Non-Inferiority Gate (E8-SQ8-SDOT+P2-union vs E3-fp32+P2-union, %u resamples): "
                "Δ=%+.4f  L_05=%+.4f  margin=%.3f  => %s\n",
                n_boot, e8_vs_e3_bs.delta_ndcg, e8_vs_e3_bs.l05, kNonInferiorityMargin,
                e8_vs_e3_bs.l05 > kNonInferiorityMargin ? "PASS" : "FAIL");

    return 0;
}
