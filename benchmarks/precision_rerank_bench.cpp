// Phase 7 Precision Rerank & Calibration Benchmark (dev-only exploration).
//
// Evaluates retrieval precision (nDCG@10, MRR@10, R@100, paired bootstrap
// ΔnDCG@10 + two-sided p-value + Holm-Bonferroni adjusted p-value) and query
// latency overhead (us/q) over hyb-384-32m-128s-cw (256u + 128s, alpha=0.55):
//
//   P0: Baseline hyb-384-32m-128s-cw (256d hashed-IDF FWHT + 128d static)
//   P1: Semantic Calibration via geom::SubspaceWhitener on 128d semantic block
//       (k=0 mean-centering, k=2 ABTT, k=4 ABTT), renormalized to S^127
//   P2: Top-100 Exact BM25 (k1=1.2, b=0.75) + Hybrid Convex Fusion
//       (z-score and min-max, w in {0.25, 0.35, 0.45}) + full-corpus BM25 ref
//   P3: Product-Sphere Rocchio PRF (k in {3, 5}, beta in {0.20, 0.35};
//       full product-sphere and semantic-only; top-100 rerank and full rescore)
//   P4: Top-100 Passage/Fragment MaxSim Rerank (64-word windows, stride 32,
//       max 8 fragments, blend 0.5*doc + 0.5*max_frag and 0.7*doc + 0.3*max_frag)
//   P5: Best Combined Cascade(s) of orthogonal dev boosters.

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <numeric>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

#include "simeon/bm25.hpp"
#include "simeon/embed/hashed_encoder.hpp"
#include "simeon/embed/hybrid.hpp"
#include "simeon/embed/token_table.hpp"
#include "simeon/geom/calibration.hpp"
#include "simeon/hashed_idf.hpp"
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

std::vector<Ranking> rank_from_scores(const std::vector<float>& scores, std::size_t n_queries,
                                      std::size_t n_docs, std::size_t depth) {
    std::vector<Ranking> out(n_queries);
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

void score_dense_all(const float* q_vecs, std::size_t n_queries, const float* d_vecs,
                     std::size_t n_docs, std::uint32_t dim, std::vector<float>& out_scores) {
    out_scores.resize(n_queries * n_docs);
    for (std::size_t q = 0; q < n_queries; ++q) {
        const float* qv = q_vecs + q * dim;
        float* srow = out_scores.data() + q * n_docs;
        std::size_t d = 0;
        for (; d + 4 <= n_docs; d += 4) {
            const float* base = d_vecs + d * dim;
            simeon::simd::dot4(qv, base, base + dim, base + 2 * dim, base + 3 * dim, srow + d, dim);
        }
        for (; d < n_docs; ++d)
            srow[d] = simeon::simd::dot(qv, d_vecs + d * dim, dim);
    }
}

void fuse_product_sphere(const float* lex, const float* sem, float alpha, float* out) noexcept {
    const float w_lex = std::sqrt(1.0f - alpha);
    const float w_sem = std::sqrt(alpha);
    for (std::uint32_t i = 0; i < kLexDim; ++i)
        out[i] = lex[i] * w_lex;
    for (std::uint32_t i = 0; i < kSemDim; ++i)
        out[kLexDim + i] = sem[i] * w_sem;
    simeon::simd::l2_normalize(out, kTotalDim);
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

struct BootstrapResult {
    double delta_ndcg = 0.0;
    double p_value = 1.0;
    double p_holm = 1.0;
};

// Two-sided paired bootstrap test (shift-to-null / centered differences) on per-query nDCG@10.
BootstrapResult paired_bootstrap_ndcg(const std::vector<QueryMetrics>& base,
                                      const std::vector<QueryMetrics>& cand,
                                      std::uint32_t n_resamples, std::uint64_t seed) {
    BootstrapResult res;
    const std::size_t n = base.size();
    if (n == 0 || cand.size() != n)
        return res;

    std::vector<double> diffs(n);
    double sum = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        diffs[i] = cand[i].ndcg_at_10 - base[i].ndcg_at_10;
        sum += diffs[i];
    }
    const double obs = sum / static_cast<double>(n);
    res.delta_ndcg = obs;

    if (std::abs(obs) <= 1e-12 || n_resamples == 0) {
        res.p_value = 1.0;
        return res;
    }

    // Center differences under H0: E[diff] = 0, resample with replacement.
    std::vector<double> centered(n);
    for (std::size_t i = 0; i < n; ++i)
        centered[i] = diffs[i] - obs;

    SplitMix64 rng(seed);
    std::uint32_t extreme = 0;
    const double abs_obs = std::abs(obs);
    for (std::uint32_t b = 0; b < n_resamples; ++b) {
        double b_sum = 0.0;
        for (std::size_t i = 0; i < n; ++i) {
            const std::size_t idx = static_cast<std::size_t>(rng.next() % n);
            b_sum += centered[idx];
        }
        const double b_mean = b_sum / static_cast<double>(n);
        if (std::abs(b_mean) >= abs_obs - 1e-15)
            ++extreme;
    }
    res.p_value = static_cast<double>(extreme + 1u) / static_cast<double>(n_resamples + 1u);
    return res;
}

// Split text into overlapping word windows (zero-allocation views into `text`).
void split_word_windows(std::string_view text, std::size_t window_words, std::size_t stride_words,
                        std::size_t max_frags, std::vector<std::string_view>& out_frags) {
    out_frags.clear();
    if (text.empty() || window_words == 0 || max_frags == 0)
        return;

    // Collect (start, end) byte spans of whitespace-delimited words.
    std::vector<std::pair<std::size_t, std::size_t>> words;
    words.reserve(256);
    std::size_t pos = 0;
    const std::size_t n = text.size();
    while (pos < n) {
        while (pos < n && static_cast<unsigned char>(text[pos]) <= ' ')
            ++pos;
        if (pos >= n)
            break;
        const std::size_t start = pos;
        while (pos < n && static_cast<unsigned char>(text[pos]) > ' ')
            ++pos;
        words.emplace_back(start, pos);
    }
    if (words.empty())
        return;

    if (words.size() <= window_words) {
        out_frags.push_back(
            text.substr(words.front().first, words.back().second - words.front().first));
        return;
    }

    const std::size_t step = std::max<std::size_t>(1, stride_words);
    for (std::size_t w = 0; w < words.size() && out_frags.size() < max_frags; w += step) {
        const std::size_t end_w = std::min(words.size(), w + window_words);
        const std::size_t b0 = words[w].first;
        const std::size_t b1 = words[end_w - 1].second;
        out_frags.push_back(text.substr(b0, b1 - b0));
        if (end_w == words.size())
            break;
    }
}

enum class FusionNorm : std::uint8_t {
    ZScore,
    MinMax,
};

void normalize_scores_inplace(std::span<float> vals, FusionNorm mode) noexcept {
    const std::size_t n = vals.size();
    if (n == 0)
        return;
    if (mode == FusionNorm::ZScore) {
        double sum = 0.0;
        for (float v : vals)
            sum += static_cast<double>(v);
        const double mean = sum / static_cast<double>(n);
        double var = 0.0;
        for (float v : vals) {
            const double d = static_cast<double>(v) - mean;
            var += d * d;
        }
        const double sd = std::sqrt(var / static_cast<double>(n));
        if (sd > 1e-8) {
            const float inv = static_cast<float>(1.0 / sd);
            const float mf = static_cast<float>(mean);
            for (float& v : vals)
                v = (v - mf) * inv;
        } else {
            for (float& v : vals)
                v = 0.0f;
        }
    } else {
        float lo = vals[0];
        float hi = vals[0];
        for (float v : vals) {
            if (v < lo)
                lo = v;
            if (v > hi)
                hi = v;
        }
        const float span = hi - lo;
        if (span > 1e-8f) {
            const float inv = 1.0f / span;
            for (float& v : vals)
                v = (v - lo) * inv;
        } else {
            for (float& v : vals)
                v = 0.0f;
        }
    }
}

struct VariantRow {
    std::string name;
    Metrics metrics;
    BootstrapResult boot;
    double total_us_per_q = 0.0;
    double overhead_us_per_q = 0.0;
    bool is_baseline = false;
    std::string note;
    std::vector<QueryMetrics> per_query;
};

void apply_holm_bonferroni(std::vector<VariantRow>& rows) {
    std::vector<std::size_t> idxs;
    idxs.reserve(rows.size());
    for (std::size_t i = 0; i < rows.size(); ++i) {
        if (!rows[i].is_baseline)
            idxs.push_back(i);
    }
    std::sort(idxs.begin(), idxs.end(), [&](std::size_t a, std::size_t b) {
        return rows[a].boot.p_value < rows[b].boot.p_value;
    });
    const std::size_t m = idxs.size();
    double running_max = 0.0;
    for (std::size_t rank = 0; rank < m; ++rank) {
        const double mult = static_cast<double>(m - rank);
        const double adj = std::min(1.0, rows[idxs[rank]].boot.p_value * mult);
        running_max = std::max(running_max, adj);
        rows[idxs[rank]].boot.p_holm = running_max;
    }
}

void print_table(const std::string& fixture_name, const std::string& split, std::size_t n_docs,
                 std::size_t n_queries, std::uint32_t n_boot, const std::vector<VariantRow>& rows) {
    std::printf(
        "\n=== Precision Rerank Bench: fixture=%s split=%s docs=%zu queries=%zu boot=%u ===\n",
        fixture_name.c_str(), split.c_str(), n_docs, n_queries, n_boot);
    std::printf("%-30s  %7s  %7s  %7s  %8s  %7s  %7s  %8s  %8s  %s\n", "Variant", "nDCG@10",
                "MRR@10", "R@100", "dNDCG", "p_raw", "p_holm", "tot_us/q", "ovr_us/q", "Note");
    std::printf("%s\n", std::string(118, '-').c_str());
    for (const auto& r : rows) {
        if (r.is_baseline) {
            std::printf("%-30s  %7.4f  %7.4f  %7.4f  %8s  %7s  %7s  %8.1f  %8.1f  %s\n",
                        r.name.c_str(), r.metrics.ndcg_at_10, r.metrics.mrr_at_10,
                        r.metrics.recall_at_100, "base", "-", "-", r.total_us_per_q,
                        r.overhead_us_per_q, r.note.c_str());
        } else {
            const char* sig = r.boot.p_holm < 0.01 ? "**" : (r.boot.p_holm < 0.05 ? "*" : "");
            std::printf("%-30s  %7.4f  %7.4f  %7.4f  %+8.4f  %7.4f  %7.4f  %8.1f  %8.1f  %s%s\n",
                        r.name.c_str(), r.metrics.ndcg_at_10, r.metrics.mrr_at_10,
                        r.metrics.recall_at_100, r.boot.delta_ndcg, r.boot.p_value, r.boot.p_holm,
                        r.total_us_per_q, r.overhead_us_per_q, sig, r.note.c_str());
        }
    }
}

} // namespace

int main(int argc, char** argv) {
    std::string fixture_dir = "fixtures/scifact";
    std::string split = "dev";
    std::string model_path = "fixtures/potion-retrieval-32m-128.smstat";
    float alpha = 0.55f;
    std::uint32_t n_boot = 20000;
    std::string per_query_jsonl_path;

    for (int i = 1; i < argc; ++i) {
        const std::string_view arg = argv[i];
        if (arg == "--split" && i + 1 < argc) {
            split = argv[++i];
        } else if (arg == "--model" && i + 1 < argc) {
            model_path = argv[++i];
        } else if (arg == "--alpha" && i + 1 < argc) {
            alpha = std::strtof(argv[++i], nullptr);
        } else if (arg == "--bootstrap" && i + 1 < argc) {
            n_boot = static_cast<std::uint32_t>(std::strtoul(argv[++i], nullptr, 10));
        } else if (arg == "--per-query-jsonl" && i + 1 < argc) {
            per_query_jsonl_path = argv[++i];
        } else if (arg.rfind("--", 0) != 0) {
            fixture_dir = std::string(arg);
        } else {
            std::fprintf(stderr, "Unknown argument: %s\n", argv[i]);
            return 1;
        }
    }

    const Fixture fixture = simeon::experiment::load_fixture(fixture_dir, split);
    const std::size_t n_docs = fixture.doc_texts.size();
    const std::size_t n_queries = fixture.query_texts.size();
    if (n_docs == 0 || n_queries == 0) {
        std::fprintf(stderr, "Empty fixture: docs=%zu queries=%zu\n", n_docs, n_queries);
        return 1;
    }

    // Build hyb-384-32m-128s-cw (256u + 128s, alpha=0.55).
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

    // Encode documents & queries (hybrid + separate unit-norm lexical/semantic blocks).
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

    const auto raw_sem_iso = simeon::geom::compute_isotropy_stats(d_sem, kSemDim);
    std::printf("Semantic 128d raw isotropy: aniso=%.4f eff_dim=%.1f/%.0f (%.1f%%)\n",
                raw_sem_iso.anisotropy_ratio, raw_sem_iso.variance_effective_dimensions,
                static_cast<double>(kSemDim), 100.0 * raw_sem_iso.variance_effective_fraction);

    std::vector<VariantRow> rows;
    std::vector<QueryMetrics> p0_pq;
    std::vector<float> p0_scores;
    std::vector<Ranking> p0_rankings;
    double p0_us_per_q = 0.0;

    auto record_variant = [&](std::string name, const std::vector<Ranking>& rankings,
                              double total_us, double overhead_us, bool is_base, std::string note) {
        VariantRow row;
        row.name = std::move(name);
        row.metrics = simeon::experiment::evaluate_rankings(rankings, fixture, &row.per_query);
        row.total_us_per_q = total_us;
        row.overhead_us_per_q = overhead_us;
        row.is_baseline = is_base;
        row.note = std::move(note);
        if (!is_base) {
            row.boot = paired_bootstrap_ndcg(p0_pq, row.per_query, n_boot,
                                             0x7A11B007ULL ^ (rows.size() * 0x9E3779B9ULL));
        }
        rows.push_back(std::move(row));
    };

    // =========================================================================
    // P0: Baseline hyb-384-32m-128s-cw (with 1 warm-up pass for stable timing)
    // =========================================================================
    {
        score_dense_all(q_hyb.data(), n_queries, d_hyb.data(), n_docs, kTotalDim, p0_scores);
        const auto t0 = Clock::now();
        score_dense_all(q_hyb.data(), n_queries, d_hyb.data(), n_docs, kTotalDim, p0_scores);
        p0_rankings = rank_from_scores(p0_scores, n_queries, n_docs, kDepth);
        p0_us_per_q =
            std::chrono::duration<double, std::micro>(Clock::now() - t0).count() / n_queries;

        record_variant("P0-hyb384-base", p0_rankings, p0_us_per_q, 0.0, true, "256u+128s a=0.55");
        p0_pq = rows.back().per_query;
    }

    // =========================================================================
    // P1: Semantic Calibration (SubspaceWhitener on 128d semantic block ONLY)
    // =========================================================================
    struct P1Spec {
        const char* name;
        simeon::geom::WhiteningMode mode;
        std::uint32_t rank;
    };
    const P1Spec p1_specs[] = {
        {"P1a-sem-center-k0", simeon::geom::WhiteningMode::CenterOnly, 0},
        {"P1b-sem-abtt-k2", simeon::geom::WhiteningMode::AllButTheTop, 2},
        {"P1c-sem-abtt-k4", simeon::geom::WhiteningMode::AllButTheTop, 4},
    };
    for (const auto& sp : p1_specs) {
        simeon::geom::WhiteningConfig wcfg{};
        wcfg.mode = sp.mode;
        wcfg.rank = sp.rank;
        wcfg.l2_renormalize = true;

        const auto tf0 = Clock::now();
        const auto whitener = simeon::geom::SubspaceWhitener::fit(d_sem, kSemDim, wcfg);
        const double fit_ms = std::chrono::duration<double, std::milli>(Clock::now() - tf0).count();

        std::vector<float> d_sem_cal = d_sem;
        whitener.apply_batch_inplace(d_sem_cal.data(), n_docs);
        const auto cal_iso = simeon::geom::compute_isotropy_stats(d_sem_cal, kSemDim);

        std::vector<float> d_hyb_cal(n_docs * kTotalDim, 0.0f);
        for (std::size_t i = 0; i < n_docs; ++i) {
            fuse_product_sphere(d_lex.data() + i * kLexDim, d_sem_cal.data() + i * kSemDim, alpha,
                                d_hyb_cal.data() + i * kTotalDim);
        }

        // Online cost: apply whitener to q_sem, re-fuse q, dense scan + top-100.
        std::vector<float> q_hyb_cal(n_queries * kTotalDim, 0.0f);
        std::vector<float> q_sem_tmp(kSemDim, 0.0f);
        std::vector<float> scores;
        const auto t0 = Clock::now();
        for (std::size_t q = 0; q < n_queries; ++q) {
            whitener.apply(q_sem.data() + q * kSemDim, q_sem_tmp.data());
            fuse_product_sphere(q_lex.data() + q * kLexDim, q_sem_tmp.data(), alpha,
                                q_hyb_cal.data() + q * kTotalDim);
        }
        score_dense_all(q_hyb_cal.data(), n_queries, d_hyb_cal.data(), n_docs, kTotalDim, scores);
        const auto rankings = rank_from_scores(scores, n_queries, n_docs, kDepth);
        const double total_us =
            std::chrono::duration<double, std::micro>(Clock::now() - t0).count() / n_queries;

        char note[96];
        std::snprintf(note, sizeof(note), "fit=%.1fms aniso=%.3f", fit_ms,
                      cal_iso.anisotropy_ratio);
        record_variant(sp.name, rankings, total_us, total_us - p0_us_per_q, false, note);
    }

    // =========================================================================
    // P2: Exact BM25 (k1=1.2, b=0.75) Standalone Reference + Top-100 Hybrid Fusion
    // =========================================================================
    simeon::Bm25Config bm25_cfg{};
    bm25_cfg.k1 = 1.2f;
    bm25_cfg.b = 0.75f;
    bm25_cfg.variant = simeon::Bm25Variant::Atire;
    simeon::Bm25Index bm25(bm25_cfg);
    bm25.reserve_docs(n_docs);
    for (std::size_t i = 0; i < n_docs; ++i)
        bm25.add_doc(fixture.doc_texts[i]);
    bm25.finalize();

    // Score all queries with exact BM25 once (also gives exact latency).
    std::vector<float> bm25_all_scores(n_queries * n_docs, 0.0f);
    double bm25_score_us_per_q = 0.0;
    {
        const auto t0 = Clock::now();
        for (std::size_t q = 0; q < n_queries; ++q) {
            bm25.score(fixture.query_texts[q],
                       std::span<float>(bm25_all_scores.data() + q * n_docs, n_docs));
        }
        bm25_score_us_per_q =
            std::chrono::duration<double, std::micro>(Clock::now() - t0).count() / n_queries;
    }

    // P2 reference: standalone exact BM25 on full corpus.
    {
        const auto t0 = Clock::now();
        const auto bm25_rankings = rank_from_scores(bm25_all_scores, n_queries, n_docs, kDepth);
        const double rank_us =
            std::chrono::duration<double, std::micro>(Clock::now() - t0).count() / n_queries;
        record_variant("P2-ref-bm25-full", bm25_rankings, bm25_score_us_per_q + rank_us,
                       bm25_score_us_per_q + rank_us - p0_us_per_q, false,
                       "exact BM25 full corpus");
    }

    auto run_p2_fusion = [&](const std::vector<Ranking>& base_rankings, FusionNorm norm, float w,
                             double base_ovr_us, const std::string& name, const std::string& note) {
        std::vector<Ranking> out(n_queries);
        std::vector<float> h_buf;
        std::vector<float> b_buf;
        const auto t0 = Clock::now();
        for (std::size_t q = 0; q < n_queries; ++q) {
            const auto& cand = base_rankings[q];
            const std::size_t m = cand.size();
            h_buf.resize(m);
            b_buf.resize(m);
            const float* bm25_row = bm25_all_scores.data() + q * n_docs;
            for (std::size_t i = 0; i < m; ++i) {
                h_buf[i] = cand[i].first;
                b_buf[i] = bm25_row[cand[i].second];
            }
            normalize_scores_inplace(h_buf, norm);
            normalize_scores_inplace(b_buf, norm);

            auto& r = out[q];
            r.resize(m);
            for (std::size_t i = 0; i < m; ++i) {
                const float fused = (1.0f - w) * h_buf[i] + w * b_buf[i];
                r[i] = {fused, cand[i].second};
            }
            std::sort(r.begin(), r.end(), score_better);
        }
        const double fuse_us =
            std::chrono::duration<double, std::micro>(Clock::now() - t0).count() / n_queries;
        const double total_ovr = base_ovr_us + bm25_score_us_per_q + fuse_us;
        record_variant(name, out, p0_us_per_q + total_ovr, total_ovr, false, note);
        return out;
    };

    for (float w : {0.25f, 0.35f, 0.45f}) {
        char nm[64];
        std::snprintf(nm, sizeof(nm), "P2-bm25-z-w%.2f", w);
        run_p2_fusion(p0_rankings, FusionNorm::ZScore, w, 0.0, nm, "top100 z-score");
    }
    for (float w : {0.25f, 0.35f, 0.45f}) {
        char nm[64];
        std::snprintf(nm, sizeof(nm), "P2-bm25-mm-w%.2f", w);
        run_p2_fusion(p0_rankings, FusionNorm::MinMax, w, 0.0, nm, "top100 min-max");
    }

    // =========================================================================
    // P3: Product-Sphere Rocchio PRF (top-100 rerank AND full-corpus rescore)
    // =========================================================================
    auto run_p3_prf = [&](std::size_t fb_k, float beta, bool sem_only, bool full_corpus,
                          const std::string& name) {
        std::vector<float> q_exp(n_queries * kTotalDim, 0.0f);
        std::vector<float> mean_buf(sem_only ? kSemDim : kTotalDim, 0.0f);
        std::vector<float> q_sem_exp(kSemDim, 0.0f);

        std::vector<Ranking> out(n_queries);
        const auto t0 = Clock::now();
        for (std::size_t q = 0; q < n_queries; ++q) {
            const auto& cand = p0_rankings[q];
            const std::size_t kk = std::min(fb_k, cand.size());
            if (kk == 0) {
                std::memcpy(q_exp.data() + q * kTotalDim, q_hyb.data() + q * kTotalDim,
                            kTotalDim * sizeof(float));
                continue;
            }
            const float inv_k = 1.0f / static_cast<float>(kk);
            if (!sem_only) {
                std::fill(mean_buf.begin(), mean_buf.end(), 0.0f);
                for (std::size_t i = 0; i < kk; ++i) {
                    const float* dv =
                        d_hyb.data() + static_cast<std::size_t>(cand[i].second) * kTotalDim;
                    for (std::uint32_t j = 0; j < kTotalDim; ++j)
                        mean_buf[j] += dv[j];
                }
                float* qout = q_exp.data() + q * kTotalDim;
                const float* qin = q_hyb.data() + q * kTotalDim;
                for (std::uint32_t j = 0; j < kTotalDim; ++j)
                    qout[j] = qin[j] + beta * (mean_buf[j] * inv_k);
                simeon::simd::l2_normalize(qout, kTotalDim);
            } else {
                std::fill(mean_buf.begin(), mean_buf.end(), 0.0f);
                for (std::size_t i = 0; i < kk; ++i) {
                    const float* dv =
                        d_sem.data() + static_cast<std::size_t>(cand[i].second) * kSemDim;
                    for (std::uint32_t j = 0; j < kSemDim; ++j)
                        mean_buf[j] += dv[j];
                }
                const float* qin = q_sem.data() + q * kSemDim;
                for (std::uint32_t j = 0; j < kSemDim; ++j)
                    q_sem_exp[j] = qin[j] + beta * (mean_buf[j] * inv_k);
                simeon::simd::l2_normalize(q_sem_exp.data(), kSemDim);
                fuse_product_sphere(q_lex.data() + q * kLexDim, q_sem_exp.data(), alpha,
                                    q_exp.data() + q * kTotalDim);
            }
        }

        if (full_corpus) {
            std::vector<float> prf_scores;
            score_dense_all(q_exp.data(), n_queries, d_hyb.data(), n_docs, kTotalDim, prf_scores);
            out = rank_from_scores(prf_scores, n_queries, n_docs, kDepth);
        } else {
            for (std::size_t q = 0; q < n_queries; ++q) {
                const auto& cand = p0_rankings[q];
                const float* qv = q_exp.data() + q * kTotalDim;
                auto& r = out[q];
                r.resize(cand.size());
                for (std::size_t i = 0; i < cand.size(); ++i) {
                    const std::uint32_t did = cand[i].second;
                    const float s = simeon::simd::dot(
                        qv, d_hyb.data() + static_cast<std::size_t>(did) * kTotalDim, kTotalDim);
                    r[i] = {s, did};
                }
                std::sort(r.begin(), r.end(), score_better);
            }
        }
        const double ovr =
            std::chrono::duration<double, std::micro>(Clock::now() - t0).count() / n_queries;
        char note[64];
        std::snprintf(note, sizeof(note), "%s %s k=%zu b=%.2f", sem_only ? "sem" : "full-sph",
                      full_corpus ? "rescore-all" : "rerank100", fb_k, beta);
        record_variant(name, out, p0_us_per_q + ovr, ovr, false, note);
        return out;
    };

    for (std::size_t k : {3ul, 5ul}) {
        for (float beta : {0.20f, 0.35f}) {
            char nm[64];
            std::snprintf(nm, sizeof(nm), "P3-prf-sph-rr100-k%zu-b%.2f", k, beta);
            run_p3_prf(k, beta, false, false, nm);
        }
    }
    for (std::size_t k : {3ul, 5ul}) {
        for (float beta : {0.20f, 0.35f}) {
            char nm[64];
            std::snprintf(nm, sizeof(nm), "P3-prf-sem-rr100-k%zu-b%.2f", k, beta);
            run_p3_prf(k, beta, true, false, nm);
        }
    }
    // Full-corpus rescore for recall & precision check.
    std::vector<Ranking> p3_full_k3_b20 =
        run_p3_prf(3, 0.20f, false, true, "P3-prf-sph-all-k3-b0.20");
    const double p3_k3_ovr = rows.back().overhead_us_per_q;
    std::vector<Ranking> p3_full_k5_b20 =
        run_p3_prf(5, 0.20f, false, true, "P3-prf-sph-all-k5-b0.20");
    const double p3_k5_ovr = rows.back().overhead_us_per_q;
    run_p3_prf(3, 0.35f, false, true, "P3-prf-sph-all-k3-b0.35");
    run_p3_prf(5, 0.35f, false, true, "P3-prf-sph-all-k5-b0.35");
    run_p3_prf(3, 0.20f, true, true, "P3-prf-sem-all-k3-b0.20");
    run_p3_prf(5, 0.20f, true, true, "P3-prf-sem-all-k5-b0.20");

    // =========================================================================
    // P4: Top-100 Passage/Fragment MaxSim Rerank (64w, stride 32, max 8 frags)
    // =========================================================================
    // Pre-encode fragments for all unique docs appearing in any query's top-100
    // (models pre-indexed fragment embeddings), and also measure on-the-fly
    // encoding latency on the first min(32, n_queries) queries.
    struct DocFrags {
        std::uint32_t offset = 0; // in fragment units (each kTotalDim floats)
        std::uint32_t count = 0;
    };
    std::vector<DocFrags> doc_frags(n_docs);
    std::vector<float> frag_vecs;
    {
        std::vector<std::uint8_t> needed(n_docs, 0);
        for (const auto& r : p0_rankings) {
            for (const auto& [sc, did] : r)
                needed[did] = 1;
        }
        std::vector<std::string_view> win_buf;
        std::vector<float> enc_buf(kTotalDim, 0.0f);
        for (std::size_t d = 0; d < n_docs; ++d) {
            if (!needed[d])
                continue;
            split_word_windows(fixture.doc_texts[d], 64, 32, 8, win_buf);
            const std::uint32_t off = static_cast<std::uint32_t>(frag_vecs.size() / kTotalDim);
            std::uint32_t cnt = 0;
            for (const auto& sv : win_buf) {
                if (hybrid.encode(sv, enc_buf)) {
                    frag_vecs.insert(frag_vecs.end(), enc_buf.begin(), enc_buf.end());
                    ++cnt;
                }
            }
            doc_frags[d] = {off, cnt};
        }
    }

    // Measure on-the-fly fragment encoding latency on a deterministic sample of queries.
    double p4_otf_enc_us_per_q = 0.0;
    {
        const std::size_t sample_q = std::min<std::size_t>(n_queries, 32u);
        std::vector<std::string_view> win_buf;
        std::vector<float> enc_buf(kTotalDim, 0.0f);
        const auto t0 = Clock::now();
        for (std::size_t q = 0; q < sample_q; ++q) {
            for (const auto& [sc, did] : p0_rankings[q]) {
                split_word_windows(fixture.doc_texts[did], 64, 32, 8, win_buf);
                for (const auto& sv : win_buf)
                    hybrid.encode(sv, enc_buf);
            }
        }
        p4_otf_enc_us_per_q =
            std::chrono::duration<double, std::micro>(Clock::now() - t0).count() / sample_q;
    }

    auto run_p4_maxsim = [&](float frag_w, const std::string& name) {
        std::vector<Ranking> out(n_queries);
        const auto t0 = Clock::now();
        for (std::size_t q = 0; q < n_queries; ++q) {
            const auto& cand = p0_rankings[q];
            const float* qv = q_hyb.data() + q * kTotalDim;
            auto& r = out[q];
            r.resize(cand.size());
            for (std::size_t i = 0; i < cand.size(); ++i) {
                const float doc_sim = cand[i].first;
                const std::uint32_t did = cand[i].second;
                const auto df = doc_frags[did];
                float max_f = doc_sim;
                if (df.count > 0) {
                    max_f = -std::numeric_limits<float>::infinity();
                    const float* base =
                        frag_vecs.data() + static_cast<std::size_t>(df.offset) * kTotalDim;
                    for (std::uint32_t f = 0; f < df.count; ++f) {
                        const float s = simeon::simd::dot(
                            qv, base + static_cast<std::size_t>(f) * kTotalDim, kTotalDim);
                        if (s > max_f)
                            max_f = s;
                    }
                }
                const float blended = (1.0f - frag_w) * doc_sim + frag_w * max_f;
                r[i] = {blended, did};
            }
            std::sort(r.begin(), r.end(), score_better);
        }
        const double score_ovr =
            std::chrono::duration<double, std::micro>(Clock::now() - t0).count() / n_queries;
        char note[96];
        std::snprintf(note, sizeof(note), "pre-enc=%.1fus otf=%.0fus w=%.2f", score_ovr,
                      p4_otf_enc_us_per_q, frag_w);
        record_variant(name, out, p0_us_per_q + score_ovr, score_ovr, false, note);
        return out;
    };

    const auto p4_w50 = run_p4_maxsim(0.50f, "P4-frag-maxsim-w0.50");
    const double p4_w50_ovr = rows.back().overhead_us_per_q;
    const auto p4_w30 = run_p4_maxsim(0.30f, "P4-frag-maxsim-w0.30");
    const double p4_w30_ovr = rows.back().overhead_us_per_q;

    // =========================================================================
    // P5: Best Combined Cascades (P2 + P4, P2 + P3)
    // =========================================================================
    run_p2_fusion(p3_full_k3_b20, FusionNorm::ZScore, 0.35f, p3_k3_ovr, "P5a-prf3all+bm25z35",
                  "P3(k3,b.2,all)+P2(z,w.35)");
    run_p2_fusion(p4_w50, FusionNorm::ZScore, 0.35f, p4_w50_ovr, "P5b-frag50+bm25z35",
                  "P4(w.50)+P2(z,w.35)");
    run_p2_fusion(p3_full_k5_b20, FusionNorm::ZScore, 0.35f, p3_k5_ovr, "P5c-prf5all+bm25z35",
                  "P3(k5,b.2,all)+P2(z,w.35)");
    run_p2_fusion(p4_w50, FusionNorm::ZScore, 0.45f, p4_w50_ovr, "P5d-frag50+bm25z45",
                  "P4(w.50)+P2(z,w.45)");
    run_p2_fusion(p4_w30, FusionNorm::ZScore, 0.45f, p4_w30_ovr, "P5e-frag30+bm25z45",
                  "P4(w.30)+P2(z,w.45)");

    apply_holm_bonferroni(rows);
    print_table(fixture.name, split, n_docs, n_queries, n_boot, rows);

    if (!per_query_jsonl_path.empty()) {
        std::ofstream ofs(per_query_jsonl_path, std::ios::out | std::ios::trunc);
        if (!ofs) {
            std::fprintf(stderr, "Failed to open --per-query-jsonl: %s\n",
                         per_query_jsonl_path.c_str());
            return 1;
        }
        for (const auto& r : rows) {
            for (const auto& qm : r.per_query) {
                ofs << simeon::experiment::per_query_metrics_json("phase7-precision-rerank", r.name,
                                                                  fixture.name, split, qm)
                    << '\n';
            }
        }
        std::printf("Wrote per-query JSONL to %s\n", per_query_jsonl_path.c_str());
    }

    return 0;
}
