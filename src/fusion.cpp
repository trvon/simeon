#include "simeon/fusion.hpp"

#include <algorithm>
#include <cmath>
#include <unordered_map>

#include "simeon/bm25.hpp"
#include "simeon/simd.hpp"

namespace simeon {

namespace {

void sort_desc_by_score(std::vector<std::pair<std::uint32_t, float>>& v) {
    std::sort(v.begin(), v.end(), [](const auto& a, const auto& b) {
        const bool fa = std::isfinite(a.second);
        const bool fb = std::isfinite(b.second);
        if (fa != fb)
            return fa;
        if (fa && a.second != b.second)
            return a.second > b.second;
        return a.first < b.first;
    });
}

} // namespace

std::vector<std::pair<std::uint32_t, float>> rrf_fuse(std::span<const Ranking> rankings, float k) {
    std::unordered_map<std::uint32_t, float> acc;
    for (const auto& ranking : rankings) {
        std::vector<std::pair<std::uint32_t, float>> sorted(ranking.begin(), ranking.end());
        sort_desc_by_score(sorted);
        for (std::size_t r = 0; r < sorted.size(); ++r) {
            acc[sorted[r].first] += 1.0f / (k + static_cast<float>(r + 1));
        }
    }
    std::vector<std::pair<std::uint32_t, float>> out(acc.begin(), acc.end());
    sort_desc_by_score(out);
    return out;
}

void score_bm25_variants_rrf(std::span<const Bm25Index* const> variants, std::string_view query,
                             std::span<float> out_scores, float k_rrf) {
    std::fill(out_scores.begin(), out_scores.end(), 0.0f);
    if (variants.empty() || out_scores.empty())
        return;
    const std::size_t nd = out_scores.size();
    std::vector<std::vector<std::pair<std::uint32_t, float>>> per_variant(variants.size());
    std::vector<float> scratch(nd, 0.0f);
    for (std::size_t v = 0; v < variants.size(); ++v) {
        if (variants[v] == nullptr)
            continue;
        std::fill(scratch.begin(), scratch.end(), 0.0f);
        variants[v]->score(query, scratch);
        per_variant[v].reserve(nd);
        for (std::uint32_t d = 0; d < nd; ++d) {
            if (std::isfinite(scratch[d]) && scratch[d] > 0.0f) {
                per_variant[v].push_back({d, scratch[d]});
            }
        }
    }
    std::vector<Ranking> ins;
    ins.reserve(variants.size());
    for (const auto& r : per_variant)
        ins.emplace_back(r);
    auto fused = rrf_fuse(ins, k_rrf);
    for (const auto& [did, score] : fused) {
        if (did < nd)
            out_scores[did] = score;
    }
}

std::vector<std::pair<std::uint32_t, float>> top_k(std::span<const float> scores, std::uint32_t k) {
    const std::uint32_t n = static_cast<std::uint32_t>(scores.size());
    if (k > n)
        k = n;
    std::vector<std::pair<std::uint32_t, float>> all(n);
    for (std::uint32_t i = 0; i < n; ++i)
        all[i] = {i, scores[i]};
    std::partial_sort(all.begin(), all.begin() + k, all.end(), [](const auto& a, const auto& b) {
        const bool fa = std::isfinite(a.second);
        const bool fb = std::isfinite(b.second);
        if (fa != fb)
            return fa;
        if (fa && a.second != b.second)
            return a.second > b.second;
        return a.first < b.first;
    });
    all.resize(k);
    return all;
}

namespace {

struct ZScoreStats {
    double mean = 0.0;
    double inv_sd = 0.0;
    bool valid = false;
};

template <typename Iter, typename Getter>
ZScoreStats compute_zscore_stats(Iter begin, Iter end, Getter get_score) noexcept {
    std::size_t finite_count = 0;
    double sum = 0.0;
    double min_val = 0.0;
    double max_val = 0.0;
    for (auto it = begin; it != end; ++it) {
        const float raw = get_score(*it);
        if (!std::isfinite(raw))
            continue;
        const double x = static_cast<double>(raw);
        if (finite_count == 0) {
            min_val = x;
            max_val = x;
        } else {
            if (x < min_val)
                min_val = x;
            if (x > max_val)
                max_val = x;
        }
        sum += x;
        ++finite_count;
    }
    if (finite_count == 0 || min_val == max_val)
        return {};

    const double mean = sum / static_cast<double>(finite_count);
    if (!std::isfinite(mean))
        return {};

    double var = 0.0;
    for (auto it = begin; it != end; ++it) {
        const float raw = get_score(*it);
        if (!std::isfinite(raw))
            continue;
        const double d = static_cast<double>(raw) - mean;
        var += d * d;
    }
    const double sd = std::sqrt(var / static_cast<double>(finite_count));
    if (!std::isfinite(sd) || sd <= 1e-12)
        return {};

    const double inv_sd = 1.0 / sd;
    if (!std::isfinite(inv_sd))
        return {};

    return ZScoreStats{mean, inv_sd, true};
}

} // namespace

void convex_fuse_z(std::span<const std::span<const float>> legs, std::span<const float> weights,
                   std::span<float> out_scores) noexcept {
    const std::size_t n = out_scores.size();
    if (legs.empty() || weights.size() != legs.size())
        return;
    std::fill(out_scores.begin(), out_scores.end(), 0.0f);
    if (n == 0)
        return;
    for (const auto& leg : legs) {
        if (leg.size() != n)
            return;
    }
    for (std::size_t l = 0; l < legs.size(); ++l) {
        const float w = weights[l];
        if (!std::isfinite(w) || w == 0.0f)
            continue;
        const auto stats = compute_zscore_stats(legs[l].begin(), legs[l].end(),
                                                [](float x) noexcept { return x; });
        if (!stats.valid)
            continue;
        for (std::size_t i = 0; i < n; ++i) {
            const float x = legs[l][i];
            if (!std::isfinite(x))
                continue;
            const float z =
                static_cast<float>((static_cast<double>(x) - stats.mean) * stats.inv_sd);
            if (!std::isfinite(z))
                continue;
            const float term = w * z;
            if (!std::isfinite(term))
                continue;
            const float next = out_scores[i] + term;
            if (std::isfinite(next))
                out_scores[i] = next;
        }
    }
}

std::vector<std::pair<std::uint32_t, float>> fuse_zscore(std::span<const Ranking> rankings,
                                                         std::span<const float> weights) {
    if (rankings.empty())
        return {};
    if (!weights.empty() && weights.size() != rankings.size())
        return {};

    const float default_w = 1.0f / static_cast<float>(rankings.size());
    std::unordered_map<std::uint32_t, float> acc;
    std::unordered_map<std::uint32_t, float> dedup;
    for (std::size_t l = 0; l < rankings.size(); ++l) {
        const auto& ranking = rankings[l];
        if (ranking.empty())
            continue;
        const float w = weights.empty() ? default_w : weights[l];
        if (!std::isfinite(w) || w == 0.0f)
            continue;

        // Deduplicate doc_ids within this channel (keeping max finite score; NaN/Inf only if no
        // finite score exists for that doc_id) so duplicate entries never skew stats or double-add.
        dedup.clear();
        dedup.reserve(ranking.size());
        for (const auto& [doc_id, raw_score] : ranking) {
            auto [it, inserted] = dedup.emplace(doc_id, raw_score);
            if (!inserted) {
                const bool cur_fin = std::isfinite(it->second);
                const bool new_fin = std::isfinite(raw_score);
                if (new_fin && (!cur_fin || raw_score > it->second))
                    it->second = raw_score;
            }
        }

        const auto stats = compute_zscore_stats(
            dedup.begin(), dedup.end(),
            [](const std::pair<const std::uint32_t, float>& p) noexcept { return p.second; });
        for (const auto& [doc_id, raw_score] : dedup) {
            auto& entry = acc[doc_id];
            if (!stats.valid || !std::isfinite(raw_score))
                continue;
            const float z =
                static_cast<float>((static_cast<double>(raw_score) - stats.mean) * stats.inv_sd);
            if (!std::isfinite(z))
                continue;
            const float term = w * z;
            if (!std::isfinite(term))
                continue;
            const float next = entry + term;
            if (std::isfinite(next))
                entry = next;
        }
    }
    std::vector<std::pair<std::uint32_t, float>> out(acc.begin(), acc.end());
    sort_desc_by_score(out);
    return out;
}

} // namespace simeon
