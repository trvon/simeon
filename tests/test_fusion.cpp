#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstring>
#include <limits>
#include <utility>
#include <vector>

#include "simeon/fusion.hpp"

using simeon::fuse_zscore;
using simeon::Ranking;
using simeon::rrf_fuse;
using simeon::top_k;

namespace {

bool approx(float a, float b, float eps = 1e-6f) {
    return std::fabs(a - b) <= eps;
}

void test_rrf_two_lists_hand_computed() {
    // Two rankings:
    //   A: doc 0 first, doc 1 second
    //   B: doc 1 first, doc 0 second
    std::vector<std::pair<std::uint32_t, float>> a = {{0, 0.9f}, {1, 0.5f}};
    std::vector<std::pair<std::uint32_t, float>> b = {{1, 0.8f}, {0, 0.4f}};
    std::array<Ranking, 2> ins = {Ranking(a), Ranking(b)};
    auto fused = rrf_fuse(ins, 60.0f);

    assert(fused.size() == 2);
    // Both docs appear at rank 1 once and rank 2 once -> identical RRF score.
    const float expected = 1.0f / (60.0f + 1.0f) + 1.0f / (60.0f + 2.0f);
    assert(approx(fused[0].second, expected));
    assert(approx(fused[1].second, expected));
    // Tie-break by doc_id ascending.
    assert(fused[0].first == 0);
    assert(fused[1].first == 1);
}

void test_rrf_consensus_winner() {
    // Doc 5 ranks first in both lists => clearly highest.
    std::vector<std::pair<std::uint32_t, float>> a = {{5, 0.9f}, {3, 0.5f}, {1, 0.1f}};
    std::vector<std::pair<std::uint32_t, float>> b = {{5, 0.8f}, {1, 0.4f}, {3, 0.2f}};
    std::array<Ranking, 2> ins = {Ranking(a), Ranking(b)};
    auto fused = rrf_fuse(ins, 60.0f);
    assert(fused.size() == 3);
    assert(fused[0].first == 5);
}

void test_rrf_single_list_passthrough() {
    std::vector<std::pair<std::uint32_t, float>> a = {{2, 9.9f}, {0, 0.5f}, {7, 1.2f}};
    std::array<Ranking, 1> ins = {Ranking(a)};
    auto fused = rrf_fuse(ins, 60.0f);
    assert(fused.size() == 3);
    // Single-list fusion preserves the score-induced ranking.
    assert(fused[0].first == 2);
    assert(fused[1].first == 7);
    assert(fused[2].first == 0);
}

void test_rrf_empty_inputs() {
    std::vector<Ranking> ins;
    auto fused = rrf_fuse(ins, 60.0f);
    assert(fused.empty());
}

void test_top_k_basic() {
    std::vector<float> scores = {0.1f, 0.9f, 0.5f, 0.3f, 0.8f};
    auto t = top_k(scores, 3);
    assert(t.size() == 3);
    assert(t[0].first == 1); // 0.9
    assert(t[1].first == 4); // 0.8
    assert(t[2].first == 2); // 0.5
}

void test_top_k_clamps_to_size() {
    std::vector<float> scores = {0.1f, 0.9f};
    auto t = top_k(scores, 99);
    assert(t.size() == 2);
}

void test_top_k_tie_break_by_id() {
    std::vector<float> scores = {0.5f, 0.5f, 0.5f};
    auto t = top_k(scores, 3);
    assert(t.size() == 3);
    assert(t[0].first == 0);
    assert(t[1].first == 1);
    assert(t[2].first == 2);
}

void test_top_k_zero_returns_empty() {
    std::vector<float> scores = {0.1f, 0.2f};
    auto t = top_k(scores, 0);
    assert(t.empty());
}

// convex_fuse_z: single leg with weight 1 reproduces the z-scored leg.
void test_convex_fuse_z_single_leg_is_zscore() {
    const std::vector<float> leg{1.0f, 2.0f, 3.0f, 4.0f};
    const std::array<std::span<const float>, 1> legs{std::span<const float>(leg)};
    const std::array<float, 1> w{1.0f};
    std::vector<float> out(leg.size(), -99.0f);
    simeon::convex_fuse_z(std::span<const std::span<const float>>(legs), w, out);
    // mean 2.5, population sigma = sqrt(1.25)
    const float sd = std::sqrt(1.25f);
    for (std::size_t i = 0; i < leg.size(); ++i)
        assert(std::fabs(out[i] - (leg[i] - 2.5f) / sd) < 1e-4f);
}

// convex_fuse_z: hand-computed two-leg blend.
void test_convex_fuse_z_two_leg_hand_computed() {
    const std::vector<float> a{0.0f, 1.0f}; // z = {-1, +1}
    const std::vector<float> b{2.0f, 0.0f}; // z = {+1, -1}
    const std::array<std::span<const float>, 2> legs{std::span<const float>(a),
                                                     std::span<const float>(b)};
    const std::array<float, 2> w{0.75f, 0.25f};
    std::vector<float> out(2, 0.0f);
    simeon::convex_fuse_z(std::span<const std::span<const float>>(legs), w, out);
    assert(std::fabs(out[0] - (0.75f * -1.0f + 0.25f * 1.0f)) < 1e-4f);
    assert(std::fabs(out[1] - (0.75f * 1.0f + 0.25f * -1.0f)) < 1e-4f);
}

// convex_fuse_z: mismatched sizes / empty legs are a no-op (defensive contract).
void test_convex_fuse_z_degenerate_inputs() {
    std::vector<float> out(3, 7.0f);
    simeon::convex_fuse_z({}, {}, out);
    assert(out[0] == 7.0f); // legs empty -> untouched

    const std::vector<float> short_leg{1.0f, 2.0f};
    const std::array<std::span<const float>, 1> legs{std::span<const float>(short_leg)};
    const std::array<float, 1> w{1.0f};
    simeon::convex_fuse_z(std::span<const std::span<const float>>(legs), w, out);
    // size mismatch -> returns after zero-fill, no partial garbage
    for (float v : out)
        assert(v == 0.0f);

    // Mismatch on second leg must also leave zero-filled output, no partial write from leg 0.
    const std::vector<float> full_leg{1.0f, 2.0f, 3.0f};
    const std::array<std::span<const float>, 2> mixed_legs{std::span<const float>(full_leg),
                                                           std::span<const float>(short_leg)};
    const std::array<float, 2> w2{0.6f, 0.4f};
    std::fill(out.begin(), out.end(), 9.0f);
    simeon::convex_fuse_z(std::span<const std::span<const float>>(mixed_legs), w2, out);
    for (float v : out)
        assert(v == 0.0f);
}

void test_convex_fuse_z_constant_and_tiny_variance() {
    const std::vector<float> constant_leg{1e7f, 1e7f, 1e7f, 1e7f};
    const std::vector<float> tiny_leg{0.0f, 1e-13f, 0.0f, 1e-13f};
    const std::vector<float> active_leg{0.0f, 2.0f, 0.0f, 2.0f}; // mean=1, sd=1 -> {-1, +1, -1, +1}
    const std::array<std::span<const float>, 3> legs{std::span<const float>(constant_leg),
                                                     std::span<const float>(tiny_leg),
                                                     std::span<const float>(active_leg)};
    const std::array<float, 3> w{0.5f, 0.25f, 0.25f};
    std::vector<float> out(4, -1.0f);
    simeon::convex_fuse_z(std::span<const std::span<const float>>(legs), w, out);
    for (float v : out)
        assert(std::isfinite(v));
    assert(approx(out[0], -0.25f, 1e-5f));
    assert(approx(out[1], 0.25f, 1e-5f));
    assert(approx(out[2], -0.25f, 1e-5f));
    assert(approx(out[3], 0.25f, 1e-5f));
}

void test_convex_fuse_z_nan_and_inf_safe() {
    const float nan = std::numeric_limits<float>::quiet_NaN();
    const float inf = std::numeric_limits<float>::infinity();
    const std::vector<float> dirty_leg{nan, 1.0f, 3.0f, inf, -inf};
    const std::vector<float> all_bad{nan, inf, -inf, nan, inf};
    const std::array<std::span<const float>, 2> legs{std::span<const float>(dirty_leg),
                                                     std::span<const float>(all_bad)};
    const std::array<float, 2> w{0.6f, 0.4f};
    std::vector<float> out(5, 99.0f);
    simeon::convex_fuse_z(std::span<const std::span<const float>>(legs), w, out);
    for (float v : out)
        assert(std::isfinite(v));
    // Finite entries in dirty_leg are {1.0, 3.0} -> mean=2, sd=1 -> z={0, -1, +1, 0, 0}
    assert(approx(out[0], 0.0f, 1e-5f));
    assert(approx(out[1], -0.6f, 1e-5f));
    assert(approx(out[2], 0.6f, 1e-5f));
    assert(approx(out[3], 0.0f, 1e-5f));
    assert(approx(out[4], 0.0f, 1e-5f));

    // Non-finite weight is safely skipped.
    const std::array<float, 2> bad_w{nan, inf};
    simeon::convex_fuse_z(std::span<const std::span<const float>>(legs), bad_w, out);
    for (float v : out)
        assert(v == 0.0f);
}

void test_fuse_zscore_normal_weighted_and_equal() {
    std::vector<std::pair<std::uint32_t, float>> a = {{10, 0.0f}, {20, 2.0f}}; // z: 10->-1, 20->+1
    std::vector<std::pair<std::uint32_t, float>> b = {{10, 4.0f}, {20, 0.0f}}; // z: 10->+1, 20->-1
    std::array<Ranking, 2> ins = {Ranking(a), Ranking(b)};

    const std::array<float, 2> w = {0.75f, 0.25f};
    auto weighted = fuse_zscore(ins, w);
    assert(weighted.size() == 2);
    // doc 20: 0.75*(+1) + 0.25*(-1) = +0.5; doc 10: 0.75*(-1) + 0.25*(+1) = -0.5
    assert(weighted[0].first == 20);
    assert(approx(weighted[0].second, 0.5f, 1e-5f));
    assert(weighted[1].first == 10);
    assert(approx(weighted[1].second, -0.5f, 1e-5f));

    // Default equal weights (0.5, 0.5) -> both docs tie at 0.0 -> tie-break by doc_id ascending.
    auto equal = fuse_zscore(ins);
    assert(equal.size() == 2);
    assert(equal[0].first == 10);
    assert(equal[1].first == 20);
    assert(approx(equal[0].second, 0.0f, 1e-5f));
    assert(approx(equal[1].second, 0.0f, 1e-5f));
}

void test_fuse_zscore_constant_channel_and_tie_break() {
    std::vector<std::pair<std::uint32_t, float>> constant = {{7, 5.0f}, {2, 5.0f}, {5, 5.0f}};
    std::array<Ranking, 1> single = {Ranking(constant)};
    auto only_const = fuse_zscore(single);
    assert(only_const.size() == 3);
    assert(only_const[0].first == 2);
    assert(only_const[1].first == 5);
    assert(only_const[2].first == 7);
    for (const auto& [id, score] : only_const) {
        (void)id;
        assert(std::isfinite(score));
        assert(approx(score, 0.0f, 1e-6f));
    }

    // Constant channel + informative channel: constant channel contributes 0, informative wins.
    std::vector<std::pair<std::uint32_t, float>> informative = {{7, 10.0f}, {2, 2.0f}, {5, 6.0f}};
    std::array<Ranking, 2> both = {Ranking(constant), Ranking(informative)};
    const std::array<float, 2> w = {0.6f, 0.4f};
    auto fused = fuse_zscore(both, w);
    assert(fused.size() == 3);
    assert(fused[0].first == 7);
    assert(fused[1].first == 5);
    assert(fused[2].first == 2);
    for (const auto& [id, score] : fused) {
        (void)id;
        assert(std::isfinite(score));
    }
}

void test_fuse_zscore_empty_and_mismatched() {
    std::vector<Ranking> none;
    assert(fuse_zscore(none).empty());

    std::vector<std::pair<std::uint32_t, float>> empty_list;
    std::array<Ranking, 2> empties = {Ranking(empty_list), Ranking(empty_list)};
    assert(fuse_zscore(empties).empty());

    std::vector<std::pair<std::uint32_t, float>> a = {{1, 1.0f}, {2, 2.0f}};
    std::array<Ranking, 1> ins = {Ranking(a)};
    const std::array<float, 2> bad_w = {0.5f, 0.5f};
    assert(fuse_zscore(ins, bad_w).empty());
}

void test_fuse_zscore_nan_inf_inputs() {
    const float nan = std::numeric_limits<float>::quiet_NaN();
    const float inf = std::numeric_limits<float>::infinity();
    std::vector<std::pair<std::uint32_t, float>> dirty = {
        {3, nan}, {1, 1.0f}, {2, 3.0f}, {4, inf}, {5, -inf}};
    std::vector<std::pair<std::uint32_t, float>> all_bad = {{1, nan}, {2, inf}};
    std::array<Ranking, 2> ins = {Ranking(dirty), Ranking(all_bad)};
    const std::array<float, 2> w = {0.8f, 0.2f};
    auto fused = fuse_zscore(ins, w);
    assert(fused.size() == 5);
    for (const auto& [id, score] : fused) {
        (void)id;
        assert(std::isfinite(score));
    }
    // doc 2 -> +0.8; docs 3,4,5 -> 0.0 (tie-break ascending: 3, 4, 5); doc 1 -> -0.8
    assert(fused[0].first == 2);
    assert(approx(fused[0].second, 0.8f, 1e-5f));
    assert(fused[1].first == 3);
    assert(fused[2].first == 4);
    assert(fused[3].first == 5);
    assert(approx(fused[1].second, 0.0f, 1e-6f));
    assert(fused[4].first == 1);
    assert(approx(fused[4].second, -0.8f, 1e-5f));

    // Duplicate doc_ids within a channel are deduplicated (max finite score) before stats.
    std::vector<std::pair<std::uint32_t, float>> dups = {{1, 5.0f}, {1, 10.0f}, {2, 0.0f}};
    std::array<Ranking, 1> dup_in = {Ranking(dups)};
    auto deduped = fuse_zscore(dup_in);
    assert(deduped.size() == 2);
    assert(deduped[0].first == 1 && approx(deduped[0].second, 1.0f, 1e-5f));
    assert(deduped[1].first == 2 && approx(deduped[1].second, -1.0f, 1e-5f));

    // Zero-weight leg must not inject 0.0-score docs above negative z-score docs from active legs.
    std::vector<std::pair<std::uint32_t, float>> active = {{1, 0.0f}, {2, 2.0f}};
    std::vector<std::pair<std::uint32_t, float>> dropped = {{99, 100.0f}};
    std::array<Ranking, 2> zw_in = {Ranking(active), Ranking(dropped)};
    const std::array<float, 2> zw = {1.0f, 0.0f};
    auto zw_out = fuse_zscore(zw_in, zw);
    assert(zw_out.size() == 2);
    assert(zw_out[0].first == 2 && zw_out[1].first == 1);

    // Extreme finite weight (FLT_MAX) must not produce Inf/NaN.
    const std::array<float, 1> huge_w = {std::numeric_limits<float>::max()};
    auto huge_out = fuse_zscore(dup_in, huge_w);
    for (const auto& [id, score] : huge_out) {
        (void)id;
        assert(std::isfinite(score));
    }
}

} // namespace

int main() {
    test_rrf_two_lists_hand_computed();
    test_rrf_consensus_winner();
    test_rrf_single_list_passthrough();
    test_rrf_empty_inputs();
    test_top_k_basic();
    test_top_k_clamps_to_size();
    test_top_k_tie_break_by_id();
    test_top_k_zero_returns_empty();
    test_convex_fuse_z_single_leg_is_zscore();
    test_convex_fuse_z_two_leg_hand_computed();
    test_convex_fuse_z_degenerate_inputs();
    test_convex_fuse_z_constant_and_tiny_variance();
    test_convex_fuse_z_nan_and_inf_safe();
    test_fuse_zscore_normal_weighted_and_equal();
    test_fuse_zscore_constant_channel_and_tie_break();
    test_fuse_zscore_empty_and_mismatched();
    test_fuse_zscore_nan_inf_inputs();
    return 0;
}
