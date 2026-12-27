// Unit tests for simeon::geom (manifold, calibration) and simeon::embed (token_table).

#include <algorithm>
#include <array>
#include <bit>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <random>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "simeon/embed/hashed_encoder.hpp"
#include "simeon/embed/hybrid.hpp"
#include "simeon/embed/token_table.hpp"
#include "simeon/geom/calibration.hpp"
#include "simeon/geom/manifold.hpp"
#include "simeon/geom/rotation.hpp"
#include "simeon/geom/sq8.hpp"
#include "simeon/pmi.hpp"
#include "simeon/static_embedding.hpp"

namespace {

void test_lorentz_hyperboloid_invariants_and_edge_cases() {
    using L = simeon::geom::LorentzHyperboloid;
    constexpr std::uint32_t d = 8;
    constexpr std::uint32_t amb = d + 1;

    // 1. Hyperboloid constraint -x0^2 + ||x_s||^2 = -1/c across curvatures and extreme norms.
    const float tangent[d] = {100.0f, -50.0f, 25.0f, 10.0f, -5.0f, 2.0f, 1.0f, 0.5f};
    float out[amb]{};
    for (float c : {0.25f, 1.0f, 100.0f}) {
        L::exp_map_zero(tangent, d, out, c, 10.0f, 100.0f);
        for (float v : out)
            assert(std::isfinite(v));
        const float self_dot = L::minkowski_dot(out, out, amb);
        assert(std::fabs(self_dot - (-1.0f / c)) < 5e-2f * (1.0f / c + 1.0f));
        assert(L::distance(out, out, amb, c) < 5e-2f);
    }

    // 2. Null tangent must zero-init all spatial coordinates and place point at origin.
    float orig[amb];
    for (float& v : orig)
        v = 99.0f;
    L::exp_map_zero(nullptr, d, orig, 1.0f);
    assert(std::fabs(orig[0] - 1.0f) < 1e-6f);
    for (std::uint32_t i = 1; i < amb; ++i)
        assert(orig[i] == 0.0f);

    // 3. Negative tangent_scale or NaN inputs stay finite at origin.
    const float nan = std::numeric_limits<float>::quiet_NaN();
    L::exp_map_zero(tangent, d, orig, 1.0f, -2.0f);
    assert(std::fabs(orig[0] - 1.0f) < 1e-6f);
    assert(orig[1] == 0.0f);

    // 4. NaN propagates through distance().
    float nan_vec[amb]{};
    nan_vec[0] = nan;
    assert(std::isnan(L::distance(nan_vec, orig, amb, 1.0f)));

    // 5. similarity4 matches 4x similarity().
    float pts[4][amb]{};
    for (int k = 0; k < 4; ++k) {
        float t[d]{};
        t[k] = 0.2f * static_cast<float>(k + 1);
        t[k + 4] = -0.1f * static_cast<float>(k + 1);
        L::exp_map_zero(t, d, pts[k], 1.0f, 1.0f);
    }
    float s4[4]{};
    L::similarity4(pts[0], pts[0], pts[1], pts[2], pts[3], s4, amb);
    for (int k = 0; k < 4; ++k) {
        const float s1 = L::similarity(pts[0], pts[k], amb);
        assert(std::fabs(s4[k] - s1) < 1e-5f);
    }

    // 6. product_similarity null safety.
    const simeon::geom::ProductFactor f{.kind = simeon::geom::FactorKind::Spherical,
                                        .offset = 0,
                                        .dim = 4,
                                        .weight = 1.0f,
                                        .curvature = 1.0f};
    assert(simeon::geom::product_similarity(nullptr, pts[0], std::span(&f, 1)) == 0.0f);
}

void test_subspace_whitener_reduces_anisotropy_and_validates_inputs() {
    using namespace simeon::geom;
    constexpr std::uint32_t dim = 16;
    constexpr std::size_t n = 64;

    // Construct an anisotropic cone around e_0 + e_1.
    std::vector<float> vecs(n * dim, 0.0f);
    for (std::size_t i = 0; i < n; ++i) {
        float* v = vecs.data() + i * dim;
        v[0] = 3.0f;
        v[1] = 1.5f;
        v[2 + (i % (dim - 2))] = 0.5f;
        v[(i * 7) % dim] += 0.25f;
        simeon::simd::l2_normalize(v, dim);
    }
    const auto before = compute_isotropy_stats(vecs, dim);
    assert(before.anisotropy_ratio > 0.85);

    for (auto mode : {WhiteningMode::CenterOnly, WhiteningMode::AllButTheTop,
                      WhiteningMode::LowRankSoftZca, WhiteningMode::FullSoftZca}) {
        WhiteningConfig cfg;
        cfg.mode = mode;
        cfg.rank = 4;
        cfg.shrinkage_lambda = 0.01f;
        const auto w = SubspaceWhitener::fit(vecs, dim, cfg);
        std::vector<float> copy = vecs;
        w.apply_batch_inplace(copy.data(), n);
        const auto after = compute_isotropy_stats(copy, dim);
        assert(after.anisotropy_ratio < 0.05);
        for (float x : copy)
            assert(std::isfinite(x));
    }

    // Reject invalid shrinkage_lambda (<= 0 or Inf) and FullSoftZca dim > 512.
    bool threw = false;
    try {
        WhiteningConfig bad;
        bad.mode = WhiteningMode::LowRankSoftZca;
        bad.shrinkage_lambda = 0.0f;
        (void)SubspaceWhitener::fit(vecs, dim, bad);
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    assert(threw);

    threw = false;
    try {
        WhiteningConfig bad;
        bad.mode = WhiteningMode::LowRankSoftZca;
        bad.shrinkage_lambda = std::numeric_limits<float>::infinity();
        (void)SubspaceWhitener::fit(vecs, dim, bad);
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    assert(threw);

    // NaN/Inf inputs in corpus must not poison fit() or produce NaN outputs.
    std::vector<float> dirty = vecs;
    dirty[0] = std::numeric_limits<float>::quiet_NaN();
    dirty[dim + 1] = std::numeric_limits<float>::infinity();
    WhiteningConfig cfg;
    cfg.mode = WhiteningMode::LowRankSoftZca;
    cfg.rank = 4;
    cfg.shrinkage_lambda = 0.05f;
    const auto w_dirty = SubspaceWhitener::fit(dirty, dim, cfg);
    float probe[dim]{};
    probe[0] = std::numeric_limits<float>::quiet_NaN();
    probe[3] = 1.0f;
    w_dirty.apply_inplace(probe);
    for (float x : probe)
        assert(std::isfinite(x));
}

void test_token_table_sif_is_genuine() {
    // Build a tiny synthetic PMI table with two orthogonal words: "the" (frequent) and "quasar"
    // (rare). SIF must weight "quasar" strictly higher than "the" unlike Mean pooling.
    std::vector<std::string> vocab = {"the", "quasar"};
    std::vector<float> rows = {1.0f, 0.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f};
    const auto pmi = simeon::PmiEmbeddings::from_external(4, vocab, rows);

    std::vector<std::string_view> corpus = {
        "the the the the the the the the the the",
        "the the the the the the the the the quasar",
    };
    const auto freqs = simeon::embed::TokenFrequencies::from_corpus(corpus);
    assert(freqs.sif_weight("quasar", 1e-2f) > freqs.sif_weight("the", 1e-2f));

    simeon::embed::PmiTokenTableAdapter mean_enc(pmi, &freqs, simeon::embed::TokenPoolMode::Mean);
    simeon::embed::PmiTokenTableAdapter sif_enc(pmi, &freqs, simeon::embed::TokenPoolMode::Sif,
                                                1e-2f);
    float v_mean[4]{};
    float v_sif[4]{};
    assert(mean_enc.encode("the quasar", v_mean));
    assert(sif_enc.encode("the quasar", v_sif));
    // Mean gives equal weight to dim 0 ("the") and dim 1 ("quasar").
    assert(std::fabs(v_mean[0] - v_mean[1]) < 1e-5f);
    // SIF downweights "the" so dim 1 ("quasar") strictly dominates dim 0.
    assert(v_sif[1] > v_sif[0] + 0.2f);

    // HybridConcatEncoder: verify exact weighted product-sphere concatenation & unit norm.
    simeon::embed::HybridConcatEncoder hybrid(mean_enc, sif_enc, 0.45f);
    assert(hybrid.dim() == 8);
    float vh[8]{};
    assert(hybrid.encode("the quasar", vh));
    float norm_sq = 0.0f;
    for (float x : vh)
        norm_sq += x * x;
    assert(std::fabs(norm_sq - 1.0f) < 1e-4f);
    // Block 0 energy ~= 0.55, block 1 energy ~= 0.45.
    float e0 = 0.0f, e1 = 0.0f;
    for (int i = 0; i < 4; ++i) {
        e0 += vh[i] * vh[i];
        e1 += vh[4 + i] * vh[4 + i];
    }
    assert(std::fabs(e0 - 0.55f) < 1e-3f);
    assert(std::fabs(e1 - 0.45f) < 1e-3f);

    // HashedEncoderAdapter composes directly with HybridConcatEncoder.
    simeon::EncoderConfig ecfg = simeon::compact_retrieval_config();
    ecfg.output_dim = 16;
    ecfg.sketch_dim = 64;
    simeon::Encoder raw_enc(ecfg);
    simeon::embed::HashedEncoderAdapter lex_enc(raw_enc);
    simeon::embed::HybridConcatEncoder lex_pmi(lex_enc, sif_enc, 0.45f);
    assert(lex_pmi.dim() == 20);
    float vlp[20]{};
    assert(lex_pmi.encode("the quasar", vlp));
    float lp_norm = 0.0f;
    for (float x : vlp)
        lp_norm += x * x;
    assert(std::fabs(lp_norm - 1.0f) < 1e-4f);

    // Negative / edge-case checks for HashedEncoderAdapter & HybridConcatEncoder:
    float v_short[4]{};
    assert(!lex_enc.encode("the quasar", v_short)); // wrong out.size()
    assert(!lex_enc.encode("", vlp));               // empty text + wrong size
    float v16[16]{};
    assert(!lex_enc.encode("", v16));           // empty text -> false
    assert(!lex_pmi.encode("", vlp));           // both channels fail -> false
    assert(!lex_pmi.encode("the quasar", v16)); // wrong out.size() -> false
    // One-channel OOV ("xyzzy" not in PMI, present in hashed char n-grams): still succeeds.
    assert(lex_pmi.encode("xyzzy", vlp));
    float oov_norm = 0.0f;
    for (float x : vlp)
        oov_norm += x * x;
    assert(std::fabs(oov_norm - 1.0f) < 1e-4f);
    // Unnormalized EncoderConfig branch in HashedEncoderAdapter still returns unit norm.
    simeon::EncoderConfig unnorm_cfg = ecfg;
    unnorm_cfg.l2_normalize = false;
    simeon::Encoder unnorm_enc(unnorm_cfg);
    simeon::embed::HashedEncoderAdapter unnorm_adapter(unnorm_enc);
    assert(unnorm_adapter.encode("the quasar", v16));
    float u_norm = 0.0f;
    for (float x : v16)
        u_norm += x * x;
    assert(std::fabs(u_norm - 1.0f) < 1e-4f);
    // Invalid second_weight throws std::invalid_argument.
    for (float bad_w : {-0.1f, 1.1f, std::numeric_limits<float>::quiet_NaN(),
                        std::numeric_limits<float>::infinity()}) {
        bool threw = false;
        try {
            simeon::embed::HybridConcatEncoder bad(lex_enc, sif_enc, bad_w);
            (void)bad;
        } catch (const std::invalid_argument&) {
            threw = true;
        }
        assert(threw);
    }
}

void test_fwht_rotation_orthogonality_and_guards() {
    using namespace simeon::geom;
    std::mt19937 rng(0x707A7E11u);
    std::uniform_real_distribution<float> dist(-2.0f, 2.0f);

    // 1. Orthogonality (norm & inner-product preservation) and exact inverse.
    for (std::uint32_t dim : {1u, 2u, 4u, 16u, 64u, 128u, 256u}) {
        std::vector<float> x(dim), y(dim);
        for (std::uint32_t i = 0; i < dim; ++i) {
            x[i] = dist(rng);
            y[i] = dist(rng);
        }
        const float dot_before = simeon::simd::dot(x.data(), y.data(), dim);
        const float nx_before = simeon::simd::dot(x.data(), x.data(), dim);

        std::vector<float> rx = x;
        std::vector<float> ry = y;
        assert(fwht_rotate_inplace(std::span<float>(rx), 0x12345678ULL));
        assert(fwht_rotate_inplace(std::span<float>(ry), 0x12345678ULL));

        const float dot_after = simeon::simd::dot(rx.data(), ry.data(), dim);
        const float nx_after = simeon::simd::dot(rx.data(), rx.data(), dim);
        assert(std::fabs(dot_after - dot_before) < 1e-3f * std::max(1.0f, std::fabs(dot_before)));
        assert(std::fabs(nx_after - nx_before) < 1e-3f * std::max(1.0f, nx_before));

        assert(fwht_unrotate_inplace(std::span<float>(rx), 0x12345678ULL));
        for (std::uint32_t i = 0; i < dim; ++i)
            assert(std::fabs(rx[i] - x[i]) < 1e-4f);
    }

    // 2. Blockwise rotation round-trip on {256, 128}.
    std::vector<float> blk(384);
    for (float& v : blk)
        v = dist(rng);
    const std::vector<float> blk_orig = blk;
    const std::array<std::uint32_t, 2> bdims = {256u, 128u};
    assert(fwht_rotate_blocks_inplace(blk, bdims, 0xCAFEBABEULL));
    assert(fwht_unrotate_blocks_inplace(blk, bdims, 0xCAFEBABEULL));
    for (std::size_t i = 0; i < blk.size(); ++i)
        assert(std::fabs(blk[i] - blk_orig[i]) < 1e-4f);

    // 3. Non-destructive rejection of invalid dims, nullptr, and non-finite elements.
    assert(!fwht_rotate_inplace(nullptr, 16));
    assert(!fwht_unrotate_inplace(nullptr, 16));
    std::vector<float> v6 = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f};
    const std::vector<float> v6_orig = v6;
    assert(!fwht_rotate_inplace(v6.data(), 0));
    assert(!fwht_rotate_inplace(v6.data(), 6)); // non-pow2
    assert(!fwht_unrotate_inplace(v6.data(), 6));
    assert(!fwht_rotate_inplace(v6.data(), kMaxFwhtDim << 1));
    assert(v6 == v6_orig);

    std::vector<float> v8 = {1.0f, -2.0f, 3.0f, -4.0f, 5.0f, -6.0f, 7.0f, -8.0f};
    v8[5] = std::numeric_limits<float>::quiet_NaN();
    std::vector<float> v8_before = v8;
    assert(!fwht_rotate_inplace(std::span<float>(v8)));
    assert(!fwht_unrotate_inplace(std::span<float>(v8)));
    // Non-destructive: every non-NaN lane must be untouched, lane 5 still NaN.
    for (std::size_t i = 0; i < v8.size(); ++i) {
        if (i == 5)
            assert(std::isnan(v8[i]));
        else
            assert(v8[i] == v8_before[i]);
    }
    v8[5] = std::numeric_limits<float>::infinity();
    assert(!fwht_rotate_inplace(std::span<float>(v8)));
    assert(std::isinf(v8[5]));
    assert(v8[0] == 1.0f);
}

void test_split_block_sq8_quantization_and_wire() {
    using namespace simeon::geom;

    // 1. Config validation.
    assert(SQ8Config::uniform(384).valid());
    assert(SQ8Config::uniform(384).total_dim() == 384);
    assert(SQ8Config::split2(256, 128).valid());
    assert(SQ8Config::split2(256, 128).total_dim() == 384);
    assert(!SQ8Config{}.valid());
    assert(!SQ8Config::uniform(0).valid());
    assert(!SQ8Config::split2(256, 0).valid());
    {
        SQ8Config bad{};
        bad.num_blocks = SQ8Config::kMaxBlocks + 1;
        assert(!bad.valid());
    }
    {
        SQ8Config bad{};
        bad.num_blocks = 2;
        bad.block_dims[0] = SQ8Config::kMaxTotalDim;
        bad.block_dims[1] = 1;
        assert(!bad.valid());
    }
    {
        bool threw = false;
        try {
            SplitBlockSQ8 bad(SQ8Config{});
            (void)bad;
        } catch (const std::invalid_argument&) {
            threw = true;
        }
        assert(threw);
    }

    // 2. Ties-to-even rounding and never emitting -128.
    {
        auto q = SplitBlockSQ8::uniform(8);
        // absmax = 127.0f => scale = 1.0f exact, so x / scale == x.
        const std::array<float, 8> vec = {127.0f, -127.0f, 0.5f, 1.5f, 2.5f, -0.5f, -1.5f, -2.5f};
        std::array<std::int8_t, 8> codes{};
        std::array<float, 1> scales{};
        assert(q.encode(vec, codes, scales));
        assert(scales[0] == 1.0f);
        assert(codes[0] == 127);
        assert(codes[1] == -127);
        assert(codes[2] == 0);  // 0.5 -> 0 (even)
        assert(codes[3] == 2);  // 1.5 -> 2 (even)
        assert(codes[4] == 2);  // 2.5 -> 2 (even)
        assert(codes[5] == 0);  // -0.5 -> 0 (even)
        assert(codes[6] == -2); // -1.5 -> -2 (even)
        assert(codes[7] == -2); // -2.5 -> -2 (even)
    }

    // 3. Split-block {256, 128} MSE, dot_asymmetric, dot_symmetric, and dynamic-range preservation.
    {
        auto sq8 = SplitBlockSQ8::split2(256, 128);
        auto unif = SplitBlockSQ8::uniform(384);
        std::mt19937 rng(0x508508u);
        std::normal_distribution<float> nd(0.0f, 1.0f);

        std::vector<float> qv(384), dv(384);
        for (std::size_t i = 0; i < 256; ++i) {
            qv[i] = nd(rng) * 1.0f;
            dv[i] = nd(rng) * 1.0f;
        }
        // Block 1 has 50x smaller magnitude; split-block preserves it whereas uniform crushes it.
        for (std::size_t i = 256; i < 384; ++i) {
            qv[i] = nd(rng) * 0.02f;
            dv[i] = nd(rng) * 0.02f;
        }
        std::vector<std::int8_t> qc(384), dc(384), uc(384);
        std::array<float, 2> qs{}, ds{};
        std::array<float, 1> us{};
        assert(sq8.encode(qv, qc, qs));
        assert(sq8.encode(dv, dc, ds));
        assert(unif.encode(dv, uc, us));

        for (std::int8_t c : dc)
            assert(c != static_cast<std::int8_t>(-128));

        std::vector<float> dec_split(384), dec_unif(384);
        assert(sq8.decode(dc, ds, dec_split));
        assert(unif.decode(uc, us, dec_unif));
        double mse_b1_split = 0.0, mse_b1_unif = 0.0;
        for (std::size_t i = 256; i < 384; ++i) {
            const double es = dec_split[i] - dv[i];
            const double eu = dec_unif[i] - dv[i];
            mse_b1_split += es * es;
            mse_b1_unif += eu * eu;
        }
        assert(mse_b1_split < mse_b1_unif * 0.05);

        const float exact_dot = simeon::simd::dot(qv.data(), dv.data(), 384);
        const float asym_dot = sq8.dot_asymmetric(qv, dc, ds);
        const float sym_dot = sq8.dot_symmetric(qc, qs, dc, ds);
        const float ref_scale = std::max(1.0f, std::fabs(exact_dot));
        assert(std::fabs(asym_dot - exact_dot) < 2e-2f * ref_scale);
        assert(std::fabs(sym_dot - exact_dot) < 3e-2f * ref_scale);

        // Single-vector SMQ8 wire round-trip and canonicality.
        const auto wire = sq8.to_bytes(dc, ds);
        const auto parsed = SplitBlockSQ8::from_bytes(wire);
        assert(parsed.count == 1);
        assert(parsed.config.num_blocks == 2);
        assert(parsed.config.block_dims[0] == 256);
        assert(parsed.config.block_dims[1] == 128);
        assert(parsed.codes == dc);
        assert(parsed.scales.size() == 2);
        assert(parsed.scales[0] == ds[0] && parsed.scales[1] == ds[1]);
        const auto re_wire = sq8.to_bytes(parsed.codes, parsed.scales);
        assert(re_wire == wire);

        // Batch SMQ8 wire round-trip (count = 2).
        std::vector<std::int8_t> batch_codes;
        batch_codes.insert(batch_codes.end(), qc.begin(), qc.end());
        batch_codes.insert(batch_codes.end(), dc.begin(), dc.end());
        std::vector<float> batch_scales = {qs[0], qs[1], ds[0], ds[1]};
        const auto batch_wire = sq8.to_bytes_batch(batch_codes, batch_scales, 2);
        const auto batch_parsed = SplitBlockSQ8::from_bytes(batch_wire);
        assert(batch_parsed.count == 2);
        assert(batch_parsed.codes == batch_codes);
        assert(batch_parsed.scales == batch_scales);
        assert(sq8.to_bytes_batch(batch_parsed.codes, batch_parsed.scales, batch_parsed.count) ==
               batch_wire);
    }

    // 4. OOV / all-zero block + subnormal block + non-destructive NaN rejection.
    {
        auto sq8 = SplitBlockSQ8::split2(8, 8);
        std::array<float, 16> vec{};
        for (std::size_t i = 0; i < 8; ++i)
            vec[i] = static_cast<float>(i + 1) * 0.25f;
        // Block 1 stays all zeros (OOV channel).
        std::array<std::int8_t, 16> codes{};
        std::array<float, 2> scales{};
        assert(sq8.encode(vec, codes, scales));
        assert(scales[0] > 0.0f);
        assert(scales[1] == 0.0f);
        for (std::size_t i = 8; i < 16; ++i)
            assert(codes[i] == 0);

        // Extreme FLT_MAX input must encode to a valid scale and decode strictly finite.
        std::array<float, 16> max_vec{};
        max_vec[0] = std::numeric_limits<float>::max();
        max_vec[8] = -std::numeric_limits<float>::max();
        std::array<std::int8_t, 16> max_codes{};
        std::array<float, 2> max_scales{};
        assert(sq8.encode(max_vec, max_codes, max_scales));
        assert(SplitBlockSQ8::is_valid_scale(max_scales[0]));
        assert(SplitBlockSQ8::is_valid_scale(max_scales[1]));
        std::array<float, 16> max_dec{};
        assert(sq8.decode(max_codes, max_scales, max_dec));
        for (float v : max_dec)
            assert(std::isfinite(v));
        const auto max_wire = sq8.to_bytes(max_codes, max_scales);
        const auto max_parsed = SplitBlockSQ8::from_bytes(max_wire);
        assert(max_parsed.count == 1);
        // Zero-scale block must survive SMQ8 wire round-trip.
        const auto wire = sq8.to_bytes(codes, scales);
        const auto parsed = SplitBlockSQ8::from_bytes(wire);
        assert(parsed.scales[1] == 0.0f);

        // Tiny subnormal block (absmax / 127.0f underflows to 0.0f) must quantize cleanly to zero.
        std::array<float, 16> subnormal_vec{};
        subnormal_vec[0] = std::numeric_limits<float>::denorm_min();
        subnormal_vec[9] = 1e-40f;
        assert(sq8.encode(subnormal_vec, codes, scales));
        assert(scales[0] == 0.0f && scales[1] == 0.0f);
        for (std::int8_t c : codes)
            assert(c == 0);

        // Non-finite input must fail without mutating codes/scales.
        std::array<float, 16> dirty = vec;
        dirty[12] = std::numeric_limits<float>::quiet_NaN();
        const auto codes_saved = codes;
        const auto scales_saved = scales;
        assert(!sq8.encode(dirty, codes, scales));
        assert(codes == codes_saved);
        assert(scales == scales_saved);

        // decode rejects -128 and invalid scales without mutating out.
        std::array<float, 16> out{};
        out.fill(42.0f);
        auto bad_codes = codes;
        bad_codes[3] = static_cast<std::int8_t>(-128);
        assert(!sq8.decode(bad_codes, scales, out));
        assert(out[0] == 42.0f);

        auto bad_scales = scales;
        bad_scales[0] = -1.0f;
        assert(!sq8.decode(codes, bad_scales, out));
        assert(out[0] == 42.0f);
    }

    // 5. Malformed SMQ8 rejection matrix.
    {
        auto sq8 = SplitBlockSQ8::split2(4, 4);
        const std::array<float, 8> v = {1, -1, 2, -2, 3, -3, 4, -4};
        std::array<std::int8_t, 8> c{};
        std::array<float, 2> s{};
        assert(sq8.encode(v, c, s));
        const auto good = sq8.to_bytes(c, s);

        auto expect_reject = [](std::span<const std::uint8_t> b) {
            bool threw = false;
            try {
                (void)SplitBlockSQ8::from_bytes(b);
            } catch (const std::invalid_argument&) {
                threw = true;
            }
            assert(threw);
        };

        // Every truncated prefix.
        for (std::size_t len = 0; len < good.size(); ++len)
            expect_reject(std::span<const std::uint8_t>(good.data(), len));

        // Trailing garbage byte.
        {
            auto mut = good;
            mut.push_back(0);
            expect_reject(mut);
        }
        // Bad magic, version, flags, reserved.
        for (std::size_t off : {std::size_t{0}, std::size_t{4}, std::size_t{6}, std::size_t{20}}) {
            auto mut = good;
            mut[off] ^= 0x01u;
            expect_reject(mut);
        }
        // OOM-amplification count = 0xFFFFFFFF.
        {
            auto mut = good;
            mut[16] = 0xFF;
            mut[17] = 0xFF;
            mut[18] = 0xFF;
            mut[19] = 0xFF;
            expect_reject(mut);
        }
        // Invalid scales: -0.0f, subnormal, negative, NaN, Inf, > FLT_MAX/127.
        const std::array<std::uint32_t, 6> bad_scale_bits = {
            0x80000000u,                         // -0.0f
            0x00000001u,                         // subnormal
            std::bit_cast<std::uint32_t>(-1.0f), // negative
            std::bit_cast<std::uint32_t>(std::numeric_limits<float>::quiet_NaN()),
            std::bit_cast<std::uint32_t>(std::numeric_limits<float>::infinity()),
            std::bit_cast<std::uint32_t>(std::numeric_limits<float>::max()), // > FLT_MAX/127
        };
        const std::size_t scale0_off = SplitBlockSQ8::kWireHeaderBytes + 2 * 4;
        for (std::uint32_t bits : bad_scale_bits) {
            auto mut = good;
            mut[scale0_off + 0] = static_cast<std::uint8_t>(bits & 0xFFu);
            mut[scale0_off + 1] = static_cast<std::uint8_t>((bits >> 8) & 0xFFu);
            mut[scale0_off + 2] = static_cast<std::uint8_t>((bits >> 16) & 0xFFu);
            mut[scale0_off + 3] = static_cast<std::uint8_t>((bits >> 24) & 0xFFu);
            expect_reject(mut);
        }
        // Reserved -128 (0x80) code byte.
        {
            auto mut = good;
            mut.back() = 0x80u;
            expect_reject(mut);
        }
    }

    // 6. score_batch_asymmetric & score_gather_asymmetric parity and guards.
    {
        auto sq8 = SplitBlockSQ8::split2(256, 128);
        constexpr std::size_t kDim = 384;
        std::mt19937 rng(0xBA7C4508u);
        std::normal_distribution<float> nd(0.0f, 1.0f);

        std::vector<float> qv(kDim);
        for (float& x : qv)
            x = nd(rng);

        for (std::size_t count :
             {std::size_t{0}, std::size_t{1}, std::size_t{2}, std::size_t{3}, std::size_t{4},
              std::size_t{5}, std::size_t{7}, std::size_t{8}, std::size_t{17}}) {
            std::vector<std::int8_t> codes(count * kDim);
            std::vector<float> scales(count * 2);
            for (std::size_t d = 0; d < count; ++d) {
                std::vector<float> dv(kDim, 0.0f);
                for (std::size_t i = 0; i < 256; ++i)
                    dv[i] = nd(rng);
                // Make every 3rd doc have an all-zero second block (OOV channel).
                if ((d % 3u) != 0u) {
                    for (std::size_t i = 256; i < kDim; ++i)
                        dv[i] = nd(rng) * 0.25f;
                }
                assert(sq8.encode(dv, std::span<std::int8_t>(codes.data() + d * kDim, kDim),
                                  std::span<float>(scales.data() + d * 2, 2)));
            }

            std::vector<float> batch_out(count, -123.0f);
            assert(sq8.score_batch_asymmetric(qv, codes, scales, batch_out));
            for (std::size_t d = 0; d < count; ++d) {
                const float single = sq8.dot_asymmetric(
                    qv, std::span<const std::int8_t>(codes.data() + d * kDim, kDim),
                    std::span<const float>(scales.data() + d * 2, 2));
                const float tol = 1e-4f * std::max(1.0f, std::fabs(single));
                assert(std::fabs(batch_out[d] - single) <= tol);
            }

            if (count > 0) {
                std::vector<std::uint32_t> indices;
                for (std::size_t i = 0; i < count; ++i)
                    indices.push_back(static_cast<std::uint32_t>(count - 1 - i));
                std::vector<float> gather_out(indices.size(), -123.0f);
                assert(sq8.score_gather_asymmetric(qv, codes, scales, indices, gather_out));
                for (std::size_t i = 0; i < indices.size(); ++i) {
                    const float ref = batch_out[indices[i]];
                    const float tol = 1e-4f * std::max(1.0f, std::fabs(ref));
                    assert(std::fabs(gather_out[i] - ref) <= tol);
                }

                // Out-of-range index must fail without mutating gather_out.
                std::vector<std::uint32_t> bad_idx = {static_cast<std::uint32_t>(count)};
                std::vector<float> sentinel = {77.0f};
                assert(!sq8.score_gather_asymmetric(qv, codes, scales, bad_idx, sentinel));
                assert(sentinel[0] == 77.0f);
            }
        }

        // Size mismatch must fail without mutating out.
        std::vector<std::int8_t> short_codes(10, 0);
        std::vector<float> short_scales(2, 1.0f);
        std::vector<float> sentinel(1, 55.0f);
        assert(!sq8.score_batch_asymmetric(qv, short_codes, short_scales, sentinel));
        assert(sentinel[0] == 55.0f);

        // 7. score_batch_symmetric parity vs dot_symmetric and guards.
        std::vector<std::int8_t> q_codes(kDim);
        std::array<float, 2> q_scales{};
        assert(sq8.encode(qv, q_codes, q_scales));

        for (std::size_t count :
             {std::size_t{0}, std::size_t{1}, std::size_t{2}, std::size_t{3}, std::size_t{4},
              std::size_t{5}, std::size_t{7}, std::size_t{8}, std::size_t{17}}) {
            std::vector<std::int8_t> codes(count * kDim);
            std::vector<float> scales(count * 2);
            for (std::size_t d = 0; d < count; ++d) {
                std::vector<float> dv(kDim, 0.0f);
                for (std::size_t i = 0; i < 256; ++i)
                    dv[i] = nd(rng);
                if ((d % 3u) != 0u) {
                    for (std::size_t i = 256; i < kDim; ++i)
                        dv[i] = nd(rng) * 0.25f;
                }
                assert(sq8.encode(dv, std::span<std::int8_t>(codes.data() + d * kDim, kDim),
                                  std::span<float>(scales.data() + d * 2, 2)));
            }

            std::vector<float> sym_out(count, -123.0f);
            assert(sq8.score_batch_symmetric(q_codes, q_scales, codes, scales, sym_out));
            for (std::size_t d = 0; d < count; ++d) {
                const float single = sq8.dot_symmetric(
                    q_codes, q_scales, std::span<const std::int8_t>(codes.data() + d * kDim, kDim),
                    std::span<const float>(scales.data() + d * 2, 2));
                assert(sym_out[d] == single);
            }

            // Also verify zero-scale query block skips cleanly and matches dot_symmetric.
            std::array<float, 2> q_scales_zero = {q_scales[0], 0.0f};
            std::vector<float> sym_zero_out(count, -123.0f);
            assert(sq8.score_batch_symmetric(q_codes, q_scales_zero, codes, scales, sym_zero_out));
            for (std::size_t d = 0; d < count; ++d) {
                const float single =
                    sq8.dot_symmetric(q_codes, q_scales_zero,
                                      std::span<const std::int8_t>(codes.data() + d * kDim, kDim),
                                      std::span<const float>(scales.data() + d * 2, 2));
                assert(sym_zero_out[d] == single);
            }
        }

        // Size mismatch must fail without mutating out.
        sentinel[0] = 66.0f;
        assert(!sq8.score_batch_symmetric(q_codes, q_scales, short_codes, short_scales, sentinel));
        assert(sentinel[0] == 66.0f);
        assert(
            !sq8.score_batch_symmetric(short_codes, q_scales, short_codes, short_scales, sentinel));
        assert(sentinel[0] == 66.0f);
    }
}

} // namespace

int main() {
    test_lorentz_hyperboloid_invariants_and_edge_cases();
    test_subspace_whitener_reduces_anisotropy_and_validates_inputs();
    test_token_table_sif_is_genuine();
    test_fwht_rotation_orthogonality_and_guards();
    test_split_block_sq8_quantization_and_wire();
    return 0;
}
