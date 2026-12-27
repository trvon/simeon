#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <random>
#include <string_view>
#include <vector>

#include "simeon/pq.hpp"
#include "simeon/simd.hpp"
#include "simeon/simeon.hpp"

namespace {

std::vector<float> make_random(std::uint32_t n, std::uint32_t seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    std::vector<float> v(n);
    for (std::uint32_t i = 0; i < n; ++i)
        v[i] = dist(rng);
    return v;
}

[[maybe_unused]] void check_close(const std::vector<float>& a, const std::vector<float>& b,
                                  float tol) {
    assert(a.size() == b.size());
    for (std::size_t i = 0; i < a.size(); ++i) {
        const float d = std::fabs(a[i] - b[i]);
        assert(d <= tol);
    }
}

void test_normalize_parity_dim(std::uint32_t n) {
    auto src = make_random(n, 0xC0FFEE ^ n);

    auto a = src;
    simeon::simd::l2_normalize_scalar(a.data(), n);

#if defined(SIMEON_HAS_NEON)
    auto b = src;
    simeon::simd::l2_normalize_neon(b.data(), n);
    check_close(a, b, 1e-5f);
#endif

#if defined(SIMEON_HAS_AVX2)
    auto c = src;
    simeon::simd::l2_normalize_avx2(c.data(), n);
    check_close(a, c, 1e-5f);
#endif
}

void test_normalize_dimensions() {
    // Includes dim < 4 (tail-only path) and dims off the SIMD width
    // (4 floats for NEON, 8 for AVX2) to exercise scalar tail loops.
    for (std::uint32_t n :
         {1u, 2u, 3u, 4u, 5u, 7u, 8u, 9u, 11u, 15u, 16u, 17u, 33u, 128u, 257u, 1024u, 4096u}) {
        test_normalize_parity_dim(n);
    }
}

void test_zero_vector() {
    std::vector<float> v(16, 0.0f);
    const float inv = simeon::simd::l2_normalize_scalar(v.data(), 16);
    assert(inv == 0.0f);
    for (float f : v)
        assert(f == 0.0f);
}

// All SIMD variants must also handle the zero vector identically (no NaN/Inf,
// no division-by-zero, output stays zero). Hits the early-return branch.
void test_zero_vector_all_tiers() {
    for (std::uint32_t n : {1u, 8u, 16u, 17u}) {
        std::vector<float> z(n, 0.0f);

        auto a = z;
        const float ia = simeon::simd::l2_normalize_scalar(a.data(), n);
        assert(ia == 0.0f);
        for (float f : a)
            assert(f == 0.0f);

#if defined(SIMEON_HAS_NEON)
        auto b = z;
        const float ib = simeon::simd::l2_normalize_neon(b.data(), n);
        assert(ib == 0.0f);
        for (float f : b)
            assert(f == 0.0f);
#endif
#if defined(SIMEON_HAS_AVX2)
        auto c = z;
        const float ic = simeon::simd::l2_normalize_avx2(c.data(), n);
        assert(ic == 0.0f);
        for (float f : c)
            assert(f == 0.0f);
#endif
    }
}

void test_unit_norm_postcondition() {
    auto v = make_random(64, 1234);
    simeon::simd::l2_normalize(v.data(), 64);
    double acc = 0.0;
    for (float f : v)
        acc += static_cast<double>(f) * static_cast<double>(f);
    assert(std::fabs(std::sqrt(acc) - 1.0) < 1e-5);
}

// Mixed-magnitude vectors stress the accumulator: small values can be lost
// when summed with large ones in single precision. The scalar reference uses
// a double accumulator; the SIMD variants accumulate in float lanes. Use a
// looser relative tolerance per-element.
void test_normalize_extreme_magnitudes() {
    std::vector<std::uint32_t> sizes = {16u, 17u, 33u, 128u, 257u};
    for (std::uint32_t n : sizes) {
        std::mt19937 rng(0xDEADBEEF ^ n);
        std::uniform_real_distribution<float> sign(-1.0f, 1.0f);
        std::vector<float> src(n);
        for (std::uint32_t i = 0; i < n; ++i) {
            // Alternate large and small to stress lane-wise summation.
            const float magnitude = (i % 2 == 0) ? 1e6f : 1e-3f;
            src[i] = (sign(rng) > 0 ? 1.0f : -1.0f) * magnitude;
        }

        auto a = src;
        simeon::simd::l2_normalize_scalar(a.data(), n);
        // Postcondition: unit norm via double accumulation.
        double acc = 0.0;
        for (float f : a)
            acc += static_cast<double>(f) * static_cast<double>(f);
        assert(std::fabs(std::sqrt(acc) - 1.0) < 1e-4);

#if defined(SIMEON_HAS_NEON)
        auto b = src;
        simeon::simd::l2_normalize_neon(b.data(), n);
        // Compare rescaled: each variant produces its own unit-norm vector,
        // so element-wise diff is the right metric. Tolerance is generous
        // because float-lane summation order differs.
        for (std::uint32_t i = 0; i < n; ++i) {
            const float scale = std::max(1e-6f, std::max(std::fabs(a[i]), std::fabs(b[i])));
            assert(std::fabs(a[i] - b[i]) <= 1e-3f * scale);
        }
#endif
#if defined(SIMEON_HAS_AVX2)
        auto c = src;
        simeon::simd::l2_normalize_avx2(c.data(), n);
        for (std::uint32_t i = 0; i < n; ++i) {
            const float scale = std::max(1e-6f, std::max(std::fabs(a[i]), std::fabs(c[i])));
            assert(std::fabs(a[i] - c[i]) <= 1e-3f * scale);
        }
#endif
    }
}

void test_dot_parity_dim(std::uint32_t n) {
    auto a = make_random(n, 0xBADCAFEu ^ n);
    auto b = make_random(n, 0xFEEDFACEu ^ n);
    [[maybe_unused]] const float ref = simeon::simd::dot_scalar(a.data(), b.data(), n);
#if defined(SIMEON_HAS_NEON)
    const float v = simeon::simd::dot_neon(a.data(), b.data(), n);
    const float scale = std::max(1.0f, std::fabs(ref));
    assert(std::fabs(v - ref) <= 1e-4f * scale);
#endif
#if defined(SIMEON_HAS_AVX2)
    const float v = simeon::simd::dot_avx2(a.data(), b.data(), n);
    const float scale = std::max(1.0f, std::fabs(ref));
    assert(std::fabs(v - ref) <= 1e-4f * scale);
#endif
}

void test_dot_dimensions() {
    for (std::uint32_t n :
         {1u, 2u, 3u, 4u, 7u, 8u, 9u, 15u, 16u, 17u, 33u, 128u, 257u, 384u, 768u, 1024u, 4096u}) {
        test_dot_parity_dim(n);
    }
}

void test_l2_squared_parity_dim(std::uint32_t n) {
    auto a = make_random(n, 0x12A11CEu ^ n);
    auto b = make_random(n, 0xD157A11u ^ n);
    const float ref = simeon::simd::l2_squared_scalar(a.data(), b.data(), n);
#if defined(SIMEON_HAS_NEON)
    const float neon = simeon::simd::l2_squared_neon(a.data(), b.data(), n);
    assert(std::fabs(neon - ref) <= 1e-5f * std::max(1.0f, ref));
#endif
#if defined(SIMEON_HAS_AVX2)
    const float avx2 = simeon::simd::l2_squared_avx2(a.data(), b.data(), n);
    assert(std::fabs(avx2 - ref) <= 1e-5f * std::max(1.0f, ref));
#endif
    const float dispatched = simeon::simd::l2_squared(a.data(), b.data(), n);
    assert(std::fabs(dispatched - ref) <= 1e-5f * std::max(1.0f, ref));
}

void test_l2_squared_dimensions() {
    for (std::uint32_t n : {1u, 2u, 3u, 4u, 5u, 7u, 8u, 9u, 16u, 17u, 32u, 33u, 128u}) {
        test_l2_squared_parity_dim(n);
    }
}

void test_l2_squared4_parity_dim(std::uint32_t n) {
    auto a = make_random(n, 0x42415443u ^ n);
    auto b0 = make_random(n, 0xB1000000u ^ n);
    auto b1 = make_random(n, 0xB2000000u ^ n);
    auto b2 = make_random(n, 0xB3000000u ^ n);
    auto b3 = make_random(n, 0xB4000000u ^ n);
    float ref[4]{};
    simeon::simd::l2_squared4_scalar(a.data(), b0.data(), b1.data(), b2.data(), b3.data(), ref, n);
#if defined(SIMEON_HAS_NEON)
    float neon[4]{};
    simeon::simd::l2_squared4_neon(a.data(), b0.data(), b1.data(), b2.data(), b3.data(), neon, n);
    for (std::size_t i = 0; i < 4; ++i)
        assert(std::fabs(neon[i] - ref[i]) <= 1e-5f * std::max(1.0f, ref[i]));
#endif
#if defined(SIMEON_HAS_AVX2)
    float avx2[4]{};
    simeon::simd::l2_squared4_avx2(a.data(), b0.data(), b1.data(), b2.data(), b3.data(), avx2, n);
    for (std::size_t i = 0; i < 4; ++i)
        assert(std::fabs(avx2[i] - ref[i]) <= 1e-5f * std::max(1.0f, ref[i]));
#endif
    float dispatched[4]{};
    simeon::simd::l2_squared4(a.data(), b0.data(), b1.data(), b2.data(), b3.data(), dispatched, n);
    for (std::size_t i = 0; i < 4; ++i)
        assert(std::fabs(dispatched[i] - ref[i]) <= 1e-5f * std::max(1.0f, ref[i]));
}

void test_l2_squared4_dimensions() {
    for (std::uint32_t n : {1u, 2u, 3u, 4u, 5u, 7u, 8u, 9u, 16u, 17u, 32u, 33u, 128u}) {
        test_l2_squared4_parity_dim(n);
    }
}

void test_dot_zero() {
    std::vector<float> z(384, 0.0f);
    auto v = make_random(384, 42);
    assert(simeon::simd::dot(z.data(), v.data(), 384) == 0.0f);
    assert(simeon::simd::dot(v.data(), z.data(), 384) == 0.0f);
    assert(simeon::simd::dot(z.data(), z.data(), 384) == 0.0f);
}

void test_dot_self_unit_norm() {
    auto v = make_random(384, 7);
    simeon::simd::l2_normalize(v.data(), 384);
    const float self = simeon::simd::dot(v.data(), v.data(), 384);
    assert(std::fabs(self - 1.0f) < 1e-4f);
}

// add_vec / scale_vec / saxpy parity.
//
// add_vec and scale_vec have no reduction — scalar and SIMD impls must agree
// bit-for-bit on IEEE-754 hardware (same ops, same order). We still apply a
// small tolerance because FMA fusion (saxpy) skips the intermediate rounding
// that the scalar `dst[i] += alpha * src[i]` performs; for add/scale the
// tolerance is effectively zero.
void test_add_vec_parity_dim(std::uint32_t n) {
    auto src = make_random(n, 0xADD1ADD1u ^ n);
    auto init = make_random(n, 0xFADECAFEu ^ n);

    auto a = init;
    simeon::simd::add_vec_scalar(a.data(), src.data(), n);

#if defined(SIMEON_HAS_NEON)
    auto b = init;
    simeon::simd::add_vec_neon(b.data(), src.data(), n);
    check_close(a, b, 1e-6f);
#endif
#if defined(SIMEON_HAS_AVX2)
    auto c = init;
    simeon::simd::add_vec_avx2(c.data(), src.data(), n);
    check_close(a, c, 1e-6f);
#endif
}

void test_scale_vec_parity_dim(std::uint32_t n) {
    auto w = make_random(n, 0x5CA1E000u ^ n);
    auto init = make_random(n, 0xBEE5u ^ n);

    auto a = init;
    simeon::simd::scale_vec_scalar(a.data(), w.data(), n);

#if defined(SIMEON_HAS_NEON)
    auto b = init;
    simeon::simd::scale_vec_neon(b.data(), w.data(), n);
    check_close(a, b, 1e-6f);
#endif
#if defined(SIMEON_HAS_AVX2)
    auto c = init;
    simeon::simd::scale_vec_avx2(c.data(), w.data(), n);
    check_close(a, c, 1e-6f);
#endif
}

void test_saxpy_parity_dim(std::uint32_t n) {
    auto src = make_random(n, 0x5A5A5A5Au ^ n);
    auto init = make_random(n, 0xA5A5A5A5u ^ n);
    const float alpha = 0.375f; // exactly representable

    auto a = init;
    simeon::simd::saxpy_scalar(a.data(), src.data(), alpha, n);

#if defined(SIMEON_HAS_NEON)
    auto b = init;
    simeon::simd::saxpy_neon(b.data(), src.data(), alpha, n);
    // FMA rounds once; scalar rounds twice. Use a small relative tolerance.
    for (std::uint32_t i = 0; i < n; ++i) {
        const float scale = std::max(1.0f, std::fabs(a[i]));
        assert(std::fabs(a[i] - b[i]) <= 1e-5f * scale);
    }
#endif
#if defined(SIMEON_HAS_AVX2)
    auto c = init;
    simeon::simd::saxpy_avx2(c.data(), src.data(), alpha, n);
    for (std::uint32_t i = 0; i < n; ++i) {
        const float scale = std::max(1.0f, std::fabs(a[i]));
        assert(std::fabs(a[i] - c[i]) <= 1e-5f * scale);
    }
#endif
}

void test_elementwise_dimensions() {
    // Tail exercise: 4-lane (NEON), 8-lane (AVX2), 16-lane (AVX2 unrolled).
    for (std::uint32_t n : {1u,  2u,  3u,  4u,  5u,   7u,   8u,   9u,   15u,   16u,  17u,
                            31u, 32u, 63u, 64u, 127u, 128u, 256u, 513u, 1024u, 4096u}) {
        test_add_vec_parity_dim(n);
        test_scale_vec_parity_dim(n);
        test_saxpy_parity_dim(n);
    }
}

// Dispatcher round-trip: the public simd::add_vec / scale_vec / saxpy should
// produce the same output the per-tier impls do on the active host.
void test_dispatchers_round_trip() {
    const std::uint32_t n = 257;
    auto src = make_random(n, 0xD15D150Au);
    auto init = make_random(n, 0xC001C001u);

    auto ref = init;
    simeon::simd::add_vec_scalar(ref.data(), src.data(), n);
    auto via = init;
    simeon::simd::add_vec(via.data(), src.data(), n);
    check_close(ref, via, 1e-6f);

    auto w = make_random(n, 0x5CA1E05Eu);
    auto ref2 = init;
    simeon::simd::scale_vec_scalar(ref2.data(), w.data(), n);
    auto via2 = init;
    simeon::simd::scale_vec(via2.data(), w.data(), n);
    check_close(ref2, via2, 1e-6f);

    auto ref3 = init;
    simeon::simd::saxpy_scalar(ref3.data(), src.data(), 0.5f, n);
    auto via3 = init;
    simeon::simd::saxpy(via3.data(), src.data(), 0.5f, n);
    // FMA vs scalar: small tolerance.
    for (std::uint32_t i = 0; i < n; ++i) {
        const float scale = std::max(1.0f, std::fabs(ref3[i]));
        assert(std::fabs(ref3[i] - via3[i]) <= 1e-5f * scale);
    }
}

// Pin active_simd_tier() to what the host actually compiled with. simd.hpp
// dispatches on this value, so a wrong answer would silently route to the
// scalar path even on a SIMD-capable host.
void test_active_tier_matches_host() {
    const auto tier = simeon::active_simd_tier();
#if defined(SIMEON_HAS_NEON)
    assert(tier == simeon::SimdTier::Neon);
#elif defined(SIMEON_HAS_AVX2)
    assert(tier == simeon::SimdTier::Avx2);
#else
    assert(tier == simeon::SimdTier::Scalar);
#endif

#if defined(SIMEON_HAS_NEON)
    assert(tier == simeon::SimdTier::Neon);
#elif defined(SIMEON_HAS_AVX2)
    assert(tier == simeon::SimdTier::Avx2);
#else
    assert(tier == simeon::SimdTier::Scalar);
#endif
    // simd_tier_name must round-trip every defined tier.
    assert(std::string_view(simeon::simd_tier_name(simeon::SimdTier::Scalar)) == "scalar");
    assert(std::string_view(simeon::simd_tier_name(simeon::SimdTier::Neon)) == "neon");
    assert(std::string_view(simeon::simd_tier_name(simeon::SimdTier::Avx2)) == "avx2");
}

void test_dot_dispatch_matches_public_tier() {
    auto a = make_random(384, 0xABCD1234u);
    auto b = make_random(384, 0x1234ABCDu);
    const float via_public = simeon::simd::dot(a.data(), b.data(), 384);
#if defined(SIMEON_HAS_NEON)
    const float via_tier = simeon::simd::dot_neon(a.data(), b.data(), 384);
#elif defined(SIMEON_HAS_AVX2)
    const float via_tier = simeon::simd::dot_avx2(a.data(), b.data(), 384);
#else
    const float via_tier = simeon::simd::dot_scalar(a.data(), b.data(), 384);
#endif
    assert(std::fabs(via_public - via_tier) <= 1e-5f * std::max(1.0f, std::fabs(via_tier)));
}

// dot4 contract: bit-identical to four independent dot() calls on the active
// tier (the blocked kernel keeps each output's accumulator structure exactly,
// so this is equality, not tolerance).
void test_dot4_bit_equal_dim(std::uint32_t n) {
    auto a = make_random(n, 0xD074AAAAu ^ n);
    auto b0 = make_random(n, 0xD074BBB0u ^ n);
    auto b1 = make_random(n, 0xD074BBB1u ^ n);
    auto b2 = make_random(n, 0xD074BBB2u ^ n);
    auto b3 = make_random(n, 0xD074BBB3u ^ n);

    float out4[4];
    simeon::simd::dot4(a.data(), b0.data(), b1.data(), b2.data(), b3.data(), out4, n);
    const float r0 = simeon::simd::dot(a.data(), b0.data(), n);
    const float r1 = simeon::simd::dot(a.data(), b1.data(), n);
    const float r2 = simeon::simd::dot(a.data(), b2.data(), n);
    const float r3 = simeon::simd::dot(a.data(), b3.data(), n);
    assert(out4[0] == r0);
    assert(out4[1] == r1);
    assert(out4[2] == r2);
    assert(out4[3] == r3);

    // Scalar tier must also be bit-equal to four dot_scalar calls.
    float s4[4];
    simeon::simd::dot4_scalar(a.data(), b0.data(), b1.data(), b2.data(), b3.data(), s4, n);
    assert(s4[0] == simeon::simd::dot_scalar(a.data(), b0.data(), n));
    assert(s4[1] == simeon::simd::dot_scalar(a.data(), b1.data(), n));
    assert(s4[2] == simeon::simd::dot_scalar(a.data(), b2.data(), n));
    assert(s4[3] == simeon::simd::dot_scalar(a.data(), b3.data(), n));
}

void test_dot4_dimensions() {
    for (std::uint32_t n :
         {1u, 2u, 3u, 4u, 7u, 8u, 9u, 15u, 16u, 17u, 33u, 127u, 128u, 257u, 384u, 768u, 1024u}) {
        test_dot4_bit_equal_dim(n);
    }
}

// dot2x4 contract: bit-identical to eight independent dot() calls.
void test_dot2x4_bit_equal_dim(std::uint32_t n) {
    auto a0 = make_random(n, 0x24AAAA00u ^ n);
    auto a1 = make_random(n, 0x24AAAA01u ^ n);
    auto b0 = make_random(n, 0x24BBBB00u ^ n);
    auto b1 = make_random(n, 0x24BBBB01u ^ n);
    auto b2 = make_random(n, 0x24BBBB02u ^ n);
    auto b3 = make_random(n, 0x24BBBB03u ^ n);

    float out0[4], out1[4];
    simeon::simd::dot2x4(a0.data(), a1.data(), b0.data(), b1.data(), b2.data(), b3.data(), out0,
                         out1, n);
    const float* bs[4] = {b0.data(), b1.data(), b2.data(), b3.data()};
    for (int k = 0; k < 4; ++k) {
        assert(out0[k] == simeon::simd::dot(a0.data(), bs[k], n));
        assert(out1[k] == simeon::simd::dot(a1.data(), bs[k], n));
    }
}

void test_dot2x4_dimensions() {
    for (std::uint32_t n :
         {1u, 2u, 3u, 4u, 7u, 8u, 9u, 15u, 16u, 17u, 33u, 127u, 128u, 257u, 384u, 768u}) {
        test_dot2x4_bit_equal_dim(n);
    }
}

// scan_ge contract: index list on the active tier equals the scalar scan
// exactly (same >= predicate, ascending order).
void test_scan_ge_parity() {
    std::mt19937 rng(0x5CA40000u);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    for (std::uint32_t n : {0u, 1u, 3u, 4u, 5u, 8u, 17u, 63u, 64u, 257u, 4096u}) {
        std::vector<float> v(n);
        for (auto& x : v)
            x = dist(rng);
        // Mix in exact-threshold values to pin >= semantics.
        for (std::uint32_t i = 0; i + 7 < n; i += 7)
            v[i] = 0.25f;
        for (float threshold : {-2.0f, -0.5f, 0.25f, 0.5f, 2.0f}) {
            std::vector<std::uint32_t> ref(n + 1), got(n + 1);
            const auto nref = simeon::simd::scan_ge_scalar(v.data(), n, threshold, ref.data());
            const auto ngot = simeon::simd::scan_ge(v.data(), n, threshold, got.data());
            assert(nref == ngot);
            for (std::uint32_t k = 0; k < nref; ++k)
                assert(ref[k] == got[k]);
        }
    }
}

// range contract: min/max equal the sequential scan exactly (associativity;
// NaN-free inputs).
void test_range_parity() {
    std::mt19937 rng(0x4A4E4745u);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    for (std::uint32_t n : {1u, 2u, 3u, 4u, 7u, 8u, 9u, 16u, 17u, 255u, 4096u}) {
        std::vector<float> v(n);
        for (auto& x : v)
            x = dist(rng);
        float seq_min = v[0], seq_max = v[0];
        for (float x : v) {
            seq_min = std::min(seq_min, x);
            seq_max = std::max(seq_max, x);
        }
        float got_min = 0.0f, got_max = 0.0f;
        simeon::simd::range(v.data(), n, &got_min, &got_max);
        assert(got_min == seq_min);
        assert(got_max == seq_max);
        float sc_min = 0.0f, sc_max = 0.0f;
        simeon::simd::range_scalar(v.data(), n, &sc_min, &sc_max);
        assert(sc_min == seq_min);
        assert(sc_max == seq_max);
    }
}

// affine_norm contract: (src - mean) / std is one subtract and one IEEE divide
// per element on every tier — bit-identical to the scalar reference.
void test_affine_norm_parity_dim(std::uint32_t n) {
    auto src = make_random(n, 0xAFF1AAAAu ^ n);
    auto mean = make_random(n, 0xAFF1BBBBu ^ n);
    std::vector<float> std_dev(n);
    std::mt19937 rng(0xAFF1CCCCu ^ n);
    std::uniform_real_distribution<float> dist(0.05f, 2.0f);
    for (auto& s : std_dev)
        s = dist(rng);

    std::vector<float> ref(n), got(n);
    simeon::simd::affine_norm_scalar(src.data(), mean.data(), std_dev.data(), ref.data(), n);
    simeon::simd::affine_norm(src.data(), mean.data(), std_dev.data(), got.data(), n);
    for (std::uint32_t i = 0; i < n; ++i)
        assert(ref[i] == got[i]);
}

void test_affine_norm_dimensions() {
    for (std::uint32_t n : {1u,  2u,  3u,  4u,  5u,  7u,   8u,   9u,   15u,  16u,
                            17u, 23u, 31u, 32u, 63u, 127u, 128u, 257u, 384u, 1024u}) {
        test_affine_norm_parity_dim(n);
    }
}

// bf16 pack/unpack contract: pure bit moves, so every tier is bit-identical to
// the scalar reference, and unpack(pack(x)) is exact for values already
// representable in bf16 (low 16 mantissa bits zero). Special values (±0, ±inf,
// NaN, denormals) must survive the truncation semantics unchanged.
void test_bf16_parity_dim(std::uint32_t n) {
    auto src = make_random(n, 0xBF16BF16u ^ n);
    // Salt with special values at fixed offsets.
    if (n > 2)
        src[2] = 0.0f;
    if (n > 5)
        src[5] = -0.0f;
    if (n > 7)
        src[7] = std::numeric_limits<float>::infinity();
    if (n > 11)
        src[11] = -std::numeric_limits<float>::infinity();
    if (n > 13)
        src[13] = std::numeric_limits<float>::quiet_NaN();
    if (n > 17)
        src[17] = 1e-40f; // denormal

    std::vector<std::uint16_t> ref(n), got(n);
    simeon::simd::bf16_pack_scalar(src.data(), ref.data(), n);
    simeon::simd::bf16_pack(src.data(), got.data(), n);
    for (std::uint32_t i = 0; i < n; ++i)
        assert(ref[i] == got[i]);

    std::vector<float> ref_f(n), got_f(n);
    simeon::simd::bf16_unpack_scalar(ref.data(), ref_f.data(), n);
    simeon::simd::bf16_unpack(ref.data(), got_f.data(), n);
    for (std::uint32_t i = 0; i < n; ++i) {
        std::uint32_t rb, gb;
        std::memcpy(&rb, &ref_f[i], sizeof(rb));
        std::memcpy(&gb, &got_f[i], sizeof(gb));
        assert(rb == gb);
    }

    // Round-trip: re-packing the unpacked floats must reproduce the u16s.
    std::vector<std::uint16_t> again(n);
    simeon::simd::bf16_pack(got_f.data(), again.data(), n);
    for (std::uint32_t i = 0; i < n; ++i)
        assert(again[i] == ref[i]);
}

void test_bf16_dimensions() {
    for (std::uint32_t n : {1u,  2u,  3u,  4u,  5u,  7u,   8u,   9u,   15u,  16u,
                            17u, 23u, 31u, 32u, 63u, 127u, 128u, 257u, 384u, 1024u}) {
        test_bf16_parity_dim(n);
    }
}

void test_pq_fastscan_lut16_parity() {
    std::mt19937 rng(0xFA575CA4u);
    std::uniform_int_distribution<int> u8_dist(0, 255);
    std::uniform_int_distribution<int> code_dist(0, 15);
    // Include m=300 (> 255) to exercise uint16->uint32 accumulator flush.
    for (std::uint32_t m : {1u, 8u, 32u, 300u}) {
        std::vector<std::uint8_t> lut(static_cast<std::size_t>(m) * 16u);
        for (auto& x : lut)
            x = static_cast<std::uint8_t>(u8_dist(rng));
        const float scale = 0.0125f;
        const float offset = -3.25f;
        for (std::size_t count :
             {std::size_t{0}, std::size_t{1}, std::size_t{15}, std::size_t{16}, std::size_t{17},
              std::size_t{31}, std::size_t{32}, std::size_t{33}, std::size_t{67}}) {
            std::vector<std::uint8_t> codes(count * m);
            for (auto& c : codes)
                c = static_cast<std::uint8_t>(code_dist(rng));
            std::vector<float> ref(count + 1, -99.0f);
            std::vector<float> got(count + 1, -99.0f);
            simeon::simd::pq_fastscan_lut16_scalar(lut.data(), codes.data(), m, count, scale,
                                                   offset, ref.data());
            simeon::simd::pq_fastscan_lut16(lut.data(), codes.data(), m, count, scale, offset,
                                            got.data());
            for (std::size_t i = 0; i < count; ++i)
                assert(got[i] == ref[i]);
            assert(got[count] == -99.0f);
        }
    }
}

void test_dot_i8_parity() {
    // Null and zero-length guards across all tiers.
    const std::int8_t dummy[4] = {1, 2, 3, 4};
    assert(simeon::simd::dot_i8_scalar(nullptr, dummy, 4) == 0);
    assert(simeon::simd::dot_i8_scalar(dummy, nullptr, 4) == 0);
    assert(simeon::simd::dot_i8_scalar(dummy, dummy, 0) == 0);
    assert(simeon::simd::dot_i8(nullptr, dummy, 4) == 0);
    assert(simeon::simd::dot_i8(dummy, nullptr, 4) == 0);
    assert(simeon::simd::dot_i8(dummy, dummy, 0) == 0);
#if defined(SIMEON_HAS_NEON)
    assert(simeon::simd::dot_i8_neon(nullptr, dummy, 4) == 0);
    assert(simeon::simd::dot_i8_neon(dummy, nullptr, 4) == 0);
    assert(simeon::simd::dot_i8_neon(dummy, dummy, 0) == 0);
#endif
#if defined(SIMEON_HAS_AVX2)
    assert(simeon::simd::dot_i8_avx2(nullptr, dummy, 4) == 0);
    assert(simeon::simd::dot_i8_avx2(dummy, nullptr, 4) == 0);
    assert(simeon::simd::dot_i8_avx2(dummy, dummy, 0) == 0);
#endif

    std::mt19937 rng(0x18D0718u);
    std::uniform_int_distribution<int> dist(-128, 127);
    for (std::size_t n :
         {std::size_t{0},   std::size_t{1},   std::size_t{2},   std::size_t{3},   std::size_t{7},
          std::size_t{8},   std::size_t{9},   std::size_t{15},  std::size_t{16},  std::size_t{17},
          std::size_t{31},  std::size_t{32},  std::size_t{33},  std::size_t{63},  std::size_t{64},
          std::size_t{127}, std::size_t{128}, std::size_t{255}, std::size_t{256}, std::size_t{384},
          std::size_t{513}, std::size_t{1024}}) {
        std::vector<std::int8_t> a(n), b(n);
        for (std::size_t i = 0; i < n; ++i) {
            a[i] = static_cast<std::int8_t>(dist(rng));
            b[i] = static_cast<std::int8_t>(dist(rng));
        }
        const std::int32_t ref = simeon::simd::dot_i8_scalar(a.data(), b.data(), n);
        assert(simeon::simd::dot_i8(a.data(), b.data(), n) == ref);
        assert(simeon::simd::dot_i8(std::span<const std::int8_t>(a),
                                    std::span<const std::int8_t>(b)) == ref);
#if defined(SIMEON_HAS_NEON)
        assert(simeon::simd::dot_i8_neon(a.data(), b.data(), n) == ref);
#endif
#if defined(SIMEON_HAS_AVX2)
        assert(simeon::simd::dot_i8_avx2(a.data(), b.data(), n) == ref);
#endif
    }

    // Immunity to -128 * -128 saturation across all SIMD widths.
    for (std::size_t n : {std::size_t{1}, std::size_t{8}, std::size_t{16}, std::size_t{32},
                          std::size_t{64}, std::size_t{129}}) {
        std::vector<std::int8_t> a(n, static_cast<std::int8_t>(-128));
        std::vector<std::int8_t> b(n, static_cast<std::int8_t>(-128));
        const std::int32_t expected = static_cast<std::int32_t>(n * 16384u);
        assert(simeon::simd::dot_i8_scalar(a.data(), b.data(), n) == expected);
        assert(simeon::simd::dot_i8(a.data(), b.data(), n) == expected);
#if defined(SIMEON_HAS_NEON)
        assert(simeon::simd::dot_i8_neon(a.data(), b.data(), n) == expected);
#endif
#if defined(SIMEON_HAS_AVX2)
        assert(simeon::simd::dot_i8_avx2(a.data(), b.data(), n) == expected);
#endif
    }
}

void test_dot_f32_i8_parity() {
    const float fdummy[4] = {1.0f, 2.0f, 3.0f, 4.0f};
    const std::int8_t idummy[4] = {1, -2, 3, -4};
    assert(simeon::simd::dot_f32_i8_scalar(nullptr, idummy, 4) == 0.0f);
    assert(simeon::simd::dot_f32_i8_scalar(fdummy, nullptr, 4) == 0.0f);
    assert(simeon::simd::dot_f32_i8_scalar(fdummy, idummy, 0) == 0.0f);
    assert(simeon::simd::dot_f32_i8(nullptr, idummy, 4) == 0.0f);
    assert(simeon::simd::dot_f32_i8(fdummy, nullptr, 4) == 0.0f);
    assert(simeon::simd::dot_f32_i8(fdummy, idummy, 0) == 0.0f);
#if defined(SIMEON_HAS_NEON)
    assert(simeon::simd::dot_f32_i8_neon(nullptr, idummy, 4) == 0.0f);
    assert(simeon::simd::dot_f32_i8_neon(fdummy, nullptr, 4) == 0.0f);
    assert(simeon::simd::dot_f32_i8_neon(fdummy, idummy, 0) == 0.0f);
#endif
#if defined(SIMEON_HAS_AVX2)
    assert(simeon::simd::dot_f32_i8_avx2(nullptr, idummy, 4) == 0.0f);
    assert(simeon::simd::dot_f32_i8_avx2(fdummy, nullptr, 4) == 0.0f);
    assert(simeon::simd::dot_f32_i8_avx2(fdummy, idummy, 0) == 0.0f);
#endif

    std::mt19937 rng(0xF3218D07u);
    std::uniform_real_distribution<float> fdist(-2.0f, 2.0f);
    std::uniform_int_distribution<int> idist(-128, 127);
    for (std::size_t n :
         {std::size_t{0}, std::size_t{1}, std::size_t{3}, std::size_t{4}, std::size_t{7},
          std::size_t{8}, std::size_t{9}, std::size_t{15}, std::size_t{16}, std::size_t{17},
          std::size_t{31}, std::size_t{32}, std::size_t{63}, std::size_t{128}, std::size_t{256},
          std::size_t{384}, std::size_t{513}}) {
        std::vector<float> a(n);
        std::vector<std::int8_t> b(n);
        for (std::size_t i = 0; i < n; ++i) {
            a[i] = fdist(rng);
            b[i] = static_cast<std::int8_t>(idist(rng));
        }
        const float ref = simeon::simd::dot_f32_i8_scalar(a.data(), b.data(), n);
        const float scale = std::max(1.0f, std::fabs(ref));
        const float disp = simeon::simd::dot_f32_i8(a.data(), b.data(), n);
        assert(std::fabs(disp - ref) <= 1e-4f * scale);
        const float sp =
            simeon::simd::dot_f32_i8(std::span<const float>(a), std::span<const std::int8_t>(b));
        assert(std::fabs(sp - ref) <= 1e-4f * scale);
#if defined(SIMEON_HAS_NEON)
        const float nv = simeon::simd::dot_f32_i8_neon(a.data(), b.data(), n);
        assert(std::fabs(nv - ref) <= 1e-4f * scale);
#endif
#if defined(SIMEON_HAS_AVX2)
        const float av = simeon::simd::dot_f32_i8_avx2(a.data(), b.data(), n);
        assert(std::fabs(av - ref) <= 1e-4f * scale);
#endif
    }
}

void test_pq_fastscan_lut16_packed4_parity() {
    std::mt19937 rng(0x4B17FA57u);
    std::uniform_int_distribution<int> u8_dist(0, 255);
    std::uniform_int_distribution<int> code_dist(0, 15);

    // pack_pq_codes_4bit odd-m and null-pointer guards.
    std::uint8_t dummy_u[4] = {1, 2, 3, 4};
    std::uint8_t dummy_p[2] = {};
    assert(!simeon::pack_pq_codes_4bit(dummy_u, dummy_p, 3u, 1u));
    assert(!simeon::pack_pq_codes_4bit(nullptr, dummy_p, 4u, 1u));
    assert(!simeon::pack_pq_codes_4bit(dummy_u, nullptr, 4u, 1u));
    assert(simeon::pack_pq_codes_4bit(nullptr, nullptr, 4u, 0u));

    // Cover m=0, small tails, multiples of 16 (8x8 NEON transpose), non-multiples of 16,
    // and m > 240 (uint16->uint32 accumulator flush).
    for (std::uint32_t m : {0u, 2u, 4u, 8u, 16u, 18u, 32u, 48u, 64u, 96u, 240u, 256u, 300u}) {
        std::vector<std::uint8_t> lut(static_cast<std::size_t>(m) * 16u);
        for (auto& x : lut)
            x = static_cast<std::uint8_t>(u8_dist(rng));
        const float scale = 0.0125f;
        const float offset = -3.25f;
        for (std::size_t count :
             {std::size_t{0}, std::size_t{1}, std::size_t{15}, std::size_t{16}, std::size_t{17},
              std::size_t{31}, std::size_t{32}, std::size_t{33}, std::size_t{67}}) {
            std::vector<std::uint8_t> unpacked(count * m);
            for (auto& c : unpacked)
                c = static_cast<std::uint8_t>(code_dist(rng));
            std::vector<std::uint8_t> packed(count * (m / 2u));
            assert(simeon::pack_pq_codes_4bit(unpacked.data(), packed.data(), m, count));

            std::vector<float> ref_unpacked(count + 1, -99.0f);
            std::vector<float> ref_packed(count + 1, -99.0f);
            std::vector<float> got(count + 1, -99.0f);
            simeon::simd::pq_fastscan_lut16_scalar(lut.data(), unpacked.data(), m, count, scale,
                                                   offset, ref_unpacked.data());
            simeon::simd::pq_fastscan_lut16_packed4_scalar(lut.data(), packed.data(), m, count,
                                                           scale, offset, ref_packed.data());
            simeon::simd::pq_fastscan_lut16_packed4(lut.data(), packed.data(), m, count, scale,
                                                    offset, got.data());
            for (std::size_t i = 0; i < count; ++i) {
                assert(ref_packed[i] == ref_unpacked[i]);
                assert(got[i] == ref_unpacked[i]);
            }
            assert(ref_packed[count] == -99.0f);
            assert(got[count] == -99.0f);
#if defined(SIMEON_HAS_NEON)
            std::vector<float> neon(count + 1, -99.0f);
            simeon::simd::pq_fastscan_lut16_packed4_neon(lut.data(), packed.data(), m, count, scale,
                                                         offset, neon.data());
            for (std::size_t i = 0; i < count; ++i)
                assert(neon[i] == ref_unpacked[i]);
            assert(neon[count] == -99.0f);
#endif
#if defined(SIMEON_HAS_AVX2)
            std::vector<float> avx2(count + 1, -99.0f);
            simeon::simd::pq_fastscan_lut16_packed4_avx2(lut.data(), packed.data(), m, count, scale,
                                                         offset, avx2.data());
            for (std::size_t i = 0; i < count; ++i)
                assert(avx2[i] == ref_unpacked[i]);
            assert(avx2[count] == -99.0f);
#endif
        }
    }
}

void test_dot4_f32_i8_parity() {
    const float fdummy[4] = {1.0f, 2.0f, 3.0f, 4.0f};
    const std::int8_t idummy[4] = {1, -2, 3, -4};
    float zout[4] = {9.0f, 9.0f, 9.0f, 9.0f};
    simeon::simd::dot4_f32_i8(nullptr, idummy, idummy, idummy, idummy, zout, 4);
    assert(zout[0] == 0.0f && zout[1] == 0.0f && zout[2] == 0.0f && zout[3] == 0.0f);
    zout[0] = 5.0f;
    simeon::simd::dot4_f32_i8(fdummy, idummy, idummy, nullptr, idummy, zout, 4);
    assert(zout[0] == 0.0f && zout[1] == 0.0f && zout[2] == 0.0f && zout[3] == 0.0f);
    zout[1] = 5.0f;
    simeon::simd::dot4_f32_i8(fdummy, idummy, idummy, idummy, idummy, zout, 0);
    assert(zout[0] == 0.0f && zout[1] == 0.0f && zout[2] == 0.0f && zout[3] == 0.0f);
    simeon::simd::dot4_f32_i8(fdummy, idummy, idummy, idummy, idummy, nullptr, 4);

    std::mt19937 rng(0xD07418F3u);
    std::uniform_real_distribution<float> fdist(-2.0f, 2.0f);
    std::uniform_int_distribution<int> idist(-128, 127);
    for (std::size_t n :
         {std::size_t{0}, std::size_t{1}, std::size_t{3}, std::size_t{4}, std::size_t{7},
          std::size_t{8}, std::size_t{9}, std::size_t{15}, std::size_t{16}, std::size_t{17},
          std::size_t{31}, std::size_t{32}, std::size_t{63}, std::size_t{128}, std::size_t{256},
          std::size_t{384}, std::size_t{513}}) {
        std::vector<float> q(n);
        std::vector<std::int8_t> b0(n), b1(n), b2(n), b3(n);
        for (std::size_t i = 0; i < n; ++i) {
            q[i] = fdist(rng);
            b0[i] = static_cast<std::int8_t>(idist(rng));
            b1[i] = static_cast<std::int8_t>(idist(rng));
            b2[i] = static_cast<std::int8_t>(idist(rng));
            b3[i] = static_cast<std::int8_t>(idist(rng));
        }
        float ref[4]{};
        float disp[4]{};
        float sp[4]{};
        simeon::simd::dot4_f32_i8_scalar(q.data(), b0.data(), b1.data(), b2.data(), b3.data(), ref,
                                         n);
        simeon::simd::dot4_f32_i8(q.data(), b0.data(), b1.data(), b2.data(), b3.data(), disp, n);
        simeon::simd::dot4_f32_i8(std::span<const float>(q), std::span<const std::int8_t>(b0),
                                  std::span<const std::int8_t>(b1),
                                  std::span<const std::int8_t>(b2),
                                  std::span<const std::int8_t>(b3), std::span<float>(sp));
        const std::int8_t* bs[4] = {b0.data(), b1.data(), b2.data(), b3.data()};
        for (int k = 0; k < 4; ++k) {
            const float single = simeon::simd::dot_f32_i8(q.data(), bs[k], n);
            const float scale = std::max(1.0f, std::fabs(ref[k]));
            assert(std::fabs(disp[k] - single) <= 1e-4f * scale);
            assert(sp[k] == disp[k]);
            assert(std::fabs(disp[k] - ref[k]) <= 1e-4f * scale);
        }
#if defined(SIMEON_HAS_NEON)
        float nv[4]{};
        simeon::simd::dot4_f32_i8_neon(q.data(), b0.data(), b1.data(), b2.data(), b3.data(), nv, n);
        for (int k = 0; k < 4; ++k) {
            const float scale = std::max(1.0f, std::fabs(ref[k]));
            assert(std::fabs(nv[k] - ref[k]) <= 1e-4f * scale);
        }
#endif
#if defined(SIMEON_HAS_AVX2)
        float av[4]{};
        simeon::simd::dot4_f32_i8_avx2(q.data(), b0.data(), b1.data(), b2.data(), b3.data(), av, n);
        for (int k = 0; k < 4; ++k)
            assert(av[k] == simeon::simd::dot_f32_i8_avx2(q.data(), bs[k], n));
#endif
    }
}

void test_dot4_i8_parity() {
    const std::int8_t idummy[4] = {1, -2, 3, -4};
    std::int32_t zout[4] = {9, 9, 9, 9};
    simeon::simd::dot4_i8(nullptr, idummy, idummy, idummy, idummy, zout, 4);
    assert(zout[0] == 0 && zout[1] == 0 && zout[2] == 0 && zout[3] == 0);
    zout[0] = 5;
    simeon::simd::dot4_i8(idummy, nullptr, idummy, idummy, idummy, zout, 4);
    assert(zout[0] == 0 && zout[1] == 0 && zout[2] == 0 && zout[3] == 0);
    zout[1] = 5;
    simeon::simd::dot4_i8(idummy, idummy, idummy, nullptr, idummy, zout, 4);
    assert(zout[0] == 0 && zout[1] == 0 && zout[2] == 0 && zout[3] == 0);
    zout[2] = 5;
    simeon::simd::dot4_i8(idummy, idummy, idummy, idummy, idummy, zout, 0);
    assert(zout[0] == 0 && zout[1] == 0 && zout[2] == 0 && zout[3] == 0);
    simeon::simd::dot4_i8(idummy, idummy, idummy, idummy, idummy, nullptr, 4);
    simeon::simd::dot4_i8_scalar(nullptr, idummy, idummy, idummy, idummy, zout, 4);
    simeon::simd::dot4_i8_scalar(idummy, idummy, idummy, idummy, idummy, nullptr, 4);
#if defined(SIMEON_HAS_NEON)
    zout[3] = 5;
    simeon::simd::dot4_i8_neon(idummy, idummy, idummy, idummy, nullptr, zout, 4);
    assert(zout[0] == 0 && zout[1] == 0 && zout[2] == 0 && zout[3] == 0);
    simeon::simd::dot4_i8_neon(idummy, idummy, idummy, idummy, idummy, nullptr, 4);
#endif
#if defined(SIMEON_HAS_AVX2)
    zout[3] = 5;
    simeon::simd::dot4_i8_avx2(idummy, idummy, idummy, idummy, nullptr, zout, 4);
    assert(zout[0] == 0 && zout[1] == 0 && zout[2] == 0 && zout[3] == 0);
    simeon::simd::dot4_i8_avx2(idummy, idummy, idummy, idummy, idummy, nullptr, 4);
#endif

    std::mt19937 rng(0xD0741818u);
    std::uniform_int_distribution<int> idist(-128, 127);
    for (std::size_t n : {std::size_t{0}, std::size_t{1}, std::size_t{7}, std::size_t{15},
                          std::size_t{16}, std::size_t{17}, std::size_t{31}, std::size_t{32},
                          std::size_t{33}, std::size_t{128}, std::size_t{256}, std::size_t{384}}) {
        std::vector<std::int8_t> a(n), b0(n), b1(n), b2(n), b3(n);
        for (std::size_t i = 0; i < n; ++i) {
            a[i] = static_cast<std::int8_t>(idist(rng));
            b0[i] = static_cast<std::int8_t>(idist(rng));
            b1[i] = static_cast<std::int8_t>(idist(rng));
            b2[i] = static_cast<std::int8_t>(idist(rng));
            b3[i] = static_cast<std::int8_t>(idist(rng));
        }
        std::int32_t ref[4]{};
        std::int32_t disp[4]{};
        std::int32_t sp[4]{};
        simeon::simd::dot4_i8_scalar(a.data(), b0.data(), b1.data(), b2.data(), b3.data(), ref, n);
        simeon::simd::dot4_i8(a.data(), b0.data(), b1.data(), b2.data(), b3.data(), disp, n);
        simeon::simd::dot4_i8(std::span<const std::int8_t>(a), std::span<const std::int8_t>(b0),
                              std::span<const std::int8_t>(b1), std::span<const std::int8_t>(b2),
                              std::span<const std::int8_t>(b3), std::span<std::int32_t>(sp));
        const std::int8_t* bs[4] = {b0.data(), b1.data(), b2.data(), b3.data()};
        for (int k = 0; k < 4; ++k) {
            const std::int32_t single = simeon::simd::dot_i8(a.data(), bs[k], n);
            assert(ref[k] == single);
            assert(disp[k] == ref[k]);
            assert(sp[k] == ref[k]);
        }
#if defined(SIMEON_HAS_NEON)
        std::int32_t nv[4]{};
        simeon::simd::dot4_i8_neon(a.data(), b0.data(), b1.data(), b2.data(), b3.data(), nv, n);
        for (int k = 0; k < 4; ++k)
            assert(nv[k] == ref[k]);
#endif
#if defined(SIMEON_HAS_AVX2)
        std::int32_t av[4]{};
        simeon::simd::dot4_i8_avx2(a.data(), b0.data(), b1.data(), b2.data(), b3.data(), av, n);
        for (int k = 0; k < 4; ++k)
            assert(av[k] == ref[k]);
#endif
    }

    // Immunity to -128 * -128 saturation across all SIMD widths.
    for (std::size_t n : {std::size_t{1}, std::size_t{8}, std::size_t{16}, std::size_t{32},
                          std::size_t{64}, std::size_t{129}}) {
        std::vector<std::int8_t> a(n, static_cast<std::int8_t>(-128));
        std::vector<std::int8_t> b0(n, static_cast<std::int8_t>(-128));
        std::vector<std::int8_t> b1(n, static_cast<std::int8_t>(127));
        std::vector<std::int8_t> b2(n, static_cast<std::int8_t>(-128));
        std::vector<std::int8_t> b3(n, static_cast<std::int8_t>(-127));
        const std::int32_t exp0 = static_cast<std::int32_t>(n * 16384u);
        const std::int32_t exp1 =
            static_cast<std::int32_t>(-128 * 127 * static_cast<std::int64_t>(n));
        const std::int32_t exp3 = static_cast<std::int32_t>(n * 16256u);
        std::int32_t sc[4]{}, disp[4]{};
        simeon::simd::dot4_i8_scalar(a.data(), b0.data(), b1.data(), b2.data(), b3.data(), sc, n);
        simeon::simd::dot4_i8(a.data(), b0.data(), b1.data(), b2.data(), b3.data(), disp, n);
        assert(sc[0] == exp0 && sc[1] == exp1 && sc[2] == exp0 && sc[3] == exp3);
        for (int k = 0; k < 4; ++k)
            assert(disp[k] == sc[k]);
#if defined(SIMEON_HAS_NEON)
        std::int32_t nv[4]{};
        simeon::simd::dot4_i8_neon(a.data(), b0.data(), b1.data(), b2.data(), b3.data(), nv, n);
        for (int k = 0; k < 4; ++k)
            assert(nv[k] == sc[k]);
#endif
#if defined(SIMEON_HAS_AVX2)
        std::int32_t av[4]{};
        simeon::simd::dot4_i8_avx2(a.data(), b0.data(), b1.data(), b2.data(), b3.data(), av, n);
        for (int k = 0; k < 4; ++k)
            assert(av[k] == sc[k]);
#endif
    }
}

void test_fwht_inplace_parity() {
    for (std::uint32_t n : {1u, 2u, 4u, 8u, 16u, 32u, 64u, 128u, 256u, 512u}) {
        auto src = make_random(n, 0xF00DF00Du ^ n);
        auto ref = src;
        auto disp = src;
        simeon::simd::fwht_inplace_scalar(ref.data(), n);
        simeon::simd::fwht_inplace(disp.data(), n);
        check_close(ref, disp, 1e-4f);
#if defined(SIMEON_HAS_NEON)
        auto nv = src;
        simeon::simd::fwht_inplace_neon(nv.data(), n);
        check_close(ref, nv, 1e-4f);
#endif
#if defined(SIMEON_HAS_AVX2)
        auto av = src;
        simeon::simd::fwht_inplace_avx2(av.data(), n);
        check_close(ref, av, 1e-4f);
#endif
    }
}

} // namespace

int main() {
    test_normalize_dimensions();
    test_zero_vector();
    test_zero_vector_all_tiers();
    test_unit_norm_postcondition();
    test_normalize_extreme_magnitudes();
    test_dot_dimensions();
    test_l2_squared_dimensions();
    test_l2_squared4_dimensions();
    test_dot_zero();
    test_dot_self_unit_norm();
    test_elementwise_dimensions();
    test_dispatchers_round_trip();
    test_active_tier_matches_host();
    test_dot_dispatch_matches_public_tier();
    test_dot4_dimensions();
    test_dot2x4_dimensions();
    test_scan_ge_parity();
    test_range_parity();
    test_bf16_dimensions();
    test_affine_norm_dimensions();
    test_pq_fastscan_lut16_parity();
    test_pq_fastscan_lut16_packed4_parity();
    test_dot_i8_parity();
    test_dot4_i8_parity();
    test_dot_f32_i8_parity();
    test_dot4_f32_i8_parity();
    test_fwht_inplace_parity();
    return 0;
}
