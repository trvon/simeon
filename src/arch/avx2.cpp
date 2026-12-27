#include "simeon/simd.hpp"

#if defined(__AVX2__)

#include <immintrin.h>
#include <algorithm>
#include <cmath>
#include <cstring>
#if defined(_MSC_VER) && !defined(__clang__)
#include <intrin.h>
#endif

#include "simd_contract.hpp"

namespace simeon::simd {

namespace {

// Count trailing zeros of a nonzero mask; MSVC has no __builtin_ctz.
inline int ctz_nonzero(unsigned mask) noexcept {
#if defined(_MSC_VER) && !defined(__clang__)
    unsigned long lane;
    _BitScanForward(&lane, mask);
    return static_cast<int>(lane);
#else
    return __builtin_ctz(mask);
#endif
}

float horizontal_sum(__m256 value) noexcept {
    alignas(32) float lanes[8];
    _mm256_store_ps(lanes, value);
    return lanes[0] + lanes[1] + lanes[2] + lanes[3] + lanes[4] + lanes[5] + lanes[6] + lanes[7];
}

float horizontal_sum(__m128 value) noexcept {
    alignas(16) float lanes[4];
    _mm_store_ps(lanes, value);
    return lanes[0] + lanes[1] + lanes[2] + lanes[3];
}

} // namespace

float l2_normalize_avx2(float* v, std::uint32_t n) noexcept {
    detail::debug_assert_buffer(v, n);
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    std::uint32_t i = 0;
    for (; i + 16 <= n; i += 16) {
        __m256 a = _mm256_loadu_ps(v + i);
        __m256 b = _mm256_loadu_ps(v + i + 8);
        acc0 = _mm256_fmadd_ps(a, a, acc0);
        acc1 = _mm256_fmadd_ps(b, b, acc1);
    }
    __m256 acc = _mm256_add_ps(acc0, acc1);
    alignas(32) float tmp[8];
    _mm256_storeu_ps(tmp, acc);
    float sum = tmp[0] + tmp[1] + tmp[2] + tmp[3] + tmp[4] + tmp[5] + tmp[6] + tmp[7];
    for (; i < n; ++i)
        sum = std::fma(v[i], v[i], sum);
    if (sum <= 0.0f)
        return 0.0f;

    const float inv = 1.0f / std::sqrt(sum);
    const __m256 vinv = _mm256_set1_ps(inv);
    i = 0;
    for (; i + 8 <= n; i += 8) {
        _mm256_storeu_ps(v + i, _mm256_mul_ps(_mm256_loadu_ps(v + i), vinv));
    }
    for (; i < n; ++i)
        v[i] *= inv;
    return inv;
}

float dot_avx2(const float* a, const float* b, std::uint32_t n) noexcept {
    detail::debug_assert_buffer(a, n);
    detail::debug_assert_buffer(b, n);
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    std::uint32_t i = 0;
    for (; i + 16 <= n; i += 16) {
        __m256 a0 = _mm256_loadu_ps(a + i);
        __m256 a1 = _mm256_loadu_ps(a + i + 8);
        __m256 b0 = _mm256_loadu_ps(b + i);
        __m256 b1 = _mm256_loadu_ps(b + i + 8);
        acc0 = _mm256_fmadd_ps(a0, b0, acc0);
        acc1 = _mm256_fmadd_ps(a1, b1, acc1);
    }
    if (i + 8 <= n) {
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), acc0);
        i += 8;
    }
    __m256 acc = _mm256_add_ps(acc0, acc1);
    alignas(32) float tmp[8];
    _mm256_storeu_ps(tmp, acc);
    float s = tmp[0] + tmp[1] + tmp[2] + tmp[3] + tmp[4] + tmp[5] + tmp[6] + tmp[7];
    if (i + 4 <= n) {
        s += horizontal_sum(_mm_mul_ps(_mm_loadu_ps(a + i), _mm_loadu_ps(b + i)));
        i += 4;
    }
    for (; i < n; ++i)
        s = std::fma(a[i], b[i], s);
    return s;
}

float l2_squared_avx2(const float* a, const float* b, std::uint32_t n) noexcept {
    detail::debug_assert_buffer(a, n);
    detail::debug_assert_buffer(b, n);
    __m256 sum8 = _mm256_setzero_ps();
    std::uint32_t i = 0;
    for (; i + 8 <= n; i += 8) {
        const __m256 difference = _mm256_sub_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i));
        sum8 = _mm256_fmadd_ps(difference, difference, sum8);
    }
    float result = horizontal_sum(sum8);
    if (i + 4 <= n) {
        const __m128 difference = _mm_sub_ps(_mm_loadu_ps(a + i), _mm_loadu_ps(b + i));
        result += horizontal_sum(_mm_mul_ps(difference, difference));
        i += 4;
    }
    for (; i < n; ++i) {
        const float difference = a[i] - b[i];
        result += difference * difference;
    }
    return result;
}

void l2_squared4_avx2(const float* a, const float* b0, const float* b1, const float* b2,
                      const float* b3, float* out4, std::uint32_t n) noexcept {
    detail::debug_assert_buffer(a, n);
    detail::debug_assert_buffer(b0, n);
    detail::debug_assert_buffer(b1, n);
    detail::debug_assert_buffer(b2, n);
    detail::debug_assert_buffer(b3, n);
    detail::debug_assert_required(out4);
    __m256 sum0 = _mm256_setzero_ps();
    __m256 sum1 = _mm256_setzero_ps();
    __m256 sum2 = _mm256_setzero_ps();
    __m256 sum3 = _mm256_setzero_ps();
    std::uint32_t i = 0;
    for (; i + 8 <= n; i += 8) {
        const __m256 av = _mm256_loadu_ps(a + i);
        const __m256 difference0 = _mm256_sub_ps(av, _mm256_loadu_ps(b0 + i));
        const __m256 difference1 = _mm256_sub_ps(av, _mm256_loadu_ps(b1 + i));
        const __m256 difference2 = _mm256_sub_ps(av, _mm256_loadu_ps(b2 + i));
        const __m256 difference3 = _mm256_sub_ps(av, _mm256_loadu_ps(b3 + i));
        sum0 = _mm256_fmadd_ps(difference0, difference0, sum0);
        sum1 = _mm256_fmadd_ps(difference1, difference1, sum1);
        sum2 = _mm256_fmadd_ps(difference2, difference2, sum2);
        sum3 = _mm256_fmadd_ps(difference3, difference3, sum3);
    }
    out4[0] = horizontal_sum(sum0);
    out4[1] = horizontal_sum(sum1);
    out4[2] = horizontal_sum(sum2);
    out4[3] = horizontal_sum(sum3);
    if (i + 4 <= n) {
        const __m128 av = _mm_loadu_ps(a + i);
        const __m128 difference0 = _mm_sub_ps(av, _mm_loadu_ps(b0 + i));
        const __m128 difference1 = _mm_sub_ps(av, _mm_loadu_ps(b1 + i));
        const __m128 difference2 = _mm_sub_ps(av, _mm_loadu_ps(b2 + i));
        const __m128 difference3 = _mm_sub_ps(av, _mm_loadu_ps(b3 + i));
        out4[0] += horizontal_sum(_mm_mul_ps(difference0, difference0));
        out4[1] += horizontal_sum(_mm_mul_ps(difference1, difference1));
        out4[2] += horizontal_sum(_mm_mul_ps(difference2, difference2));
        out4[3] += horizontal_sum(_mm_mul_ps(difference3, difference3));
        i += 4;
    }
    for (; i < n; ++i) {
        const float ai = a[i];
        const float difference0 = ai - b0[i];
        const float difference1 = ai - b1[i];
        const float difference2 = ai - b2[i];
        const float difference3 = ai - b3[i];
        out4[0] += difference0 * difference0;
        out4[1] += difference1 * difference1;
        out4[2] += difference2 * difference2;
        out4[3] += difference3 * difference3;
    }
}

void dot4_avx2(const float* a, const float* b0, const float* b1, const float* b2, const float* b3,
               float* out4, std::uint32_t n) noexcept {
    detail::debug_assert_buffer(a, n);
    detail::debug_assert_buffer(b0, n);
    detail::debug_assert_buffer(b1, n);
    detail::debug_assert_buffer(b2, n);
    detail::debug_assert_buffer(b3, n);
    detail::debug_assert_required(out4);
    // Per-output accumulator structure mirrors dot_avx2 exactly (2 accumulators,
    // 16 floats per iteration, 8-lane scalar reduction, scalar tail) so each
    // output is bit-identical to an independent dot_avx2 call.
    __m256 c00 = _mm256_setzero_ps(), c01 = _mm256_setzero_ps();
    __m256 c10 = _mm256_setzero_ps(), c11 = _mm256_setzero_ps();
    __m256 c20 = _mm256_setzero_ps(), c21 = _mm256_setzero_ps();
    __m256 c30 = _mm256_setzero_ps(), c31 = _mm256_setzero_ps();
    std::uint32_t i = 0;
    for (; i + 16 <= n; i += 16) {
        const __m256 a0 = _mm256_loadu_ps(a + i);
        const __m256 a1 = _mm256_loadu_ps(a + i + 8);
        c00 = _mm256_fmadd_ps(a0, _mm256_loadu_ps(b0 + i), c00);
        c01 = _mm256_fmadd_ps(a1, _mm256_loadu_ps(b0 + i + 8), c01);
        c10 = _mm256_fmadd_ps(a0, _mm256_loadu_ps(b1 + i), c10);
        c11 = _mm256_fmadd_ps(a1, _mm256_loadu_ps(b1 + i + 8), c11);
        c20 = _mm256_fmadd_ps(a0, _mm256_loadu_ps(b2 + i), c20);
        c21 = _mm256_fmadd_ps(a1, _mm256_loadu_ps(b2 + i + 8), c21);
        c30 = _mm256_fmadd_ps(a0, _mm256_loadu_ps(b3 + i), c30);
        c31 = _mm256_fmadd_ps(a1, _mm256_loadu_ps(b3 + i + 8), c31);
    }
    if (i + 8 <= n) {
        const __m256 a0 = _mm256_loadu_ps(a + i);
        c00 = _mm256_fmadd_ps(a0, _mm256_loadu_ps(b0 + i), c00);
        c10 = _mm256_fmadd_ps(a0, _mm256_loadu_ps(b1 + i), c10);
        c20 = _mm256_fmadd_ps(a0, _mm256_loadu_ps(b2 + i), c20);
        c30 = _mm256_fmadd_ps(a0, _mm256_loadu_ps(b3 + i), c30);
        i += 8;
    }
    const float* bs[4] = {b0, b1, b2, b3};
    const __m256 accs[4] = {_mm256_add_ps(c00, c01), _mm256_add_ps(c10, c11),
                            _mm256_add_ps(c20, c21), _mm256_add_ps(c30, c31)};
    for (int k = 0; k < 4; ++k) {
        alignas(32) float tmp[8];
        _mm256_storeu_ps(tmp, accs[k]);
        float s = tmp[0] + tmp[1] + tmp[2] + tmp[3] + tmp[4] + tmp[5] + tmp[6] + tmp[7];
        std::uint32_t t = i;
        if (t + 4 <= n) {
            s += horizontal_sum(_mm_mul_ps(_mm_loadu_ps(a + t), _mm_loadu_ps(bs[k] + t)));
            t += 4;
        }
        // std::fma, not a * b + s: dot_avx2's tail fuses explicitly, and the
        // bit-identical contract must not depend on -ffp-contract.
        for (; t < n; ++t)
            s = std::fma(a[t], bs[k][t], s);
        out4[k] = s;
    }
}

void range_avx2(const float* v, std::uint32_t n, float* out_min, float* out_max) noexcept {
    detail::debug_assert_buffer(v, n);
    detail::debug_assert_buffer(out_min, n);
    detail::debug_assert_buffer(out_max, n);
    if (n == 0)
        return;
    if (n < 16) {
        float mn = v[0], mx = v[0];
        for (std::uint32_t i = 1; i < n; ++i) {
            mn = std::min(mn, v[i]);
            mx = std::max(mx, v[i]);
        }
        *out_min = mn;
        *out_max = mx;
        return;
    }
    __m256 mn0 = _mm256_loadu_ps(v), mn1 = _mm256_loadu_ps(v + 8);
    __m256 mx0 = mn0, mx1 = mn1;
    std::uint32_t i = 16;
    for (; i + 16 <= n; i += 16) {
        const __m256 a = _mm256_loadu_ps(v + i);
        const __m256 b = _mm256_loadu_ps(v + i + 8);
        mn0 = _mm256_min_ps(mn0, a);
        mx0 = _mm256_max_ps(mx0, a);
        mn1 = _mm256_min_ps(mn1, b);
        mx1 = _mm256_max_ps(mx1, b);
    }
    alignas(32) float tmn[8], tmx[8];
    _mm256_store_ps(tmn, _mm256_min_ps(mn0, mn1));
    _mm256_store_ps(tmx, _mm256_max_ps(mx0, mx1));
    float mn = tmn[0], mx = tmx[0];
    for (int k = 1; k < 8; ++k) {
        mn = std::min(mn, tmn[k]);
        mx = std::max(mx, tmx[k]);
    }
    for (; i < n; ++i) {
        mn = std::min(mn, v[i]);
        mx = std::max(mx, v[i]);
    }
    *out_min = mn;
    *out_max = mx;
}

std::uint32_t scan_ge_avx2(const float* v, std::uint32_t n, float threshold,
                           std::uint32_t* out) noexcept {
    detail::debug_assert_buffer(v, n);
    detail::debug_assert_buffer(out, n);
    const __m256 vt = _mm256_set1_ps(threshold);
    std::uint32_t cnt = 0;
    std::uint32_t i = 0;
    for (; i + 8 <= n; i += 8) {
        const __m256 x = _mm256_loadu_ps(v + i);
        int mask = _mm256_movemask_ps(_mm256_cmp_ps(x, vt, _CMP_GE_OQ));
        while (mask != 0) {
            const int lane = ctz_nonzero(static_cast<unsigned>(mask));
            out[cnt++] = i + static_cast<std::uint32_t>(lane);
            mask &= mask - 1;
        }
    }
    for (; i < n; ++i) {
        if (v[i] >= threshold)
            out[cnt++] = i;
    }
    return cnt;
}

void add_vec_avx2(float* dst, const float* src, std::uint32_t n) noexcept {
    detail::debug_assert_buffer(dst, n);
    detail::debug_assert_buffer(src, n);
    std::uint32_t i = 0;
    for (; i + 16 <= n; i += 16) {
        _mm256_storeu_ps(dst + i,
                         _mm256_add_ps(_mm256_loadu_ps(dst + i), _mm256_loadu_ps(src + i)));
        _mm256_storeu_ps(dst + i + 8,
                         _mm256_add_ps(_mm256_loadu_ps(dst + i + 8), _mm256_loadu_ps(src + i + 8)));
    }
    for (; i + 8 <= n; i += 8) {
        _mm256_storeu_ps(dst + i,
                         _mm256_add_ps(_mm256_loadu_ps(dst + i), _mm256_loadu_ps(src + i)));
    }
    for (; i < n; ++i)
        dst[i] += src[i];
}

void scale_vec_avx2(float* dst, const float* w, std::uint32_t n) noexcept {
    detail::debug_assert_buffer(dst, n);
    detail::debug_assert_buffer(w, n);
    std::uint32_t i = 0;
    for (; i + 16 <= n; i += 16) {
        _mm256_storeu_ps(dst + i, _mm256_mul_ps(_mm256_loadu_ps(dst + i), _mm256_loadu_ps(w + i)));
        _mm256_storeu_ps(dst + i + 8,
                         _mm256_mul_ps(_mm256_loadu_ps(dst + i + 8), _mm256_loadu_ps(w + i + 8)));
    }
    for (; i + 8 <= n; i += 8) {
        _mm256_storeu_ps(dst + i, _mm256_mul_ps(_mm256_loadu_ps(dst + i), _mm256_loadu_ps(w + i)));
    }
    for (; i < n; ++i)
        dst[i] *= w[i];
}

void saxpy_avx2(float* dst, const float* src, float alpha, std::uint32_t n) noexcept {
    detail::debug_assert_buffer(dst, n);
    detail::debug_assert_buffer(src, n);
    const __m256 va = _mm256_set1_ps(alpha);
    std::uint32_t i = 0;
    for (; i + 16 <= n; i += 16) {
        _mm256_storeu_ps(dst + i,
                         _mm256_fmadd_ps(_mm256_loadu_ps(src + i), va, _mm256_loadu_ps(dst + i)));
        _mm256_storeu_ps(dst + i + 8, _mm256_fmadd_ps(_mm256_loadu_ps(src + i + 8), va,
                                                      _mm256_loadu_ps(dst + i + 8)));
    }
    for (; i + 8 <= n; i += 8) {
        _mm256_storeu_ps(dst + i,
                         _mm256_fmadd_ps(_mm256_loadu_ps(src + i), va, _mm256_loadu_ps(dst + i)));
    }
    for (; i < n; ++i)
        dst[i] += alpha * src[i];
}

void affine_norm_avx2(const float* src, const float* mean, const float* std_dev, float* dst,
                      std::uint32_t n) noexcept {
    detail::debug_assert_buffer(src, n);
    detail::debug_assert_buffer(mean, n);
    detail::debug_assert_buffer(std_dev, n);
    detail::debug_assert_buffer(dst, n);
    std::uint32_t i = 0;
    for (; i + 16 <= n; i += 16) {
        _mm256_storeu_ps(dst + i, _mm256_div_ps(_mm256_sub_ps(_mm256_loadu_ps(src + i),
                                                              _mm256_loadu_ps(mean + i)),
                                                _mm256_loadu_ps(std_dev + i)));
        _mm256_storeu_ps(dst + i + 8, _mm256_div_ps(_mm256_sub_ps(_mm256_loadu_ps(src + i + 8),
                                                                  _mm256_loadu_ps(mean + i + 8)),
                                                    _mm256_loadu_ps(std_dev + i + 8)));
    }
    for (; i + 8 <= n; i += 8) {
        _mm256_storeu_ps(dst + i, _mm256_div_ps(_mm256_sub_ps(_mm256_loadu_ps(src + i),
                                                              _mm256_loadu_ps(mean + i)),
                                                _mm256_loadu_ps(std_dev + i)));
    }
    for (; i < n; ++i)
        dst[i] = (src[i] - mean[i]) / std_dev[i];
}

void bf16_pack_avx2(const float* src, std::uint16_t* dst, std::uint32_t n) noexcept {
    detail::debug_assert_buffer(src, n);
    detail::debug_assert_buffer(dst, n);
    std::uint32_t i = 0;
    for (; i + 16 <= n; i += 16) {
        // >>16 leaves each lane <= 0xFFFF, so the unsigned 32->16 pack never
        // saturates; permute undoes packus's per-128-bit-lane interleave.
        const __m256i lo = _mm256_srli_epi32(_mm256_castps_si256(_mm256_loadu_ps(src + i)), 16);
        const __m256i hi = _mm256_srli_epi32(_mm256_castps_si256(_mm256_loadu_ps(src + i + 8)), 16);
        const __m256i packed =
            _mm256_permute4x64_epi64(_mm256_packus_epi32(lo, hi), _MM_SHUFFLE(3, 1, 2, 0));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i), packed);
    }
    for (; i + 8 <= n; i += 8) {
        const __m256i v = _mm256_srli_epi32(_mm256_castps_si256(_mm256_loadu_ps(src + i)), 16);
        const __m128i packed =
            _mm_packus_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + i), packed);
    }
    for (; i < n; ++i) {
        std::uint32_t bits;
        std::memcpy(&bits, src + i, sizeof(bits));
        dst[i] = static_cast<std::uint16_t>(bits >> 16);
    }
}

void bf16_unpack_avx2(const std::uint16_t* src, float* dst, std::uint32_t n) noexcept {
    detail::debug_assert_buffer(src, n);
    detail::debug_assert_buffer(dst, n);
    std::uint32_t i = 0;
    for (; i + 8 <= n; i += 8) {
        const __m128i v = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + i));
        const __m256i widened = _mm256_slli_epi32(_mm256_cvtepu16_epi32(v), 16);
        _mm256_storeu_ps(dst + i, _mm256_castsi256_ps(widened));
    }
    for (; i < n; ++i) {
        const std::uint32_t bits = static_cast<std::uint32_t>(src[i]) << 16;
        std::memcpy(dst + i, &bits, sizeof(bits));
    }
}

void fwht_inplace_avx2(float* data, std::uint32_t n) noexcept {
    detail::debug_assert_buffer(data, n);
    for (std::uint32_t h = 1; h < n; h <<= 1) {
        for (std::uint32_t i = 0; i < n; i += h << 1) {
            std::uint32_t j = i;
            for (; j + 8 <= i + h; j += 8) {
                const __m256 x = _mm256_loadu_ps(data + j);
                const __m256 y = _mm256_loadu_ps(data + j + h);
                _mm256_storeu_ps(data + j, _mm256_add_ps(x, y));
                _mm256_storeu_ps(data + j + h, _mm256_sub_ps(x, y));
            }
            for (; j < i + h; ++j) {
                const float x = data[j];
                const float y = data[j + h];
                data[j] = x + y;
                data[j + h] = x - y;
            }
        }
    }
}

void pq_fastscan_lut16_avx2(const std::uint8_t* lut_u8, const std::uint8_t* codes, std::uint32_t m,
                            std::size_t count, float scale, float offset, float* out) noexcept {
    if (count == 0)
        return;
    detail::debug_assert_buffer(lut_u8, m * 16u);
    detail::debug_assert_required(codes);
    detail::debug_assert_required(out);

    const __m256i zero = _mm256_setzero_si256();
    const __m256 vscale = _mm256_set1_ps(scale);
    const __m256 voff = _mm256_set1_ps(offset);
    std::size_t v = 0;
    for (; v + 32 <= count; v += 32) {
        __m256i tot0 = _mm256_setzero_si256(); // lanes 0..7
        __m256i tot1 = _mm256_setzero_si256(); // lanes 8..15
        __m256i tot2 = _mm256_setzero_si256(); // lanes 16..23
        __m256i tot3 = _mm256_setzero_si256(); // lanes 24..31
        const std::uint8_t* block = codes + v * m;

        // Accumulate up to 255 subspaces in uint16 lanes before widening to uint32.
        for (std::uint32_t mi_base = 0; mi_base < m; mi_base += 255u) {
            const std::uint32_t mi_end = std::min(m, mi_base + 255u);
            __m256i acc_a = _mm256_setzero_si256(); // lo: 0..7, hi: 16..23
            __m256i acc_b = _mm256_setzero_si256(); // lo: 8..15, hi: 24..31
            for (std::uint32_t mi = mi_base; mi < mi_end; ++mi) {
                const __m128i lut128 = _mm_loadu_si128(
                    reinterpret_cast<const __m128i*>(lut_u8 + static_cast<std::size_t>(mi) * 16));
                const __m256i lut = _mm256_broadcastsi128_si256(lut128);
                alignas(32) std::uint8_t idx_buf[32];
                const std::uint8_t* col = block + mi;
                for (std::size_t lane = 0; lane < 32; ++lane) {
                    idx_buf[lane] = col[lane * m] & 0x0Fu;
                }
                const __m256i idx = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(idx_buf));
                const __m256i vals = _mm256_shuffle_epi8(lut, idx);
                acc_a = _mm256_add_epi16(acc_a, _mm256_unpacklo_epi8(vals, zero));
                acc_b = _mm256_add_epi16(acc_b, _mm256_unpackhi_epi8(vals, zero));
            }
            tot0 = _mm256_add_epi32(tot0, _mm256_cvtepu16_epi32(_mm256_castsi256_si128(acc_a)));
            tot1 = _mm256_add_epi32(tot1, _mm256_cvtepu16_epi32(_mm256_castsi256_si128(acc_b)));
            tot2 =
                _mm256_add_epi32(tot2, _mm256_cvtepu16_epi32(_mm256_extracti128_si256(acc_a, 1)));
            tot3 =
                _mm256_add_epi32(tot3, _mm256_cvtepu16_epi32(_mm256_extracti128_si256(acc_b, 1)));
        }

        _mm256_storeu_ps(out + v, _mm256_fmadd_ps(_mm256_cvtepi32_ps(tot0), vscale, voff));
        _mm256_storeu_ps(out + v + 8, _mm256_fmadd_ps(_mm256_cvtepi32_ps(tot1), vscale, voff));
        _mm256_storeu_ps(out + v + 16, _mm256_fmadd_ps(_mm256_cvtepi32_ps(tot2), vscale, voff));
        _mm256_storeu_ps(out + v + 24, _mm256_fmadd_ps(_mm256_cvtepi32_ps(tot3), vscale, voff));
    }
    for (; v < count; ++v) {
        const std::uint8_t* c = codes + v * m;
        std::uint32_t sum = 0;
        for (std::uint32_t mi = 0; mi < m; ++mi) {
            sum += lut_u8[static_cast<std::size_t>(mi) * 16 + (c[mi] & 0x0Fu)];
        }
        out[v] = std::fma(static_cast<float>(sum), scale, offset);
    }
}

void pq_fastscan_lut16_packed4_avx2(const std::uint8_t* lut_u8, const std::uint8_t* packed_codes,
                                    std::uint32_t m, std::size_t count, float scale, float offset,
                                    float* out) noexcept {
    if (count == 0 || out == nullptr)
        return;
    if ((m & 1u) != 0u) {
        assert(false && "pq_fastscan_lut16_packed4_avx2 requires even m");
        return;
    }
    if (m == 0u) {
        const float val = std::fma(0.0f, scale, offset);
        for (std::size_t v = 0; v < count; ++v)
            out[v] = val;
        return;
    }
    detail::debug_assert_buffer(lut_u8, m * 16u);
    detail::debug_assert_required(packed_codes);

    const std::size_t packed_stride = static_cast<std::size_t>(m) / 2u;
    const __m256i zero = _mm256_setzero_si256();
    const __m256i mask_0f = _mm256_set1_epi8(0x0F);
    const __m256 vscale = _mm256_set1_ps(scale);
    const __m256 voff = _mm256_set1_ps(offset);

    std::size_t v = 0;
    for (; v + 32 <= count; v += 32) {
        __m256i tot0 = _mm256_setzero_si256();
        __m256i tot1 = _mm256_setzero_si256();
        __m256i tot2 = _mm256_setzero_si256();
        __m256i tot3 = _mm256_setzero_si256();
        const std::uint8_t* block = packed_codes + v * packed_stride;

        for (std::size_t j_base = 0; j_base < packed_stride; j_base += 120u) {
            const std::size_t j_end = std::min(packed_stride, j_base + 120u);
            __m256i acc_a = _mm256_setzero_si256();
            __m256i acc_b = _mm256_setzero_si256();
            for (std::size_t j = j_base; j < j_end; ++j) {
                const std::uint8_t* lut_pair = lut_u8 + j * 32u;
                const __m256i lut_even = _mm256_broadcastsi128_si256(
                    _mm_loadu_si128(reinterpret_cast<const __m128i*>(lut_pair)));
                const __m256i lut_odd = _mm256_broadcastsi128_si256(
                    _mm_loadu_si128(reinterpret_cast<const __m128i*>(lut_pair + 16u)));
                alignas(32) std::uint8_t raw_buf[32];
                const std::uint8_t* col = block + j;
                for (std::size_t lane = 0; lane < 32u; ++lane) {
                    raw_buf[lane] = col[lane * packed_stride];
                }
                const __m256i raw = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(raw_buf));
                const __m256i lo_idx = _mm256_and_si256(raw, mask_0f);
                const __m256i hi_idx = _mm256_and_si256(_mm256_srli_epi16(raw, 4), mask_0f);
                const __m256i vals_even = _mm256_shuffle_epi8(lut_even, lo_idx);
                const __m256i vals_odd = _mm256_shuffle_epi8(lut_odd, hi_idx);
                acc_a = _mm256_add_epi16(acc_a, _mm256_unpacklo_epi8(vals_even, zero));
                acc_b = _mm256_add_epi16(acc_b, _mm256_unpackhi_epi8(vals_even, zero));
                acc_a = _mm256_add_epi16(acc_a, _mm256_unpacklo_epi8(vals_odd, zero));
                acc_b = _mm256_add_epi16(acc_b, _mm256_unpackhi_epi8(vals_odd, zero));
            }
            tot0 = _mm256_add_epi32(tot0, _mm256_cvtepu16_epi32(_mm256_castsi256_si128(acc_a)));
            tot1 = _mm256_add_epi32(tot1, _mm256_cvtepu16_epi32(_mm256_castsi256_si128(acc_b)));
            tot2 =
                _mm256_add_epi32(tot2, _mm256_cvtepu16_epi32(_mm256_extracti128_si256(acc_a, 1)));
            tot3 =
                _mm256_add_epi32(tot3, _mm256_cvtepu16_epi32(_mm256_extracti128_si256(acc_b, 1)));
        }

        _mm256_storeu_ps(out + v, _mm256_fmadd_ps(_mm256_cvtepi32_ps(tot0), vscale, voff));
        _mm256_storeu_ps(out + v + 8, _mm256_fmadd_ps(_mm256_cvtepi32_ps(tot1), vscale, voff));
        _mm256_storeu_ps(out + v + 16, _mm256_fmadd_ps(_mm256_cvtepi32_ps(tot2), vscale, voff));
        _mm256_storeu_ps(out + v + 24, _mm256_fmadd_ps(_mm256_cvtepi32_ps(tot3), vscale, voff));
    }
    for (; v < count; ++v) {
        const std::uint8_t* c = packed_codes + v * packed_stride;
        std::uint32_t sum = 0;
        for (std::size_t j = 0; j < packed_stride; ++j) {
            const std::uint8_t byte = c[j];
            const std::size_t base = j * 32u;
            sum += lut_u8[base + (byte & 0x0Fu)];
            sum += lut_u8[base + 16u + (byte >> 4u)];
        }
        out[v] = std::fma(static_cast<float>(sum), scale, offset);
    }
}

std::int32_t dot_i8_avx2(const std::int8_t* a, const std::int8_t* b, std::size_t n) noexcept {
    if (a == nullptr || b == nullptr || n == 0)
        return 0;
    __m256i acc0 = _mm256_setzero_si256();
    __m256i acc1 = _mm256_setzero_si256();
    std::size_t i = 0;
    for (; i + 32 <= n; i += 32) {
        const __m256i a0 =
            _mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(a + i)));
        const __m256i b0 =
            _mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(b + i)));
        const __m256i a1 =
            _mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(a + i + 16)));
        const __m256i b1 =
            _mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(b + i + 16)));
        acc0 = _mm256_add_epi32(acc0, _mm256_madd_epi16(a0, b0));
        acc1 = _mm256_add_epi32(acc1, _mm256_madd_epi16(a1, b1));
    }
    if (i + 16 <= n) {
        const __m256i a0 =
            _mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(a + i)));
        const __m256i b0 =
            _mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(b + i)));
        acc0 = _mm256_add_epi32(acc0, _mm256_madd_epi16(a0, b0));
        i += 16;
    }
    alignas(32) std::int32_t lanes[8];
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(lanes), _mm256_add_epi32(acc0, acc1));
    std::uint32_t sum = 0;
    for (int k = 0; k < 8; ++k) {
        sum += static_cast<std::uint32_t>(lanes[k]);
    }
    for (; i < n; ++i) {
        const std::int32_t prod = static_cast<std::int32_t>(a[i]) * static_cast<std::int32_t>(b[i]);
        sum += static_cast<std::uint32_t>(prod);
    }
    return static_cast<std::int32_t>(sum);
}

void dot4_i8_avx2(const std::int8_t* a, const std::int8_t* b0, const std::int8_t* b1,
                  const std::int8_t* b2, const std::int8_t* b3, std::int32_t* out,
                  std::size_t n) noexcept {
    if (out == nullptr)
        return;
    if (a == nullptr || b0 == nullptr || b1 == nullptr || b2 == nullptr || b3 == nullptr ||
        n == 0) {
        out[0] = 0;
        out[1] = 0;
        out[2] = 0;
        out[3] = 0;
        return;
    }
    __m256i acc0 = _mm256_setzero_si256();
    __m256i acc1 = _mm256_setzero_si256();
    __m256i acc2 = _mm256_setzero_si256();
    __m256i acc3 = _mm256_setzero_si256();
    std::size_t i = 0;
    for (; i + 16 <= n; i += 16) {
        const __m256i va =
            _mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(a + i)));
        acc0 = _mm256_add_epi32(
            acc0, _mm256_madd_epi16(va, _mm256_cvtepi8_epi16(_mm_loadu_si128(
                                            reinterpret_cast<const __m128i*>(b0 + i)))));
        acc1 = _mm256_add_epi32(
            acc1, _mm256_madd_epi16(va, _mm256_cvtepi8_epi16(_mm_loadu_si128(
                                            reinterpret_cast<const __m128i*>(b1 + i)))));
        acc2 = _mm256_add_epi32(
            acc2, _mm256_madd_epi16(va, _mm256_cvtepi8_epi16(_mm_loadu_si128(
                                            reinterpret_cast<const __m128i*>(b2 + i)))));
        acc3 = _mm256_add_epi32(
            acc3, _mm256_madd_epi16(va, _mm256_cvtepi8_epi16(_mm_loadu_si128(
                                            reinterpret_cast<const __m128i*>(b3 + i)))));
    }
    auto reduce_i32 = [](__m256i v) noexcept -> std::uint32_t {
        alignas(32) std::int32_t lanes[8];
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(lanes), v);
        std::uint32_t sum = 0;
        for (int k = 0; k < 8; ++k)
            sum += static_cast<std::uint32_t>(lanes[k]);
        return sum;
    };
    std::uint32_t s0 = reduce_i32(acc0);
    std::uint32_t s1 = reduce_i32(acc1);
    std::uint32_t s2 = reduce_i32(acc2);
    std::uint32_t s3 = reduce_i32(acc3);
    for (; i < n; ++i) {
        const std::int32_t ai = static_cast<std::int32_t>(a[i]);
        s0 += static_cast<std::uint32_t>(ai * static_cast<std::int32_t>(b0[i]));
        s1 += static_cast<std::uint32_t>(ai * static_cast<std::int32_t>(b1[i]));
        s2 += static_cast<std::uint32_t>(ai * static_cast<std::int32_t>(b2[i]));
        s3 += static_cast<std::uint32_t>(ai * static_cast<std::int32_t>(b3[i]));
    }
    out[0] = static_cast<std::int32_t>(s0);
    out[1] = static_cast<std::int32_t>(s1);
    out[2] = static_cast<std::int32_t>(s2);
    out[3] = static_cast<std::int32_t>(s3);
}

float dot_f32_i8_avx2(const float* a, const std::int8_t* b, std::size_t n) noexcept {
    if (a == nullptr || b == nullptr || n == 0)
        return 0.0f;
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    std::size_t i = 0;
    for (; i + 16 <= n; i += 16) {
        const __m256 bf0 = _mm256_cvtepi32_ps(
            _mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(b + i))));
        const __m256 bf1 = _mm256_cvtepi32_ps(
            _mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(b + i + 8))));
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), bf0, acc0);
        acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 8), bf1, acc1);
    }
    if (i + 8 <= n) {
        const __m256 bf0 = _mm256_cvtepi32_ps(
            _mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(b + i))));
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), bf0, acc0);
        i += 8;
    }
    float s = horizontal_sum(_mm256_add_ps(acc0, acc1));
    for (; i < n; ++i) {
        s = std::fma(a[i], static_cast<float>(b[i]), s);
    }
    return s;
}

void dot4_f32_i8_avx2(const float* q, const std::int8_t* b0, const std::int8_t* b1,
                      const std::int8_t* b2, const std::int8_t* b3, float* out,
                      std::size_t n) noexcept {
    if (out == nullptr)
        return;
    if (q == nullptr || b0 == nullptr || b1 == nullptr || b2 == nullptr || b3 == nullptr ||
        n == 0) {
        out[0] = 0.0f;
        out[1] = 0.0f;
        out[2] = 0.0f;
        out[3] = 0.0f;
        return;
    }
    __m256 c00 = _mm256_setzero_ps(), c01 = _mm256_setzero_ps();
    __m256 c10 = _mm256_setzero_ps(), c11 = _mm256_setzero_ps();
    __m256 c20 = _mm256_setzero_ps(), c21 = _mm256_setzero_ps();
    __m256 c30 = _mm256_setzero_ps(), c31 = _mm256_setzero_ps();

    std::size_t i = 0;
    for (; i + 16 <= n; i += 16) {
        const __m256 q0 = _mm256_loadu_ps(q + i);
        const __m256 q1 = _mm256_loadu_ps(q + i + 8);
        c00 = _mm256_fmadd_ps(q0,
                              _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(
                                  _mm_loadl_epi64(reinterpret_cast<const __m128i*>(b0 + i)))),
                              c00);
        c01 = _mm256_fmadd_ps(q1,
                              _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(
                                  _mm_loadl_epi64(reinterpret_cast<const __m128i*>(b0 + i + 8)))),
                              c01);
        c10 = _mm256_fmadd_ps(q0,
                              _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(
                                  _mm_loadl_epi64(reinterpret_cast<const __m128i*>(b1 + i)))),
                              c10);
        c11 = _mm256_fmadd_ps(q1,
                              _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(
                                  _mm_loadl_epi64(reinterpret_cast<const __m128i*>(b1 + i + 8)))),
                              c11);
        c20 = _mm256_fmadd_ps(q0,
                              _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(
                                  _mm_loadl_epi64(reinterpret_cast<const __m128i*>(b2 + i)))),
                              c20);
        c21 = _mm256_fmadd_ps(q1,
                              _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(
                                  _mm_loadl_epi64(reinterpret_cast<const __m128i*>(b2 + i + 8)))),
                              c21);
        c30 = _mm256_fmadd_ps(q0,
                              _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(
                                  _mm_loadl_epi64(reinterpret_cast<const __m128i*>(b3 + i)))),
                              c30);
        c31 = _mm256_fmadd_ps(q1,
                              _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(
                                  _mm_loadl_epi64(reinterpret_cast<const __m128i*>(b3 + i + 8)))),
                              c31);
    }
    if (i + 8 <= n) {
        const __m256 q0 = _mm256_loadu_ps(q + i);
        c00 = _mm256_fmadd_ps(q0,
                              _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(
                                  _mm_loadl_epi64(reinterpret_cast<const __m128i*>(b0 + i)))),
                              c00);
        c10 = _mm256_fmadd_ps(q0,
                              _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(
                                  _mm_loadl_epi64(reinterpret_cast<const __m128i*>(b1 + i)))),
                              c10);
        c20 = _mm256_fmadd_ps(q0,
                              _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(
                                  _mm_loadl_epi64(reinterpret_cast<const __m128i*>(b2 + i)))),
                              c20);
        c30 = _mm256_fmadd_ps(q0,
                              _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(
                                  _mm_loadl_epi64(reinterpret_cast<const __m128i*>(b3 + i)))),
                              c30);
        i += 8;
    }
    float s0 = horizontal_sum(_mm256_add_ps(c00, c01));
    float s1 = horizontal_sum(_mm256_add_ps(c10, c11));
    float s2 = horizontal_sum(_mm256_add_ps(c20, c21));
    float s3 = horizontal_sum(_mm256_add_ps(c30, c31));
    for (; i < n; ++i) {
        const float qi = q[i];
        s0 = std::fma(qi, static_cast<float>(b0[i]), s0);
        s1 = std::fma(qi, static_cast<float>(b1[i]), s1);
        s2 = std::fma(qi, static_cast<float>(b2[i]), s2);
        s3 = std::fma(qi, static_cast<float>(b3[i]), s3);
    }
    out[0] = s0;
    out[1] = s1;
    out[2] = s2;
    out[3] = s3;
}

} // namespace simeon::simd

#endif
