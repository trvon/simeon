#include "simeon/simd.hpp"

#if defined(__aarch64__)

#include <arm_neon.h>
#include <algorithm>
#include <cmath>
#include <cstring>

#include "simd_contract.hpp"

namespace simeon::simd {

float l2_normalize_neon(float* v, std::uint32_t n) noexcept {
    detail::debug_assert_buffer(v, n);
    float32x4_t acc0 = vdupq_n_f32(0.0f);
    float32x4_t acc1 = vdupq_n_f32(0.0f);
    std::uint32_t i = 0;
    for (; i + 8 <= n; i += 8) {
        float32x4_t a = vld1q_f32(v + i);
        float32x4_t b = vld1q_f32(v + i + 4);
        acc0 = vfmaq_f32(acc0, a, a);
        acc1 = vfmaq_f32(acc1, b, b);
    }
    float sum = vaddvq_f32(vaddq_f32(acc0, acc1));
    for (; i < n; ++i)
        sum = std::fma(v[i], v[i], sum);
    if (sum <= 0.0f)
        return 0.0f;

    const float inv = 1.0f / std::sqrt(sum);
    const float32x4_t vinv = vdupq_n_f32(inv);
    i = 0;
    for (; i + 4 <= n; i += 4) {
        vst1q_f32(v + i, vmulq_f32(vld1q_f32(v + i), vinv));
    }
    for (; i < n; ++i)
        v[i] *= inv;
    return inv;
}

float dot_neon(const float* a, const float* b, std::uint32_t n) noexcept {
    detail::debug_assert_buffer(a, n);
    detail::debug_assert_buffer(b, n);
    float32x4_t acc0 = vdupq_n_f32(0.0f);
    float32x4_t acc1 = vdupq_n_f32(0.0f);
    std::uint32_t i = 0;
    for (; i + 8 <= n; i += 8) {
        float32x4_t a0 = vld1q_f32(a + i);
        float32x4_t a1 = vld1q_f32(a + i + 4);
        float32x4_t b0 = vld1q_f32(b + i);
        float32x4_t b1 = vld1q_f32(b + i + 4);
        acc0 = vfmaq_f32(acc0, a0, b0);
        acc1 = vfmaq_f32(acc1, a1, b1);
    }
    if (i + 4 <= n) {
        acc0 = vfmaq_f32(acc0, vld1q_f32(a + i), vld1q_f32(b + i));
        i += 4;
    }
    float s = vaddvq_f32(vaddq_f32(acc0, acc1));
    for (; i < n; ++i)
        s = std::fma(a[i], b[i], s);
    return s;
}

float l2_squared_neon(const float* a, const float* b, std::uint32_t n) noexcept {
    detail::debug_assert_buffer(a, n);
    detail::debug_assert_buffer(b, n);
    float32x4_t sum = vdupq_n_f32(0.0f);
    std::uint32_t i = 0;
    for (; i + 4 <= n; i += 4) {
        const float32x4_t difference = vsubq_f32(vld1q_f32(a + i), vld1q_f32(b + i));
        sum = vfmaq_f32(sum, difference, difference);
    }
    float result = vaddvq_f32(sum);
    for (; i < n; ++i) {
        const float difference = a[i] - b[i];
        result += difference * difference;
    }
    return result;
}

void l2_squared4_neon(const float* a, const float* b0, const float* b1, const float* b2,
                      const float* b3, float* out4, std::uint32_t n) noexcept {
    detail::debug_assert_buffer(a, n);
    detail::debug_assert_buffer(b0, n);
    detail::debug_assert_buffer(b1, n);
    detail::debug_assert_buffer(b2, n);
    detail::debug_assert_buffer(b3, n);
    detail::debug_assert_required(out4);
    float32x4_t sum0 = vdupq_n_f32(0.0f);
    float32x4_t sum1 = vdupq_n_f32(0.0f);
    float32x4_t sum2 = vdupq_n_f32(0.0f);
    float32x4_t sum3 = vdupq_n_f32(0.0f);
    std::uint32_t i = 0;
    for (; i + 4 <= n; i += 4) {
        const float32x4_t av = vld1q_f32(a + i);
        const float32x4_t difference0 = vsubq_f32(av, vld1q_f32(b0 + i));
        const float32x4_t difference1 = vsubq_f32(av, vld1q_f32(b1 + i));
        const float32x4_t difference2 = vsubq_f32(av, vld1q_f32(b2 + i));
        const float32x4_t difference3 = vsubq_f32(av, vld1q_f32(b3 + i));
        sum0 = vfmaq_f32(sum0, difference0, difference0);
        sum1 = vfmaq_f32(sum1, difference1, difference1);
        sum2 = vfmaq_f32(sum2, difference2, difference2);
        sum3 = vfmaq_f32(sum3, difference3, difference3);
    }
    out4[0] = vaddvq_f32(sum0);
    out4[1] = vaddvq_f32(sum1);
    out4[2] = vaddvq_f32(sum2);
    out4[3] = vaddvq_f32(sum3);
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

void dot4_neon(const float* a, const float* b0, const float* b1, const float* b2, const float* b3,
               float* out4, std::uint32_t n) noexcept {
    detail::debug_assert_buffer(a, n);
    detail::debug_assert_buffer(b0, n);
    detail::debug_assert_buffer(b1, n);
    detail::debug_assert_buffer(b2, n);
    detail::debug_assert_buffer(b3, n);
    detail::debug_assert_required(out4);
    // Per-output accumulator structure mirrors dot_neon exactly (2 accumulators,
    // 8 floats per iteration, vaddvq reduction, scalar tail) so each lane is
    // bit-identical to an independent dot_neon call.
    float32x4_t c00 = vdupq_n_f32(0.0f), c01 = vdupq_n_f32(0.0f);
    float32x4_t c10 = vdupq_n_f32(0.0f), c11 = vdupq_n_f32(0.0f);
    float32x4_t c20 = vdupq_n_f32(0.0f), c21 = vdupq_n_f32(0.0f);
    float32x4_t c30 = vdupq_n_f32(0.0f), c31 = vdupq_n_f32(0.0f);
    std::uint32_t i = 0;
    for (; i + 8 <= n; i += 8) {
        const float32x4_t a0 = vld1q_f32(a + i);
        const float32x4_t a1 = vld1q_f32(a + i + 4);
        c00 = vfmaq_f32(c00, a0, vld1q_f32(b0 + i));
        c01 = vfmaq_f32(c01, a1, vld1q_f32(b0 + i + 4));
        c10 = vfmaq_f32(c10, a0, vld1q_f32(b1 + i));
        c11 = vfmaq_f32(c11, a1, vld1q_f32(b1 + i + 4));
        c20 = vfmaq_f32(c20, a0, vld1q_f32(b2 + i));
        c21 = vfmaq_f32(c21, a1, vld1q_f32(b2 + i + 4));
        c30 = vfmaq_f32(c30, a0, vld1q_f32(b3 + i));
        c31 = vfmaq_f32(c31, a1, vld1q_f32(b3 + i + 4));
    }
    if (i + 4 <= n) {
        const float32x4_t a0 = vld1q_f32(a + i);
        c00 = vfmaq_f32(c00, a0, vld1q_f32(b0 + i));
        c10 = vfmaq_f32(c10, a0, vld1q_f32(b1 + i));
        c20 = vfmaq_f32(c20, a0, vld1q_f32(b2 + i));
        c30 = vfmaq_f32(c30, a0, vld1q_f32(b3 + i));
        i += 4;
    }
    float s0 = vaddvq_f32(vaddq_f32(c00, c01));
    float s1 = vaddvq_f32(vaddq_f32(c10, c11));
    float s2 = vaddvq_f32(vaddq_f32(c20, c21));
    float s3 = vaddvq_f32(vaddq_f32(c30, c31));
    for (; i < n; ++i) {
        s0 = std::fma(a[i], b0[i], s0);
        s1 = std::fma(a[i], b1[i], s1);
        s2 = std::fma(a[i], b2[i], s2);
        s3 = std::fma(a[i], b3[i], s3);
    }
    out4[0] = s0;
    out4[1] = s1;
    out4[2] = s2;
    out4[3] = s3;
}

void dot2x4_neon(const float* a0, const float* a1, const float* b0, const float* b1,
                 const float* b2, const float* b3, float* out0, float* out1,
                 std::uint32_t n) noexcept {
    detail::debug_assert_buffer(a0, n);
    detail::debug_assert_buffer(a1, n);
    detail::debug_assert_buffer(b0, n);
    detail::debug_assert_buffer(b1, n);
    detail::debug_assert_buffer(b2, n);
    detail::debug_assert_buffer(b3, n);
    detail::debug_assert_required(out0);
    detail::debug_assert_required(out1);
    // 16 accumulators (2 per output, mirroring dot_neon) + 4 a-row registers;
    // each b load is shared by both a rows. Every output is bit-identical to
    // an independent dot_neon call.
    float32x4_t c000 = vdupq_n_f32(0.0f), c001 = vdupq_n_f32(0.0f);
    float32x4_t c010 = vdupq_n_f32(0.0f), c011 = vdupq_n_f32(0.0f);
    float32x4_t c020 = vdupq_n_f32(0.0f), c021 = vdupq_n_f32(0.0f);
    float32x4_t c030 = vdupq_n_f32(0.0f), c031 = vdupq_n_f32(0.0f);
    float32x4_t c100 = vdupq_n_f32(0.0f), c101 = vdupq_n_f32(0.0f);
    float32x4_t c110 = vdupq_n_f32(0.0f), c111 = vdupq_n_f32(0.0f);
    float32x4_t c120 = vdupq_n_f32(0.0f), c121 = vdupq_n_f32(0.0f);
    float32x4_t c130 = vdupq_n_f32(0.0f), c131 = vdupq_n_f32(0.0f);
    std::uint32_t i = 0;
    for (; i + 8 <= n; i += 8) {
        const float32x4_t x00 = vld1q_f32(a0 + i);
        const float32x4_t x01 = vld1q_f32(a0 + i + 4);
        const float32x4_t x10 = vld1q_f32(a1 + i);
        const float32x4_t x11 = vld1q_f32(a1 + i + 4);
        float32x4_t y0 = vld1q_f32(b0 + i);
        float32x4_t y1 = vld1q_f32(b0 + i + 4);
        c000 = vfmaq_f32(c000, x00, y0);
        c001 = vfmaq_f32(c001, x01, y1);
        c100 = vfmaq_f32(c100, x10, y0);
        c101 = vfmaq_f32(c101, x11, y1);
        y0 = vld1q_f32(b1 + i);
        y1 = vld1q_f32(b1 + i + 4);
        c010 = vfmaq_f32(c010, x00, y0);
        c011 = vfmaq_f32(c011, x01, y1);
        c110 = vfmaq_f32(c110, x10, y0);
        c111 = vfmaq_f32(c111, x11, y1);
        y0 = vld1q_f32(b2 + i);
        y1 = vld1q_f32(b2 + i + 4);
        c020 = vfmaq_f32(c020, x00, y0);
        c021 = vfmaq_f32(c021, x01, y1);
        c120 = vfmaq_f32(c120, x10, y0);
        c121 = vfmaq_f32(c121, x11, y1);
        y0 = vld1q_f32(b3 + i);
        y1 = vld1q_f32(b3 + i + 4);
        c030 = vfmaq_f32(c030, x00, y0);
        c031 = vfmaq_f32(c031, x01, y1);
        c130 = vfmaq_f32(c130, x10, y0);
        c131 = vfmaq_f32(c131, x11, y1);
    }
    if (i + 4 <= n) {
        const float32x4_t x00 = vld1q_f32(a0 + i);
        const float32x4_t x10 = vld1q_f32(a1 + i);
        float32x4_t y0 = vld1q_f32(b0 + i);
        c000 = vfmaq_f32(c000, x00, y0);
        c100 = vfmaq_f32(c100, x10, y0);
        y0 = vld1q_f32(b1 + i);
        c010 = vfmaq_f32(c010, x00, y0);
        c110 = vfmaq_f32(c110, x10, y0);
        y0 = vld1q_f32(b2 + i);
        c020 = vfmaq_f32(c020, x00, y0);
        c120 = vfmaq_f32(c120, x10, y0);
        y0 = vld1q_f32(b3 + i);
        c030 = vfmaq_f32(c030, x00, y0);
        c130 = vfmaq_f32(c130, x10, y0);
        i += 4;
    }
    float s00 = vaddvq_f32(vaddq_f32(c000, c001));
    float s01 = vaddvq_f32(vaddq_f32(c010, c011));
    float s02 = vaddvq_f32(vaddq_f32(c020, c021));
    float s03 = vaddvq_f32(vaddq_f32(c030, c031));
    float s10 = vaddvq_f32(vaddq_f32(c100, c101));
    float s11 = vaddvq_f32(vaddq_f32(c110, c111));
    float s12 = vaddvq_f32(vaddq_f32(c120, c121));
    float s13 = vaddvq_f32(vaddq_f32(c130, c131));
    for (; i < n; ++i) {
        s00 = std::fma(a0[i], b0[i], s00);
        s01 = std::fma(a0[i], b1[i], s01);
        s02 = std::fma(a0[i], b2[i], s02);
        s03 = std::fma(a0[i], b3[i], s03);
        s10 = std::fma(a1[i], b0[i], s10);
        s11 = std::fma(a1[i], b1[i], s11);
        s12 = std::fma(a1[i], b2[i], s12);
        s13 = std::fma(a1[i], b3[i], s13);
    }
    out0[0] = s00;
    out0[1] = s01;
    out0[2] = s02;
    out0[3] = s03;
    out1[0] = s10;
    out1[1] = s11;
    out1[2] = s12;
    out1[3] = s13;
}

void range_neon(const float* v, std::uint32_t n, float* out_min, float* out_max) noexcept {
    detail::debug_assert_buffer(v, n);
    detail::debug_assert_buffer(out_min, n);
    detail::debug_assert_buffer(out_max, n);
    if (n == 0)
        return;
    if (n < 8) {
        float mn = v[0], mx = v[0];
        for (std::uint32_t i = 1; i < n; ++i) {
            mn = std::min(mn, v[i]);
            mx = std::max(mx, v[i]);
        }
        *out_min = mn;
        *out_max = mx;
        return;
    }
    float32x4_t mn0 = vld1q_f32(v), mn1 = vld1q_f32(v + 4);
    float32x4_t mx0 = mn0, mx1 = mn1;
    std::uint32_t i = 8;
    for (; i + 8 <= n; i += 8) {
        const float32x4_t a = vld1q_f32(v + i);
        const float32x4_t b = vld1q_f32(v + i + 4);
        mn0 = vminq_f32(mn0, a);
        mx0 = vmaxq_f32(mx0, a);
        mn1 = vminq_f32(mn1, b);
        mx1 = vmaxq_f32(mx1, b);
    }
    float mn = vminvq_f32(vminq_f32(mn0, mn1));
    float mx = vmaxvq_f32(vmaxq_f32(mx0, mx1));
    for (; i < n; ++i) {
        mn = std::min(mn, v[i]);
        mx = std::max(mx, v[i]);
    }
    *out_min = mn;
    *out_max = mx;
}

std::uint32_t scan_ge_neon(const float* v, std::uint32_t n, float threshold,
                           std::uint32_t* out) noexcept {
    detail::debug_assert_buffer(v, n);
    detail::debug_assert_buffer(out, n);
    const float32x4_t vt = vdupq_n_f32(threshold);
    std::uint32_t cnt = 0;
    std::uint32_t i = 0;
    for (; i + 4 <= n; i += 4) {
        const uint32x4_t m = vcgeq_f32(vld1q_f32(v + i), vt);
        if (vmaxvq_u32(m) == 0)
            continue;
        if (vgetq_lane_u32(m, 0))
            out[cnt++] = i;
        if (vgetq_lane_u32(m, 1))
            out[cnt++] = i + 1;
        if (vgetq_lane_u32(m, 2))
            out[cnt++] = i + 2;
        if (vgetq_lane_u32(m, 3))
            out[cnt++] = i + 3;
    }
    for (; i < n; ++i) {
        if (v[i] >= threshold)
            out[cnt++] = i;
    }
    return cnt;
}

void add_vec_neon(float* dst, const float* src, std::uint32_t n) noexcept {
    detail::debug_assert_buffer(dst, n);
    detail::debug_assert_buffer(src, n);
    std::uint32_t i = 0;
    for (; i + 8 <= n; i += 8) {
        vst1q_f32(dst + i, vaddq_f32(vld1q_f32(dst + i), vld1q_f32(src + i)));
        vst1q_f32(dst + i + 4, vaddq_f32(vld1q_f32(dst + i + 4), vld1q_f32(src + i + 4)));
    }
    for (; i + 4 <= n; i += 4) {
        vst1q_f32(dst + i, vaddq_f32(vld1q_f32(dst + i), vld1q_f32(src + i)));
    }
    for (; i < n; ++i)
        dst[i] += src[i];
}

void scale_vec_neon(float* dst, const float* w, std::uint32_t n) noexcept {
    detail::debug_assert_buffer(dst, n);
    detail::debug_assert_buffer(w, n);
    std::uint32_t i = 0;
    for (; i + 8 <= n; i += 8) {
        vst1q_f32(dst + i, vmulq_f32(vld1q_f32(dst + i), vld1q_f32(w + i)));
        vst1q_f32(dst + i + 4, vmulq_f32(vld1q_f32(dst + i + 4), vld1q_f32(w + i + 4)));
    }
    for (; i + 4 <= n; i += 4) {
        vst1q_f32(dst + i, vmulq_f32(vld1q_f32(dst + i), vld1q_f32(w + i)));
    }
    for (; i < n; ++i)
        dst[i] *= w[i];
}

void saxpy_neon(float* dst, const float* src, float alpha, std::uint32_t n) noexcept {
    detail::debug_assert_buffer(dst, n);
    detail::debug_assert_buffer(src, n);
    const float32x4_t va = vdupq_n_f32(alpha);
    std::uint32_t i = 0;
    for (; i + 8 <= n; i += 8) {
        vst1q_f32(dst + i, vfmaq_f32(vld1q_f32(dst + i), vld1q_f32(src + i), va));
        vst1q_f32(dst + i + 4, vfmaq_f32(vld1q_f32(dst + i + 4), vld1q_f32(src + i + 4), va));
    }
    for (; i + 4 <= n; i += 4) {
        vst1q_f32(dst + i, vfmaq_f32(vld1q_f32(dst + i), vld1q_f32(src + i), va));
    }
    for (; i < n; ++i)
        dst[i] += alpha * src[i];
}

void affine_norm_neon(const float* src, const float* mean, const float* std_dev, float* dst,
                      std::uint32_t n) noexcept {
    detail::debug_assert_buffer(src, n);
    detail::debug_assert_buffer(mean, n);
    detail::debug_assert_buffer(std_dev, n);
    detail::debug_assert_buffer(dst, n);
    std::uint32_t i = 0;
    for (; i + 8 <= n; i += 8) {
        vst1q_f32(dst + i, vdivq_f32(vsubq_f32(vld1q_f32(src + i), vld1q_f32(mean + i)),
                                     vld1q_f32(std_dev + i)));
        vst1q_f32(dst + i + 4, vdivq_f32(vsubq_f32(vld1q_f32(src + i + 4), vld1q_f32(mean + i + 4)),
                                         vld1q_f32(std_dev + i + 4)));
    }
    for (; i + 4 <= n; i += 4) {
        vst1q_f32(dst + i, vdivq_f32(vsubq_f32(vld1q_f32(src + i), vld1q_f32(mean + i)),
                                     vld1q_f32(std_dev + i)));
    }
    for (; i < n; ++i)
        dst[i] = (src[i] - mean[i]) / std_dev[i];
}

void bf16_pack_neon(const float* src, std::uint16_t* dst, std::uint32_t n) noexcept {
    detail::debug_assert_buffer(src, n);
    detail::debug_assert_buffer(dst, n);
    std::uint32_t i = 0;
    for (; i + 8 <= n; i += 8) {
        const uint32x4_t lo = vreinterpretq_u32_f32(vld1q_f32(src + i));
        const uint32x4_t hi = vreinterpretq_u32_f32(vld1q_f32(src + i + 4));
        vst1q_u16(dst + i, vcombine_u16(vshrn_n_u32(lo, 16), vshrn_n_u32(hi, 16)));
    }
    for (; i < n; ++i) {
        std::uint32_t bits;
        std::memcpy(&bits, src + i, sizeof(bits));
        dst[i] = static_cast<std::uint16_t>(bits >> 16);
    }
}

void bf16_unpack_neon(const std::uint16_t* src, float* dst, std::uint32_t n) noexcept {
    detail::debug_assert_buffer(src, n);
    detail::debug_assert_buffer(dst, n);
    std::uint32_t i = 0;
    for (; i + 8 <= n; i += 8) {
        const uint16x8_t v = vld1q_u16(src + i);
        vst1q_f32(dst + i, vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(v), 16)));
        vst1q_f32(dst + i + 4, vreinterpretq_f32_u32(vshll_n_u16(vget_high_u16(v), 16)));
    }
    for (; i < n; ++i) {
        const std::uint32_t bits = static_cast<std::uint32_t>(src[i]) << 16;
        std::memcpy(dst + i, &bits, sizeof(bits));
    }
}

void pq_fastscan_lut16_neon(const std::uint8_t* lut_u8, const std::uint8_t* codes, std::uint32_t m,
                            std::size_t count, float scale, float offset, float* out) noexcept {
    if (count == 0)
        return;
    detail::debug_assert_buffer(lut_u8, m * 16u);
    detail::debug_assert_required(codes);
    detail::debug_assert_required(out);

    const float32x4_t vscale = vdupq_n_f32(scale);
    const float32x4_t voff = vdupq_n_f32(offset);
    std::size_t v = 0;
    for (; v + 16 <= count; v += 16) {
        uint32x4_t tot0 = vdupq_n_u32(0);
        uint32x4_t tot1 = vdupq_n_u32(0);
        uint32x4_t tot2 = vdupq_n_u32(0);
        uint32x4_t tot3 = vdupq_n_u32(0);
        const std::uint8_t* block = codes + v * m;

        // Accumulate up to 255 subspaces in uint16 lanes (255 * 255 = 65025 < 65535)
        // before widening to uint32.
        for (std::uint32_t mi_base = 0; mi_base < m; mi_base += 255u) {
            const std::uint32_t mi_end = std::min(m, mi_base + 255u);
            uint16x8_t acc_lo = vdupq_n_u16(0);
            uint16x8_t acc_hi = vdupq_n_u16(0);
            for (std::uint32_t mi = mi_base; mi < mi_end; ++mi) {
                const uint8x16_t lut = vld1q_u8(lut_u8 + static_cast<std::size_t>(mi) * 16);
                alignas(16) std::uint8_t idx_buf[16];
                const std::uint8_t* col = block + mi;
                for (std::size_t lane = 0; lane < 16; ++lane) {
                    idx_buf[lane] = col[lane * m] & 0x0Fu;
                }
                const uint8x16_t vals = vqtbl1q_u8(lut, vld1q_u8(idx_buf));
                acc_lo = vaddw_u8(acc_lo, vget_low_u8(vals));
                acc_hi = vaddw_u8(acc_hi, vget_high_u8(vals));
            }
            tot0 = vaddw_u16(tot0, vget_low_u16(acc_lo));
            tot1 = vaddw_u16(tot1, vget_high_u16(acc_lo));
            tot2 = vaddw_u16(tot2, vget_low_u16(acc_hi));
            tot3 = vaddw_u16(tot3, vget_high_u16(acc_hi));
        }

        vst1q_f32(out + v, vfmaq_f32(voff, vcvtq_f32_u32(tot0), vscale));
        vst1q_f32(out + v + 4, vfmaq_f32(voff, vcvtq_f32_u32(tot1), vscale));
        vst1q_f32(out + v + 8, vfmaq_f32(voff, vcvtq_f32_u32(tot2), vscale));
        vst1q_f32(out + v + 12, vfmaq_f32(voff, vcvtq_f32_u32(tot3), vscale));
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

namespace {

inline void transpose_8x8_u8(const std::uint8_t* block, std::size_t stride,
                             uint8x8_t out[8]) noexcept {
    const uint8x8_t a0 = vld1_u8(block + 0 * stride);
    const uint8x8_t a1 = vld1_u8(block + 1 * stride);
    const uint8x8_t a2 = vld1_u8(block + 2 * stride);
    const uint8x8_t a3 = vld1_u8(block + 3 * stride);
    const uint8x8_t a4 = vld1_u8(block + 4 * stride);
    const uint8x8_t a5 = vld1_u8(block + 5 * stride);
    const uint8x8_t a6 = vld1_u8(block + 6 * stride);
    const uint8x8_t a7 = vld1_u8(block + 7 * stride);

    const uint8x8_t t0 = vtrn1_u8(a0, a1);
    const uint8x8_t t1 = vtrn2_u8(a0, a1);
    const uint8x8_t t2 = vtrn1_u8(a2, a3);
    const uint8x8_t t3 = vtrn2_u8(a2, a3);
    const uint8x8_t t4 = vtrn1_u8(a4, a5);
    const uint8x8_t t5 = vtrn2_u8(a4, a5);
    const uint8x8_t t6 = vtrn1_u8(a6, a7);
    const uint8x8_t t7 = vtrn2_u8(a6, a7);

    const uint16x4_t u0 = vtrn1_u16(vreinterpret_u16_u8(t0), vreinterpret_u16_u8(t2));
    const uint16x4_t u2 = vtrn2_u16(vreinterpret_u16_u8(t0), vreinterpret_u16_u8(t2));
    const uint16x4_t u1 = vtrn1_u16(vreinterpret_u16_u8(t1), vreinterpret_u16_u8(t3));
    const uint16x4_t u3 = vtrn2_u16(vreinterpret_u16_u8(t1), vreinterpret_u16_u8(t3));
    const uint16x4_t u4 = vtrn1_u16(vreinterpret_u16_u8(t4), vreinterpret_u16_u8(t6));
    const uint16x4_t u6 = vtrn2_u16(vreinterpret_u16_u8(t4), vreinterpret_u16_u8(t6));
    const uint16x4_t u5 = vtrn1_u16(vreinterpret_u16_u8(t5), vreinterpret_u16_u8(t7));
    const uint16x4_t u7 = vtrn2_u16(vreinterpret_u16_u8(t5), vreinterpret_u16_u8(t7));

    out[0] = vreinterpret_u8_u32(vtrn1_u32(vreinterpret_u32_u16(u0), vreinterpret_u32_u16(u4)));
    out[4] = vreinterpret_u8_u32(vtrn2_u32(vreinterpret_u32_u16(u0), vreinterpret_u32_u16(u4)));
    out[1] = vreinterpret_u8_u32(vtrn1_u32(vreinterpret_u32_u16(u1), vreinterpret_u32_u16(u5)));
    out[5] = vreinterpret_u8_u32(vtrn2_u32(vreinterpret_u32_u16(u1), vreinterpret_u32_u16(u5)));
    out[2] = vreinterpret_u8_u32(vtrn1_u32(vreinterpret_u32_u16(u2), vreinterpret_u32_u16(u6)));
    out[6] = vreinterpret_u8_u32(vtrn2_u32(vreinterpret_u32_u16(u2), vreinterpret_u32_u16(u6)));
    out[3] = vreinterpret_u8_u32(vtrn1_u32(vreinterpret_u32_u16(u3), vreinterpret_u32_u16(u7)));
    out[7] = vreinterpret_u8_u32(vtrn2_u32(vreinterpret_u32_u16(u3), vreinterpret_u32_u16(u7)));
}

} // namespace

void pq_fastscan_lut16_packed4_neon(const std::uint8_t* lut_u8, const std::uint8_t* packed_codes,
                                    std::uint32_t m, std::size_t count, float scale, float offset,
                                    float* out) noexcept {
    if (count == 0 || out == nullptr)
        return;
    if ((m & 1u) != 0u) {
        assert(false && "pq_fastscan_lut16_packed4_neon requires even m");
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
    const uint8x16_t mask_0f = vdupq_n_u8(0x0Fu);
    const float32x4_t vscale = vdupq_n_f32(scale);
    const float32x4_t voff = vdupq_n_f32(offset);

    std::size_t v = 0;
    for (; v + 16 <= count; v += 16) {
        uint32x4_t tot0 = vdupq_n_u32(0);
        uint32x4_t tot1 = vdupq_n_u32(0);
        uint32x4_t tot2 = vdupq_n_u32(0);
        uint32x4_t tot3 = vdupq_n_u32(0);
        const std::uint8_t* block = packed_codes + v * packed_stride;

        // Each packed byte adds 2 uint8 LUT entries (<= 510); 120 bytes = 240 subspaces
        // (<= 61200 < 65535) and is a multiple of 8 for the in-register 8x8 transpose.
        for (std::size_t j_base = 0; j_base < packed_stride; j_base += 120u) {
            const std::size_t j_end = std::min(packed_stride, j_base + 120u);
            uint16x8_t acc_lo = vdupq_n_u16(0);
            uint16x8_t acc_hi = vdupq_n_u16(0);

            std::size_t j = j_base;
            for (; j + 8u <= j_end; j += 8u) {
                uint8x8_t top[8];
                uint8x8_t bot[8];
                transpose_8x8_u8(block + j, packed_stride, top);
                transpose_8x8_u8(block + 8u * packed_stride + j, packed_stride, bot);
                for (std::size_t c = 0; c < 8u; ++c) {
                    const uint8x16_t raw = vcombine_u8(top[c], bot[c]);
                    const uint8x16_t lo_idx = vandq_u8(raw, mask_0f);
                    const uint8x16_t hi_idx = vshrq_n_u8(raw, 4);
                    const std::uint8_t* lut_pair = lut_u8 + (j + c) * 32u;
                    const uint8x16_t vals_even = vqtbl1q_u8(vld1q_u8(lut_pair), lo_idx);
                    const uint8x16_t vals_odd = vqtbl1q_u8(vld1q_u8(lut_pair + 16u), hi_idx);
                    acc_lo = vaddw_u8(acc_lo, vget_low_u8(vals_even));
                    acc_hi = vaddw_u8(acc_hi, vget_high_u8(vals_even));
                    acc_lo = vaddw_u8(acc_lo, vget_low_u8(vals_odd));
                    acc_hi = vaddw_u8(acc_hi, vget_high_u8(vals_odd));
                }
            }
            for (; j < j_end; ++j) {
                alignas(16) std::uint8_t raw_buf[16];
                const std::uint8_t* col = block + j;
                for (std::size_t lane = 0; lane < 16u; ++lane) {
                    raw_buf[lane] = col[lane * packed_stride];
                }
                const uint8x16_t raw = vld1q_u8(raw_buf);
                const uint8x16_t lo_idx = vandq_u8(raw, mask_0f);
                const uint8x16_t hi_idx = vshrq_n_u8(raw, 4);
                const std::uint8_t* lut_pair = lut_u8 + j * 32u;
                const uint8x16_t vals_even = vqtbl1q_u8(vld1q_u8(lut_pair), lo_idx);
                const uint8x16_t vals_odd = vqtbl1q_u8(vld1q_u8(lut_pair + 16u), hi_idx);
                acc_lo = vaddw_u8(acc_lo, vget_low_u8(vals_even));
                acc_hi = vaddw_u8(acc_hi, vget_high_u8(vals_even));
                acc_lo = vaddw_u8(acc_lo, vget_low_u8(vals_odd));
                acc_hi = vaddw_u8(acc_hi, vget_high_u8(vals_odd));
            }
            tot0 = vaddw_u16(tot0, vget_low_u16(acc_lo));
            tot1 = vaddw_u16(tot1, vget_high_u16(acc_lo));
            tot2 = vaddw_u16(tot2, vget_low_u16(acc_hi));
            tot3 = vaddw_u16(tot3, vget_high_u16(acc_hi));
        }

        vst1q_f32(out + v, vfmaq_f32(voff, vcvtq_f32_u32(tot0), vscale));
        vst1q_f32(out + v + 4, vfmaq_f32(voff, vcvtq_f32_u32(tot1), vscale));
        vst1q_f32(out + v + 8, vfmaq_f32(voff, vcvtq_f32_u32(tot2), vscale));
        vst1q_f32(out + v + 12, vfmaq_f32(voff, vcvtq_f32_u32(tot3), vscale));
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

void fwht_inplace_neon(float* data, std::uint32_t n) noexcept {
    detail::debug_assert_buffer(data, n);
    for (std::uint32_t h = 1; h < n; h <<= 1) {
        for (std::uint32_t i = 0; i < n; i += h << 1) {
            std::uint32_t j = i;
            for (; j + 4 <= i + h; j += 4) {
                const float32x4_t x = vld1q_f32(data + j);
                const float32x4_t y = vld1q_f32(data + j + h);
                vst1q_f32(data + j, vaddq_f32(x, y));
                vst1q_f32(data + j + h, vsubq_f32(x, y));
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

std::int32_t dot_i8_neon(const std::int8_t* a, const std::int8_t* b, std::size_t n) noexcept {
    if (a == nullptr || b == nullptr || n == 0)
        return 0;
    int32x4_t acc0 = vdupq_n_s32(0);
    int32x4_t acc1 = vdupq_n_s32(0);
    std::size_t i = 0;
#if defined(__ARM_FEATURE_DOTPROD)
    for (; i + 32 <= n; i += 32) {
        acc0 = vdotq_s32(acc0, vld1q_s8(a + i), vld1q_s8(b + i));
        acc1 = vdotq_s32(acc1, vld1q_s8(a + i + 16), vld1q_s8(b + i + 16));
    }
    if (i + 16 <= n) {
        acc0 = vdotq_s32(acc0, vld1q_s8(a + i), vld1q_s8(b + i));
        i += 16;
    }
#else
    for (; i + 16 <= n; i += 16) {
        const int8x16_t va = vld1q_s8(a + i);
        const int8x16_t vb = vld1q_s8(b + i);
        const int16x8_t prod_lo = vmull_s8(vget_low_s8(va), vget_low_s8(vb));
        const int16x8_t prod_hi = vmull_s8(vget_high_s8(va), vget_high_s8(vb));
        acc0 = vpadalq_s16(acc0, prod_lo);
        acc1 = vpadalq_s16(acc1, prod_hi);
    }
    if (i + 8 <= n) {
        const int16x8_t prod = vmull_s8(vld1_s8(a + i), vld1_s8(b + i));
        acc0 = vpadalq_s16(acc0, prod);
        i += 8;
    }
#endif
    std::uint32_t sum = static_cast<std::uint32_t>(vaddvq_s32(vaddq_s32(acc0, acc1)));
    for (; i < n; ++i) {
        const std::int32_t prod = static_cast<std::int32_t>(a[i]) * static_cast<std::int32_t>(b[i]);
        sum += static_cast<std::uint32_t>(prod);
    }
    return static_cast<std::int32_t>(sum);
}

void dot4_i8_neon(const std::int8_t* a, const std::int8_t* b0, const std::int8_t* b1,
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
    int32x4_t acc0 = vdupq_n_s32(0);
    int32x4_t acc1 = vdupq_n_s32(0);
    int32x4_t acc2 = vdupq_n_s32(0);
    int32x4_t acc3 = vdupq_n_s32(0);
    std::size_t i = 0;
#if defined(__ARM_FEATURE_DOTPROD)
    for (; i + 16 <= n; i += 16) {
        const int8x16_t va = vld1q_s8(a + i);
        acc0 = vdotq_s32(acc0, va, vld1q_s8(b0 + i));
        acc1 = vdotq_s32(acc1, va, vld1q_s8(b1 + i));
        acc2 = vdotq_s32(acc2, va, vld1q_s8(b2 + i));
        acc3 = vdotq_s32(acc3, va, vld1q_s8(b3 + i));
    }
#else
    for (; i + 16 <= n; i += 16) {
        const int8x16_t va = vld1q_s8(a + i);
        const int8x8_t va_lo = vget_low_s8(va);
        const int8x8_t va_hi = vget_high_s8(va);
        {
            const int8x16_t vb = vld1q_s8(b0 + i);
            acc0 = vpadalq_s16(acc0, vmull_s8(va_lo, vget_low_s8(vb)));
            acc0 = vpadalq_s16(acc0, vmull_s8(va_hi, vget_high_s8(vb)));
        }
        {
            const int8x16_t vb = vld1q_s8(b1 + i);
            acc1 = vpadalq_s16(acc1, vmull_s8(va_lo, vget_low_s8(vb)));
            acc1 = vpadalq_s16(acc1, vmull_s8(va_hi, vget_high_s8(vb)));
        }
        {
            const int8x16_t vb = vld1q_s8(b2 + i);
            acc2 = vpadalq_s16(acc2, vmull_s8(va_lo, vget_low_s8(vb)));
            acc2 = vpadalq_s16(acc2, vmull_s8(va_hi, vget_high_s8(vb)));
        }
        {
            const int8x16_t vb = vld1q_s8(b3 + i);
            acc3 = vpadalq_s16(acc3, vmull_s8(va_lo, vget_low_s8(vb)));
            acc3 = vpadalq_s16(acc3, vmull_s8(va_hi, vget_high_s8(vb)));
        }
    }
    if (i + 8 <= n) {
        const int8x8_t va = vld1_s8(a + i);
        acc0 = vpadalq_s16(acc0, vmull_s8(va, vld1_s8(b0 + i)));
        acc1 = vpadalq_s16(acc1, vmull_s8(va, vld1_s8(b1 + i)));
        acc2 = vpadalq_s16(acc2, vmull_s8(va, vld1_s8(b2 + i)));
        acc3 = vpadalq_s16(acc3, vmull_s8(va, vld1_s8(b3 + i)));
        i += 8;
    }
#endif
    std::uint32_t s0 = static_cast<std::uint32_t>(vaddvq_s32(acc0));
    std::uint32_t s1 = static_cast<std::uint32_t>(vaddvq_s32(acc1));
    std::uint32_t s2 = static_cast<std::uint32_t>(vaddvq_s32(acc2));
    std::uint32_t s3 = static_cast<std::uint32_t>(vaddvq_s32(acc3));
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

float dot_f32_i8_neon(const float* a, const std::int8_t* b, std::size_t n) noexcept {
    if (a == nullptr || b == nullptr || n == 0)
        return 0.0f;
    float32x4_t acc0 = vdupq_n_f32(0.0f);
    float32x4_t acc1 = vdupq_n_f32(0.0f);
    float32x4_t acc2 = vdupq_n_f32(0.0f);
    float32x4_t acc3 = vdupq_n_f32(0.0f);
    std::size_t i = 0;
    for (; i + 16 <= n; i += 16) {
        const int8x16_t vb = vld1q_s8(b + i);
        const int16x8_t b_lo16 = vmovl_s8(vget_low_s8(vb));
        const int16x8_t b_hi16 = vmovl_s8(vget_high_s8(vb));
        const float32x4_t bf0 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(b_lo16)));
        const float32x4_t bf1 = vcvtq_f32_s32(vmovl_s16(vget_high_s16(b_lo16)));
        const float32x4_t bf2 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(b_hi16)));
        const float32x4_t bf3 = vcvtq_f32_s32(vmovl_s16(vget_high_s16(b_hi16)));
        acc0 = vfmaq_f32(acc0, vld1q_f32(a + i), bf0);
        acc1 = vfmaq_f32(acc1, vld1q_f32(a + i + 4), bf1);
        acc2 = vfmaq_f32(acc2, vld1q_f32(a + i + 8), bf2);
        acc3 = vfmaq_f32(acc3, vld1q_f32(a + i + 12), bf3);
    }
    if (i + 8 <= n) {
        const int16x8_t b16 = vmovl_s8(vld1_s8(b + i));
        const float32x4_t bf0 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(b16)));
        const float32x4_t bf1 = vcvtq_f32_s32(vmovl_s16(vget_high_s16(b16)));
        acc0 = vfmaq_f32(acc0, vld1q_f32(a + i), bf0);
        acc1 = vfmaq_f32(acc1, vld1q_f32(a + i + 4), bf1);
        i += 8;
    }
    float s = vaddvq_f32(vaddq_f32(vaddq_f32(acc0, acc1), vaddq_f32(acc2, acc3)));
    for (; i < n; ++i) {
        s = std::fma(a[i], static_cast<float>(b[i]), s);
    }
    return s;
}

void dot4_f32_i8_neon(const float* q, const std::int8_t* b0, const std::int8_t* b1,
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
    // 2 accumulators per doc (8 regs) + 4 q regs = 12 live regs (fits in caller-saved
    // NEON regs with zero stack spills while saturating 4-wide FMA pipes).
    float32x4_t c00 = vdupq_n_f32(0.0f), c01 = vdupq_n_f32(0.0f);
    float32x4_t c10 = vdupq_n_f32(0.0f), c11 = vdupq_n_f32(0.0f);
    float32x4_t c20 = vdupq_n_f32(0.0f), c21 = vdupq_n_f32(0.0f);
    float32x4_t c30 = vdupq_n_f32(0.0f), c31 = vdupq_n_f32(0.0f);

    std::size_t i = 0;
    for (; i + 16 <= n; i += 16) {
        const float32x4_t q0 = vld1q_f32(q + i);
        const float32x4_t q1 = vld1q_f32(q + i + 4);
        const float32x4_t q2 = vld1q_f32(q + i + 8);
        const float32x4_t q3 = vld1q_f32(q + i + 12);
        {
            const int8x16_t vb = vld1q_s8(b0 + i);
            const int16x8_t lo16 = vmovl_s8(vget_low_s8(vb));
            const int16x8_t hi16 = vmovl_s8(vget_high_s8(vb));
            c00 = vfmaq_f32(c00, q0, vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo16))));
            c01 = vfmaq_f32(c01, q1, vcvtq_f32_s32(vmovl_s16(vget_high_s16(lo16))));
            c00 = vfmaq_f32(c00, q2, vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi16))));
            c01 = vfmaq_f32(c01, q3, vcvtq_f32_s32(vmovl_s16(vget_high_s16(hi16))));
        }
        {
            const int8x16_t vb = vld1q_s8(b1 + i);
            const int16x8_t lo16 = vmovl_s8(vget_low_s8(vb));
            const int16x8_t hi16 = vmovl_s8(vget_high_s8(vb));
            c10 = vfmaq_f32(c10, q0, vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo16))));
            c11 = vfmaq_f32(c11, q1, vcvtq_f32_s32(vmovl_s16(vget_high_s16(lo16))));
            c10 = vfmaq_f32(c10, q2, vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi16))));
            c11 = vfmaq_f32(c11, q3, vcvtq_f32_s32(vmovl_s16(vget_high_s16(hi16))));
        }
        {
            const int8x16_t vb = vld1q_s8(b2 + i);
            const int16x8_t lo16 = vmovl_s8(vget_low_s8(vb));
            const int16x8_t hi16 = vmovl_s8(vget_high_s8(vb));
            c20 = vfmaq_f32(c20, q0, vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo16))));
            c21 = vfmaq_f32(c21, q1, vcvtq_f32_s32(vmovl_s16(vget_high_s16(lo16))));
            c20 = vfmaq_f32(c20, q2, vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi16))));
            c21 = vfmaq_f32(c21, q3, vcvtq_f32_s32(vmovl_s16(vget_high_s16(hi16))));
        }
        {
            const int8x16_t vb = vld1q_s8(b3 + i);
            const int16x8_t lo16 = vmovl_s8(vget_low_s8(vb));
            const int16x8_t hi16 = vmovl_s8(vget_high_s8(vb));
            c30 = vfmaq_f32(c30, q0, vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo16))));
            c31 = vfmaq_f32(c31, q1, vcvtq_f32_s32(vmovl_s16(vget_high_s16(lo16))));
            c30 = vfmaq_f32(c30, q2, vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi16))));
            c31 = vfmaq_f32(c31, q3, vcvtq_f32_s32(vmovl_s16(vget_high_s16(hi16))));
        }
    }
    if (i + 8 <= n) {
        const float32x4_t q0 = vld1q_f32(q + i);
        const float32x4_t q1 = vld1q_f32(q + i + 4);
        {
            const int16x8_t b16 = vmovl_s8(vld1_s8(b0 + i));
            c00 = vfmaq_f32(c00, q0, vcvtq_f32_s32(vmovl_s16(vget_low_s16(b16))));
            c01 = vfmaq_f32(c01, q1, vcvtq_f32_s32(vmovl_s16(vget_high_s16(b16))));
        }
        {
            const int16x8_t b16 = vmovl_s8(vld1_s8(b1 + i));
            c10 = vfmaq_f32(c10, q0, vcvtq_f32_s32(vmovl_s16(vget_low_s16(b16))));
            c11 = vfmaq_f32(c11, q1, vcvtq_f32_s32(vmovl_s16(vget_high_s16(b16))));
        }
        {
            const int16x8_t b16 = vmovl_s8(vld1_s8(b2 + i));
            c20 = vfmaq_f32(c20, q0, vcvtq_f32_s32(vmovl_s16(vget_low_s16(b16))));
            c21 = vfmaq_f32(c21, q1, vcvtq_f32_s32(vmovl_s16(vget_high_s16(b16))));
        }
        {
            const int16x8_t b16 = vmovl_s8(vld1_s8(b3 + i));
            c30 = vfmaq_f32(c30, q0, vcvtq_f32_s32(vmovl_s16(vget_low_s16(b16))));
            c31 = vfmaq_f32(c31, q1, vcvtq_f32_s32(vmovl_s16(vget_high_s16(b16))));
        }
        i += 8;
    }
    float s0 = vaddvq_f32(vaddq_f32(c00, c01));
    float s1 = vaddvq_f32(vaddq_f32(c10, c11));
    float s2 = vaddvq_f32(vaddq_f32(c20, c21));
    float s3 = vaddvq_f32(vaddq_f32(c30, c31));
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
