#include "simeon/geom/sq8.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>

#include "simeon/simd.hpp"

namespace simeon::geom {

namespace {

inline constexpr std::int8_t kReservedCode = static_cast<std::int8_t>(-128);
// Largest IEEE-754 binary32 scale such that 127.0f * kMaxValidScale <= FLT_MAX (1 ULP below
// FLT_MAX / 127.0f, which rounds up and would overflow to +Inf on decode).
inline constexpr float kMaxValidScale = std::bit_cast<float>(0x7c010203u);
static_assert(127.0f * kMaxValidScale <= std::numeric_limits<float>::max(),
              "127.0f * kMaxValidScale must stay finite in binary32");

// Portable deterministic round-half-to-even for |q| <= 128, independent of ambient FE_ROUND.
inline std::int8_t quantize_ties_to_even(float q) noexcept {
    if (!std::isfinite(q))
        return 0;
    if (q >= 127.0f)
        return 127;
    if (q <= -127.0f)
        return -127;
    const float f = std::floor(q);
    const float frac = q - f;
    int n = static_cast<int>(f);
    if (frac > 0.5f) {
        ++n;
    } else if (frac == 0.5f) {
        if ((n & 1) != 0)
            ++n;
    }
    return static_cast<std::int8_t>(std::clamp(n, -127, 127));
}

inline void append_u16_le(std::vector<std::uint8_t>& out, std::uint16_t v) {
    out.push_back(static_cast<std::uint8_t>(v & 0xFFu));
    out.push_back(static_cast<std::uint8_t>((v >> 8) & 0xFFu));
}

inline void append_u32_le(std::vector<std::uint8_t>& out, std::uint32_t v) {
    out.push_back(static_cast<std::uint8_t>(v & 0xFFu));
    out.push_back(static_cast<std::uint8_t>((v >> 8) & 0xFFu));
    out.push_back(static_cast<std::uint8_t>((v >> 16) & 0xFFu));
    out.push_back(static_cast<std::uint8_t>((v >> 24) & 0xFFu));
}

inline std::uint16_t read_u16_le(const std::uint8_t* p) noexcept {
    return static_cast<std::uint16_t>(static_cast<std::uint16_t>(p[0]) |
                                      (static_cast<std::uint16_t>(p[1]) << 8));
}

inline std::uint32_t read_u32_le(const std::uint8_t* p) noexcept {
    return static_cast<std::uint32_t>(p[0]) | (static_cast<std::uint32_t>(p[1]) << 8) |
           (static_cast<std::uint32_t>(p[2]) << 16) | (static_cast<std::uint32_t>(p[3]) << 24);
}

} // namespace

bool SplitBlockSQ8::is_valid_scale(float scale) noexcept {
    const std::uint32_t bits = std::bit_cast<std::uint32_t>(scale);
    if (bits == 0u)
        return true; // canonical +0.0f
    return std::isnormal(scale) && scale > 0.0f && scale <= kMaxValidScale;
}

SplitBlockSQ8::SplitBlockSQ8(SQ8Config cfg) : cfg_(cfg) {
    if (!cfg_.valid())
        throw std::invalid_argument("SplitBlockSQ8: invalid SQ8Config");
    for (std::uint32_t b = cfg_.num_blocks; b < SQ8Config::kMaxBlocks; ++b)
        cfg_.block_dims[b] = 0;
    total_dim_ = cfg_.total_dim();
}

SplitBlockSQ8 SplitBlockSQ8::uniform(std::uint32_t dim) {
    return SplitBlockSQ8(SQ8Config::uniform(dim));
}

SplitBlockSQ8 SplitBlockSQ8::split2(std::uint32_t d1, std::uint32_t d2) {
    return SplitBlockSQ8(SQ8Config::split2(d1, d2));
}

bool SplitBlockSQ8::encode(std::span<const float> vec, std::span<std::int8_t> codes_out,
                           std::span<float> scales_out) const noexcept {
    if (vec.size() != total_dim_ || codes_out.size() != total_dim_ ||
        scales_out.size() != cfg_.num_blocks) {
        return false;
    }
    // Pre-validate all input floats before mutating outputs (non-destructive).
    for (float x : vec) {
        if (!std::isfinite(x))
            return false;
    }

    std::size_t offset = 0;
    for (std::uint32_t b = 0; b < cfg_.num_blocks; ++b) {
        const std::uint32_t bd = cfg_.block_dims[b];
        float absmax = 0.0f;
        for (std::uint32_t i = 0; i < bd; ++i) {
            const float ax = std::fabs(vec[offset + i]);
            if (ax > absmax)
                absmax = ax;
        }
        float scale = absmax / 127.0f;
        if (scale > kMaxValidScale)
            scale = kMaxValidScale;
        if (scale == 0.0f || !is_valid_scale(scale)) {
            scales_out[b] = 0.0f;
            for (std::uint32_t i = 0; i < bd; ++i)
                codes_out[offset + i] = 0;
        } else {
            scales_out[b] = scale;
            for (std::uint32_t i = 0; i < bd; ++i) {
                codes_out[offset + i] = quantize_ties_to_even(vec[offset + i] / scale);
            }
        }
        offset += bd;
    }
    return true;
}

bool SplitBlockSQ8::decode(std::span<const std::int8_t> codes, std::span<const float> scales,
                           std::span<float> out) const noexcept {
    if (codes.size() != total_dim_ || scales.size() != cfg_.num_blocks ||
        out.size() != total_dim_) {
        return false;
    }
    // Pre-validate scales and codes before mutating out.
    for (float s : scales) {
        if (!is_valid_scale(s))
            return false;
    }
    for (std::int8_t c : codes) {
        if (c == kReservedCode)
            return false;
    }

    std::size_t offset = 0;
    for (std::uint32_t b = 0; b < cfg_.num_blocks; ++b) {
        const std::uint32_t bd = cfg_.block_dims[b];
        const float s = scales[b];
        if (s == 0.0f) {
            for (std::uint32_t i = 0; i < bd; ++i)
                out[offset + i] = 0.0f;
        } else {
            for (std::uint32_t i = 0; i < bd; ++i)
                out[offset + i] = static_cast<float>(codes[offset + i]) * s;
        }
        offset += bd;
    }
    return true;
}

float SplitBlockSQ8::dot_asymmetric(std::span<const float> query_f32,
                                    std::span<const std::int8_t> doc_codes,
                                    std::span<const float> doc_scales) const noexcept {
    if (query_f32.size() != total_dim_ || doc_codes.size() != total_dim_ ||
        doc_scales.size() != cfg_.num_blocks) {
        return 0.0f;
    }
    double acc = 0.0;
    std::size_t offset = 0;
    for (std::uint32_t b = 0; b < cfg_.num_blocks; ++b) {
        const std::uint32_t bd = cfg_.block_dims[b];
        const float sb = doc_scales[b];
        if (sb != 0.0f) {
            const float bdot =
                simd::dot_f32_i8(query_f32.data() + offset, doc_codes.data() + offset, bd);
            acc += static_cast<double>(sb) * static_cast<double>(bdot);
        }
        offset += bd;
    }
    return static_cast<float>(acc);
}

bool SplitBlockSQ8::score_batch_asymmetric(std::span<const float> query_f32,
                                           std::span<const std::int8_t> doc_codes,
                                           std::span<const float> doc_scales,
                                           std::span<float> scores_out) const noexcept {
    const std::size_t count = scores_out.size();
    if (query_f32.size() != total_dim_ ||
        doc_codes.size() != count * static_cast<std::size_t>(total_dim_) ||
        doc_scales.size() != count * static_cast<std::size_t>(cfg_.num_blocks)) {
        return false;
    }
    const float* q_ptr = query_f32.data();
    const std::int8_t* codes_ptr = doc_codes.data();
    const float* scales_ptr = doc_scales.data();
    const std::size_t stride = total_dim_;
    const std::size_t nb = cfg_.num_blocks;

    std::size_t d = 0;
    for (; d + 4 <= count; d += 4) {
        double acc[4] = {0.0, 0.0, 0.0, 0.0};
        const std::int8_t* c0 = codes_ptr + d * stride;
        const std::int8_t* c1 = c0 + stride;
        const std::int8_t* c2 = c1 + stride;
        const std::int8_t* c3 = c2 + stride;
        const float* s0 = scales_ptr + d * nb;
        const float* s1 = s0 + nb;
        const float* s2 = s1 + nb;
        const float* s3 = s2 + nb;

        std::size_t offset = 0;
        for (std::uint32_t b = 0; b < cfg_.num_blocks; ++b) {
            const std::uint32_t bd = cfg_.block_dims[b];
            float dots[4];
            simd::dot4_f32_i8(q_ptr + offset, c0 + offset, c1 + offset, c2 + offset, c3 + offset,
                              dots, bd);
            if (s0[b] != 0.0f)
                acc[0] += static_cast<double>(s0[b]) * static_cast<double>(dots[0]);
            if (s1[b] != 0.0f)
                acc[1] += static_cast<double>(s1[b]) * static_cast<double>(dots[1]);
            if (s2[b] != 0.0f)
                acc[2] += static_cast<double>(s2[b]) * static_cast<double>(dots[2]);
            if (s3[b] != 0.0f)
                acc[3] += static_cast<double>(s3[b]) * static_cast<double>(dots[3]);
            offset += bd;
        }
        scores_out[d] = static_cast<float>(acc[0]);
        scores_out[d + 1] = static_cast<float>(acc[1]);
        scores_out[d + 2] = static_cast<float>(acc[2]);
        scores_out[d + 3] = static_cast<float>(acc[3]);
    }
    for (; d < count; ++d) {
        scores_out[d] = dot_asymmetric(query_f32, doc_codes.subspan(d * stride, stride),
                                       doc_scales.subspan(d * nb, nb));
    }
    return true;
}

bool SplitBlockSQ8::score_gather_asymmetric(std::span<const float> query_f32,
                                            std::span<const std::int8_t> doc_codes,
                                            std::span<const float> doc_scales,
                                            std::span<const std::uint32_t> doc_indices,
                                            std::span<float> scores_out) const noexcept {
    if (query_f32.size() != total_dim_ || doc_indices.size() != scores_out.size() ||
        (doc_codes.size() % total_dim_) != 0) {
        return false;
    }
    const std::size_t n_docs = doc_codes.size() / total_dim_;
    if (doc_scales.size() != n_docs * static_cast<std::size_t>(cfg_.num_blocks))
        return false;
    for (std::uint32_t idx : doc_indices) {
        if (idx >= n_docs)
            return false;
    }

    const float* q_ptr = query_f32.data();
    const std::int8_t* codes_ptr = doc_codes.data();
    const float* scales_ptr = doc_scales.data();
    const std::size_t stride = total_dim_;
    const std::size_t nb = cfg_.num_blocks;
    const std::size_t count = doc_indices.size();

    std::size_t i = 0;
    for (; i + 4 <= count; i += 4) {
        const std::size_t id0 = doc_indices[i];
        const std::size_t id1 = doc_indices[i + 1];
        const std::size_t id2 = doc_indices[i + 2];
        const std::size_t id3 = doc_indices[i + 3];
        const std::int8_t* c0 = codes_ptr + id0 * stride;
        const std::int8_t* c1 = codes_ptr + id1 * stride;
        const std::int8_t* c2 = codes_ptr + id2 * stride;
        const std::int8_t* c3 = codes_ptr + id3 * stride;
        const float* s0 = scales_ptr + id0 * nb;
        const float* s1 = scales_ptr + id1 * nb;
        const float* s2 = scales_ptr + id2 * nb;
        const float* s3 = scales_ptr + id3 * nb;

        double acc[4] = {0.0, 0.0, 0.0, 0.0};
        std::size_t offset = 0;
        for (std::uint32_t b = 0; b < cfg_.num_blocks; ++b) {
            const std::uint32_t bd = cfg_.block_dims[b];
            float dots[4];
            simd::dot4_f32_i8(q_ptr + offset, c0 + offset, c1 + offset, c2 + offset, c3 + offset,
                              dots, bd);
            if (s0[b] != 0.0f)
                acc[0] += static_cast<double>(s0[b]) * static_cast<double>(dots[0]);
            if (s1[b] != 0.0f)
                acc[1] += static_cast<double>(s1[b]) * static_cast<double>(dots[1]);
            if (s2[b] != 0.0f)
                acc[2] += static_cast<double>(s2[b]) * static_cast<double>(dots[2]);
            if (s3[b] != 0.0f)
                acc[3] += static_cast<double>(s3[b]) * static_cast<double>(dots[3]);
            offset += bd;
        }
        scores_out[i] = static_cast<float>(acc[0]);
        scores_out[i + 1] = static_cast<float>(acc[1]);
        scores_out[i + 2] = static_cast<float>(acc[2]);
        scores_out[i + 3] = static_cast<float>(acc[3]);
    }
    for (; i < count; ++i) {
        const std::size_t id = doc_indices[i];
        scores_out[i] = dot_asymmetric(query_f32, doc_codes.subspan(id * stride, stride),
                                       doc_scales.subspan(id * nb, nb));
    }
    return true;
}

float SplitBlockSQ8::dot_symmetric(std::span<const std::int8_t> q_codes,
                                   std::span<const float> q_scales,
                                   std::span<const std::int8_t> d_codes,
                                   std::span<const float> d_scales) const noexcept {
    if (q_codes.size() != total_dim_ || q_scales.size() != cfg_.num_blocks ||
        d_codes.size() != total_dim_ || d_scales.size() != cfg_.num_blocks) {
        return 0.0f;
    }
    double acc = 0.0;
    std::size_t offset = 0;
    for (std::uint32_t b = 0; b < cfg_.num_blocks; ++b) {
        const std::uint32_t bd = cfg_.block_dims[b];
        const float sq = q_scales[b];
        const float sd = d_scales[b];
        if (sq != 0.0f && sd != 0.0f) {
            const std::int32_t idot =
                simd::dot_i8(q_codes.data() + offset, d_codes.data() + offset, bd);
            acc += static_cast<double>(sq) * static_cast<double>(sd) * static_cast<double>(idot);
        }
        offset += bd;
    }
    return static_cast<float>(acc);
}

bool SplitBlockSQ8::score_batch_symmetric(std::span<const std::int8_t> query_codes,
                                          std::span<const float> query_scales,
                                          std::span<const std::int8_t> doc_codes,
                                          std::span<const float> doc_scales,
                                          std::span<float> scores_out) const noexcept {
    const std::size_t count = scores_out.size();
    if (query_codes.size() != total_dim_ || query_scales.size() != cfg_.num_blocks ||
        doc_codes.size() != count * static_cast<std::size_t>(total_dim_) ||
        doc_scales.size() != count * static_cast<std::size_t>(cfg_.num_blocks)) {
        return false;
    }
    const std::int8_t* q_ptr = query_codes.data();
    const std::int8_t* codes_ptr = doc_codes.data();
    const float* scales_ptr = doc_scales.data();
    const std::size_t stride = total_dim_;
    const std::size_t nb = cfg_.num_blocks;

    std::size_t d = 0;
    for (; d + 4 <= count; d += 4) {
        double acc[4] = {0.0, 0.0, 0.0, 0.0};
        const std::int8_t* c0 = codes_ptr + d * stride;
        const std::int8_t* c1 = c0 + stride;
        const std::int8_t* c2 = c1 + stride;
        const std::int8_t* c3 = c2 + stride;
        const float* s0 = scales_ptr + d * nb;
        const float* s1 = s0 + nb;
        const float* s2 = s1 + nb;
        const float* s3 = s2 + nb;

        std::size_t offset = 0;
        for (std::uint32_t b = 0; b < cfg_.num_blocks; ++b) {
            const std::uint32_t bd = cfg_.block_dims[b];
            const float sq = query_scales[b];
            if (sq != 0.0f) {
                std::int32_t dots[4];
                simd::dot4_i8(q_ptr + offset, c0 + offset, c1 + offset, c2 + offset, c3 + offset,
                              dots, bd);
                const double dsq = static_cast<double>(sq);
                if (s0[b] != 0.0f)
                    acc[0] += dsq * static_cast<double>(s0[b]) * static_cast<double>(dots[0]);
                if (s1[b] != 0.0f)
                    acc[1] += dsq * static_cast<double>(s1[b]) * static_cast<double>(dots[1]);
                if (s2[b] != 0.0f)
                    acc[2] += dsq * static_cast<double>(s2[b]) * static_cast<double>(dots[2]);
                if (s3[b] != 0.0f)
                    acc[3] += dsq * static_cast<double>(s3[b]) * static_cast<double>(dots[3]);
            }
            offset += bd;
        }
        scores_out[d] = static_cast<float>(acc[0]);
        scores_out[d + 1] = static_cast<float>(acc[1]);
        scores_out[d + 2] = static_cast<float>(acc[2]);
        scores_out[d + 3] = static_cast<float>(acc[3]);
    }
    for (; d < count; ++d) {
        scores_out[d] =
            dot_symmetric(query_codes, query_scales, doc_codes.subspan(d * stride, stride),
                          doc_scales.subspan(d * nb, nb));
    }
    return true;
}

std::vector<std::uint8_t> SplitBlockSQ8::to_bytes(std::span<const std::int8_t> codes,
                                                  std::span<const float> scales) const {
    return to_bytes_batch(codes, scales, 1u);
}

std::vector<std::uint8_t> SplitBlockSQ8::to_bytes_batch(std::span<const std::int8_t> codes,
                                                        std::span<const float> scales,
                                                        std::uint32_t count) const {
    const std::uint64_t expected_codes =
        static_cast<std::uint64_t>(count) * static_cast<std::uint64_t>(total_dim_);
    const std::uint64_t expected_scales =
        static_cast<std::uint64_t>(count) * static_cast<std::uint64_t>(cfg_.num_blocks);
    if (codes.size() != expected_codes || scales.size() != expected_scales)
        throw std::invalid_argument("SplitBlockSQ8::to_bytes_batch: span size mismatch");

    for (float s : scales) {
        if (!is_valid_scale(s))
            throw std::invalid_argument("SplitBlockSQ8::to_bytes_batch: invalid scale");
    }
    for (std::int8_t c : codes) {
        if (c == kReservedCode)
            throw std::invalid_argument("SplitBlockSQ8::to_bytes_batch: reserved -128 code");
    }

    const std::uint64_t total_bytes = kWireHeaderBytes +
                                      static_cast<std::uint64_t>(cfg_.num_blocks) * 4ULL +
                                      expected_scales * 4ULL + expected_codes;
    std::vector<std::uint8_t> out;
    out.reserve(static_cast<std::size_t>(total_bytes));

    // 24-byte canonical LE header.
    out.push_back('S');
    out.push_back('M');
    out.push_back('Q');
    out.push_back('8');
    append_u16_le(out, kWireVersion);
    append_u16_le(out, 0u); // flags
    append_u32_le(out, cfg_.num_blocks);
    append_u32_le(out, total_dim_);
    append_u32_le(out, count);
    append_u32_le(out, 0u); // reserved

    for (std::uint32_t b = 0; b < cfg_.num_blocks; ++b)
        append_u32_le(out, cfg_.block_dims[b]);

    for (float s : scales)
        append_u32_le(out, std::bit_cast<std::uint32_t>(s));

    if (!codes.empty()) {
        const std::size_t pos = out.size();
        out.resize(pos + codes.size());
        std::memcpy(out.data() + pos, codes.data(), codes.size());
    }
    return out;
}

SQ8Encoded SplitBlockSQ8::from_bytes(std::span<const std::uint8_t> bytes) {
    if (bytes.size() < kWireHeaderBytes)
        throw std::invalid_argument("SplitBlockSQ8::from_bytes: truncated header");

    const std::uint8_t* p = bytes.data();
    if (p[0] != 'S' || p[1] != 'M' || p[2] != 'Q' || p[3] != '8')
        throw std::invalid_argument("SplitBlockSQ8::from_bytes: bad magic");

    const std::uint16_t version = read_u16_le(p + 4);
    const std::uint16_t flags = read_u16_le(p + 6);
    if (version != kWireVersion || flags != 0u)
        throw std::invalid_argument("SplitBlockSQ8::from_bytes: unsupported version or flags");

    const std::uint32_t num_blocks = read_u32_le(p + 8);
    const std::uint32_t total_dim = read_u32_le(p + 12);
    const std::uint32_t count = read_u32_le(p + 16);
    const std::uint32_t reserved = read_u32_le(p + 20);
    if (reserved != 0u)
        throw std::invalid_argument("SplitBlockSQ8::from_bytes: non-zero reserved field");
    if (num_blocks == 0 || num_blocks > SQ8Config::kMaxBlocks)
        throw std::invalid_argument("SplitBlockSQ8::from_bytes: invalid num_blocks");

    const std::size_t dims_bytes = static_cast<std::size_t>(num_blocks) * 4u;
    if (bytes.size() - kWireHeaderBytes < dims_bytes)
        throw std::invalid_argument("SplitBlockSQ8::from_bytes: truncated block_dims");

    SQ8Config cfg{};
    cfg.num_blocks = num_blocks;
    std::uint64_t dim_sum = 0;
    for (std::uint32_t b = 0; b < num_blocks; ++b) {
        const std::uint32_t bd =
            read_u32_le(p + kWireHeaderBytes + static_cast<std::size_t>(b) * 4u);
        if (bd == 0)
            throw std::invalid_argument("SplitBlockSQ8::from_bytes: zero block_dim");
        dim_sum += static_cast<std::uint64_t>(bd);
        if (dim_sum > SQ8Config::kMaxTotalDim)
            throw std::invalid_argument("SplitBlockSQ8::from_bytes: total_dim exceeds limit");
        cfg.block_dims[b] = bd;
    }
    if (dim_sum != static_cast<std::uint64_t>(total_dim))
        throw std::invalid_argument("SplitBlockSQ8::from_bytes: total_dim mismatch");

    // Overflow-checked exact payload length validation BEFORE any allocation.
    const std::size_t prefix_bytes = kWireHeaderBytes + dims_bytes;
    const std::size_t remaining = bytes.size() - prefix_bytes;
    const std::uint64_t num_scales =
        static_cast<std::uint64_t>(count) * static_cast<std::uint64_t>(num_blocks);
    const std::uint64_t scales_bytes = num_scales * 4ULL;
    const std::uint64_t codes_bytes =
        static_cast<std::uint64_t>(count) * static_cast<std::uint64_t>(total_dim);
    if (scales_bytes > remaining || codes_bytes > remaining - scales_bytes ||
        scales_bytes + codes_bytes != remaining) {
        throw std::invalid_argument("SplitBlockSQ8::from_bytes: payload length mismatch");
    }

    // Validate scales and code bytes before allocating output vectors.
    const std::uint8_t* scale_ptr = p + prefix_bytes;
    for (std::uint64_t i = 0; i < num_scales; ++i) {
        const float s = std::bit_cast<float>(read_u32_le(scale_ptr + i * 4u));
        if (!is_valid_scale(s))
            throw std::invalid_argument("SplitBlockSQ8::from_bytes: invalid scale");
    }
    const std::uint8_t* code_ptr = scale_ptr + scales_bytes;
    for (std::uint64_t i = 0; i < codes_bytes; ++i) {
        if (code_ptr[i] == 0x80u)
            throw std::invalid_argument("SplitBlockSQ8::from_bytes: reserved -128 code");
    }

    SQ8Encoded res{};
    res.config = cfg;
    res.count = count;
    res.scales.resize(static_cast<std::size_t>(num_scales));
    for (std::uint64_t i = 0; i < num_scales; ++i) {
        res.scales[static_cast<std::size_t>(i)] =
            std::bit_cast<float>(read_u32_le(scale_ptr + i * 4u));
    }
    res.codes.resize(static_cast<std::size_t>(codes_bytes));
    if (codes_bytes > 0)
        std::memcpy(res.codes.data(), code_ptr, static_cast<std::size_t>(codes_bytes));
    return res;
}

} // namespace simeon::geom
