#include "simeon/projection.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <stdexcept>
#include <utility>
#include <vector>

#include "simeon/hasher.hpp"
#include "simeon/simd.hpp"

#if defined(__AVX2__)
#include <immintrin.h>
#elif defined(SIMEON_HAS_NEON)
#include <arm_neon.h>
#endif
namespace simeon {

namespace {

// Achlioptas (2003): entries in {-1, 0, +1} with probabilities {1/6, 2/3, 1/6}.
// Scaled by sqrt(3) so that JL distance preservation in expectation holds.
float achlioptas_entry(std::uint32_t row, std::uint32_t col, std::uint64_t seed) noexcept {
    const std::uint64_t key = (static_cast<std::uint64_t>(row) << 32) ^ col;
    const std::uint64_t h = splitmix64_mix(key ^ seed);
    // 0..2^64-1 mapped to {−1 (p=1/6), 0 (p=2/3), +1 (p=1/6)}.
    constexpr std::uint64_t LOW = 0x2AAAAAAAAAAAAAABULL;  // ~(2^64 / 6)
    constexpr std::uint64_t HIGH = 0xD555555555555555ULL; // ~(5 * 2^64 / 6)
    static const float scale = std::sqrt(3.0f);
    if (h < LOW)
        return -scale;
    if (h >= HIGH)
        return +scale;
    return 0.0f;
}

// Dense Gaussian via Box–Muller on two splitmix64 streams. Deterministic per (row, col, seed).
float gaussian_entry(std::uint32_t row, std::uint32_t col, std::uint64_t seed) noexcept {
    const std::uint64_t key = (static_cast<std::uint64_t>(row) << 32) ^ col;
    const std::uint64_t h0 = splitmix64_mix(key ^ seed);
    const std::uint64_t h1 = splitmix64_mix(h0 ^ 0x9E3779B97F4A7C15ULL);
    const float u0 = (static_cast<float>((h0 >> 11) | 1ULL) / static_cast<float>(1ULL << 53));
    const float u1 = (static_cast<float>((h1 >> 11) | 1ULL) / static_cast<float>(1ULL << 53));
    const float r = std::sqrt(-2.0f * std::log(u0));
    const float theta = 6.2831853071795864769f * u1;
    return r * std::cos(theta);
}

// In-place iterative Walsh-Hadamard transform. n must be a power of 2.
// Unnormalized: applying twice multiplies by n. Caller scales as needed.
void fwht_inplace(float* data, std::uint32_t n) noexcept {
#if !defined(__AVX2__) && defined(SIMEON_HAS_AVX2)
    if (active_simd_tier() == SimdTier::Avx2) {
        simd::fwht_inplace_avx2(data, n);
        return;
    }
#endif
    for (std::uint32_t h = 1; h < n; h <<= 1) {
        for (std::uint32_t i = 0; i < n; i += h << 1) {
            std::uint32_t j = i;
#if defined(__AVX2__)
            for (; j + 8 <= i + h; j += 8) {
                const __m256 x = _mm256_loadu_ps(data + j);
                const __m256 y = _mm256_loadu_ps(data + j + h);
                _mm256_storeu_ps(data + j, _mm256_add_ps(x, y));
                _mm256_storeu_ps(data + j + h, _mm256_sub_ps(x, y));
            }
#elif defined(SIMEON_HAS_NEON)
            for (; j + 4 <= i + h; j += 4) {
                const float32x4_t x = vld1q_f32(data + j);
                const float32x4_t y = vld1q_f32(data + j + h);
                vst1q_f32(data + j, vaddq_f32(x, y));
                vst1q_f32(data + j + h, vsubq_f32(x, y));
            }
#endif
            for (; j < i + h; ++j) {
                const float x = data[j];
                const float y = data[j + h];
                data[j] = x + y;
                data[j + h] = x - y;
            }
        }
    }
}

std::uint32_t next_pow2(std::uint32_t n) noexcept {
    if (n <= 1)
        return 1;
    if (n > (1u << 31))
        return 0; // overflow sentinel
    std::uint32_t p = 1;
    while (p < n)
        p <<= 1;
    return p;
}

// Walsh-Hadamard matrix entry: H[i, j] = (-1)^popcount(i & j). Rows of H are
// orthogonal with squared norm = pad_n; H/sqrt(pad_n) is orthonormal.
int hadamard_sign(std::uint32_t i, std::uint32_t j) noexcept {
    return (std::popcount(i & j) & 1) ? -1 : +1;
}

// Very sparse (Li 2006): entries scaled by sqrt(s), nonzero with probability 1/s.
float very_sparse_entry(std::uint32_t row, std::uint32_t col, std::uint64_t seed,
                        std::uint32_t sketch_dim) noexcept {
    if (sketch_dim == 0)
        return 0.0f;
    const float s = std::max(1.0f, std::sqrt(static_cast<float>(sketch_dim)));
    const std::uint64_t key = (static_cast<std::uint64_t>(row) << 32) ^ col;
    const std::uint64_t h = splitmix64_mix(key ^ seed ^ 0xABCDEF0123456789ULL);
    const float u = static_cast<float>(h >> 11) / static_cast<float>(1ULL << 53);
    const float p_nonzero = 1.0f / s;
    if (u < p_nonzero * 0.5f)
        return -std::sqrt(s);
    if (u < p_nonzero)
        return +std::sqrt(s);
    return 0.0f;
}

} // namespace

Projection::Projection(std::uint32_t sketch_dim, std::uint32_t output_dim, ProjectionMode mode,
                       std::uint64_t seed, float sparse_jl_eps)
    : sketch_dim_(sketch_dim), output_dim_(output_dim), mode_(mode), seed_(seed) {
    if (mode != ProjectionMode::None && output_dim == 0) {
        throw std::invalid_argument("simeon::Projection: output_dim must be > 0 when mode != None");
    }
    if (mode_ == ProjectionMode::SparseJL && !(sparse_jl_eps > 0.0f && sparse_jl_eps <= 1.0f)) {
        throw std::invalid_argument("simeon::Projection: sparse_jl_eps must be in (0, 1]");
    }
    if (mode_ == ProjectionMode::None)
        return;

    inv_scale_ = 1.0f / std::sqrt(static_cast<float>(output_dim_));
    achlioptas_scale_ = std::sqrt(3.0f) * inv_scale_;

    // SparseJL (Kane–Nelson 2010): per input column, pick s distinct output
    // rows. Assign ±1/sqrt(s) at each picked entry. With s = ceil(eps * k),
    // E[||Px||^2] = ||x||^2 (unbiased) and the JL-style distortion bound
    // tightens as eps shrinks at the cost of more per-row work.
    std::uint32_t s_jl = 0;
    float sparse_jl_value = 0.0f;
    if (mode_ == ProjectionMode::SparseJL) {
        const float raw = std::ceil(sparse_jl_eps * static_cast<float>(output_dim_));
        s_jl = std::max<std::uint32_t>(1u, static_cast<std::uint32_t>(raw));
        s_jl = std::min(s_jl, output_dim_);
        sparse_jl_value = 1.0f / std::sqrt(static_cast<float>(s_jl));
    }

    // Still materialize the dense view so Projection::entry(row, col) works
    // for tests and callers that probe the matrix. For sparse modes the hot
    // path in apply() uses the specialized per-mode cache; dense_ is only
    // kept for DenseGaussian (required) and None (identity). Other modes
    // compute entry() on demand to save ~100 MB of redundant storage.
    if (mode_ == ProjectionMode::DenseGaussian) {
        dense_.assign(static_cast<std::size_t>(output_dim_) * sketch_dim_, 0.0f);
    }
    if (mode_ == ProjectionMode::AchlioptasSparse) {
        achlioptas_col_begin_.assign(static_cast<std::size_t>(sketch_dim_) + 1, 0);
        achlioptas_col_neg_.assign(sketch_dim_, 0);
        achlioptas_rows_.reserve(static_cast<std::size_t>(sketch_dim_) * output_dim_ / 3 + 64);
        std::vector<std::uint32_t> neg_rows;
        for (std::uint32_t col = 0; col < sketch_dim_; ++col) {
            achlioptas_col_begin_[col] = static_cast<std::uint32_t>(achlioptas_rows_.size());
            neg_rows.clear();
            for (std::uint32_t row = 0; row < output_dim_; ++row) {
                const float w = achlioptas_entry(row, col, seed_);
                if (w > 0.0f)
                    achlioptas_rows_.push_back(row);
                else if (w < 0.0f)
                    neg_rows.push_back(row);
            }
            achlioptas_col_neg_[col] = static_cast<std::uint32_t>(achlioptas_rows_.size());
            achlioptas_rows_.insert(achlioptas_rows_.end(), neg_rows.begin(), neg_rows.end());
        }
        achlioptas_col_begin_[sketch_dim_] = static_cast<std::uint32_t>(achlioptas_rows_.size());
        // Row-major view of the same entries (columns ascending per row): count, then fill.
        std::vector<std::uint32_t> pos_count(output_dim_, 0);
        std::vector<std::uint32_t> neg_count(output_dim_, 0);
        for (std::uint32_t col = 0; col < sketch_dim_; ++col) {
            for (std::uint32_t i = achlioptas_col_begin_[col]; i < achlioptas_col_neg_[col]; ++i)
                ++pos_count[achlioptas_rows_[i]];
            for (std::uint32_t i = achlioptas_col_neg_[col]; i < achlioptas_col_begin_[col + 1];
                 ++i)
                ++neg_count[achlioptas_rows_[i]];
        }
        achlioptas_row_begin_.assign(static_cast<std::size_t>(output_dim_) + 1, 0);
        achlioptas_row_neg_.assign(output_dim_, 0);
        std::vector<std::uint32_t> pos_fill(output_dim_);
        std::vector<std::uint32_t> neg_fill(output_dim_);
        std::uint32_t offset = 0;
        for (std::uint32_t row = 0; row < output_dim_; ++row) {
            achlioptas_row_begin_[row] = offset;
            pos_fill[row] = offset;
            offset += pos_count[row];
            achlioptas_row_neg_[row] = offset;
            neg_fill[row] = offset;
            offset += neg_count[row];
        }
        achlioptas_row_begin_[output_dim_] = offset;
        achlioptas_cols_.resize(offset);
        for (std::uint32_t col = 0; col < sketch_dim_; ++col) {
            for (std::uint32_t i = achlioptas_col_begin_[col]; i < achlioptas_col_neg_[col]; ++i)
                achlioptas_cols_[pos_fill[achlioptas_rows_[i]]++] = col;
            for (std::uint32_t i = achlioptas_col_neg_[col]; i < achlioptas_col_begin_[col + 1];
                 ++i)
                achlioptas_cols_[neg_fill[achlioptas_rows_[i]]++] = col;
        }
        return;
    }
    if (mode_ == ProjectionMode::VerySparse)
        sparse_.resize(output_dim_);
    if (mode_ == ProjectionMode::SparseJL)
        sparse_.resize(output_dim_);

    if (mode_ == ProjectionMode::Fwht) {
        // SRHT-style FJLT: zero-pad sketch to next power of 2, multiply by
        // ±1 sign diagonal D, apply Walsh-Hadamard, then subsample
        // output_dim distinct rows. Scale absorbs the orthonormal H factor
        // (1/sqrt(pad_n)) and the subsample correction (sqrt(pad_n/k)) into
        // a single 1/sqrt(output_dim) per output entry.
        pad_n_ = next_pow2(sketch_dim_);
        if (pad_n_ == 0) {
            throw std::invalid_argument("simeon::Projection: Fwht sketch_dim exceeds 2^31");
        }
        fwht_scale_ = 1.0f / std::sqrt(static_cast<float>(output_dim_));

        signs_.resize(pad_n_);
        std::uint64_t rng = splitmix64_mix(seed_ ^ 0x9E3779B97F4A7C15ULL);
        for (std::uint32_t i = 0; i < pad_n_; ++i) {
            rng = splitmix64_mix(rng + i);
            signs_[i] = (rng & 1ULL) ? -1.0f : +1.0f;
        }

        // Sample output_dim_ distinct row indices from [0, pad_n_) by
        // partial Fisher-Yates over a scratch index array. Same pattern
        // as the SparseJL column-row picker above.
        if (output_dim_ > pad_n_) {
            throw std::invalid_argument(
                "simeon::Projection: Fwht requires output_dim <= next_pow2(sketch_dim)");
        }
        std::vector<std::uint32_t> idx(pad_n_);
        for (std::uint32_t i = 0; i < pad_n_; ++i)
            idx[i] = i;
        std::uint64_t srng = splitmix64_mix(seed_ ^ 0xBF58476D1CE4E5B9ULL);
        for (std::uint32_t i = 0; i < output_dim_; ++i) {
            srng = splitmix64_mix(srng + i);
            const std::uint32_t pick =
                i + static_cast<std::uint32_t>(srng % static_cast<std::uint64_t>(pad_n_ - i));
            std::swap(idx[i], idx[pick]);
        }
        sample_.assign(idx.begin(), idx.begin() + output_dim_);
        return;
    }

    if (mode_ == ProjectionMode::SparseJL) {
        // Per input column pick s distinct output rows via partial
        // Fisher-Yates over a row-index scratch. For each picked (col, row)
        // pair, append (col, ±1/sqrt(s)) to that row's sparse entry list.
        // The apply path then gathers per row exactly the same way as
        // VerySparse; per-row count varies but mean is s * sketch_dim /
        // output_dim, so total nonzeros ≈ s * sketch_dim.
        std::vector<std::uint32_t> idx(output_dim_);
        for (std::uint32_t col = 0; col < sketch_dim_; ++col) {
            for (std::uint32_t i = 0; i < output_dim_; ++i)
                idx[i] = i;
            const std::uint64_t col_seed =
                splitmix64_mix(seed_ ^ (static_cast<std::uint64_t>(col) * 0x9E3779B97F4A7C15ULL));
            std::uint64_t rng = col_seed;
            for (std::uint32_t i = 0; i < s_jl; ++i) {
                rng = splitmix64_mix(rng + i);
                const std::uint32_t pick =
                    i +
                    static_cast<std::uint32_t>(rng % static_cast<std::uint64_t>(output_dim_ - i));
                std::swap(idx[i], idx[pick]);
            }
            for (std::uint32_t i = 0; i < s_jl; ++i) {
                const std::uint32_t row = idx[i];
                const std::uint64_t sign_h = splitmix64_mix(
                    col_seed ^ (static_cast<std::uint64_t>(row) * 0xBF58476D1CE4E5B9ULL));
                const float w = (sign_h & 1ULL) ? -sparse_jl_value : +sparse_jl_value;
                sparse_[row].cols.push_back(col);
                sparse_[row].weights.push_back(w);
            }
        }
        // Sort each row's gather by column index for sequential sketch
        // access during apply().
        for (std::uint32_t row = 0; row < output_dim_; ++row) {
            auto& cols = sparse_[row].cols;
            auto& ws = sparse_[row].weights;
            std::vector<std::pair<std::uint32_t, float>> tmp(cols.size());
            for (std::size_t i = 0; i < cols.size(); ++i)
                tmp[i] = {cols[i], ws[i]};
            std::sort(tmp.begin(), tmp.end(),
                      [](const auto& a, const auto& b) { return a.first < b.first; });
            for (std::size_t i = 0; i < cols.size(); ++i) {
                cols[i] = tmp[i].first;
                ws[i] = tmp[i].second;
            }
        }
        return;
    }

    for (std::uint32_t row = 0; row < output_dim_; ++row) {
        float* row_ptr = (mode_ == ProjectionMode::DenseGaussian)
                             ? dense_.data() + static_cast<std::size_t>(row) * sketch_dim_
                             : nullptr;
        for (std::uint32_t col = 0; col < sketch_dim_; ++col) {
            float w = 0.0f;
            switch (mode_) {
                case ProjectionMode::DenseGaussian:
                    w = gaussian_entry(row, col, seed_);
                    break;
                case ProjectionMode::VerySparse:
                    w = very_sparse_entry(row, col, seed_, sketch_dim_);
                    if (w != 0.0f) {
                        sparse_[row].cols.push_back(col);
                        sparse_[row].weights.push_back(w);
                    }
                    break;
                default:
                    w = 0.0f;
            }
            if (row_ptr)
                row_ptr[col] = w;
        }
    }
}

Projection::~Projection() = default;

float Projection::entry(std::uint32_t row, std::uint32_t col) const {
    if (mode_ == ProjectionMode::None)
        return (row == col) ? 1.0f : 0.0f;
    if (row >= output_dim_ || col >= sketch_dim_)
        return 0.0f;
    if (mode_ == ProjectionMode::DenseGaussian) {
        return dense_[static_cast<std::size_t>(row) * sketch_dim_ + col];
    }
    if (mode_ == ProjectionMode::AchlioptasSparse) {
        return achlioptas_entry(row, col, seed_);
    }
    if (mode_ == ProjectionMode::VerySparse) {
        return very_sparse_entry(row, col, seed_, sketch_dim_);
    }
    if (mode_ == ProjectionMode::Fwht) {
        return signs_[col] * static_cast<float>(hadamard_sign(sample_[row], col)) * fwht_scale_;
    }
    if (mode_ == ProjectionMode::SparseJL) {
        for (std::size_t i = 0; i < sparse_[row].cols.size(); ++i) {
            if (sparse_[row].cols[i] == col)
                return sparse_[row].weights[i];
        }
        return 0.0f;
    }
    return 0.0f;
}

void Projection::apply(const std::int32_t* sketch, float* out) const {
    if (sketch == nullptr)
        throw std::invalid_argument("Projection::apply: input must not be null");
    if (out == nullptr)
        throw std::invalid_argument("Projection::apply: output must not be null");
    applyUnchecked(std::span<const std::int32_t>(sketch, sketch_dim_),
                   std::span<float>(out, output_dim_));
}

void Projection::apply(std::span<const std::int32_t> sketch, std::span<float> out) const {
    if (sketch.size() != sketch_dim_) {
        throw std::invalid_argument("Projection::apply: sketch span size must equal sketch_dim");
    }
    if (out.size() != output_dim_) {
        throw std::invalid_argument("Projection::apply: output span size must equal output_dim");
    }
    applyUnchecked(sketch, out);
}

void Projection::applyUnchecked(std::span<const std::int32_t> sketch, std::span<float> out) const {
    if (mode_ == ProjectionMode::None) {
        for (std::uint32_t i = 0; i < sketch_dim_; ++i) {
            out[i] = static_cast<float>(sketch[i]);
        }
        return;
    }

    // Achlioptas: weights are {-sqrt(3), 0, +sqrt(3)}; outputs are exact int64
    // (sum_pos - sum_neg) scaled once, so both traversals below are
    // bit-identical. Short texts fill a few hundred of the sketch_dim buckets:
    // scatter only those through the column-major CSR. Dense sketches (long
    // texts) gather per row instead, which avoids read-modify-write traffic.
    if (mode_ == ProjectionMode::AchlioptasSparse) {
        std::uint32_t nonzero = 0;
        for (std::uint32_t col = 0; col < sketch_dim_; ++col)
            nonzero += sketch[col] != 0 ? 1u : 0u;
        if (nonzero * 2 >= sketch_dim_) {
            const std::uint32_t* cols = achlioptas_cols_.data();
            for (std::uint32_t row = 0; row < output_dim_; ++row) {
                const std::uint32_t begin = achlioptas_row_begin_[row];
                const std::uint32_t neg_begin = achlioptas_row_neg_[row];
                const std::uint32_t end = achlioptas_row_begin_[row + 1];
                std::int64_t pos = 0;
                std::int64_t neg = 0;
                for (std::uint32_t i = begin; i < neg_begin; ++i)
                    pos += sketch[cols[i]];
                for (std::uint32_t i = neg_begin; i < end; ++i)
                    neg += sketch[cols[i]];
                out[row] = static_cast<float>(pos - neg) * achlioptas_scale_;
            }
            return;
        }
        thread_local std::vector<std::int64_t> acc;
        acc.assign(output_dim_, 0);
        const std::uint32_t* rows = achlioptas_rows_.data();
        for (std::uint32_t col = 0; col < sketch_dim_; ++col) {
            const std::int64_t v = sketch[col];
            if (v == 0)
                continue;
            const std::uint32_t begin = achlioptas_col_begin_[col];
            const std::uint32_t neg = achlioptas_col_neg_[col];
            const std::uint32_t end = achlioptas_col_begin_[col + 1];
            for (std::uint32_t i = begin; i < neg; ++i)
                acc[rows[i]] += v;
            for (std::uint32_t i = neg; i < end; ++i)
                acc[rows[i]] -= v;
        }
        for (std::uint32_t row = 0; row < output_dim_; ++row)
            out[row] = static_cast<float>(acc[row]) * achlioptas_scale_;
        return;
    }

    if (mode_ == ProjectionMode::VerySparse) {
        for (std::uint32_t row = 0; row < output_dim_; ++row) {
            const auto& sr = sparse_[row];
            float acc = 0.0f;
            const auto* cols = sr.cols.data();
            const auto* ws = sr.weights.data();
            const std::size_t n = sr.cols.size();
            for (std::size_t i = 0; i < n; ++i) {
                acc += ws[i] * static_cast<float>(sketch[cols[i]]);
            }
            out[row] = acc * inv_scale_;
        }
        return;
    }

    if (mode_ == ProjectionMode::Fwht) {
        // Apply: zero-pad sketch into pad_n_ float buffer, multiply by D,
        // run in-place FWHT, gather sample_[] entries with fwht_scale_.
        // Total work: O(pad_n_ log pad_n_) for the FWHT + O(output_dim_)
        // for the gather — independent of output_dim_ in the inner loop.
        thread_local std::vector<float> buf;
        buf.assign(pad_n_, 0.0f);
        for (std::uint32_t i = 0; i < sketch_dim_; ++i) {
            buf[i] = static_cast<float>(sketch[i]) * signs_[i];
        }
        fwht_inplace(buf.data(), pad_n_);
        for (std::uint32_t r = 0; r < output_dim_; ++r) {
            out[r] = buf[sample_[r]] * fwht_scale_;
        }
        return;
    }

    if (mode_ == ProjectionMode::SparseJL) {
        // Same gather pattern as VerySparse but the per-row weights are
        // ±1/sqrt(s) and there is no global inv_scale: the scale is
        // already baked into the row weights so the JL distortion bound
        // is k-independent of output_dim. Apply step is therefore one
        // gather + s FMAs per row, total work O(output_dim * s).
        for (std::uint32_t row = 0; row < output_dim_; ++row) {
            const auto& sr = sparse_[row];
            float acc = 0.0f;
            const auto* cols = sr.cols.data();
            const auto* ws = sr.weights.data();
            const std::size_t n = sr.cols.size();
            for (std::size_t i = 0; i < n; ++i) {
                acc += ws[i] * static_cast<float>(sketch[cols[i]]);
            }
            out[row] = acc;
        }
        return;
    }

    // Dense Gaussian: convert sketch once, then process 4 output rows per
    // sketch_f sweep so each `sf[col]` load amortizes over 4 FMAs. This
    // reuses the input across rows and turns the per-doc work into a small
    // GEMM-like shape (1xK * Kx4) that saturates NEON's FMA throughput.
    thread_local std::vector<float> sketch_f;
    sketch_f.resize(sketch_dim_);
    for (std::uint32_t i = 0; i < sketch_dim_; ++i) {
        sketch_f[i] = static_cast<float>(sketch[i]);
    }
    const float* sf = sketch_f.data();
    const std::uint32_t sd = sketch_dim_;
    std::uint32_t row = 0;
#if defined(SIMEON_HAS_NEON)
    for (; row + 4 <= output_dim_; row += 4) {
        const float* r0p = dense_.data() + static_cast<std::size_t>(row + 0) * sd;
        const float* r1p = dense_.data() + static_cast<std::size_t>(row + 1) * sd;
        const float* r2p = dense_.data() + static_cast<std::size_t>(row + 2) * sd;
        const float* r3p = dense_.data() + static_cast<std::size_t>(row + 3) * sd;
        float32x4_t a0 = vdupq_n_f32(0.0f);
        float32x4_t a1 = vdupq_n_f32(0.0f);
        float32x4_t a2 = vdupq_n_f32(0.0f);
        float32x4_t a3 = vdupq_n_f32(0.0f);
        std::uint32_t col = 0;
        for (; col + 8 <= sd; col += 8) {
            float32x4_t s0 = vld1q_f32(sf + col);
            float32x4_t s1 = vld1q_f32(sf + col + 4);
            a0 = vfmaq_f32(a0, vld1q_f32(r0p + col), s0);
            a0 = vfmaq_f32(a0, vld1q_f32(r0p + col + 4), s1);
            a1 = vfmaq_f32(a1, vld1q_f32(r1p + col), s0);
            a1 = vfmaq_f32(a1, vld1q_f32(r1p + col + 4), s1);
            a2 = vfmaq_f32(a2, vld1q_f32(r2p + col), s0);
            a2 = vfmaq_f32(a2, vld1q_f32(r2p + col + 4), s1);
            a3 = vfmaq_f32(a3, vld1q_f32(r3p + col), s0);
            a3 = vfmaq_f32(a3, vld1q_f32(r3p + col + 4), s1);
        }
        float s0 = vaddvq_f32(a0);
        float s1 = vaddvq_f32(a1);
        float s2 = vaddvq_f32(a2);
        float s3 = vaddvq_f32(a3);
        for (; col < sd; ++col) {
            s0 += r0p[col] * sf[col];
            s1 += r1p[col] * sf[col];
            s2 += r2p[col] * sf[col];
            s3 += r3p[col] * sf[col];
        }
        out[row + 0] = s0 * inv_scale_;
        out[row + 1] = s1 * inv_scale_;
        out[row + 2] = s2 * inv_scale_;
        out[row + 3] = s3 * inv_scale_;
    }
#else
    // Same 1xK * Kx4 blocking via the shipped dot4 kernel: the sketch loads
    // amortize over 4 rows and each output stays bit-identical to the
    // per-row simd::dot it replaces (dot4's contract).
    for (; row + 4 <= output_dim_; row += 4) {
        const float* r0p = dense_.data() + static_cast<std::size_t>(row + 0) * sd;
        const float* r1p = dense_.data() + static_cast<std::size_t>(row + 1) * sd;
        const float* r2p = dense_.data() + static_cast<std::size_t>(row + 2) * sd;
        const float* r3p = dense_.data() + static_cast<std::size_t>(row + 3) * sd;
        float o4[4];
        simd::dot4(sf, r0p, r1p, r2p, r3p, o4, sd);
        out[row + 0] = o4[0] * inv_scale_;
        out[row + 1] = o4[1] * inv_scale_;
        out[row + 2] = o4[2] * inv_scale_;
        out[row + 3] = o4[3] * inv_scale_;
    }
#endif
    for (; row < output_dim_; ++row) {
        const float* row_ptr = dense_.data() + static_cast<std::size_t>(row) * sd;
#if defined(SIMEON_HAS_NEON)
        float acc = 0.0f;
        std::uint32_t col = 0;
        float32x4_t a0 = vdupq_n_f32(0.0f);
        float32x4_t a1 = vdupq_n_f32(0.0f);
        for (; col + 8 <= sd; col += 8) {
            a0 = vfmaq_f32(a0, vld1q_f32(row_ptr + col), vld1q_f32(sf + col));
            a1 = vfmaq_f32(a1, vld1q_f32(row_ptr + col + 4), vld1q_f32(sf + col + 4));
        }
        acc = vaddvq_f32(vaddq_f32(a0, a1));
        for (; col < sd; ++col)
            acc += row_ptr[col] * sf[col];
#else
        const float acc = simd::dot(row_ptr, sf, sd);
#endif
        out[row] = acc * inv_scale_;
    }
}

} // namespace simeon
