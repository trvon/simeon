#include "simeon/geom/calibration.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <vector>

#include "simeon/simd.hpp"

namespace simeon::geom {

namespace {

inline std::uint64_t splitmix64(std::uint64_t& state) noexcept {
    std::uint64_t z = (state += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

inline double gauss_double(std::uint64_t& state) noexcept {
    const std::uint64_t a = (splitmix64(state) >> 11) | 1ULL;
    const std::uint64_t b = splitmix64(state) >> 11;
    const double u0 = static_cast<double>(a) / static_cast<double>(1ULL << 53);
    const double u1 = static_cast<double>(b) / static_cast<double>(1ULL << 53);
    const double r = std::sqrt(-2.0 * std::log(u0));
    return r * std::cos(6.2831853071795864769 * u1);
}

// Orthonormalizes `k` columns of `Q` (stored row-major [rows x k]) via
// Modified Gram-Schmidt with one re-orthogonalization pass. Returns rank.
std::uint32_t orthonormalize_cols(std::vector<double>& Q, std::size_t rows, std::uint32_t k) {
    std::uint32_t rank = 0;
    for (std::uint32_t c = 0; c < k; ++c) {
        for (int pass = 0; pass < 2; ++pass) {
            for (std::uint32_t prev = 0; prev < rank; ++prev) {
                double dot = 0.0;
                for (std::size_t r = 0; r < rows; ++r)
                    dot += Q[r * k + prev] * Q[r * k + c];
                for (std::size_t r = 0; r < rows; ++r)
                    Q[r * k + c] -= dot * Q[r * k + prev];
            }
        }
        double norm_sq = 0.0;
        for (std::size_t r = 0; r < rows; ++r)
            norm_sq += Q[r * k + c] * Q[r * k + c];
        const double norm = std::sqrt(norm_sq);
        if (std::isfinite(norm) && norm > 1e-10) {
            const double inv = 1.0 / norm;
            for (std::size_t r = 0; r < rows; ++r)
                Q[r * k + rank] = Q[r * k + c] * inv;
            ++rank;
        }
    }
    return rank;
}

// Cyclic Jacobi symmetric eigendecomposition for small k x k matrix `A` (destroyed).
// Uses scale-relative tolerance so small-magnitude matrices still converge accurately.
void jacobi_symmetric_eigen(std::vector<double>& A, std::uint32_t k, std::vector<double>& evals,
                            std::vector<double>& V) {
    V.assign(static_cast<std::size_t>(k) * k, 0.0);
    double diag_sq = 0.0;
    for (std::uint32_t i = 0; i < k; ++i) {
        V[static_cast<std::size_t>(i) * k + i] = 1.0;
        const double d = A[static_cast<std::size_t>(i) * k + i];
        if (std::isfinite(d))
            diag_sq += d * d;
    }
    const double scale_tol = std::max(1e-30, diag_sq * 1e-24);
    const double entry_tol = std::sqrt(scale_tol) * 1e-3;

    constexpr int kMaxSweeps = 40;
    for (int sweep = 0; sweep < kMaxSweeps; ++sweep) {
        double off_norm = 0.0;
        for (std::uint32_t p = 0; p < k; ++p) {
            for (std::uint32_t q = p + 1; q < k; ++q) {
                const double apq = A[static_cast<std::size_t>(p) * k + q];
                off_norm += apq * apq;
            }
        }
        if (!std::isfinite(off_norm) || off_norm <= scale_tol)
            break;

        for (std::uint32_t p = 0; p < k; ++p) {
            for (std::uint32_t q = p + 1; q < k; ++q) {
                const double apq = A[static_cast<std::size_t>(p) * k + q];
                if (!std::isfinite(apq) || std::fabs(apq) <= entry_tol)
                    continue;
                const double app = A[static_cast<std::size_t>(p) * k + p];
                const double aqq = A[static_cast<std::size_t>(q) * k + q];
                const double tau = (aqq - app) / (2.0 * apq);
                const double t = (tau >= 0.0) ? (1.0 / (tau + std::sqrt(1.0 + tau * tau)))
                                              : (-1.0 / (-tau + std::sqrt(1.0 + tau * tau)));
                const double c = 1.0 / std::sqrt(1.0 + t * t);
                const double s = t * c;

                A[static_cast<std::size_t>(p) * k + p] = app - t * apq;
                A[static_cast<std::size_t>(q) * k + q] = aqq + t * apq;
                A[static_cast<std::size_t>(p) * k + q] = 0.0;
                A[static_cast<std::size_t>(q) * k + p] = 0.0;

                for (std::uint32_t r = 0; r < k; ++r) {
                    if (r == p || r == q)
                        continue;
                    const double arp = A[static_cast<std::size_t>(r) * k + p];
                    const double arq = A[static_cast<std::size_t>(r) * k + q];
                    const double np = c * arp - s * arq;
                    const double nq = s * arp + c * arq;
                    A[static_cast<std::size_t>(r) * k + p] = np;
                    A[static_cast<std::size_t>(p) * k + r] = np;
                    A[static_cast<std::size_t>(r) * k + q] = nq;
                    A[static_cast<std::size_t>(q) * k + r] = nq;
                }
                for (std::uint32_t r = 0; r < k; ++r) {
                    const double vrp = V[static_cast<std::size_t>(r) * k + p];
                    const double vrq = V[static_cast<std::size_t>(r) * k + q];
                    V[static_cast<std::size_t>(r) * k + p] = c * vrp - s * vrq;
                    V[static_cast<std::size_t>(r) * k + q] = s * vrp + c * vrq;
                }
            }
        }
    }

    evals.resize(k);
    for (std::uint32_t i = 0; i < k; ++i) {
        const double ev = A[static_cast<std::size_t>(i) * k + i];
        evals[i] = (std::isfinite(ev) && ev > 0.0) ? ev : 0.0;
    }
}

// Compute Y = (1/N) * X_c^T * (X_c * Q), sanitizing any non-finite inputs in X.
void apply_centered_cov(const float* X, std::size_t n, std::uint32_t d,
                        const std::vector<float>& mean, const std::vector<double>& Q,
                        std::uint32_t k, std::vector<double>& out) {
    out.assign(static_cast<std::size_t>(d) * k, 0.0);
    std::vector<double> proj(k, 0.0);
    std::vector<double> mq(k, 0.0);
    for (std::uint32_t j = 0; j < d; ++j) {
        const double mj = static_cast<double>(mean[j]);
        const double* qrow = Q.data() + static_cast<std::size_t>(j) * k;
        for (std::uint32_t c = 0; c < k; ++c)
            mq[c] += mj * qrow[c];
    }

    std::vector<float> Q_cols(static_cast<std::size_t>(k) * d);
    for (std::uint32_t c = 0; c < k; ++c) {
        float* col = Q_cols.data() + static_cast<std::size_t>(c) * d;
        for (std::uint32_t j = 0; j < d; ++j)
            col[j] = static_cast<float>(Q[static_cast<std::size_t>(j) * k + c]);
    }

    std::vector<float> clean_x(d);
    std::vector<double> sum_p(k, 0.0);
    for (std::size_t i = 0; i < n; ++i) {
        const float* xi_raw = X + i * d;
        bool has_nonfinite = false;
        for (std::uint32_t j = 0; j < d; ++j) {
            if (!std::isfinite(xi_raw[j])) {
                has_nonfinite = true;
                break;
            }
        }
        const float* xi = xi_raw;
        if (has_nonfinite) {
            for (std::uint32_t j = 0; j < d; ++j)
                clean_x[j] = std::isfinite(xi_raw[j]) ? xi_raw[j] : 0.0f;
            xi = clean_x.data();
        }
        for (std::uint32_t c = 0; c < k; ++c) {
            const double p = static_cast<double>(simd::dot(
                                 xi, Q_cols.data() + static_cast<std::size_t>(c) * d, d)) -
                             mq[c];
            proj[c] = p;
            sum_p[c] += p;
        }
        for (std::uint32_t j = 0; j < d; ++j) {
            const double xij = static_cast<double>(xi[j]);
            double* orow = out.data() + static_cast<std::size_t>(j) * k;
            for (std::uint32_t c = 0; c < k; ++c)
                orow[c] += xij * proj[c];
        }
    }
    const double inv_n = 1.0 / static_cast<double>(n);
    for (std::uint32_t j = 0; j < d; ++j) {
        const double mj = static_cast<double>(mean[j]);
        double* orow = out.data() + static_cast<std::size_t>(j) * k;
        for (std::uint32_t c = 0; c < k; ++c)
            orow[c] = (orow[c] - mj * sum_p[c]) * inv_n;
    }
}

} // namespace

IsotropyStats compute_isotropy_stats(std::span<const float> vectors, std::uint32_t dim) {
    IsotropyStats stats;
    if (dim == 0 || vectors.size() < dim)
        return stats;
    const std::size_t n = vectors.size() / dim;
    if (n == 0)
        return stats;

    std::vector<double> mean(dim, 0.0);
    std::vector<double> m2(dim, 0.0);
    double sum_sq_norm = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        const float* v = vectors.data() + i * dim;
        const double inv_i = 1.0 / static_cast<double>(i + 1);
        double norm_sq = 0.0;
        for (std::uint32_t d = 0; d < dim; ++d) {
            const double x = std::isfinite(v[d]) ? static_cast<double>(v[d]) : 0.0;
            norm_sq += x * x;
            const double delta = x - mean[d];
            mean[d] += delta * inv_i;
            m2[d] += delta * (x - mean[d]);
        }
        sum_sq_norm += norm_sq;
    }

    double mean_sq_sum = 0.0;
    double var_sum = 0.0;
    double var_sq_sum = 0.0;
    std::vector<double> sds(dim, 0.0);
    double sd_sum = 0.0;
    const double inv_n = 1.0 / static_cast<double>(n);
    for (std::uint32_t d = 0; d < dim; ++d) {
        mean_sq_sum += mean[d] * mean[d];
        const double var = std::max(0.0, m2[d] * inv_n);
        const double sd = std::sqrt(var);
        sds[d] = sd;
        var_sum += var;
        var_sq_sum += var * var;
        sd_sum += sd;
    }
    const double inv_dim = 1.0 / static_cast<double>(dim);
    stats.mean_vector_l2 = std::sqrt(mean_sq_sum);
    stats.rms_document_l2 = std::sqrt(sum_sq_norm * inv_n);
    stats.anisotropy_ratio =
        stats.rms_document_l2 > 0.0 ? stats.mean_vector_l2 / stats.rms_document_l2 : 0.0;
    stats.mean_coordinate_variance = var_sum * inv_dim;
    const double mean_sd = sd_sum * inv_dim;
    double sd_dev_sq = 0.0;
    for (std::uint32_t d = 0; d < dim; ++d) {
        const double diff = sds[d] - mean_sd;
        sd_dev_sq += diff * diff;
    }
    stats.coordinate_stddev_cv = mean_sd > 0.0 ? std::sqrt(sd_dev_sq * inv_dim) / mean_sd : 0.0;
    stats.variance_effective_dimensions = var_sq_sum > 0.0 ? (var_sum * var_sum) / var_sq_sum : 0.0;
    stats.variance_effective_fraction = stats.variance_effective_dimensions * inv_dim;
    return stats;
}

SubspaceWhitener SubspaceWhitener::fit(std::span<const float> doc_vectors, std::uint32_t dim,
                                       const WhiteningConfig& cfg) {
    if (dim == 0)
        throw std::invalid_argument("SubspaceWhitener::fit: dim must be > 0");
    if (doc_vectors.size() < dim || doc_vectors.size() % dim != 0)
        throw std::invalid_argument(
            "SubspaceWhitener::fit: vectors size must be a multiple of dim");
    if (cfg.mode == WhiteningMode::LowRankSoftZca || cfg.mode == WhiteningMode::FullSoftZca) {
        if (!std::isfinite(cfg.shrinkage_lambda) || cfg.shrinkage_lambda <= 0.0f)
            throw std::invalid_argument(
                "SubspaceWhitener::fit: shrinkage_lambda must be finite and > 0");
    }
    if (cfg.mode == WhiteningMode::FullSoftZca && dim > kMaxFullZcaDim) {
        throw std::invalid_argument(
            "SubspaceWhitener::fit: FullSoftZca requires dim <= 512 (use LowRankSoftZca)");
    }
    const std::size_t n = doc_vectors.size() / dim;

    SubspaceWhitener out;
    out.cfg_ = cfg;
    out.dim_ = dim;
    out.mean_.assign(dim, 0.0f);

    if (cfg.mode == WhiteningMode::None)
        return out;

    // Step 1: exact corpus mean in double.
    std::vector<double> mean_d(dim, 0.0);
    for (std::size_t i = 0; i < n; ++i) {
        const float* v = doc_vectors.data() + i * dim;
        for (std::uint32_t d = 0; d < dim; ++d) {
            if (std::isfinite(v[d]))
                mean_d[d] += static_cast<double>(v[d]);
        }
    }
    const double inv_n = 1.0 / static_cast<double>(n);
    for (std::uint32_t d = 0; d < dim; ++d)
        out.mean_[d] = static_cast<float>(mean_d[d] * inv_n);

    if (cfg.mode == WhiteningMode::CenterOnly || n < 2)
        return out;

    if (cfg.mode == WhiteningMode::FullSoftZca) {
        const std::size_t dd = static_cast<std::size_t>(dim) * dim;
        std::vector<double> cov(dd, 0.0);
        std::vector<double> xc(dim, 0.0);
        for (std::size_t i = 0; i < n; ++i) {
            const float* v = doc_vectors.data() + i * dim;
            for (std::uint32_t d = 0; d < dim; ++d) {
                const double x = std::isfinite(v[d]) ? static_cast<double>(v[d]) : 0.0;
                xc[d] = x - static_cast<double>(out.mean_[d]);
            }
            for (std::uint32_t r = 0; r < dim; ++r) {
                const double xr = xc[r];
                double* crow = cov.data() + static_cast<std::size_t>(r) * dim;
                for (std::uint32_t c = r; c < dim; ++c)
                    crow[c] += xr * xc[c];
            }
        }
        const double lam = static_cast<double>(cfg.shrinkage_lambda);
        for (std::uint32_t r = 0; r < dim; ++r) {
            cov[static_cast<std::size_t>(r) * dim + r] =
                cov[static_cast<std::size_t>(r) * dim + r] * inv_n + lam;
            for (std::uint32_t c = r + 1; c < dim; ++c) {
                const double v = cov[static_cast<std::size_t>(r) * dim + c] * inv_n;
                cov[static_cast<std::size_t>(r) * dim + c] = v;
                cov[static_cast<std::size_t>(c) * dim + r] = v;
            }
        }
        std::vector<double> evals;
        std::vector<double> V;
        jacobi_symmetric_eigen(cov, dim, evals, V);

        out.full_matrix_.assign(dd, 0.0f);
        std::vector<double> inv_sqrt(dim, 0.0);
        for (std::uint32_t k = 0; k < dim; ++k)
            inv_sqrt[k] = 1.0 / std::sqrt(std::max(lam, evals[k]));

        for (std::uint32_t r = 0; r < dim; ++r) {
            const double* vr = V.data() + static_cast<std::size_t>(r) * dim;
            for (std::uint32_t c = r; c < dim; ++c) {
                const double* vc = V.data() + static_cast<std::size_t>(c) * dim;
                double acc = 0.0;
                for (std::uint32_t k = 0; k < dim; ++k)
                    acc += vr[k] * inv_sqrt[k] * vc[k];
                const float f = static_cast<float>(acc);
                out.full_matrix_[static_cast<std::size_t>(r) * dim + c] = f;
                out.full_matrix_[static_cast<std::size_t>(c) * dim + r] = f;
            }
        }
        out.rank_ = dim;
        return out;
    }

    // AllButTheTop or LowRankSoftZca via deterministic randomized subspace iteration.
    const std::uint32_t target_rank = std::min<std::uint32_t>({cfg.rank, dim, kMaxLowRank});
    if (target_rank == 0)
        return out;
    const std::uint64_t k64 =
        static_cast<std::uint64_t>(target_rank) + static_cast<std::uint64_t>(cfg.oversampling);
    const std::uint32_t k = static_cast<std::uint32_t>(std::min<std::uint64_t>(dim, k64));

    std::uint64_t rng = cfg.seed;
    std::vector<double> Q(static_cast<std::size_t>(dim) * k);
    for (double& x : Q)
        x = gauss_double(rng);
    std::uint32_t q_rank = orthonormalize_cols(Q, dim, k);
    if (q_rank == 0)
        return out;

    std::vector<double> Y;
    const std::uint32_t iters = std::max<std::uint32_t>(1u, cfg.power_iters);
    for (std::uint32_t it = 0; it < iters; ++it) {
        apply_centered_cov(doc_vectors.data(), n, dim, out.mean_, Q, k, Y);
        Q.swap(Y);
        q_rank = orthonormalize_cols(Q, dim, k);
        if (q_rank == 0)
            return out;
    }

    apply_centered_cov(doc_vectors.data(), n, dim, out.mean_, Q, k, Y);
    std::vector<double> B(static_cast<std::size_t>(q_rank) * q_rank, 0.0);
    for (std::uint32_t p = 0; p < q_rank; ++p) {
        for (std::uint32_t q = p; q < q_rank; ++q) {
            double dot = 0.0;
            for (std::uint32_t j = 0; j < dim; ++j)
                dot +=
                    Q[static_cast<std::size_t>(j) * k + p] * Y[static_cast<std::size_t>(j) * k + q];
            B[static_cast<std::size_t>(p) * q_rank + q] = dot;
            B[static_cast<std::size_t>(q) * q_rank + p] = dot;
        }
    }

    std::vector<double> evals;
    std::vector<double> V;
    jacobi_symmetric_eigen(B, q_rank, evals, V);

    std::vector<std::uint32_t> order(q_rank);
    for (std::uint32_t i = 0; i < q_rank; ++i)
        order[i] = i;
    std::sort(order.begin(), order.end(), [&](std::uint32_t a, std::uint32_t b) {
        if (evals[a] != evals[b])
            return evals[a] > evals[b];
        return a < b;
    });

    const std::uint32_t r = std::min(target_rank, q_rank);
    out.rank_ = r;
    out.basis_.assign(static_cast<std::size_t>(r) * dim, 0.0f);
    out.shrink_coeff_.resize(r);
    out.eigenvalues_.resize(r);

    const double lam =
        cfg.mode == WhiteningMode::LowRankSoftZca ? static_cast<double>(cfg.shrinkage_lambda) : 1.0;
    for (std::uint32_t i = 0; i < r; ++i) {
        const std::uint32_t eig_idx = order[i];
        const double sig = std::max(0.0, evals[eig_idx]);
        out.eigenvalues_[i] = static_cast<float>(sig);
        if (cfg.mode == WhiteningMode::AllButTheTop) {
            out.shrink_coeff_[i] = 1.0f;
        } else {
            out.shrink_coeff_[i] = static_cast<float>(1.0 - std::sqrt(lam / (sig + lam)));
        }
        float* dst = out.basis_.data() + static_cast<std::size_t>(i) * dim;
        for (std::uint32_t j = 0; j < dim; ++j) {
            double acc = 0.0;
            for (std::uint32_t p = 0; p < q_rank; ++p)
                acc += Q[static_cast<std::size_t>(j) * k + p] *
                       V[static_cast<std::size_t>(p) * q_rank + eig_idx];
            dst[j] = static_cast<float>(acc);
        }
        simd::l2_normalize(dst, dim);
    }

    return out;
}

void SubspaceWhitener::apply_inplace(float* vec) const {
    if (vec == nullptr || dim_ == 0 || cfg_.mode == WhiteningMode::None)
        return;

    for (std::uint32_t d = 0; d < dim_; ++d) {
        const float x = std::isfinite(vec[d]) ? vec[d] : 0.0f;
        vec[d] = x - mean_[d];
    }

    if (cfg_.mode == WhiteningMode::FullSoftZca &&
        full_matrix_.size() == static_cast<std::size_t>(dim_) * dim_) {
        std::vector<float> tmp(dim_);
        for (std::uint32_t r = 0; r < dim_; ++r) {
            tmp[r] = simd::dot(full_matrix_.data() + static_cast<std::size_t>(r) * dim_, vec, dim_);
        }
        std::memcpy(vec, tmp.data(), dim_ * sizeof(float));
    } else if ((cfg_.mode == WhiteningMode::AllButTheTop ||
                cfg_.mode == WhiteningMode::LowRankSoftZca) &&
               rank_ > 0) {
        // Compute all projections against centered `vec` BEFORE mutating `vec`
        // (symmetric operator I - sum c_i u_i u_i^T, zero heap allocation).
        std::array<float, kMaxLowRank> projs{};
        const std::uint32_t r = std::min(rank_, kMaxLowRank);
        for (std::uint32_t i = 0; i < r; ++i) {
            const float* u = basis_.data() + static_cast<std::size_t>(i) * dim_;
            projs[i] = simd::dot(u, vec, dim_);
        }
        for (std::uint32_t i = 0; i < r; ++i) {
            const float* u = basis_.data() + static_cast<std::size_t>(i) * dim_;
            simd::saxpy(vec, u, -shrink_coeff_[i] * projs[i], dim_);
        }
    }

    if (cfg_.l2_renormalize)
        simd::l2_normalize(vec, dim_);
}

void SubspaceWhitener::apply(const float* in, float* out) const {
    if (in == nullptr || out == nullptr || dim_ == 0)
        return;
    if (in != out)
        std::memcpy(out, in, dim_ * sizeof(float));
    apply_inplace(out);
}

void SubspaceWhitener::apply_batch_inplace(float* vecs, std::size_t count) const {
    if (vecs == nullptr || dim_ == 0 || cfg_.mode == WhiteningMode::None)
        return;
    for (std::size_t i = 0; i < count; ++i)
        apply_inplace(vecs + i * dim_);
}

std::uint64_t SubspaceWhitener::artifact_bytes() const noexcept {
    if (cfg_.mode == WhiteningMode::None)
        return 0;
    std::uint64_t bytes = mean_.size() * sizeof(float);
    if (cfg_.mode == WhiteningMode::FullSoftZca) {
        bytes += full_matrix_.size() * sizeof(float);
    } else if (cfg_.mode == WhiteningMode::AllButTheTop ||
               cfg_.mode == WhiteningMode::LowRankSoftZca) {
        bytes += basis_.size() * sizeof(float);
        bytes += shrink_coeff_.size() * sizeof(float);
    }
    return bytes;
}

} // namespace simeon::geom
