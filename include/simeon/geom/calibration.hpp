#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace simeon::geom {

enum class WhiteningMode : std::uint8_t {
    None,
    CenterOnly,
    AllButTheTop,   // Removes top-r corpus principal components after centering
    LowRankSoftZca, // Shrinkage ZCA along top-r PCs: (I - sum (1 - sqrt(lam/(sig_i+lam))) u_i
                    // u_i^T)
    FullSoftZca,    // Full d x d (Sigma + lambda * I)^{-1/2} via symmetric Jacobi (dim <= 512)
};

// Note: Isotropy whitening targets anisotropic spaces (Aniso > 0.4, EffDim < 85%,
// such as spectral PMI or learned static/neural embeddings). On already-isotropic
// random projections (hashed-IDF FWHT, EffDim ~ 99.8%), whitening degrades retrieval.
struct WhiteningConfig {
    WhiteningMode mode = WhiteningMode::LowRankSoftZca;
    std::uint32_t rank = 16;        // Top-r PCs for AllButTheTop / LowRankSoftZca (<= 64)
    float shrinkage_lambda = 0.05f; // Strict regularization lambda > 0 for Soft-ZCA
    std::uint32_t power_iters = 4;  // Randomized subspace power iterations
    std::uint32_t oversampling = 8; // Randomized SVD oversampling columns
    std::uint64_t seed = 0x50F72CA123456789ULL;
    bool l2_renormalize = true; // Re-project to unit sphere S^{d-1} after transform
};

struct IsotropyStats {
    double mean_vector_l2 = 0.0;
    double rms_document_l2 = 0.0;
    double anisotropy_ratio = 0.0;
    double mean_coordinate_variance = 0.0;
    double coordinate_stddev_cv = 0.0;
    double variance_effective_dimensions = 0.0;
    double variance_effective_fraction = 0.0;
};

// Computes corpus-level isotropy statistics over row-major [n_docs x dim] vectors.
IsotropyStats compute_isotropy_stats(std::span<const float> vectors, std::uint32_t dim);

// Deterministic, zero-dependency, corpus-adaptive whitening & isotropy operator.
class SubspaceWhitener {
public:
    static constexpr std::uint32_t kMaxLowRank = 64;
    static constexpr std::uint32_t kMaxFullZcaDim = 512;

    SubspaceWhitener() = default;

    // Fit from row-major corpus vectors [n_docs x dim].
    static SubspaceWhitener fit(std::span<const float> doc_vectors, std::uint32_t dim,
                                const WhiteningConfig& cfg);

    // Apply transform in-place to a single vector of length `dim()`.
    // Allocation-free for None, CenterOnly, AllButTheTop, and LowRankSoftZca.
    void apply_inplace(float* vec) const;

    // Apply transform to `in[0..dim())` writing `out[0..dim())`.
    void apply(const float* in, float* out) const;

    // Apply transform in-place to a row-major batch [count x dim()].
    void apply_batch_inplace(float* vecs, std::size_t count) const;

    std::uint32_t dim() const noexcept { return dim_; }
    std::uint32_t rank() const noexcept { return rank_; }
    WhiteningMode mode() const noexcept { return cfg_.mode; }
    const WhiteningConfig& config() const noexcept { return cfg_; }

    // Exact deployable artifact footprint in bytes (mean + basis/weights or full matrix).
    std::uint64_t artifact_bytes() const noexcept;

    const std::vector<float>& mean() const noexcept { return mean_; }
    const std::vector<float>& eigenvalues() const noexcept { return eigenvalues_; }

private:
    WhiteningConfig cfg_{};
    std::uint32_t dim_ = 0;
    std::uint32_t rank_ = 0;
    std::vector<float> mean_;         // [dim]
    std::vector<float> basis_;        // [rank x dim], orthonormal rows u_i
    std::vector<float> shrink_coeff_; // [rank], (1 - sqrt(lambda / (sigma_i + lambda)))
    std::vector<float> eigenvalues_;  // [rank], top-r variance eigenvalues sigma_i
    std::vector<float> full_matrix_;  // [dim x dim] for FullSoftZca
};

} // namespace simeon::geom
