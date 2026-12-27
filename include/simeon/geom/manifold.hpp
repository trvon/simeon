#pragma once

#include <algorithm>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>

#include "simeon/simd.hpp"

namespace simeon::geom {

// C++20 concept for ambient embedding manifolds.
template <typename M>
concept Manifold = requires(const float* a, const float* b, float* v, std::uint32_t dim) {
    { M::name } -> std::convertible_to<const char*>;
    { M::similarity(a, b, dim) } -> std::same_as<float>;
    { M::distance(a, b, dim) } -> std::same_as<float>;
    { M::project(v, dim) } -> std::same_as<float>;
};

template <typename M>
concept BlockedManifold =
    Manifold<M> && requires(const float* a, const float* b0, const float* b1, const float* b2,
                            const float* b3, float* out4, std::uint32_t dim) {
        { M::similarity4(a, b0, b1, b2, b3, out4, dim) } -> std::same_as<void>;
    };

// Unit hypersphere S^{d-1} with cosine similarity.
struct SphericalManifold {
    static constexpr const char* name = "spherical";

    static inline float similarity(const float* a, const float* b, std::uint32_t dim) noexcept {
        return simd::dot(a, b, dim);
    }

    static inline void similarity4(const float* a, const float* b0, const float* b1,
                                   const float* b2, const float* b3, float* out4,
                                   std::uint32_t dim) noexcept {
        simd::dot4(a, b0, b1, b2, b3, out4, dim);
    }

    static inline float distance(const float* a, const float* b, std::uint32_t dim) noexcept {
        return 1.0f - similarity(a, b, dim);
    }

    static inline float project(float* v, std::uint32_t dim) noexcept {
        return simd::l2_normalize(v, dim);
    }
};

// Flat Euclidean space R^d with negative squared-L2 similarity.
struct EuclideanManifold {
    static constexpr const char* name = "euclidean";

    static inline float distance_sq(const float* a, const float* b, std::uint32_t dim) noexcept {
        return simd::l2_squared(a, b, dim);
    }

    static inline float distance(const float* a, const float* b, std::uint32_t dim) noexcept {
        const float d2 = distance_sq(a, b, dim);
        if (std::isnan(d2))
            return d2;
        return d2 > 0.0f ? std::sqrt(d2) : 0.0f;
    }

    static inline float similarity(const float* a, const float* b, std::uint32_t dim) noexcept {
        return -distance_sq(a, b, dim);
    }

    static inline float project(float* /*v*/, std::uint32_t /*dim*/) noexcept { return 1.0f; }
};

// Lorentz (hyperboloid) model H^d_c embedded in R^{d+1} with curvature c > 0.
// Points satisfy -x_0^2 + ||x_{1..d}||^2 = -1/c with x_0 > 0.
// Intended for learned hyperbolic embeddings (where radius encodes generality);
// training-free lexical norm mapping suffers radial length bias in retrieval.
struct LorentzHyperboloid {
    static constexpr const char* name = "lorentz";
    static constexpr float kDefaultCurvature = 1.0f;
    // Clamp theta = sqrt(c) * ||v|| <= 4.0 so cosh(theta) <= 27.3 and float32
    // Minkowski inner products avoid catastrophic cancellation.
    static constexpr float kMaxTheta = 4.0f;

    static inline double sanitize_curvature(float curvature) noexcept {
        return (std::isfinite(curvature) && curvature > 0.0f) ? static_cast<double>(curvature)
                                                              : 1.0;
    }

    // Minkowski inner product <a, b>_L = -a[0]*b[0] + dot(a[1..], b[1..]).
    static inline float minkowski_dot(const float* a, const float* b,
                                      std::uint32_t ambient_dim) noexcept {
        if (ambient_dim == 0 || a == nullptr || b == nullptr)
            return 0.0f;
        if (ambient_dim == 1)
            return -a[0] * b[0];
        return static_cast<float>(-static_cast<double>(a[0]) * static_cast<double>(b[0]) +
                                  static_cast<double>(simd::dot(a + 1, b + 1, ambient_dim - 1)));
    }

    // Monotone similarity score (larger = closer on the hyperboloid; <= -1/c).
    static inline float similarity(const float* a, const float* b,
                                   std::uint32_t ambient_dim) noexcept {
        return minkowski_dot(a, b, ambient_dim);
    }

    // Blocked 1x4 Minkowski similarity using simd::dot4 on the spatial tail.
    static inline void similarity4(const float* a, const float* b0, const float* b1,
                                   const float* b2, const float* b3, float* out4,
                                   std::uint32_t ambient_dim) noexcept {
        if (out4 == nullptr)
            return;
        if (ambient_dim == 0 || a == nullptr || b0 == nullptr || b1 == nullptr || b2 == nullptr ||
            b3 == nullptr) {
            out4[0] = out4[1] = out4[2] = out4[3] = 0.0f;
            return;
        }
        if (ambient_dim == 1) {
            out4[0] = -a[0] * b0[0];
            out4[1] = -a[0] * b1[0];
            out4[2] = -a[0] * b2[0];
            out4[3] = -a[0] * b3[0];
            return;
        }
        float spatial[4];
        simd::dot4(a + 1, b0 + 1, b1 + 1, b2 + 1, b3 + 1, spatial, ambient_dim - 1);
        const double a0 = static_cast<double>(a[0]);
        out4[0] = static_cast<float>(-a0 * static_cast<double>(b0[0]) + spatial[0]);
        out4[1] = static_cast<float>(-a0 * static_cast<double>(b1[0]) + spatial[1]);
        out4[2] = static_cast<float>(-a0 * static_cast<double>(b2[0]) + spatial[2]);
        out4[3] = static_cast<float>(-a0 * static_cast<double>(b3[0]) + spatial[3]);
    }

    // Exact geodesic distance d_c(a, b) = (1/sqrt(c)) * acosh(max(1, -c * <a, b>_L)).
    // Propagates NaN if inputs are non-finite.
    static inline float distance(const float* a, const float* b, std::uint32_t ambient_dim,
                                 float curvature = kDefaultCurvature) noexcept {
        const double c = sanitize_curvature(curvature);
        const float md = minkowski_dot(a, b, ambient_dim);
        if (std::isnan(md))
            return std::numeric_limits<float>::quiet_NaN();
        const double inner = -c * static_cast<double>(md);
        if (inner <= 1.0)
            return 0.0f;
        return static_cast<float>(std::acosh(inner) / std::sqrt(c));
    }

    // Re-project x onto H^d_c by recomputing x_0 = sqrt(1/c + ||x_{1..d}||^2).
    static inline float project(float* x, std::uint32_t ambient_dim,
                                float curvature = kDefaultCurvature) noexcept {
        if (ambient_dim == 0 || x == nullptr)
            return 0.0f;
        const double c = sanitize_curvature(curvature);
        double spatial_sq = 0.0;
        for (std::uint32_t i = 1; i < ambient_dim; ++i) {
            if (!std::isfinite(x[i]))
                x[i] = 0.0f;
            spatial_sq += static_cast<double>(x[i]) * static_cast<double>(x[i]);
        }
        const double x0 = std::sqrt((1.0 / c) + spatial_sq);
        x[0] = static_cast<float>(x0);
        return x[0];
    }

    // Exponential map at the hyperboloid origin o = (1/sqrt(c), 0, ..., 0).
    // Maps tangent vector `tangent[0..spatial_dim)` into `out[0..spatial_dim+1)`.
    // Clamps theta = sqrt(c) * ||v|| * tangent_scale to [0, max_theta].
    static inline void exp_map_zero(const float* tangent, std::uint32_t spatial_dim, float* out,
                                    float curvature = kDefaultCurvature, float tangent_scale = 1.0f,
                                    float max_theta = kMaxTheta) noexcept {
        if (out == nullptr)
            return;
        const double c = sanitize_curvature(curvature);
        const double sqrt_c = std::sqrt(c);
        const double origin_x0 = 1.0 / sqrt_c;
        const double scale =
            (std::isfinite(tangent_scale) && tangent_scale > 0.0f) ? tangent_scale : 0.0;
        const double theta_cap =
            (std::isfinite(max_theta) && max_theta > 0.0f)
                ? std::min(static_cast<double>(max_theta), static_cast<double>(kMaxTheta))
                : static_cast<double>(kMaxTheta);

        if (tangent == nullptr || spatial_dim == 0 || scale <= 0.0) {
            out[0] = static_cast<float>(origin_x0);
            for (std::uint32_t i = 0; i < spatial_dim; ++i)
                out[i + 1] = 0.0f;
            return;
        }
        double norm_sq = 0.0;
        for (std::uint32_t i = 0; i < spatial_dim; ++i) {
            const double v = std::isfinite(tangent[i]) ? static_cast<double>(tangent[i]) : 0.0;
            norm_sq += v * v;
        }
        const double raw_norm = std::sqrt(norm_sq);
        if (raw_norm <= 1e-12) {
            out[0] = static_cast<float>(origin_x0);
            for (std::uint32_t i = 0; i < spatial_dim; ++i)
                out[i + 1] = 0.0f;
            return;
        }
        const double theta = std::min(sqrt_c * raw_norm * scale, theta_cap);
        const double x0 = std::cosh(theta) / sqrt_c;
        const double spatial_factor = (std::sinh(theta) / sqrt_c) / raw_norm;
        out[0] = static_cast<float>(x0);
        for (std::uint32_t i = 0; i < spatial_dim; ++i) {
            const double v = std::isfinite(tangent[i]) ? static_cast<double>(tangent[i]) : 0.0;
            out[i + 1] = static_cast<float>(v * spatial_factor);
        }
    }
};

enum class FactorKind : std::uint8_t {
    Spherical,
    Lorentz,
    Euclidean,
};

struct ProductFactor {
    FactorKind kind = FactorKind::Spherical;
    std::uint32_t offset = 0;
    std::uint32_t dim = 0;
    float weight = 1.0f;
    float curvature = LorentzHyperboloid::kDefaultCurvature;
};

// Evaluates a weighted product-manifold similarity across disjoint contiguous blocks.
inline float product_similarity(const float* a, const float* b,
                                std::span<const ProductFactor> factors) noexcept {
    if (a == nullptr || b == nullptr)
        return 0.0f;
    double total = 0.0;
    for (const auto& f : factors) {
        if (f.dim == 0)
            continue;
        float s = 0.0f;
        switch (f.kind) {
            case FactorKind::Spherical:
                s = SphericalManifold::similarity(a + f.offset, b + f.offset, f.dim);
                break;
            case FactorKind::Lorentz:
                s = LorentzHyperboloid::similarity(a + f.offset, b + f.offset, f.dim);
                break;
            case FactorKind::Euclidean:
                s = EuclideanManifold::similarity(a + f.offset, b + f.offset, f.dim);
                break;
        }
        total += static_cast<double>(f.weight) * static_cast<double>(s);
    }
    return static_cast<float>(total);
}

static_assert(BlockedManifold<SphericalManifold>);
static_assert(Manifold<EuclideanManifold>);
static_assert(BlockedManifold<LorentzHyperboloid>);

} // namespace simeon::geom
