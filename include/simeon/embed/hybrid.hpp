#pragma once

#include <cmath>
#include <cstdint>
#include <cstring>
#include <span>
#include <stdexcept>
#include <string_view>

#include "simeon/embed/concepts.hpp"
#include "simeon/geom/manifold.hpp"
#include "simeon/simd.hpp"

namespace simeon::embed {

// Product-sphere hybrid encoder:
//   z(x) = normalize([sqrt(1 - alpha) * h_hat(x); sqrt(alpha) * s_hat(x)])
// Combines an unlearned lexical encoder (e.g., hashed-IDF FWHT) with a learned
// static semantic encoder (e.g., StaticEmbedding) on S^{d_1-1} x S^{d_2-1} into
// a single flat float vector scored by one SIMD dot product.
template <TextEncoder First, TextEncoder Second> class HybridConcatEncoder {
public:
    using manifold_type = geom::SphericalManifold;

    HybridConcatEncoder(const First& first, const Second& second, float second_weight = 0.45f)
        : first_(&first), second_(&second) {
        if (!std::isfinite(second_weight) || second_weight < 0.0f || second_weight > 1.0f) {
            throw std::invalid_argument(
                "HybridConcatEncoder: second_weight must be finite and in [0, 1]");
        }
        weight_second_ = second_weight;
        scale_first_ = std::sqrt(1.0f - second_weight);
        scale_second_ = std::sqrt(second_weight);
    }

    HybridConcatEncoder(const First&&, const Second&, float = 0.45f) = delete;
    HybridConcatEncoder(const First&, const Second&&, float = 0.45f) = delete;
    HybridConcatEncoder(const First&&, const Second&&, float = 0.45f) = delete;

    std::uint32_t dim() const noexcept { return first_->dim() + second_->dim(); }
    std::uint32_t first_dim() const noexcept { return first_->dim(); }
    std::uint32_t second_dim() const noexcept { return second_->dim(); }
    float second_weight() const noexcept { return weight_second_; }

    bool encode(std::string_view text, std::span<float> out) const {
        const std::uint32_t d1 = first_->dim();
        const std::uint32_t d2 = second_->dim();
        const std::uint32_t total = d1 + d2;
        if (total == 0 || out.size() != total)
            return false;
        std::memset(out.data(), 0, static_cast<std::size_t>(total) * sizeof(float));

        const bool ok1 = (d1 > 0) && first_->encode(text, out.subspan(0, d1));
        if (ok1) {
            for (std::uint32_t i = 0; i < d1; ++i)
                out[i] *= scale_first_;
        } else if (d1 > 0) {
            std::memset(out.data(), 0, static_cast<std::size_t>(d1) * sizeof(float));
        }
        const bool ok2 = (d2 > 0) && second_->encode(text, out.subspan(d1, d2));
        if (ok2) {
            for (std::uint32_t i = 0; i < d2; ++i)
                out[d1 + i] *= scale_second_;
        } else if (d2 > 0) {
            std::memset(out.data() + d1, 0, static_cast<std::size_t>(d2) * sizeof(float));
        }
        if (!ok1 && !ok2)
            return false;
        return simd::l2_normalize(out.data(), total) > 0.0f;
    }

private:
    const First* first_;
    const Second* second_;
    float weight_second_ = 0.45f;
    float scale_first_ = 1.0f;
    float scale_second_ = 0.0f;
};

} // namespace simeon::embed
