#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <span>
#include <string_view>

#include "simeon/embed/concepts.hpp"
#include "simeon/geom/manifold.hpp"
#include "simeon/simd.hpp"
#include "simeon/simeon.hpp"

namespace simeon::embed {

// Non-owning zero-cost adapter exposing simeon::Encoder as a C++20 TextEncoder
// on SphericalManifold so it composes directly with HybridConcatEncoder.
class HashedEncoderAdapter {
public:
    using manifold_type = geom::SphericalManifold;

    explicit HashedEncoderAdapter(const Encoder& encoder) noexcept : encoder_(&encoder) {}
    HashedEncoderAdapter(const Encoder&&) = delete;

    std::uint32_t dim() const noexcept { return encoder_->output_dim(); }

    bool encode(std::string_view text, std::span<float> out) const {
        const std::uint32_t d = encoder_->output_dim();
        if (d == 0 || out.size() != d)
            return false;
        encoder_->encode(text, out);
        if (!encoder_->config().l2_normalize) {
            const float inv = simd::l2_normalize(out.data(), d);
            if (!(inv > 0.0f) || !std::isfinite(inv)) {
                std::fill(out.begin(), out.end(), 0.0f);
                return false;
            }
        }
        bool any_nonzero = false;
        for (float x : out) {
            if (!std::isfinite(x)) {
                std::fill(out.begin(), out.end(), 0.0f);
                return false;
            }
            if (x != 0.0f)
                any_nonzero = true;
        }
        return any_nonzero;
    }

private:
    const Encoder* encoder_;
};

static_assert(TextEncoder<HashedEncoderAdapter>);

} // namespace simeon::embed
