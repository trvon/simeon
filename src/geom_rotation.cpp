#include "simeon/geom/rotation.hpp"

#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>

#include "simeon/hasher.hpp"
#include "simeon/simd.hpp"

namespace simeon::geom {

namespace {

inline bool validate_fwht_input(const float* data, std::uint32_t dim) noexcept {
    if (data == nullptr || dim == 0 || dim > kMaxFwhtDim || !std::has_single_bit(dim))
        return false;
    for (std::uint32_t i = 0; i < dim; ++i) {
        if (!std::isfinite(data[i]))
            return false;
    }
    return true;
}

inline void rotate_validated(float* data, std::uint32_t dim, std::uint64_t seed) noexcept {
    for (std::uint32_t i = 0; i < dim; ++i) {
        if ((simeon::splitmix64_mix(seed ^ static_cast<std::uint64_t>(i)) & 1ULL) != 0ULL)
            data[i] = -data[i];
    }
    simd::fwht_inplace(data, dim);
    const float inv_sqrt = static_cast<float>(1.0 / std::sqrt(static_cast<double>(dim)));
    for (std::uint32_t i = 0; i < dim; ++i) {
        data[i] *= inv_sqrt;
    }
}

inline void unrotate_validated(float* data, std::uint32_t dim, std::uint64_t seed) noexcept {
    simd::fwht_inplace(data, dim);
    const float inv_sqrt = static_cast<float>(1.0 / std::sqrt(static_cast<double>(dim)));
    for (std::uint32_t i = 0; i < dim; ++i) {
        const float signed_scale =
            ((simeon::splitmix64_mix(seed ^ static_cast<std::uint64_t>(i)) & 1ULL) != 0ULL)
                ? -inv_sqrt
                : inv_sqrt;
        data[i] *= signed_scale;
    }
}

inline bool validate_blocks(std::span<const float> data,
                            std::span<const std::uint32_t> block_dims) noexcept {
    if (data.empty() || block_dims.empty())
        return false;
    std::uint64_t total = 0;
    for (std::uint32_t d : block_dims) {
        if (d == 0 || d > kMaxFwhtDim || !std::has_single_bit(d))
            return false;
        total += static_cast<std::uint64_t>(d);
        if (total > data.size())
            return false;
    }
    if (total != data.size())
        return false;
    for (float x : data) {
        if (!std::isfinite(x))
            return false;
    }
    return true;
}

} // namespace

bool fwht_rotate_inplace(float* data, std::uint32_t dim, std::uint64_t seed) noexcept {
    if (!validate_fwht_input(data, dim))
        return false;
    rotate_validated(data, dim, seed);
    return true;
}

bool fwht_rotate_inplace(std::span<float> data, std::uint64_t seed) noexcept {
    if (data.empty() || data.size() > kMaxFwhtDim)
        return false;
    return fwht_rotate_inplace(data.data(), static_cast<std::uint32_t>(data.size()), seed);
}

bool fwht_unrotate_inplace(float* data, std::uint32_t dim, std::uint64_t seed) noexcept {
    if (!validate_fwht_input(data, dim))
        return false;
    unrotate_validated(data, dim, seed);
    return true;
}

bool fwht_unrotate_inplace(std::span<float> data, std::uint64_t seed) noexcept {
    if (data.empty() || data.size() > kMaxFwhtDim)
        return false;
    return fwht_unrotate_inplace(data.data(), static_cast<std::uint32_t>(data.size()), seed);
}

bool fwht_rotate_blocks_inplace(std::span<float> data, std::span<const std::uint32_t> block_dims,
                                std::uint64_t seed) noexcept {
    if (!validate_blocks(data, block_dims))
        return false;
    std::size_t offset = 0;
    for (std::size_t b = 0; b < block_dims.size(); ++b) {
        const std::uint32_t d = block_dims[b];
        const std::uint64_t block_seed =
            simeon::splitmix64_mix(seed ^ static_cast<std::uint64_t>(b));
        rotate_validated(data.data() + offset, d, block_seed);
        offset += d;
    }
    return true;
}

bool fwht_unrotate_blocks_inplace(std::span<float> data, std::span<const std::uint32_t> block_dims,
                                  std::uint64_t seed) noexcept {
    if (!validate_blocks(data, block_dims))
        return false;
    std::size_t offset = 0;
    for (std::size_t b = 0; b < block_dims.size(); ++b) {
        const std::uint32_t d = block_dims[b];
        const std::uint64_t block_seed =
            simeon::splitmix64_mix(seed ^ static_cast<std::uint64_t>(b));
        unrotate_validated(data.data() + offset, d, block_seed);
        offset += d;
    }
    return true;
}

} // namespace simeon::geom
