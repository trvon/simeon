#pragma once

#include <cstdint>
#include <span>

namespace simeon::geom {

inline constexpr std::uint32_t kMaxFwhtDim = 1u << 24;
inline constexpr std::uint64_t kDefaultFwhtSeed = 0x51A7F00D9E3779B9ULL;

// Orthonormal signed-FWHT rotation: R_s(x) = (1 / sqrt(dim)) * H_dim * D_s * x.
// Zero heap allocations (stateless splitmix64 sign from seed ^ i).
// Non-destructive: pre-validates data != nullptr, 0 < dim <= kMaxFwhtDim,
// std::has_single_bit(dim), and std::isfinite on all elements before mutating data.
bool fwht_rotate_inplace(float* data, std::uint32_t dim,
                         std::uint64_t seed = kDefaultFwhtSeed) noexcept;
bool fwht_rotate_inplace(std::span<float> data, std::uint64_t seed = kDefaultFwhtSeed) noexcept;

// Exact inverse: R_s^{-1}(y) = D_s * ((1 / sqrt(dim)) * H_dim * y).
// Non-destructive with the same pre-validation guarantees as fwht_rotate_inplace.
bool fwht_unrotate_inplace(float* data, std::uint32_t dim,
                           std::uint64_t seed = kDefaultFwhtSeed) noexcept;
bool fwht_unrotate_inplace(std::span<float> data, std::uint64_t seed = kDefaultFwhtSeed) noexcept;

// Applies independent orthonormal signed-FWHT rotations to contiguous power-of-2 blocks
// (block b uses seed = splitmix64_mix(seed ^ b)). Pre-validates sum(block_dims) == data.size(),
// power-of-2 per block, and finiteness of all elements before mutating any element.
bool fwht_rotate_blocks_inplace(std::span<float> data, std::span<const std::uint32_t> block_dims,
                                std::uint64_t seed = kDefaultFwhtSeed) noexcept;
bool fwht_unrotate_blocks_inplace(std::span<float> data, std::span<const std::uint32_t> block_dims,
                                  std::uint64_t seed = kDefaultFwhtSeed) noexcept;

} // namespace simeon::geom
