#pragma once

#include <concepts>
#include <cstdint>
#include <span>
#include <string_view>

#include "simeon/geom/manifold.hpp"

namespace simeon::embed {

// C++20 concept for any text encoder that declares the ambient geometry it lands in.
template <typename E>
concept TextEncoder = requires(const E& enc, std::string_view text, std::span<float> out) {
    typename E::manifold_type;
    requires geom::Manifold<typename E::manifold_type>;
    { enc.dim() } -> std::convertible_to<std::uint32_t>;
    { enc.encode(text, out) } -> std::same_as<bool>;
};

// C++20 concept for token-level embedding tables (unifies unlearned spectral
// PmiEmbeddings and learned StaticEmbedding tables).
template <typename T>
concept TokenTable = requires(const T& tbl, std::string_view text, std::span<float> out) {
    { tbl.dim() } -> std::convertible_to<std::uint32_t>;
    { tbl.vocab_size() } -> std::convertible_to<std::uint32_t>;
    { tbl.encode_mean(text, out) } -> std::same_as<bool>;
};

} // namespace simeon::embed
