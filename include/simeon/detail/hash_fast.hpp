#pragma once

#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string_view>

#include "simeon/hasher.hpp"

namespace simeon::detail {

[[nodiscard]] constexpr std::uint64_t splitmix64_init(std::uint64_t seed) noexcept {
    return splitmix64_mix(seed ^ 0x9E3779B97F4A7C15ULL);
}

[[nodiscard]] inline std::uint64_t load_u64_unaligned(const char* p) noexcept {
    std::array<std::byte, sizeof(std::uint64_t)> bytes{};
    std::memcpy(bytes.data(), p, bytes.size());
    return std::bit_cast<std::uint64_t>(bytes);
}

[[nodiscard]] inline std::uint32_t load_u32_le(const char* p) noexcept {
    if constexpr (std::endian::native == std::endian::little) {
        std::uint32_t v = 0;
        std::memcpy(&v, p, sizeof(v));
        return v;
    } else {
        return static_cast<std::uint32_t>(static_cast<std::uint8_t>(p[0])) |
               (static_cast<std::uint32_t>(static_cast<std::uint8_t>(p[1])) << 8) |
               (static_cast<std::uint32_t>(static_cast<std::uint8_t>(p[2])) << 16) |
               (static_cast<std::uint32_t>(static_cast<std::uint8_t>(p[3])) << 24);
    }
}

[[nodiscard]] inline std::uint64_t load_tail_le(const char* p, std::size_t n) noexcept {
    std::uint64_t tail = 0;
    for (std::size_t j = 0; j < n; ++j) {
        tail |= static_cast<std::uint64_t>(static_cast<std::uint8_t>(p[j])) << (j * 8);
    }
    return tail;
}

[[nodiscard]] inline std::uint64_t splitmix64_hash_preinit(std::string_view s,
                                                           std::uint64_t init) noexcept {
    const std::size_t n = s.size();
    const char* p = s.data();
    if (n == 3) {
        const std::uint64_t tail =
            static_cast<std::uint64_t>(static_cast<std::uint8_t>(p[0])) |
            (static_cast<std::uint64_t>(static_cast<std::uint8_t>(p[1])) << 8) |
            (static_cast<std::uint64_t>(static_cast<std::uint8_t>(p[2])) << 16) | (3ULL << 56);
        const std::uint64_t h = splitmix64_mix(init ^ tail);
        return splitmix64_mix(h ^ 3ULL);
    }
    if (n == 4) {
        const std::uint64_t tail = static_cast<std::uint64_t>(load_u32_le(p)) | (4ULL << 56);
        const std::uint64_t h = splitmix64_mix(init ^ tail);
        return splitmix64_mix(h ^ 4ULL);
    }
    if (n == 5) {
        const std::uint64_t tail =
            static_cast<std::uint64_t>(load_u32_le(p)) |
            (static_cast<std::uint64_t>(static_cast<std::uint8_t>(p[4])) << 32) | (5ULL << 56);
        const std::uint64_t h = splitmix64_mix(init ^ tail);
        return splitmix64_mix(h ^ 5ULL);
    }

    std::uint64_t h = init;
    std::size_t i = 0;
    while (i + 8 <= n) {
        const std::uint64_t chunk = load_u64_unaligned(p + i);
        h = splitmix64_mix(h ^ chunk);
        i += 8;
    }
    if (i < n) {
        std::uint64_t tail = load_tail_le(p + i, n - i);
        tail ^= static_cast<std::uint64_t>(n - i) << 56;
        h = splitmix64_mix(h ^ tail);
    }
    return splitmix64_mix(h ^ static_cast<std::uint64_t>(n));
}

struct SplitMix64Hasher {
    std::uint64_t init;

    [[nodiscard]] inline std::uint64_t operator()(std::string_view s) const noexcept {
        return splitmix64_hash_preinit(s, init);
    }
};

struct GenericHasher {
    std::uint64_t seed;
    HashFamily family;

    [[nodiscard]] inline std::uint64_t operator()(std::string_view s) const noexcept {
        return hash64(s, seed, family);
    }
};

} // namespace simeon::detail
