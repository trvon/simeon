#include "simeon/hasher.hpp"

#include "simeon/detail/hash_fast.hpp"
#include "simeon/hash_tabulation.hpp"

namespace simeon {

// Defined in src/hash_xxh64.cpp and src/hash_crc32c.cpp.
std::uint64_t xxh64_hash(std::string_view s, std::uint64_t seed) noexcept;
std::uint64_t crc32c_hash(std::string_view s, std::uint64_t seed) noexcept;

namespace {

std::uint64_t splitmix64_hash(std::string_view s, std::uint64_t seed) noexcept {
    return detail::splitmix64_hash_preinit(s, detail::splitmix64_init(seed));
}

} // namespace

std::uint64_t hash64(std::string_view s, std::uint64_t seed, HashFamily family) noexcept {
    switch (family) {
        case HashFamily::SplitMix64:
            return splitmix64_hash(s, seed);
        case HashFamily::XxHash64:
            return xxh64_hash(s, seed);
        case HashFamily::Crc32:
            return crc32c_hash(s, seed);
        case HashFamily::MixedTabulation:
            return mixed_tabulation_hash(s, seed);
    }
    return splitmix64_hash(s, seed);
}

} // namespace simeon
