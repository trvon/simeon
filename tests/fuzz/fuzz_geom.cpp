// libFuzzer harness covering simeon::geom (LorentzHyperboloid, SubspaceWhitener,
// compute_isotropy_stats) and simeon::embed (TokenFrequencies).

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <span>
#include <stdexcept>
#include <string_view>
#include <vector>

#include "simeon/embed/token_table.hpp"
#include "simeon/geom/calibration.hpp"
#include "simeon/geom/manifold.hpp"
#include "simeon/geom/rotation.hpp"
#include "simeon/geom/sq8.hpp"

extern "C" int LLVMFuzzerTestOneInput(const std::uint8_t* data, std::size_t size) {
    if (size < 4)
        return 0;

    const std::uint8_t selector = data[0] % 5u;
    const std::uint8_t* payload = data + 1;
    const std::size_t plen = size - 1;

    try {
        if (selector == 0) {
            const std::uint32_t sdim = 1u + (payload[0] % 32u);
            const std::size_t n_floats = plen / sizeof(float);
            std::vector<float> tangent(sdim, 0.0f);
            for (std::uint32_t i = 0; i < sdim && i < n_floats; ++i)
                std::memcpy(&tangent[i], payload + i * sizeof(float), sizeof(float));
            std::vector<float> a(sdim + 1, 0.0f);
            std::vector<float> b(sdim + 1, 0.0f);
            const float curv = 0.01f + static_cast<float>(payload[0]) * 0.1f;
            simeon::geom::LorentzHyperboloid::exp_map_zero(tangent.data(), sdim, a.data(), curv);
            simeon::geom::LorentzHyperboloid::project(a.data(), sdim + 1, curv);
            simeon::geom::LorentzHyperboloid::exp_map_zero(nullptr, sdim, b.data(), curv);
            (void)simeon::geom::LorentzHyperboloid::distance(a.data(), b.data(), sdim + 1, curv);
        } else if (selector == 1) {
            const std::uint32_t dim = 2u + (payload[0] % 16u);
            const std::size_t n_floats = plen / sizeof(float);
            const std::size_t n_docs = std::min<std::size_t>(n_floats / dim, 32u);
            if (n_docs == 0)
                return 0;
            std::vector<float> vecs(n_docs * dim, 0.0f);
            std::memcpy(vecs.data(), payload, n_docs * dim * sizeof(float));
            (void)simeon::geom::compute_isotropy_stats(vecs, dim);
            simeon::geom::WhiteningConfig cfg;
            cfg.mode = static_cast<simeon::geom::WhiteningMode>(payload[0] % 5u);
            cfg.rank = 1u + (payload[1] % 4u);
            cfg.shrinkage_lambda = 0.05f;
            auto w = simeon::geom::SubspaceWhitener::fit(vecs, dim, cfg);
            w.apply_batch_inplace(vecs.data(), n_docs);
        } else if (selector == 2) {
            const std::string_view sv(reinterpret_cast<const char*>(payload), plen);
            const std::string_view docs[1] = {sv};
            auto freqs = simeon::embed::TokenFrequencies::from_corpus(docs);
            (void)freqs.sif_weight("test", 1e-3f);
        } else if (selector == 3) {
            // Exercise fwht_rotate_inplace / fwht_unrotate_inplace on arbitrary floats & dims.
            const std::uint32_t dim = 1u << (payload[0] % 9u); // 1..256
            const std::size_t n_floats = plen / sizeof(float);
            std::vector<float> buf(dim, 0.0f);
            for (std::uint32_t i = 0; i < dim && i < n_floats; ++i)
                std::memcpy(&buf[i], payload + i * sizeof(float), sizeof(float));
            const std::uint64_t seed =
                static_cast<std::uint64_t>(payload[1]) * 0x9E3779B97F4A7C15ULL;
            if (simeon::geom::fwht_rotate_inplace(buf, seed)) {
                (void)simeon::geom::fwht_unrotate_inplace(buf, seed);
            }
        } else {
            // Exercise SplitBlockSQ8 encode/decode/dot/wire round-trip on arbitrary payloads.
            const std::uint32_t d1 = 1u + (payload[0] % 64u);
            const std::uint32_t d2 = 1u + (payload[1] % 64u);
            auto sq8 = simeon::geom::SplitBlockSQ8::split2(d1, d2);
            const std::uint32_t dim = sq8.total_dim();
            const std::size_t n_floats = plen / sizeof(float);
            std::vector<float> vec(dim, 0.0f);
            for (std::uint32_t i = 0; i < dim && i < n_floats; ++i)
                std::memcpy(&vec[i], payload + i * sizeof(float), sizeof(float));
            std::vector<std::int8_t> codes(dim, 0);
            std::vector<float> scales(2, 0.0f);
            if (sq8.encode(vec, codes, scales)) {
                std::vector<float> dec(dim, 0.0f);
                if (!sq8.decode(codes, scales, dec))
                    __builtin_trap();
                for (float v : dec) {
                    if (!std::isfinite(v))
                        __builtin_trap();
                }
                (void)sq8.dot_asymmetric(vec, codes, scales);
                const float sym_ref = sq8.dot_symmetric(codes, scales, codes, scales);
                float batch_out[1]{};
                (void)sq8.score_batch_asymmetric(vec, codes, scales, batch_out);
                // 4-vector batch exercises simd::dot4_i8 in score_batch_symmetric.
                std::vector<std::int8_t> codes4;
                codes4.reserve(static_cast<std::size_t>(dim) * 4u);
                std::vector<float> scales4;
                scales4.reserve(8u);
                for (int r = 0; r < 4; ++r) {
                    codes4.insert(codes4.end(), codes.begin(), codes.end());
                    scales4.insert(scales4.end(), scales.begin(), scales.end());
                }
                float sym_out[4]{};
                if (!sq8.score_batch_symmetric(codes, scales, codes4, scales4, sym_out))
                    __builtin_trap();
                for (int r = 0; r < 4; ++r) {
                    if (sym_out[r] != sym_ref)
                        __builtin_trap();
                }
                const std::uint32_t idx[2] = {0u, 1u};
                float gather_out[2]{};
                (void)sq8.score_gather_asymmetric(vec, codes, scales, idx, gather_out);
                auto bytes = sq8.to_bytes(codes, scales);
                auto parsed = simeon::geom::SplitBlockSQ8::from_bytes(bytes);
                if (parsed.count != 1u || sq8.to_bytes(parsed.codes, parsed.scales) != bytes)
                    __builtin_trap();
            }
        }
    } catch (const std::invalid_argument&) {
    } catch (const std::runtime_error&) {
    }

    return 0;
}
