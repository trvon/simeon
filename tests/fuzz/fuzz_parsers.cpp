// libFuzzer harness covering binary/text deserializers, ProductQuantizer bounds,
// and persistent homology edge cases.
//
// Build:
//   CXX=/opt/homebrew/opt/llvm/bin/clang++ meson setup build-fuzz \
//     -Denable_fuzz=true -Db_sanitize=address,undefined
//   meson compile -C build-fuzz fuzz_parsers
//   mkdir -p tests/fuzz/work/parsers
//   ./build-fuzz/tests/fuzz/fuzz_parsers tests/fuzz/work/parsers -max_total_time=60

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <span>
#include <stdexcept>
#include <string_view>
#include <vector>

#include "simeon/geom/sq8.hpp"
#include "simeon/hashed_idf.hpp"
#include "simeon/persistent_homology.hpp"
#include "simeon/pmi.hpp"
#include "simeon/pq.hpp"
#include "simeon/static_embedding.hpp"
#include "simeon/tokenizer_bpe.hpp"

extern "C" int LLVMFuzzerTestOneInput(const std::uint8_t* data, std::size_t size) {
    if (size < 2)
        return 0;

    const std::uint8_t selector = data[0] % 7u;
    const std::uint8_t* payload = data + 1;
    const std::size_t plen = size - 1;
    const std::string_view sv(reinterpret_cast<const char*>(payload), plen);
    const std::span<const std::uint8_t> sp(payload, plen);

    try {
        switch (selector) {
            case 0: {
                auto pmi = simeon::PmiEmbeddings::from_bytes(sv);
                (void)pmi.vocab_size();
                break;
            }
            case 1: {
                auto se = simeon::StaticEmbedding::from_bytes(sp);
                if (se.dim() > 0 && se.dim() <= 1024) {
                    std::vector<float> out(se.dim(), 0.0f);
                    (void)se.encode(sv.substr(0, std::min<std::size_t>(sv.size(), 128)), out);
                }
                break;
            }
            case 2: {
                auto idf = simeon::HashedIdf::from_bytes(sv);
                (void)idf.hash_dim();
                break;
            }
            case 3: {
                auto merges = simeon::BpeMerges::from_text(sv);
                (void)merges.vocab_size();
                break;
            }
            case 4: {
                // Exercise untrained ProductQuantizer + k < 256 code bounds.
                const std::uint32_t m = 4;
                const std::uint32_t k = 1u + (payload[0] % 16u);
                simeon::ProductQuantizer pq({.dim = 16, .m = m, .k = k});
                std::vector<std::uint8_t> code(m, 0);
                for (std::uint32_t i = 0; i < m && i < plen; ++i)
                    code[i] = payload[i];
                std::vector<float> vec(16, 0.0f);
                pq.decode(code.data(), vec.data());
                simeon::PQQuery q(pq, vec.data());
                const float d = q.distance_l2_sq(code.data());
                const float ip = q.inner_product(code.data());
                (void)d;
                (void)ip;
                break;
            }
            case 5: {
                // Exercise PHSS on arbitrary float payloads (including NaN/Inf).
                const std::size_t n_floats = plen / sizeof(float);
                std::vector<float> sims(n_floats);
                if (n_floats > 0)
                    std::memcpy(sims.data(), payload, n_floats * sizeof(float));
                const std::uint32_t n = 1u + (payload[0] % 16u);
                simeon::PhssConfig cfg;
                cfg.criterion = static_cast<simeon::PhssConfig::Criterion>(payload[0] % 4u);
                auto res = simeon::phss_select_scale(sims, n, cfg);
                (void)res.selected_scale;
                break;
            }
            case 6: {
                // Exercise SMQ8 v1 deserializer + canonical round-trip.
                auto enc = simeon::geom::SplitBlockSQ8::from_bytes(sp);
                simeon::geom::SplitBlockSQ8 sq8(enc.config);
                auto roundtrip = sq8.to_bytes_batch(enc.codes, enc.scales, enc.count);
                if (roundtrip.size() != sp.size() ||
                    std::memcmp(roundtrip.data(), sp.data(), sp.size()) != 0)
                    __builtin_trap();
                if (enc.count > 0) {
                    std::vector<float> out(enc.config.total_dim(), 0.0f);
                    (void)sq8.decode(
                        std::span<const std::int8_t>(enc.codes.data(), enc.config.total_dim()),
                        std::span<const float>(enc.scales.data(), enc.config.num_blocks), out);
                }
                break;
            }
            default:
                break;
        }
    } catch (const std::invalid_argument&) {
    } catch (const std::runtime_error&) {
    }

    return 0;
}
