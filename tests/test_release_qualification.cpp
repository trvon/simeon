// Phase 9 Release Qualification Test Suite:
// 1. Cross-platform canonical SMQ8 v1 golden byte vectors (ties-to-even + zero-block +0.0f).
// 2. Packed4 vs unpacked PQ FastScan exact score (<= 1e-5f) and top-20 ranking equivalence.
// 3. Sustained 8-thread x 1,000-encode stress test for bit-exact determinism & bounded scratch.
// 4. Finite / unit-norm contract for Encoder, StaticEmbedding, HashedEncoderAdapter, and
//    HybridConcatEncoder across empty, ASCII, UTF-8 combining marks, punctuation, and oversized
//    inputs.

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <random>
#include <span>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

#include "simeon/embed/hashed_encoder.hpp"
#include "simeon/embed/hybrid.hpp"
#include "simeon/embed/token_table.hpp"
#include "simeon/geom/sq8.hpp"
#include "simeon/pq.hpp"
#include "simeon/simd.hpp"
#include "simeon/simeon.hpp"
#include "simeon/static_embedding.hpp"

namespace {

void append_u16_le(std::vector<std::uint8_t>& out, std::uint16_t v) {
    out.push_back(static_cast<std::uint8_t>(v & 0xFFu));
    out.push_back(static_cast<std::uint8_t>((v >> 8) & 0xFFu));
}

void append_u32_le(std::vector<std::uint8_t>& out, std::uint32_t v) {
    out.push_back(static_cast<std::uint8_t>(v & 0xFFu));
    out.push_back(static_cast<std::uint8_t>((v >> 8) & 0xFFu));
    out.push_back(static_cast<std::uint8_t>((v >> 16) & 0xFFu));
    out.push_back(static_cast<std::uint8_t>((v >> 24) & 0xFFu));
}

// Build a deterministic, self-contained SMSTAT01 v1 table in memory.
simeon::StaticEmbedding make_synthetic_static_embedding() {
    constexpr std::uint32_t kDim = 16;
    const std::vector<std::string> vocab = {
        "[UNK]", "quantum", "vector",   "retrieval", "search",  "embedding", "cafe", "resume",
        "naive", "token",   "document", "stress",    "path",    "##ing",     "##ed", "##s",
        "a",     "test",    "hybrid",   "sphere",    "encoder", "release",   "gate", "alpha",
    };
    const std::uint32_t vocab_size = static_cast<std::uint32_t>(vocab.size());

    std::vector<std::uint8_t> bytes;
    const char magic[8] = {'S', 'M', 'S', 'T', 'A', 'T', '0', '1'};
    bytes.insert(bytes.end(), magic, magic + 8);
    append_u32_le(bytes, 1u);         // version = 1
    append_u32_le(bytes, kDim);       // dim = 16
    append_u32_le(bytes, vocab_size); // vocab
    append_u32_le(bytes, 3u);         // flags = lowercase | strip_accents
    append_u32_le(bytes, 0u);         // unk_id = 0
    append_u32_le(bytes, 100u);       // max_word_chars = 100

    for (const auto& tok : vocab) {
        append_u16_le(bytes, static_cast<std::uint16_t>(tok.size()));
        bytes.insert(bytes.end(), tok.begin(), tok.end());
    }

    // Per-row scales: deterministic non-zero positive scales (0.0 for [UNK]).
    for (std::uint32_t i = 0; i < vocab_size; ++i) {
        const float scale = (i == 0u) ? 0.0f : (0.01f + 0.0025f * static_cast<float>(i));
        append_u32_le(bytes, std::bit_cast<std::uint32_t>(scale));
    }

    // Per-row int8 weights: deterministic distinct directional rows.
    std::mt19937 rng(0x57A71C01u);
    std::uniform_int_distribution<int> dist(-120, 120);
    for (std::uint32_t i = 0; i < vocab_size; ++i) {
        for (std::uint32_t d = 0; d < kDim; ++d) {
            const std::int8_t w = (i == 0u) ? std::int8_t{0} : static_cast<std::int8_t>(dist(rng));
            bytes.push_back(static_cast<std::uint8_t>(w));
        }
    }

    return simeon::StaticEmbedding::from_bytes(bytes);
}

std::vector<float> make_random_unit_vectors(std::size_t n, std::uint32_t dim, std::uint32_t seed) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> dist(0.0f, 1.0f);
    std::vector<float> out(n * dim);
    for (std::size_t i = 0; i < n; ++i) {
        float* row = out.data() + i * dim;
        for (std::uint32_t d = 0; d < dim; ++d)
            row[d] = dist(rng);
        simeon::simd::l2_normalize(row, dim);
    }
    return out;
}

void assert_all_finite(std::span<const float> vec) {
    for (float x : vec)
        assert(std::isfinite(x));
}

void assert_all_zero(std::span<const float> vec) {
    for (float x : vec) {
        assert(std::isfinite(x));
        assert(x == 0.0f);
    }
}

void assert_unit_norm(std::span<const float> vec, float tol = 1e-4f) {
    assert_all_finite(vec);
    double sum_sq = 0.0;
    for (float x : vec)
        sum_sq += static_cast<double>(x) * static_cast<double>(x);
    assert(std::fabs(std::sqrt(sum_sq) - 1.0) <= static_cast<double>(tol));
}

// ============================================================================
// 1. Cross-Platform Canonical SMQ8 v1 Golden Byte Vectors
// ============================================================================
void test_smq8_v1_golden_byte_vectors() {
    using namespace simeon::geom;
    const SplitBlockSQ8 sq8 = SplitBlockSQ8::split2(4u, 4u);

    // Golden Vector A:
    //   Block 0 (dim=4): {127.0f, 0.5f, 1.5f, 2.5f}
    //     -> absmax = 127.0f, scale = 1.0f (0x3F800000 -> LE: 00 00 80 3F)
    //     -> ties-to-even codes: {127, 0, 2, 2} (0x7F, 0x00, 0x02, 0x02)
    //   Block 1 (dim=4): {0.0f, -0.0f, 0.0f, 0.0f} (zero block)
    //     -> scale = canonical +0.0f (0x00000000 -> LE: 00 00 00 00)
    //     -> codes: {0, 0, 0, 0}
    const std::array<float, 8> vec_a = {127.0f, 0.5f, 1.5f, 2.5f, 0.0f, -0.0f, 0.0f, 0.0f};
    const std::vector<std::uint8_t> golden_a = {
        // 24-byte header: magic "SMQ8", version=1, flags=0, num_blocks=2, total_dim=8, count=1,
        // reserved=0
        0x53u,
        0x4Du,
        0x51u,
        0x38u, // "SMQ8"
        0x01u,
        0x00u, // version = 1
        0x00u,
        0x00u, // flags = 0
        0x02u,
        0x00u,
        0x00u,
        0x00u, // num_blocks = 2
        0x08u,
        0x00u,
        0x00u,
        0x00u, // total_dim = 8
        0x01u,
        0x00u,
        0x00u,
        0x00u, // count = 1
        0x00u,
        0x00u,
        0x00u,
        0x00u, // reserved = 0
        // block_dims = {4, 4}
        0x04u,
        0x00u,
        0x00u,
        0x00u,
        0x04u,
        0x00u,
        0x00u,
        0x00u,
        // scales = {1.0f, +0.0f} (IEEE-754 LE)
        0x00u,
        0x00u,
        0x80u,
        0x3Fu,
        0x00u,
        0x00u,
        0x00u,
        0x00u,
        // codes = {127, 0, 2, 2, 0, 0, 0, 0}
        0x7Fu,
        0x00u,
        0x02u,
        0x02u,
        0x00u,
        0x00u,
        0x00u,
        0x00u,
    };

    std::array<std::int8_t, 8> codes_a{};
    std::array<float, 2> scales_a{};
    assert(sq8.encode(vec_a, codes_a, scales_a));
    assert(std::bit_cast<std::uint32_t>(scales_a[0]) == 0x3F800000u);
    assert(std::bit_cast<std::uint32_t>(scales_a[1]) == 0x00000000u); // canonical +0.0f, not -0.0f

    const std::vector<std::uint8_t> wire_a = sq8.to_bytes(codes_a, scales_a);
    assert(wire_a == golden_a);

    const SQ8Encoded parsed_a = SplitBlockSQ8::from_bytes(golden_a);
    assert(parsed_a.count == 1u);
    assert(parsed_a.config.num_blocks == 2u);
    assert(parsed_a.config.block_dims[0] == 4u);
    assert(parsed_a.config.block_dims[1] == 4u);
    assert(parsed_a.scales.size() == 2u);
    assert(std::bit_cast<std::uint32_t>(parsed_a.scales[0]) == 0x3F800000u);
    assert(std::bit_cast<std::uint32_t>(parsed_a.scales[1]) == 0x00000000u);
    const std::array<std::int8_t, 8> expected_codes_a = {127, 0, 2, 2, 0, 0, 0, 0};
    assert(parsed_a.codes.size() == expected_codes_a.size());
    assert(std::equal(parsed_a.codes.begin(), parsed_a.codes.end(), expected_codes_a.begin()));

    std::array<float, 8> decoded_a{};
    assert(sq8.decode(parsed_a.codes, parsed_a.scales, decoded_a));
    const std::array<float, 8> expected_decoded_a = {127.0f, 0.0f, 2.0f, 2.0f,
                                                     0.0f,   0.0f, 0.0f, 0.0f};
    for (std::size_t i = 0; i < 8; ++i)
        assert(decoded_a[i] == expected_decoded_a[i]);

    // Golden Vector B:
    //   Block 0 (dim=4): {-127.0f, -0.5f, -1.5f, -2.5f}
    //     -> absmax = 127.0f, scale = 1.0f (0x3F800000 -> LE: 00 00 80 3F)
    //     -> ties-to-even codes: {-127, 0, -2, -2} (0x81, 0x00, 0xFE, 0xFE)
    //   Block 1 (dim=4): {63.5f, -3.5f, 3.5f, -63.5f}
    //     -> absmax = 63.5f, scale = 0.5f (0x3F000000 -> LE: 00 00 00 3F)
    //     -> exact codes: {127, -7, 7, -127} (0x7F, 0xF9, 0x07, 0x81)
    const std::array<float, 8> vec_b = {-127.0f, -0.5f, -1.5f, -2.5f, 63.5f, -3.5f, 3.5f, -63.5f};
    const std::vector<std::uint8_t> golden_b = {
        0x53u,
        0x4Du,
        0x51u,
        0x38u, // "SMQ8"
        0x01u,
        0x00u, // version = 1
        0x00u,
        0x00u, // flags = 0
        0x02u,
        0x00u,
        0x00u,
        0x00u, // num_blocks = 2
        0x08u,
        0x00u,
        0x00u,
        0x00u, // total_dim = 8
        0x01u,
        0x00u,
        0x00u,
        0x00u, // count = 1
        0x00u,
        0x00u,
        0x00u,
        0x00u, // reserved = 0
        // block_dims = {4, 4}
        0x04u,
        0x00u,
        0x00u,
        0x00u,
        0x04u,
        0x00u,
        0x00u,
        0x00u,
        // scales = {1.0f, 0.5f} (IEEE-754 LE)
        0x00u,
        0x00u,
        0x80u,
        0x3Fu,
        0x00u,
        0x00u,
        0x00u,
        0x3Fu,
        // codes = {-127, 0, -2, -2, 127, -7, 7, -127}
        0x81u,
        0x00u,
        0xFEu,
        0xFEu,
        0x7Fu,
        0xF9u,
        0x07u,
        0x81u,
    };

    std::array<std::int8_t, 8> codes_b{};
    std::array<float, 2> scales_b{};
    assert(sq8.encode(vec_b, codes_b, scales_b));
    assert(std::bit_cast<std::uint32_t>(scales_b[0]) == 0x3F800000u);
    assert(std::bit_cast<std::uint32_t>(scales_b[1]) == 0x3F000000u);

    const std::vector<std::uint8_t> wire_b = sq8.to_bytes(codes_b, scales_b);
    assert(wire_b == golden_b);

    const SQ8Encoded parsed_b = SplitBlockSQ8::from_bytes(golden_b);
    assert(parsed_b.count == 1u);
    assert(parsed_b.config.num_blocks == 2u);
    assert(parsed_b.config.block_dims[0] == 4u);
    assert(parsed_b.config.block_dims[1] == 4u);
    assert(std::bit_cast<std::uint32_t>(parsed_b.scales[0]) == 0x3F800000u);
    assert(std::bit_cast<std::uint32_t>(parsed_b.scales[1]) == 0x3F000000u);
    const std::array<std::int8_t, 8> expected_codes_b = {-127, 0, -2, -2, 127, -7, 7, -127};
    assert(std::equal(parsed_b.codes.begin(), parsed_b.codes.end(), expected_codes_b.begin()));

    std::array<float, 8> decoded_b{};
    assert(sq8.decode(parsed_b.codes, parsed_b.scales, decoded_b));
    const std::array<float, 8> expected_decoded_b = {-127.0f, 0.0f,  -2.0f, -2.0f,
                                                     63.5f,   -3.5f, 3.5f,  -63.5f};
    for (std::size_t i = 0; i < 8; ++i)
        assert(decoded_b[i] == expected_decoded_b[i]);
}

// ============================================================================
// 2. Packed4 vs Unpacked FastScan Exact Ranking & Score Equivalence
// ============================================================================
void test_packed4_vs_unpacked_fastscan_equivalence() {
    struct Case {
        std::uint32_t dim;
        std::uint32_t m;
        std::uint32_t k;
        std::uint32_t seed;
    };
    const std::array<Case, 2> cases = {{
        {64u, 16u, 16u, 0xFA570064u},
        {384u, 96u, 16u, 0xFA570384u},
    }};

    constexpr std::uint32_t kTrain = 256u;
    constexpr std::uint32_t kDb = 257u; // Non-multiple of 8/16/32 to exercise every tail path.
    constexpr std::uint32_t kQueries = 16u;
    constexpr std::size_t kTopK = 20u;

    for (const auto& c : cases) {
        simeon::PQConfig cfg{.dim = c.dim, .m = c.m, .k = c.k, .seed = c.seed};
        const auto train_vecs = make_random_unit_vectors(kTrain, c.dim, c.seed + 1u);
        const auto db_vecs = make_random_unit_vectors(kDb, c.dim, c.seed + 2u);
        const auto query_vecs = make_random_unit_vectors(kQueries, c.dim, c.seed + 3u);

        simeon::ProductQuantizer pq(cfg);
        pq.train(train_vecs.data(), kTrain, 8u);

        std::vector<std::uint8_t> unpacked_codes(static_cast<std::size_t>(kDb) * c.m);
        pq.encode_batch(db_vecs.data(), kDb, unpacked_codes.data());

        std::vector<std::uint8_t> packed_codes(static_cast<std::size_t>(kDb) * (c.m / 2u));
        assert(simeon::pack_pq_codes_4bit(unpacked_codes.data(), packed_codes.data(), c.m, kDb));

        auto top_k_indices = [&](const std::vector<float>& scores) {
            std::vector<std::pair<float, std::uint32_t>> ranked(kDb);
            for (std::uint32_t i = 0; i < kDb; ++i)
                ranked[i] = {scores[i], i};
            std::partial_sort(ranked.begin(), ranked.begin() + kTopK, ranked.end(),
                              [](const auto& a, const auto& b) {
                                  if (a.first != b.first)
                                      return a.first > b.first;
                                  return a.second < b.second;
                              });
            std::vector<std::uint32_t> top(kTopK);
            for (std::size_t i = 0; i < kTopK; ++i)
                top[i] = ranked[i].second;
            return top;
        };

        for (std::uint32_t qi = 0; qi < kQueries; ++qi) {
            const float* q = query_vecs.data() + static_cast<std::size_t>(qi) * c.dim;
            simeon::PQInnerProductQuery ipq(pq, q);

            // Sentinel element at index kDb ensures neither path writes out of bounds.
            std::vector<float> unpacked_scores(kDb + 1u, -999.0f);
            std::vector<float> packed_scores(kDb + 1u, -999.0f);
            ipq.inner_product_batch_fastscan(unpacked_codes.data(), kDb, unpacked_scores.data());
            ipq.inner_product_batch_fastscan_packed4(packed_codes.data(), kDb,
                                                     packed_scores.data());

            assert(unpacked_scores[kDb] == -999.0f);
            assert(packed_scores[kDb] == -999.0f);

            for (std::uint32_t i = 0; i < kDb; ++i) {
                assert(std::isfinite(unpacked_scores[i]));
                assert(std::isfinite(packed_scores[i]));
                assert(std::fabs(unpacked_scores[i] - packed_scores[i]) <= 1e-5f);
            }

            const auto top_unpacked = top_k_indices(unpacked_scores);
            const auto top_packed = top_k_indices(packed_scores);
            assert(top_unpacked == top_packed);
        }
    }
}

// ============================================================================
// 3. Sustained Multi-Threaded Stress Test & Bounded Scratch Verification
// ============================================================================
void test_multithreaded_stress_and_determinism() {
    simeon::EncoderConfig raw_cfg = simeon::compact_retrieval_config();
    raw_cfg.feature_weighting = simeon::FeatureWeighting::Raw;
    raw_cfg.char_ngram_scope = simeon::CharNGramScope::WordBounded;
    raw_cfg.projection = simeon::ProjectionMode::Fwht;
    raw_cfg.sketch_dim = 1024u;
    raw_cfg.output_dim = 128u;
    const simeon::Encoder enc_raw(raw_cfg);

    simeon::EncoderConfig sqrt_cfg = raw_cfg;
    sqrt_cfg.feature_weighting = simeon::FeatureWeighting::SqrtTf;
    const simeon::Encoder enc_sqrt(sqrt_cfg);

    const simeon::StaticEmbedding static_emb = make_synthetic_static_embedding();

    // Build mixed inputs: normal docs, empty string, UTF-8 + embedded NUL bytes, and 128 KiB doc.
    std::string nul_utf8("caf\xC3\xA9", 5);
    nul_utf8.push_back('\0');
    nul_utf8.append("quantum\0vector\xE2\x80\x94retrieval", 26);

    std::string doc_128k;
    doc_128k.reserve(128u * 1024u + 128u);
    const std::string_view chunk =
        "quantum vector retrieval search embedding cafe\xCC\x81 resume\xCC\x81 stress document "
        "hybrid sphere encoder release gate alpha ";
    while (doc_128k.size() < 128u * 1024u)
        doc_128k.append(chunk);
    doc_128k.resize(128u * 1024u);

    const std::vector<std::string> inputs = {
        "quantum vector retrieval search embedding",
        "",
        nul_utf8,
        "!!! --- ??? @@@",
        "cafe\xCC\x81 re\xCC\x81sume\xCC\x81 na\xC3\xAFve hybrid sphere encoder",
        doc_128k,
    };

    const std::uint32_t d_enc = enc_raw.output_dim();
    const std::uint32_t d_stat = static_emb.dim();

    // Precompute single-threaded golden outputs for bit-exact comparison.
    std::vector<std::vector<float>> golden_raw(inputs.size(), std::vector<float>(d_enc, 0.0f));
    std::vector<std::vector<float>> golden_sqrt(inputs.size(), std::vector<float>(d_enc, 0.0f));
    std::vector<std::vector<float>> golden_stat(inputs.size(), std::vector<float>(d_stat, 0.0f));
    std::vector<bool> golden_stat_ok(inputs.size(), false);

    for (std::size_t i = 0; i < inputs.size(); ++i) {
        enc_raw.encode(inputs[i], golden_raw[i]);
        enc_sqrt.encode(inputs[i], golden_sqrt[i]);
        golden_stat_ok[i] = static_emb.encode(inputs[i], golden_stat[i]);
        assert_all_finite(golden_raw[i]);
        assert_all_finite(golden_sqrt[i]);
        assert_all_finite(golden_stat[i]);
    }

    constexpr std::size_t kThreads = 8u;
    constexpr std::size_t kItersPerThread = 1000u;
    std::atomic<std::size_t> mismatches{0u};

    auto worker = [&](std::size_t tid) {
        std::vector<float> out_raw(d_enc);
        std::vector<float> out_sqrt(d_enc);
        std::vector<float> out_stat(d_stat);

        for (std::size_t iter = 0; iter < kItersPerThread; ++iter) {
            // Exercise the pathological 128 KiB doc regularly (every 50 iters) and all other
            // mixed inputs across the remaining iterations.
            const std::size_t idx = ((iter + tid * 7u) % 50u == 0u)
                                        ? (inputs.size() - 1u)
                                        : ((iter + tid) % (inputs.size() - 1u));
            const std::string_view text = inputs[idx];

            enc_raw.encode(text, out_raw);
            enc_sqrt.encode(text, out_sqrt);
            const bool stat_ok = static_emb.encode(text, out_stat);

            if (std::memcmp(out_raw.data(), golden_raw[idx].data(),
                            static_cast<std::size_t>(d_enc) * sizeof(float)) != 0 ||
                std::memcmp(out_sqrt.data(), golden_sqrt[idx].data(),
                            static_cast<std::size_t>(d_enc) * sizeof(float)) != 0 ||
                stat_ok != golden_stat_ok[idx] ||
                std::memcmp(out_stat.data(), golden_stat[idx].data(),
                            static_cast<std::size_t>(d_stat) * sizeof(float)) != 0) {
                mismatches.fetch_add(1u, std::memory_order_relaxed);
            }
        }
    };

#if !defined(_WIN32)
    std::vector<std::thread> threads;
    threads.reserve(kThreads);
    for (std::size_t t = 0; t < kThreads; ++t)
        threads.emplace_back(worker, t);
    for (auto& th : threads)
        th.join();
#else
    // Avoid transient std::thread teardown of thread_local scratch on Windows MinGW/UCRT
    // (see commit 35b02ed); run the same determinism workload sequentially on _WIN32.
    worker(0u);
#endif

    assert(mismatches.load(std::memory_order_relaxed) == 0u);
}

// ============================================================================
// 4. Finite / Unit-Norm Contract for Encoder, StaticEmbedding, Adapters & Hybrid
// ============================================================================
void test_encoder_and_hybrid_finite_unit_norm_contract() {
    simeon::EncoderConfig ecfg = simeon::compact_retrieval_config();
    ecfg.sketch_dim = 512u;
    ecfg.output_dim = 64u;
    const simeon::Encoder encoder(ecfg);

    const simeon::StaticEmbedding static_emb = make_synthetic_static_embedding();

    const simeon::embed::HashedEncoderAdapter hashed_adapter(encoder);
    const simeon::embed::StaticTokenTableAdapter static_adapter(static_emb);
    const simeon::embed::HybridConcatEncoder hybrid(hashed_adapter, static_adapter, 0.45f);

    const std::uint32_t d_enc = encoder.output_dim();
    const std::uint32_t d_stat = static_emb.dim();
    const std::uint32_t d_hyb = hybrid.dim();
    assert(d_hyb == d_enc + d_stat);

    // Oversized input: 256 KiB containing normal words plus a 4 KiB unbroken token (>
    // max_word_chars).
    std::string oversized(4096u, 'z');
    oversized.push_back(' ');
    while (oversized.size() < 256u * 1024u)
        oversized.append("quantum vector retrieval search cafe\xCC\x81 hybrid sphere ");

    struct InputCase {
        std::string text;
        bool expect_hashed_nonzero;
        bool expect_static_nonzero;
    };
    const std::vector<InputCase> cases = {
        {"", false, false},                                               // empty
        {"quantum vector retrieval search", true, true},                  // normal ASCII
        {"cafe\xCC\x81 re\xCC\x81sume\xCC\x81 na\xC3\xAFve", true, true}, // UTF-8 combining marks
        {"\xCC\x81\xCC\x88\xCC\x80", false, false},        // standalone combining marks
        {"!!! --- ... ??? ;;; @@@ ### $$$", false, false}, // punctuation-only
        {oversized, true, true},                           // oversized 256 KiB
    };

    std::vector<float> v_raw(d_enc);
    std::vector<float> v_hashed(d_enc);
    std::vector<float> v_static(d_stat);
    std::vector<float> v_hybrid(d_hyb);

    for (const auto& c : cases) {
        // Raw Encoder::encode
        encoder.encode(c.text, v_raw);
        assert_all_finite(v_raw);
        bool raw_nonzero = false;
        for (float x : v_raw) {
            if (x != 0.0f)
                raw_nonzero = true;
        }
        if (raw_nonzero)
            assert_unit_norm(v_raw);
        else
            assert_all_zero(v_raw);

        // HashedEncoderAdapter::encode
        const bool ok_hashed = hashed_adapter.encode(c.text, v_hashed);
        if (c.expect_hashed_nonzero)
            assert(ok_hashed);
        if (ok_hashed)
            assert_unit_norm(v_hashed);
        else
            assert_all_zero(v_hashed);

        // StaticEmbedding::encode
        const bool ok_static = static_emb.encode(c.text, v_static);
        if (c.expect_static_nonzero)
            assert(ok_static);
        if (ok_static)
            assert_unit_norm(v_static);
        else
            assert_all_zero(v_static);

        // HybridConcatEncoder::encode
        const bool ok_hybrid = hybrid.encode(c.text, v_hybrid);
        assert(ok_hybrid == (ok_hashed || ok_static));
        if (ok_hybrid)
            assert_unit_norm(v_hybrid);
        else
            assert_all_zero(v_hybrid);
    }

    // Accent-stripping parity on UTF-8 combining marks: "cafe\xCC\x81" == "cafe" in
    // StaticEmbedding.
    std::vector<float> v_accented(d_stat);
    std::vector<float> v_plain(d_stat);
    assert(static_emb.encode("cafe\xCC\x81", v_accented));
    assert(static_emb.encode("cafe", v_plain));
    assert(std::memcmp(v_accented.data(), v_plain.data(),
                       static_cast<std::size_t>(d_stat) * sizeof(float)) == 0);
}

} // namespace

int main() {
    test_smq8_v1_golden_byte_vectors();
    test_packed4_vs_unpacked_fastscan_equivalence();
    test_multithreaded_stress_and_determinism();
    test_encoder_and_hybrid_finite_unit_norm_contract();
    std::printf("test_release_qualification: all passed\n");
    return 0;
}
