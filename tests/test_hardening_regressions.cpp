// Regression tests for P0 safety, deserialization, bounds, and NaN/Inf fixes.

#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

#include "simeon/fusion.hpp"
#include "simeon/persistent_homology.hpp"
#include "simeon/pmi.hpp"
#include "simeon/pq.hpp"
#include "simeon/prf.hpp"
#include "simeon/projection.hpp"
#include "simeon/static_embedding.hpp"

namespace {

void write_u32_le(std::string& out, std::uint32_t v) {
    char b[4];
    b[0] = static_cast<char>(v & 0xFFu);
    b[1] = static_cast<char>((v >> 8) & 0xFFu);
    b[2] = static_cast<char>((v >> 16) & 0xFFu);
    b[3] = static_cast<char>((v >> 24) & 0xFFu);
    out.append(b, 4);
}

void write_f32_le(std::string& out, float f) {
    std::uint32_t bits = 0;
    std::memcpy(&bits, &f, sizeof(bits));
    write_u32_le(out, bits);
}

void test_pmi_from_bytes_rejects_oom_and_nan() {
    // 16-byte header claiming huge vocab must throw without attempting giant reserve().
    {
        std::string buf("SMPMI001", 8);
        write_u32_le(buf, 64u);
        write_u32_le(buf, 0x3FFFFFFFu);
        bool threw = false;
        try {
            (void)simeon::PmiEmbeddings::from_bytes(buf);
        } catch (const std::invalid_argument&) {
            threw = true;
        }
        assert(threw);
    }

    // Valid header + vocab with NaN payload must be rejected.
    {
        std::string buf("SMPMI001", 8);
        write_u32_le(buf, 2u); // dim
        write_u32_le(buf, 1u); // vocab = 1
        write_u32_le(buf, 3u); // token len
        buf.append("foo");
        write_f32_le(buf, 1.0f);
        write_f32_le(buf, std::numeric_limits<float>::quiet_NaN());
        bool threw = false;
        try {
            (void)simeon::PmiEmbeddings::from_bytes(buf);
        } catch (const std::invalid_argument&) {
            threw = true;
        }
        assert(threw);
    }
}

void test_static_embedding_from_bytes_rejects_oom() {
    std::string buf("SMSTAT01", 8);
    write_u32_le(buf, 1u);       // version
    write_u32_le(buf, 64u);      // dim
    write_u32_le(buf, 1000000u); // vocab far larger than remaining payload
    write_u32_le(buf, 0u);       // flags
    write_u32_le(buf, 0u);       // unk_id
    write_u32_le(buf, 100u);     // max_word_chars
    std::span<const std::uint8_t> sp(reinterpret_cast<const std::uint8_t*>(buf.data()), buf.size());
    bool threw = false;
    try {
        (void)simeon::StaticEmbedding::from_bytes(sp);
    } catch (const std::runtime_error&) {
        threw = true;
    }
    assert(threw);
}

void test_pq_uninitialized_and_oob_codes() {
    simeon::ProductQuantizer pq({.dim = 16, .m = 4, .k = 8});
    assert(!pq.is_trained());
    assert(pq.codebooks().size() == 4u * 8u * 4u);
    assert(pq.codebooks().data() != nullptr);

    // Null training pointer must throw.
    bool threw = false;
    try {
        pq.train(nullptr, 16, 1);
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    assert(threw);

    // OOB code values (> k) must not read out of bounds on decode or ADC queries.
    const std::uint8_t bad_code[4] = {255u, 200u, 8u, 99u};
    std::vector<float> vec(16, 1.0f);
    pq.decode(bad_code, vec.data());
    for (float v : vec)
        assert(v == 0.0f);

    simeon::PQQuery q(pq, vec.data());
    assert(std::isfinite(q.distance_l2_sq(bad_code)));
    assert(std::isfinite(q.inner_product(bad_code)));

    simeon::PQInnerProductQuery ipq(pq, vec.data());
    assert(std::isfinite(ipq.inner_product(bad_code)));
}

void test_projection_entry_bounds_and_fwht_overflow() {
    simeon::Projection dense(8, 4, simeon::ProjectionMode::DenseGaussian, 42);
    assert(dense.entry(100, 0) == 0.0f);
    assert(dense.entry(0, 100) == 0.0f);

    simeon::Projection sjl(8, 4, simeon::ProjectionMode::SparseJL, 42);
    assert(sjl.entry(100, 0) == 0.0f);
    assert(sjl.entry(0, 100) == 0.0f);

    // sketch_dim > 2^31 must throw instead of infinite-looping in next_pow2.
    bool threw = false;
    try {
        simeon::Projection fwht(0x80000001u, 4, simeon::ProjectionMode::Fwht, 42);
        (void)fwht;
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    assert(threw);
}

void test_phss_bounds_and_nan_safety() {
    // Too-short similarity span returns gracefully without OOB on graph criteria.
    const std::vector<float> short_sims = {0.5f};
    simeon::PhssConfig lg_cfg;
    lg_cfg.criterion = simeon::PhssConfig::Criterion::LargestGap;
    auto r_short = simeon::phss_select_scale(short_sims, 5, lg_cfg);
    assert(r_short.selected_scale == 0.0f);

    // NaN/Inf similarities must not trigger UB or return NaN.
    const float nan = std::numeric_limits<float>::quiet_NaN();
    const float inf = std::numeric_limits<float>::infinity();
    const std::vector<float> bad_sims = {nan, inf, -inf};
    for (auto crit :
         {simeon::PhssConfig::Criterion::LargestGap,
          simeon::PhssConfig::Criterion::LargestGapApprox,
          simeon::PhssConfig::Criterion::MaxPersistence, simeon::PhssConfig::Criterion::Elbow}) {
        simeon::PhssConfig cfg;
        cfg.criterion = crit;
        auto r = simeon::phss_select_scale(bad_sims, 3, cfg);
        assert(std::isfinite(r.selected_scale));
    }
}

void test_prf_and_fusion_nan_and_null_safety() {
    const float nan = std::numeric_limits<float>::quiet_NaN();
    assert(simeon::n_terms_for_clarity(nan, 3, 10, 0.1f, 0.9f) == 3u);

    const std::vector<float> scores = {nan, 1.5f, nan, 2.5f, 0.5f};
    auto top = simeon::top_k(scores, 3);
    assert(top.size() == 3);
    assert(top[0].first == 3u);
    assert(top[1].first == 1u);
    assert(top[2].first == 4u);

    const simeon::Bm25Index* variants[2] = {nullptr, nullptr};
    std::vector<float> out(4, 9.0f);
    simeon::score_bm25_variants_rrf(variants, "hello", out);
    for (float v : out)
        assert(v == 0.0f);
}

} // namespace

int main() {
    test_pmi_from_bytes_rejects_oom_and_nan();
    test_static_embedding_from_bytes_rejects_oom();
    test_pq_uninitialized_and_oob_codes();
    test_projection_entry_bounds_and_fwht_overflow();
    test_phss_bounds_and_nan_safety();
    test_prf_and_fusion_nan_and_null_safety();
    return 0;
}
