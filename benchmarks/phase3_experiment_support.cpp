#include "phase3_experiment_support.hpp"

#include <algorithm>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstring>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_set>
#include <vector>

#include "simeon/detail/ascii.hpp"
#include "simeon/embed/token_table.hpp"
#include "simeon/hasher.hpp"
#include "simeon/pmi.hpp"
#include "simeon/simd.hpp"
#include "simeon/static_embedding.hpp"
#include "simeon/tokenizer.hpp"

namespace simeon::experiment {

namespace {

using Clock = std::chrono::steady_clock;

bool ranking_better(const std::pair<float, std::uint32_t>& a,
                    const std::pair<float, std::uint32_t>& b) noexcept {
    const bool fa = std::isfinite(a.first);
    const bool fb = std::isfinite(b.first);
    if (fa != fb)
        return fa;
    if (fa && a.first != b.first)
        return a.first > b.first;
    return a.second < b.second;
}

void retain_top(Ranking& ranking, std::pair<float, std::uint32_t> candidate, std::size_t depth) {
    if (!std::isfinite(candidate.first))
        candidate.first = -std::numeric_limits<float>::max();
    if (ranking.size() < depth) {
        ranking.push_back(candidate);
        if (ranking.size() == depth)
            std::make_heap(ranking.begin(), ranking.end(), ranking_better);
        return;
    }
    if (!ranking_better(candidate, ranking.front()))
        return;
    std::pop_heap(ranking.begin(), ranking.end(), ranking_better);
    ranking.back() = candidate;
    std::push_heap(ranking.begin(), ranking.end(), ranking_better);
}

std::uint32_t parse_u32_param(const VariantSpec& v, const std::string& key,
                              std::uint32_t fallback) {
    const auto it = v.parameters.find(key);
    if (it == v.parameters.end())
        return fallback;
    std::uint32_t parsed = 0;
    const auto& s = it->second;
    const auto [end, ec] = std::from_chars(s.data(), s.data() + s.size(), parsed, 10);
    if (ec != std::errc{} || end != s.data() + s.size())
        throw std::runtime_error("invalid uint32 parameter " + key + "=" + s);
    return parsed;
}

float parse_f32_param(const VariantSpec& v, const std::string& key, float fallback) {
    const auto it = v.parameters.find(key);
    if (it == v.parameters.end())
        return fallback;
    const float val = std::stof(it->second);
    if (!std::isfinite(val))
        throw std::runtime_error("non-finite float parameter " + key);
    return val;
}

bool parse_bool_param(const VariantSpec& v, const std::string& key, bool fallback) {
    const auto it = v.parameters.find(key);
    if (it == v.parameters.end())
        return fallback;
    if (it->second == "true" || it->second == "1")
        return true;
    if (it->second == "false" || it->second == "0")
        return false;
    throw std::runtime_error("invalid boolean parameter " + key + "=" + it->second);
}

VariantSpec strip_keys(const VariantSpec& v, const std::string& new_kind,
                       const std::unordered_set<std::string>& drop) {
    VariantSpec out;
    out.name = v.name;
    out.kind = new_kind;
    for (const auto& [k, val] : v.parameters) {
        if (drop.find(k) == drop.end())
            out.parameters.emplace(k, val);
    }
    return out;
}

void copy_isotropy(const geom::IsotropyStats& src, IsotropyDiagnostics& dst) noexcept {
    dst.mean_vector_l2 = src.mean_vector_l2;
    dst.rms_document_l2 = src.rms_document_l2;
    dst.anisotropy_ratio = src.anisotropy_ratio;
    dst.mean_coordinate_variance = src.mean_coordinate_variance;
    dst.coordinate_stddev_cv = src.coordinate_stddev_cv;
    dst.variance_effective_dimensions = src.variance_effective_dimensions;
    dst.variance_effective_fraction = src.variance_effective_fraction;
}

HashedIdf learn_fixture_idf(const Fixture& fixture, const HashedIdfEncoderConfig& cfg,
                            double& build_us) {
    std::vector<std::string_view> docs;
    docs.reserve(fixture.doc_texts.size());
    for (const auto& d : fixture.doc_texts)
        docs.emplace_back(d);
    const auto t0 = Clock::now();
    auto idf = HashedIdf::learn(docs, cfg.encoder, cfg.idf);
    build_us = std::chrono::duration<double, std::micro>(Clock::now() - t0).count();
    return idf;
}

} // namespace

// ---------------------------------------------------------------------------
// Track A: Subspace Whitening (Center / All-but-the-Top / Soft-ZCA)
// ---------------------------------------------------------------------------

SubspaceWhitenedConfig resolve_subspace_whitened_config(const VariantSpec& variant) {
    static const std::unordered_set<std::string> own = {
        "whitening_mode",        "whitening_rank",      "whitening_lambda",
        "whitening_power_iters", "whitening_l2_renorm",
    };
    SubspaceWhitenedConfig out;
    out.idf_encoder =
        resolve_hashed_idf_encoder_config(strip_keys(variant, "hashed_idf_encoder", own));

    const auto it = variant.parameters.find("whitening_mode");
    const std::string mode = it == variant.parameters.end() ? "low_rank_soft_zca" : it->second;
    if (mode == "none")
        out.whitening.mode = geom::WhiteningMode::None;
    else if (mode == "center_only")
        out.whitening.mode = geom::WhiteningMode::CenterOnly;
    else if (mode == "abtt")
        out.whitening.mode = geom::WhiteningMode::AllButTheTop;
    else if (mode == "low_rank_soft_zca")
        out.whitening.mode = geom::WhiteningMode::LowRankSoftZca;
    else if (mode == "full_soft_zca")
        out.whitening.mode = geom::WhiteningMode::FullSoftZca;
    else
        throw std::runtime_error("unknown whitening_mode: " + mode);

    out.whitening.rank = parse_u32_param(variant, "whitening_rank", 16);
    out.whitening.shrinkage_lambda = parse_f32_param(variant, "whitening_lambda", 0.05f);
    out.whitening.power_iters = parse_u32_param(variant, "whitening_power_iters", 4);
    out.whitening.l2_renormalize = parse_bool_param(variant, "whitening_l2_renorm", true);
    return out;
}

EncoderRetrievalRun run_subspace_whitened_retrieval(const SubspaceWhitenedConfig& config,
                                                    const Fixture& fixture,
                                                    std::size_t retrieval_depth) {
    EncoderRetrievalRun run;
    double idf_us = 0.0;
    const HashedIdf idf = learn_fixture_idf(fixture, config.idf_encoder, idf_us);
    EncoderConfig enc_cfg = config.idf_encoder.encoder;
    enc_cfg.hashed_idf = &idf;
    Encoder enc(enc_cfg);

    const std::uint32_t dim = enc.output_dim();
    run.output_dim = dim;
    const std::size_t n_docs = fixture.doc_texts.size();
    const std::size_t n_queries = fixture.query_texts.size();
    const std::size_t depth = std::min(retrieval_depth, n_docs);

    std::vector<std::string_view> doc_views(n_docs);
    for (std::size_t i = 0; i < n_docs; ++i)
        doc_views[i] = fixture.doc_texts[i];
    std::vector<float> doc_vecs(n_docs * dim);
    const auto td0 = Clock::now();
    enc.encode_batch(doc_views, doc_vecs.data());
    run.document_encode_us = std::chrono::duration<double, std::micro>(Clock::now() - td0).count();

    const auto tw0 = Clock::now();
    const auto whitener = geom::SubspaceWhitener::fit(doc_vecs, dim, config.whitening);
    const double fit_us = std::chrono::duration<double, std::micro>(Clock::now() - tw0).count();
    run.artifact_build_us = idf_us + fit_us;
    run.artifact_bytes = idf.storage_bytes() + whitener.artifact_bytes();

    const auto tdt0 = Clock::now();
    whitener.apply_batch_inplace(doc_vecs.data(), n_docs);
    run.document_encode_us +=
        std::chrono::duration<double, std::micro>(Clock::now() - tdt0).count();

    copy_isotropy(geom::compute_isotropy_stats(doc_vecs, dim), run.isotropy);

    std::vector<std::string_view> q_views(n_queries);
    for (std::size_t i = 0; i < n_queries; ++i)
        q_views[i] = fixture.query_texts[i];
    std::vector<float> q_vecs(n_queries * dim);
    const auto tq0 = Clock::now();
    enc.encode_batch(q_views, q_vecs.data());
    whitener.apply_batch_inplace(q_vecs.data(), n_queries);
    run.query_encode_us = std::chrono::duration<double, std::micro>(Clock::now() - tq0).count();

    run.rankings.resize(n_queries);
    for (auto& r : run.rankings)
        r.reserve(depth);

    const auto ts0 = Clock::now();
    for (std::size_t q = 0; q < n_queries; ++q) {
        const float* qv = q_vecs.data() + q * dim;
        std::size_t d = 0;
        for (; d + 4 <= n_docs; d += 4) {
            float s4[4];
            const float* base = doc_vecs.data() + d * dim;
            simd::dot4(qv, base, base + dim, base + 2 * dim, base + 3 * dim, s4, dim);
            for (std::size_t l = 0; l < 4; ++l)
                retain_top(run.rankings[q], {s4[l], static_cast<std::uint32_t>(d + l)}, depth);
        }
        for (; d < n_docs; ++d) {
            const float s = simd::dot(qv, doc_vecs.data() + d * dim, dim);
            retain_top(run.rankings[q], {s, static_cast<std::uint32_t>(d)}, depth);
        }
        std::sort(run.rankings[q].begin(), run.rankings[q].end(), ranking_better);
    }
    run.score_us = std::chrono::duration<double, std::micro>(Clock::now() - ts0).count();
    run.peak_working_bytes =
        (n_docs + n_queries) * static_cast<std::uint64_t>(dim) * sizeof(float) +
        n_queries * depth * sizeof(Ranking::value_type);
    return run;
}

// ---------------------------------------------------------------------------
// Track C: Lorentz Hyperboloid & Product S x H
// ---------------------------------------------------------------------------

ManifoldGeometryConfig resolve_manifold_geometry_config(const VariantSpec& variant) {
    static const std::unordered_set<std::string> own = {
        "manifold_kind", "curvature",   "tangent_scale",  "log_radial",
        "sphere_dim",    "lorentz_dim", "lorentz_weight",
    };
    ManifoldGeometryConfig out;
    out.idf_encoder =
        resolve_hashed_idf_encoder_config(strip_keys(variant, "hashed_idf_encoder", own));

    const auto it = variant.parameters.find("manifold_kind");
    const std::string mk = it == variant.parameters.end() ? "lorentz" : it->second;
    if (mk == "lorentz")
        out.manifold = Phase3ManifoldKind::Lorentz;
    else if (mk == "product_sphere_lorentz")
        out.manifold = Phase3ManifoldKind::ProductSphereLorentz;
    else
        throw std::runtime_error("unknown manifold_kind: " + mk);

    out.curvature = parse_f32_param(variant, "curvature", 1.0f);
    out.tangent_scale = parse_f32_param(variant, "tangent_scale", 0.5f);
    out.log_radial = parse_bool_param(variant, "log_radial", true);
    out.sphere_dim = parse_u32_param(variant, "sphere_dim", 256);
    out.lorentz_dim = parse_u32_param(variant, "lorentz_dim", 128);
    out.lorentz_weight = std::clamp(parse_f32_param(variant, "lorentz_weight", 0.15f), 0.0f, 1.0f);
    return out;
}

EncoderRetrievalRun run_manifold_geometry_retrieval(const ManifoldGeometryConfig& config,
                                                    const Fixture& fixture,
                                                    std::size_t retrieval_depth) {
    EncoderRetrievalRun run;
    double idf_us = 0.0;
    const HashedIdf idf = learn_fixture_idf(fixture, config.idf_encoder, idf_us);
    run.artifact_build_us = idf_us;
    run.artifact_bytes = idf.storage_bytes();

    const std::size_t n_docs = fixture.doc_texts.size();
    const std::size_t n_queries = fixture.query_texts.size();
    const std::size_t depth = std::min(retrieval_depth, n_docs);

    auto map_tangent_to_lorentz = [&](const float* raw, std::uint32_t sdim, float* dst) {
        double norm_sq = 0.0;
        for (std::uint32_t d = 0; d < sdim; ++d)
            norm_sq += static_cast<double>(raw[d]) * raw[d];
        const double raw_norm = std::sqrt(norm_sq);
        float eff_scale = config.tangent_scale;
        if (config.log_radial && raw_norm > 1e-12) {
            eff_scale =
                static_cast<float>((std::log1p(raw_norm) * config.tangent_scale) / raw_norm);
        }
        geom::LorentzHyperboloid::exp_map_zero(raw, sdim, dst, config.curvature, eff_scale);
    };

    if (config.manifold == Phase3ManifoldKind::Lorentz) {
        const std::uint32_t ambient_dim = config.idf_encoder.encoder.output_dim;
        if (ambient_dim < 2)
            throw std::runtime_error("lorentz manifold requires output_dim >= 2");
        const std::uint32_t spatial_dim = ambient_dim - 1;
        EncoderConfig raw_cfg = config.idf_encoder.encoder;
        raw_cfg.output_dim = spatial_dim;
        raw_cfg.l2_normalize = false;
        raw_cfg.hashed_idf = &idf;
        Encoder enc(raw_cfg);

        run.output_dim = ambient_dim;
        std::vector<float> doc_vecs(n_docs * ambient_dim);
        std::vector<float> tmp(spatial_dim);
        const auto td0 = Clock::now();
        for (std::size_t i = 0; i < n_docs; ++i) {
            enc.encode(fixture.doc_texts[i], tmp.data());
            map_tangent_to_lorentz(tmp.data(), spatial_dim, doc_vecs.data() + i * ambient_dim);
        }
        run.document_encode_us =
            std::chrono::duration<double, std::micro>(Clock::now() - td0).count();
        copy_isotropy(geom::compute_isotropy_stats(doc_vecs, ambient_dim), run.isotropy);

        std::vector<float> q_vecs(n_queries * ambient_dim);
        const auto tq0 = Clock::now();
        for (std::size_t i = 0; i < n_queries; ++i) {
            enc.encode(fixture.query_texts[i], tmp.data());
            map_tangent_to_lorentz(tmp.data(), spatial_dim, q_vecs.data() + i * ambient_dim);
        }
        run.query_encode_us = std::chrono::duration<double, std::micro>(Clock::now() - tq0).count();

        run.rankings.resize(n_queries);
        for (auto& r : run.rankings)
            r.reserve(depth);

        const auto ts0 = Clock::now();
        for (std::size_t q = 0; q < n_queries; ++q) {
            const float* qv = q_vecs.data() + q * ambient_dim;
            std::size_t d = 0;
            for (; d + 4 <= n_docs; d += 4) {
                float s4[4];
                const float* base = doc_vecs.data() + d * ambient_dim;
                geom::LorentzHyperboloid::similarity4(qv, base, base + ambient_dim,
                                                      base + 2 * ambient_dim,
                                                      base + 3 * ambient_dim, s4, ambient_dim);
                for (std::size_t l = 0; l < 4; ++l)
                    retain_top(run.rankings[q], {s4[l], static_cast<std::uint32_t>(d + l)}, depth);
            }
            for (; d < n_docs; ++d) {
                const float s = geom::LorentzHyperboloid::similarity(
                    qv, doc_vecs.data() + d * ambient_dim, ambient_dim);
                retain_top(run.rankings[q], {s, static_cast<std::uint32_t>(d)}, depth);
            }
            std::sort(run.rankings[q].begin(), run.rankings[q].end(), ranking_better);
        }
        run.score_us = std::chrono::duration<double, std::micro>(Clock::now() - ts0).count();
        run.peak_working_bytes =
            (n_docs + n_queries) * static_cast<std::uint64_t>(ambient_dim) * sizeof(float) +
            n_queries * depth * sizeof(Ranking::value_type);
        return run;
    }

    if (config.sphere_dim == 0 || config.lorentz_dim < 2)
        throw std::runtime_error("product_sphere_lorentz requires sphere_dim>0, lorentz_dim>=2");
    const std::uint32_t total_dim = config.sphere_dim + config.lorentz_dim;
    if (total_dim > config.idf_encoder.encoder.output_dim)
        throw std::runtime_error("product_sphere_lorentz exceeds declared output_dim budget");
    const std::uint32_t h_spatial = config.lorentz_dim - 1;

    EncoderConfig s_cfg = config.idf_encoder.encoder;
    s_cfg.output_dim = config.sphere_dim;
    s_cfg.l2_normalize = true;
    s_cfg.hashed_idf = &idf;
    Encoder s_enc(s_cfg);

    EncoderConfig h_cfg = config.idf_encoder.encoder;
    h_cfg.output_dim = h_spatial;
    h_cfg.l2_normalize = false;
    h_cfg.projection_seed = config.idf_encoder.encoder.projection_seed ^ 0x517CC1B727220A95ULL;
    h_cfg.hashed_idf = &idf;
    Encoder h_enc(h_cfg);

    const geom::ProductFactor factors[2] = {
        {.kind = geom::FactorKind::Spherical,
         .offset = 0,
         .dim = config.sphere_dim,
         .weight = 1.0f - config.lorentz_weight,
         .curvature = 1.0f},
        {.kind = geom::FactorKind::Lorentz,
         .offset = config.sphere_dim,
         .dim = config.lorentz_dim,
         .weight = config.lorentz_weight,
         .curvature = config.curvature},
    };

    run.output_dim = total_dim;
    std::vector<float> doc_vecs(n_docs * total_dim);
    std::vector<float> h_tmp(h_spatial);
    const auto td0 = Clock::now();
    for (std::size_t i = 0; i < n_docs; ++i) {
        float* dst = doc_vecs.data() + i * total_dim;
        s_enc.encode(fixture.doc_texts[i], dst);
        h_enc.encode(fixture.doc_texts[i], h_tmp.data());
        map_tangent_to_lorentz(h_tmp.data(), h_spatial, dst + config.sphere_dim);
    }
    run.document_encode_us = std::chrono::duration<double, std::micro>(Clock::now() - td0).count();
    copy_isotropy(geom::compute_isotropy_stats(doc_vecs, total_dim), run.isotropy);

    std::vector<float> q_vecs(n_queries * total_dim);
    const auto tq0 = Clock::now();
    for (std::size_t i = 0; i < n_queries; ++i) {
        float* dst = q_vecs.data() + i * total_dim;
        s_enc.encode(fixture.query_texts[i], dst);
        h_enc.encode(fixture.query_texts[i], h_tmp.data());
        map_tangent_to_lorentz(h_tmp.data(), h_spatial, dst + config.sphere_dim);
    }
    run.query_encode_us = std::chrono::duration<double, std::micro>(Clock::now() - tq0).count();

    run.rankings.resize(n_queries);
    for (auto& r : run.rankings)
        r.reserve(depth);

    const auto ts0 = Clock::now();
    for (std::size_t q = 0; q < n_queries; ++q) {
        const float* qv = q_vecs.data() + q * total_dim;
        for (std::size_t d = 0; d < n_docs; ++d) {
            const float s = geom::product_similarity(qv, doc_vecs.data() + d * total_dim, factors);
            retain_top(run.rankings[q], {s, static_cast<std::uint32_t>(d)}, depth);
        }
        std::sort(run.rankings[q].begin(), run.rankings[q].end(), ranking_better);
    }
    run.score_us = std::chrono::duration<double, std::micro>(Clock::now() - ts0).count();
    run.peak_working_bytes =
        (n_docs + n_queries) * static_cast<std::uint64_t>(total_dim) * sizeof(float) +
        n_queries * depth * sizeof(Ranking::value_type);
    return run;
}

// ---------------------------------------------------------------------------
// Track D: TokenTable (PMI spectral or SMSTAT01) & Hybrid Unlearned x Table
// ---------------------------------------------------------------------------

TokenTableHybridConfig resolve_token_table_hybrid_config(const VariantSpec& variant) {
    static const std::unordered_set<std::string> own = {
        "static_model_path",
        "table_dim",
        "pmi_max_vocab",
        "pmi_min_count",
        "pmi_window",
        "pmi_temper_alpha",
        "table_whiten_rank",
        "table_whiten_lambda",
        "pmi_whiten_rank",
        "pmi_whiten_lambda",
        "table_weight",
        "use_sif",
        "sif_a",
    };
    TokenTableHybridConfig out;
    out.require_pure_static = (variant.kind == "static_embedding");
    out.idf_encoder =
        resolve_hashed_idf_encoder_config(strip_keys(variant, "hashed_idf_encoder", own));
    if (const auto it = variant.parameters.find("static_model_path");
        it != variant.parameters.end())
        out.static_model_path = it->second;
    if (out.require_pure_static && out.static_model_path.empty()) {
        throw std::runtime_error(
            "static_embedding variant requires non-empty static_model_path (no corpus stats)");
    }
    out.table_dim = parse_u32_param(variant, "table_dim", 128);
    out.pmi_max_vocab = parse_u32_param(variant, "pmi_max_vocab", 8192);
    out.pmi_min_count = parse_u32_param(variant, "pmi_min_count", 3);
    out.pmi_window = parse_u32_param(variant, "pmi_window", 5);
    out.pmi_temper_alpha = parse_f32_param(variant, "pmi_temper_alpha", 0.0f);
    out.table_whiten_rank = parse_u32_param(variant, "table_whiten_rank",
                                            parse_u32_param(variant, "pmi_whiten_rank", 0));
    out.table_whiten_lambda = parse_f32_param(variant, "table_whiten_lambda",
                                              parse_f32_param(variant, "pmi_whiten_lambda", 0.05f));
    out.table_weight =
        std::clamp(parse_f32_param(variant, "table_weight", out.require_pure_static ? 1.0f : 0.25f),
                   0.0f, 1.0f);
    out.use_sif = parse_bool_param(variant, "use_sif", false);
    out.sif_a = parse_f32_param(variant, "sif_a", 1.0e-3f);
    return out;
}

EncoderRetrievalRun run_token_table_hybrid_retrieval(const TokenTableHybridConfig& config,
                                                     const Fixture& fixture,
                                                     std::size_t retrieval_depth) {
    EncoderRetrievalRun run;
    const std::size_t n_docs = fixture.doc_texts.size();
    const std::size_t n_queries = fixture.query_texts.size();
    const std::size_t depth = std::min(retrieval_depth, n_docs);

    const std::uint32_t total_dim = config.idf_encoder.encoder.output_dim;
    const bool pure_table = config.require_pure_static || (config.table_dim >= total_dim) ||
                            (config.table_weight >= 1.0f);
    const std::uint32_t unlearned_dim = pure_table ? 0u : (total_dim - config.table_dim);

    double idf_us = 0.0;
    std::optional<HashedIdf> idf;
    std::optional<Encoder> u_enc;
    std::uint64_t artifact_bytes = 0;
    if (unlearned_dim > 0) {
        HashedIdfEncoderConfig u_cfg = config.idf_encoder;
        u_cfg.encoder.output_dim = unlearned_dim;
        idf.emplace(learn_fixture_idf(fixture, u_cfg, idf_us));
        u_cfg.encoder.hashed_idf = &*idf;
        u_enc.emplace(u_cfg.encoder);
        artifact_bytes += idf->storage_bytes();
    }

    std::optional<StaticEmbedding> static_tbl;
    std::optional<PmiEmbeddings> pmi_tbl;
    std::optional<embed::TokenFrequencies> freqs;
    double table_build_us = 0.0;
    std::uint32_t actual_table_dim = 0;

    if (!config.static_model_path.empty()) {
        const auto t0 = Clock::now();
        static_tbl.emplace(StaticEmbedding::load(config.static_model_path));
        table_build_us = std::chrono::duration<double, std::micro>(Clock::now() - t0).count();
        actual_table_dim = static_tbl->dim();
        // Include int8 weights, float scales, and conservative vocab/index overhead.
        artifact_bytes += static_cast<std::uint64_t>(static_tbl->vocab_size()) *
                          (static_cast<std::uint64_t>(actual_table_dim) + 4u + 24u);
    } else {
        std::vector<std::string_view> docs;
        docs.reserve(n_docs);
        for (const auto& d : fixture.doc_texts)
            docs.emplace_back(d);
        PmiConfig pcfg;
        pcfg.target_rank = config.table_dim;
        pcfg.max_vocab_size = config.pmi_max_vocab;
        pcfg.min_token_count = config.pmi_min_count;
        pcfg.window_size = config.pmi_window;
        const auto t0 = Clock::now();
        pmi_tbl.emplace(PmiEmbeddings::learn(docs, pcfg));
        if (config.pmi_temper_alpha != 0.0f)
            pmi_tbl->temper_spectrum(config.pmi_temper_alpha);
        if (config.use_sif)
            freqs.emplace(embed::TokenFrequencies::from_corpus(docs));
        table_build_us = std::chrono::duration<double, std::micro>(Clock::now() - t0).count();
        actual_table_dim = pmi_tbl->dim();
        // Account for exact serialized PMI artifact size (rows + vocab strings).
        artifact_bytes += pmi_tbl->serialize().size();
    }

    const std::uint32_t out_dim = unlearned_dim + actual_table_dim;
    if (!config.require_pure_static && out_dim > total_dim) {
        throw std::runtime_error(
            "token_table_hybrid: unlearned_dim + actual_table_dim exceeds declared output_dim");
    }
    run.output_dim = out_dim;

    const float w_tbl = config.table_weight;
    const float scale_u = std::sqrt(std::max(0.0f, 1.0f - w_tbl));
    const float scale_t = std::sqrt(w_tbl);
    const auto pool_mode = config.use_sif ? embed::TokenPoolMode::Sif : embed::TokenPoolMode::Mean;

    // Encode table block separately so we can optionally whiten ONLY the anisotropic PMI block.
    std::vector<float> doc_table(n_docs * actual_table_dim, 0.0f);
    std::vector<float> q_table(n_queries * actual_table_dim, 0.0f);
    auto encode_table = [&](std::string_view text, float* dst) {
        if (static_tbl.has_value()) {
            embed::StaticTokenTableAdapter adapter(*static_tbl);
            (void)adapter.encode(text, std::span<float>(dst, actual_table_dim));
        } else if (pmi_tbl.has_value()) {
            embed::PmiTokenTableAdapter adapter(*pmi_tbl, freqs.has_value() ? &*freqs : nullptr,
                                                pool_mode, config.sif_a);
            (void)adapter.encode(text, std::span<float>(dst, actual_table_dim));
        }
    };

    const auto td0 = Clock::now();
    for (std::size_t i = 0; i < n_docs; ++i)
        encode_table(fixture.doc_texts[i], doc_table.data() + i * actual_table_dim);

    std::optional<geom::SubspaceWhitener> table_whitener;
    double whiten_fit_us = 0.0;
    if (config.table_whiten_rank > 0 && !config.require_pure_static) {
        geom::WhiteningConfig wcfg;
        wcfg.mode = geom::WhiteningMode::LowRankSoftZca;
        wcfg.rank = config.table_whiten_rank;
        wcfg.shrinkage_lambda = config.table_whiten_lambda;
        wcfg.l2_renormalize = true;
        const auto tw0 = Clock::now();
        table_whitener.emplace(geom::SubspaceWhitener::fit(doc_table, actual_table_dim, wcfg));
        whiten_fit_us = std::chrono::duration<double, std::micro>(Clock::now() - tw0).count();
        artifact_bytes += table_whitener->artifact_bytes();
        table_whitener->apply_batch_inplace(doc_table.data(), n_docs);
    }

    run.artifact_build_us = idf_us + table_build_us + whiten_fit_us;
    run.artifact_bytes = artifact_bytes;

    std::vector<float> doc_vecs(n_docs * out_dim, 0.0f);
    for (std::size_t i = 0; i < n_docs; ++i) {
        float* dst = doc_vecs.data() + i * out_dim;
        if (u_enc.has_value()) {
            u_enc->encode(fixture.doc_texts[i], dst);
            for (std::uint32_t j = 0; j < unlearned_dim; ++j)
                dst[j] *= scale_u;
        }
        const float* tsrc = doc_table.data() + i * actual_table_dim;
        for (std::uint32_t j = 0; j < actual_table_dim; ++j)
            dst[unlearned_dim + j] = tsrc[j] * scale_t;
        simd::l2_normalize(dst, out_dim);
    }
    run.document_encode_us =
        std::chrono::duration<double, std::micro>(Clock::now() - td0).count() - whiten_fit_us;
    copy_isotropy(geom::compute_isotropy_stats(doc_vecs, out_dim), run.isotropy);

    std::vector<float> q_vecs(n_queries * out_dim, 0.0f);
    const auto tq0 = Clock::now();
    for (std::size_t i = 0; i < n_queries; ++i) {
        float* tdst = q_table.data() + i * actual_table_dim;
        encode_table(fixture.query_texts[i], tdst);
        if (table_whitener.has_value())
            table_whitener->apply_inplace(tdst);
        float* dst = q_vecs.data() + i * out_dim;
        if (u_enc.has_value()) {
            u_enc->encode(fixture.query_texts[i], dst);
            for (std::uint32_t j = 0; j < unlearned_dim; ++j)
                dst[j] *= scale_u;
        }
        for (std::uint32_t j = 0; j < actual_table_dim; ++j)
            dst[unlearned_dim + j] = tdst[j] * scale_t;
        simd::l2_normalize(dst, out_dim);
    }
    run.query_encode_us = std::chrono::duration<double, std::micro>(Clock::now() - tq0).count();

    run.rankings.resize(n_queries);
    for (auto& r : run.rankings)
        r.reserve(depth);

    const auto ts0 = Clock::now();
    for (std::size_t q = 0; q < n_queries; ++q) {
        const float* qv = q_vecs.data() + q * out_dim;
        std::size_t d = 0;
        for (; d + 4 <= n_docs; d += 4) {
            float s4[4];
            const float* base = doc_vecs.data() + d * out_dim;
            simd::dot4(qv, base, base + out_dim, base + 2 * out_dim, base + 3 * out_dim, s4,
                       out_dim);
            for (std::size_t l = 0; l < 4; ++l)
                retain_top(run.rankings[q], {s4[l], static_cast<std::uint32_t>(d + l)}, depth);
        }
        for (; d < n_docs; ++d) {
            const float s = simd::dot(qv, doc_vecs.data() + d * out_dim, out_dim);
            retain_top(run.rankings[q], {s, static_cast<std::uint32_t>(d)}, depth);
        }
        std::sort(run.rankings[q].begin(), run.rankings[q].end(), ranking_better);
    }
    run.score_us = std::chrono::duration<double, std::micro>(Clock::now() - ts0).count();
    run.peak_working_bytes = (n_docs + n_queries) *
                                 static_cast<std::uint64_t>(out_dim + actual_table_dim) *
                                 sizeof(float) +
                             n_queries * depth * sizeof(Ranking::value_type);
    return run;
}

// ---------------------------------------------------------------------------
// Phase 4 Shared Float-FWHT + Feature-Count Helpers (Tracks 1 & 3)
// ---------------------------------------------------------------------------

namespace {

inline std::uint64_t sm64_mix(std::uint64_t x) noexcept {
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}

struct FloatFwht {
    std::uint32_t sketch_dim = 0;
    std::uint32_t output_dim = 0;
    float scale = 1.0f;
    std::vector<float> signs;
    std::vector<std::uint32_t> sample;

    FloatFwht(std::uint32_t sdim, std::uint32_t odim, std::uint64_t seed)
        : sketch_dim(sdim), output_dim(odim) {
        if (sdim == 0 || (sdim & (sdim - 1u)) != 0 || odim == 0 || odim > sdim)
            throw std::invalid_argument("FloatFwht: sketch_dim must be pow2 >= output_dim > 0");
        scale = 1.0f / std::sqrt(static_cast<float>(odim));
        signs.resize(sdim);
        std::uint64_t rng = sm64_mix(seed ^ 0x9E3779B97F4A7C15ULL);
        for (std::uint32_t i = 0; i < sdim; ++i) {
            rng = sm64_mix(rng + i);
            signs[i] = (rng & 1ULL) ? -1.0f : 1.0f;
        }
        std::vector<std::uint32_t> idx(sdim);
        for (std::uint32_t i = 0; i < sdim; ++i)
            idx[i] = i;
        std::uint64_t srng = sm64_mix(seed ^ 0xBF58476D1CE4E5B9ULL);
        sample.resize(odim);
        for (std::uint32_t i = 0; i < odim; ++i) {
            srng = sm64_mix(srng + i);
            const std::uint32_t j = i + static_cast<std::uint32_t>(srng % (sdim - i));
            std::swap(idx[i], idx[j]);
            sample[i] = idx[i];
        }
    }

    void project(std::vector<float>& buf, float* out) const noexcept {
        for (std::uint32_t i = 0; i < sketch_dim; ++i)
            buf[i] *= signs[i];
        for (std::uint32_t h = 1; h < sketch_dim; h <<= 1) {
            for (std::uint32_t i = 0; i < sketch_dim; i += (h << 1)) {
                for (std::uint32_t j = i; j < i + h; ++j) {
                    const float x = buf[j];
                    const float y = buf[j + h];
                    buf[j] = x + y;
                    buf[j + h] = x - y;
                }
            }
        }
        for (std::uint32_t i = 0; i < output_dim; ++i)
            out[i] = buf[sample[i]] * scale;
    }
};

struct FeatureKey {
    std::uint64_t hash;
    bool is_char;
    bool operator==(const FeatureKey&) const noexcept = default;
};

struct FeatureKeyHash {
    std::size_t operator()(const FeatureKey& k) const noexcept {
        return static_cast<std::size_t>(k.hash ^ (k.is_char ? 0x9E3779B97F4A7C15ULL : 0ULL));
    }
};

struct FeatureEntry {
    std::uint32_t tf = 0;
    float token_weight = 1.0f;
};

struct FeatureCountSink final : NGramEmitter {
    std::uint64_t seed;
    HashFamily family;
    std::unordered_map<FeatureKey, FeatureEntry, FeatureKeyHash> counts;
    std::uint32_t total_tokens = 0;

    FeatureCountSink(std::uint64_t s, HashFamily f) : seed(s), family(f) {}

    void on_token(std::string_view token, float weight) override {
        const std::uint64_t h = hash64(token, seed, family);
        const FeatureKey key{h, weight > 0.75f};
        auto& entry = counts[key];
        ++entry.tf;
        entry.token_weight = weight;
        ++total_tokens;
    }
};

TokenizerConfig make_tok_cfg(const EncoderConfig& cfg) {
    TokenizerConfig tc{};
    tc.ngram_min = cfg.ngram_min;
    tc.ngram_max = cfg.ngram_max;
    tc.emit_char =
        (cfg.ngram_mode == NGramMode::CharOnly || cfg.ngram_mode == NGramMode::CharAndWord ||
         cfg.ngram_mode == NGramMode::CharSubword);
    tc.emit_word =
        (cfg.ngram_mode == NGramMode::WordOnly || cfg.ngram_mode == NGramMode::CharAndWord);
    tc.char_ngram_scope = cfg.char_ngram_scope;
    return tc;
}

std::string maybe_lower(std::string_view text, TextNormalization norm) {
    std::string out(text);
    if (norm == TextNormalization::AsciiLower) {
        for (char& c : out)
            c = static_cast<char>(detail::ascii_tolower(static_cast<unsigned char>(c)));
    }
    return out;
}

} // namespace

// ---------------------------------------------------------------------------
// Phase 4 Track 1: Asymmetric BM25 Inner-Product Sketch (1 extra float avgdl)
// ---------------------------------------------------------------------------

Bm25SketchConfig resolve_bm25_sketch_config(const VariantSpec& variant) {
    static const std::unordered_set<std::string> own = {
        "bm25_k1",
        "bm25_b",
        "l2_normalize_docs",
        "query_binary_tf",
    };
    Bm25SketchConfig out;
    out.idf_encoder =
        resolve_hashed_idf_encoder_config(strip_keys(variant, "hashed_idf_encoder", own));
    out.k1 = parse_f32_param(variant, "bm25_k1", 1.5f);
    out.b = parse_f32_param(variant, "bm25_b", 0.35f);
    out.l2_normalize_docs = parse_bool_param(variant, "l2_normalize_docs", false);
    out.query_binary_tf = parse_bool_param(variant, "query_binary_tf", true);
    return out;
}

EncoderRetrievalRun run_bm25_sketch_retrieval(const Bm25SketchConfig& config,
                                              const Fixture& fixture, std::size_t retrieval_depth) {
    EncoderRetrievalRun run;
    double idf_us = 0.0;
    const HashedIdf idf = learn_fixture_idf(fixture, config.idf_encoder, idf_us);

    const EncoderConfig& ecfg = config.idf_encoder.encoder;
    const TokenizerConfig tok_cfg = make_tok_cfg(ecfg);
    const std::uint32_t sdim = ecfg.sketch_dim;
    const std::uint32_t odim = ecfg.output_dim;
    const std::uint32_t mask = sdim - 1u;
    const FloatFwht fwht(sdim, odim, ecfg.projection_seed);

    const std::size_t n_docs = fixture.doc_texts.size();
    const std::size_t n_queries = fixture.query_texts.size();
    const std::size_t depth = std::min(retrieval_depth, n_docs);

    // Compute avgdl (1 extra float beyond HashedIdf).
    const auto ta0 = Clock::now();
    std::uint64_t total_dl = 0;
    for (std::size_t i = 0; i < n_docs; ++i) {
        const std::string norm = maybe_lower(fixture.doc_texts[i], ecfg.text_normalization);
        FeatureCountSink sink(ecfg.hash_seed, ecfg.hash);
        tokenize(norm, tok_cfg, sink);
        total_dl += sink.total_tokens;
    }
    const float avgdl =
        n_docs > 0 ? std::max(1.0f, static_cast<float>(total_dl) / static_cast<float>(n_docs))
                   : 1.0f;
    const double avgdl_us = std::chrono::duration<double, std::micro>(Clock::now() - ta0).count();

    run.output_dim = odim;
    run.artifact_build_us = idf_us + avgdl_us;
    run.artifact_bytes = idf.storage_bytes() + sizeof(float); // 128 KiB + 4B avgdl

    std::vector<float> doc_vecs(n_docs * odim, 0.0f);
    std::vector<float> sketch(sdim, 0.0f);
    const float k1 = config.k1;
    const float b = config.b;

    const auto td0 = Clock::now();
    for (std::size_t i = 0; i < n_docs; ++i) {
        const std::string norm = maybe_lower(fixture.doc_texts[i], ecfg.text_normalization);
        FeatureCountSink sink(ecfg.hash_seed, ecfg.hash);
        tokenize(norm, tok_cfg, sink);
        std::fill(sketch.begin(), sketch.end(), 0.0f);
        const float kd = k1 * (1.0f - b + b * (static_cast<float>(sink.total_tokens) / avgdl));
        for (const auto& [key, entry] : sink.counts) {
            const float tf = static_cast<float>(entry.tf);
            const float idf_w =
                static_cast<float>(idf.weight_q10(key.hash, entry.token_weight)) * (1.0f / 1024.0f);
            if (idf_w <= 0.0f)
                continue;
            const float w = entry.token_weight * std::sqrt(idf_w) * ((k1 + 1.0f) * tf) / (kd + tf);
            const std::uint32_t bucket = static_cast<std::uint32_t>(key.hash) & mask;
            const float sign = ((key.hash >> 63) != 0) ? -1.0f : 1.0f;
            sketch[bucket] += sign * w;
        }
        float* dst = doc_vecs.data() + i * odim;
        fwht.project(sketch, dst);
        if (config.l2_normalize_docs)
            simd::l2_normalize(dst, odim);
    }
    run.document_encode_us = std::chrono::duration<double, std::micro>(Clock::now() - td0).count();
    copy_isotropy(geom::compute_isotropy_stats(doc_vecs, odim), run.isotropy);

    std::vector<float> q_vecs(n_queries * odim, 0.0f);
    const auto tq0 = Clock::now();
    for (std::size_t i = 0; i < n_queries; ++i) {
        const std::string norm = maybe_lower(fixture.query_texts[i], ecfg.text_normalization);
        FeatureCountSink sink(ecfg.hash_seed, ecfg.hash);
        tokenize(norm, tok_cfg, sink);
        std::fill(sketch.begin(), sketch.end(), 0.0f);
        for (const auto& [key, entry] : sink.counts) {
            const float idf_w =
                static_cast<float>(idf.weight_q10(key.hash, entry.token_weight)) * (1.0f / 1024.0f);
            if (idf_w <= 0.0f)
                continue;
            const float tf_q = config.query_binary_tf ? 1.0f : static_cast<float>(entry.tf);
            const float w = entry.token_weight * std::sqrt(idf_w) * tf_q;
            const std::uint32_t bucket = static_cast<std::uint32_t>(key.hash) & mask;
            const float sign = ((key.hash >> 63) != 0) ? -1.0f : 1.0f;
            sketch[bucket] += sign * w;
        }
        float* dst = q_vecs.data() + i * odim;
        fwht.project(sketch, dst);
        if (config.l2_normalize_docs)
            simd::l2_normalize(dst, odim);
    }
    run.query_encode_us = std::chrono::duration<double, std::micro>(Clock::now() - tq0).count();

    run.rankings.resize(n_queries);
    for (auto& r : run.rankings)
        r.reserve(depth);

    const auto ts0 = Clock::now();
    for (std::size_t q = 0; q < n_queries; ++q) {
        const float* qv = q_vecs.data() + q * odim;
        std::size_t d = 0;
        for (; d + 4 <= n_docs; d += 4) {
            float s4[4];
            const float* base = doc_vecs.data() + d * odim;
            simd::dot4(qv, base, base + odim, base + 2 * odim, base + 3 * odim, s4, odim);
            for (std::size_t l = 0; l < 4; ++l)
                retain_top(run.rankings[q], {s4[l], static_cast<std::uint32_t>(d + l)}, depth);
        }
        for (; d < n_docs; ++d) {
            const float s = simd::dot(qv, doc_vecs.data() + d * odim, odim);
            retain_top(run.rankings[q], {s, static_cast<std::uint32_t>(d)}, depth);
        }
        std::sort(run.rankings[q].begin(), run.rankings[q].end(), ranking_better);
    }
    run.score_us = std::chrono::duration<double, std::micro>(Clock::now() - ts0).count();
    run.peak_working_bytes =
        (n_docs + n_queries) * static_cast<std::uint64_t>(odim) * sizeof(float) +
        n_queries * depth * sizeof(Ranking::value_type);
    return run;
}

// ---------------------------------------------------------------------------
// Phase 4 Track 3: DF-Aware Stratified FWHT Sketching (0 extra artifact bytes)
// ---------------------------------------------------------------------------

StratifiedIdfConfig resolve_stratified_idf_config(const VariantSpec& variant) {
    static const std::unordered_set<std::string> own = {
        "rare_dim_fraction",   "rare_idf_quantile", "rare_score_weight",
        "bm25_doc_saturation", "bm25_k1",           "bm25_b",
    };
    StratifiedIdfConfig out;
    out.idf_encoder =
        resolve_hashed_idf_encoder_config(strip_keys(variant, "hashed_idf_encoder", own));
    out.rare_dim_fraction =
        std::clamp(parse_f32_param(variant, "rare_dim_fraction", 0.75f), 0.1f, 0.9f);
    out.rare_idf_quantile =
        std::clamp(parse_f32_param(variant, "rare_idf_quantile", 0.50f), 0.05f, 0.95f);
    out.rare_score_weight =
        std::clamp(parse_f32_param(variant, "rare_score_weight", 0.75f), 0.0f, 1.0f);
    out.bm25_doc_saturation = parse_bool_param(variant, "bm25_doc_saturation", false);
    out.k1 = parse_f32_param(variant, "bm25_k1", 1.5f);
    out.b = parse_f32_param(variant, "bm25_b", 0.35f);
    return out;
}

EncoderRetrievalRun run_stratified_idf_retrieval(const StratifiedIdfConfig& config,
                                                 const Fixture& fixture,
                                                 std::size_t retrieval_depth) {
    EncoderRetrievalRun run;
    double idf_us = 0.0;
    const HashedIdf idf = learn_fixture_idf(fixture, config.idf_encoder, idf_us);

    const EncoderConfig& ecfg = config.idf_encoder.encoder;
    const TokenizerConfig tok_cfg = make_tok_cfg(ecfg);
    const std::uint32_t sdim = ecfg.sketch_dim;
    const std::uint32_t odim = ecfg.output_dim;
    if (odim < 2u)
        throw std::invalid_argument("stratified_idf_fwht: output_dim must be >= 2");
    const std::uint32_t min_band = std::min<std::uint32_t>(16u, odim / 2u);
    const std::uint32_t max_band = odim - min_band;
    const std::uint32_t rare_dim = std::clamp<std::uint32_t>(
        static_cast<std::uint32_t>(std::lround(odim * config.rare_dim_fraction)), min_band,
        max_band);
    const std::uint32_t common_dim = odim - rare_dim;
    const std::uint32_t mask = sdim - 1u;

    const FloatFwht fwht_rare(sdim, rare_dim, ecfg.projection_seed);
    const FloatFwht fwht_common(sdim, common_dim, ecfg.projection_seed ^ 0x9E3779B97F4A7C15ULL);

    // Derive IDF quantile threshold strictly over OBSERVED buckets (df >= 1, i.e., w < unseen_q10)
    // so empty df==0 buckets never starve the rare band.
    const auto tstat0 = Clock::now();
    const double raw_unseen =
        std::log((static_cast<double>(idf.document_count()) + 1.0) / 0.5) * 1024.0;
    const std::uint16_t unseen_q10 =
        static_cast<std::uint16_t>(std::clamp(std::lround(raw_unseen), 0L, 65535L));
    const float probe_weight = (idf.scope() == HashedIdfScope::Word) ? 0.5f : 1.0f;
    std::vector<std::uint16_t> idf_vals;
    idf_vals.reserve(idf.hash_dim());
    for (std::uint32_t i = 0; i < idf.hash_dim(); ++i) {
        const std::uint16_t w = idf.weight_q10(i, probe_weight);
        if (w > 0 && w < unseen_q10)
            idf_vals.push_back(w);
    }
    std::uint16_t rare_thresh_q10 = 2048;
    if (!idf_vals.empty()) {
        const std::size_t idx = std::min<std::size_t>(
            idf_vals.size() - 1, static_cast<std::size_t>(config.rare_idf_quantile *
                                                          static_cast<float>(idf_vals.size())));
        std::nth_element(idf_vals.begin(), idf_vals.begin() + static_cast<std::ptrdiff_t>(idx),
                         idf_vals.end());
        rare_thresh_q10 = idf_vals[idx];
    }

    const std::size_t n_docs = fixture.doc_texts.size();
    const std::size_t n_queries = fixture.query_texts.size();
    const std::size_t depth = std::min(retrieval_depth, n_docs);

    float avgdl = 1.0f;
    if (config.bm25_doc_saturation && n_docs > 0) {
        std::uint64_t total_dl = 0;
        for (std::size_t i = 0; i < n_docs; ++i) {
            const std::string norm = maybe_lower(fixture.doc_texts[i], ecfg.text_normalization);
            FeatureCountSink sink(ecfg.hash_seed, ecfg.hash);
            tokenize(norm, tok_cfg, sink);
            total_dl += sink.total_tokens;
        }
        avgdl = std::max(1.0f, static_cast<float>(total_dl) / static_cast<float>(n_docs));
    }
    const double stat_us = std::chrono::duration<double, std::micro>(Clock::now() - tstat0).count();

    run.output_dim = odim;
    run.artifact_build_us = idf_us + stat_us;
    run.artifact_bytes = idf.storage_bytes() + (config.bm25_doc_saturation ? sizeof(float) : 0u);

    const float scale_rare = std::sqrt(config.rare_score_weight);
    const float scale_common = std::sqrt(1.0f - config.rare_score_weight);
    std::vector<float> sketch_r(sdim, 0.0f);
    std::vector<float> sketch_c(sdim, 0.0f);

    auto encode_stratified = [&](std::string_view text, bool is_doc, float* dst) {
        const std::string norm = maybe_lower(text, ecfg.text_normalization);
        FeatureCountSink sink(ecfg.hash_seed, ecfg.hash);
        tokenize(norm, tok_cfg, sink);
        std::fill(sketch_r.begin(), sketch_r.end(), 0.0f);
        std::fill(sketch_c.begin(), sketch_c.end(), 0.0f);
        const float kd = config.k1 * (1.0f - config.b +
                                      config.b * (static_cast<float>(sink.total_tokens) / avgdl));
        for (const auto& [key, entry] : sink.counts) {
            const std::uint16_t q10 = idf.weight_q10(key.hash, entry.token_weight);
            if (q10 == 0)
                continue;
            const float idf_w = static_cast<float>(q10) * (1.0f / 1024.0f);
            float w = 0.0f;
            if (config.bm25_doc_saturation) {
                const float tf = static_cast<float>(entry.tf);
                w = entry.token_weight *
                    (is_doc ? (std::sqrt(idf_w) * ((config.k1 + 1.0f) * tf) / (kd + tf))
                            : std::sqrt(idf_w));
            } else {
                w = entry.token_weight * idf_w * static_cast<float>(entry.tf);
            }
            const std::uint32_t bucket = static_cast<std::uint32_t>(key.hash) & mask;
            const float sign = ((key.hash >> 63) != 0) ? -1.0f : 1.0f;
            if (q10 >= rare_thresh_q10)
                sketch_r[bucket] += sign * w;
            else
                sketch_c[bucket] += sign * w;
        }
        fwht_rare.project(sketch_r, dst);
        fwht_common.project(sketch_c, dst + rare_dim);
        if (!config.bm25_doc_saturation) {
            simd::l2_normalize(dst, rare_dim);
            simd::l2_normalize(dst + rare_dim, common_dim);
        }
        for (std::uint32_t j = 0; j < rare_dim; ++j)
            dst[j] *= scale_rare;
        for (std::uint32_t j = 0; j < common_dim; ++j)
            dst[rare_dim + j] *= scale_common;
        if (!config.bm25_doc_saturation || ecfg.l2_normalize)
            simd::l2_normalize(dst, odim);
    };

    std::vector<float> doc_vecs(n_docs * odim, 0.0f);
    const auto td0 = Clock::now();
    for (std::size_t i = 0; i < n_docs; ++i)
        encode_stratified(fixture.doc_texts[i], true, doc_vecs.data() + i * odim);
    run.document_encode_us = std::chrono::duration<double, std::micro>(Clock::now() - td0).count();
    copy_isotropy(geom::compute_isotropy_stats(doc_vecs, odim), run.isotropy);

    std::vector<float> q_vecs(n_queries * odim, 0.0f);
    const auto tq0 = Clock::now();
    for (std::size_t i = 0; i < n_queries; ++i)
        encode_stratified(fixture.query_texts[i], false, q_vecs.data() + i * odim);
    run.query_encode_us = std::chrono::duration<double, std::micro>(Clock::now() - tq0).count();

    run.rankings.resize(n_queries);
    for (auto& r : run.rankings)
        r.reserve(depth);

    const auto ts0 = Clock::now();
    for (std::size_t q = 0; q < n_queries; ++q) {
        const float* qv = q_vecs.data() + q * odim;
        std::size_t d = 0;
        for (; d + 4 <= n_docs; d += 4) {
            float s4[4];
            const float* base = doc_vecs.data() + d * odim;
            simd::dot4(qv, base, base + odim, base + 2 * odim, base + 3 * odim, s4, odim);
            for (std::size_t l = 0; l < 4; ++l)
                retain_top(run.rankings[q], {s4[l], static_cast<std::uint32_t>(d + l)}, depth);
        }
        for (; d < n_docs; ++d) {
            const float s = simd::dot(qv, doc_vecs.data() + d * odim, odim);
            retain_top(run.rankings[q], {s, static_cast<std::uint32_t>(d)}, depth);
        }
        std::sort(run.rankings[q].begin(), run.rankings[q].end(), ranking_better);
    }
    run.score_us = std::chrono::duration<double, std::micro>(Clock::now() - ts0).count();
    run.peak_working_bytes =
        (n_docs + n_queries) * static_cast<std::uint64_t>(odim) * sizeof(float) +
        n_queries * depth * sizeof(Ranking::value_type);
    return run;
}

} // namespace simeon::experiment
