#pragma once

#include <cstddef>
#include <cstdint>
#include <string>

#include "simeon/geom/calibration.hpp"
#include "simeon/geom/manifold.hpp"
#include "experiment_support.hpp"

namespace simeon::experiment {

// Track A: Subspace whitening / All-but-the-Top / Soft-ZCA over hashed-IDF FWHT.
struct SubspaceWhitenedConfig {
    HashedIdfEncoderConfig idf_encoder;
    geom::WhiteningConfig whitening;
};

SubspaceWhitenedConfig resolve_subspace_whitened_config(const VariantSpec& variant);
EncoderRetrievalRun run_subspace_whitened_retrieval(const SubspaceWhitenedConfig& config,
                                                    const Fixture& fixture,
                                                    std::size_t retrieval_depth = 100);

// Track C: Non-Euclidean Geometry (Lorentz Hyperboloid & Product S x H).
enum class Phase3ManifoldKind : std::uint8_t {
    Lorentz,
    ProductSphereLorentz,
};

struct ManifoldGeometryConfig {
    HashedIdfEncoderConfig idf_encoder;
    Phase3ManifoldKind manifold = Phase3ManifoldKind::Lorentz;
    float curvature = 1.0f;
    float tangent_scale = 0.5f;
    bool log_radial = true;
    std::uint32_t sphere_dim = 0;
    std::uint32_t lorentz_dim = 0;
    float lorentz_weight = 0.25f;
};

ManifoldGeometryConfig resolve_manifold_geometry_config(const VariantSpec& variant);
EncoderRetrievalRun run_manifold_geometry_retrieval(const ManifoldGeometryConfig& config,
                                                    const Fixture& fixture,
                                                    std::size_t retrieval_depth = 100);

// Track D: TokenTable (PMI spectral or SMSTAT01 StaticEmbedding) & Hybrid Unlearned x Table.
struct TokenTableHybridConfig {
    HashedIdfEncoderConfig idf_encoder;
    std::string static_model_path;
    bool require_pure_static = false; // Enforced for variant.kind == "static_embedding"
    std::uint32_t table_dim = 128;
    std::uint32_t pmi_max_vocab = 8192;
    std::uint32_t pmi_min_count = 3;
    std::uint32_t pmi_window = 5;
    float pmi_temper_alpha = 0.0f;
    std::uint32_t table_whiten_rank = 0; // >0 applies LowRankSoftZca ONLY to the table block
    float table_whiten_lambda = 0.05f;
    float table_weight = 0.25f;
    bool use_sif = false;
    float sif_a = 1.0e-3f;
};

TokenTableHybridConfig resolve_token_table_hybrid_config(const VariantSpec& variant);
EncoderRetrievalRun run_token_table_hybrid_retrieval(const TokenTableHybridConfig& config,
                                                     const Fixture& fixture,
                                                     std::size_t retrieval_depth = 100);

// Phase 4 Track 1: Asymmetric BM25 Inner-Product Sketch (1 extra float avgdl).
struct Bm25SketchConfig {
    HashedIdfEncoderConfig idf_encoder;
    float k1 = 1.5f;
    float b = 0.35f;
    bool l2_normalize_docs = false; // Default false: BM25 K_d already normalizes length
    bool query_binary_tf = true;    // w_q(t) = sqrt(I_t) * 1[tf > 0]
};

Bm25SketchConfig resolve_bm25_sketch_config(const VariantSpec& variant);
EncoderRetrievalRun run_bm25_sketch_retrieval(const Bm25SketchConfig& config,
                                              const Fixture& fixture,
                                              std::size_t retrieval_depth = 100);

// Phase 4 Track 3: DF-Aware Stratified FWHT Sketching (0 extra artifact bytes).
struct StratifiedIdfConfig {
    HashedIdfEncoderConfig idf_encoder;
    float rare_dim_fraction = 0.75f;  // Fraction of output_dim reserved for high-IDF features
    float rare_idf_quantile = 0.50f;  // Quantile of hashed-IDF table splitting rare vs common
    float rare_score_weight = 0.75f;  // Convex weight on rare band in joint vector
    bool bm25_doc_saturation = false; // Optional BM25 saturation inside stratified bands
    float k1 = 1.5f;
    float b = 0.35f;
};

StratifiedIdfConfig resolve_stratified_idf_config(const VariantSpec& variant);
EncoderRetrievalRun run_stratified_idf_retrieval(const StratifiedIdfConfig& config,
                                                 const Fixture& fixture,
                                                 std::size_t retrieval_depth = 100);

} // namespace simeon::experiment
