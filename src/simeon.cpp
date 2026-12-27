#include "simeon/simeon.hpp"

#if defined(_MSC_VER) && !defined(__clang__)
#include <intrin.h>
#endif

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "simeon/detail/hash_fast.hpp"
#include "simeon/detail/tokenizer_fast.hpp"
#include "simeon/flat_hash_map_u64.hpp"
#include "simeon/hashed_idf.hpp"
#include "simeon/hasher.hpp"
#include "simeon/pmi.hpp"
#include "simeon/projection.hpp"
#include "simeon/simd.hpp"
#include "simeon/tokenizer.hpp"

namespace simeon {

namespace {

std::uint64_t integer_sqrt(std::uint64_t value) noexcept {
    if (value == 0)
        return 0;
    std::uint64_t root = static_cast<std::uint64_t>(std::sqrt(static_cast<double>(value)));
    while (root + 1 <= value / (root + 1))
        ++root;
    while (root > value / root)
        --root;
    return root;
}

std::int32_t signed_sqrt_fixed(std::int32_t value) noexcept {
    if (value == 0)
        return 0;
    const auto wide = static_cast<std::int64_t>(value);
    const std::uint64_t magnitude =
        wide < 0 ? static_cast<std::uint64_t>(-wide) : static_cast<std::uint64_t>(wide);
    // Q10 fixed point: floor(1024 * sqrt(magnitude)). The common factor is
    // removed by L2 normalization while retaining precision for projection.
    const auto weighted = static_cast<std::int32_t>(integer_sqrt(magnitude << 20));
    return value < 0 ? -weighted : weighted;
}

} // namespace

namespace {

#if defined(SIMEON_HAS_AVX2)
// SIMEON_HAS_AVX2 only means the AVX2/FMA kernels were compiled (in their own
// TU); the rest of the library targets the baseline ISA. Confirm the running
// CPU and OS support them before any dispatcher selects that tier.
bool cpu_supports_avx2_fma() noexcept {
#if defined(_MSC_VER) && !defined(__clang__)
    int regs[4] = {};
    __cpuid(regs, 0);
    if (regs[0] < 7)
        return false;
    __cpuid(regs, 1);
    const bool fma = (regs[2] & (1 << 12)) != 0;
    const bool osxsave = (regs[2] & (1 << 27)) != 0;
    if (!fma || !osxsave || (_xgetbv(0) & 0x6) != 0x6)
        return false;
    __cpuidex(regs, 7, 0);
    return (regs[1] & (1 << 5)) != 0;
#else
    __builtin_cpu_init();
    return __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
#endif
}
#endif

} // namespace

SimdTier active_simd_tier() noexcept {
#if defined(SIMEON_HAS_NEON)
    return SimdTier::Neon;
#elif defined(SIMEON_HAS_AVX2)
    static const SimdTier tier = cpu_supports_avx2_fma() ? SimdTier::Avx2 : SimdTier::Scalar;
    return tier;
#else
    return SimdTier::Scalar;
#endif
}

const char* simd_tier_name(SimdTier tier) noexcept {
    switch (tier) {
        case SimdTier::Scalar:
            return "scalar";
        case SimdTier::Neon:
            return "neon";
        case SimdTier::Avx2:
            return "avx2";
    }
    return "unknown";
}

EncoderConfig simeon_v1_384_config() {
    EncoderConfig config;
    config.ngram_mode = NGramMode::CharOnly;
    config.ngram_min = 3;
    config.ngram_max = 5;
    config.hash = HashFamily::SplitMix64;
    config.hash_seed = 0xA5A5A5A5A5A5A5A5ULL;
    config.text_normalization = TextNormalization::None;
    config.char_ngram_scope = CharNGramScope::Text;
    config.feature_weighting = FeatureWeighting::Raw;
    config.sketch_weighting = SketchWeighting::Raw;
    config.sketch_dim = 4096;
    config.output_dim = 384;
    config.projection = ProjectionMode::AchlioptasSparse;
    config.projection_seed = 0xDEADBEEFCAFEBABEULL;
    config.l2_normalize = true;
    config.matryoshka = false;
    return config;
}

EncoderConfig compact_retrieval_config() {
    EncoderConfig cfg;
    cfg.ngram_mode = NGramMode::CharAndWord;
    cfg.ngram_min = 3;
    cfg.ngram_max = 5;
    cfg.hash = HashFamily::SplitMix64;
    cfg.hash_seed = 0xA5A5A5A5A5A5A5A5ULL;
    cfg.text_normalization = TextNormalization::AsciiLower;
    cfg.char_ngram_scope = CharNGramScope::WordBounded;
    cfg.feature_weighting = FeatureWeighting::Raw;
    cfg.sketch_weighting = SketchWeighting::Raw;
    cfg.sketch_dim = 8192;
    cfg.output_dim = 384;
    cfg.projection = ProjectionMode::Fwht;
    cfg.projection_seed = 0xDEADBEEFCAFEBABEULL;
    cfg.l2_normalize = true;
    cfg.matryoshka = false;
    return cfg;
}

EncoderConfig compact_hashed_idf_retrieval_config(const HashedIdf& idf) {
    EncoderConfig config = compact_retrieval_config();
    if (idf.hash_dim() != 65'536 || idf.scope() != HashedIdfScope::All || !idf.compatible(config))
        throw std::invalid_argument(
            "simeon::compact_hashed_idf_retrieval_config: incompatible IDF artifact");
    config.hashed_idf = &idf;
    return config;
}

EncoderConfig quality_hashed_idf_retrieval_config(const HashedIdf& idf) {
    EncoderConfig config = compact_hashed_idf_retrieval_config(idf);
    config.output_dim = 768;
    return config;
}

class Encoder::Impl {
public:
    explicit Impl(EncoderConfig cfg) : cfg_(std::move(cfg)) {
        validate();

        has_pmi_ = (cfg_.pmi_rows != nullptr);

        const bool emit_char = cfg_.ngram_mode == NGramMode::CharOnly ||
                               cfg_.ngram_mode == NGramMode::CharAndWord ||
                               cfg_.ngram_mode == NGramMode::CharSubword;
        const bool emit_word =
            cfg_.ngram_mode == NGramMode::WordOnly || cfg_.ngram_mode == NGramMode::CharAndWord;
        const bool emit_subword =
            cfg_.ngram_mode == NGramMode::Subword || cfg_.ngram_mode == NGramMode::CharSubword;
        tok_cfg_ = TokenizerConfig{
            .ngram_min = cfg_.ngram_min,
            .ngram_max = cfg_.ngram_max,
            .emit_char = emit_char,
            .emit_word = emit_word,
            .char_ngram_scope = cfg_.char_ngram_scope,
            .bpe = emit_subword ? cfg_.bpe : nullptr,
        };

        if (has_pmi_) {
            output_dim_ = cfg_.pmi_rows->dim();
            has_projection_ = false;
        } else {
            has_projection_ = (cfg_.projection != ProjectionMode::None);
            output_dim_ = has_projection_ ? cfg_.output_dim : cfg_.sketch_dim;

            if (has_projection_) {
                projection_ =
                    std::make_unique<Projection>(cfg_.sketch_dim, cfg_.output_dim, cfg_.projection,
                                                 cfg_.projection_seed, cfg_.sparse_jl_eps);
            }
        }

        cfg_.output_dim = output_dim_;

        splitmix_init_ = detail::splitmix64_init(cfg_.hash_seed);
        sketch_dim_pow2_ =
            (cfg_.sketch_dim != 0) && ((cfg_.sketch_dim & (cfg_.sketch_dim - 1)) == 0);
        sketch_mask_ = cfg_.sketch_dim > 0 ? (cfg_.sketch_dim - 1) : 0;

        if (cfg_.hashed_idf != nullptr) {
            const auto weights = cfg_.hashed_idf->weights();
            idf_weights_ = weights.empty() ? nullptr : weights.data();
            idf_size_ = weights.size();
            idf_pow2_ = (idf_size_ != 0) && ((idf_size_ & (idf_size_ - 1)) == 0);
            idf_mask_ = idf_size_ > 0 ? (idf_size_ - 1) : 0;
            idf_scope_ = cfg_.hashed_idf->scope();
        }

        if (cfg_.matryoshka) {
            matryoshka_weights_.resize(output_dim_);
            if (!cfg_.matryoshka_weights.empty()) {
                // Caller-supplied data-aware weights override the analytic
                // 1/sqrt(1+r/decay) schedule. Length is checked in validate().
                for (std::uint32_t r = 0; r < output_dim_; ++r) {
                    matryoshka_weights_[r] = cfg_.matryoshka_weights[r];
                }
            } else {
                const float decay = cfg_.matryoshka_decay;
                for (std::uint32_t r = 0; r < output_dim_; ++r) {
                    matryoshka_weights_[r] = 1.0f / std::sqrt(1.0f + static_cast<float>(r) / decay);
                }
            }
        }
    }

    std::uint32_t output_dim() const noexcept { return output_dim_; }
    const EncoderConfig& config() const noexcept { return cfg_; }

    void encode_one(std::string_view text, std::span<float> out) const {
        constexpr std::size_t kMaxRetainedNormBytes = 16384;
        constexpr std::uint32_t kMaxRetainedSketchDim = 16384;
        constexpr std::size_t kMaxRetainedSqrtTfBytes = 256 * 1024;

        std::string heap_normalized;
        if (cfg_.text_normalization == TextNormalization::AsciiLower) {
            char* dst = nullptr;
            if (text.size() <= kMaxRetainedNormBytes) {
                thread_local std::string tls_normalized;
                tls_normalized.resize(text.size());
                dst = tls_normalized.data();
            } else {
                heap_normalized.resize(text.size());
                dst = heap_normalized.data();
            }
            const char* src = text.data();
            const std::size_t len = text.size();
            for (std::size_t i = 0; i < len; ++i) {
                char byte = src[i];
                if (byte >= 'A' && byte <= 'Z')
                    byte = static_cast<char>(byte + ('a' - 'A'));
                dst[i] = byte;
            }
            text = std::string_view(dst, len);
        }

        if (has_pmi_) {
            encode_one_pmi(text, out);
            return;
        }

        std::vector<std::int32_t> heap_sketch;
        std::int32_t* sketch_ptr = nullptr;
        if (cfg_.sketch_dim <= kMaxRetainedSketchDim) {
            thread_local std::vector<std::int32_t> tls_sketch;
            tls_sketch.assign(cfg_.sketch_dim, 0);
            sketch_ptr = tls_sketch.data();
        } else {
            heap_sketch.assign(cfg_.sketch_dim, 0);
            sketch_ptr = heap_sketch.data();
        }
        std::span<std::int32_t> sketch(sketch_ptr, cfg_.sketch_dim);

        if (cfg_.feature_weighting == FeatureWeighting::SqrtTf) {
            thread_local FeatureCountMap feature_counts;
            struct FeatureCountsGuard {
                FeatureCountMap& map;
                std::size_t max_bytes;
                ~FeatureCountsGuard() noexcept {
                    map.clear();
                    if (map.memory_bytes() > max_bytes)
                        map.shrink_to_fit();
                }
            } counts_guard{feature_counts, kMaxRetainedSqrtTfBytes};

            feature_counts.clear();
            if (text.size() <= std::numeric_limits<std::size_t>::max() / 4) {
                // Cap reserve_hint to 4096 entries (~160 KiB <= kMaxRetainedSqrtTfBytes) so
                // typical >1.4 KiB documents reuse thread_local storage without thrashing.
                constexpr std::size_t kMaxSqrtTfReserveHint = 4096;
                const std::size_t reserve_hint =
                    std::min<std::size_t>(text.size() * 4, kMaxSqrtTfReserveHint);
                if (feature_counts.capacity() < reserve_hint)
                    feature_counts.reserve(reserve_hint);
            }
            run_sqrt_tf(text, feature_counts);

            std::vector<std::int64_t> heap_weighted;
            std::int64_t* weighted_ptr = nullptr;
            if (cfg_.sketch_dim <= kMaxRetainedSketchDim) {
                thread_local std::vector<std::int64_t> tls_weighted;
                tls_weighted.assign(cfg_.sketch_dim, 0);
                weighted_ptr = tls_weighted.data();
            } else {
                heap_weighted.assign(cfg_.sketch_dim, 0);
                weighted_ptr = heap_weighted.data();
            }

            materialize_sqrt_tf(feature_counts, weighted_ptr);
            for (std::uint32_t i = 0; i < cfg_.sketch_dim; ++i) {
                const auto value = weighted_ptr[i];
                if (value < std::numeric_limits<std::int32_t>::min() ||
                    value > std::numeric_limits<std::int32_t>::max()) {
                    throw std::overflow_error("simeon::Encoder: sqrt-TF sketch overflow");
                }
                sketch_ptr[i] = static_cast<std::int32_t>(value);
            }
        } else if (cfg_.hashed_idf != nullptr) {
            run_hashed_idf(text, sketch_ptr);
        } else {
            run_raw_sketch(text, sketch_ptr);
        }

        if (cfg_.sketch_weighting == SketchWeighting::SignedSqrt) {
            for (std::int32_t& value : sketch)
                value = signed_sqrt_fixed(value);
        }

        if (has_projection_) {
            projection_->apply(sketch, out);
        } else {
            for (std::uint32_t i = 0; i < cfg_.sketch_dim; ++i) {
                out[i] = static_cast<float>(sketch_ptr[i]);
            }
        }

        if (cfg_.matryoshka) {
            simd::scale_vec(out.data(), matryoshka_weights_.data(), output_dim_);
        }

        if (cfg_.l2_normalize) {
            simd::l2_normalize(out.data(), output_dim_);
        }
    }

    void encode_many(std::span<const std::string_view> texts, std::span<float> out) const {
        for (std::size_t i = 0; i < texts.size(); ++i) {
            encode_one(texts[i], out.subspan(i * output_dim_, output_dim_));
        }
    }

private:
    struct FeatureCounts {
        std::uint32_t half_weight = 0;
        std::uint32_t full_weight = 0;
    };
    using FeatureCountMap = FlatHashMapU64<FeatureCounts>;

    template <class Hasher> struct SqrtTfSinkFast {
        FeatureCountMap& counts;
        Hasher hasher;

        inline void on_token(std::string_view token, float weight) {
            const std::uint64_t h = hasher(token);
            auto& count = counts[h];
            const auto magnitude = static_cast<std::int32_t>(weight * 2.0f + 0.5f);
            if (magnitude == 1) {
                if (count.half_weight == std::numeric_limits<std::uint32_t>::max())
                    throw std::overflow_error("simeon::Encoder: feature TF overflow");
                ++count.half_weight;
            } else if (magnitude == 2) {
                if (count.full_weight == std::numeric_limits<std::uint32_t>::max())
                    throw std::overflow_error("simeon::Encoder: feature TF overflow");
                ++count.full_weight;
            } else {
                throw std::invalid_argument("simeon::Encoder: unsupported token weight");
            }
        }
    };

    void run_sqrt_tf(std::string_view text, FeatureCountMap& counts) const {
        if (cfg_.hash == HashFamily::SplitMix64) {
            SqrtTfSinkFast<detail::SplitMix64Hasher> sink{counts,
                                                          detail::SplitMix64Hasher{splitmix_init_}};
            detail::tokenize_fast(text, tok_cfg_, sink);
        } else {
            SqrtTfSinkFast<detail::GenericHasher> sink{
                counts, detail::GenericHasher{cfg_.hash_seed, cfg_.hash}};
            detail::tokenize_fast(text, tok_cfg_, sink);
        }
    }

    void materialize_sqrt_tf(const FeatureCountMap& counts, std::int64_t* sketch) const {
        const HashedIdf* idf = cfg_.hashed_idf;
        const std::uint32_t dim = cfg_.sketch_dim;
        const std::uint32_t mask = sketch_mask_;
        const bool pow2 = sketch_dim_pow2_;
        for (const auto& [h, count] : counts.entries()) {
            std::int64_t magnitude = 0;
            if (count.half_weight != 0) {
                const std::int64_t tf_q10 = static_cast<std::int64_t>(
                    integer_sqrt(static_cast<std::uint64_t>(count.half_weight) << 20));
                if (idf != nullptr) {
                    const std::int64_t idf_q10 =
                        static_cast<std::int64_t>(idf->weight_q10(h, 0.5f));
                    magnitude += (tf_q10 * idf_q10) >> 10;
                } else {
                    magnitude += tf_q10;
                }
            }
            if (count.full_weight != 0) {
                const std::int64_t tf_q10 = static_cast<std::int64_t>(
                    integer_sqrt(static_cast<std::uint64_t>(count.full_weight) << 20));
                if (idf != nullptr) {
                    const std::int64_t idf_q10 =
                        static_cast<std::int64_t>(idf->weight_q10(h, 1.0f));
                    magnitude += 2 * ((tf_q10 * idf_q10) >> 10);
                } else {
                    magnitude += 2 * tf_q10;
                }
            }
            const auto low = static_cast<std::uint32_t>(h);
            const std::uint32_t bucket = pow2 ? (low & mask) : (low % dim);
            const std::int64_t sign = ((h >> 63) & 1ULL) ? -1 : 1;
            sketch[bucket] += sign * magnitude;
        }
    }

    struct PmiSumSinkFast {
        const PmiEmbeddings* emb;
        float* out;
        std::uint32_t dim;

        inline void on_token(std::string_view token, float /*weight*/) noexcept {
            const float* r = emb->row(token);
            if (r == nullptr)
                return;
            simd::add_vec(out, r, dim);
        }
    };

    void encode_one_pmi(std::string_view text, std::span<float> out) const {
        for (std::uint32_t i = 0; i < output_dim_; ++i)
            out[i] = 0.0f;

        // Word-only tokenization: PMI embeddings are defined at word
        // granularity. Char n-grams and BPE subwords don't have PMI rows
        // (they weren't in the learn() vocabulary).
        TokenizerConfig pmi_tok{
            .ngram_min = 1,
            .ngram_max = 1,
            .emit_char = false,
            .emit_word = true,
            .bpe = nullptr,
        };
        PmiSumSinkFast sink{cfg_.pmi_rows, out.data(), output_dim_};
        detail::tokenize_fast(text, pmi_tok, sink);

        if (cfg_.matryoshka) {
            simd::scale_vec(out.data(), matryoshka_weights_.data(), output_dim_);
        }
        if (cfg_.l2_normalize) {
            simd::l2_normalize(out.data(), output_dim_);
        }
    }

    template <class Hasher, bool Pow2> struct SketchSinkFast {
        std::int32_t* data;
        std::uint32_t dim_or_mask;
        Hasher hasher;

        inline void on_token(std::string_view token, float weight) noexcept {
            const std::uint64_t h = hasher(token);
            const std::uint32_t bucket = Pow2 ? (static_cast<std::uint32_t>(h) & dim_or_mask)
                                              : (static_cast<std::uint32_t>(h) % dim_or_mask);
            const std::int64_t sign = ((h >> 63) & 1ULL) ? -1 : +1;
            // Integer-weighted count-sketch: char n-grams weight=1.0 → ±2, word tokens
            // weight=0.5 → ±1. Keeps the sketch deterministic int32 across platforms
            // while saturating in int64 to avoid signed int32 overflow UB.
            const std::int64_t mag = static_cast<std::int64_t>(weight * 2.0f + 0.5f);
            const std::int64_t updated = static_cast<std::int64_t>(data[bucket]) + sign * mag;
            data[bucket] = static_cast<std::int32_t>(
                std::clamp<std::int64_t>(updated, std::numeric_limits<std::int32_t>::min(),
                                         std::numeric_limits<std::int32_t>::max()));
        }
    };

    void run_raw_sketch(std::string_view text, std::int32_t* sketch_ptr) const {
        if (cfg_.hash == HashFamily::SplitMix64) {
            const detail::SplitMix64Hasher hasher{splitmix_init_};
            if (sketch_dim_pow2_) {
                SketchSinkFast<detail::SplitMix64Hasher, true> sink{sketch_ptr, sketch_mask_,
                                                                    hasher};
                detail::tokenize_fast(text, tok_cfg_, sink);
            } else {
                SketchSinkFast<detail::SplitMix64Hasher, false> sink{sketch_ptr, cfg_.sketch_dim,
                                                                     hasher};
                detail::tokenize_fast(text, tok_cfg_, sink);
            }
        } else {
            const detail::GenericHasher hasher{cfg_.hash_seed, cfg_.hash};
            if (sketch_dim_pow2_) {
                SketchSinkFast<detail::GenericHasher, true> sink{sketch_ptr, sketch_mask_, hasher};
                detail::tokenize_fast(text, tok_cfg_, sink);
            } else {
                SketchSinkFast<detail::GenericHasher, false> sink{sketch_ptr, cfg_.sketch_dim,
                                                                  hasher};
                detail::tokenize_fast(text, tok_cfg_, sink);
            }
        }
    }

    template <class Hasher, bool Pow2, bool IdfPow2> struct HashedIdfSinkFast {
        std::int32_t* data;
        std::uint32_t dim_or_mask;
        Hasher hasher;
        const std::uint16_t* idf_weights;
        std::size_t idf_size_or_mask;
        HashedIdfScope idf_scope;

        inline void on_token(std::string_view token, float weight) {
            const std::uint64_t h = hasher(token);
            const std::uint32_t bucket = Pow2 ? (static_cast<std::uint32_t>(h) & dim_or_mask)
                                              : (static_cast<std::uint32_t>(h) % dim_or_mask);
            const std::int64_t sign = ((h >> 63) & 1ULL) ? -1 : 1;
            const std::int64_t base = static_cast<std::int64_t>(weight * 2.0f + 0.5f);
            const bool is_char = weight > 0.75f;
            std::uint16_t idf_w = 0;
            if ((idf_scope == HashedIdfScope::Character && !is_char) ||
                (idf_scope == HashedIdfScope::Word && is_char)) {
                idf_w = 1024;
            } else if (idf_weights != nullptr) {
                const std::size_t idf_bucket =
                    IdfPow2 ? (static_cast<std::size_t>(h) & idf_size_or_mask)
                            : static_cast<std::size_t>(
                                  h % static_cast<std::uint64_t>(idf_size_or_mask));
                idf_w = idf_weights[idf_bucket];
            }
            const std::int64_t updated =
                static_cast<std::int64_t>(data[bucket]) + sign * base * idf_w;
            if (updated < std::numeric_limits<std::int32_t>::min() ||
                updated > std::numeric_limits<std::int32_t>::max())
                throw std::overflow_error("simeon::Encoder: hashed-IDF sketch overflow");
            data[bucket] = static_cast<std::int32_t>(updated);
        }
    };

    template <class Hasher>
    void run_hashed_idf_with_hasher(std::string_view text, std::int32_t* sketch_ptr,
                                    Hasher hasher) const {
        if (sketch_dim_pow2_ && idf_pow2_) {
            HashedIdfSinkFast<Hasher, true, true> sink{sketch_ptr,   sketch_mask_, hasher,
                                                       idf_weights_, idf_mask_,    idf_scope_};
            detail::tokenize_fast(text, tok_cfg_, sink);
        } else if (sketch_dim_pow2_) {
            HashedIdfSinkFast<Hasher, true, false> sink{sketch_ptr,   sketch_mask_, hasher,
                                                        idf_weights_, idf_size_,    idf_scope_};
            detail::tokenize_fast(text, tok_cfg_, sink);
        } else if (idf_pow2_) {
            HashedIdfSinkFast<Hasher, false, true> sink{sketch_ptr,   cfg_.sketch_dim, hasher,
                                                        idf_weights_, idf_mask_,       idf_scope_};
            detail::tokenize_fast(text, tok_cfg_, sink);
        } else {
            HashedIdfSinkFast<Hasher, false, false> sink{sketch_ptr,   cfg_.sketch_dim, hasher,
                                                         idf_weights_, idf_size_,       idf_scope_};
            detail::tokenize_fast(text, tok_cfg_, sink);
        }
    }

    void run_hashed_idf(std::string_view text, std::int32_t* sketch_ptr) const {
        if (cfg_.hash == HashFamily::SplitMix64) {
            run_hashed_idf_with_hasher(text, sketch_ptr, detail::SplitMix64Hasher{splitmix_init_});
        } else {
            run_hashed_idf_with_hasher(text, sketch_ptr,
                                       detail::GenericHasher{cfg_.hash_seed, cfg_.hash});
        }
    }

    void validate() const {
        const bool has_pmi = cfg_.pmi_rows != nullptr;
        const bool has_idf = cfg_.hashed_idf != nullptr;
        if (static_cast<std::uint8_t>(cfg_.ngram_mode) >
                static_cast<std::uint8_t>(NGramMode::CharSubword) ||
            static_cast<std::uint8_t>(cfg_.hash) >
                static_cast<std::uint8_t>(HashFamily::MixedTabulation) ||
            static_cast<std::uint8_t>(cfg_.projection) >
                static_cast<std::uint8_t>(ProjectionMode::Fwht) ||
            static_cast<std::uint8_t>(cfg_.text_normalization) >
                static_cast<std::uint8_t>(TextNormalization::AsciiLower) ||
            static_cast<std::uint8_t>(cfg_.char_ngram_scope) >
                static_cast<std::uint8_t>(CharNGramScope::WordBounded) ||
            static_cast<std::uint8_t>(cfg_.feature_weighting) >
                static_cast<std::uint8_t>(FeatureWeighting::SqrtTf) ||
            static_cast<std::uint8_t>(cfg_.sketch_weighting) >
                static_cast<std::uint8_t>(SketchWeighting::SignedSqrt)) {
            throw std::invalid_argument("simeon::Encoder: invalid enum value");
        }
        if (cfg_.feature_weighting != FeatureWeighting::Raw &&
            cfg_.sketch_weighting != SketchWeighting::Raw) {
            throw std::invalid_argument(
                "simeon::Encoder: feature_weighting and sketch_weighting cannot both be non-raw");
        }
        if (has_idf) {
            if (has_pmi)
                throw std::invalid_argument(
                    "simeon::Encoder: hashed_idf and pmi_rows are mutually exclusive");
            if (cfg_.sketch_weighting != SketchWeighting::Raw)
                throw std::invalid_argument(
                    "simeon::Encoder: hashed_idf requires raw sketch weighting");
            if (!cfg_.hashed_idf->compatible(cfg_))
                throw std::invalid_argument("simeon::Encoder: hashed_idf does not match encoder "
                                            "tokenization/hash identity");
        }
        if (has_pmi) {
            if (cfg_.feature_weighting != FeatureWeighting::Raw ||
                cfg_.sketch_weighting != SketchWeighting::Raw) {
                throw std::invalid_argument(
                    "simeon::Encoder: non-raw weighting is incompatible with pmi_rows");
            }
            if (cfg_.projection != ProjectionMode::None) {
                throw std::invalid_argument(
                    "simeon::Encoder: pmi_rows requires projection == None");
            }
            if (cfg_.pmi_rows->dim() == 0) {
                throw std::invalid_argument("simeon::Encoder: pmi_rows->dim() must be > 0");
            }
            if (cfg_.output_dim != 0 && cfg_.output_dim != cfg_.pmi_rows->dim()) {
                throw std::invalid_argument(
                    "simeon::Encoder: output_dim must match pmi_rows->dim() when PMI is enabled");
            }
            if (cfg_.ngram_min == 0 || cfg_.ngram_max < cfg_.ngram_min) {
                throw std::invalid_argument("simeon::Encoder: ngram range invalid");
            }
        } else {
            if (cfg_.sketch_dim == 0) {
                throw std::invalid_argument("simeon::Encoder: sketch_dim must be > 0");
            }
            if (cfg_.ngram_min == 0 || cfg_.ngram_max < cfg_.ngram_min) {
                throw std::invalid_argument("simeon::Encoder: ngram range invalid");
            }
            if (cfg_.projection != ProjectionMode::None && cfg_.output_dim == 0) {
                throw std::invalid_argument(
                    "simeon::Encoder: output_dim must be > 0 when projection enabled");
            }
            if (cfg_.matryoshka && cfg_.projection == ProjectionMode::None) {
                throw std::invalid_argument(
                    "simeon::Encoder: matryoshka requires projection != None (or pmi_rows)");
            }
        }
        if (cfg_.matryoshka && cfg_.matryoshka_weights.empty() &&
            (!(cfg_.matryoshka_decay > 0.0f) || !std::isfinite(cfg_.matryoshka_decay))) {
            throw std::invalid_argument("simeon::Encoder: matryoshka_decay must be finite and > 0");
        }
        if (cfg_.matryoshka && !cfg_.matryoshka_weights.empty()) {
            std::uint32_t expected;
            if (has_pmi) {
                expected = cfg_.pmi_rows->dim();
            } else if (cfg_.projection != ProjectionMode::None) {
                expected = cfg_.output_dim;
            } else {
                expected = cfg_.sketch_dim;
            }
            if (cfg_.matryoshka_weights.size() != expected) {
                throw std::invalid_argument(
                    "simeon::Encoder: matryoshka_weights size must equal output_dim");
            }
            for (float w : cfg_.matryoshka_weights) {
                if (!(w >= 0.0f) || !std::isfinite(w)) {
                    throw std::invalid_argument(
                        "simeon::Encoder: matryoshka_weights must be finite and non-negative");
                }
            }
        }
        if ((cfg_.ngram_mode == NGramMode::Subword || cfg_.ngram_mode == NGramMode::CharSubword) &&
            cfg_.bpe == nullptr) {
            throw std::invalid_argument(
                "simeon::Encoder: ngram_mode requires a non-null bpe pointer");
        }
    }

    EncoderConfig cfg_;
    TokenizerConfig tok_cfg_{};
    bool has_projection_ = false;
    bool has_pmi_ = false;
    bool sketch_dim_pow2_ = false;
    bool idf_pow2_ = false;
    std::uint32_t output_dim_ = 0;
    std::uint32_t sketch_mask_ = 0;
    std::uint64_t splitmix_init_ = 0;
    const std::uint16_t* idf_weights_ = nullptr;
    std::size_t idf_size_ = 0;
    std::size_t idf_mask_ = 0;
    HashedIdfScope idf_scope_ = HashedIdfScope::All;
    std::unique_ptr<Projection> projection_;
    std::vector<float> matryoshka_weights_;
};

void matryoshka_prefix_normalize(float* vec, std::uint32_t prefix_dim) noexcept {
    if (vec == nullptr || prefix_dim == 0) {
        return;
    }
    simd::l2_normalize(vec, prefix_dim);
}

Encoder::Encoder(EncoderConfig cfg) : impl_(std::make_unique<Impl>(std::move(cfg))) {}
Encoder::~Encoder() = default;
Encoder::Encoder(Encoder&&) noexcept = default;
Encoder& Encoder::operator=(Encoder&&) noexcept = default;

std::uint32_t Encoder::output_dim() const noexcept {
    return impl_->output_dim();
}
const EncoderConfig& Encoder::config() const noexcept {
    return impl_->config();
}

void Encoder::encode(std::string_view text, float* out) const {
    if (out == nullptr) {
        throw std::invalid_argument("Encoder::encode: output must not be null");
    }
    impl_->encode_one(text, std::span<float>(out, output_dim()));
}

void Encoder::encode(std::string_view text, std::span<float> out) const {
    if (out.size() != output_dim()) {
        throw std::invalid_argument("Encoder::encode: output span size must equal output_dim");
    }
    impl_->encode_one(text, out);
}

void Encoder::encode_batch(std::span<const std::string_view> texts, float* out) const {
    if (!texts.empty() && out == nullptr) {
        throw std::invalid_argument("Encoder::encode_batch: output must not be null");
    }
    const std::size_t dim = output_dim();
    if (dim != 0 && texts.size() > std::numeric_limits<std::size_t>::max() / dim) {
        throw std::invalid_argument("Encoder::encode_batch: output size overflow");
    }
    impl_->encode_many(texts, std::span<float>(out, texts.size() * dim));
}

void Encoder::encode_batch(std::span<const std::string_view> texts, std::span<float> out) const {
    const std::size_t dim = output_dim();
    if (dim != 0 && texts.size() > std::numeric_limits<std::size_t>::max() / dim) {
        throw std::invalid_argument("Encoder::encode_batch: output size overflow");
    }
    if (out.size() != texts.size() * dim) {
        throw std::invalid_argument(
            "Encoder::encode_batch: output span size must equal texts.size() * output_dim");
    }
    impl_->encode_many(texts, out);
}

} // namespace simeon
