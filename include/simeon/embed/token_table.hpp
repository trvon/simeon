#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>

#include "simeon/detail/ascii.hpp"
#include "simeon/embed/concepts.hpp"
#include "simeon/geom/manifold.hpp"
#include "simeon/pmi.hpp"
#include "simeon/simd.hpp"
#include "simeon/static_embedding.hpp"

namespace simeon::embed {

enum class TokenPoolMode : std::uint8_t {
    Mean, // Uniform average over matched tokens
    Sif,  // Smooth Inverse Frequency: a / (a + p(w)) (Arora, Liang & Ma 2017)
};

// Corpus word-probability table for label-free SIF weighting.
struct TokenFrequencies {
    std::unordered_map<std::string, float> prob; // lowercased word -> p(w)
    std::uint64_t total_tokens = 0;

    static TokenFrequencies from_corpus(std::span<const std::string_view> docs) {
        std::unordered_map<std::string, std::uint64_t> counts;
        std::uint64_t total = 0;
        std::string buf;
        for (const auto doc : docs) {
            std::size_t i = 0;
            while (i < doc.size()) {
                while (
                    i < doc.size() &&
                    !(detail::ascii_isalnum(static_cast<unsigned char>(doc[i])) || doc[i] == '_'))
                    ++i;
                const std::size_t start = i;
                while (i < doc.size() &&
                       (detail::ascii_isalnum(static_cast<unsigned char>(doc[i])) || doc[i] == '_'))
                    ++i;
                if (i > start) {
                    buf.resize(i - start);
                    for (std::size_t k = 0; k < i - start; ++k)
                        buf[k] = static_cast<char>(
                            detail::ascii_tolower(static_cast<unsigned char>(doc[start + k])));
                    ++counts[buf];
                    ++total;
                }
            }
        }
        TokenFrequencies out;
        out.total_tokens = total;
        if (total > 0) {
            out.prob.reserve(counts.size());
            const double inv = 1.0 / static_cast<double>(total);
            for (const auto& [tok, c] : counts)
                out.prob.emplace(tok, static_cast<float>(static_cast<double>(c) * inv));
        }
        return out;
    }

    float sif_weight(const std::string& tok, float a = 1.0e-3f) const noexcept {
        if (!std::isfinite(a) || a <= 0.0f)
            return 1.0f;
        const auto it = prob.find(tok);
        const float p = (it == prob.end() || !std::isfinite(it->second) || it->second < 0.0f)
                            ? 0.0f
                            : it->second;
        return a / (a + p);
    }
};

// Adapter exposing StaticEmbedding (learned SMSTAT01) as a TokenTable + TextEncoder.
class StaticTokenTableAdapter {
public:
    using manifold_type = geom::SphericalManifold;

    explicit StaticTokenTableAdapter(const StaticEmbedding& table) noexcept : table_(&table) {}
    StaticTokenTableAdapter(const StaticEmbedding&&) = delete;

    std::uint32_t dim() const noexcept { return table_->dim(); }
    std::uint32_t vocab_size() const noexcept { return table_->vocab_size(); }

    bool encode_mean(std::string_view text, std::span<float> out) const {
        return table_->encode(text, out);
    }

    bool encode(std::string_view text, std::span<float> out) const {
        return table_->encode(text, out);
    }

private:
    const StaticEmbedding* table_;
};

// Adapter exposing PmiEmbeddings (unlearned corpus-adaptive spectral) as a TokenTable +
// TextEncoder.
class PmiTokenTableAdapter {
public:
    using manifold_type = geom::SphericalManifold;

    explicit PmiTokenTableAdapter(const PmiEmbeddings& table,
                                  const TokenFrequencies* freqs = nullptr,
                                  TokenPoolMode mode = TokenPoolMode::Mean,
                                  float sif_a = 1.0e-3f) noexcept
        : table_(&table), freqs_(freqs), mode_(mode), sif_a_(sif_a) {}
    PmiTokenTableAdapter(const PmiEmbeddings&&, const TokenFrequencies* = nullptr,
                         TokenPoolMode = TokenPoolMode::Mean, float = 1.0e-3f) = delete;

    std::uint32_t dim() const noexcept { return table_->dim(); }
    std::uint32_t vocab_size() const noexcept { return table_->vocab_size(); }

    bool encode_mean(std::string_view text, std::span<float> out) const {
        return encode_impl(text, out, TokenPoolMode::Mean);
    }

    bool encode(std::string_view text, std::span<float> out) const {
        return encode_impl(text, out, mode_);
    }

private:
    bool encode_impl(std::string_view text, std::span<float> out, TokenPoolMode mode) const {
        const std::uint32_t d = table_->dim();
        if (d == 0 || out.size() != d)
            return false;
        std::fill(out.begin(), out.end(), 0.0f);
        std::size_t matched = 0;
        std::size_t i = 0;
        std::string buf;
        const bool use_sif = (mode == TokenPoolMode::Sif && freqs_ != nullptr);
        while (i < text.size()) {
            while (i < text.size() &&
                   !(detail::ascii_isalnum(static_cast<unsigned char>(text[i])) || text[i] == '_'))
                ++i;
            const std::size_t start = i;
            while (i < text.size() &&
                   (detail::ascii_isalnum(static_cast<unsigned char>(text[i])) || text[i] == '_'))
                ++i;
            if (i > start) {
                buf.resize(i - start);
                for (std::size_t k = 0; k < i - start; ++k)
                    buf[k] = static_cast<char>(
                        detail::ascii_tolower(static_cast<unsigned char>(text[start + k])));
                if (const float* row = table_->row(buf)) {
                    const float w = use_sif ? freqs_->sif_weight(buf, sif_a_) : 1.0f;
                    simd::saxpy(out.data(), row, w, d);
                    ++matched;
                }
            }
        }
        if (matched == 0)
            return false;
        return simd::l2_normalize(out.data(), d) > 0.0f;
    }

    const PmiEmbeddings* table_;
    const TokenFrequencies* freqs_;
    TokenPoolMode mode_;
    float sif_a_;
};

static_assert(TokenTable<StaticTokenTableAdapter>);
static_assert(TextEncoder<StaticTokenTableAdapter>);
static_assert(TokenTable<PmiTokenTableAdapter>);
static_assert(TextEncoder<PmiTokenTableAdapter>);

} // namespace simeon::embed
