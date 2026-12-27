#pragma once

// Static (lookup) text embeddings: WordPiece tokens -> mean of table rows -> L2 normalize.
//
// The table is a SMSTAT01 file (see tools/static_embedding/export_static_table.py), typically
// exported from a model2vec model with PCA and per-row int8. Tokenization follows HuggingFace's
// BertNormalizer, BertPreTokenizer and WordPiece. Limits: accent stripping and lowercasing are
// exact for Latin, Greek and Cyrillic (tables generated from Unicode data); other scripts pass
// through unchanged.

#include <bitset>
#include <cstdint>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace simeon {

class StaticEmbedding {
public:
    // Parses a SMSTAT01 table. Throws std::runtime_error on a malformed or truncated file.
    static StaticEmbedding load(const std::string& path);
    static StaticEmbedding from_bytes(std::span<const std::uint8_t> bytes);

    std::uint32_t dim() const noexcept { return dim_; }
    std::uint32_t vocab_size() const noexcept {
        return token_offsets_.empty() ? 0u : static_cast<std::uint32_t>(token_offsets_.size() - 1);
    }
    // UINT32_MAX when the table has no unknown token.
    std::uint32_t unk_id() const noexcept { return unk_id_; }

    // WordPiece ids for `text`, unknown words included as unk_id().
    std::vector<std::uint32_t> tokenize(std::string_view text) const;

    // Mean of the rows of the known tokens of `text`, L2-normalized, written to `out` (dim()
    // floats). Returns false (and writes zeros) when no known token is found.
    bool encode(std::string_view text, std::span<float> out) const;
    std::vector<float> encode(std::string_view text) const;

private:
    // Compact open-addressed hash table with transparent std::string_view lookup.
    // Keys live in StaticEmbedding::token_arena_ (indexed by token_offsets_), so lookups
    // never allocate and hash-tag mismatches reject misses without touching the arena.
    struct FlatVocabMap {
        struct Slot {
            std::uint32_t hash = 0;
            std::uint32_t id = UINT32_MAX;
        };
        std::vector<Slot> slots;
        std::uint32_t mask = 0;
        std::uint32_t count = 0;

        bool empty() const noexcept { return count == 0; }
        void init_for(std::size_t expected_entries);
        void emplace(std::string_view key, std::uint32_t id, const std::string& arena,
                     const std::vector<std::uint32_t>& offsets);
        std::uint32_t find(std::string_view key, const std::string& arena,
                           const std::vector<std::uint32_t>& offsets) const noexcept;
    };

    // Added tokens (HuggingFace AddedVocabulary): matched leftmost-longest before
    // pre-tokenization; non-normalized ones on the raw text, normalized ones after normalization.
    struct AddedTokenSet {
        FlatVocabMap ids;
        std::bitset<256> firstBytes;
        int singleFirstByte = -1; // -1: none, >=0: unique first byte, -2: multiple
        std::size_t maxBytes = 0;
        bool empty() const noexcept { return ids.empty(); }
    };

    std::string_view token_view(std::uint32_t id) const noexcept {
        const std::uint32_t start = token_offsets_[id];
        return std::string_view(token_arena_.data() + start, token_offsets_[id + 1] - start);
    }

    void normalize_into(std::string_view text, std::string& out) const;
    void tokenize_into(std::string_view text, std::vector<std::uint32_t>& out) const;
    void wordpiece(std::string_view word, std::vector<std::uint32_t>& out) const;
    void pretokenize(std::string_view normalized, std::vector<std::uint32_t>& out) const;
    void normalizedSegment(std::string_view raw, std::vector<std::uint32_t>& out) const;
    template <class Fn>
    void splitAdded(std::string_view text, const AddedTokenSet& set,
                    std::vector<std::uint32_t>& out, Fn&& onSegment) const;

    std::uint32_t dim_ = 0;
    std::uint32_t unk_id_ = UINT32_MAX;
    std::uint32_t max_word_chars_ = 100;
    // Longest vocabulary piece in code points ("##" excluded); longer substrings cannot match.
    std::size_t max_piece_chars_ = 0;
    bool lowercase_ = true;
    bool strip_accents_ = true;
    std::string token_arena_;
    std::vector<std::uint32_t> token_offsets_;
    FlatVocabMap ids_;
    AddedTokenSet addedRaw_;        // normalized = false (e.g. special tokens)
    AddedTokenSet addedNormalized_; // normalized = true
    std::vector<float> scales_;
    std::vector<std::int8_t> rows_;
};

} // namespace simeon
