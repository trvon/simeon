#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string>
#include <string_view>
#include <type_traits>

#include "simeon/detail/ascii.hpp"
#include "simeon/tokenizer.hpp"
#include "simeon/tokenizer_bpe.hpp"

namespace simeon::detail {

inline constexpr std::array<std::uint8_t, 256> make_word_char_table() noexcept {
    std::array<std::uint8_t, 256> t{};
    for (int i = 0; i < 256; ++i) {
        const auto c = static_cast<unsigned char>(i);
        t[static_cast<std::size_t>(i)] = (ascii_isalnum(c) || c == '_') ? 1U : 0U;
    }
    return t;
}

inline constexpr std::array<std::uint8_t, 256> make_boundary_word_char_table() noexcept {
    std::array<std::uint8_t, 256> t{};
    for (int i = 0; i < 256; ++i) {
        const auto c = static_cast<unsigned char>(i);
        // Preserve every high-bit byte so a valid UTF-8 sequence is never split or discarded.
        t[static_cast<std::size_t>(i)] = (c >= 0x80 || ascii_isalnum(c) || c == '_') ? 1U : 0U;
    }
    return t;
}

inline constexpr auto kWordCharTable = make_word_char_table();
inline constexpr auto kBoundaryWordCharTable = make_boundary_word_char_table();

[[nodiscard]] inline bool is_word_char_fast(unsigned char c) noexcept {
    return kWordCharTable[c] != 0;
}

[[nodiscard]] inline bool is_boundary_word_char_fast(unsigned char c) noexcept {
    return kBoundaryWordCharTable[c] != 0;
}

template <class Sink>
inline void emit_char_ngrams_fast(std::string_view text, std::uint32_t k_min, std::uint32_t k_max,
                                  Sink& sink) {
    const std::size_t n = text.size();
    if (n == 0)
        return;
    const char* ptr = text.data();
    for (std::uint32_t k = k_min; k <= k_max; ++k) {
        if (n < k)
            break;
        const std::size_t last = n - k;
        if (k == 3) {
            for (std::size_t i = 0; i <= last; ++i) {
                sink.on_token(std::string_view(ptr + i, 3), 1.0f);
            }
        } else if (k == 4) {
            for (std::size_t i = 0; i <= last; ++i) {
                sink.on_token(std::string_view(ptr + i, 4), 1.0f);
            }
        } else if (k == 5) {
            for (std::size_t i = 0; i <= last; ++i) {
                sink.on_token(std::string_view(ptr + i, 5), 1.0f);
            }
        } else {
            for (std::size_t i = 0; i <= last; ++i) {
                sink.on_token(std::string_view(ptr + i, k), 1.0f);
            }
        }
    }
}

template <class Sink> inline void emit_word_tokens_fast(std::string_view text, Sink& sink) {
    const std::size_t n = text.size();
    const char* ptr = text.data();
    std::size_t i = 0;
    while (i < n) {
        while (i < n && !is_word_char_fast(static_cast<unsigned char>(ptr[i])))
            ++i;
        const std::size_t start = i;
        while (i < n && is_word_char_fast(static_cast<unsigned char>(ptr[i])))
            ++i;
        if (start < i)
            sink.on_token(std::string_view(ptr + start, i - start), 0.5f);
    }
}

template <class Sink>
inline void emit_word_bounded_char_ngrams_fast(std::string_view text, std::uint32_t k_min,
                                               std::uint32_t k_max, Sink& sink) {
    const std::size_t n = text.size();
    const char* ptr = text.data();
    std::size_t i = 0;
    char stack_buf[64];
    std::string heap_buf;
    while (i < n) {
        while (i < n && !is_boundary_word_char_fast(static_cast<unsigned char>(ptr[i])))
            ++i;
        const std::size_t start = i;
        while (i < n && is_boundary_word_char_fast(static_cast<unsigned char>(ptr[i])))
            ++i;
        if (start == i)
            continue;
        const std::size_t len = i - start;
        if (len + 2 <= sizeof(stack_buf)) {
            stack_buf[0] = '<';
            std::memcpy(stack_buf + 1, ptr + start, len);
            stack_buf[len + 1] = '>';
            emit_char_ngrams_fast(std::string_view(stack_buf, len + 2), k_min, k_max, sink);
        } else {
            heap_buf.clear();
            heap_buf.reserve(len + 2);
            heap_buf.push_back('<');
            heap_buf.append(ptr + start, len);
            heap_buf.push_back('>');
            emit_char_ngrams_fast(heap_buf, k_min, k_max, sink);
        }
    }
}

template <class Sink>
inline void emit_subword_tokens_fast(std::string_view text, const BpeMerges& bpe, Sink& sink) {
    const std::size_t n = text.size();
    const char* ptr = text.data();
    std::size_t i = 0;
    if constexpr (std::is_base_of_v<NGramEmitter, Sink>) {
        while (i < n) {
            while (i < n && !is_word_char_fast(static_cast<unsigned char>(ptr[i])))
                ++i;
            const std::size_t start = i;
            while (i < n && is_word_char_fast(static_cast<unsigned char>(ptr[i])))
                ++i;
            if (start < i)
                bpe.apply(std::string_view(ptr + start, i - start), sink);
        }
    } else {
        struct EmitterAdapter final : public NGramEmitter {
            Sink& inner;
            explicit EmitterAdapter(Sink& s) : inner(s) {}
            void on_token(std::string_view token, float weight) override {
                inner.on_token(token, weight);
            }
        } adapter(sink);
        while (i < n) {
            while (i < n && !is_word_char_fast(static_cast<unsigned char>(ptr[i])))
                ++i;
            const std::size_t start = i;
            while (i < n && is_word_char_fast(static_cast<unsigned char>(ptr[i])))
                ++i;
            if (start < i)
                bpe.apply(std::string_view(ptr + start, i - start), adapter);
        }
    }
}

template <class Sink>
inline void tokenize_fast(std::string_view text, const TokenizerConfig& cfg, Sink& sink) {
    if (cfg.emit_char) {
        if (cfg.char_ngram_scope == CharNGramScope::WordBounded)
            emit_word_bounded_char_ngrams_fast(text, cfg.ngram_min, cfg.ngram_max, sink);
        else
            emit_char_ngrams_fast(text, cfg.ngram_min, cfg.ngram_max, sink);
    }
    if (cfg.emit_word)
        emit_word_tokens_fast(text, sink);
    if (cfg.bpe != nullptr)
        emit_subword_tokens_fast(text, *cfg.bpe, sink);
}

} // namespace simeon::detail
