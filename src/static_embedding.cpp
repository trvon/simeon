#include "simeon/static_embedding.hpp"
#include "simeon/simd.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iterator>
#include <limits>
#include <stdexcept>

#if defined(SIMEON_HAS_NEON)
#include <arm_neon.h>
#endif

namespace simeon {

namespace {

struct CodepointRange {
    std::uint32_t lo;
    std::uint32_t hi;
};

struct FoldEntry {
    std::uint32_t cp;
    std::uint8_t len;
    std::uint8_t utf8[7];
};

#include "static_embedding_unicode.inc"

template <std::size_t N> bool in_ranges(const CodepointRange (&table)[N], std::uint32_t cp) {
    const auto* end = table + N;
    const auto* it = std::upper_bound(
        table, end, cp, [](std::uint32_t v, const CodepointRange& r) { return v < r.lo; });
    return it != table && cp <= (it - 1)->hi;
}

template <std::size_t N> const FoldEntry* find_fold(const FoldEntry (&table)[N], std::uint32_t cp) {
    const auto* end = table + N;
    const auto* it = std::lower_bound(table, end, cp,
                                      [](const FoldEntry& e, std::uint32_t v) { return e.cp < v; });
    return it != end && it->cp == cp ? it : nullptr;
}

constexpr std::uint32_t kReplacement = 0xFFFD;

// Decodes one UTF-8 code point at s[i]; invalid sequences yield U+FFFD and consume one byte.
std::uint32_t next_codepoint(std::string_view s, std::size_t& i) {
    const auto b0 = static_cast<unsigned char>(s[i]);
    auto cont = [&](std::size_t k) -> int {
        if (i + k >= s.size())
            return -1;
        const auto b = static_cast<unsigned char>(s[i + k]);
        return (b & 0xC0) == 0x80 ? (b & 0x3F) : -1;
    };
    if (b0 < 0x80) {
        ++i;
        return b0;
    }
    int n = 0;
    std::uint32_t cp = 0;
    if ((b0 & 0xE0) == 0xC0) {
        n = 1;
        cp = b0 & 0x1F;
    } else if ((b0 & 0xF0) == 0xE0) {
        n = 2;
        cp = b0 & 0x0F;
    } else if ((b0 & 0xF8) == 0xF0) {
        n = 3;
        cp = b0 & 0x07;
    } else {
        ++i;
        return kReplacement;
    }
    for (int k = 1; k <= n; ++k) {
        const int c = cont(static_cast<std::size_t>(k));
        if (c < 0) {
            ++i;
            return kReplacement;
        }
        cp = (cp << 6) | static_cast<std::uint32_t>(c);
    }
    i += static_cast<std::size_t>(n) + 1;
    return cp;
}

void append_utf8(std::string& out, std::uint32_t cp) {
    if (cp < 0x80) {
        out.push_back(static_cast<char>(cp));
    } else if (cp < 0x800) {
        out.push_back(static_cast<char>(0xC0 | (cp >> 6)));
        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    } else if (cp < 0x10000) {
        out.push_back(static_cast<char>(0xE0 | (cp >> 12)));
        out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    } else {
        out.push_back(static_cast<char>(0xF0 | (cp >> 18)));
        out.push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3F)));
        out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    }
}

bool is_whitespace(std::uint32_t cp) {
    if (cp < 0x80)
        return cp == ' ' || cp == '\t' || cp == '\n' || cp == '\r';
    return cp < 0x10000 && in_ranges(kSpaceSeparator, cp);
}

bool is_control(std::uint32_t cp) {
    if (cp == '\t' || cp == '\n' || cp == '\r')
        return false;
    if (cp < 0x80)
        return cp < 0x20 || cp == 0x7F;
    return cp < 0x10000 && in_ranges(kControlOrFormat, cp);
}

// BERT's "Chinese character" blocks (CJK ideographs), padded with spaces by the normalizer.
bool is_cjk(std::uint32_t cp) {
    return (cp >= 0x4E00 && cp <= 0x9FFF) || (cp >= 0x3400 && cp <= 0x4DBF) ||
           (cp >= 0x20000 && cp <= 0x2A6DF) || (cp >= 0x2A700 && cp <= 0x2B73F) ||
           (cp >= 0x2B740 && cp <= 0x2B81F) || (cp >= 0x2B820 && cp <= 0x2CEAF) ||
           (cp >= 0xF900 && cp <= 0xFAFF) || (cp >= 0x2F800 && cp <= 0x2FA1F);
}

bool is_punctuation(std::uint32_t cp) {
    if (cp < 0x80)
        return (cp >= 33 && cp <= 47) || (cp >= 58 && cp <= 64) || (cp >= 91 && cp <= 96) ||
               (cp >= 123 && cp <= 126);
    return cp < 0x10000 && in_ranges(kPunctuation, cp);
}

// Pre-tokenizer whitespace: the normalizer has already turned \t \n \r and Zs into ' '; U+2028
// and U+2029 are still Unicode whitespace.
bool is_split_space(std::uint32_t cp) {
    return is_whitespace(cp) || cp == 0x2028 || cp == 0x2029 || cp == 0x0085;
}

struct Reader {
    std::span<const std::uint8_t> bytes;
    std::size_t pos = 0;

    void need(std::size_t n) const {
        if (bytes.size() - pos < n)
            throw std::runtime_error("StaticEmbedding: truncated table");
    }
    std::uint32_t u32() {
        need(4);
        std::uint32_t v = static_cast<std::uint32_t>(bytes[pos]) |
                          (static_cast<std::uint32_t>(bytes[pos + 1]) << 8) |
                          (static_cast<std::uint32_t>(bytes[pos + 2]) << 16) |
                          (static_cast<std::uint32_t>(bytes[pos + 3]) << 24);
        pos += 4;
        return v;
    }
    std::uint16_t u16() {
        need(2);
        const auto v = static_cast<std::uint16_t>(bytes[pos] | (bytes[pos + 1] << 8));
        pos += 2;
        return v;
    }
};

inline std::uint32_t hash_sv(std::string_view sv) noexcept {
    std::uint64_t h = 0xcbf29ce484222325ULL;
    for (unsigned char c : sv) {
        h ^= c;
        h *= 0x100000001b3ULL;
    }
    h ^= h >> 33;
    h *= 0xff51afd7ed558ccdULL;
    h ^= h >> 33;
    return static_cast<std::uint32_t>(h);
}

} // namespace

void StaticEmbedding::FlatVocabMap::init_for(std::size_t expected_entries) {
    std::size_t cap = 16;
    const std::size_t target = expected_entries * 2;
    while (cap < target)
        cap <<= 1;
    slots.assign(cap, Slot{});
    mask = static_cast<std::uint32_t>(cap - 1);
    count = 0;
}

void StaticEmbedding::FlatVocabMap::emplace(std::string_view key, std::uint32_t id,
                                            const std::string& arena,
                                            const std::vector<std::uint32_t>& offsets) {
    if (slots.empty())
        init_for(8);
    if ((static_cast<std::size_t>(count) + 1) * 2 > slots.size()) {
        // Grow and rehash (only happens for AddedTokenSet if >8 entries).
        std::vector<Slot> old = std::move(slots);
        init_for(old.size());
        for (const Slot& s : old) {
            if (s.id == UINT32_MAX)
                continue;
            std::uint32_t idx = s.hash & mask;
            while (slots[idx].id != UINT32_MAX)
                idx = (idx + 1) & mask;
            slots[idx] = s;
            ++count;
        }
    }
    const std::uint32_t h = hash_sv(key);
    std::uint32_t idx = h & mask;
    while (true) {
        Slot& s = slots[idx];
        if (s.id == UINT32_MAX) {
            s.hash = h;
            s.id = id;
            ++count;
            return;
        }
        if (s.hash == h) {
            const std::uint32_t start = offsets[s.id];
            const std::string_view existing(arena.data() + start, offsets[s.id + 1] - start);
            if (existing == key)
                return; // Keep first entry, matching std::unordered_map::emplace.
        }
        idx = (idx + 1) & mask;
    }
}

std::uint32_t
StaticEmbedding::FlatVocabMap::find(std::string_view key, const std::string& arena,
                                    const std::vector<std::uint32_t>& offsets) const noexcept {
    if (count == 0)
        return UINT32_MAX;
    const std::uint32_t h = hash_sv(key);
    std::uint32_t idx = h & mask;
    while (true) {
        const Slot& s = slots[idx];
        if (s.id == UINT32_MAX)
            return UINT32_MAX;
        if (s.hash == h) {
            const std::uint32_t start = offsets[s.id];
            const std::string_view existing(arena.data() + start, offsets[s.id + 1] - start);
            if (existing == key)
                return s.id;
        }
        idx = (idx + 1) & mask;
    }
}

StaticEmbedding StaticEmbedding::load(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in)
        throw std::runtime_error("StaticEmbedding: cannot open " + path);
    std::vector<std::uint8_t> bytes((std::istreambuf_iterator<char>(in)),
                                    std::istreambuf_iterator<char>());
    return from_bytes(bytes);
}

StaticEmbedding StaticEmbedding::from_bytes(std::span<const std::uint8_t> bytes) {
    Reader r{bytes};
    r.need(8);
    if (std::memcmp(bytes.data(), "SMSTAT01", 8) != 0)
        throw std::runtime_error("StaticEmbedding: bad magic");
    r.pos = 8;
    const std::uint32_t version = r.u32();
    if (version != 1 && version != 2)
        throw std::runtime_error("StaticEmbedding: unsupported version");
    StaticEmbedding e;
    e.dim_ = r.u32();
    const std::uint32_t vocab = r.u32();
    const std::uint32_t flags = r.u32();
    e.unk_id_ = r.u32();
    e.max_word_chars_ = r.u32();
    if (e.dim_ == 0 || e.dim_ > 8192 || vocab == 0 || vocab > (1u << 24))
        throw std::runtime_error("StaticEmbedding: implausible dim or vocabulary size");
    if (e.unk_id_ != UINT32_MAX && e.unk_id_ >= vocab)
        throw std::runtime_error("StaticEmbedding: unk id out of range");
    e.lowercase_ = (flags & 1u) != 0;
    e.strip_accents_ = (flags & 2u) != 0;

    // Each vocab entry requires at least a 2-byte length prefix, 4-byte scale, and `dim` int8
    // weights. Check before reserving to prevent OOM from truncated/malicious headers.
    const std::size_t per_entry_min = 2u + 4u + static_cast<std::size_t>(e.dim_);
    if (static_cast<std::size_t>(vocab) > (bytes.size() - r.pos) / per_entry_min)
        throw std::runtime_error("StaticEmbedding: payload too small for declared vocabulary");

    e.token_offsets_.reserve(static_cast<std::size_t>(vocab) + 1);
    e.token_offsets_.push_back(0);
    e.token_arena_.reserve(static_cast<std::size_t>(vocab) * 8);
    e.ids_.init_for(vocab);
    for (std::uint32_t i = 0; i < vocab; ++i) {
        const std::uint16_t len = r.u16();
        r.need(len);
        const std::string_view tok(reinterpret_cast<const char*>(bytes.data() + r.pos), len);
        r.pos += len;
        {
            std::string_view body(tok);
            if (body.starts_with("##"))
                body.remove_prefix(2);
            std::size_t cps = 0;
            for (std::size_t k = 0; k < body.size();) {
                next_codepoint(body, k);
                ++cps;
            }
            e.max_piece_chars_ = std::max(e.max_piece_chars_, cps);
        }
        if (len > std::numeric_limits<std::uint32_t>::max() - e.token_arena_.size())
            throw std::runtime_error("StaticEmbedding: token arena exceeds 4 GiB limit");
        e.token_arena_.append(tok);
        e.token_offsets_.push_back(static_cast<std::uint32_t>(e.token_arena_.size()));
        e.ids_.emplace(tok, i, e.token_arena_, e.token_offsets_);
    }
    if (version >= 2) {
        const std::uint32_t added = r.u32();
        if (added > vocab)
            throw std::runtime_error("StaticEmbedding: implausible added-token count");
        for (std::uint32_t k = 0; k < added; ++k) {
            const std::uint32_t id = r.u32();
            const std::uint32_t aflags = r.u32();
            if (id >= vocab)
                throw std::runtime_error("StaticEmbedding: added token id out of range");
            const std::string_view content = e.token_view(id);
            if (content.empty())
                throw std::runtime_error("StaticEmbedding: empty added token");
            AddedTokenSet& set = (aflags & 1u) != 0 ? e.addedNormalized_ : e.addedRaw_;
            set.ids.emplace(content, id, e.token_arena_, e.token_offsets_);
            const unsigned char fb = static_cast<unsigned char>(content.front());
            set.firstBytes.set(fb);
            if (set.singleFirstByte == -1)
                set.singleFirstByte = static_cast<int>(fb);
            else if (set.singleFirstByte != static_cast<int>(fb))
                set.singleFirstByte = -2;
            set.maxBytes = std::max(set.maxBytes, content.size());
        }
    }
    r.need(static_cast<std::size_t>(vocab) * 4);
    e.scales_.resize(vocab);
    for (std::uint32_t i = 0; i < vocab; ++i) {
        const std::uint32_t bits = r.u32();
        float f;
        std::memcpy(&f, &bits, sizeof f);
        if (!std::isfinite(f))
            throw std::runtime_error("StaticEmbedding: non-finite row scale");
        e.scales_[i] = f;
    }
    const std::size_t row_bytes = static_cast<std::size_t>(vocab) * e.dim_;
    if (bytes.size() - r.pos != row_bytes)
        throw std::runtime_error("StaticEmbedding: table size does not match header");
    e.rows_.resize(row_bytes);
    std::memcpy(e.rows_.data(), bytes.data() + r.pos, row_bytes);
    return e;
}

void StaticEmbedding::normalize_into(std::string_view text, std::string& out) const {
    const char* src = text.data();
    const std::size_t len = text.size();
    out.resize(len);
    char* dst = out.data();
    std::size_t out_len = 0;
    std::size_t i = 0;
    const bool lc = lowercase_;

    // Fast path for ASCII prefix (covers ~99% of English documents without per-byte push_back).
    while (i < len) {
        const auto byte = static_cast<unsigned char>(src[i]);
        if (byte < 0x80) {
            ++i;
            if (byte >= 0x20 && byte != 0x7F) {
                dst[out_len++] = (lc && byte >= 'A' && byte <= 'Z')
                                     ? static_cast<char>(byte + ('a' - 'A'))
                                     : static_cast<char>(byte);
            } else if (byte == '\t' || byte == '\n' || byte == '\r') {
                dst[out_len++] = ' ';
            }
            continue;
        }
        break;
    }
    out.resize(out_len);
    if (i == len)
        return;

    if (out.capacity() < len + 8)
        out.reserve(len + 8);
    while (i < len) {
        const auto byte = static_cast<unsigned char>(src[i]);
        if (byte < 0x80) {
            ++i;
            if (byte == ' ' || byte == '\t' || byte == '\n' || byte == '\r') {
                out.push_back(' ');
            } else if (byte < 0x20 || byte == 0x7F) {
                continue;
            } else if (lc && byte >= 'A' && byte <= 'Z') {
                out.push_back(static_cast<char>(byte + ('a' - 'A')));
            } else {
                out.push_back(static_cast<char>(byte));
            }
            continue;
        }
        const std::uint32_t cp = next_codepoint(text, i);
        if (cp == kReplacement || is_control(cp))
            continue;
        if (is_whitespace(cp)) {
            out.push_back(' ');
            continue;
        }
        if (is_cjk(cp)) {
            out.push_back(' ');
            append_utf8(out, cp);
            out.push_back(' ');
            continue;
        }
        if (strip_accents_ && cp < 0x10000 && in_ranges(kCombiningMark, cp))
            continue;
        const FoldEntry* fold = nullptr;
        if (strip_accents_ && lc)
            fold = find_fold(kFoldStripLower, cp);
        else if (lc)
            fold = find_fold(kFoldLower, cp);
        else if (strip_accents_)
            fold = find_fold(kFoldStrip, cp);
        if (fold) {
            out.append(reinterpret_cast<const char*>(fold->utf8), fold->len);
        } else if (lc && cp >= 'A' && cp <= 'Z') {
            out.push_back(static_cast<char>(cp + ('a' - 'A')));
        } else {
            append_utf8(out, cp);
        }
    }
}

void StaticEmbedding::wordpiece(std::string_view word, std::vector<std::uint32_t>& out) const {
    if (word.empty())
        return;

    // Whole-word fast path: UTF-8 byte length >= codepoint count, so if word.size() is within both
    // max_word_chars_ and max_piece_chars_, a single transparent string_view probe is exact and
    // skips UTF-8 boundary scanning entirely.
    if (word.size() <= max_word_chars_ && word.size() <= max_piece_chars_) {
        const std::uint32_t hit = ids_.find(word, token_arena_, token_offsets_);
        if (hit != UINT32_MAX) {
            out.push_back(hit);
            return;
        }
    }

    // Code point boundaries of the word (small stack buffer for typical words, thread_local
    // fallback for unusually long tokens).
    std::size_t stack_starts[129];
    std::size_t* starts_ptr = stack_starts;
    std::size_t n = 0;

    thread_local std::vector<std::size_t> heap_starts;
    if (word.size() < 128) {
        for (std::size_t i = 0; i < word.size();) {
            stack_starts[n++] = i;
            if (static_cast<unsigned char>(word[i]) < 0x80)
                ++i;
            else
                next_codepoint(word, i);
        }
        if (n > max_word_chars_) {
            if (unk_id_ != UINT32_MAX)
                out.push_back(unk_id_);
            return;
        }
        stack_starts[n] = word.size();
    } else {
        heap_starts.clear();
        for (std::size_t i = 0; i < word.size();) {
            heap_starts.push_back(i);
            if (static_cast<unsigned char>(word[i]) < 0x80)
                ++i;
            else
                next_codepoint(word, i);
        }
        n = heap_starts.size();
        if (n > max_word_chars_) {
            if (unk_id_ != UINT32_MAX)
                out.push_back(unk_id_);
            return;
        }
        heap_starts.push_back(word.size());
        starts_ptr = heap_starts.data();
    }

    const std::size_t mark = out.size();
    char stack_piece[128];
    thread_local std::string heap_piece;
    std::size_t start = 0;
    while (start < n) {
        std::size_t end = std::min(n, start + max_piece_chars_);
        std::uint32_t found = UINT32_MAX;
        while (start < end) {
            const std::string_view slice =
                word.substr(starts_ptr[start], starts_ptr[end] - starts_ptr[start]);
            std::string_view probe;
            if (start == 0) {
                probe = slice;
            } else if (slice.size() + 2 <= sizeof(stack_piece)) {
                stack_piece[0] = '#';
                stack_piece[1] = '#';
                std::memcpy(stack_piece + 2, slice.data(), slice.size());
                probe = std::string_view(stack_piece, slice.size() + 2);
            } else {
                heap_piece.clear();
                heap_piece.append("##", 2);
                heap_piece.append(slice);
                probe = heap_piece;
            }
            const std::uint32_t hit = ids_.find(probe, token_arena_, token_offsets_);
            if (hit != UINT32_MAX) {
                found = hit;
                break;
            }
            --end;
        }
        if (found == UINT32_MAX) {
            out.resize(mark);
            if (unk_id_ != UINT32_MAX)
                out.push_back(unk_id_);
            return;
        }
        out.push_back(found);
        start = end;
    }
}

template <class Fn>
void StaticEmbedding::splitAdded(std::string_view text, const AddedTokenSet& set,
                                 std::vector<std::uint32_t>& out, Fn&& onSegment) const {
    if (set.empty()) {
        onSegment(text);
        return;
    }
    std::size_t segStart = 0;
    std::size_t i = 0;
    const int uniqueByte = set.singleFirstByte;
    while (i < text.size()) {
        if (uniqueByte >= 0) {
            const void* found = std::memchr(text.data() + i, uniqueByte, text.size() - i);
            if (!found)
                break;
            i = static_cast<std::size_t>(static_cast<const char*>(found) - text.data());
        } else if (!set.firstBytes.test(static_cast<unsigned char>(text[i]))) {
            ++i;
            continue;
        }
        std::size_t matched = 0;
        std::uint32_t id = 0;
        for (std::size_t len = std::min(set.maxBytes, text.size() - i); len > 0; --len) {
            const std::uint32_t hit =
                set.ids.find(text.substr(i, len), token_arena_, token_offsets_);
            if (hit != UINT32_MAX) {
                matched = len;
                id = hit;
                break;
            }
        }
        if (matched == 0) {
            ++i;
            continue;
        }
        if (i > segStart)
            onSegment(text.substr(segStart, i - segStart));
        out.push_back(id);
        i += matched;
        segStart = i;
    }
    if (segStart < text.size())
        onSegment(text.substr(segStart));
}

void StaticEmbedding::pretokenize(std::string_view norm, std::vector<std::uint32_t>& ids) const {
    std::size_t word_start = std::string::npos;
    auto flush = [&](std::size_t end) {
        if (word_start != std::string::npos) {
            wordpiece(norm.substr(word_start, end - word_start), ids);
            word_start = std::string::npos;
        }
    };
    std::size_t i = 0;
    while (i < norm.size()) {
        const std::size_t at = i;
        const auto b0 = static_cast<unsigned char>(norm[i]);
        if (b0 < 0x80) {
            ++i;
            if (b0 == ' ' || b0 == '\t' || b0 == '\n' || b0 == '\r') {
                flush(at);
            } else if ((b0 >= 33 && b0 <= 47) || (b0 >= 58 && b0 <= 64) || (b0 >= 91 && b0 <= 96) ||
                       (b0 >= 123 && b0 <= 126)) {
                flush(at);
                wordpiece(norm.substr(at, 1), ids);
            } else if (word_start == std::string::npos) {
                word_start = at;
            }
            continue;
        }
        const std::uint32_t cp = next_codepoint(norm, i);
        if (is_split_space(cp)) {
            flush(at);
        } else if (is_punctuation(cp)) {
            flush(at);
            wordpiece(norm.substr(at, i - at), ids);
        } else if (word_start == std::string::npos) {
            word_start = at;
        }
    }
    flush(norm.size());
}

void StaticEmbedding::normalizedSegment(std::string_view raw,
                                        std::vector<std::uint32_t>& ids) const {
    thread_local std::string norm;
    normalize_into(raw, norm);
    splitAdded(norm, addedNormalized_, ids,
               [&](std::string_view segment) { pretokenize(segment, ids); });
    if (norm.capacity() > 65536u) {
        std::string().swap(norm);
    }
}

void StaticEmbedding::tokenize_into(std::string_view text, std::vector<std::uint32_t>& ids) const {
    splitAdded(text, addedRaw_, ids,
               [&](std::string_view segment) { normalizedSegment(segment, ids); });
}

std::vector<std::uint32_t> StaticEmbedding::tokenize(std::string_view text) const {
    std::vector<std::uint32_t> ids;
    tokenize_into(text, ids);
    return ids;
}

bool StaticEmbedding::encode(std::string_view text, std::span<float> out) const {
    if (out.size() != dim_)
        throw std::invalid_argument("StaticEmbedding::encode: output size must equal dim()");
    std::fill(out.begin(), out.end(), 0.0f);

    thread_local std::vector<std::uint32_t> token_ids;
    token_ids.clear();
    tokenize_into(text, token_ids);

    // Accumulate straight into `out`: float * int8 rows vectorize; the mean's 1/n cancels in the
    // L2 normalization.
    float* acc = out.data();
    const std::uint32_t dim = dim_;
    const std::size_t num_tokens = token_ids.size();
    const std::uint32_t* tid_ptr = token_ids.data();
    const std::int8_t* rows_base = rows_.data();
    const float* scales_base = scales_.data();
    std::size_t n = 0;
    for (std::size_t k = 0; k < num_tokens; ++k) {
        if (k + 4 < num_tokens) {
            const std::uint32_t next_id = tid_ptr[k + 4];
            if (next_id != unk_id_) {
#if defined(__GNUC__) || defined(__clang__)
                __builtin_prefetch(rows_base + static_cast<std::size_t>(next_id) * dim, 0, 1);
#endif
            }
        }
        const std::uint32_t id = tid_ptr[k];
        if (id == unk_id_)
            continue;
        const float s = scales_base[id];
        const std::int8_t* row = rows_base + static_cast<std::size_t>(id) * dim;
        std::uint32_t d = 0;
#if defined(SIMEON_HAS_NEON)
        const float32x4_t vs = vdupq_n_f32(s);
        for (; d + 16 <= dim; d += 16) {
            const int8x16_t v8 = vld1q_s8(row + d);
            const int16x8_t lo16 = vmovl_s8(vget_low_s8(v8));
            const int16x8_t hi16 = vmovl_s8(vget_high_s8(v8));
            const float32x4_t f0 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo16)));
            const float32x4_t f1 = vcvtq_f32_s32(vmovl_s16(vget_high_s16(lo16)));
            const float32x4_t f2 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi16)));
            const float32x4_t f3 = vcvtq_f32_s32(vmovl_s16(vget_high_s16(hi16)));
            vst1q_f32(acc + d, vfmaq_f32(vld1q_f32(acc + d), f0, vs));
            vst1q_f32(acc + d + 4, vfmaq_f32(vld1q_f32(acc + d + 4), f1, vs));
            vst1q_f32(acc + d + 8, vfmaq_f32(vld1q_f32(acc + d + 8), f2, vs));
            vst1q_f32(acc + d + 12, vfmaq_f32(vld1q_f32(acc + d + 12), f3, vs));
        }
#endif
        for (; d < dim; ++d)
            acc[d] += static_cast<float>(row[d]) * s;
        ++n;
    }
    if (token_ids.capacity() > 16384u) {
        std::vector<std::uint32_t>().swap(token_ids);
    }
    if (n == 0)
        return false;
    const float inv = simd::l2_normalize(acc, dim);
    if (!(inv > 0.0f) || !std::isfinite(inv)) {
        std::fill(out.begin(), out.end(), 0.0f);
        return false;
    }
    return true;
}

std::vector<float> StaticEmbedding::encode(std::string_view text) const {
    std::vector<float> out(dim_);
    encode(text, out);
    return out;
}

} // namespace simeon
