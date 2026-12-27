#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace simeon::geom {

struct SQ8Config {
    static constexpr std::uint32_t kMaxBlocks = 8;
    // Guarantees exact int32_t accumulation in simd::dot_i8 without overflow for [-127, 127]:
    // 131072 * 127 * 127 = 2,114,060,288 < INT32_MAX.
    static constexpr std::uint32_t kMaxTotalDim = 131072u;

    std::array<std::uint32_t, kMaxBlocks> block_dims{};
    std::uint32_t num_blocks = 0;

    static constexpr SQ8Config uniform(std::uint32_t dim) noexcept {
        SQ8Config cfg{};
        cfg.block_dims[0] = dim;
        cfg.num_blocks = 1;
        return cfg;
    }

    static constexpr SQ8Config split2(std::uint32_t d1, std::uint32_t d2) noexcept {
        SQ8Config cfg{};
        cfg.block_dims[0] = d1;
        cfg.block_dims[1] = d2;
        cfg.num_blocks = 2;
        return cfg;
    }

    constexpr bool valid() const noexcept {
        if (num_blocks == 0 || num_blocks > kMaxBlocks)
            return false;
        std::uint64_t sum = 0;
        for (std::uint32_t b = 0; b < num_blocks; ++b) {
            if (block_dims[b] == 0)
                return false;
            sum += static_cast<std::uint64_t>(block_dims[b]);
            if (sum > kMaxTotalDim)
                return false;
        }
        return true;
    }

    constexpr std::uint32_t total_dim() const noexcept {
        if (!valid())
            return 0;
        std::uint32_t sum = 0;
        for (std::uint32_t b = 0; b < num_blocks; ++b)
            sum += block_dims[b];
        return sum;
    }
};

// Deserialized SMQ8 v1 payload (single vector or contiguous batch).
struct SQ8Encoded {
    SQ8Config config{};
    std::uint32_t count = 0;
    std::vector<std::int8_t> codes; // [count * config.total_dim()]
    std::vector<float> scales;      // [count * config.num_blocks]
};

// Block-aware symmetric [-127, +127] int8 scalar quantizer with per-block float32 absmax/127
// scales and portable ties-to-even rounding. Never emits reserved -128 (0x80) code bytes.
class SplitBlockSQ8 {
public:
    static constexpr std::uint16_t kWireVersion = 1;
    static constexpr std::size_t kWireHeaderBytes = 24;

    explicit SplitBlockSQ8(SQ8Config cfg); // throws std::invalid_argument if !cfg.valid()

    static SplitBlockSQ8 uniform(std::uint32_t dim);
    static SplitBlockSQ8 split2(std::uint32_t d1, std::uint32_t d2);

    const SQ8Config& config() const noexcept { return cfg_; }
    std::uint32_t dim() const noexcept { return total_dim_; }
    std::uint32_t total_dim() const noexcept { return total_dim_; }
    std::uint32_t num_blocks() const noexcept { return cfg_.num_blocks; }
    std::span<const std::uint32_t> block_dims() const noexcept {
        return {cfg_.block_dims.data(), cfg_.num_blocks};
    }

    // Returns true iff scale is canonical +0.0f or a positive normal float <= FLT_MAX / 127.0f.
    static bool is_valid_scale(float scale) noexcept;

    // Zero-allocation symmetric [-127, +127] quantization with ties-to-even rounding on x / scale.
    // Non-destructive: rejects size mismatches or non-finite inputs without mutating outputs.
    // All-zero (or subnormal-scale) blocks are encoded with scale = 0.0f and zero codes.
    bool encode(std::span<const float> vec, std::span<std::int8_t> codes_out,
                std::span<float> scales_out) const noexcept;

    // Zero-allocation dequantization. Rejects size mismatches, invalid scales, or reserved -128
    // code bytes without mutating out.
    bool decode(std::span<const std::int8_t> codes, std::span<const float> scales,
                std::span<float> out) const noexcept;

    // Asymmetric FP32 query x INT8 doc dot product using simd::dot_f32_i8 per block.
    // Returns 0.0f on span size mismatch.
    float dot_asymmetric(std::span<const float> query_f32, std::span<const std::int8_t> doc_codes,
                         std::span<const float> doc_scales) const noexcept;

    // 1x4 blocked asymmetric FP32 query x INT8 batch scoring using simd::dot4_f32_i8 per block.
    // `doc_codes` has `scores_out.size() * total_dim()` bytes and `doc_scales` has
    // `scores_out.size() * num_blocks()` floats. Returns false on span size mismatch without
    // mutating `scores_out`.
    bool score_batch_asymmetric(std::span<const float> query_f32,
                                std::span<const std::int8_t> doc_codes,
                                std::span<const float> doc_scales,
                                std::span<float> scores_out) const noexcept;

    // 1x4 blocked asymmetric FP32 query x indexed INT8 gather scoring using simd::dot4_f32_i8.
    // Scores `doc_indices[i]` into `scores_out[i]` for each i < doc_indices.size().
    // Returns false on span size mismatch or out-of-range index without mutating `scores_out`.
    bool score_gather_asymmetric(std::span<const float> query_f32,
                                 std::span<const std::int8_t> doc_codes,
                                 std::span<const float> doc_scales,
                                 std::span<const std::uint32_t> doc_indices,
                                 std::span<float> scores_out) const noexcept;

    // Symmetric INT8 query x INT8 doc dot product using simd::dot_i8 per block.
    // Precondition: code bytes are valid [-127, 127] (exact int32_t accumulation without
    // wraparound up to kMaxTotalDim = 131072). Returns 0.0f on span size mismatch.
    float dot_symmetric(std::span<const std::int8_t> q_codes, std::span<const float> q_scales,
                        std::span<const std::int8_t> d_codes,
                        std::span<const float> d_scales) const noexcept;

    // 1x4 blocked symmetric INT8 query x INT8 batch scoring using simd::dot4_i8 per block.
    // `doc_codes` has `scores_out.size() * total_dim()` bytes and `doc_scales` has
    // `scores_out.size() * num_blocks()` floats. Returns false on span size mismatch without
    // mutating `scores_out`.
    bool score_batch_symmetric(std::span<const std::int8_t> query_codes,
                               std::span<const float> query_scales,
                               std::span<const std::int8_t> doc_codes,
                               std::span<const float> doc_scales,
                               std::span<float> scores_out) const noexcept;

    // Canonical little-endian SMQ8 v1 serialization for a single quantized vector or batch.
    // Validates sizes, scales, and rejects reserved -128 codes; throws std::invalid_argument on
    // invalid inputs.
    std::vector<std::uint8_t> to_bytes(std::span<const std::int8_t> codes,
                                       std::span<const float> scales) const;
    std::vector<std::uint8_t> to_bytes_batch(std::span<const std::int8_t> codes,
                                             std::span<const float> scales,
                                             std::uint32_t count) const;

    // Bounds- and overflow-checked SMQ8 v1 deserializer. Validates header, dim sums, exact byte
    // length before allocation, finite non-negative non-subnormal scales, and rejects -128 codes.
    // Throws std::invalid_argument on malformed input.
    static SQ8Encoded from_bytes(std::span<const std::uint8_t> bytes);

private:
    SQ8Config cfg_{};
    std::uint32_t total_dim_ = 0;
};

} // namespace simeon::geom
