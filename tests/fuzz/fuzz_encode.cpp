// libFuzzer harness for simeon::Encoder::encode. Best run under ASAN+UBSAN.
//
//   meson setup buildfuzz -Denable_fuzz=true -Db_sanitize=address,undefined \
//     -Db_lundef=false --buildtype=debug
//   meson compile -C buildfuzz
//   ./buildfuzz/tests/fuzz/fuzz_encode -max_total_time=60

#include <cstddef>
#include <cstdint>
#include <string_view>
#include <vector>

#include "simeon/simeon.hpp"

namespace {

simeon::Encoder& shared_encoder(bool sqrt_tf) {
    static simeon::Encoder enc_raw([] {
        simeon::EncoderConfig cfg;
        cfg.ngram_mode = simeon::NGramMode::CharAndWord;
        cfg.ngram_min = 3;
        cfg.ngram_max = 5;
        cfg.char_ngram_scope = simeon::CharNGramScope::WordBounded;
        cfg.sketch_dim = 1024;
        cfg.output_dim = 128;
        cfg.projection = simeon::ProjectionMode::Fwht;
        cfg.l2_normalize = true;
        return cfg;
    }());
    static simeon::Encoder enc_sqrt([] {
        simeon::EncoderConfig cfg;
        cfg.ngram_mode = simeon::NGramMode::CharAndWord;
        cfg.ngram_min = 3;
        cfg.ngram_max = 5;
        cfg.char_ngram_scope = simeon::CharNGramScope::WordBounded;
        cfg.feature_weighting = simeon::FeatureWeighting::SqrtTf;
        cfg.sketch_dim = 1024;
        cfg.output_dim = 128;
        cfg.projection = simeon::ProjectionMode::Fwht;
        cfg.l2_normalize = true;
        return cfg;
    }());
    return sqrt_tf ? enc_sqrt : enc_raw;
}

} // namespace

extern "C" int LLVMFuzzerTestOneInput(const std::uint8_t* data, std::size_t size) {
    if (size == 0)
        return 0;
    auto& enc = shared_encoder((data[0] & 1u) != 0);
    static thread_local std::vector<float> out(enc.output_dim());
    const std::string_view text(reinterpret_cast<const char*>(data + 1), size - 1);
    enc.encode(text, out.data());
    return 0;
}
