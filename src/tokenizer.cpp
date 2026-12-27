#include "simeon/tokenizer.hpp"

#include "simeon/detail/tokenizer_fast.hpp"

namespace simeon {

void tokenize(std::string_view text, const TokenizerConfig& cfg, NGramEmitter& sink) {
    detail::tokenize_fast(text, cfg, sink);
}

} // namespace simeon
