#pragma once
#include <string_view>
#include <vector>
#include <cstddef>

namespace engine::mat_tts_v3 {
struct word_span {
    size_t begin, end; // Half-open phoneme range, excludes separators.
};
struct utterance {
    std::vector<int> ids;
    std::vector<word_span> words;
};
// Input after text normalization and accentuation. Never guess a missing
// stress on an ambiguous polysyllable, or overwrite an explicit stress.
utterance phonemize_ru(std::string_view prepared);
}
