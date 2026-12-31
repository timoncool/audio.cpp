#pragma once

#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

#if defined(__APPLE__) || defined(ACE_MUSIC_TEST_PORTABLE_SECONDS)
#include <limits>
#include <locale>
#include <sstream>
#endif

namespace engine::models::ace_music {

struct DurationPolicy {
    enum class Mode { Fixed, Natural, Target, Maximum };
    Mode mode;
    double seconds;

    static void validate_presence(const std::unordered_map<std::string, std::string> & options,
                                  const std::unordered_map<std::string, std::vector<std::string>> & arrays = {}) {
        for (const auto key : {"natural_duration", "duration_sec", "target_duration_sec", "max_duration_sec"}) {
            if (arrays.count(key))
                throw std::invalid_argument(std::string("ACE Music ") + key + " must be a scalar");
            const auto found = options.find(key);
            if (found != options.end() && found->second.empty())
                throw std::invalid_argument(std::string("ACE Music ") + key + " must not be empty");
        }
    }

    static std::optional<double> parse_seconds(std::string_view text) {
        if (text.empty())
            return std::nullopt;
        double value;
#if defined(__APPLE__) || defined(ACE_MUSIC_TEST_PORTABLE_SECONDS)
        if (text.front() == '+' || text.find_first_not_of("0123456789.eE+-") != std::string_view::npos)
            return std::nullopt;
        std::istringstream input{std::string(text)};
        input.imbue(std::locale::classic());
        if (!(input >> std::noskipws >> value) || !input.eof() || !std::isfinite(value) ||
            value < .08 || value > 600)
            return std::nullopt;
#else
        const auto end = text.data() + text.size();
        const auto parsed = std::from_chars(text.data(), end, value);
        if (parsed.ec != std::errc{} || parsed.ptr != end || !std::isfinite(value) ||
            value < .08 || value > 600)
            return std::nullopt;
#endif
        return value;
    }

    static DurationPolicy select(bool natural, std::optional<float> fixed,
                                 std::optional<double> target, std::optional<double> maximum) {
        if (natural + fixed.has_value() + target.has_value() + maximum.has_value() > 1)
            throw std::invalid_argument("ACE Music natural_duration, duration_sec, target_duration_sec and max_duration_sec are mutually exclusive");
        if (natural)
            return {Mode::Natural, 0};
        const double value = target ? *target : maximum ? *maximum : fixed.value_or(30);
        if (!std::isfinite(value) || value < .08 || value > 600) {
            if (target || maximum)
                throw std::invalid_argument("ACE Music target_duration_sec and max_duration_sec must be 0.08–600");
            throw std::invalid_argument("ACE Music duration_sec must be 0.08–600 and num_inference_steps must be positive");
        }
        return {target ? Mode::Target : maximum ? Mode::Maximum : Mode::Fixed, value};
    }

    bool needs_correction(std::string_view planned, std::string_view requested) const {
        if (mode == Mode::Natural)
            return false;
        if (mode != Mode::Maximum)
            return planned != requested;
        if (!planned.empty() && planned.front() == '+')
            planned.remove_prefix(1);
        const auto value = parse_seconds(planned);
        return !value || *value > seconds;
    }

    std::string maximum_text() const {
#if defined(__APPLE__) || defined(ACE_MUSIC_TEST_PORTABLE_SECONDS)
        // For 0.08..600, fixed notation needs at most one extra fractional digit.
        for (int digits = 0; digits <= std::numeric_limits<double>::max_digits10 + 1; ++digits) {
            std::ostringstream out;
            out.imbue(std::locale::classic());
            out.precision(digits);
            out << std::fixed << seconds;
            if (parse_seconds(out.str()) == seconds)
                return out.str();
        }
        throw std::runtime_error("ACE Music could not format max_duration_sec");
#else
        char buffer[64];
        const auto result = std::to_chars(buffer, buffer + sizeof(buffer), seconds, std::chars_format::general);
        if (result.ec != std::errc{})
            throw std::runtime_error("ACE Music could not format max_duration_sec");
        return std::string(buffer, result.ptr);
#endif
    }

    struct PlanPosition {
        size_t cut;
        size_t indent;
    };

    static PlanPosition maximum_position(std::string_view body) {
        std::optional<size_t> root;
        for (size_t start = body.substr(0, 7) == "<think>" ? 7 : 0; start < body.size();) {
            const auto end = std::min(body.find('\n', start), body.size());
            const auto line = body.substr(start, end - start);
            const auto indent = line.find_first_not_of(" \t\r");
            if (indent != std::string_view::npos && line[indent] != '#' && line.substr(indent, 3) != "---") {
                // Block scalar contents (e.g. caption: |) are deeper than the root mapping.
                if (!root)
                    root = indent;
                if (indent == *root) {
                    for (const std::string_view key : {"duration", "'duration'", "\"duration\""}) {
                        if (line.substr(indent, key.size()) != key)
                            continue;
                        const auto colon = line.find_first_not_of(" \t", indent + key.size());
                        if (colon != std::string_view::npos && line[colon] == ':')
                            return {start, indent};
                    }
                }
            }
            start = end + 1;
        }
        return {body.size(), root.value_or(0)};
    }

    void correct_plan(std::string & plan, PlanPosition position, const std::string & requested) const {
        if (mode != Mode::Maximum && plan[position.cut] == '\n')
            ++position.cut;
        plan.resize(position.cut);
        if (mode == Mode::Maximum) {
            if (!plan.empty() && plan.back() != '\n')
                plan += '\n';
            plan.append(position.indent, ' ');
        }
        plan += "duration: " + requested + "\n";
    }

    int64_t music_limit(int64_t prefix_tokens, int64_t alignment) const {
        const auto available = 24576 / alignment * alignment - prefix_tokens;
        if (mode == Mode::Natural) {
            if (available < 2)
                throw std::invalid_argument("ACE Music context has room for fewer than two music frames");
            return std::min<int64_t>(15000, available);
        }
        if (mode == Mode::Fixed)
            return static_cast<int64_t>(std::floor(static_cast<float>(seconds) * 25));
        // Compare in seconds so rounding the product cannot cross a frame boundary.
        const auto whole_frames = [&](double rate) {
            const auto nearest = std::llround(seconds * rate);
            return seconds < nearest / rate ? nearest - 1 : nearest;
        };
        const auto frames = whole_frames(25);
        if (mode == Mode::Maximum)
            return frames;
        if (available < frames)
            throw std::invalid_argument("ACE Music prompt and generation exceed the 24576-token context after padding");
        const auto limit = seconds <= 40 ? frames + 100 : seconds >= 200 ? frames + 500 :
                           whole_frames(27.5);
        return std::min<int64_t>({available, 15000, limit});
    }
};

} // namespace engine::models::ace_music
