#include "engine/models/ace_music/duration.h"

#include <cassert>
#include <iostream>
#include <limits>

using engine::models::ace_music::DurationPolicy;

template<class Action>
void expect_invalid(Action action) {
    try {
        action();
    } catch (const std::invalid_argument &) {
        return;
    }
    throw std::runtime_error("expected invalid duration request");
}

int main() {
    for (const char * text : {"0.08", "4.2", "120", "600", "0.08000000000000002"}) {
        const auto limit = DurationPolicy::select(false, {}, {}, DurationPolicy::parse_seconds(text));
        assert(limit.maximum_text() == text);
    }
    DurationPolicy::validate_presence({});
    for (const auto key : {"duration_sec", "target_duration_sec", "max_duration_sec", "natural_duration"}) {
        expect_invalid([&] { DurationPolicy::validate_presence({{key, ""}}); });
        expect_invalid([&] { DurationPolicy::validate_presence({}, {{key, {}}}); });
        expect_invalid([&] { DurationPolicy::validate_presence({}, {{key, {"1"}}}); });
    }
    expect_invalid([] { DurationPolicy::validate_presence({{"natural_duration", "true"}}, {{"max_duration_sec", {}}}); });
    expect_invalid([] { DurationPolicy::validate_presence({{"natural_duration", "true"}, {"target_duration_sec", ""}}); });
    for (const auto invalid : {"", " ", " 4", "4 ", "\t4", "4\n", "nan", "inf", "4.2s", ".079", "600.1",
                               "0x1p2", "4,2", "-4", "1e9999", "1e", "1e+", "1E-", "4.2.1"})
        assert(!DurationPolicy::parse_seconds(invalid));
    assert(!DurationPolicy::parse_seconds(std::string_view("4\0.2", 4)));
    assert(DurationPolicy::parse_seconds(std::string_view("4.29s", 3)) == 4.2);
    assert(DurationPolicy::parse_seconds(".08") == .08);
    assert(DurationPolicy::parse_seconds("600") == 600);
    assert(DurationPolicy::parse_seconds("4.") == 4);
    assert(DurationPolicy::parse_seconds("1.5e+2") == 150);
    assert(DurationPolicy::parse_seconds("8E-2") == .08);
    assert(DurationPolicy::parse_seconds("119.99999999999999") == std::nextafter(120., 0.));
    const auto defaults = DurationPolicy::select(false, {}, {}, {});
    assert(defaults.seconds == 30 && defaults.music_limit(100, 256) == 750);
    assert(defaults.needs_correction("", "30"));
    const auto fixed = DurationPolicy::select(false, 120, {}, {});
    assert(fixed.music_limit(100, 256) == 3000);
    assert(fixed.needs_correction("120.0", "120"));
    assert(!fixed.needs_correction("120", "120"));
    expect_invalid([] { DurationPolicy::select(true, 30, {}, {}); });
    expect_invalid([] { DurationPolicy::select(true, {}, 120, {}); });
    expect_invalid([] { DurationPolicy::select(true, {}, {}, 120); });
    expect_invalid([] { DurationPolicy::select(false, 30, 120, {}); });
    expect_invalid([] { DurationPolicy::select(false, 30, {}, 120); });
    expect_invalid([] { DurationPolicy::select(false, {}, 120, 120); });

    const auto target = DurationPolicy::select(false, {}, 120, {});
    assert(target.needs_correction("132", "120"));
    assert(target.music_limit(100, 256) == 3300);
    assert(target.music_limit(20900, 1000) == 3100);
    assert(target.music_limit(21000, 1000) == 3000);
    expect_invalid([&] { target.music_limit(21001, 1000); });
    assert(DurationPolicy::select(false, {}, .08, {}).music_limit(100, 1) == 102);
    assert(DurationPolicy::select(false, {}, .2, {}).music_limit(100, 1) == 105);
    assert(DurationPolicy::select(false, {}, .1999, {}).music_limit(100, 1) == 104);
    assert(DurationPolicy::select(false, {}, 40.8, {}).music_limit(100, 1) == 1122);
    const auto fractional = DurationPolicy::parse_seconds("4.2");
    assert(DurationPolicy::select(false, {}, fractional, {}).music_limit(100, 1) == 205);
    assert(DurationPolicy::select(false, {}, {}, fractional).music_limit(100, 1) == 105);
    assert(DurationPolicy::select(false, {}, {}, 4.19999999).music_limit(100, 1) == 104);
    assert(DurationPolicy::select(false, {}, {}, .28).music_limit(100, 1) == 7);
    assert(DurationPolicy::select(false, {}, 300, {}).music_limit(100, 1) == 8000);
    assert(DurationPolicy::select(false, {}, 600, {}).music_limit(100, 1) == 15000);

    const auto natural = DurationPolicy::select(true, {}, {}, {});
    assert(natural.music_limit(100, 256) == 15000);
    assert(natural.music_limit(23998, 1000) == 2);
    expect_invalid([&] { natural.music_limit(23999, 1000); });
    const auto maximum = DurationPolicy::select(false, {}, {}, 120);
    for (const auto malformed : {" [90]", "\n  - 90", "\n  seconds: 90"}) {
        std::string plan = std::string("<think>\nbpm: 80\nduration:") + malformed + "\ncaption: old\n</think>";
        maximum.correct_plan(plan, DurationPolicy::maximum_position(plan), "120");
        assert(plan == "<think>\nbpm: 80\nduration: 120\n");
    }
    const std::string caption = "<think>\n  caption: |\n    duration: 45\n    guitar\n  bpm: 80\n";
    for (const auto suffix : {"  duration : 180\n", "  duration :\n    - 90\n", "  duration:\n    seconds: 90\n", ""}) {
        std::string plan = caption + suffix;
        const auto position = DurationPolicy::maximum_position(plan);
        assert(position.cut == caption.size() && position.indent == 2);
        maximum.correct_plan(plan, position, maximum.maximum_text());
        assert(plan == caption + "  duration: 120\n");
    }
    const std::string quoted_prefix = "<think>\n  # 'duration': 30\n  caption: |\n    \"duration\": 45\n"
                                      "  'duration_sec': 60\n  bpm: 80\n";
    for (const auto key : {"'duration' ", "\"duration\"\t"}) {
        for (const auto value : {" '+180'", "\n    - 90", "\n    seconds: 90"}) {
            std::string plan = quoted_prefix + "  " + key + ":" + value + "\nlanguage: en\n";
            const auto position = DurationPolicy::maximum_position(plan);
            assert(position.cut == quoted_prefix.size() && position.indent == 2);
            maximum.correct_plan(plan, position, maximum.maximum_text());
            assert(plan == quoted_prefix + "  duration: 120\n");
        }
    }
    assert(!DurationPolicy::parse_seconds("+90"));
    for (const auto planned : {"+0.08", "+90", "+120"})
        assert(!maximum.needs_correction(planned, "120"));
    for (const auto planned : {"+", "++90", "+-90", "+nan", "+inf", "+90s", "+0.079", "+120.01", "+180"})
        assert(maximum.needs_correction(planned, "120"));
    const auto precise = DurationPolicy::select(false, {}, {}, DurationPolicy::parse_seconds("119.99999999999999"));
    assert(precise.maximum_text() == "119.99999999999999");
    assert(precise.needs_correction("120", precise.maximum_text()));
    assert(!precise.needs_correction(precise.maximum_text(), precise.maximum_text()));
    assert(precise.music_limit(100, 1) == 2999);
    assert(maximum.music_limit(100, 256) == 3000);
    for (const auto planned : {"0.08", "90.5", "120"}) {
        assert(!maximum.needs_correction(planned, "120"));
        assert(!natural.needs_correction(planned, ""));
    }
    for (const auto planned : {"", "[90]", "{seconds: 90}", "unknown", "90s", "nan", "inf", "0.07", "-1", "120.1"}) {
        assert(maximum.needs_correction(planned, "120"));
        assert(!natural.needs_correction(planned, ""));
    }
    expect_invalid([] { DurationPolicy::select(false, .08F, {}, {}); });
    expect_invalid([] { DurationPolicy::select(false, std::nextafter(.08F, 0.F), {}, {}); });
    assert(DurationPolicy::select(false, std::nextafter(.08F, 1.F), {}, {}).music_limit(100, 1) == 2);
    assert(DurationPolicy::select(false, {}, {}, .08).music_limit(100, 1) == 2);
    assert(DurationPolicy::select(false, {}, {}, 600).music_limit(100, 1) == 15000);
    for (float invalid : {.079F, 601.F, std::numeric_limits<float>::quiet_NaN(),
                          std::numeric_limits<float>::infinity()}) {
        expect_invalid([&] { DurationPolicy::select(false, invalid, {}, {}); });
        expect_invalid([&] { DurationPolicy::select(false, {}, invalid, {}); });
        expect_invalid([&] { DurationPolicy::select(false, {}, {}, invalid); });
    }
    std::cout << "ACE Music duration policies passed\n";
}
