#include "engine/framework/midi/midi_file.h"
#include "engine/models/muscriptor/tokenizer.h"

#include <algorithm>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace engine::models::muscriptor;

const MuScriptorTokenizer tokenizer;

int32_t id(const std::string & type, int value = 0) {
    const auto & vocab = tokenizer.vocab();
    for (size_t i = 0; i < vocab.size(); ++i) {
        if (vocab[i].type == type && vocab[i].value == value) {
            return static_cast<int32_t>(i);
        }
    }
    throw std::runtime_error("Missing token: " + type + ":" + std::to_string(value));
}

void require(bool condition, const std::string & message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

struct ExpectedNote {
    int pitch;
    double start;
    double end;
    bool drum = false;
};

void check_notes(
    const std::string & name,
    const std::vector<MuScriptorEvent> & events,
    const std::vector<ExpectedNote> & expected) {
    require(events.size() == 2 * expected.size(), name + ": wrong event count");
    size_t starts = 0;
    std::vector<bool> ended(expected.size());
    for (const auto & event : events) {
        if (event.kind == MuScriptorEvent::Kind::Start) {
            const auto & start = event.start;
            require(starts < expected.size() && start.index == static_cast<int>(starts), name + ": sparse index");
            const auto & note = expected[starts++];
            require(start.pitch == note.pitch && start.start_time == note.start &&
                start.instrument == (note.drum ? "drums" : "acoustic_piano"), name + ": wrong start");
        } else {
            const auto index = static_cast<size_t>(event.end.start_event_index);
            require(index < starts && !ended[index], name + ": orphan or duplicate end");
            require(event.end.end_time == expected[index].end, name + ": wrong end");
            ended[index] = true;
        }
    }

    auto midi = engine::midi::read_standard_midi_file(muscriptor_events_to_midi_bytes(events));
    require(midi.notes.size() == expected.size(), name + ": wrong SMF note count");
    const double ticks_per_second = 2.0 * midi.ticks_per_beat;
    for (const auto & note : expected) {
        const auto match = std::find_if(midi.notes.begin(), midi.notes.end(), [&](const auto & item) {
            return item.pitch == note.pitch && (item.channel == 9) == note.drum &&
                item.onset_tick / ticks_per_second == note.start &&
                item.offset_tick / ticks_per_second <= note.end &&
                (item.offset_tick + 1) / ticks_per_second > note.end;
        });
        require(match != midi.notes.end(), name + ": SMF differs from events");
        midi.notes.erase(match);
    }
    std::cout << "PASS " << name << ": " << starts << " notes, SMF OK\n";
}

std::vector<MuScriptorEvent> check_batches(
    const std::vector<MuScriptorGeneratedChunk> & chunks,
    double duration,
    size_t batch_size,
    const std::vector<size_t> & event_counts) {
    const auto final_events = tokenizer.decode_chunks(chunks, duration);
    std::vector<MuScriptorEvent> published;
    for (size_t begin = 0; begin < chunks.size(); begin += batch_size) {
        const size_t end = std::min(begin + batch_size, chunks.size());
        const std::vector<MuScriptorGeneratedChunk> prefix(chunks.begin(), chunks.begin() + end);
        const auto decoded = tokenizer.decode_chunks(prefix, duration, end == chunks.size());
        require(decoded.size() == event_counts.at(begin / batch_size), "Wrong batch event count");
        require(published.size() <= decoded.size() && decoded.size() <= final_events.size(), "Unstable prefix size");
        for (size_t i = 0; i < decoded.size(); ++i) {
            require(muscriptor_event_to_json(decoded[i]) == muscriptor_event_to_json(final_events[i]),
                "Batch is not a prefix of the final events");
        }
        published.insert(published.end(), decoded.begin() + published.size(), decoded.end());
    }
    require(muscriptor_events_to_json(published) == muscriptor_events_to_json(final_events),
        "Published events differ from final JSON");
    return final_events;
}

}  // namespace

int main() {
    try {
        const MuScriptorGeneratedChunk edge{{
            id("tie"), id("program"), id("velocity", 1), id("shift", 490), id("pitch", 60),
            id("shift", 499), id("drum", 36), id("shift", 500), id("pitch", 63), id("drum", 38),
            id("shift", 550), id("velocity"), id("pitch", 60), id("pitch", 63),
        }};
        check_notes("unlimited", tokenizer.decode_chunks({edge}),
            {{60, 4.9, 5.5}, {36, 4.99, 5.0, true}, {63, 5.0, 5.5}, {38, 5.0, 5.01, true}});
        check_notes("exact 5s", tokenizer.decode_chunks({edge}, 5.0),
            {{60, 4.9, 5.0}, {36, 4.99, 5.0, true}});

        const MuScriptorGeneratedChunk short_clip{{
            id("tie"), id("program"), id("velocity", 1), id("pitch", 64),
            id("shift", 5), id("pitch", 65), id("drum", 40),
            id("shift", 8), id("velocity"), id("pitch", 64),
        }};
        check_notes("under 10ms", tokenizer.decode_chunks({short_clip}, 0.009), {});
        check_notes("partial frame", tokenizer.decode_chunks({short_clip}, 0.05975), {{64, 0.0, 0.05975}});
        check_notes("last full 10ms", tokenizer.decode_chunks({short_clip}, 0.06),
            {{64, 0.0, 0.06}, {65, 0.05, 0.06}, {40, 0.05, 0.06, true}});

        const MuScriptorGeneratedChunk repeated{{
            id("tie"), id("program"), id("velocity", 1), id("shift", 100), id("pitch", 70), id("drum", 36),
            id("shift", 99), id("pitch", 65), id("pitch", 65),
        }};
        check_notes("dense indices after rejected starts and same-frame repeat", tokenizer.decode_chunks({repeated}, 1.0),
            {{65, 0.99, 1.0}, {65, 0.99, 1.0}});

        const MuScriptorGeneratedChunk nested{{
            id("tie"), id("program"), id("velocity", 1), id("shift", 20), id("pitch", 60),
            id("shift", 30), id("velocity"), id("pitch", 60),
            id("shift", 10), id("velocity", 1), id("pitch", 60),
            id("shift", 60), id("velocity"), id("pitch", 60),
        }};
        check_notes("backward shift around a closed note", tokenizer.decode_chunks({nested}, 0.5),
            {{60, 0.2, 0.3}, {60, 0.1, 0.2}});

        const MuScriptorGeneratedChunk crossing{{
            id("tie"), id("program"), id("velocity", 1), id("shift", 10), id("pitch", 60),
            id("shift", 40), id("velocity"), id("pitch", 60),
            id("shift", 30), id("velocity", 1), id("pitch", 60),
            id("shift", 60), id("velocity"), id("pitch", 60),
        }};
        check_notes("FIFO overlap without limit", tokenizer.decode_chunks({crossing}),
            {{60, 0.1, 0.4}, {60, 0.3, 0.6}});
        check_notes("FIFO overlap clipped at equal ends", tokenizer.decode_chunks({crossing}, 0.4),
            {{60, 0.1, 0.4}, {60, 0.3, 0.4}});

        auto mixed = crossing;
        mixed.tokens.insert(mixed.tokens.end(), {
            id("shift", 35), id("velocity", 1), id("pitch", 60),
            id("shift", 50), id("velocity"), id("pitch", 60),
        });
        check_notes("nested repeat preserves preceding FIFO end", tokenizer.decode_chunks({mixed}),
            {{60, 0.1, 0.4}, {60, 0.3, 0.4}, {60, 0.35, 0.5}});

        const MuScriptorGeneratedChunk nested_open{{
            id("tie"), id("program"), id("velocity", 1), id("shift", 10), id("pitch", 60), id("pitch", 61),
            id("shift", 60), id("velocity"), id("pitch", 60), id("pitch", 61),
            id("shift", 20), id("velocity", 1), id("pitch", 60),
        }};
        const MuScriptorGeneratedChunk tied_end{{
            id("program"), id("pitch", 60), id("tie"), id("shift", 10), id("velocity"), id("pitch", 60),
        }};
        check_notes("backward retrigger tied across batches", check_batches({nested_open, tied_end}, 5.5, 1, {5, 6}),
            {{60, 0.1, 0.6}, {61, 0.1, 0.6}, {60, 0.2, 5.1}});
        const MuScriptorGeneratedChunk tied_open{{id("program"), id("pitch", 60), id("tie")}};
        check_notes("synthetic end preserves published FIFO end", check_batches({nested_open, tied_open}, 5.5, 1, {5, 6}),
            {{60, 0.1, 0.6}, {61, 0.1, 0.6}, {60, 0.2, 0.6}});

        const MuScriptorGeneratedChunk first{{
            id("tie"), id("program"), id("velocity", 1), id("shift", 470), id("pitch", 60), id("pitch", 61),
            id("shift", 480), id("drum", 36), id("shift", 500), id("velocity"), id("pitch", 60),
            id("shift", 501), id("velocity", 1), id("pitch", 65), id("drum", 38),
        }};
        const MuScriptorGeneratedChunk second{{
            id("program"), id("pitch", 60), id("pitch", 62), id("tie"),
            id("shift", 10), id("velocity", 1), id("pitch", 60),
            id("shift", 25), id("velocity"), id("pitch", 60), id("pitch", 62),
            id("shift", 30), id("velocity", 1), id("pitch", 62),
        }};
        check_notes("ties, mismatch and retrigger", check_batches({first, second}, 6.0, 1, {4, 10}),
            {{60, 4.7, 5.1}, {61, 4.7, 5.0}, {36, 4.8, 4.81, true}, {60, 5.1, 5.25}, {62, 5.3, 5.31}});

        const MuScriptorGeneratedChunk empty{{id("tie")}};
        const MuScriptorGeneratedChunk tail{{
            id("tie"), id("program"), id("velocity", 1), id("shift", 390), id("pitch", 70),
            id("shift", 399), id("pitch", 71), id("drum", 42), id("shift", 400), id("pitch", 72),
            id("shift", 450), id("drum", 43), id("pitch", 73), id("velocity"), id("pitch", 70),
        }};
        check_notes("24s, batches 2+2+1", check_batches({first, second, empty, empty, tail}, 24.0, 2, {9, 10, 16}),
            {{60, 4.7, 5.1}, {61, 4.7, 5.0}, {36, 4.8, 4.81, true}, {60, 5.1, 5.25},
             {62, 5.3, 10.0}, {70, 23.9, 24.0}, {71, 23.99, 24.0}, {42, 23.99, 24.0, true}});
        return 0;
    } catch (const std::exception & error) {
        std::cerr << "FAIL: " << error.what() << '\n';
        return 1;
    }
}
