#include <deque>
#include <tuple>
#include <miditok/miditok.h>

namespace miditok {
double MusicTokenizer::tokens_errors(const TokSequence& input) const {
    if (!input.are_ids_encoded && !input.ids.empty())
        return double(count_errors(input.ids)) / input.ids.size();
    auto stream = input;
    complete_sequence(stream);
    if (stream.ids.empty())
        return 0;
    return double(count_errors(stream.ids)) /
           (input.ids.empty() ? stream.ids.size() : input.ids.size());
}

std::size_t MusicTokenizer::count_errors(std::span<const TokenId> ids) const {
    std::size_t errors = 0;
    int position = -1, program = 0;
    std::set<std::tuple<int, int, int>> pitches;
    std::array<PitchState, 129> anchors;
    struct Attack {
        std::int64_t time;
        bool counted;
    };
    std::map<std::pair<int, int>, std::deque<Attack>> active;
    std::int64_t time = 0;
    int step = division / positions_per_beat;
    int maximum = max_note_ticks(division);
    for (std::size_t i = 0; i < ids.size(); ++i) {
        auto [kind, value, extra] = tokens.at(ids[i]);
        bool invalid = false;
        if (kind == Kind::TimeShift || kind == Kind::Bar || kind == Kind::Rest ||
            kind == Kind::Position) {
            if (kind == Kind::Position && value <= position)
                invalid = true;
            position = kind == Kind::Position ? value : -1;
            pitches.clear();
            if (note_on_off)
                time += std::int64_t(value) * step;
        } else if (kind == Kind::Meter && note_on_off) {
            step = division * 4 / extra / positions_per_beat;
            maximum = max_note_ticks(division * 4 / extra);
        } else if (kind == Kind::NoteOff || kind == Kind::DrumOff) {
            auto& starts = active[{program, value}];
            if (starts.empty())
                invalid = true;
            else {
                const auto duration = time - starts.front().time;
                invalid = duration == 0 || duration > maximum;
                starts.pop_front();
            }
        } else if (kind == Kind::Program)
            program = value;
        else if (kind == Kind::Pitch || kind == Kind::Drum || kind == Kind::Interval ||
                 kind == Kind::ChordInterval) {
            value = resolve_pitch(kind, value, anchors[program + 1]);
            if (value < 0) {
                ++errors;
                continue;
            }
            if (settings.remove_duplicated_notes) {
                // PerTok can play the same pitch twice within a single grid step.
                int offset = 0;
                if (i + 1 < ids.size() && tokens.at(ids[i + 1]).kind == Kind::MicroTiming)
                    offset = tokens[ids[i + 1]].value;
                if (!pitches.emplace(program, value, offset).second)
                    invalid = true;
            }
            if (note_on_off && has_duration[program + 1])
                active[{program, value}].push_back({time, invalid});
        }
        errors += invalid;
    }
    // A duplicated onset with no release is still a single bad token.
    for (const auto& [key, starts] : active)
        for (const auto& start : starts)
            errors += !start.counted;
    return errors;
}
} // namespace miditok
