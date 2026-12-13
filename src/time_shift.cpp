#include "timing.h"

namespace miditok {
TSD::TSD(TokenizerConfig config) : TSD(std::move(config), DeferInitialization{}) {
    initialize_vocabulary();
}
TSD::TSD(TokenizerConfig config, DeferInitialization) : MusicTokenizer(std::move(config)) {}

MIDILike::MIDILike(TokenizerConfig config, Options options)
    : MIDILike(std::move(config), options, DeferInitialization{}) {
    initialize_vocabulary();
}
MIDILike::MIDILike(TokenizerConfig config, Options options, DeferInitialization)
    : MusicTokenizer(std::move(config)), midi_options(options) {
    note_on_off = true;
    if (options.max_duration) {
        auto [beats, pos, res] = *options.max_duration;
        if (beats < 0 || pos < 0 || res <= 0)
            throw std::invalid_argument("Invalid maximum duration");
    }
}

void MIDILike::sort_events(Events& events) const {
    if (!settings.use_chords)
        return MusicTokenizer::sort_events(events);
    // Keep Program and its event together when placing releases before chords.
    auto priority = [&](const TokenEvent& event) {
        switch (tokens.at(event.id).kind) {
        case Kind::Meter:
        case Kind::Tempo:
        case Kind::Key:
            return 0;
        case Kind::NoteOff:
        case Kind::DrumOff:
            return 1;
        case Kind::Pedal:
        case Kind::PedalOff:
        case Kind::Duration:
            return 2;
        case Kind::Bend:
            return 3;
        case Kind::Control:
            return 4;
        default:
            return 5;
        }
    };
    std::array<Events, 6> groups;
    for (std::size_t i = 0; i < events.size(); ++i) {
        auto target = i;
        if (tokens.at(events[i].id).kind == Kind::Program && i + 1 < events.size())
            ++target;
        groups[priority(events[target])].push_back(events[i]);
    }
    events.clear();
    for (auto& group : groups)
        events.insert(events.end(), group.begin(), group.end());
    detail::sort_time(events);
}

Events MusicTokenizer::add_time_events(const Events& input, int tpq) const {
    Events result;
    result.reserve(input.size() * 2);
    int previous = 0, last_end = 0, step = tpq / positions_per_beat;
    for (const auto& event : input) {
        const auto token = tokens.at(event.id);
        if (token.kind == Kind::TrackAttribute) {
            result.push_back(event);
            continue;
        }
        // Rests start at the last release. Shifts fill any remaining gap.
        if (event.time > previous) {
            if (!rests.empty() && event.time - last_end >= rests.front() * step) {
                previous = std::max(last_end, previous);
                detail::append_time(result, previous, event.time, step, rests, rest);
            }
            detail::append_time(result, previous, event.time, step, durations, time_shift);
            previous = event.time;
        }
        if (token.kind == Kind::Meter)
            step = tpq * 4 / token.extra / positions_per_beat;
        result.push_back(event);
        if (token.kind == Kind::Pitch || token.kind == Kind::Drum || token.kind == Kind::Interval ||
            token.kind == Kind::ChordInterval)
            last_end = std::max(last_end, event.end);
        else if (token.kind != Kind::Velocity && token.kind != Kind::Duration &&
                 token.kind != Kind::BarAttribute)
            last_end = std::max(last_end, event.time);
    }
    return result;
}

// Structured uses a fixed group per note, so optional global events are disabled.
Structured::Structured(TokenizerConfig config)
    : Structured(std::move(config), DeferInitialization{}) {
    initialize_vocabulary();
}
Structured::Structured(TokenizerConfig config, DeferInitialization)
    : MusicTokenizer([&] {
          config.use_chords = config.use_rests = config.use_tempos = config.use_time_signatures =
              false;
          config.use_sustain_pedals = config.use_pitch_bends = config.use_control_changes = false;
          config.use_pitch_intervals = config.program_changes = config.use_key_signatures = false;
          config.ac_polyphony_track = config.ac_polyphony_bar = config.ac_pitch_class_bar = false;
          config.ac_note_density_track = config.ac_note_density_bar = config.ac_note_duration_bar =
              false;
          config.ac_note_duration_track = config.ac_repetition_track = false;
          return std::move(config);
      }()) {}

void Structured::create_base_vocabulary() {
    add_note_tokens();
    add_time_shift_tokens(true);
    add_additional_tokens();
}

Events Structured::add_time_events(const Events& input, int) const {
    Events result;
    result.reserve(input.size() * 2);
    int previous = 0;
    for (auto event : input) {
        const auto kind = tokens.at(event.id).kind;
        if (settings.use_programs ? kind == Kind::Program
                                  : kind == Kind::Pitch || kind == Kind::Drum) {
            const auto delta = event.time - previous;
            const auto id = delta ? time_shift + detail::nearest(durations, delta) : time_shift - 1;
            result.push_back(
                {id, event.time, 0, detail::tick(std::int64_t(event.time) + tokens[id].value)});
            previous = event.time;
        }
        result.push_back(event);
    }
    return result;
}
} // namespace miditok
