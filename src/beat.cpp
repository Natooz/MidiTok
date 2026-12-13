#include "timing.h"
#include <tuple>

namespace miditok {
using namespace detail;
namespace {
// A beat is a four-digit base-three number, most significant step first.
constexpr std::array weights{27, 9, 3, 1};

struct BeatTrack {
    const Track* track;
    int program;
    std::size_t next = 0;
    std::vector<std::size_t> active;
};

struct Pattern {
    int code = 0, velocity_sum = 0, steps = 0;
};
} // namespace

BEAT::BEAT(TokenizerConfig config) : BEAT(std::move(config), DeferInitialization{}) {
    initialize_vocabulary();
}

BEAT::BEAT(TokenizerConfig config, DeferInitialization)
    : MusicTokenizer([&] {
          config.program_changes &= config.use_programs;
          config.use_programs = config.one_token_stream_for_programs = config.use_time_signatures =
              true;
          config.beat_res = {{{0, 1}, 4}};
          config.use_note_duration_programs = config.programs;
          config.use_rests = config.use_pitch_intervals = config.use_chords = false;
          config.use_sustain_pedals = config.use_pitch_bends = config.use_control_changes = false;
          return std::move(config);
      }()) {}

void BEAT::create_base_vocabulary() {
    bar_id = add("Bar_None", Kind::Bar);
    beat_id = add("Beat_None", Kind::Beat);
    rest_id = add("Rest_None", Kind::Other);
    pitch = labels.size();
    for (int i = 0; i < 128; ++i)
        add("Pitch_" + std::to_string(i), Kind::Pitch, i);
    pattern = labels.size();
    for (int i = 0; i < 81; ++i)
        add("Pattern_" + std::to_string(i), Kind::Pattern, i);
    velocity = labels.size();
    for (int v : velocities)
        add("Velocity_" + std::to_string(v), Kind::Velocity, v);
    add_additional_tokens();
}

std::vector<TokSequence> BEAT::score_to_tokens(const Score& score, bool ids_only, bool apply,
                                               const ControlIndexes&) const {
    auto globals = create_global_events(score);
    sort_time(globals);
    auto global = globals.begin();
    const auto end = std::max<std::int64_t>(
        score.end(), globals.empty() ? 1 : std::int64_t(globals.back().time) + 1);

    // Keep repeated program blocks in input order and put percussion last.
    std::array<int, 129> counts{};
    std::vector<BeatTrack> tracks;
    for (const auto& track : score.tracks) {
        int program = track.is_drum ? -1 : track.program;
        ++counts.at(program + 1);
        tracks.push_back({&track, program});
    }
    std::stable_sort(tracks.begin(), tracks.end(), [](const auto& a, const auto& b) {
        return (a.program == -1 ? 128 : a.program) < (b.program == -1 ? 128 : b.program);
    });

    Events events;
    std::vector<int> bars, beats, pitches;
    std::array<Pattern, 128> patterns{};
    for (std::int64_t cursor = 0; cursor < end;) {
        const int start = tick(cursor);
        const auto& meter = meter_at(score, start);
        const int tpb = beat(score, start);
        if (!meter.numerator || tpb < 4 || tpb % 4)
            throw std::invalid_argument("BEAT requires four steps per beat");
        bars.push_back(start);
        events.push_back({bar_id, start});
        while (global != globals.end() && global->time == start)
            events.push_back(*global++);

        for (int b = 0; b < meter.numerator && cursor < end; ++b, cursor += tpb) {
            const int time = tick(cursor);
            beats.push_back(time);
            events.push_back({beat_id, time});
            for (auto& state : tracks) {
                // Visit only notes intersecting this beat, without a dense piano roll.
                const auto& notes = state.track->notes;
                while (state.next < notes.size() && notes[state.next].time < cursor + tpb)
                    state.active.push_back(state.next++);
                pitches.clear();
                for (auto index : state.active) {
                    const auto& note = notes[index];
                    if (!note.velocity)
                        continue;
                    auto& group = patterns.at(note.pitch);
                    for (int step = 0; step < 4; ++step) {
                        auto t = cursor + step * (tpb / 4);
                        if (t < note.time || t >= note.end())
                            continue;
                        if (!group.steps)
                            pitches.push_back(note.pitch);
                        group.code += weights[step] * (t == note.time ? 1 : 2);
                        group.velocity_sum += note.velocity;
                        ++group.steps;
                    }
                }
                std::erase_if(state.active,
                              [&](auto index) { return notes[index].end() <= cursor + tpb; });

                // Silent blocks distinguish different tracks with the same program.
                if (pitches.empty() && counts[state.program + 1] == 1)
                    continue;
                events.push_back({program_ids[state.program + 1], time});
                if (pitches.empty()) {
                    events.push_back({rest_id, time});
                    continue;
                }
                std::sort(pitches.rbegin(), pitches.rend());
                int previous = -1;
                for (int current : pitches) {
                    auto& group = patterns[current];
                    const auto id = state.track->is_drum && settings.use_pitchdrum_tokens
                                        ? drum + current - settings.drums_pitch_range.first
                                        : pitch + (previous < 0 ? current : previous - current);
                    events.push_back({id, time});
                    events.push_back({pattern + group.code, time});
                    if (settings.use_velocities)
                        events.push_back(
                            {velocity + nearest(velocities, group.velocity_sum, group.steps),
                             time});
                    previous = current;
                    group = {};
                }
            }
            if (events.back().id == beat_id)
                events.push_back({rest_id, time});
        }
    }
    std::vector<TokSequence> streams(1);
    pack_flat(streams.front(), events, ids_only, apply, bars, beats);
    return streams;
}

Score BEAT::tokens_to_score(const std::vector<TokSequence>& streams, const Programs&) const {
    Score score(division);
    std::map<Range, std::size_t> tracks;
    std::array<int, 129> occurrences{};
    // Store indices instead of pointers because appending an onset can move the notes.
    std::map<std::pair<std::size_t, int>, std::size_t> active;
    std::size_t track = 0;
    std::int64_t bar = 0, time = 0;
    int numerator = 4, tpb = division;
    std::optional<int> previous;
    bool started = false;
    for (const auto& stream : streams) {
        const auto& ids = stream.ids;
        for (std::size_t i = 0; i < ids.size(); ++i) {
            auto [kind, value, extra] = tokens.at(ids[i]);
            switch (kind) {
            case Kind::Bar:
                if (started)
                    bar += std::int64_t(numerator) * tpb;
                started = true;
                time = bar - tpb;
                previous.reset();
                break;
            case Kind::Meter:
                numerator = value;
                tpb = division * 4 / extra;
                time = bar - tpb;
                score.time_signatures.emplace_back(tick(bar), value, extra);
                break;
            case Kind::Tempo:
                score.tempos.push_back(Tempo::from_qpm(tick(bar), tempos[value]));
                break;
            case Kind::Key:
                score.key_signatures.emplace_back(tick(bar), value, bool(extra));
                break;
            case Kind::Beat:
                time += tpb;
                occurrences.fill(0);
                previous.reset();
                break;
            case Kind::Program: {
                Range key{value, occurrences[value + 1]++};
                auto [it, inserted] = tracks.emplace(key, score.tracks.size());
                if (inserted)
                    score.tracks.emplace_back(value == -1 ? "Drums" : "", std::max(0, value),
                                              value == -1);
                track = it->second;
                previous.reset();
                break;
            }
            case Kind::Pitch:
            case Kind::Drum: {
                int current = kind == Kind::Drum || !previous ? value : *previous - value;
                previous = current;
                if (current < 0 || current > 127 || score.tracks.empty() || time < 0 ||
                    i + 1 >= ids.size() || tokens.at(ids[i + 1]).kind != Kind::Pattern)
                    break;
                const int code = tokens[ids[i + 1]].value;
                int intensity = 100;
                if (settings.use_velocities) {
                    if (i + 2 >= ids.size() || tokens.at(ids[i + 2]).kind != Kind::Velocity)
                        break;
                    intensity = tokens[ids[i + 2]].value;
                }
                auto& notes = score.tracks[track].notes;
                const auto key = std::pair{track, current};
                for (int step = 0; step < 4; ++step) {
                    const int at = tick(time + step * (tpb / 4));
                    const int state = code / weights[step] % 3;
                    if (state == 1) {
                        active[key] = notes.size();
                        notes.emplace_back(at, tpb / 4, current, intensity);
                    } else if (auto it = active.find(key);
                               state == 2 && it != active.end() && notes[it->second].end() == at) {
                        notes[it->second].duration += tpb / 4;
                    } else
                        active.erase(key);
                }
                break;
            }
            default:
                break;
            }
        }
    }
    for (auto& t : score.tracks)
        std::sort(t.notes.begin(), t.notes.end(), [](const auto& a, const auto& b) {
            return std::tie(a.time, a.duration, a.pitch) < std::tie(b.time, b.duration, b.pitch);
        });
    add_default_metadata(score, default_tempo);
    return score;
}

Graph BEAT::create_token_types_graph() const {
    Graph result{{"Beat", {"Program", "Rest"}},
                 {"Rest", {"Beat", "Bar", "Program"}},
                 {"Program", {"Rest", "Pitch"}},
                 {"Pitch", {"Pattern"}}};
    if (settings.use_velocities)
        result["Pattern"] = {"Velocity"};
    auto& next = result[settings.use_velocities ? "Velocity" : "Pattern"];
    next = {"Beat", "Bar", "Program", "Pitch"};
    if (settings.use_pitchdrum_tokens) {
        next.insert("PitchDrum");
        result["Program"].insert("PitchDrum");
        result["PitchDrum"] = {"Pattern"};
    }
    // Metadata always follows a bar in time signature, tempo, key order.
    std::set<std::string> globals{"Beat"};
    for (auto type : {"KeySig", "Tempo", "TimeSig"})
        if (type_ids.contains(type)) {
            globals.insert(type);
            result[type] = globals;
        }
    result["Bar"] = globals;
    add_special_transitions(result);
    return result;
}

std::size_t BEAT::count_errors(std::span<const TokenId> ids) const {
    std::size_t errors = 0;
    std::optional<int> previous_pitch;
    std::string previous;
    for (auto id : ids) {
        const auto& label = labels.at(id);
        const auto type = label.substr(0, label.find('_'));
        bool invalid =
            !previous.empty() && (!graph.contains(previous) || !graph.at(previous).contains(type));
        const auto [kind, value, extra] = tokens[id];
        if (kind == Kind::Bar || kind == Kind::Beat || kind == Kind::Program)
            previous_pitch.reset();
        else if (kind == Kind::Pitch || kind == Kind::Drum) {
            const bool relative = kind == Kind::Pitch && previous_pitch.has_value();
            const auto current = relative ? *previous_pitch - value : value;
            invalid |= current < 0 || current > 127 || (relative && value == 0);
            previous_pitch = current;
        }
        errors += invalid;
        previous = type;
    }
    return errors;
}

} // namespace miditok
