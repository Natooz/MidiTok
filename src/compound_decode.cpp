#include "timing.h"

namespace miditok {
using namespace detail;

MusicTokenizer::Token MusicTokenizer::field_token(std::span<const TokenId> row,
                                                  std::size_t index) const {
    if (index >= row.size())
        throw std::invalid_argument("Missing compound token field");
    return tokens.at(global_id(index, row[index]));
}

Score CompoundTokenizer::tokens_to_score(const std::vector<TokSequence>& streams,
                                         const Programs& programs) const {
    Score score(division);
    const bool cp = format == Format::CPWord, octuple = format == Format::Octuple;
    const auto& c = settings;
    const bool durations_enabled = !c.use_note_duration_programs.empty();
    int last_tempo = -1;
    for (std::size_t s = 0; s < streams.size(); ++s) {
        const auto& seq = streams[s];
        // Octuple 3 emits a default meter for every stream without a meter field.
        if (octuple && !c.use_time_signatures)
            score.time_signatures.emplace_back(0, 4, 4);
        if (seq.width != row_width())
            throw std::invalid_argument("Unexpected compound token layout");
        int program = 0, bar_index = -1, beats = 4, denominator = 4;
        int step = division / positions_per_beat;
        std::int64_t start = 0, time = 0, last_end = 0;
        std::map<int, std::size_t> tracks;
        if (!one_token_stream() && !programs.empty()) {
            auto [p, drum_track] = programs.at(s);
            program = drum_track ? -1 : p;
            if (program < -1 || program > 127)
                throw std::invalid_argument("Invalid program");
        }
        for (std::size_t i = 0; i < seq.size(); ++i) {
            const auto row = seq.row(i);
            if (row.size() > fields.size() || row.size() < 3)
                throw std::invalid_argument("Unexpected compound row length");
            auto get = [&](std::size_t field) { return field_token(row, field); };
            auto first = get(0);
            const bool note = cp ? global_id(0, row[0]) == family + 1
                                 : first.kind == Kind::Pitch || first.kind == Kind::Drum;
            auto metric = cp ? get(1) : first;
            if (variable_width && metric.kind == Kind::Program)
                program = metric.value;

            // Advance the bar on the old grid before applying a meter change.
            if (octuple || metric.kind == Kind::Bar) {
                auto meter =
                    c.use_time_signatures ? get(field_indices.at("TimeSig")) : Token{Kind::Other};
                auto length = std::int64_t(beats) * positions_per_beat * step;
                if (octuple) {
                    if (!note || get(1).kind != Kind::Position || get(2).kind != Kind::Bar)
                        continue;
                    if (bar_index < 0 && meter.kind == Kind::Meter)
                        length = std::int64_t(meter.value) * division * 4 / meter.extra;
                    start += (get(2).value - std::max(bar_index, 0)) * length;
                    bar_index = get(2).value;
                } else if (++bar_index > 0)
                    start += length;
                time = start;
                if (meter.kind == Kind::Meter &&
                    (i == 0 || meter.value != beats || meter.extra != denominator)) {
                    beats = meter.value;
                    denominator = meter.extra;
                    step = division * 4 / denominator / positions_per_beat;
                    if (s == 0)
                        score.time_signatures.emplace_back(i == 0 ? 0 : tick(start), beats,
                                                           denominator);
                }
            }
            if (octuple || metric.kind == Kind::Position) {
                bar_index = std::max(0, bar_index);
                time = start + std::int64_t(octuple ? get(1).value : metric.value) * step;
            } else if (cp && !note && c.use_rests) {
                const auto gap = get(field_indices.at("Rest"));
                if (gap.kind == Kind::Rest) {
                    time = std::max(last_end, time) + std::int64_t(gap.value) * step;
                    const auto length = std::int64_t(beats) * positions_per_beat * step;
                    const auto bars = (time - start) / length;
                    start += bars * length;
                    bar_index = std::max(0, bar_index) + int(bars);
                }
            }
            const int now = tick(time);
            if (s == 0 && c.use_tempos && (!cp || metric.kind == Kind::Position)) {
                const auto bpm = get(field_indices.at("Tempo"));
                if (bpm.kind == Kind::Tempo) {
                    const double qpm = tempos[bpm.value];
                    if (variable_width) {
                        // MuMIDI 3 compares each row with the rounded MIDI tempo.
                        if (score.tempos.empty())
                            score.tempos.push_back(Tempo::from_qpm(0, qpm));
                        if (qpm != 60000000.0 / score.tempos.back().mspq)
                            score.tempos.push_back(Tempo::from_qpm(now, qpm));
                    } else if (bpm.value != last_tempo) {
                        score.tempos.push_back(
                            Tempo::from_qpm(last_tempo < 0 && qpm == default_tempo ? 0 : now, qpm));
                        last_tempo = bpm.value;
                    }
                }
            }
            if (!note)
                continue;
            const auto pitch_token = cp ? get(2) : first;
            if (pitch_token.kind != Kind::Pitch && pitch_token.kind != Kind::Drum)
                continue;
            if (!variable_width && c.use_programs && (one_token_stream() || programs.empty())) {
                auto instrument = get(field_indices.at("Program"));
                if (instrument.kind != Kind::Program)
                    continue;
                program = instrument.value;
            }
            int intensity = 100;
            if (c.use_velocities) {
                auto vel = get(field_indices.at("Velocity"));
                if (vel.kind != Kind::Velocity)
                    continue;
                intensity = vel.value;
            }
            int length = int(c.default_note_duration * positions_per_beat * step);
            if (durations_enabled) {
                auto dur = get(field_indices.at("Duration"));
                if (dur.kind != Kind::Duration)
                    continue;
                length = dur.value * step;
            }
            auto [it, inserted] =
                tracks.emplace(one_token_stream() ? program : 0, score.tracks.size());
            if (inserted)
                score.tracks.emplace_back("", std::max(0, program), program == -1);
            score.tracks[it->second].notes.emplace_back(now, length, pitch_token.value, intensity);
            last_end = std::max(last_end, time + length);
        }
    }
    if (score.time_signatures.empty() || score.time_signatures.front().time != 0)
        score.time_signatures.emplace(score.time_signatures.begin(), 0, 4, 4);
    if (score.tempos.empty() || score.tempos.front().time != 0)
        score.tempos.insert(score.tempos.begin(), Tempo::from_qpm(0, default_tempo));
    return score;
}

Graph CompoundTokenizer::create_token_types_graph() const {
    if (format == Format::Octuple)
        return {};
    Graph result{{"Bar", {"Bar", "Position"}}, {"Pitch", {"Pitch", "Bar", "Position"}}};
    if (variable_width) {
        result["Position"] = {"Program"};
        result["Program"] = {"Pitch", "PitchDrum"};
        result["Pitch"].insert("Program");
        result["PitchDrum"] = {"PitchDrum", "Bar", "Position", "Program"};
        if (settings.use_chords) {
            result["Program"].insert("Chord");
            result["Chord"] = {"Pitch"};
        }
    } else {
        result["Position"] = {"Pitch"};
        if (settings.use_rests) {
            result["Rest"] = {"Rest", "Position", "Bar"};
            result["Pitch"].insert("Rest");
        }
        if (settings.use_tempos)
            result["Position"].insert(result["Pitch"].begin(), result["Pitch"].end());
        if (settings.use_pitchdrum_tokens) {
            result["PitchDrum"] = result["Pitch"];
            for (auto& [type, next] : result)
                if (next.contains("Pitch"))
                    next.insert("PitchDrum");
        }
    }
    return result;
}

double CompoundTokenizer::tokens_errors(const TokSequence& input) const {
    if (input.ids.empty() && (!input.tokens.empty() || !input.events.empty())) {
        auto seq = input;
        complete_sequence(seq);
        return tokens_errors(seq);
    }
    if (input.width != row_width())
        throw std::invalid_argument("Unexpected compound token layout");
    std::size_t errors = 0;
    int previous_bar = -1, previous_pos = -1, program = 0;
    std::set<Range> pitches;
    std::string previous;
    const bool cp = format == Format::CPWord;
    for (std::size_t i = 0; i < input.size(); ++i) {
        const auto row = input.row(i);
        auto get = [&](std::size_t col) { return field_token(row, col); };
        if (row[0] >= fields[0].global_ids.size()) {
            ++errors;
            continue;
        }
        const auto first = get(0);
        const bool note = cp ? global_id(0, row[0]) == family + 1
                             : first.kind == Kind::Pitch || first.kind == Kind::Drum;
        const auto width = variable_width && !note ? 3 + settings.use_tempos : fields.size();
        bool invalid = row.size() != width;
        for (std::size_t j = 0; j < row.size() && !invalid; ++j)
            invalid =
                row[j] < settings.special_tokens.size() || row[j] >= fields[j].global_ids.size();
        if (invalid) {
            ++errors;
            continue;
        }
        std::size_t main = cp ? (note ? 2 : 1) : 0;
        if (cp && !note && get(1).kind == Kind::Other && settings.use_rests)
            main = field_indices.at("Rest");
        const auto event = get(main);
        if (format == Format::Octuple) {
            const int bar_id = get(2).value, pos = get(1).value;
            invalid =
                !note || bar_id < previous_bar || (bar_id == previous_bar && pos < previous_pos);
            if (previous_bar != bar_id || previous_pos != pos)
                pitches.clear();
            previous_bar = bar_id;
            previous_pos = pos;
        } else {
            const std::string& label = id_to_token(row[main], main);
            auto type = label.substr(0, label.find('_'));
            invalid = !graph.contains(type) ||
                      (!previous.empty() &&
                       (!graph.contains(previous) || !graph.at(previous).contains(type)));
            previous = type;
            if (event.kind == Kind::Bar || event.kind == Kind::Rest) {
                previous_pos = -1;
                if (event.kind == Kind::Bar)
                    ++previous_bar;
                pitches.clear();
            } else if (event.kind == Kind::Position) {
                invalid |= event.value <= previous_pos;
                previous_pos = event.value;
                pitches.clear();
            } else if (event.kind == Kind::Program)
                program = event.value;
            if (variable_width)
                invalid |= get(1).value != previous_bar || get(2).value != previous_pos;
        }
        if (note) {
            if (settings.use_programs && !variable_width)
                program = get(field_indices.at("Program")).value;
            if (settings.use_velocities)
                invalid |= get(field_indices.at("Velocity")).kind != Kind::Velocity;
            if (!settings.use_note_duration_programs.empty())
                invalid |= get(field_indices.at("Duration")).kind != Kind::Duration;
            if (settings.remove_duplicated_notes && !pitches.emplace(program, event.value).second)
                invalid = true;
        }
        errors += invalid;
    }
    return input.size() ? double(errors) / input.size() : 0;
}
} // namespace miditok
