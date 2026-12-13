#include "timing.h"
#include <deque>

namespace miditok {
using namespace detail;
int MusicTokenizer::time_token_to_ticks(std::array<int, 3> duration, int ticks_per_beat) {
    auto [beats, pos, res] = duration;
    if (res <= 0)
        throw std::invalid_argument("Duration resolution must be positive");
    return tick(std::int64_t(beats) * ticks_per_beat + std::int64_t(pos) * ticks_per_beat / res);
}

int MusicTokenizer::max_note_ticks(int ticks_per_beat) const {
    const auto* midi = dynamic_cast<const MIDILike*>(this);
    if (!midi || !midi->options().max_duration)
        return INT32_MAX;
    return time_token_to_ticks(*midi->options().max_duration, ticks_per_beat);
}

Score MusicTokenizer::tokens_to_score(const std::vector<TokSequence>& streams,
                                      const Programs& programs) const {
    Score score(division);
    for (std::size_t s = 0; s < streams.size(); ++s) {
        const auto& ids = streams[s].ids;
        int program = 0;
        if (!one_token_stream() && !programs.empty()) {
            const auto [p, drums] = programs.at(s);
            program = drums ? -1 : p;
            if (program < -1 || program > 127)
                throw std::invalid_argument("Invalid program");
        }
        std::map<int, std::size_t> tracks;
        auto track = [&](int p) -> Track& {
            auto [it, inserted] = tracks.emplace(one_token_stream() ? p : 0, score.tracks.size());
            if (inserted)
                score.tracks.emplace_back("", std::max(0, p), p == -1);
            return score.tracks[it->second];
        };
        // Overlapping attacks of the same pitch are released in FIFO order.
        std::map<std::pair<int, int>, std::deque<std::pair<int, int>>> active;
        int maximum = max_note_ticks(division);
        std::map<int, int> pedal_on;
        std::array<int, 129> onset_pitch, last_pitch;
        onset_pitch.fill(-128);
        last_pitch.fill(-128);
        int step = division / positions_per_beat, beats = 4;
        std::int64_t time = 0, start = 0, last_end = 0;
        bool started = false;
        for (std::size_t i = 0; i < ids.size(); ++i) {
            const auto [kind, value, extra] = tokens.at(ids[i]);
            const auto length = std::int64_t(beats) * step * positions_per_beat;
            const int now = tick(time);
            switch (kind) {
            case Kind::Bar:
                if (started)
                    start += length;
                started = true;
                time = start;
                break;
            case Kind::Meter:
                beats = value;
                step = division * 4 / extra / positions_per_beat;
                maximum = max_note_ticks(division * 4 / extra);
                if (!s && (score.time_signatures.empty() ||
                           score.time_signatures.back().numerator != value ||
                           score.time_signatures.back().denominator != extra))
                    score.time_signatures.emplace_back(now, value, extra);
                break;
            case Kind::Position:
                started = true;
                time = start + value * step;
                break;
            case Kind::TimeShift:
                time += std::int64_t(value) * step;
                break;
            case Kind::Rest:
                time = (note_on_off ? time : std::max(last_end, time)) + value * step;
                start += (time - start) / length * length;
                started = true;
                break;
            case Kind::Tempo:
                if (!s)
                    score.tempos.push_back(Tempo::from_qpm(now, tempos[value]));
                last_end = std::max(last_end, time);
                break;
            case Kind::Key:
                if (!s)
                    score.key_signatures.emplace_back(now, value, bool(extra));
                last_end = std::max(last_end, time);
                break;
            case Kind::Program:
                program = value;
                break;
            case Kind::Control:
                track(program).controls.emplace_back(now, value, extra);
                break;
            case Kind::Bend:
                track(program).pitch_bends.emplace_back(now, value);
                break;
            case Kind::Pedal:
            case Kind::PedalOff: {
                int p = settings.use_programs ? value : program;
                int on = now, off = now;
                if (kind == Kind::PedalOff) {
                    if (!pedal_on.contains(p))
                        break;
                    on = pedal_on.at(p);
                    pedal_on.erase(p);
                } else if (settings.sustain_pedal_duration) {
                    if (i + 1 >= ids.size() || tokens.at(ids[i + 1]).kind != Kind::Duration)
                        break;
                    off = tick(time + tokens[ids[i + 1]].value * step);
                } else {
                    pedal_on.try_emplace(p, now);
                    break;
                }
                auto& cc = track(p).controls;
                cc.emplace_back(on, 64, 127);
                cc.emplace_back(off, 64, 0);
                break;
            }
            case Kind::NoteOff:
            case Kind::DrumOff: {
                auto found = active.find({program, value});
                if (found == active.end() || found->second.empty())
                    break;
                auto [onset, velocity] = found->second.front();
                found->second.pop_front();
                track(program).notes.emplace_back(onset, std::min(now - onset, maximum), value,
                                                  velocity);
                break;
            }
            case Kind::Pitch:
            case Kind::Drum:
            case Kind::Interval:
            case Kind::ChordInterval: {
                // PitchDrum selects a pitch range. Only program information sets the track type.
                int note = value;
                if (kind == Kind::Interval)
                    note += onset_pitch[program + 1];
                if (kind == Kind::ChordInterval)
                    note += last_pitch[program + 1];
                const auto [low, high] =
                    kind == Kind::Drum ? settings.drums_pitch_range : settings.pitch_range;
                if (note < low || note > high)
                    break;
                if (kind != Kind::ChordInterval)
                    onset_pitch[program + 1] = note;
                last_pitch[program + 1] = note;
                int intensity = 100;
                auto next = i + 1;
                if (settings.use_velocities) {
                    if (next >= ids.size() || tokens.at(ids[next]).kind != Kind::Velocity)
                        break;
                    intensity = tokens[ids[next++]].value;
                }
                int duration_ticks =
                    int(settings.default_note_duration * positions_per_beat * step);
                if (note_on_off && has_duration[program + 1]) {
                    active[{program, note}].emplace_back(now, intensity);
                    break;
                }
                if (has_duration[program + 1]) {
                    if (next >= ids.size() || tokens.at(ids[next]).kind != Kind::Duration)
                        break;
                    duration_ticks = tokens[ids[next]].value * step;
                }
                track(program).notes.emplace_back(now, duration_ticks, note, intensity);
                last_end = std::max(last_end, time + duration_ticks);
                break;
            }
            default:
                break;
            }
        }
        if (maximum != INT32_MAX) {
            for (const auto& [key, notes] : active)
                for (auto [onset, velocity] : notes)
                    track(key.first).notes.emplace_back(onset, maximum, key.second, velocity);
        }
    }
    if (score.time_signatures.empty() || score.time_signatures.front().time != 0)
        score.time_signatures.emplace(score.time_signatures.begin(), 0, 4, 4);
    if (score.tempos.empty() || score.tempos.front().time != 0)
        score.tempos.insert(score.tempos.begin(), Tempo::from_qpm(0, default_tempo));
    for (auto& track : score.tracks)
        sort_time(track.controls);
    return score;
}
} // namespace miditok
