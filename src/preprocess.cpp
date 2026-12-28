#include "timing.h"
#include <cmath>
#include <tuple>

namespace miditok {
using namespace detail;
// Each meter's grid starts at the preceding section boundary.
static int grid_tick(int time, int start, int step) {
    if (step == 1)
        return time;
    return tick(start + std::int64_t(std::nearbyint((double(time) - start) / step)) * step);
}

void MusicTokenizer::adjust_time_to_tpb(std::span<int> times, const std::vector<Range>& sections,
                                        bool sorted_times) {
    if (sections.empty() || std::any_of(sections.begin(), sections.end(),
                                        [](auto section) { return section.second <= 0; }))
        throw std::invalid_argument("Expected meter sections with positive step sizes");
    auto section = sections.begin();
    const auto last = sections.end() - 1;
    for (auto& time : times) {
        if (sorted_times) {
            while (section != last && time >= section->first)
                ++section;
        } else
            section = std::upper_bound(sections.begin(), last, time,
                                       [](int t, const Range& grid) { return t < grid.first; });
        time =
            grid_tick(time, section == sections.begin() ? 0 : section[-1].first, section->second);
    }
}

Score MusicTokenizer::preprocess_score(const Score& input) const {
    const auto& c = settings;
    const bool patterns = dynamic_cast<const BEAT*>(this) != nullptr;
    const auto* performance = dynamic_cast<const PerTok*>(this);
    auto changes = input.time_signatures;
    std::erase_if(changes, [&](const auto& ts) {
        return !meter_ids.contains({ts.numerator, ts.denominator});
    });
    sort_time(changes);
    if (!performance && (changes.empty() || changes.front().time != 0))
        changes.emplace(changes.begin(), 0, 4, 4);
    int max_den = patterns ? changes.front().denominator : 4;
    for (const auto& ts : changes)
        max_den = std::max(max_den, int(ts.denominator));
    Score score(performance ? performance->options().ticks_per_quarter
                            : positions_per_beat * max_den / 4);
    if (performance && max_den > score.tpq() * 4)
        throw std::invalid_argument("PerTok needs at least one tick per beat");
    const double ratio = double(score.tpq()) / input.tpq();
    // REMI rounds durations independently from onsets, unlike Score::resample.
    auto rescale = [&](int value) {
        // PerTok used Symusic's floating-point scale before rounding half ticks.
        if (performance)
            return tick(std::llround(value * ratio));
        return tick((std::int64_t(value) * score.tpq() + input.tpq() / 2) / input.tpq());
    };
    // Delay mid-bar changes to the next bar. The final change at a tick wins.
    auto& meters = score.time_signatures;
    for (auto ts : changes) {
        ts.time = rescale(ts.time);
        if (!meters.empty()) {
            const auto& prev = meters.back();
            if (prev.numerator == ts.numerator && prev.denominator == ts.denominator)
                continue;
            const std::int64_t length = compute_ticks_per_bar(prev, score.tpq());
            const auto distance = std::max(0, ts.time - prev.time);
            ts.time = tick(prev.time + (distance + length - 1) / length * length);
            if (ts.time == prev.time)
                meters.pop_back();
            if (!meters.empty() && meters.back().numerator == ts.numerator &&
                meters.back().denominator == ts.denominator)
                continue;
        }
        meters.push_back(ts);
    }
    const bool mixed_meters = std::any_of(meters.begin(), meters.end(), [&](const auto& ts) {
        return ts.denominator != meters.front().denominator;
    });
    auto step_at = [&](int t) {
        if (performance && !mixed_meters)
            return 1;
        return std::max(1, beat(score, t) / positions_per_beat);
    };
    auto quantize = [&](int value) {
        const auto& ts = meter_at(score, value);
        return grid_tick(value, ts.time, performance ? step_at(value) : max_den / ts.denominator);
    };
    auto length = [&](int time, int ticks) {
        int step = step_at(time);
        return durations[nearest(durations, ticks, step)] * step;
    };
    auto global_time = [&](int time) {
        time = rescale(time);
        if (!patterns)
            return quantize(time);
        // BEAT places metadata at the next bar, including beyond the last note.
        const auto& ts = meter_at(score, time);
        const std::int64_t length = compute_ticks_per_bar(ts, score.tpq());
        return tick(ts.time + (time - ts.time + length - 1) / length * length);
    };
    // Quantize global metadata before coalescing changes at identical ticks.
    if (c.use_tempos) {
        auto tempos_in = input.tempos;
        sort_time(tempos_in);
        for (auto event : tempos_in) {
            event.time = global_time(event.time);
            event.mspq = *std::min_element(tempo_mspq.begin(), tempo_mspq.end(), [&](int a, int b) {
                return std::abs(a - event.mspq) < std::abs(b - event.mspq);
            });
            if (!score.tempos.empty() && score.tempos.back().time == event.time)
                score.tempos.pop_back();
            if (!c.delete_equal_successive_tempo_changes || score.tempos.empty() ||
                score.tempos.back().mspq != event.mspq)
                score.tempos.push_back(event);
        }
        const auto initial = Tempo::from_qpm(0, default_tempo);
        if (!score.tempos.empty() && c.delete_equal_successive_tempo_changes &&
            score.tempos.front().mspq == initial.mspq)
            score.tempos.front().time = 0;
        if (score.tempos.empty() || score.tempos.front().time != 0)
            score.tempos.insert(score.tempos.begin(), initial);
    }
    if (c.use_key_signatures) {
        auto keys = input.key_signatures;
        sort_time(keys);
        for (auto event : keys) {
            event.time = global_time(event.time);
            if (!score.key_signatures.empty() && score.key_signatures.back().time == event.time)
                score.key_signatures.pop_back();
            score.key_signatures.push_back(event);
        }
        if (score.key_signatures.empty() || score.key_signatures.front().time != 0)
            score.key_signatures.emplace(score.key_signatures.begin(), 0, 0, false);
    }

    // BEAT emits rests through the end of the score. Unencoded messages can
    // extend that timeline past the last note, including a final pedal release.
    auto rescale_events = [&](auto& dest, const auto& source) {
        dest = source;
        for (auto& event : dest)
            event.time = rescale(event.time);
    };
    if (patterns) {
        rescale_events(score.markers, input.markers);
        if (!c.use_tempos)
            rescale_events(score.tempos, input.tempos);
        if (!c.use_key_signatures)
            rescale_events(score.key_signatures, input.key_signatures);
    }
    std::map<int, std::size_t> merged;
    std::set<int> merged_programs;
    for (const auto& source : input.tracks) {
        const int program = source.is_drum ? -1 : source.program;
        if (c.use_programs &&
            std::find(c.programs.begin(), c.programs.end(), program) == c.programs.end())
            continue;
        auto index = score.tracks.size();
        if (combine_tracks() && !patterns)
            index = merged.try_emplace(program, index).first->second;
        if (index == score.tracks.size())
            score.tracks.emplace_back(source.name, source.program, source.is_drum);
        auto& track = score.tracks[index];
        const auto [low, high] =
            source.is_drum && c.use_pitchdrum_tokens ? c.drums_pitch_range : c.pitch_range;
        const auto num_existing_notes = track.notes.size();
        track.notes.reserve(num_existing_notes + source.notes.size());
        for (auto note : source.notes) {
            if (note.pitch < low || note.pitch > high)
                continue;
            note.time = rescale(note.time);
            note.duration = std::max(1, rescale(note.duration));
            track.notes.push_back(note);
        }
        // Only sort simultaneous notes by duration when two sources contributed notes.
        if (num_existing_notes && track.notes.size() > num_existing_notes)
            merged_programs.insert(program);
        if (patterns && !track.notes.empty()) {
            rescale_events(track.controls, source.controls);
            rescale_events(track.pitch_bends, source.pitch_bends);
            rescale_events(track.lyrics, source.lyrics);
        }
        if (c.use_pitch_bends)
            for (auto pb : source.pitch_bends) {
                pb.time = quantize(rescale(pb.time));
                pb.value = bends[nearest(bends, pb.value)];
                track.pitch_bends.push_back(pb);
            }
        if (c.use_control_changes) {
            // Preserve command sequences and collisions introduced by resampling.
            auto messages = source.controls;
            sort_time(messages);
            int previous = -1, previous_time = -1, previous_value = -1;
            for (auto cc : messages) {
                int original_time = cc.time;
                auto it = controls.find(cc.number);
                if (it != controls.end()) {
                    const auto& bins = it->second;
                    cc.value = bins[nearest(bins, cc.value)];
                    const bool absolute = absolute_controller(cc.number);
                    if (!absolute || previous != cc.number || previous_time != original_time ||
                        previous_value != cc.value) {
                        cc.time = quantize(rescale(cc.time));
                        track.controls.push_back(cc);
                    }
                }
                previous = cc.number;
                previous_time = original_time;
                previous_value = cc.value;
            }
        }
        if (c.use_sustain_pedals) {
            // Symusic 0.7 derives pedals from CC64. Merge touching spans after quantization.
            for (auto pedal : source.pedals()) {
                int start = rescale(pedal.time);
                const int duration_ticks = std::max(1, rescale(pedal.duration));
                int stop = tick(std::int64_t(start) + duration_ticks);
                start = quantize(start);
                stop = c.sustain_pedal_duration
                           ? tick(std::int64_t(start) + duration_ticks)
                           : std::max(quantize(stop), tick(std::int64_t(start) + step_at(start)));
                track.controls.emplace_back(start, 64, 127);
                track.controls.emplace_back(stop, 64, 0);
            }
        }
        // A newly appended track with no retained events must not reserve its
        // program's name or position ahead of a later track.
        if (is_track_empty(track, true, false, true)) {
            merged.erase(program);
            score.tracks.pop_back();
        }
    }
    for (auto& track : score.tracks) {
        auto& notes = track.notes;
        int program = track.is_drum ? -1 : track.program;
        // Symusic 0.6 sorted merged notes before velocity and duration quantization.
        if (merged_programs.contains(program))
            std::stable_sort(notes.begin(), notes.end(), [](auto& a, auto& b) {
                return std::tie(a.time, a.duration, a.pitch, a.velocity) <
                       std::tie(b.time, b.duration, b.pitch, b.velocity);
            });
        else
            sort_time(notes);
        for (auto& note : notes) {
            const int onset = quantize(note.time);
            if (!performance && has_duration[program + 1]) {
                // NoteOff lives on the grid at the release, which can be in a later meter.
                if (note_on_off || patterns) {
                    const auto end = quantize(note.end());
                    note.duration = end > onset ? end - onset : step_at(onset);
                } else
                    note.duration = length(onset, note.duration);
            }
            note.time = onset;
            if (c.use_velocities)
                note.velocity = velocities[velocity_indices.at(note.velocity)];
        }
        if (c.remove_duplicated_notes) {
            std::sort(notes.begin(), notes.end(), [](auto& a, auto& b) {
                return std::tie(a.time, a.pitch, a.duration, a.velocity) <
                       std::tie(b.time, b.pitch, b.duration, b.velocity);
            });
            remove_duplicated_notes(track);
        }
        if (patterns) {
            // A pitch can have only one state per step. Keep the longest simultaneous note.
            std::stable_sort(notes.begin(), notes.end(), [](const auto& a, const auto& b) {
                return std::tie(a.time, a.pitch, a.duration) < std::tie(b.time, b.pitch, b.duration);
            });
            fix_offsets_overlapping_notes(track);
            std::erase_if(notes, [](const auto& note) { return note.duration <= 0; });
        }
        auto& bends_out = track.pitch_bends;
        sort_time(bends_out);
        std::size_t count = 0;
        for (auto pb : bends_out) {
            if (count && bends_out[count - 1].time == pb.time) {
                if (std::abs(pb.value) > std::abs(bends_out[count - 1].value))
                    bends_out[count - 1] = pb;
            } else
                bends_out[count++] = pb;
        }
        bends_out.resize(count);
        sort_time(track.controls);
        if (c.use_sustain_pedals) {
            std::vector<Range> spans;
            int active = 0, start = 0;
            for (auto cc : track.controls)
                if (cc.number == 64) {
                    if (cc.value >= 64) {
                        if (active++ == 0)
                            start = cc.time;
                    } else if (--active == 0) {
                        if (!spans.empty() && spans.back().second == start)
                            spans.back().second = cc.time;
                        else
                            spans.emplace_back(start, cc.time);
                    }
                }
            std::erase_if(track.controls, [](auto cc) { return cc.number == 64; });
            for (auto [on, off] : spans) {
                if (!performance && c.sustain_pedal_duration)
                    off = tick(std::int64_t(on) + length(on, off - on));
                track.controls.emplace_back(on, 64, 127);
                track.controls.emplace_back(off, 64, 0);
            }
            sort_time(track.controls);
        }
    }
    return score;
}
} // namespace miditok
