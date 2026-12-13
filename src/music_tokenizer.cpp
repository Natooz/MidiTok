#include "timing.h"
#include <cmath>

namespace miditok {
using namespace detail;
Events MusicTokenizer::create_global_events(const Score& score) const {
    Events events;
    if (settings.use_time_signatures)
        for (auto ts : score.time_signatures)
            events.push_back({meter_ids.at({ts.numerator, ts.denominator}), ts.time});
    if (settings.use_tempos)
        for (auto change : score.tempos) {
            auto it = std::find(tempo_mspq.begin(), tempo_mspq.end(), change.mspq);
            if (it == tempo_mspq.end())
                throw std::invalid_argument("Tempo is not quantized");
            events.push_back({tempo + TokenId(it - tempo_mspq.begin()), change.time});
        }
    if (settings.use_key_signatures)
        for (auto ks : score.key_signatures)
            events.push_back({key + TokenId((ks.fifths + 7) * 2 + ks.minor), ks.time});
    return events;
}

Events MusicTokenizer::create_track_events(const Score& score, std::size_t index) const {
    const auto& track = score.tracks[index];
    const auto& notes = track.notes;
    const auto& c = settings;
    const int p = track.is_drum ? -1 : track.program;
    Events events;
    events.reserve(notes.size() * (note_on_off && c.use_programs ? 5 : 4));
    auto emit = [&](TokenId id, int time, int end = 0) {
        if (c.use_programs && !c.program_changes)
            events.push_back({program_ids[p + 1], time, p, end});
        events.push_back({id, time, p, end});
    };
    const auto* performance = dynamic_cast<const PerTok*>(this);
    auto duration_id = [&](int time, int length) {
        if (performance)
            return duration + performance->nearest_duration(length);
        const int scale = beat(score, time) / positions_per_beat;
        return duration + nearest(durations, length, scale);
    };
    if (c.use_sustain_pedals)
        for (auto pedal : track.pedals()) {
            const int instrument = c.use_programs ? p : 0;
            events.push_back({pedal_ids[instrument + 1], pedal.time, p});
            if (c.sustain_pedal_duration)
                events.push_back({duration_id(pedal.time, pedal.duration), pedal.time, p, -1});
            else
                events.push_back({off_ids[instrument + 1], pedal.end(), p});
        }
    if (c.use_pitch_bends)
        for (auto pb : track.pitch_bends)
            emit(bend + nearest(bends, pb.value), pb.time);
    if (c.use_control_changes)
        for (auto cc : track.controls) {
            auto it = controls.find(cc.number);
            if (it != controls.end())
                emit(cc_ids.at(cc.number) + nearest(it->second, cc.value), cc.time);
        }

    // Chords use the first note as root and require similar release times.
    if (c.use_chords && !track.is_drum) {
        int previous = -1;
        for (std::size_t i = 0; i < notes.size();) {
            const auto& root = notes[i];
            if (root.time == previous) {
                ++i;
                continue;
            }
            const int tpb =
                performance && score.time_signatures.empty() ? division : beat(score, root.time);
            const int window = tpb / c.beat_res.begin()->second;
            auto stop = i + 1;
            bool compatible = true;
            while (stop < notes.size() && stop < i + 10 && notes[stop].time - root.time <= window) {
                if (std::abs(notes[stop].end() - root.end()) > tpb / 2)
                    compatible = false;
                ++stop;
            }
            if (!compatible) {
                i = stop;
                continue;
            }
            if (root.duration <= tpb / 2)
                while (notes[stop - 1].time != root.time)
                    --stop;
            const int count = int(stop - i);
            if (count >= 3 && count <= 5 && notes[stop - 1].pitch - root.pitch <= 24) {
                std::size_t quality = 0;
                for (auto& [name, pattern] : c.chord_maps) {
                    if (std::equal(pattern.begin(), pattern.end(), notes.begin() + i,
                                   notes.begin() + stop, [&](int offset, const auto& note) {
                                       return note.pitch - root.pitch == offset;
                                   }))
                        break;
                    ++quality;
                }
                bool known = quality < c.chord_maps.size();
                if (!known && c.chord_unknown && count >= c.chord_unknown->first &&
                    count < c.chord_unknown->second) {
                    quality += count - c.chord_unknown->first;
                    known = true;
                }
                if (known)
                    emit(chord + TokenId(c.chord_tokens_with_root_note
                                             ? quality * 12 + root.pitch % 12
                                             : quality),
                         root.time);
            }
            previous = notes[stop - 1].time;
            i = stop;
        }
    }
    int last_time = -1, onset_pitch = 0, last_pitch = 0;
    for (const auto& note : notes) {
        const bool percussion = track.is_drum && c.use_pitchdrum_tokens;
        TokenId id = percussion ? drum + (note.pitch - c.drums_pitch_range.first)
                                : pitch + (note.pitch - c.pitch_range.first);
        if (c.use_pitch_intervals && !variable_width && !track.is_drum) {
            const bool same = last_time == note.time;
            const int delta = note.pitch - (same ? last_pitch : onset_pitch);
            if (last_time >= 0 && std::abs(delta) <= c.max_pitch_interval &&
                note.time - last_time <=
                    std::nearbyint(c.pitch_intervals_max_time_dist * beat(score, note.time))) {
                id = (same ? chord_interval : interval) + delta;
                if (!same)
                    onset_pitch = note.pitch;
            } else
                onset_pitch = note.pitch;
            last_time = note.time;
            last_pitch = note.pitch;
        }
        emit(id, note.time, note.end());
        if (c.use_velocities)
            events.push_back({velocity + velocity_indices.at(note.velocity), note.time, p});
        if (has_duration[p + 1]) {
            if (note_on_off) {
                auto off = percussion ? drum_off + note.pitch - c.drums_pitch_range.first
                                      : note_off + note.pitch - c.pitch_range.first;
                emit(off, note.end(), note.end());
            } else
                events.push_back({duration_id(note.time, note.duration), note.time, p, note.end()});
        }
    }
    return events;
}

Event MusicTokenizer::to_event(TokenEvent e) const {
    const auto& label = labels.at(e.id);
    auto split = label.find('_');
    Event event{label.substr(0, split), label.substr(split + 1), e.time, e.program};
    const auto& token = tokens[e.id];
    switch (token.kind) {
    case Kind::Pitch:
    case Kind::NoteOff:
    case Kind::DrumOff:
    case Kind::Drum:
    case Kind::Interval:
    case Kind::ChordInterval:
    case Kind::Program:
        event.value = token.value;
        event.desc = e.end;
        break;
    case Kind::Position:
        // MuMIDI leaves the position embedding unset on bar rows.
        if (token.value >= 0)
            event.value = token.value;
        event.desc = e.time;
        break;
    case Kind::Velocity:
        event.desc = std::to_string(token.value);
        [[fallthrough]];
    case Kind::Pattern:
    case Kind::MicroTiming:
    case Kind::Pedal:
    case Kind::PedalOff:
    case Kind::Bend:
        event.value = token.value;
        break;
    case Kind::Tempo:
        event.value = tempos[token.value];
        break;
    case Kind::Duration:
    case Kind::TimeShift:
    case Kind::Rest:
        event.desc = e.end < 0 ? "PedalDuration" : std::to_string(e.end - e.time) + " ticks";
        break;
    default:
        break;
    }
    return event;
}
TokenEvent MusicTokenizer::from_event(const Event& event) const {
    std::string label = event.type_ + "_";
    if (auto* str = std::get_if<std::string>(&event.value))
        label += *str;
    else if (auto* number = std::get_if<int>(&event.value))
        label += std::to_string(*number);
    else {
        label += std::to_string(std::get<double>(event.value));
        while (label.back() == '0' && label[label.size() - 2] != '.')
            label.pop_back();
    }
    return {event_id(label), event.time, event.program,
            std::holds_alternative<int>(event.desc) ? std::get<int>(event.desc) : 0};
}
void MusicTokenizer::complete_sequence(TokSequence& stream) const {
    if (stream.are_ids_encoded)
        decode_token_ids(stream);
    if (!fields.empty()) {
        stream.width = row_width();
        if (stream.ids.empty()) {
            if (stream.tokens.empty())
                for (const auto& event : stream.events)
                    stream.tokens.push_back(labels.at(from_event(event).id));
            if (!stream.width && stream.row_offsets.empty())
                stream.row_offsets.push_back(0);
            std::size_t field = 0, row = 1;
            for (const auto& label : stream.tokens) {
                if (field == stream.width && stream.width)
                    field = 0;
                if (!stream.width && stream.ids.size() == stream.row_offsets.at(row)) {
                    field = 0;
                    ++row;
                }
                stream.ids.push_back(token_to_id(label, field++));
            }
        }
        if (stream.tokens.empty())
            for (std::size_t i = 0; i < stream.size(); ++i) {
                std::size_t field = 0;
                for (auto id : stream.row(i))
                    stream.tokens.push_back(id_to_token(id, field++));
            }
        return;
    }
    if (stream.ids.empty()) {
        if (!stream.tokens.empty())
            for (const auto& label : stream.tokens)
                stream.ids.push_back(token_to_id(label));
        else
            for (auto& event : stream.events)
                stream.ids.push_back(from_event(event).id);
    }
    if (stream.tokens.empty())
        for (auto id : stream.ids)
            stream.tokens.push_back(id_to_token(id));
}

std::pair<std::vector<int>, std::vector<int>> MusicTokenizer::split_ticks(
    const Score& score, bool only_notes_onsets) {
    std::vector<int> bars, beats;
    int last = 0;
    if (only_notes_onsets) {
        for (const auto& track : score.tracks)
            if (!track.notes.empty())
                last = std::max(last, track.notes.back().time);
    } else
        last = std::max(0, score.end() - 1);

    // Every meter change starts a new bar, even on an unquantized input score.
    auto next = score.time_signatures.begin();
    for (std::int64_t start = 0; start <= last;) {
        while (next != score.time_signatures.end() && next->time <= start)
            ++next;
        const auto& meter = meter_at(score, start);
        int tpb = compute_ticks_per_beat(meter.denominator, score.tpq());
        if (!meter.numerator || !tpb)
            throw std::invalid_argument("Invalid time signature or resolution");
        bars.push_back(start);
        for (int i = 0; i < meter.numerator && start <= last; ++i, start += tpb) {
            if (next != score.time_signatures.end() && start >= next->time)
                break;
            beats.push_back(start);
        }
        if (next != score.time_signatures.end())
            start = std::min<std::int64_t>(start, next->time);
    }
    return {std::move(bars), std::move(beats)};
}

void MusicTokenizer::sort_events(Events& events) const { sort_time(events); }

std::vector<TokSequence> MusicTokenizer::score_to_tokens(const Score& score, bool ids_only,
                                                         bool apply_model,
                                                         const ControlIndexes& indexes) const {
    const auto globals = create_global_events(score);
    // Structured preserves a single empty sequence even without global events.
    const bool keep_empty =
        score.tracks.empty() && (one_token_stream() || settings.use_tempos || settings.use_key_signatures ||
                                 dynamic_cast<const Structured*>(this));
    const auto count = combine_tracks() || keep_empty ? 1 : score.tracks.size();
    std::vector<Events> tracks(count, globals);
    std::vector<int> bars, beats;
    const auto* compound = dynamic_cast<const CompoundTokenizer*>(this);
    const std::size_t limit = compound ? compound->max_bar_embedding() : 0;
    if (!ids_only || !indexes.empty() || (apply_model && is_trained()) || limit)
        std::tie(bars, beats) = split_ticks(score);
    const bool truncated = limit && bars.size() > limit;
    if (truncated) {
        beats.erase(std::lower_bound(beats.begin(), beats.end(), bars[limit]), beats.end());
        bars.resize(limit);
    }
    for (std::size_t i = 0; i < score.tracks.size(); ++i) {
        auto& events = tracks[combine_tracks() ? 0 : i];
        if (auto it = indexes.find(i); it != indexes.end()) {
            auto ac = attribute_events(score, i, bars, beats, it->second);
            events.insert(events.end(), ac.begin(), ac.end());
        }
        auto notes = create_track_events(score, i);
        if (events.empty())
            events = std::move(notes);
        else
            events.insert(events.end(), notes.begin(), notes.end());
    }
    std::vector<TokSequence> streams;
    for (std::size_t i = 0; i < count; ++i) {
        auto& events = tracks[i];
        sort_events(events);
        // Track controls sort before the first bar, but their public tick is zero.
        for (auto& event : events) {
            if (tokens.at(event.id).kind != Kind::TrackAttribute)
                break;
            event.time = 0;
        }
        if (combine_tracks() && settings.program_changes) {
            Events with_programs;
            int previous = -2;
            for (const auto& e : events) {
                auto kind = tokens.at(e.id).kind;
                if (e.program != previous && kind != Kind::Meter && kind != Kind::Tempo &&
                    kind != Kind::Pedal && kind != Kind::PedalOff && e.end != -1) {
                    previous = e.program;
                    with_programs.push_back({program_ids.at(previous + 1), e.time, previous});
                }
                with_programs.push_back(e);
            }
            events = std::move(with_programs);
        }
        auto timed = add_time_events(events, score.tpq());
        if (!combine_tracks() && settings.program_changes && !score.tracks.empty()) {
            const auto& track = score.tracks[i];
            int p = track.is_drum ? -1 : track.program;
            const auto* mmm = dynamic_cast<const MMM*>(this);
            const bool delimited = mmm && !timed.empty() && timed.front().id == mmm->start_id;
            timed.insert(timed.begin() + delimited, TokenEvent{program_ids[p + 1], 0, p});
        }
        auto& seq = streams.emplace_back();
        if (!fields.empty()) {
            seq.truncated = truncated;
            pack_rows(seq, timed, ids_only);
            if (!ids_only) {
                seq.ticks_bars = bars;
                seq.ticks_beats = beats;
            }
            continue;
        }
        pack_flat(seq, timed, ids_only, apply_model, bars, beats);
    }
    return streams;
}
void MusicTokenizer::pack_flat(TokSequence& seq, const Events& timed, bool ids_only,
                               bool apply_model, const std::vector<int>& bars,
                               const std::vector<int>& beats) const {
    seq.ids.reserve(timed.size());
    for (auto e : timed)
        seq.ids.push_back(e.id);
    if (!ids_only) {
        seq.ticks_bars = bars;
        seq.ticks_beats = beats;
        seq.events.reserve(timed.size());
        seq.tokens.reserve(timed.size());
        for (auto e : timed) {
            seq.tokens.push_back(id_to_token(e.id));
            seq.events.push_back(to_event(e));
        }
    }
    if (apply_model && is_trained()) {
        compress(seq, timed, settings.encode_ids_split == "bar" ? bars : beats);
    }
}
std::vector<TokSequence> MusicTokenizer::encode_score(const Score& score, bool ids_only, bool apply,
                                                      bool prepared, const ControlIndexes& indexes,
                                                      bool concatenate) const {
    auto streams = prepared ? score_to_tokens(score, ids_only, apply, indexes)
                            : score_to_tokens(preprocess_score(score), ids_only, apply, indexes);
    // MMM compresses each track separately before joining. All tracks use the same split grid.
    if (concatenate && one_token_stream() && streams.size() > 1) {
        auto& first = streams.front();
        auto append = [](auto& dest, auto& source) {
            dest.insert(dest.end(), std::make_move_iterator(source.begin()),
                        std::make_move_iterator(source.end()));
        };
        for (std::size_t i = 1; i < streams.size(); ++i) {
            append(first.ids, streams[i].ids);
            append(first.tokens, streams[i].tokens);
            append(first.events, streams[i].events);
        }
        streams.resize(1);
    }
    return streams;
}
std::vector<TokSequence> MusicTokenizer::encode(const Score& score, bool apply, bool prepared,
                                                const ControlIndexes& indexes) const {
    return encode_score(score, false, apply, prepared, indexes);
}
std::vector<TokSequence> MusicTokenizer::encode_ids(const Score& score, bool apply, bool prepared,
                                                    const ControlIndexes& indexes) const {
    return encode_score(score, true, apply, prepared, indexes);
}
std::vector<TokSequence> MusicTokenizer::encode(const std::filesystem::path& path,
                                                bool apply) const {
    return encode(Score::read_midi(path), apply);
}
std::vector<TokSequence> MusicTokenizer::encode_ids(const std::filesystem::path& path,
                                                    bool apply) const {
    return encode_ids(Score::read_midi(path), apply);
}
Score MusicTokenizer::decode(const std::vector<TokSequence>& streams,
                             const Programs& programs) const {
    for (const auto& stream : streams)
        if (stream.are_ids_encoded || stream.ids.empty()) {
            auto expanded = streams;
            for (auto& seq : expanded)
                complete_sequence(seq);
            return tokens_to_score(expanded, programs);
        }
    return tokens_to_score(streams, programs);
}
} // namespace miditok
