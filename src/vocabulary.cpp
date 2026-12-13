#include "timing.h"
#include <algorithm>
#include <cmath>
#include <numeric>
#include <stdexcept>

namespace miditok {
std::vector<int> TokenizerConfig::all_programs() {
    std::vector<int> values(129);
    std::iota(values.begin(), values.end(), 0);
    values.back() = -1;
    return values;
}

void MusicTokenizer::initialize_vocabulary() {
    create_base_vocabulary();
    add_attributes();
    graph = create_token_types_graph();
}

TokenId MusicTokenizer::add(std::string label, Kind kind, int value, int extra) {
    auto [entry, inserted] = vocabulary.emplace(label, labels.size());
    if (!inserted) {
        if (kind != Kind::Other && tokens[entry->second].kind != kind)
            throw std::invalid_argument("Token conflicts with built-in vocabulary: " + label);
        return entry->second;
    }
    type_ids[label.substr(0, label.find('_'))].push_back(entry->second);
    labels.push_back(std::move(label));
    tokens.push_back({kind, value, extra});
    if (is_trained())
        load_model(model_json);
    return entry->second;
}
std::size_t MusicTokenizer::vocab_size() const {
    if (fields.empty())
        return is_trained() ? vocab_model().size() : vocabulary.size();
    std::size_t size = 0;
    for (const auto& field : fields)
        size += field.global_ids.size();
    return size;
}

TokenId MusicTokenizer::add_to_vocab(const std::string& token, std::size_t index) {
    if (fields.empty() && index == 0)
        return add(token, Kind::Other);
    auto& field = fields.at(index);
    auto [it, inserted] = field.vocabulary.emplace(token, field.global_ids.size());
    if (inserted) {
        auto id = add(token, Kind::Other);
        field.global_ids.push_back(id);
        if (field.local_ids.size() <= id)
            field.local_ids.resize(id + 1, UINT32_MAX);
        field.local_ids[id] = it->second;
    }
    return it->second;
}

std::vector<TokenId> MusicTokenizer::token_ids_of_type(const std::string& type,
                                                       std::size_t index) const {
    if (!fields.empty() || index) {
        const auto& field = fields.at(index);
        std::vector<TokenId> ids;
        const auto prefix = type + "_";
        for (TokenId i = 0; i < field.global_ids.size(); ++i)
            if (labels[field.global_ids[i]].starts_with(prefix))
                ids.push_back(i);
        return ids;
    }
    auto found = type_ids.find(type);
    return found == type_ids.end() ? std::vector<TokenId>{} : found->second;
}

MusicTokenizer::MusicTokenizer(TokenizerConfig config) : settings(std::move(config)) {
    auto& c = settings;
    for (auto [low, high] : {c.pitch_range, c.drums_pitch_range})
        if (low < 0 || high > 127 || low > high)
            throw std::invalid_argument("Invalid MIDI pitch range");
    if (c.num_velocities < 1 || c.num_velocities > 127)
        throw std::invalid_argument("Expected 1 to 127 velocity bins");
    if (c.max_pitch_interval < 0 || c.max_pitch_interval > 127 || c.default_note_duration < 0)
        throw std::invalid_argument("Invalid pitch interval or note duration");
    c.program_changes &= c.use_programs;
    for (int p : c.use_note_duration_programs) {
        if (p < -1 || p > 127)
            throw std::invalid_argument("Invalid program");
        has_duration[p + 1] = true;
    }
    for (int p : c.programs)
        if (p < -1 || p > 127)
            throw std::invalid_argument("Invalid program");
    if (c.use_rests) {
        for (int p : c.use_programs ? c.programs : TokenizerConfig::all_programs())
            if (!has_duration[p + 1])
                c.use_rests = false;
    }
    if (c.use_control_changes && c.control_change_numbers.contains(64))
        c.use_sustain_pedals = false;
    c.sustain_pedal_duration &= c.use_sustain_pedals;
    if (c.use_velocities) {
        for (int i = 1; i <= c.num_velocities; ++i)
            velocities.push_back(127 * i / c.num_velocities);
        // Preprocessing and encoding use the same nearest bin for all 128 MIDI velocities.
        for (int i = 0; i < 128; ++i)
            velocity_indices[i] = detail::nearest(velocities, i);
    }
    for (const auto& [range, res] : c.beat_res)
        positions_per_beat = std::max(positions_per_beat, res);
    if (positions_per_beat < 1 || positions_per_beat > 16383)
        throw std::invalid_argument("Invalid beat resolution");
    int max_den = 4;
    if (c.use_time_signatures) {
        for (const auto& [den, nums] : c.time_signature_range) {
            if (den < 1 || den > 128 || (den & (den - 1)))
                throw std::invalid_argument("Invalid time signature denominator");
            for (int num : nums) {
                if (num <= 0 || num > 255)
                    throw std::invalid_argument("Invalid numerator");
                signatures.emplace_back(num, den);
            }
            max_den = std::max(max_den, den);
        }
    }
    if (signatures.empty() || !c.use_time_signatures)
        signatures = {{4, 4}};
    division = positions_per_beat * max_den / 4;
    if (c.use_tempos) {
        auto [low, high] = c.tempo_range;
        if (low <= 0 || high < low || c.num_tempos < 1)
            throw std::invalid_argument("Invalid tempo bins");
        for (int i = 0; i < c.num_tempos; ++i) {
            const double fraction = double(i) / std::max(1, c.num_tempos - 1);
            const double qpm =
                std::nearbyint(100 * (c.log_tempos ? low * std::pow(high / low, fraction)
                                                   : low + (high - low) * fraction)) /
                100;
            if (!tempos.empty() && qpm <= tempos.back())
                throw std::invalid_argument("Duplicate tempo bin");
            tempos.push_back(qpm);
            tempo_mspq.push_back(symusic::Tempo<symusic::Tick>::qpm_to_mspq(qpm));
            if (!i || std::abs(qpm - 120) < std::abs(default_tempo - 120))
                default_tempo = qpm;
        }
    }
    if (c.use_pitch_bends) {
        auto [low, high, count] = c.pitch_bend_range;
        if (low < -8192 || high > 8191 || count < 1 || count > high - low + 1)
            throw std::invalid_argument("Invalid pitch bend bins");
        for (int i = 0; i < count; ++i)
            bends.push_back(low + (high - low) * i / std::max(1, count - 1));
    }
    if (c.use_control_changes) {
        if (c.control_change_n_bins < 2 || c.control_change_n_bins > 128)
            throw std::invalid_argument("Invalid control bins");
        for (int n : c.control_change_numbers) {
            if (n < 0 || n > 127)
                throw std::invalid_argument("Invalid controller");
            const int count = detail::continuous_controller(n) ? c.control_change_n_bins
                              : (detail::absolute_controller(n) || n == 122) ? 2
                                                                             : 128;
            for (int i = 0; i < count; ++i)
                controls[n].push_back(int(std::nearbyint(127.0 * i / (count - 1))));
        }
    }
    auto specials = std::move(c.special_tokens);
    c.special_tokens.clear();
    specials.emplace_back("PAD");
    for (auto label : specials) {
        auto split = label.rfind('_');
        if (split == std::string::npos)
            label += "_None";
        else
            std::replace(label.begin(), label.begin() + split, '_', '-');
        if (!vocabulary.contains(label)) {
            c.special_tokens.push_back(label);
            add(label, Kind::Other);
        }
    }
}

namespace {
void time_bins(const Resolution& ranges, int grid, std::vector<int>& ticks, auto append) {
    int end = 0;
    for (auto [range, res] : ranges) {
        if (range.first != end || range.second <= end || res < 1 || grid % res ||
            range.second > INT32_MAX / grid / 128)
            throw std::invalid_argument(
                "Expected contiguous beat ranges and resolutions dividing the grid");
        end = range.second;
        for (int beat = range.first; beat < end; ++beat) {
            for (int pos = beat == 0; pos < res; ++pos) {
                ticks.push_back(beat * grid + pos * (grid / res));
                append(std::to_string(beat) + "." + std::to_string(pos) + "." + std::to_string(res),
                       ticks.back());
            }
        }
    }
    if (!end)
        throw std::invalid_argument("Empty time bins");
    ticks.push_back(end * grid);
    append(std::to_string(end) + ".0." + std::to_string(ranges.rbegin()->second), ticks.back());
}
} // namespace

void MusicTokenizer::add_note_tokens(bool include_durations) {
    pitch = labels.size();
    for (int i = settings.pitch_range.first; i <= settings.pitch_range.second; ++i)
        add((note_on_off ? "NoteOn_" : "Pitch_") + std::to_string(i), Kind::Pitch, i);
    note_off = labels.size();
    if (note_on_off && !settings.use_note_duration_programs.empty())
        for (int i = settings.pitch_range.first; i <= settings.pitch_range.second; ++i)
            add("NoteOff_" + std::to_string(i), Kind::NoteOff, i);
    velocity = labels.size();
    for (int v : velocities)
        add("Velocity_" + std::to_string(v), Kind::Velocity, v);
    duration = labels.size();
    if (!include_durations)
        return;
    if ((!note_on_off && !settings.use_note_duration_programs.empty()) ||
        settings.sustain_pedal_duration)
        time_bins(settings.beat_res, positions_per_beat, durations,
                  [&](auto label, int ticks) { add("Duration_" + label, Kind::Duration, ticks); });
}

void MusicTokenizer::create_base_vocabulary() {
    add_note_tokens();
    add_time_shift_tokens(false);
    add_additional_tokens();
}

void MusicTokenizer::add_time_shift_tokens(bool include_zero) {
    if (include_zero)
        add("TimeShift_0.0.1", Kind::TimeShift);
    time_shift = labels.size();
    // TimeShift shares the duration grid, including when note durations are disabled.
    if (!durations.empty()) {
        for (std::size_t i = 0; i < durations.size(); ++i)
            add("TimeShift_" + labels[duration + i].substr(std::string_view("Duration_").size()),
                Kind::TimeShift, durations[i]);
    } else {
        time_bins(settings.beat_res, positions_per_beat, durations, [&](auto label, int ticks) {
            add("TimeShift_" + label, Kind::TimeShift, ticks);
        });
    }
}

void MusicTokenizer::add_additional_tokens() {
    const auto& c = settings;
    if (c.use_pitch_intervals) {
        interval = labels.size() + c.max_pitch_interval;
        for (int i = -c.max_pitch_interval; i <= c.max_pitch_interval; ++i)
            add("PitchIntervalTime_" + std::to_string(i), Kind::Interval, i);
        chord_interval = labels.size() + c.max_pitch_interval;
        for (int i = -c.max_pitch_interval; i <= c.max_pitch_interval; ++i)
            add("PitchIntervalChord_" + std::to_string(i), Kind::ChordInterval, i);
    }
    drum = labels.size();
    if (c.use_pitchdrum_tokens)
        for (int i = c.drums_pitch_range.first; i <= c.drums_pitch_range.second; ++i)
            add((note_on_off ? "DrumOn_" : "PitchDrum_") + std::to_string(i), Kind::Drum, i);
    drum_off = labels.size();
    if (note_on_off && c.use_pitchdrum_tokens)
        for (int i = c.drums_pitch_range.first; i <= c.drums_pitch_range.second; ++i)
            add("DrumOff_" + std::to_string(i), Kind::DrumOff, i);
    chord = labels.size();
    if (c.use_chords) {
        auto quality = [&](const std::string& name) {
            if (c.chord_tokens_with_root_note)
                for (auto root : {"C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"})
                    add(std::string("Chord_") + root + ":" + name, Kind::Chord);
            else
                add("Chord_" + name, Kind::Chord);
        };
        for (auto& [name, notes] : c.chord_maps)
            quality(name);
        if (c.chord_unknown)
            for (int i = c.chord_unknown->first; i < c.chord_unknown->second; ++i)
                quality((c.chord_tokens_with_root_note ? "ukn" : "") + std::to_string(i));
    }
    rest = labels.size();
    if (c.use_rests)
        time_bins(c.beat_res_rest, positions_per_beat, rests,
                  [&](auto label, int ticks) { add("Rest_" + label, Kind::Rest, ticks); });
    tempo = labels.size();
    for (std::size_t i = 0; i < tempos.size(); ++i) {
        std::string value = std::to_string(tempos[i]);
        while (value.back() == '0' && value[value.size() - 2] != '.')
            value.pop_back();
        add("Tempo_" + value, Kind::Tempo, i);
    }
    if (c.use_programs)
        for (int p : c.programs)
            program_ids[p + 1] = add("Program_" + std::to_string(p), Kind::Program, p);
    if (c.use_time_signatures)
        for (auto [n, d] : signatures)
            meter_ids[{n, d}] =
                add("TimeSig_" + std::to_string(n) + "/" + std::to_string(d), Kind::Meter, n, d);
    key = labels.size();
    if (c.use_key_signatures)
        for (int k = -7; k <= 7; ++k)
            for (int minor = 0; minor <= 1; ++minor)
                add("KeySig_" + std::to_string(k) + ":" + std::to_string(minor), Kind::Key, k,
                    minor);
    if (c.use_sustain_pedals) {
        const auto programs = c.use_programs ? c.programs : std::vector<int>{0};
        for (int p : programs)
            pedal_ids[p + 1] = add("Pedal_" + std::to_string(p), Kind::Pedal, p);
        if (!c.sustain_pedal_duration)
            for (int p : programs)
                off_ids[p + 1] = add("PedalOff_" + std::to_string(p), Kind::PedalOff, p);
    }
    bend = labels.size();
    for (int value : bends)
        add("PitchBend_" + std::to_string(value), Kind::Bend, value);
    for (auto& [number, values] : controls) {
        cc_ids[number] = labels.size();
        for (int v : values)
            add("ControlChange_" + std::to_string(number) + "-" + std::to_string(v), Kind::Control,
                number, v);
    }
}
} // namespace miditok
