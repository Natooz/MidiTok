#include "timing.h"

namespace miditok {
using namespace detail;
REMI::REMI(TokenizerConfig config) : REMI(std::move(config), {}) {}
REMI::REMI(TokenizerConfig config, Options options)
    : REMI(std::move(config), options, DeferInitialization{}) {
    initialize_vocabulary();
}
REMI::REMI(TokenizerConfig config, Options options, DeferInitialization)
    : MusicTokenizer(std::move(config)), bar_options(options) {}
void REMI::create_base_vocabulary() {
    bar = labels.size();
    if (bar_options.max_bar_embedding) {
        if (*bar_options.max_bar_embedding <= 0)
            throw std::invalid_argument("max_bar_embedding must be positive");
        for (int i = 0; i < *bar_options.max_bar_embedding; ++i)
            add("Bar_" + std::to_string(i), Kind::Bar, i);
    } else
        add("Bar_None", Kind::Bar);
    if (bar_options.use_bar_end_tokens)
        bar_end = add("Bar_End", Kind::BarEnd);
    add_note_tokens();
    position = labels.size();
    auto max_beats = std::max_element(signatures.begin(), signatures.end())->first;
    for (int i = 0; i < max_beats * positions_per_beat; ++i)
        add("Position_" + std::to_string(i), Kind::Position, i);
    add_additional_tokens();
}

Events REMI::add_time_events(const Events& input, int tpq) const {
    Events result;
    result.reserve(input.size() * 2);
    int numerator = 4, denominator = 4;
    TokenId meter = 0;
    int bar_index = -1, previous = -1, last_end = 0;
    std::int64_t start = 0;
    int step = tpq / positions_per_beat;
    if (step <= 0)
        throw std::invalid_argument("Expected a preprocessed score at tokenizer resolution");
    auto bar_length = [&]() { return std::int64_t(numerator) * positions_per_beat * step; };
    auto add_bars = [&](int until, bool meter_change) {
        while (bar_index < 0 || start + bar_length() <= until) {
            if (bar_index >= 0)
                start += bar_length();
            ++bar_index;
            if (bar_options.max_bar_embedding && bar_index >= *bar_options.max_bar_embedding)
                throw std::out_of_range("Score exceeds max_bar_embedding");
            if (bar_index && bar_options.use_bar_end_tokens)
                result.push_back({bar_end, tick(start - 1)});
            result.push_back(
                {bar + TokenId(bar_options.max_bar_embedding ? bar_index : 0), tick(start)});
            if (settings.use_time_signatures && !(meter_change && start + bar_length() > until)) {
                if (!meter)
                    meter = meter_ids.at({4, 4});
                result.push_back({meter, tick(start)});
            }
        }
    };
    for (auto e : input) {
        const auto token = tokens.at(e.id);
        if (token.kind == Kind::TrackAttribute) {
            result.push_back(e);
            continue;
        }
        if (e.time != previous) {
            // Rest tokens advance the bar clock without emitting intermediate bar markers.
            if (!rests.empty() && e.time - last_end >= rests.front() * step) {
                previous = std::max(last_end, previous);
                while (e.time - previous >= rests.front() * step) {
                    auto it =
                        std::upper_bound(rests.begin(), rests.end(), (e.time - previous) / step) -
                        1;
                    result.push_back({rest + TokenId(it - rests.begin()), previous, 0, e.time});
                    previous += *it * step;
                }
                const auto skipped = (previous - start) / bar_length();
                bar_index = std::max(0, bar_index) + int(skipped);
                start += skipped * bar_length();
            }
            add_bars(e.time, token.kind == Kind::Meter);
            if (token.kind != Kind::Meter && token.kind != Kind::BarAttribute)
                result.push_back({position + TokenId((e.time - start) / step), e.time});
            previous = e.time;
        }
        if (token.kind == Kind::Meter) {
            meter = e.id;
            numerator = token.value;
            denominator = token.extra;
            step = tpq * 4 / denominator / positions_per_beat;
            if (!step)
                throw std::invalid_argument("Invalid time signature for score resolution");
            --previous;
        } else if (token.kind == Kind::BarAttribute)
            previous = e.time - 1;
        result.push_back(e);
        if (token.kind == Kind::Pitch || token.kind == Kind::Drum || token.kind == Kind::Interval ||
            token.kind == Kind::ChordInterval)
            last_end = std::max(last_end, e.end);
        else if (token.kind != Kind::Velocity && token.kind != Kind::Duration &&
                 token.kind != Kind::BarAttribute)
            last_end = std::max(last_end, e.time);
    }
    if (bar_options.add_trailing_bars && last_end > previous && !input.empty())
        add_bars(last_end, false);
    return result;
}

Score REMI::tokens_to_score(const std::vector<TokSequence>& streams,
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
                if (!s && (score.time_signatures.empty() ||
                           score.time_signatures.back().numerator != value ||
                           score.time_signatures.back().denominator != extra))
                    score.time_signatures.emplace_back(now, value, extra);
                break;
            case Kind::Position:
                started = true;
                time = start + value * step;
                break;
            case Kind::Rest:
                time = std::max(last_end, time) + value * step;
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
            case Kind::Pitch:
            case Kind::Drum:
            case Kind::Interval:
            case Kind::ChordInterval: {
                if (kind == Kind::Drum && !settings.use_programs && programs.empty())
                    program = -1;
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
