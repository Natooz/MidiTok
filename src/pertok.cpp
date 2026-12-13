#include "timing.h"
#include <cmath>

namespace miditok {
PerTok::PerTok(TokenizerConfig config, Options options)
    : PerTok(std::move(config), options, DeferInitialization{}) {
    initialize_vocabulary();
}

PerTok::PerTok(TokenizerConfig config, Options options, DeferInitialization)
    : MusicTokenizer(std::move(config)), timing(options) {
    const int tpq = timing.ticks_per_quarter;
    if (tpq < positions_per_beat || tpq > 32767)
        throw std::invalid_argument(
            "ticks_per_quarter must cover the beat resolution and fit MIDI");
    if (timing.use_microtiming &&
        (!(timing.max_microtiming_shift > 0) || timing.max_microtiming_shift * tpq > INT32_MAX ||
         timing.num_microtiming_bins < 1))
        throw std::invalid_argument(
            "Expected positive max_microtiming_shift and num_microtiming_bins");
}

void PerTok::create_base_vocabulary() {
    const int tpq = timing.ticks_per_quarter;
    bar = add("Bar_None", Kind::Bar);
    add_note_tokens(false);
    // Keep vocabulary order independent of the sorted index used for nearest-tick lookup.
    std::map<int, TokenId> indices;
    std::vector<std::pair<int, std::string>> bins;
    for (auto [range, res] : settings.beat_res) {
        if (range.first < 0 || range.second <= range.first || range.second > INT32_MAX / tpq ||
            res < 1)
            throw std::invalid_argument("Invalid PerTok beat range or resolution");
        for (int beat = range.first; beat < range.second; ++beat) {
            for (int i = beat == 0; i < res; ++i) {
                const int part = i * (tpq / res);
                const int ticks = beat * tpq + part;
                if (indices.emplace(ticks, bins.size()).second)
                    bins.emplace_back(ticks, std::to_string(beat) + "." + std::to_string(part) +
                                                 "." + std::to_string(tpq));
            }
        }
    }
    if (bins.empty())
        throw std::invalid_argument("PerTok needs at least one nonzero duration");
    durations.push_back(0);
    for (auto [ticks, index] : indices) {
        durations.push_back(ticks);
        duration_indices.push_back(index);
    }
    if (!settings.use_note_duration_programs.empty() || settings.sustain_pedal_duration)
        for (const auto& [ticks, label] : bins)
            add("Duration_" + label, Kind::Duration, ticks);
    if (timing.use_position_toks) {
        position = labels.size();
        for (int ticks : durations)
            add("Position_" + std::to_string(ticks), Kind::Position, ticks);
    } else {
        time_shift = labels.size();
        for (const auto& [ticks, label] : bins)
            add("TimeShift_" + label, Kind::TimeShift, ticks);
    }
    if (timing.use_microtiming) {
        // Match numpy.linspace(dtype=int) including floor for negative offsets and both endpoints.
        const double limit = timing.max_microtiming_shift * tpq;
        const double step = 2 * limit / timing.num_microtiming_bins;
        for (std::int64_t i = 0; i <= timing.num_microtiming_bins; ++i) {
            // Round the product separately, as NumPy does before subtracting the limit.
            const double distance = i * step;
            int value =
                int(std::floor(i == timing.num_microtiming_bins ? limit : distance - limit));
            offsets.push_back(value);
            offset_ids.push_back(
                add("MicroTiming_" + std::to_string(value), Kind::MicroTiming, value));
        }
    }
    add_additional_tokens();
}

// Resolve ties by declaration order for overlapping grids, or by the lower tick for
// position and microtiming bins. Duration tokens have no zero entry.
static TokenId nearest_bin(std::span<const int> ticks, std::int64_t target,
                           std::span<const TokenId> order = {}) {
    auto upper = std::lower_bound(ticks.begin(), ticks.end(), target);
    auto index = TokenId(upper - ticks.begin());
    if (upper == ticks.end())
        return index - 1;
    if (index == 0)
        return 0;
    const auto left = target - upper[-1], right = *upper - target;
    if (left < right || (left == right && (order.empty() || order[index - 1] < order[index])))
        --index;
    return index;
}

TokenId PerTok::nearest_duration(int ticks) const {
    return duration_indices[nearest_bin(std::span(durations).subspan(1), ticks, duration_indices)];
}

bool PerTok::timed_event(Kind kind) const {
    if (kind == Kind::Program)
        return !settings.program_changes || combine_tracks();
    return kind == Kind::Pitch || kind == Kind::Drum || kind == Kind::Interval ||
           kind == Kind::ChordInterval || kind == Kind::Pedal || kind == Kind::PedalOff ||
           kind == Kind::Bend || kind == Kind::Control || kind == Kind::Chord;
}

Events PerTok::add_time_events(const Events& events, int tpq) const {
    Events result;
    result.reserve(events.size() * 2);
    std::int64_t cursor = 0, bar_start = 0, bar_length = 4 * tpq, number = 0;
    for (const auto& event : events) {
        // The first bar is implicit. Onsets close to a boundary can have negative offsets.
        while (event.time > (number + 1) * bar_length - min_timeshift()) {
            bar_start += bar_length;
            cursor = ++number * bar_length;
            result.push_back({bar, detail::tick(bar_start)});
        }
        const auto [kind, value, extra] = tokens.at(event.id);
        if (kind == Kind::Meter)
            bar_length = detail::pertok_bar_ticks(value, extra, tpq);
        if (!timed_event(kind)) {
            result.push_back(event);
            continue;
        }
        // Half a one-tick subdivision rounds down to zero. Never shift a simultaneous onset.
        if (event.time > cursor && event.time - cursor >= min_timeshift()) {
            if (timing.use_position_toks) {
                auto index = nearest_bin(durations, event.time - bar_start);
                cursor = bar_start + durations[index];
                result.push_back({position + index, event.time});
            } else {
                const auto shift = time_shift + nearest_duration(event.time - cursor);
                cursor += tokens[shift].value;
                result.push_back({shift, event.time, 0,
                                  detail::tick(std::int64_t(event.time) + tokens[shift].value)});
            }
        }
        result.push_back(event);
        if (timing.use_microtiming)
            result.push_back({offset_ids[nearest_bin(offsets, event.time - cursor)], event.time});
    }
    return result;
}

Graph PerTok::create_token_types_graph() const {
    auto result = MusicTokenizer::create_token_types_graph();
    // A bar may be empty or begin directly with a note. A per-track program header
    // precedes all timed events and carries no offset.
    for (const auto& [type, ids] : type_ids) {
        const auto kind = tokens[ids.front()].kind;
        if (kind != Kind::Velocity && kind != Kind::Duration && kind != Kind::MicroTiming &&
            kind != Kind::Other)
            result["Bar"].insert(type);
        if (timing.use_microtiming && timed_event(kind)) {
            auto& next = result[type];
            result["MicroTiming"].insert(next.begin(), next.end());
            next = {"MicroTiming"};
        }
    }
    if (settings.program_changes && !combine_tracks())
        result["Program"] = result["Bar"];
    return result;
}
} // namespace miditok
