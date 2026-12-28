#include <algorithm>
#include <cmath>
#include <iomanip>
#include <miditok/miditok.h>
#include <sstream>
#include <stdexcept>
namespace miditok {
namespace {
constexpr std::array names{"Whole", "Half", "Quarter", "Eight", "Sixteenth", "ThirtySecond"};
}
void MusicTokenizer::add_attributes() {
    auto& c = settings;
    if (combine_tracks()) {
        c.ac_polyphony_track = c.ac_polyphony_bar = c.ac_pitch_class_bar = c.ac_note_density_track =
            false;
        c.ac_note_density_bar = c.ac_note_duration_track = c.ac_note_duration_bar =
            c.ac_repetition_track = false;
        return;
    }
    if (c.ac_polyphony_min > c.ac_polyphony_max ||
        c.ac_note_density_track_min > c.ac_note_density_track_max ||
        c.ac_repetition_track_num_bins < 2)
        throw std::invalid_argument("Invalid attribute control bins");
    if (c.ac_polyphony_track)
        attributes.push_back("TrackOnsetPolyphony");
    if (c.ac_polyphony_bar)
        attributes.push_back("BarOnsetPolyphony");
    if (c.ac_pitch_class_bar)
        attributes.push_back("BarPitchClass");
    if (c.ac_note_density_track)
        attributes.push_back("TrackNoteDensity");
    if (c.ac_note_density_bar)
        attributes.push_back("BarNoteDensity");
    if (c.ac_note_duration_bar)
        attributes.push_back("BarNoteDuration");
    if (c.ac_note_duration_track)
        attributes.push_back("TrackNoteDuration");
    if (c.ac_repetition_track)
        attributes.push_back("TrackRepetition");
    for (auto& name : attributes) {
        auto kind = name.starts_with("Bar") ? Kind::BarAttribute : Kind::TrackAttribute;
        auto prefix = "AC" + name;
        if (name.ends_with("Polyphony")) {
            for (auto suffix : {"Min", "Max"})
                for (int i = c.ac_polyphony_min; i <= c.ac_polyphony_max; ++i)
                    add(prefix + suffix + "_" + std::to_string(i), kind, i);
        } else if (name == "BarPitchClass") {
            for (int i = 0; i < 12; ++i)
                add(prefix + "_" + std::to_string(i), kind, i);
        } else if (name == "TrackNoteDensity") {
            for (auto suffix : {"Min", "Max"})
                for (int i = c.ac_note_density_track_min; i < c.ac_note_density_track_max; ++i)
                    add(prefix + suffix + "_" + std::to_string(i), kind, i);
            for (auto suffix : {"Min", "Max"})
                add(prefix + suffix + "_" + std::to_string(c.ac_note_density_track_max) + "+",
                    kind);
        } else if (name == "BarNoteDensity") {
            for (int i = 0; i < c.ac_note_density_bar_max; ++i)
                add(prefix + "_" + std::to_string(i), kind, i);
            add(prefix + "_" + std::to_string(c.ac_note_density_bar_max) + "+", kind);
        } else if (name.ends_with("Duration")) {
            for (auto suffix : names)
                for (int i : {0, 1})
                    add(prefix + suffix + "_" + std::to_string(i), kind, i);
        } else {
            for (int i = 0; i < c.ac_repetition_track_num_bins; ++i) {
                std::ostringstream value;
                value << std::fixed << std::setprecision(2)
                      << double(i) / (c.ac_repetition_track_num_bins - 1);
                add(prefix + "_" + value.str(), kind);
            }
        }
    }
}

Events MusicTokenizer::attribute_events(const Score& score, std::size_t track,
                                        const std::vector<int>& bars, const std::vector<int>&,
                                        const std::map<int, std::vector<int>>& selected) const {
    const auto& notes = score.tracks[track].notes;
    const auto& c = settings;
    Events events;
    if (notes.empty() || selected.empty())
        return events;
    if (bars.empty() || bars.front() > notes.front().time ||
        !std::is_sorted(bars.begin(), bars.end()))
        throw std::invalid_argument("Expected sorted bar starts covering all note onsets");
    std::vector<std::size_t> offsets;
    for (int t : bars)
        offsets.push_back(std::lower_bound(notes.begin(), notes.end(), t,
                                           [](auto& n, int time) { return n.time < time; }) -
                          notes.begin());
    offsets.push_back(notes.size());
    for (const auto& [index, requested] : selected) {
        const auto& name = attributes.at(index);
        const bool local = name.starts_with("Bar");
        auto compute = [&](int bar) {
            const int time = local ? bars.at(bar) : -1;
            const auto first = local ? offsets.at(bar) : 0,
                       last = local ? offsets.at(bar + 1) : notes.size();
            if (first == last && local)
                return;
            auto emit = [&](const std::string& suffix, int value) {
                auto& ids = type_ids.at("AC" + name + suffix);
                events.push_back({ids.at(value), time});
            };
            if (name.ends_with("Polyphony")) {
                int low = c.ac_polyphony_max, high = c.ac_polyphony_min;
                for (auto i = first; i < last;) {
                    auto j = i + 1;
                    while (j < last && notes[i].time == notes[j].time)
                        ++j;
                    low = std::min(low, int(j - i));
                    high = std::max(high, int(j - i));
                    i = j;
                }
                emit("Min", std::max(0, low - c.ac_polyphony_min));
                emit("Max", std::min(high, c.ac_polyphony_max) - c.ac_polyphony_min);
            } else if (name == "BarPitchClass") {
                std::set<int> pitches;
                for (auto i = first; i < last; ++i)
                    pitches.insert(notes[i].pitch % 12);
                for (auto pitch : pitches)
                    emit("", pitch);
            } else if (name == "BarNoteDensity")
                emit("", std::min(int(last - first), c.ac_note_density_bar_max));
            else if (name == "TrackNoteDensity") {
                int low = c.ac_note_density_track_max, high = 0;
                for (std::size_t i = 0; i < bars.size(); ++i) {
                    int count = offsets[i + 1] - offsets[i];
                    low = std::min(low, count);
                    high = std::max(high, count);
                }
                emit("Min", std::max(0, low - c.ac_note_density_track_min));
                emit("Max",
                     std::clamp(high, c.ac_note_density_track_min, c.ac_note_density_track_max) -
                         c.ac_note_density_track_min);
            } else if (name.ends_with("Duration")) {
                for (int d = 0; d < 5; ++d) {
                    bool found = false;
                    for (auto i = first; i < last; ++i)
                        if (std::int64_t(notes[i].duration) * (1 << d) == score.tpq() * 4) {
                            found = true;
                            break;
                        }
                    emit(names[d], found);
                }
            } else {
                // Sparse onset/offset sets avoid allocating a piano roll for long scores.
                std::vector<std::set<std::tuple<int, int, bool>>> roll(bars.size());
                for (auto& n : notes)
                    for (bool off : {false, true}) {
                        int t = off ? n.end() : n.time;
                        auto b = std::upper_bound(bars.begin(), bars.end(), t) - bars.begin() - 1;
                        roll.at(b).emplace(t - bars.at(b), n.pitch, off);
                    }
                double total = 0;
                int comparisons = 0;
                for (std::size_t i = 0; i + 1 < bars.size(); ++i) {
                    if (roll[i].empty())
                        continue;
                    for (auto j = i + 1;
                         j < bars.size() && j < i + c.ac_repetition_track_num_consec_bars; ++j) {
                        auto stop =
                            j + 1 < bars.size() ? bars[j + 1] : score.tracks[track].end() + 1;
                        if (stop - bars[j] != bars[i + 1] - bars[i])
                            continue;
                        int hits = 0;
                        for (auto& event : roll[i])
                            hits += roll[j].contains(event);
                        total += double(hits) / roll[i].size();
                        ++comparisons;
                    }
                }
                if (comparisons)
                    emit("", int(std::round(total / comparisons *
                                            (c.ac_repetition_track_num_bins - 1))));
            }
        };
        if (!local)
            compute(0);
        else
            for (int bar : requested)
                if (bar >= 0 && std::size_t(bar) < bars.size())
                    compute(bar);
    }
    return events;
}
} // namespace miditok
