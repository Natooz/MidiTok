#include "dataset.h"
#include "instruments.h"
#include "timing.h"
#include <iterator>
#include <tuple>

namespace miditok {
using namespace detail;

Programs get_score_programs(const Score& score) {
    Programs programs;
    programs.reserve(score.tracks.size());
    for (const auto& track : score.tracks)
        programs.emplace_back(track.program, track.is_drum);
    return programs;
}

bool is_track_empty(const Track& track, bool check_controls, bool check_pedals,
                    bool check_pitch_bend) {
    return track.notes.empty() && (!check_controls || track.controls.empty()) &&
           (!check_pitch_bend || track.pitch_bends.empty()) &&
           (!check_pedals || track.pedals().empty());
}

void remove_duplicated_notes(Track &track, bool consider_duration) {
    auto &notes = track.notes;
    notes.erase(std::unique(notes.begin(), notes.end(),
                            [=](const auto &a, const auto &b) {
                                return a.time == b.time && a.pitch == b.pitch &&
                                       (!consider_duration || a.duration == b.duration);
                            }),
                notes.end());
}

void fix_offsets_overlapping_notes(Track &track) {
    std::array<int, 128> next;
    next.fill(INT32_MAX);
    for (auto it = track.notes.rbegin(); it != track.notes.rend(); ++it) {
        auto &onset = next.at(it->pitch);
        if (it->end() > onset)
            it->duration = onset - it->time;
        onset = it->time;
    }
}

void merge_tracks(Score &score, bool effects, bool by_program) {
    std::map<int, std::size_t> first;
    std::set<std::size_t> merged;
    std::vector<Track> tracks;
    for (auto &source : score.tracks) {
        int program = by_program ? (source.is_drum ? -1 : source.program) : 0;
        auto [it, inserted] = first.try_emplace(program, tracks.size());
        if (inserted) {
            tracks.push_back(std::move(source));
            continue;
        }
        merged.insert(it->second);
        auto &target = tracks[it->second];
        target.name += " / " + source.name;
        target.notes.insert(target.notes.end(), source.notes.begin(), source.notes.end());
        if (effects) {
            target.controls.insert(target.controls.end(), source.controls.begin(),
                                   source.controls.end());
            target.pitch_bends.insert(target.pitch_bends.end(), source.pitch_bends.begin(),
                                      source.pitch_bends.end());
        }
    }
    for (auto index : merged) {
        auto &track = tracks[index];
        std::stable_sort(track.notes.begin(), track.notes.end(), [](auto &a, auto &b) {
            return std::tie(a.time, a.duration, a.pitch, a.velocity) <
                   std::tie(b.time, b.duration, b.pitch, b.velocity);
        });
        if (effects) {
            sort_time(track.controls);
            sort_time(track.pitch_bends);
        }
    }
    score.tracks = std::move(tracks);
}

void merge_tracks_per_class(Score& score, const std::optional<std::vector<int>>& classes,
                            const std::map<int, int>& programs, const std::map<int, int>& limits,
                            const std::optional<std::vector<int>>& valid, bool filter_pitches) {
    auto& tracks = score.tracks;
    auto program = [](const Track& t) { return t.is_drum ? -1 : int(t.program); };
    if (valid)
        std::erase_if(tracks, [&](const Track& t) {
            return std::find(valid->begin(), valid->end(), program(t)) == valid->end();
        });

    if (classes) {
        // Sorting by program makes each requested family a contiguous range.
        std::stable_sort(tracks.begin(), tracks.end(), [&](const Track& a, const Track& b) {
            return program(a) < program(b);
        });
        for (int family : std::set<int>(classes->begin(), classes->end())) {
            if (family < 0 || family > 16)
                throw std::invalid_argument("Invalid instrument class");
            const int low = family == 16 ? -1 : family * 8;
            const int high = family == 16 ? -1 : low + 7;
            const int target = programs.contains(family) ? programs.at(family) : low;
            if (target < low || target > high)
                throw std::invalid_argument("Program " + std::to_string(target) +
                                            " is outside class " + std::to_string(family));
            auto belongs = [&](const Track& t) {
                return low <= program(t) && program(t) <= high;
            };
            auto first = std::find_if(tracks.begin(), tracks.end(), belongs);
            if (first == tracks.end())
                continue;
            auto end = std::find_if_not(first, tracks.end(), belongs);
            auto keep = end;
            if (limits.contains(family) && limits.at(family) < end - first) {
                const int limit = limits.at(family);
                if (limit < 1)
                    throw std::invalid_argument("Track limits must be positive");
                std::stable_sort(first, end, [](const Track& a, const Track& b) {
                    return a.notes.size() > b.notes.size();
                });
                keep = first + limit;
            }
            Score group(score.tpq());
            group.tracks.assign(std::make_move_iterator(first), std::make_move_iterator(keep));
            merge_tracks(group);
            *first = std::move(group.tracks.front());
            if (!first->is_drum)
                first->program = static_cast<decltype(first->program)>(target);
            tracks.erase(first + 1, end);
        }
    }
    if (filter_pitches) {
        for (auto& track : tracks) {
            const auto [low, high] = track.is_drum ? Range{27, 88} : pitch_ranges.at(track.program);
            std::erase_if(track.notes, [&](const auto& note) {
                return note.pitch < low || note.pitch > high;
            });
        }
    }
}

std::vector<std::filesystem::path> filter_dataset(
    const std::vector<std::filesystem::path>& files,
    const std::function<bool(const Score&, const std::filesystem::path&)>& valid_fn,
    bool delete_invalid_files, ABCReader read_abc) {
    std::vector<std::filesystem::path> valid;
    for (const auto& path : files) {
        if (!std::filesystem::is_regular_file(path))
            continue;
        auto score = read_music(path, read_abc);
        if (score && (!valid_fn || valid_fn(*score, path)))
            valid.push_back(path);
        else if (delete_invalid_files)
            std::filesystem::remove(path);
    }
    return valid;
}

int compute_ticks_per_beat(int denominator, int division) {
    if (denominator <= 0 || division <= 0)
        throw std::invalid_argument("Expected a positive denominator and time division");
    return tick(std::int64_t(division) * 4 / denominator);
}

int compute_ticks_per_bar(const Meter& time_sig, int time_division) {
    return tick(std::int64_t(compute_ticks_per_beat(time_sig.denominator, time_division)) *
                time_sig.numerator);
}

std::vector<Range> get_score_ticks_per_beat(const Score &score) {
    std::vector<Range> sections;
    int ticks = beat(score, 0);
    for (const auto &meter : score.time_signatures) {
        int updated = beat(score, meter.time);
        if (ticks != updated) {
            sections.emplace_back(meter.time, ticks);
            ticks = updated;
        }
    }
    sections.emplace_back(tick(std::int64_t(score.end()) + 1), ticks);
    return sections;
}

Range num_bar_pos(const std::vector<TokenId> &ids, TokenId bar,
                  const std::set<TokenId> &positions) {
    int bars = 0, position = -1;
    for (auto id : ids) {
        if (id == bar) {
            ++bars;
            position = -1;
        } else if (positions.contains(id))
            ++position;
    }
    return {bars, position};
}

std::vector<std::vector<int>> get_num_notes_per_bar(const Score &score, bool tracks_indep) {
    const auto bars = MusicTokenizer::split_ticks(score).first;
    std::vector counts(bars.size(), std::vector<int>(tracks_indep ? score.tracks.size() : 1));
    for (std::size_t i = 0; i < score.tracks.size(); ++i) {
        for (const auto &note : score.tracks[i].notes) {
            auto end = std::upper_bound(bars.begin(), bars.end(), note.time);
            if (end != bars.begin())
                ++counts[end - bars.begin() - 1][tracks_indep ? i : 0];
        }
    }
    return counts;
}

std::vector<Score> split_score_per_beats(const Score &score, int max_beats, int min_beats) {
    if (min_beats < 1 || max_beats < min_beats)
        throw std::invalid_argument("Expected 1 <= min_beats <= max_beats");
    const auto beats = MusicTokenizer::split_ticks(score).second;
    std::vector<Score> chunks;
    for (std::size_t i = 0; i + min_beats <= beats.size(); i += max_beats) {
        int end = i + max_beats < beats.size() ? beats[i + max_beats]
                                               : tick(std::int64_t(score.end()) + 1);
        auto &chunk = chunks.emplace_back(score.clip(beats[i], end));
        chunk.shift_time(-beats[i]);
    }
    return chunks;
}

std::vector<Score> split_score_per_tracks(const Score &score) {
    Score globals(score.tpq());
    globals.tempos = score.tempos;
    globals.time_signatures = score.time_signatures;
    globals.key_signatures = score.key_signatures;
    globals.markers = score.markers;
    std::vector<Score> result(score.tracks.size(), globals);
    for (std::size_t i = 0; i < result.size(); ++i)
        result[i].tracks.push_back(score.tracks[i]);
    return result;
}

Score merge_scores(std::vector<Score> scores, const std::optional<std::vector<int>> &offsets) {
    if (scores.empty() || (offsets && offsets->size() + 1 < scores.size()))
        throw std::invalid_argument("Expected scores and a start tick for each following chunk");
    Score result = std::move(scores.front());
    auto append = [](auto &dest, const auto &src) {
        dest.insert(dest.end(), src.begin(), src.end());
    };
    for (std::size_t i = 1; i < scores.size(); ++i) {
        auto &part = scores[i];
        if (part.tpq() != result.tpq())
            throw std::invalid_argument("Scores must share the same ticks per quarter");
        if (offsets)
            part.shift_time((*offsets)[i - 1]);
        append(result.tempos, part.tempos);
        append(result.time_signatures, part.time_signatures);
        append(result.key_signatures, part.key_signatures);
        append(result.markers, part.markers);
        if (!offsets) {
            append(result.tracks, part.tracks);
            continue;
        }
        if (part.tracks.size() != result.tracks.size())
            throw std::invalid_argument("Chunks must have matching track counts");
        for (std::size_t t = 0; t < part.tracks.size(); ++t) {
            auto &target = result.tracks[t];
            auto &track = part.tracks[t];
            append(target.notes, track.notes);
            append(target.controls, track.controls);
            append(target.pitch_bends, track.pitch_bends);
            append(target.lyrics, track.lyrics);
        }
    }
    return result;
}
} // namespace miditok
