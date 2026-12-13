#include "timing.h"
#include <atomic>
#include <cmath>
#include <fstream>
#include <future>
#include <nlohmann/json.hpp>

namespace miditok {
namespace fs = std::filesystem;
namespace {
// Inclusive General MIDI ranges in program order, checked against MIDI_INSTRUMENTS.
constexpr std::array<Range, 128> pitch_ranges{{
    {21, 108}, {21, 108}, {21, 108}, {21, 108}, {28, 103}, {28, 103}, {41, 89},  {36, 96},
    {60, 108}, {72, 108}, {60, 84},  {53, 89},  {48, 84},  {65, 96},  {60, 77},  {60, 84},
    {36, 96},  {36, 96},  {36, 96},  {21, 108}, {36, 96},  {53, 89},  {60, 84},  {53, 89},
    {40, 84},  {40, 84},  {40, 86},  {40, 86},  {40, 86},  {40, 86},  {40, 86},  {40, 86},
    {28, 55},  {28, 55},  {28, 55},  {28, 55},  {28, 55},  {28, 55},  {28, 55},  {28, 55},
    {55, 93},  {48, 84},  {36, 72},  {28, 55},  {28, 93},  {28, 93},  {23, 103}, {36, 57},
    {28, 96},  {28, 96},  {36, 96},  {36, 96},  {48, 79},  {48, 79},  {48, 84},  {48, 72},
    {58, 94},  {34, 75},  {29, 55},  {58, 82},  {41, 77},  {36, 96},  {36, 96},  {36, 96},
    {54, 87},  {49, 80},  {42, 75},  {37, 68},  {58, 91},  {52, 81},  {34, 72},  {50, 91},
    {74, 108}, {60, 96},  {60, 96},  {60, 96},  {60, 96},  {55, 84},  {60, 96},  {60, 84},
    {21, 108}, {21, 108}, {36, 96},  {36, 96},  {36, 96},  {36, 96},  {36, 96},  {21, 108},
    {36, 96},  {36, 96},  {36, 96},  {36, 96},  {36, 96},  {36, 96},  {36, 96},  {36, 96},
    {36, 96},  {36, 96},  {36, 96},  {36, 96},  {36, 96},  {36, 96},  {36, 96},  {36, 96},
    {48, 77},  {48, 84},  {50, 79},  {55, 84},  {48, 79},  {36, 77},  {55, 96},  {48, 72},
    {72, 84},  {60, 72},  {52, 76},  {0, 127},  {0, 127},  {0, 127},  {0, 127},  {0, 127},
    {0, 127},  {0, 127},  {0, 127},  {0, 127},  {0, 127},  {0, 127},  {0, 127},  {0, 127},
}};

int duration_ticks(double value, int scale) {
    const auto ticks = std::nearbyint(value * scale);
    if (!std::isfinite(ticks) || ticks < INT32_MIN || ticks > INT32_MAX)
        throw std::invalid_argument("Duration outside the tick range");
    return static_cast<int>(ticks);
}

// Intersect the transpositions allowed by all pitched tracks. An empty track
// contributes no constraint, and drum notes never restrict transposition.
std::vector<AugmentationOffsets> offsets_for(const Score& score,
                                             const AugmentationOptions& options) {
    int low = -127, high = 127;
    if (!options.pitch_offsets.empty()) {
        for (const auto& track : score.tracks) {
            if (track.is_drum || track.notes.empty())
                continue;
            const auto [first, last] = options.restrict_on_program_tessitura
                                           ? pitch_ranges.at(track.program)
                                           : Range{0, 127};
            for (const auto& note : track.notes) {
                low = std::max(low, first - note.pitch);
                high = std::min(high, last - note.pitch);
            }
        }
    }

    // Emit single shifts first, then combine in the order supplied by the caller.
    std::vector<int> pitches, durations;
    const auto& velocities = options.velocity_offsets;
    for (int pitch : options.pitch_offsets)
        if (pitch >= low && pitch <= high)
            pitches.push_back(pitch);
    for (double duration : options.duration_offsets)
        durations.push_back(
            duration_ticks(duration, options.limits.duration_in_ticks ? 1 : score.tpq()));

    std::vector<AugmentationOffsets> result;
    std::set<AugmentationOffsets> seen;
    auto append = [&](AugmentationOffsets offsets) {
        if (offsets != AugmentationOffsets{} && seen.insert(offsets).second)
            result.push_back(offsets);
    };
    for (int pitch : pitches)
        append({pitch, 0, 0});
    for (int velocity : velocities)
        append({0, velocity, 0});
    for (int duration : durations)
        append({0, 0, duration});
    if (options.all_offset_combinations) {
        for (int pitch : pitches) {
            for (int velocity : velocities)
                append({pitch, velocity, 0});
            for (int duration : durations)
                append({pitch, 0, duration});
        }
        for (int velocity : velocities) {
            for (int duration : durations)
                append({0, velocity, duration});
            for (int pitch : pitches)
                for (int duration : durations)
                    append({pitch, velocity, duration});
        }
    }
    return result;
}

// Dataset writers consume one variant at a time instead of retaining a full
// Cartesian product of score copies for each worker.
void for_each_augmentation(const Score& score, const AugmentationOptions& options, auto emit) {
    auto limits = options.limits;
    if (!limits.duration_in_ticks) {
        limits.min_duration = duration_ticks(limits.min_duration, score.tpq());
        limits.duration_in_ticks = true;
    }
    for (const auto& offsets : offsets_for(score, options))
        emit(offsets, augment_score(score, offsets[0], offsets[1], offsets[2], limits));
}
} // namespace

Score augment_score(Score score, int pitch_offset, int velocity_offset, double duration_offset,
                    AugmentationLimits limits) {
    const auto [low, high] = limits.velocity_range;
    if (low < 0 || high > 127 || low > high)
        throw std::invalid_argument("Invalid MIDI velocity range");
    const int scale = limits.duration_in_ticks ? 1 : score.tpq();
    const int change = duration_ticks(duration_offset, scale);
    const int minimum = std::max(1, duration_ticks(limits.min_duration, scale));
    for (auto& track : score.tracks) {
        if (pitch_offset && !track.is_drum)
            track.shift_pitch(pitch_offset);
        for (auto& note : track.notes) {
            if (velocity_offset)
                note.velocity = std::clamp<std::int64_t>(
                    std::int64_t(note.velocity) + velocity_offset, low, high);
            if (change && !track.is_drum) {
                auto duration = std::int64_t(note.duration) + change;
                if (change < 0)
                    duration = std::max<std::int64_t>(duration, minimum);
                note.duration = detail::tick(duration);
            }
        }
    }
    return score;
}

std::vector<std::pair<AugmentationOffsets, Score>>
augment_score_multiple_offsets(const Score& score, const AugmentationOptions& options) {
    std::vector<std::pair<AugmentationOffsets, Score>> result;
    for_each_augmentation(score, options, [&](const auto& offsets, Score variant) {
        result.emplace_back(offsets, std::move(variant));
    });
    return result;
}

std::size_t augment_dataset(const fs::path& data_path, const AugmentationOptions& options,
                            const AugmentationDatasetOptions& files) {
    const auto root = fs::weakly_canonical(data_path);
    const auto output =
        files.out_path.empty() ? root : fs::weakly_canonical(fs::absolute(files.out_path));
    // Snapshot input paths before writing, excluding a nested output directory.
    std::vector<fs::path> paths;
    for (fs::recursive_directory_iterator it(root), end; it != end; ++it) {
        const auto& path = it->path();
        if (path == output)
            it.disable_recursion_pending();
        const auto ext = path.extension();
        if (it->is_regular_file() &&
            (ext == ".mid" || ext == ".midi" || ext == ".MID" || ext == ".MIDI" ||
             (files.read_abc && files.write_abc && (ext == ".abc" || ext == ".ABC"))))
            paths.push_back(path);
    }
    if (paths.empty())
        return 0;
    // Reserve original names before workers start writing, even when copying
    // originals to a separate directory (e.g. song.mid and song#p1.mid).
    std::set<fs::path> originals;
    if (output == root || files.copy_original_in_new_location)
        for (const auto& path : paths)
            originals.insert(output / path.lexically_relative(root));
    fs::create_directories(output);
    std::atomic_size_t next = 0, variants = 0, tracks = 0;
    auto worker = [&] {
        for (auto index = next++; index < paths.size(); index = next++) {
            const auto& path = paths[index];
            const bool abc = path.extension() == ".abc" || path.extension() == ".ABC";
            Score score;
            try {
                score = abc ? files.read_abc(path) : Score::read_midi(path);
            } catch (const symusic::ParseError&) {
                continue;
            }
            const auto original = output / path.lexically_relative(root);
            fs::create_directories(original.parent_path());
            if (files.copy_original_in_new_location && output != root)
                fs::copy_file(path, original, fs::copy_options::overwrite_existing);
            if (score.tracks.empty())
                continue;
            for_each_augmentation(score, options, [&](const auto& offsets, const Score& variant) {
                std::string suffix;
                for (std::size_t i = 0; i < offsets.size(); ++i)
                    if (offsets[i]) {
                        suffix += suffix.empty() ? '#' : '_';
                        suffix += "pvd"[i];
                        suffix += std::to_string(offsets[i]);
                    }
                auto target = original.parent_path() / original.stem();
                target += suffix;
                target += original.extension();
                if (originals.contains(target))
                    return;
                if (abc)
                    files.write_abc(variant, target);
                else
                    variant.write_midi(target);
                ++variants;
                tracks += variant.tracks.size();
            });
        }
    };
    // Process a file on only one worker. Propagate write errors to the caller.
    std::vector<std::future<void>> workers;
    for (int i = 1; i < files.parallel_workers_size && std::size_t(i) < paths.size(); ++i)
        workers.push_back(std::async(std::launch::async, worker));
    worker();
    for (auto& task : workers)
        task.get();

    if (files.save_data_aug_report) {
        const nlohmann::json report{{"pitch_offsets", options.pitch_offsets},
                                    {"velocity_offsets", options.velocity_offsets},
                                    {"duration_offsets", options.duration_offsets},
                                    {"all_offset_combinations", options.all_offset_combinations},
                                    {"velocity_range", options.limits.velocity_range},
                                    {"min_duration", options.limits.min_duration},
                                    {"num_tracks_augmented", tracks.load()},
                                    {"num_files_before", paths.size()},
                                    {"num_files_after", paths.size() + variants.load()}};
        std::ofstream out;
        out.exceptions(std::ios::badbit | std::ios::failbit);
        out.open(output / "data_augmentation_report.txt");
        out << report.dump(2);
    }
    return paths.size();
}
} // namespace miditok
