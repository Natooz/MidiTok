#include "dataset.h"
#include "timing.h"
#include <cmath>
#include <fstream>
#include <nlohmann/json.hpp>

namespace miditok {
namespace fs = std::filesystem;
namespace {
Score clip_chunk(const Score& score, int start, int end) {
    auto chunk = score.clip(start, end);
    chunk.shift_time(-start);
    return chunk;
}
} // namespace

std::vector<Score> split_score_per_ticks(const Score& score, const std::vector<int>& ticks) {
    const int end = detail::tick(std::int64_t(score.end()) + 1);
    std::vector<Score> chunks;
    int start = 0;
    for (int stop : ticks) {
        if (stop <= start || stop > end)
            throw std::invalid_argument("Split ticks must increase within the score");
        chunks.push_back(clip_chunk(score, start, stop));
        start = stop;
    }
    if (start < end)
        chunks.push_back(clip_chunk(score, start, end));
    return chunks;
}

std::vector<Score> split_score_per_note_density(const Score& score, int maximum, double average,
                                                int overlap, std::optional<int> min_seq_len) {
    const int minimum = min_seq_len.value_or(maximum / 4);
    if (maximum < 1 || minimum < 0 || minimum > maximum || overlap < 0 || !std::isfinite(average) ||
        average <= 0)
        throw std::invalid_argument("Invalid sequence length, overlap or tokens per note");
    const auto bars = MusicTokenizer::split_ticks(score).first;
    const auto counts = get_num_notes_per_bar(score, false);
    std::vector<Score> chunks;
    std::size_t start = 0;
    double length = 0;
    for (std::size_t bar = 0; bar < bars.size(); ++bar) {
        const double cost = average * counts[bar][0];
        length += cost;
        if (length <= maximum)
            continue;
        // Without overlap choose the closest boundary. Always consume at least
        // one bar, even when a single bar exceeds the target.
        const bool cut_before = bar > start && !overlap && length - maximum > cost / 2;
        const auto stop = cut_before ? bar : bar + 1;
        if (stop == bars.size())
            break;
        chunks.push_back(clip_chunk(score, bars[start], bars[stop]));
        start = stop - std::min<std::size_t>(overlap, stop - start - 1);
        length = 0;
        for (auto i = start; i <= bar; ++i)
            length += average * counts[i][0];
    }
    if (length >= minimum && length > 0)
        chunks.push_back(
            clip_chunk(score, bars[start], detail::tick(std::int64_t(score.end()) + 1)));
    return chunks;
}

std::vector<Range> subsequence_ranges(std::size_t length, int minimum, int maximum) {
    if (minimum < 0 || maximum < 1 || maximum < minimum)
        throw std::invalid_argument("Expected 0 <= min_seq_len <= max_seq_len and max_seq_len > 0");
    std::vector<Range> ranges;
    for (std::size_t i = 0; i < length && length - i >= std::size_t(minimum); i += maximum)
        ranges.emplace_back(detail::tick(i), detail::tick(std::min(length, i + maximum)));
    return ranges;
}

std::vector<TokSequence> split_seq_in_subsequences(const TokSequence& seq, int minimum,
                                                   int maximum) {
    std::vector<TokSequence> chunks;
    for (auto [start, end] : subsequence_ranges(seq.size(), minimum, maximum)) {
        auto& chunk = chunks.emplace_back();
        chunk.width = seq.width;
        chunk.are_ids_encoded = seq.are_ids_encoded;
        if (seq.width) {
            chunk.ids.assign(seq.ids.begin() + start * seq.width,
                             seq.ids.begin() + end * seq.width);
        } else {
            chunk.row_offsets.push_back(0);
            for (int i = start; i < end; ++i) {
                const auto row = seq.row(i);
                chunk.ids.insert(chunk.ids.end(), row.begin(), row.end());
                chunk.row_offsets.push_back(chunk.ids.size());
            }
        }
    }
    return chunks;
}

double get_average_num_tokens_per_note(const MusicTokenizer& tokenizer,
                                       const std::vector<fs::path>& files, ABCReader read_abc) {
    double sum = 0;
    std::size_t samples = 0;
    for (const auto& file : files) {
        auto score = detail::read_music(file, read_abc);
        if (!score)
            continue;
        *score = tokenizer.preprocess_score(*score);
        if (!score->note_count())
            continue;
        const auto streams = tokenizer.encode_ids(*score, true, true);
        for (std::size_t i = 0; i < streams.size(); ++i) {
            const auto notes = tokenizer.one_token_stream() ? score->note_count()
                                                            : score->tracks.at(i).notes.size();
            if (notes) {
                sum += double(streams[i].size()) / notes;
                ++samples;
            }
        }
    }
    if (!samples)
        throw std::invalid_argument("No notes in the supplied music files");
    return sum / samples;
}

std::vector<fs::path> split_files_for_training(std::vector<fs::path> files,
                                               const MusicTokenizer& tokenizer,
                                               const fs::path& save_dir, int maximum,
                                               const TrainingSplitOptions& options) {
    if (files.empty())
        throw std::invalid_argument("No music file provided to split for training");
    const auto root = detail::common_root(files);
    fs::create_directories(save_dir);
    // Store the exact ordered output list. A directory can also contain unrelated
    // scores or leftovers from a previous split with different settings.
    const auto manifest = save_dir / ".miditok-splits";
    nlohmann::json key;
    if (!options.preprocessing_method) {
        key = {std::hash<std::string>{}(tokenizer.to_json()), maximum, options.num_overlap_bars,
               options.min_seq_len.value_or(maximum / 4),
               options.average_num_tokens_per_note.value_or(0)};
        for (const auto& path : files)
            key.push_back({path, fs::last_write_time(path).time_since_epoch().count()});
        if (std::ifstream in(manifest); in) {
            const auto saved = nlohmann::json::parse(in, nullptr, false);
            if (saved.contains("key") && saved.at("key") == key) {
                auto paths = saved.at("paths").get<std::vector<fs::path>>();
                if (std::all_of(paths.begin(), paths.end(),
                                [](const auto& p) { return fs::is_regular_file(p); }))
                    return paths;
            }
        }
    }
    auto average = options.average_num_tokens_per_note;
    if (!average) {
        const auto count = std::min<std::size_t>(files.size(), 200);
        average = get_average_num_tokens_per_note(tokenizer, {files.begin(), files.begin() + count},
                                                  options.read_abc);
    }
    fs::remove(manifest);
    std::vector<std::vector<fs::path>> outputs(files.size());
    detail::for_each_file(files.size(), options.parallel_workers_size, [&](std::size_t index) {
        const auto& file = files[index];
        auto score = detail::read_music(file, options.read_abc);
        if (!score)
            return;
        // Filter meters at the input resolution before applying the user's callback.
        auto& meters = score->time_signatures;
        const auto& supported = tokenizer.meters();
        std::erase_if(meters, [&](const auto& meter) {
            return !tokenizer.config().use_time_signatures ||
                   std::find(supported.begin(), supported.end(),
                             Range{meter.numerator, meter.denominator}) == supported.end();
        });
        if (meters.empty() || meters.front().time != 0)
            meters.emplace(meters.begin(), 0, 4, 4);
        if (options.preprocessing_method)
            *score = options.preprocessing_method(std::move(*score));

        auto path = save_dir / file.lexically_relative(root);
        fs::create_directories(path.parent_path());
        const bool abc = detail::lower_ascii(path.extension()) == ".abc";
        const bool separate = !tokenizer.one_token_stream() && score->tracks.size() > 1;
        std::vector<Score> scores;
        if (separate)
            scores = split_score_per_tracks(*score);
        else
            scores.push_back(std::move(*score));
        for (std::size_t t = 0; t < scores.size(); ++t) {
            auto chunks = split_score_per_note_density(
                scores[t], maximum, *average, options.num_overlap_bars, options.min_seq_len);
            std::erase_if(chunks, [](const auto& part) { return !part.note_count(); });
            for (std::size_t i = 0; i < chunks.size(); ++i) {
                auto& chunk = chunks[i];
                chunk.markers.emplace(chunk.markers.begin(), 0,
                                      "miditok: chunk " + std::to_string(i) + "/" +
                                          std::to_string(chunks.size() - 1));
                auto target = abc ? path : path.parent_path() / path.stem();
                if (separate)
                    target += "_t" + std::to_string(t);
                target += "_" + std::to_string(i);
                target += abc ? fs::path(".mid") : path.extension();
                chunk.write_midi(target);
                outputs[index].push_back(target);
            }
        }
    });
    std::vector<fs::path> paths;
    for (const auto& group : outputs)
        paths.insert(paths.end(), group.begin(), group.end());
    if (!options.preprocessing_method) {
        std::ofstream out(manifest);
        out << nlohmann::json{{"key", key}, {"paths", paths}};
    }
    return paths;
}
} // namespace miditok
