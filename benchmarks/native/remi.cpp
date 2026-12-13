#include <algorithm>
#include <chrono>
#include <iostream>
#include <miditok/miditok.h>
#include <symusic/arrow.h>
#include <sys/resource.h>

/// Include destruction of each result, matching the Python benchmark.
double median_ms(auto operation) {
    using Clock = std::chrono::steady_clock;
    auto start = Clock::now();
    do {
        operation();
    } while (Clock::now() - start < std::chrono::milliseconds(25));
    std::array<double, 9> timings;
    for (auto& sample : timings) {
        start = Clock::now();
        operation();
        sample = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
    }
    std::sort(timings.begin(), timings.end());
    return timings[timings.size() / 2];
}

int main(int argc, char** argv) {
    if (argc != 2)
        throw std::invalid_argument("Expected one MIDI path");
    const std::filesystem::path path(argv[1]);
    miditok::TokenizerConfig config;
    config.use_programs = config.use_tempos = config.use_chords = config.use_rests = true;
    config.use_sustain_pedals = config.use_pitch_bends = true;
    const miditok::REMI tokenizer(config);
    const auto score = miditok::Score::read_midi(path);
    const auto streams = tokenizer.encode(score);
    const auto fast = tokenizer.encode_ids(score);
    if (streams.size() != 1 || fast.size() != 1 || streams[0].ids != fast[0].ids)
        throw std::runtime_error("ID mismatch between encoding paths");

    const double parse = median_ms([&] { return miditok::Score::read_midi(path); });
    const double arrow = median_ms([&] {
        auto batch = symusic::to_arrow(score);
        return symusic::score_from_arrow<symusic::Tick>(batch.schema.value, batch.array.value);
    });
    const double preprocess = median_ms([&] { return tokenizer.preprocess_score(score); });
    const double encode = median_ms([&] { return tokenizer.encode(score); });
    const double ids = median_ms([&] { return tokenizer.encode_ids(score); });
    const double decode = median_ms([&] { return tokenizer.decode(streams); });
    rusage usage{};
    getrusage(RUSAGE_SELF, &usage);
    std::cout << parse << ' ' << arrow << ' ' << preprocess << ' ' << encode << ' ' << ids << ' '
              << decode << ' ' << usage.ru_maxrss << ' ' << tokenizer.decode(streams).note_count()
              << '\n';
    for (auto id : streams[0].ids)
        std::cout << id << ' ';
}
