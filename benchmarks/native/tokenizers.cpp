#include <algorithm>
#include <array>
#include <chrono>
#include <iostream>
#include <memory>
#include <string_view>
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

/// Match the Python configuration for each representation.
std::unique_ptr<miditok::MusicTokenizer> make_tokenizer(std::string_view kind) {
    using namespace miditok;
    TokenizerConfig config;
    config.use_programs = true;
    config.use_tempos = kind != "Structured" && kind != "PerTok";
    const bool expressive = kind == "REMI" || kind == "TSD" || kind == "MIDILike";
    config.use_chords = config.use_rests = config.use_sustain_pedals = config.use_pitch_bends =
        expressive;
    if (kind == "REMI")
        return std::make_unique<REMI>(config);
    if (kind == "TSD")
        return std::make_unique<TSD>(config);
    if (kind == "MIDILike")
        return std::make_unique<MIDILike>(config);
    if (kind == "Structured")
        return std::make_unique<Structured>(config);
    if (kind == "BEAT")
        return std::make_unique<BEAT>(config);
    if (kind == "MMM")
        return std::make_unique<MMM>(config, MMM::Options{.base_tokenizer = MMM::Base::TSD});
    if (kind == "PerTok")
        return std::make_unique<PerTok>(config, PerTok::Options{.ticks_per_quarter = 320,
                                                                .use_microtiming = true,
                                                                .max_microtiming_shift = 0.125,
                                                                .num_microtiming_bins = 30});
    if (kind == "CPWord")
        return std::make_unique<CPWord>(config);
    if (kind == "Octuple")
        return std::make_unique<Octuple>(config, Octuple::Options{.max_bar_embedding = 2048});
    if (kind == "MuMIDI")
        return std::make_unique<MuMIDI>(config, MuMIDI::Options{.max_bar_embedding = 2048});
    throw std::invalid_argument("Unknown tokenizer");
}

int main(int argc, char** argv) {
    if (argc != 3)
        throw std::invalid_argument("Expected tokenizer and MIDI path");
    const auto tokenizer = make_tokenizer(argv[1]);
    const std::filesystem::path path(argv[2]);
    const auto score = miditok::Score::read_midi(path);
    const auto streams = tokenizer->encode(score);
    {
        const auto fast = tokenizer->encode_ids(score);
        if (streams.size() != 1 || fast.size() != 1 || streams[0].ids != fast[0].ids ||
            streams[0].width != fast[0].width || streams[0].row_offsets != fast[0].row_offsets)
            throw std::runtime_error("ID mismatch between encoding paths");
    }

    const double parse = median_ms([&] { return miditok::Score::read_midi(path); });
    const double arrow = median_ms([&] {
        auto batch = symusic::to_arrow(score);
        return symusic::score_from_arrow<symusic::Tick>(batch.schema.value, batch.array.value);
    });
    const double preprocess = median_ms([&] { return tokenizer->preprocess_score(score); });
    const double encode = median_ms([&] { return tokenizer->encode(score); });
    const double ids = median_ms([&] { return tokenizer->encode_ids(score); });
    const double decode = median_ms([&] { return tokenizer->decode(streams); });
    rusage usage{};
    getrusage(RUSAGE_SELF, &usage);
    std::cout << parse << ' ' << arrow << ' ' << preprocess << ' ' << encode << ' ' << ids << ' '
              << decode << ' ' << usage.ru_maxrss << ' ' << tokenizer->decode(streams).note_count()
              << '\n';
    const auto& stream = streams.front();
    if (stream.width == 1) {
        for (auto id : stream.ids)
            std::cout << id << ' ';
    } else {
        for (std::size_t i = 0; i < stream.size(); ++i) {
            for (auto id : stream.row(i))
                std::cout << id << ' ';
            std::cout << '\n';
        }
    }
}
