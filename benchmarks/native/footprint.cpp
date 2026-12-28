#include <cstdio>
#include <string_view>
#include <miditok/miditok.h>

/// Stop after one workload so the OS reports an independent process peak.
int main(int argc, char** argv) {
    const std::string_view stage = argc > 1 ? argv[1] : "";
    if (argc == 2 && stage == "startup")
        return 0;

    const miditok::REMI tokenizer({.use_programs = true});
    if (argc == 2 && stage == "init") {
        std::printf("%zu tokens in vocabulary\n", tokenizer.vocab_size());
        return 0;
    }
    const bool ids_only = stage == "ids" || stage == "ids-decode";
    if (argc != 3 || !(stage == "read" || ids_only || stage == "full" || stage == "full-decode")) {
        std::fputs("Usage: bench_footprint startup|init\n"
                   "       bench_footprint read|ids|full|ids-decode|full-decode file.mid\n", stderr);
        return 1;
    }

    const auto score = miditok::Score::read_midi(argv[2]);
    std::printf("%zu input notes\n", score.note_count());
    if (stage == "read")
        return 0;

    const auto streams = ids_only ? tokenizer.encode_ids(score) : tokenizer.encode(score);
    std::printf("%zu IDs\n", streams.at(0).ids.size());
    if (stage.ends_with("-decode"))
        std::printf("%zu decoded notes\n", tokenizer.decode(streams).note_count());
}
