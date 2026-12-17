#include <fstream>
#include <iostream>
#include <limits>
#include <miditok/miditok.h>
#include <stdexcept>

/// Exercise the installed ABC API, including path dispatch and converter
/// failures.
int main(int argc, char** argv) {
    namespace fs = std::filesystem;
    // A copy of this executable stands in for an incompatible converter.
    if (argc > 1 && std::string_view(argv[1]) == "@memfs/input.abc") {
        std::cin.ignore(std::numeric_limits<std::streamsize>::max());
        std::cout << "invalid frame";
        return 0;
    }
    if (argc > 1) {
        const std::string reason = argv[1];
        const fs::path file = reason == "failed to start" ? "missing.abc" : "bad-frame.abc";
        if (reason == "invalid response") {
            fs::create_directories("bad-tools");
            auto tool = fs::path("bad-tools/abc2midi");
            tool.replace_extension(fs::path(argv[0]).extension());
            fs::copy_file(argv[0], tool, fs::copy_options::overwrite_existing);
        }
        std::ofstream(file) << "X:1\nK:C\nC|\n";
        try {
            miditok::abc::read(file);
        } catch (const std::runtime_error& error) {
            return std::string(error.what()).find(reason) == std::string::npos;
        }
        throw std::runtime_error("Converter failure went undetected");
    }
    const fs::path source = "four notes.ABC";
    std::ofstream(source, std::ios::binary) << "X:1\r\nM:4/4\r\nL:1/4\r\nK:C\r\nC D E F|\r\n";
    auto score = miditok::abc::read(source);
    if (score.note_count() != 4 || score.tracks.at(0).notes.at(1).pitch != 62)
        throw std::runtime_error("ABC note conversion");
    miditok::REMI tokenizer;
    if (tokenizer.encode(source).at(0).ids != tokenizer.encode_ids(score).at(0).ids ||
        tokenizer.encode_ids(source).at(0).ids != tokenizer.encode(score).at(0).ids)
        throw std::runtime_error("ABC path encoding");
#ifdef TEST_MODELS
    tokenizer.train(tokenizer.vocab().size() + 8, "BPE", std::vector<fs::path>{source});
    if (tokenizer.encode(source).at(0).ids != tokenizer.encode_ids(score).at(0).ids)
        throw std::runtime_error("ABC file training");
#endif
    miditok::abc::write(score, "converted.abc");
    if (miditok::abc::read("converted.abc").note_count() != score.note_count())
        throw std::runtime_error("ABC export");
    std::ofstream("empty.abc") << "no tunes";
    const auto valid = miditok::filter_dataset({source, "empty.abc"});
    if (valid != std::vector<fs::path>{source})
        throw std::runtime_error("Malformed ABC file was not filtered");
    try {
        miditok::abc::read("empty.abc");
    } catch (const symusic::ParseError&) {
        return 0;
    }
    throw std::runtime_error("Malformed ABC input was accepted");
}
