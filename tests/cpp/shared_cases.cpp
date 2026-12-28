#include <miditok/miditok.h>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <fstream>
#include <iostream>

using namespace miditok;
using Json = nlohmann::ordered_json;
using Path = std::filesystem::path;

/// Build a tick score from the same event tuples as the Python parity tests.
Score read_score(const Json& data) {
    Score score(data.at("tpq").get<int>());
    for (auto [time, mspq] : data.at("tempos").get<std::vector<std::array<int, 2>>>())
        score.tempos.push_back(symusic::Tempo<symusic::Tick>::from_mspq(time, mspq));
    for (auto [time, num, den] : data.at("meters").get<std::vector<std::array<int, 3>>>())
        score.time_signatures.emplace_back(time, num, den);
    for (auto [time, fifths, minor] : data.at("keys").get<std::vector<std::array<int, 3>>>())
        score.key_signatures.emplace_back(time, fifths, bool(minor));
    for (const auto& source : data.at("tracks")) {
        auto& track =
            score.tracks.emplace_back(source.value("name", ""), source.at("program").get<int>(),
                                      source.at("is_drum").get<bool>());
        for (auto [time, duration, pitch, velocity] :
             source.at("notes").get<std::vector<std::array<int, 4>>>())
            track.notes.emplace_back(time, duration, pitch, velocity);
        for (auto [time, number, value] :
             source.at("controls").get<std::vector<std::array<int, 3>>>())
            track.controls.emplace_back(time, number, value);
        for (auto [time, value] : source.at("bends").get<std::vector<std::array<int, 2>>>())
            track.pitch_bends.emplace_back(time, value);
    }
    return score;
}

/// Compare ordered event lists and report the first differing or missing event.
void check_score(const Score& actual, const Score& expected) {
    auto compare = [](const std::string& path, const auto& a, const auto& b) {
        auto [left, right] = std::mismatch(a.begin(), a.end(), b.begin(), b.end());
        if (left != a.end() || right != b.end())
            throw std::runtime_error(path + "/" + std::to_string(left - a.begin()));
    };
    if (actual.tpq() != expected.tpq() || actual.tracks.size() != expected.tracks.size())
        throw std::runtime_error("Decoded ticks per quarter or track count");
    compare("tempos", actual.tempos, expected.tempos);
    compare("meters", actual.time_signatures, expected.time_signatures);
    compare("keys", actual.key_signatures, expected.key_signatures);
    for (std::size_t i = 0; i < actual.tracks.size(); ++i) {
        const auto& a = actual.tracks[i];
        const auto& b = expected.tracks[i];
        const auto path = "tracks/" + std::to_string(i);
        if (a.name != b.name || a.program != b.program || a.is_drum != b.is_drum)
            throw std::runtime_error(path + " instrument");
        compare(path + "/notes", a.notes, b.notes);
        compare(path + "/controls", a.controls, b.controls);
        compare(path + "/bends", a.pitch_bends, b.pitch_bends);
    }
}

/// Pack scalar, fixed-width or ragged fixture steps exactly as supplied.
TokSequence read_stream(const Json& steps, std::size_t width, bool learned = false) {
    TokSequence stream{.are_ids_encoded = learned, .width = width};
    if (!width)
        stream.row_offsets.push_back(0);
    for (const auto& step : steps) {
        // JSON iteration yields one ID for a scalar and every field for a row.
        for (const auto& id : step)
            stream.ids.push_back(id.get<TokenId>());
        if (!width)
            stream.row_offsets.push_back(stream.ids.size());
    }
    return stream;
}

/// Check both encoders against explicit steps and decode the fixture IDs independently.
void check_streams(const MusicTokenizer& tokenizer, const Score& score, const Json& ids,
                   const Score& decoded, bool learned) {
    const auto full = tokenizer.encode(score, learned);
    const auto fast = tokenizer.encode_ids(score, learned);
    if (full.size() != ids.size() || fast.size() != ids.size())
        throw std::runtime_error("Stream count");
    std::vector<TokSequence> reference;
    for (std::size_t i = 0; i < ids.size(); ++i) {
        const auto path = "stream/" + std::to_string(i);
        const auto& steps = ids.at(i);
        const auto& stream =
            reference.emplace_back(read_stream(steps, tokenizer.row_width(), learned));
        if (full[i].are_ids_encoded != learned || fast[i].are_ids_encoded != learned)
            throw std::runtime_error(path + " model flag");
        for (std::size_t j = 0; j < steps.size(); ++j) {
            const auto& row = steps.at(j);
            const auto expected = stream.row(j);
            auto check_step = [&](const TokSequence& output, const char* method) {
                if (j >= output.size() || !std::ranges::equal(output.row(j), expected))
                    throw std::runtime_error(method + path + "/step/" + std::to_string(j) +
                                             " expected " + row.dump());
            };
            check_step(full[i], "encode ");
            check_step(fast[i], "encode_ids ");
        }
        if (full[i].size() != steps.size() || fast[i].size() != steps.size())
            throw std::runtime_error(path + " extra step/" + std::to_string(steps.size()));
        if (tokenizer.tokens_errors(full[i]) != 0)
            throw std::runtime_error(path + " expected zero errors");
    }
    check_score(tokenizer.decode(reference), decoded);
}

/// Verify the public lookup API and both base and learned streams.
void verify(const MusicTokenizer& tokenizer, const Score& score, const Json& test,
            const Json& expected) {
    const auto& vocabs = expected.at("vocab");
    if (tokenizer.num_vocabs() != vocabs.size())
        throw std::runtime_error("Vocabulary count");
    for (std::size_t field = 0; field < vocabs.size(); ++field) {
        const auto& labels = vocabs.at(field);
        if (tokenizer.vocab(field).size() != labels.size())
            throw std::runtime_error("Vocabulary size, field " + std::to_string(field));
        for (TokenId id = 0; id < labels.size(); ++id) {
            const auto& label = labels.at(id).get_ref<const std::string&>();
            if (tokenizer.id_to_token(id, field) != label ||
                tokenizer.token_to_id(label, field) != id)
                throw std::runtime_error("vocab/" + std::to_string(field) + "/" +
                                         std::to_string(id));
        }
    }
    const auto decoded = read_score(expected.at("decoded"));
    check_streams(tokenizer, score, expected.at("ids"), decoded, false);
    if (test.contains("model"))
        check_streams(tokenizer, score, test.at("learned_ids"), decoded, true);
    if (!test.contains("invalid"))
        return;
    for (const auto& sample : test.at("invalid")) {
        const auto name = sample.at("case").get<std::string>();
        const auto stream = read_stream(sample.at("ids"), tokenizer.row_width());
        if (tokenizer.tokens_errors(stream) != sample.at("errors").get<double>() / stream.size())
            throw std::runtime_error(name + " error rate");

        // A truncated MuMIDI row has no complete layout to decode.
        if (sample.at("notes").is_null()) {
            try {
                tokenizer.decode({stream});
            } catch (const std::invalid_argument&) {
                continue;
            }
            throw std::runtime_error(name + " expected invalid_argument");
        }
        const auto output = tokenizer.decode({stream});
        Json notes = Json::array();
        for (const auto& track : output.tracks)
            for (const auto& note : track.notes)
                notes.push_back({note.pitch, note.time, note.duration});
        if (notes != sample.at("notes"))
            throw std::runtime_error(name + " decoded " + notes.dump());
    }
}

/// Run one named manifest case before and after a tokenizer save/load round
/// trip.
int main(int argc, char** argv) {
    if (argc != 3)
        return 2;
    const Path manifest(argv[1]);
    const auto root = manifest.parent_path();
    const std::string name(argv[2]);
    try {
        const auto test = Json::parse(std::ifstream(manifest)).at(name);
        const auto expected = Json::parse(
            std::ifstream(root / "expected" / (test.value("expected", name) + ".json")));
        const auto score = test.contains("midi")
                               ? Score::read_midi(root / test.at("midi").get<std::string>())
                               : read_score(Json::parse(
                                     std::ifstream(root / test.at("score").get<std::string>())));
        auto run = [&]<class T>(const T& tokenizer) {
            verify(tokenizer, score, test, expected);
            const auto path = name + "-tokenizer.json";
            tokenizer.save(path);
            verify(T::load(path), score, test, expected);
        };
        auto settings = Json::parse(TokenizerConfig{}.to_json());
        if (test.contains("config"))
            settings.update(
                Json::parse(std::ifstream(root / test.at("config").get<std::string>())));
        const auto config = TokenizerConfig::from_json(settings.dump());
        const auto options = test.value("options", Json::object());
        const auto type = test.at("tokenizer").get<std::string>();
        if (type == "REMI" && test.contains("model"))
            run(REMI::load(root / test.at("model").get<std::string>()));
        else if (type == "REMI")
            run(REMI(config));
        else if (type == "BEAT")
            run(BEAT(config));
        else if (type == "TSD")
            run(TSD(config));
        else if (type == "MIDILike")
            run(MIDILike(config));
        else if (type == "Structured")
            run(Structured(config));
        else if (type == "CPWord")
            run(CPWord(config));
        else if (type == "MMM")
            run(MMM(config, {.base_tokenizer = MMM::parse_base(
                                 options.at("base_tokenizer").get<std::string>())}));
        else if (type == "PerTok")
            run(PerTok(config,
                       {.ticks_per_quarter = options.at("ticks_per_quarter").get<int>(),
                        .use_microtiming = options.at("use_microtiming").get<bool>(),
                        .max_microtiming_shift = options.at("max_microtiming_shift").get<double>(),
                        .num_microtiming_bins = options.at("num_microtiming_bins").get<int>()}));
        else if (type == "Octuple")
            run(Octuple(config, {.max_bar_embedding = options.at("max_bar_embedding").get<int>()}));
        else if (type == "MuMIDI")
            run(MuMIDI(config, {.max_bar_embedding = options.at("max_bar_embedding").get<int>()}));
        else
            throw std::runtime_error("Unknown tokenizer " + type);
    } catch (const std::exception& error) {
        std::cerr << name << ": " << error.what() << '\n';
        return 1;
    }
}
