#include "dataset.h"
#include <algorithm>
#include <fstream>
#include <miditok/miditok.h>
#include <nlohmann/json.hpp>
#include <stdexcept>

namespace miditok {
using Json = nlohmann::ordered_json;
namespace {
constexpr int version = 1;
void write(const std::filesystem::path& path, const std::string& data) {
    if (path.has_parent_path())
        std::filesystem::create_directories(path.parent_path());
    std::ofstream out;
    out.exceptions(std::ios::badbit | std::ios::failbit);
    out.open(path);
    out << data;
}
Json read(const std::filesystem::path& path, const char* type) {
    std::ifstream in(path);
    if (!in)
        throw std::invalid_argument("Cannot open " + path.string());
    auto data = Json::parse(in);
    if (data.at("version") != version || data.at("type") != type)
        throw std::invalid_argument("Unsupported MidiTok artifact");
    return data;
}
} // namespace

// Keep ordered maps as JSON objects to preserve vocabulary order through Python.
NLOHMANN_DEFINE_TYPE_NON_INTRUSIVE_WITH_DEFAULT(
    TokenizerConfig, pitch_range, drums_pitch_range, num_velocities, special_tokens, use_velocities,
    use_pitchdrum_tokens, use_time_signatures, use_programs, one_token_stream_for_programs,
    program_changes, remove_duplicated_notes, use_pitch_intervals, max_pitch_interval,
    pitch_intervals_max_time_dist, default_note_duration, programs, use_note_duration_programs,
    use_chords, chord_tokens_with_root_note, use_rests, use_tempos, log_tempos, num_tempos,
    tempo_range, delete_equal_successive_tempo_changes, delete_equal_successive_time_sig_changes,
    use_key_signatures, use_sustain_pedals, sustain_pedal_duration, use_pitch_bends,
    use_control_changes, pitch_bend_range, control_change_n_bins, control_change_numbers,
    ac_polyphony_track, ac_polyphony_bar, ac_pitch_class_bar, ac_note_density_track,
    ac_note_density_bar, ac_note_duration_bar, ac_note_duration_track, ac_repetition_track,
    ac_polyphony_min, ac_polyphony_max, ac_note_density_bar_max, ac_note_density_track_min,
    ac_note_density_track_max, ac_repetition_track_num_consec_bars, ac_repetition_track_num_bins,
    encode_ids_split)

std::string TokenizerConfig::to_json() const {
    Json data = *this;
    data["chord_unknown"] = chord_unknown ? Json(*chord_unknown) : Json(nullptr);
    auto ranges = [](const Resolution& values) {
        Json obj = Json::object();
        for (auto& [range, res] : values)
            obj[std::to_string(range.first) + "_" + std::to_string(range.second)] = res;
        return obj;
    };
    data["beat_res"] = ranges(beat_res);
    data["beat_res_rest"] = ranges(beat_res_rest);
    data["time_signature_range"] = Json::object();
    for (auto& [den, nums] : time_signature_range)
        data["time_signature_range"][std::to_string(den)] = nums;
    data["chord_maps"] = Json::object();
    for (auto& [name, notes] : chord_maps)
        data["chord_maps"][name] = notes;
    return data.dump();
}
TokenizerConfig TokenizerConfig::from_json(const std::string& data) {
    const auto json = Json::parse(data);
    auto config = json.get<TokenizerConfig>();
    if (json.at("chord_unknown").is_array())
        config.chord_unknown = json.at("chord_unknown").get<Range>();
    auto ranges = [](const Json& values) {
        Resolution result;
        for (auto& [range, res] : values.items()) {
            auto split = range.find('_');
            if (split == std::string::npos)
                throw std::invalid_argument("Invalid beat range");
            result.emplace_back(Range{std::stoi(range.substr(0, split)),
                                      std::stoi(range.substr(split + 1))}, res.get<int>());
        }
        return result;
    };
    config.beat_res = ranges(json.at("beat_res"));
    config.beat_res_rest = ranges(json.at("beat_res_rest"));
    config.time_signature_range.clear();
    for (auto& [den, nums] : json.at("time_signature_range").items())
        config.time_signature_range.emplace_back(std::stoi(den), nums.get<std::vector<int>>());
    config.chord_maps.clear();
    for (auto& [name, notes] : json.at("chord_maps").items())
        config.chord_maps.emplace_back(name, notes.get<std::vector<int>>());
    return config;
}
NLOHMANN_DEFINE_TYPE_NON_INTRUSIVE(PerTok::Options, ticks_per_quarter, use_microtiming,
                                   max_microtiming_shift, num_microtiming_bins, use_position_toks)

std::string MusicTokenizer::to_json() const {
    Json options = Json::object();
    const auto* mmm = dynamic_cast<const MMM*>(this);
    const auto* tokenizer = mmm ? &mmm->base_tokenizer() : this;
    if (auto remi = dynamic_cast<const REMI*>(tokenizer)) {
        const auto& bar_options = remi->options();
        options = {{"max_bar_embedding", bar_options.max_bar_embedding
                                             ? Json(*bar_options.max_bar_embedding)
                                             : Json(nullptr)},
                   {"use_bar_end_tokens", bar_options.use_bar_end_tokens},
                   {"add_trailing_bars", bar_options.add_trailing_bars}};
    }
    if (auto midi = dynamic_cast<const MIDILike*>(tokenizer); midi && midi->options().max_duration)
        options["max_duration"] = *midi->options().max_duration;
    if (mmm)
        options["base_tokenizer"] = mmm->base_name();
    if (auto performance = dynamic_cast<const PerTok*>(this))
        options = performance->options();
    Json ordered;
    if (fields.empty())
        ordered = labels;
    else {
        const int limit = dynamic_cast<const CompoundTokenizer&>(*this).max_bar_embedding();
        if (limit)
            options["max_bar_embedding"] = limit;
        for (const auto& field : fields) {
            Json column = Json::array();
            for (auto id : field.global_ids)
                column.push_back(labels[id]);
            ordered.push_back(std::move(column));
        }
    }
    return Json{{"version", version},
                {"type", name()},
                {"config", Json::parse(settings.to_json())},
                {"options", options},
                {"vocabulary", std::move(ordered)},
                {"model", model_json.empty() ? Json(nullptr) : Json::parse(model_json)}}
        .dump(2);
}
void MusicTokenizer::save(const std::filesystem::path& path) const {
    write(std::filesystem::is_directory(path) ? path / "tokenizer.json" : path, to_json());
}
namespace {
REMI::Options remi_options(const Json& options) {
    REMI::Options result;
    if (!options.at("max_bar_embedding").is_null())
        result.max_bar_embedding = options.at("max_bar_embedding").get<int>();
    result.use_bar_end_tokens = options.at("use_bar_end_tokens").get<bool>();
    result.add_trailing_bars = options.at("add_trailing_bars").get<bool>();
    return result;
}

MIDILike::Options midi_options_from_json(const Json& options) {
    MIDILike::Options result;
    if (options.contains("max_duration"))
        result.max_duration = options.at("max_duration").get<std::array<int, 3>>();
    return result;
}
} // namespace

PerTok PerTok::load(const std::filesystem::path& path) {
    auto data = read(std::filesystem::is_directory(path) ? path / "tokenizer.json" : path, "PerTok");
    PerTok result(TokenizerConfig::from_json(data.at("config").dump()),
                  data.at("options").get<Options>());
    result.restore(data.at("vocabulary"), data.at("model").dump());
    return result;
}

MMM MMM::load(const std::filesystem::path& path) {
    auto data = read(std::filesystem::is_directory(path) ? path / "tokenizer.json" : path, "MMM");
    const auto& options = data.at("options");
    Options settings{parse_base(options.at("base_tokenizer").get<std::string>())};
    if (settings.base_tokenizer == Base::REMI)
        settings.remi = remi_options(options);
    if (settings.base_tokenizer == Base::MIDILike)
        settings.midi_like = midi_options_from_json(options);
    MMM result(TokenizerConfig::from_json(data.at("config").dump()), settings);
    result.restore(data.at("vocabulary"), data.at("model").dump());
    return result;
}

REMI REMI::load(const std::filesystem::path& path) {
    auto data = read(std::filesystem::is_directory(path) ? path / "tokenizer.json" : path, "REMI");
    REMI result(TokenizerConfig::from_json(data.at("config").dump()), remi_options(data.at("options")));
    result.restore(data.at("vocabulary"), data.at("model").dump());
    return result;
}

BEAT BEAT::load(const std::filesystem::path& path) {
    auto data = read(std::filesystem::is_directory(path) ? path / "tokenizer.json" : path, "BEAT");
    BEAT result(TokenizerConfig::from_json(data.at("config").dump()));
    result.restore(data.at("vocabulary"), data.at("model").dump());
    return result;
}

TSD TSD::load(const std::filesystem::path& path) {
    auto data = read(std::filesystem::is_directory(path) ? path / "tokenizer.json" : path, "TSD");
    TSD result(TokenizerConfig::from_json(data.at("config").dump()));
    result.restore(data.at("vocabulary"), data.at("model").dump());
    return result;
}

MIDILike MIDILike::load(const std::filesystem::path& path) {
    auto data =
        read(std::filesystem::is_directory(path) ? path / "tokenizer.json" : path, "MIDILike");
    MIDILike result(TokenizerConfig::from_json(data.at("config").dump()),
                    midi_options_from_json(data.at("options")));
    result.restore(data.at("vocabulary"), data.at("model").dump());
    return result;
}

Structured Structured::load(const std::filesystem::path& path) {
    auto data =
        read(std::filesystem::is_directory(path) ? path / "tokenizer.json" : path, "Structured");
    Structured result(TokenizerConfig::from_json(data.at("config").dump()));
    result.restore(data.at("vocabulary"), data.at("model").dump());
    return result;
}

/// Rebuild each column in order, preserving user additions after the built-in IDs.
template <class T>
T CompoundTokenizer::load_compound(const std::filesystem::path& path, const char* type) {
    auto data = read(std::filesystem::is_directory(path) ? path / "tokenizer.json" : path, type);
    auto config = TokenizerConfig::from_json(data.at("config").dump());
    T result = [&] {
        if constexpr (std::is_same_v<T, CPWord>)
            return T(std::move(config));
        else
            return T(std::move(config), {data.at("options").at("max_bar_embedding").get<int>()});
    }();
    const auto& vocab = data.at("vocabulary");
    if (vocab.size() != result.num_vocabs())
        throw std::invalid_argument("Unexpected field count");
    for (std::size_t col = 0; col < vocab.size(); ++col) {
        const auto& column = vocab.at(col);
        const auto base = result.vocab(col).size();
        if (column.size() < base)
            throw std::invalid_argument("Incomplete field vocabulary");
        for (TokenId id = 0; id < column.size(); ++id)
            if (result.add_to_vocab(column.at(id).get<std::string>(), col) != id)
                throw std::invalid_argument("Saved vocabulary differs from config");
    }
    return result;
}
Octuple Octuple::load(const std::filesystem::path& path) {
    return load_compound<Octuple>(path, "Octuple");
}
CPWord CPWord::load(const std::filesystem::path& path) {
    return load_compound<CPWord>(path, "CPWord");
}
MuMIDI MuMIDI::load(const std::filesystem::path& path) {
    return load_compound<MuMIDI>(path, "MuMIDI");
}

void MusicTokenizer::restore(const std::vector<std::string>& saved_labels,
                             const std::string& model) {
    if (saved_labels.size() < labels.size() ||
        !std::equal(labels.begin(), labels.end(), saved_labels.begin()))
        throw std::invalid_argument("Saved vocabulary differs from config");
    const auto original_size = labels.size();
    for (std::size_t i = original_size; i < saved_labels.size(); ++i)
        if (add_to_vocab(saved_labels[i]) != i)
            throw std::invalid_argument("Duplicate vocabulary entry");
    if (model != "null")
        load_model(model);
}
std::size_t MusicTokenizer::tokenize_dataset(const std::vector<std::filesystem::path>& files,
                                              const std::filesystem::path& out_dir, bool overwrite,
                                              std::optional<bool> save_programs,
                                              const TokenizationDatasetOptions& options) const {
    namespace fs = std::filesystem;
    fs::create_directories(out_dir);
    if (files.empty())
        return 0;
    auto root = fs::absolute(files.front()).lexically_normal();
    std::vector<fs::path> paths;
    if (files.size() == 1 && fs::is_directory(root)) {
        paths = detail::music_files(root, options.read_abc != nullptr);
        std::sort(paths.begin(), paths.end());
    } else {
        paths = files;
        root = detail::common_root(paths);
    }

    auto tokenize = [&](const fs::path& file, const fs::path& output) {
        if (!fs::is_regular_file(file)) {
            if (options.on_missing)
                options.on_missing(file);
            return;
        }
        auto score = detail::read_music(file, options.read_abc);
        if (!score || (options.validation_fn && !options.validation_fn(*score)))
            return;
        // Derive metadata and IDs from the same filtered, ordered tracks.
        *score = preprocess_score(*score);
        Json metadata = Json::object();
        if (save_programs.value_or(!settings.use_programs))
            metadata["programs"] = get_score_programs(*score);
        save_tokens(encode_ids(*score, true, true), output, metadata.dump());
    };

    // Finish conflicting writes in input order. A rejected score must not consume
    // a name that the next file (e.g. song.mid after song.abc) can still use.
    std::size_t start = 0;
    while (start < paths.size()) {
        std::vector<fs::path> outputs;
        std::set<fs::path> pending;
        for (auto i = start; i < paths.size(); ++i) {
            auto output = out_dir / paths[i].lexically_relative(root);
            output.replace_extension(".json");
            for (int suffix = 1; !overwrite && fs::exists(output); ++suffix) {
                auto name = paths[i].stem();
                name += "_" + std::to_string(suffix) + ".json";
                output.replace_filename(name);
            }
            if (!pending.insert(detail::lower_ascii(output)).second)
                break;
            outputs.push_back(std::move(output));
        }
        detail::for_each_file(outputs.size(), options.parallel_workers_size, [&](std::size_t i) {
            tokenize(paths[start + i], outputs[i]);
        });
        start += outputs.size();
    }
    return paths.size();
}

void MusicTokenizer::save_tokens(const std::vector<TokSequence>& streams,
                                 const std::filesystem::path& path, const std::string& metadata) {
    Json data = Json::parse(metadata);
    Json rows = Json::array();
    for (const auto& seq : streams)
        rows.push_back({{"ids", seq.ids},
                        {"are_ids_encoded", seq.are_ids_encoded},
                        {"width", seq.width},
                        {"row_offsets", seq.row_offsets}});
    data["type"] = "tokens";
    data["version"] = version;
    data["streams"] = std::move(rows);
    write(path, data.dump(2));
}
namespace {
std::vector<TokSequence> read_streams(const Json& data) {
    std::vector<TokSequence> streams;
    for (const auto& row : data.at("streams")) {
        auto& stream = streams.emplace_back();
        stream.ids = row.at("ids").get<std::vector<TokenId>>();
        stream.width = row.at("width").get<std::size_t>();
        stream.row_offsets = row.at("row_offsets").get<std::vector<std::size_t>>();
        stream.are_ids_encoded = row.at("are_ids_encoded").get<bool>();
    }
    return streams;
}
} // namespace

std::vector<TokSequence> MusicTokenizer::load_tokens(const std::filesystem::path& path) {
    return read_streams(read(path, "tokens"));
}

void split_tokens_files_to_subsequences(const std::vector<std::filesystem::path>& files,
                                        const std::filesystem::path& out_dir, int minimum,
                                        int maximum, bool one_token_stream) {
    if (files.empty())
        return;
    auto paths = files;
    const auto root = detail::common_root(paths);
    for (const auto& path : paths) {
        auto metadata = read(path, "tokens");
        auto streams = read_streams(metadata);
        if (one_token_stream && streams.size() > 1)
            throw std::invalid_argument("For multiple streams set one_token_stream=False");
        metadata.erase("streams");
        const auto output = out_dir / path.lexically_relative(root);
        std::size_t index = 0;
        for (std::size_t i = 0; i < streams.size(); ++i) {
            auto info = metadata;
            if (streams.size() > 1 && metadata.contains("programs") &&
                metadata["programs"].size() == streams.size())
                info["programs"] = Json::array({metadata["programs"][i]});
            auto details = info.dump();
            for (auto& part : split_seq_in_subsequences(streams[i], minimum, maximum)) {
                auto target = output;
                target += "_" + std::to_string(index++) + ".json";
                MusicTokenizer::save_tokens({part}, target, details);
            }
        }
    }
}
} // namespace miditok
