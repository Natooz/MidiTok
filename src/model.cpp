#include <miditok/miditok.h>
#include <stdexcept>
#ifdef MIDITOK_WITH_MODELS
#include <iostream>
#include <nlohmann/json.hpp>
extern "C" {
void* mt_counts_new();
void mt_counts_free(void*);
char* mt_counts_add(void*, const std::uint32_t*, std::size_t, std::uint32_t);
char* mt_model_open(const char*, std::size_t, std::uint32_t, std::uint32_t, const char*, void*,
                    void**, char**);
char* mt_model_encode(const void*, const std::uint32_t*, std::size_t, std::uint32_t*, std::size_t*);
void mt_model_free(void*);
void mt_string_free(char*);
}
#endif

namespace miditok {
namespace {
#ifdef MIDITOK_WITH_MODELS
void check(char* error) {
    if (error) {
        std::string message(error);
        mt_string_free(error);
        throw std::invalid_argument(message);
    }
}
#endif

} // namespace

// The Rust bridge treats UINT32_MAX as a word boundary, never a vocabulary ID.
void MusicTokenizer::append_words(std::vector<TokenId>& ids, const TokSequence& seq,
                                  const Events& timed, const std::vector<int>& ticks) const {
    const auto* mmm = dynamic_cast<const MMM*>(this);
    const auto base_size = vocab().size();
    if (seq.are_ids_encoded)
        throw std::invalid_argument("Expected base IDs");
    std::size_t next = 1;
    for (std::size_t i = 0; i < seq.ids.size(); ++i) {
        if (seq.ids[i] >= base_size)
            throw std::out_of_range("Unknown base ID");
        // Each MMM track starts its own timeline, including in an already joined sequence.
        if (mmm && i && seq.ids[i] == mmm->start_id) {
            ids.push_back(UINT32_MAX);
            next = 1;
        }
        if (settings.encode_ids_split != "no" && next < ticks.size()) {
            const int time = !timed.empty()                        ? timed[i].time
                             : seq.events.size() == seq.ids.size() ? seq.events[i].time
                                                                   : -1;
            if (time >= ticks[next]) {
                ids.push_back(UINT32_MAX);
                while (next < ticks.size() && time >= ticks[next])
                    ++next;
            }
        }
        ids.push_back(seq.ids[i]);
    }
}

void MusicTokenizer::open_model(const std::string& source, std::size_t size,
                                const TrainingSource& samples, TrainingOptions options) {
#ifdef MIDITOK_WITH_MODELS
    // Keep model-specific settings on retraining unless the caller overrides them.
    if (size && source == model_name) {
        const auto previous = nlohmann::json::parse(model_json).at("model");
        if (source == "WordPiece") {
            if (!options.max_input_chars_per_word)
                options.max_input_chars_per_word =
                    previous.at("max_input_chars_per_word").get<std::size_t>();
            if (!options.unk_token)
                options.unk_token =
                    expansions.at(model_vocab.at(previous.at("unk_token").get<std::string>()))
                        .front();
        }
        if (source == "Unigram" && !options.unk_token && !previous.at("unk_id").is_null())
            options.unk_token = expansions.at(previous.at("unk_id").get<TokenId>()).front();
        if (!options.continuing_subword_prefix && previous.contains("continuing_subword_prefix") &&
            previous.at("continuing_subword_prefix").is_string())
            options.continuing_subword_prefix = previous.at("continuing_subword_prefix");
        if (!options.end_of_word_suffix && previous.contains("end_of_word_suffix") &&
            previous.at("end_of_word_suffix").is_string())
            options.end_of_word_suffix = previous.at("end_of_word_suffix");
    }
    const auto special = settings.special_tokens.size();
    if (options.unk_token && (*options.unk_token >= vocab().size() ||
                              (source == "Unigram" && *options.unk_token >= special)))
        throw std::invalid_argument(
            "Expected a base token for WordPiece or a special token for Unigram");
    const auto unknown = options.unk_token.value_or(
        source == "WordPiece" ? (vocab().contains("PAD_None") ? token_to_id("PAD_None") : 0)
                              : UINT32_MAX);
    const nlohmann::json args{
        {"max_input_chars_per_word", options.max_input_chars_per_word.value_or(
                                         settings.encode_ids_split == "beat" ? 100 : 400)},
        {"unk_token", unknown},
        {"min_frequency", options.min_frequency},
        {"limit_alphabet", options.limit_alphabet.value_or(vocab().size())},
        {"max_token_length", options.max_token_length.value_or(SIZE_MAX)},
        {"continuing_subword_prefix", options.continuing_subword_prefix.value_or("")},
        {"end_of_word_suffix", options.end_of_word_suffix.value_or("")},
        {"shrinking_factor", options.shrinking_factor.value_or(0.75)},
        {"max_piece_length", options.max_piece_length.value_or(16)},
        {"n_sub_iterations", options.n_sub_iterations.value_or(2)},
    };

    // Consume on the calling thread. Only distinct words cross into model training.
    std::unique_ptr<void, decltype(&mt_counts_free)> counts(size ? mt_counts_new() : nullptr,
                                                            mt_counts_free);
    if (size) {
        std::vector<TokenId> ids;
        std::size_t processed = 0;
        samples([&](const TokSequence& seq) {
            ids.clear();
            append_words(ids, seq, {},
                         settings.encode_ids_split == "bar" ? seq.ticks_bars : seq.ticks_beats);
            if (!ids.empty())
                check(mt_counts_add(counts.get(), ids.data(), ids.size(), special));
            ++processed;
            if (options.show_progress && processed % 1000 == 0)
                std::clog << "Counted " << processed << " sequences\r";
        });
        if (options.show_progress)
            std::clog << "Training " << source << " on " << processed << " sequences\n";
    }

    void* handle = nullptr;
    char* state = nullptr;
    check(mt_model_open(source.c_str(), size, vocab().size(), special, args.dump().c_str(),
                        counts.get(), &handle, &state));
    std::shared_ptr<void> owner(handle, mt_model_free);
    std::unique_ptr<char, decltype(&mt_string_free)> buffer(state, mt_string_free);
    auto data = nlohmann::json::parse(state);
    auto pieces = data.at(1).get<std::vector<std::pair<std::string, std::vector<TokenId>>>>();
    model_vocab.clear();
    expansions.clear();
    for (auto& [piece, row] : pieces) {
        model_vocab.emplace(std::move(piece), expansions.size());
        expansions.push_back(std::move(row));
    }
    model_json = data.at(0).get<std::string>();
    model_name = nlohmann::json::parse(model_json).at("model").at("type").get<std::string>();
    learned = std::move(owner);
#else
    throw std::logic_error("Build MidiTok with MIDITOK_WITH_MODELS=ON to use learned IDs");
#endif
}
void MusicTokenizer::load_model(std::string json) { open_model(json, 0, {}); }
void MusicTokenizer::train(std::size_t size, const std::string& model,
                           const std::vector<TokSequence>& samples, TrainingOptions options) {
    train(
        size, model,
        [&](const TrainingSink& emit) {
            for (const auto& seq : samples)
                emit(seq);
        },
        options);
}

void MusicTokenizer::train(std::size_t size, const std::string& model,
                           const std::vector<std::filesystem::path>& files,
                           TrainingOptions options) {
    train(
        size, model,
        [&](const TrainingSink& emit) {
            for (const auto& file : files)
                for (const auto& seq : encode(file, false))
                    emit(seq);
        },
        options);
}

void MusicTokenizer::train(std::size_t size, const std::string& model,
                           const TrainingSource& samples, TrainingOptions options) {
    if (!fields.empty())
        throw std::invalid_argument("Subword training requires a flat vocabulary");
    if (size <= vocab().size())
        throw std::invalid_argument("Training vocabulary must exceed the base vocabulary");
    if (model != "WordPiece" && model != "BPE" && model != "Unigram")
        throw std::invalid_argument("Expected BPE, WordPiece or Unigram");
    if ((model != "WordPiece" && options.max_input_chars_per_word) ||
        (model == "BPE" && options.unk_token) || (model != "BPE" && options.max_token_length) ||
        (model == "Unigram" && (options.limit_alphabet || options.min_frequency ||
                                options.continuing_subword_prefix || options.end_of_word_suffix)) ||
        (model != "Unigram" &&
         (options.shrinking_factor || options.n_sub_iterations || options.max_piece_length)))
        throw std::invalid_argument("Unsupported training option for " + model);
    if (options.max_input_chars_per_word == 0 || options.max_token_length == 0 ||
        options.limit_alphabet == 0 || options.max_piece_length == 0 ||
        options.n_sub_iterations == 0)
        throw std::invalid_argument("Training lengths and iteration counts must be positive");
    if (options.shrinking_factor &&
        !(*options.shrinking_factor > 0 && *options.shrinking_factor < 1))
        throw std::invalid_argument("shrinking_factor must be between zero and one");
    open_model(model, size, samples, options);
}
void MusicTokenizer::encode_token_ids(TokSequence& stream) const {
    compress(stream, {},
             settings.encode_ids_split == "bar" ? stream.ticks_bars : stream.ticks_beats);
}
void MusicTokenizer::compress(TokSequence& stream, const Events& timed,
                              const std::vector<int>& ticks) const {
    if (!learned || stream.are_ids_encoded)
        return;
#ifdef MIDITOK_WITH_MODELS
    std::vector<TokenId> words;
    append_words(words, stream, timed, ticks);
    if (!words.empty()) {
        std::size_t size = 0;
        std::vector<TokenId> output(words.size());
        check(mt_model_encode(learned.get(), words.data(), words.size(), output.data(), &size));
        output.resize(size);
        stream.ids = std::move(output);
    }
    stream.are_ids_encoded = true;
#endif
}
void MusicTokenizer::decode_token_ids(TokSequence& stream) const {
    if (!stream.are_ids_encoded)
        return;
    if (!learned)
        throw std::invalid_argument("Expected base IDs");
    std::vector<TokenId> ids;
    for (auto id : stream.ids) {
        auto& row = expansions.at(id);
        ids.insert(ids.end(), row.begin(), row.end());
    }
    stream.ids = std::move(ids);
    stream.are_ids_encoded = false;
}
} // namespace miditok
