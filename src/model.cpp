#include <miditok/miditok.h>
#include <stdexcept>
#ifdef MIDITOK_WITH_MODELS
#include <nlohmann/json.hpp>
extern "C" {
char* mt_model_open(const char*, std::size_t, std::uint32_t, std::uint32_t, std::size_t,
                    std::uint32_t, std::uint64_t, const std::uint32_t*, std::size_t, void**,
                    char**);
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
    if (!ids.empty())
        ids.push_back(UINT32_MAX);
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
                                const std::vector<TokenId>& ids, TrainingOptions options) {
#ifdef MIDITOK_WITH_MODELS
    void* handle = nullptr;
    char* state = nullptr;
    // Retraining a saved WordPiece model keeps its limits unless explicitly changed.
    if (source == "WordPiece" && model_name == source) {
        const auto previous = nlohmann::json::parse(model_json).at("model");
        if (!options.max_input_chars_per_word)
            options.max_input_chars_per_word =
                previous.at("max_input_chars_per_word").get<std::size_t>();
        if (!options.unk_token)
            options.unk_token =
                expansions.at(model_vocab.at(previous.at("unk_token").get<std::string>())).front();
    }
    auto limit =
        options.max_input_chars_per_word.value_or(settings.encode_ids_split == "beat" ? 100 : 400);
    auto unknown =
        options.unk_token.value_or(vocab().contains("PAD_None") ? token_to_id("PAD_None") : 0);
    if (unknown >= vocab().size())
        throw std::invalid_argument("Unknown token outside base vocabulary");
    check(mt_model_open(source.c_str(), size, vocab().size(), config().special_tokens.size(), limit,
                        unknown, options.min_frequency, ids.data(), ids.size(), &handle, &state));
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
    if (!fields.empty())
        throw std::invalid_argument("Subword training requires a flat vocabulary");
    if (size <= vocab().size())
        throw std::invalid_argument("Training vocabulary must exceed the base vocabulary");
    std::vector<TokenId> ids;
    for (const auto& seq : samples)
        append_words(ids, seq, {},
                     settings.encode_ids_split == "bar" ? seq.ticks_bars : seq.ticks_beats);
    open_model(model, size, ids, options);
}
void MusicTokenizer::train(std::size_t size, const std::string& model,
                           const std::vector<std::filesystem::path>& files,
                           TrainingOptions options) {
    if (!fields.empty())
        throw std::invalid_argument("Subword training requires a flat vocabulary");
    if (size <= vocab().size())
        throw std::invalid_argument("Training vocabulary must exceed the base vocabulary");
    std::vector<TokenId> ids;
    for (const auto& file : files)
        for (auto& seq : encode(file, false))
            append_words(ids, seq, {},
                         settings.encode_ids_split == "bar" ? seq.ticks_bars : seq.ticks_beats);
    open_model(model, size, ids, options);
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
