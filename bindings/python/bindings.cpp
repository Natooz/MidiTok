#include "dataset.h"
#include "docstrings.h"
#include <algorithm>
#include <miditok/miditok.h>
#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/array.h>
#include <nanobind/stl/filesystem.h>
#include <nanobind/stl/map.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/pair.h>
#include <nanobind/stl/set.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/variant.h>
#include <nanobind/stl/vector.h>
#include <nanobind/trampoline.h>
#include <string_view>
#include <symusic/arrow.h>
#include <thread>
#include <unordered_map>

namespace nb = nanobind;
using namespace nb::literals;
using namespace miditok;

namespace {
using Streams = std::vector<TokSequence>;
nb::object python_score(const Score& score) {
    return nb::module_::import_("symusic").attr("Score").attr("from_arrow")(
        nb::cast(symusic::to_arrow(score)));
}

/// Keep the exporter alive until Symusic has decoded the score or event list.
auto read_arrow(nb::handle input, auto decode) {
    auto pair = nb::cast<nb::tuple>(input.attr("__arrow_c_array__")());
    if (pair.size() != 2 || !PyCapsule_IsValid(pair[0].ptr(), "arrow_schema") ||
        !PyCapsule_IsValid(pair[1].ptr(), "arrow_array"))
        throw nb::type_error("Expected valid Symusic Arrow capsules");
    auto* schema = static_cast<ArrowSchema*>(PyCapsule_GetPointer(pair[0].ptr(), "arrow_schema"));
    auto* array = static_cast<ArrowArray*>(PyCapsule_GetPointer(pair[1].ptr(), "arrow_array"));
    nb::gil_scoped_release release;
    return decode(*schema, *array);
}

Score read_score(nb::handle input) {
    if (nb::hasattr(input, "instruments") && nb::hasattr(input, "ticks_per_beat"))
        return read_score(nb::module_::import_("miditok.utils").attr("miditoolkit_to_symusic")(input));
    if (!nb::hasattr(input, "__arrow_c_array__")) {
        auto path = nb::cast<std::filesystem::path>(input);
        if (detail::lower_ascii(path.extension()) == ".abc")
            return read_score(
                nb::module_::import_("symusic").attr("Score").attr("read_abc")(input));
        nb::gil_scoped_release release;
        return Score::read_midi(path);
    }
    return read_arrow(input, [](const auto& schema, const auto& array) {
        return symusic::score_from_arrow<symusic::Tick>(schema, array);
    });
}

Score read_abc(const std::filesystem::path& path) {
    nb::gil_scoped_acquire acquire;
    try {
        return read_score(nb::cast(path));
    } catch (const nb::python_error& error) {
        if (error.matches(nb::module_::import_("symusic").attr("ParseError")))
            throw symusic::ParseError(error.what());
        throw;
    }
}

nb::list python_scores(const std::vector<Score>& scores) {
    nb::list result;
    for (const auto& score : scores)
        result.append(python_score(score));
    return result;
}

/// Translate omitted axes into empty lists for both augmentation entry points.
AugmentationOptions augmentation_options(nb::object pitches, nb::object velocities,
                                         nb::object durations, bool combine, bool restrict_range,
                                         Range velocity_range, bool ticks, double minimum) {
    AugmentationOptions options;
    if (!pitches.is_none())
        options.pitch_offsets = nb::cast<std::vector<int>>(pitches);
    if (!velocities.is_none())
        options.velocity_offsets = nb::cast<std::vector<int>>(velocities);
    if (!durations.is_none())
        options.duration_offsets = nb::cast<std::vector<double>>(durations);
    options.all_offset_combinations = combine;
    options.restrict_on_program_tessitura = restrict_range;
    options.limits = {velocity_range, ticks, minimum};
    return options;
}

// The capsule owns the vector, even after the tokenizer has been collected.
using IdArray = nb::ndarray<nb::numpy, TokenId, nb::ndim<1>, nb::c_contig>;
using IdMatrix = nb::ndarray<nb::numpy, TokenId, nb::ndim<2>, nb::c_contig>;

/// Restore nested lists from packed IDs, labels or events without padding short rows.
nb::list rows(const TokSequence& stream, nb::list values) {
    if (stream.width == 1 || !nb::len(values))
        return values;
    nb::list output;
    std::size_t offset = 0;
    for (std::size_t i = 0; i < stream.size(); ++i) {
        const auto end = offset + stream.row(i).size();
        output.append(nb::steal<nb::list>(PyList_GetSlice(values.ptr(), offset, end)));
        offset = end;
    }
    return output;
}
nb::list python_ids(const TokSequence& stream) {
    return rows(stream, nb::cast<nb::list>(nb::cast(stream.ids)));
}

/// Transfer contiguous buffers to NumPy and retain the original shape for empty scores.
nb::object id_array(TokSequence& stream) {
    if (!stream.width)
        return python_ids(stream);
    auto& ids = stream.ids;
    auto* data = new std::vector<TokenId>(std::move(ids));
    nb::capsule owner(data,
                      [](void* ptr) noexcept { delete static_cast<std::vector<TokenId>*>(ptr); });
    if (stream.width > 1)
        return IdMatrix(data->data(), {data->size() / stream.width, stream.width}, owner).cast();
    return IdArray(data->data(), {data->size()}, owner).cast();
}

/// Build editable events directly in their final flat or fixed-width lists.
nb::list python_events(const auto& events, std::size_t width = 1) {
    // Resolve the constructor once instead of calling the module accessor per event.
    nb::object event = nb::module_::import_("miditok").attr("Event");
    nb::list result;
    nb::list row = result;
    for (std::size_t i = 0; i < events.size(); ++i) {
        if (width > 1 && i % width == 0) {
            row = nb::list();
            result.append(row);
        }
        const auto& e = events[i];
        row.append(event(e.type_, e.value, e.time, e.program, e.desc));
    }
    return result;
}
nb::object python_streams(const Streams& streams, bool combined) {
    auto module = nb::module_::import_("miditok");
    auto sequence = module.attr("TokSequence");
    // Keep an independent snapshot even if callers edit the IDs or token labels.
    struct EventArgs {
        nb::object type_, value;
        int time;
        std::optional<int> program;
        nb::object desc;
    };
    // Reuse immutable label data across occurrences, keeping each Event independently editable.
    struct Label {
        nb::object text, type, value;
    };
    std::unordered_map<std::string_view, Label> labels;
    nb::list output;
    for (const auto& stream : streams) {
        nb::list tokens;
        nb::object events;
        if (stream.width && !stream.events.empty() &&
            stream.events.size() == stream.tokens.size()) {
            std::vector<EventArgs> args;
            args.reserve(stream.events.size());
            for (std::size_t i = 0; i < stream.events.size(); ++i) {
                const auto& e = stream.events[i];
                auto [it, inserted] = labels.try_emplace(stream.tokens[i]);
                auto& label = it->second;
                if (inserted)
                    label = {nb::cast(stream.tokens[i]), nb::cast(e.type_), nb::cast(e.value)};
                tokens.append(label.text);
                args.emplace_back(label.type, label.value, e.time, e.program, nb::cast(e.desc));
            }
            events = nb::cpp_function([args = std::move(args), width = stream.width] {
                return python_events(args, width);
            });
        } else {
            tokens = nb::cast<nb::list>(nb::cast(stream.tokens));
            events = rows(stream, python_events(stream.events));
        }
        output.append(sequence(
            "ids"_a = python_ids(stream), "tokens"_a = rows(stream, tokens),
            "events"_a = events, "_ticks_bars"_a = stream.ticks_bars,
            "_ticks_beats"_a = stream.ticks_beats, "are_ids_encoded"_a = stream.are_ids_encoded));
    }
    // MMM can also save and reload multiple separate streams.
    if (combined && streams.size() == 1)
        return output[0];
    return output;
}
Events read_events(const MusicTokenizer& tokenizer, nb::handle events) {
    Events result;
    for (auto event : nb::iter(events)) {
        if (nb::isinstance<nb::list>(event)) {
            auto row = read_events(tokenizer, event);
            result.insert(result.end(), row.begin(), row.end());
            continue;
        }
        auto label = nb::cast<std::string>(nb::str(event));
        const int time = nb::cast<int>(event.attr("time"));
        int program = 0, end = 0;
        nb::try_cast(event.attr("program"), program);
        nb::try_cast(event.attr("desc"), end);
        result.push_back({tokenizer.event_id(label), time, program, end});
    }
    return result;
}
nb::list editable(const MusicTokenizer& tokenizer, const Events& events) {
    std::vector<Event> values;
    for (auto event : events)
        values.push_back(tokenizer.to_event(event));
    return python_events(values);
}

ControlIndexes selected_controls(nb::object indexes) {
    ControlIndexes result;
    if (indexes.is_none())
        return result;
    for (auto [track, selected] : nb::cast<nb::dict>(indexes)) {
        auto& controls = result[nb::cast<int>(track)];
        for (auto [index, bars] : nb::cast<nb::dict>(selected)) {
            auto& target = controls[nb::cast<int>(index)];
            if (!bars.is_none() && !nb::isinstance<nb::bool_>(bars))
                target = nb::cast<std::vector<int>>(bars);
        }
    }
    return result;
}
nb::object encode(const MusicTokenizer& tokenizer, nb::handle input, bool ids_only, bool apply,
                  bool prepared, nb::object controls, bool concatenate = true) {
    auto score = read_score(input);
    auto selected = selected_controls(controls);
    Streams streams;
    {
        nb::gil_scoped_release release;
        if (!concatenate)
            streams = dynamic_cast<const MMM&>(tokenizer).encode_tracks(
                score, apply, prepared, selected, ids_only);
        else
            streams = ids_only ? tokenizer.encode_ids(score, apply, prepared, selected)
                               : tokenizer.encode(score, apply, prepared, selected);
    }
    if (!streams.empty() && streams.front().truncated &&
        PyErr_WarnEx(PyExc_UserWarning, "Score clipped to max_bar_embedding bars.", 1) < 0)
        throw nb::python_error();
    const bool combined = concatenate && tokenizer.one_token_stream();
    if (!ids_only)
        return python_streams(streams, combined);
    nb::list result;
    for (auto& stream : streams)
        result.append(id_array(stream));
    if (combined)
        return result[0];
    return result;
}

Streams read_streams(const MusicTokenizer& tokenizer, nb::object tokens, bool timing = false) {
    const auto width = tokenizer.row_width();
    if (nb::hasattr(tokens, "detach"))
        tokens = nb::module_::import_("miditok.utils").attr("convert_ids_tensors_to_list")(tokens);
    // Disambiguate a single matrix from a list of tracks by inspecting the next dimension.
    bool single = nb::hasattr(tokens, "ids");
    if (!single && nb::len(tokens) && !nb::hasattr(tokens[0], "ids")) {
        nb::object first = tokens[0];
        if (width != 1 && nb::hasattr(first, "__len__") && nb::len(first))
            first = first[0];
        single = nb::isinstance<nb::str>(first) ||
                 (PyIndex_Check(first.ptr()) && !nb::hasattr(first, "__len__"));
    }
    if (single ||
        (!nb::len(tokens) && (tokenizer.one_token_stream() || nb::hasattr(tokens, "ndim"))))
        tokens = nb::make_tuple(tokens);
    Streams streams;
    for (auto item : nb::iter(tokens)) {
        auto& stream = streams.emplace_back();
        nb::object ids = nb::borrow<nb::object>(item);
        const bool full = nb::hasattr(item, "ids");
        stream.width = width;
        if (full) {
            stream.are_ids_encoded = nb::cast<bool>(item.attr("are_ids_encoded"));
            ids = item.attr("ids");
            if (timing) {
                nb::try_cast(item.attr("_ticks_bars"), stream.ticks_bars);
                nb::try_cast(item.attr("_ticks_beats"), stream.ticks_beats);
                if (width == 1) {
                    // Track splitting retains the original event descriptions, including durations.
                    for (auto e : nb::iter(item.attr("events")))
                        stream.events.push_back({nb::cast<std::string>(e.attr("type_")),
                                                 nb::cast<decltype(Event::value)>(e.attr("value")),
                                                 nb::cast<int>(e.attr("time")),
                                                 nb::cast<int>(e.attr("program")),
                                                 nb::cast<decltype(Event::desc)>(e.attr("desc"))});
                } else {
                    for (auto e : read_events(tokenizer, item.attr("events")))
                        stream.events.push_back(tokenizer.to_event(e));
                }
            }
            if (!nb::len(ids))
                ids = item.attr("tokens");
            if (!nb::len(ids))
                ids = item.attr("events");
        }
        if (width != 1) {
            IdMatrix matrix;
            if (width && nb::try_cast(ids, matrix, false)) {
                if (matrix.shape(1) != width)
                    throw nb::value_error("Unexpected compound row width");
                if (matrix.size())
                    stream.ids.assign(matrix.data(), matrix.data() + matrix.size());
                continue;
            }
            if (nb::hasattr(ids, "tolist"))
                ids = ids.attr("tolist")();
            stream.ids.reserve(nb::len(ids) * tokenizer.num_vocabs());
            if (!width) {
                stream.row_offsets.reserve(nb::len(ids) + 1);
                stream.row_offsets.push_back(0);
            }
            for (auto row : nb::iter(ids)) {
                if (width ? nb::len(row) != width
                          : nb::len(row) < 3 || nb::len(row) > tokenizer.num_vocabs())
                    throw nb::value_error("Unexpected compound row width");
                std::size_t col = 0;
                auto values =
                    nb::isinstance<nb::list>(row) ? nb::borrow<nb::list>(row) : nb::list(row);
                for (nb::handle value : values) {
                    // Integer model outputs need no Python attribute lookup.
                    TokenId id;
                    if (nb::try_cast(value, id))
                        stream.ids.push_back(id);
                    else if (nb::isinstance<nb::str>(value) || nb::hasattr(value, "type_"))
                        stream.ids.push_back(
                            tokenizer.token_to_id(nb::cast<std::string>(nb::str(value)), col));
                    else
                        throw nb::type_error("Expected unsigned IDs or token labels in each row");
                    ++col;
                }
                if (!width)
                    stream.row_offsets.push_back(stream.ids.size());
            }
            continue;
        }
        IdArray array;
        if (nb::try_cast(ids, array, false)) {
            if (array.size())
                stream.ids.assign(array.data(), array.data() + array.size());
        } else if (nb::len(ids) && nb::hasattr(ids[0], "type_")) {
            for (auto event : read_events(tokenizer, ids))
                stream.ids.push_back(event.id);
        } else if (nb::len(ids) && nb::isinstance<nb::str>(ids[0])) {
            for (auto label : nb::iter(ids))
                stream.ids.push_back(tokenizer.token_to_id(nb::cast<std::string>(label)));
        } else {
            if (nb::hasattr(ids, "tolist"))
                ids = ids.attr("tolist")();
            if (!nb::try_cast(ids, stream.ids))
                throw nb::type_error("Expected a sequence of unsigned IDs or token labels");
        }
        if (!full && tokenizer.is_trained())
            stream.are_ids_encoded =
                std::any_of(stream.ids.begin(), stream.ids.end(),
                            [&](TokenId id) { return id >= tokenizer.vocab().size(); });
    }
    return streams;
}
nb::object decode(const MusicTokenizer& tokenizer, nb::object tokens,
                  std::optional<Programs> programs, nb::object output_path) {
    auto streams = read_streams(tokenizer, tokens);
    Score score;
    {
        nb::gil_scoped_release release;
        score = tokenizer.decode(streams, programs.value_or(Programs{}));
    }
    auto result = python_score(score);
    if (!output_path.is_none()) {
        auto ext = detail::lower_ascii(nb::cast<std::filesystem::path>(output_path).extension());
        result.attr(ext == ".abc" ? "write_abc" : "write_midi")(output_path);
    }
    return result;
}
nb::object byte_values(const std::vector<TokenId>& ids, bool join) {
    nb::list result;
    for (auto id : ids) {
        if (id > 0x10ffff - 33 || (id + 33 >= 0xd800 && id + 33 <= 0xdfff))
            throw nb::value_error("Base ID outside the model alphabet");
        result.append(nb::steal<nb::object>(PyUnicode_FromOrdinal(int(id) + 33)));
    }
    if (join)
        return nb::str("").attr("join")(result);
    return result;
}
std::vector<TokenId> symbol_ids(nb::handle text) {
    std::vector<TokenId> ids;
    for (auto ch : nb::iter(text))
        ids.push_back(PyUnicode_ReadChar(ch.ptr(), 0) - 33);
    return ids;
}

void train(MusicTokenizer& self, std::size_t size, nb::object model, nb::object files,
           nb::object iterator, nb::kwargs kwargs) {
    if (self.num_vocabs() > 1) {
        if (PyErr_WarnEx(PyExc_UserWarning,
                         "This tokenizer uses multiple vocabularies and cannot be trained.", 1) < 0)
            throw nb::python_error();
        return;
    }
    std::string name = model.is_none() ? (self.is_trained() ? self.trained_model_name() : "BPE")
                                       : nb::cast<std::string>(model);
    miditok::TrainingOptions options;
    for (auto [key, value] : kwargs) {
        const auto option = nb::cast<std::string>(key);
        auto assign = [&](auto& setting) {
            if (!nb::try_cast(value, setting))
                throw nb::value_error(("Invalid value for " + option).c_str());
        };
        if (option == "show_progress")
            assign(options.show_progress);
        else if (option == "unk_token" && (name == "WordPiece" || name == "Unigram")) {
            std::string token;
            assign(token);
            if (self.vocab().contains(token))
                options.unk_token = self.token_to_id(token);
            else {
                auto ids = symbol_ids(value);
                if (ids.size() != 1)
                    throw nb::value_error("unk_token must be a base symbol or token label");
                options.unk_token = ids.front();
            }
        } else if (option == "continuing_subword_prefix" && name != "Unigram")
            assign(options.continuing_subword_prefix);
        else if (option == "end_of_word_suffix" && name != "Unigram")
            assign(options.end_of_word_suffix);
        else if (option == "shrinking_factor" && name == "Unigram")
            assign(options.shrinking_factor);
        else if (option == "min_frequency" && name != "Unigram")
            assign(options.min_frequency);
        else if (option == "limit_alphabet" && name != "Unigram")
            assign(options.limit_alphabet);
        else if (option == "max_token_length" && name == "BPE")
            assign(options.max_token_length);
        else if (option == "max_input_chars_per_word" && name == "WordPiece")
            assign(options.max_input_chars_per_word);
        else if (option == "max_piece_length" && name == "Unigram")
            assign(options.max_piece_length);
        else if (option == "n_sub_iterations" && name == "Unigram")
            assign(options.n_sub_iterations);
        else
            throw nb::type_error(("Unsupported training option: " + option).c_str());
    }

    const bool paths = !files.is_none();
    if (!paths && iterator.is_none())
        throw nb::value_error("Provide files_paths or iterator");
    // Keep iteration on the calling thread. Stop at the first sentinel, including
    // for TokTrainingIterator which resets itself after StopIteration.
    auto samples = nb::iter(paths ? files : iterator);
    nb::gil_scoped_release release;
    self.train(size, name, [&](const MusicTokenizer::TrainingSink& emit) {
        nb::gil_scoped_acquire acquire;
        while (auto item = nb::steal<nb::object>(PyIter_Next(samples.ptr()))) {
            if (paths) {
                auto score = read_score(item);
                nb::gil_scoped_release unlock;
                for (const auto& seq : self.encode(score, false))
                    emit(seq);
            } else if (nb::isinstance<nb::str>(item))
                emit(TokSequence{.ids = symbol_ids(item)});
            else if (nb::isinstance<nb::list>(item) && nb::len(item) &&
                     nb::isinstance<nb::str>(item[0])) {
                for (auto word : nb::iter(item))
                    emit(TokSequence{.ids = symbol_ids(word)});
            } else {
                for (const auto& seq : read_streams(self, item, true))
                    emit(seq);
            }
        }
        if (PyErr_Occurred())
            throw nb::python_error();
    }, options);
}
void transform_ids(const MusicTokenizer& self, nb::object input, bool compress) {
    if (!nb::isinstance<nb::list>(input))
        input = nb::make_tuple(input);
    auto streams = read_streams(self, input, compress);
    {
        nb::gil_scoped_release release;
        for (auto& stream : streams) {
            if (compress)
                self.encode_token_ids(stream);
            else
                self.decode_token_ids(stream);
        }
    }
    for (std::size_t i = 0; i < streams.size(); ++i) {
        input[i].attr("ids") = streams[i].ids;
        input[i].attr("are_ids_encoded") = streams[i].are_ids_encoded;
    }
}

TokenizerConfig read_config(nb::object config) {
    if (config.is_none())
        return {};
    auto data = config.attr("to_dict")(true);
    data.attr("pop")("additional_params");
    auto json = nb::module_::import_("json").attr("dumps")(data);
    auto settings = TokenizerConfig::from_json(nb::cast<std::string>(json));
    if (settings.use_control_changes && settings.use_sustain_pedals &&
        settings.control_change_numbers.contains(64)) {
        if (PyErr_WarnEx(PyExc_UserWarning,
                         "CC64 is tokenized as a control change; disabling use_sustain_pedals and "
                         "sustain_pedal_duration.",
                         1) < 0)
            throw nb::python_error();
    }
    return settings;
}
REMI::Options read_remi_options(nb::object config, std::optional<int> max_bar = std::nullopt) {
    REMI::Options options{max_bar};
    if (config.is_none())
        return options;
    auto extra = nb::cast<nb::dict>(config.attr("additional_params"));
    if (extra.contains("max_bar_embedding"))
        options.max_bar_embedding = nb::cast<std::optional<int>>(extra["max_bar_embedding"]);
    if (extra.contains("use_bar_end_tokens"))
        options.use_bar_end_tokens = nb::cast<bool>(extra["use_bar_end_tokens"]);
    if (extra.contains("add_trailing_bars"))
        options.add_trailing_bars = nb::cast<bool>(extra["add_trailing_bars"]);
    return options;
}
nb::object config_object(const MusicTokenizer& self) {
    auto data = nb::module_::import_("json").attr("loads")(self.config().to_json());
    nb::dict options;
    const auto* mmm = dynamic_cast<const MMM*>(&self);
    const auto* tokenizer = mmm ? &mmm->base_tokenizer() : &self;
    if (mmm)
        options["base_tokenizer"] = mmm->base_name();
    if (auto performance = dynamic_cast<const PerTok*>(&self)) {
        const auto& timing = performance->options();
        options["ticks_per_quarter"] = timing.ticks_per_quarter;
        options["use_microtiming"] = timing.use_microtiming;
        options["max_microtiming_shift"] = timing.max_microtiming_shift;
        options["num_microtiming_bins"] = timing.num_microtiming_bins;
        options["use_position_toks"] = timing.use_position_toks;
    }
    if (auto remi = dynamic_cast<const REMI*>(tokenizer)) {
        options["max_bar_embedding"] = remi->options().max_bar_embedding;
        options["use_bar_end_tokens"] = remi->options().use_bar_end_tokens;
        options["add_trailing_bars"] = remi->options().add_trailing_bars;
    }
    if (auto midi = dynamic_cast<const MIDILike*>(tokenizer); midi && midi->options().max_duration) {
        auto [beats, pos, res] = *midi->options().max_duration;
        options["max_duration"] = nb::make_tuple(beats, pos, res);
    }
    if (auto pooled = dynamic_cast<const CompoundTokenizer*>(&self);
        pooled && pooled->max_bar_embedding())
        options["max_bar_embedding"] = pooled->max_bar_embedding();
    data["additional_params"] = options;
    return nb::module_::import_("miditok").attr("TokenizerConfig").attr("_from_serialized")(data);
}

// Only Python overrides need editable events. Native calls keep the numeric representation.
struct PythonHooks {
    nb::list custom;
    virtual nb::object base_encode(nb::object score, nb::object indexes) const = 0;
    virtual nb::list base_track(nb::object track, nb::object tpb, int tpq) const = 0;
    virtual nb::list base_global(nb::object score) const = 0;
    virtual void add_control(nb::object control) = 0;
    virtual nb::list compute_control(int index, nb::object track, int tpq,
                                     const std::vector<int>& bars, nb::object requested) const = 0;
    virtual nb::object base_decode(nb::object streams, std::optional<Programs> programs) const = 0;
    virtual nb::list base_time_events(nb::list events, int tpq) const = 0;
};

template <class Base> struct PyTokenizer : Base, PythonHooks {
    NB_TRAMPOLINE(Base);
    explicit PyTokenizer(Base tokenizer) : Base(std::move(tokenizer)) {}
    using Kind = typename Base::Kind;
    using Base::load_model;
    using Base::model_json;
    void initialize() {
        // Python can call super() only after nanobind marks the C++ instance ready.
        auto self = nb_trampoline.base();
        nb::inst_mark_ready(self);
        if (Py_TYPE(self.ptr()) == reinterpret_cast<PyTypeObject*>(nb::type<Base>().ptr()))
            return;
        auto base = self.attr("_create_base_vocabulary")();
        if (this->num_vocabs() == 1) {
            for (auto token : nb::iter(base))
                this->add_to_vocab(nb::cast<std::string>(token));
        } else {
            std::size_t col = 0;
            for (auto field : nb::iter(base)) {
                for (auto token : nb::iter(field))
                    this->add_to_vocab(nb::cast<std::string>(token), col);
                ++col;
            }
        }
    }
    Streams score_to_tokens(const Score& score, bool ids_only, bool apply,
                            const ControlIndexes& indexes) const override {
        constexpr auto name = "_score_to_tokens";
        nb::detail::ticket ticket(nb_trampoline, name, nb::detail::str_hash(name), false);
        if (!ticket.key.is_valid())
            return Base::score_to_tokens(score, ids_only, apply, indexes);
        auto output = nb_trampoline.base().attr(ticket.key)(python_score(score), indexes);
        auto streams = read_streams(*this, output, true);
        for (auto& stream : streams) {
            if (!ids_only)
                this->complete_sequence(stream);
            if (apply)
                this->encode_token_ids(stream);
            if (ids_only) {
                stream.events.clear();
                stream.ticks_bars.clear();
                stream.ticks_beats.clear();
            }
        }
        return streams;
    }
    nb::object base_encode(nb::object score, nb::object indexes) const override {
        return python_streams(
            Base::score_to_tokens(read_score(score), false, false, selected_controls(indexes)),
            this->combine_tracks());
    }
    Events create_global_events(const Score& score) const override {
        constexpr auto name = "_create_global_events";
        nb::detail::ticket ticket(nb_trampoline, name, nb::detail::str_hash(name), false);
        if (!ticket.key.is_valid())
            return Base::create_global_events(score);
        return read_events(*this, nb_trampoline.base().attr(ticket.key)(python_score(score)));
    }
    Events create_track_events(const Score& score, std::size_t idx) const override {
        constexpr auto name = "_create_track_events";
        nb::detail::ticket ticket(nb_trampoline, name, nb::detail::str_hash(name), false);
        if (!ticket.key.is_valid())
            return Base::create_track_events(score, idx);
        auto [bars, beats] = this->split_ticks(score);
        nb::list sections;
        for (std::size_t i = 0; i < score.time_signatures.size(); ++i) {
            auto& meter = score.time_signatures[i];
            int stop = i + 1 < score.time_signatures.size() ? score.time_signatures[i + 1].time
                                                            : score.end() + 1;
            sections.append(nb::make_tuple(stop, score.tpq() * 4 / meter.denominator));
        }
        auto tpb = nb::module_::import_("numpy").attr("asarray")(sections);
        auto output = nb_trampoline.base().attr(ticket.key)(
            python_score(score).attr("tracks")[idx], tpb, score.tpq(), bars, beats, nb::none());
        return read_events(*this, output);
    }
    nb::list base_track(nb::object track, nb::object tpb, int tpq) const override {
        auto input = nb::module_::import_("symusic").attr("Score")(
            "tpq"_a = tpq, "tracks"_a = nb::make_tuple(track));
        auto score = read_score(input);
        int start = 0;
        for (auto row : nb::iter(tpb)) {
            score.time_signatures.emplace_back(start, 4, tpq * 4 / nb::cast<int>(row[1]));
            start = nb::cast<int>(row[0]);
        }
        return editable(*this, Base::create_track_events(score, 0));
    }
    nb::list base_global(nb::object score) const override {
        return editable(*this, Base::create_global_events(read_score(score)));
    }
    Events attribute_events(const Score& score, std::size_t track, const std::vector<int>& bars,
                            const std::vector<int>& beats,
                            const std::map<int, std::vector<int>>& selected) const override {
        std::map<int, std::vector<int>> native;
        Events result;
        for (const auto& [index, requested] : selected) {
            if (index < 0)
                throw std::out_of_range("Unknown control");
            if (std::size_t(index) < this->attributes.size()) {
                native.emplace(index, requested);
                continue;
            }
            nb::gil_scoped_acquire acquire;
            if (std::size_t(index) >= this->attributes.size() + nb::len(custom))
                throw std::out_of_range("Unknown control");
            auto events = custom[index - this->attributes.size()].attr("compute")(
                python_score(score).attr("tracks")[track], score.tpq(), bars, beats, requested);
            auto extra = read_events(*this, events);
            result.insert(result.end(), extra.begin(), extra.end());
        }
        auto builtins = Base::attribute_events(score, track, bars, beats, native);
        builtins.insert(builtins.end(), result.begin(), result.end());
        return builtins;
    }
    void add_control(nb::object control) override {
        for (auto text : nb::iter(control.attr("tokens"))) {
            auto label = nb::cast<std::string>(text);
            this->add(label,
                      label.starts_with("ACBar") ? Kind::BarAttribute : Kind::TrackAttribute);
        }
        custom.append(control);
    }
    nb::list compute_control(int index, nb::object track, int tpq, const std::vector<int>& bars,
                             nb::object requested) const override {
        auto input = nb::module_::import_("symusic").attr("Score")(
            "tpq"_a = tpq, "tracks"_a = nb::make_tuple(track));
        std::vector<int> selected;
        if (!nb::isinstance<nb::bool_>(requested))
            selected = nb::cast<std::vector<int>>(requested);
        return editable(
            *this, Base::attribute_events(read_score(input), 0, bars, {}, {{index, selected}}));
    }
    Score tokens_to_score(const Streams& streams, const Programs& programs) const override {
        constexpr auto name = "_tokens_to_score";
        nb::detail::ticket ticket(nb_trampoline, name, nb::detail::str_hash(name), false);
        if (!ticket.key.is_valid())
            return Base::tokens_to_score(streams, programs);
        auto filled = streams;
        for (auto& stream : filled)
            this->complete_sequence(stream);
        return read_score(nb_trampoline.base().attr(ticket.key)(
            python_streams(filled, this->one_token_stream()), programs));
    }
    nb::object base_decode(nb::object streams, std::optional<Programs> programs) const override {
        return python_score(
            Base::tokens_to_score(read_streams(*this, streams), programs.value_or(Programs{})));
    }
    Events add_time_events(const Events& events, int tpq) const override {
        constexpr auto name = "_add_time_events";
        nb::detail::ticket ticket(nb_trampoline, name, nb::detail::str_hash(name), false);
        if (!ticket.key.is_valid())
            return Base::add_time_events(events, tpq);
        return read_events(*this,
                           nb_trampoline.base().attr(ticket.key)(editable(*this, events), tpq));
    }
    nb::list base_time_events(nb::list events, int tpq) const override {
        auto timed = Base::add_time_events(read_events(*this, events), tpq);
        if constexpr (std::is_base_of_v<CompoundTokenizer, Base>) {
            TokSequence seq;
            this->pack_rows(seq, timed, true);
            return rows(seq, editable(*this, timed));
        }
        return editable(*this, timed);
    }
};
/// Accept a beat.position.resolution string or three integers.
std::array<int, 3> read_duration(nb::object value) {
    if (nb::isinstance<nb::str>(value)) {
        auto builtins = nb::module_::import_("builtins");
        value = nb::list(builtins.attr("map")(builtins.attr("int"), value.attr("split")(".")));
    }
    return nb::cast<std::array<int, 3>>(value);
}
/// Parse the optional maximum note duration for MIDILike, including inside MMM.
MIDILike::Options read_midi_options(nb::object config) {
    MIDILike::Options options;
    if (!config.is_none()) {
        nb::object value = config.attr("additional_params").attr("get")("max_duration");
        if (!value.is_none())
            options.max_duration = read_duration(value);
    }
    return options;
}
/// Restore an artifact or translate Python options before C++ construction.
template <class Tokenizer>
Tokenizer make_tokenizer(nb::object config, nb::object params,
                         std::optional<int> max_bar = std::nullopt) {
    if (!params.is_none()) {
        auto path = nb::cast<std::filesystem::path>(params);
        try {
            return Tokenizer::load(path);
        } catch (const std::invalid_argument&) {
            // Python also accepts another untrained tokenizer's shared settings.
            config = nb::module_::import_("miditok._hub").attr("_other_config")(
                nb::type<Tokenizer>(), path);
            if (config.is_none())
                throw;
        }
    }
    auto settings = read_config(config);
    if constexpr (std::is_same_v<Tokenizer, REMI>)
        return REMI(std::move(settings), read_remi_options(config, max_bar));
    if constexpr (std::is_same_v<Tokenizer, PerTok>) {
        if (config.is_none())
            throw nb::value_error("PerTok requires ticks_per_quarter");
        auto get = config.attr("additional_params").attr("get");
        return PerTok(std::move(settings), {nb::cast<int>(get("ticks_per_quarter", 0)),
                                            nb::cast<bool>(get("use_microtiming", false)),
                                            nb::cast<double>(get("max_microtiming_shift", 0.)),
                                            nb::cast<int>(get("num_microtiming_bins", 0)),
                                            nb::cast<bool>(get("use_position_toks", false))});
    }
    if constexpr (std::is_same_v<Tokenizer, MIDILike>)
        return MIDILike(std::move(settings), read_midi_options(config));
    if constexpr (std::is_same_v<Tokenizer, MMM>) {
        if (settings.use_control_changes &&
            PyErr_WarnEx(PyExc_UserWarning, "MMM disables unsupported control changes.", 1) < 0)
            throw nb::python_error();
        auto name = config.is_none()
                        ? ""
                        : nb::cast<std::string>(
                              config.attr("additional_params").attr("get")("base_tokenizer", ""));
        MMM::Options options{MMM::parse_base(name)};
        if (options.base_tokenizer == MMM::Base::REMI)
            options.remi = read_remi_options(config);
        if (options.base_tokenizer == MMM::Base::MIDILike)
            options.midi_like = read_midi_options(config);
        return MMM(std::move(settings), options);
    }
    if constexpr (std::is_same_v<Tokenizer, Structured> ||
                  std::is_base_of_v<CompoundTokenizer, Tokenizer>) {
        if (settings.use_control_changes &&
            PyErr_WarnEx(PyExc_UserWarning,
                         "Control changes are not supported by this tokenizer. Disabling them.",
                         1) < 0)
            throw nb::python_error();
        if (settings.use_key_signatures &&
            PyErr_WarnEx(PyExc_UserWarning,
                         "Key signatures are not supported by this tokenizer. Disabling them.",
                         1) < 0)
            throw nb::python_error();
    }
    if constexpr (std::is_same_v<Tokenizer, CPWord>) {
        if (settings.use_time_signatures && settings.use_rests &&
            PyErr_WarnEx(PyExc_UserWarning, "CPWord may skip time signature changes during rests.",
                         1) < 0)
            throw nb::python_error();
    }
    if constexpr (std::is_same_v<Tokenizer, Octuple> || std::is_same_v<Tokenizer, MuMIDI>) {
        CompoundTokenizer::Options options;
        if (!config.is_none())
            options.max_bar_embedding =
                nb::cast<int>(config.attr("additional_params")
                                  .attr("get")("max_bar_embedding", options.max_bar_embedding));
        return Tokenizer(std::move(settings), options);
    }
    if constexpr (!std::is_same_v<Tokenizer, MMM> && !std::is_same_v<Tokenizer, PerTok>)
        return Tokenizer(std::move(settings));
}

/// Spawned PyTorch workers need the effective config, added IDs and trained model.
template <class T> void bind_pickle(nb::class_<T, MusicTokenizer, PyTokenizer<T>>& cls) {
    cls.def("__getstate__", [](const T& self) {
        const auto& native = dynamic_cast<const PyTokenizer<T>&>(self);
        std::vector<std::vector<std::string>> columns(self.num_vocabs());
        for (std::size_t col = 0; col < columns.size(); ++col)
            for (TokenId id = 0; id < self.vocab(col).size(); ++id)
                columns[col].push_back(self.id_to_token(id, col));
        return nb::make_tuple(config_object(self), columns, native.model_json);
    }, nb::sig("def __getstate__(self) -> tuple[TokenizerConfig, list[list[str]], str]"));
    cls.def("__setstate__", [](T* self, nb::tuple state) {
        auto config = nb::borrow<nb::object>(state[0]);
        auto* native = new (self) PyTokenizer<T>(make_tokenizer<T>(config, nb::none()));
        native->initialize();
        auto columns = nb::cast<std::vector<std::vector<std::string>>>(state[1]);
        for (std::size_t col = 0; col < columns.size(); ++col)
            for (std::size_t id = native->vocab(col).size(); id < columns[col].size(); ++id)
                native->add_to_vocab(columns[col][id], col);
        auto model = nb::cast<std::string>(state[2]);
        if (!model.empty())
            native->load_model(std::move(model));
    }, nb::sig("def __setstate__(self, state: tuple[TokenizerConfig, list[list[str]], str], /) -> None"));
}

/// Bind the shared Python constructor and equality checks for built-in tokenizers.
template <class Tokenizer> void bind_tokenizer(nb::module_& m, const char* name, const char* doc) {
    nb::class_<Tokenizer, MusicTokenizer, PyTokenizer<Tokenizer>> cls(m, name, doc);
    bind_pickle(cls);
    if constexpr (std::is_same_v<Tokenizer, PerTok>) {
        auto offsets = [](const PerTok& self) {
            return nb::module_::import_("numpy").attr("array")(self.microtiming_tick_values(),
                                                               "int32");
        };
        auto shifts = [](const PerTok& self) {
            return nb::module_::import_("numpy").attr("array")(self.timeshift_tick_values(),
                                                               "int64");
        };
        cls.def_prop_ro("tpq", [](const PerTok& self) { return self.options().ticks_per_quarter; },
                        "Ticks per quarter note on the PerTok grid.")
            .def_prop_ro("use_microtiming",
                         [](const PerTok& self) { return self.options().use_microtiming; },
                         "Whether to encode timing offsets from the grid.")
            .def_prop_ro("use_position_toks",
                         [](const PerTok& self) { return self.options().use_position_toks; },
                         "Whether position tokens mark locations within a bar.")
            .def_prop_ro("max_mt_shift",
                         [](const PerTok& self) {
                             return self.options().max_microtiming_shift *
                                    self.options().ticks_per_quarter;
                         }, "Maximum microtiming shift in ticks.")
            .def_prop_ro("min_timeshift", &PerTok::min_timeshift, docs::PerTok_min_timeshift)
            .def_prop_ro(
                "position_locations",
                [](const PerTok& self) -> nb::object {
                    if (!self.options().use_position_toks)
                        return nb::none();
                    return nb::cast(self.timeshift_tick_values());
                },
                "Position ticks within a bar, or None when position tokens are disabled.",
                nb::sig("def position_locations(self) -> list[int] | None"))
            .def_prop_ro("microtiming_tick_values", offsets, docs::PerTok_microtiming_tick_values,
                         nb::sig("def microtiming_tick_values(self) -> NDArray[int32]"))
            .def_prop_ro("timeshift_tick_values", shifts, docs::PerTok_timeshift_tick_values,
                         nb::sig("def timeshift_tick_values(self) -> NDArray[int64]"))
            .def("create_microtiming_tick_values", offsets, docs::PerTok_microtiming_tick_values,
                 nb::sig("def create_microtiming_tick_values(self) -> NDArray[int32]"))
            .def("create_timeshift_tick_values", shifts, docs::PerTok_timeshift_tick_values,
                 nb::sig("def create_timeshift_tick_values(self) -> NDArray[int64]"));
    }
    if constexpr (std::is_same_v<Tokenizer, BEAT> || std::is_same_v<Tokenizer, MMM>)
        cls.def(
            "_tokens_errors",
            [](const Tokenizer& self, const std::vector<std::string>& labels) {
                std::vector<TokenId> ids;
                ids.reserve(labels.size());
                for (const auto& label : labels)
                    ids.push_back(self.token_to_id(label));
                return self.count_errors(ids);
            },
            "tokens"_a,
            std::is_same_v<Tokenizer, BEAT> ? docs::BEAT_count_errors : docs::MMM_count_errors);
    if constexpr (std::is_same_v<Tokenizer, MMM>) {
        cls.def_prop_ro(
               "base_tokenizer",
               [](const MMM& self) {
                   // Give the snapshot its own Python hooks and keep the internal IDs immutable.
                   auto snapshot = []<class Base>(const Base& base) {
                       auto result = nb::inst_alloc(nb::type<Base>());
                       new (nb::inst_ptr<void>(result)) PyTokenizer<Base>(base);
                       nb::inst_mark_ready(result);
                       return result;
                   };
                   const auto& base = self.base_tokenizer();
                   if (auto remi = dynamic_cast<const REMI*>(&base))
                       return snapshot(*remi);
                   if (auto midi = dynamic_cast<const MIDILike*>(&base))
                       return snapshot(*midi);
                   return snapshot(dynamic_cast<const TSD&>(base));
               },
               docs::MMM_base_tokenizer, nb::sig("def base_tokenizer(self) -> MusicTokenizer"))
            .def(
                "split_tokseq_per_track",
                [](const MMM& self, nb::object seq, bool keep) {
                    auto input = read_streams(self, seq, true);
                    auto parts = self.split_tokseq_per_track(input.at(0), keep);
                    for (auto& part : parts)
                        self.complete_sequence(part);
                    return python_streams(parts, false);
                },
                "tokseq"_a, "keep_track_tokens"_a = false, docs::MMM_split_tokseq_per_track,
                nb::sig("def split_tokseq_per_track(self, tokseq: TokSequence, keep_track_tokens: "
                        "bool = False) -> list[TokSequence]"))
            .def(
                "encode",
                [](const MMM& self, nb::handle score, bool apply, bool prepared, nb::object indexes,
                   bool concatenate) {
                    return encode(self, score, false, apply, prepared, indexes, concatenate);
                },
                "score"_a, "encode_ids"_a = true, "no_preprocess_score"_a = false,
                "attribute_controls_indexes"_a = nb::none(), "concatenate_track_sequences"_a = true,
                docs::MMM_encode_tracks,
                nb::sig(
                    "def encode(self, score: Score[Tick] | str | PathLike[str], encode_ids: bool = "
                    "True, "
                    "no_preprocess_score: bool = False, attribute_controls_indexes: Mapping[int, "
                    "Mapping[int, Sequence[int] | bool]] | None = None, "
                    "concatenate_track_sequences: "
                    "bool = True) -> TokSequence | list[TokSequence]"))
            .def(
                "encode_ids",
                [](const MMM& self, nb::handle score, bool apply, bool prepared, nb::object indexes,
                   bool concatenate) {
                    return encode(self, score, true, apply, prepared, indexes, concatenate);
                },
                "score"_a, "apply_model"_a = true, "no_preprocess_score"_a = false,
                "attribute_controls_indexes"_a = nb::none(), "concatenate_track_sequences"_a = true,
                docs::MusicTokenizer_encode_ids,
                nb::sig(
                    "def encode_ids(self, score: Score[Tick] | str | PathLike[str], apply_model: "
                    "bool = True, "
                    "no_preprocess_score: bool = False, attribute_controls_indexes: Mapping[int, "
                    "Mapping[int, Sequence[int] | bool]] | None = None, "
                    "concatenate_track_sequences: "
                    "bool = True) -> NDArray[uint32] | list[NDArray[uint32]]"));
    }
    cls.def(
           "__init__",
           [](Tokenizer* self, nb::object config, nb::object params) {
               auto* tokenizer =
                   new (self) PyTokenizer<Tokenizer>(make_tokenizer<Tokenizer>(config, params));
               tokenizer->initialize();
           },
           "tokenizer_config"_a = nb::none(), "params"_a = nb::none(),
           nb::sig("def __init__(self, tokenizer_config: TokenizerConfig | None = None, params: "
                   "str | PathLike[str] | None = None) -> None"))
        .def(
            "__eq__",
            [](const Tokenizer& a, const Tokenizer& b) {
                if constexpr (std::is_same_v<Tokenizer, PerTok>)
                    if (a.options() != b.options())
                        return false;
                if constexpr (std::is_same_v<Tokenizer, MMM>)
                    if (config_object(a).attr("additional_params").not_equal(config_object(b).attr("additional_params")))
                        return false;
                if constexpr (std::is_same_v<Tokenizer, MIDILike>)
                    if (a.options().max_duration != b.options().max_duration)
                        return false;
                if constexpr (std::is_base_of_v<CompoundTokenizer, Tokenizer>)
                    if (a.max_bar_embedding() != b.max_bar_embedding())
                        return false;
                if (a.num_vocabs() != b.num_vocabs())
                    return false;
                for (std::size_t col = 0; col < a.num_vocabs(); ++col)
                    if (a.vocab(col) != b.vocab(col))
                        return false;
                return a.vocab_model() == b.vocab_model() &&
                       a.config().to_json() == b.config().to_json();
            },
            nb::is_operator(), nb::sig("def __eq__(self, other: object, /) -> bool"));
}
} // namespace
NB_MODULE(_core, m) {
    // Score.from_arrow consumes both structures synchronously and clears their release callbacks.
    nb::class_<symusic::ArrowBatch>(m, "_ArrowScore")
        .def("__arrow_c_array__", [](symusic::ArrowBatch& batch) {
            return nb::make_tuple(nb::capsule(&batch.schema.value, "arrow_schema"),
                                  nb::capsule(&batch.array.value, "arrow_array"));
        }, nb::sig("def __arrow_c_array__(self) -> tuple[object, object]"));

    m.def("augment_score", [](nb::object input, int pitch, int velocity, double duration,
                              Range velocity_range, bool ticks, double minimum, bool copy) {
        auto score = read_score(input);
        {
            nb::gil_scoped_release release;
            score = augment_score(std::move(score), pitch, velocity, duration,
                                  {velocity_range, ticks, minimum});
        }
        auto result = python_score(score);
        if (copy)
            return result;
        // Keep the Python score and track objects alive for callers holding references.
        auto tracks = input.attr("tracks");
        auto updated = result.attr("tracks");
        for (std::size_t i = 0; i < score.tracks.size(); ++i)
            tracks[i].attr("notes") = updated[i].attr("notes");
        return input;
    }, "score"_a, "pitch_offset"_a = 0, "velocity_offset"_a = 0, "duration_offset"_a = 0.,
    "velocity_range"_a = Range{1, 127}, "duration_in_ticks"_a = false, "min_duration"_a = 0.03125,
    "augment_copy"_a = true, docs::miditok_augment_score,
    nb::sig("def augment_score(score: Score[Tick], pitch_offset: int = 0, velocity_offset: int = 0, "
            "duration_offset: float = 0, velocity_range: tuple[int, int] = (1, 127), "
            "duration_in_ticks: bool = False, min_duration: float = 0.03125, "
            "augment_copy: bool = True) -> Score[Tick]"));
    m.def("augment_score_multiple_offsets",
        [](nb::object input, nb::object pitches, nb::object velocities, nb::object durations,
           bool combine, bool restrict_range, Range velocity_range, bool ticks, double minimum) {
            auto options = augmentation_options(pitches, velocities, durations, combine,
                                                restrict_range, velocity_range, ticks, minimum);
            auto score = read_score(input);
            std::vector<std::pair<AugmentationOffsets, Score>> variants;
            {
                nb::gil_scoped_release release;
                variants = augment_score_multiple_offsets(score, options);
            }
            nb::list result;
            for (const auto& [offsets, variant] : variants)
                result.append(nb::make_tuple(nb::make_tuple(offsets[0], offsets[1], offsets[2]),
                                             python_score(variant)));
            return result;
        }, "score"_a, "pitch_offsets"_a = nb::none(), "velocity_offsets"_a = nb::none(),
        "duration_offsets"_a = nb::none(), "all_offset_combinations"_a = false,
        "restrict_on_program_tessitura"_a = true, "velocity_range"_a = Range{1, 127},
        "duration_in_ticks"_a = false, "min_duration"_a = 0.03125,
        docs::miditok_augment_score_multiple_offsets,
        nb::sig("def augment_score_multiple_offsets(score: Score[Tick], pitch_offsets: Sequence[int] | None = None, "
                "velocity_offsets: Sequence[int] | None = None, duration_offsets: Sequence[float] | None = None, "
                "all_offset_combinations: bool = False, restrict_on_program_tessitura: bool = True, "
                "velocity_range: tuple[int, int] = (1, 127), duration_in_ticks: bool = False, "
                "min_duration: float = 0.03125) -> list[tuple[tuple[int, int, int], Score[Tick]]]"));
    m.def("augment_dataset",
        [](const std::filesystem::path& root, nb::object pitches, nb::object velocities,
           nb::object durations, bool combine, bool restrict_range, Range velocity_range, bool ticks,
           double minimum, std::optional<std::filesystem::path> output, bool copy, bool report,
           int workers) {
            auto options = augmentation_options(pitches, velocities, durations, combine,
                                                restrict_range, velocity_range, ticks, minimum);
            AugmentationDatasetOptions files{output.value_or(root), copy, report, workers};
            // Only ABC files need the optional Symusic Python converters.
            files.read_abc = read_abc;
            files.write_abc = [](const Score& score, const std::filesystem::path& path) {
                nb::gil_scoped_acquire acquire;
                python_score(score).attr("write_abc")(path);
            };
            std::size_t count;
            {
                nb::gil_scoped_release release;
                count = augment_dataset(root, options, files);
            }
            if (!count && PyErr_WarnEx(PyExc_UserWarning, "No supported music files found.", 1) < 0)
                throw nb::python_error();
        }, "data_path"_a, "pitch_offsets"_a = nb::none(), "velocity_offsets"_a = nb::none(),
        "duration_offsets"_a = nb::none(), "all_offset_combinations"_a = false,
        "restrict_on_program_tessitura"_a = true, "velocity_range"_a = Range{1, 127},
        "duration_in_ticks"_a = false, "min_duration"_a = 0.03125, "out_path"_a = nb::none(),
        "copy_original_in_new_location"_a = true, "save_data_aug_report"_a = true,
        "parallel_workers_size"_a = std::min(32u, std::thread::hardware_concurrency() + 4),
        docs::miditok_augment_dataset,
        nb::sig("def augment_dataset(data_path: str | PathLike[str], pitch_offsets: Sequence[int] | None = None, "
                "velocity_offsets: Sequence[int] | None = None, duration_offsets: Sequence[float] | None = None, "
                "all_offset_combinations: bool = False, restrict_on_program_tessitura: bool = True, "
                "velocity_range: tuple[int, int] = (1, 127), duration_in_ticks: bool = False, "
                "min_duration: float = 0.03125, out_path: str | PathLike[str] | None = None, "
                "copy_original_in_new_location: bool = True, save_data_aug_report: bool = True, "
                "parallel_workers_size: int = ...) -> None"));

    // Read just the fields needed for metadata queries. Exporting the entire
    // score through Arrow would also copy every note and controller.
    m.def("get_score_programs", [](nb::handle score) {
        Programs programs;
        for (auto track : nb::iter(score.attr("tracks")))
            programs.emplace_back(nb::cast<int>(track.attr("program")),
                                  nb::cast<bool>(track.attr("is_drum")));
        return programs;
    }, "score"_a, docs::miditok_get_score_programs,
    nb::sig("def get_score_programs(score: Score[Tick]) -> list[tuple[int, bool]]"));

    m.def("is_track_empty", [](nb::handle track, bool controls, bool pedals, bool bends) {
        auto empty = [&](const char* field) {
            nb::object events = track.attr(field);
            return nb::len(events) == 0;
        };
        return empty("notes") && (!controls || empty("controls")) &&
               (!bends || empty("pitch_bends")) && (!pedals || !nb::len(track.attr("pedals")()));
    }, "track"_a, "check_controls"_a = false, "check_pedals"_a = false,
    "check_pitch_bend"_a = false, docs::miditok_is_track_empty,
    nb::sig("def is_track_empty(track: Track[Tick], check_controls: bool = False, "
            "check_pedals: bool = False, check_pitch_bend: bool = False) -> bool"));

    m.def("compute_ticks_per_bar", [](nb::handle meter, int division) {
        return compute_ticks_per_bar({0, nb::cast<int>(meter.attr("numerator")),
                                     nb::cast<int>(meter.attr("denominator"))}, division);
    }, "time_sig"_a, "time_division"_a, docs::miditok_compute_ticks_per_bar,
    nb::sig("def compute_ticks_per_bar(time_sig: TimeSignature[Tick], time_division: int) -> int"));

    m.def("detect_chords",
          [](nb::object notes, nb::object sections, nb::handle maps, std::optional<int> program,
             bool root, int resolution, int offset, std::optional<Range> unknown, int limit) {
              if (limit < 5 && PyErr_WarnEx(PyExc_UserWarning,
                      "simul_notes_limit must be >= 5. Setting it to 5.", 1) < 0)
                  throw nb::python_error();
              if (!nb::hasattr(notes, "__arrow_c_array__")) {
                  auto symusic = nb::module_::import_("symusic");
                  notes = symusic.attr("EventList")(symusic.attr("Note"), notes);
              }
              if (nb::hasattr(sections, "tolist"))
                  sections = sections.attr("tolist")();
              auto ticks = nb::cast<std::vector<Range>>(sections);
              auto patterns = nb::cast<ChordMaps>(nb::list(maps.attr("items")()));
              auto events = read_arrow(notes, [&](const auto& schema, const auto& array) {
                  auto values =
                      symusic::events_from_arrow<symusic::Note<symusic::Tick>>(schema, array);
                  return detect_chords(values, ticks, patterns,
                                       {program, root, resolution, offset, unknown, limit});
              });
              return python_events(events);
          }, "notes"_a, "ticks_per_beat"_a, "chord_maps"_a, "program"_a = nb::none(),
          "specify_root_note"_a = true, "beat_res"_a = 4, "onset_offset"_a = 1,
          "unknown_chords_num_notes_range"_a = nb::none(), "simul_notes_limit"_a = 10,
          docs::miditok_detect_chords,
          nb::sig("def detect_chords(notes: Sequence[Note[Tick]], ticks_per_beat: ArrayLike, "
                  "chord_maps: Mapping[str, Sequence[int]], program: int | None = None, "
                  "specify_root_note: bool = True, beat_res: int = 4, onset_offset: int = 1, "
                  "unknown_chords_num_notes_range: tuple[int, int] | None = None, "
                  "simul_notes_limit: int = 10) -> list[Event]"));

    m.def("compute_ticks_per_beat", &compute_ticks_per_beat, "time_sig_denominator"_a,
          "time_division"_a, docs::miditok_compute_ticks_per_beat);
    m.def("_merge_tracks", [](nb::object input, bool effects, bool by_program) {
        auto score = read_score(input);
        merge_tracks(score, effects, by_program);
        return python_score(score);
    }, "score"_a, "effects"_a, "by_program"_a,
    nb::sig("def _merge_tracks(score: Score[Tick], effects: bool, by_program: bool) -> Score[Tick]"));
    m.def("merge_tracks_per_class",
          [](nb::object input, const std::optional<std::vector<int>>& classes,
             const std::optional<std::map<int, int>>& programs,
             const std::optional<std::map<int, int>>& limits,
             const std::optional<std::vector<int>>& valid, bool filter) {
              auto score = read_score(input);
              {
                  nb::gil_scoped_release release;
                  merge_tracks_per_class(score, classes, programs.value_or(std::map<int, int>{}),
                                         limits.value_or(std::map<int, int>{}), valid, filter);
              }
              input.attr("tracks") = python_score(score).attr("tracks");
          }, "score"_a, "classes_to_merge"_a = nb::none(), "new_program_per_class"_a = nb::none(),
          "max_num_of_tracks_per_inst_class"_a = nb::none(), "valid_programs"_a = nb::none(),
          "filter_pitches"_a = true, docs::miditok_merge_tracks_per_class,
          nb::sig("def merge_tracks_per_class(score: Score[Tick], classes_to_merge: Sequence[int] | None = None, "
                  "new_program_per_class: dict[int, int] | None = None, "
                  "max_num_of_tracks_per_inst_class: dict[int, int] | None = None, "
                  "valid_programs: Sequence[int] | None = None, filter_pitches: bool = True) -> None"));
    m.def("filter_dataset",
          [](const std::vector<std::filesystem::path>& paths, nb::object valid, bool remove) {
              std::function<bool(const Score&, const std::filesystem::path&)> predicate;
              if (!valid.is_none())
                  predicate = [&](const Score& score, const std::filesystem::path& path) {
                      nb::gil_scoped_acquire acquire;
                      return bool(nb::bool_(valid(python_score(score), path)));
                  };
              nb::gil_scoped_release release;
              return filter_dataset(paths, predicate, remove, read_abc);
          }, "files_paths"_a, "valid_fn"_a = nb::none(), "delete_invalid_files"_a = false,
          docs::miditok_filter_dataset,
          nb::sig("def filter_dataset(files_paths: Sequence[str | PathLike[str]], "
                  "valid_fn: Callable[[Score[Tick], Path], bool] | None = None, "
                  "delete_invalid_files: bool = False) -> list[Path]"));
    m.def("_fix_offsets_overlapping_notes", [](nb::object input) {
        auto score = read_score(input);
        fix_offsets_overlapping_notes(score.tracks.at(0));
        return python_score(score);
    }, nb::sig("def _fix_offsets_overlapping_notes(score: Score[Tick], /) -> Score[Tick]"));
    m.def("_remove_duplicated_notes", [](nb::object input, bool consider_duration) {
        auto score = read_score(input);
        remove_duplicated_notes(score.tracks.at(0), consider_duration);
        return python_score(score);
    }, nb::sig("def _remove_duplicated_notes(score: Score[Tick], consider_duration: bool, /) -> Score[Tick]"));
    m.def("_get_score_ticks_per_beat", [](nb::object score) {
        return get_score_ticks_per_beat(read_score(score));
    });
    m.def("num_bar_pos", [](const std::vector<TokenId>& ids, TokenId bar,
                            const std::vector<TokenId>& positions) {
        return num_bar_pos(ids, bar, {positions.begin(), positions.end()});
    }, "seq"_a, "bar_token_id"_a, "position_tokens_ids"_a,
          docs::miditok_num_bar_pos);
    m.def("get_num_notes_per_bar", [](nb::object input, bool independent) {
        nb::list result;
        for (auto& row : get_num_notes_per_bar(read_score(input), independent))
            result.append(independent ? nb::cast(row) : nb::cast(row.front()));
        return result;
    }, "score"_a, "tracks_indep"_a = false, docs::miditok_get_num_notes_per_bar,
    nb::sig("def get_num_notes_per_bar(score: Score[Tick], tracks_indep: bool = False) -> "
            "list[int] | list[list[int]]"));
    m.def("split_score_per_ticks", [](nb::object input, const std::vector<int>& ticks) {
        return python_scores(split_score_per_ticks(read_score(input), ticks));
    }, "score"_a, "ticks"_a, docs::miditok_split_score_per_ticks,
    nb::sig("def split_score_per_ticks(score: Score[Tick], ticks: Sequence[int]) -> list[Score[Tick]]"));
    m.def("split_score_per_note_density", [](nb::object input, int maximum, double average,
                                             int overlap, std::optional<int> minimum) {
        return python_scores(split_score_per_note_density(read_score(input), maximum, average,
                                                          overlap, minimum));
    }, "score"_a, "max_seq_len"_a, "average_num_tokens_per_note"_a, "num_overlap_bars"_a = 1,
    "min_seq_len"_a = nb::none(), docs::miditok_split_score_per_note_density,
    nb::sig("def split_score_per_note_density(score: Score[Tick], max_seq_len: int, "
            "average_num_tokens_per_note: float, num_overlap_bars: int = 1, "
            "min_seq_len: int | None = None) -> list[Score[Tick]]"));
    m.def("split_seq_in_subsequences", [](nb::object seq, int minimum, int maximum) {
        nb::list parts;
        for (auto [start, end] : subsequence_ranges(nb::len(seq), minimum, maximum))
            parts.append(seq[nb::slice(start, end, 1)]);
        return parts;
    }, "seq"_a, "min_seq_len"_a, "max_seq_len"_a, docs::miditok_split_seq_in_subsequences,
    nb::sig("def split_seq_in_subsequences(seq: Sequence[_T], min_seq_len: int, "
            "max_seq_len: int) -> list[Sequence[_T]]"));
    m.def("split_tokens_files_to_subsequences", &split_tokens_files_to_subsequences,
          "files_paths"_a, "out_dir"_a, "min_seq_len"_a, "max_seq_len"_a,
          "one_token_stream"_a = true, nb::call_guard<nb::gil_scoped_release>(),
          docs::miditok_split_tokens_files_to_subsequences,
          nb::sig("def split_tokens_files_to_subsequences(files_paths: Sequence[str | PathLike[str]], "
                  "out_dir: str | PathLike[str], min_seq_len: int, max_seq_len: int, "
                  "one_token_stream: bool = True) -> None"));
    m.def("_load_training_ids", [](const std::filesystem::path& path) {
        auto streams = MusicTokenizer::load_tokens(path);
        if (streams.size() != 1)
            throw nb::value_error("DatasetJSON requires one stream per file");
        return python_ids(streams.front());
    }, nb::sig("def _load_training_ids(path: str | PathLike[str], /) -> list[int] | list[list[int]]"));
    m.def("get_average_num_tokens_per_note",
          [](const MusicTokenizer& tokenizer, const std::vector<std::filesystem::path>& paths) {
              nb::gil_scoped_release release;
              return get_average_num_tokens_per_note(tokenizer, paths, read_abc);
          }, "tokenizer"_a, "files_paths"_a, docs::miditok_get_average_num_tokens_per_note,
          nb::sig("def get_average_num_tokens_per_note(tokenizer: MusicTokenizer, "
                  "files_paths: Sequence[str | PathLike[str]]) -> float"));
    m.def("split_files_for_training",
          [](std::vector<std::filesystem::path> paths, const MusicTokenizer& tokenizer,
             const std::filesystem::path& output, int maximum, std::optional<double> average,
             int overlap, std::optional<int> minimum, nb::object preprocess, int workers) {
              TrainingSplitOptions options{average, overlap, minimum, {}, workers, read_abc};
              if (!preprocess.is_none())
                  options.preprocessing_method = [&](Score score) {
                      nb::gil_scoped_acquire acquire;
                      return read_score(preprocess(python_score(score)));
                  };
              nb::gil_scoped_release release;
              return split_files_for_training(std::move(paths), tokenizer, output, maximum, options);
          }, "files_paths"_a, "tokenizer"_a, "save_dir"_a, "max_seq_len"_a,
          "average_num_tokens_per_note"_a = nb::none(), "num_overlap_bars"_a = 1,
          "min_seq_len"_a = nb::none(), "preprocessing_method"_a = nb::none(),
          "parallel_workers_size"_a = std::min(32u, std::thread::hardware_concurrency() + 4),
          docs::miditok_split_files_for_training,
          nb::sig("def split_files_for_training(files_paths: Sequence[str | PathLike[str]], "
                  "tokenizer: MusicTokenizer, save_dir: str | PathLike[str], max_seq_len: int, "
                  "average_num_tokens_per_note: float | None = None, num_overlap_bars: int = 1, "
                  "min_seq_len: int | None = None, preprocessing_method: Callable[[Score[Tick]], "
                  "Score[Tick]] | None = None, parallel_workers_size: int = ...) -> list[Path]"));
    m.def("split_score_per_beats", [](nb::object input, int maximum, int minimum) {
        return python_scores(split_score_per_beats(read_score(input), maximum, minimum));
    }, "score"_a, "max_num_beats"_a, "min_num_beats"_a = 1,
    docs::miditok_split_score_per_beats,
    nb::sig("def split_score_per_beats(score: Score[Tick], max_num_beats: int, "
            "min_num_beats: int = 1) -> list[Score[Tick]]"));
    m.def("split_score_per_tracks", [](nb::object input) {
        return python_scores(split_score_per_tracks(read_score(input)));
    }, "score"_a, docs::miditok_split_score_per_tracks,
    nb::sig("def split_score_per_tracks(score: Score[Tick]) -> list[Score[Tick]]"));
    m.def("_merge_scores", [](nb::iterable inputs, std::optional<std::vector<int>> offsets) {
        std::vector<Score> scores;
        for (auto input : inputs)
            scores.push_back(read_score(input));
        return python_score(merge_scores(std::move(scores), offsets));
    }, nb::sig("def _merge_scores(scores: Iterable[Score[Tick]], offsets: Sequence[int] | None, /) -> Score[Tick]"));
    m.def(
        "_split_ticks",
        [](nb::object score, bool only_notes_onsets) {
            return MusicTokenizer::split_ticks(read_score(score), only_notes_onsets);
        },
        "score"_a, "only_notes_onsets"_a = true);
    // All three entry points use read_streams to interpret token inputs.
    const std::string token_input =
        "TokSequence | Sequence[TokSequence] | Sequence[str] | Sequence[int] | "
        "Sequence[Sequence[int]] | Sequence[Sequence[Sequence[int]]] | NDArray[uint32] | "
        "Sequence[NDArray[uint32]]";
    nb::class_<MusicTokenizer, PyTokenizer<REMI>>(m, "MusicTokenizer", docs::MusicTokenizer)
        .def(
            "__init__",
            [](MusicTokenizer* self, nb::object config) {
                auto* tokenizer =
                    new (self) PyTokenizer<REMI>(make_tokenizer<REMI>(config, nb::none()));
                tokenizer->initialize();
            },
            "tokenizer_config"_a = nb::none(),
            nb::sig("def __init__(self, tokenizer_config: TokenizerConfig | None = None) -> None"))
        .def("_create_base_vocabulary",
             [](const MusicTokenizer& self) {
                 nb::list fields;
                 for (std::size_t col = 0; col < self.num_vocabs(); ++col) {
                     nb::list tokens;
                     for (TokenId i = self.config().special_tokens.size();
                          i < self.vocab(col).size(); ++i)
                         tokens.append(self.id_to_token(i, col));
                     fields.append(tokens);
                 }
                 return self.num_vocabs() == 1 ? nb::borrow<nb::list>(fields[0]) : fields;
             },
             nb::sig("def _create_base_vocabulary(self) -> list[str] | list[list[str]]"))
        .def(
            "_score_to_tokens",
            [](const MusicTokenizer& self, nb::object score, nb::object indexes) {
                return dynamic_cast<const PythonHooks&>(self).base_encode(score, indexes);
            },
            "score"_a, "attribute_controls_indexes"_a = nb::none(),
            nb::sig("def _score_to_tokens(self, score: Score[Tick], attribute_controls_indexes: "
                    "Mapping[int, Mapping[int, Sequence[int] | bool]] | None = None) -> "
                    "TokSequence | list[TokSequence]"))
        .def("_create_global_events",
             [](const MusicTokenizer& self, nb::object score) {
                 return dynamic_cast<const PythonHooks&>(self).base_global(score);
             },
             nb::sig("def _create_global_events(self, score: Score[Tick], /) -> list[Event]"))
        .def(
            "_create_track_events",
            [](const MusicTokenizer& self, nb::object track, nb::object tpb, int tpq, nb::object,
               nb::object, nb::object) {
                return dynamic_cast<const PythonHooks&>(self).base_track(track, tpb, tpq);
            },
            "track"_a, "ticks_per_beat"_a, "time_division"_a, "ticks_bars"_a, "ticks_beats"_a,
            "attribute_controls_indexes"_a = nb::none(),
            nb::sig("def _create_track_events(self, track: Track[Tick], ticks_per_beat: ArrayLike, "
                    "time_division: int, ticks_bars: Sequence[int], ticks_beats: Sequence[int], "
                    "attribute_controls_indexes: Mapping[int, Sequence[int] | bool] | None = None) "
                    "-> list[Event]"))
        .def(
            "_tokens_to_score",
            [](const MusicTokenizer& self, nb::object tokens, std::optional<Programs> programs) {
                return dynamic_cast<const PythonHooks&>(self).base_decode(tokens, programs);
            },
            "tokens"_a, "programs"_a = nb::none(),
            nb::sig("def _tokens_to_score(self, tokens: TokSequence | list[TokSequence], programs: "
                    "Sequence[tuple[int, bool]] | None = None) -> Score[Tick]"))
        .def(
            "_add_time_events",
            [](const MusicTokenizer& self, nb::list events, int tpq) {
                return dynamic_cast<const PythonHooks&>(self).base_time_events(events, tpq);
            },
            nb::sig("def _add_time_events(self, events: list[Event], tpq: int) -> list[Event] | "
                    "list[list[Event]]"))
        .def("add_attribute_control",
             [](MusicTokenizer& self, nb::object control) {
                 dynamic_cast<PythonHooks&>(self).add_control(control);
             },
             "Register a custom attribute control and add its tokens to the vocabulary.",
             nb::sig("def add_attribute_control(self, control: AttributeControl, /) -> None"))
        .def("_compute_control",
             [](const MusicTokenizer& self, int i, nb::object track, int tpq,
                const std::vector<int>& bars, nb::object selected) {
                 return dynamic_cast<const PythonHooks&>(self).compute_control(i, track, tpq, bars,
                                                                               selected);
             }, nb::sig("def _compute_control(self, index: int, track: Track[Tick], tpq: int, "
                        "bars: Sequence[int], selected: Sequence[int] | bool, /) -> list[Event]"))
        .def_prop_ro("one_token_stream", &MusicTokenizer::one_token_stream,
                     docs::MusicTokenizer_one_token_stream)
        .def_prop_ro(
            "vocab",
            [](const MusicTokenizer& self) {
                auto proxy = nb::module_::import_("types").attr("MappingProxyType");
                nb::list columns;
                for (std::size_t col = 0; col < self.num_vocabs(); ++col) {
                    nb::dict mapping;
                    for (TokenId id = 0; id < self.vocab(col).size(); ++id)
                        mapping[nb::cast(self.id_to_token(id, col))] = id;
                    columns.append(proxy(mapping));
                }
                return self.num_vocabs() == 1 ? nb::borrow<nb::object>(columns[0])
                                              : nb::object(columns);
            },
            docs::MusicTokenizer_vocab,
            nb::sig("def vocab(self) -> Mapping[str, int] | list[Mapping[str, int]]"))
        .def(
            "__call__",
            [](nb::object self, nb::object obj, nb::args args, nb::kwargs kwargs) {
                const bool is_score = nb::hasattr(obj, "__arrow_c_array__") ||
                                      nb::hasattr(obj, "instruments") ||
                                      nb::isinstance<nb::str>(obj) ||
                                      nb::hasattr(obj, "__fspath__");
                return self.attr(is_score ? "encode" : "decode")(obj, *args, **kwargs);
            },
            "Encode a score or MIDI path, or decode a token sequence.",
            nb::sig("def __call__(self, obj: object, /, *args, **kwargs) -> Score[Tick] | "
                    "TokSequence | list[TokSequence]"))
        .def("__len__", &MusicTokenizer::vocab_size, docs::MusicTokenizer_vocab_size)
        .def_prop_ro(
            "len",
            [](const MusicTokenizer& self) -> nb::object {
                if (self.num_vocabs() == 1)
                    return nb::int_(self.vocab_size());
                nb::list sizes;
                for (std::size_t col = 0; col < self.num_vocabs(); ++col)
                    sizes.append(self.vocab(col).size());
                return sizes;
            },
            "Return the size of each field vocabulary or a single flat vocabulary size.",
            nb::sig("def len(self) -> int | list[int]"))
        .def(
            "__getitem__",
            [](const MusicTokenizer& self, const std::string& label) {
                for (std::size_t field = 1; field < self.num_vocabs(); ++field)
                    if (!self.vocab(field).contains(label))
                        throw nb::value_error("Use tokenizer[field, label] for a compound token");
                return self.token_to_id(label);
            },
            docs::MusicTokenizer_token_to_id)
        .def(
            "__getitem__",
            [](const MusicTokenizer& self, TokenId id) {
                if (self.num_vocabs() != 1)
                    throw nb::type_error("Use tokenizer[field, id] for a compound token");
                return self.id_to_token(id);
            },
            docs::MusicTokenizer_id_to_token)
        .def("__getitem__",
             [](const MusicTokenizer& self, std::pair<std::size_t, std::string> key) {
                 return self.token_to_id(key.second, key.first);
             }, docs::MusicTokenizer_token_to_id)
        .def("__getitem__",
             [](const MusicTokenizer& self, std::pair<std::size_t, TokenId> key) {
                 return self.id_to_token(key.second, key.first);
             }, docs::MusicTokenizer_id_to_token)
        .def("add_to_vocab", &MusicTokenizer::add_to_vocab, "token"_a, "vocab_idx"_a = 0,
             docs::MusicTokenizer_add_to_vocab)
        .def_prop_ro("config", &config_object, docs::MusicTokenizer_config,
                     nb::sig("def config(self) -> TokenizerConfig"))
        .def_prop_ro("time_division", &MusicTokenizer::time_division,
                     docs::MusicTokenizer_time_division)
        .def_prop_ro("_note_on_off", &MusicTokenizer::uses_note_on_off,
                     docs::MusicTokenizer_uses_note_on_off)
        .def_prop_ro("default_tempo", &MusicTokenizer::initial_tempo,
                     docs::MusicTokenizer_initial_tempo)
        .def_static("_time_token_to_ticks", [](nb::object duration, int ticks_per_beat) {
            return MusicTokenizer::time_token_to_ticks(read_duration(duration), ticks_per_beat);
        }, "token_duration"_a, "ticks_per_beat"_a, docs::MusicTokenizer_time_token_to_ticks)
        .def_prop_ro("velocities", &MusicTokenizer::velocity_bins,
                     docs::MusicTokenizer_velocity_bins)
        .def_prop_ro("tempos", &MusicTokenizer::tempo_bins,
                     docs::MusicTokenizer_tempo_bins)
        .def_prop_ro("pitch_bends", &MusicTokenizer::bend_bins,
                     docs::MusicTokenizer_bend_bins)
        .def_prop_ro("control_change_values", &MusicTokenizer::control_bins,
                     docs::MusicTokenizer_control_bins)
        .def_prop_ro("time_signatures", &MusicTokenizer::meters,
                     docs::MusicTokenizer_meters)
        .def_prop_ro(
            "attribute_controls",
            [](const MusicTokenizer& self) {
                return nb::module_::import_("miditok.attribute_controls")
                    .attr("_controls")(nb::find(&self), self.attribute_controls(),
                                       dynamic_cast<const PythonHooks&>(self).custom);
            },
            docs::MusicTokenizer_attribute_controls,
            nb::sig("def attribute_controls(self) -> list[AttributeControl]"))
        .def_prop_ro("is_trained", &MusicTokenizer::is_trained,
                     docs::MusicTokenizer_is_trained)
        .def_prop_ro("_model_name", &MusicTokenizer::trained_model_name,
                     docs::MusicTokenizer_trained_model_name)
        .def_prop_ro("vocab_model", &MusicTokenizer::vocab_model,
                     docs::MusicTokenizer_vocab_model)
        .def_prop_ro("vocab_size", &MusicTokenizer::vocab_size,
                     docs::MusicTokenizer_vocab_size)
        .def_prop_ro("is_multi_voc",
                     [](const MusicTokenizer& self) { return self.num_vocabs() > 1; },
                     "Whether each compound field has its own vocabulary.")
        .def_prop_ro("vocab_types_idx",
                     [](const MusicTokenizer& self) {
                         auto indices = self.vocab_types_idx();
                         if (!self.row_width())
                             for (auto type : {"Velocity", "Duration", "Tempo"})
                                 if (indices.contains(type))
                                     indices[type] -= int(self.num_vocabs());
                         return indices;
                     }, docs::MusicTokenizer_vocab_types_idx)
        .def_prop_ro("io_format",
                     [](const MusicTokenizer& self) {
                         if (self.num_vocabs() > 1)
                             return self.one_token_stream() ? nb::make_tuple("T", "C")
                                                            : nb::make_tuple("I", "T", "C");
                         return self.one_token_stream() ? nb::make_tuple("T")
                                                        : nb::make_tuple("I", "T");
                     },
                     "Stream axes in order. I indexes instruments, T time steps and C compound fields.",
                     nb::sig("def io_format(self) -> tuple[str, ...]"))
        .def_prop_ro("special_tokens",
                     [](const MusicTokenizer& self) { return self.config().special_tokens; },
                     "Special token labels in vocabulary order.")
        .def_prop_ro("special_tokens_ids",
                     [](const MusicTokenizer& self) {
                         std::vector<TokenId> ids;
                         for (auto& token : self.config().special_tokens)
                             ids.push_back(self.token_to_id(token));
                         return ids;
                     }, "Base IDs in the same order as special_tokens.")
        .def_prop_ro("pad_token_id",
                     [](const MusicTokenizer& self) { return self.token_to_id("PAD_None"); },
                     "Base ID of the padding token.")
        .def("token_ids_of_type", &MusicTokenizer::token_ids_of_type, "token_type"_a,
             "vocab_id"_a = 0, docs::MusicTokenizer_token_ids_of_type)
        .def(
            "token_id_type",
            [](const MusicTokenizer& self, TokenId id, std::size_t col) {
                const auto& label = self.id_to_token(id, col);
                return label.substr(0, label.find('_'));
            },
            "id_"_a, "vocab_id"_a = 0, "Return the token type for a base ID in a given field.")
        .def_static(
            "_adjust_time_to_tpb",
            [](nb::ndarray<nb::numpy, int, nb::ndim<1>, nb::c_contig> times, nb::object sections,
               bool sorted_times) {
                MusicTokenizer::adjust_time_to_tpb(
                    {times.data(), times.size()},
                    nb::cast<std::vector<Range>>(sections.attr("tolist")()), sorted_times);
                return times;
            },
            "times_arr"_a.noconvert(), "resampling_factors"_a, nb::kw_only(),
            "sorted_times"_a = true, docs::MusicTokenizer_adjust_time_to_tpb)
        .def(
            "preprocess_score",
            [](const MusicTokenizer& self, nb::handle input) {
                auto score = read_score(input);
                {
                    nb::gil_scoped_release release;
                    score = self.preprocess_score(score);
                }
                return python_score(score);
            },
            "score"_a, docs::MusicTokenizer_preprocess_score,
            nb::sig("def preprocess_score(self, score: Score[Tick]) -> Score[Tick]"))
        .def(
            "encode",
            [](const MusicTokenizer& self, nb::handle score, bool apply, bool prepared,
               nb::object indexes) { return encode(self, score, false, apply, prepared, indexes); },
            "score"_a, "encode_ids"_a = true, "no_preprocess_score"_a = false,
            "attribute_controls_indexes"_a = nb::none(), docs::MusicTokenizer_encode,
            nb::sig("def encode(self, score: Score[Tick] | str | PathLike[str], encode_ids: bool = "
                    "True, no_preprocess_score: bool = False, attribute_controls_indexes: "
                    "Mapping[int, Mapping[int, Sequence[int] | bool]] | None = None) -> "
                    "TokSequence | list[TokSequence]"))
        .def(
            "encode_ids",
            [](const MusicTokenizer& self, nb::handle score, bool apply, bool prepared,
               nb::object indexes) { return encode(self, score, true, apply, prepared, indexes); },
            "score"_a, "apply_model"_a = true, "no_preprocess_score"_a = false,
            "attribute_controls_indexes"_a = nb::none(), docs::MusicTokenizer_encode_ids,
            nb::sig("def encode_ids(self, score: Score[Tick] | str | PathLike[str], apply_model: "
                    "bool = True, no_preprocess_score: bool = False, attribute_controls_indexes: "
                    "Mapping[int, Mapping[int, Sequence[int] | bool]] | None = None) -> "
                    "NDArray[uint32] | list[NDArray[uint32]] | list[list[int]]"))
        .def("decode", &decode, "tokens"_a, "programs"_a = nb::none(), "output_path"_a = nb::none(),
             docs::MusicTokenizer_decode,
             nb::sig(("def decode(self, tokens: " + token_input +
                      ", programs: Sequence[tuple[int, bool]] | None = None, output_path: str | "
                      "PathLike[str] | None = None) -> Score[Tick]").c_str()))
        .def(
            "tokens_errors",
            [](const MusicTokenizer& self, nb::object tokens) -> nb::object {
                auto streams = read_streams(self, tokens);
                nb::list errors;
                for (auto& stream : streams)
                    errors.append(self.tokens_errors(stream));
                if (nb::isinstance<nb::list>(tokens) && nb::len(tokens) && nb::hasattr(tokens[0], "ids"))
                    return errors;
                if (streams.size() == 1 &&
                    (self.one_token_stream() || nb::hasattr(tokens, "ids") ||
                     (nb::hasattr(tokens, "ndim") &&
                      nb::cast<int>(tokens.attr("ndim")) == (self.row_width() == 1 ? 1 : 2)) ||
                     (nb::len(tokens) && (nb::isinstance<nb::str>(tokens[0]) ||
                                          nb::isinstance<nb::int_>(tokens[0])))))
                    return errors[0];
                return errors;
            },
            "tokens"_a, docs::MusicTokenizer_tokens_errors,
            nb::sig(("def tokens_errors(self, tokens: " + token_input +
                     ") -> float | list[float]").c_str()))
        .def("train", &train, "vocab_size"_a, "model"_a = nb::none(), "files_paths"_a = nb::none(),
             "iterator"_a = nb::none(), "kwargs"_a, docs::MusicTokenizer_train,
             nb::sig("def train(self, vocab_size: int, model: str | None = None, "
                     "files_paths: Iterable[str | PathLike[str]] | None = None, "
                     "iterator: Iterable[TokSequence | Sequence[TokSequence] | Sequence[int] | "
                     "NDArray[uint32] | str | list[str]] | None = None, **kwargs) -> None"))
        .def(
            "encode_token_ids",
            [](const MusicTokenizer& self, nb::object seq) { transform_ids(self, seq, true); },
            "seq"_a, docs::MusicTokenizer_encode_token_ids,
            nb::sig("def encode_token_ids(self, seq: TokSequence | list[TokSequence]) -> None"))
        .def(
            "decode_token_ids",
            [](const MusicTokenizer& self, nb::object seq) { transform_ids(self, seq, false); },
            "seq"_a, docs::MusicTokenizer_decode_token_ids,
            nb::sig("def decode_token_ids(self, seq: TokSequence | list[TokSequence]) -> None"))
        .def(
            "complete_sequence",
            [](const MusicTokenizer& self, nb::object input, bool bytes) {
                auto stream = read_streams(self, input).at(0);
                self.complete_sequence(stream);
                input.attr("tokens") = rows(stream, nb::cast<nb::list>(nb::cast(stream.tokens)));
                if (!nb::len(nb::object(input.attr("ids"))))
                    input.attr("ids") = python_ids(stream);
                if (bytes && stream.width == 1)
                    input.attr("bytes") = byte_values(stream.ids, true);
            },
            "seq"_a, "complete_bytes"_a = false, docs::MusicTokenizer_complete_sequence,
            nb::sig("def complete_sequence(self, seq: TokSequence, complete_bytes: bool = False) -> None"))
        .def(
            "_ids_to_bytes",
            [](const MusicTokenizer&, const std::vector<TokenId>& ids, bool join) {
                return byte_values(ids, join);
            },
            "ids"_a, "as_one_str"_a = false)
        .def("_bytes_to_tokens",
             [](const MusicTokenizer& self, nb::handle bytes) {
                 std::vector<std::string> tokens;
                 for (auto id : symbol_ids(bytes))
                     tokens.push_back(self.id_to_token(id));
                 return tokens;
             })
        .def("_tokens_to_ids",
             [](const MusicTokenizer& self, nb::object labels) {
                 if (!nb::len(labels))
                     return nb::list();
                 return python_ids(read_streams(self, labels).at(0));
             })
        .def_prop_ro(
            "_vocab_base", [](nb::object self) { return self.attr("vocab"); },
            nb::sig("def _vocab_base(self) -> Mapping[str, int] | list[Mapping[str, int]]"))
        .def_prop_ro("_vocab_base_id_to_byte",
                     [](const MusicTokenizer& self) {
                         nb::dict result;
                         for (TokenId i = 0; i < self.vocab().size(); ++i)
                             result[nb::int_(i)] = byte_values({i}, true);
                         return result;
                     }, nb::sig("def _vocab_base_id_to_byte(self) -> dict[int, str]"))
        .def_prop_ro("_vocab_base_byte_to_token",
                     [](const MusicTokenizer& self) {
                         nb::dict result;
                         for (auto& [label, id] : self.vocab())
                             result[byte_values({id}, true)] = label;
                         return result;
                     }, nb::sig("def _vocab_base_byte_to_token(self) -> dict[str, str]"))
        .def("tokenize_dataset", [](const MusicTokenizer& self, nb::object input,
                                     const std::filesystem::path& output, bool overwrite,
                                     nb::object validate, std::optional<bool> programs,
                                     bool verbose, int workers) {
            std::vector<std::filesystem::path> paths;
            if (nb::isinstance<nb::str>(input) || nb::hasattr(input, "__fspath__"))
                paths.push_back(nb::cast<std::filesystem::path>(input));
            else
                paths = nb::cast<std::vector<std::filesystem::path>>(input);
            TokenizationDatasetOptions options{{}, workers, read_abc};
            if (!validate.is_none())
                options.validation_fn = [&](const Score& score) {
                    nb::gil_scoped_acquire acquire;
                    return bool(nb::bool_(validate(python_score(score))));
                };
            if (verbose)
                options.on_missing = [](const std::filesystem::path& path) {
                    nb::gil_scoped_acquire acquire;
                    if (PyErr_WarnFormat(PyExc_UserWarning, 1, "File not found: %S", nb::cast(path).ptr()) < 0)
                        throw nb::python_error();
                };
            std::size_t count;
            {
                nb::gil_scoped_release release;
                count = self.tokenize_dataset(paths, output, overwrite, programs, options);
            }
            if (verbose && !count && PyErr_WarnEx(PyExc_UserWarning, "No music file found.", 1) < 0)
                throw nb::python_error();
        }, "files_paths"_a, "out_dir"_a, "overwrite_mode"_a = true,
        "validation_fn"_a = nb::none(), "save_programs"_a = nb::none(), "verbose"_a = true,
        "parallel_workers_size"_a = std::min(32u, std::thread::hardware_concurrency() + 4),
        docs::MusicTokenizer_tokenize_dataset,
        nb::sig("def tokenize_dataset(self, files_paths: str | PathLike[str] | Sequence[str | PathLike[str]], "
                "out_dir: str | PathLike[str], overwrite_mode: bool = True, "
                "validation_fn: Callable[[Score[Tick]], bool] | None = None, save_programs: bool | None = None, "
                "verbose: bool = True, parallel_workers_size: int = ...) -> None"))
        .def("save", &MusicTokenizer::save, "out_path"_a, docs::MusicTokenizer_save,
             nb::sig("def save(self, out_path: str | PathLike[str]) -> None"))
        .def(
            "save_tokens",
            [](const MusicTokenizer& self, nb::object input, const std::filesystem::path& path,
               nb::object programs, nb::kwargs metadata) {
                if (!programs.is_none())
                    metadata["programs"] = programs;
                auto json = nb::module_::import_("json").attr("dumps")(metadata);
                self.save_tokens(read_streams(self, input), path, nb::cast<std::string>(json));
            },
            "tokens"_a, "path"_a, "programs"_a = nb::none(), "kwargs"_a,
            docs::MusicTokenizer_save_tokens,
            nb::sig(("def save_tokens(self, tokens: " + token_input +
                     ", path: str | PathLike[str], programs: Sequence[tuple[int, bool]] | None = "
                     "None, **kwargs) -> None").c_str()))
        .def(
            "load_tokens",
            [](const MusicTokenizer& self, const std::filesystem::path& path,
               bool raw) -> nb::object {
                if (raw) {
                    auto contents = nb::module_::import_("pathlib").attr("Path")(path).attr(
                        "read_text")("encoding"_a = "utf-8");
                    return nb::module_::import_("json").attr("loads")(contents);
                }
                return python_streams(self.load_tokens(path), self.one_token_stream());
            },
            "path"_a, "raw"_a = false, docs::MusicTokenizer_load_tokens,
            nb::sig("def load_tokens(self, path: str | PathLike[str], raw: bool = False) -> "
                    "TokSequence | "
                    "list[TokSequence] | dict[str, object]"));

    bind_tokenizer<CPWord>(m, "CPWord", docs::CPWord);
    bind_tokenizer<Octuple>(m, "Octuple", docs::Octuple);
    bind_tokenizer<MuMIDI>(m, "MuMIDI", docs::MuMIDI);
    bind_tokenizer<MMM>(m, "MMM", docs::MMM);
    bind_tokenizer<BEAT>(m, "BEAT", docs::BEAT);
    bind_tokenizer<PerTok>(m, "PerTok", docs::PerTok);
    bind_tokenizer<TSD>(m, "TSD", docs::TSD);
    bind_tokenizer<MIDILike>(m, "MIDILike", docs::MIDILike);
    bind_tokenizer<Structured>(m, "Structured", docs::Structured);

    nb::class_<REMI, MusicTokenizer, PyTokenizer<REMI>> remi(m, "REMI", docs::REMI);
    bind_pickle(remi);
    remi.def(
            "__init__",
            [](REMI* self, nb::object config, std::optional<int> max_bar, nb::object params) {
                auto* tokenizer = new (self) PyTokenizer<REMI>(make_tokenizer<REMI>(config, params, max_bar));
                tokenizer->initialize();
            },
            "tokenizer_config"_a = nb::none(), "max_bar_embedding"_a = nb::none(),
            "params"_a = nb::none(),
            nb::sig("def __init__(self, tokenizer_config: TokenizerConfig | None = None, "
                    "max_bar_embedding: int | None = None, params: str | PathLike[str] | None = "
                    "None) -> None"))
        .def(
            "__eq__",
            [](const REMI& a, const REMI& b) {
                return a.vocab() == b.vocab() && a.vocab_model() == b.vocab_model() &&
                       a.config().to_json() == b.config().to_json() &&
                       a.options().add_trailing_bars == b.options().add_trailing_bars;
            },
            nb::is_operator(), nb::sig("def __eq__(self, other: object, /) -> bool"));
}
