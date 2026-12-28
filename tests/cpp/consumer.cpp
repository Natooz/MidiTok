#include <algorithm>
#include <miditok/miditok.h>
#include <stdexcept>

/// Exercise the same per-stream customization as the Python Phrase subclass.
class Phrase : public miditok::REMI {
  public:
    Phrase() : REMI({}, {}, DeferInitialization{}) { initialize_vocabulary(); }

  protected:
    void create_base_vocabulary() override {
        REMI::create_base_vocabulary();
        add_to_vocab("Phrase_Start");
    }
    miditok::Events add_time_events(const miditok::Events& events, int tpq) const override {
        auto result = REMI::add_time_events(events, tpq);
        result.insert(result.begin(), miditok::TokenEvent{token_to_id("Phrase_Start"), 0});
        return result;
    }
};

int main(int argc, char** argv) {
    if (argc != 2)
        throw std::runtime_error("Expected a MIDI path");
    miditok::TokenizerConfig config;
    config.pitch_range = {60, 62};
    config.beat_res = {{{0, 2}, 2}};
    config.num_velocities = 2;
    config.use_pitchdrum_tokens = false;
    config.use_time_signatures = false;
    miditok::REMI tokenizer(config);
    miditok::Score score(480);
    auto& notes = score.tracks.emplace_back("Piano").notes;
    notes.emplace_back(0, 480, 60, 64);
    notes.emplace_back(2160, 240, 62, 120);
    const std::vector<std::string> vocabulary{
        "PAD_None",       "BOS_None",       "EOS_None",       "MASK_None",      "Bar_None",
        "Pitch_60",       "Pitch_61",       "Pitch_62",       "Velocity_63",    "Velocity_127",
        "Duration_0.1.2", "Duration_1.0.2", "Duration_1.1.2", "Duration_2.0.2", "Position_0",
        "Position_1",     "Position_2",     "Position_3",     "Position_4",     "Position_5",
        "Position_6",     "Position_7"};
    if (tokenizer.vocab().size() != vocabulary.size())
        throw std::runtime_error("Vocabulary size");
    for (std::size_t id = 0; id < vocabulary.size(); ++id)
        if (tokenizer.id_to_token(id) != vocabulary[id] ||
            tokenizer.token_to_id(vocabulary[id]) != id)
            throw std::runtime_error("Vocabulary order");

    const miditok::TokSequence expected{.ids = {4, 14, 5, 8, 11, 4, 15, 7, 9, 10}};
    const auto full = tokenizer.encode(score);
    const auto fast = tokenizer.encode_ids(score);
    if (full.size() != 1 || full[0].ids != expected.ids || fast.size() != 1 ||
        fast[0].ids != expected.ids || !fast[0].tokens.empty() || !fast[0].events.empty() ||
        full[0].events[5].time != 8)
        throw std::runtime_error("Reference IDs or events");
    auto decoded = tokenizer.decode({expected});
    using Note = symusic::Note<symusic::Tick>;
    if (decoded.tpq() != 2 || decoded.note_count() != 2 ||
        decoded.tracks.at(0).notes.at(0) != Note(0, 2, 60, 63) ||
        decoded.tracks.at(0).notes.at(1) != Note(9, 1, 62, 127))
        throw std::runtime_error("Decoded notes");

    const auto shifted = miditok::augment_score(score, 2, 10, -0.5);
    if (shifted.tracks[0].notes[0] != Note(0, 240, 62, 74) ||
        shifted.tracks[0].notes[1] != Note(2160, 15, 64, 127) ||
        score.tracks[0].notes[1] != Note(2160, 240, 62, 120))
        throw std::runtime_error("Score augmentation or input mutation");
    const auto variants = miditok::augment_score_multiple_offsets(
        score, {.pitch_offsets = {2}, .velocity_offsets = {10}, .duration_offsets = {-0.5},
                .all_offset_combinations = true});
    if (variants.size() != 7 || variants.back().first != miditok::AugmentationOffsets{2, 10, -240} ||
        variants.back().second.tracks[0].notes != shifted.tracks[0].notes)
        throw std::runtime_error("Combined augmentation offsets");

    std::filesystem::create_directories("dataset");
    score.write_midi("dataset/song.mid");
    const auto files = miditok::augment_dataset(
        "dataset", {.duration_offsets = {-0.5}}, {.out_path = "dataset/augmented"});
    const auto shortened = miditok::Score::read_midi("dataset/augmented/song#d-240.mid");
    if (files != 1 || shortened.tracks.at(0).notes.at(1) != Note(2160, 15, 62, 120))
        throw std::runtime_error("Dataset augmentation");

    const std::vector<std::filesystem::path> inputs{"dataset/song.mid",
                                                   "dataset/augmented/song#d-240.mid"};
    auto valid = miditok::filter_dataset(inputs, [](const auto& source, const auto& path) {
        return path.filename() == "song.mid" && source.tracks.at(0).notes.at(0).duration == 480;
    });
    if (valid.size() != 1 || valid.front() != inputs.front())
        throw std::runtime_error("Dataset filter");
    tokenizer.tokenize_dataset(inputs, "tokens", true, false,
        {.validation_fn = [](const auto& source) {
             return source.tracks.at(0).notes.at(0).duration == 480;
         },
         .parallel_workers_size = 2});
    if (tokenizer.load_tokens("tokens/song.json").at(0).ids != expected.ids ||
        std::filesystem::exists("tokens/augmented/song#d-240.json"))
        throw std::runtime_error("Dataset validation and encoding");

    auto orchestra = score;
    orchestra.tracks.emplace_back("Piano 2", 1).notes.emplace_back(0, 480, 1, 80);
    orchestra.tracks.emplace_back("Guitar", 24);
    miditok::merge_tracks_per_class(orchestra, std::vector<int>{0}, {{0, 2}}, {},
                                    std::vector<int>{0, 1});
    if (orchestra.tracks.size() != 1 || orchestra.tracks[0].program != 2 ||
        orchestra.tracks[0].name != "Piano / Piano 2" || orchestra.note_count() != 2)
        throw std::runtime_error("Instrument grouping or pitch filtering");

    auto& drums = orchestra.tracks.emplace_back("Drums", 8, true);
    drums.controls.emplace_back(0, 64, 127);
    drums.controls.emplace_back(100, 64, 0);
    if (miditok::get_score_programs(orchestra) != miditok::Programs{{2, false}, {8, true}} ||
        !miditok::is_track_empty(drums) || miditok::is_track_empty(drums, true) ||
        miditok::is_track_empty(drums, false, true))
        throw std::runtime_error("Track programs or controller-only tracks");
    if (miditok::compute_ticks_per_bar({0, 6, 8}, 481) != 1440)
        throw std::runtime_error("Bar duration");

    // At the meter change the onset tolerance drops from 120 to 60 ticks.
    const std::vector<Note> triads{{0, 480, 60, 80}, {80, 480, 64, 80}, {80, 480, 67, 80},
                                   {960, 480, 60, 80}, {1040, 480, 64, 80}, {1040, 480, 67, 80}};
    const auto chords = miditok::detect_chords(triads, {{960, 480}, {1600, 240}},
                                                config.chord_maps, {.program = 24});
    if (chords.size() != 1 || chords[0].time != 0 || chords[0].program != 24 ||
        std::get<std::string>(chords[0].value) != "C:maj" ||
        std::get<std::string>(chords[0].desc) != "(0, 4, 7)")
        throw std::runtime_error("Chord detection across meters");

    const auto parts = miditok::split_score_per_ticks(score, {1920});
    const auto bars = miditok::split_score_per_note_density(score, 5, 5, 0);
    if (parts.size() != 2 || bars.size() != 2 ||
        parts[1].tracks.at(0).notes.at(0) != Note(240, 240, 62, 120) ||
        bars[1].tracks.at(0).notes != parts[1].tracks.at(0).notes)
        throw std::runtime_error("Split score at bar boundary");
    const auto training = miditok::split_files_for_training(
        {"dataset/song.mid"}, tokenizer, "chunks", 5, {.num_overlap_bars = 0});
    if (training.size() != 2 || miditok::Score::read_midi(training[1]).markers.at(0).text !=
                                    "miditok: chunk 1/1")
        throw std::runtime_error("Training chunk markers");
    const auto blocks = miditok::split_seq_in_subsequences(expected, 2, 4);
    if (blocks.size() != 3 || blocks.back().ids != std::vector<miditok::TokenId>{9, 10})
        throw std::runtime_error("Minimum sequence length");

    score.tracks.emplace_back("Guitar", 24).notes.emplace_back(0, 480, 61, 64);
    config.use_programs = true;
    // Ignored tracks must neither reserve a program's position nor sort a chord.
    auto chord = score;
    chord.tracks.back().notes.emplace_back(0, 240, 60, 64);
    miditok::REMI combined_remi(config);
    const auto chord_ids = combined_remi.encode_ids(chord).at(0).ids;
    chord.tracks.emplace(chord.tracks.begin(), "Bank", 24)->controls.emplace_back(0, 0, 0);
    chord.tracks.emplace_back("Out of range", 24).notes.emplace_back(0, 120, 10, 64);
    if (combined_remi.encode_ids(chord).at(0).ids != chord_ids)
        throw std::runtime_error("Ignored tracks changed combined event order");

    for (bool combined : {true, false}) {
        config.one_token_stream_for_programs = combined;
        miditok::REMI multi(config);
        const auto streams = multi.encode_ids(score);
        const auto sequences = multi.encode(score);
        if (streams.size() != (combined ? 1 : 2) || multi.decode(streams).tracks.size() != 2)
            throw std::runtime_error("Stream mode");
        for (std::size_t i = 0; i < streams.size(); ++i)
            if (streams[i].ids != sequences.at(i).ids)
                throw std::runtime_error("Stream IDs");
    }
    miditok::MMM mmm(config, {.base_tokenizer = miditok::MMM::Base::TSD});
    const auto joined = mmm.encode_ids(score);
    const auto tracks = mmm.encode_tracks(score);
    const auto split = mmm.split_tokseq_per_track(joined.at(0), true);
    if (joined.size() != 1 || tracks.size() != 2 || split.size() != 2 ||
        tracks[0].ids != split[0].ids || tracks[1].ids != split[1].ids ||
        tracks[0].tokens.front() != "Track_Start" || tracks[1].tokens.back() != "Track_End" ||
        mmm.decode(joined).tracks.size() != 2)
        throw std::runtime_error("MMM track boundaries");

    miditok::Score performance(120);
    auto& played = performance.tracks.emplace_back("Piano").notes;
    played.emplace_back(34, 40, 60, 64);
    played.emplace_back(473, 40, 61, 64);
    auto grids = config;
    grids.beat_res = {{{0, 4}, 4}, {{0, 2}, 3}};
    grids.use_velocities = grids.use_programs = false;
    miditok::PerTok pertok(grids, {.ticks_per_quarter = 120,
                                   .use_microtiming = true,
                                   .max_microtiming_shift = 0.125,
                                   .num_microtiming_bins = 30});
    const auto performance_tokens = pertok.encode(performance).at(0);
    const std::vector<std::string> expected_performance{
        "TimeShift_0.30.120", "Pitch_60", "MicroTiming_4", "Duration_0.40.120",
        "Bar_None", "Pitch_61", "MicroTiming_-7", "Duration_0.40.120"};
    const auto decoded_performance = pertok.decode(pertok.encode_ids(performance));
    if (performance_tokens.tokens != expected_performance || decoded_performance.tpq() != 120 ||
        decoded_performance.tracks.at(0).notes.at(1).time != 473)
        throw std::runtime_error("PerTok signed offsets");

    miditok::REMI defaults;
    const auto real = defaults.encode_ids(argv[1]);
    if (real.size() != 1 || real[0].ids.size() != 6036 ||
        real[0].ids != defaults.encode(argv[1]).at(0).ids ||
        defaults.decode(real).note_count() != 1661)
        throw std::runtime_error("POP909_008");

    miditok::TokenizerConfig expressive;
    expressive.use_chords = true;
    expressive.use_control_changes = true;
    expressive.control_change_numbers = {1};
    expressive.use_rests = true;
    expressive.use_pitch_intervals = true;
    miditok::Score triad(480);
    auto& track = triad.tracks.emplace_back("Piano");
    for (int note : {60, 64, 67})
        track.notes.emplace_back(0, 480, note, 80);
    track.notes.emplace_back(2400, 480, 69, 80);
    track.controls.emplace_back(0, 1, 80);
    miditok::REMI extended(expressive);
    auto stream = extended.encode(triad).at(0);
    for (const auto& label :
         {"Chord_maj", "ControlChange_1-82", "PitchIntervalChord_4", "Rest_4.0.2"})
        if (std::find(stream.tokens.begin(), stream.tokens.end(), label) == stream.tokens.end())
            throw std::runtime_error(label);
    if (extended.tokens_errors(stream) != 0 || extended.decode({stream}).note_count() != 4)
        throw std::runtime_error("Expressive sequence");
    miditok::TSD tsd;
    miditok::MIDILike midi({}, {.max_duration = std::array{1, 0, 8}});
    miditok::Structured structured;
    miditok::BEAT beat;
    for (const miditok::MusicTokenizer* flat :
         std::array<const miditok::MusicTokenizer*, 4>{&tsd, &midi, &structured, &beat}) {
        const auto sequences = flat->encode(triad);
        if (flat->encode_ids(triad).at(0).ids != sequences.at(0).ids ||
            flat->tokens_errors(sequences.at(0)) != 0 ||
            flat->decode(sequences).note_count() != 4)
            throw std::runtime_error("Flat tokenization");
    }
    midi.save("midi_like.json");
    if (miditok::MIDILike::load("midi_like.json").options().max_duration !=
        midi.options().max_duration)
        throw std::runtime_error("Maximum duration");

    miditok::CPWord cp(expressive);
    miditok::Octuple octuple({}, {.max_bar_embedding = 8});
    miditok::MuMIDI mumidi;
    for (auto* pooled : std::array<const miditok::CompoundTokenizer*, 3>{&cp, &octuple, &mumidi}) {
        auto packed = pooled->encode_ids(triad);
        const auto& seq = packed.at(0);
        const auto full = pooled->encode(triad).at(0);
        if (!seq.tokens.empty() || !seq.events.empty() || seq.ids != full.ids ||
            seq.row_offsets != full.row_offsets || seq.width != pooled->row_width() ||
            pooled->tokens_errors(seq) != 0 || pooled->decode(packed).note_count() != 4)
            throw std::runtime_error("Compound encoding");
        std::size_t offset = 0;
        for (std::size_t i = 0; i < seq.size(); ++i) {
            auto row = seq.row(i);
            for (std::size_t col = 0; col < row.size(); ++col)
                if (pooled->id_to_token(row[col], col) != full.tokens.at(offset++))
                    throw std::runtime_error("Field lookup");
        }
        if (offset != seq.ids.size())
            throw std::runtime_error("Incomplete rows");
    }
    const auto variable = mumidi.encode_ids(triad).at(0);
    if (variable.row(0).size() != 3 || variable.row(3).size() != 5)
        throw std::runtime_error("MuMIDI variable row width");
    // Native callers can supply offsets that a nested Python list cannot represent.
    auto malformed = variable;
    for (const auto end : {std::size_t{0}, variable.ids.size() + 1}) {
        malformed.row_offsets[1] = end;
        try {
            mumidi.tokens_errors(malformed);
            throw std::runtime_error("Validation accepted invalid row offsets");
        } catch (const std::invalid_argument&) {
        }
        try {
            mumidi.decode({malformed});
            throw std::runtime_error("Decoding accepted invalid row offsets");
        } catch (const std::invalid_argument&) {
        }
    }
    const auto rows = miditok::split_seq_in_subsequences(variable, 1, 3);
    if (rows.size() < 2 || rows[1].row(0).size() != 5 ||
        !std::ranges::equal(rows[1].row(0), variable.row(3)))
        throw std::runtime_error("MuMIDI split row offsets");
    const auto phrase = octuple.add_to_vocab("Phrase_Start", 0);
    octuple.save("octuple.json");
    const auto restored_octuple = miditok::Octuple::load("octuple.json");
    if (restored_octuple.token_to_id("Phrase_Start", 0) != phrase ||
        restored_octuple.max_bar_embedding() != 8)
        throw std::runtime_error("Octuple vocabulary");

    Phrase custom;
    const miditok::MusicTokenizer& base = custom;
    if (base.encode_ids(triad).at(0).ids.at(0) != base.token_to_id("Phrase_Start"))
        throw std::runtime_error("Time event override");

    // Both base and learned IDs must survive saving the tokenizer and the stream.
    const auto check_artifacts = [&](bool trained) {
        const auto streams = defaults.encode_ids(argv[1]);
        defaults.save("remi.json");
        defaults.save_tokens(streams, "tokens.json");
        const auto loaded = miditok::REMI::load("remi.json");
        auto restored = loaded.load_tokens("tokens.json");
        if (restored.at(0).are_ids_encoded != trained ||
            loaded.encode_ids(argv[1]).at(0).ids != restored.at(0).ids ||
            loaded.decode(restored).note_count() != 1661)
            throw std::runtime_error("REMI artifacts");
        if (trained && restored.at(0).ids.size() >= real.at(0).ids.size())
            throw std::runtime_error("Learned sequence");
        loaded.decode_token_ids(restored.at(0));
        if (restored.at(0).ids != real.at(0).ids)
            throw std::runtime_error("Model expansion");
    };
    check_artifacts(false);

#ifdef TEST_MODELS
    // The source can reuse its storage immediately after each call to the sink.
    miditok::REMI streamed(tokenizer.config());
    streamed.train(vocabulary.size() + 8, "BPE",
                   [&](const miditok::MusicTokenizer::TrainingSink& emit) {
                       emit(expected);
                       emit(expected);
                   },
                   {.min_frequency = 2, .max_token_length = 2});
    auto compressed = expected;
    streamed.encode_token_ids(compressed);
    if (compressed.ids.size() >= expected.ids.size())
        throw std::runtime_error("Streaming frequency counts");
    for (const auto& [piece, id] : streamed.vocab_model())
        if (piece.size() > 2)
            throw std::runtime_error("BPE token length");
    streamed.decode_token_ids(compressed);
    if (compressed.ids != expected.ids)
        throw std::runtime_error("Streaming model expansion");

    for (const auto* model : {"BPE", "Unigram", "WordPiece"}) {
        defaults.train(defaults.vocab().size() + 64, model,
                       std::vector<std::filesystem::path>{argv[1]});
        check_artifacts(true);
    }
#endif
}
