#pragma once
#include <array>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <span>
#include <string>
#include <symusic/score.h>
#include <unordered_map>
#include <variant>
#include <vector>

namespace miditok {
using Score = symusic::Score<symusic::Tick>;
using Track = Score::track_type;
using TokenId = std::uint32_t;
using Range = std::pair<int, int>;
/// Preserve declaration order for overlapping PerTok grids and equal-distance ties.
using Resolution = std::vector<std::pair<Range, int>>;
using Programs = std::vector<std::pair<int, bool>>;
/// Chord qualities and semitone intervals in matching order.
using ChordMaps = std::vector<std::pair<std::string, std::vector<int>>>;
using ControlIndexes = std::map<int, std::map<int, std::vector<int>>>;
using ABCReader = Score (*)(const std::filesystem::path&);
using ABCWriter = void (*)(const Score&, const std::filesystem::path&);

namespace abc {
#ifdef MIDITOK_WITH_ABC
/// Read a self-contained ABC file through Symusic's abc2midi companion.
Score read(const std::filesystem::path& path);
/// Convert a score through Symusic's midi2abc companion before writing the ABC file.
void write(const Score& score, const std::filesystem::path& path);
inline constexpr ABCReader reader = read;
inline constexpr ABCWriter writer = write;
#else
inline constexpr ABCReader reader = nullptr;
inline constexpr ABCWriter writer = nullptr;
#endif
} // namespace abc

/// Velocity bounds are inclusive. Duration offsets and the minimum use the same unit.
struct AugmentationLimits {
    Range velocity_range{1, 127};
    bool duration_in_ticks = false;
    double min_duration = 0.03125;
};

/// Requested shifts for one score or a directory of scores.
struct AugmentationOptions {
    std::vector<int> pitch_offsets, velocity_offsets;
    std::vector<double> duration_offsets;
    bool all_offset_combinations = false, restrict_on_program_tessitura = true;
    AugmentationLimits limits;
};

/// Destination and worker settings for dataset augmentation. A host may supply
/// ABC converters alongside the built-in MIDI reader and writer.
struct AugmentationDatasetOptions {
    std::filesystem::path out_path;
    bool copy_original_in_new_location = true, save_data_aug_report = true;
    int parallel_workers_size = 1;
    ABCReader read_abc = abc::reader;
    ABCWriter write_abc = abc::writer;
};

/// Shift pitches in semitones, clip shifted velocities and shorten or extend notes.
/// Durations use quarter notes unless duration_in_ticks is true. Negative shifts
/// respect min_duration. Only velocity changes apply to drums. Throws if a shifted
/// pitch leaves MIDI range. Python's augment_copy=False updates the input score.
Score augment_score(Score score, int pitch_offset = 0, int velocity_offset = 0,
                    double duration_offset = 0, AugmentationLimits limits = {});

using AugmentationOffsets = std::array<int, 3>;
/// Return independent scores paired with (semitones, velocity, duration ticks).
/// Filter pitch shifts by each program's range or by MIDI limits. Request
/// all_offset_combinations to include pairs and triples as well as single shifts.
std::vector<std::pair<AugmentationOffsets, Score>>
augment_score_multiple_offsets(const Score& score, const AugmentationOptions& options);

/// Augment a music directory recursively, preserving relative paths. Write variants
/// such as song#p2_v5_d-240.mid beside the originals or under out_path. Optionally
/// copy originals and write data_augmentation_report.txt. C++ returns the number
/// of input files found. Python warns when the directory contains no music.
std::size_t augment_dataset(const std::filesystem::path& data_path,
                            const AugmentationOptions& options,
                            const AugmentationDatasetOptions& files = {});

/// Return (program, is_drum) in track order, preserving drum kit numbers.
Programs get_score_programs(const Score& score);
/// Check notes and optionally controls, closed CC64 pedal intervals or pitch bends.
/// Lyrics do not count. The controls check includes CC64 messages.
bool is_track_empty(const Track& track, bool check_controls = false, bool check_pedals = false,
                    bool check_pitch_bend = false);
/// Merge tracks in place, optionally grouping by program with all drums together.
void merge_tracks(Score& score, bool effects = true, bool by_program = false);
/// Merge selected General MIDI families in place. Keep only valid_programs first
/// (drums use -1 and class 16). Per-class limits retain the most populated tracks.
/// Apply pitch filtering after assigning each merged track its target program.
void merge_tracks_per_class(Score& score,
                            const std::optional<std::vector<int>>& classes_to_merge = std::nullopt,
                            const std::map<int, int>& new_program_per_class = {},
                            const std::map<int, int>& max_num_of_tracks_per_inst_class = {},
                            const std::optional<std::vector<int>>& valid_programs = std::nullopt,
                            bool filter_pitches = true);
/// Trim overlapping notes of the same pitch in onset order.
void fix_offsets_overlapping_notes(Track& track);
/// Drop adjacent notes with equal onsets and pitches, optionally comparing durations.
void remove_duplicated_notes(Track& track, bool consider_duration = false);
/// Return ticks per denominator-defined beat at the given ticks per quarter.
int compute_ticks_per_beat(int time_sig_denominator, int time_division);
/// Return ticks per bar, rounding down to whole ticks per beat before multiplying.
int compute_ticks_per_bar(const symusic::TimeSignature<symusic::Tick>& time_sig, int time_division);
/// Return exclusive end ticks and ticks per beat for successive meter sections.
std::vector<Range> get_score_ticks_per_beat(const Score& score);

/// Count bar tokens and return the zero-based position within the last bar.
Range num_bar_pos(const std::vector<TokenId>& ids, TokenId bar, const std::set<TokenId>& positions);
/// Count note onsets per bar, optionally keeping separate counts for each track.
std::vector<std::vector<int>> get_num_notes_per_bar(const Score& score, bool tracks_indep);
/// Split at increasing tick boundaries. Reset each chunk to tick zero and keep
/// the full duration of notes that start inside it.
std::vector<Score> split_score_per_ticks(const Score& score, const std::vector<int>& ticks);
/// Estimate lengths from note onsets and cut at bars, optionally overlapping them.
/// The last chunk must reach min_seq_len (a quarter of max_seq_len by default).
std::vector<Score> split_score_per_note_density(const Score& score, int max_seq_len,
                                               double average_num_tokens_per_note,
                                               int num_overlap_bars = 1,
                                               std::optional<int> min_seq_len = std::nullopt);
/// Split into local timelines at beat boundaries without cutting sustained notes.
std::vector<Score> split_score_per_beats(const Score& score, int max_beats, int min_beats = 1);
/// Copy global events into one score per track.
std::vector<Score> split_score_per_tracks(const Score& score);
/// Combine scores with equal resolution. Without offsets, append tracks in parallel.
/// With offsets, concatenate corresponding tracks at the supplied chunk starts.
Score merge_scores(std::vector<Score> scores,
                   const std::optional<std::vector<int>>& offsets = std::nullopt);

/// Shared quantization settings. Pitch limits are inclusive and beat ranges are half-open.
struct TokenizerConfig {
    Range pitch_range{21, 109}, drums_pitch_range{27, 88};
    Resolution beat_res{{{0, 4}, 8}, {{4, 12}, 4}},
        beat_res_rest{{{0, 1}, 8}, {{1, 2}, 4}, {{2, 12}, 2}};
    int num_velocities = 32;
    std::vector<std::string> special_tokens{"PAD", "BOS", "EOS", "MASK"};
    bool use_velocities = true, use_pitchdrum_tokens = true, use_time_signatures = true;
    bool use_programs = false, one_token_stream_for_programs = true, program_changes = false;
    bool remove_duplicated_notes = false, use_pitch_intervals = false;
    int max_pitch_interval = 16;
    double pitch_intervals_max_time_dist = 1, default_note_duration = 0.5;
    static std::vector<int> all_programs();
    std::vector<int> programs = all_programs(), use_note_duration_programs = all_programs();
    bool use_chords = false, chord_tokens_with_root_note = false;
    std::optional<Range> chord_unknown;
    ChordMaps chord_maps{
        {"min", {0, 3, 7}},          {"maj", {0, 4, 7}},         {"dim", {0, 3, 6}},
        {"aug", {0, 4, 8}},          {"sus2", {0, 2, 7}},        {"sus4", {0, 5, 7}},
        {"7dom", {0, 4, 7, 10}},     {"7min", {0, 3, 7, 10}},    {"7maj", {0, 4, 7, 11}},
        {"7halfdim", {0, 3, 6, 10}}, {"7dim", {0, 3, 6, 9}},     {"7aug", {0, 4, 8, 11}},
        {"9maj", {0, 4, 7, 10, 14}}, {"9min", {0, 4, 7, 10, 13}}};
    bool use_rests = false, use_tempos = false, log_tempos = false;
    int num_tempos = 32;
    std::pair<double, double> tempo_range{40, 250};
    bool delete_equal_successive_tempo_changes = false,
         delete_equal_successive_time_sig_changes = false;
    std::vector<std::pair<int, std::vector<int>>> time_signature_range{{8, {3, 12, 6}},
                                                                       {4, {5, 6, 3, 2, 1, 4}}};
    bool use_key_signatures = false, use_sustain_pedals = false, sustain_pedal_duration = false;
    bool use_pitch_bends = false, use_control_changes = false;
    std::array<int, 3> pitch_bend_range{-8192, 8191, 32};
    int control_change_n_bins = 32;
    std::set<int> control_change_numbers{
        0,  1,  2,  4,  5,  6,  7,  8,  10,  11,  32,  33,  34,  36,  37,  38,  39,  40,
        42, 43, 64, 65, 66, 67, 68, 69, 70,  71,  72,  73,  74,  75,  76,  77,  78,  84,
        88, 91, 92, 93, 94, 95, 96, 97, 100, 101, 120, 121, 122, 123, 124, 125, 126, 127};
    bool ac_polyphony_track = false, ac_polyphony_bar = false, ac_pitch_class_bar = false;
    bool ac_note_density_track = false, ac_note_density_bar = false, ac_note_duration_bar = false;
    bool ac_note_duration_track = false, ac_repetition_track = false;
    int ac_polyphony_min = 1, ac_polyphony_max = 6, ac_note_density_bar_max = 18;
    int ac_note_density_track_min = 0, ac_note_density_track_max = 18;
    int ac_repetition_track_num_consec_bars = 4, ac_repetition_track_num_bins = 10;
    std::string encode_ids_split = "bar";
    /// Exchange configuration with the Python adapter and saved artifacts.
    std::string to_json() const;
    static TokenizerConfig from_json(const std::string& data);
};

/// One token with its musical time, instrument and optional debug information.
struct Event {
    std::string type_;
    std::variant<int, double, std::string> value;
    int time = -1;
    std::optional<int> program = 0;
    std::variant<int, std::string> desc = 0;
};

/// Chord onset tolerance is onset_offset / beat_res beats. Unknown chord sizes
/// use a half-open range, e.g. (3, 6) for three to five notes.
struct ChordDetectionOptions {
    std::optional<int> program;
    bool specify_root_note = true;
    int beat_res = 4, onset_offset = 1;
    std::optional<Range> unknown_chords_num_notes_range;
    int simul_notes_limit = 10;
};

/// Detect three- to five-note chords in notes sorted by onset then pitch.
/// The first note is the root. The first matching interval pattern wins.
/// Supply (exclusive end tick, ticks per beat) sections covering all onsets.
/// Set unknown_chords_num_notes_range to a half-open range to include unmatched
/// sizes. The onset tolerance is onset_offset / beat_res beats. The minimum
/// lookahead is five. Omit program to leave the returned chord events unassigned.
std::vector<Event> detect_chords(std::span<const symusic::Note<symusic::Tick>> notes,
                                const std::vector<Range>& ticks_per_beat,
                                const ChordMaps& chord_maps,
                                const ChordDetectionOptions& options = {});

/// Owned IDs for one stream, with labels, events and split points for full encodings.
struct TokSequence {
    std::vector<TokenId> ids;
    std::vector<std::string> tokens;
    std::vector<Event> events;
    std::vector<int> ticks_bars, ticks_beats;
    bool are_ids_encoded = false;
    std::size_t width = 1;
    std::vector<std::size_t> row_offsets;
    /// True if the numbered bar vocabulary could not represent the whole score.
    bool truncated = false;
    /// Number of time steps. Width zero denotes variable-width rows with a final end offset.
    std::size_t size() const;
    /// Borrow the contiguous IDs at one time step. Throws for invalid row boundaries.
    std::span<const TokenId> row(std::size_t step) const;
};

/// Numeric event used by the native pipeline. A pitch carries its release tick.
struct TokenEvent {
    TokenId id;
    int time, program = 0, end = 0;
};
using Events = std::vector<TokenEvent>;

/// Half-open slice boundaries for sequences of arbitrary Python or C++ elements.
std::vector<Range> subsequence_ranges(std::size_t length, int min_seq_len, int max_seq_len);
/// Split IDs by time step, keeping a final block of at least min_seq_len steps.
/// Compound rows stay intact. Python also accepts sliceable sequences.
std::vector<TokSequence> split_seq_in_subsequences(const TokSequence& seq, int min_seq_len,
                                                  int max_seq_len);
/// Save one token file per subsequence, preserving metadata and learned-ID flags.
/// Set one_token_stream to false to process each track independently.
void split_tokens_files_to_subsequences(const std::vector<std::filesystem::path>& files,
                                        const std::filesystem::path& out_dir, int min_seq_len,
                                        int max_seq_len, bool one_token_stream = true);

class MusicTokenizer;
/// Return readable paths in input order. The optional predicate receives the
/// original score and path. Only delete malformed or rejected files when requested.
std::vector<std::filesystem::path> filter_dataset(
    const std::vector<std::filesystem::path>& files_paths,
    const std::function<bool(const Score&, const std::filesystem::path&)>& valid_fn = {},
    bool delete_invalid_files = false, ABCReader read_abc = abc::reader);

/// Callbacks run on the processing threads. A host can provide an ABC reader.
struct TokenizationDatasetOptions {
    std::function<bool(const Score&)> validation_fn;
    int parallel_workers_size = 1;
    ABCReader read_abc = abc::reader;
    std::function<void(const std::filesystem::path&)> on_missing;
};

/// Mean encoded steps per retained note across nonempty scores or independent tracks.
double get_average_num_tokens_per_note(const MusicTokenizer& tokenizer,
                                        const std::vector<std::filesystem::path>& files,
                                        ABCReader read_abc = abc::reader);

/// Options for bar-aligned training chunks. Callbacks run on the workers.
struct TrainingSplitOptions {
    std::optional<double> average_num_tokens_per_note;
    int num_overlap_bars = 1;
    std::optional<int> min_seq_len;
    std::function<Score(Score)> preprocessing_method;
    int parallel_workers_size = 1;
    ABCReader read_abc = abc::reader;
};

/// Write bar-aligned MIDI chunks and return their paths in input order. Split
/// independent tracks separately. ABC inputs produce MIDI to retain chunk markers.
/// Reuse completed splits for unchanged inputs and options without a custom callback.
std::vector<std::filesystem::path> split_files_for_training(
    std::vector<std::filesystem::path> files, const MusicTokenizer& tokenizer,
    const std::filesystem::path& save_dir, int max_seq_len, const TrainingSplitOptions& options = {});

/// Trainer settings. MidiTok supplies the base alphabet and reserved symbols.
/// WordPiece defaults to 100 characters per beat or 400 otherwise, with PAD as unknown.
/// BPE and WordPiece accept frequency, alphabet and affix settings. Unigram
/// accepts a reserved unknown ID, piece length and EM training parameters.
struct TrainingOptions {
    std::optional<std::size_t> max_input_chars_per_word;
    std::optional<TokenId> unk_token;
    std::uint64_t min_frequency = 0;
    std::optional<std::size_t> limit_alphabet, max_token_length, max_piece_length;
    std::optional<std::string> continuing_subword_prefix, end_of_word_suffix;
    std::optional<double> shrinking_factor;
    std::optional<std::uint32_t> n_sub_iterations;
    bool show_progress = false;
};

/// Base interface for encoding tick-based Symusic scores and MIDI files.
class MusicTokenizer {
    friend class MMM;

  public:
    virtual ~MusicTokenizer() = default;
    /// Quantize a copy of the input and filter unsupported events and instruments.
    Score preprocess_score(const Score& input) const;
    /// Encode a score, MIDI file or supported ABC file with IDs, token labels, events and timing metadata.
    /// Python materializes the editable event list on first access.
    std::vector<TokSequence> encode(const Score& score, bool apply_model = true,
                                    bool no_preprocess_score = false,
                                    const ControlIndexes& controls = {}) const;
    std::vector<TokSequence> encode(const std::filesystem::path& path,
                                    bool apply_model = true) const;
    /// Encode a score, MIDI file or supported ABC file as unsigned 32-bit IDs without constructing labels or events.
    /// Read compound steps with row(). Python returns arrays for fixed widths and lists for MuMIDI.
    std::vector<TokSequence> encode_ids(const Score& score, bool apply_model = true,
                                        bool no_preprocess_score = false,
                                        const ControlIndexes& controls = {}) const;
    std::vector<TokSequence> encode_ids(const std::filesystem::path& path,
                                        bool apply_model = true) const;
    /// Reconstruct a tick-based Symusic score from full sequences or ID streams.
    /// For independent tracks, programs supplies each stream's MIDI program
    /// (including the drum kit number) and drum flag in stream order.
    Score decode(const std::vector<TokSequence>& streams, const Programs& programs = {}) const;
    /// Return the effective settings copied at construction.
    const TokenizerConfig& config() const { return settings; }
    /// Whether all instruments share one stream.
    virtual bool one_token_stream() const { return combine_tracks(); }
    /// Read-only mapping from labels to base IDs in one field. Flat tokenizers use field zero.
    const auto& vocab(std::size_t field = 0) const {
        return fields.empty() && field == 0 ? vocabulary : fields.at(field).vocabulary;
    }
    /// Size of the learned vocabulary if trained, otherwise the sum of base vocabulary sizes.
    std::size_t vocab_size() const;
    /// A flat stream has one vocabulary. Compound streams have one per field.
    std::size_t num_vocabs() const { return fields.empty() ? 1 : fields.size(); }
    /// Return zero for variable-width rows, otherwise the number of IDs per step.
    std::size_t row_width() const { return variable_width ? 0 : num_vocabs(); }
    /// Field indices used by the compound format.
    const auto& vocab_types_idx() const { return field_indices; }
    /// Return the ID of an existing label.
    TokenId token_to_id(const std::string& token, std::size_t field = 0) const {
        return vocab(field).at(token);
    }
    /// Return the token label for a base ID.
    const std::string& id_to_token(TokenId id, std::size_t field = 0) const {
        return labels.at(global_id(field, id));
    }
    /// Append a token without changing existing IDs. Return its ID.
    TokenId add_to_vocab(const std::string& token, std::size_t field = 0);
    /// Return all base IDs belonging to a token type in insertion order.
    std::vector<TokenId> token_ids_of_type(const std::string& type, std::size_t field = 0) const;
    /// Report timing, note and compound row errors per time step.
    virtual double tokens_errors(const TokSequence& stream) const;
    /// Ticks per quarter note used for preprocessed scores.
    int time_division() const { return division; }
    /// Whether notes are represented by paired onset and release tokens.
    bool uses_note_on_off() const { return note_on_off; }
    /// Initial tempo in quarter notes per minute after quantization.
    double initial_tempo() const { return default_tempo; }
    /// Convert a beat, position and resolution to ticks in the current meter.
    static int time_token_to_ticks(std::array<int, 3> duration, int ticks_per_beat);
    /// Quantized MIDI note velocities in ascending order.
    const auto& velocity_bins() const { return velocities; }
    /// Quantized tempos in quarter notes per minute.
    const auto& tempo_bins() const { return tempos; }
    /// Quantized MIDI pitch bend values.
    const auto& bend_bins() const { return bends; }
    /// Quantized control change values by controller number.
    const auto& control_bins() const { return controls; }
    /// Supported time signatures as numerator and denominator pairs.
    const auto& meters() const { return signatures; }
    /// Round timestamps in place using (end tick, ticks per step) sections. The last grid extends
    /// indefinitely. Set sorted_times to false for unordered note offsets.
    static void adjust_time_to_tpb(std::span<int> times, const std::vector<Range>& sections,
                                   bool sorted_times = true);
    /// Return bar and denominator-defined beat starts through the last onset,
    /// or up to the exclusive score end when only_notes_onsets is false.
    static std::pair<std::vector<int>, std::vector<int>> split_ticks(
        const Score& score, bool only_notes_onsets = true);
    /// Available controls in the order used to select them during encoding.
    const auto& attribute_controls() const { return attributes; }
    /// Convert between native events and the editable representation used by extensions.
    Event to_event(TokenEvent event) const;
    TokenEvent from_event(const Event& event) const;
    /// Look up a shared event before assigning a field-local ID.
    TokenId event_id(const std::string& label) const { return vocabulary.at(label); }
    /// Fill missing labels or IDs without overwriting existing sequence data.
    void complete_sequence(TokSequence& stream) const;
    using TrainingSink = std::function<void(const TokSequence&)>;
    using TrainingSource = std::function<void(const TrainingSink&)>;
    /// Train BPE, WordPiece or Unigram in one pass over files or base sequences.
    /// In Python pass files_paths or an iterator of base sequences. In C++ a source can
    /// call the sink synchronously for each sequence. The trainer counts distinct words.
    /// BPE accepts max_token_length. BPE and WordPiece accept min_frequency,
    /// limit_alphabet, continuing_subword_prefix and end_of_word_suffix.
    /// WordPiece accepts max_input_chars_per_word. Unigram accepts max_piece_length,
    /// shrinking_factor and n_sub_iterations. Both accept unk_token. Set
    /// show_progress to report the number of sequences processed.
    void train(std::size_t vocab_size, const std::string& model,
               const std::vector<TokSequence>& samples, TrainingOptions options = {});
    void train(std::size_t vocab_size, const std::string& model,
               const std::vector<std::filesystem::path>& files, TrainingOptions options = {});
    void train(std::size_t vocab_size, const std::string& model,
               const TrainingSource& source, TrainingOptions options = {});
    /// Name of the learned model, or an empty string before training.
    const auto& trained_model_name() const { return model_name; }
    /// Whether a learned model is available for ID compression.
    bool is_trained() const { return bool(learned); }
    /// Mapping from learned model symbols to IDs. Empty before training.
    const auto& vocab_model() const { return model_vocab; }
    /// Compress the IDs of a sequence in place.
    void encode_token_ids(TokSequence& stream) const;
    /// Restore the base IDs of an encoded sequence in place.
    void decode_token_ids(TokSequence& stream) const;
    /// Serialize the tokenizer, vocabulary and optional model into a JSON string.
    std::string to_json() const;
    /// Save a versioned tokenizer, including vocabulary additions and learned IDs.
    void save(const std::filesystem::path& path) const;
    /// Tokenize MIDI and supported ABC files into a matching JSON tree. Workers
    /// call validation_fn on each score before preprocessing. Skip malformed and
    /// rejected scores. Saved programs follow the tracks retained by preprocessing.
    /// Disable overwrite to append numeric suffixes. C++ returns
    /// the number of input paths. Python warns about empty inputs and missing files
    /// when verbose is true. Set parallel_workers_size to 1 for serial callbacks.
    std::size_t tokenize_dataset(const std::vector<std::filesystem::path>& files,
                                 const std::filesystem::path& out_dir, bool overwrite = true,
                                 std::optional<bool> save_programs = std::nullopt,
                                 const TokenizationDatasetOptions& options = {}) const;
    /// Save stream IDs and learned-ID flags with optional JSON metadata.
    static void save_tokens(const std::vector<TokSequence>& streams,
                            const std::filesystem::path& path, const std::string& metadata = "{}");
    /// Read saved ID streams and restore their learned-ID flags.
    static std::vector<TokSequence> load_tokens(const std::filesystem::path& path);

  protected:
    explicit MusicTokenizer(TokenizerConfig config);
    /// Whether simultaneous events from different tracks share one timeline.
    bool combine_tracks() const {
        return settings.use_programs && settings.one_token_stream_for_programs;
    }
    /// Subclasses overriding vocabulary creation call initialize_vocabulary themselves.
    struct DeferInitialization {};
    virtual const char* name() const = 0;
    void restore(const std::vector<std::string>& saved_labels, const std::string& model);
    /// Build the vocabulary and controls from the most-derived constructor.
    void initialize_vocabulary();
    virtual Events create_global_events(const Score& score) const;
    virtual Events create_track_events(const Score& score, std::size_t track) const;
    virtual Events add_time_events(const Events& events, int tpq) const;
    virtual void sort_events(Events& events) const;
    virtual Score tokens_to_score(const std::vector<TokSequence>& streams,
                                  const Programs& programs) const;
    virtual std::vector<TokSequence> score_to_tokens(const Score& score, bool ids_only,
                                                     bool apply_model,
                                                     const ControlIndexes& indexes) const;
    virtual void create_base_vocabulary();
    enum class Kind {
        Other,
        Family,
        Bar,
        BarEnd,
        Beat,
        Pattern,
        Position,
        TimeShift,
        MicroTiming,
        NoteOff,
        DrumOff,
        Pitch,
        Drum,
        Interval,
        ChordInterval,
        Velocity,
        Duration,
        Rest,
        Chord,
        Tempo,
        Meter,
        Key,
        Program,
        Pedal,
        PedalOff,
        Bend,
        Control,
        BarAttribute,
        TrackAttribute
    };
    struct Token {
        Kind kind;
        int value = 0, extra = 0;
    };
    virtual TokenId add(std::string label, Kind kind, int value = 0, int extra = 0);
    void add_note_tokens(bool include_durations = true);
    struct PitchState {
        int onset = -128, last = -128;
    };
    /// Resolve a pitch for one program. Invalid intervals return -1 and preserve both anchors.
    int resolve_pitch(Kind kind, int value, PitchState& state) const;
    /// Maximum MIDILike note length in the current meter, or INT32_MAX if uncapped.
    int max_note_ticks(int ticks_per_beat) const;
    void add_time_shift_tokens(bool include_zero);
    void add_additional_tokens();
    void add_attributes();
    virtual Events attribute_events(const Score& score, std::size_t track,
                                    const std::vector<int>& bars, const std::vector<int>& beats,
                                    const std::map<int, std::vector<int>>& selected) const;
    void load_model(std::string json);
    std::string model_json;
    TokenizerConfig settings;
    int positions_per_beat = 0, division = 0;
    std::array<std::uint8_t, 128> velocity_indices{};
    std::vector<int> velocities, durations, rests, bends, tempo_mspq;
    std::vector<double> tempos;
    double default_tempo = 120;
    std::map<int, std::vector<int>> controls;
    std::vector<Range> signatures;
    std::vector<std::string> attributes;
    std::map<Range, TokenId> meter_ids;
    std::map<int, TokenId> cc_ids;
    std::array<TokenId, 129> program_ids{}, pedal_ids{}, off_ids{};
    std::array<bool, 129> has_duration{};
    bool note_on_off = false;
    TokenId time_shift{}, note_off{}, drum_off{};
    TokenId pitch{}, velocity{}, duration{}, drum{}, interval{}, chord_interval{}, rest{}, tempo{},
        bend{}, key{}, chord{};
    std::vector<Token> tokens;
    std::vector<std::string> labels;
    // Compound fields refer to the same numeric events as the flat pipeline.
    struct Field {
        std::unordered_map<std::string, TokenId> vocabulary;
        std::vector<TokenId> global_ids;
        std::vector<TokenId> local_ids;
    };
    std::unordered_map<std::string, std::vector<TokenId>> type_ids;
    std::vector<Field> fields;
    std::map<std::string, int> field_indices;
    bool variable_width = false;
    TokenId global_id(std::size_t field, TokenId id) const {
        return fields.empty() && field == 0 ? id : fields.at(field).global_ids.at(id);
    }
    /// Resolve a row of field-local IDs back to native event types and values.
    Token field_token(std::span<const TokenId> row, std::size_t field) const;
    /// Only MuMIDI omits the velocity and duration columns on non-note rows.
    std::size_t compound_width(Kind kind) const {
        return variable_width && kind != Kind::Pitch && kind != Kind::Drum
                   ? 3 + settings.use_tempos
                   : fields.size();
    }
    /// Finalize a stream of compound events using the selected vocabulary per column.
    void pack_rows(TokSequence& stream, const Events& events, bool ids_only) const;

    /// Materialize a flat stream and optionally apply its learned model at split points.
    void pack_flat(TokSequence& stream, const Events& timed, bool ids_only, bool apply_model,
                   const std::vector<int>& bars, const std::vector<int>& beats) const;

  private:
    std::unordered_map<std::string, TokenId> vocabulary;
    void open_model(const std::string& source, std::size_t size, const TrainingSource& samples,
                    TrainingOptions options = {});
    std::vector<TokSequence> encode_score(const Score& score, bool ids_only, bool apply_model,
                                          bool prepared, const ControlIndexes& controls,
                                          bool concatenate = true) const;
    virtual std::size_t count_errors(std::span<const TokenId> ids) const;
    void append_words(std::vector<TokenId>& ids, const TokSequence& stream, const Events& timed,
                      const std::vector<int>& ticks) const;
    void compress(TokSequence& stream, const Events& timed, const std::vector<int>& ticks) const;
    std::string model_name;
    std::shared_ptr<void> learned;
    std::map<std::string, TokenId> model_vocab;
    std::vector<std::vector<TokenId>> expansions;
};

/// Encode all tracks in one stream of four-step beat patterns (BEAT).
/// Each denominator-defined beat has four steps. Pattern digits encode silence
/// (0), onset (1) and sustain (2). Pitches descend within each program block.
/// Repeated programs retain separate tracks, including silent beats. Velocity
/// is averaged across active steps and tempo and key changes move to bar starts.
class BEAT : public MusicTokenizer {
  public:
    explicit BEAT(TokenizerConfig config = {});
    /// Restore a saved BEAT tokenizer and its optional model.
    static BEAT load(const std::filesystem::path& path);
    /// Count invalid descending pitch codes in a base token stream.
    std::size_t count_errors(std::span<const TokenId> ids) const override;

  protected:
    BEAT(TokenizerConfig config, DeferInitialization);
    const char* name() const override { return "BEAT"; }
    void create_base_vocabulary() override;
    Events add_time_events(const Events& events, int) const override { return events; }
    std::vector<TokSequence> score_to_tokens(const Score& score, bool ids_only, bool apply_model,
                                             const ControlIndexes& indexes) const override;
    Score tokens_to_score(const std::vector<TokSequence>& streams,
                          const Programs& programs) const override;

  private:
    TokenId bar_id{}, beat_id{}, rest_id{}, pattern{};
};

/// Encode performances at a fixed ticks-per-quarter resolution. Each timed event
/// can carry a signed MicroTiming offset from its quantized shift or bar position.
class PerTok : public MusicTokenizer {
  public:
    struct Options {
        int ticks_per_quarter;
        bool use_microtiming = false;
        double max_microtiming_shift = 0;
        int num_microtiming_bins = 0;
        bool use_position_toks = false;
        bool operator==(const Options&) const = default;
    };
    PerTok(TokenizerConfig config, Options options);
    const Options& options() const { return timing; }
    /// Restore a PerTok tokenizer and its optional learned model.
    static PerTok load(const std::filesystem::path& path);
    /// Signed tick offsets from the earliest to the latest microtiming bin.
    const auto& microtiming_tick_values() const { return offsets; }
    /// Sorted unique tick locations, including zero, across all beat resolutions.
    const auto& timeshift_tick_values() const { return durations; }
    /// Smallest delta that emits a new time shift or position.
    int min_timeshift() const { return durations.at(1) / 2; }

  protected:
    PerTok(TokenizerConfig config, Options options, DeferInitialization);
    const char* name() const override { return "PerTok"; }
    void create_base_vocabulary() override;
    Events add_time_events(const Events& events, int tpq) const override;

  private:
    friend class MusicTokenizer;
    bool timed_event(Kind kind) const;
    TokenId nearest_duration(int ticks) const;
    Options timing;
    TokenId bar{}, position{};
    std::vector<int> offsets;
    std::vector<TokenId> offset_ids, duration_indices;
};

/// Represent notes by bar, position, pitch, optional velocity and duration (REMI).
class REMI : public MusicTokenizer {
  public:
    /// Number bars up to a vocabulary limit, mark bar ends or include trailing bars.
    struct Options {
        std::optional<int> max_bar_embedding;
        bool use_bar_end_tokens = false, add_trailing_bars = false;
    };
    explicit REMI(TokenizerConfig config = {});
    REMI(TokenizerConfig config, Options options);
    const Options& options() const { return bar_options; }
    /// Restore a saved REMI tokenizer and its optional model.
    static REMI load(const std::filesystem::path& path);

  protected:
    const char* name() const override { return "REMI"; }
    REMI(TokenizerConfig config, Options options, DeferInitialization);
    void create_base_vocabulary() override;
    Events add_time_events(const Events& events, int tpq) const override;

  private:
    Options bar_options;
    TokenId bar{}, bar_end{}, position{};
};

/// Represent note onsets with relative time shifts and releases with durations.
class TSD : public MusicTokenizer {
  public:
    explicit TSD(TokenizerConfig config = {});
    /// Restore a saved TSD tokenizer and its optional model.
    static TSD load(const std::filesystem::path& path);

  protected:
    TSD(TokenizerConfig config, DeferInitialization);
    const char* name() const override { return "TSD"; }
};

/// Represent note starts and releases separately, using relative time shifts.
class MIDILike : public MusicTokenizer {
  public:
    /// Maximum duration in beats, subdivisions and subdivisions per beat.
    struct Options {
        std::optional<std::array<int, 3>> max_duration;
    };
    explicit MIDILike(TokenizerConfig config = {}, Options options = {});
    const Options& options() const { return midi_options; }
    /// Restore a saved MIDILike tokenizer and its optional model.
    static MIDILike load(const std::filesystem::path& path);

  protected:
    MIDILike(TokenizerConfig config, Options options, DeferInitialization);
    const char* name() const override { return "MIDILike"; }
    void sort_events(Events& events) const override;

  private:
    Options midi_options;
};

/// Encode each track independently with REMI, TSD or MIDILike, delimiting
/// each part with Track_Start and Track_End. MMM concatenates the parts by
/// default and reads global metadata from the first track during decoding.
class MMM : public MusicTokenizer {
  public:
    enum class Base { REMI, TSD, MIDILike };
    struct Options {
        Base base_tokenizer;
        REMI::Options remi{};
        MIDILike::Options midi_like{};
    };
    MMM(TokenizerConfig config, Options options);
    /// Parse the supported base name from a configuration or saved artifact.
    static Base parse_base(const std::string& name);
    /// Restore the base tokenizer, vocabulary and optional learned model.
    static MMM load(const std::filesystem::path& path);
    bool one_token_stream() const override { return true; }
    /// The untrained tokenizer that supplies this MMM instance's timing and vocabulary.
    /// Python returns an independent snapshot. Add tokens through MMM to update both vocabularies.
    const MusicTokenizer& base_tokenizer() const { return *base; }
    const char* base_name() const { return base->name(); }
    /// Encode each track as its own delimited stream, optionally producing only IDs.
    /// Python joins tracks by default. Pass concatenate_track_sequences=False to keep them separate.
    std::vector<TokSequence> encode_tracks(const Score& score, bool apply_model = true,
                                           bool no_preprocess_score = false,
                                           const ControlIndexes& controls = {},
                                           bool ids_only = false) const;
    /// Split a sequence into base-ID tracks, optionally retaining the two delimiters.
    std::vector<TokSequence> split_tokseq_per_track(const TokSequence& stream,
                                                    bool keep_track_tokens = false) const;
    /// Count invalid base tokens independently within each track.
    std::size_t count_errors(std::span<const TokenId> ids) const override;

  protected:
    const char* name() const override { return "MMM"; }
    TokenId add(std::string label, Kind kind, int value = 0, int extra = 0) override;
    void sort_events(Events& events) const override;
    Events add_time_events(const Events& events, int tpq) const override;
    Score tokens_to_score(const std::vector<TokSequence>& streams,
                          const Programs& programs) const override;

  private:
    friend class MusicTokenizer;
    explicit MMM(std::unique_ptr<MusicTokenizer> tokenizer);
    std::unique_ptr<MusicTokenizer> base;
    TokenId start_id, end_id;
    std::vector<std::pair<std::size_t, std::size_t>> track_ranges(
        std::span<const TokenId> ids, bool keep) const;
};

/// Emit one relative time shift before every note, including simultaneous notes.
class Structured : public MusicTokenizer {
  public:
    explicit Structured(TokenizerConfig config = {});
    /// Restore a saved Structured tokenizer and its optional model.
    static Structured load(const std::filesystem::path& path);

  protected:
    Structured(TokenizerConfig config, DeferInitialization);
    const char* name() const override { return "Structured"; }
    void create_base_vocabulary() override;
    Events add_time_events(const Events& events, int tpq) const override;
};
/// Shared field vocabularies, encoding and decoding for pooled tokenizers.
class CompoundTokenizer : public MusicTokenizer {
  public:
    /// Maximum number of bars for numbered bar embeddings.
    struct Options {
        int max_bar_embedding = 60;
    };
    int max_bar_embedding() const { return max_bars; }
    double tokens_errors(const TokSequence& stream) const override;

  protected:
    enum class Format { CPWord, Octuple, MuMIDI };
    CompoundTokenizer(TokenizerConfig config, Format format, int max_bars);
    void create_base_vocabulary() override;
    Events add_time_events(const Events& events, int tpq) const override;
    Score tokens_to_score(const std::vector<TokSequence>& streams,
                          const Programs& programs) const override;
    template <class T> static T load_compound(const std::filesystem::path& path, const char* type);
    Format format;
    int max_bars;
    TokenId bar{}, position{}, bar_encoding{}, position_encoding{}, ignore{}, family{};
    // Cache the optional field positions once, alongside the public name-to-index map.
    std::size_t meter_col{}, rest_col{}, tempo_col{}, program_col{}, velocity_col{},
        duration_col{}, chord_col{};
};

/// Group metric and note events into fixed-width rows with unused fields marked Ignore.
class CPWord : public CompoundTokenizer {
  public:
    explicit CPWord(TokenizerConfig config = {})
        : CompoundTokenizer(std::move(config), Format::CPWord, 0) {}
    /// Restore the tokenizer and each ordered field vocabulary.
    static CPWord load(const std::filesystem::path& path);

  protected:
    const char* name() const override { return "CPWord"; }
};

/// Represent every note as a fixed-width row including its position and bar.
class Octuple : public CompoundTokenizer {
  public:
    explicit Octuple(TokenizerConfig config = {}, Options options = {})
        : CompoundTokenizer(std::move(config), Format::Octuple, options.max_bar_embedding) {}
    /// Restore the tokenizer and each ordered field vocabulary.
    static Octuple load(const std::filesystem::path& path);

  protected:
    const char* name() const override { return "Octuple"; }
};

/// Combine tracks using variable-width bar, position, program, chord and note rows.
class MuMIDI : public CompoundTokenizer {
  public:
    explicit MuMIDI(TokenizerConfig config = {}, Options options = {})
        : CompoundTokenizer(std::move(config), Format::MuMIDI, options.max_bar_embedding) {}
    /// Restore the tokenizer and each ordered field vocabulary.
    static MuMIDI load(const std::filesystem::path& path);

  protected:
    const char* name() const override { return "MuMIDI"; }
    void sort_events(Events& events) const override;
};
} // namespace miditok
