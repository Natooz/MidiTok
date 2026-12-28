# MidiTok 4 native API and Python bindings

The [port checklist](../PORTING.md) tracks implementation. This specification
defines the API to build, starting with REMI. Examples describe the target API.

## Scores and streams

The native library targets C++20 and Symusic ≥0.7. Link `miditok::miditok`.
Use `symusic::Score<symusic::Tick>` throughout. Encoding borrows the input for
the call and preprocesses a working score. Decoding returns an owned score at
the tokenizer's resolution. A MIDI path uses Symusic's native reader.

### Configuration

Use a shared `TokenizerConfig` for settings such as pitch range, beat resolution,
velocities and programs. Each tokenizer with additional settings accepts a
typed options struct as its second C++ argument. For example, a REMI tokenizer
with numbered bars can be constructed in either language.

```cpp
miditok::TokenizerConfig config;
config.use_programs = true;
miditok::REMI tokenizer(config, {.max_bar_embedding = 64});
```

```python
config = miditok.TokenizerConfig(use_programs=True, max_bar_embedding=64)
tokenizer = miditok.REMI(config)
```

In C++, `REMI::Options` holds `max_bar_embedding`, `use_bar_end_tokens` and
`add_trailing_bars`. Omit the options for ordinary `Bar_None` tokens. With
the example settings the vocabulary contains `Bar_0` through `Bar_63`.
Keep defaults local to each tokenizer. Octuple defaults to 60 numbered bars.
Python maps existing keyword arguments and `additional_params` to the typed
options. Preserve REMI's precedence for an explicit value already in the config.

Copy the caller's config before applying tokenizer rules. Build vocabulary and
timing tables from the effective settings and expose those settings for
inspection. For example, building BEAT enables programs on its own copy.
Reusing the original config for REMI must give the same result in either
construction order. Save the effective shared and tokenizer-specific settings.

### Relative timing

TSD emits time shifts between events and duration tokens for notes. MIDILike
uses explicit releases for programs configured to carry durations. When a pitch
overlaps itself, each release closes the oldest active note of that pitch and
program. Set a limit to truncate long notes and finish notes missing a release.

```cpp
miditok::MIDILike tokenizer(config, {.max_duration = std::array{1, 0, 8}});
```

The Python equivalent is `MIDILike(TokenizerConfig(max_duration=(1, 0, 8)))`.
The triple gives whole beats, additional subdivisions and subdivisions per
beat. The example caps each note at one beat in the current meter.

Structured emits one time shift per note, including `TimeShift_0.0.1` for a
simultaneous attack. A pause longer than the largest shift is clipped to that
shift. An empty score in per-track mode yields one empty sequence.

### PerTok microtiming

PerTok resamples scores to `ticks_per_quarter`. The two grids below allow both
straight and triplet subdivisions. At 120 ticks per quarter note, a note at
tick 34 uses a 30-tick shift and a `MicroTiming_4` token after its pitch.
The next shift starts at tick 30. A note at tick 473 can follow the bar
boundary at tick 480 with `MicroTiming_-7`.

```cpp
miditok::TokenizerConfig config;
config.beat_res = {{{0, 4}, 4}, {{0, 2}, 3}};
miditok::PerTok tokenizer(config, {.ticks_per_quarter = 120,
                                  .use_microtiming = true,
                                  .max_microtiming_shift = 0.125,
                                  .num_microtiming_bins = 30});
```

```python
tokenizer = miditok.PerTok(
    miditok.TokenizerConfig(
        beat_res={(0, 4): 4, (0, 2): 3},
        ticks_per_quarter=120,
        use_microtiming=True,
        max_microtiming_shift=0.125,
        num_microtiming_bins=30,
    )
)
```

In C++, `Resolution` is an ordered vector of range and resolution pairs.
Declaration order determines vocabulary order and breaks duration ties.
Set `use_position_toks` to use absolute tick positions within each bar.
`max_microtiming_shift` is a fraction of a quarter note. The example uses
30 intervals with 31 possible offsets from −15 to +15 ticks. Both APIs
expose the bins through `microtiming_tick_values` and `timeshift_tick_values`.

### Return shapes

`encode` always returns `std::vector<TokSequence>` in C++. A stream can contain
many tracks. The number of streams follows the tokenizer's output mode after
preprocessing, which can remove or merge tracks. Python preserves the existing
return shapes even when a per-track result happens to contain one stream.

| Example | C++ result | Python `encode` | Python `TokSequence.ids` per stream |
| --- | --- | --- | --- |
| REMI, two tracks kept separate | Two sequences | List of two | `[id, …]` |
| REMI, programs combined | One sequence | `TokSequence` | `[id, …]` |
| CPWord, two tracks kept separate | Two sequences | List of two | `[[id, …], …]` |
| Octuple or MuMIDI, combined | One sequence | `TokSequence` | `[[id, …], …]` |

### MMM tracks

Choose REMI, TSD or MIDILike as the base. MMM keeps tracks with the same
program separate and restarts timing and learned-token boundaries for each
track. Decoding takes global metadata from the first track.

```cpp
miditok::MMM mmm(config, {.base_tokenizer = miditok::MMM::Base::REMI,
                          .remi = {.max_bar_embedding = 64}});
auto joined = mmm.encode(score);
auto tracks = mmm.encode_tracks(score);
auto stripped = mmm.split_tokseq_per_track(joined.at(0));
```

```python
mmm = miditok.MMM(miditok.TokenizerConfig(base_tokenizer="REMI", max_bar_embedding=64))
joined = mmm.encode(score)
tracks = mmm.encode(score, concatenate_track_sequences=False)
arrays = mmm.encode_ids(score, concatenate_track_sequences=False)
assert mmm.split_tokseq_per_track(joined, keep_track_tokens=True) == tracks
```

Each track starts with `Track_Start` and ends with `Track_End`.
`split_tokseq_per_track` expands learned IDs and removes both markers by
default. C++ exposes the base through a const reference. Python's
`mmm.base_tokenizer` returns an independent snapshot. Call `mmm.add_to_vocab`
to update MMM and its internal base together.

## Score utilities

`get_score_programs` returns the original program and drum flag for each
track in order. `is_track_empty` checks notes by default. With Symusic 0.7,
`check_controls` includes all CC64 messages and `check_pedals` checks for
closed sustain intervals. `compute_ticks_per_bar` multiplies the integer ticks
per beat by the numerator, so a 6/8 bar at 481 TPQ has 1,440 ticks.

```cpp
const auto& track = score.tracks.at(0);
const auto chords = miditok::detect_chords(
    track.notes, miditok::get_score_ticks_per_beat(score),
    tokenizer.config().chord_maps, {.program = track.program});
```

Sort notes by onset then pitch. The detector treats the first note as root
and checks interval patterns in declaration order. The public utility and
tokenizers share the same onset scan. Only the public utility builds chord
labels and interval descriptions during this scan. An omitted program is
`std::nullopt` in C++ and `None` in Python.

## Score and dataset augmentation

Use the same options for a single score and a directory of MIDI files.

```cpp
auto shifted = miditok::augment_score(score, 2, 5, -0.5);
miditok::AugmentationOptions options{
    .pitch_offsets = {2}, .velocity_offsets = {5}, .duration_offsets = {-0.5},
    .all_offset_combinations = true};
auto variants = miditok::augment_score_multiple_offsets(score, options);
miditok::augment_dataset("dataset", options,
                         {.out_path = "augmented", .parallel_workers_size = 2});
```

```python
from miditok.data_augmentation import (
    augment_dataset,
    augment_score,
    augment_score_multiple_offsets,
)

shifted = augment_score(score, 2, 5, -0.5)
options = dict(
    pitch_offsets=[2],
    velocity_offsets=[5],
    duration_offsets=[-0.5],
    all_offset_combinations=True,
)
variants = augment_score_multiple_offsets(score, **options)
augment_dataset("dataset", out_path="augmented", parallel_workers_size=2, **options)
```

The single transform takes a score by value in C++. Python returns a copy
unless `augment_copy=False`. Durations and the minimum use quarter notes
by default or ticks with `duration_in_ticks`. Negative offsets shorten notes
down to the minimum. Drums receive only velocity changes.

The multi-offset call returns pairs of offsets and scores. At 480 ticks per
quarter, the example gives seven variants if transposition is allowed. The
last combines all three shifts with offsets `(2, 5, -240)`. Offsets always
report ticks. Omitted axes, repeated tuples and the all-zero tuple add no
variants. Transpositions must fit every pitched track's instrument range,
or the MIDI range when `restrict_on_program_tessitura` is disabled.

The dataset writer preserves relative paths and names the combined variant
`song#p2_v5_d-240.mid`. It skips variants whose names are reserved for input
files. By default it copies originals to a separate destination when given
and writes a JSON summary in `data_augmentation_report.txt`.

## ABC files

The [optional standalone adapter](../PORTING.md#optional-standalone-abc-support)
adds `miditok::abc::read(path)` and `miditok::abc::write(score, path)`.
Path-based encoding, training and dataset operations recognize `.abc` regardless
of case. Each conversion sends a single self-contained file through binary
pipes to a Symusic companion. Inputs and outputs are limited to 64 MiB each
and the converter has 30 seconds to finish. Malformed music raises
`symusic::ParseError`. A missing tool or invalid protocol response raises
`std::runtime_error` and stops dataset processing.

C++ hosts can still provide `read_abc` and `write_abc` callbacks for dataset
operations in either build. Python uses Symusic's own ABC interface.

## Dataset tokenization and filtering

`tokenize_dataset` accepts a directory or explicit files. Preserve the relative
tree below the directory or the deepest common parent. Scan directories in
sorted order for MIDI and supported ABC extensions, ignoring case. Skip
malformed files and run validation before preprocessing. Encode only IDs and
retain stream boundaries, learned-ID flags and optional track programs.

Saved `programs` follow the tracks that survive preprocessing, including
tracks containing only enabled controllers. For independent streams, pass
these pairs to `decode` to restore each instrument and drum kit number.
When merging by program, discarded tracks cannot change track order or
the order of simultaneous notes.

```cpp
miditok::REMI tokenizer;
miditok::TokenizationDatasetOptions options;
options.validation_fn = [](const miditok::Score& score) {
    return score.note_count() > 0;
};
options.parallel_workers_size = 4;
tokenizer.tokenize_dataset({"music"}, "tokens", false, std::nullopt, options);
```

C++ uses one worker by default. Python defaults to the reported hardware
concurrency plus four, capped at 32. Worker callbacks may run concurrently.
Finish conflicting writes in input order. With overwrite enabled, the last
accepted input wins. Otherwise add `_1`, `_2`, etc. to occupied names.

`filter_dataset` preserves input order and passes both the score and path to
its predicate. Deletion of malformed or rejected files requires explicit
opt-in. Exceptions from either validation callback propagate.

`merge_tracks_per_class` first filters program IDs, using −1 for drums.
For selected General MIDI families (0–15, plus 16 for drums), retain the
most populated tracks up to each requested limit and merge their notes,
controls and pitch bends. Apply the destination instrument's pitch range
after merging. Drum tracks retain the first selected kit and pitches 27–88.

## Training splits

Use `split_score_per_ticks` for exact cuts or `split_score_per_note_density`
for bar-aligned cuts with an estimated token budget. Each chunk starts at
tick zero. A note belongs to the chunk containing its onset and keeps its
duration. An overlap repeats the shared bars in consecutive chunks.

```cpp
auto chunks = miditok::split_files_for_training(
    {"song.mid"}, tokenizer, "chunks", 1024,
    {.num_overlap_bars = 1, .parallel_workers_size = 2});
auto blocks = miditok::split_seq_in_subsequences(tokenizer.encode_ids(score).at(0), 64, 512);
```

`split_files_for_training` estimates the average number of steps per note
from up to 200 files. The estimator counts notes after preprocessing and
skips streams without notes. Supply `average_num_tokens_per_note` to skip estimation.
Each worker filters unsupported meters, runs the optional preprocessing
callback and splits tracks separately for multistream tokenizers. Output
paths follow input order and preserve the relative directory tree. A hidden
`.miditok-splits` file records the input paths and timestamps, tokenizer
fingerprint, settings and output list. Custom preprocessing disables reuse.

Python exposes these functions in `miditok.utils`. The optional
[PyTorch datasets and collator](../docs/pytorch_data.rst) use the native
tokenizer and token-file reader. Training files carry a zero-based
`miditok: chunk i/last` marker. ABC inputs produce files such as
`song.abc_0.mid` so markers survive conversion.

Token subsequences use an inclusive minimum and maximum. Split on time steps
even for variable-width rows. Each saved block keeps the original learned-ID
flag and file metadata, with the corresponding program for independent tracks.

## Full sequences and IDs

### C++ storage

Both C++ entry points return the same owning vector type. A caller can pass
either result straight to `decode`. This example combines the tracks.

```cpp
miditok::TokenizerConfig config;
config.use_programs = true;
config.one_token_stream_for_programs = true;
miditok::REMI tokenizer(config);

auto streams = tokenizer.encode_ids(score);
const auto& ids = streams.front().ids;
auto decoded = tokenizer.decode(streams);
```

- `encode(score)` populates `TokSequence` with IDs, token labels, events where
  supported, and the timing metadata needed for bar and beat splitting.
- `encode_ids(score)` runs the same music algorithm. It fills only IDs, their
  layout and the learned-ID flag. Built-ins skip per-token string formatting
  and construction of public debug events. Time data needed to split input for
  the model stays internal.
- Store IDs as contiguous unsigned 32-bit integers per stream. Use width 1
  for flat streams, the configured field count for fixed-width compound rows,
  and row offsets for variable-width rows. Slice compound streams by step.
- A trained tokenizer applies its model by default. The flag `are_ids_encoded`
  identifies the ID space on each sequence. After compression, the number of
  learned IDs can differ from the number of base tokens and events.

### Compound streams in C++

`stream.size()` counts time steps. `stream.row(i)` borrows the IDs for a
single step as a `std::span<const TokenId>`. It stays valid while the stream
owns the same ID buffer. For MuMIDI, `width == 0` and `row_offsets` contains
the start of each row followed by the total ID count. Python reconstructs
nested lists from these offsets, including when reading saved token files.

```cpp
miditok::MuMIDI tokenizer({}, {.max_bar_embedding = 128});
auto streams = tokenizer.encode_ids(score);
const auto& stream = streams.front();
for (std::size_t step = 0; step < stream.size(); ++step) {
    auto row = stream.row(step);
    for (std::size_t field = 0; field < row.size(); ++field) {
        const auto& label = tokenizer.id_to_token(row[field], field);
        // Use the label or pass row[field] to the corresponding embedding table.
    }
}
```

Octuple and MuMIDI default to 60 bars. Both clip later note onsets and set
`stream.truncated`. The Python binding warns when clipping occurs.
CPWord emits separate bar and position rows and has no numbered bar limit.

### Python outputs

Keep the mutable lists on full `TokSequence` objects, including slicing,
concatenation and `dataclasses.replace`. The wheel keeps an independent snapshot
of each stream's event data. First access to `sequence.events` builds and caches
the editable list, including any compound rows. Editing IDs or labels before
first access leaves that snapshot intact. Slicing, copying and pickling can
also trigger event construction.

The `encode_ids` method skips the snapshot and returns the data directly.
For per-track output, wrap the individual results in a list so tracks can
have different lengths.

| Stream layout | Python `encode_ids` result for one combined stream |
| --- | --- |
| REMI and other flat tokenizers | Contiguous NumPy `uint32` array of shape `(steps,)` |
| CPWord and Octuple | Contiguous NumPy `uint32` array of shape `(steps, fields)` |
| MuMIDI | Nested integer lists retaining each row's length |

Select the representation from the tokenizer's layout, including for empty
inputs. Transfer ownership of each array's backing storage to Python so that
results survive tokenizer destruction and subsequent calls.

```python
# One combined REMI stream
tokenizer = miditok.REMI(miditok.TokenizerConfig(use_programs=True))
sequence = tokenizer.encode(score)
ids = tokenizer.encode_ids(score)
assert ids.tolist() == sequence.ids

# Independent REMI tracks
per_track = miditok.REMI(miditok.TokenizerConfig(one_token_stream_for_programs=False))
tracks = per_track.encode_ids(score)
assert tracks[0].ndim == 1
```

In Python, `encode(score, encode_ids=False)` returns a full sequence with base
IDs. Use `encode_ids(score, apply_model=False)` for just the base IDs.

When decoding a `TokSequence`, use its flag. Base and learned IDs can overlap.
Preserve the existing Python inference rule for raw integer lists and arrays.
For ambiguous model output use `TokSequence(ids=[4, 5], are_ids_encoded=True)`.
Test with a trained model where both IDs are also valid base IDs.

## Model training

Enable `MIDITOK_WITH_MODELS` to train a tokenizer with a flat vocabulary.
The native bridge passes word counts to Hugging Face's `tk-train` and
compiles the resulting model with `tokenizers` 1.x. New MidiTok 4 files
embed the Hugging Face 2.0 specification. Loading a MidiTok 4 file with an
embedded 1.0 specification upgrades it in memory and preserves learned IDs.

Pass a vector of file paths, a vector of base sequences, or a synchronous
source. A source may reuse a sequence as soon as the sink returns.

```cpp
miditok::REMI tokenizer;
tokenizer.train(2048, "BPE", [&](const miditok::MusicTokenizer::TrainingSink& emit) {
    for (const auto& score : scores)
        for (const auto& stream : tokenizer.encode(score, false))
            emit(stream);
}, {.min_frequency = 2, .max_token_length = 16});
```

The trainer counts distinct words as each sequence arrives. Bar, beat and
special-token boundaries also apply during inference. MidiTok supplies the
base alphabet and reserved symbols. Set the following `TrainingOptions` fields
or pass the same names as Python keyword arguments.

| Model | Options |
| --- | --- |
| All | `show_progress` reports the number of sequences processed |
| BPE and WordPiece | `min_frequency`, `limit_alphabet`, `continuing_subword_prefix`, `end_of_word_suffix` |
| BPE | `max_token_length` |
| WordPiece | `max_input_chars_per_word`, `unk_token` (base ID, defaults to PAD) |
| Unigram | `shrinking_factor`, `n_sub_iterations`, `max_piece_length`, `unk_token` (reserved ID) |

Python accepts a base token label or its one-character symbol for `unk_token`.
Affixes belong to model pieces and are removed when expanding to base IDs.
Retraining the same model preserves its affixes, unknown token and WordPiece
input limit unless overridden. Pass trainer-only settings again on each call.

## Vocabulary

Assign base IDs in deterministic insertion order, starting with the configured
special tokens in each vocabulary. Keep an indexed table for ID-to-token
lookups and a reverse index for text.
Use numeric lookups for built-in events. For example, pitch 60 resolves to ID 5
in the small acceptance case, and to a different ID in the numbered-bar example.
Each compound field selects its own vocabulary.

| Lookup | C++ | Python |
| --- | --- | --- |
| Label to ID | `tokenizer.token_to_id("Pitch_60")` | `tokenizer["Pitch_60"]` |
| ID to label | `tokenizer.id_to_token(id)` | `tokenizer[id]` |
| Octuple pitch field | `octuple.token_to_id("Pitch_60", 0)` | `octuple[0, "Pitch_60"]` |

Use `tokenizer.vocab(field).size()` for an embedding table size in C++.
In Python, `tokenizer.len` gives the list of sizes and `len(tokenizer)`
gives their sum. Each vocabulary starts with the same special tokens.

Expose read-only mappings in both languages. Add tokens through
`add_to_vocab`, which updates forward and reverse lookups, type indexes,
and applicable character and model mappings together. Preserve existing IDs.
MMM and its base tokenizer must agree on each addition.

In the [Octuple equality test](../tests/test_saving_loading_config.py), add
`octuple.add_to_vocab("Phrase_Start", vocab_idx=0)` to one of the two equal
tokenizers, then check inequality and both lookup directions. Verify separately
that assigning `octuple.vocab[0]["PAD_None"] = 8` raises `TypeError`.

Keep the learned vocabulary distinct. Save the base ID order, the mapping
from base IDs to model characters and the trained model together. Rebuilding
from a saved tokenizer must give identical IDs in both languages.

### Local files and Hugging Face Hub

Python's `save_pretrained(directory)` writes the native artifact to
`tokenizer.json`. `MusicTokenizer.from_pretrained` accepts a file, directory
or repository ID and dispatches to the built-in class named in the artifact.
A different requested class triggers a warning. A direct Python constructor
such as `TSD(params=remi_path)` can reuse shared settings from an untrained
tokenizer and builds its own vocabulary. Typed C++ loaders require the
original type. Keep Hub downloads and uploads in the optional Python client.

## Shared pipeline

`MusicTokenizer` owns the effective settings, vocabulary, time and velocity
tables, and optional learned model. Keep score-specific working data local to
each call. Run preprocessing, stream construction, optional learned encoding
and output conversion in that order. A preprocessed input can skip the first
stage through the existing `no_preprocess_score` option.

| Tokenizer | Where it specializes the pipeline |
| --- | --- |
| REMI, TSD | Share note extraction and ordering. REMI adds bars and positions. TSD adds time shifts. |
| MIDILike, PerTok | MIDILike orders note-on/off events. PerTok preserves microtiming on its own grid. |
| Structured | Control note order and the fixed pattern of fields. |
| CPWord, Octuple | Group fields at each step and resolve IDs per vocabulary. |
| MuMIDI, BEAT | MuMIDI sorts by time and program before emitting positional embeddings. BEAT groups by beat. |
| MMM | Delegate to a configured REMI, TSD or MIDILike instance and delimit each track. |

Use ordinary C++ loops inside each stage. Keep the public `Event` fields
`type_`, `value`, `time`, `program` and `desc` for inspection and extensions.
For example, the first pitch in the reference case is
`Event("Pitch", 60, time=0, program=0, desc=2)` in Python.
Internally carry numeric token kinds and values, signed ticks and program
numbers, and the note end tick where required. REMI, TSD and CPWord use that
end tick to detect silence. Format labels such as `Pitch_60` from the vocabulary.
Preserve stable same-tick order, including MIDILike's explicit priority rules.

Keep the two axes of a compound stream distinct. A step can have several
fields, each indexed in its own vocabulary. CPWord and Octuple have a fixed
width for a given configuration. MuMIDI can emit `[155, 4, 4]` for a bar
and `[43, 4, 5, 19, 11]` for a note in the same stream. Preserve those row
boundaries through slicing, concatenation and decoding.

`tokens_errors` checks timing, notes and compound row structure. Adjacent
token types alone never count as errors. In REMI, two consecutive
`Pitch_60` tokens count as a duplicate only when `remove_duplicated_notes`
is enabled.

A partial flat note at the end of a generated stream can be skipped during
decoding without a validation error. An interval needs an in-range pitch
anchor for its program. MIDILike pairs overlapping attacks with releases in
arrival order. An unreleased attack that was already counted as a duplicate
contributes only one error. A release at the onset tick counts as one error.

Compound rows contribute at most one error each. Octuple compares backward
steps with the last valid position. MuMIDI requires the full note width for
pitch rows and the shorter metric width for bar, position and program rows.
See the [shared malformed cases](../PORTING.md#malformed-streams) for the
expected notes and exceptions.

### Extensions

Allow subclasses of `MusicTokenizer` and every built-in in C++ and Python.
Use protected virtual methods at stage boundaries. Dispatch once per score,
track or stream according to that stage. Bind overrides through nanobind.
C++ subclasses overriding vocabulary creation pass
`DeferInitialization{}` to the protected REMI constructor, then call
`initialize_vocabulary()` in the most-derived constructor. See the
[standalone consumer](../tests/cpp/consumer.cpp). Python subclasses can
append labels to `super()._create_base_vocabulary()` during initialization.

| Purpose | C++ hook | Python hook |
| --- | --- | --- |
| Declare base tokens | `create_base_vocabulary` | `_create_base_vocabulary` |
| Collect events | `create_global_events`, `create_track_events` | `_create_global_events`, `_create_track_events` |
| Place time tokens in a stream | `add_time_events` | `_add_time_events` |
| Replace stream construction | `score_to_tokens` | `_score_to_tokens` |
| Decode streams | `tokens_to_score` | `_tokens_to_score` |

For example, a `PhraseREMI` subclass can extend the base vocabulary with
`Phrase_Start`, call the parent time-event hook, then insert
`Event("Phrase", "Start", time=bar.time)` before selected bars.
Its decoder can remove the marker before delegating to REMI. Both encoding
paths must include the marker's ID.
Test a Python override called through the native pipeline and a C++ override
called through a `MusicTokenizer&`. Exercise custom bar and track attribute
controls through their existing computation hooks as well.

Keep the GIL released during native processing. Acquire it for Python overrides
and conversion of Python objects. Materialize the public events needed by a
Python override only when that hook is active. Propagate callback exceptions.

### Bindings and documentation

Exchange Python scores through Symusic's whole-score Arrow interface. Keep
conversion outside the native tokenizer. Generate nanobind docstrings from
public C++ header comments using Doxygen XML. Include Python-specific return
shapes, keyword names and overloads in the installed stubs. Check `help()`
and IDE hover on `miditok.REMI`, `encode` and `encode_ids` through public imports.

## REMI acceptance case

Use [test_remi_reference_ids](../tests/test_remi_reference.py) for the first native
consumer and installed Python package. At 480 ticks per quarter, the piano plays
MIDI pitch 60 at tick 0 for 480 ticks with velocity 64, then pitch 62 at tick
2160 for 240 ticks with velocity 120. The reference config uses pitches 60–62,
two subdivisions per beat over the range `(0, 2)`, two velocity bins, and
disables time signatures and dedicated drum pitches.

| Bar | Tokens in order | IDs | Event ticks after preprocessing |
| --- | --- | --- | --- |
| 1 | `Bar_None Position_0 Pitch_60 Velocity_63 Duration_1.0.2` | `4 14 5 8 11` | `0 0 0 0 0` |
| 2 | `Bar_None Position_1 Pitch_62 Velocity_127 Duration_0.1.2` | `4 15 7 9 10` | `8 9 9 9 9` |

Check all 22 vocabulary entries. Decode the fixed IDs independently of the
encoder. Expect two ticks per quarter and notes `(0, 2, 60, 63)` and
`(9, 1, 62, 127)` in onset, duration, pitch, velocity order.
Compare `encode` and `encode_ids` on this case, then on a two-track score in
both stream modes. Repeat with a fixed trained model when that backend lands.
