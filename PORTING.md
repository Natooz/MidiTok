# MidiTok 4 C++ port

Build one C++20 implementation for native applications and the Python package.
Use MidiTok at `4c269c4` as the behavior reference. Consult LibMusicTok for
integration ideas and implement the algorithms from MidiTok's own sources.
Follow the [native API and binding specification](specs/cpp-api.md) for the
shared interfaces and the first REMI acceptance case.

## Build and test the alpha

The root project builds MidiTok 4.0.0a1 with seven native tokenizers.
REMI, TSD and MIDILike support chords, rests, intervals, tempos, time and key
signatures, program changes, controllers, sustain pedals, bends and attribute
controls. Structured keeps a fixed pattern of fields for each note.
CPWord and Octuple use fixed-width rows. MuMIDI uses shorter rows for metric,
program and chord events. These formats have one vocabulary per field and
do not support subword training.

Use the separate 3.x project under `src/` for PerTok, BEAT, MMM and
the reference tests. The new JSON artifacts require MidiTok 4.

### Standalone C++

Use a C++20 compiler and CMake 3.21 or newer. These commands use the sibling
Symusic 0.7 checkout with its submodules initialized. Omit the source override
to let CMake find an installed Symusic package or fetch the pinned commit.
The default build requires no Python, Doxygen, Rust or ABC tools. CMake
locates the nlohmann/json headers or downloads them. For offline builds pass
`-DNLOHMANN_JSON_INCLUDE_DIR=/path/to/include`.
Add `-DMIDITOK_WITH_MODELS=ON` to enable BPE, Unigram and WordPiece with
Hugging Face Tokenizers. This build requires a stable Rust toolchain and
Cargo. The installed CMake target links the model library automatically.

```sh
cmake -S . -B build/native -DCMAKE_BUILD_TYPE=Release \
  -DFETCHCONTENT_SOURCE_DIR_SYMUSIC="$PWD/../symusic"
cmake --build build/native --config Release --parallel
cmake --install build/native --config Release --prefix build/prefix
cmake -S tests/cpp -B build/consumer -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_PREFIX_PATH="$PWD/build/prefix"
cmake --build build/consumer --config Release
ctest --test-dir build/consumer -C Release --output-on-failure
```

See the [consumer](tests/cpp/consumer.cpp) and its [CMake project](tests/cpp/CMakeLists.txt)
for an example of linking the installed library with `find_package(miditok CONFIG REQUIRED)`.

### Python wheel

The wheel enables models by default. Install Rust, Cargo, Doxygen and
Python 3.10 or newer. Use a separate environment so the
reference installation keeps Symusic 0.6. Build both libraries from the same
Symusic checkout while version 0.7 is unavailable on PyPI.

```sh
uv venv build/venv
source build/venv/bin/activate
uv pip install build pytest tqdm ty ../symusic
python -m build -Ccmake.define.FETCHCONTENT_SOURCE_DIR_SYMUSIC="$PWD/../symusic"
uv pip install dist/miditok-4.0.0a1-*.whl
python -m pytest
python -m pytest tests/test_preprocess.py tests/test_attribute_controls.py tests/test_toksequence.py -k 'MuMIDI or REMI or TSD or MIDILike or preserve_commands or time_quantization_sections or test_toksequence'
python -m pytest tests/test_train.py tests/test_saving_loading_config.py -k 'not pertok'
ty check --python "$VIRTUAL_ENV"
```

Run the 3.x reference separately from the repository root with
`uv run --project src --extra tests pytest tests --ignore=tests/native`.
Both environments run the [two-bar case](tests/test_remi_reference.py).
The native wheel also checks a digest of every ID in `POP909_008.mid` against
the 3.x output. Symusic 0.7 resamples both ends of a note, so REMI scales
each duration separately to preserve the reference IDs.

### Comparing 3.x and 4.x

Run these commands from the root with the wheel environment active. The first
command runs the reference interpreter. The second runs the installed wheel.

```sh
uv run --project src --extra tests python -m tests.tokenizer_parity build/parity
python -m tests.tokenizer_parity build/parity
```

The [comparison](tests/tokenizer_parity.py) reuses the parameter sets in
`test_tokenize.py`. It snapshots 3.x score events, vocabulary order, per-stream
IDs and decoded musical data. The wheel checks 5,043 score/configuration pairs
on identical in-memory scores, with 1,585 each for REMI, TSD and MIDILike,
45 for Structured, 117 for CPWord, 69 for Octuple and 57 for MuMIDI.
It checks each fast encoding against its full sequence and requires zero
token errors. File parsing, training and Python
extensions have separate tests. For trained inputs, keep the full sequence
when decoding ambiguous raw IDs that could also be base IDs.

## Compatibility baseline

- [x] Keep the tested Python API, including custom tokenizers and attribute
  controls. Use a new versioned format for configs, tokenizers and token files.
- [x] Record the original pytest collection of 6,721 cases across 12 modules.
  Reproduce it with `python -m pytest --collect-only -qq` at the reference
  revision with Symusic 0.6.0. Compare case names and parameters during the port.
- [x] Capture the [two-bar REMI reference](tests/test_remi_reference.py) in
  `test_remi_reference_ids`. Check the vocabulary, IDs and decoded notes
  independently so a matching change to both directions cannot hide a regression.
- [x] Build Symusic 0.7.0 from source, run its standalone C++ consumer, and
  verify the Python extension, generated stubs and whole-score Arrow round trip.
- [ ] Migrate fixtures to Symusic ≥0.7. Use `Score(tpq=...)`, typed event lists
  and CC64 controls for sustain. Check the derived `pedals()` values.
- [x] Remove the two trailing line feeds after the last MIDI chunk in
  `tests/MIDIs_multitrack/d6caebd1964d9e4a3c5ea59525230e2a.mid` when migrating.
  Verify all 2,852 notes load. Check track grouping on multitrack and empty
  inputs, since the 0.7 reader can return different track counts.

## First milestone — REMI in C++ and Python

- [x] Export `miditok::miditok` from CMake and link `symusic::symusic`.
  Build a standalone C++ consumer with Python, Rust and ABC support disabled.
- [x] Implement `TokenizerConfig`, `Event`, `TokSequence`, `MusicTokenizer` and
  the REMI operations needed by the reference case. Accept a tick-based
  Symusic score or MIDI path and return a tick-based score on decode.
- [x] Verify the standalone consumer produces the reference IDs and notes.
  Repeat with a real MIDI fixture.
- [x] Package the same core with nanobind and scikit-build-core. Use Symusic's
  whole-score Arrow interface for Python score exchange. Measure conversion
  separately from MIDI parsing and tokenization.
- [x] Run the reference through the installed Python package. Preserve sequence
  shapes, mutability, slicing, concatenation and `dataclasses.replace` behavior.
- [x] Generate binding docstrings from public header comments via Doxygen XML.
  Ship nanobind-generated stubs with docstrings and `py.typed`. Check the public
  imports, `help()`, type completion and IDE hover text for REMI and its methods.

## Feature parity

For each tokenizer, bind its public API and run the relevant pytest cases before
marking it complete. Compare vocabulary order and IDs with the reference revision
on the same in-memory score to isolate changes in file parsing.

- [x] Implement the shared preprocessing, timing, event ordering, vocabulary,
  special tokens, flat streams and token error checks used by REMI.
- [x] Match the original base REMI MIDI matrix, including multitrack and
  program changes. Run the existing controller and meter-change tests.
- [ ] Check malformed streams and custom transition graphs against 3.x.
- [x] Port TSD, MIDILike and Structured.
- [x] Port CPWord, Octuple and MuMIDI with pooled vocabularies. Check
  [row shapes and per-field additions](tests/native/test_compound.py),
  including empty scores, clipping and saved token files.
- [ ] Port PerTok and BEAT.
- [ ] Port MMM with each supported base tokenizer.
- [x] Port bar and track attribute controls and test Python subclass overrides
  for both tokenizers and controls.
- [ ] Port augmentation, score utilities, splitting, dataset tokenization,
  filtering and dataset helpers. Keep Hub and PyTorch integrations in
  Python and test their calls into the native core, including multiprocessing.
- [x] Implement C++ and Python save/load round trips with versioned artifacts
  for the seven tokenizers, including configs, field vocabularies, trained
  models for flat tokenizers and token files.
- [x] Add optional Hugging Face Tokenizers support behind a private C ABI.
  Cover BPE, Unigram and WordPiece training, retraining and inference from
  files and the Python training iterator. The 3.x tests skip unsplit WordPiece.
- [ ] Add fixed learned-model fixtures, check custom trainer options and
  measure memory on large corpora. Training currently buffers the base IDs.
- [ ] Add optional C++ ABC file conversion through the Symusic companion tools'
  framed pipe protocol. Use `symusic[abc]` in Python. Test both routes and
  converter failures.

## Release checks

- [ ] Run the original pytest scenarios against installed wheels on Linux,
  macOS and Windows, retaining Python 3.10 support. Account for all changed
  cases and skips. Exercise native consumers with each optional feature.
- [ ] Check documentation and typed signatures across the public API.
- [x] [Benchmark REMI](benchmarks/README.md) in MidiTok 3, the Python wheel and
  standalone C++ on identical fixtures. Report parsing, conversion, encoding,
  decoding and peak memory separately.
