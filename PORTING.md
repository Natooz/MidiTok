# MidiTok 4 C++ port

Build one C++20 implementation for native applications and the Python package.
Use MidiTok at `4c269c4` as the behavior reference. Consult LibMusicTok for
integration ideas and implement the algorithms from MidiTok's own sources.
Follow the [native API and binding specification](specs/cpp-api.md) for the
shared interfaces and the first REMI acceptance case.

## Build and test the alpha

The root project builds MidiTok 4.0.0a1 with all ten tokenizers in C++.
REMI, TSD and MIDILike support chords, rests, intervals, tempos, time and key
signatures, program changes, controllers, sustain pedals, bends and attribute
controls. Structured keeps a fixed pattern of fields for each note. BEAT
interleaves tracks in four-step beats and preserves repeated programs.
MMM encodes tracks separately with REMI, TSD or MIDILike and joins them by
default. See the [track handling examples](specs/cpp-api.md#mmm-tracks).
PerTok preserves performance timing with overlapping beat grids and optional
[signed tick offsets](specs/cpp-api.md#pertok-microtiming).
CPWord and Octuple use fixed-width rows. MuMIDI uses shorter rows for metric,
program and chord events. These formats have one vocabulary per field and
do not support subword training.

Python modules live in `bindings/python/miditok/`. Use the published 3.1.1
wheel for [local comparisons](#comparing-3x-and-4x). The new JSON artifacts
require MidiTok 4.

Initialize the pinned dependencies before building from a Git checkout.

```sh
git submodule update --init --recursive
```

The Python source distribution includes the required C++ sources and headers.
Building a wheel from it requires no Git checkout. Python build dependencies
and Rust crates must still be available locally or downloaded.

### Standalone C++

Use a C++20 compiler and CMake 3.21 or newer. The default build requires
no Python, Doxygen, Rust or ABC tools. CMake reuses existing targets and
installed dependencies, then checks `3rdparty/symusic` and `3rdparty/json`.
It can fetch missing sources unless `-DFETCHCONTENT_FULLY_DISCONNECTED=ON`
is set. To work on a separate Symusic checkout, pass
`-DFETCHCONTENT_SOURCE_DIR_SYMUSIC="$PWD/../symusic"`. To supply JSON headers,
pass `-DNLOHMANN_JSON_INCLUDE_DIR=/path/to/include` to both CMake projects.

Standalone and wheel Release builds enable link-time optimization (LTO) for
MidiTok and bundled Symusic when the toolchain supports it. A parent CMake
project controls its own settings. For development or to reuse a static
archive with a different toolchain, pass `-DCMAKE_INTERPROCEDURAL_OPTIMIZATION=OFF`
to CMake or `-Ccmake.define.CMAKE_INTERPROCEDURAL_OPTIMIZATION=OFF` to the wheel build.

Add `-DMIDITOK_WITH_MODELS=ON` to enable BPE, Unigram and WordPiece.
Cargo builds Hugging Face's [`tk-train`](https://docs.rs/tk-train/) for
training and [`tokenizers` 1.x](https://docs.rs/tokenizers/) for inference
using the versions in [Cargo.lock](model/Cargo.lock). This requires a stable
Rust toolchain. The installed CMake target links the model library automatically.

```sh
cmake -S . -B build/native -DCMAKE_BUILD_TYPE=Release
cmake --build build/native --config Release --parallel
cmake --install build/native --config Release --prefix build/prefix
cmake -S tests/cpp -B build/consumer -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_PREFIX_PATH="$PWD/build/prefix"
cmake --build build/consumer --config Release
ctest --test-dir build/consumer -C Release --output-on-failure
```

See the [consumer](tests/cpp/consumer.cpp) and its [CMake project](tests/cpp/CMakeLists.txt)
for an example of linking the installed library with `find_package(miditok CONFIG REQUIRED)`.

### Optional standalone ABC support

Add `-DMIDITOK_WITH_ABC=ON` to the MidiTok configure command above. Install
the libuv development package (CMake target `libuv::uv` or pkg-config
`libuv`). Build Symusic's companion executables separately and make them
available before running CTest or an application that uses ABC.

```sh
cmake -S 3rdparty/symusic/packages/symusic-abc -B build/abc -DCMAKE_BUILD_TYPE=Release
cmake --build build/abc --config Release
cmake --install build/abc --config Release --prefix build/abc-tools
export MIDITOK_ABC_BIN="$PWD/build/abc-tools/bin"
```

With the environment variable unset, MidiTok searches `PATH` for Symusic's
`abc2midi` and `midi2abc`. Both must support the Symusic framed pipe protocol.
The [standalone API](specs/cpp-api.md#abc-files) handles self-contained ABC
files independently of Rust. Python continues to use `symusic[abc]`.

### Python wheel

The wheel enables models by default. Install Rust, Cargo, Doxygen and
Python 3.11 or newer. Use a separate environment so the
reference installation keeps Symusic 0.6. Build both libraries from the same
Symusic checkout while version 0.7 is unavailable on PyPI.

```sh
uv venv build/venv
source build/venv/bin/activate
uv pip install build ty ./3rdparty/symusic ./3rdparty/symusic/packages/symusic-abc
python -m build -Ccmake.define.FETCHCONTENT_FULLY_DISCONNECTED=ON
uv pip install "$(echo dist/miditok-4.0.0a1-*.whl)[tests]"
python -m pytest
python -c "import miditok, pathlib, shutil; shutil.copy(pathlib.Path(miditok.__file__).with_name('_core.pyi'), 'bindings/python/miditok')"
ty check --python "$VIRTUAL_ENV"
```

The regression suite includes the [two-bar case](tests/test_remi_reference.py).
The native wheel also checks a digest of every ID in `POP909_008.mid` against
the 3.x output. Symusic 0.7 resamples both ends of a note, so REMI scales
each duration separately to preserve the reference IDs.

### Comparing 3.x and 4.x

This optional comparison runs locally. From the repository root, keep the
4.x wheel environment active and install the published 3.x reference in a
separate environment. MidiTok 3.1.1 imports the trainers API from Tokenizers 0.x.

```sh
uv venv --python 3.11 build/reference
uv pip install --python build/reference/bin/python miditok==3.1.1 symusic==0.6.0 tokenizers==0.23.3 pytest
build/reference/bin/python -m tests.tokenizer_parity build/parity
python -m tests.tokenizer_parity build/parity
```

The [comparison](tests/tokenizer_parity.py) reuses the parameter sets in
`test_tokenize.py`. It snapshots 3.x score events, vocabulary order, per-stream
IDs and decoded musical data. The wheel checks 5,600 score/configuration pairs
on identical in-memory scores, with 1,585 each for REMI, TSD and MIDILike,
459 for MMM, 45 for Structured, 41 for PerTok, 117 for CPWord, 69 for Octuple
and 57 each for MuMIDI and BEAT.
It checks each fast encoding against its full sequence and requires zero
token errors. File parsing, training and Python
extensions have separate tests. For trained inputs, keep the full sequence
when decoding ambiguous raw IDs that could also be base IDs.

## Shared C++ and Python test cases

The [manifest](tests/cases/manifest.json) drives the [CTest executable](tests/cpp/shared_cases.cpp)
and the [wheel tests](tests/native/test_shared_cases.py). Both construct their
own tokenizers and scores. Run one case by its manifest name with the wheel
environment active and the standalone build above installed.

```sh
ctest --test-dir build/consumer -C Release -R shared.beat_repeated_program --output-on-failure
python -m pytest tests/native/test_shared_cases.py -k beat_repeated_program
```

- [x] Share the two-bar REMI example, `POP909_008.mid` and a BEAT score with
  two tracks sharing a program across a 4/4 to 6/8 change.
- [x] Record vocabulary order, per-stream IDs, row boundaries and decoded
  events from the 3.x reference. Keep MIDI reader coverage separate from
  in-memory scores.
- [x] Check `encode`, `encode_ids`, `tokens_errors` and decoding the expected
  IDs before and after tokenizer save/load. Report the first differing step
  or event within each case.
- [x] Test the installed C++ library without Python and run the same cases
  against the wheel. The base build runs 11 cases. Model-enabled builds run
  all 14 cases.
- [x] Cover all ten tokenizers, including variable-width MuMIDI rows,
  signed PerTok offsets, multiple TSD streams and 36 malformed or partial
  streams. Each `invalid` entry specifies the expected number of errors and
  the surviving notes as `[pitch, time, duration]`. A null note list means
  decoding must reject the input with a width error.

To add a case, use paths relative to the manifest. Supply a MIDI path or
[score events](tests/tokenizer_parity.py), shared config overrides and any
tokenizer-specific options. Capture `expected/<name>.json` separately with
3.x. List each vocabulary in ID order and each stream in time order, with
one nested array per compound step. Review changes to these files explicitly.
The runners only read them.

The fixed [BPE](tests/cases/two_bars_bpe.json),
[WordPiece](tests/cases/two_bars_wordpiece.json) and
[Unigram](tests/cases/two_bars_unigram.json) artifacts use the 4.x format.
They were trained on the two-bar REMI sequence with a target vocabulary of
30. WordPiece and Unigram also saw a variant with first pitch 61. The tests
load the models without retraining, check their learned IDs and reuse the
3.x base IDs and decoded score.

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
- [x] Migrate the shared fixtures for all ten tokenizers to
  [Symusic 0.7](#shared-test-matrix).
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

## Compatibility tests against the installed 4.x wheel

Run these commands from the repository root in the [wheel environment](#python-wheel).
The first suite uses the same pytest functions, MIDI and ABC files, parameters
and assertions as the 3.x suite. The second covers native APIs and packaging.

```sh
python -c "import miditok._core as core; print(core.__file__)"
python -m pytest tests --ignore=tests/native -q -rfEs
python -m pytest tests/native
```

### Shared test matrix

- [x] Each OS and Python pair in the [CI matrix](.github/workflows/test.yml)
  [builds once](.github/workflows/build-and-test.yml), then runs lint and tests
  in parallel. Both jobs install the same MidiTok, Symusic and Symusic ABC wheels.
  The lint job runs Ruff once per workflow and checks each wheel's generated
  stub with ty. Either job can be rerun without rebuilding the wheels.
- [x] Compare the 3.x and 4.x collections with `--collect-only -q`. Both have
  6,735 matching test IDs. The original 6,721 cases gained one REMI reference
  test, nine cases when the key-signature test was split by tokenizer and
  four shared score utility cases.
- [x] Migrate the shared fixtures to Symusic 0.7, including typed event lists,
  tempo and key attributes and pedals derived from CC64. Preserve the 3.x run.
- [x] Expose the release policy, duration conversion and default tempo to the
  original helpers. Check independent reference and decoded note lists when
  duration tokens are disabled.
- [x] Run the original single-track, difficult MIDI, multitrack, ABC and I/O
  cases for each ported tokenizer, plus applicable preprocessing cases.
  - [x] REMI
  - [x] TSD
  - [x] MIDILike
  - [x] Structured
  - [x] CPWord
  - [x] Octuple
  - [x] MuMIDI
  - [x] BEAT
  - [x] MMM with REMI, TSD and MIDILike
  - [x] PerTok
- [x] Run the applicable attribute control, sequence, training, save/load,
  utility and method tests. Include tensor inputs, legacy MidiFile conversion
  and MIDI dataset tokenization with relative paths and collision handling.
- [x] Check [dataset processing](tests/native/test_dataset.py) with parallel
  validation, mixed MIDI and ABC inputs, conflicting output names, learned IDs,
  explicit deletion, instrument limits, drum kits and pitch ranges.
  Exercise validation, filtering and grouping in the [C++ consumer](tests/cpp/consumer.cpp).
- [x] Run the original multitrack augmentation test against the wheel. Check
  [score transforms and dataset output](tests/native/test_augmentation.py),
  including all 128 instrument ranges, drums, signed duration offsets,
  serial and parallel output, filename collisions and Python ABC conversion.
- [x] Run all 260 PyTorch dataset and collator cases against the wheel, including
  parallel splitting and process-based pre-tokenization. Check [training
  splits](tests/native/test_splitting.py), BOS/EOS placement, saved token rows,
  ABC input and trained tokenizer state in workers.
- [x] Run all four local [Hub cases](tests/test_hf_hub.py) and remove the last
  expected-failure markers. Check [automatic loading](tests/native/test_hub.py)
  for all ten tokenizer types, trained IDs and upload contents offline.
- [x] Load untrained artifacts saved by the Python 3.14 wheel in a Python 3.10
  build without the model engine or Hub client. Check all ten tokenizer types.

### Remaining cases

The offline suite skips the live Hub round trip and three unsplit WordPiece
cases. Windows also skips three unsplit Unigram cases because of previous
worker crashes. See [release readiness](#release-readiness) for results.

## Feature parity

For each tokenizer, bind its public API and run the relevant pytest cases before
marking it complete. Compare vocabulary order and IDs with the reference revision
on the same in-memory score to isolate changes in file parsing.

- [x] Implement the shared preprocessing, timing, event ordering, vocabulary,
  special tokens, flat streams and token error checks used by REMI.
- [x] Match the original base REMI MIDI matrix, including multitrack and
  program changes. Run the existing controller and meter-change tests.
- [x] Limit token error checks to musical data and compound row structure.
- [x] Compare [malformed timing, note and compound row cases](#malformed-streams)
  against 3.x in all ten tokenizers.
- [x] Run the standalone base tests with AddressSanitizer and UndefinedBehaviorSanitizer.
  Compile Symusic, MidiTok and the consumer with the same instrumentation.
  The Linux base consumer job sets these flags for the standalone build only.
- [x] Check decoded track names against all 128 General MIDI programs and
  include names in shared score comparisons. Always use `Drums` for percussion,
  including when 3.x incorrectly named the drum track after program zero.
- [x] Port TSD, MIDILike and Structured.
- [x] Port CPWord, Octuple and MuMIDI with pooled vocabularies. Check
  [row shapes and per-field additions](tests/native/test_compound.py),
  including empty scores, clipping and saved token files.
- [x] Port BEAT, including repeated programs, bar-aligned metadata, four-step
  patterns, split points and sustains across denominator changes.
- [x] Port PerTok with configurable microtiming. Verify overlapping grids,
  position and time-shift modes, offset rounding, validation and trained
  tokenizer reloads.
- [x] Port MMM with REMI, TSD and MIDILike. Check track delimiters, repeated
  programs, per-track attribute controls, model training and splitting joined
  streams back into separate tracks.
- [x] Port bar and track attribute controls and test Python subclass overrides
  for both tokenizers and controls.
- [x] Port [score and dataset augmentation](specs/cpp-api.md#score-and-dataset-augmentation)
  to C++ and expose all three functions in Python.
- [x] Implement [training splits](specs/cpp-api.md#training-splits) in C++.
  Expose them in Python and restore DatasetMIDI, DatasetJSON and DataCollator
  in the optional `pytorch` extra.
- [x] Implement [dataset tokenization and filtering](specs/cpp-api.md#dataset-tokenization-and-filtering)
  in C++, including validation callbacks, parallel workers and hosted ABC input.
  Bind native `filter_dataset` and `merge_tracks_per_class` in Python.
- [x] Expose [score utilities](specs/cpp-api.md#score-utilities) in C++ and Python.
  Check `get_score_programs`, `is_track_empty`, `compute_ticks_per_bar` and
  `detect_chords` with the [shared pytest cases](tests/test_utils.py) and
  the standalone C++ consumer.
- [x] Restore [Hub integration](docs/hf_hub.rst) in Python. Local save and
  reload use native artifacts. Remote operations use the optional `hub` extra.
- [x] Implement C++ and Python save/load round trips with versioned artifacts
  for all ten tokenizers, including configs, field vocabularies, trained
  models for flat tokenizers and token files.
- [x] Add optional Hugging Face Tokenizers support behind a private C ABI.
  Cover BPE, Unigram and WordPiece training, retraining and inference from
  files and the Python training iterator. The 3.x tests skip unsplit WordPiece.
- [x] Move inference to Tokenizers 1.x and keep native training with `tk-train`.
  Check existing MidiTok 4 model files and vocabulary additions after training.
- [x] Check fixed BPE, Unigram and WordPiece models against both public APIs.
- [x] Test [trainer options](specs/cpp-api.md#model-training) for BPE,
  Unigram and WordPiece, including saved models and retraining.
- [x] Count segmented words incrementally and [measure peak memory](#training-memory).
- [x] Add optional C++ ABC file conversion through the Symusic companion tools'
  framed pipe protocol. Use `symusic[abc]` in Python. Test both routes and
  converter failures.

### Malformed streams

The 36 shared cases check validation and decoding independently, before and
after reloading each tokenizer. We ran the same token labels through 3.x.
Both results matched in 27 cases. The other nine differences are deliberate.

| Cases | MidiTok 4 behavior |
| --- | --- |
| REMI adjacent pitches | Adjacency alone contributes no error. Duplicate detection remains configurable. |
| MIDILike release at onset | Count one error for a zero-length note. Preserve the decoded note as in 3.x. |
| MMM empty track | Return zero errors and no notes. |
| CPWord empty metric, missing duration, missing program, backward position | Count one error for each malformed row. |
| Octuple padding | Count the row as invalid and skip it during decoding. |
| MuMIDI truncated note | Count one error and raise a width error on decode. |

For local sanitizer runs, add the following argument to **both** Release
configuration commands in [Standalone C++](#standalone-c) with Clang or GCC.
Use a clean build directory and build Symusic from source in that build.

```sh
-DCMAKE_CXX_FLAGS_RELEASE="-O1 -g1 -fsanitize=address,undefined -fno-sanitize-recover=all -fno-omit-frame-pointer"
```

### Training memory

Peak process RSS in MiB on macOS arm64 with Python 3.14, measured in fresh
processes with `resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024**2`.
Both wheels used default REMI and BPE. The baseline was the previous 4.x
implementation at `826f1a6`.

| Training input | Buffered IDs | Incremental word counts |
| --- | ---: | ---: |
| 20,000 copies of a 128-symbol word | 76.8 | 27.8 |
| 200,000 copies of the same word | 447.1 | 27.7 |
| 17 one-track MIDI files repeated 12 times | 178.3 | 121.1 |

For the first two runs, use `word = "".join(chr(i + 33) for i in range(4, 132))`
and `t.train(len(t) + 24, "BPE", iterator=(word for _ in range(n)))`.
For the MIDI run, pass `files_paths=sorted(Path("tests/MIDIs_one_track").glob("*.mid")) * 12`
and a target of `len(t) + 128`. Peak memory still depends on the largest input,
the distinct words and the trainer's working storage.

## Release checks

### Documentation and IDE support

- [x] Build [Sphinx](docs/conf.py) against the installed 4.x wheel and
  resolve build warnings.
- [x] Configure [Read the Docs](.readthedocs.yaml) to build the 4.x wheel,
  install documentation dependencies and run the Python examples.
- [x] Verify the [hosted PR documentation](https://miditok--297.org.readthedocs.build/en/297/).
  Check version 4.0.0a1, the REMI constructor, training and native score utilities.
- [x] Audit C++ docstrings, Python signatures and generated `.pyi` files.
  Compare public stub descriptions with [runtime help](tests/native/test_remi.py)
  and check IDE completion and hover text with the ty language server.
- [x] Run `ty` on all of `bindings/python` and `tests` with the installed wheel's
  generated `_core.pyi` on Python 3.11 and 3.15.
- [x] Document `encode_ids()`, lazy events, training and customization with
  [runnable Python examples](docs/examples.rst).
- [x] Compile and run the [standalone C++ guide](docs/cpp.rst) with the
  MIDI-only build and with models and ABC enabled.
- [x] Write a [3.x to 4.x migration guide](docs/migration.rst) covering
  Symusic 0.7, Python changes and incompatible artifact formats.

Use the [wheel environment](#python-wheel) to check the documentation locally.
Rebuild and reinstall the wheel after changing header comments, bindings or
packaged Python docstrings. Refresh the local copy of `_core.pyi` using the
wheel instructions above so `ty` checks the same signatures that users install.

```sh
uv pip install "$(echo dist/miditok-4.0.0a1-*.whl)[docs]"
python -m sphinx -W -E -b doctest docs docs/_build/doctest
python -m sphinx -W -E -b html docs docs/_build/html
```

### Release readiness

- [x] Require Python 3.11 or newer in package metadata and CMake.
- [x] Check that cibuildwheel selects 30 wheels for CPython 3.11–3.15 across
  manylinux x86_64, musllinux x86_64 and aarch64, macOS arm64 and x86_64,
  and Windows x86_64.
- [x] Build and test the 15 musllinux and Intel macOS wheels locally. Each
  passed 134 tests and strict Twine checks. These jobs skip the three dataset
  cases that require PyTorch. The five macOS arm64 wheels passed all 137 tests.
- [ ] Manually run the [publishing workflow](.github/workflows/publish-pypi.yml)
  and confirm it produces five tested wheels per platform and one sdist.
  Manual runs use the pinned Symusic sources and skip the upload. Only
  publishing a GitHub release triggers an upload to PyPI.
- [x] Verify the [3.10 and 3.14 CI run](https://github.com/Natooz/MidiTok/actions/runs/49277588841)
  on Linux, macOS and Windows. Each job passed 133 native tests. Linux and
  macOS passed 6,731 compatibility cases and Windows passed 6,728.
- [x] Build macOS arm64 wheels from the sdist for Python 3.10 through 3.15.
  Each passed the 133 native tests and 6,731 compatibility cases, including
  the two PyTorch multiprocessing cases rerun with shared memory access.
- [x] Confirm the previous Python 3.10 and 3.15 CI matrix passed on all three
  platforms.
- [x] Exercise installed C++ consumers on macOS with the base build (12 tests),
  ABC only (15), models only (15) and both features (18).
- [x] Validate the sdist and six macOS wheels with Twine. Check clean runtime
  installs, MIDI round trips, test dependencies and all 18 cibuildwheel selectors.
- [x] Confirm the [original publishing dry run](https://github.com/Natooz/MidiTok/actions/runs/49534768832)
  produced six tested wheels per platform and one sdist for Python 3.10–3.15.
- [x] Run the live Hub round trip separately with `HF_TOKEN_HUB_TESTS`.
  The private `Natooz/MidiTok-tests` upload and fresh download passed.
- [ ] Confirm [Symusic](https://pypi.org/project/symusic/) 0.7 or newer and
  its ABC companion are available on PyPI before publishing the alpha.
  The release workflow resolves them from PyPI to check the published packages.

### Performance

- [x] [Benchmark all ten tokenizers](benchmarks/README.md) in MidiTok 3, the
  Python wheel and standalone C++ on identical fixtures. Report parsing,
  conversion, preprocessing, full and IDs-only encoding, decoding and peak memory.
- [x] Profile and optimize compound and BEAT decoding. Check the resulting IDs
  and decoded scores against the 3.x reference.
- [x] Defer Python event construction until first access. Measure encoding
  with and without event access and verify edits and serialization.
- [x] [Compare Symusic 0.6 and 0.7 MIDI parsing](benchmarks/README.md#midi-parsing)
  on the original three fixtures. Restoring the default ThinLTO build cut
  the Maestro_7 file read from 738 to 500 µs, versus 491 µs on 0.6.
  Enabling LTO in MidiTok Release builds cut standalone read times by 28–31%.
- [x] [Benchmark serial and parallel dataset tokenization](benchmarks/README.md#dataset-tokenization).
  Eight workers sped up 4.x by 5.49× on 28 files and 6.75× on eight copies
  of the same corpus. All saved per-track IDs matched serial 3.x.
- [x] Align saved programs and training note counts with retained tracks.
  All 143 tracks retained their instruments and drum kit numbers after decoding.
  Combined REMI IDs matched 3.x on all 28 files, including those with control-only tracks.
- [x] [Compare BPE, Unigram and WordPiece training time and peak RSS](benchmarks/README.md#subword-training)
  with 3.x on identical bars and on MIDI files. Both versions trained at
  similar speeds on prepared bars. From MIDI, 4.x was 4.87× faster for BPE,
  1.11× for Unigram and 4.85× for WordPiece.
- [x] Measure [standalone binary size and peak memory](benchmarks/README.md#standalone-c-footprint)
  for the C++-only base build. On macOS arm64, the stripped MinSizeRel
  REMI executable was 261 KiB. Peak RSS for IDs-only encoding ranged from
  2.67 to 7.38 MiB across the three fixtures.

### Final cleanup

- [x] Remove the legacy Python tokenizers and move the shared Python modules
  into `bindings/python/miditok/`. Retain the shared regression cases.
- [x] Remove the separate 3.x project and the CI comparison step. Run both
  pytest suites on the installed wheel and keep the 3.1.1 comparison local.
- [x] Verify the cleaned package on macOS arm64 with Python 3.11 and 3.15.
  Each wheel passed 6,867 tests, including two PyTorch tests rerun with
  shared memory access. Four cases were skipped in each environment.
  All 5,600 comparisons matched the published MidiTok 3.1.1 reference.
- [ ] Update the README, installation instructions and examples for 4.x.
