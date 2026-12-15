# Benchmarks

This directory contains several benchmarks, measuring in particular encoding-decoding speeds, training speeds and sequence lengths.
They are intended to give you reference points and help you to choose your tokenization parameters.

## Native tokenizers

Build and install the [C++ library and Python wheel](../PORTING.md) first.
On Linux or macOS, run these commands from the repository root with the wheel
environment active. Use a separate interpreter for the 3.x reference.

```sh
uv venv --python 3.11 build/reference
uv pip install --python build/reference/bin/python miditok==3.1.1 symusic==0.6.0 tokenizers==0.23.3 pytest
cmake -S benchmarks/native -B build/bench -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_PREFIX_PATH="$PWD/build/prefix"
cmake --build build/bench --config Release
python -m benchmarks.tokenizers build/reference/bin/python build/bench/bench_tokenizers > timings.csv
```

Append `--only CPWord Octuple` to the Python command to select a subset.
The [runner](tokenizers.py) compares both Python readers' score fields, then
checks every ID, row boundary and decoded note count across 3.x, the wheel
and [standalone C++](native/tokenizers.cpp). Both native builds also check
`encode_ids` against full encoding. The [compatibility suite](../tests/tokenizer_parity.py)
checks decoded musical fields on a larger set of scores.

Each untrained tokenizer uses one combined stream with programs. The same
settings apply across implementations for each tokenizer.

- Tempos are enabled except for Structured and PerTok. On POP909_008, 3.x
  PerTok passes a fractional tempo tick to Symusic 0.6.0 and decoding fails.
  PerTok still uses microtiming with 320 ticks per quarter, 30 bins and a
  maximum shift of 0.125.
- REMI, TSD and MIDILike enable chords, rests, pedals and bends.
- MMM uses TSD. Octuple and MuMIDI use 2,048 bar embeddings to avoid clipping.

### Sample run on macOS ARM64

Across [all 90 measurements](native/macos-arm64.csv) on POP909_008, Aicha and
Maestro_7, the wheel's median speedups over 3.x were **13.5× for encode()**,
**5.0× for encode() including event access** and **32.6× for decode()**.
These are medians of the 30 paired speedups. Preprocessing was faster in 21
cases. Parsing took longer in all 30 cases with the original Symusic 0.7
build, which had link-time optimization disabled. The [parser comparison](#midi-parsing)
below repeats the reads with the default build settings.

### Python event construction

The wheel now constructs the editable Python `Event` list the first time
`sequence.events` is read. For callers that skip event access, the median
speedup over the previous wheel was **2.9×**. Including first access,
overall time was similar (median speedup 1.02×). MuMIDI already
returned an empty event list, so its timings changed little.

The table shows Maestro_7 in milliseconds. One step is a flat token or a
compound row. **Previous 4.x** includes eager construction. **4.x + events**
times `tokenizer.encode(score).events` from scratch. Use this column to
compare with 3.x and standalone C++, which already build events during
encoding. The IDs columns measure `encode_ids`.

| Tokenizer | Steps | Encode 3.x | Previous 4.x | Encode 4.x | 4.x + events | Encode C++ | IDs 4.x | IDs C++ | Decode 3.x | Decode 4.x | Decode C++ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| BEAT | 67,930 | 101.20 | 14.64 | 4.66 | 14.24 | 2.29 | 1.21 | 0.93 | 29.89 | 0.91 | 0.45 |
| CPWord | 31,725 | 160.79 | 63.73 | 17.35 | 63.60 | 6.11 | 1.88 | 1.50 | 31.41 | 1.70 | 0.39 |
| MIDILike | 122,749 | 154.02 | 30.02 | 9.87 | 29.23 | 4.45 | 2.19 | 1.82 | 32.79 | 1.45 | 0.92 |
| MMM | 71,814 | 52.31 | 16.19 | 5.63 | 15.84 | 2.35 | 1.03 | 0.67 | 24.77 | 0.64 | 0.27 |
| MuMIDI | 42,173 | 41.65 | 10.51 | 10.39 | 10.34 | 1.74 | 4.76 | 1.75 | 40.23 | 2.18 | 0.56 |
| Octuple | 20,450 | 100.26 | 37.31 | 10.44 | 36.48 | 3.90 | 1.62 | 1.24 | 46.22 | 1.39 | 0.42 |
| PerTok | 133,817 | 207.71 | 31.77 | 9.49 | 30.97 | 3.97 | 1.43 | 1.03 | 43.76 | 0.88 | 0.36 |
| REMI | 100,544 | 122.82 | 24.13 | 8.16 | 24.41 | 3.60 | 1.64 | 1.30 | 28.06 | 0.86 | 0.38 |
| Structured | 102,250 | 83.85 | 23.00 | 7.00 | 22.93 | 2.83 | 0.97 | 0.61 | 22.59 | 0.66 | 0.20 |
| TSD | 97,022 | 129.73 | 22.53 | 7.79 | 23.22 | 3.56 | 1.67 | 1.36 | 32.77 | 0.79 | 0.35 |

The run used Python 3.14.3, the repository's 3.x source with Symusic 0.6.0,
and MidiTok 4.0.0a1 with Symusic 0.7.0 in Release mode. Times are medians of
nine calls after at least 25 ms of warmup, including result disposal. Encoding
starts with an in-memory score and includes preprocessing. Decoding starts
with the full sequence. Arrow measures a separate score round trip. These
timings overlap.

Peak RSS covers a fresh process per row, including imports, warmup and the
retained sequence. The reference environment also loaded PyTorch.

### Decoder optimizations

On Maestro_7, profiling CPWord showed that reading Python lists of IDs took
most of the decode time. The binding now reads integers before checking for
event attributes. C++ caches compound column positions and indexes sustained
BEAT notes by track and pitch. The table compares decode times in milliseconds
against the previous 4.x implementation at `4ac8cda` on the same machine.

| Tokenizer | Wheel before | Wheel after | Speedup | C++ before | C++ after | Speedup |
|---|---:|---:|---:|---:|---:|---:|
| BEAT | 1.98 | 0.91 | 2.2× | 1.56 | 0.45 | 3.4× |
| CPWord | 6.84 | 1.70 | 4.0× | 0.84 | 0.39 | 2.1× |
| MuMIDI | 7.25 | 2.18 | 3.3× | 1.07 | 0.56 | 1.9× |
| Octuple | 5.37 | 1.39 | 3.9× | 1.17 | 0.42 | 2.8× |

## Parsing, dataset tokenization and training

The [workload runner](workloads.py) compares MidiTok 3.1.1
with 4.0.0a1 on an Apple M4 Pro running macOS 27.2.1 arm64. Both environments
used Python 3.14.3, NumPy 2.5.5 and Hugging Face Tokenizers 0.22.2, without
PyTorch. The [CSV](native/workloads-macos-arm64.csv) reports medians of
seven fresh processes per case, alternating build order. Times exclude
interpreter startup, imports and correctness checks.

### MIDI parsing

The earlier 0.7.0 Python extension had `CMAKE_INTERPROCEDURAL_OPTIMIZATION=OFF`.
Rebuilding [the pinned Symusic](../3rdparty/symusic) at `496fca4` with that
setting reproduced the binary byte for byte. The default `ON` adds ThinLTO
to the C++ core in Release builds with Apple Clang 21. On Maestro_7 this
reduced the file read from 738 to 500 µs, within 2% of Symusic 0.6.0.
Reading from bytes still took 11–20% longer than 0.6 on these fixtures.

| Fixture | File 0.6 | File 0.7 off | File 0.7 on | Bytes 0.6 | Bytes 0.7 off | Bytes 0.7 on |
|---|---:|---:|---:|---:|---:|---:|
| POP909_008 | 47.9 | 59.2 | 44.3 | 30.2 | 48.7 | 33.4 |
| Aicha | 158.0 | 231.8 | 166.1 | 140.5 | 231.7 | 168.5 |
| Maestro_7 | 491.4 | 738.4 | 500.3 | 469.3 | 750.1 | 525.2 |

Each cell is µs per call, using the median of nine batches of 64 after a
warmup batch. File reads use `Score(path)` on 0.6 and `Score.read_midi(path)`
on 0.7 with a warm filesystem cache. Bytes use `Score.from_midi(data)` with
the file already in memory. The [score fields](../tests/tokenizer_parity.py)
matched across both entry points and all three builds.

MidiTok's native file APIs link a separate copy of the Symusic C++ library.
Standalone and wheel Release builds now enable LTO for MidiTok and bundled
Symusic when supported. The Python Symusic package controls its own build.

With the [benchmark executable](native/tokenizers.cpp) built using the same
flags each time, switching the standalone library from LTO off to the Release
default reduced file read time by 28–31%. POP909_008 went from 55.5 to 39.7 µs,
Aicha from 236.5 to 163.9 µs and Maestro_7 from 725.2 to 503.2 µs. These are
medians of seven alternating `bench_tokenizers REMI` runs per build, with
identical IDs and decoded note counts.

Two temporary changes isolated further costs in optimized 0.7 on Maestro_7.
Borrowing immutable Python bytes in `register_scores.cpp` reduced the buffer
time from 513 to 468 µs and left file reads nearly unchanged. Forcing Clang
to inline MiniMidi's `Cursor` methods `read_event`, `read_channel`, `read_status`
and `read_vlq` reduced file reads from 480 to 439 µs. These were separate
experiments against a relinked control, with seven runs of nine 48-call
batches. The tables use unmodified sources.

### Dataset tokenization

Default REMI produced 653,466 IDs from 172,502 notes across 28 nonempty MIDI
files in `tests/MIDIs_one_track` and `tests/MIDIs_multitrack`. The 224-file run
uses eight copies under distinct paths to spread worker startup over more
files and balance the 3.x process chunks. Each cell times one complete
`tokenize_dataset` call in ms, including worker setup, reads and JSON writes.
3.x uses processes for parallel work and 4.x uses C++ threads.

| Files | Version | 1 worker | 2 workers | 4 workers | 8 workers | 1 to 8 speedup |
|---:|---|---:|---:|---:|---:|---:|
| 28 | 3.x | 553.9 | 507.1 | 383.0 | 373.1 | 1.48× |
| 28 | 4.x | 39.3 | 19.0 | 10.2 | 7.2 | 5.49× |
| 224 | 3.x | 4,163.1 | 2,265.6 | 1,258.2 | 784.9 | 5.30× |
| 224 | 4.x | 287.9 | 146.7 | 76.7 | 42.7 | 6.75× |

The runner reloads each output and compares every per-track ID against
serial 3.x. Both versions use `save_programs=False` for the timings. The 28
outputs total 2.93 MiB in 3.x and 7.93 MiB in the indented, versioned 4.x format.

With program saving enabled, a separate check verified that 4.x recovered
the instrument and drum kit assignments for all 143 tracks with both one
and eight workers. Combined REMI IDs (`use_programs=True`) matched 3.x on
all 28 files, including simultaneous notes on `What a Fool Believes.mid`.

### Subword training

Training on the same preloaded bars took similar time in both versions.
Starting from MIDI files, 4.x sped up BPE and WordPiece by about 4.9×.
Unigram spent most of its time fitting the model in both versions.

| Input | Model | 3.x ms | 4.x ms | Speedup | 3.x peak MiB | 4.x peak MiB |
|---|---|---:|---:|---:|---:|---:|
| Bars | BPE | 126.6 | 122.9 | 1.03× | 113.2 | 92.0 |
| Bars | Unigram | 6,740.1 | 6,638.8 | 1.02× | 265.3 | 261.8 |
| Bars | WordPiece | 121.8 | 123.6 | 0.99× | 112.0 | 92.2 |
| MIDI | BPE | 704.6 | 144.6 | 4.87× | 121.2 | 113.7 |
| MIDI | Unigram | 7,422.5 | 6,682.1 | 1.11× | 276.0 | 268.3 |
| MIDI | WordPiece | 702.0 | 144.7 | 4.85× | 121.8 | 113.8 |

Peak RSS covers the whole process through the return of `train()`, including
imports and any preloaded bars. Before training, 4.x already used about
20 MiB less than 3.x (see `before_mib` in the CSV). This accounts for most
of the peak difference on preloaded BPE and WordPiece. Each trainer ran with
`TOKENIZERS_PARALLELISM=false` and `RAYON_NUM_THREADS=1`.

Both versions used the same 28 files, 357 base tokens and a target vocabulary
of 1,024. To isolate training, the runner first verifies the base mapping
and all 17,036 nonempty bars from both `TokTrainingIterator` implementations.
It then gives both trainers identical, preloaded lists of bar strings with
`encode_ids_split="no"`. The MIDI rows time `train(files_paths=...)` with
bar splitting enabled, including parsing and REMI encoding. This path also
adds a Metaspace marker in 3.x.

Both BPE and WordPiece used a minimum frequency of 2 and empty continuation
prefixes. BPE used an empty suffix. WordPiece allowed 400 characters per
word, above the longest bar of 370. Both learned exactly the same token-to-ID
maps across versions on the preloaded bars. Unigram used a shrinking factor
of 0.75, two sub-iterations and a maximum piece length of 16. The runner
checks the final size for every model. Unigram can reorder IDs, and 3.x
represents its special tokens as three symbols where 4.x uses one.
In a separate round-trip check, all three models recovered all 653,466
base IDs in both versions for both input formats.

### Reproduce the workloads

From the repository root on macOS or Linux, initialize submodules and install
the [wheel build prerequisites](../PORTING.md#python-wheel). Use clean
environments to avoid loading optional dependencies during RSS measurements.
The recorded dataset and training runs predate automatic Release LTO.
Omit the `OFF` flag on `uv build` to benchmark current MidiTok defaults.

```sh
dir=build/perf
if [ "$(uname -s)" = Darwin ]; then
  export MACOSX_DEPLOYMENT_TARGET=13.0
fi
uv venv --python 3.14 "$dir/ref"
uv pip install --python "$dir/ref/bin/python" miditok==3.1.1 symusic==0.6.0 \
  tokenizers==0.22.2 numpy==2.5.5
uv build --wheel --python 3.14 --out-dir "$dir" \
  -Ccmake.define.CMAKE_INTERPROCEDURAL_OPTIMIZATION=OFF
for ipo in ON OFF; do
  uv venv --python 3.14 "$dir/$ipo"
  uv pip install --python "$dir/$ipo/bin/python" \
    -Ccmake.define.CMAKE_INTERPROCEDURAL_OPTIMIZATION="$ipo" \
    ./3rdparty/symusic numpy==2.5.5 "$dir"/miditok-*-cp314-*.whl
done
"$dir/ON/bin/python" -m benchmarks.workloads "$dir/ref/bin/python" \
  --no-ipo "$dir/OFF/bin/python" --runs 7 > workloads.csv
```

Use `--only parse`, `--only dataset` or `--only train` for one workload.
The `OFF` environment and `--no-ipo` are optional for a two-build comparison.

## Standalone C++ footprint

The [REMI consumer](native/footprint.cpp) links MidiTok and Symusic 0.7.0
statically, with Python, Rust models and ABC disabled. Its only dynamic
dependencies on macOS 27.2.1 arm64 were libc++ and libSystem. Treat this
as a host baseline. Measure flash and RAM on the intended device with its
own compiler, runtime and allocator.

### Binary size

Apple Clang 21 and CMake 4.4.5, with linker dead stripping enabled.
Sizes are KiB on disk. ThinLTO increases the size of the static archives
and reduces the final executable by 3 KiB. Only the executable needs to ship
on this host.

| Build | libmiditok.a | libsymusic.a | Executable | Stripped executable |
|---|---:|---:|---:|---:|
| Release (`-O3`, ThinLTO) | 4,051.8 | 4,788.6 | 363.3 | 304.4 |
| Release (`-O3`, LTO off) | 2,108.7 | 2,756.9 | 390.5 | 307.3 |
| MinSizeRel (`-Os`) | 2,438.0 | 2,857.9 | 410.5 | 261.1 |

### Peak memory

Each measurement is the median peak resident set size (RSS) in MiB across
nine fresh processes using the stripped executable. Release with ThinLTO
used 1.75 MiB at startup and 2.02 MiB after initializing REMI. MinSizeRel
used 1.73 and 1.97 MiB respectively. REMI uses its defaults with only
`use_programs` enabled, producing one stream. The timing benchmark above
enables additional event types.

| Build | MIDI | Notes | IDs | Read | IDs only | Full | IDs + decode | Full + decode |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Release | POP909_008 | 1,661 | 7,697 | 2.22 | 2.72 | 3.67 | 2.78 | 3.73 |
| Release | Aicha | 6,760 | 28,999 | 2.56 | 4.17 | 7.75 | 4.28 | 7.91 |
| Release | Maestro_7 | 20,450 | 93,899 | 3.03 | 7.41 | 18.97 | 7.67 | 19.23 |
| MinSizeRel | POP909_008 | 1,661 | 7,697 | 2.22 | 2.67 | 3.62 | 2.69 | 3.64 |
| MinSizeRel | Aicha | 6,760 | 28,999 | 2.56 | 4.11 | 7.69 | 4.19 | 7.77 |
| MinSizeRel | Maestro_7 | 20,450 | 93,899 | 3.02 | 7.38 | 18.92 | 7.56 | 19.12 |

Peaks include the process runtime, tokenizer, input score and all work
through the named stage. Decoding keeps the input score and encoded stream
alive. Both paths produced the same ID counts and recovered the original
note counts on all three files. On Maestro_7, `encode_ids()` reduced peak RSS
by 61% compared with `encode()` by skipping token labels and events.

### Reproduce on macOS

Run from the repository root with submodules initialized. Repeat with
`config=Release`. To compare with LTO disabled, pass
`-DCMAKE_INTERPROCEDURAL_OPTIMIZATION=OFF` to the library configuration
in a separate build directory.

```sh
config=MinSizeRel
dir="$PWD/build/footprint/$config"
cmake -S . -B "$dir/lib" -DCMAKE_BUILD_TYPE="$config" \
  -DCMAKE_DISABLE_FIND_PACKAGE_symusic=ON -DFETCHCONTENT_FULLY_DISCONNECTED=ON \
  -DMIDITOK_BUILD_PYTHON=OFF -DMIDITOK_WITH_MODELS=OFF -DMIDITOK_WITH_ABC=OFF
cmake --build "$dir/lib" --parallel
cmake --install "$dir/lib" --prefix "$dir/prefix"
cmake -S benchmarks/native -B "$dir/app" -DCMAKE_BUILD_TYPE="$config" \
  -DCMAKE_PREFIX_PATH="$dir/prefix" -DCMAKE_EXE_LINKER_FLAGS=-Wl,-dead_strip
cmake --build "$dir/app" --target bench_footprint
strip -o "$dir/remi" "$dir/app/bench_footprint"
wc -c "$dir"/prefix/lib/*.a "$dir/app/bench_footprint" "$dir/remi"
otool -L "$dir/remi"

# macOS time reports bytes. Take the median of nine process peaks.
peak_mib() {
  for sample in 1 2 3 4 5 6 7 8 9; do
    /usr/bin/time -l "$dir/remi" "$@" 2>&1
  done | awk '/maximum resident set size/ {print $1}' | sort -n | \
    awk 'NR == 5 {printf "%.2f MiB\n", $1 / 1048576}'
}
peak_mib startup
peak_mib init
for midi in tests/MIDIs_one_track/POP909_008.mid tests/MIDIs_multitrack/Aicha.mid \
            tests/MIDIs_one_track/Maestro_7.mid; do
  for stage in read ids full ids-decode full-decode; do
    printf '%s %s ' "$midi" "$stage"
    peak_mib "$stage" "$midi"
  done
done
```
