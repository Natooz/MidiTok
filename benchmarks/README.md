# Benchmarks

This directory contains several benchmarks, measuring in particular encoding-decoding speeds, training speeds and sequence lengths.
They are intended to give you reference points and help you to choose your tokenization parameters.

## Native tokenizers

Build and install the [C++ library and Python wheel](../PORTING.md) first.
On Linux or macOS, run these commands from the repository root with the wheel
environment active. Use a separate interpreter for the 3.x reference.

```sh
uv sync --project src --extra tests
cmake -S benchmarks/native -B build/bench -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_PREFIX_PATH="$PWD/build/prefix"
cmake --build build/bench --config Release
python -m benchmarks.tokenizers src/.venv/bin/python build/bench/bench_tokenizers > timings.csv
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
These are medians of the 30 paired speedups. Parsing took longer in the wheel
environment in all 30 cases. Preprocessing was faster in 21 cases.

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

## Standalone C++ footprint

The [REMI consumer](native/footprint.cpp) links MidiTok and Symusic 0.7.0
statically, with Python, Rust models and ABC disabled. Its only dynamic
dependencies on macOS 27.2.1 arm64 were libc++ and libSystem. Treat this
as a host baseline. Measure flash and RAM on the intended device with its
own compiler, runtime and allocator.

### Binary size

Apple Clang 21 and CMake 4.4.5, with linker dead stripping enabled.
Sizes are KiB on disk. Only the executable needs to ship on this host.

| Build | libmiditok.a | libsymusic.a | Executable | Stripped executable |
|---|---:|---:|---:|---:|
| Release (`-O3`) | 2,105.3 | 2,756.9 | 390.5 | 307.3 |
| MinSizeRel (`-Os`) | 2,436.5 | 2,857.9 | 410.8 | 261.1 |

### Peak memory

Each measurement is the median peak resident set size (RSS) in MiB across
nine fresh processes using the stripped executable. Startup used 1.73 MiB
and REMI initialization used 1.97 MiB in both builds. REMI uses its defaults
with only `use_programs` enabled, producing one stream. The timing benchmark
above enables additional event types.

| Build | MIDI | Notes | IDs | Read | IDs only | Full | IDs + decode | Full + decode |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Release | POP909_008 | 1,661 | 7,697 | 2.22 | 2.70 | 3.66 | 2.70 | 3.67 |
| Release | Aicha | 6,760 | 28,999 | 2.53 | 4.16 | 7.73 | 4.27 | 7.81 |
| Release | Maestro_7 | 20,450 | 93,899 | 3.03 | 7.39 | 18.95 | 7.58 | 19.16 |
| MinSizeRel | POP909_008 | 1,661 | 7,697 | 2.20 | 2.67 | 3.62 | 2.69 | 3.64 |
| MinSizeRel | Aicha | 6,760 | 28,999 | 2.55 | 4.12 | 7.72 | 4.19 | 7.80 |
| MinSizeRel | Maestro_7 | 20,450 | 93,899 | 3.00 | 7.36 | 18.92 | 7.55 | 19.11 |

Peaks include the process runtime, tokenizer, input score and all work
through the named stage. Decoding keeps the input score and encoded stream
alive. Both paths produced the same ID counts and recovered the original
note counts on all three files. On Maestro_7, `encode_ids()` reduced peak RSS
by 61% compared with `encode()` by skipping token labels and events.

### Reproduce on macOS

Run from the repository root with submodules initialized. Repeat with
`config=Release`. The two builds use separate installation prefixes.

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
