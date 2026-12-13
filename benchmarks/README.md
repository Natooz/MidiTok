# Benchmarks

This directory contains several benchmarks, measuring in particular encoding-decoding speeds, training speeds and sequence lengths.
They are intended to give you reference points and help you to choose your tokenization parameters.

## Native REMI

Build and install the [C++ library and Python wheel](../PORTING.md) first.
On Linux or macOS, run these commands from the repository root with the wheel
environment active. The reference interpreter must have MidiTok 3 and Symusic
0.6.0 installed.

```sh
uv sync --project src --extra tests
cmake -S benchmarks/native -B build/bench -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_PREFIX_PATH="$PWD/build/prefix"
cmake --build build/bench --config Release
python -m benchmarks.remi src/.venv/bin/python build/bench/bench_remi
```

[The runner](remi.py) compares untrained REMI with a combined stream, tempos,
chords, rests, pedals and bends enabled. It checks the input score fields from
both Python readers, every output ID across all three implementations and the
decoded note counts. The [compatibility suite](../tests/tokenizer_parity.py)
checks decoded musical fields on a larger set of scores.

### Sample run on macOS ARM64

Python 3.14.3, MidiTok 3 with Symusic 0.6.0, MidiTok 4.0.0a1 and standalone
C++ in Release mode with Symusic 0.7. Each time is the median in milliseconds
of nine calls after at least 25 ms of warmup, including result disposal.

| Fixture | Build | Tokens | Parse | Arrow | Preprocess | Encode | Encode IDs | Decode | Peak MiB |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| POP909_008 | 3.x | 7,959 | 0.047 | — | 0.159 | 10.431 | — | 2.145 | 232.5 |
| POP909_008 | 4.x | 7,959 | 0.057 | 0.036 | 0.078 | 1.553 | 0.108 | 0.076 | 46.0 |
| POP909_008 | C++ | 7,959 | 0.092 | 0.035 | 0.015 | 0.248 | 0.076 | 0.026 | 6.5 |
| Aicha | 3.x | 29,184 | 0.163 | — | 1.992 | 38.235 | — | 7.973 | 245.2 |
| Aicha | 4.x | 29,184 | 0.235 | 0.148 | 0.311 | 6.353 | 0.463 | 0.268 | 59.1 |
| Aicha | C++ | 29,184 | 0.236 | 0.134 | 0.068 | 0.907 | 0.317 | 0.100 | 14.0 |
| Maestro_7 | 3.x | 100,544 | 0.492 | — | 0.696 | 129.645 | — | 27.450 | 287.2 |
| Maestro_7 | 4.x | 100,544 | 0.712 | 0.414 | 1.018 | 24.699 | 1.679 | 0.908 | 98.6 |
| Maestro_7 | C++ | 100,544 | 0.730 | 0.376 | 0.300 | 3.356 | 1.293 | 0.470 | 34.0 |

Encoding starts with an in-memory score and includes preprocessing. Full
encoding constructs labels and events. Decoding starts with a full sequence.
Arrow measures a separate score round trip. The timings overlap and should
not be added together. Peak RSS covers a fresh process for each row, including
imports and retained results. The reference environment also loaded PyTorch.

Full Python encoding was 5.2–6.7 times faster on these three scores. On
Maestro_7, the wheel spent more time parsing and preprocessing than MidiTok 3.
For workloads that only need integers, `encode_ids` returned the same 100,544
IDs in 1.68 ms.
