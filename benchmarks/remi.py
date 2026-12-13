"""Compare untrained REMI across the two Python environments and standalone C++."""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path
from statistics import median
from time import perf_counter_ns
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Callable


def median_ms(operation: Callable[[], object]) -> float:
    """Time nine calls after warming up, including result disposal."""
    start = perf_counter_ns()
    while perf_counter_ns() - start < 25_000_000:
        operation()
    samples = []
    for _ in range(9):
        start = perf_counter_ns()
        operation()
        samples.append(perf_counter_ns() - start)
    return median(samples) / 1e6


def measure_python(path: Path) -> None:
    """Run one Python workload in a fresh process and emit results for verification."""
    import resource

    from symusic import Score

    from miditok import REMI, TokenizerConfig
    from tests.tokenizer_parity import NATIVE, score_data

    tokenizer = REMI(
        TokenizerConfig(
            use_programs=True,
            use_tempos=True,
            use_chords=True,
            use_rests=True,
            use_sustain_pedals=True,
            use_pitch_bends=True,
        )
    )
    read = Score.read_midi if NATIVE else Score
    score = read(path)
    stream = tokenizer.encode(score)
    if NATIVE and tokenizer.encode_ids(score).tolist() != stream.ids:
        message = "ID mismatch between encoding paths"
        raise ValueError(message)
    measurements = [
        median_ms(lambda: read(path)),
        median_ms(lambda: Score.from_arrow(score)) if NATIVE else None,
        median_ms(lambda: tokenizer.preprocess_score(score)),
        median_ms(lambda: tokenizer.encode(score)),
        median_ms(lambda: tokenizer.encode_ids(score)) if NATIVE else None,
        median_ms(lambda: tokenizer.decode(stream)),
        resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    ]
    digest = hashlib.sha256(json.dumps(score_data(score)).encode()).hexdigest()
    notes = sum(len(track.notes) for track in tokenizer.decode(stream).tracks)
    json.dump([measurements, notes, stream.ids, digest], sys.stdout)


def compare(reference: str, cpp: str) -> None:
    """Reject differing inputs or IDs before printing per-fixture CSV rows."""
    root = Path(__file__).resolve().parents[1] / "tests"
    print(  # noqa: T201
        "fixture,implementation,tokens,parse_ms,arrow_ms,preprocess_ms,encode_ms,encode_ids_ms,decode_ms,peak_mib"
    )
    for path in (
        root / "MIDIs_one_track/POP909_008.mid",
        root / "MIDIs_multitrack/Aicha.mid",
        root / "MIDIs_one_track/Maestro_7.mid",
    ):
        original, wheel = (
            json.loads(
                subprocess.check_output([interpreter, "-m", "benchmarks.remi", path])  # noqa: S603
            )
            for interpreter in (reference, sys.executable)
        )
        stats, ids = subprocess.check_output([cpp, path]).splitlines()  # noqa: S603
        *times, notes = map(float, stats.split())
        if (
            original[1:] != wheel[1:]
            or notes != wheel[1]
            or list(map(int, ids.split())) != wheel[2]
        ):
            message = f"Score, ID or decoded note count mismatch for {path.name}"
            raise ValueError(message)
        for label, values in (("3.x", original[0]), ("4.x", wheel[0]), ("C++", times)):
            *stages, peak = values
            peak /= 1024**2 if sys.platform == "darwin" else 1024
            print(  # noqa: T201
                path.stem,
                label,
                len(wheel[2]),
                *("" if t is None else f"{t:.4f}" for t in stages),
                f"{peak:.1f}",
                sep=",",
                flush=True,
            )


if __name__ == "__main__":
    if len(sys.argv) == 2:
        measure_python(Path(sys.argv[1]))
    elif len(sys.argv) == 3:
        compare(*sys.argv[1:])
    else:
        sys.exit("Usage: python -m benchmarks.remi <3.x python> <bench_remi>")
