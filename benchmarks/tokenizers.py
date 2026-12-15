"""Compare untrained tokenizers in MidiTok 3, the v4 wheel and standalone C++."""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path
from statistics import median
from time import perf_counter_ns
from typing import TYPE_CHECKING

from symusic import Score

if TYPE_CHECKING:
    from collections.abc import Callable
    from typing import Any

FIXTURE_ROOT = Path(__file__).resolve().parents[1] / "tests"
MIDI_FIXTURES = (
    FIXTURE_ROOT / "MIDIs_one_track/POP909_008.mid",
    FIXTURE_ROOT / "MIDIs_multitrack/Aicha.mid",
    FIXTURE_ROOT / "MIDIs_one_track/Maestro_7.mid",
)
read_midi = Score.read_midi if hasattr(Score, "read_midi") else Score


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


def measure_python(path: Path, kind: str, major: str) -> None:
    """Run one Python workload in a fresh process and emit results for verification."""
    import resource
    from importlib.metadata import version

    import miditok
    from tests.tokenizer_parity import NATIVE, score_data

    if version("miditok").split(".")[0] != major:
        message = f"Expected MidiTok {major}.x in {sys.executable}"
        raise ValueError(message)
    expressive = kind in {"REMI", "TSD", "MIDILike"}
    options: dict[str, Any] = {}
    if kind == "MMM":
        options["base_tokenizer"] = "TSD"
    elif kind == "PerTok":
        options.update(
            ticks_per_quarter=320,
            use_microtiming=True,
            max_microtiming_shift=0.125,
            num_microtiming_bins=30,
        )
    elif kind in {"Octuple", "MuMIDI"}:
        options["max_bar_embedding"] = 2048  # Keep the entire performance.
    tokenizer = getattr(miditok, kind)(
        miditok.TokenizerConfig(
            use_programs=True,
            use_tempos=kind not in {"Structured", "PerTok"},
            use_chords=expressive,
            use_rests=expressive,
            use_sustain_pedals=expressive,
            use_pitch_bends=expressive,
            **options,
        )
    )
    score = read_midi(path)
    stream = tokenizer.encode(score)
    if NATIVE:
        ids = tokenizer.encode_ids(score)
        if (ids if isinstance(ids, list) else ids.tolist()) != stream.ids:
            message = f"ID mismatch between {kind} encoding paths"
            raise ValueError(message)
        del ids
    measurements = [
        median_ms(lambda: read_midi(path)),
        median_ms(lambda: Score.from_arrow(score)) if NATIVE else None,
        median_ms(lambda: tokenizer.preprocess_score(score)),
        median_ms(lambda: tokenizer.encode(score)),
        median_ms(lambda: tokenizer.encode_ids(score)) if NATIVE else None,
        median_ms(lambda: tokenizer.decode(stream)),
        median_ms(lambda: tokenizer.encode(score).events) if NATIVE else None,
        resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    ]
    digest = hashlib.sha256(json.dumps(score_data(score)).encode()).hexdigest()
    notes = sum(len(track.notes) for track in tokenizer.decode(stream).tracks)
    json.dump([measurements, notes, stream.ids, digest], sys.stdout)


def compare(reference: str, cpp: str, kinds: list[str]) -> None:
    """Reject differing inputs or IDs before printing per-fixture CSV rows."""
    from itertools import product

    print(  # noqa: T201
        "tokenizer,fixture,implementation,steps,parse_ms,arrow_ms,preprocess_ms,"
        "encode_ms,encode_ids_ms,decode_ms,encode_with_events_ms,peak_mib"
    )
    for kind, path in product(kinds, MIDI_FIXTURES):
        original, wheel = (
            json.loads(
                subprocess.check_output(  # noqa: S603
                    [
                        interpreter,
                        "-m",
                        "benchmarks.tokenizers",
                        "--measure",
                        kind,
                        path,
                        major,
                    ]
                )
            )
            for interpreter, major in ((reference, "3"), (sys.executable, "4"))
        )
        stats, *rows = subprocess.check_output([cpp, kind, path]).splitlines()  # noqa: S603
        # The C++ process writes one line per compound row, or one flat line.
        ids = [list(map(int, row.split())) for row in rows]
        if not isinstance(wheel[2][0], list):
            ids = ids[0]
        *times, notes = map(float, stats.split())
        if original[1:] != wheel[1:] or notes != wheel[1] or ids != wheel[2]:
            message = f"Score, IDs or note count differ for {kind} on {path.name}"
            raise ValueError(message)
        for label, values in (("3.x", original[0]), ("4.x", wheel[0]), ("C++", times)):
            *stages, peak = values
            timings = ["" if t is None else f"{t:.4f}" for t in stages]
            if label == "C++":
                timings.append("")  # C++ already constructs events in encode.
            peak /= 1024**2 if sys.platform == "darwin" else 1024
            print(  # noqa: T201
                kind,
                path.stem,
                label,
                len(wheel[2]),
                *timings,
                f"{peak:.1f}",
                sep=",",
                flush=True,
            )


if __name__ == "__main__":
    if len(sys.argv) == 5 and sys.argv[1] == "--measure":
        measure_python(Path(sys.argv[3]), sys.argv[2], sys.argv[4])
    else:
        import argparse

        from tests.tokenizer_parity import TOKENIZERS

        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument("reference", help="Python with MidiTok 3 installed")
        parser.add_argument("cpp", help="Path to bench_tokenizers")
        parser.add_argument("--only", nargs="+", choices=sorted(TOKENIZERS))
        args = parser.parse_args()
        compare(args.reference, args.cpp, args.only or sorted(TOKENIZERS))
