"""Run the original REMI matrix across two installations using identical scores."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
from symusic import (
    ControlChange,
    KeySignature,
    Note,
    PitchBend,
    Score,
    Tempo,
    TimeSignature,
    Track,
)

from miditok import REMI, TokenizerConfig

if TYPE_CHECKING:
    from collections.abc import Iterable

NATIVE = hasattr(Score, "read_midi")


def score_data(score: Score) -> dict[str, Any]:
    """Capture musical fields independent of Symusic's Python class layout."""
    return {
        "tpq": score.tpq,
        "tempos": [(e.time, e.mspq) for e in score.tempos],
        "meters": [(e.time, e.numerator, e.denominator) for e in score.time_signatures],
        "keys": [
            (e.time, e.fifths, int(e.minor)) if NATIVE else (e.time, e.key, e.tonality)
            for e in score.key_signatures
        ],
        "tracks": [
            {
                "program": t.program,
                "is_drum": t.is_drum,
                "notes": [(e.time, e.duration, e.pitch, e.velocity) for e in t.notes],
                "controls": [(e.time, e.number, e.value) for e in t.controls],
                "bends": [(e.time, e.value) for e in t.pitch_bends],
            }
            for t in score.tracks
        ],
    }


def restore_score(data: dict[str, Any]) -> Score:
    """Restore a 3.x fixture in memory so reader changes cannot mask ID drift."""
    return Score(
        tpq=data["tpq"],
        tempos=[Tempo(t, mspq=mspq) for t, mspq in data["tempos"]],
        time_signatures=[TimeSignature(*e) for e in data["meters"]],
        key_signatures=[KeySignature(t, k, bool(m)) for t, k, m in data["keys"]],
        tracks=[
            Track(
                program=t["program"],
                is_drum=t["is_drum"],
                notes=[Note(*e) for e in t["notes"]],
                controls=[ControlChange(*e) for e in t["controls"]],
                pitch_bends=[PitchBend(*e) for e in t["bends"]],
            )
            for t in data["tracks"]
        ],
    )


def fingerprints(tokenizer: REMI, score: Score) -> dict[str, str]:
    """Hash each ID stream and decoded event family independently."""
    sequences = tokenizer.encode(score)
    streams = [sequences] if tokenizer.one_token_stream else sequences
    if NATIVE:
        arrays = tokenizer.encode_ids(score)
        for seq, ids in zip(
            streams, [arrays] if tokenizer.one_token_stream else arrays, strict=True
        ):
            assert ids.tolist() == seq.ids
            assert tokenizer.tokens_errors(seq) == 0
    result = {
        f"ids{i}": hashlib.sha256(np.asarray(seq.ids, dtype="<u4")).hexdigest()
        for i, seq in enumerate(streams)
    }
    decoded = score_data(tokenizer.decode(sequences))
    for index, track in enumerate(decoded.pop("tracks")):
        for key, value in track.items():
            decoded[f"{key}{index}"] = value
    for key, value in decoded.items():
        result[key] = hashlib.sha256(json.dumps(value).encode()).hexdigest()
    return result


def reference_cases(directory: Path) -> None:
    """Write reusable input scores, settings and expected digests from MidiTok 3."""
    from .test_tokenize import (
        MIDI_PATHS_MULTITRACK,
        MIDI_PATHS_ONE_TRACK,
        MIDI_PATHS_ONE_TRACK_HARD,
        TOK_PARAMS_MULTITRACK,
        TOK_PARAMS_ONE_TRACK,
        TOK_PARAMS_ONE_TRACK_HARD,
    )

    directory.mkdir(parents=True, exist_ok=True)
    for name, options, paths in (
        ("one", TOK_PARAMS_ONE_TRACK, MIDI_PATHS_ONE_TRACK),
        ("multi", TOK_PARAMS_MULTITRACK, MIDI_PATHS_MULTITRACK),
        ("hard", TOK_PARAMS_ONE_TRACK_HARD, MIDI_PATHS_ONE_TRACK_HARD),
    ):
        scores = {path.name: Score(path) for path in paths}
        for filename, score in scores.items():
            (directory / filename).with_suffix(".json").write_text(
                json.dumps(score_data(score))
            )
        for index, (kind, params) in enumerate(options):
            if kind != "REMI":
                continue
            tokenizer = REMI(TokenizerConfig(**params))
            case = {
                "config": tokenizer.config.to_dict(serialize=True),
                "vocab": list(tokenizer.vocab),
                "results": {
                    file: fingerprints(tokenizer, score)
                    for file, score in scores.items()
                },
            }
            (directory / f"{name}-{index}.ref").write_text(json.dumps(case))


def check_cases(directory: Path, cases: Iterable[Path]) -> None:
    """Check all saved cases against the installed native wheel."""
    scores = {}
    count = 0
    failures = []
    for path in cases:
        case = json.loads(path.read_text())
        tokenizer = REMI(TokenizerConfig._from_serialized(case["config"]))
        assert list(tokenizer.vocab) == case["vocab"], path.name
        for filename, expected in case["results"].items():
            if filename not in scores:
                source = (directory / filename).with_suffix(".json")
                scores[filename] = restore_score(json.loads(source.read_text()))
            actual = fingerprints(tokenizer, scores[filename])
            if expected != actual:
                keys = [
                    key
                    for key in expected.keys() | actual.keys()
                    if expected.get(key) != actual.get(key)
                ]
                failures.append((path.name, filename, keys))
            count += 1
    assert count > 0
    print(f"{count} REMI cases, {len(failures)} differences")
    assert not failures, failures[:10]


if __name__ == "__main__":
    folder = Path(sys.argv[1])
    if NATIVE:
        check_cases(folder, sorted(folder.glob("*.ref")))
    else:
        reference_cases(folder)
