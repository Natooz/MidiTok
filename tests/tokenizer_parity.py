"""
Compare an installed 4.x wheel with published MidiTok 3.1.1 on identical scores.

Run ``python -m tests.tokenizer_parity build/parity`` first in a separate
environment with ``miditok==3.1.1 symusic==0.6.0 tokenizers==0.23.3 pytest``,
then in the wheel environment. See PORTING.md for the local setup.
"""

from __future__ import annotations

import hashlib
import json
import sys
from importlib.metadata import version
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

import miditok
from miditok import MusicTokenizer, TokenizerConfig

if TYPE_CHECKING:
    from collections.abc import Iterable

    from symusic import Tick

COMPOUND = {"CPWord", "Octuple", "MuMIDI"}
TOKENIZERS = COMPOUND | {
    "BEAT",
    "MMM",
    "REMI",
    "TSD",
    "MIDILike",
    "PerTok",
    "Structured",
}
NATIVE = hasattr(Score, "read_midi")


def score_data(score: Score[Tick]) -> dict[str, Any]:
    """Capture musical fields independent of Symusic's Python class layout."""
    return {
        "tpq": score.tpq,
        "tempos": [(e.time, e.mspq) for e in score.tempos],
        "meters": [(e.time, e.numerator, e.denominator) for e in score.time_signatures],
        "keys": [
            (e.time, e.fifths, int(e.minor))
            if hasattr(e, "fifths")
            else (e.time, e.key, e.tonality)
            for e in score.key_signatures
        ],
        "tracks": [
            {
                "name": t.name,
                "program": t.program,
                "is_drum": t.is_drum,
                "notes": [(e.time, e.duration, e.pitch, e.velocity) for e in t.notes],
                "controls": [(e.time, e.number, e.value) for e in t.controls],
                "bends": [(e.time, e.value) for e in t.pitch_bends],
            }
            for t in score.tracks
        ],
    }


def restore_score(data: dict[str, Any]) -> Score[Tick]:
    """Restore a 3.x fixture in memory so reader changes cannot mask ID drift."""
    return Score(
        tpq=data["tpq"],
        tempos=[Tempo(t, mspq=mspq) for t, mspq in data["tempos"]],
        time_signatures=[TimeSignature(*e) for e in data["meters"]],
        key_signatures=[KeySignature(t, k, bool(m)) for t, k, m in data["keys"]],
        tracks=[
            Track(
                name=t.get("name", ""),
                program=t["program"],
                is_drum=t["is_drum"],
                notes=[Note(*e) for e in t["notes"]],
                controls=[ControlChange(*e) for e in t["controls"]],
                pitch_bends=[PitchBend(*e) for e in t["bends"]],
            )
            for t in data["tracks"]
        ],
    )


def fingerprints(tokenizer: MusicTokenizer, score: Score[Tick]) -> dict[str, str]:
    """Hash each ID stream and decoded event family independently."""
    sequences = tokenizer.encode(score)
    streams = sequences if isinstance(sequences, list) else [sequences]
    if NATIVE:
        arrays = tokenizer.encode_ids(score)
        for seq, ids in zip(
            streams, [arrays] if tokenizer.one_token_stream else arrays, strict=True
        ):
            assert (ids if isinstance(ids, list) else ids.tolist()) == seq.ids
            assert tokenizer.tokens_errors(seq) == 0
    result = {
        f"ids{i}": hashlib.sha256(
            json.dumps(seq.ids).encode()
            if tokenizer.is_multi_voc
            else np.asarray(seq.ids, dtype="<u4").data
        ).hexdigest()
        for i, seq in enumerate(streams)
    }
    decoded = score_data(tokenizer.decode(sequences))
    for index, track in enumerate(decoded.pop("tracks")):
        # Some 3.x decoders named drum tracks after program 0 after setting is_drum.
        if not NATIVE and track["is_drum"] and track["name"] == "Acoustic Grand Piano":
            track["name"] = "Drums"
        for key, value in track.items():
            decoded[f"{key}{index}"] = value
    for key, value in decoded.items():
        result[key] = hashlib.sha256(json.dumps(value).encode()).hexdigest()
    return result


def reference_cases(directory: Path) -> None:
    """Write scores, settings and expected digests from the pinned 3.x release."""
    if version("miditok") != "3.1.1" or version("symusic") != "0.6.0":
        msg = "Generate reference cases with miditok==3.1.1 and symusic==0.6.0"
        raise ValueError(msg)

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
        scores = {path.name: Score.from_midi(path.read_bytes()) for path in paths}
        for filename, score in scores.items():
            (directory / filename).with_suffix(".json").write_text(
                json.dumps(score_data(score))
            )
        for index, (kind, params) in enumerate(options):
            if kind not in TOKENIZERS:
                continue
            tokenizer = getattr(miditok, kind)(TokenizerConfig(**params))
            case = {
                "tokenizer": kind,
                "config": tokenizer.config.to_dict(serialize=True),
                "vocab": [list(v) for v in tokenizer.vocab]
                if tokenizer.is_multi_voc
                else list(tokenizer.vocab),
                "results": {
                    file: fingerprints(tokenizer, score)
                    for file, score in scores.items()
                },
            }
            (directory / f"{name}-{index}.ref").write_text(json.dumps(case))


def check_cases(directory: Path, cases: Iterable[Path]) -> None:
    """Check all saved cases against the installed native wheel."""
    scores = {}
    counts = {}
    failures = []
    for path in cases:
        case = json.loads(path.read_text())
        kind = case["tokenizer"]
        tokenizer = getattr(miditok, kind)(
            TokenizerConfig._from_serialized(case["config"])
        )
        vocab = (
            [list(v) for v in tokenizer.vocab]
            if tokenizer.is_multi_voc
            else list(tokenizer.vocab)
        )
        assert vocab == case["vocab"], path.name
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
            counts[kind] = counts.get(kind, 0) + 1
    assert counts.keys() == TOKENIZERS
    print(f"{counts} cases, {len(failures)} differences")
    assert not failures, failures[:10]


if __name__ == "__main__":
    folder = Path(sys.argv[1])
    if NATIVE:
        check_cases(folder, sorted(folder.glob("*.ref")))
    else:
        reference_cases(folder)
