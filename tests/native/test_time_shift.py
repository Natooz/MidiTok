"""Exercise relative timing and MIDILike release handling in the installed wheel."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pytest
from symusic import Note, Score, Track

from miditok import TSD, Event, MIDILike, Structured, TokenizerConfig, TokSequence
from tests.utils_tests import is_flat

if TYPE_CHECKING:
    from pathlib import Path


@pytest.mark.parametrize("kind", [TSD, MIDILike, Structured])
def test_relative_timing(
    kind: type[TSD | MIDILike | Structured], tmp_path: Path
) -> None:
    """Check simultaneous attacks, a release at the next attack and saved IDs."""
    score = Score(
        tpq=480,
        tracks=[
            Track(
                notes=[
                    Note(0, 480, 60, 80),
                    Note(0, 960, 64, 80),
                    Note(480, 240, 62, 80),
                ]
            )
        ],
    )
    tokenizer = kind(TokenizerConfig(use_programs=True, use_time_signatures=False))
    stream = tokenizer.encode(score)
    assert isinstance(stream, TokSequence)
    assert is_flat(stream.tokens)
    shifts = [token for token in stream.tokens if token.startswith("TimeShift_")]
    if kind is Structured:
        assert shifts == ["TimeShift_0.0.1", "TimeShift_0.0.1", "TimeShift_1.0.8"]
    elif kind is MIDILike:
        assert shifts == ["TimeShift_1.0.8", "TimeShift_0.4.8", "TimeShift_0.4.8"]
        assert stream.tokens.index("NoteOff_60") < stream.tokens.index("NoteOn_62")
    else:
        assert shifts == ["TimeShift_1.0.8"]

    path = tmp_path / "tokenizer.json"
    tokenizer.save(path)
    restored = kind(params=path)
    assert restored == tokenizer
    ids = restored.encode_ids(score)
    assert not isinstance(ids, list)
    assert ids.tolist() == stream.ids
    decoded = restored.decode(stream)
    assert sorted((n.time, n.duration, n.pitch) for n in decoded.tracks[0].notes) == [
        (0, 8, 60),
        (0, 16, 64),
        (8, 4, 62),
    ]

    # Identical labels can share strings, but each event must remain editable.
    velocities = [
        event
        for event in stream.events
        if isinstance(event, Event) and event.type_ == "Velocity"
    ]
    velocities[0].value = 1
    assert str(velocities[1].value) == "79"
    assert stream.tokens.count("Velocity_79") == 3


def test_empty_structured() -> None:
    """Keep the per-track placeholder emitted by Structured on an empty score."""
    tokenizer = Structured()
    score = Score(tpq=480)
    streams = tokenizer.encode(score)
    assert isinstance(streams, list)
    assert [s.ids for s in streams] == [[]]
    arrays = tokenizer.encode_ids(score)
    assert isinstance(arrays, list)
    assert len(arrays) == 1
    assert isinstance(arrays[0], np.ndarray)
    assert arrays[0].shape == (0,)


def test_overlapping_notes() -> None:
    """Release repeated attacks in order, even when both pitches match."""
    tokenizer = MIDILike(
        TokenizerConfig(use_velocities=False, use_time_signatures=False)
    )
    sequence = TokSequence(
        tokens=[
            "NoteOn_60",
            "TimeShift_1.0.8",
            "NoteOn_60",
            "TimeShift_1.0.8",
            "NoteOff_60",
            "TimeShift_0.4.8",
            "NoteOff_60",
        ]
    )
    assert tokenizer.tokens_errors(sequence) == 0
    notes = tokenizer.decode(sequence).tracks[0].notes
    assert [(n.time, n.duration) for n in notes] == [(0, 16), (8, 12)]
    assert tokenizer.tokens_errors(TokSequence(tokens=["NoteOff_60"])) == 1


@pytest.mark.parametrize("maximum", [(1, 0, 8), "1.0.8"])
def test_duration_limit(maximum: str | tuple[int, int, int], tmp_path: Path) -> None:
    """Limit late releases and complete missing ones after a save/load cycle."""
    tokenizer = MIDILike(TokenizerConfig(use_velocities=False, max_duration=maximum))
    path = tmp_path / "midi_like.json"
    tokenizer.save(path)
    restored = MIDILike(params=path)
    assert restored.config.additional_params["max_duration"] == (1, 0, 8)
    for tokens in (["NoteOn_60"], ["NoteOn_60", "TimeShift_2.0.8", "NoteOff_60"]):
        sequence = TokSequence(tokens=[*tokens])
        assert restored.tokens_errors(sequence) == 1 / len(tokens)
        score = restored.decode(sequence)
        assert score.tracks[0].notes[0].duration == score.tpq


def test_release_tokens_and_duration_units() -> None:
    """Expose the release policy and interpret time tokens in the supplied meter."""
    assert not TSD()._note_on_off
    tokenizer = MIDILike()
    assert tokenizer._note_on_off
    assert tokenizer._time_token_to_ticks((1, 2, 4), 480) == 720
    assert tokenizer._time_token_to_ticks("1.2.4", 240) == 360
    with pytest.raises(ValueError, match="resolution"):
        tokenizer._time_token_to_ticks((1, 0, 0), 480)


def test_dataset_outputs(tmp_path: Path) -> None:
    """Verify relative paths, per-track program metadata and non-overwriting saves."""
    tokenizer = TSD()
    score = Score(tpq=480, tracks=[Track(program=24, notes=[Note(0, 120, 60, 80)])])
    source = tmp_path / "source"
    paths = [source / folder / "example.mid" for folder in ("first", "second")]
    for path in paths:
        path.parent.mkdir(parents=True)
        score.write_midi(path)
    output = tmp_path / "tokens"
    tokenizer.tokenize_dataset(paths, output)
    tokenizer.tokenize_dataset(
        source, output, overwrite_mode=False, save_programs=False
    )
    for path in paths:
        original = output / path.parent.name / "example.json"
        duplicate = original.with_name("example_1.json")
        metadata = tokenizer.load_tokens(original, raw=True)
        assert isinstance(metadata, dict)
        assert metadata["programs"] == [[24, False]]
        duplicate_data = tokenizer.load_tokens(duplicate, raw=True)
        assert isinstance(duplicate_data, dict)
        assert "programs" not in duplicate_data
        assert tokenizer.load_tokens(duplicate) == tokenizer.encode(path)


def test_duplicate_attacks_with_missing_releases() -> None:
    """Count each bad onset once and release overlapping notes in arrival order."""
    tokenizer = MIDILike(
        TokenizerConfig(use_velocities=False, remove_duplicated_notes=True)
    )
    sequence = TokSequence(tokens=["NoteOn_60"] * 3)
    assert tokenizer.tokens_errors(sequence) == 1
    assert is_flat(sequence.tokens)
    sequence.tokens.extend(["TimeShift_1.0.8", "NoteOff_60"])
    assert tokenizer.tokens_errors(sequence) == 2 / 5
    assert len(tokenizer.decode(sequence).tracks[0].notes) == 1


def test_invalid_pitch_intervals() -> None:
    """Unanchored and out-of-range intervals leave the last usable pitch intact."""
    tokenizer = TSD(
        TokenizerConfig(
            pitch_range=(60, 62),
            use_pitch_intervals=True,
            use_velocities=False,
            use_note_duration_programs=[],
        )
    )
    sequence = TokSequence(
        tokens=[
            "PitchIntervalTime_1",
            "Pitch_60",
            "PitchIntervalChord_-1",
            "PitchIntervalChord_2",
        ]
    )
    assert tokenizer.tokens_errors(sequence) == 0.5
    assert [n.pitch for n in tokenizer.decode(sequence).tracks[0].notes] == [60, 62]
