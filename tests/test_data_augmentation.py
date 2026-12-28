"""Test methods."""

from __future__ import annotations

from typing import TYPE_CHECKING, Literal

import pytest
from symusic import Note, Score, Track
from tqdm import tqdm

from miditok.data_augmentation import (
    augment_dataset,
    augment_score,
    augment_score_multiple_offsets,
)

from .utils_tests import HERE

if TYPE_CHECKING:
    from pathlib import Path

    from symusic import Tick


@pytest.mark.parametrize("data_path", [HERE / "MIDIs_multitrack"])
def test_augment_dataset(tmp_path: Path, data_path: Path) -> None:
    midi_aug_path = tmp_path / "Multitrack_MIDIs_aug"
    min_duration = 0.03125
    augment_dataset(
        data_path,
        pitch_offsets=[-2, 1, 2],
        velocity_offsets=[-4, 5],
        duration_offsets=[-0.5, 1],
        all_offset_combinations=True,
        min_duration=min_duration,
        out_path=midi_aug_path,
    )

    aug_midi_paths = list(midi_aug_path.glob("**/*.mid"))
    assert any("#" in path.stem for path in aug_midi_paths)
    for aug_midi_path in tqdm(
        aug_midi_paths, desc="CHECKING DATA AUGMENTATION ON MIDIS"
    ):
        # Determine offsets of file
        parts = aug_midi_path.stem.split("#")
        # If original non-augmented file
        if len(parts) < 2:
            continue
        original_stem, offsets_str = parts[0], parts[1].split("_")
        offsets = [0, 0, 0]
        for offset_str in offsets_str:
            for pos, letter in enumerate(["p", "v", "d"]):
                if offset_str[0] == letter:
                    offsets[pos] = int(offset_str[1:])

        # Loads MIDIs to compare
        midi_aug = Score.read_midi(aug_midi_path)
        midi_ogi = Score.read_midi(data_path / f"{original_stem}.mid")
        min_duration_ticks = round(min_duration * midi_aug.tpq)

        # Compare them
        for track_ogi, track_aug in zip(midi_ogi.tracks, midi_aug.tracks, strict=False):
            if track_ogi.is_drum:
                continue
            track_ogi.notes.sort(key=lambda x: (x.time, x.pitch, x.end, x.velocity))
            track_aug.notes.sort(key=lambda x: (x.time, x.pitch, x.end, x.velocity))
            for note_o, note_a in zip(track_ogi.notes, track_aug.notes, strict=False):
                if note_a.pitch != note_o.pitch + offsets[0]:
                    msg = (
                        f"Pitch assertion failed: expected "
                        f"{note_o.pitch + offsets[0]}, got {note_a.pitch}"
                    )
                    raise ValueError(msg)
                # If negative duration offset, dur_exp must be greater or equal than
                # min_duration_ticks
                if offsets[2] < 0:
                    dur_exp = max(
                        note_o.duration + offsets[2],
                        min_duration_ticks,
                    )
                # If positive duration offset, the original duration was just shifted
                elif offsets[2] > 0:
                    dur_exp = note_o.duration + offsets[2]
                else:
                    dur_exp = note_o.duration
                if note_a.duration != dur_exp:
                    msg = (
                        f"Duration assertion failed: expected {dur_exp}, got "
                        f"{note_a.duration}"
                    )
                    raise ValueError(msg)
            # We need to resort the tracks with the velocity key in third position
            # before checking their values.
            track_ogi.notes.sort(key=lambda x: (x.time, x.pitch, x.velocity))
            track_aug.notes.sort(key=lambda x: (x.time, x.pitch, x.velocity))
            for note_o, note_a in zip(track_ogi.notes, track_aug.notes, strict=False):
                if note_a.velocity not in [1, 127, note_o.velocity + offsets[1]]:
                    msg = (
                        f"Velocity assertion failed: expected one in "
                        f"{[1, 127, note_o.velocity + offsets[1]]}, got {note_a.pitch}"
                    )
                    raise ValueError(msg)


def _create_score(*tracks: tuple[int, bool, list[int]]) -> Score[Tick]:
    """Create a score from tuples of program, is_drum and pitches."""
    score = Score(tpq=480)
    for program, is_drum, pitches in tracks:
        track = Track(program=program, is_drum=is_drum)
        for i, pitch in enumerate(pitches):
            track.notes.append(Note(i * 480, 480, pitch, 80))
        score.tracks.append(track)
    return score


@pytest.mark.parametrize(
    ("duration_offset", "expected"), [(-0.5, 240), (-2, 15), (0.5, 720)]
)
def test_augment_score_duration_in_beats(duration_offset: float, expected: int) -> None:
    score = augment_score(
        _create_score((0, False, [60, 64])), duration_offset=duration_offset
    )
    assert [note.duration for note in score.tracks[0].notes] == [expected] * 2


@pytest.mark.parametrize(
    ("offsets", "expected"),
    [
        ({"pitch_offsets": [2]}, [(2, 0, 0)]),
        ({"velocity_offsets": [5]}, [(0, 5, 0)]),
        ({"duration_offsets": [1]}, [(0, 0, 480)]),
        (
            {"pitch_offsets": [2], "velocity_offsets": [5]},
            [(2, 0, 0), (0, 5, 0), (2, 5, 0)],
        ),
        ({}, []),
    ],
)
def test_augment_score_optional_offsets(
    offsets: dict[
        Literal["pitch_offsets", "velocity_offsets", "duration_offsets"], list[int]
    ],
    expected: list[tuple[int, int, int]],
) -> None:
    score = _create_score((0, False, [60, 64]))
    augmented = augment_score_multiple_offsets(
        score, **offsets, all_offset_combinations=True
    )
    assert [offsets_tuple for offsets_tuple, _ in augmented] == expected


def test_augment_dataset_path_as_string(tmp_path: Path) -> None:
    _create_score((0, False, [60, 64])).write_midi(tmp_path / "file.mid")
    augment_dataset(str(tmp_path), pitch_offsets=[2], parallel_workers_size=1)
    assert (tmp_path / "file#p2.mid").is_file()


@pytest.mark.parametrize(
    ("tracks", "restrict_on_program_tessitura", "expected"),
    [
        # The flute (program 73) ranges from 60 to 96
        ([(73, False, [62])], True, [-2, 12]),
        ([(0, False, []), (73, False, [62])], True, [-2, 12]),
        ([(0, False, []), (73, False, [62])], False, [-12, -2, 12]),
        # No limit without any pitched note
        ([(0, True, [36])], True, [-12, -2, 12, 80]),
        ([(0, True, [36])], False, [-12, -2, 12, 80]),
    ],
)
def test_augment_score_pitch_limits(
    tracks: list[tuple[int, bool, list[int]]],
    restrict_on_program_tessitura: bool,
    expected: list[int],
) -> None:
    augmented = augment_score_multiple_offsets(
        _create_score(*tracks),
        pitch_offsets=[-12, -2, 12, 80],
        velocity_offsets=[],
        duration_offsets=[],
        restrict_on_program_tessitura=restrict_on_program_tessitura,
    )
    assert [offsets_tuple[0] for offsets_tuple, _ in augmented] == expected
