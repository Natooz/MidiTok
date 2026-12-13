"""Exercise the native score transforms and dataset writer."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from symusic import Note, Score, Track

from miditok.constants import MIDI_INSTRUMENTS
from miditok.data_augmentation import (
    augment_dataset,
    augment_score,
    augment_score_multiple_offsets,
)


def test_augment_score() -> None:
    """Check signed durations, clipping, drum handling and in-place updates."""
    score = Score(
        tpq=480,
        tracks=[
            Track(notes=[Note(0, 100, 60, 80)]),
            Track(is_drum=True, notes=[Note(0, 240, 40, 120)]),
        ],
    )
    piano = score.tracks[0]
    shifted = augment_score(score, 2, 10, -0.5)
    assert shifted.tracks[0].notes[0] == Note(0, 15, 62, 90)
    assert shifted.tracks[1].notes[0] == Note(0, 240, 40, 127)
    assert piano.notes[0] == Note(0, 100, 60, 80)

    updated = augment_score(
        score,
        -2,
        -90,
        -20,
        velocity_range=(10, 100),
        duration_in_ticks=True,
        augment_copy=False,
    )
    assert updated is score
    assert piano.notes[0] == Note(0, 80, 58, 10)
    assert score.tracks[1].notes[0] == Note(0, 240, 40, 30)
    with pytest.raises(ValueError, match="pitch"):
        augment_score(score, -59, augment_copy=False)
    assert piano.notes[0] == Note(0, 80, 58, 10)


def test_program_ranges() -> None:
    """Check both inclusive endpoints for every General MIDI program."""
    for program, instrument in enumerate(MIDI_INSTRUMENTS):
        pitches = instrument["pitch_range"]
        assert isinstance(pitches, range)
        score = Score(
            tpq=480, tracks=[Track(program=program, notes=[Note(0, 10, 1, 80)])]
        )
        low, high = pitches.start - 1, pitches.stop - 2
        variants = augment_score_multiple_offsets(score, [low - 1, low, high, high + 1])
        assert [offsets[0] for offsets, _ in variants] == [low, high], program


def test_combinations() -> None:
    """Return unique shifts in ticks, filtering by every nonempty pitched track."""
    score = Score(
        tpq=480,
        tracks=[
            Track(program=32),
            Track(notes=[Note(0, 480, 107, 90)]),
            Track(program=32, notes=[Note(0, 480, 28, 90)]),
            Track(is_drum=True, notes=[Note(0, 480, 127, 90)]),
        ],
    )
    assert not augment_score_multiple_offsets(score)
    variants = augment_score_multiple_offsets(
        score, [-1, 0, 1, 1, 2], [5], [-0.5], all_offset_combinations=True
    )
    assert [offsets for offsets, _ in variants] == [
        (1, 0, 0),
        (0, 5, 0),
        (0, 0, -240),
        (1, 5, 0),
        (1, 0, -240),
        (0, 5, -240),
        (1, 5, -240),
    ]
    assert variants[-1][1].tracks[1].notes[0] == Note(0, 240, 108, 95)
    variants = augment_score_multiple_offsets(
        score, [-29, -28, 20, 21], restrict_on_program_tessitura=False
    )
    assert [offsets[0] for offsets, _ in variants] == [-28, 20]


def test_parallel_dataset(tmp_path: Path) -> None:
    """Both worker counts must write identical files at each input resolution."""
    root = tmp_path / "input"
    for tpq in (96, 480):
        directory = root / str(tpq)
        directory.mkdir(parents=True)
        Score(tpq=tpq, tracks=[Track(notes=[Note(0, tpq, 60, 80)])]).write_midi(
            directory / "song.mid"
        )
    outputs = []
    for workers in (1, 2):
        output = tmp_path / str(workers)
        augment_dataset(
            root,
            pitch_offsets=[2],
            duration_offsets=[-0.5],
            all_offset_combinations=True,
            out_path=output,
            parallel_workers_size=workers,
        )
        outputs.append(
            {
                path.relative_to(output): path.read_bytes()
                for path in output.rglob("*")
                if path.is_file()
            }
        )
    assert outputs[0] == outputs[1]
    report = json.loads(outputs[0][Path("data_augmentation_report.txt")])
    assert report["num_files_before"] == 2
    assert report["num_files_after"] == 8
    assert report["num_tracks_augmented"] == 6
    for tpq in (96, 480):
        original = Path(str(tpq), "song.mid")
        assert outputs[0][original] == (root / original).read_bytes()
        assert original.with_name(f"song#p2_d-{tpq // 2}.mid") in outputs[0]


def test_in_place_dataset(tmp_path: Path) -> None:
    """A variant name can already belong to an input score."""
    with pytest.warns(UserWarning, match="No supported music"):
        augment_dataset(tmp_path)
    for name, pitch in (("song.mid", 60), ("song#p1.mid", 72)):
        Score(tpq=480, tracks=[Track(notes=[Note(0, 240, pitch, 80)])]).write_midi(
            tmp_path / name
        )
    augment_dataset(tmp_path, [1], save_data_aug_report=False, parallel_workers_size=2)
    assert Score.read_midi(tmp_path / "song#p1.mid").tracks[0].notes[0].pitch == 72
    assert Score.read_midi(tmp_path / "song#p1#p1.mid").tracks[0].notes[0].pitch == 73
    assert not (tmp_path / "data_augmentation_report.txt").exists()


def test_abc_dataset(tmp_path: Path) -> None:
    """Use Symusic's hosted ABC converters for both reading and writing."""
    source = Path(__file__).parents[1] / "abc_files" / "a_morning_in_summer.abc"
    (tmp_path / "song.abc").write_bytes(source.read_bytes())
    output = tmp_path / "variants"
    augment_dataset(
        tmp_path,
        [1],
        restrict_on_program_tessitura=False,
        out_path=output,
        copy_original_in_new_location=False,
    )
    assert not (output / "song.abc").exists()
    shifted = Score.read_abc(output / "song#p1.abc")
    assert (
        shifted.tracks[0].notes[0].pitch
        == Score.read_abc(source).tracks[0].notes[0].pitch + 1
    )
