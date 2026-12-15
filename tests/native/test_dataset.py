"""Check native dataset processing and instrument grouping through the wheel."""

from __future__ import annotations

import json
from pathlib import Path
from threading import Barrier, get_ident
from typing import TYPE_CHECKING

import pytest
from symusic import ControlChange, Note, Score, Track

from miditok import REMI, TSD, Octuple, TokenizerConfig, TokSequence
from miditok.utils import (
    filter_dataset,
    get_average_num_tokens_per_note,
    get_score_programs,
    merge_tracks_per_class,
)

if TYPE_CHECKING:
    from symusic import Tick

FIXTURES = Path(__file__).parents[1]


@pytest.mark.parametrize("kind", [REMI, Octuple])
def test_dataset_programs(tmp_path: Path, kind: type[REMI | Octuple]) -> None:
    """Keep instrument and drum kit metadata aligned after removing unused tracks."""
    tokenizer = kind(TokenizerConfig(max_bar_embedding=2048))
    paths = [
        FIXTURES / "MIDIs_multitrack" / name
        for name in ("Aicha.mid", "What a Fool Believes.mid")
    ]
    tokenizer.tokenize_dataset(paths, tmp_path, parallel_workers_size=2)
    for path in paths:
        # Aicha starts with lyrics. What a Fool Believes has interleaved bank selects.
        tracks = [track for track in Score.read_midi(path).tracks if track.notes]
        saved = tmp_path / path.with_suffix(".json").name
        streams = tokenizer.load_tokens(saved)
        assert isinstance(streams, list)
        programs = json.loads(saved.read_bytes())["programs"]
        assert len(streams) == len(programs) == len(tracks)
        assert programs == [[track.program, track.is_drum] for track in tracks]
        decoded = tokenizer.decode(streams, programs=programs)
        assert get_score_programs(decoded) == [(p, drum) for p, drum in programs]


def test_filtered_tracks(tmp_path: Path) -> None:
    """Keep enabled controls and count notes on the tracks that produced the IDs."""
    path = tmp_path / "filtered.mid"
    Score(
        tpq=480,
        tracks=[
            Track(program=1, controls=[ControlChange(0, 7, 100)]),
            Track(program=2, notes=[Note(0, 120, 10, 80)]),
            Track(program=3, controls=[ControlChange(0, 1, 100)]),
            Track(program=4, notes=[Note(0, 120, 60, 80)]),
        ],
    ).write_midi(path)
    tokenizer = REMI(
        TokenizerConfig(use_control_changes=True, control_change_numbers=[1])
    )
    tokenizer.tokenize_dataset([path], tmp_path, parallel_workers_size=1)
    saved = tmp_path / "filtered.json"
    assert json.loads(saved.read_bytes())["programs"] == [[3, False], [4, False]]
    streams = tokenizer.load_tokens(saved)
    assert isinstance(streams, list)
    assert streams == tokenizer.encode(path)
    assert get_average_num_tokens_per_note(tokenizer, [path]) == len(streams[1])


def test_parallel_validation(tmp_path: Path) -> None:
    """Callbacks run concurrently on unquantized scores and can reject a file."""
    source = tmp_path / "source"
    source.mkdir()
    for pitch in (60, 61):
        Score(tpq=480, tracks=[Track(notes=[Note(0, 100, pitch, 80)])]).write_midi(
            source / f"{pitch}.MiDi"
        )
    barrier = Barrier(2, timeout=10)
    calls = {}

    def validate(score: Score[Tick]) -> bool:
        pitch = score.tracks[0].notes[0].pitch
        calls[pitch] = (get_ident(), score.tpq)
        barrier.wait()
        return pitch == 60

    output = tmp_path / "tokens"
    tokenizer = REMI()
    tokenizer.tokenize_dataset(
        str(source),
        output,
        validation_fn=validate,
        save_programs=False,
        verbose=False,
        parallel_workers_size=2,
    )
    assert calls[60][0] != calls[61][0]
    assert calls[60][1] == calls[61][1] == 480
    assert [path.name for path in output.iterdir()] == ["60.json"]
    saved = output / "60.json"
    assert tokenizer.load_tokens(saved) == tokenizer.encode(source / "60.MiDi")
    assert "programs" not in json.loads(saved.read_bytes())


def test_trained_dataset(tmp_path: Path) -> None:
    """The parallel ID-only writer preserves learned IDs and their encoding flag."""
    paths = sorted((FIXTURES / "MIDIs_one_track").glob("POP909*.mid"))[:2]
    tokenizer = TSD(TokenizerConfig(use_programs=True))
    tokenizer.train(len(tokenizer) + 16, "BPE", files_paths=paths)
    tokenizer.tokenize_dataset(paths, tmp_path, parallel_workers_size=2)
    for path in paths:
        saved = tokenizer.load_tokens(tmp_path / path.with_suffix(".json").name)
        assert isinstance(saved, TokSequence)
        assert saved.are_ids_encoded
        assert saved == tokenizer.encode(path)


@pytest.mark.parametrize("workers", [1, 3])
def test_mixed_formats_and_collisions(tmp_path: Path, workers: int) -> None:
    """A rejected or malformed input must leave its output name available."""
    source = tmp_path / "source"
    source.mkdir()
    abc = source / "song.AbC"
    abc.write_bytes((FIXTURES / "abc_files" / "a_morning_in_summer.abc").read_bytes())
    midi = source / "song.mid"
    Score(tpq=480, tracks=[Track(notes=[Note(0, 100, 64, 80)])]).write_midi(midi)
    (source / "bad.mid").write_bytes(b"bad")
    (source / "skip.txt").write_bytes(midi.read_bytes())
    output = tmp_path / "tokens"
    tokenizer = Octuple()
    tokenizer.tokenize_dataset(
        source, output, overwrite_mode=False, parallel_workers_size=workers
    )
    assert sorted(p.name for p in output.iterdir()) == ["song.json", "song_1.json"]
    assert tokenizer.load_tokens(output / "song.json") == tokenizer.encode(abc)
    assert tokenizer.load_tokens(output / "song_1.json") == tokenizer.encode(midi)

    tokenizer.tokenize_dataset(
        [abc, midi, midi],
        output,
        overwrite_mode=False,
        validation_fn=lambda score: len(score.tracks[0].notes) == 1,
        parallel_workers_size=workers,
    )
    assert tokenizer.load_tokens(output / "song_2.json") == tokenizer.encode(midi)
    assert tokenizer.load_tokens(output / "song_3.json") == tokenizer.encode(midi)
    tokenizer.tokenize_dataset([abc, midi], output, parallel_workers_size=workers)
    assert tokenizer.load_tokens(output / "song.json") == tokenizer.encode(midi)


def test_validation_errors(tmp_path: Path) -> None:
    """Propagate callback failures and distinguish empty and missing inputs."""
    tokenizer = TSD()
    with pytest.warns(UserWarning, match="No music file"):
        tokenizer.tokenize_dataset([], tmp_path)
    with pytest.warns(UserWarning, match="missing.mid"):
        tokenizer.tokenize_dataset(tmp_path / "missing.mid", tmp_path)

    def fail(_score: Score[Tick]) -> bool:
        msg = "validation failed"
        raise LookupError(msg)

    paths = sorted((FIXTURES / "MIDIs_one_track").glob("*.mid"))[:2]
    with pytest.raises(LookupError, match="validation failed"):
        tokenizer.tokenize_dataset(
            paths, tmp_path, validation_fn=fail, parallel_workers_size=2
        )
    assert not list(tmp_path.iterdir())


def test_filter_dataset(tmp_path: Path) -> None:
    """Only explicit deletion removes malformed files and predicate rejects."""
    abc = tmp_path / "keep.abc"
    abc.write_bytes((FIXTURES / "abc_files" / "a_morning_in_summer.abc").read_bytes())
    broken = tmp_path / "bad.mid"
    broken.write_bytes(b"bad")
    midi = tmp_path / "reject.mid"
    Score(tpq=480, tracks=[Track(notes=[Note(0, 100, 60, 80)])]).write_midi(midi)
    files = [abc, broken, midi]
    assert filter_dataset(files) == [abc, midi]
    assert broken.exists()
    seen = []

    def accept(score: Score[Tick], path: Path) -> bool:
        seen.append(path)
        return len(score.tracks[0].notes) > 1

    assert filter_dataset(files, accept, delete_invalid_files=True) == [abc]
    assert seen == [abc, midi]
    assert list(tmp_path.iterdir()) == [abc]


def test_instrument_groups() -> None:
    """Limit by activity, retain effects and filter using the destination program."""
    score = Score(
        tpq=480,
        tracks=[
            Track(name="quiet", program=0, notes=[Note(0, 10, 64, 80)]),
            Track(
                name="second",
                program=2,
                notes=[Note(10, 10, 61, 80), Note(20, 10, 62, 80)],
                controls=[ControlChange(0, 1, 15)],
            ),
            Track(
                name="first",
                program=3,
                notes=[Note(0, 10, pitch, 80) for pitch in (25, 60, 100)],
                controls=[ControlChange(0, 1, 30)],
            ),
            Track(name="drop", program=24),
            Track(
                is_drum=True,
                program=8,
                notes=[Note(0, 10, pitch, 80) for pitch in (26, 27, 38)],
            ),
            Track(is_drum=True, notes=[Note(0, 10, pitch, 80) for pitch in (88, 89)]),
        ],
    )
    merge_tracks_per_class(score, [0, 16, 0], {0: 6}, {0: 2}, [-1, 0, 2, 3])
    drums, piano = score.tracks
    assert drums.is_drum
    assert drums.program == 8
    assert [n.pitch for n in drums.notes] == [27, 38, 88]
    assert piano.program == 6
    assert piano.name == "first / second"
    assert [n.pitch for n in piano.notes] == [60, 61, 62]
    assert [cc.value for cc in piano.controls] == [30, 15]
    with pytest.raises(ValueError, match="outside class"):
        merge_tracks_per_class(score, [0], {0: 8})
    merge_tracks_per_class(score, valid_programs=[])
    assert not score.tracks
