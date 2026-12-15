"""Check training chunks, packed token streams and the optional PyTorch datasets."""

from __future__ import annotations

import json
from copy import deepcopy
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pytest
from symusic import Note, Score, Track

from miditok import TSD, MuMIDI, Octuple, TokenizerConfig, TokSequence
from miditok.utils import (
    get_average_num_tokens_per_note,
    split_files_for_training,
    split_score_per_note_density,
    split_score_per_ticks,
    split_seq_in_subsequences,
    split_tokens_files_to_subsequences,
)

if TYPE_CHECKING:
    from symusic import Tick


@pytest.fixture
def score() -> Score[Tick]:
    """Place one ascending note at the start of each of six bars."""
    return Score(
        tpq=480,
        tracks=[Track(notes=[Note(i * 1920, 240, 60 + i, 80) for i in range(6)])],
    )


def test_density_and_ticks(score: Score[Tick]) -> None:
    """Check overlap, discarded short tails and notes spanning a cut."""
    chunks = split_score_per_note_density(score, 2, 1, num_overlap_bars=1)
    assert [[n.pitch for n in chunk.tracks[0].notes] for chunk in chunks] == [
        [60, 61, 62],
        [62, 63, 64],
        [64, 65],
    ]
    assert all(chunk.tracks[0].notes[0].time == 0 for chunk in chunks)
    chunks = split_score_per_note_density(
        score, 4, 1, num_overlap_bars=0, min_seq_len=3
    )
    assert [chunk.note_count() for chunk in chunks] == [4]
    chunks = split_score_per_note_density(score, 1, 2, num_overlap_bars=10)
    assert [chunk.note_count() for chunk in chunks] == [1] * 6
    first, second = split_score_per_ticks(score, [120])
    assert first.tracks[0].notes[0].duration == 240
    assert second.tracks[0].notes[0].time == 1800
    assert score.tracks[0].notes[1].time == 1920
    with pytest.raises(ValueError, match="ticks"):
        split_score_per_ticks(score, [1920, 120])
    with pytest.raises(ValueError, match="overlap"):
        split_score_per_note_density(score, 4, 1, num_overlap_bars=-1)


def test_training_chunks(tmp_path: Path, score: Score[Tick]) -> None:
    """Check the cache and BOS/EOS placement with both dataset loading modes."""
    pytest.importorskip("torch")
    from miditok.pytorch_data import DatasetMIDI

    path = tmp_path / "song.mid"
    score.write_midi(path)
    tokenizer = TSD(TokenizerConfig(use_programs=True))
    assert get_average_num_tokens_per_note(tokenizer, [path]) == (
        len(tokenizer.encode_ids(score)) / 6
    )
    out = tmp_path / "chunks"
    paths = split_files_for_training([path], tokenizer, out, 2, 1, 0)
    assert len(paths) == 3
    for eager in (False, True):
        dataset = DatasetMIDI(
            paths, tokenizer, 100, 1, 2, pre_tokenize=eager, parallel_workers_size=1
        )
        ids = []
        for sample in dataset:
            inputs = sample["input_ids"]
            assert inputs is not None
            ids.append(inputs.tolist())
        assert [seq[0] == 1 for seq in ids] == [True, False, False]
        assert [seq[-1] == 2 for seq in ids] == [False, False, True]
    score.write_midi(out / "unrelated.mid")
    assert paths == split_files_for_training([path], tokenizer, out, 2, 1, 0)
    paths[1].unlink()
    assert paths == split_files_for_training([path], tokenizer, out, 2, 1, 0)
    assert paths[1].is_file()
    assert len(split_files_for_training([path], tokenizer, out, 3, 1, 0)) == 2


def test_parallel_split_callback(tmp_path: Path, score: Score[Tick]) -> None:
    """Apply preprocessing before separating tracks and preserve relative paths."""
    paths = [tmp_path / name / "song.mid" for name in ("b", "a")]
    for path in paths:
        path.parent.mkdir()
        score.write_midi(path)

    def add_track(source: Score[Tick]) -> Score[Tick]:
        """Add a track after the splitter has supplied the default meter."""
        assert source.time_signatures[0].numerator == 4
        source.tracks.append(Track(program=40, notes=[Note(0, 100, 70, 90)]))
        return source

    chunks = split_files_for_training(
        paths,
        TSD(),
        tmp_path / "out",
        20,
        1,
        min_seq_len=1,
        preprocessing_method=add_track,
        parallel_workers_size=2,
    )
    assert [(p.parent.name, p.name) for p in chunks] == [
        (name, f"song_t{track}_0.mid") for name in ("b", "a") for track in range(2)
    ]
    assert Score.read_midi(chunks[1]).tracks[0].program == 40


def test_subsequence_boundaries() -> None:
    """Keep an exact minimum tail and preserve the sequence's slice type."""
    assert split_seq_in_subsequences((1, 2, 3, 4, 5), 2, 3) == [(1, 2, 3), (4, 5)]
    assert split_seq_in_subsequences([1, 2, 3, 4], 2, 3) == [[1, 2, 3]]
    with pytest.raises(ValueError, match="max_seq_len"):
        split_seq_in_subsequences([1], 0, 0)


@pytest.mark.parametrize("cls", [Octuple, MuMIDI])
def test_compound_chunks(
    tmp_path: Path, score: Score[Tick], cls: type[Octuple | MuMIDI]
) -> None:
    """Reassemble the original rows, including variable-width MuMIDI events."""
    tokenizer = cls(TokenizerConfig(use_programs=True))
    path = tmp_path / "song.json"
    original = tokenizer.encode(score)
    assert isinstance(original, TokSequence)
    tokenizer.save_tokens(original, path, label="song")
    split_tokens_files_to_subsequences([path], tmp_path / "out", 1, 3)
    paths = sorted((tmp_path / "out").glob("*.json"))
    rows = []
    for part in paths:
        data = json.loads(part.read_text(encoding="utf-8"))
        assert data["label"] == "song"
        chunk = tokenizer.load_tokens(part)
        assert isinstance(chunk, TokSequence)
        assert 1 <= len(chunk.ids) <= 3
        rows.extend(chunk.ids)
    assert rows == original.ids
    if cls is Octuple:
        pytest.importorskip("torch")
        from miditok.pytorch_data import DatasetJSON

        data = DatasetJSON(paths, 5, bos_token_id=0, eos_token_id=2)
        sample = data[0]["input_ids"].tolist()
        assert isinstance(rows[0], list)
        assert sample == [[0] * len(rows[0]), *rows[:3], [2] * len(rows[0])]


def test_multistream_training(tmp_path: Path, score: Score[Tick]) -> None:
    """Keep track metadata with its stream and ignore unreadable samples together."""
    pytest.importorskip("torch")
    from miditok.pytorch_data import DataCollator, DatasetJSON

    score.tracks.append(Track(program=40, notes=[Note(0, 100, 70, 90)]))
    tokenizer = TSD()
    path = tmp_path / "song.json"
    tokenizer.save_tokens(
        tokenizer.encode(score), path, programs=[(0, False), (40, False)]
    )
    split_tokens_files_to_subsequences(
        [path], tmp_path / "out", 1, 100, one_token_stream=False
    )
    paths = sorted((tmp_path / "out").glob("*.json"))
    assert [json.loads(p.read_bytes())["programs"] for p in paths] == [
        [[0, False]],
        [[40, False]],
    ]
    dataset = DatasetJSON(paths, 100)
    collator = DataCollator(0, copy_inputs_as_labels=True)
    assert collator([{"input_ids": None}]) == {}
    batch = collator([dataset[0], {"input_ids": None}, dataset[1]])
    assert batch["attention_mask"].sum(dim=1).tolist() == [
        len(dataset[index]["input_ids"]) for index in range(len(dataset))
    ]


def test_training_formats(tmp_path: Path) -> None:
    """Skip a malformed MIDI and retain chunk markers for an ABC input."""
    fixtures = Path(__file__).parents[1]
    files = [
        fixtures / "MIDIs_corrupted" / "ValueError_Control168.mid",
        fixtures / "abc_files" / "a_morning_in_summer.abc",
    ]
    tokenizer = TSD(TokenizerConfig(use_programs=True))
    paths = split_files_for_training(
        files, tokenizer, tmp_path, 1000, min_seq_len=1, parallel_workers_size=2
    )
    assert [path.name for path in paths] == ["a_morning_in_summer.abc_0.mid"]
    assert Score.read_midi(paths[0]).markers[0].text == "miditok: chunk 0/0"


def test_trained_worker_state() -> None:
    """A worker must see the same added vocabulary and BPE model as its parent."""
    path = Path(__file__).parents[1] / "MIDIs_one_track" / "POP909_008.mid"
    tokenizer = TSD(TokenizerConfig(use_programs=True))
    tokenizer.add_to_vocab("Phrase_Start")
    tokenizer.train(len(tokenizer) + 16, "BPE", files_paths=[path])
    restored = deepcopy(tokenizer)
    assert restored["Phrase_Start"] == tokenizer["Phrase_Start"]
    assert restored.is_trained
    np.testing.assert_array_equal(restored.encode_ids(path), tokenizer.encode_ids(path))
