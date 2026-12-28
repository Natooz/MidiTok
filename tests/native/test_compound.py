"""Exercise pooled vocabularies and packed row layouts through the wheel."""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING

import numpy as np
import pytest
from symusic import Note, Score, Tempo, TimeSignature, Track

from miditok import CPWord, Event, MuMIDI, Octuple, TokenizerConfig, TokSequence

if TYPE_CHECKING:
    from pathlib import Path

    from symusic import Tick


@pytest.fixture
def score() -> Score[Tick]:
    """Build a piano chord, a silent bar and a separate drum track."""
    return Score(
        tpq=480,
        tracks=[
            Track(
                notes=[Note(0, 480, p, 80) for p in (60, 64, 67)]
                + [Note(3840, 240, 72, 80)]
            ),
            Track(is_drum=True, notes=[Note(480, 240, 36, 90)]),
        ],
    )


@pytest.mark.parametrize("kind", [CPWord, Octuple, MuMIDI])
def test_pooled_stream(
    kind: type[CPWord | Octuple | MuMIDI], score: Score[Tick], tmp_path: Path
) -> None:
    """Round-trip full sequences, raw IDs, token files and per-field additions."""
    tokenizer = kind(
        TokenizerConfig(use_programs=True, use_chords=True, use_time_signatures=False)
    )
    assert tokenizer.is_multi_voc
    assert tokenizer.io_format == ("T", "C")
    vocab = tokenizer.vocab
    assert isinstance(vocab, list)
    assert tokenizer.len == list(map(len, vocab))
    assert sum(map(len, vocab)) == len(tokenizer) == tokenizer.vocab_size
    with pytest.raises(TypeError):
        vocab[0]["PAD_None"] = 8  # ty: ignore[invalid-assignment]
    assert all(v["PAD_None"] == tokenizer["PAD_None"] for v in vocab)
    col = tokenizer.vocab_types_idx["Pitch"]
    pitch_id = tokenizer[col, "Pitch_60"]
    assert tokenizer[col, pitch_id] == "Pitch_60"
    assert tokenizer.token_id_type(pitch_id, vocab_id=col) == "Pitch"
    with pytest.warns(UserWarning, match="multiple vocabularies"):
        tokenizer.train(len(tokenizer) + 10)
    assert not tokenizer.is_trained
    assert pitch_id in tokenizer.token_ids_of_type("Pitch", col)

    stream = tokenizer.encode(score)
    assert isinstance(stream, TokSequence)
    assert tokenizer.tokens_errors(stream) == 0
    assert stream[:2] + stream[2:] == stream
    ids = tokenizer.encode_ids(score)
    if kind is MuMIDI:
        assert isinstance(ids, list)
        assert ids == stream.ids
        assert {len(row) for row in ids} == {3, 5}
        assert stream.tokens[:3] == [
            ["Bar_None", "BarPosEnc_0", "PositionPosEnc_None"],
            ["Position_0", "BarPosEnc_0", "PositionPosEnc_0"],
            ["Program_0", "BarPosEnc_0", "PositionPosEnc_0"],
        ]
    else:
        assert isinstance(ids, np.ndarray)
        assert ids.flags.c_contiguous
        assert ids.dtype == np.uint32
        assert ids.shape == (len(stream), len(vocab))
        assert ids.tolist() == stream.ids
        assert len(stream.events) == len(stream)
        assert len(stream.split_per_bars()) >= 2
    if kind is not Octuple:
        assert any("Chord_maj" in row for row in stream.tokens)
    decoded = tokenizer.decode(ids)
    assert decoded == tokenizer.decode(stream)
    # Tuple rows and labels must still decode like the fast integer list path.
    assert tokenizer.decode([tuple(row) for row in ids]) == decoded
    assert tokenizer.decode(replace(stream, ids=[], events=[])) == decoded
    assert sum(len(track.notes) for track in decoded.tracks) == 5
    assert any(track.is_drum for track in decoded.tracks)
    for partial in (replace(stream, ids=[]), replace(stream, tokens=[], events=[])):
        tokenizer.complete_sequence(partial)
        assert partial.ids == stream.ids
        assert partial.tokens == stream.tokens

    added = tokenizer.add_to_vocab("Phrase_Start", vocab_idx=col)
    assert tokenizer[col, added] == "Phrase_Start"
    tokenizer.save(tmp_path)
    path = tmp_path / "tokens.json"
    tokenizer.save_tokens(stream, path)
    restored = kind(params=tmp_path)
    assert restored == tokenizer
    assert restored[col, "Phrase_Start"] == added
    saved = restored.load_tokens(path)
    assert isinstance(saved, TokSequence)
    assert saved.ids == stream.ids
    assert restored.decode(saved) == decoded


@pytest.mark.parametrize("kind", [CPWord, Octuple])
def test_per_track_matrices(kind: type[CPWord | Octuple], score: Score[Tick]) -> None:
    """Keep distinct stream lengths and preserve array ownership."""
    tokenizer = kind(
        TokenizerConfig(
            use_programs=True,
            one_token_stream_for_programs=False,
            use_time_signatures=False,
        )
    )
    assert tokenizer.io_format == ("I", "T", "C")
    arrays = tokenizer.encode_ids(score)
    assert isinstance(arrays, list)
    piano, drums = arrays
    assert isinstance(piano, np.ndarray)
    assert isinstance(drums, np.ndarray)
    decoded = tokenizer.decode(arrays)
    assert [len(track.notes) for track in decoded.tracks] == [4, 1]
    if kind is Octuple:
        assert len(decoded.time_signatures) == 2
    tokenizer.encode_ids(Score(tpq=480))
    del tokenizer
    assert piano.ndim == drums.ndim == 2
    assert piano.shape[0] > drums.shape[0]
    assert piano.shape[1] == drums.shape[1]


@pytest.mark.parametrize("kind", [MuMIDI, Octuple])
def test_bar_limit(kind: type[MuMIDI | Octuple], score: Score[Tick]) -> None:
    """A one-bar limit keeps the first chord and drum, leaving the input unchanged."""
    tokenizer = kind(TokenizerConfig(use_programs=True, max_bar_embedding=1))
    with pytest.warns(UserWarning, match="clipped"):
        ids = tokenizer.encode_ids(score)
    assert sum(len(t.notes) for t in tokenizer.decode(ids).tracks) == 4
    assert len(score.tracks[0].notes) == 4


def test_empty_and_malformed_rows() -> None:
    """Select the empty layout from the tokenizer and reject malformed rows."""
    score = Score(tpq=480)
    assert MuMIDI().encode_ids(score) == []
    tokenizer = Octuple(TokenizerConfig(use_programs=True, use_tempos=True))
    ids = tokenizer.encode_ids(score)
    assert isinstance(ids, np.ndarray)
    assert ids.shape == (0, 8)
    assert not tokenizer.decode(ids).tracks
    with pytest.raises(ValueError, match="width"):
        tokenizer.decode([[1, 2]])
    assert tokenizer.tokens_errors(TokSequence(ids=[[0] * 8])) == 1

    cpword = CPWord(TokenizerConfig(use_programs=True))
    empty_metric = ["Family_Metric"] + ["Ignore_None"] * (len(cpword.vocab) - 1)
    assert cpword.tokens_errors(TokSequence(tokens=[empty_metric])) == 1


def test_mumidi_override(score: Score[Tick]) -> None:
    """Preserve positional placeholders across a Python stage override."""

    class Custom(MuMIDI):
        calls = 0

        def _add_time_events(self, events: list[Event], tpq: int) -> list[list[Event]]:
            self.calls += 1
            rows = super()._add_time_events(events, tpq)
            assert str(rows[0][2]) == "PositionPosEnc_None"
            return rows

    tokenizer = Custom()
    assert tokenizer.encode_ids(score) == MuMIDI().encode_ids(score)
    assert tokenizer.calls == 1


@pytest.mark.parametrize("kind", [CPWord, Octuple])
def test_meter_change(kind: type[CPWord | Octuple]) -> None:
    """Carry a new meter at the bar boundary and use its grid for later notes."""
    score = Score(
        tpq=480,
        tracks=[Track(notes=[Note(t, 480, 60, 80) for t in (0, 1920, 2640, 3480)])],
        time_signatures=[TimeSignature(0, 4, 4), TimeSignature(1920, 3, 8)],
        tempos=[Tempo(0, 100), Tempo(1200, 110)],
    )
    tokenizer = kind(
        TokenizerConfig(use_programs=True, use_tempos=True, use_time_signatures=True)
    )
    decoded = tokenizer.decode(tokenizer.encode_ids(score))
    assert list(decoded.time_signatures) == [
        TimeSignature(0, 4, 4),
        TimeSignature(64, 3, 8),
    ]
    assert [n.time for n in decoded.tracks[0].notes] == [0, 64, 88, 116]
    # Octuple carries tempo changes on the next note, CPWord on a metric row.
    assert [t.time for t in decoded.tempos] == [0, 40 if kind is CPWord else 64]


def test_compound_array_errors() -> None:
    """Distinguish a single matrix from a list of tracks and check field IDs."""
    tokenizer = Octuple()
    width = len(tokenizer.vocab)
    assert tokenizer.tokens_errors(np.empty((0, width), dtype=np.uint32)) == 0
    matrix = np.zeros((1, width), dtype=np.uint32)
    assert tokenizer.tokens_errors(matrix) == 1
    assert tokenizer.tokens_errors([matrix]) == [1]
    with pytest.raises(TypeError, match="unsigned IDs"):
        tokenizer.decode(TokSequence(ids=[[-1] * width]))
    mumidi = MuMIDI()
    padding = TokSequence(ids=[[0] * len(mumidi.vocab)])
    assert mumidi.tokens_errors(padding) == 1
    assert not mumidi.decode(padding).tracks
    with pytest.raises(ValueError, match="width"):
        mumidi.decode(
            TokSequence(
                tokens=[
                    ["Bar_None", "BarPosEnc_0", "PositionPosEnc_None", "Velocity_63"]
                ]
            )
        )
