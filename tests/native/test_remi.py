"""Exercise the installed MidiTok wheel with Symusic 0.7."""

import ast
import hashlib
import inspect
import pickle
import pydoc
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
from symusic import Note, Score, Track

import miditok
from miditok import REMI, Event, TokenizerConfig, TokSequence
from tests.utils_tests import is_flat


def test_two_bars() -> None:
    tokenizer = REMI(
        TokenizerConfig(
            pitch_range=(60, 62),
            beat_res={(0, 2): 2},
            num_velocities=2,
            use_pitchdrum_tokens=False,
            use_time_signatures=False,
        )
    )
    score = Score(
        tpq=480, tracks=[Track(notes=[Note(0, 480, 60, 64), Note(2160, 240, 62, 120)])]
    )
    sequences = tokenizer.encode(score, encode_ids=False)
    assert isinstance(sequences, list)
    (sequence,) = sequences
    arrays = tokenizer.encode_ids(score, apply_model=False)
    assert isinstance(arrays, list)
    (ids,) = arrays
    assert isinstance(ids, np.ndarray)
    assert ids.tolist() == sequence.ids
    assert [event.time for event in sequence.events if isinstance(event, Event)] == [
        0,
        0,
        0,
        0,
        0,
        8,
        9,
        9,
        9,
        9,
    ]
    assert sequence.events[2] == Event("Pitch", 60, time=0, program=0, desc=2)
    assert [str(event) for event in sequence.events] == sequence.tokens
    assert sequence[:5] + sequence[5:] == sequence
    assert sequence.split_per_bars() == [sequence[:5], sequence[5:]]
    assert isinstance(replace(sequence, ids=[]), TokSequence)
    assert is_flat(sequence.ids)
    sequence.ids[0] = 0
    assert ids[0] == 4
    assert score.tracks[0].notes[1].time == 2160
    assert tokenizer.decode(ids).tpq == 2


def test_deferred_events() -> None:
    """Keep edits independent of the source and build each event only once."""
    tokenizer = REMI(TokenizerConfig(use_programs=True))
    score = Score(
        tpq=480, tracks=[Track(notes=[Note(0, 480, 60, 64), Note(480, 480, 60, 64)])]
    )
    with patch.object(miditok, "Event", wraps=Event) as constructor:
        sequence = tokenizer.encode(score)
        assert isinstance(sequence, TokSequence)
        labels = sequence.tokens.copy()
        assert is_flat(labels)
        assert tokenizer.decode(sequence).tracks[0].notes[0].pitch == 60
        sequence.ids.clear()
        sequence.tokens.clear()
        del score, tokenizer
        constructor.assert_not_called()

        events = sequence.events
        assert [str(event) for event in events] == labels
        assert sequence.events is events
        assert constructor.call_count == len(labels)
        pitches = [e for e in events if isinstance(e, Event) and e.type_ == "Pitch"]
        pitches[0].value = 61
        assert pitches[1].value == 60
        assert sequence.events[labels.index("Pitch_60")] == pitches[0]


def test_pickle_before_event_access() -> None:
    """A fresh sequence can cross process boundaries without its native callback."""
    score = Score(tpq=480, tracks=[Track(notes=[Note(0, 480, 60, 64)])])
    sequence = REMI(TokenizerConfig(use_programs=True)).encode(score)
    assert isinstance(sequence, TokSequence)
    restored = pickle.loads(pickle.dumps(sequence))  # noqa: S301
    assert restored.events == sequence.events
    assert restored.events is not sequence.events


def test_repeated_pitches() -> None:
    """Consecutive pitches only count as errors when duplicate checking is enabled."""
    pitches = TokSequence(tokens=["Pitch_60", "Pitch_60"])
    assert REMI().tokens_errors(pitches) == 0
    tokenizer = REMI(TokenizerConfig(remove_duplicated_notes=True))
    assert tokenizer.tokens_errors(pitches) == 0.5


@pytest.mark.parametrize("combined", [False, True])
def test_tracks(combined: bool) -> None:
    score = Score(
        tpq=480,
        tracks=[
            Track(program=0, notes=[Note(0, 480, 60, 64)]),
            Track(program=24, notes=[Note(0, 480, 61, 64), Note(2160, 240, 62, 120)]),
        ],
    )
    config = TokenizerConfig(use_programs=True, one_token_stream_for_programs=combined)
    tokenizer = REMI(config)
    config.use_programs = False
    assert tokenizer.config.use_programs
    sequences = tokenizer.encode(score)
    arrays = tokenizer.encode_ids(score)
    decoded = tokenizer.decode(arrays)
    assert [track.program for track in decoded.tracks] == [0, 24]
    assert tokenizer.decode(sequences) == decoded
    assert tokenizer(score) == sequences
    assert tokenizer(sequences) == decoded
    tokenizer.encode_ids(Score(tpq=480))
    del tokenizer
    if combined:
        assert isinstance(arrays, np.ndarray)
        assert isinstance(sequences, TokSequence)
        arrays, sequences = [arrays], [sequences]
    else:
        assert isinstance(arrays, list)
        assert isinstance(sequences, list)
    assert len(arrays) == (1 if combined else 2)
    for ids, sequence in zip(arrays, sequences, strict=True):
        assert isinstance(ids, np.ndarray)
        assert ids.dtype == np.uint32
        assert ids.ndim == 1
        assert ids.flags.c_contiguous
        assert ids.tolist() == sequence.ids


def test_midi_path() -> None:
    path = Path(__file__).parents[1] / "MIDIs_one_track" / "POP909_008.mid"
    tokenizer = REMI()
    arrays = tokenizer.encode_ids(path)
    assert isinstance(arrays, list)
    (ids,) = arrays
    assert isinstance(ids, np.ndarray)
    # All 6,036 little-endian IDs from MidiTok 3 with Symusic 0.6.
    assert hashlib.sha256(ids.astype("<u4", copy=False).tobytes()).hexdigest() == (
        "b422574588d4b56268dc0f5c4f3e9e18ba1992253ae5d417c5815332fcd1ab00"
    )
    sequences = tokenizer.encode(Score.read_midi(path))
    assert isinstance(sequences, list)
    assert sequences[0].ids == ids.tolist()
    assert len(tokenizer.decode([ids]).tracks[0].notes) == 1661


def test_empty() -> None:
    score = Score(tpq=480)
    assert REMI().encode_ids(score) == []
    ids = REMI(
        TokenizerConfig(use_programs=True, use_time_signatures=False)
    ).encode_ids(score)
    assert isinstance(ids, np.ndarray)
    assert ids.shape == (0,)
    assert ids.dtype == np.uint32


def test_options_and_vocab() -> None:
    config = TokenizerConfig(max_bar_embedding=64)
    tokenizer = REMI(config, max_bar_embedding=8)
    assert tokenizer["Bar_63"] == 67
    assert tokenizer.config.additional_params["max_bar_embedding"] == 64
    with pytest.raises(TypeError):
        tokenizer.vocab["PAD_None"] = 8  # ty: ignore[invalid-assignment]
    token_id = len(tokenizer)
    tokenizer.add_to_vocab("Phrase_Start")
    assert tokenizer["Phrase_Start"] == token_id
    assert tokenizer[token_id] == "Phrase_Start"
    with pytest.raises(ValueError, match="velocity"):
        REMI(TokenizerConfig(num_velocities=0))
    for denominator in (0, -4, 3):
        with pytest.raises(ValueError, match="denominator"):
            TokenizerConfig(
                use_time_signatures=True, time_signature_range={denominator: [4]}
            )


def test_installed_api() -> None:
    """Compare every public native stub description with runtime help."""
    package = Path(miditok.__file__).parent
    assert (package / "py.typed").exists()
    stub = (package / "_core.pyi").read_text(encoding="utf-8")
    assert "class REMI(MusicTokenizer)" in stub
    assert "NDArray[uint32]" in stub
    assert "def train(self, vocab_size: int, model: str | None" in stub

    # Compare each scope separately so inherited members only need one definition.
    scopes: list[tuple[object, ast.Module | ast.ClassDef]] = [
        (miditok._core, ast.parse(stub))
    ]
    while scopes:
        owner, scope = scopes.pop()
        definitions = {
            node.name: node
            for node in scope.body
            if isinstance(node, (ast.ClassDef, ast.FunctionDef))
            and not node.name.startswith("_")
        }
        assert definitions.keys() == {
            name for name in vars(owner) if not name.startswith("_")
        }
        for name, definition in definitions.items():
            runtime = getattr(owner, name)
            if isinstance(definition, ast.ClassDef):
                scopes.append((runtime, definition))
            description = ast.get_docstring(definition)
            assert description, definition.name
            # Match ast.get_docstring's indentation cleanup on older Python versions.
            assert description in inspect.cleandoc(runtime.__doc__)
            help_text = pydoc.render_doc(runtime)
            assert " ".join(description.split()) in " ".join(help_text.split())


def test_empty_arrays_and_invalid_ids() -> None:
    """Return one rate per stream and reject IDs outside the base alphabet."""
    tokenizer = REMI()
    empty = np.empty(0, dtype=np.uint32)
    assert tokenizer.tokens_errors(empty) == 0
    assert tokenizer.tokens_errors([empty]) == [0]
    with pytest.raises(IndexError):
        tokenizer.decode(TokSequence(ids=[2**32 - 1]))
    with pytest.raises(ValueError, match="alphabet"):
        tokenizer._ids_to_bytes([2**32 - 1])
