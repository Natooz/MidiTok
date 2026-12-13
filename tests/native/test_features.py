"""Check optional REMI features, extension hooks and the native model bridge."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Literal

import numpy as np
import pytest
from symusic import (
    ControlChange,
    KeySignature,
    Note,
    PitchBend,
    Score,
    Tempo,
    Tick,
    TimeSignature,
    Track,
)

from miditok import REMI, TSD, Event, MIDILike, Structured, TokenizerConfig, TokSequence
from miditok.attribute_controls import (
    AttributeControl,
    BarAttributeControl,
    create_random_ac_indexes,
)

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence


def test_musical_events() -> None:
    score = Score(
        tpq=480,
        tracks=[
            Track(
                notes=[Note(0, 480, p, 85) for p in (60, 64, 67)]
                + [Note(2400, 480, 69, 85)],
                controls=[
                    ControlChange(0, 64, 127),
                    ControlChange(240, 64, 0),
                    ControlChange(480, 1, 80),
                ],
                pitch_bends=[PitchBend(120, 1000)],
            )
        ],
        tempos=[Tempo(0, 120), Tempo(1920, 86)],
        time_signatures=[TimeSignature(0, 4, 4), TimeSignature(1920, 3, 4)],
        key_signatures=[KeySignature(0, -2, minor=True)],
    )
    with pytest.warns(UserWarning, match="CC64"):
        tokenizer = REMI(
            TokenizerConfig(
                use_programs=True,
                program_changes=True,
                use_time_signatures=True,
                use_key_signatures=True,
                use_tempos=True,
                use_pitch_intervals=True,
                use_chords=True,
                use_rests=True,
                use_pitch_bends=True,
                use_sustain_pedals=True,
                use_control_changes=True,
                control_change_numbers=[1, 64],
            )
        )
    prepared = tokenizer.preprocess_score(score)
    seq = tokenizer.encode(prepared, no_preprocess_score=True)
    assert isinstance(seq, TokSequence)
    assert seq == tokenizer.encode(score)
    assert {
        "Chord_maj",
        "PitchIntervalChord_4",
        "Rest_3.0.2",
        "TimeSig_3/4",
        "KeySig_-2:1",
        "PitchBend_792",
        "Tempo_87.42",
        "ControlChange_64-127",
    } <= set(seq.tokens)
    assert seq.tokens.count("Program_0") == 1
    assert not any(str(token).startswith("Pedal") for token in seq.tokens)
    decoded = tokenizer.decode(seq)
    assert list(decoded.tracks[0].controls) == list(
        prepared.resample(decoded.tpq).tracks[0].controls
    )
    assert [n.pitch for n in decoded.tracks[0].notes] == [60, 64, 67, 69]
    assert tokenizer.tokens_errors(seq) == 0
    errors = tokenizer.tokens_errors(TokSequence(tokens=["Position_0", "Position_0"]))
    assert isinstance(errors, float)
    assert errors > 0


@pytest.mark.parametrize(
    ("model", "split"), [("BPE", "no"), ("Unigram", "beat"), ("WordPiece", "bar")]
)
@pytest.mark.parametrize("kind", [REMI, TSD, MIDILike, Structured])
def test_model(
    tmp_path: Path,
    model: str,
    split: Literal["bar", "beat", "no"],
    kind: type[REMI | TSD | MIDILike | Structured],
) -> None:
    """Round-trip trained models and compressed sequences for every flat tokenizer."""
    from miditok import TokTrainingIterator

    path = Path(__file__).parents[1] / "MIDIs_one_track" / "POP909_008.mid"
    tokenizer = kind(TokenizerConfig(use_programs=True, encode_ids_split=split))
    base = tokenizer.encode(path, encode_ids=False)
    assert isinstance(base, TokSequence)
    size = len(tokenizer) + 64
    if split == "beat":

        class TrainingFiles(TokTrainingIterator):
            reads = 0

            def load_file(self, path: Path) -> list[str]:
                self.reads += 1
                assert self.reads == 1
                return super().load_file(path)

        files = TrainingFiles(tokenizer, [path])
        tokenizer.train(size, model, iterator=files)
        assert files.reads == 1
    else:
        tokenizer.train(size, model, files_paths=[path])
    assert tokenizer.is_trained
    assert len(tokenizer) == size
    encoded = tokenizer.encode(path)
    assert isinstance(encoded, TokSequence)
    assert encoded.are_ids_encoded
    np.testing.assert_array_equal(encoded.ids, tokenizer.encode_ids(path))
    tokenizer.encode_token_ids(base)
    assert base.ids == encoded.ids
    tokenizer.save(tmp_path)
    loaded = kind(params=tmp_path)
    assert loaded == tokenizer
    assert loaded.encode(path) == encoded
    token_path = tmp_path / "tokens.json"
    loaded.save_tokens(encoded, token_path, programs=[(0, False)], source=path.name)
    metadata = loaded.load_tokens(token_path, raw=True)
    assert isinstance(metadata, dict)
    assert metadata["source"] == path.name
    assert metadata["programs"] == [[0, False]]
    restored = loaded.load_tokens(token_path)
    assert isinstance(restored, TokSequence)
    assert restored.are_ids_encoded
    assert restored.ids == encoded.ids
    assert loaded.decode(restored) == tokenizer.decode(encoded)
    loaded.decode_token_ids(restored)
    assert not restored.are_ids_encoded
    np.testing.assert_array_equal(
        restored.ids, loaded.encode_ids(path, apply_model=False)
    )


def test_wordpiece_limit(tmp_path: Path) -> None:
    tokenizer = REMI(TokenizerConfig(encode_ids_split="no", use_programs=True))
    path = Path(__file__).parents[1] / "MIDIs_one_track" / "POP909_008.mid"
    tokenizer.train(
        len(tokenizer) + 32, "WordPiece", files_paths=[path], max_input_chars_per_word=3
    )
    tokenizer.save(tmp_path)
    loaded = REMI(params=tmp_path)
    loaded.train(len(tokenizer) + 16, files_paths=[path])
    np.testing.assert_array_equal(loaded.encode_ids(path), [loaded.pad_token_id])
    phrase = loaded.add_to_vocab("Phrase_Start")
    seq = TokSequence(ids=[phrase])
    loaded.encode_token_ids(seq)
    assert seq.ids == [len(loaded) - 1]
    loaded.decode_token_ids(seq)
    assert seq.ids == [phrase]


def test_custom_stages() -> None:
    class Phrase(REMI):
        def _create_base_vocabulary(self) -> list[str]:
            return [*super()._create_base_vocabulary(), "Phrase_Start"]

        def _score_to_tokens(
            self,
            score: Score[Tick],
            attribute_controls_indexes: Mapping[int, Mapping[int, Sequence[int] | bool]]
            | None = None,
        ) -> TokSequence | list[TokSequence]:
            return super()._score_to_tokens(score, attribute_controls_indexes)

        def _add_time_events(self, events: list[Event], tpq: int) -> list[Event]:
            return [
                Event("Phrase", "Start", time=0),
                *super()._add_time_events(events, tpq),
            ]

        def _tokens_to_score(
            self,
            tokens: TokSequence | list[TokSequence],
            programs: Sequence[tuple[int, bool]] | None = None,
        ) -> Score[Tick]:
            return super()._tokens_to_score(tokens, programs)

    tokenizer = Phrase(TokenizerConfig(use_programs=True))
    score = Score(tpq=480, tracks=[Track(notes=[Note(0, 480, 60, 80)])])
    seq = tokenizer.encode(score)
    assert isinstance(seq, TokSequence)
    assert seq.tokens[0] == "Phrase_Start"
    np.testing.assert_array_equal(seq.ids, tokenizer.encode_ids(score))
    assert tokenizer.decode(seq).tracks[0].notes[0].pitch == 60


def test_attribute_controls() -> None:
    class Mood(AttributeControl):
        def compute(self, *_args: object, **_kwargs: object) -> list[Event]:
            return [Event("ACTrackMood", "Bright", time=-1)]

    tokenizer = REMI(
        TokenizerConfig(
            ac_polyphony_track=True,
            ac_polyphony_bar=True,
            ac_pitch_class_bar=True,
            ac_note_density_track=True,
            ac_note_density_bar=True,
            ac_note_duration_bar=True,
            ac_note_duration_track=True,
            ac_repetition_track=True,
        )
    )

    class PhraseBar(BarAttributeControl):
        def _compute_on_bar(self, *_args: object, **_kwargs: object) -> list[Event]:
            return [Event("ACBarPhrase", "Start")]

    tokenizer.add_attribute_control(PhraseBar(["ACBarPhrase_Start"]))
    tokenizer.add_attribute_control(Mood(["ACTrackMood_Bright"]))
    score = Score(
        tpq=480, tracks=[Track(notes=[Note(0, 480, 60, 80), Note(1920, 480, 60, 80)])]
    )
    selection = create_random_ac_indexes(
        tokenizer.preprocess_score(score), tokenizer.attribute_controls, 1, 1
    )
    assert len(selection[0]) == 10
    seq = tokenizer.encode(score, attribute_controls_indexes=selection)
    assert isinstance(seq, list)
    assert "ACTrackMood_Bright" in seq[0].tokens
    assert seq[0].tokens.count("ACBarPhrase_Start") == 2
    assert "ACBarPitchClass_0" in seq[0].tokens
    assert tokenizer.decode(seq).tracks[0].notes[0].pitch == 60
