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

from miditok import (
    BEAT,
    MMM,
    REMI,
    TSD,
    Event,
    MIDILike,
    PerTok,
    Structured,
    TokenizerConfig,
    TokSequence,
)
from miditok.attribute_controls import (
    AttributeControl,
    BarAttributeControl,
    create_random_ac_indexes,
)
from miditok.constants import CHORD_MAPS
from miditok.utils import detect_chords, get_score_ticks_per_beat, is_track_empty
from tests.utils_tests import is_flat

if TYPE_CHECKING:
    from collections.abc import Iterator, Mapping, Sequence


def test_pedal_only_track() -> None:
    """Only a closed CC64 interval counts when testing pedals alone."""
    track = Track(controls=[ControlChange(0, 64, 127)])
    assert is_track_empty(track, check_pedals=True)
    assert not is_track_empty(track, check_controls=True)
    track.controls.append(ControlChange(120, 64, 0))
    assert not is_track_empty(track, check_pedals=True)


def test_chord_events() -> None:
    """Use Symusic event lists directly and preserve the original interval tuple."""
    track = Track(
        notes=[
            Note(start, 480, pitch, 80)
            for start, pitches in [(0, (60, 64, 67)), (960, (60, 61, 62, 63))]
            for pitch in pitches
        ]
    )
    sections = get_score_ticks_per_beat(Score(tpq=480, tracks=[track]))
    chords = detect_chords(
        track.notes, sections, CHORD_MAPS, unknown_chords_num_notes_range=(3, 4)
    )
    assert chords == [Event("Chord", "C:maj", 0, None, "(0, 4, 7)")]
    chords = detect_chords(
        track.notes, sections, CHORD_MAPS, unknown_chords_num_notes_range=(4, 5)
    )
    assert chords[1] == Event("Chord", "C:ukn4", 960, None, "(0, 1, 2, 3)")
    assert detect_chords([], sections, CHORD_MAPS) == []
    with pytest.raises(ValueError, match="ticks per beat"):
        detect_chords(track.notes, [[960, 480]], CHORD_MAPS)
    with pytest.raises(ValueError, match="beat_res"):
        detect_chords(track.notes, sections, CHORD_MAPS, beat_res=0)


def test_chord_timing() -> None:
    """Reject ambiguous releases and require exact onsets for short notes."""
    notes = [
        Note(0, 480, 60, 80),
        Note(0, 480, 64, 80),
        Note(0, 100, 67, 80),
        Note(960, 240, 60, 80),
        Note(970, 240, 64, 80),
        Note(970, 240, 67, 80),
        Note(1920, 240, 60, 80),
        Note(1920, 240, 64, 80),
        Note(1920, 240, 67, 80),
    ]
    (chord,) = detect_chords(notes, [[2161, 480]], CHORD_MAPS)
    assert chord.time == 1920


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
    assert is_flat(seq.tokens)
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


@pytest.mark.parametrize("positions", [False, True])
@pytest.mark.parametrize("microtiming", [False, True])
def test_pertok_grid(tmp_path: Path, positions: bool, microtiming: bool) -> None:
    """Keep offsets local to each note, including early attacks in the next bar."""
    tokenizer = PerTok(
        TokenizerConfig(
            beat_res={(0, 4): 4, (0, 2): 3},
            ticks_per_quarter=120,
            use_position_toks=positions,
            use_microtiming=microtiming,
            max_microtiming_shift=0.125,
            num_microtiming_bins=30,
            use_velocities=False,
            use_time_signatures=False,
            remove_duplicated_notes=microtiming,
        )
    )
    onsets = [34, 39, 473, 517]
    score = Score(tpq=120, tracks=[Track(notes=[Note(t, 40, 60, 80) for t in onsets])])
    tokenizer.save(tmp_path)
    restored = PerTok(params=tmp_path)
    assert restored == tokenizer
    assert restored.tpq == 120
    assert restored.min_timeshift == 15
    assert restored.timeshift_tick_values[:5].tolist() == [0, 30, 40, 60, 80]
    tracks = restored.encode(score)
    assert isinstance(tracks, list)
    (seq,) = tracks
    assert is_flat(seq.tokens)
    assert seq.tokens[0] == ("Position_30" if positions else "TimeShift_0.30.120")
    assert seq.tokens.count("Duration_0.40.120") == len(onsets)
    assert seq.tokens.count("Bar_None") == 1
    offsets = [t for t in seq.tokens if str(t).startswith("MicroTiming_")]
    assert offsets == (
        ["MicroTiming_4", "MicroTiming_9", "MicroTiming_-7", "MicroTiming_-3"]
        if microtiming
        else []
    )
    assert restored.tokens_errors(seq) == 0
    np.testing.assert_array_equal(restored.encode_ids(score)[0], seq.ids)
    decoded = restored.decode(tracks)
    assert decoded.tpq == 120
    assert [n.time for n in decoded.tracks[0].notes] == (
        onsets if microtiming else [30, 30, 480, 520]
    )


def test_pertok_bins_and_program_header() -> None:
    """Round fractional bins like NumPy and leave per-track program headers untimed."""
    tokenizer = PerTok(
        TokenizerConfig(
            ticks_per_quarter=480,
            use_microtiming=True,
            max_microtiming_shift=0.25,
            num_microtiming_bins=110,
            use_programs=True,
            one_token_stream_for_programs=False,
            program_changes=True,
        )
    )
    np.testing.assert_array_equal(
        tokenizer.microtiming_tick_values, np.linspace(-120, 120, 111, dtype=np.intc)
    )
    score = Score(
        tpq=480,
        time_signatures=[TimeSignature(0, 4, 4)],
        tracks=[Track(program=20, notes=[Note(0, 240, 66, 64)])],
    )
    tracks = tokenizer.encode(score)
    assert isinstance(tracks, list)
    assert tracks[0].tokens[:2] == ["Program_20", "TimeSig_4/4"]
    assert tokenizer.tokens_errors(tracks[0]) == 0


def test_pertok_empty_training_file() -> None:
    """A MIDI file without notes cannot train a PerTok model on its own."""
    tokenizer = PerTok(TokenizerConfig(ticks_per_quarter=480))
    empty = Path(__file__).parents[1] / "MIDIs_one_track" / "empty.mid"
    with pytest.raises(ValueError, match="No training tokens"):
        tokenizer.train(files_paths=[empty], vocab_size=1000)


def test_pertok_single_tick_grid() -> None:
    """Keep simultaneous attacks on tick zero when one subdivision is a single tick."""
    tokenizer = PerTok(TokenizerConfig(beat_res={(0, 4): 4}, ticks_per_quarter=4))
    score = Score(
        tpq=4, tracks=[Track(notes=[Note(i // 2, 1, 60 + i, 64) for i in range(3)])]
    )
    decoded = tokenizer.decode(tokenizer.encode(score))
    assert [n.time for n in decoded.tracks[0].notes] == [0, 0, 1]


def test_pertok_options() -> None:
    """Reject missing resolution or an incomplete microtiming configuration."""
    with pytest.raises(ValueError, match="ticks_per_quarter"):
        PerTok()
    with pytest.raises(ValueError, match="num_microtiming_bins"):
        PerTok(TokenizerConfig(ticks_per_quarter=480, use_microtiming=True))


@pytest.mark.parametrize("base", [REMI, TSD, MIDILike])
def test_mmm_tracks(tmp_path: Path, base: type[REMI | TSD | MIDILike]) -> None:
    """Keep simultaneous tracks with the same program independent across all bases."""
    config = TokenizerConfig(
        base_tokenizer=base.__name__,
        use_tempos=True,
        ac_note_density_bar=True,
        max_bar_embedding=64,
        max_duration=(2, 0, 8),
    )
    tokenizer = MMM(config)
    tokenizer.add_to_vocab("Phrase_Start")
    tokenizer.save(tmp_path)
    loaded = MMM(params=tmp_path)
    assert loaded == tokenizer
    snapshot = loaded.base_tokenizer
    assert isinstance(snapshot, base)
    assert snapshot.vocab == loaded.vocab
    assert len(snapshot.attribute_controls) == 1
    score = Score(
        tpq=480,
        tracks=[Track(notes=[Note(0, 480, p, 80)]) for p in (60, 67)],
        tempos=[Tempo(0, 100)],
    )
    joined = loaded.encode(score)
    tracks = loaded.encode(score, concatenate_track_sequences=False)
    assert isinstance(joined, TokSequence)
    assert isinstance(tracks, list)
    assert len(tracks) == 2
    assert joined.ids == tracks[0].ids + tracks[1].ids
    np.testing.assert_array_equal(loaded.encode_ids(score), joined.ids)
    arrays = loaded.encode_ids(score, concatenate_track_sequences=False)
    assert isinstance(arrays, list)
    for array, track in zip(arrays, tracks, strict=True):
        np.testing.assert_array_equal(array, track.ids)
        assert track.tokens[:2] == ["Track_Start", "Program_0"]
        assert track.tokens[-1] == "Track_End"
    assert loaded.split_tokseq_per_track(joined, keep_track_tokens=True) == tracks
    assert loaded.split_tokseq_per_track(joined) == [track[1:-1] for track in tracks]
    assert loaded.tokens_errors(tracks[:1]) == [0]
    path = tmp_path / "tracks.json"
    loaded.save_tokens(tracks, path)
    restored = loaded.load_tokens(path)
    assert isinstance(restored, list)
    assert [track.ids for track in restored] == [track.ids for track in tracks]
    decoded = loaded.decode(joined)
    assert decoded == loaded.decode(tracks)
    assert [track.notes[0].pitch for track in decoded.tracks] == [60, 67]
    assert len(decoded.tempos) == 1


def test_mmm_base_required() -> None:
    """Reject missing and unsupported base tokenizers before encoding."""
    with pytest.raises(ValueError, match="base_tokenizer"):
        MMM()
    with pytest.raises(ValueError, match="base_tokenizer"):
        MMM(TokenizerConfig(base_tokenizer="CPWord"))


def test_mmm_model(tmp_path: Path) -> None:
    """Restart beat splitting for each track when compressing a joined stream."""
    tokenizer = MMM(TokenizerConfig(base_tokenizer="TSD", encode_ids_split="beat"))
    score = Score(
        tpq=480,
        tracks=[
            Track(notes=[Note(i * 480, 480, pitch, 64) for i in range(12)])
            for pitch in (60, 72)
        ],
    )
    path = tmp_path / "tracks.mid"
    score.write_midi(path)
    joined = tokenizer.encode(score)
    assert isinstance(joined, TokSequence)
    parts = tokenizer.split_tokseq_per_track(joined, keep_track_tokens=True)
    tokenizer.train(len(tokenizer) + 10, "BPE", files_paths=[path])
    tokenizer.encode_token_ids(joined)
    assert joined.are_ids_encoded
    np.testing.assert_array_equal(joined.ids, tokenizer.encode_ids(score))
    assert tokenizer.split_tokseq_per_track(joined, keep_track_tokens=True) == parts


@pytest.mark.parametrize(
    ("model", "split"), [("BPE", "no"), ("Unigram", "beat"), ("WordPiece", "bar")]
)
@pytest.mark.parametrize("kind", [BEAT, MMM, REMI, TSD, MIDILike, PerTok, Structured])
def test_model(
    tmp_path: Path,
    model: str,
    split: Literal["bar", "beat", "no"],
    kind: type[BEAT | MMM | REMI | TSD | MIDILike | PerTok | Structured],
) -> None:
    """Round-trip trained models and compressed sequences for every flat tokenizer."""
    from miditok import TokTrainingIterator

    path = Path(__file__).parents[1] / "MIDIs_one_track" / "POP909_008.mid"
    config = TokenizerConfig(use_programs=True, encode_ids_split=split)
    if kind is PerTok:
        config.additional_params.update(
            ticks_per_quarter=480,
            use_microtiming=True,
            max_microtiming_shift=0.25,
            num_microtiming_bins=110,
        )
    elif kind is MMM:
        config.additional_params["base_tokenizer"] = "TSD"
    tokenizer = kind(config)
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


@pytest.mark.parametrize("model", ["BPE", "Unigram", "WordPiece"])
def test_extend_trained_vocabulary(model: str, tmp_path: Path) -> None:
    """Rebuilding an immutable model must preserve its learned IDs and new symbols."""
    tokenizer = REMI()
    ids = [5, 6, 105, 235] * 4
    tokenizer.train(len(tokenizer) + 16, model, iterator=[ids] * 3)
    base = TokSequence(ids=ids.copy())
    tokenizer.encode_token_ids(base)
    learned_size = len(tokenizer)
    extra = tokenizer.add_to_vocab("Phrase_Start")
    tokenizer.save(tmp_path)
    for current in (tokenizer, REMI(params=tmp_path)):
        sequence = TokSequence(ids=[*ids, extra, *ids])
        current.encode_token_ids(sequence)
        assert sequence.ids == [*base.ids, learned_size, *base.ids]
        current.decode_token_ids(sequence)
        assert sequence.ids == [*ids, extra, *ids]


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
    assert is_flat(seq[0].tokens)
    assert seq[0].tokens.count("ACBarPhrase_Start") == 2
    assert "ACBarPitchClass_0" in seq[0].tokens
    assert tokenizer.decode(seq).tracks[0].notes[0].pitch == 60


def test_beat_compound_meter_and_trailing_rests() -> None:
    """Count six eighth notes and retain silence through the final pedal release."""
    from miditok.utils import get_beats_ticks

    score = Score(
        tpq=8,
        time_signatures=[TimeSignature(0, 6, 8)],
        tracks=[
            Track(
                notes=[Note(0, 4, 60, 80)],
                controls=[ControlChange(0, 64, 127), ControlChange(24, 64, 0)],
            )
        ],
    )
    tokenizer = BEAT()
    stream = tokenizer.encode(score)
    assert isinstance(stream, TokSequence)
    assert get_beats_ticks(score) == stream._ticks_beats == [0, 4, 8, 12, 16, 20]
    assert stream.tokens[-10:] == ["Beat_None", "Rest_None"] * 5
    assert tokenizer.decode(stream).tracks[0].notes[0].duration == 4


def test_beat_invalid_groups() -> None:
    """Reject invalid pitch intervals and ignore sustains without an onset."""
    tokenizer = BEAT(TokenizerConfig(use_velocities=False))
    prefix = ["Bar_None", "TimeSig_4/4", "Beat_None", "Program_0"]
    for interval in ("Pitch_0", "Pitch_61"):
        labels = [*prefix, "Pitch_60", "Pattern_53", interval, "Pattern_53"]
        assert tokenizer._tokens_errors(labels) == 1
        assert tokenizer.tokens_errors(labels) == 1 / len(labels)
    incomplete = [*prefix, "Pitch_60", "Pattern_80", "Pitch_4"]
    assert not tokenizer.decode(incomplete).tracks[0].notes
    assert tokenizer.tokens_errors(["BOS_None", *prefix, "Rest_None", "EOS_None"]) == 0


def test_decoded_track_names() -> None:
    """Check all program names and distinguish percussion from program zero."""
    from miditok.constants import MIDI_INSTRUMENTS

    tokenizer = REMI(TokenizerConfig(use_programs=True))
    tracks = [Track(program=i, notes=[Note(i * 480, 120, 60, 80)]) for i in range(128)]
    tracks.append(Track(is_drum=True, notes=[Note(0, 120, 36, 90)]))
    decoded = tokenizer.decode(tokenizer.encode_ids(Score(tpq=480, tracks=tracks)))
    names = {(-1 if t.is_drum else t.program): t.name for t in decoded.tracks}
    assert names.pop(-1) == "Drums"
    assert names == {i: item["name"] for i, item in enumerate(MIDI_INSTRUMENTS)}


@pytest.mark.parametrize("model", ["BPE", "WordPiece"])
def test_trainer_affixes(model: str, tmp_path: Path) -> None:
    """Affixes belong to learned pieces and must never decode as extra MIDI IDs."""
    tokenizer = REMI()
    ids = [5, 6, 7, 8, 5, 6, 7, 8]
    tokenizer.train(
        len(tokenizer) + 32,
        model,
        iterator=(ids for _ in range(3)),
        min_frequency=2,
        continuing_subword_prefix="##",
        end_of_word_suffix="</w>",
    )
    assert any(piece.startswith("##") for piece in tokenizer.vocab_model)
    assert any(piece.endswith("</w>") for piece in tokenizer.vocab_model)
    tokenizer.save(tmp_path)
    for current in (tokenizer, REMI(params=tmp_path)):
        for row in (ids, [5, 8, 9], [1, *ids, 2]):
            seq = TokSequence(ids=[*row])
            current.encode_token_ids(seq)
            if row == ids:
                assert len(seq.ids) < len(row)
            current.decode_token_ids(seq)
            assert seq.ids == row


def test_training_stream_limits() -> None:
    """Apply BPE limits without losing singletons outside the selected alphabet."""
    tokenizer = REMI()
    size = len(tokenizer) + 12
    ids = [5, 6, 7, 8] * 4
    tokenizer.train(size, "BPE", iterator=[ids], max_token_length=1)
    assert all(len(piece) == 1 for piece in tokenizer.vocab_model)
    tokenizer.train(size, "BPE", iterator=[ids], limit_alphabet=2)
    seq = TokSequence(ids=[*ids])
    tokenizer.encode_token_ids(seq)
    tokenizer.decode_token_ids(seq)
    assert seq.ids == ids
    with pytest.raises(ValueError, match="max_token_length"):
        tokenizer.train(size, "BPE", iterator=[ids], max_token_length=-1)
    with pytest.raises(TypeError, match="max_piece_length"):
        tokenizer.train(size, "BPE", iterator=[ids], max_piece_length=4)


def test_unigram_options(tmp_path: Path) -> None:
    """Preserve Unigram piece scores and the reserved unknown ID on reload."""
    import json

    tokenizer = REMI()
    ids = [5, 6, 7, 8] * 8
    tokenizer.train(
        len(tokenizer) + 16,
        "Unigram",
        iterator=[ids],
        shrinking_factor=0.6,
        n_sub_iterations=1,
        max_piece_length=3,
        unk_token=tokenizer.config.special_tokens[0],
    )
    assert max(map(len, tokenizer.vocab_model)) <= 3
    path = tmp_path / "model.json"
    tokenizer.save(path)
    model = json.loads(path.read_bytes())["model"]["model"]
    assert model["unk_id"] == tokenizer.pad_token_id
    loaded = REMI(params=path)
    loaded.save(path)
    assert json.loads(path.read_bytes())["model"]["model"] == model
    seq = TokSequence(ids=[*ids])
    loaded.encode_token_ids(seq)
    loaded.decode_token_ids(seq)
    assert seq.ids == ids
    with pytest.raises(ValueError, match="shrinking_factor"):
        loaded.train(len(loaded) + 16, iterator=[ids], shrinking_factor=1)


def test_training_iterator_failure() -> None:
    """Stop at invalid input and leave a previously trained tokenizer usable."""
    tokenizer = REMI()
    ids = [5, 6, 7, 8] * 4
    tokenizer.train(len(tokenizer) + 8, "BPE", iterator=[ids])
    original = tokenizer.vocab_model

    def samples() -> Iterator[list[int]]:
        yield ids
        yield [999999]
        pytest.fail("The invalid sequence should fail before requesting another item")

    with pytest.raises(ValueError, match="Expected base IDs"):
        tokenizer.train(len(tokenizer) + 8, iterator=samples())
    assert tokenizer.vocab_model == original


def test_wordpiece_affix_limit(tmp_path: Path) -> None:
    """Count base symbols when applying the WordPiece unknown-token limit."""
    tokenizer = REMI()
    unknown = tokenizer.config.special_tokens[1]
    tokenizer.train(
        len(tokenizer) + 32,
        "WordPiece",
        iterator=[[5, 6, 7, 8]] * 3,
        max_input_chars_per_word=4,
        end_of_word_suffix="</w>",
        unk_token=unknown,
    )
    tokenizer.save(tmp_path)
    for current in (tokenizer, REMI(params=tmp_path)):
        sequence = TokSequence(ids=[5, 6, 7, 8])
        current.encode_token_ids(sequence)
        assert len(sequence.ids) == 1
        current.decode_token_ids(sequence)
        assert sequence.ids == [5, 6, 7, 8]
        sequence = TokSequence(ids=[5, 6, 7, 8, 5])
        current.encode_token_ids(sequence)
        assert sequence.ids == [current[unknown]]
