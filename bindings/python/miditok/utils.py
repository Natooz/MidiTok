"""Adapt mutable Symusic lists to the native score utilities."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
from symusic import (
    ControlChange,
    EventList,
    Note,
    PitchBend,
    Score,
    Tempo,
    TextEvent,
    TimeSignature,
    Track,
    TrackList,
)

from . import _core
from ._core import (
    get_num_notes_per_bar,
    num_bar_pos,
    split_score_per_beats,
    split_score_per_tracks,
)
from .constants import (
    DRUM_PITCH_RANGE,
    INSTRUMENT_CLASSES,
    MIDI_INSTRUMENTS,
    SCORE_LOADING_EXCEPTION,
)
from .midi_tokenizer import convert_ids_tensors_to_list

__all__ = [
    "concat_scores",
    "convert_ids_tensors_to_list",
    "filter_dataset",
    "fix_offsets_overlapping_notes",
    "get_bars_ticks",
    "get_beats_ticks",
    "get_num_notes_per_bar",
    "get_score_ticks_per_beat",
    "merge_same_program_tracks",
    "merge_scores",
    "merge_tracks",
    "merge_tracks_per_class",
    "miditoolkit_to_symusic",
    "num_bar_pos",
    "remove_duplicated_notes",
    "split_score_per_beats",
    "split_score_per_tracks",
]

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence
    from pathlib import Path

    from miditoolkit import MidiFile


def merge_tracks(
    tracks: Score | TrackList | list[Track], effects: bool = True
) -> Track:
    """Combine tracks in place, optionally including controls and pitch bends."""
    if isinstance(tracks, Score):
        tracks = tracks.tracks
    tracks[:] = _core._merge_tracks(
        Score(tracks=tracks), effects, by_program=False
    ).tracks
    return tracks[0]


def merge_same_program_tracks(
    tracks: TrackList | list[Track], effects: bool = True
) -> None:
    """Merge each program in place, treating all drum tracks as a single program."""
    tracks[:] = _core._merge_tracks(
        Score(tracks=tracks), effects, by_program=True
    ).tracks


def fix_offsets_overlapping_notes(notes: EventList) -> None:
    """Clip notes in onset order at the next onset of the same pitch."""
    score = Score(tracks=[Track(notes=notes)])
    notes[:] = _core._fix_offsets_overlapping_notes(score).tracks[0].notes


def remove_duplicated_notes(notes: EventList, consider_duration: bool = False) -> None:
    """Remove adjacent duplicates by onset and pitch, optionally including duration."""
    score = Score(tracks=[Track(notes=notes)])
    notes[:] = _core._remove_duplicated_notes(score, consider_duration).tracks[0].notes


def get_score_ticks_per_beat(score: Score) -> np.ndarray:
    """Return pairs of exclusive end ticks and ticks per beat for each section."""
    return np.asarray(_core._get_score_ticks_per_beat(score))


def get_bars_ticks(score: Score, only_notes_onsets: bool = False) -> list[int]:
    """Return bar starts up to the score end or through the last onset."""
    if only_notes_onsets:
        return _core._split_ticks(score)[0]
    return list(score.downbeats()) or [0]


def get_beats_ticks(score: Score, only_notes_onsets: bool = False) -> list[int]:
    """Return beat starts up to the score end or through the last onset."""
    if only_notes_onsets:
        return _core._split_ticks(score)[1]
    return list(score.beats()) or [0]


def merge_scores(scores: list[Score]) -> Score:
    """Combine the tracks and metadata of scores at the same resolution."""
    return _core._merge_scores(scores, None)


def concat_scores(scores: list[Score], end_ticks: list[int]) -> Score:
    """Place successive scores at the preceding end ticks, preserving track order."""
    return _core._merge_scores(scores, end_ticks)


def miditoolkit_to_symusic(midi: MidiFile) -> Score:
    """Translate MidiFile fields directly to avoid reordering simultaneous events."""
    score = Score(
        tpq=midi.ticks_per_beat,
        tempos=[Tempo(t.time, t.tempo) for t in midi.tempo_changes],
        time_signatures=[
            TimeSignature(t.time, t.numerator, t.denominator)
            for t in midi.time_signature_changes
        ],
        markers=[TextEvent(m.time, m.text) for m in midi.markers],
    )
    for instrument in midi.instruments:
        track = Track(
            name=instrument.name,
            program=int(instrument.program),
            is_drum=instrument.is_drum,
            notes=[
                Note(n.start, n.duration, n.pitch, n.velocity) for n in instrument.notes
            ],
            controls=[
                ControlChange(c.time, c.number, c.value)
                for c in instrument.control_changes
            ],
            pitch_bends=[PitchBend(b.time, b.pitch) for b in instrument.pitch_bends],
        )
        track.notes.sort(key=lambda n: (n.time, n.pitch, n.end, n.velocity))
        track.controls.sort(key=lambda c: c.time)
        track.pitch_bends.sort()
        score.tracks.append(track)
    if score.tracks:
        score.tracks[0].lyrics = [
            TextEvent(event.time, event.text) for event in midi.lyrics
        ]
    return score


def filter_dataset(
    files_paths: Sequence[Path],
    valid_fn: Callable[[Score, Path], bool] | None = None,
    delete_invalid_files: bool = False,
) -> list[Path]:
    """Keep readable scores accepted by the predicate, optionally deleting rejects."""
    valid = []
    for path in files_paths:
        try:
            score = (
                Score.read_abc(path)
                if path.suffix.lower() == ".abc"
                else Score.read_midi(path)
            )
        except SCORE_LOADING_EXCEPTION:
            score = None
        if score is not None and (valid_fn is None or valid_fn(score, path)):
            valid.append(path)
        elif delete_invalid_files:
            path.unlink()
    return valid


def merge_tracks_per_class(
    score: Score,
    classes_to_merge: Sequence[int] | None = None,
    new_program_per_class: dict[int, int] | None = None,
    max_num_of_tracks_per_inst_class: dict[int, int] | None = None,
    valid_programs: Sequence[int] | None = None,
    filter_pitches: bool = True,
) -> None:
    """Group instruments by GM family and merge the most active tracks in each."""
    tracks = [
        track
        for track in score.tracks
        if valid_programs is None
        or (-1 if track.is_drum else track.program) in valid_programs
    ]
    if classes_to_merge is not None:
        tracks.sort(key=lambda t: -1 if t.is_drum else t.program)
        for family in dict.fromkeys(classes_to_merge):
            programs = INSTRUMENT_CLASSES[family]["program_range"]
            program = (new_program_per_class or {}).get(family, programs.start)
            if program not in programs:
                msg = f"Program {program} is outside class {family}"
                raise ValueError(msg)
            indexes = [
                i
                for i, t in enumerate(tracks)
                if (-1 if t.is_drum else t.program) in programs
            ]
            if not indexes:
                continue
            group = [tracks[i] for i in indexes]
            limit = (max_num_of_tracks_per_inst_class or {}).get(family, len(group))
            if limit < len(group):
                group = sorted(group, key=lambda t: -len(t.notes))[:limit]
            merged = merge_tracks(group)
            if not merged.is_drum:
                merged.program = program
            tracks[indexes[0] : indexes[-1] + 1] = [merged]
    score.tracks = tracks
    if filter_pitches:
        for track in score.tracks:
            pitches = (
                range(DRUM_PITCH_RANGE[0], DRUM_PITCH_RANGE[1] + 1)
                if track.is_drum
                else MIDI_INSTRUMENTS[track.program]["pitch_range"]
            )
            track.notes = [n for n in track.notes if n.pitch in pitches]
