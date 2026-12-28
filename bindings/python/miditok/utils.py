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
    compute_ticks_per_bar,
    compute_ticks_per_beat,
    detect_chords,
    filter_dataset,
    get_average_num_tokens_per_note,
    get_num_notes_per_bar,
    get_score_programs,
    is_track_empty,
    merge_tracks_per_class,
    num_bar_pos,
    split_files_for_training,
    split_score_per_beats,
    split_score_per_note_density,
    split_score_per_ticks,
    split_score_per_tracks,
    split_seq_in_subsequences,
    split_tokens_files_to_subsequences,
)
from .midi_tokenizer import convert_ids_tensors_to_list

__all__ = [
    "compute_ticks_per_bar",
    "compute_ticks_per_beat",
    "concat_scores",
    "convert_ids_tensors_to_list",
    "detect_chords",
    "filter_dataset",
    "fix_offsets_overlapping_notes",
    "get_average_num_tokens_per_note",
    "get_bars_ticks",
    "get_beats_ticks",
    "get_num_notes_per_bar",
    "get_score_programs",
    "get_score_ticks_per_beat",
    "is_track_empty",
    "merge_same_program_tracks",
    "merge_scores",
    "merge_tracks",
    "merge_tracks_per_class",
    "miditoolkit_to_symusic",
    "num_bar_pos",
    "remove_duplicated_notes",
    "split_files_for_training",
    "split_score_per_beats",
    "split_score_per_note_density",
    "split_score_per_ticks",
    "split_score_per_tracks",
    "split_seq_in_subsequences",
    "split_tokens_files_to_subsequences",
]

if TYPE_CHECKING:
    from miditoolkit import MidiFile
    from numpy.typing import NDArray
    from symusic import Tick


def merge_tracks(
    tracks: Score[Tick] | TrackList[Tick] | list[Track[Tick]], effects: bool = True
) -> Track[Tick]:
    """Combine tracks in place, optionally including controls and pitch bends."""
    if isinstance(tracks, Score):
        tracks = tracks.tracks
    tracks[:] = _core._merge_tracks(
        Score(tracks=tracks), effects, by_program=False
    ).tracks
    return tracks[0]


def merge_same_program_tracks(
    tracks: TrackList[Tick] | list[Track[Tick]], effects: bool = True
) -> None:
    """Merge each program in place, treating all drum tracks as a single program."""
    tracks[:] = _core._merge_tracks(
        Score(tracks=tracks), effects, by_program=True
    ).tracks


def fix_offsets_overlapping_notes(notes: EventList[Note[Tick]]) -> None:
    """Clip notes in onset order at the next onset of the same pitch."""
    score = Score(tracks=[Track(notes=notes)])
    notes[:] = _core._fix_offsets_overlapping_notes(score).tracks[0].notes


def remove_duplicated_notes(
    notes: EventList[Note[Tick]], consider_duration: bool = False
) -> None:
    """Remove adjacent duplicates by onset and pitch, optionally including duration."""
    score = Score(tracks=[Track(notes=notes)])
    notes[:] = _core._remove_duplicated_notes(score, consider_duration).tracks[0].notes


def get_score_ticks_per_beat(score: Score[Tick]) -> NDArray[np.int_]:
    """Return pairs of exclusive end ticks and ticks per beat for each section."""
    return np.asarray(_core._get_score_ticks_per_beat(score))


def get_bars_ticks(score: Score[Tick], only_notes_onsets: bool = False) -> list[int]:
    """Return bar starts up to the score end or through the last onset."""
    return _core._split_ticks(score, only_notes_onsets)[0]


def get_beats_ticks(score: Score[Tick], only_notes_onsets: bool = False) -> list[int]:
    """Return beat starts up to the score end or through the last onset."""
    return _core._split_ticks(score, only_notes_onsets)[1]


def merge_scores(scores: list[Score[Tick]]) -> Score[Tick]:
    """Combine the tracks and metadata of scores at the same resolution."""
    return _core._merge_scores(scores, None)


def concat_scores(scores: list[Score[Tick]], end_ticks: list[int]) -> Score[Tick]:
    """Place successive scores at the preceding end ticks, preserving track order."""
    return _core._merge_scores(scores, end_ticks)


def miditoolkit_to_symusic(midi: MidiFile) -> Score[Tick]:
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
