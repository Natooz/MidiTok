"""Common classes."""

from __future__ import annotations

from abc import ABC, abstractmethod
from random import sample, uniform
from typing import TYPE_CHECKING

import numpy as np

from miditok.utils import get_bars_ticks

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from symusic import Score
    from symusic.core import TrackTick

    from miditok import Event


class AttributeControl(ABC):
    r"""
    Attribute Control class, defining the possible values and their computation.

    **Note:** track-level attribute controls need to return :class:`miditok.Event`\s
    with ``time`` attributes set to -1, as they need to be at the very first positions
    in the token sequence after sorting the list of events. Their times will be set to
    0 after sorting in ``MusicTokenizer._score_to_tokens``.

    :param tokens: tokens of the attribute control as a list of tuples specifying
        their types and values.
    """

    def __init__(self, tokens: Sequence[str]) -> None:
        self.tokens = tokens

    @abstractmethod
    def compute(
        self,
        track: TrackTick,
        time_division: int,
        ticks_bars: Sequence[int],
        ticks_beats: Sequence[int],
        bars_idx: Sequence[int],
    ) -> list[Event]:
        """
        Compute the attribute control from a ``symusic.Track``.

        :param track: ``symusic.Track`` object to compute the attribute from.
        :param time_division: time division in ticks per quarter note of the file.
        :param ticks_bars: ticks indicating the beginning of each bar.
        :param ticks_beats: ticks indicating the beginning of each beat.
        :param bars_idx: **sorted** indexes of the bars to compute the bar-level control
            attributes from. If ``None`` is provided, the attribute controls are
            computed on all the bars. (default: ``None``)
        :return: attribute control values.
        """
        raise NotImplementedError


def _get_bar_content(
    soa: dict[str, np.ndarray], bar_start: int, bar_end: int | None
) -> dict[str, np.ndarray]:
    """
    Return the elements of a structure of arrays that start within a bar.

    :param soa: structure of arrays, sorted by time.
    :param bar_start: tick of the beginning of the bar.
    :param bar_end: tick of the end of the bar (exclusive). If ``None`` is given, all
        the elements from ``bar_start`` are returned.
    :return: structure of arrays with the content of the bar.
    """
    start_idx = np.searchsorted(soa["time"], bar_start)
    end_idx = None if bar_end is None else np.searchsorted(soa["time"], bar_end)
    return {key: value[start_idx:end_idx] for key, value in soa.items()}


class BarAttributeControl(AttributeControl, ABC):
    """Base class for bar-level attribute controls."""

    def compute(
        self,
        track: TrackTick,
        time_division: int,
        ticks_bars: Sequence[int],
        ticks_beats: Sequence[int],
        bars_idx: Sequence[int],
    ) -> list[Event]:
        """
        Compute the attribute control from a ``symusic.Track``.

        :param track: ``symusic.Track`` object to compute the attribute from.
        :param time_division: time division in ticks per quarter note of the file.
        :param ticks_bars: ticks indicating the beginning of each bar.
        :param ticks_beats: ticks indicating the beginning of each beat.
        :param bars_idx: **sorted** indexes of the bars to compute the bar-level control
            attributes from. If ``None`` is provided, the attribute controls are
            computed on all the bars. (default: ``None``)
        :return: attribute control values.
        """
        del ticks_beats
        # List with indices of non-empty bars of the shape:
        # [track, bar, (bar_tick, [bar_attributes])]
        attribute_controls = []
        ticks_bars = np.array(ticks_bars)

        # Iterate over each track
        notes_soa = track.notes.numpy()
        controls_soa = track.controls.numpy()
        pitch_bends_soa = track.pitch_bends.numpy()
        bar_ticks_track = ticks_bars[np.where(ticks_bars <= notes_soa["time"][-1])[0]]

        # Iterate over the selected bars
        for bar_idx in bars_idx:
            # Stop if the bar is beyond the content of the current track
            if bar_idx >= len(bar_ticks_track):
                break
            bar_start = bar_ticks_track[bar_idx]
            # The last bar takes everything until the end of the track
            bar_end = (
                bar_ticks_track[bar_idx + 1]
                if bar_idx + 1 < len(bar_ticks_track)
                else None
            )

            # Compute attribute if the bar is not empty
            notes_soa_bar = _get_bar_content(notes_soa, bar_start, bar_end)
            if len(notes_soa_bar["time"]) == 0:
                continue
            attribute_controls_bar = self._compute_on_bar(
                notes_soa_bar,
                _get_bar_content(controls_soa, bar_start, bar_end),
                _get_bar_content(pitch_bends_soa, bar_start, bar_end),
                time_division,
            )
            # Set time to events
            for event in attribute_controls_bar:
                event.time = ticks_bars[bar_idx]
            attribute_controls += attribute_controls_bar

        return attribute_controls

    @abstractmethod
    def _compute_on_bar(
        self,
        notes_soa: dict[str, np.ndarray],
        controls_soa: dict[str, np.ndarray],
        pitch_bends_soa: dict[str, np.ndarray],
        time_division: int,
    ) -> list[Event]:
        """
        Compute the attribute controls from a specific bar.

        :param notes_soa: structure of arrays of notes.
        :param controls_soa: structure of arrays of control changes.
        :param pitch_bends_soa: structure of arrays of pitch bends.
        :param time_division: time division in ticks per quarter note of the file.
        """
        raise NotImplementedError


def create_random_ac_indexes(
    score: Score,
    attribute_controls: Sequence[AttributeControl],
    tracks_idx_ratio: float | tuple[float, float] | None = None,
    bars_idx_ratio: float | tuple[float, float] | None = None,
) -> Mapping[int, Mapping[int, bool | Sequence[int]]]:
    """
    Randomly create tracks and bars indexes for attribute controls computation.

    :param score: ``symusic.Score`` to set the indexes for.
    :param attribute_controls: attribute controls that will be computed. They need to be
        provided to get their indexes.
    :param tracks_idx_ratio: ratio or range of ratio (between 0 and 1) of track-level
        attribute controls per track. (default ``None``)
    :param bars_idx_ratio: ratio or range of ratio (between 0 and 1) of track-level
        attribute controls per track. (default ``None``)
    :return: indexes of attribute controls to be used when tokenizing a music file.
    """
    acs_track_idx, acs_bars_idx = [], []
    for i in range(len(attribute_controls)):
        if isinstance(attribute_controls[i], BarAttributeControl):
            acs_bars_idx.append(i)
        else:
            acs_track_idx.append(i)
    bar_ticks = np.array(get_bars_ticks(score, only_notes_onsets=True))

    ac_indexes = {}
    for track_idx, track in enumerate(score.tracks):
        track_indexes = {}
        # Randomly select track_acs
        if tracks_idx_ratio:
            num_track_acs = round(
                len(acs_track_idx)
                * (
                    tracks_idx_ratio
                    if isinstance(tracks_idx_ratio, (float, int))
                    else uniform(*tracks_idx_ratio)  # noqa: S311
                )
            )
            track_indexes = dict.fromkeys(sample(acs_track_idx, k=num_track_acs), True)
        # For each "bar-level" ac randomly sample the bars to compute
        if bars_idx_ratio:
            bar_ticks_track = bar_ticks[np.where(bar_ticks <= track.end())[0]]
            for ac_idx in acs_bars_idx:
                num_bars = round(
                    len(bar_ticks_track)
                    * (
                        bars_idx_ratio
                        if isinstance(bars_idx_ratio, (float, int))
                        else uniform(*bars_idx_ratio)  # noqa: S311
                    )
                )
                track_indexes[ac_idx] = sorted(
                    sample(list(range(len(bar_ticks_track))), k=num_bars)
                )
        ac_indexes[track_idx] = track_indexes

    return ac_indexes
