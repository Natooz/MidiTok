"""Python extension points and selection of native REMI controls."""

from __future__ import annotations

from abc import ABC, abstractmethod
from bisect import bisect_right
from random import sample, uniform
from typing import TYPE_CHECKING

from . import _core
from .classes import TokenizerConfig

if TYPE_CHECKING:
    from collections.abc import Sequence
    from typing import Any

    from numpy.typing import NDArray
    from symusic import Score, Tick, Track

    from . import Event, MusicTokenizer


class AttributeControl(ABC):
    """Declare the token labels a custom control can produce."""

    def __init__(self, tokens: Sequence[str]) -> None:
        self.tokens = tokens

    @abstractmethod
    def compute(
        self,
        track: Track[Tick],
        time_division: int,
        ticks_bars: Sequence[int],
        ticks_beats: Sequence[int],
        bars_idx: Sequence[int] | bool,
    ) -> list[Event]:
        """Return track events at tick -1 or bar events at the requested bar starts."""


class BarAttributeControl(AttributeControl):
    """Select a separate set of bar indexes for this control on each track."""

    def compute(
        self,
        track: Track[Tick],
        time_division: int,
        ticks_bars: Sequence[int],
        ticks_beats: Sequence[int],
        bars_idx: Sequence[int] | bool,
    ) -> list[Event]:
        """Pass event arrays to the Python hook for each nonempty bar."""
        del ticks_beats
        columns = [
            events.to_numpy()
            for events in (track.notes, track.controls, track.pitch_bends)
        ]
        selected = range(len(ticks_bars)) if bars_idx is True else bars_idx or ()
        result = []
        for index in selected:
            if index >= len(ticks_bars):
                continue
            start = ticks_bars[index]
            stop = (
                ticks_bars[index + 1]
                if index + 1 < len(ticks_bars)
                else track.end() + 1
            )
            slices = []
            for fields in columns:
                left, right = fields["time"].searchsorted([start, stop])
                slices.append(
                    {key: values[left:right] for key, values in fields.items()}
                )
            if len(slices[0]["time"]):
                for event in self._compute_on_bar(*slices, time_division):
                    event.time = start
                    result.append(event)
        return result

    def _compute_on_bar(
        self,
        notes_soa: dict[str, NDArray[Any]],
        controls_soa: dict[str, NDArray[Any]],
        pitch_bends_soa: dict[str, NDArray[Any]],
        time_division: int,
    ) -> list[Event]:
        """Return the events for one bar. The caller sets their start tick."""
        raise NotImplementedError


class _NativeControl(AttributeControl):
    """Expose native computations for direct inspection and comparison."""

    def __init__(self, tokenizer: MusicTokenizer, index: int, name: str) -> None:
        self.tokenizer = tokenizer
        self.index = index
        self.name = name
        vocab = tokenizer.vocab
        fields = vocab if isinstance(vocab, list) else [vocab]
        super().__init__(
            [
                label
                for field in fields
                for label in field
                if label.startswith("AC" + name)
            ]
        )

    def compute(
        self,
        track: Track[Tick],
        time_division: int,
        ticks_bars: Sequence[int],
        ticks_beats: Sequence[int],
        bars_idx: Sequence[int] | bool,
    ) -> list[Event]:
        """Evaluate the same C++ control used by the encoding pipeline."""
        del ticks_beats
        if bars_idx is True and isinstance(self, BarAttributeControl):
            bars_idx = range(len(ticks_bars))
        return self.tokenizer._compute_control(
            self.index, track, time_division, ticks_bars, bars_idx
        )


class _NativeBarControl(_NativeControl, BarAttributeControl):
    """A native control evaluated for a subset of bars."""


class TrackOnsetPolyphony(_NativeControl):
    """Report the minimum and maximum notes per onset, clipped to the given range."""

    def __init__(self, polyphony_min: int, polyphony_max: int) -> None:
        self.min_polyphony = polyphony_min
        self.max_polyphony = polyphony_max
        config = TokenizerConfig(
            ac_polyphony_track=True,
            ac_polyphony_min=polyphony_min,
            ac_polyphony_max=polyphony_max,
        )
        super().__init__(_core.MusicTokenizer(config), 0, "TrackOnsetPolyphony")


class BarNoteDensity(_NativeBarControl):
    """Count note onsets per selected bar, grouping counts at or above density_max."""

    def __init__(self, density_max: int) -> None:
        self.density_max = density_max
        config = TokenizerConfig(
            ac_note_density_bar=True, ac_note_density_bar_max=density_max
        )
        super().__init__(_core.MusicTokenizer(config), 0, "BarNoteDensity")


class BarPitchClass(_NativeBarControl):
    """List the distinct pitch classes present in each selected bar."""

    def __init__(self) -> None:
        config = TokenizerConfig(ac_pitch_class_bar=True)
        super().__init__(_core.MusicTokenizer(config), 0, "BarPitchClass")


def _controls(
    tokenizer: MusicTokenizer, names: list[str], custom: list[AttributeControl]
) -> list[AttributeControl]:
    """Preserve native control indexes when appending extension controls."""
    controls = []
    for index, name in enumerate(names):
        cls = _NativeBarControl if name.startswith("Bar") else _NativeControl
        controls.append(cls(tokenizer, index, name))
    return [*controls, *custom]


def create_random_ac_indexes(
    score: Score[Tick],
    attribute_controls: Sequence[AttributeControl],
    tracks_idx_ratio: float | tuple[float, float] | None = None,
    bars_idx_ratio: float | tuple[float, float] | None = None,
) -> dict[int, dict[int, bool | list[int]]]:
    """Sample controls per track and bars per control using the tokenizer's grid."""
    bars, _ = _core._split_ticks(score)
    local = [
        i
        for i, control in enumerate(attribute_controls)
        if isinstance(control, BarAttributeControl)
    ]
    global_indexes = [i for i in range(len(attribute_controls)) if i not in local]
    selections = {}
    for i, track in enumerate(score.tracks):
        selected: dict[int, bool | list[int]] = {}
        if tracks_idx_ratio:
            ratio = (
                tracks_idx_ratio
                if isinstance(tracks_idx_ratio, (int, float))
                else uniform(*tracks_idx_ratio)  # noqa: S311
            )
            selected = dict.fromkeys(
                sample(global_indexes, round(len(global_indexes) * ratio)), True
            )
        if bars_idx_ratio:
            count = bisect_right(bars, track.end())
            for index in local:
                ratio = (
                    bars_idx_ratio
                    if isinstance(bars_idx_ratio, (int, float))
                    else uniform(*bars_idx_ratio)  # noqa: S311
                )
                selected[index] = sorted(sample(range(count), round(count * ratio)))
        selections[i] = selected
    return selections
