"""Augment Symusic scores and music directories with the native MidiTok library."""

from ._core import augment_dataset, augment_score, augment_score_multiple_offsets

__all__ = ["augment_dataset", "augment_score", "augment_score_multiple_offsets"]
