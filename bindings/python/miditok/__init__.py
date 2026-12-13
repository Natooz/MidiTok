"""Tokenize Symusic scores and MIDI files with the native MidiTok library."""

from __future__ import annotations

from importlib import import_module
from typing import TYPE_CHECKING

from ._core import (
    BEAT,
    MMM,
    REMI,
    TSD,
    CPWord,
    MIDILike,
    MuMIDI,
    MusicTokenizer,
    Octuple,
    PerTok,
    Structured,
)
from .classes import TokenizerConfig
from .sequence import Event, TokSequence
from .tokenizer_training_iterator import TokTrainingIterator

if TYPE_CHECKING:
    from types import ModuleType

    from . import data_augmentation, utils
    from . import midi_tokenizer as midi_tokenizer

__all__ = [
    "BEAT",
    "MMM",
    "REMI",
    "TSD",
    "CPWord",
    "Event",
    "MIDILike",
    "MuMIDI",
    "MusicTokenizer",
    "Octuple",
    "PerTok",
    "Structured",
    "TokSequence",
    "TokTrainingIterator",
    "TokenizerConfig",
    "data_augmentation",
    "utils",
]


def __getattr__(name: str) -> ModuleType:
    """Defer NumPy and Symusic imports so stub generation can load the extension."""
    if name in {"data_augmentation", "utils", "midi_tokenizer"}:
        return import_module(f".{name}", __name__)
    msg = f"module {__name__!r} has no attribute {name!r}"
    raise AttributeError(msg)
