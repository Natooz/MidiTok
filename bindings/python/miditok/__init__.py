"""Tokenize Symusic scores and MIDI files with the native MidiTok library."""

from __future__ import annotations

from importlib import import_module
from importlib.util import find_spec
from typing import TYPE_CHECKING

from . import _hub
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
    from . import pytorch_data as pytorch_data

# Attach Python-only methods to the common native base. Stubgen inspects this
# class during wheel installation, including the method signatures and docs.
for _method in (_hub.save_pretrained, _hub.from_pretrained, _hub.push_to_hub):
    _method.__module__ = MusicTokenizer.__module__
MusicTokenizer.save_pretrained = _hub.save_pretrained
MusicTokenizer.from_pretrained = classmethod(_hub.from_pretrained)
MusicTokenizer.push_to_hub = _hub.push_to_hub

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
if find_spec("torch") and find_spec("tqdm"):
    __all__.append("pytorch_data")


def __getattr__(name: str) -> ModuleType:
    """Defer NumPy and Symusic imports so stub generation can load the extension."""
    if name in {"data_augmentation", "pytorch_data", "utils", "midi_tokenizer"}:
        return import_module(f".{name}", __name__)
    msg = f"module {__name__!r} has no attribute {name!r}"
    raise AttributeError(msg)
