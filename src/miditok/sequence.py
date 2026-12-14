"""Mutable Python events and token sequences shared by both packages."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, overload

if TYPE_CHECKING:
    from collections.abc import Sequence


@dataclass
class Event:
    r"""
    Event class, representing a token and its characteristics.

    The type corresponds to the token type (e.g. *Pitch*, *Position*...) and its value.
    These two attributes are used to build its string representation (``__str__``),
    used in the Vocabulary class to map an event to its corresponding token.
    This class is mainly used during tokenization when the tokens / events have
    to be sorted by time.
    """

    type_: str
    value: str | int
    time: int = -1
    program: int | None = 0
    desc: str | int = 0

    def __str__(self) -> str:
        """
        Return the string value of the ``Event``.

        :return: string value of the ``Event`` as a combination of its type and value.
        """
        return f"{self.type_}_{self.value}"

    def __repr__(self) -> str:
        """
        Return the representation of this ``Event``.

        :return: representation of the event.
        """
        return (
            f"Event(type={self.type_}, value={self.value}, time={self.time},"
            f" desc={self.desc})"
        )


@dataclass
class TokSequence:
    r"""
    Sequence of token.

    A ``TokSequence`` can represent tokens by their several forms:
    * tokens (list of str): tokens as sequence of strings;
    * ids (list of int), these are the one to be fed to models;
    * events (list of Event): editable events with timing and debug information.
      Native encodings build this list on first access and retain subsequent edits.
    * bytes (str): ids are converted into unique bytes, all joined together in a single
    string. This is used internally by MidiTok for the tokenizer's model (BPE, Unigram,
    WordPiece).

    Bytes are used internally by MidiTok for Byte Pair Encoding.
    The ``are_ids_encoded`` attribute tells if ``ids`` is encoded.

    :py:meth:`miditok.MusicTokenizer.complete_sequence` can be used to complete the
    non-initialized attributes.
    """

    tokens: list[str | list[str]] = field(default_factory=list)
    ids: list[int | list[int]] = field(default_factory=list)
    bytes: str = field(default_factory=str)
    events: list[Event | list[Event]] = field(default_factory=list)
    are_ids_encoded: bool = False
    _ticks_bars: list[int] = field(default_factory=list)  # slice/add not handled
    _ticks_beats: list[int] = field(default_factory=list)  # slice/add not handled
    _ids_decoded: list[int | list[int]] = field(default_factory=list)

    def __getattribute__(self, name: str) -> object:
        """Expand the native event snapshot once, preserving ordinary list access."""
        value = object.__getattribute__(self, name)
        if name == "events" and callable(value):
            self.events = value = value()
        return value

    def __getstate__(self) -> dict[str, object]:
        """Materialize events before copying or pickling the sequence."""
        return {**vars(self), "events": self.events}

    def split_per_bars(self) -> list[TokSequence]:
        """
        Split the sequence into subsequences corresponding to each bar.

        The method can only be called from sequences properly tokenized, otherwise it
        will throw an error.

        :return: list of subsequences for each bar.
        """
        return self._split_per_ticks(self._ticks_bars)

    def split_per_beats(self) -> list[TokSequence]:
        """
        Split the sequence into subsequences corresponding to each beat.

        The method can only be called from sequences properly tokenized, otherwise it
        will throw an error.

        :return: list of subsequences for each beat.
        """
        return self._split_per_ticks(self._ticks_beats)

    def _split_per_ticks(self, ticks: Sequence[int]) -> list[TokSequence]:
        idxs = [0]
        ti_prev = 0
        for bi in range(1, len(ticks)):
            ti = ti_prev
            while ti < len(self.events):
                step = self.events[ti]
                event = step[0] if isinstance(step, list) else step
                if event.time >= ticks[bi]:
                    break
                ti += 1
            if ti == len(self.events):
                break
            idxs.append(ti)
            ti_prev = ti

        # Split the sequence
        idxs.append(None)
        subsequences = [self[idxs[i - 1] : idxs[i]] for i in range(1, len(idxs))]
        # Remove their _ticks_bars and _ticks_beats
        for subseq in subsequences:
            subseq._ticks_bars = subseq._ticks_beats = None

        return subsequences

    def __len__(self) -> int:
        """
        Return the length of the sequence.

        :return: number of elements in the sequence.
        """
        for attr_ in ("ids", "tokens", "events", "bytes"):
            if (length := len(getattr(self, attr_))) != 0:
                return length
        # Are all 0s
        return 0

    @overload
    def __getitem__(self, val: slice) -> TokSequence: ...

    @overload
    def __getitem__(
        self, val: int
    ) -> int | str | Event | list[int] | list[str] | list[Event]: ...

    def __getitem__(
        self, val: int | slice
    ) -> int | str | Event | list[int] | list[str] | list[Event] | TokSequence:
        """
        Return the ``idx``th element or slice of the sequence.

        If an integer is providing, it checks by order: ids, tokens, events, bytes.

        :param val: index of the element to retrieve.
        :return: ``idx``th element.
        """
        if isinstance(val, slice):
            return self.__slice(val)

        attr_to_check = ("ids", "tokens", "events", "bytes")
        for attr_ in attr_to_check:
            if len(getattr(self, attr_)) > 0:
                return getattr(self, attr_)[val]

        msg = (
            "This TokSequence seems to not be initialized, all its attributes are None."
        )
        raise ValueError(msg)

    def __slice(self, sli: slice) -> TokSequence:
        """
        Slice the ``TokSequence``.

        :param sli: slice object.
        :return: the slice of the self ``TokSequence``.
        """
        seq = replace(self)
        attributes = ["tokens", "ids", "bytes", "events", "_ids_decoded"]
        for attr in attributes:
            if len(getattr(self, attr)) > 0:
                setattr(seq, attr, getattr(self, attr)[sli])
        return seq

    def __eq__(self, other: object) -> bool:
        r"""
        Check that too sequences are equal.

        This is performed by comparing their attributes (ids, tokens...).
        **Both sequences must have at least one common attribute initialized (not None)
        for this method to work, otherwise it will return False.**.

        :param other: other sequence to compare.
        :return: ``True`` if the sequences have equal attributes.
        """
        if not isinstance(other, TokSequence):
            return False
        # Start from True assumption as some attributes might be unfilled (None)
        attributes = ["tokens", "ids", "bytes", "events"]
        eq = [True for _ in attributes]
        one_common_attr = False
        for i, attr in enumerate(attributes):
            if len(getattr(self, attr)) > 0 and len(getattr(other, attr)) > 0:
                eq[i] = getattr(self, attr) == getattr(other, attr)
                one_common_attr = True

        return one_common_attr and all(eq)

    def __add__(self, other: TokSequence) -> TokSequence:
        """
        Concatenate two ``TokSequence`` objects.

        The `ìds``, ``tokens``, ``events`` and ``bytes`` will be concatenated.

        :param other: other ``TokSequence``.
        :return: the two sequences concatenated.
        """
        seq = replace(self)
        seq += other
        return seq

    # Keep the concrete return type because ``typing.Self`` requires Python 3.11.
    def __iadd__(self, other: TokSequence) -> TokSequence:  # noqa: PYI034
        """
        Concatenate the self ``TokSequence`` to another one.

        The `ìds``, ``tokens``, ``events`` and ``bytes`` will be concatenated.

        :param other: other ``TokSequence``.
        :return: the two sequences concatenated.
        :raises TypeError: if ``other`` is not a ``TokSequence``.
        """
        if not isinstance(other, TokSequence):
            msg = (
                "Addition to a `TokSequence` object can only be performed with other"
                f"`TokSequence` objects. Received: {other.__class__.__name__}"
            )
            raise TypeError(msg)
        attributes = ["tokens", "ids", "bytes", "events", "_ids_decoded"]
        for attr in attributes:
            self_attr, other_attr = getattr(self, attr), getattr(other, attr)
            setattr(self, attr, self_attr + other_attr)

        return self

    def __radd__(self, other: TokSequence) -> TokSequence:
        """
        Reverse addition operation, allowing ``TokSequence``s to be summed.

        :param other: other ``TokSequence``.
        :return: the two sequences concatenated.
        """
        if other == 0:
            return self
        return self.__add__(other)
