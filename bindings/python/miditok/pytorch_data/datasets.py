"""Dataset classes to be used with PyTorch when training a model."""

from __future__ import annotations

from abc import ABC
from collections.abc import Mapping
from os import cpu_count
from typing import TYPE_CHECKING, cast

from torch import LongTensor, Tensor
from torch.utils.data import Dataset
from tqdm import tqdm
from tqdm.contrib.concurrent import process_map

from miditok._core import _load_training_ids
from miditok.attribute_controls import create_random_ac_indexes
from miditok.constants import (
    CPU_COUNT_ADDED_WORKERS,
    MAX_THREADS_PROCESSED_IN_PARALLEL,
)
from miditok.tokenizer_training_iterator import _read_training_score

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence
    from pathlib import Path

    from symusic import Score, Tick

    from miditok import MusicTokenizer, TokSequence


class _DatasetABC(Dataset[Mapping[str, Tensor | None]], ABC):
    r"""
    Abstract ``Dataset`` class.

    It holds samples (and optionally labels) and implements the basic magic methods.
    """

    def __init__(
        self,
    ) -> None:
        self.__iter_count = 0

    @staticmethod
    def _preprocess_token_ids(
        token_ids: list[int] | list[list[int]],
        max_seq_len: int,
        bos_token_id: int | None = None,
        eos_token_id: int | None = None,
        enforce_eos_token_if_seq_len_exceed_lim: bool = False,
    ) -> list[int] | list[list[int]]:
        """Truncate a stream and match the width of any added boundary tokens."""
        if len(token_ids) == 0:
            return token_ids

        # Reduce sequence length
        max_seq_len -= sum([1 for t in [bos_token_id, eos_token_id] if t is not None])
        if max_seq_len < 1:
            msg = "max_seq_len must allow a token in addition to BOS and EOS"
            raise ValueError(msg)
        if len(token_ids) > max_seq_len:
            token_ids = token_ids[:max_seq_len]
            if not enforce_eos_token_if_seq_len_exceed_lim:
                eos_token_id = None

        # Match the width of compound token rows.
        if isinstance(token_ids[0], list):
            width = len(token_ids[0])
            rows = cast("list[list[int]]", token_ids)
            if bos_token_id is not None:
                rows.insert(0, [bos_token_id] * width)
            if eos_token_id is not None:
                rows.append([eos_token_id] * width)
        else:
            ids = cast("list[int]", token_ids)
            if bos_token_id is not None:
                ids.insert(0, bos_token_id)
            if eos_token_id is not None:
                ids.append(eos_token_id)

        return token_ids

    def __len__(self) -> int:
        raise NotImplementedError

    def __getitem__(self, index: int) -> Mapping[str, Tensor | None]:
        raise NotImplementedError

    def __iter__(self) -> _DatasetABC:
        return self

    def __next__(self) -> Mapping[str, Tensor | None]:
        if self.__iter_count >= len(self):
            self.__iter_count = 0
            raise StopIteration

        self.__iter_count += 1
        return self[self.__iter_count - 1]


class DatasetMIDI(_DatasetABC):
    r"""
    A ``Dataset`` loading and tokenizing music files (MIDI, abc) during training.

    This class can be used for either tokenize music files on the fly when iterating it,
    or by pre-tokenizing all the files at its initialization and store the tokens in
    memory.

    **Important note:** you should probably use this class in concert with the
    :py:func:`miditok.utils.split_files_for_training` method in order to train
    your model with chunks of music files having token sequence lengths close to the
    ``max_seq_len`` value.
    When using this class with file chunks, the ``BOS`` and ``EOS`` tokens will only be
    added to the first and last chunks respectively. This allows to not train the model
    with ``EOS`` tokens that would incorrectly inform the model the end of the data
    samples, and break the causality chain of consecutive chunks with incorrectly
    placed ``BOS`` tokens.

    Additionally, you can use the ``func_to_get_labels`` argument to provide a method
    allowing to use labels (one label per file).

    **Handling of corrupted files:**
    Some MIDI files may be corrupted, as for example containing unexpected values.
    In such cases, if the ``DatasetMIDI`` pre-tokenizes, it will simply ignore these
    files. Otherwise, the ``DatasetMIDI`` will return dictionaries with ``None`` values
    when iterated.

    :param files_paths: paths to the music files to load.
    :param tokenizer: tokenizer.
    :param max_seq_len: maximum sequence length (in num of tokens)
    :param bos_token_id: *BOS* token id. (default: ``None``)
    :param eos_token_id: *EOS* token id. (default: ``None``)
    :param pre_tokenize: whether to pre-tokenize the data files when creating the
        ``Dataset`` object. If this is enabled, the ``Dataset`` will tokenize all the
        files at its initialization and store the tokens in memory.
    :param ac_tracks_random_ratio_range: range of ratios (between 0 and 1 included) of
        tracks to compute attribute controls on. If ``None`` is given, no track
        attribute control will be used. (default: ``None``)
    :param ac_bars_random_ratio_range: range of ratios (between 0 and 1 included) of
        bars to compute attribute controls on. If ``None`` is given, no bar attribute
        control will be used. (default: ``None``)
    :param func_to_get_labels: called with the original score, the tokenized
        sequence (or list of sequences) and the input path. Return an integer,
        list of token ids or a tensor.
    :param sample_key_name: name of the dictionary key containing the sample data when
        iterating the dataset. (default: ``"input_ids"``)
    :param labels_key_name: name of the dictionary key containing the labels data when
        iterating the dataset. (default: ``"labels"``)
    :param parallel_workers_size: number of parallel workers to use for file splitting.
        (default: min(MAX_THREADS_PROCESSED_IN_PARALLEL, cpu_count()
        + CPU_COUNT_ADDED_WORKERS))
    """

    def __init__(
        self,
        files_paths: Sequence[Path],
        tokenizer: MusicTokenizer,
        max_seq_len: int,
        bos_token_id: int | None = None,
        eos_token_id: int | None = None,
        pre_tokenize: bool = False,
        ac_tracks_random_ratio_range: tuple[float, float] | None = None,
        ac_bars_random_ratio_range: tuple[float, float] | None = None,
        func_to_get_labels: Callable[
            [Score[Tick], TokSequence | list[TokSequence], Path],
            int | list[int] | list[list[int]] | Tensor,
        ]
        | None = None,
        sample_key_name: str = "input_ids",
        labels_key_name: str = "labels",
        parallel_workers_size: int = min(
            MAX_THREADS_PROCESSED_IN_PARALLEL,
            (cpu_count() or 1) + CPU_COUNT_ADDED_WORKERS,
        ),
    ) -> None:
        super().__init__()

        # Set class attributes
        self.files_paths = list(files_paths)
        self.tokenizer = tokenizer
        self.max_seq_len = max_seq_len
        self.bos_token_id = bos_token_id
        self.eos_token_id = eos_token_id
        self.pre_tokenize = pre_tokenize
        self.tracks_idx_random_ratio_range = ac_tracks_random_ratio_range
        self.bars_idx_random_ratio_range = ac_bars_random_ratio_range
        self.func_to_get_labels = func_to_get_labels
        self.sample_key_name = sample_key_name
        self.labels_key_name = labels_key_name
        self.samples: list[Tensor] = []
        self.labels: list[Tensor] | None = (
            [] if func_to_get_labels is not None else None
        )

        # Pre-tokenize the files
        if pre_tokenize:
            if len(self.files_paths) == 0:
                msg = (
                    "DatasetMIDI - pre_tokenize: No music file path given to "
                    "pre-tokenize."
                )
                raise ValueError(msg)
            parallel_workers_size = min(parallel_workers_size, len(self.files_paths))
            if parallel_workers_size < 2:
                pre_tokenized_files = [
                    self._pre_tokenize_file(file_path)
                    for file_path in tqdm(
                        self.files_paths,
                        desc="Pre-tokenizing",
                        miniters=int(len(self.files_paths) / 20),
                        maxinterval=480,
                    )
                ]

            else:
                pre_tokenized_files = process_map(
                    self._pre_tokenize_file,
                    self.files_paths,
                    max_workers=parallel_workers_size,
                    chunksize=len(self.files_paths) // parallel_workers_size,
                    desc="Pre-tokenizing",
                    miniters=parallel_workers_size,
                    maxinterval=480,
                    smoothing=0,
                )

            for samples, labels in pre_tokenized_files:
                self.samples.extend(samples)
                if labels is not None and self.labels is not None:
                    self.labels.extend(labels)

    def _pre_tokenize_file(
        self,
        file_path: Path,
    ) -> tuple[list[Tensor], list[Tensor] | None]:
        """
        Tokenize one file and return its samples and optional labels.

        :param file_path: path of the music file to tokenize.
        :return: tokenized samples and their labels, if labels were requested.
        """
        samples = []
        labels = [] if self.func_to_get_labels is not None else None
        score = _read_training_score(file_path)
        if score is None:
            return samples, labels
        tokseq = self._tokenize_score(score)
        for seq in tokseq if isinstance(tokseq, list) else [tokseq]:
            if not seq.ids:
                continue
            samples.append(LongTensor(seq.ids))
            if self.func_to_get_labels is not None and labels is not None:
                label = self.func_to_get_labels(score, seq, file_path)
                if not isinstance(label, LongTensor):
                    label = LongTensor([label] if isinstance(label, int) else label)
                labels.append(label)

        return samples, labels

    def __getitem__(self, index: int) -> dict[str, Tensor | None]:
        """
        Return a pre-tokenized sample or tokenize a music file on demand.

        :param index: position of the sample or file in the dataset.
        :return: token IDs and optional labels. Unreadable files yield ``None``
            values when tokenizing on demand.
        """
        labels = None
        item: dict[str, Tensor | None]

        # Already pre-tokenized
        if self.pre_tokenize:
            token_ids = self.samples[index]
            if self.labels is not None:
                labels = self.labels[index]

        # Tokenize on the fly
        else:
            score = _read_training_score(self.files_paths[index])
            tseq = self._tokenize_score(score) if score is not None else None
            if score is None or not tseq:
                item = {self.sample_key_name: None}
                if self.func_to_get_labels is not None:
                    item[self.labels_key_name] = labels
                return item

            # If not one_token_stream, we only take the first track/sequence
            token_ids = tseq[0].ids if isinstance(tseq, list) else tseq.ids
            if self.func_to_get_labels is not None:
                # tokseq can be given as a list of TokSequence to get the labels
                labels = self.func_to_get_labels(score, tseq, self.files_paths[index])
                if not isinstance(labels, LongTensor):
                    labels = LongTensor([labels] if isinstance(labels, int) else labels)

        item = {self.sample_key_name: LongTensor(token_ids)}
        if self.func_to_get_labels is not None:
            item[self.labels_key_name] = labels

        return item

    def _tokenize_score(self, score: Score[Tick]) -> TokSequence | list[TokSequence]:
        """Read chunk markers before preprocessing can discard score metadata."""
        add_bos_token = add_eos_token = True
        for marker in score.markers:
            if marker.time != 0:
                break
            if marker.text.startswith("miditok: chunk"):
                chunk_id, chunk_id_last = map(
                    int, marker.text.split(" ")[-1].split("/")
                )
                add_bos_token = chunk_id == 0
                add_eos_token = chunk_id == chunk_id_last
                break

        # Preprocess the music file
        score = self.tokenizer.preprocess_score(score)

        # Randomly create attribute controls indexes
        ac_indexes = None
        if self.tracks_idx_random_ratio_range or self.bars_idx_random_ratio_range:
            ac_indexes = create_random_ac_indexes(
                score,
                self.tokenizer.attribute_controls,
                self.tracks_idx_random_ratio_range,
                self.bars_idx_random_ratio_range,
            )

        # Tokenize it
        tokseq = self.tokenizer.encode(
            score,
            no_preprocess_score=True,
            attribute_controls_indexes=ac_indexes,
        )

        # If tokenizing on the fly a multi-stream tokenizer, only keeps the first track
        if not self.pre_tokenize and isinstance(tokseq, list):
            tokseq = tokseq[:1]

        for seq in tokseq if isinstance(tokseq, list) else [tokseq]:
            seq.ids = self._preprocess_token_ids(
                seq.ids,
                self.max_seq_len,
                self.bos_token_id if add_bos_token else None,
                self.eos_token_id if add_eos_token else None,
            )

        return tokseq

    def __len__(self) -> int:
        """
        Return the size of the dataset.

        :return: number of elements in the dataset.
        """
        return len(self.samples) if self.pre_tokenize else len(self.files_paths)

    def __repr__(self) -> str:  # noqa:D105
        return self.__str__()

    def __str__(self) -> str:  # noqa:D105
        if self.pre_tokenize:
            return f"Pre-tokenized dataset with {len(self.samples)} samples"
        return f"{len(self.files_paths)} files."


class DatasetJSON(_DatasetABC):
    r"""
    Basic ``Dataset`` loading JSON files of tokenized music files.

    When indexed (``dataset[index]``), a ``DatasetJSON`` will load the
    ``files_paths[index]`` JSON file and return the token ids, that can be used to train
    generative models.

    **This class is only compatible with tokens saved as a single stream of tokens
    (** ``tokenizer.one_token_stream`` **).** If you plan to use it with token files
    containing multiple token streams, you should first split each track token sequence
    with the :py:func:`miditok.utils.split_tokens_files_to_subsequences` method.

    If your dataset contains token sequences with lengths largely varying, you might
    want to first split it into subsequences with the
    :py:func:`miditok.utils.split_files_for_training` method before loading
    it to avoid losing data.

    :param files_paths: list of paths to files to load.
    :param max_seq_len: maximum sequence length (in num of tokens). (default: ``None``)
    :param bos_token_id: *BOS* token id. (default: ``None``)
    :param eos_token_id: *EOS* token id. (default: ``None``)
    """

    def __init__(
        self,
        files_paths: Sequence[Path],
        max_seq_len: int,
        bos_token_id: int | None = None,
        eos_token_id: int | None = None,
    ) -> None:
        self.files_paths = files_paths
        self.max_seq_len = max_seq_len
        self.bos_token_id = bos_token_id
        self.eos_token_id = eos_token_id
        super().__init__()

    def __getitem__(self, index: int) -> dict[str, LongTensor]:
        """
        Load the tokens from the selected JSON file.

        :param index: index of the file to load.
        :return: the tokens as a dictionary mapping to the token ids as a tensor.
        """
        token_ids = _load_training_ids(self.files_paths[index])
        token_ids = self._preprocess_token_ids(
            token_ids,
            self.max_seq_len,
            self.bos_token_id,
            self.eos_token_id,
        )

        return {"input_ids": LongTensor(token_ids)}

    def __len__(self) -> int:
        """
        Return the size of the dataset.

        :return: number of elements in the dataset.
        """
        return len(self.files_paths)
