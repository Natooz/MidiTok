Using MidiTok with PyTorch
==========================

Install the ``pytorch`` extra for the Python datasets and collator. The native
splitters in :mod:`miditok.utils` work without PyTorch.

Preparing music files
---------------------

:func:`miditok.utils.split_files_for_training` estimates the number of tokens
in each bar from its note count. It measures the average number of tokens
per note on up to 200 input files unless you supply that value. A bar can
exceed the target length. The dataset enforces the final limit.

Use the returned paths to train on exactly the chunks from this split. MidiTok
reuses completed splits if the inputs and settings are unchanged. A custom
preprocessing callback runs before track separation and bypasses the cache.

.. code-block:: python

    from pathlib import Path

    from torch.utils.data import DataLoader

    from miditok import REMI, TokenizerConfig
    from miditok.pytorch_data import DataCollator, DatasetMIDI
    from miditok.utils import split_files_for_training

    tokenizer = REMI(TokenizerConfig(use_programs=True))
    chunks = split_files_for_training(
        sorted(Path("dataset").rglob("*.mid")),
        tokenizer,
        Path("chunks"),
        max_seq_len=1024,
        num_overlap_bars=1,
    )
    dataset = DatasetMIDI(
        chunks,
        tokenizer,
        max_seq_len=1024,
        bos_token_id=tokenizer["BOS_None"],
        eos_token_id=tokenizer["EOS_None"],
    )
    collator = DataCollator(tokenizer.pad_token_id, copy_inputs_as_labels=True)
    loader = DataLoader(dataset, batch_size=16, collate_fn=collator)

The first and last chunks carry markers for BOS and EOS placement. Truncating
a sample suppresses EOS. With ``pre_tokenize=True``, the dataset stores tensor
samples in memory. Use a main guard when launching worker processes in a script.
The ``abc`` extra enables ABC input. MidiTok writes ABC-derived training chunks
as MIDI because ABC conversion drops the markers.

Preparing saved tokens
----------------------

:class:`miditok.pytorch_data.DatasetJSON` reads one stream per MidiTok 4
token file. Use :func:`miditok.utils.split_tokens_files_to_subsequences` to
split long sequences or to separate tracks with ``one_token_stream=False``.
Lengths count time steps, so each compound token stays together. PyTorch
tensors require rectangular samples. Variable-width MuMIDI rows need padding
before conversion to a tensor.

.. automodule:: miditok.pytorch_data
    :members:
