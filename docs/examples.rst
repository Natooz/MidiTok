=================
Code examples
=================

Create a tokenizer
------------------------

A basic example showing how to create a tokenizer, with a selection of custom parameters.

..  code-block:: python

    from miditok import REMI, TokenizerConfig  # here we choose to use REMI

    # Our parameters
    TOKENIZER_PARAMS = {
        "pitch_range": (21, 109),
        "beat_res": {(0, 4): 8, (4, 12): 4},
        "num_velocities": 32,
        "special_tokens": ["PAD", "BOS", "EOS", "MASK"],
        "use_chords": True,
        "use_rests": False,
        "use_tempos": True,
        "use_time_signatures": False,
        "use_programs": False,
        "num_tempos": 32,  # number of tempo bins
        "tempo_range": (40, 250),  # (min, max)
    }
    config = TokenizerConfig(**TOKENIZER_PARAMS)

    # Creates the tokenizer
    tokenizer = REMI(config)

MIDI - Tokens conversion
-------------------------------

Here we convert a MIDI to tokens, decode them back to a MIDI.

..  code-block:: python

    from pathlib import Path

    # Tokenize a MIDI file
    tokens = tokenizer(Path("to", "your_midi.mid"))  # automatically detects Score objects, paths, tokens

    # Convert to MIDI and save it
    generated_midi = tokenizer(tokens)  # MidiTok can handle PyTorch/Numpy/Tensorflow tensors
    generated_midi.dump_midi(Path("to", "decoded_midi.mid"))


Trains a tokenizer with BPE
-----------------------------

Here we train the tokenizer with :ref:`Byte Pair Encoding (BPE)`.
BPE allows to reduce the lengths of the sequences of tokens, in turn model efficiency, while improving the results quality/model performance.

..  code-block:: python

    from miditok import REMI
    from pathlib import Path

    # Creates the tokenizer and list the file paths
    tokenizer = REMI()  # using defaults parameters (constants.py)
    midi_paths = list(Path("path", "to", "dataset").glob("**/*.mid"))

    # Builds the vocabulary with BPE
    tokenizer.train(vocab_size=30000, files_paths=midi_paths)


Prepare a dataset before training
-------------------------------------------

MidiTok provides useful methods to split music files into smaller chunks that make approximately a target number of tokens, allowing to use most of your data to train and evaluate models. It also provide data augmentation methods to increase the amount of data to train models.

..  code-block:: python

    from random import shuffle

    from miditok.data_augmentation import augment_dataset
    from miditok.utils import split_files_for_training

    # Split the dataset into train/valid/test subsets, with 15% of the data for each of the two latter
    midi_paths = list(Path("path", "to", "dataset").glob("**/*.mid"))
    total_num_files = len(midi_paths)
    num_files_valid = round(total_num_files * 0.15)
    num_files_test = round(total_num_files * 0.15)
    shuffle(midi_paths)
    midi_paths_valid = midi_paths[:num_files_valid]
    midi_paths_test = midi_paths[num_files_valid:num_files_valid + num_files_test]
    midi_paths_train = midi_paths[num_files_valid + num_files_test:]

    # Chunk MIDIs and perform data augmentation on each subset independently
    for files_paths, subset_name in (
        (midi_paths_train, "train"), (midi_paths_valid, "valid"), (midi_paths_test, "test")
    ):

        # Split the MIDIs into chunks of sizes approximately about 1024 tokens
        subset_chunks_dir = Path(f"dataset_{subset_name}")
        split_files_for_training(
            files_paths=files_paths,
            tokenizer=tokenizer,
            save_dir=subset_chunks_dir,
            max_seq_len=1024,
            num_overlap_bars=2,
        )

        # Perform data augmentation
        augment_dataset(
            subset_chunks_dir,
            pitch_offsets=[-12, 12],
            velocity_offsets=[-4, 4],
            duration_offsets=[-0.5, 0.5],
        )

Creates a Dataset and collator for training
-------------------------------------------

Creates a Dataset and a collator to be used with a PyTorch DataLoader to train a model

..  code-block:: python

    from pathlib import Path

    from miditok import REMI
    from miditok.pytorch_data import DatasetMIDI, DataCollator
    from torch.utils.data import DataLoader

    tokenizer = REMI()  # using defaults parameters (constants.py)
    midi_paths = list(Path("path", "to", "dataset").glob("**/*.mid"))
    dataset = DatasetMIDI(
        files_paths=midi_paths,
        tokenizer=tokenizer,
        max_seq_len=1024,
        bos_token_id=tokenizer["BOS_None"],
        eos_token_id=tokenizer["EOS_None"],
    )
    collator = DataCollator(tokenizer.pad_token_id)
    data_loader = DataLoader(dataset=dataset, collate_fn=collator)

    # Using the data loader in the training loop
    for batch in data_loader:
        print("Train your model on this batch...")


Tokenize a dataset
------------------------

Create variants of a MIDI dataset, then tokenize the originals and variants
into JSON files. The pitch shifts move each pitched track up or down an octave
when the instrument ranges allow it.

.. code-block:: python

    from pathlib import Path

    from miditok import REMI
    from miditok.data_augmentation import augment_dataset

    augmented = Path("augmented")
    augment_dataset(
        Path("dataset"),
        pitch_offsets=[-12, 12],
        velocity_offsets=[-4, 5],
        duration_offsets=[-0.5, 1],
        out_path=augmented,
    )
    REMI().tokenize_dataset(
        augmented,
        Path("tokens"),
        validation_fn=lambda score: any(track.notes for track in score.tracks),
        parallel_workers_size=4,
        overwrite_mode=False,
    )

The validator receives a copy of the Symusic score before quantization.
Returning false skips that file. Changes to the copy have no effect on
the tokens. Exceptions propagate to the caller.
Set ``parallel_workers_size=1`` if your callback needs to run in input order.
The output preserves subdirectories and uses numeric suffixes for existing
files when ``overwrite_mode=False``. Install the ``abc`` extra to include ABC files.

To select paths before tokenizing, use ``filter_dataset``. Its predicate also
receives the original path. Invalid files stay on disk unless you explicitly
pass ``delete_invalid_files=True``.

.. code-block:: python

    from miditok.utils import filter_dataset

    paths = filter_dataset(
        list(augmented.rglob("*.mid")),
        valid_fn=lambda score, path: len(score.tracks) >= 2,
    )
