Python quickstart
=================

Encode and decode a score
-------------------------

Run the first five blocks in order. This example creates two bars of
music in memory. To use your own MIDI file, pass its path to ``encode``
or ``encode_ids`` in place of ``score``.

.. testcode::

    from miditok import REMI, Event, TokenizerConfig
    from symusic import Note, Score, Track

    notes = [Note(i * 480, 480, pitch, 80) for i, pitch in enumerate([60, 64, 67, 64] * 2)]
    score = Score(tpq=480, tracks=[Track(notes=notes)])
    config = TokenizerConfig(use_programs=True)
    tokenizer = REMI(config)
    sequence = tokenizer.encode(score)
    restored = tokenizer.decode(sequence)
    assert len(restored.tracks[0].notes) == 8

``use_programs=True`` puts the instruments in a single stream with this
configuration. Decoding reconstructs the music at the tokenizer's time
and velocity resolutions. To save it, call ``restored.write_midi("out.mid")``.

Get only the IDs
----------------

Use :meth:`miditok.MusicTokenizer.encode_ids` for model inputs. This skips
building token strings and Python events. Flat streams become one-dimensional
NumPy arrays of unsigned 32-bit IDs. CPWord and Octuple use matrices.
MuMIDI returns lists of variable-length rows.

.. testcode::

    ids = tokenizer.encode_ids(score)
    assert ids.dtype.name == "uint32"
    assert ids.tolist() == sequence.ids

    per_track = REMI()
    tracks = per_track.encode_ids(score)
    assert len(tracks) == 1
    assert tracks[0].tolist() == per_track.encode(score)[0].ids

Inspect events on demand
------------------------

``encode`` gives you labels and IDs immediately. Accessing ``events`` for
the first time creates a list of editable Python events. Later reads
return that same list. Changing an event does not update the IDs or labels.

.. testcode::

    events = sequence.events
    first_pitch = next(event for event in events if event.type_ == "Pitch")
    assert str(first_pitch) == "Pitch_60"
    assert first_pitch.time == 0
    first_pitch.desc = "Opening note"
    assert sequence.events is events

Train and reuse a tokenizer
----------------------------

Use a flat tokenizer and choose a vocabulary size above its base size.
This small example trains on a temporary MIDI file. For a real corpus,
pass an iterable of training paths. See :doc:`train` for trainer options.

.. testcode::

    from pathlib import Path
    from tempfile import TemporaryDirectory

    with TemporaryDirectory() as directory:
        midi = Path(directory) / "example.mid"
        score.write_midi(midi)
        tokenizer.train(len(tokenizer) + 8, "BPE", files_paths=[midi])
        path = Path(directory) / "tokenizer.json"
        tokenizer.save(path)
        trained = REMI(params=path)

    encoded = trained.encode(score)
    assert encoded.are_ids_encoded
    assert trained.encode_ids(score).tolist() == encoded.ids
    trained.decode_token_ids(encoded)
    assert encoded.ids == trained.encode_ids(score, apply_model=False).tolist()

With a trained tokenizer, ``encode(score, encode_ids=False)`` returns the
full sequence with base IDs. ``encode_ids(score, apply_model=False)``
returns only the base IDs. Keep the saved tokenizer with your model weights.

.. _custom-remi:

Add a phrase marker
-------------------

Subclass a built-in tokenizer to change one stage of encoding. Register
the new label when creating the vocabulary, then insert an event with
that type and value after REMI has computed the timing tokens.

.. testcode::

    class PhraseREMI(REMI):
        """Mark the beginning of each stream."""

        def _create_base_vocabulary(self) -> list[str]:
            return [*super()._create_base_vocabulary(), "Phrase_Start"]

        def _add_time_events(self, events: list[Event], tpq: int) -> list[Event]:
            timed = super()._add_time_events(events, tpq)
            return [Event("Phrase", "Start", time=0), *timed]

    custom = PhraseREMI(config)
    marked = custom.encode(score)
    assert marked.tokens[0] == "Phrase_Start"
    assert custom.encode_ids(score)[0] == custom["Phrase_Start"]

The hook runs once per stream. Keep the subclass code with your project.
Saving a tokenizer records its vocabulary and settings, excluding Python code.

Prepare a dataset before training
-------------------------------------------

Replace the dataset path with your MIDI directory. Split whole files first
so chunks from the same score stay together. This example reserves 15% each
for validation and testing, then augments the training split.

..  code-block:: python

    from pathlib import Path
    from random import shuffle

    from miditok import REMI
    from miditok.data_augmentation import augment_dataset
    from miditok.utils import split_files_for_training

    # Split the dataset into train/valid/test subsets, with 15% of the data for each of the two latter
    midi_paths = list(Path("path", "to", "dataset").glob("**/*.mid"))
    tokenizer = REMI()
    total_num_files = len(midi_paths)
    num_files_valid = round(total_num_files * 0.15)
    num_files_test = round(total_num_files * 0.15)
    shuffle(midi_paths)
    midi_paths_valid = midi_paths[:num_files_valid]
    midi_paths_test = midi_paths[num_files_valid:num_files_valid + num_files_test]
    midi_paths_train = midi_paths[num_files_valid + num_files_test:]

    # Split each subset independently and augment only the training subset.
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

        if subset_name != "train":
            continue
        augment_dataset(
            subset_chunks_dir,
            pitch_offsets=[-12, 12],
            velocity_offsets=[-4, 4],
            duration_offsets=[-0.5, 0.5],
        )

See :doc:`pytorch_data` to build a dataset and a collator for a training loop.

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
