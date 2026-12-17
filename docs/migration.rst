Migrating from MidiTok 3 to 4
=============================

Keep a working 3.x environment and a copy of the original music, tokenizer,
token files and model checkpoints. **Rebuild the artifacts together in 4.x.**
A token ID only has meaning with the vocabulary and model that produced it.

Move to Symusic 0.7
-------------------

Follow the :doc:`installation instructions <index>` in a fresh Python 3.11+
environment. The 4.x wheel requires Symusic 0.7 or newer. For a 3.x
reference, install ``miditok==3.1.1``, ``symusic==0.6.0`` and
``tokenizers==0.23.3`` in a separate environment.

Use tick-based scores. Replace ``Score(path)`` and ``score.dump_midi(path)``
with ``Score.read_midi(path)`` and ``score.write_midi(path)``. You can also
pass the MIDI path directly to the tokenizer. ABC conversion requires the
Symusic ABC tools. The PyTorch datasets and Hub adapters remain optional
Python integrations.

Update Python calls
-------------------

* Continue using public imports such as ``from miditok import REMI, TokenizerConfig``.
  Pass shared settings and tokenizer options to ``TokenizerConfig``.
  Construct a new tokenizer to change its settings.
* ``encode`` still returns a :class:`miditok.TokSequence` or a list of them.
  Its ``ids`` are Python lists. Native sequences create their editable
  ``events`` list when first accessed. Use :meth:`miditok.MusicTokenizer.encode_ids`
  for direct NumPy output or variable-width MuMIDI rows.
* Replace assignments to ``tokenizer.vocab`` with ``tokenizer.add_to_vocab("Phrase_Start")``.
  For a compound tokenizer, supply ``vocab_idx``. Base mappings are read-only
  and existing IDs cannot be reassigned.
* Pass a model name such as ``"BPE"`` and :ref:`Trainer options` to ``train``.
  The native wheel includes the Rust engine. Use ``is_trained`` and
  ``vocab_model`` to inspect its state.
* Remove token transition graph overrides. Use ``tokens_errors`` to check
  timing, note and compound-row errors. Scores can differ from 3.x.
  See :ref:`custom-remi` for a supported subclass hook.

Regenerate stored data
----------------------

There is no supported 3.x artifact import. Use a new directory to keep the
following three kinds of JSON separate.

.. list-table::
    :header-rows: 1
    :widths: 20 80

    * - Artifact
      - Migration
    * - Configuration
      - Recreate the settings from the original Python arguments. Review
        tokenizer-specific options and write a fresh configuration with
        ``config.save_to_json(path)``. A config alone contains no learned model.
    * - Tokenizer
      - Reapply custom vocabulary additions and retrain on the training split
        if needed. Use ``tokenizer.save(path)`` and ``REMI(params=path)`` for REMI.
        The versioned file records the tokenizer type, options, vocabulary
        and optional model.
    * - Token sequences
      - Re-encode the original music with that tokenizer and use ``save_tokens``
        or ``tokenize_dataset``. The new format records streams and their
        learned-ID flags. Use ``load_tokens`` with the matching tokenizer.

The following example writes and reads all three artifacts using a new,
untrained REMI tokenizer.

.. testcode::

    from pathlib import Path
    from tempfile import TemporaryDirectory

    from miditok import REMI, TokenizerConfig
    from symusic import Note, Score, Track

    score = Score(tpq=480, tracks=[Track(notes=[Note(0, 480, 60, 80)])])
    with TemporaryDirectory() as directory:
        root = Path(directory)
        config = TokenizerConfig(use_programs=True)
        config.save_to_json(root / "config.json")
        tokenizer = REMI(TokenizerConfig.load_from_json(root / "config.json"))
        tokenizer.save(root / "tokenizer.json")
        tokenizer.save_tokens(tokenizer.encode(score), root / "tokens.json")

        restored = REMI(params=root / "tokenizer.json")
        sequence = restored.load_tokens(root / "tokens.json")
        assert sequence.ids == tokenizer.encode(score).ids

If only 3.x token files remain, use the matching 3.x tokenizer to decode
them to MIDI first. Quantization and discarded events cannot be undone.
Compare representative decoded scores and validate ID mappings before
reusing any model weights. Keep the 3.x pipeline for checkpoints that
depend on the original IDs.
