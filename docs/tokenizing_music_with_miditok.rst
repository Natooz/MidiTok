Bases of MidiTok
================

MidiTok's workflow
------------------

:class:`miditok.MusicTokenizer` provides the shared interface for the
:doc:`tokenizations`. Start with the :doc:`Python quickstart <examples>`
to try the interface on a small in-memory score.

1. Preprocess a copy of the score. The configuration controls the time grid,
   pitch range, quantization and merging of instruments.
2. Collect global events such as tempo and meter changes and track events
   such as notes and pedals.
3. Insert timing information using the selected tokenization and look up
   base IDs in its vocabulary.
4. If trained, apply the learned model unless base IDs were requested.

Vocabulary
----------

The read-only mapping ``tokenizer.vocab`` maps labels to base IDs.
For a flat tokenizer, ``tokenizer["Pitch_60"]`` looks up an ID and
``tokenizer[id_]`` returns the corresponding label. For a compound
tokenizer, use ``tokenizer[field, label]`` or ``tokenizer[field, id_]``.
Use :meth:`miditok.MusicTokenizer.add_to_vocab` to append a new token.

``len(tokenizer)`` gives the active vocabulary size, summed over fields for
compound tokenizers. The ``tokenizer.len`` property gives separate field sizes
for these tokenizers. After :ref:`Training a tokenizer`, ``vocab_model``
contains the learned vocabulary and ``vocab`` still contains base IDs.

Tokens & TokSequence input / output format
-------------------------------------------

``tokenizer.io_format`` lists the axes. **I** denotes instruments, **T**
time steps and **C** compound fields. When ``one_token_stream`` is true,
``encode`` returns one sequence. Otherwise it returns a list of sequences,
even for a single track. Calling the tokenizer on a score or path invokes
``encode``. Calling it on a sequence invokes ``decode``.

.. list-table::
    :header-rows: 1

    * - Axes
      - Example
      - Python ``encode_ids`` result
    * - T
      - REMI with combined programs
      - One vector
    * - I, T
      - Default REMI
      - A list of vectors
    * - T, C
      - Octuple with combined programs
      - One matrix
    * - I, T, C
      - CPWord with separate tracks
      - A list of matrices

MuMIDI has variable-width rows and returns nested lists. For MMM,
``concatenate_track_sequences=False`` returns separate track sequences.
For trained models, pass the full sequence to ``decode`` to preserve the
explicit ``are_ids_encoded`` flag.

Save / Load a tokenizer
-----------------------

Use ``tokenizer.save("tokenizer.json")`` followed by
``REMI(params="tokenizer.json")`` for a REMI tokenizer. Substitute the
matching class for other tokenizations. See :doc:`migration` for the
difference between a configuration, a saved tokenizer and saved IDs.

TokSequence
-----------

.. autoclass:: miditok.TokSequence
    :members:

.. autoclass:: miditok.Event

The MusicTokenizer class
------------------------

.. autoclass:: miditok.MusicTokenizer
    :members:
