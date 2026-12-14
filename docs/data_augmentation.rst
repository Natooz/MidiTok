Data augmentation
=================

Use ``augment_score`` to transpose a score, adjust note velocities or change
note durations before tokenization. For example, at 480 ticks per quarter,
the following call transposes pitched tracks up two semitones and shortens
their notes by 120 ticks, down to a minimum of 15 ticks. All tracks, including
drums, gain five velocity units up to a maximum of 127.

.. code-block:: python

    from miditok.data_augmentation import augment_score
    from symusic import Score

    score = Score.read_midi("song.mid")
    shifted = augment_score(score, pitch_offset=2, velocity_offset=5, duration_offset=-0.25)

The original score stays unchanged unless you pass ``augment_copy=False``.
Set ``duration_in_ticks=True`` to specify both the offset and minimum in ticks.

Use ``augment_score_multiple_offsets`` for several variants or ``augment_dataset``
for a directory. Both skip transpositions that take any instrument outside
its recommended range. Set ``restrict_on_program_tessitura=False`` to allow
the full MIDI pitch range from 0 to 127. By default, each shift produces a
separate variant. Set ``all_offset_combinations=True`` to also combine shifts.

.. py:module:: miditok.data_augmentation

.. autofunction:: augment_dataset

.. autofunction:: augment_score

.. autofunction:: augment_score_multiple_offsets
