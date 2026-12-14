Score utilities
===============

Detect chords
-------------

Use the score's beat sections so the onset tolerance follows time signature
changes. Sort notes by start tick and pitch first. The first note determines
the root, and the first matching interval pattern determines the quality.

.. testcode::

    from symusic import Note, Score, Track
    from miditok.constants import CHORD_MAPS
    from miditok.utils import detect_chords, get_score_ticks_per_beat

    track = Track(notes=[Note(0, 480, pitch, 80) for pitch in (60, 64, 67)])
    score = Score(tpq=480, tracks=[track])
    chords = detect_chords(track.notes, get_score_ticks_per_beat(score), CHORD_MAPS)
    assert str(chords[0]) == "Chord_C:maj"
    assert chords[0].desc == "(0, 4, 7)"

The default onset tolerance is a quarter of a beat. Notes lasting half a beat
or less require simultaneous starts when they form the root. Omit
``program`` to leave the chord event's program unset.

MidiTok 4 checks both limits of ``unknown_chords_num_notes_range``. For example,
``(3, 5)`` includes unmatched triads and four-note chords. MidiTok 3 treated
any supplied range as enabling all unknown sizes. Interval descriptions now
use plain integers across NumPy versions.

.. py:module:: miditok.utils

Timing and score analysis
-------------------------

.. autofunction:: compute_ticks_per_bar
.. autofunction:: compute_ticks_per_beat
.. autofunction:: get_score_ticks_per_beat
.. autofunction:: get_bars_ticks
.. autofunction:: get_beats_ticks
.. autofunction:: get_num_notes_per_bar
.. autofunction:: get_score_programs
.. autofunction:: detect_chords
.. autofunction:: is_track_empty
.. autofunction:: num_bar_pos

Editing and conversion
----------------------

.. autofunction:: fix_offsets_overlapping_notes
.. autofunction:: remove_duplicated_notes
.. autofunction:: merge_tracks
.. autofunction:: merge_same_program_tracks
.. autofunction:: merge_tracks_per_class
.. autofunction:: merge_scores
.. autofunction:: concat_scores
.. autofunction:: miditoolkit_to_symusic
.. autofunction:: convert_ids_tensors_to_list

Splitting and filtering
-----------------------

.. autofunction:: filter_dataset
.. autofunction:: get_average_num_tokens_per_note
.. autofunction:: split_files_for_training
.. autofunction:: split_score_per_beats
.. autofunction:: split_score_per_note_density
.. autofunction:: split_score_per_ticks
.. autofunction:: split_score_per_tracks
.. autofunction:: split_seq_in_subsequences
.. autofunction:: split_tokens_files_to_subsequences
