"""Run the same two-bar oracle against the 3.x reference and native wheels."""

from symusic import Note, Score, Track

import miditok


def test_remi_reference_ids() -> None:
    """Catch vocabulary changes that a matching encoder and decoder can hide."""
    tokenizer = miditok.REMI(
        miditok.TokenizerConfig(
            pitch_range=(60, 62),
            beat_res={(0, 2): 2},
            num_velocities=2,
            use_pitchdrum_tokens=False,
            use_time_signatures=False,
        )
    )
    score = Score(tpq=480) if hasattr(Score, "read_midi") else Score(480)
    piano = Track()
    piano.notes.append(Note(0, 480, 60, 64))
    piano.notes.append(Note(2160, 240, 62, 120))
    score.tracks.append(piano)

    # Keep the entire vocabulary small enough to check each ID by name.
    vocabulary = [
        "PAD_None",
        "BOS_None",
        "EOS_None",
        "MASK_None",
        "Bar_None",
        "Pitch_60",
        "Pitch_61",
        "Pitch_62",
        "Velocity_63",
        "Velocity_127",
        "Duration_0.1.2",
        "Duration_1.0.2",
        "Duration_1.1.2",
        "Duration_2.0.2",
        *(f"Position_{position}" for position in range(8)),
    ]
    assert tokenizer.vocab == {token: index for index, token in enumerate(vocabulary)}
    expected_ids = [4, 14, 5, 8, 11, 4, 15, 7, 9, 10]
    sequences = tokenizer.encode(score)
    assert isinstance(sequences, list)
    (sequence,) = sequences
    assert sequence.ids == expected_ids
    assert sequence.tokens == [vocabulary[token_id] for token_id in expected_ids]

    decoded = tokenizer.decode([expected_ids])
    assert decoded.tpq == 2
    (track,) = decoded.tracks
    assert list(track.notes) == [Note(0, 2, 60, 63), Note(9, 1, 62, 127)]
