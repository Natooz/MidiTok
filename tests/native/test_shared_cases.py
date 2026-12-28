"""Run the CTest fixtures through the installed Python wheel."""

import json
from pathlib import Path

import pytest
from symusic import Score

import miditok
from tests.tokenizer_parity import restore_score, score_data

ROOT = Path(__file__).parents[1] / "cases"
CASES = json.loads((ROOT / "manifest.json").read_bytes())


def assert_matches(actual: object, expected: object, path: str) -> None:
    """Locate the first differing stream, step or score event in a large fixture."""
    if actual == expected:
        return
    if isinstance(expected, dict) and isinstance(actual, dict):
        assert actual.keys() == expected.keys(), path
        for key, value in expected.items():
            assert_matches(actual[key], value, f"{path}/{key}")
    elif isinstance(expected, list) and isinstance(actual, (list, tuple)):
        for index, (item, value) in enumerate(zip(actual, expected, strict=False)):
            assert_matches(item, value, f"{path}/{index}")
        assert len(actual) == len(expected), path
    else:
        assert actual == expected, path


@pytest.mark.parametrize("name", CASES)
def test_shared_case(name: str, tmp_path: Path) -> None:
    """Check encoding and independent decoding before and after a tokenizer reload."""
    case = CASES[name]
    expected_path = ROOT / "expected" / f"{case.get('expected', name)}.json"
    expected = json.loads(expected_path.read_bytes())
    score = (
        Score.read_midi(ROOT / case["midi"])
        if "midi" in case
        else restore_score(json.loads((ROOT / case["score"]).read_bytes()))
    )
    tokenizer_type = getattr(miditok, case["tokenizer"])
    if "model" in case:
        tokenizer = tokenizer_type(params=ROOT / case["model"])
    else:
        config = (
            json.loads((ROOT / case["config"]).read_bytes()) if "config" in case else {}
        )
        if "beat_res" in config:
            config["beat_res"] = {
                tuple(map(int, key.split("_"))): value
                for key, value in config["beat_res"].items()
            }
        tokenizer = tokenizer_type(
            miditok.TokenizerConfig(**config, **case.get("options", {}))
        )

    saved = tmp_path / "tokenizer.json"
    tokenizer.save(saved)
    if "model" in case:
        # The fixtures contain the previous Hugging Face format. Only its embedded
        # spec changes on save, and the same learned IDs must still work below.
        assert json.loads(saved.read_bytes())["model"]["version"] == "2.0"
    for current in (tokenizer, tokenizer_type(params=saved)):
        vocabs = current.vocab if current.is_multi_voc else [current.vocab]
        assert_matches([list(v) for v in vocabs], expected["vocab"], "vocab")
        for vocab in vocabs:
            assert list(vocab.values()) == list(range(len(vocab)))

        for learned in [False, True] if "model" in case else [False]:
            ids = case["learned_ids"] if learned else expected["ids"]
            streams = current.encode(score, encode_ids=learned)
            arrays = current.encode_ids(score, apply_model=learned)
            if current.one_token_stream:
                streams, arrays = [streams], [arrays]
            assert_matches([s.ids for s in streams], ids, "encode")
            assert_matches(
                [a if isinstance(a, list) else a.tolist() for a in arrays],
                ids,
                "encode_ids",
            )
            for stream in streams:
                assert stream.are_ids_encoded == learned
                assert current.tokens_errors(stream) == 0

            # Decode reference IDs so encoder and decoder errors cannot cancel out.
            reference = [
                miditok.TokSequence(ids=row, are_ids_encoded=learned) for row in ids
            ]
            decoded = current.decode(
                reference[0] if current.one_token_stream else reference
            )
            assert_matches(score_data(decoded), expected["decoded"], "decoded")

        for sample in case.get("invalid", []):
            stream = miditok.TokSequence(ids=sample["ids"])
            rate = sample["errors"] / len(sample["ids"])
            assert current.tokens_errors(stream) == rate, sample["case"]
            if sample["notes"] is None:
                with pytest.raises(ValueError, match="width"):
                    current.decode(stream)
                continue
            decoded = current.decode(stream)
            notes = [
                [note.pitch, note.time, note.duration]
                for track in decoded.tracks
                for note in track.notes
            ]
            assert notes == sample["notes"], sample["case"]
