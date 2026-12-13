"""Check the installed Hub API without publishing or downloading anything."""

import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

import miditok
from miditok import REMI, TSD, MusicTokenizer, TokenizerConfig


@pytest.mark.parametrize(
    "name",
    [
        "REMI",
        "TSD",
        "MIDILike",
        "Structured",
        "CPWord",
        "Octuple",
        "MuMIDI",
        "BEAT",
        "MMM",
        "PerTok",
    ],
)
def test_local_dispatch(tmp_path: Path, name: str) -> None:
    """The artifact determines the class, including options and added tokens."""
    cls = getattr(miditok, name)
    tokenizer = cls(
        TokenizerConfig(use_programs=True, base_tokenizer="TSD", ticks_per_quarter=120)
    )
    tokenizer.add_to_vocab("Phrase_Special")
    filename = "models/custom.json"
    with patch.dict("sys.modules", {"huggingface_hub": None}):
        assert tokenizer.save_pretrained(tmp_path, filename=filename) is None
        restored = MusicTokenizer.from_pretrained(tmp_path, filename=filename)
        assert MusicTokenizer.from_pretrained(tmp_path / filename) == tokenizer
    assert type(restored) is cls
    assert restored == tokenizer
    assert restored.vocab == tokenizer.vocab


def test_cross_type_loading(tmp_path: Path) -> None:
    """Only untrained settings can be reused with a different tokenization."""
    tokenizer = REMI(TokenizerConfig(num_velocities=17, use_programs=True))
    tokenizer.save_pretrained(tmp_path)
    assert TSD(params=tmp_path).config.num_velocities == 17

    midi = Path(__file__).parents[1] / "MIDIs_one_track" / "POP909_008.mid"
    tokenizer.train(len(tokenizer) + 16, "BPE", files_paths=[midi])
    tokenizer.save_pretrained(tmp_path)
    with pytest.raises(ValueError, match="Unsupported"):
        TSD(params=tmp_path)
    with pytest.warns(UserWarning, match="REMI"):
        restored = TSD.from_pretrained(tmp_path)
    assert isinstance(restored, REMI)
    assert restored.is_trained
    np.testing.assert_array_equal(restored.encode_ids(midi), tokenizer.encode_ids(midi))


def test_invalid_artifact(tmp_path: Path) -> None:
    """Invalid local files must fail locally and cannot select arbitrary classes."""
    with pytest.raises(FileNotFoundError):
        MusicTokenizer.from_pretrained(tmp_path)
    with pytest.raises(ValueError, match="relative"):
        REMI().save_pretrained(tmp_path, filename="../outside.json")

    REMI().save_pretrained(tmp_path)
    path = tmp_path / "tokenizer.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    for override in ({"type": "MusicTokenizer"}, {"version": -1}):
        path.write_text(json.dumps(data | override), encoding="utf-8")
        with pytest.raises(ValueError, match="Unsupported"):
            MusicTokenizer.from_pretrained(path)


def test_hub_round_trip(tmp_path: Path) -> None:
    """Check repository options and the exact upload contents with a fake Hub."""
    directory = tmp_path / "example"
    directory.mkdir()
    (directory / "unrelated.txt").touch()
    filename = "models/tsd.json"
    cache = tmp_path / "cache.json"
    tokenizer = TSD()

    def upload(*, folder_path: str, **_kwargs) -> str:
        """Capture the uploaded artifact before the temporary directory goes away."""
        files = [path for path in Path(folder_path).rglob("*") if path.is_file()]
        assert files == [Path(folder_path) / filename]
        cache.write_bytes(files[0].read_bytes())
        return "commit-url"

    with patch("huggingface_hub.HfApi", autospec=True) as client:
        api = client.return_value
        api.create_repo.return_value.repo_id = "owner/example"
        api.upload_folder.side_effect = upload
        url = tokenizer.save_pretrained(
            directory,
            push_to_hub=True,
            filename=filename,
            branch="dev",
            private=True,
            token=tmp_path.name,
        )
        assert url == "commit-url"
        client.assert_called_once_with(token=tmp_path.name)
        api.create_repo.assert_called_once_with(
            repo_id="example", private=True, exist_ok=True
        )
        args = api.upload_folder.call_args.kwargs
        assert args["repo_id"] == "owner/example"
        assert args["revision"] == "dev"
        assert cache.read_bytes() == (directory / filename).read_bytes()

    with patch("huggingface_hub.hf_hub_download", autospec=True) as download:
        download.return_value = str(cache)
        restored = MusicTokenizer.from_pretrained(
            "owner/example",
            revision="dev",
            filename=filename,
            cache_dir=tmp_path,
            local_files_only=True,
            token=True,
        )
        args = download.call_args.kwargs
        assert args["repo_id"] == "owner/example"
        assert args["filename"] == filename
        assert args["revision"] == "dev"
        assert args["cache_dir"] == tmp_path
        assert args["local_files_only"]
        assert args["token"]
    assert restored == tokenizer
