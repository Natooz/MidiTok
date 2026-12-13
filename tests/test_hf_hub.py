"""Test the integration of the Hugging Face Hub."""

from __future__ import annotations

from time import sleep
from typing import TYPE_CHECKING

import pytest
from huggingface_hub.utils import HfHubHTTPError

import miditok

if TYPE_CHECKING:
    from pathlib import Path

MAX_NUM_TRIES_HF_PUSH = 3
NUM_SECONDS_RETRY = 8

AUTO_TOKENIZER_CASES = [
    # ("class_name", "save_path", "class_name_assert")
    ("REMI", "rem", "REMI"),
    ("REMI", "rem2", "TSD"),
    ("TSD", "tsd", "TSD"),
]


def test_push_and_load_to_hf_hub(hf_token: str) -> None:
    """Round-trip through the test repository when credentials are available."""
    tokenizer = miditok.REMI(
        miditok.TokenizerConfig(num_velocities=62, pitch_range=(12, 44))
    )
    for attempt in range(MAX_NUM_TRIES_HF_PUSH):
        try:
            tokenizer.push_to_hub("Natooz/MidiTok-tests", private=True, token=hf_token)
            break
        except HfHubHTTPError as e:
            if e.response.status_code == 429:  # hourly quota exceeded
                pytest.skip(
                    "Hugging Face hourly quota exceeded, skipping"
                    "`test_push_and_load_to_hf_hub` test."
                )
            if (
                e.response.status_code not in (500, 412)
                or attempt == MAX_NUM_TRIES_HF_PUSH - 1
            ):
                raise
            sleep(NUM_SECONDS_RETRY)

    tokenizer2 = miditok.REMI.from_pretrained("Natooz/MidiTok-tests", token=hf_token)
    assert tokenizer == tokenizer2


def test_from_pretrained_local(tmp_path: Path) -> None:
    # Here using paths to directories
    tokenizer = miditok.TSD()
    tokenizer.save_pretrained(tmp_path)
    tokenizer2 = miditok.TSD.from_pretrained(tmp_path)
    assert tokenizer == tokenizer2


@pytest.mark.parametrize("params_case", AUTO_TOKENIZER_CASES)
def test_autotokenizer(tmp_path: Path, params_case: tuple[str, str, str]) -> None:
    tok_class, save_path, tok_class2 = params_case

    tokenizer = getattr(miditok, tok_class)()
    tokenizer.save_pretrained(tmp_path / save_path)
    tokenizer2 = getattr(miditok, tok_class2)(
        params=tmp_path / save_path / "tokenizer.json"
    )

    assert (tokenizer == tokenizer2) == (tok_class == tok_class2)
