"""
Pytest configuration file.

Doc: https://docs.pytest.org/en/latest/reference/reference.html.
"""

from __future__ import annotations

import os
import re

import pytest


@pytest.fixture
def hf_token() -> str | None:
    """
    Get the Hugging Face token from the environment variable HF_TOKEN_HUB_TESTS.

    If the variable is not set, the test using this fixture will be skipped.
    """
    token = os.environ.get("HF_TOKEN_HUB_TESTS")
    if not token:
        pytest.skip("HF_TOKEN_HUB_TESTS is not set")
    return token


def pytest_collection_modifyitems(items: list[pytest.Item]) -> None:
    """Keep each pending 4.x case visible and fail on unexpected passes."""
    import miditok

    if not hasattr(miditok, "_core"):
        return
    for item in items:
        if not isinstance(item, pytest.Function):
            continue
        name = item.originalname
        if name == "test_saving_loading_tokenizer_config":
            continue  # This test only uses TokenizerConfig.
        params = item.callspec.params if hasattr(item, "callspec") else {}
        tokenizer = params.get("tokenization")
        if "tok_params_set" in params:
            tokenizer = params["tok_params_set"][0]
        if name.startswith("test_beat_"):
            tokenizer = "BEAT"
        elif name == "test_pertok_microtiming_tick_values":
            tokenizer = "PerTok"
        # Match only the absent API, so unrelated errors still fail.
        if tokenizer in {"BEAT", "PerTok", "MMM"}:
            feature = tokenizer
        elif name == "test_augment_dataset":
            feature = "miditok.data_augmentation"
        elif name in {"test_from_pretrained_local", "test_autotokenizer"}:
            feature = "save_pretrained"
        elif name == "test_push_and_load_to_hf_hub":
            feature = "push_to_hub"
        elif name in {"test_dataset_midi", "test_dataset_midi_multiprocessing"}:
            feature = (
                "split_files_for_training"
                if params.get("split_files", True)
                else "pytorch_data"
            )
        elif name == "test_collator":
            feature = "pytorch_data"
        elif name == "test_dataset_json":
            feature = "split_tokens_files_to_subsequences"
        else:
            continue
        error = (
            ModuleNotFoundError if name == "test_augment_dataset" else AttributeError
        )
        item.add_marker(
            pytest.mark.xfail(
                reason=f"{feature} is pending in the 4.x port",
                raises=pytest.RaisesExc(error, match=rf"'{re.escape(feature)}'$"),
                strict=True,
            )
        )
