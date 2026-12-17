"""Python input conversions for the native tokenizer."""

from __future__ import annotations

import numpy as np


def convert_ids_tensors_to_list(
    ids: object,
) -> list[int] | list[list[int]] | list[list[list[int]]]:
    """Convert integer-valued tensors or arrays to nested Python token IDs."""
    if callable(detach := getattr(ids, "detach", None)):
        ids = detach().cpu().numpy()
    return np.asarray(ids, dtype=np.int64).tolist()
