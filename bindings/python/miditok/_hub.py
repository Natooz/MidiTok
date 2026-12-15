"""Python Hub operations for the native tokenizers. Local use needs no Hub client."""

from __future__ import annotations

import json
import warnings
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING

from . import _core
from ._core import MusicTokenizer
from .constants import DEFAULT_TOKENIZER_FILE_NAME

if TYPE_CHECKING:
    from typing import Protocol

    from .classes import TokenizerConfig

    class _TokenizerConstructor(Protocol):
        """A built-in tokenizer class that can load a saved artifact."""

        __name__: str

        def __call__(self, *, params: Path) -> MusicTokenizer: ...


# Only dispatch to concrete tokenizer classes exported by the native module.
_TOKENIZERS = {
    name: cls
    for name, cls in vars(_core).items()
    if isinstance(cls, type)
    and cls is not MusicTokenizer
    and issubclass(cls, MusicTokenizer)
}


def _saved_type(path: Path) -> tuple[_TokenizerConstructor, bool]:
    """Identify a built-in tokenizer and whether it has a learned model."""
    with path.open(encoding="utf-8") as file:
        data = json.load(file)
    name = data.get("type") if isinstance(data, dict) else None
    if not isinstance(name, str) or name not in _TOKENIZERS:
        msg = f"Unsupported MidiTok tokenizer type in {path}"
        raise ValueError(msg)
    return _TOKENIZERS[name], data.get("model") is not None


def _other_config(cls: type[MusicTokenizer], path: Path) -> TokenizerConfig | None:
    """Reuse shared settings only after the saved class validates its own artifact."""
    if path.is_dir():
        path /= DEFAULT_TOKENIZER_FILE_NAME
    if not path.is_file():
        return None
    saved, trained = _saved_type(path)
    if saved is cls or trained:
        return None
    return saved(params=path).config


def _check_filename(filename: str) -> None:
    """Keep the tokenizer file relative to its local or Hub directory."""
    path = Path(filename)
    if not path.name or path.anchor or ".." in path.parts:
        msg = "filename must be a relative file path inside the tokenizer directory"
        raise ValueError(msg)


def save_pretrained(
    self: MusicTokenizer,
    save_directory: str | Path,
    *,
    repo_id: str | None = None,
    push_to_hub: bool = False,
    filename: str = DEFAULT_TOKENIZER_FILE_NAME,
    **push_to_hub_kwargs,
) -> str | None:
    """
    Save the tokenizer, vocabulary and trained model together in a directory.

    :param filename: relative path inside the directory, defaulting to tokenizer.json.
    :param repo_id: destination repository, defaulting to the directory name.
    :param push_to_hub: also publish the tokenizer with the supplied Hub options.
    :return: the commit URL when publishing, otherwise None.
    """
    directory = Path(save_directory)
    _check_filename(filename)
    self.save(directory / filename)
    if push_to_hub:
        return self.push_to_hub(
            repo_id or directory.name, filename=filename, **push_to_hub_kwargs
        )
    return None


def from_pretrained(
    cls: type[MusicTokenizer],
    pretrained_model_name_or_path: str | Path,
    *,
    filename: str = DEFAULT_TOKENIZER_FILE_NAME,
    force_download: bool = False,
    token: str | bool | None = None,
    cache_dir: str | Path | None = None,
    local_files_only: bool = False,
    revision: str | None = None,
    **download_kwargs,
) -> MusicTokenizer:
    """
    Restore the saved tokenizer type from a local file, directory or Hub repository.

    :param filename: relative tokenizer file in the directory or repository.
    :param revision: optional Hub branch, tag or commit.
    :param local_files_only: use only local files and cached downloads.
    :param token: Hub authentication token or True to use stored credentials.
    :raises ValueError: if the file does not describe a supported MidiTok tokenizer.
    """
    _check_filename(filename)
    path = Path(pretrained_model_name_or_path)
    if path.is_dir():
        path /= filename
    elif (
        isinstance(pretrained_model_name_or_path, str)
        and not path.is_absolute()
        and not path.is_file()
    ):
        from huggingface_hub import hf_hub_download

        path = Path(
            hf_hub_download(
                repo_id=pretrained_model_name_or_path,
                filename=filename,
                revision=revision,
                force_download=force_download,
                cache_dir=cache_dir,
                local_files_only=local_files_only,
                token=token,
                library_name="miditok",
                library_version=version("miditok"),
                **download_kwargs,
            )
        )

    tokenizer, _ = _saved_type(path)
    if cls not in (MusicTokenizer, tokenizer):
        warnings.warn(
            f"{cls.__name__}.from_pretrained is returning the saved "
            f"{tokenizer.__name__} tokenizer.",
            stacklevel=2,
        )
    return tokenizer(params=path)


def push_to_hub(
    self: MusicTokenizer,
    repo_id: str,
    *,
    filename: str = DEFAULT_TOKENIZER_FILE_NAME,
    private: bool | None = None,
    token: str | None = None,
    branch: str | None = None,
    commit_message: str = "Upload MidiTok tokenizer",
    create_pr: bool | None = None,
    **upload_kwargs,
) -> str:
    """
    Upload only this tokenizer to a Hugging Face model repository.

    :param repo_id: repository name or owner/name.
    :param private: visibility when creating a new repository.
    :param token: authentication token, defaulting to the Hub client's credentials.
    :param branch: branch to update. Set create_pr to propose the change instead.
    :return: the commit URL.
    """
    from huggingface_hub import HfApi

    # As in MidiTok 3, the config is embedded and no model card is generated.
    upload_kwargs.pop("config", None)
    upload_kwargs.pop("model_card_kwargs", None)
    api = HfApi(token=token)
    with TemporaryDirectory() as directory:
        self.save_pretrained(directory, filename=filename)
        repo = api.create_repo(repo_id=repo_id, private=private, exist_ok=True)
        return str(
            api.upload_folder(
                repo_id=repo.repo_id,
                repo_type="model",
                folder_path=directory,
                commit_message=commit_message,
                revision=branch,
                create_pr=create_pr,
                **upload_kwargs,
            )
        )
