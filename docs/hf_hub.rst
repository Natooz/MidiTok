Hugging Face Hub
================

Save and load locally
---------------------

MidiTok 4 saves the tokenizer type, configuration, vocabulary and any trained
model together in ``tokenizer.json``. Local use requires only MidiTok. The
file format is specific to MidiTok 4. Use MidiTok 3 to open older artifacts.

.. code-block:: python

    from miditok import MusicTokenizer, REMI, TokenizerConfig

    tokenizer = REMI(TokenizerConfig(use_programs=True))
    tokenizer.save_pretrained("my-tokenizer")
    restored = MusicTokenizer.from_pretrained("my-tokenizer")
    assert isinstance(restored, REMI)
    assert restored == tokenizer

You can also pass a file path directly to ``from_pretrained``. To store several
tokenizers in one directory, pass a relative path such as
``filename="piano/remi.json"`` when saving and loading.

``from_pretrained`` always restores the saved tokenizer type. Calling
``TSD.from_pretrained("my-tokenizer")`` in this example returns a REMI tokenizer
and issues a warning. To build a new TSD tokenizer from shared settings,
use ``TSD(params="my-tokenizer/tokenizer.json")``. This works only with
untrained tokenizers because learned IDs depend on the original vocabulary.

Share a tokenizer
-----------------

Install the MidiTok 4 wheel with the ``hub`` extra (for example,
``pip install "path/to/miditok.whl[hub]"``) and sign in to the
`Hugging Face Hub <https://huggingface.co>`_ before publishing.
Use your own repository name in the following example.

.. code-block:: python

    repo_id = "your-account/my-tokenizer"
    commit_url = tokenizer.push_to_hub(repo_id, private=True)
    restored = MusicTokenizer.from_pretrained(repo_id, token=True)
    assert restored == tokenizer

You can save locally and publish in a single call with
``tokenizer.save_pretrained("my-tokenizer", push_to_hub=True, repo_id=repo_id)``.
Only the tokenizer file is uploaded. Other files in the directory stay local.
Pass ``revision`` to select a branch, tag or commit when loading.
Pass ``local_files_only=True`` to use an existing cached download offline.

Python API
----------

.. automethod:: miditok.MusicTokenizer.from_pretrained
    :noindex:

.. automethod:: miditok.MusicTokenizer.save_pretrained
    :noindex:

.. automethod:: miditok.MusicTokenizer.push_to_hub
    :noindex:
