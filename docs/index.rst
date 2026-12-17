Welcome to MidiTok's documentation!
=========================================

.. image:: /assets/miditok_logo_stroke.png
  :width: 600
  :alt:

MidiTok converts symbolic music into token sequences for machine learning.
Its ten :ref:`tokenizations` share a C++20 core and Python bindings.
Start with :doc:`examples` for Python, :doc:`cpp` for standalone C++,
or :doc:`migration` for an existing MidiTok 3 project.

Install the Python alpha
------------------------

Use Python 3.11 or newer in a fresh environment. To build the wheel from
the MidiTok 4 checkout, install a C++20 compiler, CMake, Doxygen and
stable Rust with Cargo. Run these commands from the repository root
to use the pinned Symusic 0.7 revision for both libraries.

.. code-block:: bash

    git submodule update --init --recursive
    python -m pip install ./3rdparty/symusic .

The wheel includes BPE, Unigram and WordPiece training. Use
``".[pytorch,hub]"`` in place of ``.`` to include the Python integrations.
For ABC files, also install the matching converter package with
``python -m pip install ./3rdparty/symusic/packages/symusic-abc``.

Citation
==================

If you use MidiTok for your research, a citation in your manuscript would be gladly appreciated. ❤️

You can also find in this documentation BibTeX :ref:`citations` of related research works.

..  code-block:: bib

    @inproceedings{miditok2021,
        title={{MidiTok}: A Python package for {MIDI} file tokenization},
        author={Fradet, Nathan and Briot, Jean-Pierre and Chhel, Fabien and El Fallah Seghrouchni, Amal and Gutowski, Nicolas},
        booktitle={Extended Abstracts for the Late-Breaking Demo Session of the 22nd International Society for Music Information Retrieval Conference},
        year={2021},
        url={https://archives.ismir.net/ismir2021/latebreaking/000005.pdf},
    }

Contents
==================

.. toctree::
   :maxdepth: 2
   :caption: Bases of Music and AI

   music_formats
   midi
   sequential_models

.. toctree::
   :maxdepth: 2
   :caption: MidiTok

   examples
   cpp
   migration
   tokenizing_music_with_miditok
   configuration
   tokenizations
   attribute_controls
   train
   hf_hub
   pytorch_data
   data_augmentation
   utils

.. toctree::
   :maxdepth: 2
   :caption: Others

   citations

.. toctree::
   :hidden:
   :caption: Project Links

   GitHub <https://github.com/Natooz/MidiTok>
   PyPi <https://pypi.org/project/miditok/>
