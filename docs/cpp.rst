Standalone C++ quickstart
=========================

Build and install MidiTok
-------------------------

Start in the root of a MidiTok 4 checkout with CMake 3.21 or newer
and a C++20 compiler. The base build handles MIDI files and needs
neither Python nor Rust. CMake looks for an installed Symusic 0.7 or
newer and otherwise uses the checked-out dependency.

.. code-block:: bash

    git submodule update --init --recursive
    cmake -S . -B build/native -DCMAKE_BUILD_TYPE=Release
    cmake --build build/native --config Release --parallel
    cmake --install build/native --config Release --prefix build/prefix

Encode and decode MIDI
----------------------

Create an ``example`` directory at the repository root. Save this as
``example/CMakeLists.txt``. The exported target provides the headers,
C++ standard and link dependencies.

.. code-block:: cmake

    cmake_minimum_required(VERSION 3.21)
    project(example LANGUAGES CXX)
    find_package(miditok CONFIG REQUIRED)
    add_executable(roundtrip main.cpp)
    target_link_libraries(roundtrip PRIVATE miditok::miditok)

Save the following as ``example/main.cpp``. The first argument names the
input MIDI file. The program writes a quantized copy to ``decoded.mid``.

.. code-block:: cpp

    #include <filesystem>
    #include <iostream>
    #include <vector>
    #include <miditok/miditok.h>

    int main(int argc, char** argv) {
        if (argc != 2) return 1;
        const std::filesystem::path input = argv[1];
        miditok::TokenizerConfig config;
        config.use_programs = true;
        config.one_token_stream_for_programs = true;
        miditok::REMI tokenizer(config);

        const auto streams = tokenizer.encode_ids(input);
        for (const auto& stream : streams)
            std::cout << stream.ids.size() << " IDs\n";
        const auto score = tokenizer.decode(streams);
        score.write_midi("decoded.mid");
    }

From the repository root, build and run the example on a test fixture.
With a multi-configuration generator the executable is under ``Release/``.

.. code-block:: bash

    cmake -S example -B build/example -DCMAKE_BUILD_TYPE=Release -DCMAKE_PREFIX_PATH="$PWD/build/prefix"
    cmake --build build/example --config Release
    ./build/example/roundtrip tests/MIDIs_one_track/POP909_008.mid

Both ``encode_ids`` and ``encode`` return a vector of sequences. With this
configuration the instruments share one stream. With default REMI settings
each track produces its own stream. Pass a ``miditok::Score`` instead of a
path for in-memory input. Use ``encode`` when you also need token labels,
events and timing metadata. For compound tokenizers use ``stream.row(i)``
to read the fields of step ``i``.

Train a model
-------------

Install stable Rust with Cargo and add ``-DMIDITOK_WITH_MODELS=ON`` to
the first MidiTok configure command. Rebuild, reinstall and reconfigure
the example. CMake links the model library through ``miditok::miditok``.

Insert this block before the call to ``encode_ids``. For a larger corpus,
add paths to ``files``. BPE, Unigram and WordPiece require a flat vocabulary.

.. code-block:: cpp

    const std::vector<std::filesystem::path> files{input};
    tokenizer.train(2048, "BPE", files);
    tokenizer.save("tokenizer.json");
    const auto saved = miditok::REMI::load("tokenizer.json");
    const auto base = saved.encode_ids(input, false);

The trained tokenizer applies its model by default. Keep the sequences
intact when decoding so MidiTok can distinguish learned IDs from base IDs.

Read and write ABC
------------------

The ABC adapter can be enabled independently. Install the libuv development
package, add ``-DMIDITOK_WITH_ABC=ON`` to the MidiTok configure command
and repeat the build, install and example configuration steps. Build the
Symusic companion executables separately.

.. code-block:: bash

    cmake -S 3rdparty/symusic/packages/symusic-abc -B build/abc -DCMAKE_BUILD_TYPE=Release
    cmake --build build/abc --config Release
    cmake --install build/abc --config Release --prefix build/abc-tools
    export MIDITOK_ABC_BIN="$PWD/build/abc-tools/bin"

Append these lines inside ``main`` after writing the MIDI file.

.. code-block:: cpp

    miditok::abc::write(score, "decoded.abc");
    const auto converted = miditok::abc::read("decoded.abc");
    const auto abc_streams = tokenizer.encode_ids(converted);

Path-based encoding also accepts a self-contained ``.abc`` file directly.
At runtime MidiTok looks in ``MIDITOK_ABC_BIN`` or, if unset, on ``PATH``
for the Symusic versions of ``abc2midi`` and ``midi2abc``. The converters
run as separate processes and require a host that can launch them.
