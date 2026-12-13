find_package(Python 3.10 REQUIRED COMPONENTS Interpreter Development.Module)
find_package(nanobind CONFIG REQUIRED)
find_package(Doxygen REQUIRED)

set(header "${PROJECT_SOURCE_DIR}/include/miditok/miditok.h")
set(DOXYGEN_GENERATE_XML YES)
set(DOXYGEN_GENERATE_HTML NO)
set(DOXYGEN_XML_PROGRAMLISTING NO)
set(DOXYGEN_QUIET YES)
set(DOXYGEN_WARN_IF_UNDOCUMENTED NO)
doxygen_add_docs(miditok_docs "${header}" USE_STAMP_FILE)
add_custom_command(OUTPUT docstrings.h
    COMMAND Python::Interpreter "${CMAKE_CURRENT_SOURCE_DIR}/docstrings.py"
    DEPENDS miditok_docs "${header}" docstrings.py
    VERBATIM
)
nanobind_add_module(_core NB_DOMAIN miditok bindings.cpp docstrings.h)
target_include_directories(_core PRIVATE "${CMAKE_CURRENT_BINARY_DIR}" "${PROJECT_SOURCE_DIR}/src")
target_link_libraries(_core PRIVATE miditok::miditok)
install(TARGETS _core LIBRARY DESTINATION miditok)
# Give stubgen a regular package so a previous installation cannot shadow this build.
install(FILES miditok/midi_tokenizer.py miditok/utils.py miditok/__init__.py miditok/attribute_controls.py
    miditok/data_augmentation.py miditok/_hub.py
    "${PROJECT_SOURCE_DIR}/src/miditok/tokenizer_training_iterator.py" "${PROJECT_SOURCE_DIR}/src/miditok/sequence.py"
    "${PROJECT_SOURCE_DIR}/src/miditok/classes.py" "${PROJECT_SOURCE_DIR}/src/miditok/constants.py"
    DESTINATION miditok)
install(DIRECTORY "${PROJECT_SOURCE_DIR}/src/miditok/pytorch_data"
    DESTINATION miditok FILES_MATCHING PATTERN "*.py" PATTERN "__pycache__" EXCLUDE)
nanobind_add_stub(miditok_stubs INSTALL_TIME INCLUDE_PRIVATE MODULE miditok._core
    OUTPUT miditok/_core.pyi MARKER_FILE miditok/py.typed PYTHON_PATH "."
    PATTERN_FILE "${CMAKE_CURRENT_SOURCE_DIR}/core_stubgen.pattern")
