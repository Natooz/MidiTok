find_package(Python 3.11 REQUIRED COMPONENTS Interpreter Development.Module)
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
install(DIRECTORY miditok/ DESTINATION miditok
    FILES_MATCHING PATTERN "*.py" PATTERN "__pycache__" EXCLUDE)
nanobind_add_stub(miditok_stubs INSTALL_TIME INCLUDE_PRIVATE MODULE miditok._core
    OUTPUT miditok/_core.pyi MARKER_FILE miditok/py.typed PYTHON_PATH "."
    PATTERN_FILE "${CMAKE_CURRENT_SOURCE_DIR}/core_stubgen.pattern")
