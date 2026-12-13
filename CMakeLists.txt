cmake_minimum_required(VERSION 3.21)
project(miditok VERSION 4.0.0 LANGUAGES CXX)

include(GNUInstallDirs)
option(MIDITOK_BUILD_PYTHON "Build the Python package" OFF)
if(MIDITOK_BUILD_PYTHON)
    # Keep the wheel's statically linked Symusic symbols local. On macOS an
    # earlier import of symusic can otherwise change which ParseError is thrown.
    set(CMAKE_CXX_VISIBILITY_PRESET hidden)
endif()
if(NOT TARGET symusic::symusic)
    find_package(symusic 0.7 CONFIG QUIET)
endif()
if(NOT TARGET symusic::symusic)
    if(PROJECT_IS_TOP_LEVEL AND NOT MIDITOK_BUILD_PYTHON)
        set(SYMUSIC_INSTALL ON)
    endif()
    include(FetchContent)
    FetchContent_Declare(symusic
        GIT_REPOSITORY https://github.com/Yikai-Liao/symusic.git
        GIT_TAG 496fca49e8244cd92d06c62f16719bad51a9bd36
        GIT_SUBMODULES 3rdparty/fmt 3rdparty/minimidi
    )
    FetchContent_MakeAvailable(symusic)
endif()

if(SKBUILD)
    execute_process(COMMAND "${PYTHON_EXECUTABLE}" -c "import nlohmann_json; print(nlohmann_json.get_include())"
        OUTPUT_VARIABLE NLOHMANN_JSON_INCLUDE_DIR OUTPUT_STRIP_TRAILING_WHITESPACE COMMAND_ERROR_IS_FATAL ANY)
else()
    find_path(NLOHMANN_JSON_INCLUDE_DIR nlohmann/json.hpp)
endif()
if(NOT NLOHMANN_JSON_INCLUDE_DIR)
    include(FetchContent)
    FetchContent_Declare(json_headers
        URL https://github.com/nlohmann/json/releases/download/v3.12.0/json.tar.xz
        SOURCE_SUBDIR single_include)
    FetchContent_MakeAvailable(json_headers)
    set(NLOHMANN_JSON_INCLUDE_DIR "${json_headers_SOURCE_DIR}/single_include")
endif()

add_library(miditok STATIC src/music_tokenizer.cpp src/preprocess.cpp src/utils.cpp src/vocabulary.cpp
    src/remi.cpp src/beat.cpp src/mmm.cpp src/pertok.cpp src/time_shift.cpp src/compound.cpp
    src/compound_decode.cpp src/decode.cpp src/validation.cpp src/attributes.cpp
    src/serialization.cpp src/model.cpp src/augmentation.cpp src/split.cpp)
target_include_directories(miditok PRIVATE "${NLOHMANN_JSON_INCLUDE_DIR}")
add_library(miditok::miditok ALIAS miditok)
target_compile_features(miditok PUBLIC cxx_std_20)
target_include_directories(miditok PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
)
find_package(Threads REQUIRED)
target_link_libraries(miditok PUBLIC symusic::symusic PRIVATE Threads::Threads)
set_target_properties(miditok PROPERTIES POSITION_INDEPENDENT_CODE ON)

option(MIDITOK_WITH_MODELS "Train and apply Hugging Face tokenizers" OFF)
if(MIDITOK_WITH_MODELS)
    find_program(CARGO cargo REQUIRED)
    set(model_lib "${CMAKE_STATIC_LIBRARY_PREFIX}miditok_model${CMAKE_STATIC_LIBRARY_SUFFIX}")
    set(model_path "${CMAKE_CURRENT_BINARY_DIR}/cargo/release/${model_lib}")
    add_custom_command(OUTPUT "${model_path}"
        COMMAND "${CARGO}" build --release --locked --manifest-path "${CMAKE_CURRENT_SOURCE_DIR}/model/Cargo.toml"
            --target-dir "${CMAKE_CURRENT_BINARY_DIR}/cargo"
        DEPENDS model/Cargo.lock model/Cargo.toml model/src/lib.rs VERBATIM)
    add_custom_target(miditok_model DEPENDS "${model_path}")
    add_dependencies(miditok miditok_model)
    target_compile_definitions(miditok PRIVATE MIDITOK_WITH_MODELS)
    target_link_libraries(miditok PRIVATE "$<BUILD_INTERFACE:${model_path}>" "$<INSTALL_INTERFACE:miditok::model>")
    if(WIN32)
        target_link_libraries(miditok PRIVATE bcrypt userenv ntdll ws2_32 advapi32 synchronization)
    elseif(APPLE)
        target_link_libraries(miditok PRIVATE iconv)
    else()
        target_link_libraries(miditok PRIVATE pthread dl m)
    endif()
endif()

if(MIDITOK_BUILD_PYTHON)
    add_subdirectory(bindings/python)
elseif(PROJECT_IS_TOP_LEVEL)
    set(package_dir "${CMAKE_INSTALL_LIBDIR}/cmake/miditok")
    install(TARGETS miditok EXPORT miditokTargets)
    install(DIRECTORY include/miditok DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}")
    install(EXPORT miditokTargets NAMESPACE miditok:: DESTINATION "${package_dir}")
    if(MIDITOK_WITH_MODELS)
        install(FILES "${model_path}" DESTINATION "${CMAKE_INSTALL_LIBDIR}")
    endif()
    configure_file(cmake/miditokConfig.cmake.in miditokConfig.cmake @ONLY)
    install(FILES "${CMAKE_CURRENT_BINARY_DIR}/miditokConfig.cmake" DESTINATION "${package_dir}")
endif()
