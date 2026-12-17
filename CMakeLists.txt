cmake_minimum_required(VERSION 3.21)
project(miditok VERSION 4.0.0 LANGUAGES CXX)

include(GNUInstallDirs)
# Configure bundled Symusic and MidiTok together. Respect parent builds and
# explicit IPO settings, including toolchains that opt out of LTO.
if(PROJECT_IS_TOP_LEVEL AND NOT DEFINED CMAKE_INTERPROCEDURAL_OPTIMIZATION
   AND NOT DEFINED CMAKE_INTERPROCEDURAL_OPTIMIZATION_RELEASE)
    include(CheckIPOSupported)
    check_ipo_supported(RESULT CMAKE_INTERPROCEDURAL_OPTIMIZATION_RELEASE LANGUAGES CXX)
endif()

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
    if(NOT FETCHCONTENT_SOURCE_DIR_SYMUSIC AND
       EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/3rdparty/symusic/CMakeLists.txt")
        add_subdirectory(3rdparty/symusic)
    else()
        include(FetchContent)
        FetchContent_Declare(symusic
            GIT_REPOSITORY https://github.com/Yikai-Liao/symusic.git
            GIT_TAG 496fca49e8244cd92d06c62f16719bad51a9bd36
            GIT_SUBMODULES 3rdparty/fmt 3rdparty/minimidi
        )
        FetchContent_MakeAvailable(symusic)
    endif()
endif()

include(cmake/JsonHeaders.cmake)

add_library(miditok STATIC
    src/music_tokenizer.cpp src/preprocess.cpp src/utils.cpp src/vocabulary.cpp
    src/decode.cpp src/validation.cpp src/attributes.cpp
    src/serialization.cpp src/model.cpp src/augmentation.cpp src/split.cpp
    src/tokenizers/beat.cpp src/tokenizers/compound.cpp src/tokenizers/compound_decode.cpp
    src/tokenizers/mmm.cpp src/tokenizers/pertok.cpp src/tokenizers/remi.cpp src/tokenizers/time_shift.cpp
)
target_include_directories(miditok PRIVATE src "${NLOHMANN_JSON_INCLUDE_DIR}")
add_library(miditok::miditok ALIAS miditok)
target_compile_features(miditok PUBLIC cxx_std_20)
target_include_directories(miditok PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
)
find_package(Threads REQUIRED)
target_link_libraries(miditok PUBLIC symusic::symusic PRIVATE Threads::Threads)
set_target_properties(miditok PROPERTIES POSITION_INDEPENDENT_CODE ON)

option(MIDITOK_WITH_ABC "Run the Symusic ABC companion executables via libuv" OFF)
if(MIDITOK_WITH_ABC)
    find_package(libuv CONFIG QUIET)
    if(TARGET libuv::uv)
        set(abc_uv libuv::uv)
    else()
        find_package(PkgConfig REQUIRED)
        pkg_check_modules(ABC_UV REQUIRED IMPORTED_TARGET libuv)
        set(abc_uv PkgConfig::ABC_UV)
    endif()
    target_sources(miditok PRIVATE src/abc.cpp)
    target_compile_definitions(miditok PUBLIC MIDITOK_WITH_ABC)
    target_link_libraries(miditok PRIVATE ${abc_uv})
endif()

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
