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
