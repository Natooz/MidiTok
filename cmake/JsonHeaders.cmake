if(TARGET nlohmann_json::nlohmann_json AND NOT NLOHMANN_JSON_INCLUDE_DIR)
    get_target_property(NLOHMANN_JSON_INCLUDE_DIR nlohmann_json::nlohmann_json
        INTERFACE_INCLUDE_DIRECTORIES)
else()
    find_path(NLOHMANN_JSON_INCLUDE_DIR nlohmann/json.hpp
        PATHS "${CMAKE_CURRENT_LIST_DIR}/../3rdparty/json/single_include")
endif()
if(NOT NLOHMANN_JSON_INCLUDE_DIR)
    include(FetchContent)
    FetchContent_Declare(json_headers
        URL https://github.com/nlohmann/json/releases/download/v3.12.0/json.tar.xz
        SOURCE_SUBDIR single_include)
    FetchContent_MakeAvailable(json_headers)
    set(NLOHMANN_JSON_INCLUDE_DIR "${json_headers_SOURCE_DIR}/single_include")
endif()
