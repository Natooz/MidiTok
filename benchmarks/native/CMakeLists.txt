cmake_minimum_required(VERSION 3.21)
project(miditok_benchmarks LANGUAGES CXX)
find_package(miditok CONFIG REQUIRED)
add_executable(bench_tokenizers tokenizers.cpp)
target_link_libraries(bench_tokenizers PRIVATE miditok::miditok)

add_executable(bench_footprint footprint.cpp)
target_link_libraries(bench_footprint PRIVATE miditok::miditok)
