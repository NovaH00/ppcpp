cmake_minimum_required(VERSION 3.20)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

project(ppcpp_demo LANGUAGES C CXX)

set(PPCPP_DIST_DIR
    "${CMAKE_CURRENT_SOURCE_DIR}/../build/dist"
    CACHE PATH "Path to the ppcpp dist/ directory produced by the main build"
)

if(NOT EXISTS "${PPCPP_DIST_DIR}/lib/cmake/ppcpp/ppcppConfig.cmake")
    message(FATAL_ERROR
        "ppcpp distribution not found at ${PPCPP_DIST_DIR}. "
        "Build the main project first (it creates build/dist/)."
    )
endif()

list(PREPEND CMAKE_PREFIX_PATH "${PPCPP_DIST_DIR}")
find_package(ppcpp CONFIG REQUIRED)

add_executable(ppcpp_demo main.cpp)

target_compile_options(ppcpp_demo PRIVATE
    -Wall
    -Wextra
    -Wpedantic
)

target_link_libraries(ppcpp_demo PRIVATE ppcpp::ppcpp)
