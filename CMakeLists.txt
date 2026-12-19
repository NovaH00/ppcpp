cmake_minimum_required(VERSION 3.20)

set(CMAKE_C_COMPILER gcc)
set(CMAKE_CXX_COMPILER g++-14)

set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

project(ppcpp
    VERSION 0.0.1
    LANGUAGES C CXX
)

# CONFIG
# Copy the data/ directory to build directory
file(
    COPY "${CMAKE_CURRENT_SOURCE_DIR}/data"
    DESTINATION "${CMAKE_CURRENT_BINARY_DIR}"
)

add_library(${PROJECT_NAME}_config INTERFACE)
# Macro used to get the data path regarless of where the lib is located
target_compile_definitions(${PROJECT_NAME}_config INTERFACE
    PPCPP_DATA_DIR="${CMAKE_CURRENT_BINARY_DIR}/data"
)

# THIRD-PARTY LIBRARIES
set(THIRDPARTY_DIR "${CMAKE_CURRENT_SOURCE_DIR}/thirdparty")

# LIB: opencv_deps
set(OpenCV_DIR "${THIRDPARTY_DIR}/opencv/lib/cmake/opencv5")
find_package(OpenCV REQUIRED COMPONENTS core imgproc imgcodecs)

add_library(opencv_deps INTERFACE)
target_link_libraries(opencv_deps INTERFACE
    ${OpenCV_LIBS}
)

# LIB: onnxruntime
set(ONNX_DIR
    "${THIRDPARTY_DIR}/onnxruntime-linux-x64-1.32.0"
)
add_library(onnxruntime SHARED IMPORTED)
set_target_properties(onnxruntime PROPERTIES
    IMPORTED_LOCATION "${ONNX_DIR}/lib/libonnxruntime.so"
    INTERFACE_INCLUDE_DIRECTORIES "${ONNX_DIR}/include"
)

# LIB: yaml-cpp::yaml-cpp
set(YAML_CPP_DIR
    "${THIRDPARTY_DIR}/yaml-cpp"
)

set(YAML_CPP_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(YAML_CPP_BUILD_TOOLS OFF CACHE BOOL "" FORCE)
set(YAML_BUILD_SHARED_LIBS OFF CACHE BOOL "" FORCE)

add_subdirectory(${YAML_CPP_DIR})

# INTERNAL LIBRARIES

# LIB: config
set(CONFIG_DIR
    "${CMAKE_CURRENT_SOURCE_DIR}/src/config"
)
add_library(config INTERFACE)
target_include_directories(config
    INTERFACE
        ${CONFIG_DIR}/include
)

# LIB: onnx_session
set(ONNX_SESSION_DIR
    "${CMAKE_CURRENT_SOURCE_DIR}/src/onnx_session"
)
add_library(onnx_session OBJECT
    ${ONNX_SESSION_DIR}/onnx_session.cpp
)
target_include_directories(onnx_session
    PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR}/src
)
target_link_libraries(onnx_session
    PUBLIC
        config
        onnxruntime
        opencv_deps
)

# LIB: preprocessor
set(PREPROCESSOR_DIR
    "${CMAKE_CURRENT_SOURCE_DIR}/src/preprocessor"
)
add_library(preprocessor OBJECT
    ${PREPROCESSOR_DIR}/src/pp_ocrv6.cpp
)
target_include_directories(preprocessor
    PUBLIC
        ${PREPROCESSOR_DIR}/include
)
target_link_libraries(preprocessor
    PUBLIC
        opencv_deps
)


# LIB: text_recognition
set(TEXT_RECOGNITION_DIR
    "${CMAKE_CURRENT_SOURCE_DIR}/src/text_recognition"
)
add_library(text_recognition OBJECT
    ${TEXT_RECOGNITION_DIR}/src/pp_ocrv6.cpp
)
target_include_directories(text_recognition
    PUBLIC
        ${TEXT_RECOGNITION_DIR}/include
)
target_link_libraries(text_recognition
    PUBLIC
        opencv_deps
        onnxruntime
        preprocessor
    PRIVATE
        onnx_session
        yaml-cpp::yaml-cpp
        ${PROJECT_NAME}_config
)

# FINAL LIB: ${PROJECT_NAME}_static, ${PROJECT_NAME}_shared
set(PPCPP_OBJECTS
    $<TARGET_OBJECTS:preprocessor>
    $<TARGET_OBJECTS:text_recognition>
    $<TARGET_OBJECTS:onnx_session>
)

# Static library
add_library(${PROJECT_NAME}_static STATIC ${PPCPP_OBJECTS})

# Shared library
add_library(${PROJECT_NAME}_shared SHARED ${PPCPP_OBJECTS})

set_target_properties(${PROJECT_NAME}_static ${PROJECT_NAME}_shared
    PROPERTIES
        OUTPUT_NAME ${PROJECT_NAME}
)

foreach(target ${PROJECT_NAME}_static ${PROJECT_NAME}_shared)
    target_include_directories(${target} PUBLIC
        "${PREPROCESSOR_DIR}/include"
        "${TEXT_RECOGNITION_DIR}/include"
        "${CMAKE_CURRENT_SOURCE_DIR}/src"
    )

    target_link_libraries(${target}
        PUBLIC
            opencv_deps
            onnxruntime
            config
        PRIVATE
            yaml-cpp::yaml-cpp
    )

endforeach()


# TODO: Add library sources
# set(SRCS ...)


option(BUILD_DEV "Build development executable" ON)

if(BUILD_DEV)
    add_executable(dev src/main.cpp)
    target_compile_options(dev PRIVATE
        -Wall
        -Wextra
        -Wpedantic
    )

    target_link_libraries(dev
        PRIVATE
            ${PROJECT_NAME}_static
            yaml-cpp::yaml-cpp
    )
endif()
