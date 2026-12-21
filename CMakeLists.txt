cmake_minimum_required(VERSION 3.20)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

project(ppcpp
    VERSION 2.0.0
    LANGUAGES C CXX
)

include(CMakePackageConfigHelpers)

write_basic_package_version_file(
    "${CMAKE_CURRENT_BINARY_DIR}/ppcppConfigVersion.cmake"
    VERSION ${PROJECT_VERSION}
    COMPATIBILITY SameMajorVersion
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
find_package(OpenCV REQUIRED COMPONENTS core imgproc imgcodecs geometry)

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

# LIB: image
set(IMAGE_DIR
    "${CMAKE_CURRENT_SOURCE_DIR}/src/image"
)
add_library(image INTERFACE)
target_include_directories(image
    INTERFACE
        ${IMAGE_DIR}/include
)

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
        ${ONNX_SESSION_DIR}/include
)
target_link_libraries(onnx_session
    PUBLIC
        config
        onnxruntime
        opencv_deps
)

# LIB: text_recognition
set(TEXT_RECOGNITION_DIR
    "${CMAKE_CURRENT_SOURCE_DIR}/src/text_recognition"
)
add_library(text_recognition OBJECT
    ${TEXT_RECOGNITION_DIR}/src/pp_ocrv6.cpp
    ${TEXT_RECOGNITION_DIR}/src/pp_ocrv6_preprocessor.cpp
)
target_include_directories(text_recognition
    PUBLIC
        ${TEXT_RECOGNITION_DIR}/include
)
target_link_libraries(text_recognition
    PUBLIC
        opencv_deps
        image
        onnxruntime
    PRIVATE
        onnx_session
        yaml-cpp::yaml-cpp
        ${PROJECT_NAME}_config
)

# LIB: text_detection
set(TEXT_DETECTION_DIR
    "${CMAKE_CURRENT_SOURCE_DIR}/src/text_detection"
)
add_library(text_detection OBJECT
    ${TEXT_DETECTION_DIR}/src/pp_ocrv6.cpp
    ${TEXT_DETECTION_DIR}/src/db_postprocess.cpp
)
target_include_directories(text_detection
    PUBLIC
        ${TEXT_DETECTION_DIR}/include
)
target_link_libraries(text_detection
    PUBLIC
        opencv_deps
        image
    PRIVATE
        onnx_session
        yaml-cpp::yaml-cpp
        ${PROJECT_NAME}_config
)

# LIB: ocr_pipeline
set(OCR_PIPELINE_DIR
    "${CMAKE_CURRENT_SOURCE_DIR}/src/ocr_pipeline"
)
add_library(ocr_pipeline OBJECT
    ${OCR_PIPELINE_DIR}/src/ocr_pipeline.cpp
)
target_include_directories(ocr_pipeline
    PUBLIC
        ${OCR_PIPELINE_DIR}/include
)
target_link_libraries(ocr_pipeline
    PUBLIC
        opencv_deps
        image
        text_detection
        text_recognition
)

# FINAL LIB: ${PROJECT_NAME}_static, ${PROJECT_NAME}_shared
set(PPCPP_OBJECTS
    $<TARGET_OBJECTS:text_recognition>
    $<TARGET_OBJECTS:text_detection>
    $<TARGET_OBJECTS:ocr_pipeline>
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

# Relocatable runtime search path for distributed shared library.
set_target_properties(${PROJECT_NAME}_shared PROPERTIES
    BUILD_WITH_INSTALL_RPATH TRUE
    INSTALL_RPATH "$ORIGIN"
)

foreach(target ${PROJECT_NAME}_static ${PROJECT_NAME}_shared)
    target_include_directories(${target} PUBLIC
        "${CMAKE_CURRENT_SOURCE_DIR}/include"
        "${ONNX_SESSION_DIR}/include"
        "${IMAGE_DIR}/include"
        "${TEXT_RECOGNITION_DIR}/include"
        "${TEXT_DETECTION_DIR}/include"
        "${OCR_PIPELINE_DIR}/include"
    )

    target_link_libraries(${target}
        PUBLIC
            opencv_deps
            onnxruntime
            config
        PRIVATE
            yaml-cpp::yaml-cpp
            ${CMAKE_DL_LIBS}
    )

endforeach()

# DIST: self-contained distribution directory
set(DIST_DIR "${CMAKE_CURRENT_BINARY_DIR}/dist")

set(DIST_EXTRA_LIBS
    "${ONNX_DIR}/lib/libonnxruntime.so.1.32.0"
    "${ONNX_DIR}/lib/libonnxruntime_providers_shared.so"
    "${THIRDPARTY_DIR}/opencv/lib/libopencv_core.a"
    "${THIRDPARTY_DIR}/opencv/lib/libopencv_flann.a"
    "${THIRDPARTY_DIR}/opencv/lib/libopencv_geometry.a"
    "${THIRDPARTY_DIR}/opencv/lib/libopencv_imgcodecs.a"
    "${THIRDPARTY_DIR}/opencv/lib/libopencv_imgproc.a"
    "${THIRDPARTY_DIR}/opencv/lib/opencv5/3rdparty/liblibharfbuzz.a"
)

set(DIST_COPY_LIB_COMMANDS)
foreach(lib IN LISTS DIST_EXTRA_LIBS)
    list(APPEND DIST_COPY_LIB_COMMANDS
        COMMAND ${CMAKE_COMMAND} -E copy_if_different
            "${lib}" "${DIST_DIR}/lib/"
    )
endforeach()

add_custom_target(dist ALL
    COMMAND ${CMAKE_COMMAND} -E rm -rf "${DIST_DIR}"
    COMMAND ${CMAKE_COMMAND} -E make_directory "${DIST_DIR}/lib"
    COMMAND ${CMAKE_COMMAND} -E make_directory "${DIST_DIR}/lib/cmake/ppcpp"
    COMMAND ${CMAKE_COMMAND} -E make_directory "${DIST_DIR}/licenses"
    COMMAND ${CMAKE_COMMAND} -E make_directory "${DIST_DIR}/data"

    # Data/models
    COMMAND ${CMAKE_COMMAND} -E copy_directory
        "${CMAKE_CURRENT_SOURCE_DIR}/data" "${DIST_DIR}/data"

    # Licenses and third-party notices
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
        "${CMAKE_CURRENT_SOURCE_DIR}/LICENSE" "${DIST_DIR}/LICENSE"
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
        "${CMAKE_CURRENT_SOURCE_DIR}/LICENSE"
        "${DIST_DIR}/licenses/OpenCV-LICENSE.txt"
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
        "${CMAKE_CURRENT_SOURCE_DIR}/THIRD_PARTY_NOTICES.md"
        "${DIST_DIR}/THIRD_PARTY_NOTICES.md"
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
        "${ONNX_DIR}/LICENSE" "${DIST_DIR}/licenses/onnxruntime-LICENSE"
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
        "${ONNX_DIR}/ThirdPartyNotices.txt"
        "${DIST_DIR}/licenses/onnxruntime-ThirdPartyNotices.txt"
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
        "${YAML_CPP_DIR}/LICENSE" "${DIST_DIR}/licenses/yaml-cpp-LICENSE"
    COMMAND ${CMAKE_COMMAND} -E copy_directory
        "${THIRDPARTY_DIR}/opencv/share/licenses/opencv5"
        "${DIST_DIR}/licenses/opencv5"

    # Current libraries and yaml-cpp
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
        "$<TARGET_FILE:${PROJECT_NAME}_shared>" "${DIST_DIR}/lib/"
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
        "$<TARGET_FILE:${PROJECT_NAME}_static>" "${DIST_DIR}/lib/"
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
        "$<TARGET_FILE:yaml-cpp>" "${DIST_DIR}/lib/"

    # CMake package configuration
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
        "${CMAKE_CURRENT_SOURCE_DIR}/cmake/ppcppConfig.cmake"
        "${DIST_DIR}/lib/cmake/ppcpp/ppcppConfig.cmake"
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
        "${CMAKE_CURRENT_BINARY_DIR}/ppcppConfigVersion.cmake"
        "${DIST_DIR}/lib/cmake/ppcpp/ppcppConfigVersion.cmake"

    # Third-party shared/static libraries
    ${DIST_COPY_LIB_COMMANDS}
    COMMAND ${CMAKE_COMMAND} -E create_symlink
        "libonnxruntime.so.1.32.0" "${DIST_DIR}/lib/libonnxruntime.so.1"
    COMMAND ${CMAKE_COMMAND} -E create_symlink
        "libonnxruntime.so.1" "${DIST_DIR}/lib/libonnxruntime.so"

    # Public headers
    COMMAND ${CMAKE_COMMAND} -E copy_directory
        "${CMAKE_CURRENT_SOURCE_DIR}/include" "${DIST_DIR}/include"
    COMMAND ${CMAKE_COMMAND} -E copy_directory
        "${CONFIG_DIR}/include" "${DIST_DIR}/include"
    COMMAND ${CMAKE_COMMAND} -E copy_directory
        "${ONNX_SESSION_DIR}/include" "${DIST_DIR}/include"
    COMMAND ${CMAKE_COMMAND} -E copy_directory
        "${TEXT_RECOGNITION_DIR}/include" "${DIST_DIR}/include"
    COMMAND ${CMAKE_COMMAND} -E copy_directory
        "${TEXT_DETECTION_DIR}/include" "${DIST_DIR}/include"
    COMMAND ${CMAKE_COMMAND} -E copy_directory
        "${OCR_PIPELINE_DIR}/include" "${DIST_DIR}/include"
    COMMAND ${CMAKE_COMMAND} -E copy_directory
        "${IMAGE_DIR}/include" "${DIST_DIR}/include"

    # Third-party headers
    COMMAND ${CMAKE_COMMAND} -E copy_directory
        "${ONNX_DIR}/include" "${DIST_DIR}/include"
    COMMAND ${CMAKE_COMMAND} -E copy_directory
        "${THIRDPARTY_DIR}/opencv/include/opencv5" "${DIST_DIR}/include/opencv5"
    COMMAND ${CMAKE_COMMAND} -E copy_directory
        "${YAML_CPP_DIR}/include" "${DIST_DIR}/include"

    COMMENT "Assembling self-contained dist/ directory"
)

add_dependencies(dist
    ${PROJECT_NAME}_shared
    ${PROJECT_NAME}_static
    yaml-cpp
)
