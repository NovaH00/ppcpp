# CMake package configuration for the ppcpp distribution.
#
# Provides imported targets:
#   ppcpp::ppcpp          - shared library
#   ppcpp::ppcpp_static   - static library
#
# Usage:
#   list(APPEND CMAKE_PREFIX_PATH "/path/to/ppcpp/dist")
#   find_package(ppcpp CONFIG REQUIRED)
#   target_link_libraries(my_app PRIVATE ppcpp::ppcpp)

if(TARGET ppcpp::ppcpp)
    return()
endif()

get_filename_component(_ppcpp_prefix "${CMAKE_CURRENT_LIST_DIR}/../../.." ABSOLUTE)
set(_ppcpp_include_dir "${_ppcpp_prefix}/include")
set(_ppcpp_opencv_include_dir "${_ppcpp_prefix}/include/opencv5")
set(_ppcpp_lib_dir "${_ppcpp_prefix}/lib")

set(_ppcpp_common_link_libraries
    "${_ppcpp_lib_dir}/libopencv_imgcodecs.a"
    "${_ppcpp_lib_dir}/libopencv_imgproc.a"
    "${_ppcpp_lib_dir}/liblibharfbuzz.a"
    jpeg
    webp
    webpmux
    webpdemux
    png
    tiff
    "${_ppcpp_lib_dir}/libopencv_geometry.a"
    "${_ppcpp_lib_dir}/libopencv_flann.a"
    "${_ppcpp_lib_dir}/libopencv_core.a"
    z
    dl
    m
    pthread
    rt
    "${_ppcpp_lib_dir}/libonnxruntime.so"
)

add_library(ppcpp::ppcpp SHARED IMPORTED)
set_target_properties(ppcpp::ppcpp PROPERTIES
    IMPORTED_LOCATION "${_ppcpp_lib_dir}/libppcpp.so"
    INTERFACE_INCLUDE_DIRECTORIES
        "${_ppcpp_include_dir};${_ppcpp_opencv_include_dir}"
    INTERFACE_COMPILE_FEATURES "cxx_std_17"
    INTERFACE_LINK_LIBRARIES "${_ppcpp_common_link_libraries}"
)

add_library(ppcpp::ppcpp_static STATIC IMPORTED)
set_target_properties(ppcpp::ppcpp_static PROPERTIES
    IMPORTED_LOCATION "${_ppcpp_lib_dir}/libppcpp.a"
    INTERFACE_INCLUDE_DIRECTORIES
        "${_ppcpp_include_dir};${_ppcpp_opencv_include_dir}"
    INTERFACE_COMPILE_FEATURES "cxx_std_17"
    INTERFACE_LINK_LIBRARIES
        "${_ppcpp_lib_dir}/libyaml-cpp.a;${_ppcpp_common_link_libraries}"
)

unset(_ppcpp_prefix)
unset(_ppcpp_include_dir)
unset(_ppcpp_opencv_include_dir)
unset(_ppcpp_lib_dir)
unset(_ppcpp_common_link_libraries)
