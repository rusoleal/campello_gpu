cmake_minimum_required(VERSION 3.22.1)
project(campello_gpu_triangle CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

# campello_gpu from this repository, linked into libtriangle.so.
set(CAMPELLO_GPU_SHARED OFF CACHE BOOL "" FORCE)
add_subdirectory(${CMAKE_CURRENT_SOURCE_DIR}/../../../../../.. campello_gpu EXCLUDE_FROM_ALL)

add_library(triangle SHARED
    napi_init.cpp
    renderer.cpp
    vulkan_report.cpp)

target_link_libraries(triangle PRIVATE
    campello_gpu::campello_gpu
    ace_napi.z
    hilog_ndk.z
    native_vsync
    native_window
    vulkan)
