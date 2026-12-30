cmake_minimum_required(VERSION 3.22.1)

include(FetchContent)
FetchContent_Declare(
    googletest
    GIT_REPOSITORY https://github.com/google/googletest.git
    GIT_TAG v1.14.0
)
set(gtest_force_shared_crt ON CACHE BOOL "" FORCE)
if(EMSCRIPTEN)
    # The universal tests run single-threaded under Node; a pthreads build
    # would need SharedArrayBuffer and -pthread on every target.
    set(gtest_disable_pthreads ON CACHE BOOL "" FORCE)
    if(CAMPELLO_GPU_WASM_JSPI)
        # GoogleTest builds with -fexceptions, which Emscripten implements
        # with JS invoke_* trampolines. Under JSPI those imports are wrapped as
        # "may suspend", and calling one outside main() (GoogleTest registers
        # tests from static constructors) throws SuspendError. Native wasm
        # exceptions have no trampolines. Every browser with JSPI supports them.
        add_compile_options(-fwasm-exceptions)
        add_link_options(-fwasm-exceptions)
    endif()
endif()
FetchContent_MakeAvailable(googletest)

# ---------------------------------------------------------------------------
# Universal tests — no GPU required, no library linking.
# src/pi/utils.cpp is compiled directly here because it is not part of the
# macOS/iOS cmake builds (only android.cmake includes it). This keeps
# universal tests truly cross-platform.
# ---------------------------------------------------------------------------
add_executable(campello_gpu_universal_tests
    universal/test_constants.cpp
    universal/test_constants_extended.cpp
    universal/test_pixel_format.cpp
    universal/test_descriptors.cpp
    universal/test_descriptors_extended.cpp
    ${CMAKE_SOURCE_DIR}/src/pi/pixel_format.cpp
)
target_include_directories(campello_gpu_universal_tests PRIVATE
    ${CMAKE_SOURCE_DIR}/inc
    ${CMAKE_BINARY_DIR}
)
target_link_libraries(campello_gpu_universal_tests
    GTest::gtest_main
)
set_target_properties(campello_gpu_universal_tests PROPERTIES
    CXX_STANDARD 20
)

# ---------------------------------------------------------------------------
# Integration tests — require a real GPU device, link against campello_gpu.
# Build only when BUILD_INTEGRATION_TESTS=ON.
# Supported platforms: macOS/iOS (Metal), Android (Vulkan), Windows (DirectX 12), Linux (Vulkan).
# On the web, tests/webgpu/ builds these same sources and runs them in a browser.
# ---------------------------------------------------------------------------
if(BUILD_INTEGRATION_TESTS AND NOT EMSCRIPTEN)
    set(INTEGRATION_TEST_SOURCES
        platform/test_device.cpp
        platform/test_buffer.cpp
        platform/test_blocking.cpp
        platform/test_uploads.cpp
        platform/test_texture.cpp
        platform/test_texture_view.cpp
        platform/test_command_encoder.cpp
        platform/test_command_buffer.cpp
        platform/test_fence.cpp
        platform/test_shader_module.cpp
        platform/test_render_pipeline.cpp
        platform/test_render_pass_encoder.cpp
        platform/test_compute_pass_encoder.cpp
        platform/test_compute_dispatch.cpp
        platform/test_storage_texture.cpp
        platform/test_raytracing.cpp
        platform/test_ray_queries.cpp
        platform/test_external_image.cpp
        platform/test_native_handles.cpp
        platform/test_pipeline_cache.cpp
        platform/test_readback.cpp
        platform/test_frame_ring.cpp
        platform/test_sampler.cpp
        platform/test_bind_group.cpp
        platform/test_query_set.cpp
        platform/test_pipeline_layout.cpp
        platform/test_adapter.cpp
        platform/test_surface.cpp
        platform/test_temporal_upscaler.cpp
        platform/test_multiple_render_targets.cpp
        platform/test_advanced_blend.cpp
        platform/test_shader_constants.cpp
    )
    # Device::createTextureFromDmaBuf()/getSupportedDmaBufModifiers()/
    # getDrmDeviceNode() don't exist as symbols outside Linux/Vulkan (see
    # their #if defined(__linux__) && !defined(__ANDROID__) && !defined(__OHOS__) guards in
    # device.hpp) -- only add this file's translation unit on Linux.
    if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
        list(APPEND INTEGRATION_TEST_SOURCES platform/test_dmabuf.cpp)
    endif()
    # Vulkan's traditional render pass path, forced on desktop GPUs.
    if(CMAKE_SYSTEM_NAME STREQUAL "Linux" OR ANDROID)
        list(APPEND INTEGRATION_TEST_SOURCES platform/test_render_pass_framebuffers.cpp)
    endif()
    # test_device_present_race.cpp reaches into the internal metal-cpp
    # headers (src/metal/Metal.hpp, src/metal/common.hpp) to build a real
    # off-screen CAMetalDrawable -- Apple-only, matching its own #if
    # defined(__APPLE__) guard.
    if(APPLE)
        list(APPEND INTEGRATION_TEST_SOURCES platform/test_device_present_race.cpp)
    endif()
    # Not a test: what uploads cost a frame, to run by hand on a device.
    add_executable(campello_gpu_upload_bench bench/upload_bench.cpp)
    target_link_libraries(campello_gpu_upload_bench campello_gpu)
    set_target_properties(campello_gpu_upload_bench PROPERTIES CXX_STANDARD 20)
    if(WIN32)
        add_custom_command(TARGET campello_gpu_upload_bench POST_BUILD
            COMMAND ${CMAKE_COMMAND} -E copy_if_different
                $<TARGET_FILE:campello_gpu> $<TARGET_FILE_DIR:campello_gpu_upload_bench>)
    endif()

    add_executable(campello_gpu_integration_tests ${INTEGRATION_TEST_SOURCES})
    target_include_directories(campello_gpu_integration_tests PRIVATE
        ${CMAKE_SOURCE_DIR}/inc
        ${CMAKE_BINARY_DIR}
    )
    find_package(Threads REQUIRED)
    target_link_libraries(campello_gpu_integration_tests
        campello_gpu
        GTest::gtest_main
        Threads::Threads
    )
    set_target_properties(campello_gpu_integration_tests PROPERTIES
        CXX_STANDARD 20
    )
    # test_surface.cpp uses AImageReader windows as headless ANativeWindows.
    if(ANDROID)
        target_link_libraries(campello_gpu_integration_tests mediandk android)
    endif()
    # test_surface.cpp drives real X11 windows and Wayland xdg_toplevels on
    # Linux (each half skips at run time when its display server isn't
    # reachable). Without the X11 / Wayland client libraries the Linux
    # Surface tests are compiled out and a single skipped test says so.
    if(CMAKE_SYSTEM_NAME STREQUAL "Linux" AND NOT ANDROID)
        find_package(PkgConfig)
        if(PKG_CONFIG_FOUND)
            pkg_check_modules(SURFACE_TEST_WSI x11 wayland-client)
        endif()
        if(SURFACE_TEST_WSI_FOUND)
            target_sources(campello_gpu_integration_tests PRIVATE
                platform/protocols/xdg-shell-protocol.c)
            target_include_directories(campello_gpu_integration_tests PRIVATE
                ${SURFACE_TEST_WSI_INCLUDE_DIRS})
            target_link_libraries(campello_gpu_integration_tests ${SURFACE_TEST_WSI_LIBRARIES})
            target_compile_definitions(campello_gpu_integration_tests PRIVATE
                CAMPELLO_GPU_TEST_LINUX_WSI=1)
        else()
            message(STATUS "x11 / wayland-client not found: Linux Surface tests disabled "
                           "(install libx11-dev libwayland-dev)")
        endif()
    endif()

    # On Windows, campello_gpu is a DLL. Copy it next to the test binary so
    # CTest can find it when running test discovery and execution.
    if(WIN32)
        add_custom_command(TARGET campello_gpu_integration_tests POST_BUILD
            COMMAND ${CMAKE_COMMAND} -E copy_if_different
                $<TARGET_FILE:campello_gpu>
                $<TARGET_FILE_DIR:campello_gpu_integration_tests>
        )
    endif()

    include(GoogleTest)
    # PRE_TEST defers test-list discovery to ctest time, which is required for
    # cross-compiled targets (e.g. Android) where the host cannot run the binary.
    gtest_discover_tests(campello_gpu_integration_tests
        DISCOVERY_MODE PRE_TEST)
endif()

include(GoogleTest)
# Same cross-compilation concern as campello_gpu_integration_tests above:
# without PRE_TEST, CMake tries to run this binary on the build host right
# after linking to discover its test list, which fails for cross-compiled
# targets (Android, iOS device) where the host can't execute the binary.
gtest_discover_tests(campello_gpu_universal_tests
    DISCOVERY_MODE PRE_TEST)
