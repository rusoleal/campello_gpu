# HarmonyOS / OpenHarmony: Vulkan backend.
#
# Configure with the SDK's own CMake and toolchain file:
#   $OHOS_SDK_NATIVE/build-tools/cmake/bin/cmake -B build-ohos -G Ninja \
#       -DCMAKE_TOOLCHAIN_FILE=$OHOS_SDK_NATIVE/build/cmake/ohos.toolchain.cmake \
#       -DOHOS_ARCH=arm64-v8a
#
# The libraries below are part of the SDK's sysroot, so there is no
# find_package(Vulkan): that could pick up a Vulkan SDK of the host.

add_library(${PROJECT_NAME} ${CAMPELLO_GPU_LIBRARY_TYPE}
    src/pi/pixel_format.cpp
    src/pi/utils.cpp
    src/pi/temporal_upscaler_unsupported.cpp
    src/vulkan/device.cpp
    src/vulkan/external_image.cpp
    src/vulkan/surface.cpp
    src/vulkan/adapter.cpp
    src/vulkan/buffer.cpp
    src/vulkan/texture.cpp
    src/vulkan/texture_view.cpp
    src/vulkan/shader_module.cpp
    src/vulkan/render_pipeline.cpp
    src/vulkan/compute_pipeline.cpp
    src/vulkan/sampler.cpp
    src/vulkan/query_set.cpp
    src/vulkan/pipeline_layout.cpp
    src/vulkan/bind_group.cpp
    src/vulkan/bind_group_layout.cpp
    src/vulkan/command_buffer.cpp
    src/vulkan/command_encoder.cpp
    src/vulkan/render_pass_encoder.cpp
    src/vulkan/compute_pass_encoder.cpp
    src/vulkan/acceleration_structure.cpp
    src/vulkan/ray_tracing_pipeline.cpp
    src/vulkan/ray_tracing_pass_encoder.cpp
    src/common/wait_diagnostics.cpp
    src/vulkan/fence.cpp
    src/vulkan/transfers.cpp
    src/vulkan/lane.cpp
    src/vulkan/pipeline_cache.cpp
)

# vulkan_ohos.h (VK_OHOS_surface) is behind this define.
target_compile_definitions(${PROJECT_NAME} PRIVATE VK_USE_PLATFORM_OHOS=1)

target_link_libraries(${PROJECT_NAME}
    vulkan
    native_window
    hilog_ndk.z)

target_include_directories(${PROJECT_NAME} PUBLIC
    "$<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/inc>"
    "$<BUILD_INTERFACE:${PROJECT_BINARY_DIR}>"
)
