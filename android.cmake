
find_package(Vulkan)
message(STATUS "Vulkan FOUND = ${Vulkan_FOUND}")
message(STATUS "Vulkan Include = ${Vulkan_INCLUDE_DIR}")
message(STATUS "Vulkan Lib = ${Vulkan_LIBRARY}")

add_library(${PROJECT_NAME} ${CAMPELLO_GPU_LIBRARY_TYPE}
    src/pi/pixel_format.cpp
    src/pi/utils.cpp
    src/pi/temporal_upscaler_unsupported.cpp
    src/vulkan/device.cpp
    src/vulkan/external_image.cpp
    src/vulkan/surface.cpp
    src/common/wait_diagnostics.cpp
    src/vulkan/fence.cpp
    src/vulkan/transfers.cpp
    src/vulkan/lane.cpp
    src/vulkan/pipeline_cache.cpp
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
    src/vulkan/android_hardware_buffer.cpp
)

target_link_libraries(${PROJECT_NAME}
        Vulkan::Vulkan
        log
        android
        nativewindow)  # AHardwareBuffer_describe / acquire / release

target_include_directories (${PROJECT_NAME} PUBLIC 
                            "$<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/inc>"
                            )

target_include_directories(${PROJECT_NAME} PUBLIC
                           "$<BUILD_INTERFACE:${PROJECT_BINARY_DIR}>"
                           )