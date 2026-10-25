cmake_minimum_required(VERSION 3.16)

# The bundled glslang revision still uses FindPythonInterp, which CMake 3.30
# only exposes under the compatibility policy.
if(POLICY CMP0148)
  cmake_policy(SET CMP0148 OLD)
  set(CMAKE_POLICY_DEFAULT_CMP0148 OLD)
endif()

project(Tauray LANGUAGES C CXX)

set(CMAKE_EXPORT_COMPILE_COMMANDS ON CACHE BOOL "" FORCE)
option(VULKAN_VALIDATION "Load Vulkan validation layers by default when present" OFF)
option(TAURAY_ENABLE_LEGACY_STEREO
  "Build the known-incorrect legacy Stereo ReSTIR v1/v2 renderers" ON)
option(TAURAY_ENABLE_GPU_TESTS
  "Register opt-in Vulkan GPU smoke tests (requires a ray-tracing GPU)" OFF)
option(TAURAY_ENABLE_NRD
  "Build NVIDIA Real-Time Denoisers support for ReSTIR PT" OFF)
option(TAURAY_ENABLE_OIDN
  "Build Intel Open Image Denoise support for ReSTIR PT" OFF)

if(TAURAY_ENABLE_NRD AND CMAKE_VERSION VERSION_LESS 3.30)
  message(FATAL_ERROR "TAURAY_ENABLE_NRD requires CMake 3.30 or newer (NRI requirement)")
endif()

find_package(Threads)

find_package(Git QUIET)
if(GIT_FOUND AND EXISTS "${PROJECT_SOURCE_DIR}/.git")
    option(GIT_SUBMODULE "Check submodules during build" ON)
    if(GIT_SUBMODULE)
        message(STATUS "Submodule update")
        execute_process(COMMAND ${GIT_EXECUTABLE} submodule update --init --recursive
                        WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
                        RESULT_VARIABLE GIT_SUBMOD_RESULT)
        if(NOT GIT_SUBMOD_RESULT EQUAL "0")
            message(FATAL_ERROR "git submodule update --init --recursive failed with ${GIT_SUBMOD_RESULT}, please checkout submodules")
        endif()
    endif()
endif()

function(add_glslang)
    # This just gives us a scope so that we don't overwrite CMAKE_BUILD_TYPE.
    set(SKIP_GLSLANG_INSTALL ON CACHE BOOL "" FORCE)
    set(ENABLE_GLSLANG_BINARIES OFF CACHE BOOL "" FORCE)
    set(ENABLE_OPT ON CACHE BOOL "" FORCE)
    set(ENABLE_PCH OFF CACHE BOOL "" FORCE)
    set(ENABLE_CTEST OFF CACHE BOOL "" FORCE)
    set(ENABLE_HLSL OFF CACHE BOOL "" FORCE)
    set(ENABLE_SPVREMAPPER OFF CACHE BOOL "" FORCE)
    set(BUILD_SHARED_LIBS OFF)
    set(CMAKE_CXX_FLAGS "-Iexternal")
    set(CMAKE_BUILD_TYPE Release)
    add_subdirectory(external/glslang)
endfunction()
add_glslang()

function(add_openxr)
    # This just gives us a scope so that we don't overwrite CMAKE_BUILD_TYPE.
    set(BUILD_WITH_STD_FILESYSTEM OFF CACHE BOOL "" FORCE)
    set(OPENGLES_INCOMPATIBLE ON CACHE BOOL "" FORCE)
    set(OPENGL_INCOMPATIBLE ON CACHE BOOL "" FORCE)
    set(VULKAN_INCOMPATIBLE OFF CACHE BOOL "" FORCE)
    set(BUILD_ALL_EXTENSIONS ON CACHE BOOL "" FORCE)
    set(DYNAMIC_LOADER OFF CACHE BOOL "" FORCE)
    set(BUILD_WITH_SYSTEM_JSONCPP OFF CACHE BOOL "" FORCE)
    set(CMAKE_BUILD_TYPE Release)
    add_subdirectory(external/OpenXR-SDK EXCLUDE_FROM_ALL)
endfunction()
add_openxr()


set(TAURAY_PROJECT_ROOT "${CMAKE_CURRENT_SOURCE_DIR}")
string(LENGTH "${TAURAY_PROJECT_ROOT}/" TAURAY_PROJECT_ROOT_PATH_SIZE)
add_compile_definitions("TAURAY_PROJECT_ROOT_PATH_SIZE=${TAURAY_PROJECT_ROOT_PATH_SIZE}")

add_subdirectory(external/fuchsia_radix_sort)

if(TAURAY_ENABLE_NRD)
  # NRD is static and the NRI integration is Vulkan-only. RGBA16F normal /
  # roughness guides avoid an extra lossy packing step in tauray's adapter.
  set(NRD_STATIC_LIBRARY ON CACHE BOOL "" FORCE)
  set(NRD_NRI ON CACHE BOOL "" FORCE)
  set(NRD_EMBEDS_SPIRV_SHADERS ON CACHE BOOL "" FORCE)
  set(NRD_EMBEDS_DXIL_SHADERS OFF CACHE BOOL "" FORCE)
  set(NRD_EMBEDS_DXBC_SHADERS OFF CACHE BOOL "" FORCE)
  set(NRD_NORMAL_ENCODING "4" CACHE STRING "" FORCE)
  set(NRD_ROUGHNESS_ENCODING "1" CACHE STRING "" FORCE)
  set(NRI_ENABLE_VK_SUPPORT ON CACHE BOOL "" FORCE)
  # NRI and tauray both embed VMA implementations. Keep NRI in its supported
  # shared-library form to avoid duplicate VMA symbols in a static link.
  set(NRI_STATIC_LIBRARY OFF CACHE BOOL "" FORCE)
  set(NRI_ENABLE_D3D11_SUPPORT OFF CACHE BOOL "" FORCE)
  set(NRI_ENABLE_D3D12_SUPPORT OFF CACHE BOOL "" FORCE)
  set(NRI_ENABLE_NONE_SUPPORT OFF CACHE BOOL "" FORCE)
  set(NRI_ENABLE_NVAPI OFF CACHE BOOL "" FORCE)
  set(NRI_ENABLE_AMDAGS OFF CACHE BOOL "" FORCE)
  set(NRI_ENABLE_NVTX_SUPPORT OFF CACHE BOOL "" FORCE)
  set(NRI_ENABLE_VALIDATION_SUPPORT ON CACHE BOOL "" FORCE)
  add_subdirectory(external/NRD EXCLUDE_FROM_ALL)
endif()

find_package(SDL2 REQUIRED)
find_package(glm REQUIRED)
find_package(czmq QUIET)
find_package(nng QUIET)
find_package(libcbor QUIET)
find_package(Vulkan REQUIRED)
find_package(assimp REQUIRED)
find_package(ZLIB REQUIRED)
find_package(pugixml CONFIG REQUIRED)

find_package(Git QUIET)
set(TAURAY_CAPTURE_GIT_COMMIT "unknown")
set(TAURAY_CAPTURE_GIT_DIRTY 1)
if(Git_FOUND)
  execute_process(
    COMMAND "${GIT_EXECUTABLE}" -C "${CMAKE_CURRENT_SOURCE_DIR}" rev-parse HEAD
    RESULT_VARIABLE TAURAY_CAPTURE_GIT_RESULT
    OUTPUT_VARIABLE TAURAY_CAPTURE_GIT_OUTPUT
    OUTPUT_STRIP_TRAILING_WHITESPACE
    ERROR_QUIET)
  if(TAURAY_CAPTURE_GIT_RESULT EQUAL 0)
    set(TAURAY_CAPTURE_GIT_COMMIT "${TAURAY_CAPTURE_GIT_OUTPUT}")
  endif()
  execute_process(
    COMMAND "${GIT_EXECUTABLE}" -C "${CMAKE_CURRENT_SOURCE_DIR}"
      status --porcelain --untracked-files=normal
    RESULT_VARIABLE TAURAY_CAPTURE_GIT_STATUS_RESULT
    OUTPUT_VARIABLE TAURAY_CAPTURE_GIT_STATUS_OUTPUT
    OUTPUT_STRIP_TRAILING_WHITESPACE
    ERROR_QUIET)
  if(TAURAY_CAPTURE_GIT_STATUS_RESULT EQUAL 0 AND
     TAURAY_CAPTURE_GIT_STATUS_OUTPUT STREQUAL "")
    set(TAURAY_CAPTURE_GIT_DIRTY 0)
  endif()
endif()

if(TAURAY_ENABLE_OIDN)
  find_package(OpenImageDenoise 2.5 CONFIG REQUIRED)
  if(WIN32)
    get_target_property(TAURAY_OIDN_RUNTIME_LIBRARY
      OpenImageDenoise IMPORTED_LOCATION_RELEASE)
    if(NOT TAURAY_OIDN_RUNTIME_LIBRARY)
      get_target_property(TAURAY_OIDN_RUNTIME_LIBRARY
        OpenImageDenoise IMPORTED_LOCATION)
    endif()
    if(TAURAY_OIDN_RUNTIME_LIBRARY)
      get_filename_component(TAURAY_OIDN_RUNTIME_DIR
        "${TAURAY_OIDN_RUNTIME_LIBRARY}" DIRECTORY)
    endif()
  endif()
endif()

add_library(tauray-core STATIC
  external/stb_image.c
  external/spirv_reflect.c
  external/tiny_gltf.cc
  external/tinyexr.cc
  external/tinyply.cc
  external/vk_mem_alloc.cc
  src/acceleration_structure.cc
  src/animation.cc
  src/atlas.cc
  src/basic_pipeline.cc
  src/bmfr_stage.cc
  src/camera.cc
  src/compute_pipeline.cc
  src/context.cc
  src/dependency.cc
  src/descriptor_set.cc
  src/device.cc
  src/device_transfer.cc
  src/direct_stage.cc
  src/distribution_strategy.cc
  src/dshgi_renderer.cc
  src/dshgi_server.cc
  src/dshgi_client.cc
  src/environment_map.cc
  src/envmap_stage.cc
  src/feature_stage.cc
  src/frame_client.cc
  src/frame_delay_stage.cc
  src/frame_server.cc
  src/gbuffer.cc
  src/gbuffer_copy_stage.cc
  src/gltf.cc
  src/gpu_buffer.cc
  src/headless.cc
  src/imported_scene_loader.cc
  src/light.cc
  src/load_balancer.cc
  src/log.cc
  src/looking_glass.cc
  src/looking_glass_composition_stage.cc
  src/material.cc
  src/math.cc
  src/mesh.cc
  src/misc.cc
  src/model.cc
  src/mitsuba.cc
  src/mrwskp_model.cc
  src/mrwskp_stage.cc
  src/assimp.cc
  src/openxr.cc
  src/options.cc
  src/path_tracer_stage.cc
  src/pbrt.cc
  src/placeholders.cc
  src/post_processing_renderer.cc
  src/progress_tracker.cc
  src/radix_sort.cc
  src/raster_pipeline.cc
  src/raster_stage.cc
  src/raster_renderer.cc
  src/rectangle_packer.cc
  src/render_target.cc
  src/restir_stage.cc
  src/restir_renderer.cc
  src/restir_capture_stage.cc
  src/stereo_oidn_capture_stage.cc
  src/scf_live_stage.cc
  src/stereo_camera_replay.cc
  src/stereo_restir_v21_stage.cc
  src/stereo_restir_v21_renderer.cc
  src/rt_camera_stage.cc
  src/rt_common.cc
  src/rt_pipeline.cc
  src/rt_renderer.cc
  src/rt_stage.cc
  src/sampler.cc
  src/sampler_table.cc
  src/scene.cc
  src/scene_stage.cc
  src/server_context.cc
  src/sh_grid.cc
  src/sh_compact_stage.cc
  src/sh_path_tracer_stage.cc
  src/sh_renderer.cc
  src/shader_source.cc
  src/shadow_map.cc
  src/shadow_map_stage.cc
  src/spatial_reprojection_stage.cc
  src/stage.cc
  src/stitch_stage.cc
  src/svgf_stage.cc
  src/taa_stage.cc
  src/tauray.cc
  src/temporal_reprojection_stage.cc
  src/texture.cc
  src/timer.cc
  src/tonemap_stage.cc
  src/tracing.cc
  src/transformable.cc
  src/vkm.cc
  src/wskp_stage.cc
  src/window.cc
  src/z_pass_stage.cc
)

if(TAURAY_ENABLE_LEGACY_STEREO)
  target_sources(tauray-core PRIVATE
    src/stereo_restir_stage.cc
    src/stereo_restir_renderer.cc
    src/stereo_restir_v2_fusion_stage.cc
    src/stereo_restir_v2_native_stage.cc
    src/stereo_restir_v2_renderer.cc
  )
  target_compile_definitions(tauray-core PUBLIC TAURAY_ENABLE_LEGACY_STEREO=1)
endif()

add_executable(tauray
  src/main.cc
)

add_executable(stereo-v21-metrics
  tools/stereo_v21_metrics.cc
)
target_include_directories(stereo-v21-metrics PRIVATE
  "${CMAKE_CURRENT_SOURCE_DIR}/external"
)
target_link_libraries(stereo-v21-metrics PRIVATE glm::glm)
target_compile_features(stereo-v21-metrics PRIVATE cxx_std_17)
set_property(TARGET stereo-v21-metrics PROPERTY CXX_STANDARD 17)
set_property(TARGET stereo-v21-metrics PROPERTY CXX_STANDARD_REQUIRED ON)
set_property(TARGET stereo-v21-metrics PROPERTY CXX_EXTENSIONS OFF)

target_include_directories(tauray-core PUBLIC SYSTEM
    "external"
    "external/SPIRV-Headers/include"
    "external/Vulkan-Headers/include"
)
target_compile_definitions(tauray-core PRIVATE
  "TAURAY_CAPTURE_GIT_COMMIT=\"${TAURAY_CAPTURE_GIT_COMMIT}\""
  "TAURAY_CAPTURE_GIT_DIRTY=${TAURAY_CAPTURE_GIT_DIRTY}")
target_link_libraries(tauray-core PUBLIC SDL2::SDL2 glm::glm glslang SPIRV openxr_loader Vulkan::Vulkan vk-radix-sort assimp::assimp ZLIB::ZLIB pugixml::pugixml)
if(TAURAY_ENABLE_NRD)
  target_sources(tauray-core PRIVATE src/nrd_stage.cc)
  target_link_libraries(tauray-core PRIVATE NRD NRI NRDIntegration)
  target_compile_definitions(tauray-core PUBLIC TAURAY_ENABLE_NRD=1)
  add_custom_command(TARGET tauray POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
      "$<TARGET_FILE:NRI>" "$<TARGET_FILE_DIR:tauray>"
    VERBATIM)
endif()
if(TAURAY_ENABLE_OIDN)
  target_sources(tauray-core PRIVATE src/oidn_stage.cc)
  target_link_libraries(tauray-core PRIVATE OpenImageDenoise)
  target_compile_definitions(tauray-core PUBLIC TAURAY_ENABLE_OIDN=1)
  if(WIN32)
    # OIDN device backends and their runtime dependencies are loaded as
    # plugins, so copy the complete SDK runtime directory next to tauray.
    add_custom_command(TARGET tauray POST_BUILD
      COMMAND ${CMAKE_COMMAND} -E copy_directory
        "$<TARGET_FILE_DIR:OpenImageDenoise>" "$<TARGET_FILE_DIR:tauray>"
      VERBATIM)
    if(TAURAY_OIDN_RUNTIME_DIR)
      install(DIRECTORY "${TAURAY_OIDN_RUNTIME_DIR}/"
        DESTINATION bin FILES_MATCHING PATTERN "*.dll")
    endif()
  endif()
endif()
target_link_libraries(tauray PUBLIC tauray-core SDL2::SDL2main)

if(MSVC)
  target_compile_options(tauray-core PRIVATE /W4 /WX- /MP)
else()
  target_compile_options(tauray-core PRIVATE -Wall -Wextra -Wpedantic)
endif()

if(NOT czmq_FOUND)
    if(UNIX)
        message(WARNING "CZMQ not found directly, falling back to PkgConfig")
        find_package(PkgConfig REQUIRED)
        pkg_check_modules(libczmq REQUIRED libczmq IMPORTED_TARGET)
        target_link_libraries(tauray-core PUBLIC PkgConfig::libczmq)
    else()
        message(FATAL_ERROR "Please install CZMQ with vcpkg.")
    endif()
else()
    target_link_libraries(tauray-core PUBLIC czmq)
endif()

if(NOT nng_FOUND)
    if(UNIX)
        message(WARNING "NNG not found directly, falling back to PkgConfig")
        find_package(PkgConfig REQUIRED)
        pkg_check_modules(libnng REQUIRED libnng IMPORTED_TARGET)
        target_link_libraries(tauray-core PUBLIC PkgConfig::libnng)
    else()
        message(FATAL_ERROR "Please install NNG with vcpkg.")
    endif()
else()
    target_link_libraries(tauray-core PUBLIC nng::nng)
endif()

if(NOT libcbor_FOUND)
    if(UNIX)
        message(WARNING "libcbor not found directly, falling back to PkgConfig")
        find_package(PkgConfig REQUIRED)
        pkg_check_modules(libcbor REQUIRED libcbor IMPORTED_TARGET)
        target_link_libraries(tauray-core PUBLIC PkgConfig::libcbor)
    else()
        message(FATAL_ERROR "Please install libcbor with vcpkg.")
    endif()
else()
    target_link_libraries(tauray-core PUBLIC libcbor::libcbor)
endif()

set(DATA_PATH "${CMAKE_INSTALL_PREFIX}/share/tauray")
target_compile_definitions(tauray-core  PUBLIC "TR_RESOURCE_PATH=\"${DATA_PATH}\"")
if(VULKAN_VALIDATION)
    target_compile_definitions(tauray-core PUBLIC ENABLE_VULKAN_VALIDATION)
endif()

target_compile_features(tauray-core PUBLIC cxx_std_17)
set_property(TARGET tauray-core PROPERTY CXX_STANDARD 17)
set_property(TARGET tauray-core PROPERTY CXX_STANDARD_REQUIRED ON)
set_property(TARGET tauray-core PROPERTY CXX_EXTENSIONS OFF)

target_compile_features(tauray PUBLIC cxx_std_17)
set_property(TARGET tauray PROPERTY CXX_STANDARD 17)
set_property(TARGET tauray PROPERTY CXX_STANDARD_REQUIRED ON)
set_property(TARGET tauray PROPERTY CXX_EXTENSIONS OFF)

install(TARGETS tauray stereo-v21-metrics
    RUNTIME DESTINATION bin
)
if(TAURAY_ENABLE_NRD)
    install(TARGETS NRI
        RUNTIME DESTINATION bin
        LIBRARY DESTINATION lib
    )
    if(UNIX)
        set_property(TARGET tauray APPEND PROPERTY INSTALL_RPATH "$ORIGIN/../lib")
    endif()
endif()
install(DIRECTORY shader data DESTINATION share/tauray)

if(CMAKE_PROJECT_NAME STREQUAL PROJECT_NAME)
    include(CTest)
    if(BUILD_TESTING)
        add_subdirectory(test)
    endif()
endif()

find_package(Doxygen)
option(BUILD_DOCUMENTATION "Create documentation (requires Doxygen)" ${DOXYGEN_FOUND})
if(BUILD_DOCUMENTATION)
    add_custom_target(docs
        COMMAND ${DOXYGEN_EXECUTABLE} "${CMAKE_CURRENT_SOURCE_DIR}/Doxyfile"
        WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
    )
endif()
