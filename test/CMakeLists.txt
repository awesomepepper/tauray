find_program(PYTHON_PROG python3 OPTIONAL)
find_program(COMPARE_PROG compare OPTIONAL)

add_executable(pbrt_cpu_test pbrt_cpu_test.cc)
target_link_libraries(pbrt_cpu_test PUBLIC tauray-core ZLIB::ZLIB)
target_include_directories(pbrt_cpu_test PUBLIC "${CMAKE_SOURCE_DIR}/src")
add_test(NAME pbrt_cpu_test COMMAND pbrt_cpu_test WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})

if(NOT MSVC)
add_test(NAME assimp_smoke
    COMMAND tauray --renderer=path-tracer --display=headless
        --headless=${CMAKE_BINARY_DIR}/assimp-smoke --filetype=none --frames=1
        --width=64 --height=64 ${CMAKE_CURRENT_SOURCE_DIR}/triangle.obj
    WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})
add_test(NAME pbrt_path_tracer_smoke
    COMMAND tauray --renderer=path-tracer --display=headless
        --headless=${CMAKE_BINARY_DIR}/pbrt-path --filetype=none --frames=1
        --width=64 --height=64 ${CMAKE_CURRENT_SOURCE_DIR}/pbrt/features.pbrt
    WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})
add_test(NAME pbrt_restir_smoke
    COMMAND tauray --renderer=restir --display=headless
        --headless=${CMAKE_BINARY_DIR}/pbrt-restir --filetype=none --frames=2
        --width=64 --height=64 --max-ray-depth=3
        ${CMAKE_CURRENT_SOURCE_DIR}/pbrt/features.pbrt
    WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})
add_test(NAME pbrt_stereo_restir_smoke
    COMMAND tauray --preset=stereo-restir --display=headless
        --headless=${CMAKE_BINARY_DIR}/pbrt-stereo --filetype=none --frames=2
        --width=64 --height=64 --camera-grid=2,1,0.064,0
        --camera-recentering-distance=1
        ${CMAKE_CURRENT_SOURCE_DIR}/pbrt/features.pbrt
    WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})

#message(SEND_ERROR ${PYTHON_PROG})
function(renderer_test renderer stage tolerance)
    add_executable("${renderer}_crash"
        crash_test.cc
    )
    target_link_libraries("${renderer}_crash" PUBLIC tauray-core SDL2::SDL2main)
    target_compile_definitions("${renderer}_crash" PUBLIC "TEST_RENDERER=tr::${stage}")
    target_include_directories("${renderer}_crash" PUBLIC "${CMAKE_SOURCE_DIR}/src")
    add_test(NAME "${renderer}_crash_test"
        COMMAND "${renderer}_crash"
        WORKING_DIRECTORY ${CMAKE_SOURCE_DIR}
    )
    add_test(NAME "validate_${renderer}_test"
        COMMAND ${PYTHON_PROG}
            "${CMAKE_CURRENT_SOURCE_DIR}/validate_render.py"
            "--executable=${CMAKE_BINARY_DIR}/tauray"
            "--scene=${CMAKE_CURRENT_SOURCE_DIR}/test.glb"
            "--renderer=${renderer}"
            "--reference=${CMAKE_CURRENT_SOURCE_DIR}/references/validate_${renderer}.exr"
            "--metric=mse"
            "--tolerance=${tolerance}"
        WORKING_DIRECTORY ${CMAKE_SOURCE_DIR}
    )
endfunction()

renderer_test("raster" "options::RASTER" 1)
renderer_test("path-tracer" "options::PATH_TRACER" 10000)
renderer_test("dshgi" "options::DSHGI" 10)
renderer_test("albedo" "feature_stage::ALBEDO" 1)
renderer_test("world-normal" "feature_stage::WORLD_NORMAL" 1)
renderer_test("view-normal" "feature_stage::VIEW_NORMAL" 1)
renderer_test("world-pos" "feature_stage::WORLD_POS" 1)
renderer_test("view-pos" "feature_stage::VIEW_POS" 1)
renderer_test("distance" "feature_stage::DISTANCE" 1)
endif()
