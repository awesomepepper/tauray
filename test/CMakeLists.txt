find_program(PYTHON_PROG NAMES python3 python)
find_program(COMPARE_PROG compare OPTIONAL)

add_executable(ssc_cpu_test
    ssc_cpu_test.cc
)
target_compile_features(ssc_cpu_test PRIVATE cxx_std_17)
add_test(NAME ssc_cpu_test COMMAND ssc_cpu_test)
set_tests_properties(ssc_cpu_test PROPERTIES
    LABELS "ssc;cpu"
    TIMEOUT 10
)

add_executable(log_atomicity_test
    log_atomicity_test.cc
    "${CMAKE_SOURCE_DIR}/src/log.cc"
)
target_compile_features(log_atomicity_test PRIVATE cxx_std_17)
target_include_directories(log_atomicity_test PRIVATE
    "${CMAKE_SOURCE_DIR}/src"
)
target_link_libraries(log_atomicity_test PRIVATE
    glm::glm
    Threads::Threads
)
add_test(NAME log_atomicity_test COMMAND log_atomicity_test)
set_tests_properties(log_atomicity_test PROPERTIES
    LABELS "ssc;cpu;logging"
    TIMEOUT 20
)

add_executable(options_cpu_test
    options_cpu_test.cc
)
target_compile_features(options_cpu_test PRIVATE cxx_std_17)
target_include_directories(options_cpu_test PRIVATE
    "${CMAKE_SOURCE_DIR}/src"
)
target_link_libraries(options_cpu_test PRIVATE
    tauray-core
)
add_test(NAME options_cpu_test COMMAND options_cpu_test)
set_tests_properties(options_cpu_test PROPERTIES
    LABELS "cpu;options;pt;restir"
    TIMEOUT 30
)

add_executable(pt_restir_sampling_cpu_test
    pt_restir_sampling_cpu_test.cc
)
target_compile_features(pt_restir_sampling_cpu_test PRIVATE cxx_std_17)
add_test(
    NAME pt_restir_sampling_cpu_test
    COMMAND pt_restir_sampling_cpu_test
)
set_tests_properties(pt_restir_sampling_cpu_test PROPERTIES
    LABELS "cpu;sampling;pt;restir"
    TIMEOUT 10
)

option(
    TAURAY_ENABLE_GPU_TESTS
    "Enable Tauray tests that require an available Vulkan ray-tracing GPU."
    OFF
)

if(TAURAY_ENABLE_GPU_TESTS)
    if(NOT PYTHON_PROG)
        message(FATAL_ERROR
            "TAURAY_ENABLE_GPU_TESTS requires a python3 interpreter."
        )
    endif()

    add_executable(ssc_mutation_gpu_test
        ssc_mutation_gpu_test.cc
    )
    add_executable(ssc_hide_lights_gpu_test
        ssc_hide_lights_gpu_test.cc
    )
    add_executable(restir_mutation_gpu_test
        restir_mutation_gpu_test.cc
    )
    target_compile_features(
        ssc_mutation_gpu_test PRIVATE cxx_std_17
    )
    target_link_libraries(
        ssc_mutation_gpu_test
        PRIVATE tauray-core SDL2::SDL2main
    )
    target_compile_features(
        ssc_hide_lights_gpu_test PRIVATE cxx_std_17
    )
    target_link_libraries(
        ssc_hide_lights_gpu_test
        PRIVATE tauray-core SDL2::SDL2main
    )
    target_include_directories(
        ssc_mutation_gpu_test
        PRIVATE "${CMAKE_SOURCE_DIR}/src"
    )
    target_include_directories(
        ssc_hide_lights_gpu_test
        PRIVATE "${CMAKE_SOURCE_DIR}/src"
    )
    target_compile_features(
        restir_mutation_gpu_test PRIVATE cxx_std_17
    )
    target_link_libraries(
        restir_mutation_gpu_test
        PRIVATE tauray-core SDL2::SDL2main
    )
    target_include_directories(
        restir_mutation_gpu_test
        PRIVATE "${CMAKE_SOURCE_DIR}/src"
    )

    add_test(NAME validate_pt_restir_numerics
        COMMAND "${PYTHON_PROG}"
            "${CMAKE_CURRENT_SOURCE_DIR}/validate_pt_restir_gpu.py"
            "--executable=$<TARGET_FILE:tauray>"
            "--mutation-executable=$<TARGET_FILE:restir_mutation_gpu_test>"
            "--output-directory=${CMAKE_BINARY_DIR}/pt-restir-gpu"
    )
    set_tests_properties(validate_pt_restir_numerics PROPERTIES
        LABELS "gpu;pt;restir;numerics"
        WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}"
        RESOURCE_LOCK tauray_gpu
        TIMEOUT 600
    )

    function(ssc_gpu_test name)
        add_test(NAME "${name}"
            COMMAND "${PYTHON_PROG}"
                "${CMAKE_CURRENT_SOURCE_DIR}/validate_ssc.py"
                "--executable=$<TARGET_FILE:tauray>"
                "--scene=${CMAKE_CURRENT_SOURCE_DIR}/test.glb"
                "--frames=4"
                "--width=65"
                "--height=67"
                "--strict-stats"
                "--extra-arg=--validation=on"
                ${ARGN}
            WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}"
        )
        set_tests_properties("${name}" PROPERTIES
            LABELS "ssc;gpu"
            RESOURCE_LOCK tauray_gpu
            TIMEOUT 240
        )
    endfunction()

    ssc_gpu_test(validate_ssc_default)
    ssc_gpu_test(validate_ssc_slots_1
        "--extra-arg=--ssc.slots=1"
        "--extra-arg=--ssc.target-density=1"
        "--extra-arg=--ssc.trace-mode=single"
        "--extra-arg=--ssc.shade-mode=single"
    )
    ssc_gpu_test(validate_ssc_slots_4
        "--extra-arg=--ssc.slots=4"
        "--extra-arg=--ssc.trace-mode=adaptive"
        "--extra-arg=--ssc.shade-mode=adaptive"
    )
    ssc_gpu_test(validate_ssc_slots_12_single_pass
        "--extra-arg=--ssc.slots=12"
        "--extra-arg=--ssc.reprojection-mode=single-pass"
    )
    ssc_gpu_test(validate_ssc_slots_16
        "--extra-arg=--ssc.slots=16"
        "--extra-arg=--ssc.trace-mode=multi"
        "--extra-arg=--ssc.shade-mode=multi"
    )
    ssc_gpu_test(validate_ssc_stereo
        "--extra-arg=--camera-grid=2,1,0.02,0"
        "--extra-arg=--ssc.stereo-mode=auto"
    )
    ssc_gpu_test(validate_ssc_animated
        "--generated-scene=animated"
        "--extra-arg=--animation"
    )
    ssc_gpu_test(validate_ssc_environment
        "--extra-arg=--envmap=${CMAKE_SOURCE_DIR}/docs/images/envmap_with.png"
    )
    ssc_gpu_test(validate_ssc_equirectangular
        "--extra-arg=--force-projection=equirectangular"
    )

    add_test(NAME validate_ssc_hide_lights
        COMMAND "${PYTHON_PROG}"
            "${CMAKE_CURRENT_SOURCE_DIR}/validate_ssc_hide_lights.py"
            "--executable=$<TARGET_FILE:ssc_hide_lights_gpu_test>"
        WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}"
    )
    set_tests_properties(validate_ssc_hide_lights PROPERTIES
        LABELS "ssc;gpu;ray-mask"
        RESOURCE_LOCK tauray_gpu
        TIMEOUT 360
    )

    add_test(NAME validate_ssc_runtime_mutation
        COMMAND "${PYTHON_PROG}"
            "${CMAKE_CURRENT_SOURCE_DIR}/validate_ssc_mutation.py"
            "--executable=$<TARGET_FILE:ssc_mutation_gpu_test>"
            "--scene=${CMAKE_CURRENT_SOURCE_DIR}/test.glb"
            "--envmap=${CMAKE_SOURCE_DIR}/docs/images/envmap_with.png"
        WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}"
    )
    set_tests_properties(validate_ssc_runtime_mutation PROPERTIES
        LABELS "ssc;gpu;mutation"
        RESOURCE_LOCK tauray_gpu
        TIMEOUT 300
    )

    add_test(NAME validate_ssc_500_frame_benchmark
        COMMAND "${PYTHON_PROG}"
            "${CMAKE_CURRENT_SOURCE_DIR}/run_ssc_benchmark_test.py"
            "--executable=$<TARGET_FILE:tauray>"
            "--scene=${CMAKE_CURRENT_SOURCE_DIR}/test.glb"
            "--working-directory=${CMAKE_SOURCE_DIR}"
        WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}"
    )
    set_tests_properties(validate_ssc_500_frame_benchmark PROPERTIES
        LABELS "ssc;gpu;benchmark"
        RESOURCE_LOCK tauray_gpu
        TIMEOUT 14400
    )
endif()

if(NOT MSVC)
    #message(SEND_ERROR ${PYTHON_PROG})
    function(renderer_test renderer stage tolerance)
        add_executable("${renderer}_crash"
            crash_test.cc
        )
        target_link_libraries(
            "${renderer}_crash"
            PUBLIC tauray-core SDL2::SDL2main
        )
        target_compile_definitions(
            "${renderer}_crash"
            PUBLIC "TEST_RENDERER=tr::${stage}"
        )
        target_include_directories(
            "${renderer}_crash"
            PUBLIC "${CMAKE_SOURCE_DIR}/src"
        )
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
