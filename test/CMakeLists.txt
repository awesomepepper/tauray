find_program(PYTHON_PROG NAMES python3 python OPTIONAL)
find_program(COMPARE_PROG compare OPTIONAL)

add_executable(pbrt_cpu_test pbrt_cpu_test.cc)
target_link_libraries(pbrt_cpu_test PUBLIC tauray-core ZLIB::ZLIB)
target_include_directories(pbrt_cpu_test PUBLIC "${CMAKE_SOURCE_DIR}/src")
add_test(NAME pbrt_cpu_test COMMAND pbrt_cpu_test WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})

add_executable(mitsuba_cpu_test mitsuba_cpu_test.cc)
target_link_libraries(mitsuba_cpu_test PUBLIC tauray-core)
target_include_directories(mitsuba_cpu_test PUBLIC "${CMAKE_SOURCE_DIR}/src")
add_test(NAME mitsuba_cpu_test COMMAND mitsuba_cpu_test WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})

add_executable(options_cpu_test options_cpu_test.cc)
target_link_libraries(options_cpu_test PUBLIC tauray-core)
target_include_directories(options_cpu_test PUBLIC "${CMAKE_SOURCE_DIR}/src")
add_test(NAME options_cpu_test COMMAND options_cpu_test WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})

add_executable(mrwskp_model_cpu_test mrwskp_model_cpu_test.cc)
target_link_libraries(mrwskp_model_cpu_test PUBLIC tauray-core)
target_include_directories(mrwskp_model_cpu_test PUBLIC "${CMAKE_SOURCE_DIR}/src")
add_test(NAME mrwskp_model_cpu_test COMMAND mrwskp_model_cpu_test
    WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})

if(TAURAY_ENABLE_OIDN AND WIN32 AND TAURAY_OIDN_RUNTIME_DIR)
    add_test(NAME oidn_runtime_deployment
        COMMAND ${CMAKE_COMMAND}
            -DOIDN_SOURCE_DIR=${TAURAY_OIDN_RUNTIME_DIR}
            -DOIDN_TARGET_DIR=$<TARGET_FILE_DIR:tauray>
            -P ${CMAKE_CURRENT_SOURCE_DIR}/check_oidn_runtime.cmake
        WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})
    set_tests_properties(oidn_runtime_deployment PROPERTIES LABELS oidn)
endif()

add_executable(stereo_v21_cpu_test stereo_v21_cpu_test.cc)
target_link_libraries(stereo_v21_cpu_test PUBLIC tauray-core)
target_include_directories(stereo_v21_cpu_test PUBLIC "${CMAKE_SOURCE_DIR}/src")
add_test(NAME stereo_v21_cpu_test COMMAND stereo_v21_cpu_test WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})

add_test(
    NAME stereo_v21_metrics_test
    COMMAND stereo-v21-metrics self-test
    WORKING_DIRECTORY ${CMAKE_SOURCE_DIR}
)

add_test(NAME stereo_v21_isolation
    COMMAND ${CMAKE_COMMAND}
        -DTAURAY_ROOT=${CMAKE_SOURCE_DIR}
        -P ${CMAKE_CURRENT_SOURCE_DIR}/check_stereo_v21_isolation.cmake
    WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})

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
add_test(NAME mitsuba_path_tracer_smoke
    COMMAND tauray --renderer=path-tracer --display=headless
        --headless=${CMAKE_BINARY_DIR}/mitsuba-path --filetype=none --frames=1
        --width=64 --height=64 ${CMAKE_CURRENT_SOURCE_DIR}/mitsuba/scene.xml
    WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})
add_test(NAME mitsuba_restir_smoke
    COMMAND tauray --renderer=restir --display=headless
        --headless=${CMAKE_BINARY_DIR}/mitsuba-restir --filetype=none --frames=2
        --width=64 --height=64 --max-ray-depth=3
        ${CMAKE_CURRENT_SOURCE_DIR}/mitsuba/scene.xml
    WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})
add_test(NAME pbrt_restir_smoke
    COMMAND tauray --renderer=restir --display=headless
        --headless=${CMAKE_BINARY_DIR}/pbrt-restir --filetype=none --frames=2
        --width=64 --height=64 --max-ray-depth=3
        ${CMAKE_CURRENT_SOURCE_DIR}/pbrt/features.pbrt
    WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})
if(TAURAY_ENABLE_LEGACY_STEREO)
    add_test(NAME pbrt_stereo_restir_smoke
        COMMAND tauray --preset=stereo-restir --display=headless
            --headless=${CMAKE_BINARY_DIR}/pbrt-stereo --filetype=none --frames=2
            --width=64 --height=64 --camera-grid=2,1,0.064,0
            --camera-recentering-distance=1
            ${CMAKE_CURRENT_SOURCE_DIR}/pbrt/features.pbrt
        WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})
endif()
add_test(NAME mitsuba_stereo_restir_v21_smoke
    COMMAND tauray --renderer=stereo-restir-v2.1 --display=headless
        --headless=${CMAKE_BINARY_DIR}/mitsuba-stereo-v21 --filetype=none --frames=2
        --width=64 --height=64 --camera-grid=2,1,0.064,0
        --camera-recentering-distance=1 --max-ray-depth=3
        --restir.shift-mapping-type=hybrid-shift
        ${CMAKE_CURRENT_SOURCE_DIR}/mitsuba/scene.xml
    WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})
endif()

if(TAURAY_ENABLE_GPU_TESTS)
    if(NOT PYTHON_PROG)
        message(FATAL_ERROR
            "TAURAY_ENABLE_GPU_TESTS requires Python for v2.1 validation")
    endif()

    set(PBRT_RESTIR_DELTA_GPU_ROOT
        "${CMAKE_BINARY_DIR}/pbrt-restir-delta-gpu")
    file(MAKE_DIRECTORY "${PBRT_RESTIR_DELTA_GPU_ROOT}")

    function(add_pbrt_restir_material_gpu_render name scene)
        set(prefix "${PBRT_RESTIR_DELTA_GPU_ROOT}/${name}_")
        set(fixture "pbrt_restir_${name}_output")
        add_test(NAME pbrt_restir_${name}_gpu
            COMMAND $<TARGET_FILE:tauray>
                --renderer=restir
                --display=headless
                --devices=0
                --width=32
                --height=32
                --frames=2
                --validation=on
                --rng-seed=17
                --accumulation=off
                --denoiser=none
                --max-ray-depth=3
                --restir.temporal-reuse=on
                --filetype=raw
                --headless=${prefix}
                ${ARGN}
                ${CMAKE_CURRENT_SOURCE_DIR}/pbrt/${scene}.pbrt
            WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})
        set_tests_properties(pbrt_restir_${name}_gpu PROPERTIES
            FIXTURES_SETUP ${fixture}
            LABELS "gpu;restir;pbrt"
            RESOURCE_LOCK tauray_gpu
            TIMEOUT 300)
    endfunction()

    add_pbrt_restir_material_gpu_render(
        delta_background restir_delta_background)
    add_pbrt_restir_material_gpu_render(
        delta_mirror_smoke restir_delta_mirror)
    add_pbrt_restir_material_gpu_render(
        delta_transmission_regression restir_delta_transmission)

    add_test(NAME pbrt_restir_delta_background_gpu_check
        COMMAND ${PYTHON_PROG}
            ${CMAKE_CURRENT_SOURCE_DIR}/validate_raw.py
            --prefix=${PBRT_RESTIR_DELTA_GPU_ROOT}/delta_background_
            --width=32
            --height=32
            --frames=2
            --require-visible
            --require-nonconstant
        WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})
    set_tests_properties(pbrt_restir_delta_background_gpu_check PROPERTIES
        FIXTURES_REQUIRED pbrt_restir_delta_background_output
        LABELS "gpu;restir;pbrt")

    add_test(NAME pbrt_restir_delta_mirror_smoke_gpu_check
        COMMAND ${PYTHON_PROG}
            ${CMAKE_CURRENT_SOURCE_DIR}/validate_raw.py
            --prefix=${PBRT_RESTIR_DELTA_GPU_ROOT}/delta_mirror_smoke_
            --width=32
            --height=32
            --frames=2
            --require-visible
            --require-nonconstant
        WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})
    set_tests_properties(pbrt_restir_delta_mirror_smoke_gpu_check PROPERTIES
        FIXTURES_REQUIRED pbrt_restir_delta_mirror_smoke_output
        LABELS "gpu;restir;pbrt")

    # This paired relation fails on b0ea199: on the audit GPU only 0.38% of
    # active transmission pixels matched the background, versus 99.44% after
    # the equal-IOR delta fix. The deliberately loose threshold compares two
    # renders from the same device and does not encode a vendor-specific hash.
    add_test(NAME pbrt_restir_delta_transmission_regression_gpu_check
        COMMAND ${PYTHON_PROG}
            ${CMAKE_CURRENT_SOURCE_DIR}/validate_raw.py
            --prefix=${PBRT_RESTIR_DELTA_GPU_ROOT}/delta_transmission_regression_
            --width=32
            --height=32
            --frames=2
            --require-visible
            --require-nonconstant
            --reference-prefix=${PBRT_RESTIR_DELTA_GPU_ROOT}/delta_background_
            --min-active-fraction=0.45
            --match-tolerance=0.0001
            --min-active-match-fraction=0.95
        WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})
    set_tests_properties(
        pbrt_restir_delta_transmission_regression_gpu_check PROPERTIES
        FIXTURES_REQUIRED
            "pbrt_restir_delta_background_output;pbrt_restir_delta_transmission_regression_output"
        LABELS "gpu;restir;pbrt")

    set(STEREO_V21_GPU_ROOT "${CMAKE_BINARY_DIR}/stereo-v21-gpu")
    set(STEREO_V21_GPU_NORMAL "${STEREO_V21_GPU_ROOT}/normal")
    set(STEREO_V21_GPU_REVERSE "${STEREO_V21_GPU_ROOT}/reverse")
    set(STEREO_V21_GPU_MATERIAL "${STEREO_V21_GPU_ROOT}/material")
    set(STEREO_V21_GPU_SURFACE_KEY "${STEREO_V21_GPU_ROOT}/surface-key")
    set(STEREO_V21_GPU_STATUS_ONLY "${STEREO_V21_GPU_ROOT}/status-only")
    file(MAKE_DIRECTORY
        "${STEREO_V21_GPU_ROOT}"
        "${STEREO_V21_GPU_NORMAL}"
        "${STEREO_V21_GPU_REVERSE}"
        "${STEREO_V21_GPU_MATERIAL}"
        "${STEREO_V21_GPU_SURFACE_KEY}"
        "${STEREO_V21_GPU_STATUS_ONLY}")

    set(STEREO_V21_GPU_COMMON
        --renderer=stereo-restir-v2.1
        --display=headless
        --devices=0
        --width=64
        --height=64
        --camera-grid=2,1,0.064,0
        --camera-grid-roll=0
        --frames=3
        --validation=on
        --rng-seed=17
        --accumulation=off
        --denoiser=none
        --max-ray-depth=3
        --restir.temporal-reuse=on
        --restir.shift-mapping-type=hybrid-shift
    )
    set(STEREO_V21_GPU_SCENE
        "${CMAKE_CURRENT_SOURCE_DIR}/pbrt/stereo_v21_depth_layers.pbrt")

    add_test(NAME stereo_v21_gpu_finite_spatial2
        COMMAND $<TARGET_FILE:tauray>
            ${STEREO_V21_GPU_COMMON}
            --camera-recentering-distance=3
            --restir.spatial-samples=2
            --stereo-restir-v21.stereo-reuse=on
            --stereo-restir-v21.stats-output=${STEREO_V21_GPU_NORMAL}/stats.jsonl
            --stereo-restir-v21.status-output=${STEREO_V21_GPU_NORMAL}/status
            --filetype=raw
            --headless=${STEREO_V21_GPU_NORMAL}/eye_
            ${STEREO_V21_GPU_SCENE}
        WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})
    set_tests_properties(stereo_v21_gpu_finite_spatial2 PROPERTIES
        FIXTURES_SETUP "stereo_v21_native_hash;stereo_v21_fusion_order"
        LABELS "gpu;stereo-v21"
        RESOURCE_LOCK tauray_gpu
        TIMEOUT 300)

    add_test(NAME stereo_v21_gpu_reuse_off
        COMMAND $<TARGET_FILE:tauray>
            ${STEREO_V21_GPU_COMMON}
            --camera-recentering-distance=3
            --restir.spatial-samples=2
            --stereo-restir-v21.stereo-reuse=off
            --stereo-restir-v21.stats-output=${STEREO_V21_GPU_ROOT}/reuse-off.jsonl
            --filetype=none
            --headless=${STEREO_V21_GPU_ROOT}/reuse-off-
            ${STEREO_V21_GPU_SCENE}
        WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})
    set_tests_properties(stereo_v21_gpu_reuse_off PROPERTIES
        FIXTURES_SETUP stereo_v21_native_hash
        LABELS "gpu;stereo-v21"
        RESOURCE_LOCK tauray_gpu
        TIMEOUT 300)

    add_test(NAME stereo_v21_gpu_reverse_fusion_order
        COMMAND $<TARGET_FILE:tauray>
            ${STEREO_V21_GPU_COMMON}
            --camera-recentering-distance=3
            --restir.spatial-samples=2
            --stereo-restir-v21.stereo-reuse=on
            --stereo-restir-v21.stats-output=${STEREO_V21_GPU_REVERSE}/stats.jsonl
            --filetype=raw
            --headless=${STEREO_V21_GPU_REVERSE}/eye_
            ${STEREO_V21_GPU_SCENE}
        WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})
    set_tests_properties(stereo_v21_gpu_reverse_fusion_order PROPERTIES
        ENVIRONMENT "TAURAY_STEREO_V21_REVERSE_FUSION_ORDER=1"
        FIXTURES_SETUP stereo_v21_fusion_order
        LABELS "gpu;stereo-v21"
        RESOURCE_LOCK tauray_gpu
        TIMEOUT 300)

    add_test(NAME stereo_v21_gpu_native_hash_check
        COMMAND ${PYTHON_PROG}
            ${CMAKE_CURRENT_SOURCE_DIR}/validate_stereo_v21.py
            --stats=${STEREO_V21_GPU_NORMAL}/stats.jsonl
            --stats-reference=${STEREO_V21_GPU_ROOT}/reuse-off.jsonl
            --expected-stats-frames=3
            --status-directory=${STEREO_V21_GPU_NORMAL}/status
            --width=64
            --height=64
        WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})
    set_tests_properties(stereo_v21_gpu_native_hash_check PROPERTIES
        FIXTURES_REQUIRED stereo_v21_native_hash
        LABELS "gpu;stereo-v21")

    foreach(STEREO_V21_AOV IN ITEMS material surface-key)
        string(REPLACE "-" "_" STEREO_V21_AOV_ID "${STEREO_V21_AOV}")
        string(TOUPPER "${STEREO_V21_AOV_ID}" STEREO_V21_AOV_DIRECTORY_ID)
        set(STEREO_V21_AOV_DIRECTORY
            "${STEREO_V21_GPU_${STEREO_V21_AOV_DIRECTORY_ID}}")
        add_test(NAME stereo_v21_gpu_${STEREO_V21_AOV_ID}_aov
            COMMAND $<TARGET_FILE:tauray>
                --renderer=${STEREO_V21_AOV}
                --display=headless
                --devices=0
                --width=64
                --height=64
                --frames=1
                --camera-grid=2,1,0.064,0
                --camera-recentering-distance=3
                --default-value=0
                --filetype=raw
                --headless=${STEREO_V21_AOV_DIRECTORY}/eye_
                ${STEREO_V21_GPU_SCENE}
            WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})
        set_tests_properties(
            stereo_v21_gpu_${STEREO_V21_AOV_ID}_aov PROPERTIES
            FIXTURES_SETUP stereo_v21_${STEREO_V21_AOV_ID}_aov
            LABELS "gpu;stereo-v21"
            RESOURCE_LOCK tauray_gpu
            TIMEOUT 300)

        add_test(NAME stereo_v21_gpu_${STEREO_V21_AOV_ID}_aov_check
            COMMAND ${PYTHON_PROG}
                ${CMAKE_CURRENT_SOURCE_DIR}/validate_stereo_v21.py
                --sequence=${STEREO_V21_AOV_DIRECTORY}
                --width=64
                --height=64
                --expected-frames=1
            WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})
        set_tests_properties(
            stereo_v21_gpu_${STEREO_V21_AOV_ID}_aov_check PROPERTIES
            FIXTURES_REQUIRED stereo_v21_${STEREO_V21_AOV_ID}_aov
            LABELS "gpu;stereo-v21")
    endforeach()

    add_test(NAME stereo_v21_gpu_status_only
        COMMAND $<TARGET_FILE:tauray>
            ${STEREO_V21_GPU_COMMON}
            --frames=1
            --camera-recentering-distance=3
            --restir.spatial-samples=2
            --stereo-restir-v21.stereo-reuse=on
            --stereo-restir-v21.status-output=${STEREO_V21_GPU_STATUS_ONLY}
            --filetype=none
            --headless=${STEREO_V21_GPU_ROOT}/status-only-
            ${STEREO_V21_GPU_SCENE}
        WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})
    set_tests_properties(stereo_v21_gpu_status_only PROPERTIES
        FIXTURES_SETUP stereo_v21_status_only
        LABELS "gpu;stereo-v21"
        RESOURCE_LOCK tauray_gpu
        TIMEOUT 300)

    add_test(NAME stereo_v21_gpu_status_only_check
        COMMAND ${PYTHON_PROG}
            ${CMAKE_CURRENT_SOURCE_DIR}/validate_stereo_v21.py
            --status-directory=${STEREO_V21_GPU_STATUS_ONLY}
            --expected-stats-frames=1
            --width=64
            --height=64
        WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})
    set_tests_properties(stereo_v21_gpu_status_only_check PROPERTIES
        FIXTURES_REQUIRED stereo_v21_status_only
        LABELS "gpu;stereo-v21")

    add_test(NAME stereo_v21_gpu_fusion_order_check
        COMMAND ${PYTHON_PROG}
            ${CMAKE_CURRENT_SOURCE_DIR}/validate_stereo_v21.py
            --sequence=${STEREO_V21_GPU_REVERSE}
            --reference=${STEREO_V21_GPU_NORMAL}
            --reference-frames=3
            --require-bitwise-reference
            --width=64
            --height=64
            --expected-frames=3
            --max-mse=0
            --stats=${STEREO_V21_GPU_REVERSE}/stats.jsonl
            --stats-reference=${STEREO_V21_GPU_NORMAL}/stats.jsonl
            --expected-stats-frames=3
            --require-fallback-coverage
            --require-opposite-fusion-order
        WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})
    set_tests_properties(stereo_v21_gpu_fusion_order_check PROPERTIES
        FIXTURES_REQUIRED stereo_v21_fusion_order
        LABELS "gpu;stereo-v21")

    function(add_stereo_v21_gpu_smoke name)
        add_test(NAME ${name}
            COMMAND $<TARGET_FILE:tauray>
                ${STEREO_V21_GPU_COMMON}
                ${ARGN}
                --filetype=none
                --headless=${STEREO_V21_GPU_ROOT}/${name}-
                ${STEREO_V21_GPU_SCENE}
            WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})
        set_tests_properties(${name} PROPERTIES
            LABELS "gpu;stereo-v21"
            RESOURCE_LOCK tauray_gpu
            TIMEOUT 300)
    endfunction()

    add_stereo_v21_gpu_smoke(stereo_v21_gpu_spatial0
        --camera-recentering-distance=3
        --restir.spatial-samples=0
        --stereo-restir-v21.stereo-reuse=on)
    add_stereo_v21_gpu_smoke(stereo_v21_gpu_infinite_d
        --restir.spatial-samples=2
        --stereo-restir-v21.stereo-reuse=on)
    add_stereo_v21_gpu_smoke(stereo_v21_gpu_taa
        --camera-recentering-distance=3
        --restir.spatial-samples=2
        --taa.sequence-length=8
        --stereo-restir-v21.stereo-reuse=on)

    if(TAURAY_ENABLE_NRD)
        set(NRD_GPU_ROOT "${CMAKE_BINARY_DIR}/nrd-gpu")
        set(NRD_GPU_PREFIX "${NRD_GPU_ROOT}/frame_")
        file(MAKE_DIRECTORY "${NRD_GPU_ROOT}")

        add_test(NAME nrd_gpu_relax
            COMMAND $<TARGET_FILE:tauray>
                --renderer=restir
                --display=headless
                --devices=0
                --width=64
                --height=64
                --frames=4
                --validation=on
                --rng-seed=17
                --accumulation=off
                --denoiser=nrd
                --max-ray-depth=3
                --restir.temporal-reuse=on
                --restir.spatial-samples=2
                --restir.assume-unchanged-acceleration-structures=on
                --taa.sequence-length=8
                --filetype=raw
                --headless=${NRD_GPU_PREFIX}
                ${STEREO_V21_GPU_SCENE}
            WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})
        set_tests_properties(nrd_gpu_relax PROPERTIES
            FIXTURES_SETUP nrd_gpu_output
            LABELS "gpu;nrd"
            RESOURCE_LOCK tauray_gpu
            TIMEOUT 300)

        add_test(NAME nrd_gpu_relax_check
            COMMAND ${PYTHON_PROG}
                ${CMAKE_CURRENT_SOURCE_DIR}/validate_raw.py
                --prefix=${NRD_GPU_PREFIX}
                --width=64
                --height=64
                --frames=4
                --tonemapped
                --require-nonconstant
            WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})
        set_tests_properties(nrd_gpu_relax_check PROPERTIES
            FIXTURES_REQUIRED nrd_gpu_output
            LABELS "gpu;nrd")
    endif()

    if(TAURAY_ENABLE_OIDN)
        set(OIDN_GPU_ROOT "${CMAKE_BINARY_DIR}/oidn-gpu")
        set(OIDN_GPU_REFERENCE "${OIDN_GPU_ROOT}/reference/frame_")
        set(OIDN_GPU_CPU "${OIDN_GPU_ROOT}/cpu/frame_")
        set(OIDN_GPU_AUTO "${OIDN_GPU_ROOT}/auto/frame_")
        file(MAKE_DIRECTORY
            "${OIDN_GPU_ROOT}/reference"
            "${OIDN_GPU_ROOT}/cpu"
            "${OIDN_GPU_ROOT}/auto"
            "${OIDN_GPU_ROOT}/fallback"
            "${OIDN_GPU_ROOT}/dual-restir"
            "${OIDN_GPU_ROOT}/dual-restir-hybrid")

        set(OIDN_GPU_COMMON
            --display=headless
            --devices=0
            --width=64
            --height=64
            --frames=2
            --validation=on
            --rng-seed=17
            --accumulation=off
            --max-ray-depth=3
            --restir.temporal-reuse=on
            --restir.spatial-samples=2
            --restir.assume-unchanged-acceleration-structures=on)

        function(add_oidn_gpu_output name fixture prefix)
            add_test(NAME ${name}
                COMMAND $<TARGET_FILE:tauray>
                    ${OIDN_GPU_COMMON}
                    ${ARGN}
                    --filetype=raw
                    --headless=${prefix}
                    ${STEREO_V21_GPU_SCENE}
                WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})
            set_tests_properties(${name} PROPERTIES
                FIXTURES_SETUP ${fixture}
                LABELS "gpu;oidn"
                RESOURCE_LOCK tauray_gpu
                TIMEOUT 300)
        endfunction()

        add_oidn_gpu_output(
            oidn_gpu_reference oidn_reference "${OIDN_GPU_REFERENCE}"
            --renderer=restir --denoiser=none)
        add_oidn_gpu_output(
            oidn_gpu_cpu oidn_cpu "${OIDN_GPU_CPU}"
            --renderer=restir --denoiser=oidn
            --oidn.device=cpu --oidn.quality=balanced)
        add_oidn_gpu_output(
            oidn_gpu_auto oidn_auto "${OIDN_GPU_AUTO}"
            --renderer=restir --denoiser=oidn
            --oidn.device=auto --oidn.quality=balanced)
        set_tests_properties(oidn_gpu_cpu PROPERTIES
            PASS_REGULAR_EXPRESSION "CPU staging")
        set_tests_properties(oidn_gpu_auto PROPERTIES
            PASS_REGULAR_EXPRESSION
                "CUDA/Vulkan zero-copy|falling back to CPU staging")

        add_test(NAME oidn_gpu_output_check
            COMMAND ${PYTHON_PROG}
                ${CMAKE_CURRENT_SOURCE_DIR}/validate_oidn.py
                --reference-prefix=${OIDN_GPU_REFERENCE}
                --cpu-prefix=${OIDN_GPU_CPU}
                --auto-prefix=${OIDN_GPU_AUTO}
                --width=64
                --height=64
                --frames=2
                --max-backend-delta=0.03
                --max-mean-backend-delta=0.001
            WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})
        set_tests_properties(oidn_gpu_output_check PROPERTIES
            FIXTURES_REQUIRED "oidn_reference;oidn_cpu;oidn_auto"
            LABELS "gpu;oidn")

        foreach(OIDN_DUAL_RENDERER IN ITEMS restir restir-hybrid)
            string(REPLACE "-" "_" OIDN_DUAL_ID "${OIDN_DUAL_RENDERER}")
            add_test(NAME oidn_gpu_cpu_dual_${OIDN_DUAL_ID}
                COMMAND $<TARGET_FILE:tauray>
                    ${OIDN_GPU_COMMON}
                    --renderer=${OIDN_DUAL_RENDERER}
                    --camera-grid=2,1,0.064,0
                    --camera-recentering-distance=3
                    --denoiser=oidn
                    --oidn.device=cpu
                    --filetype=raw
                    --headless=${OIDN_GPU_ROOT}/dual-${OIDN_DUAL_RENDERER}/frame_
                    ${STEREO_V21_GPU_SCENE}
                WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})
            set_tests_properties(
                oidn_gpu_cpu_dual_${OIDN_DUAL_ID} PROPERTIES
                LABELS "gpu;oidn"
                RESOURCE_LOCK tauray_gpu
                TIMEOUT 300)
        endforeach()

        add_test(NAME oidn_gpu_auto_fallback
            COMMAND $<TARGET_FILE:tauray>
                ${OIDN_GPU_COMMON}
                --renderer=restir
                --denoiser=oidn
                --oidn.device=auto
                --filetype=raw
                --headless=${OIDN_GPU_ROOT}/fallback/frame_
                ${STEREO_V21_GPU_SCENE}
            WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})
        set_tests_properties(oidn_gpu_auto_fallback PROPERTIES
            ENVIRONMENT "TAURAY_OIDN_DISABLE_CUDA_INTEROP=1"
            PASS_REGULAR_EXPRESSION "falling back to CPU staging"
            LABELS "gpu;oidn"
            RESOURCE_LOCK tauray_gpu
            TIMEOUT 300)

        add_test(NAME oidn_gpu_explicit_cuda_unavailable
            COMMAND ${CMAKE_COMMAND}
                -DTAURAY_EXECUTABLE=$<TARGET_FILE:tauray>
                -DOIDN_SCENE=${STEREO_V21_GPU_SCENE}
                -P ${CMAKE_CURRENT_SOURCE_DIR}/check_oidn_cuda_failure.cmake
            WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})
        set_tests_properties(oidn_gpu_explicit_cuda_unavailable PROPERTIES
            LABELS "gpu;oidn"
            RESOURCE_LOCK tauray_gpu
            TIMEOUT 300)
    endif()
endif()

if(NOT MSVC)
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
