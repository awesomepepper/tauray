if(NOT DEFINED TAURAY_EXECUTABLE OR NOT EXISTS "${TAURAY_EXECUTABLE}")
    message(FATAL_ERROR "Tauray executable is missing: ${TAURAY_EXECUTABLE}")
endif()
if(NOT DEFINED OIDN_SCENE OR NOT EXISTS "${OIDN_SCENE}")
    message(FATAL_ERROR "OIDN test scene is missing: ${OIDN_SCENE}")
endif()

execute_process(
    COMMAND ${CMAKE_COMMAND} -E env
        TAURAY_OIDN_DISABLE_CUDA_INTEROP=1
        "${TAURAY_EXECUTABLE}"
        --renderer=restir
        --display=headless
        --devices=0
        --width=64
        --height=64
        --frames=2
        --denoiser=oidn
        --oidn.device=cuda
        --filetype=raw
        --headless=${CMAKE_CURRENT_BINARY_DIR}/oidn-explicit-cuda/frame_
        "${OIDN_SCENE}"
    RESULT_VARIABLE TAURAY_RESULT
    OUTPUT_VARIABLE TAURAY_STDOUT
    ERROR_VARIABLE TAURAY_STDERR)

set(TAURAY_OUTPUT "${TAURAY_STDOUT}\n${TAURAY_STDERR}")
if(TAURAY_RESULT EQUAL 0)
    message(FATAL_ERROR "Explicit CUDA unexpectedly succeeded:\n${TAURAY_OUTPUT}")
endif()
if(NOT TAURAY_OUTPUT MATCHES
   "disabled by TAURAY_OIDN_DISABLE_CUDA_INTEROP|implemented only on Windows")
    message(FATAL_ERROR
        "Explicit CUDA failed without the expected diagnostic:\n${TAURAY_OUTPUT}")
endif()

message(STATUS "Explicit CUDA correctly failed: ${TAURAY_RESULT}")
