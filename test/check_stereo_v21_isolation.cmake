if(NOT DEFINED TAURAY_ROOT)
    message(FATAL_ERROR "TAURAY_ROOT is required")
endif()

file(GLOB V21_FILES LIST_DIRECTORIES FALSE
    "${TAURAY_ROOT}/src/stereo_restir_v21*.cc"
    "${TAURAY_ROOT}/src/stereo_restir_v21*.hh"
    "${TAURAY_ROOT}/shader/stereo_restir_v21*.comp"
    "${TAURAY_ROOT}/shader/stereo_restir_v21*.glsl"
)

# These tokens name the legacy forked implementations. The v2.1 implementation
# may only compose the generic restir_stage/restir shaders and common stages.
set(FORBIDDEN_LEGACY_TOKENS
    "stereo_restir_stage"
    "stereo_restir_renderer"
    "stereo_restir_v2_"
    "stereo_restir_temporal"
)

foreach(FILE_PATH IN LISTS V21_FILES)
    file(READ "${FILE_PATH}" CONTENTS)
    foreach(TOKEN IN LISTS FORBIDDEN_LEGACY_TOKENS)
        string(FIND "${CONTENTS}" "${TOKEN}" TOKEN_POSITION)
        if(NOT TOKEN_POSITION EQUAL -1)
            file(RELATIVE_PATH RELATIVE_FILE "${TAURAY_ROOT}" "${FILE_PATH}")
            message(FATAL_ERROR
                "${RELATIVE_FILE} references forbidden legacy token '${TOKEN}'")
        endif()
    endforeach()
endforeach()

list(LENGTH V21_FILES V21_FILE_COUNT)
message(STATUS "Stereo ReSTIR v2.1 isolation checked ${V21_FILE_COUNT} files")
