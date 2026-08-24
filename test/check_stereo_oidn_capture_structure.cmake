file(READ "${TAURAY_ROOT}/src/stereo_restir_v21_renderer.cc" RENDERER_SOURCE)
file(READ "${TAURAY_ROOT}/src/stereo_oidn_capture_stage.cc" CAPTURE_SOURCE)
file(READ "${TAURAY_ROOT}/src/stereo_oidn_geometry_math.hh" GEOMETRY_CONTRACT)
file(READ "${TAURAY_ROOT}/shader/stereo_oidn_capture.comp" CAPTURE_SHADER)
file(READ "${TAURAY_ROOT}/shader/stereo_restir_v21_fusion.comp" FUSION_SHADER)
file(READ "${TAURAY_ROOT}/shader/stereo_restir_v21_confidence.comp" CONFIDENCE_SHADER)
file(READ "${TAURAY_ROOT}/src/stereo_restir_v21_stage.cc" FUSION_SOURCE)

string(FIND "${RENDERER_SOURCE}" "deps = stereo->run(deps);" STEREO_POS)
string(FIND "${RENDERER_SOURCE}" "deps = capture->run(deps);" CAPTURE_POS)
string(FIND "${RENDERER_SOURCE}" "deps = wskp->run(deps);" WSKP_POS)
string(FIND "${RENDERER_SOURCE}" "deps = tonemap->run(deps);" TONEMAP_POS)
if(STEREO_POS EQUAL -1 OR CAPTURE_POS EQUAL -1 OR
   WSKP_POS EQUAL -1 OR TONEMAP_POS EQUAL -1)
    message(FATAL_ERROR "Stereo OIDN capture pipeline stages are missing")
endif()
if(NOT STEREO_POS LESS CAPTURE_POS OR
   NOT CAPTURE_POS LESS WSKP_POS OR
   NOT WSKP_POS LESS TONEMAP_POS)
    message(FATAL_ERROR
        "Stereo OIDN capture must run after stereo and before WSKP/tonemap")
endif()

string(FIND "${RENDERER_SOURCE}"
    "if(this->opt.capture_options)" CAPTURE_CONSTRUCTION_POS)
if(CAPTURE_CONSTRUCTION_POS EQUAL -1)
    message(FATAL_ERROR "Stereo OIDN capture is not independently constructed")
endif()

file(READ "${TAURAY_ROOT}/src/tauray.cc" TAURAY_SOURCE)
string(FIND "${TAURAY_SOURCE}"
    "--stereo-oidn capture options require" CAPTURE_RENDERER_GUARD_POS)
if(CAPTURE_RENDERER_GUARD_POS EQUAL -1)
    message(FATAL_ERROR
        "Stereo OIDN capture options must reject unsupported renderers")
endif()
string(FIND "${RENDERER_SOURCE}"
    "std::vector<render_target> display" STEREO_BLOCK_END_POS)
if(STEREO_BLOCK_END_POS EQUAL -1 OR
   NOT STEREO_BLOCK_END_POS LESS CAPTURE_CONSTRUCTION_POS)
    message(FATAL_ERROR
        "Stereo OIDN capture construction must be outside the stereo-reuse block")
endif()

foreach(REQUIRED_SHADER_TOKEN IN ITEMS
    "image2DArray in_beauty"
    "image2DArray in_flat_normal"
    "uimage2DArray in_surface_key"
    "gl_GlobalInvocationID.z")
    string(FIND "${CAPTURE_SHADER}" "${REQUIRED_SHADER_TOKEN}" TOKEN_POS)
    if(TOKEN_POS EQUAL -1)
        message(FATAL_ERROR
            "Stereo OIDN capture shader lacks ${REQUIRED_SHADER_TOKEN}")
    endif()
endforeach()

string(FIND "${FUSION_SHADER}"
    "imageStore(out_color, p, vec4(sc.diffuse, total_confidence));"
    CONFIDENCE_CARRY_POS)
string(FIND "${CONFIDENCE_SHADER}"
    "imageStore(confidence_tex, p, vec4(color.a));"
    CONFIDENCE_WRITE_POS)
string(FIND "${FUSION_SOURCE}"
    "dispatch_confidence_commit(cmd, 0);" CONFIDENCE_DISPATCH_POS)
string(FIND "${FUSION_SHADER}" "binding = 32" EXCESS_BINDING_POS)
if(CONFIDENCE_CARRY_POS EQUAL -1 OR CONFIDENCE_WRITE_POS EQUAL -1 OR
   CONFIDENCE_DISPATCH_POS EQUAL -1 OR NOT EXCESS_BINDING_POS EQUAL -1)
    message(FATAL_ERROR
        "Stereo OIDN confidence must match fused beauty without exceeding "
        "the 32-push-descriptor limit")
endif()

foreach(REQUIRED_SOURCE_TOKEN IN ITEMS
    "dev->logical.waitIdle();"
    "consume(i);"
    "\"git_commit\""
    "\"stereo_reuse\""
    "\"runtime_camera_created\""
    "validate_manifest_contract(manifest);")
    string(FIND "${CAPTURE_SOURCE}" "${REQUIRED_SOURCE_TOKEN}" TOKEN_POS)
    if(TOKEN_POS EQUAL -1)
        message(FATAL_ERROR
            "Stereo OIDN capture stage lacks ${REQUIRED_SOURCE_TOKEN}")
    endif()
endforeach()

foreach(REQUIRED_GEOMETRY_TOKEN IN ITEMS
    "make_validated_footprint"
    "same_surface"
    "resolve_center_depth"
    "pyramid_extent")
    string(FIND "${GEOMETRY_CONTRACT}" "${REQUIRED_GEOMETRY_TOKEN}" TOKEN_POS)
    if(TOKEN_POS EQUAL -1)
        message(FATAL_ERROR
            "Stereo OIDN geometry contract lacks ${REQUIRED_GEOMETRY_TOKEN}")
    endif()
endforeach()
