cmake_minimum_required(VERSION 3.24)
project(BioComputeRDNA VERSION 0.9.6 LANGUAGES CXX)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
# The Apex Vulkan runtime (everything up to the unified backend section) is unchanged and built
# by default. OFF builds only the unified backend tools, e.g. a DX11-only build without the SDK.
option(BIOCOMPUTE_APEX_VULKAN "Build the Apex Vulkan runtime, shaders and tests" ON)
if(BIOCOMPUTE_APEX_VULKAN)
find_package(Vulkan REQUIRED COMPONENTS glslc)
add_custom_command(OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/matmul.spv"
  COMMAND Vulkan::glslc -O "${CMAKE_CURRENT_SOURCE_DIR}/shaders/matmul.comp" -o "${CMAKE_CURRENT_BINARY_DIR}/matmul.spv"
  DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/shaders/matmul.comp" VERBATIM)
add_custom_target(shaders ALL DEPENDS "${CMAKE_CURRENT_BINARY_DIR}/matmul.spv")
add_executable(biocompute src/main.cpp)
target_link_libraries(biocompute PRIVATE Vulkan::Vulkan)
add_dependencies(biocompute shaders)
enable_testing()
foreach(N 1 15 16 17 256 257)
  add_test(NAME gemm_${N} COMMAND biocompute ${N} "${CMAKE_CURRENT_BINARY_DIR}/matmul.spv" 0)
endforeach()

# New device-local runtime; retain original executable as the v0.1 baseline.
foreach(SHADER gemm_rect pack neural gemm_half train)
  add_custom_command(OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/${SHADER}.spv"
    COMMAND Vulkan::glslc --target-env=vulkan1.1 -O "${CMAKE_CURRENT_SOURCE_DIR}/shaders/${SHADER}.comp" -o "${CMAKE_CURRENT_BINARY_DIR}/${SHADER}.spv"
    DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/shaders/${SHADER}.comp" VERBATIM)
  list(APPEND ENGINE_SHADERS "${CMAKE_CURRENT_BINARY_DIR}/${SHADER}.spv")
endforeach()
add_custom_target(engine_shaders ALL DEPENDS ${ENGINE_SHADERS})
add_executable(biocompute_engine src/engine.cpp)
target_link_libraries(biocompute_engine PRIVATE Vulkan::Vulkan)
add_dependencies(biocompute_engine engine_shaders)
foreach(MODE gemm packed neural)
  foreach(SHAPE "1,1,1" "15,17,19" "33,65,31" "64,64,64" "3,257,5")
    string(REPLACE "," ";" DIMS "${SHAPE}")
    string(REPLACE "," "_" LABEL "${SHAPE}")
    add_test(NAME ${MODE}_${LABEL} COMMAND biocompute_engine ${MODE} ${DIMS} "${CMAKE_CURRENT_BINARY_DIR}" 0)
  endforeach()
endforeach()
add_test(NAME invalid_shape COMMAND biocompute_engine gemm 0 4 4 "${CMAKE_CURRENT_BINARY_DIR}" 0)
set_tests_properties(invalid_shape PROPERTIES WILL_FAIL TRUE)
add_test(NAME device_copy COMMAND biocompute_engine copy 257 259 1 "${CMAKE_CURRENT_BINARY_DIR}" 0)
foreach(SHAPE "15,17,19" "33,65,31")
  string(REPLACE "," ";" DIMS "${SHAPE}")
  string(REPLACE "," "_" LABEL "${SHAPE}")
  add_test(NAME native_${LABEL} COMMAND biocompute_engine native ${DIMS} "${CMAKE_CURRENT_BINARY_DIR}" 0)
  set_tests_properties(native_${LABEL} PROPERTIES SKIP_RETURN_CODE 77)
endforeach()

add_executable(biocompute_train src/train.cpp)
target_link_libraries(biocompute_train PRIVATE Vulkan::Vulkan)
add_dependencies(biocompute_train engine_shaders)
add_library(biocompute_linear SHARED src/linear_api.cpp)
target_link_libraries(biocompute_linear PRIVATE Vulkan::Vulkan)
add_dependencies(biocompute_linear engine_shaders)
add_test(NAME training_adamw COMMAND biocompute_train "${CMAKE_CURRENT_BINARY_DIR}" 0 40)
find_package(Python3 COMPONENTS Interpreter)
if(Python3_Interpreter_FOUND)
  add_test(NAME linear_abi COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_linear_abi.py" "$<TARGET_FILE:biocompute_linear>" "${CMAKE_CURRENT_BINARY_DIR}")
endif()

# v0.7 optional GEMM variants, built from a common shader with fixed tile sizes.
foreach(TILE 16 32 64)
  foreach(HALF 0 1)
    set(NAME "gemm_tuned${TILE}")
    if(HALF)
      string(APPEND NAME "_half")
    endif()
    add_custom_command(OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/${NAME}.spv"
      COMMAND Vulkan::glslc --target-env=vulkan1.1 -O -DTILE_M=${TILE} -DNATIVE_HALF=${HALF}
        "${CMAKE_CURRENT_SOURCE_DIR}/shaders/gemm_tuned.comp" -o "${CMAKE_CURRENT_BINARY_DIR}/${NAME}.spv"
      DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/shaders/gemm_tuned.comp" VERBATIM)
    list(APPEND TUNED_SHADERS "${CMAKE_CURRENT_BINARY_DIR}/${NAME}.spv")
  endforeach()
endforeach()
add_custom_target(tuned_shaders ALL DEPENDS ${TUNED_SHADERS})
add_executable(biocompute_tune src/tune.cpp)
target_link_libraries(biocompute_tune PRIVATE Vulkan::Vulkan)
add_dependencies(biocompute_tune engine_shaders tuned_shaders)
foreach(MODE fp32 packed native)
  foreach(SHAPE "1,1,1" "33,65,31" "64,96,64" "3,257,5")
    string(REPLACE "," ";" DIMS "${SHAPE}")
    string(REPLACE "," "_" LABEL "${SHAPE}")
    add_test(NAME tune_${MODE}_${LABEL} COMMAND biocompute_tune ${MODE} ${DIMS} "${CMAKE_CURRENT_BINARY_DIR}" 0 auto 3)
    set_tests_properties(tune_${MODE}_${LABEL} PROPERTIES SKIP_RETURN_CODE 77)
  endforeach()
endforeach()
add_test(NAME tune_bias_relu COMMAND biocompute_tune fp32 37 53 29 "${CMAKE_CURRENT_BINARY_DIR}" 0 auto 3 relu)
add_test(NAME tune_packed_bias COMMAND biocompute_tune packed 17 35 9 "${CMAKE_CURRENT_BINARY_DIR}" 0 auto 3 bias)

# v0.8 bandwidth profiling and reproducible benchmark smoke.
add_executable(biocompute_bandwidth src/bandwidth.cpp)
target_link_libraries(biocompute_bandwidth PRIVATE Vulkan::Vulkan)
add_dependencies(biocompute_bandwidth engine_shaders)
add_test(NAME bandwidth_1MiB COMMAND biocompute_bandwidth 1 "${CMAKE_CURRENT_BINARY_DIR}" 0 3)
add_test(NAME bandwidth_invalid COMMAND biocompute_bandwidth 0 "${CMAKE_CURRENT_BINARY_DIR}" 0 3)
set_tests_properties(bandwidth_invalid PROPERTIES WILL_FAIL TRUE)

# v0.9 streaming bandwidth laboratory.
foreach(VECTOR 0 1)
  if(VECTOR)
    set(NAME stream_vector)
  else()
    set(NAME stream_scalar)
  endif()
  add_custom_command(OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/${NAME}.spv"
    COMMAND Vulkan::glslc --target-env=vulkan1.1 -O -DVECTOR=${VECTOR}
      "${CMAKE_CURRENT_SOURCE_DIR}/shaders/stream_copy.comp" -o "${CMAKE_CURRENT_BINARY_DIR}/${NAME}.spv"
    DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/shaders/stream_copy.comp" VERBATIM)
  list(APPEND STREAM_SHADERS "${CMAKE_CURRENT_BINARY_DIR}/${NAME}.spv")
endforeach()
add_custom_target(stream_shaders ALL DEPENDS ${STREAM_SHADERS})
add_dependencies(biocompute_tune stream_shaders)
add_executable(biocompute_stream src/stream.cpp)
target_link_libraries(biocompute_stream PRIVATE Vulkan::Vulkan)
add_dependencies(biocompute_stream engine_shaders tuned_shaders stream_shaders)
foreach(MODE transfer scalar vector)
  add_test(NAME stream_${MODE} COMMAND biocompute_stream ${MODE} 1 "${CMAKE_CURRENT_BINARY_DIR}" 0 3 4 64)
endforeach()
add_test(NAME stream_vector_odd_pass COMMAND biocompute_stream vector 1 "${CMAKE_CURRENT_BINARY_DIR}" 0 3 3 17)
add_test(NAME stream_invalid COMMAND biocompute_stream vector 0 "${CMAKE_CURRENT_BINARY_DIR}" 0 3 4 64)
set_tests_properties(stream_invalid PROPERTIES WILL_FAIL TRUE)
foreach(MODE fp32 packed native)
  add_test(NAME sustained_${MODE} COMMAND biocompute_tune ${MODE} 65 97 31 "${CMAKE_CURRENT_BINARY_DIR}" 0 auto 3 relu 4 0)
  set_tests_properties(sustained_${MODE} PROPERTIES SKIP_RETURN_CODE 77)
endforeach()
foreach(WAVE 32 64)
  add_test(NAME subgroup_${WAVE} COMMAND biocompute_tune fp32 65 97 31 "${CMAKE_CURRENT_BINARY_DIR}" 0 auto 3 plain 2 ${WAVE})
  set_tests_properties(subgroup_${WAVE} PROPERTIES SKIP_RETURN_CODE 77)
endforeach()
add_test(NAME subgroup_invalid COMMAND biocompute_tune fp32 16 16 16 "${CMAKE_CURRENT_BINARY_DIR}" 0 auto 3 plain 1 16)
set_tests_properties(subgroup_invalid PROPERTIES WILL_FAIL TRUE)

# v0.9.1 endurance timing and reporting regressions.
add_executable(biocompute_endurance src/endurance.cpp)
target_link_libraries(biocompute_endurance PRIVATE Vulkan::Vulkan)
add_dependencies(biocompute_endurance engine_shaders tuned_shaders stream_shaders)
foreach(MODE fp32 packed native)
  add_test(NAME endurance_${MODE} COMMAND biocompute_endurance ${MODE} 33 65 31 "${CMAKE_CURRENT_BINARY_DIR}" 0 2 1 0 4)
  set_tests_properties(endurance_${MODE} PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 30)
endforeach()
add_test(NAME endurance_invalid COMMAND biocompute_endurance fp32 33 65 31 "${CMAKE_CURRENT_BINARY_DIR}" 0 2 0 0 4)
set_tests_properties(endurance_invalid PROPERTIES WILL_FAIL TRUE)
if(Python3_Interpreter_FOUND)
  add_test(NAME endurance_report_unit COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_endurance_report.py")
endif()

# v0.9.2 architecture tuning candidates. Preserve original variant IDs.
foreach(DEPTH 8 32)
  foreach(HALF 0 1)
    set(NAME gemm_depth${DEPTH})
    if(HALF)
      string(APPEND NAME "_half")
    endif()
    add_custom_command(OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/${NAME}.spv"
      COMMAND Vulkan::glslc --target-env=vulkan1.1 -O -DDEPTH=${DEPTH} -DNATIVE_HALF=${HALF}
      "${CMAKE_CURRENT_SOURCE_DIR}/shaders/gemm_depth.comp" -o "${CMAKE_CURRENT_BINARY_DIR}/${NAME}.spv"
      DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/shaders/gemm_depth.comp" VERBATIM)
    list(APPEND ARCH_SHADERS "${CMAKE_CURRENT_BINARY_DIR}/${NAME}.spv")
  endforeach()
endforeach()
add_custom_command(OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/gemm_vector16.spv"
  COMMAND Vulkan::glslc --target-env=vulkan1.1 -O -DVECTOR_FP32=1
  "${CMAKE_CURRENT_SOURCE_DIR}/shaders/gemm_depth.comp" -o "${CMAKE_CURRENT_BINARY_DIR}/gemm_vector16.spv"
  DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/shaders/gemm_depth.comp" VERBATIM)
add_custom_target(arch_shaders ALL DEPENDS ${ARCH_SHADERS} "${CMAKE_CURRENT_BINARY_DIR}/gemm_vector16.spv")
foreach(TARGET biocompute_tune biocompute_stream biocompute_endurance)
  add_dependencies(${TARGET} arch_shaders)
endforeach()
add_test(NAME arch_vector_aligned COMMAND biocompute_tune fp32 37 68 36 "${CMAKE_CURRENT_BINARY_DIR}" 0 vector16 3 relu)
add_test(NAME arch_vector_unaligned COMMAND biocompute_tune fp32 37 67 35 "${CMAKE_CURRENT_BINARY_DIR}" 0 vector16 3)
set_tests_properties(arch_vector_unaligned PROPERTIES WILL_FAIL TRUE)
add_test(NAME arch_vector_wrong_precision COMMAND biocompute_tune packed 37 68 36 "${CMAKE_CURRENT_BINARY_DIR}" 0 vector16 3)
set_tests_properties(arch_vector_wrong_precision PROPERTIES WILL_FAIL TRUE)
foreach(DEPTH 8 32)
  add_test(NAME arch_depth${DEPTH}_odd COMMAND biocompute_tune fp32 33 65 31 "${CMAKE_CURRENT_BINARY_DIR}" 0 depth${DEPTH} 3)
endforeach()

if(Python3_Interpreter_FOUND)
  add_test(NAME arch_tuning_unit COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_tune_arch.py")
endif()

# Apex: 3 depths x 3 workgroup sizes x 2 layouts x 3 precisions = 54 shaders.
foreach(DEPTH 8 16 32)
  foreach(WY 4 8 16)
    foreach(SW 0 1)
      foreach(PREC 0 1 2)
        set(NAME apex_d${DEPTH}_y${WY}_s${SW}_p${PREC})
        add_custom_command(OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/${NAME}.spv"
          COMMAND Vulkan::glslc --target-env=vulkan1.1 -O -DDEPTH=${DEPTH} -DWG_Y=${WY} -DSWIZZLE=${SW} -DPREC=${PREC}
          "${CMAKE_CURRENT_SOURCE_DIR}/shaders/apex_gemm.comp" -o "${CMAKE_CURRENT_BINARY_DIR}/${NAME}.spv"
          DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/shaders/apex_gemm.comp" VERBATIM)
        list(APPEND APEX_SHADERS "${CMAKE_CURRENT_BINARY_DIR}/${NAME}.spv")
      endforeach()
    endforeach()
  endforeach()
endforeach()
add_custom_target(apex_shaders ALL DEPENDS ${APEX_SHADERS})
add_executable(biocompute_apex src/apex.cpp)
target_link_libraries(biocompute_apex PRIVATE Vulkan::Vulkan)
add_dependencies(biocompute_apex engine_shaders tuned_shaders stream_shaders arch_shaders apex_shaders)
foreach(MODE fp32 packed native native-rounded)
  add_test(NAME apex_${MODE}_all COMMAND biocompute_apex ${MODE} 35 40 24 "${CMAKE_CURRENT_BINARY_DIR}" 0 auto 3 1 relu)
  set_tests_properties(apex_${MODE}_all PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 120)
endforeach()
add_test(NAME apex_odd_fallback COMMAND biocompute_apex packed 15 19 17 "${CMAKE_CURRENT_BINARY_DIR}" 0 auto 3 2 bias)
add_test(NAME apex_unaligned_reject COMMAND biocompute_apex packed 15 19 17 "${CMAKE_CURRENT_BINARY_DIR}" 0 0 3 1 plain)
set_tests_properties(apex_unaligned_reject PROPERTIES WILL_FAIL TRUE)

add_executable(biocompute_apex_graph src/apex_graph.cpp)
target_link_libraries(biocompute_apex_graph PRIVATE Vulkan::Vulkan)
add_dependencies(biocompute_apex_graph engine_shaders tuned_shaders stream_shaders arch_shaders apex_shaders)
add_test(NAME apex_graph_aligned COMMAND biocompute_apex_graph 5 16 "${CMAKE_CURRENT_BINARY_DIR}" 0 3)
add_test(NAME apex_graph_odd COMMAND biocompute_apex_graph 5 15 "${CMAKE_CURRENT_BINARY_DIR}" 0 3)
# Compiler gate: older SDKs may not implement GL_KHR_cooperative_matrix.
# No matrix shader is installed if the probe fails. Other shaders remain mandatory.
add_executable(biocompute_apex_matrix src/apex_matrix.cpp)
target_link_libraries(biocompute_apex_matrix PRIVATE Vulkan::Vulkan)
add_dependencies(biocompute_apex_matrix engine_shaders)
foreach(WAVE 32 64)
  execute_process(COMMAND "${Vulkan_GLSLC_EXECUTABLE}" --target-env=vulkan1.2 -DWAVE=${WAVE}
    "${CMAKE_CURRENT_SOURCE_DIR}/shaders/apex_matrix.comp" -o "${CMAKE_CURRENT_BINARY_DIR}/matrix_probe.spv"
    RESULT_VARIABLE MATRIX_PROBE OUTPUT_QUIET ERROR_QUIET)
  file(REMOVE "${CMAKE_CURRENT_BINARY_DIR}/matrix_probe.spv")
  if(MATRIX_PROBE EQUAL 0)
    add_custom_command(OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/apex_matrix_w${WAVE}.spv"
      COMMAND Vulkan::glslc --target-env=vulkan1.2 -O -DWAVE=${WAVE}
      "${CMAKE_CURRENT_SOURCE_DIR}/shaders/apex_matrix.comp" -o "${CMAKE_CURRENT_BINARY_DIR}/apex_matrix_w${WAVE}.spv"
      DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/shaders/apex_matrix.comp" VERBATIM)
    add_custom_target(matrix_w${WAVE} ALL DEPENDS "${CMAKE_CURRENT_BINARY_DIR}/apex_matrix_w${WAVE}.spv")
    add_dependencies(biocompute_apex_matrix matrix_w${WAVE})
  else()
    file(REMOVE "${CMAKE_CURRENT_BINARY_DIR}/apex_matrix_w${WAVE}.spv")
    message(STATUS "Apex matrix wave ${WAVE}: compiler unavailable")
  endif()
endforeach()
add_test(NAME apex_matrix_invalid COMMAND biocompute_apex_matrix 17 16 16 "${CMAKE_CURRENT_BINARY_DIR}" 0 32 3)
set_tests_properties(apex_matrix_invalid PROPERTIES WILL_FAIL TRUE)
# Matrix execution deliberately not part of default CTest on unknown physical GPUs.

add_dependencies(biocompute_endurance apex_shaders)
add_test(NAME apex_endurance COMMAND biocompute_endurance fp32 35 40 24 "${CMAKE_CURRENT_BINARY_DIR}" 0 15 1 0 4)
set_tests_properties(apex_endurance PROPERTIES TIMEOUT 30)

# Apex completion: 54 additional ping-pong LDS candidates.
foreach(DEPTH 8 16 32)
  foreach(WY 4 8 16)
    foreach(SW 0 1)
      foreach(PREC 0 1 2)
        set(NAME apex_ping_d${DEPTH}_y${WY}_s${SW}_p${PREC})
        add_custom_command(OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/${NAME}.spv"
          COMMAND Vulkan::glslc --target-env=vulkan1.1 -O -DDEPTH=${DEPTH} -DWG_Y=${WY} -DSWIZZLE=${SW} -DPREC=${PREC}
          "${CMAKE_CURRENT_SOURCE_DIR}/shaders/apex_pingpong.comp" -o "${CMAKE_CURRENT_BINARY_DIR}/${NAME}.spv"
          DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/shaders/apex_pingpong.comp" VERBATIM)
        list(APPEND APEX_PING_SHADERS "${CMAKE_CURRENT_BINARY_DIR}/${NAME}.spv")
      endforeach()
    endforeach()
  endforeach()
endforeach()
add_custom_target(apex_ping_shaders ALL DEPENDS ${APEX_PING_SHADERS})
add_dependencies(biocompute_apex apex_ping_shaders)
add_dependencies(biocompute_endurance apex_ping_shaders)
add_test(NAME apex_ping_multitile COMMAND biocompute_apex fp32 37 68 100 "${CMAKE_CURRENT_BINARY_DIR}" 0 26 3 2 relu)

foreach(REDUCE 0 1)
  set(NAME apex_split)
  if(REDUCE)
    set(NAME apex_split_reduce)
  endif()
  add_custom_command(OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/${NAME}.spv"
    COMMAND Vulkan::glslc --target-env=vulkan1.1 -O -DREDUCE=${REDUCE} "${CMAKE_CURRENT_SOURCE_DIR}/shaders/apex_split.comp" -o "${CMAKE_CURRENT_BINARY_DIR}/${NAME}.spv"
    DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/shaders/apex_split.comp" VERBATIM)
  list(APPEND EXTRA_SHADERS "${CMAKE_CURRENT_BINARY_DIR}/${NAME}.spv")
endforeach()
add_custom_command(OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/apex_lowprec.spv"
  COMMAND Vulkan::glslc --target-env=vulkan1.1 -O "${CMAKE_CURRENT_SOURCE_DIR}/shaders/apex_lowprec.comp" -o "${CMAKE_CURRENT_BINARY_DIR}/apex_lowprec.spv"
  DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/shaders/apex_lowprec.comp" VERBATIM)
add_custom_target(apex_extra_shaders ALL DEPENDS ${EXTRA_SHADERS} "${CMAKE_CURRENT_BINARY_DIR}/apex_lowprec.spv")
add_executable(biocompute_apex_extra src/apex_extra.cpp)
target_link_libraries(biocompute_apex_extra PRIVATE Vulkan::Vulkan)
add_dependencies(biocompute_apex_extra engine_shaders tuned_shaders stream_shaders arch_shaders apex_extra_shaders)
foreach(MODE split bf16 fp8)
  add_test(NAME apex_extra_${MODE} COMMAND biocompute_apex_extra ${MODE} 17 19 37 "${CMAKE_CURRENT_BINARY_DIR}" 0 4 3)
endforeach()
add_test(NAME apex_split_invalid COMMAND biocompute_apex_extra split 5 7 3 "${CMAKE_CURRENT_BINARY_DIR}" 0 4 3)
set_tests_properties(apex_split_invalid PROPERTIES WILL_FAIL TRUE)

add_custom_command(OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/apex_back.spv"
  COMMAND Vulkan::glslc --target-env=vulkan1.1 -O "${CMAKE_CURRENT_SOURCE_DIR}/shaders/apex_back.comp" -o "${CMAKE_CURRENT_BINARY_DIR}/apex_back.spv"
  DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/shaders/apex_back.comp" VERBATIM)
add_custom_target(apex_back_shaders ALL DEPENDS "${CMAKE_CURRENT_BINARY_DIR}/apex_back.spv")
add_executable(biocompute_apex_transformer src/apex_transformer.cpp)
target_link_libraries(biocompute_apex_transformer PRIVATE Vulkan::Vulkan)
add_dependencies(biocompute_apex_transformer engine_shaders tuned_shaders stream_shaders arch_shaders apex_back_shaders)
add_test(NAME apex_transformer_resident COMMAND biocompute_apex_transformer 5 4 "${CMAKE_CURRENT_BINARY_DIR}" 0)
set_tests_properties(apex_transformer_resident PROPERTIES TIMEOUT 120)

if(Python3_Interpreter_FOUND)
  add_test(NAME apex_profile_import_unit COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_apex_profile_import.py")
endif()

add_custom_command(OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/apex_token.spv"
  COMMAND Vulkan::glslc --target-env=vulkan1.1 -O "${CMAKE_CURRENT_SOURCE_DIR}/shaders/apex_token.comp" -o "${CMAKE_CURRENT_BINARY_DIR}/apex_token.spv"
  DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/shaders/apex_token.comp" VERBATIM)
add_custom_target(apex_token_shaders ALL DEPENDS "${CMAKE_CURRENT_BINARY_DIR}/apex_token.spv")
add_executable(biocompute_apex_lm src/apex_lm.cpp)
target_link_libraries(biocompute_apex_lm PRIVATE Vulkan::Vulkan)
add_dependencies(biocompute_apex_lm engine_shaders tuned_shaders stream_shaders arch_shaders apex_back_shaders apex_token_shaders)
add_test(NAME apex_lm_resident COMMAND biocompute_apex_lm 5 4 "${CMAKE_CURRENT_BINARY_DIR}" 0)
set_tests_properties(apex_lm_resident PROPERTIES TIMEOUT 120)

add_executable(biocompute_apex_matrix_low src/apex_matrix_low.cpp)
target_link_libraries(biocompute_apex_matrix_low PRIVATE Vulkan::Vulkan)
add_dependencies(biocompute_apex_matrix_low engine_shaders)
foreach(FORMAT 1 2)
  foreach(DEPTH 16 32)
    foreach(WAVE 32 64)
      set(NAME apex_matrix_low_f${FORMAT}_d${DEPTH}_w${WAVE})
      execute_process(COMMAND "${Vulkan_GLSLC_EXECUTABLE}" --target-env=vulkan1.2 -DFORMAT=${FORMAT} -DDEPTH=${DEPTH} -DWAVE=${WAVE}
        "${CMAKE_CURRENT_SOURCE_DIR}/shaders/apex_matrix_low.comp" -o "${CMAKE_CURRENT_BINARY_DIR}/matrix_low_probe.spv"
        RESULT_VARIABLE MATRIX_LOW_PROBE OUTPUT_QUIET ERROR_QUIET)
      file(REMOVE "${CMAKE_CURRENT_BINARY_DIR}/matrix_low_probe.spv")
      if(MATRIX_LOW_PROBE EQUAL 0)
        add_custom_command(OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/${NAME}.spv"
          COMMAND Vulkan::glslc --target-env=vulkan1.2 -O -DFORMAT=${FORMAT} -DDEPTH=${DEPTH} -DWAVE=${WAVE}
          "${CMAKE_CURRENT_SOURCE_DIR}/shaders/apex_matrix_low.comp" -o "${CMAKE_CURRENT_BINARY_DIR}/${NAME}.spv"
          DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/shaders/apex_matrix_low.comp" VERBATIM)
        add_custom_target(${NAME} ALL DEPENDS "${CMAKE_CURRENT_BINARY_DIR}/${NAME}.spv")
        add_dependencies(biocompute_apex_matrix_low ${NAME})
      else()
        file(REMOVE "${CMAKE_CURRENT_BINARY_DIR}/${NAME}.spv")
        message(STATUS "${NAME}: compiler unavailable")
      endif()
    endforeach()
  endforeach()
endforeach()
add_test(NAME apex_matrix_low_invalid COMMAND biocompute_apex_matrix_low fp8 17 16 32 "${CMAKE_CURRENT_BINARY_DIR}" 0 32 32 3)
set_tests_properties(apex_matrix_low_invalid PROPERTIES WILL_FAIL TRUE)

foreach(SHADER apex_v2_gemm apex_v2_ops apex_v2_attention apex_v2_vector apex_v2_half apex_v21_attention apex_v21_gemm64 apex_v21_qkv_split apex_v21_native_half apex_v21_attention_value apex_v22_norm_grad apex_v22_qkv_join apex_v22_gemm32x64 apex_v22_gemm64x64 apex_v22_softmax_dropout apex_v22_bias_grad apex_v22_attention_value apex_v22_gemm_ping apex_v22_gemm_split apex_v22_split_reduce)
  add_custom_command(OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/${SHADER}.spv"
    COMMAND Vulkan::glslc --target-env=vulkan1.1 -O "${CMAKE_CURRENT_SOURCE_DIR}/shaders/${SHADER}.comp" -o "${CMAKE_CURRENT_BINARY_DIR}/${SHADER}.spv"
    DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/shaders/${SHADER}.comp" VERBATIM)
  list(APPEND APEX_V2_SHADERS "${CMAKE_CURRENT_BINARY_DIR}/${SHADER}.spv")
endforeach()
# Apex Tech V3 register-blocked GEMM variants (name:BM:BN:TM:TN:SPLIT)
foreach(CFG "64x64:64:64:4:4:1" "128x64:128:64:8:4:1" "64x128:64:128:4:8:1" "128x128:128:128:8:8:1" "32x32:32:32:4:4:1" "64x64_s4:64:64:4:4:4" "128x64_s4:128:64:8:4:4")
  string(REPLACE ":" ";" PARTS "${CFG}")
  list(GET PARTS 0 V3NAME)
  list(GET PARTS 1 V3BM)
  list(GET PARTS 2 V3BN)
  list(GET PARTS 3 V3TM)
  list(GET PARTS 4 V3TN)
  list(GET PARTS 5 V3SPLIT)
  add_custom_command(OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/apex_v3_gemm_${V3NAME}.spv"
    COMMAND Vulkan::glslc --target-env=vulkan1.1 -O -DBM=${V3BM} -DBN=${V3BN} -DTM=${V3TM} -DTN=${V3TN} -DSPLIT=${V3SPLIT}
      "${CMAKE_CURRENT_SOURCE_DIR}/shaders/apex_v3_gemm.comp" -o "${CMAKE_CURRENT_BINARY_DIR}/apex_v3_gemm_${V3NAME}.spv"
    DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/shaders/apex_v3_gemm.comp" VERBATIM)
  list(APPEND APEX_V2_SHADERS "${CMAKE_CURRENT_BINARY_DIR}/apex_v3_gemm_${V3NAME}.spv")
endforeach()
# Apex Tech V3.1 packed-FP16 GEMM variants (name:BM:BN:TM:TN:FLUSH)
foreach(CFG "128x128_acc32:128:128:8:8:0" "128x128_acc16:128:128:8:8:16" "128x64_acc32:128:64:8:4:0" "128x64_acc16:128:64:8:4:16" "64x64_acc32:64:64:4:4:0" "64x64_acc16:64:64:4:4:16")
  string(REPLACE ":" ";" PARTS "${CFG}")
  list(GET PARTS 0 HNAME)
  list(GET PARTS 1 HBM)
  list(GET PARTS 2 HBN)
  list(GET PARTS 3 HTM)
  list(GET PARTS 4 HTN)
  list(GET PARTS 5 HFLUSH)
  add_custom_command(OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/apex_v31_f16_${HNAME}.spv"
    COMMAND Vulkan::glslc --target-env=vulkan1.1 -O -DBM=${HBM} -DBN=${HBN} -DTM=${HTM} -DTN=${HTN} -DBK=16 -DFLUSH=${HFLUSH}
      "${CMAKE_CURRENT_SOURCE_DIR}/shaders/apex_v31_gemm_f16.comp" -o "${CMAKE_CURRENT_BINARY_DIR}/apex_v31_f16_${HNAME}.spv"
    DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/shaders/apex_v31_gemm_f16.comp" VERBATIM)
  list(APPEND APEX_V2_SHADERS "${CMAKE_CURRENT_BINARY_DIR}/apex_v31_f16_${HNAME}.spv")
endforeach()
# Apex Tech V4.2 Phoenix GEMM V5 packed-FP16 family (name:BM:BN:TM:TN:BK:FOLD), generated by
# tools/phoenix_kernels.py --write from the pruned search space. Pipelines 171-198.
file(STRINGS "${CMAKE_CURRENT_SOURCE_DIR}/shaders/phoenix_v5_variants.txt" PHOENIX_V5_VARIANTS REGEX "^p5_")
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/shaders/phoenix_v5_variants.txt")
foreach(CFG ${PHOENIX_V5_VARIANTS})
  string(REPLACE ":" ";" PARTS "${CFG}")
  list(GET PARTS 0 PNAME)
  list(GET PARTS 1 PBM)
  list(GET PARTS 2 PBN)
  list(GET PARTS 3 PTM)
  list(GET PARTS 4 PTN)
  list(GET PARTS 5 PBK)
  list(GET PARTS 6 PFOLD)
  add_custom_command(OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/${PNAME}.spv"
    COMMAND Vulkan::glslc --target-env=vulkan1.1 -O -DBM=${PBM} -DBN=${PBN} -DTM=${PTM} -DTN=${PTN} -DBK=${PBK} -DFOLD=${PFOLD}
      "${CMAKE_CURRENT_SOURCE_DIR}/shaders/phoenix_gemm_f16.comp" -o "${CMAKE_CURRENT_BINARY_DIR}/${PNAME}.spv"
    DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/shaders/phoenix_gemm_f16.comp" VERBATIM)
  list(APPEND APEX_V2_SHADERS "${CMAKE_CURRENT_BINARY_DIR}/${PNAME}.spv")
endforeach()
foreach(SHADER phoenix_step)
  add_custom_command(OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/${SHADER}.spv"
    COMMAND Vulkan::glslc --target-env=vulkan1.1 -O "${CMAKE_CURRENT_SOURCE_DIR}/shaders/${SHADER}.comp" -o "${CMAKE_CURRENT_BINARY_DIR}/${SHADER}.spv"
    DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/shaders/${SHADER}.comp" VERBATIM)
  list(APPEND APEX_V2_SHADERS "${CMAKE_CURRENT_BINARY_DIR}/${SHADER}.spv")
endforeach()
# Apex Matrix V1 (cooperative matrix, experimental) at wave32 and wave64, if glslc supports it
foreach(WAVE 32 64)
  execute_process(COMMAND "${Vulkan_GLSLC_EXECUTABLE}" --target-env=vulkan1.3 -DWAVE=${WAVE} "${CMAKE_CURRENT_SOURCE_DIR}/shaders/apex_v31_matrix.comp" -o "${CMAKE_CURRENT_BINARY_DIR}/v31_matrix_probe.spv"
    RESULT_VARIABLE V31_MATRIX_PROBE OUTPUT_QUIET ERROR_QUIET)
  file(REMOVE "${CMAKE_CURRENT_BINARY_DIR}/v31_matrix_probe.spv")
  if(V31_MATRIX_PROBE EQUAL 0)
    add_custom_command(OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/apex_v31_matrix_w${WAVE}.spv"
      COMMAND Vulkan::glslc --target-env=vulkan1.3 -O -DWAVE=${WAVE} "${CMAKE_CURRENT_SOURCE_DIR}/shaders/apex_v31_matrix.comp" -o "${CMAKE_CURRENT_BINARY_DIR}/apex_v31_matrix_w${WAVE}.spv"
      DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/shaders/apex_v31_matrix.comp" VERBATIM)
    list(APPEND APEX_V2_SHADERS "${CMAKE_CURRENT_BINARY_DIR}/apex_v31_matrix_w${WAVE}.spv")
  else()
    message(STATUS "apex_v31_matrix_w${WAVE}: compiler unavailable")
  endif()
endforeach()
foreach(SHADER apex_v3_split_reduce apex_v3_optimizer)
  add_custom_command(OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/${SHADER}.spv"
    COMMAND Vulkan::glslc --target-env=vulkan1.1 -O "${CMAKE_CURRENT_SOURCE_DIR}/shaders/${SHADER}.comp" -o "${CMAKE_CURRENT_BINARY_DIR}/${SHADER}.spv"
    DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/shaders/${SHADER}.comp" VERBATIM)
  list(APPEND APEX_V2_SHADERS "${CMAKE_CURRENT_BINARY_DIR}/${SHADER}.spv")
endforeach()
add_custom_target(apex_v2_shaders ALL DEPENDS ${APEX_V2_SHADERS})
add_executable(biocompute_apex_v2 src/apex_v2.cpp)
find_package(Threads REQUIRED)
target_link_libraries(biocompute_apex_v2 PRIVATE Vulkan::Vulkan Threads::Threads)
add_dependencies(biocompute_apex_v2 engine_shaders tuned_shaders stream_shaders arch_shaders apex_v2_shaders apex_shaders apex_ping_shaders)
add_test(NAME apex_v2_multilayer COMMAND biocompute_apex_v2 2 4 8 2 2 16 3 "${CMAKE_CURRENT_BINARY_DIR}" 0 0 .001)
add_test(NAME apex_v2_dropout COMMAND biocompute_apex_v2 2 3 6 3 2 13 3 "${CMAKE_CURRENT_BINARY_DIR}" 0 .1 .001)
add_test(NAME apex_v2_invalid COMMAND biocompute_apex_v2 2 4 7 2 2 16 1 "${CMAKE_CURRENT_BINARY_DIR}" 0 0 .001)
set_tests_properties(apex_v2_invalid PROPERTIES WILL_FAIL TRUE)
set_tests_properties(apex_v2_multilayer apex_v2_dropout PROPERTIES TIMEOUT 120)

if(Python3_Interpreter_FOUND)
  add_test(NAME apex_v2_resume COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_apex_v2_resume.py" "$<TARGET_FILE:biocompute_apex_v2>" "${CMAKE_CURRENT_BINARY_DIR}")
  set_tests_properties(apex_v2_resume PROPERTIES TIMEOUT 180)
endif()

if(Python3_Interpreter_FOUND)
  add_test(NAME native_integration COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_native_integration.py" "$<TARGET_FILE:biocompute_apex_v2>" "${CMAKE_CURRENT_BINARY_DIR}")
  set_tests_properties(native_integration PROPERTIES TIMEOUT 240)
  add_test(NAME apex_v095_fast_path COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_apex_v095.py" "$<TARGET_FILE:biocompute_apex_v2>" "${CMAKE_CURRENT_BINARY_DIR}")
  set_tests_properties(apex_v095_fast_path PROPERTIES TIMEOUT 240)
endif()

add_executable(biocompute_info src/device_info.cpp)
target_link_libraries(biocompute_info PRIVATE Vulkan::Vulkan)
add_test(NAME device_inventory COMMAND biocompute_info)
if(Python3_Interpreter_FOUND)
  add_test(NAME rdna4_options COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_rdna4_options.py" "$<TARGET_FILE:biocompute_apex_v2>" "${CMAKE_CURRENT_BINARY_DIR}")
  set_tests_properties(rdna4_options PROPERTIES TIMEOUT 120)
endif()

add_executable(biocompute_v22_kernel_test tests/test_v22_kernels.cpp)
target_link_libraries(biocompute_v22_kernel_test PRIVATE Vulkan::Vulkan)
add_dependencies(biocompute_v22_kernel_test engine_shaders tuned_shaders stream_shaders arch_shaders apex_v2_shaders apex_shaders apex_ping_shaders)
add_test(NAME v22_gemm_candidates COMMAND biocompute_v22_kernel_test "${CMAKE_CURRENT_BINARY_DIR}")
set_tests_properties(v22_gemm_candidates PROPERTIES TIMEOUT 120)

# Apex Tech V3 GEMM validation and benchmark tool
add_executable(biocompute_phoenix_probe src/phoenix_probe.cpp)
target_link_libraries(biocompute_phoenix_probe PRIVATE Vulkan::Vulkan)
add_dependencies(biocompute_phoenix_probe engine_shaders tuned_shaders stream_shaders arch_shaders apex_v2_shaders)
add_test(NAME phoenix_probe COMMAND biocompute_phoenix_probe "${CMAKE_CURRENT_BINARY_DIR}" 0 --model tiny --reps 2 --mib 8)
set_tests_properties(phoenix_probe PROPERTIES TIMEOUT 600)
add_executable(biocompute_apex_v3_gemm src/apex_v3_gemm.cpp)
target_link_libraries(biocompute_apex_v3_gemm PRIVATE Vulkan::Vulkan)
add_dependencies(biocompute_apex_v3_gemm engine_shaders tuned_shaders stream_shaders arch_shaders apex_v2_shaders)
add_test(NAME v3_gemm_kernels COMMAND biocompute_apex_v3_gemm test "${CMAKE_CURRENT_BINARY_DIR}" 0)
set_tests_properties(v3_gemm_kernels PROPERTIES TIMEOUT 300 SKIP_RETURN_CODE 77)
if(Python3_Interpreter_FOUND)
  add_test(NAME apex_v3_end_to_end COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_apex_v3.py" "$<TARGET_FILE:biocompute_apex_v2>" "${CMAKE_CURRENT_BINARY_DIR}")
  set_tests_properties(apex_v3_end_to_end PROPERTIES TIMEOUT 400)
endif()
if(Python3_Interpreter_FOUND)
  add_test(NAME apex_v42_end_to_end COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_apex42.py" "$<TARGET_FILE:biocompute_apex_v2>" "${CMAKE_CURRENT_BINARY_DIR}")
  set_tests_properties(apex_v42_end_to_end PROPERTIES TIMEOUT 1200)
  add_test(NAME phoenix_tools COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_phoenix_tools.py")
  add_test(NAME apex42_runner COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_apex42_runner.py")
endif()
add_executable(biocompute_phoenix_arch_test tests/test_phoenix_arch.cpp)
target_include_directories(biocompute_phoenix_arch_test PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src")
add_test(NAME phoenix_arch COMMAND biocompute_phoenix_arch_test)
if(Python3_Interpreter_FOUND)
  add_test(NAME apex_v31_end_to_end COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_apex_v31.py" "$<TARGET_FILE:biocompute_apex_v2>" "${CMAKE_CURRENT_BINARY_DIR}")
  set_tests_properties(apex_v31_end_to_end PROPERTIES TIMEOUT 600)
endif()
if(Python3_Interpreter_FOUND)
  add_test(NAME apex_compiler COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_apex_compiler.py" "${CMAKE_CURRENT_BINARY_DIR}")
  set_tests_properties(apex_compiler PROPERTIES TIMEOUT 900)
endif()
endif()  # BIOCOMPUTE_APEX_VULKAN

# ---------------------------------------------------------------------------------------------
# Unified compute backend layer and native DirectX 11 backend (Project Fermi, DX11 v0.1).
# biocompute_backend has no link-time Vulkan dependency (the loader is opened at run time),
# so the same executable runs on Fermi GPUs that have no Vulkan driver.
option(BIOCOMPUTE_DX11 "Build the native Direct3D 11 backend (Windows)" ON)
set(BC_HLSL_DIR "${CMAKE_CURRENT_SOURCE_DIR}/shaders/dx11")
set(BC_HLSL_FILES fermi_common.hlsli fermi_gemm_ref.hlsl fermi_gemm_tiled.hlsl fermi_gemm_rb.hlsl fermi_bias_act.hlsl)
set(BC_HLSL_DEPS "")
foreach(F ${BC_HLSL_FILES})
  list(APPEND BC_HLSL_DEPS "${BC_HLSL_DIR}/${F}")
endforeach()
set(BC_GEN "${CMAKE_CURRENT_BINARY_DIR}/generated")
add_custom_command(OUTPUT "${BC_GEN}/bc_hlsl_sources.inc"
  COMMAND ${CMAKE_COMMAND} -E make_directory "${BC_GEN}"
  COMMAND ${CMAKE_COMMAND} "-DSRC_DIR=${BC_HLSL_DIR}" "-DOUT=${BC_GEN}/bc_hlsl_sources.inc" "-DFILES=${BC_HLSL_FILES}"
    -P "${CMAKE_CURRENT_SOURCE_DIR}/cmake/EmbedHlsl.cmake"
  DEPENDS ${BC_HLSL_DEPS} "${CMAKE_CURRENT_SOURCE_DIR}/cmake/EmbedHlsl.cmake" VERBATIM)
add_library(biocompute_backend_core STATIC src/backend/registry.cpp src/backend/memory.cpp src/backend/kernels.cpp
  src/backend/cpu_backend.cpp src/backend/vulkan_backend.cpp src/backend/dx11_backend.cpp "${BC_GEN}/bc_hlsl_sources.inc")
target_include_directories(biocompute_backend_core PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/src" PRIVATE "${BC_GEN}")
find_package(Threads REQUIRED)
target_link_libraries(biocompute_backend_core PUBLIC Threads::Threads ${CMAKE_DL_LIBS})
if(NOT Vulkan_INCLUDE_DIRS)
  find_path(BC_VULKAN_HEADERS vulkan/vulkan.h HINTS "$ENV{VULKAN_SDK}/Include" "$ENV{VULKAN_SDK}/include")
  if(BC_VULKAN_HEADERS)
    set(Vulkan_INCLUDE_DIRS "${BC_VULKAN_HEADERS}")
  endif()
endif()
if(Vulkan_INCLUDE_DIRS)
  target_compile_definitions(biocompute_backend_core PUBLIC BC_HAVE_VULKAN=1)
  target_include_directories(biocompute_backend_core PRIVATE ${Vulkan_INCLUDE_DIRS})
  message(STATUS "Unified backend: Vulkan backend enabled (run-time loader)")
endif()
if(WIN32 AND BIOCOMPUTE_DX11)
  target_compile_definitions(biocompute_backend_core PUBLIC BC_HAVE_DX11=1)
  target_link_libraries(biocompute_backend_core PUBLIC d3d11 dxgi)
  message(STATUS "Unified backend: native Direct3D 11 backend enabled")
endif()
if(MSVC)
  target_compile_options(biocompute_backend_core PRIVATE /W3 /utf-8)
endif()
add_executable(biocompute_backend src/biocompute_backend.cpp)
target_link_libraries(biocompute_backend PRIVATE biocompute_backend_core)
if(MSVC)
  # Static C++ runtime: the DX11 tool must start on a bare Windows install (e.g. the GTX 570 node)
  # without the Visual C++ redistributable or the Vulkan runtime.
  set_property(TARGET biocompute_backend_core biocompute_backend PROPERTY MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>")
endif()
add_executable(biocompute_backend_core_test tests/test_backend_core.cpp)
target_link_libraries(biocompute_backend_core_test PRIVATE biocompute_backend_core)
if(MSVC)
  set_property(TARGET biocompute_backend_core_test PROPERTY MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>")
endif()

# SPIR-V of the same HLSL kernels for the portable Vulkan backend (glslang HLSL front end).
find_program(BC_GLSLANG NAMES glslangValidator glslang HINTS "$ENV{VULKAN_SDK}/Bin" "$ENV{VULKAN_SDK}/bin")
set(BC_SPV_DIR "${CMAKE_CURRENT_BINARY_DIR}/fermi_spv")
if(BC_GLSLANG)
  set(BC_SPV_OUT "")
  foreach(CFG "F0|fermi_gemm_ref.hlsl|" "tl_M8_N8_K8|fermi_gemm_tiled.hlsl|-DTILE_M=8;-DTILE_N=8;-DTILE_K=8"
              "tl_M16_N16_K16|fermi_gemm_tiled.hlsl|-DTILE_M=16;-DTILE_N=16;-DTILE_K=16"
              "tl_M8_N32_K16|fermi_gemm_tiled.hlsl|-DTILE_M=8;-DTILE_N=32;-DTILE_K=16"
              "rb_BM64_BN64_BK16_TM4_TN4_V0_U0_D0_P1|fermi_gemm_rb.hlsl|-DBM=64;-DBN=64;-DBK=16;-DTM=4;-DTN=4;-DVEC=0;-DUNROLL=0;-DDBUF=0;-DPAD=1"
              "rb_BM64_BN64_BK16_TM4_TN4_V1_U0_D0_P1|fermi_gemm_rb.hlsl|-DBM=64;-DBN=64;-DBK=16;-DTM=4;-DTN=4;-DVEC=1;-DUNROLL=0;-DDBUF=0;-DPAD=1"
              "rb_BM64_BN64_BK16_TM4_TN4_V1_U1_D0_P1|fermi_gemm_rb.hlsl|-DBM=64;-DBN=64;-DBK=16;-DTM=4;-DTN=4;-DVEC=1;-DUNROLL=1;-DDBUF=0;-DPAD=1"
              "rb_BM64_BN64_BK16_TM4_TN4_V1_U1_D1_P1|fermi_gemm_rb.hlsl|-DBM=64;-DBN=64;-DBK=16;-DTM=4;-DTN=4;-DVEC=1;-DUNROLL=1;-DDBUF=1;-DPAD=1"
              "bias_act|fermi_bias_act.hlsl|")
    string(REPLACE "|" ";" PARTS "${CFG}")
    list(GET PARTS 0 SNAME)
    list(GET PARTS 1 SSRC)
    list(LENGTH PARTS PLEN)
    set(SDEFS "")
    if(PLEN GREATER 2)
      list(SUBLIST PARTS 2 -1 SDEFS)
    endif()
    add_custom_command(OUTPUT "${BC_SPV_DIR}/${SNAME}.spv"
      COMMAND ${CMAKE_COMMAND} -E make_directory "${BC_SPV_DIR}"
      COMMAND "${BC_GLSLANG}" -D -V -S comp -e main -DBC_VK=1 ${SDEFS} "${BC_HLSL_DIR}/${SSRC}" -o "${BC_SPV_DIR}/${SNAME}.spv"
      DEPENDS ${BC_HLSL_DEPS} VERBATIM)
    list(APPEND BC_SPV_OUT "${BC_SPV_DIR}/${SNAME}.spv")
  endforeach()
  add_custom_target(fermi_spirv ALL DEPENDS ${BC_SPV_OUT})
  add_dependencies(biocompute_backend fermi_spirv)
  message(STATUS "Unified backend: HLSL kernels compiled to SPIR-V with ${BC_GLSLANG}")
endif()

enable_testing()
add_test(NAME backend_core_unit COMMAND biocompute_backend_core_test)
add_test(NAME backend_cpu_validate COMMAND biocompute_backend validate --backend cpu --shapes 1x1x1,15x17x19,33x65x31,130x66x260 --kernels F0,F2,F7)
add_test(NAME backend_cpu_memtest COMMAND biocompute_backend memtest --backend cpu)
add_test(NAME backend_list COMMAND biocompute_backend list --json)
if(UNIX)  # lavapipe exists on Linux CI; Windows checks the same rule with WARP below
  add_test(NAME backend_rejects_software_by_default COMMAND biocompute_backend validate --backend vulkan --adapter llvmpipe --shapes 4x4x4)
  set_tests_properties(backend_rejects_software_by_default PROPERTIES WILL_FAIL TRUE)
endif()
find_package(Python3 COMPONENTS Interpreter)
if(Python3_Interpreter_FOUND)
  add_test(NAME dx11_tools_catalyst_trinity COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_dx11_tools.py" "$<TARGET_FILE:biocompute_backend>")
  set_tests_properties(dx11_tools_catalyst_trinity PROPERTIES TIMEOUT 900)
  # Set TRINITY_SRC to a Trinity Network checkout when running ctest to include the live tests.
endif()
option(BIOCOMPUTE_VULKAN_BACKEND_TESTS "Run unified-backend tests on a Vulkan device (lavapipe in CI)" ${UNIX})
if(BC_GLSLANG AND Vulkan_INCLUDE_DIRS AND BIOCOMPUTE_VULKAN_BACKEND_TESTS)
  set(BC_VKARGS --backend vulkan --allow-software --spirv-dir "${BC_SPV_DIR}" --cache-dir "${CMAKE_CURRENT_BINARY_DIR}/bc-cache")
  add_test(NAME backend_vulkan_validate_all_kernels COMMAND biocompute_backend validate ${BC_VKARGS})
  add_test(NAME backend_vulkan_memtest COMMAND biocompute_backend memtest ${BC_VKARGS})
  add_test(NAME backend_vulkan_bench_smoke COMMAND biocompute_backend bench ${BC_VKARGS} --suite smoke --warmup 1 --repeats 3
    --out "${CMAKE_CURRENT_BINARY_DIR}/bench-smoke")
  add_test(NAME backend_vulkan_candidate COMMAND biocompute_backend candidate ${BC_VKARGS}
    --kernel rb_BM32_BN32_BK16_TM2_TN2_V0_U1_D1_P1 --shapes 97x131x67 --act relu --bias --warmup 0 --repeats 2)
  add_test(NAME backend_vulkan_rejects_invalid_config COMMAND biocompute_backend candidate ${BC_VKARGS}
    --kernel rb_BM128_BN128_BK32_TM8_TN8_V1_U1_D1_P1 --shapes 64x64x64)
  set_tests_properties(backend_vulkan_rejects_invalid_config PROPERTIES WILL_FAIL TRUE)
  add_test(NAME backend_vulkan_stress_short COMMAND biocompute_backend stress ${BC_VKARGS} --kernel F7 --shapes 96x96x96 --minutes 0.05 --validate-every 1)
  set_tests_properties(backend_vulkan_validate_all_kernels backend_vulkan_bench_smoke backend_vulkan_stress_short PROPERTIES TIMEOUT 600)
endif()
if(WIN32 AND BIOCOMPUTE_DX11)
  # GitHub-hosted Windows runners have no GPU: WARP, explicitly labelled software, exercises
  # the real D3D11 code path (device, HLSL cs_5_0 compile, views, queries, staging, recovery
  # paths). Physical GTX 570 results come only from the hardware launcher.
  set(BC_DXARGS --backend dx11 --adapter warp --allow-software --cache-dir "${CMAKE_CURRENT_BINARY_DIR}/dx11-cache")
  add_test(NAME backend_dx11_warp_validate_all_kernels COMMAND biocompute_backend validate ${BC_DXARGS})
  add_test(NAME backend_dx11_warp_memtest COMMAND biocompute_backend memtest ${BC_DXARGS})
  add_test(NAME backend_dx11_warp_bench_smoke COMMAND biocompute_backend bench ${BC_DXARGS} --suite smoke --warmup 1 --repeats 3
    --out "${CMAKE_CURRENT_BINARY_DIR}/dx11-bench-smoke")
  add_test(NAME backend_dx11_warp_tune_quick COMMAND biocompute_backend tune ${BC_DXARGS} --level quick --shapes 96x160x72
    --repeats 3 --warmup 1 --tuning-cache "${CMAKE_CURRENT_BINARY_DIR}/dx11-kernel-cache.tsv")
  add_test(NAME backend_dx11_warp_compile_quick_space COMMAND biocompute_backend compile ${BC_DXARGS} --level quick)
  add_test(NAME backend_dx11_refuses_warp_without_flag COMMAND biocompute_backend validate --backend dx11 --adapter warp --shapes 4x4x4)
  set_tests_properties(backend_dx11_refuses_warp_without_flag PROPERTIES WILL_FAIL TRUE)
  set_tests_properties(backend_dx11_warp_validate_all_kernels backend_dx11_warp_bench_smoke backend_dx11_warp_tune_quick PROPERTIES TIMEOUT 900)
endif()
