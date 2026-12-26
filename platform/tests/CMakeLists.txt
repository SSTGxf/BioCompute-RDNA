# Platform tests. Every BC_TEST runs on cpu:0; tests whose name starts with
# "dev_" also run on gpu:0 and are skipped (exit 77) when no Vulkan device exists.
set(BC_TEST_SOURCES test_main.cpp test_tensor.cpp test_autograd.cpp test_nn.cpp test_train.cpp
    test_inference.cpp test_runtime.cpp)
add_executable(bc_platform_tests ${BC_TEST_SOURCES})
target_link_libraries(bc_platform_tests PRIVATE biocompute_platform)
target_include_directories(bc_platform_tests PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})

set(BC_TEST_NAMES "")
foreach(SRC IN LISTS BC_TEST_SOURCES)
  file(STRINGS "${CMAKE_CURRENT_SOURCE_DIR}/${SRC}" LINES REGEX "^BC_TEST\\(")
  foreach(LINE IN LISTS LINES)
    string(REGEX REPLACE "^BC_TEST\\(([A-Za-z0-9_]+)\\).*" "\\1" NAME "${LINE}")
    list(APPEND BC_TEST_NAMES ${NAME})
  endforeach()
endforeach()

foreach(NAME IN LISTS BC_TEST_NAMES)
  add_test(NAME platform.cpu.${NAME} COMMAND bc_platform_tests ${NAME} cpu:0)
  set_tests_properties(platform.cpu.${NAME} PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300 LABELS "platform;cpu")
  if(NAME MATCHES "^dev_")
    add_test(NAME platform.gpu.${NAME} COMMAND bc_platform_tests ${NAME} gpu:0)
    set_tests_properties(platform.gpu.${NAME} PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 600 LABELS "platform;gpu")
  endif()
endforeach()

find_package(Python3 COMPONENTS Interpreter)
if(Python3_Interpreter_FOUND)
  execute_process(COMMAND "${Python3_EXECUTABLE}" -c "import numpy" RESULT_VARIABLE BC_NUMPY OUTPUT_QUIET ERROR_QUIET)
  if(BC_NUMPY EQUAL 0)
    add_test(NAME platform.python.sdk
      COMMAND "${Python3_EXECUTABLE}" -m unittest discover -s "${CMAKE_CURRENT_SOURCE_DIR}/../python/tests" -v)
    set_tests_properties(platform.python.sdk PROPERTIES TIMEOUT 600 LABELS "platform;python"
      ENVIRONMENT "BIOCOMPUTE_LIBRARY=$<TARGET_FILE:biocompute_platform>;PYTHONPATH=${CMAKE_CURRENT_SOURCE_DIR}/../python")
  else()
    message(STATUS "numpy not found: Python SDK tests disabled")
  endif()
endif()
