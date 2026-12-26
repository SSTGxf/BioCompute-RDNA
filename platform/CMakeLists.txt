# BioCompute Platform: runtime, tensor, autograd, nn, train, inference, device
# abstraction and SDK. Builds standalone (cmake -S platform) or as part of the
# BioCompute-RDNA tree. It does not modify or depend on the Apex Tech
# executables; Apex integrates through the acceleration provider interface.
cmake_minimum_required(VERSION 3.20)
project(BioComputePlatform VERSION 0.9.7 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release)
endif()

option(BIOCOMPUTE_WITH_VULKAN "Build the Vulkan backend (loader is resolved at run time)" ON)
option(BIOCOMPUTE_PLATFORM_TESTS "Build platform tests" ON)
option(BIOCOMPUTE_PLATFORM_EXAMPLES "Build platform examples" ON)

set(BC_SOURCES
  src/core.cpp
  src/device.cpp
  src/tensor.cpp
  src/runtime.cpp
  src/ops_core.cpp
  src/backends/cpu_backend.cpp
  src/backends/cpu_kernels.cpp
  src/nn.cpp
  src/optim.cpp
  src/data.cpp
  src/checkpoint.cpp
  src/train.cpp
  src/inference.cpp
  src/distributed.cpp
  src/c_api.cpp
  src/json.cpp)

set(BC_KERNELS bc_unary bc_binary bc_matmul bc_reduce bc_softmax bc_norm bc_embedding bc_xent bc_optim bc_cast)

if(BIOCOMPUTE_WITH_VULKAN)
  find_path(BC_VULKAN_INCLUDE vulkan/vulkan.h HINTS "$ENV{VULKAN_SDK}/Include" "$ENV{VULKAN_SDK}/include")
  find_program(BC_GLSLC glslc HINTS "$ENV{VULKAN_SDK}/Bin" "$ENV{VULKAN_SDK}/bin")
  if(NOT BC_VULKAN_INCLUDE OR NOT BC_GLSLC)
    message(WARNING "Vulkan headers or glslc not found; building BioCompute Platform without the Vulkan backend")
    set(BIOCOMPUTE_WITH_VULKAN OFF)
  endif()
endif()

if(BIOCOMPUTE_WITH_VULKAN)
  set(BC_SPV "")
  foreach(K IN LISTS BC_KERNELS)
    add_custom_command(OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/kernels/${K}.spv"
      COMMAND ${CMAKE_COMMAND} -E make_directory "${CMAKE_CURRENT_BINARY_DIR}/kernels"
      COMMAND "${BC_GLSLC}" --target-env=vulkan1.1 -O "${CMAKE_CURRENT_SOURCE_DIR}/kernels/${K}.comp"
              -o "${CMAKE_CURRENT_BINARY_DIR}/kernels/${K}.spv"
      DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/kernels/${K}.comp" "${CMAKE_CURRENT_SOURCE_DIR}/kernels/bc_common.glsl"
      VERBATIM)
    list(APPEND BC_SPV "${CMAKE_CURRENT_BINARY_DIR}/kernels/${K}.spv")
  endforeach()
  add_custom_command(OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/generated/bc_embedded_kernels.hpp"
    COMMAND ${CMAKE_COMMAND} -DOUTPUT=${CMAKE_CURRENT_BINARY_DIR}/generated/bc_embedded_kernels.hpp
            "-DINPUTS=${BC_SPV}" -P "${CMAKE_CURRENT_SOURCE_DIR}/cmake/embed_spirv.cmake"
    DEPENDS ${BC_SPV} "${CMAKE_CURRENT_SOURCE_DIR}/cmake/embed_spirv.cmake"
    VERBATIM)
  add_custom_target(biocompute_platform_kernels DEPENDS "${CMAKE_CURRENT_BINARY_DIR}/generated/bc_embedded_kernels.hpp")
  list(APPEND BC_SOURCES src/backends/vulkan_backend.cpp src/backends/vulkan_kernels.cpp)
else()
  list(APPEND BC_SOURCES src/backends/vulkan_stub.cpp)
endif()

add_library(biocompute_platform SHARED ${BC_SOURCES})
target_include_directories(biocompute_platform PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include>)
target_compile_definitions(biocompute_platform PRIVATE BIOCOMPUTE_BUILDING)
set_target_properties(biocompute_platform PROPERTIES OUTPUT_NAME biocompute
  WINDOWS_EXPORT_ALL_SYMBOLS ON VERSION ${PROJECT_VERSION} SOVERSION 0)
if(BIOCOMPUTE_WITH_VULKAN)
  add_dependencies(biocompute_platform biocompute_platform_kernels)
  target_include_directories(biocompute_platform PRIVATE "${BC_VULKAN_INCLUDE}" "${CMAKE_CURRENT_BINARY_DIR}/generated")
  target_compile_definitions(biocompute_platform PRIVATE BIOCOMPUTE_WITH_VULKAN=1)
endif()
find_package(Threads REQUIRED)
target_link_libraries(biocompute_platform PUBLIC Threads::Threads ${CMAKE_DL_LIBS})
if(MSVC)
  target_compile_options(biocompute_platform PRIVATE /W3 /EHsc /bigobj)
else()
  target_compile_options(biocompute_platform PRIVATE -Wall -Wextra -Wno-unused-parameter -Wno-missing-field-initializers)
endif()
if(MINGW)
  target_link_options(biocompute_platform PRIVATE -static-libgcc -static-libstdc++ -Wl,-Bstatic -lpthread -Wl,-Bdynamic)
endif()

if(BIOCOMPUTE_PLATFORM_TESTS)
  enable_testing()
  add_subdirectory(tests)
endif()
if(BIOCOMPUTE_PLATFORM_EXAMPLES)
  add_subdirectory(examples)
endif()

include(GNUInstallDirs)
install(TARGETS biocompute_platform RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
  LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR} ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR})
install(DIRECTORY include/ DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
install(DIRECTORY python/biocompute DESTINATION python)
