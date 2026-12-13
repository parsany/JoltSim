cmake_minimum_required(VERSION 3.20)
project(joltsim LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

option(JOLTSIM_DOUBLE_PRECISION "Use double precision math in JoltPhysics" OFF)
option(JOLTSIM_CROSS_PLATFORM_DETERMINISTIC "Enable cross-platform determinism in JoltPhysics" ON)
option(JOLTSIM_PORTABLE_SIMD "Build portable x86_64/SSE4.2 binaries without AVX/AVX2/BMI/F16C" OFF)

# Resolve local workspace JoltPhysics first, then extern/JoltPhysics, then FetchContent v5.7.0
if(NOT JOLTSIM_JOLT_DIR)
  if(EXISTS "${CMAKE_CURRENT_LIST_DIR}/../JoltPhysics/Build/CMakeLists.txt")
    set(JOLTSIM_JOLT_DIR "${CMAKE_CURRENT_LIST_DIR}/../JoltPhysics" CACHE PATH "Path to JoltPhysics root")
  elseif(EXISTS "${CMAKE_CURRENT_LIST_DIR}/extern/JoltPhysics/Build/CMakeLists.txt")
    set(JOLTSIM_JOLT_DIR "${CMAKE_CURRENT_LIST_DIR}/extern/JoltPhysics" CACHE PATH "Path to JoltPhysics root")
  else()
    include(FetchContent)
    if(POLICY CMP0169)
      cmake_policy(SET CMP0169 OLD)
    endif()
    FetchContent_Declare(
      JoltPhysics
      GIT_REPOSITORY https://github.com/jrouwe/JoltPhysics.git
      GIT_TAG cf16769bb0ede9c45d57d06068ff0689e9702f5c # v5.7.0
      GIT_SHALLOW TRUE
    )
    FetchContent_GetProperties(JoltPhysics)
    if(NOT joltphysics_POPULATED)
      FetchContent_Populate(JoltPhysics)
    endif()
    set(JOLTSIM_JOLT_DIR "${joltphysics_SOURCE_DIR}" CACHE PATH "Path to JoltPhysics root")
  endif()
endif()

# Configure JoltPhysics options BEFORE add_subdirectory
if(JOLTSIM_PORTABLE_SIMD)
  set(USE_AVX OFF CACHE BOOL "" FORCE)
  set(USE_AVX2 OFF CACHE BOOL "" FORCE)
  set(USE_F16C OFF CACHE BOOL "" FORCE)
  set(USE_LZCNT OFF CACHE BOOL "" FORCE)
  set(USE_TZCNT OFF CACHE BOOL "" FORCE)
  set(USE_FMADD OFF CACHE BOOL "" FORCE)
endif()
set(DOUBLE_PRECISION ${JOLTSIM_DOUBLE_PRECISION} CACHE BOOL "" FORCE)
set(CROSS_PLATFORM_DETERMINISTIC ${JOLTSIM_CROSS_PLATFORM_DETERMINISTIC} CACHE BOOL "" FORCE)
set(OBJECT_LAYER_BITS 16 CACHE STRING "" FORCE)
set(CPP_RTTI_ENABLED OFF CACHE BOOL "" FORCE)
set(CPP_EXCEPTIONS_ENABLED OFF CACHE BOOL "" FORCE)
set(ENABLE_ALL_WARNINGS OFF CACHE BOOL "" FORCE)
set(ENABLE_INSTALL OFF CACHE BOOL "" FORCE)
set(INTERPROCEDURAL_OPTIMIZATION OFF CACHE BOOL "" FORCE)
set(JPH_USE_DX12 OFF CACHE BOOL "" FORCE)
set(JPH_USE_VK OFF CACHE BOOL "" FORCE)
set(JPH_USE_MTL OFF CACHE BOOL "" FORCE)
set(JPH_USE_CPU_COMPUTE OFF CACHE BOOL "" FORCE)
set(DEBUG_RENDERER_IN_DEBUG_AND_RELEASE OFF CACHE BOOL "" FORCE)
set(PROFILER_IN_DEBUG_AND_RELEASE OFF CACHE BOOL "" FORCE)
set(ENABLE_OBJECT_STREAM OFF CACHE BOOL "" FORCE)
set(JPH_BUILD_SHARED_LIBS OFF CACHE BOOL "" FORCE)
set(USE_STATIC_MSVC_RUNTIME_LIBRARY OFF CACHE BOOL "" FORCE)

add_subdirectory("${JOLTSIM_JOLT_DIR}/Build" "${CMAKE_CURRENT_BINARY_DIR}/jolt_build" EXCLUDE_FROM_ALL)

# Python & nanobind
find_package(Python 3.10 COMPONENTS Interpreter Development.Module REQUIRED)
execute_process(
  COMMAND "${Python_EXECUTABLE}" -m nanobind --cmake_dir
  OUTPUT_STRIP_TRAILING_WHITESPACE
  OUTPUT_VARIABLE nanobind_ROOT
)
find_package(nanobind CONFIG REQUIRED)

nanobind_add_module(_core
  src/jolt_context.cpp
  src/articulation.cpp
  src/sensors.cpp
  src/ik.cpp
  src/world.cpp
  src/vec_world.cpp
  src/python/module.cpp
)

target_include_directories(_core PRIVATE
  "${CMAKE_CURRENT_LIST_DIR}/include"
  "${JOLTSIM_JOLT_DIR}"
)

target_link_libraries(_core PRIVATE Jolt)

if(NOT MSVC)
  target_compile_options(_core PRIVATE -Wall -Wextra -Wno-unused-parameter)
endif()

install(TARGETS _core LIBRARY DESTINATION .)
