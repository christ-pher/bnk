cmake_minimum_required(VERSION 3.22)
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
  set(CMAKE_CUDA_ARCHITECTURES 70)
endif()
project(bnkv LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 20)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

if(NOT DEFINED CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

find_package(CUDAToolkit REQUIRED)

add_library(bnkv STATIC src/bnkv.cu)
target_include_directories(bnkv PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(bnkv PUBLIC CUDA::cudart)
target_compile_options(bnkv PRIVATE
  $<$<COMPILE_LANGUAGE:CUDA>:-O3 --use_fast_math --expt-relaxed-constexpr -Wno-deprecated-gpu-targets>
  $<$<COMPILE_LANGUAGE:CXX>:-O3>)

add_executable(test_bnkv tests/test_bnkv.cu)
target_link_libraries(test_bnkv PRIVATE bnkv)
target_compile_options(test_bnkv PRIVATE
  $<$<COMPILE_LANGUAGE:CUDA>:-O3 --use_fast_math --expt-relaxed-constexpr -Wno-deprecated-gpu-targets>)
