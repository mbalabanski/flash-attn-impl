cmake_minimum_required(VERSION 3.18)

project(FlashAttention LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_EXTENSIONS OFF)

set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
  set(CMAKE_CUDA_ARCHITECTURES 75 CACHE STRING "CUDA architectures to build for")
endif()

find_package(CUDAToolkit REQUIRED)

add_library(attention
  src/cublas_functionality.cu
  src/naive_attention.cu
  src/flash_attention.cu
)

target_include_directories(attention
  PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)

target_link_libraries(attention
  PUBLIC
    CUDA::cudart
    CUDA::cublas
)

target_compile_options(attention
  PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr>
    $<$<COMPILE_LANGUAGE:CUDA>:-lineinfo>
)

add_executable(attention_benchmark
  src/benchmark.cu
)

target_link_libraries(attention_benchmark
  PRIVATE
    attention
)

target_compile_options(attention_benchmark
  PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:-lineinfo>
)

find_program(NSYS_EXECUTABLE nsys)
if(NSYS_EXECUTABLE)
  add_custom_target(profile_nsys
    COMMAND ${NSYS_EXECUTABLE} profile
            --force-overwrite=true
            --trace=cuda,nvtx
            --output=${CMAKE_BINARY_DIR}/attention_benchmark_nsys
            $<TARGET_FILE:attention_benchmark>
    DEPENDS attention_benchmark
    USES_TERMINAL
    COMMENT "Profiling attention_benchmark with NVIDIA Nsight Systems"
  )
else()
  message(STATUS "NVIDIA Nsight Systems CLI (nsys) was not found; profile_nsys target is unavailable")
endif()

find_program(NCU_EXECUTABLE ncu)
if(NCU_EXECUTABLE)
  add_custom_target(profile_ncu
    COMMAND ${NCU_EXECUTABLE}
            --force-overwrite
            --set full
            --export ${CMAKE_BINARY_DIR}/attention_benchmark_ncu
            $<TARGET_FILE:attention_benchmark>
    DEPENDS attention_benchmark
    USES_TERMINAL
    COMMENT "Profiling attention_benchmark with NVIDIA Nsight Compute"
  )
else()
  message(STATUS "NVIDIA Nsight Compute CLI (ncu) was not found; profile_ncu target is unavailable")
endif()
