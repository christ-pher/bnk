cmake_minimum_required(VERSION 3.24)

# bnk: V100 (sm_70) multi-GPU (1-3x V100) + host-RAM inference engine covering six architectures:
# qwen4exp (src/engine), qwen35 dense (src/dense), deepseek41 (src/deepseek), inkling2_loop (src/inkling),
# nemochonk (src/chonk), and muse-glimmer (src/muse).
if(NOT DEFINED CMAKE_CUDA_COMPILER)
  set(CMAKE_CUDA_COMPILER /usr/local/cuda-12.8/bin/nvcc)
endif()
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
  set(CMAKE_CUDA_ARCHITECTURES 70)
endif()
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

project(bnk LANGUAGES C CXX CUDA)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 20)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

find_package(CUDAToolkit REQUIRED)
find_package(Threads REQUIRED)

# ---- vendored ggml: CPU backend only (quant formats, AVX2 dot products, gguf parser)
set(GGML_CUDA OFF CACHE BOOL "" FORCE)
set(GGML_NATIVE ON CACHE BOOL "" FORCE)
set(GGML_OPENMP OFF CACHE BOOL "" FORCE)
set(GGML_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(GGML_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
set(BUILD_SHARED_LIBS OFF CACHE BOOL "" FORCE)
set(GGML_BACKEND_DL OFF CACHE BOOL "" FORCE)
add_subdirectory(third_party/ggml EXCLUDE_FROM_ALL)

set(BNK_CUDA_FLAGS -lineinfo --use_fast_math -Xptxas=-v -Wno-deprecated-gpu-targets
    --expt-relaxed-constexpr -diag-suppress=177,550)
set(BNK_CUDA_FLAGS_QUIET -lineinfo --use_fast_math -Wno-deprecated-gpu-targets
    --expt-relaxed-constexpr -diag-suppress=177,550)

add_library(bnk_core STATIC
  src/core/gguf_model.cpp
  src/core/model.cpp
  src/core/expert_cache.cpp
  src/core/vmem.cpp
  src/core/pinned.cpp
  src/cpu/expert_pool.cpp
  src/cpu/kernels.cpp
  src/cpu/mdot.cpp
  src/kernels/quant_gemv.cu
  src/kernels/gemv_r.cu
  src/kernels/rfmt.cpp
  src/kernels/ops.cu
  src/kernels/moe.cu
  src/kernels/moe_tc.cu
  src/kernels/qsa.cu
  src/kernels/bnkv.cu
  src/engine/engine.cpp
  src/engine/mtp.cpp
  src/engine/generate.cpp
  src/engine/park.cpp
  src/engine/sampler.cpp
  src/server/serve.cpp
  src/engine/prefill.cpp
  src/kernels/gemm.cu
  src/dense/dense_model.cpp
  src/dense/dense_engine.cpp
  src/dense/dense_prefill.cpp
  src/dense/dense_mtp.cpp
  src/dense/dense_ops.cu
  src/dense/dense_attn.cu
  src/dense/dense_dflash.cpp
  src/dense/dense_dflash_ops.cu
  src/vision/vision.cu
  src/vision/images.cpp
  src/deepseek/ds_model.cpp
  src/deepseek/ds_ops.cu
  src/deepseek/ds_engine.cpp
  src/deepseek/ds_prefill.cpp
  src/deepseek/ds_park.cpp
  src/deepseek/ds_spark.cpp
  src/inkling/ink_model.cpp
  src/inkling/ink_ops.cu
  src/inkling/ink_moe.cu
  src/inkling/ink_attn.cu
  src/inkling/ink_spark.cu
  src/inkling/ink_engine.cpp
  src/chonk/chonk_model.cpp
  src/chonk/chonk_offload.cpp
  src/chonk/chonk_ops.cu
  src/chonk/chonk_dsa.cu
  src/chonk/chonk_mtp.cpp
  src/chonk/chonk_engine.cpp
  src/muse/muse_model.cpp
  src/muse/muse_ops.cu
  src/muse/muse_dflash.cpp
  src/muse/muse_engine.cpp
)
target_include_directories(bnk_core PUBLIC src third_party/ggml/include third_party/ggml/src)
target_link_libraries(bnk_core PUBLIC ggml ggml-base ggml-cpu CUDA::cudart CUDA::cublas CUDA::cuda_driver Threads::Threads)
target_compile_options(bnk_core PRIVATE
  $<$<COMPILE_LANGUAGE:CUDA>:${BNK_CUDA_FLAGS_QUIET}>
  $<$<COMPILE_LANGUAGE:CXX>:-O3 -march=native -Wall -Wno-unused-function>)
set_target_properties(bnk_core PROPERTIES CUDA_SEPARABLE_COMPILATION OFF)

add_executable(test_ds_ops tests/test_ds_ops.cu)
target_link_libraries(test_ds_ops PRIVATE bnk_core)
target_compile_options(test_ds_ops PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:${BNK_CUDA_FLAGS_QUIET}>)
add_executable(test_ds_gemv tests/test_ds_gemv.cu)
target_link_libraries(test_ds_gemv PRIVATE bnk_core)
target_compile_options(test_ds_gemv PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:${BNK_CUDA_FLAGS_QUIET}>)
add_executable(test_ds_cpu tests/test_ds_cpu.cpp)
target_link_libraries(test_ds_cpu PRIVATE bnk_core)
add_executable(test_ds_3stage tests/test_ds_3stage.cpp)
target_link_libraries(test_ds_3stage PRIVATE bnk_core)
add_executable(bench_dense_attn tests/bench_dense_attn.cu)
target_link_libraries(bench_dense_attn PRIVATE bnk_core)
add_executable(bench_iq2xxs tests/bench_iq2xxs.cpp)
target_link_libraries(bench_iq2xxs PRIVATE bnk_core)
target_compile_options(bench_iq2xxs PRIVATE -O3 -march=native)
add_executable(bench_ds_cpu tests/bench_ds_cpu.cpp)
target_link_libraries(bench_ds_cpu PRIVATE bnk_core)
add_executable(bench_ds_attn tests/bench_ds_attn.cu)
target_link_libraries(bench_ds_attn PRIVATE bnk_core)
add_executable(bench_ds_index tests/bench_ds_index.cu)
target_link_libraries(bench_ds_index PRIVATE bnk_core)
add_executable(bench_ds_o_proj tests/bench_ds_o_proj.cu)
target_link_libraries(bench_ds_o_proj PRIVATE bnk_core)
add_executable(test_lora tests/test_lora.cu)
target_link_libraries(test_lora PRIVATE bnk_core)
add_executable(test_ablit tests/test_ablit.cu)
target_link_libraries(test_ablit PRIVATE bnk_core)
add_executable(test_kvq tests/test_kvq.cu)
target_link_libraries(test_kvq PRIVATE bnk_core)
add_executable(test_bnkv tests/test_bnkv.cu)
target_link_libraries(test_bnkv PRIVATE bnk_core)
target_compile_options(test_bnkv PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:${BNK_CUDA_FLAGS_QUIET}>)
add_executable(test_qwen4_kv tests/test_qwen4_kv.cu)
target_link_libraries(test_qwen4_kv PRIVATE bnk_core)
target_compile_options(test_qwen4_kv PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:${BNK_CUDA_FLAGS_QUIET}>)
add_executable(test_inkling tests/test_inkling.cpp)
target_link_libraries(test_inkling PRIVATE bnk_core)
add_executable(test_chonk_dsa tests/test_chonk_dsa.cu)
target_link_libraries(test_chonk_dsa PRIVATE bnk_core)
add_executable(test_chonk_offload tests/test_chonk_offload.cu)
target_link_libraries(test_chonk_offload PRIVATE bnk_core)
target_compile_options(test_chonk_offload PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:${BNK_CUDA_FLAGS_QUIET}>)
add_executable(test_expert_grow tests/test_expert_grow.cpp)
target_link_libraries(test_expert_grow PRIVATE bnk_core)
add_executable(test_chonk_counters tests/test_chonk_counters.cu)
target_link_libraries(test_chonk_counters PRIVATE bnk_core)
target_compile_options(test_chonk_counters PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:${BNK_CUDA_FLAGS_QUIET}>)
add_executable(test_chonk_vision tests/test_chonk_vision.cpp)
target_link_libraries(test_chonk_vision PRIVATE bnk_core)
add_executable(test_chonk tests/test_chonk.cpp)
target_link_libraries(test_chonk PRIVATE bnk_core)
add_executable(test_muse tests/test_muse.cpp)
target_link_libraries(test_muse PRIVATE bnk_core)
add_executable(bench_muse_prefill tests/bench_muse_prefill.cu)
target_link_libraries(bench_muse_prefill PRIVATE bnk_core)
target_compile_options(bench_muse_prefill PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:${BNK_CUDA_FLAGS_QUIET}>)
add_executable(bench_chonk tests/bench_chonk.cu)
target_link_libraries(bench_chonk PRIVATE bnk_core)
target_compile_options(bench_chonk PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:${BNK_CUDA_FLAGS_QUIET}>)
add_executable(bnk tools/bnk_main.cpp tools/make_engine.cpp)
target_link_libraries(bnk PRIVATE bnk_core)
add_executable(bnk-bench tools/bnk_bench.cpp tools/make_engine.cpp)
target_link_libraries(bnk-bench PRIVATE bnk_core)
target_compile_options(bnk-bench PRIVATE -O2 -march=native)
add_executable(requant_experts tools/requant_experts.cpp)
target_link_libraries(requant_experts PRIVATE bnk_core)
add_executable(convert_ds_engram tools/convert_ds_engram.cpp)
target_link_libraries(convert_ds_engram PRIVATE ggml-base Threads::Threads)
target_compile_options(convert_ds_engram PRIVATE -O3 -march=native -Wall)
target_compile_options(bnk PRIVATE -O2 -march=native)


option(BNK_BUILD_TESTS "build kernel tests" ON)
if(BNK_BUILD_TESTS)
  add_executable(test_busy_slots tests/test_busy_slots.cpp)
  target_include_directories(test_busy_slots PRIVATE src)
  add_executable(test_dequant tests/test_dequant.cu)
  target_link_libraries(test_dequant PRIVATE bnk_core)
  target_compile_options(test_dequant PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:${BNK_CUDA_FLAGS_QUIET}>)
endif()

add_executable(bench_cpu_experts tests/bench_cpu_experts.cpp)
target_link_libraries(bench_cpu_experts PRIVATE bnk_core)
add_executable(test_cpu_kernels tests/test_cpu_kernels.cpp)
target_link_libraries(test_cpu_kernels PRIVATE bnk_core)
add_executable(test_expert_counts tests/test_expert_counts.cpp)
target_link_libraries(test_expert_counts PRIVATE bnk_core)
add_executable(bench_qsa_attn tests/bench_qsa_attn.cu)
target_link_libraries(bench_qsa_attn PRIVATE bnk_core)
target_compile_options(bench_qsa_attn PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:${BNK_CUDA_FLAGS_QUIET}>)
add_executable(bench_gemv tests/bench_gemv.cu)
target_link_libraries(bench_gemv PRIVATE bnk_core)
target_compile_options(bench_gemv PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:${BNK_CUDA_FLAGS_QUIET}>)
add_executable(bench_sampler tests/bench_sampler.cpp)
target_link_libraries(bench_sampler PRIVATE bnk_core)
add_executable(test_sampler tests/test_sampler.cpp)
target_link_libraries(test_sampler PRIVATE bnk_core)
add_executable(test_sampler_gpu tests/test_sampler_gpu.cu)
target_link_libraries(test_sampler_gpu PRIVATE bnk_core)
target_compile_options(test_sampler_gpu PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:${BNK_CUDA_FLAGS_QUIET}>)
add_executable(bench_moe_plan tests/bench_moe_plan.cu)
target_link_libraries(bench_moe_plan PRIVATE bnk_core)
add_executable(bench_moe tests/bench_moe.cu)
target_link_libraries(bench_moe PRIVATE bnk_core)
target_compile_options(bench_moe PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:${BNK_CUDA_FLAGS_QUIET}>)
add_executable(bench_xfer tests/bench_xfer.cu)
target_link_libraries(bench_xfer PRIVATE CUDA::cudart)
add_executable(bench_hw tests/bench_hw.cu)
target_link_libraries(bench_hw PRIVATE CUDA::cudart CUDA::nvml)
add_executable(bench_gemm tests/bench_gemm.cu)
target_link_libraries(bench_gemm PRIVATE CUDA::cublas CUDA::cublasLt CUDA::cudart)
add_executable(test_moe_tc tests/test_moe_tc.cu)
target_link_libraries(test_moe_tc PRIVATE bnk_core)
add_executable(bench_moe_tc tests/bench_moe_tc.cu)
target_link_libraries(bench_moe_tc PRIVATE bnk_core)
target_compile_options(bench_moe_tc PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:${BNK_CUDA_FLAGS_QUIET}>)
add_executable(bench_expert_gemm tests/bench_expert_gemm.cu)
target_link_libraries(bench_expert_gemm PRIVATE CUDA::cublas CUDA::cudart)
target_compile_options(test_moe_tc PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:${BNK_CUDA_FLAGS_QUIET}>)
add_executable(test_topk tests/test_topk.cu)
target_link_libraries(test_topk PRIVATE bnk_core)
target_compile_options(test_topk PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:${BNK_CUDA_FLAGS_QUIET}>)
add_executable(test_vision tests/test_vision.cpp)
target_link_libraries(test_vision PRIVATE bnk_core)
add_executable(test_vmem_drain tests/test_vmem_drain.cu)
target_link_libraries(test_vmem_drain PRIVATE bnk_core)
target_compile_options(test_vmem_drain PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:${BNK_CUDA_FLAGS_QUIET}>)
add_executable(test_agnes_bf16 tests/test_agnes_bf16.cu)
target_link_libraries(test_agnes_bf16 PRIVATE bnk_core)
target_compile_options(test_agnes_bf16 PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:${BNK_CUDA_FLAGS_QUIET}>)
