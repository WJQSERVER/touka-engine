cmake_minimum_required(VERSION 3.28)

project(touka-engine
    VERSION 0.1.0
    DESCRIPTION "Cross-platform heterogeneous LLM inference engine (C23, Vulkan base + CUDA tensor plugin)"
    LANGUAGES C)

option(TOUKA_BUILD_TESTS "Build unit tests" ON)
option(TOUKA_WERROR "Treat all warnings as errors (charter: zero-warning builds)" ON)
option(TOUKA_BUILD_CUDA "Build the CUDA backend plugin (requires nvcc, CUDA Toolkit >= 12)" OFF)
option(TOUKA_PLUGIN_ONLY
       "Build backend plugins only — no C23 host targets (used by the cuda-gate CI)" OFF)

# ---------------------------------------------------------------------------
# D1 (plan v1.1): hard-lock LLVM/Clang >= 23 for ALL C compilation (host tools
# included), plugin-only builds alike — gcc is not an accepted toolchain
# anywhere. The CUDA plugin itself is nvcc-owned (charter §2.1); the CI gate
# container installs clang-23 so even plugin-only builds honor the lock.
# ---------------------------------------------------------------------------
if(NOT CMAKE_C_COMPILER_ID MATCHES "Clang")
    message(FATAL_ERROR
        "touka-engine requires LLVM/Clang as the C compiler (found '${CMAKE_C_COMPILER_ID}'). "
        "MSVC cl.exe is not supported by the charter.")
endif()
if(CMAKE_C_COMPILER_VERSION VERSION_LESS 23)
    message(FATAL_ERROR
        "touka-engine hard-locks Clang >= 23 (found ${CMAKE_C_COMPILER_VERSION}). "
        "Linux: wget -qO- https://apt.llvm.org/llvm.sh | sudo bash -s -- 23 ; "
        "Windows: clang+llvm-23.1.0-x86_64-pc-windows-msvc.tar.xz from llvm-project releases.")
endif()

set(CMAKE_C_STANDARD 23)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_C_EXTENSIONS OFF)

# Host static libs get linked into backend plugins (.so/.dll); PIC is required
# for that (e.g. thread_local relocations in shared objects).
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

# Language-scoped: nvcc's -Werror does not understand C-only warning names
# like implicit-function-declaration, so these must stay C-only.
add_compile_options(
    $<$<COMPILE_LANGUAGE:C>:-O3>
    $<$<COMPILE_LANGUAGE:C>:-Wall>
    $<$<COMPILE_LANGUAGE:C>:-Wextra>
    $<$<COMPILE_LANGUAGE:C>:-Werror=implicit-function-declaration>
)
if(TOUKA_WERROR)
    add_compile_options($<$<COMPILE_LANGUAGE:C>:-Werror>)
endif()

# MSVC's CRT marks fopen/strcpy & co. as deprecated ("use fopen_s"). The
# charter targets portable C23, not Microsoft-specific _s functions; bounded
# usage is enforced by review + tests instead.
if(WIN32)
    add_compile_definitions(_CRT_SECURE_NO_WARNINGS)
endif()

find_package(Threads REQUIRED)

# Plugin validation tools are plain C23 (dlsym only) — defined in every build
# path (including CUDA plugin-only) so ABI/vtable mistakes are caught by the
# clang-23 CI before the T4 run.
if(NOT WIN32) # these use POSIX dlfcn.h; Colab/Linux validation only
    foreach(pair IN ITEMS "touka_imma_test:imma_test.c" "touka_gemv_i8_bench:gemv_i8_bench.c" "touka_qkv_bench:qkv_bench.c" "touka_attn_paged_bench:attn_paged_bench.c" "touka_gemm_bench:gemm_bench.c" "touka_pack_test:pack_test.c" "touka_moe_i8_test:moe_i8_test.c" "touka_refmt_decode:refmt_decode.c" "touka_k8v4_test:k8v4_test.c" "touka_adapt_test:adapt_test.c" "touka_sse_smoke:sse_smoke.c" "touka_tps_bench:tps_bench.c")
        string(REPLACE ":" ";" parts "${pair}")
        list(GET parts 0 tool)
        list(GET parts 1 src)
        add_executable(${tool} tools/${src})
        target_include_directories(${tool} PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
        target_link_libraries(${tool} PRIVATE ${CMAKE_DL_LIBS} Threads::Threads)
    endforeach()
    if(TARGET touka_attn_paged_bench)
        target_link_libraries(touka_attn_paged_bench PRIVATE m) # expf/sqrtf oracle
    endif()
    if(TARGET touka_gemm_bench)
        target_link_libraries(touka_gemm_bench PRIVATE m)
    endif()
    if(TARGET touka_pack_test)
        target_link_libraries(touka_pack_test PRIVATE m)
    endif()
    if(TARGET touka_k8v4_test)
        target_link_libraries(touka_k8v4_test PRIVATE m)
    endif()
    if(TARGET touka_moe_i8_test)
        target_link_libraries(touka_moe_i8_test PRIVATE m)
    endif()
    if(TARGET touka_refmt_decode)
        target_link_libraries(touka_refmt_decode PRIVATE m)
    endif()
    if(TARGET touka_tps_bench)
        target_link_libraries(touka_tps_bench PRIVATE m)
    endif()
    if(TARGET touka_sse_smoke)
        # plugin-only builds do not create the touka_sse library; compile the
        # server directly into the smoke tool so the Colab GPU path still works.
        target_sources(touka_sse_smoke PRIVATE src/app/sse_server.c)
        add_test(NAME sse_smoke COMMAND touka_sse_smoke 18117)
    endif()
    if(TARGET touka_adapt_test)
        target_link_libraries(touka_adapt_test PRIVATE m)
    endif()
endif()

if(NOT TOUKA_PLUGIN_ONLY)
    enable_testing()
endif()

if(NOT TOUKA_PLUGIN_ONLY)
    add_subdirectory(src)
    add_subdirectory(tools)
    if(TOUKA_BUILD_TESTS)
        add_subdirectory(tests)
    endif()
endif()

# CUDA backend plugin: built by nvcc only, never linked into the C23 host
# binary (charter §3.3). Loaded at runtime via touka_backend_load().
if(TOUKA_BUILD_CUDA)
    enable_language(CUDA)
    set(CMAKE_CUDA_STANDARD 20)
    set(CMAKE_CUDA_STANDARD_REQUIRED ON)
    add_library(touka_cuda MODULE plugins/cuda/touka_cuda.cu)
    set_property(TARGET touka_cuda PROPERTY CUDA_ARCHITECTURES 75)
    target_include_directories(touka_cuda PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
endif()
