cmake_minimum_required(VERSION 3.28)

project(touka-engine
    VERSION 0.1.0
    DESCRIPTION "Cross-platform heterogeneous LLM inference engine (C23, Vulkan base + CUDA tensor plugin)"
    LANGUAGES C)

# ---------------------------------------------------------------------------
# D1 (plan v1.1): hard-lock LLVM/Clang >= 23. MSVC cl.exe is rejected by charter
# (no full C23: #embed / _BitInt / nullptr). clang-cl is acceptable in principle
# but CI pins plain clang from the LLVM 23.1.0 release assets.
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

option(TOUKA_BUILD_TESTS "Build unit tests" ON)
option(TOUKA_WERROR "Treat all warnings as errors (charter: zero-warning builds)" ON)
option(TOUKA_BUILD_CUDA "Build the CUDA backend plugin (requires nvcc, CUDA Toolkit >= 12)" OFF)

add_compile_options(
    -O3
    -Wall
    -Wextra
    -Werror=implicit-function-declaration
)
if(TOUKA_WERROR)
    add_compile_options(-Werror)
endif()

# MSVC's CRT marks fopen/strcpy & co. as deprecated ("use fopen_s"). The
# charter targets portable C23, not Microsoft-specific _s functions; bounded
# usage is enforced by review + tests instead.
if(WIN32)
    add_compile_definitions(_CRT_SECURE_NO_WARNINGS)
endif()

find_package(Threads REQUIRED)

enable_testing()

add_subdirectory(src)
add_subdirectory(tools)
if(TOUKA_BUILD_TESTS)
    add_subdirectory(tests)
endif()

# CUDA backend plugin: built by nvcc only, never linked into the C23 host
# binary (charter §3.3). Loaded at runtime via touka_backend_load().
if(TOUKA_BUILD_CUDA)
    enable_language(CUDA)
    set(CMAKE_CUDA_STANDARD 20)
    set(CMAKE_CUDA_STANDARD_REQUIRED ON)
    add_library(touka_cuda MODULE plugins/cuda/touka_cuda.cu)
    set_property(TARGET touka_cuda PROPERTY CUDA_ARCHITECTURES 75)
endif()
