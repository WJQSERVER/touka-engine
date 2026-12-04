set(TOUKA_INCLUDE_DIR ${CMAKE_CURRENT_SOURCE_DIR}/../include)

add_library(touka_util STATIC
    util/log.c
    util/metrics.c
    util/status.c
    util/version.c
    util/budget.c
    util/planner.c
    util/sha256.c)
target_include_directories(touka_util PUBLIC ${TOUKA_INCLUDE_DIR})
target_link_libraries(touka_util PUBLIC touka_pal)

if(WIN32)
    add_library(touka_pal STATIC pal/pal_win32.c)
else()
    add_library(touka_pal STATIC pal/pal_posix.c)
endif()
target_include_directories(touka_pal PUBLIC ${TOUKA_INCLUDE_DIR})
target_link_libraries(touka_pal PUBLIC Threads::Threads)

add_library(touka_loader STATIC
    loader/json_scan.c
    loader/loader.c
    loader/tokenizer.c)
target_include_directories(touka_loader PUBLIC ${TOUKA_INCLUDE_DIR})
target_link_libraries(touka_loader PUBLIC touka_pal touka_util)

add_library(touka_pager STATIC pager/kslot.c)
target_include_directories(touka_pager PUBLIC ${TOUKA_INCLUDE_DIR})
target_link_libraries(touka_pager PUBLIC touka_util)

add_library(touka_backend_cpu STATIC backends/cpu/cpu_backend.c)
target_include_directories(touka_backend_cpu PUBLIC ${TOUKA_INCLUDE_DIR})
target_link_libraries(touka_backend_cpu PUBLIC touka_pal touka_util)
if(UNIX)
    target_link_libraries(touka_backend_cpu PUBLIC m) # expf/sqrtf
endif()

# Built-in Vulkan compute backend (charter §3.3). Optional: skipped when the
# host has no Vulkan SDK/loader so plain CI stays green; lavapipe and real
# GPUs exercise it locally.
option(TOUKA_BUILD_VK "Build the built-in Vulkan backend (needs the Vulkan SDK)" ON)
if(TOUKA_BUILD_VK AND NOT TOUKA_PLUGIN_ONLY)
    find_package(Vulkan QUIET)
    if(Vulkan_FOUND)
        # SPIR-V: glslc → .spv into src/backends/vk/generated/, then C23 #embed
        # (clang's #embed resolves relative to the including file)
        find_program(GLSLC_EXECUTABLE glslc)
        set(TOUKA_VK_GEN_DIR ${CMAKE_CURRENT_SOURCE_DIR}/backends/vk/generated)
        set(TOUKA_VK_SHADERS
            trellis_gemv
            prefill_gemm
            attn_gqa3
            moe_router
            moe_act
            moe_reduce)
        file(MAKE_DIRECTORY ${TOUKA_VK_GEN_DIR})
        foreach(_shader ${TOUKA_VK_SHADERS})
            add_custom_command(
                OUTPUT ${TOUKA_VK_GEN_DIR}/${_shader}.spv
                COMMAND ${GLSLC_EXECUTABLE} --target-spv=spv1.5
                        ${CMAKE_CURRENT_SOURCE_DIR}/../shaders/${_shader}.comp
                        -o ${TOUKA_VK_GEN_DIR}/${_shader}.spv
                DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/../shaders/${_shader}.comp
                COMMENT "glslc: ${_shader}.comp -> generated/${_shader}.spv")
        endforeach()
        add_custom_target(vk_shaders
            DEPENDS ${TOUKA_VK_GEN_DIR}/trellis_gemv.spv
                    ${TOUKA_VK_GEN_DIR}/prefill_gemm.spv
                    ${TOUKA_VK_GEN_DIR}/attn_gqa3.spv
                    ${TOUKA_VK_GEN_DIR}/moe_router.spv
                    ${TOUKA_VK_GEN_DIR}/moe_act.spv
                    ${TOUKA_VK_GEN_DIR}/moe_reduce.spv)

        add_library(touka_vk STATIC backends/vk/vk_backend.c)
        add_dependencies(touka_vk vk_shaders)
        target_include_directories(touka_vk PUBLIC ${TOUKA_INCLUDE_DIR})
        target_link_libraries(touka_vk PUBLIC touka_pal touka_util Vulkan::Vulkan)
        if(GLSLC_EXECUTABLE)
            target_compile_definitions(touka_vk PRIVATE TOUKA_VK_HAS_GEMV_SHADER=1
                                        TOUKA_VK_HAS_GEMM_SHADER=1
                                        TOUKA_VK_HAS_ATTN_SHADER=1
                                        TOUKA_VK_HAS_MOE_SHADER=1)
        else()
            message(STATUS "glslc not found — vk compute kernels disabled (transfer-only backend)")
        endif()
    else()
        message(STATUS "Vulkan SDK not found — touka_vk disabled (TOUKA_BUILD_VK=ON ignored)")
    endif()
endif()

add_library(touka_testutil STATIC
    testutil/fake_model.c
    testutil/tmpdir.c)
target_include_directories(touka_testutil PUBLIC ${TOUKA_INCLUDE_DIR})
target_link_libraries(touka_testutil PUBLIC touka_util)

add_library(touka_runtime STATIC runtime/backend_loader.c runtime/forward.c runtime/tokenizer_bpe.c)
target_include_directories(touka_runtime PUBLIC ${TOUKA_INCLUDE_DIR})
target_link_libraries(touka_runtime PUBLIC touka_pal touka_util)

add_library(touka_sse STATIC app/sse_server.c)
target_include_directories(touka_sse PUBLIC ${TOUKA_INCLUDE_DIR})
target_link_libraries(touka_sse PUBLIC touka_util)

add_executable(touka app/main.c app/cmd_ladder.c app/cmd_serve.c)
target_link_libraries(touka PRIVATE touka_sse)
target_link_libraries(touka PRIVATE touka_runtime touka_loader touka_util touka_pal touka_backend_cpu)
if(TARGET touka_vk)
    target_link_libraries(touka PRIVATE touka_vk)
    target_compile_definitions(touka PRIVATE TOUKA_HAS_VK=1)
endif()
