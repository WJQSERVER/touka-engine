set(TOUKA_INCLUDE_DIR ${CMAKE_CURRENT_SOURCE_DIR}/../include)

add_library(touka_util STATIC
    util/log.c
    util/metrics.c
    util/status.c
    util/version.c
    util/budget.c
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
        add_library(touka_vk STATIC backends/vk/vk_backend.c)
        target_include_directories(touka_vk PUBLIC ${TOUKA_INCLUDE_DIR})
        target_link_libraries(touka_vk PUBLIC touka_pal touka_util Vulkan::Vulkan)
    else()
        message(STATUS "Vulkan SDK not found — touka_vk disabled (TOUKA_BUILD_VK=ON ignored)")
    endif()
endif()

add_library(touka_testutil STATIC
    testutil/fake_model.c
    testutil/tmpdir.c)
target_include_directories(touka_testutil PUBLIC ${TOUKA_INCLUDE_DIR})
target_link_libraries(touka_testutil PUBLIC touka_util)

add_library(touka_runtime STATIC runtime/backend_loader.c)
target_include_directories(touka_runtime PUBLIC ${TOUKA_INCLUDE_DIR})
target_link_libraries(touka_runtime PUBLIC touka_pal touka_util)

add_executable(touka app/main.c app/cmd_ladder.c)
target_link_libraries(touka PRIVATE touka_runtime touka_loader touka_util touka_pal touka_backend_cpu)
