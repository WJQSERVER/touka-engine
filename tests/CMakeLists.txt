function(touka_add_test name)
    add_executable(${name} ${name}.c)
    target_link_libraries(${name} PRIVATE touka_util touka_pal touka_loader touka_backend_cpu
                                          touka_testutil touka_runtime touka_pager)
    add_test(NAME ${name} COMMAND ${name})
endfunction()

touka_add_test(test_smoke)
touka_add_test(test_json_scan)
touka_add_test(test_loader)
touka_add_test(test_tokenizer)
touka_add_test(test_sha256)
touka_add_test(test_cpu_backend)
touka_add_test(test_cpu_ops)
touka_add_test(test_cpu_attn)
touka_add_test(test_cpu_moe)
touka_add_test(test_mini_forward)
touka_add_test(test_backend_loader)
touka_add_test(test_kslot)
touka_add_test(test_attn_split_merge)

if(TARGET touka_vk)
    touka_add_test(test_vk_backend)
    target_link_libraries(test_vk_backend PRIVATE touka_vk)
endif()

# Test plugin exercising the host-side dlopen/ABI machinery (no CUDA needed).
add_library(touka_fake_plugin MODULE fake_plugin.c)
target_link_libraries(touka_fake_plugin PRIVATE touka_backend_cpu)
target_compile_definitions(test_backend_loader PRIVATE
    TOUKA_TEST_PLUGIN_PATH="$<TARGET_FILE:touka_fake_plugin>")
