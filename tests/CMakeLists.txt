function(touka_add_test name)
    add_executable(${name} ${name}.c)
    target_link_libraries(${name} PRIVATE touka_util touka_pal touka_loader touka_backend_cpu
                                          touka_testutil)
    add_test(NAME ${name} COMMAND ${name})
endfunction()

touka_add_test(test_smoke)
touka_add_test(test_json_scan)
touka_add_test(test_loader)
touka_add_test(test_tokenizer)
touka_add_test(test_sha256)
touka_add_test(test_cpu_backend)
touka_add_test(test_cpu_ops)
