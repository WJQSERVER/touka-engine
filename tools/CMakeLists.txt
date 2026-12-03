add_executable(touka-gen-fake-model gen_fake_model.c)
target_link_libraries(touka-gen-fake-model PRIVATE touka_testutil touka_util)

# Plugin validation tools are plain C23 (dlsym only) — build them in every CI
# path so ABI/vtable mistakes are caught by clang-23, not just on the T4 box.
foreach(pair IN ITEMS "touka_imma_test:imma_test.c" "touka_gemv_i8_bench:gemv_i8_bench.c")
    string(REPLACE ":" ";" parts "${pair}")
    list(GET parts 0 tool)
    list(GET parts 1 src)
    add_executable(${tool} ${src})
    target_include_directories(${tool} PRIVATE ${CMAKE_SOURCE_DIR}/include)
    target_link_libraries(${tool} PRIVATE ${CMAKE_DL_LIBS})
endforeach()
