add_executable(touka-gen-fake-model gen_fake_model.c)
target_link_libraries(touka-gen-fake-model PRIVATE touka_testutil touka_util)
