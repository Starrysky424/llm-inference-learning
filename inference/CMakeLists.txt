cmake_minimum_required(VERSION 3.14)

project(inference_learning LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if (CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    add_compile_options(
        -Wall
        -Wextra
        -Wpedantic
    )
endif()

include_directories(${CMAKE_CURRENT_SOURCE_DIR}/include)

add_library(inference_core
    src/tensor.cpp
    src/attention.cpp
    src/kv_cache.cpp
    src/block_manager.cpp
    src/block_table.cpp
    src/sampler.cpp
    src/topk_policy.cpp
)

enable_testing()

add_executable(test_attention
    tests/test_attention.cpp
)
target_link_libraries(test_attention PRIVATE inference_core)
add_test(NAME test_attention COMMAND test_attention)

add_executable(test_kv_cache
    tests/test_kv_cache.cpp
)
target_link_libraries(test_kv_cache PRIVATE inference_core)
add_test(NAME test_kv_cache COMMAND test_kv_cache)

add_executable(test_block_manager
    tests/test_block_manager.cpp
)
target_link_libraries(test_block_manager PRIVATE inference_core)
add_test(NAME test_block_manager COMMAND test_block_manager)

add_executable(test_block_table
    tests/test_block_table.cpp
)
target_link_libraries(test_block_table PRIVATE inference_core)
add_test(NAME test_block_table COMMAND test_block_table)

add_executable(test_sampler
    tests/test_sampler.cpp
)
target_link_libraries(test_sampler PRIVATE inference_core)
add_test(NAME test_sampler COMMAND test_sampler)

add_executable(test_topk_policy
    tests/test_topk_policy.cpp
)
target_link_libraries(test_topk_policy PRIVATE inference_core)
add_test(NAME test_topk_policy COMMAND test_topk_policy)

# Logical Position / Physical Slot / Physical Block 映射专项测试。
add_executable(test_position_mapping
    tests/test_position_mapping.cpp
)
target_link_libraries(test_position_mapping PRIVATE inference_core)
add_test(NAME test_position_mapping COMMAND test_position_mapping)