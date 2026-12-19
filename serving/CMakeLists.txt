
# ============================================================
# LLM Serving
# ============================================================

find_package(Threads REQUIRED)

include(CTest)

# ============================================================
# Source Revision
# ============================================================

execute_process(
    COMMAND git rev-parse --short=12 HEAD
    WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}"
    OUTPUT_VARIABLE SERVING_SOURCE_COMMIT
    OUTPUT_STRIP_TRAILING_WHITESPACE
    ERROR_QUIET
)

if(NOT SERVING_SOURCE_COMMIT)
    set(SERVING_SOURCE_COMMIT "unknown")
endif()

# ============================================================
# Serving Backend Library
# ============================================================

add_library(serving_backend STATIC
    src/request.cpp
    src/request_manager.cpp
    src/http.cpp
    src/http_parser.cpp
    src/json_parser.cpp
    src/llama_backend.cpp
    src/async_engine.cpp
    src/server.cpp
)

target_include_directories(serving_backend
    PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR}/include
)

target_compile_features(serving_backend
    PUBLIC
        cxx_std_17
)

target_link_libraries(serving_backend
    PUBLIC
        llama
        network_lib
        vendor::nlohmann
        Threads::Threads
)

# ============================================================
# Serving Server
# ============================================================

add_executable(serving_server
    src/main.cpp
)

target_link_libraries(serving_server
    PRIVATE
        serving_backend
)

target_compile_features(serving_server
    PRIVATE
        cxx_std_17
)

# ============================================================
# Baseline Benchmark
# ============================================================

add_executable(serving_bench
    benchmark/serving_bench.cpp
)

target_link_libraries(serving_bench
    PRIVATE
        serving_backend
)

target_compile_features(serving_bench
    PRIVATE
        cxx_std_17
)

target_compile_definitions(serving_bench
    PRIVATE
        SERVING_SOURCE_COMMIT="${SERVING_SOURCE_COMMIT}"
        SERVING_LLAMA_VERSION="${LLAMA_VERSION}"
        SERVING_BUILD_TYPE="$<CONFIG>"
        SERVING_CXX_COMPILER="${CMAKE_CXX_COMPILER_ID} ${CMAKE_CXX_COMPILER_VERSION}"
)

message(STATUS "Serving source commit: ${SERVING_SOURCE_COMMIT}")
message(STATUS "Serving llama.cpp version: ${LLAMA_VERSION}")

# ============================================================
# Tests
# ============================================================

if(BUILD_TESTING)

    # --------------------------------------------------------
    # BoundedQueue Test
    # --------------------------------------------------------

    add_executable(serving_bounded_queue_test
        tests/bounded_queue_test.cpp
    )

    target_include_directories(serving_bounded_queue_test
        PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}/include
    )

    target_link_libraries(serving_bounded_queue_test
        PRIVATE
            Threads::Threads
    )

    target_compile_features(serving_bounded_queue_test
        PRIVATE
            cxx_std_17
    )

    add_test(
        NAME serving_bounded_queue_test
        COMMAND serving_bounded_queue_test
    )

    # --------------------------------------------------------
    # AsyncEngine Test
    # --------------------------------------------------------

    add_executable(serving_async_engine_test
        tests/async_engine_test.cpp
    )

    target_link_libraries(serving_async_engine_test
        PRIVATE
            serving_backend
    )

    target_compile_features(serving_async_engine_test
        PRIVATE
            cxx_std_17
    )

    add_test(
        NAME serving_async_engine_test
        COMMAND serving_async_engine_test
    )

    # --------------------------------------------------------
    # Unit / Integration Tests
    # --------------------------------------------------------

    function(serving_add_backend_test target source)
        add_executable(${target} ${source})
        target_link_libraries(${target} PRIVATE serving_backend)
        target_compile_features(${target} PRIVATE cxx_std_17)
        add_test(NAME ${target} COMMAND ${target})
    endfunction()

    serving_add_backend_test(serving_utf8_stream_test tests/test_utf8_stream.cpp)
    serving_add_backend_test(serving_request_test tests/test_request.cpp)
    serving_add_backend_test(serving_request_manager_test tests/test_request_manager.cpp)
    serving_add_backend_test(serving_http_parser_test tests/test_http_parser.cpp)
    serving_add_backend_test(serving_json_parser_test tests/test_json_parser.cpp)
    serving_add_backend_test(serving_server_test tests/test_server.cpp)
    serving_add_backend_test(serving_real_model_test tests/test_real_model.cpp)

    # 未设置 SERVING_TEST_MODEL 时跳过真实模型测试。
    set_tests_properties(serving_real_model_test PROPERTIES SKIP_RETURN_CODE 77)

endif()
