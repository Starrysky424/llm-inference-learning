
# ============================================================
# LLM Serving - Backend Adapter
# ============================================================

# 获取当前 Git Commit，用于记录实验对应的源码版本。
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
# Backend Adapter Library
# ============================================================

add_library(serving_backend STATIC
    src/llama_backend.cpp
)

target_include_directories(serving_backend
    PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR}/include
)

target_compile_features(serving_backend
    PUBLIC
        cxx_std_17
)

# 链接 llama.cpp 推理库。
target_link_libraries(serving_backend
    PUBLIC
        llama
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

# ============================================================
# Benchmark Metadata
# ============================================================

target_compile_definitions(serving_bench
    PRIVATE
        SERVING_SOURCE_COMMIT="${SERVING_SOURCE_COMMIT}"
        SERVING_LLAMA_VERSION="${LLAMA_VERSION}"
        SERVING_BUILD_TYPE="$<CONFIG>"
        SERVING_CXX_COMPILER="${CMAKE_CXX_COMPILER_ID} ${CMAKE_CXX_COMPILER_VERSION}"
)

message(STATUS "Serving source commit: ${SERVING_SOURCE_COMMIT}")
message(STATUS "Serving llama.cpp version: ${LLAMA_VERSION}")
