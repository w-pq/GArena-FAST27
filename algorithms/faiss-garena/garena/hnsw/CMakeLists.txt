# GArena HNSW CLI tools
find_package(absl REQUIRED)

set(GARENA_LINK_LIBS faiss absl::flat_hash_map absl::hash absl::raw_logging_internal absl::raw_hash_set Threads::Threads)

# Serial: build configs one-by-one and evaluate each
add_executable(garena_serial_hnsw cli_serial.cpp)
target_link_libraries(garena_serial_hnsw PRIVATE ${GARENA_LINK_LIBS})

# Parallel build: multi-config parallel build with distance cache reuse
add_executable(garena_parallel_hnsw cli_parallel.cpp)
target_link_libraries(garena_parallel_hnsw PRIVATE ${GARENA_LINK_LIBS})

add_executable(garena_ada_ef_test test_ada_ef.cpp)
target_link_libraries(garena_ada_ef_test PRIVATE ${GARENA_LINK_LIBS})
add_test(NAME garena_ada_ef_test COMMAND garena_ada_ef_test)
