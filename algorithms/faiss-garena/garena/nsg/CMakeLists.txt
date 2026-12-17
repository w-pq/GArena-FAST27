# GArena NSG CLI tools
find_package(absl REQUIRED)

set(GARENA_LINK_LIBS faiss absl::flat_hash_map absl::hash absl::raw_logging_internal absl::raw_hash_set Threads::Threads)

add_executable(garena_serial_nsg cli_serial.cpp)
target_link_libraries(garena_serial_nsg PRIVATE ${GARENA_LINK_LIBS})

add_executable(garena_parallel_nsg cli_parallel.cpp)
target_link_libraries(garena_parallel_nsg PRIVATE ${GARENA_LINK_LIBS})
