# GArena: parallel multi-config index building tools
add_subdirectory(hnsw)
add_subdirectory(nsg)

# Header-only driver tests deliberately do not link Faiss or another ANN library.
enable_testing()
add_executable(garena_driver_test driver/test_driver.cpp)
target_include_directories(garena_driver_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/driver)
add_test(NAME garena_driver_test COMMAND garena_driver_test)
