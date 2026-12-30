FetchContent_Declare(
  doctest
  GIT_REPOSITORY https://github.com/onqtam/doctest.git
  GIT_TAG v2.4.12)
FetchContent_MakeAvailable(doctest)

add_executable(tests ${PROJECT_SOURCE_DIR}/tests/tests.cpp)

if(MLX_BUILD_METAL OR MLX_BUILD_CUDA)
  set(GPU_TEST_SOURCES gpu_tests.cpp)
endif()

if(MLX_BUILD_CUDA)
  list(APPEND GPU_TEST_SOURCES cuda_tests.cpp)
  target_link_libraries(tests PRIVATE CUDA::cudart)
endif()

if(MLX_BUILD_METAL)
  list(APPEND GPU_TEST_SOURCES residency_tests.cpp metal_command_buffer_tests.cpp metal_batched_splitk_tests.cpp)
endif()

if(TARGET jaccl)
  target_sources(tests PRIVATE jaccl_tests.cpp)
  target_include_directories(
    tests PRIVATE ${PROJECT_SOURCE_DIR}/mlx/distributed/jaccl/lib)
  get_target_property(mlx_link_libraries mlx LINK_LIBRARIES)
  if(BUILD_SHARED_LIBS OR NOT jaccl IN_LIST mlx_link_libraries)
    target_link_libraries(tests PRIVATE jaccl)
  endif()
endif()

include(${doctest_SOURCE_DIR}/scripts/cmake/doctest.cmake)

target_sources(
  tests
  PRIVATE allocator_tests.cpp
          array_tests.cpp
          arg_reduce_tests.cpp
          autograd_tests.cpp
          blas_tests.cpp
          compile_tests.cpp
          config_tests.cpp
          custom_vjp_tests.cpp
          creations_tests.cpp
          device_tests.cpp
          einsum_tests.cpp
          export_import_tests.cpp
          eval_tests.cpp
          fast_tests.cpp
          fft_tests.cpp
          load_tests.cpp
          metal_buffer_lifetime_tests.cpp
          ops_tests.cpp
          quantized_stream_tests.cpp
          fp8_block_nax_tests.cpp
          upstream_metal_kernel_tests.cpp
          random_tests.cpp
          scheduler_tests.cpp
          small_unordered_set_tests.cpp
          utils_tests.cpp
          vmap_tests.cpp
          linalg_tests.cpp
          ${GPU_TEST_SOURCES})

if(MLX_BUILD_CPU AND MLX_USE_HIGHWAY)
  # The CPU thread pool exists only in builds with Highway kernels.
  target_sources(tests PRIVATE thread_pool_tests.cpp)
  target_sources(tests PRIVATE highway_quantized_tests.cpp)
  target_sources(tests PRIVATE highway_kernel_tests.cpp)
  target_sources(tests PRIVATE highway_info_tests.cpp)
  target_sources(tests PRIVATE highway_threading_tests.cpp)
  # highway_simd_tests.cpp includes the Highway facade, which includes
  # hwy/highway.h.
  target_sources(tests PRIVATE highway_simd_tests.cpp)
  target_include_directories(
    tests PRIVATE $<TARGET_PROPERTY:hwy,INTERFACE_INCLUDE_DIRECTORIES>)
  target_compile_definitions(tests PRIVATE HWY_DISABLE_PCLMUL_AES)
endif()

target_link_libraries(tests PRIVATE mlx doctest)
target_compile_options(tests PRIVATE ${SANITIZER_COMPILE_FLAGS})
target_link_options(tests PRIVATE ${SANITIZER_LINK_FLAGS})

set(MLX_TEST_WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR})
if(WIN32)
  # OpenBLAS is copied to the build root on Windows. Run test discovery from
  # there so the test executable can find libopenblas.dll at startup.
  set(MLX_TEST_WORKING_DIRECTORY ${CMAKE_BINARY_DIR})
endif()

doctest_discover_tests(tests WORKING_DIRECTORY ${MLX_TEST_WORKING_DIRECTORY})
add_test(NAME tests COMMAND tests)
set_tests_properties(tests PROPERTIES WORKING_DIRECTORY
                                      ${MLX_TEST_WORKING_DIRECTORY})

if(MLX_BUILD_METAL)
  add_executable(alloc_failure_tests alloc_failure_tests.cpp)
  target_link_libraries(alloc_failure_tests PRIVATE mlx doctest)
  target_compile_options(alloc_failure_tests PRIVATE ${SANITIZER_COMPILE_FLAGS})
  target_link_options(alloc_failure_tests PRIVATE ${SANITIZER_LINK_FLAGS})
  add_test(NAME alloc_failure_tests COMMAND alloc_failure_tests)
endif()
