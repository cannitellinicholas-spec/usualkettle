cmake_minimum_required(VERSION 3.20)
project(usualkettle VERSION 2.0.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

option(KETTLE_NATIVE "Enable native CPU tuning flags (-march=native or -mcpu=native)" ON)

include(CheckCXXCompilerFlag)
include(CheckCXXSourceCompiles)

find_package(Threads REQUIRED)

if(KETTLE_NATIVE)
    if(CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64|i[3-6]86")
        check_cxx_compiler_flag("-march=native" KETTLE_HAS_MARCH_NATIVE)
        if(KETTLE_HAS_MARCH_NATIVE)
            add_compile_options(-march=native)
        endif()
    elseif(CMAKE_SYSTEM_PROCESSOR MATCHES "arm64|aarch64")
        check_cxx_compiler_flag("-mcpu=native" KETTLE_HAS_MCPU_NATIVE)
        if(KETTLE_HAS_MCPU_NATIVE)
            add_compile_options(-mcpu=native)
        endif()
    endif()
endif()

set(KETTLE_HAS_WAITPKG_INTRINSIC 0)
set(KETTLE_HAS_GFNI_VNNI_INTRINSIC 0)
if(CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64")
    if(CMAKE_CXX_COMPILER_ID MATCHES "AppleClang|Clang")
        check_cxx_compiler_flag("-mllvm -x86-branches-within-32B-boundaries" KETTLE_HAS_JCC_CLANG)
        if(KETTLE_HAS_JCC_CLANG)
            add_compile_options(-mllvm -x86-branches-within-32B-boundaries)
        endif()
    elseif(CMAKE_CXX_COMPILER_ID MATCHES "GNU")
        check_cxx_compiler_flag("-Wa,-mbranches-within-32B-boundaries" KETTLE_HAS_JCC_GCC)
        if(KETTLE_HAS_JCC_GCC)
            add_compile_options(-Wa,-mbranches-within-32B-boundaries)
        endif()
    endif()
    check_cxx_source_compiles("
        #include <immintrin.h>
        __attribute__((target(\"waitpkg\")))
        void probe_tpause(unsigned long long tsc) {
            _tpause(0, tsc);
        }
        int main() { return 0; }
    " KETTLE_WAITPKG_COMPILE_OK)
    if(KETTLE_WAITPKG_COMPILE_OK)
        set(KETTLE_HAS_WAITPKG_INTRINSIC 1)
    endif()

    check_cxx_source_compiles("
        #include <immintrin.h>
        __attribute__((target(\"avx2,fma,f16c,avxvnni,gfni\")))
        __m256i probe_gfni_vnni(__m256i a, __m256i b, __m256i c) {
            __m256i g = _mm256_gf2p8affine_epi64_epi8(a, b, 0);
            return _mm256_dpbusd_avx_epi32(c, g, a);
        }
        int main() { return 0; }
    " KETTLE_GFNI_VNNI_COMPILE_OK)
    if(KETTLE_GFNI_VNNI_COMPILE_OK)
        set(KETTLE_HAS_GFNI_VNNI_INTRINSIC 1)
    endif()
endif()

option(KETTLE_ENABLE_URING "Enable Linux io_uring cold-expert pager when liburing is installed" ON)

set(KETTLE_HAS_LIBURING 0)
set(KETTLE_URING_INCLUDE_DIRS "")
set(KETTLE_URING_LIBRARIES "")

if(KETTLE_ENABLE_URING AND UNIX AND NOT APPLE)
    find_package(PkgConfig QUIET)
    if(PkgConfig_FOUND)
        pkg_check_modules(LIBURING QUIET liburing)
    endif()
    if(LIBURING_FOUND)
        set(KETTLE_URING_INCLUDE_DIRS ${LIBURING_INCLUDE_DIRS})
        set(KETTLE_URING_LIBRARIES ${LIBURING_LINK_LIBRARIES})
    else()
        find_path(URING_INCLUDE_DIR NAMES liburing.h)
        find_library(URING_LIB NAMES uring)
        if(URING_INCLUDE_DIR AND URING_LIB)
            set(KETTLE_URING_INCLUDE_DIRS "${URING_INCLUDE_DIR}")
            set(KETTLE_URING_LIBRARIES "${URING_LIB}")
        endif()
    endif()

    if(KETTLE_URING_LIBRARIES)
        set(_kettle_saved_req_inc "${CMAKE_REQUIRED_INCLUDES}")
        set(_kettle_saved_req_lib "${CMAKE_REQUIRED_LIBRARIES}")
        list(APPEND CMAKE_REQUIRED_INCLUDES ${KETTLE_URING_INCLUDE_DIRS})
        list(APPEND CMAKE_REQUIRED_LIBRARIES ${KETTLE_URING_LIBRARIES})
        check_cxx_source_compiles("
            #include <liburing.h>
            #include <sys/uio.h>
            int main() {
                struct io_uring ring{};
                struct io_uring_params params{};
                int rc = io_uring_queue_init_params(32, &ring, &params);
                if (rc == 0) {
                    struct iovec iov{};
                    (void)io_uring_register_buffers(&ring, &iov, 1);
                    int fd = 0;
                    (void)io_uring_register_files(&ring, &fd, 1);
                    struct io_uring_sqe* sqe = io_uring_get_sqe(&ring);
                    if (sqe) io_uring_prep_read_fixed(sqe, 0, nullptr, 4096, 0, 0);
                    io_uring_queue_exit(&ring);
                }
                return 0;
            }
        " KETTLE_LIBURING_COMPILE_OK)
        set(CMAKE_REQUIRED_INCLUDES "${_kettle_saved_req_inc}")
        set(CMAKE_REQUIRED_LIBRARIES "${_kettle_saved_req_lib}")
        if(KETTLE_LIBURING_COMPILE_OK)
            set(KETTLE_HAS_LIBURING 1)
        endif()
    endif()
endif()

if(KETTLE_HAS_LIBURING)
    message(STATUS "UsualKettle cold-expert pager: Linux io_uring enabled (${KETTLE_URING_LIBRARIES})")
else()
    message(STATUS "UsualKettle cold-expert pager: portable async pread fallback (macOS or liburing absent)")
endif()

add_library(kettle_core
    src/common/hardware_probe.cpp
    src/common/toml_writer.cpp
    src/tune/trueline_bench.cpp
)
target_include_directories(kettle_core PUBLIC include)
target_link_libraries(kettle_core PUBLIC Threads::Threads)
if(APPLE)
    target_link_libraries(kettle_core PUBLIC "-framework IOKit")
endif()
target_compile_definitions(kettle_core PUBLIC
    KETTLE_HAS_WAITPKG_INTRINSIC=${KETTLE_HAS_WAITPKG_INTRINSIC}
    KETTLE_HAS_GFNI_VNNI_INTRINSIC=${KETTLE_HAS_GFNI_VNNI_INTRINSIC}
)
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang|AppleClang")
    target_compile_options(kettle_core PRIVATE -Wall -Wextra -Wpedantic)
endif()

add_library(kettle_engine
    src/engine/scheduler.cpp
    src/engine/kernels_sub4.cpp
    src/engine/exotic_kernels.cpp
    src/engine/ssm_kernels.cpp
    src/engine/uring_pager.cpp
)
target_link_libraries(kettle_engine PUBLIC kettle_core Threads::Threads)
target_compile_definitions(kettle_engine PUBLIC
    KETTLE_HAS_LIBURING=${KETTLE_HAS_LIBURING}
)
if(KETTLE_HAS_LIBURING)
    target_include_directories(kettle_engine PRIVATE ${KETTLE_URING_INCLUDE_DIRS})
    target_link_libraries(kettle_engine PUBLIC ${KETTLE_URING_LIBRARIES})
endif()
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang|AppleClang")
    target_compile_options(kettle_engine PRIVATE -Wall -Wextra -Wpedantic)
endif()

add_library(kettle_coop
    src/coop/syntax_verifier.cpp
)
target_link_libraries(kettle_coop PUBLIC kettle_core Threads::Threads)
if(UNIX AND NOT APPLE)
    target_link_libraries(kettle_coop PUBLIC rt)
endif()
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang|AppleClang")
    target_compile_options(kettle_coop PRIVATE -Wall -Wextra -Wpedantic)
endif()

add_executable(kettle-tune
    src/tune/main.cpp
)
target_link_libraries(kettle-tune PRIVATE kettle_core Threads::Threads)
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang|AppleClang")
    target_compile_options(kettle-tune PRIVATE -Wall -Wextra -Wpedantic)
endif()

add_executable(kettle-bench
    src/bench/main.cpp
)
target_link_libraries(kettle-bench PRIVATE kettle_engine kettle_core Threads::Threads)
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang|AppleClang")
    target_compile_options(kettle-bench PRIVATE -Wall -Wextra -Wpedantic)
endif()

add_executable(kettle-serve
    src/serve/main.cpp
)
target_link_libraries(kettle-serve PRIVATE kettle_core Threads::Threads)
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang|AppleClang")
    target_compile_options(kettle-serve PRIVATE -Wall -Wextra -Wpedantic)
endif()

add_executable(kettle-coopd
    src/coop/kettle_coopd.cpp
)
target_link_libraries(kettle-coopd PRIVATE kettle_coop kettle_core Threads::Threads)
if(UNIX AND NOT APPLE)
    target_link_libraries(kettle-coopd PRIVATE rt)
endif()
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang|AppleClang")
    target_compile_options(kettle-coopd PRIVATE -Wall -Wextra -Wpedantic)
endif()

enable_testing()
add_executable(test_kettle_tune tests/test_kettle_tune.cpp)
target_link_libraries(test_kettle_tune PRIVATE kettle_core)
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang|AppleClang")
    target_compile_options(test_kettle_tune PRIVATE -Wall -Wextra -Wpedantic)
endif()
add_test(NAME test_kettle_tune COMMAND test_kettle_tune)

add_executable(test_kettle_engine tests/test_kettle_engine.cpp)
target_link_libraries(test_kettle_engine PRIVATE kettle_engine kettle_core)
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang|AppleClang")
    target_compile_options(test_kettle_engine PRIVATE -Wall -Wextra -Wpedantic)
endif()
add_test(NAME test_kettle_engine COMMAND test_kettle_engine)

add_executable(test_kettle_spec tests/test_kettle_spec.cpp)
target_link_libraries(test_kettle_spec PRIVATE kettle_engine kettle_core)
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang|AppleClang")
    target_compile_options(test_kettle_spec PRIVATE -Wall -Wextra -Wpedantic)
endif()
add_test(NAME test_kettle_spec COMMAND test_kettle_spec)

add_executable(test_kettle_exotic tests/test_kettle_exotic.cpp)
target_link_libraries(test_kettle_exotic PRIVATE kettle_engine kettle_core)
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang|AppleClang")
    target_compile_options(test_kettle_exotic PRIVATE -Wall -Wextra -Wpedantic)
endif()
add_test(NAME test_kettle_exotic COMMAND test_kettle_exotic)

add_executable(test_kettle_uring tests/test_kettle_uring.cpp)
target_link_libraries(test_kettle_uring PRIVATE kettle_engine kettle_core)
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang|AppleClang")
    target_compile_options(test_kettle_uring PRIVATE -Wall -Wextra -Wpedantic)
endif()
add_test(NAME test_kettle_uring COMMAND test_kettle_uring)

add_executable(test_kettle_coop tests/test_kettle_coop.cpp)
target_link_libraries(test_kettle_coop PRIVATE kettle_coop kettle_core Threads::Threads)
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang|AppleClang")
    target_compile_options(test_kettle_coop PRIVATE -Wall -Wextra -Wpedantic)
endif()
add_test(NAME test_kettle_coop COMMAND test_kettle_coop)

add_executable(test_kettle_coop_e2e tests/test_kettle_coop_e2e.cpp)
target_link_libraries(test_kettle_coop_e2e PRIVATE kettle_coop kettle_core Threads::Threads)
if(UNIX AND NOT APPLE)
    target_link_libraries(test_kettle_coop_e2e PRIVATE rt)
endif()
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang|AppleClang")
    target_compile_options(test_kettle_coop_e2e PRIVATE -Wall -Wextra -Wpedantic)
endif()
add_test(NAME test_kettle_coop_e2e
         COMMAND test_kettle_coop_e2e $<TARGET_FILE:kettle-coopd>)

add_executable(test_kettle_kv_attn tests/test_kettle_kv_attn.cpp)
target_link_libraries(test_kettle_kv_attn PRIVATE kettle_engine kettle_core)
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang|AppleClang")
    target_compile_options(test_kettle_kv_attn PRIVATE -Wall -Wextra -Wpedantic)
endif()
add_test(NAME test_kettle_kv_attn COMMAND test_kettle_kv_attn)

add_executable(test_kettle_kv_qjl tests/test_kettle_kv_qjl.cpp)
target_link_libraries(test_kettle_kv_qjl PRIVATE kettle_engine kettle_core)
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang|AppleClang")
    target_compile_options(test_kettle_kv_qjl PRIVATE -Wall -Wextra -Wpedantic)
endif()
add_test(NAME test_kettle_kv_qjl COMMAND test_kettle_kv_qjl)

add_executable(test_kettle_twostage_head tests/test_kettle_twostage_head.cpp)
target_link_libraries(test_kettle_twostage_head PRIVATE kettle_core)
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang|AppleClang")
    target_compile_options(test_kettle_twostage_head PRIVATE -Wall -Wextra -Wpedantic)
endif()
add_test(NAME test_kettle_twostage_head COMMAND test_kettle_twostage_head)

add_executable(test_kettle_streaming_guard tests/test_kettle_streaming_guard.cpp)
target_include_directories(test_kettle_streaming_guard PRIVATE include)
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang|AppleClang")
    target_compile_options(test_kettle_streaming_guard PRIVATE -Wall -Wextra -Wpedantic)
endif()
add_test(NAME test_kettle_streaming_guard COMMAND test_kettle_streaming_guard)

if(UNIX AND NOT APPLE)
    add_library(kettle_cuda_gate SHARED tools/kettle_cuda_gate_preload.cpp)
    target_include_directories(kettle_cuda_gate PRIVATE include)
    target_compile_definitions(kettle_cuda_gate PRIVATE
        KETTLE_HAS_WAITPKG_INTRINSIC=${KETTLE_HAS_WAITPKG_INTRINSIC}
    )
    target_link_libraries(kettle_cuda_gate PRIVATE dl rt Threads::Threads)
    set_target_properties(kettle_cuda_gate PROPERTIES PREFIX "lib")
endif()

add_test(
    NAME test_kettle_serve_dryrun
    COMMAND kettle-serve --dry-run
        --config ${CMAKE_SOURCE_DIR}/configs/presets/i9-13900kf-ddr4-3200.toml
        --model /tmp/dummy-model.gguf
)

# UK-121 remains a reference until graph-level parity is established.
add_executable(test_kettle_gdn tests/test_kettle_gdn.cpp)
add_test(NAME test_kettle_gdn COMMAND test_kettle_gdn)
