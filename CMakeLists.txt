cmake_minimum_required(VERSION 3.18)
project(ecdlp_solver LANGUAGES C CXX CUDA)

set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CXX_STANDARD 17)

# GPU architectures — universal fat binary with PTX fallback
# Default: native code for sm_86 (RTX 30xx) and sm_120 (RTX 5090),
#          plus PTX for sm_52 (JIT-compiled on any GPU >= Maxwell)
# Override: cmake -DGPU_ARCHS="86-real;120-real;52-virtual" ..
# Common real arches: 52=Maxwell, 61=Pascal, 75=Turing, 86=Ampere, 89=Ada, 120=Blackwell
if(DEFINED GPU_ARCHS)
    set(CMAKE_CUDA_ARCHITECTURES ${GPU_ARCHS})
else()
    set(CMAKE_CUDA_ARCHITECTURES 52-virtual 86-real 120-real)
endif()

# Include paths
include_directories(${CMAKE_SOURCE_DIR}/include)
include_directories(${CMAKE_SOURCE_DIR}/src)

# ── Test executable (arithmetic verification) ──
add_executable(test_arithmetic tests/test_arithmetic.cu)
target_compile_options(test_arithmetic PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr>
)

# ── Main solver ──
add_executable(ecdlp_solver src/main.cu)
target_compile_options(ecdlp_solver PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr>
)
set_target_properties(ecdlp_solver PROPERTIES
    CUDA_SEPARABLE_COMPILATION OFF
)

# ── Optimized solver v2 (with distributed agent mode) ──
add_executable(solver_fast src/solver_fast.cu)
target_compile_options(solver_fast PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr -O3 --use_fast_math --ptxas-options=-v>
)
set_target_properties(solver_fast PROPERTIES
    CUDA_SEPARABLE_COMPILATION OFF
)
# Link WinHTTP for distributed agent mode
if(WIN32)
    target_link_libraries(solver_fast PRIVATE winhttp)
endif()

# ── OPT-3 Thunderstrike solver v3 (fused canon+Y lift) ──
add_executable(solver_fast_v3 src/solver_fast_v3.cu)
target_compile_options(solver_fast_v3 PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr -O3 --use_fast_math --ptxas-options=-v>
)
set_target_properties(solver_fast_v3 PROPERTIES
    CUDA_SEPARABLE_COMPILATION OFF
)
if(WIN32)
    target_link_libraries(solver_fast_v3 PRIVATE winhttp)
endif()
