cmake_minimum_required(VERSION 3.22)
project(NV_VFG_Turbo VERSION 1.0.0 LANGUAGES CXX)

if(NOT WIN32)
    message(FATAL_ERROR "NV-VFG-Turbo targets Windows x64 (D3D12 / NGX / NVIDIA Video Effects).")
endif()

option(NV_TURBO_BUILD_PROXY_DLL "Build drop-in proxy NVVideoEffects.dll" ON)
option(NV_TURBO_BUILD_VSR_DLL   "Build shared nv_vsr_turbo.dll" ON)
option(NV_TURBO_BUILD_SAMPLES   "Build quickstart samples" ON)
option(NV_TURBO_BUILD_TESTS     "Build real-GPU verification tests" ON)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(MSVC)
    add_compile_options(/utf-8)
endif()

# Common zero-dependency Windows CNG SHA-256 + dynamic nvcuda.dll loader
add_library(nv_turbo_common STATIC
    src/common/sha256_win.cpp
    src/common/cuda_dyn.cpp
)
target_compile_definitions(nv_turbo_common PUBLIC WIN32_LEAN_AND_MEAN NOMINMAX)
target_link_libraries(nv_turbo_common PUBLIC bcrypt version wintrust)

# ============================================================================
# 1. VFG Turbo SDK — Static Drop-in Shim (100% original NVIDIA signatures on ALL DLLs)
# ============================================================================
add_library(nv_vfg_turbo_static STATIC
    src/vfg/vfg_ampere_compat.cpp
    src/vfg/vfg_flow_scale.cpp
    src/vfg/vfg_turbo_core.cpp
)
target_include_directories(nv_vfg_turbo_static PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:include>
)
target_link_libraries(nv_vfg_turbo_static PRIVATE nv_turbo_common)
add_library(nv_turbo::vfg_static ALIAS nv_vfg_turbo_static)

# ============================================================================
# 2. VFG Turbo SDK — Drop-in Proxy NVVideoEffects.dll (optional)
# ============================================================================
if(NV_TURBO_BUILD_PROXY_DLL)
    add_library(nv_vfg_turbo_proxy SHARED
        src/vfg/vfg_ampere_compat.cpp
        src/vfg/vfg_flow_scale.cpp
        src/vfg/vfg_turbo_core.cpp
        src/vfg/vfg_proxy.def
    )
    set_target_properties(nv_vfg_turbo_proxy PROPERTIES
        OUTPUT_NAME "NVVideoEffects"
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/proxy"
        LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/proxy"
        ARCHIVE_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/proxy"
    )
    target_compile_definitions(nv_vfg_turbo_proxy PRIVATE NV_VFG_TURBO_BUILD_PROXY_DLL)
    target_include_directories(nv_vfg_turbo_proxy PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        $<INSTALL_INTERFACE:include>
    )
    target_link_libraries(nv_vfg_turbo_proxy PRIVATE nv_turbo_common)
    add_library(nv_turbo::vfg_proxy ALIAS nv_vfg_turbo_proxy)
endif()

# ============================================================================
# 3. VFG D3D12 <-> CUDA Zero-Copy Bridge (optional helper for D3D12 apps)
# ============================================================================
add_library(nv_vfg_d3d12_bridge STATIC
    src/vfg/vfg_d3d12_bridge.cpp
)
target_include_directories(nv_vfg_d3d12_bridge PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:include>
)
target_link_libraries(nv_vfg_d3d12_bridge PUBLIC nv_vfg_turbo_static d3d12 dxgi PRIVATE nv_turbo_common)
add_library(nv_turbo::vfg_d3d12 ALIAS nv_vfg_d3d12_bridge)

# ============================================================================
# 3b. VFG AMD / Cross-GPU DirectML + HLSL Backend (runs untouched FGXEMA32 on AMD/Intel/NV)
# ============================================================================
add_library(nv_vfg_amd_dml STATIC
    src/vfg/vfg_ema32_onnx_builder.cpp
    src/vfg/vfg_amd_dml.cpp
)
target_include_directories(nv_vfg_amd_dml
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        $<INSTALL_INTERFACE:include>
    PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/third_party/ort_dml_headers
)
target_compile_definitions(nv_vfg_amd_dml PUBLIC WIN32_LEAN_AND_MEAN NOMINMAX)
target_link_libraries(nv_vfg_amd_dml PUBLIC d3d12 dxgi PRIVATE d3dcompiler)
add_library(nv_turbo::vfg_amd_dml ALIAS nv_vfg_amd_dml)

# ============================================================================
# 4. VSR 1.8.3.0 Turbo SDK — Static & Shared (100% zero binary patches)
# ============================================================================
add_library(nv_vsr_turbo_static STATIC
    src/vsr/vsr_turbo_core.cpp
)
target_include_directories(nv_vsr_turbo_static PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:include>
)
target_link_libraries(nv_vsr_turbo_static PUBLIC d3d12 dxgi PRIVATE nv_turbo_common)
add_library(nv_turbo::vsr_static ALIAS nv_vsr_turbo_static)

if(NV_TURBO_BUILD_VSR_DLL)
    add_library(nv_vsr_turbo_dll SHARED
        src/vsr/vsr_turbo_core.cpp
    )
    set_target_properties(nv_vsr_turbo_dll PROPERTIES OUTPUT_NAME "nv_vsr_turbo")
    target_compile_definitions(nv_vsr_turbo_dll PRIVATE NV_VSR_TURBO_BUILD_DLL)
    target_include_directories(nv_vsr_turbo_dll PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        $<INSTALL_INTERFACE:include>
    )
    target_link_libraries(nv_vsr_turbo_dll PUBLIC d3d12 dxgi PRIVATE nv_turbo_common)
    add_library(nv_turbo::vsr_dll ALIAS nv_vsr_turbo_dll)
endif()

# ============================================================================
# 5. Samples & Real-GPU Tests
# ============================================================================
if(NV_TURBO_BUILD_SAMPLES)
    add_executable(sample_vsr_quickstart samples/vsr_quickstart.cpp)
    target_link_libraries(sample_vsr_quickstart PRIVATE nv_turbo::vsr_static)

    add_executable(sample_vfg_quickstart samples/vfg_quickstart.cpp)
    target_link_libraries(sample_vfg_quickstart PRIVATE nv_turbo::vfg_d3d12)
endif()

if(NV_TURBO_BUILD_TESTS)
    add_executable(test_vsr_turbo tests/test_vsr_turbo.cpp)
    target_link_libraries(test_vsr_turbo PRIVATE nv_turbo::vsr_static)

    add_executable(test_vfg_turbo tests/test_vfg_turbo.cpp)
    target_link_libraries(test_vfg_turbo PRIVATE nv_turbo::vfg_d3d12)

    add_executable(test_vfg_amd_dml tests/test_vfg_amd_dml.cpp)
    target_link_libraries(test_vfg_amd_dml PRIVATE nv_turbo::vfg_amd_dml nv_turbo::vfg_d3d12)
endif()
