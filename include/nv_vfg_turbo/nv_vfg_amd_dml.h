#pragma once

// DirectML + D3D12 HLSL backend for running NVIDIA VFG High (FGXEMA32 / EMA-VFI dim=32 no-refine)
// on AMD Radeon (RX 6000 / 7000 / 9000 / iGPU), Intel Arc, or NVIDIA D3D12 GPUs.
//
// Design principles:
//   1. Zero modification to NVIDIA's signed nvVFXVideoFrameGeneration.dll on disk.
//      Reads the unencrypted FP16 FGXEMA32 resource directly in memory and builds two
//      static-shape FP16 ONNX graphs in memory (no Python / PyTorch / external .onnx needed).
//   2. Splits feature_bone (runs ONCE per source frame pair, cached on GPU) from flow_head
//      (runs per interpolated subframe t in (0, 1)), giving huge 3X/4X speedups over re-running
//      the full backbone per subframe.
//   3. Runs 100% GPU-only on the caller's ID3D12CommandQueue:
//      HLSL PreprocessCS (RGBA8/BGRA8/RGB10A2/RGBA16F -> 540p/480p/384p planar FP16)
//        -> DirectML Session 1 (backbone, once per pair)
//        -> DirectML Session 2 (flow_head, per subframe)
//        -> HLSL FinalMergeCS (full-resolution 4-way softmax backward warp + blend -> UAV).

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <d3d12.h>
#include <dxgi1_6.h>
#include <cstdint>
#include <memory>
#include <string>

namespace nv_turbo {

struct VfgAmdDmlConfig {
    uint32_t width = 0;
    uint32_t height = 0;
    // Supports DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_FORMAT_B8G8R8A8_UNORM,
    // DXGI_FORMAT_R10G10B10A2_UNORM (HDR10 PQ10), and DXGI_FORMAT_R16G16B16A16_FLOAT (scRGB HDR).
    DXGI_FORMAT format = DXGI_FORMAT_R8G8B8A8_UNORM;
    // Flow short-edge resolution (default 540p matches native VFG High; 480/448/416/384/320 for speed).
    uint32_t flowResolution = 540u;
    bool enableGpuProfile = true;

    // Path to untouched NVIDIA nvVFXVideoFrameGeneration.dll (or a folder containing it),
    // or a standalone FGXEMA32 weight container file.
    std::wstring vfgDllPath;

    // Directory containing DirectML.dll (1.15+), onnxruntime.dll (1.20+), and onnxruntime_providers_shared.dll.
    std::wstring dmlRuntimeDir;

    // Optional: load pre-exported ONNX files instead of building in memory from vfgDllPath.
    std::wstring optionalBackboneOnnx;
    std::wstring optionalFlowOnnx;
};

struct VfgAmdDmlTimings {
    float preprocessMs = 0.0f;
    float backboneMs = 0.0f;
    float flowHeadMs = 0.0f;
    float finalMergeMs = 0.0f;
    float totalMs = 0.0f;
    bool backboneCached = false;
};

class VfgAmdDmlBackend {
public:
    VfgAmdDmlBackend();
    ~VfgAmdDmlBackend();
    VfgAmdDmlBackend(const VfgAmdDmlBackend&) = delete;
    VfgAmdDmlBackend& operator=(const VfgAmdDmlBackend&) = delete;

    bool initialize(ID3D12Device* device, ID3D12CommandQueue* queue, const VfgAmdDmlConfig& config, std::string& error);
    void shutdown();

    // Pipelined GPU-only interface (caller owns command list submission order on the same queue):
    // 1) Record preprocess (prevTex & currTex must be in D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE).
    bool recordPreprocess(ID3D12GraphicsCommandList* cmdList,
                          ID3D12Resource* prevTex,
                          ID3D12Resource* currTex,
                          std::string& error);

    // 2) Submit backbone ONNX/DirectML session on queue_ (call after executing preprocess cmdList).
    bool enqueueBackbone(std::string& error);

    // 3) Submit flow_head ONNX/DirectML session on queue_ for timestep t in (0, 1).
    bool enqueueFlowHead(float timestep, std::string& error);

    // 4) Record full-res 4-way softmax warp & blend directly to outTex
    //    (prevTex/currTex in NON_PIXEL_SHADER_RESOURCE, outTex in UNORDERED_ACCESS).
    bool recordFinalMerge(ID3D12GraphicsCommandList* cmdList,
                          ID3D12Resource* prevTex,
                          ID3D12Resource* currTex,
                          ID3D12Resource* outTex,
                          std::string& error);

    // Convenience synchronous one-call helper (handles resource barriers, optional backbone reuse,
    // GPU wait, and hardware timestamp profiling):
    // prevTex & currTex should be in D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE (or COPY_SOURCE),
    // outTex should be in D3D12_RESOURCE_STATE_UNORDERED_ACCESS (with ALLOW_UNORDERED_ACCESS flag).
    bool generateSync(ID3D12GraphicsCommandList* cmdList,
                      ID3D12CommandAllocator* allocator,
                      ID3D12Resource* prevTex,
                      ID3D12Resource* currTex,
                      ID3D12Resource* outTex,
                      float timestep,
                      bool reuseBackbone,
                      std::string& error);

    VfgAmdDmlTimings lastTimings() const;
    uint32_t flowWidth() const;
    uint32_t flowHeight() const;
    uint32_t paddedFlowWidth() const;
    uint32_t paddedFlowHeight() const;
    bool ready() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace nv_turbo
