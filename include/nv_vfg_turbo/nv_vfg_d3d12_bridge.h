#pragma once

// Optional zero-copy D3D12 <-> CUDA bridge for NV-VFG-Turbo.
// Lets D3D12 applications (including Veyra) submit RGBA8 / BGRA8 / RGB10A2 (HDR10 PQ10)
// ID3D12Resource frames directly into VFG with zero manual CUDA interop code.

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <d3d12.h>
#include <dxgi1_6.h>
#include <cstdint>
#include <memory>
#include <string>

#include "nvVFXVideoFrameGeneration_turbo.h"

namespace nv_turbo {

struct VfgD3D12Config {
    uint32_t width = 0;
    uint32_t height = 0;
    DXGI_FORMAT format = DXGI_FORMAT_R8G8B8A8_UNORM; // supports R8G8B8A8_UNORM, B8G8R8A8_UNORM, R10G10B10A2_UNORM
    uint32_t primaryMode = NVVFX_VFG_MODE_HIGH;      // 0=Low, 1=Medium, 2=High
    uint32_t secondaryMode = 0xFFFFFFFFu;            // optional mixed mode (0/1/2), 0xFFFFFFFF = single model
    uint32_t routePolicy = 2u;                       // 0=primary, 1=secondary, 2=auto-mixed
    uint32_t flowResolution = 540u;                  // Medium: 540/720/864/1080; High: 540/480/448/416/384
    uint32_t maxMultiplier = 2u;                     // 2..8
    uint32_t ampereCompat = 1u;                      // 0=off, 1=auto(SM86), 2=force
    bool autoShotChange = false;                     // false avoids sync stall inside NvVFX_Run
    bool gpuProfile = false;
    std::wstring runtimeDir;                         // optional; empty uses default search
};

class VfgD3D12Bridge {
public:
    VfgD3D12Bridge();
    ~VfgD3D12Bridge();
    VfgD3D12Bridge(const VfgD3D12Bridge&) = delete;
    VfgD3D12Bridge& operator=(const VfgD3D12Bridge&) = delete;

    bool initialize(ID3D12Device* device, ID3D12CommandQueue* queue, const VfgD3D12Config& config, std::string& error);
    void shutdown();

    // Synchronous single-pair generate helper:
    // Copies prevFrame & currFrame (both in D3D12_RESOURCE_STATE_COPY_SOURCE) into shared CUDA
    // interop buffers, runs VFG for (subframe / multiplier), and copies the interpolated frame
    // into outFrame (in D3D12_RESOURCE_STATE_COPY_DEST).
    bool generateSync(ID3D12GraphicsCommandList* cmdList,
                      ID3D12CommandAllocator* allocator,
                      ID3D12Resource* prevFrame,
                      ID3D12Resource* currFrame,
                      ID3D12Resource* outFrame,
                      uint32_t multiplier,
                      uint32_t subframe,
                      bool shotChange,
                      std::string& error);

    float lastRunMs() const;
    uint32_t activeFlowResolution() const;
    bool ready() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace nv_turbo
