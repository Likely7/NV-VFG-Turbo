// Quickstart sample: Drop-in Enhanced VFG (High@480p + Mixed High/Medium + Hardware CUDA Timing)
// Usage: sample_vfg_quickstart.exe <dir_containing_NVVideoEffects_and_nvVFXVideoFrameGeneration_dlls>

#include "nv_vfg_turbo/nv_vfg_d3d12_bridge.h"
#include "nv_vfg_turbo/nv_vfg_turbo.hpp"

#include <d3d12.h>
#include <dxgi1_6.h>
#include <wrl/client.h>
#include <cstdio>
#include <filesystem>
#include <string>

using Microsoft::WRL::ComPtr;

int wmain(int argc, wchar_t** argv) {
    const std::filesystem::path runtimeDir = argc >= 2 ? std::filesystem::path(argv[1]) : std::filesystem::path();
    if (!runtimeDir.empty()) nv_turbo::VfgEffect::setRuntimeDir(runtimeDir);

    NvVFX_TurboCaps caps{};
    nv_turbo::VfgEffect::queryCaps(caps);
    std::printf("VFG Runtime found=%u signed=%u knownSha256=%u GPU=SM%d.%d SDK=0x%08X\n",
                caps.runtimeFound, caps.dllSignatureValid, caps.knownDllIdentity,
                caps.cudaComputeMajor, caps.cudaComputeMinor, caps.sdkVersion);
    std::printf("Capabilities: NativeArch=%u AmpereCompat=%u MediumFlowRes=%u HighFlowRes=%u\n",
                caps.nativeArchSupported, caps.ampereCompatAvailable,
                caps.mediumFlowResControl, caps.highFlowResControl);
    if (!caps.runtimeFound) {
        std::printf("Provide path to untouched NVIDIA VFG runtime DLLs as argv[1].\n");
        return 1;
    }

    ComPtr<IDXGIFactory6> factory;
    CreateDXGIFactory1(IID_PPV_ARGS(&factory));
    ComPtr<IDXGIAdapter1> adapter;
    ComPtr<ID3D12Device> device;
    for (UINT i = 0; SUCCEEDED(factory->EnumAdapterByGpuPreference(i, DXGI_GPU_PREFERENCE_HIGH_PERFORMANCE, IID_PPV_ARGS(&adapter))); ++i) {
        DXGI_ADAPTER_DESC1 desc{};
        adapter->GetDesc1(&desc);
        if (desc.VendorId == 0x10DE && SUCCEEDED(D3D12CreateDevice(adapter.Get(), D3D_FEATURE_LEVEL_12_0, IID_PPV_ARGS(&device)))) break;
        adapter.Reset();
    }
    if (!device) { std::printf("No NVIDIA D3D12 device found.\n"); return 1; }

    D3D12_COMMAND_QUEUE_DESC qd{}; qd.Type = D3D12_COMMAND_LIST_TYPE_DIRECT;
    ComPtr<ID3D12CommandQueue> queue;
    ComPtr<ID3D12CommandAllocator> alloc;
    ComPtr<ID3D12GraphicsCommandList> list;
    device->CreateCommandQueue(&qd, IID_PPV_ARGS(&queue));
    device->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&alloc));
    device->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, alloc.Get(), nullptr, IID_PPV_ARGS(&list));
    list->Close();

    // Configure VFG High @ 480p flow resolution + Medium mixed fallback for 3X!
    nv_turbo::VfgD3D12Config cfg{};
    cfg.width = 1920;
    cfg.height = 1080;
    cfg.format = DXGI_FORMAT_R8G8B8A8_UNORM;
    cfg.primaryMode = NVVFX_VFG_MODE_HIGH;
    cfg.secondaryMode = NVVFX_VFG_MODE_MEDIUM;
    cfg.routePolicy = 2; // middle subframe -> High@480p, side subframes -> Medium!
    cfg.flowResolution = 480;
    cfg.maxMultiplier = 3;
    cfg.gpuProfile = true;
    cfg.runtimeDir = runtimeDir.wstring();

    nv_turbo::VfgD3D12Bridge bridge;
    std::string err;
    if (!bridge.initialize(device.Get(), queue.Get(), cfg, err)) {
        std::printf("VfgD3D12Bridge::initialize failed: %s\n", err.c_str());
        return 1;
    }

    auto makeTex = [&](D3D12_RESOURCE_STATES initState) {
        D3D12_HEAP_PROPERTIES hp{}; hp.Type = D3D12_HEAP_TYPE_DEFAULT;
        D3D12_RESOURCE_DESC rd{};
        rd.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
        rd.Width = cfg.width; rd.Height = cfg.height; rd.DepthOrArraySize = 1; rd.MipLevels = 1;
        rd.Format = cfg.format; rd.SampleDesc.Count = 1;
        ComPtr<ID3D12Resource> res;
        device->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &rd, initState, nullptr, IID_PPV_ARGS(&res));
        return res;
    };
    auto prevTex = makeTex(D3D12_RESOURCE_STATE_COPY_SOURCE);
    auto currTex = makeTex(D3D12_RESOURCE_STATE_COPY_SOURCE);
    auto outTex  = makeTex(D3D12_RESOURCE_STATE_COPY_DEST);

    for (uint32_t sub = 1; sub <= 2; ++sub) {
        if (!bridge.generateSync(list.Get(), alloc.Get(), prevTex.Get(), currTex.Get(), outTex.Get(),
                                 3, sub, false, err)) {
            std::printf("generateSync sub=%u failed: %s\n", sub, err.c_str());
            return 1;
        }
        std::printf("3X subframe %u/3 OK | activeFlowRes=%up | lastRunMs=%.3f ms\n",
                    sub, bridge.activeFlowResolution(), bridge.lastRunMs());
    }
    return 0;
}
