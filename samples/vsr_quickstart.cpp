// Quickstart sample: Native D3D12 NGX VSR 1.8.3.0 (Standard / Deblur 1:1 / Streaming / PQ10 HDR10)
// Usage: sample_vsr_quickstart.exe <dir_containing_nvngx_vsr_1.8.3.dll>

#include "nv_vsr_turbo/nv_vsr_turbo.hpp"

#include <d3d12.h>
#include <dxgi1_6.h>
#include <wrl/client.h>
#include <cstdio>
#include <filesystem>

using Microsoft::WRL::ComPtr;

int wmain(int argc, wchar_t** argv) {
    const std::filesystem::path vsrDir = argc >= 2 ? std::filesystem::path(argv[1]) : std::filesystem::path();

    // 1. Query hardware & DLL capabilities (no D3D12 device required yet)
    NvVsr_Caps caps{};
    nv_turbo::VsrSession::queryCaps(vsrDir, caps);
    std::printf("VSR DLL found=%u signed=%u ver=%u.%u.%u.%u GPU=SM%d.%d\n",
                caps.vsrDllFound, caps.vsrDllSigned,
                caps.dllVersionMajor, caps.dllVersionMinor, caps.dllVersionBuild, caps.dllVersionRevision,
                caps.cudaComputeMajor, caps.cudaComputeMinor);
    std::printf("Capabilities: Standard=%u Denoise=%u Deblur1:1=%u HighBitrate=%u Streaming=%u PQ10=%u Strength=%u\n",
                caps.supportsStandard, caps.supportsDenoise, caps.supportsDeblur,
                caps.supportsHighBitrate, caps.supportsStreaming, caps.supportsPq10Hdr, caps.supportsModelStrength);

    if (!caps.vsrDllFound || !caps.ngxCoreFound) {
        std::printf("Provide path to untouched NVIDIA-signed nvngx_vsr.dll (1.8.3.0) as argv[1].\n");
        return 1;
    }

    // 2. Create D3D12 device on NVIDIA adapter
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

    // 3. Init standalone NGX session & create VSR feature
    nv_turbo::VsrSession session;
    if (session.init(device.Get(), vsrDir) != NV_VSR_OK) {
        std::printf("VsrSession::init failed: %s\n", NvVsr_GetLastError());
        return 1;
    }

    D3D12_COMMAND_QUEUE_DESC qd{}; qd.Type = D3D12_COMMAND_LIST_TYPE_DIRECT;
    ComPtr<ID3D12CommandQueue> queue;
    ComPtr<ID3D12CommandAllocator> alloc;
    ComPtr<ID3D12GraphicsCommandList> list;
    device->CreateCommandQueue(&qd, IID_PPV_ARGS(&queue));
    device->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&alloc));
    device->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, alloc.Get(), nullptr, IID_PPV_ARGS(&list));

    nv_turbo::VsrFeature feature;
    if (feature.create(session.native(), list.Get()) != NV_VSR_OK) {
        std::printf("VsrFeature::create failed: %s\n", NvVsr_GetLastError());
        return 1;
    }

    // 4. Create 1080p input and 4K UAV output (or R10G10B10A2_UNORM for HDR10 PQ10!)
    auto makeTex = [&](UINT w, UINT h, DXGI_FORMAT fmt, D3D12_RESOURCE_FLAGS flags) {
        D3D12_HEAP_PROPERTIES hp{}; hp.Type = D3D12_HEAP_TYPE_DEFAULT;
        D3D12_RESOURCE_DESC rd{};
        rd.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
        rd.Width = w; rd.Height = h; rd.DepthOrArraySize = 1; rd.MipLevels = 1;
        rd.Format = fmt; rd.SampleDesc.Count = 1; rd.Flags = flags;
        ComPtr<ID3D12Resource> res;
        device->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &rd, D3D12_RESOURCE_STATE_COMMON, nullptr, IID_PPV_ARGS(&res));
        return res;
    };
    auto in1080 = makeTex(1920, 1080, DXGI_FORMAT_R8G8B8A8_UNORM, D3D12_RESOURCE_FLAG_NONE);
    auto out4k  = makeTex(3840, 2160, DXGI_FORMAT_R8G8B8A8_UNORM, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);

    // 5. Evaluate Streaming Medium (q=21) at 80% ModelStrength!
    const NvVsr_Status st = feature.evaluate(list.Get(), in1080.Get(), out4k.Get(),
                                             NV_VSR_QUALITY_STREAMING_MEDIUM, 0.80f);
    list->Close();
    ID3D12CommandList* lists[] = {list.Get()};
    queue->ExecuteCommandLists(1, lists);

    ComPtr<ID3D12Fence> fence;
    device->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&fence));
    HANDLE ev = CreateEventW(nullptr, FALSE, FALSE, nullptr);
    queue->Signal(fence.Get(), 1);
    fence->SetEventOnCompletion(1, ev);
    WaitForSingleObject(ev, INFINITE);
    CloseHandle(ev);

    std::printf("VSR quickstart evaluate status=%d (0=OK)\n", int(st));
    return st == NV_VSR_OK ? 0 : 1;
}
