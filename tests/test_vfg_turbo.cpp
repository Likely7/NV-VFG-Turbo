// Real-GPU verification test for NV-VFG-Turbo (static drop-in shim + D3D12 bridge + proxy DLL)
// Usage: test_vfg_turbo.exe <runtime_dir_with_untouched_NVIDIA_DLLs> [optional_proxy_NVVideoEffects.dll]

#include "nv_vfg_turbo/nv_vfg_d3d12_bridge.h"
#include "nv_vfg_turbo/nv_vfg_turbo.hpp"

#include <d3d12.h>
#include <dxgi1_6.h>
#include <wrl/client.h>

#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <string>
#include <vector>

using Microsoft::WRL::ComPtr;

namespace {
int gFailures = 0;
void check(bool cond, const char* msg) {
    if (cond) {
        std::printf("  [PASS] %s\n", msg);
    } else {
        ++gFailures;
        std::printf("  [FAIL] %s (lastErr=%s)\n", msg, NvVFX_Turbo_GetLastError());
    }
}

ComPtr<ID3D12Resource> makeTexture(ID3D12Device* dev, UINT w, UINT h, DXGI_FORMAT fmt, D3D12_RESOURCE_STATES state) {
    D3D12_HEAP_PROPERTIES hp{}; hp.Type = D3D12_HEAP_TYPE_DEFAULT;
    D3D12_RESOURCE_DESC rd{};
    rd.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
    rd.Width = w; rd.Height = h; rd.DepthOrArraySize = 1; rd.MipLevels = 1;
    rd.Format = fmt; rd.SampleDesc.Count = 1;
    ComPtr<ID3D12Resource> res;
    dev->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &rd, state, nullptr, IID_PPV_ARGS(&res));
    return res;
}

ComPtr<ID3D12Resource> makeBuffer(ID3D12Device* dev, UINT64 bytes, D3D12_HEAP_TYPE heapType, D3D12_RESOURCE_STATES state) {
    D3D12_HEAP_PROPERTIES hp{}; hp.Type = heapType;
    D3D12_RESOURCE_DESC rd{};
    rd.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
    rd.Width = bytes; rd.Height = 1; rd.DepthOrArraySize = 1; rd.MipLevels = 1;
    rd.SampleDesc.Count = 1; rd.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
    ComPtr<ID3D12Resource> res;
    dev->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &rd, state, nullptr, IID_PPV_ARGS(&res));
    return res;
}
} // namespace

int wmain(int argc, wchar_t** argv) {
    if (argc < 2) {
        std::printf("Usage: test_vfg_turbo.exe <runtime_dir> [proxy_NVVideoEffects.dll]\n");
        return 2;
    }
    const std::filesystem::path runtimeDir(argv[1]);
    nv_turbo::VfgEffect::setRuntimeDir(runtimeDir);

    std::printf("=== 1. Capability, Signature & SHA-256 Audit ===\n");
    NvVFX_TurboCaps caps{};
    check(nv_turbo::VfgEffect::queryCaps(caps), "NvVFX_Turbo_QueryCaps succeeded");
    std::printf("  SDK=0x%08X GPU=SM%d.%d signed=%u knownSha=%u highFlowCtrl=%u sha256=%.16s...\n",
                caps.sdkVersion, caps.cudaComputeMajor, caps.cudaComputeMinor,
                caps.dllSignatureValid, caps.knownDllIdentity, caps.highFlowResControl, caps.vfgDllSha256);
    check(caps.runtimeFound == 1, "Untouched NVIDIA VFG runtime DLLs found");
    check(caps.dllSignatureValid == 1, "nvVFXVideoFrameGeneration.dll retains valid NVIDIA Authenticode signature");
    check(caps.knownDllIdentity == 1, "nvVFXVideoFrameGeneration.dll SHA-256 matches audited build");
    check(caps.mediumFlowResControl == 1 && caps.highFlowResControl == 1, "Medium & High flow resolution controls available");

    // Create D3D12 device
    ComPtr<IDXGIFactory6> factory;
    CreateDXGIFactory1(IID_PPV_ARGS(&factory));
    ComPtr<IDXGIAdapter1> adapter;
    ComPtr<ID3D12Device> device;
    for (UINT i = 0; SUCCEEDED(factory->EnumAdapterByGpuPreference(i, DXGI_GPU_PREFERENCE_HIGH_PERFORMANCE, IID_PPV_ARGS(&adapter))); ++i) {
        DXGI_ADAPTER_DESC1 ad{};
        adapter->GetDesc1(&ad);
        if (ad.VendorId == 0x10DE && SUCCEEDED(D3D12CreateDevice(adapter.Get(), D3D_FEATURE_LEVEL_12_0, IID_PPV_ARGS(&device)))) break;
        adapter.Reset();
    }
    check(device != nullptr, "NVIDIA D3D12 device created");
    if (!device) return 1;

    D3D12_COMMAND_QUEUE_DESC qd{}; qd.Type = D3D12_COMMAND_LIST_TYPE_DIRECT;
    ComPtr<ID3D12CommandQueue> queue;
    ComPtr<ID3D12CommandAllocator> alloc;
    ComPtr<ID3D12GraphicsCommandList> list;
    ComPtr<ID3D12Fence> fence;
    device->CreateCommandQueue(&qd, IID_PPV_ARGS(&queue));
    device->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&alloc));
    device->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, alloc.Get(), nullptr, IID_PPV_ARGS(&list));
    device->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&fence));
    HANDLE ev = CreateEventW(nullptr, FALSE, FALSE, nullptr);
    UINT64 fenceVal = 0;

    // Upload two moving 1920x1080 frames (box shifting right by 40 px)
    const UINT W = 1920, H = 1080;
    auto prevTex = makeTexture(device.Get(), W, H, DXGI_FORMAT_R8G8B8A8_UNORM, D3D12_RESOURCE_STATE_COPY_DEST);
    auto currTex = makeTexture(device.Get(), W, H, DXGI_FORMAT_R8G8B8A8_UNORM, D3D12_RESOURCE_STATE_COPY_DEST);
    auto outTex  = makeTexture(device.Get(), W, H, DXGI_FORMAT_R8G8B8A8_UNORM, D3D12_RESOURCE_STATE_COPY_DEST);
    D3D12_PLACED_SUBRESOURCE_FOOTPRINT fp{};
    UINT64 bytes = 0;
    D3D12_RESOURCE_DESC rd = prevTex->GetDesc();
    device->GetCopyableFootprints(&rd, 0, 1, 0, &fp, nullptr, nullptr, &bytes);
    auto up0 = makeBuffer(device.Get(), bytes, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ);
    auto up1 = makeBuffer(device.Get(), bytes, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ);
    auto rb  = makeBuffer(device.Get(), bytes, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST);

    auto fillMoving = [&](ID3D12Resource* up, int shiftX) {
        uint8_t* ptr = nullptr;
        up->Map(0, nullptr, reinterpret_cast<void**>(&ptr));
        for (UINT y = 0; y < H; ++y) {
            uint8_t* row = ptr + y * fp.Footprint.RowPitch;
            for (UINT x = 0; x < W; ++x) {
                const bool inBox = (int(x) >= 600 + shiftX && int(x) < 1000 + shiftX && y >= 300 && y < 700);
                row[x * 4 + 0] = inBox ? 230 : 35;
                row[x * 4 + 1] = inBox ? 180 : 50;
                row[x * 4 + 2] = inBox ? 80  : 75;
                row[x * 4 + 3] = 255;
            }
        }
        up->Unmap(0, nullptr);
    };
    fillMoving(up0.Get(), 0);
    fillMoving(up1.Get(), 40);
    {
        auto uploadOne = [&](ID3D12Resource* u, ID3D12Resource* t) {
            D3D12_TEXTURE_COPY_LOCATION s{}, d{};
            s.pResource = u; s.Type = D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT; s.PlacedFootprint = fp;
            d.pResource = t; d.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
            list->CopyTextureRegion(&d, 0, 0, 0, &s, nullptr);
            D3D12_RESOURCE_BARRIER b{}; b.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
            b.Transition = {t, D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_COPY_SOURCE};
            list->ResourceBarrier(1, &b);
        };
        uploadOne(up0.Get(), prevTex.Get());
        uploadOne(up1.Get(), currTex.Get());
        list->Close();
        ID3D12CommandList* lists[] = {list.Get()};
        queue->ExecuteCommandLists(1, lists);
        queue->Signal(fence.Get(), ++fenceVal);
        fence->SetEventOnCompletion(fenceVal, ev);
        WaitForSingleObject(ev, INFINITE);
    }

    auto readOutMean = [&]() {
        alloc->Reset(); list->Reset(alloc.Get(), nullptr);
        D3D12_RESOURCE_BARRIER b{}; b.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
        b.Transition = {outTex.Get(), D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_COPY_SOURCE};
        list->ResourceBarrier(1, &b);
        D3D12_TEXTURE_COPY_LOCATION s{}, d{};
        s.pResource = outTex.Get(); s.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
        d.pResource = rb.Get(); d.Type = D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT; d.PlacedFootprint = fp;
        list->CopyTextureRegion(&d, 0, 0, 0, &s, nullptr);
        b.Transition.StateBefore = D3D12_RESOURCE_STATE_COPY_SOURCE;
        b.Transition.StateAfter = D3D12_RESOURCE_STATE_COPY_DEST;
        list->ResourceBarrier(1, &b);
        list->Close();
        ID3D12CommandList* lists[] = {list.Get()};
        queue->ExecuteCommandLists(1, lists);
        queue->Signal(fence.Get(), ++fenceVal);
        fence->SetEventOnCompletion(fenceVal, ev);
        WaitForSingleObject(ev, INFINITE);

        uint8_t* p = nullptr;
        rb->Map(0, nullptr, reinterpret_cast<void**>(&p));
        double sum = 0.0;
        for (UINT y = 0; y < H; y += 4) {
            const uint8_t* row = p + y * fp.Footprint.RowPitch;
            for (UINT x = 0; x < W; x += 4) sum += row[x * 4];
        }
        rb->Unmap(0, nullptr);
        return sum / double((H / 4) * (W / 4));
    };

    auto benchMode = [&](const char* label, uint32_t mode, uint32_t flowRes, uint32_t secMode, uint32_t mult, uint32_t sub, float& outMs) {
        nv_turbo::VfgD3D12Config cfg{};
        cfg.width = W; cfg.height = H; cfg.format = DXGI_FORMAT_R8G8B8A8_UNORM;
        cfg.primaryMode = mode; cfg.secondaryMode = secMode; cfg.routePolicy = 2;
        cfg.flowResolution = flowRes; cfg.maxMultiplier = mult; cfg.gpuProfile = true;
        cfg.runtimeDir = runtimeDir.wstring();
        nv_turbo::VfgD3D12Bridge br;
        std::string err;
        const bool okInit = br.initialize(device.Get(), queue.Get(), cfg, err);
        if (!okInit) {
            std::printf("    %s init error: %s\n", label, err.c_str());
            check(false, label);
            return;
        }
        bool okRun = true;
        float sumMs = 0.0f;
        for (int i = 0; i < 6; ++i) {
            okRun = br.generateSync(list.Get(), alloc.Get(), prevTex.Get(), currTex.Get(), outTex.Get(), mult, sub, false, err);
            if (!okRun) break;
            if (i >= 2) sumMs += br.lastRunMs();
        }
        outMs = sumMs / 4.0f;
        const double meanR = readOutMean();
        const uint32_t actRes = br.activeFlowResolution();
        std::printf("    %-28s -> activeRes=%up meanR=%.1f gpuMs=%.3f ms\n", label, actRes, meanR, outMs);
        check(okRun && actRes == flowRes && meanR > 40.0 && outMs > 0.1f, label);
    };

    std::printf("\n=== 2. Medium Native Flow Resolution (540p vs 720p, Zero Patches) ===\n");
    float msMed540 = 0, msMed720 = 0;
    benchMode("Medium @ 540p (default)", NVVFX_VFG_MODE_MEDIUM, 540, 0xFFFFFFFFu, 2, 1, msMed540);
    benchMode("Medium @ 720p (native env)", NVVFX_VFG_MODE_MEDIUM, 720, 0xFFFFFFFFu, 2, 1, msMed720);
    check(msMed720 > msMed540 * 1.05f, "Medium 720p runs measurably higher compute than 540p (proves native env took effect)");

    std::printf("\n=== 3. High Reversible Flow Resolution (540p -> 480p -> Clean 540p Restore) ===\n");
    float msHigh540 = 0, msHigh480 = 0, msHigh540After = 0;
    benchMode("High @ 540p (default, 0 write)", NVVFX_VFG_MODE_HIGH, 540, 0xFFFFFFFFu, 2, 1, msHigh540);
    benchMode("High @ 480p (reversible patch)", NVVFX_VFG_MODE_HIGH, 480, 0xFFFFFFFFu, 2, 1, msHigh480);
    benchMode("High @ 540p (post-restore)",     NVVFX_VFG_MODE_HIGH, 540, 0xFFFFFFFFu, 2, 1, msHigh540After);
    check(msHigh480 < msHigh540 * 0.92f, "High 480p is genuinely faster (>8%) than High 540p on real GPU");
    check(msHigh540After > msHigh480 * 1.05f, "High 540p restored cleanly after destroying 480p instance");

    std::printf("\n=== 4. Mixed-Quality 3X (High@480p middle subframe + Medium side subframe) ===\n");
    float msMixSide = 0, msMixMid = 0;
    benchMode("Mixed 3X sub=1/3 (-> Medium)", NVVFX_VFG_MODE_HIGH, 480, NVVFX_VFG_MODE_MEDIUM, 3, 1, msMixSide);
    benchMode("Mixed 3X sub=2/3 (-> High480)", NVVFX_VFG_MODE_HIGH, 480, NVVFX_VFG_MODE_MEDIUM, 3, 2, msMixMid);
    check(msMixSide < msMixMid * 0.85f, "Mixed 3X routes side subframe to fast Medium and middle subframe to High@480p");

    if (argc >= 3) {
        std::printf("\n=== 5. Drop-in Proxy NVVideoEffects.dll Live Load Test ===\n");
        HMODULE proxy = LoadLibraryW(argv[2]);
        check(proxy != nullptr, "Loaded proxy NVVideoEffects.dll");
        if (proxy) {
            using SetDirFn = NvCV_Status(NVVFX_TURBO_CC*)(const wchar_t*);
            using QueryFn = NvCV_Status(NVVFX_TURBO_CC*)(NvVFX_TurboCaps*);
            using VerFn = NvCV_Status(NVVFX_TURBO_CC*)(unsigned int*);
            auto setDir = reinterpret_cast<SetDirFn>(GetProcAddress(proxy, "NvVFX_Turbo_SetRuntimeDirW"));
            auto query = reinterpret_cast<QueryFn>(GetProcAddress(proxy, "NvVFX_Turbo_QueryCaps"));
            auto getVer = reinterpret_cast<VerFn>(GetProcAddress(proxy, "NvVFX_GetVersion"));
            check(setDir && query && getVer, "Proxy exports NvVFX_GetVersion + Turbo API");
            if (setDir && query && getVer) {
                setDir(runtimeDir.c_str());
                NvVFX_TurboCaps pcaps{}; pcaps.structSize = sizeof(pcaps);
                unsigned int ver = 0;
                check(query(&pcaps) == NVCV_SUCCESS && pcaps.dllSignatureValid == 1, "Proxy QueryCaps verified untouched NVIDIA DLL");
                check(getVer(&ver) == NVCV_SUCCESS && ver != 0, "Proxy NvVFX_GetVersion forwarded transparently");
                std::printf("    Proxy SDK version = 0x%08X\n", ver);
            }
            FreeLibrary(proxy);
        }
    }

    CloseHandle(ev);
    std::printf("\n=== VFG Turbo Summary: %d failure(s) ===\n", gFailures);
    return gFailures == 0 ? 0 : 1;
}
