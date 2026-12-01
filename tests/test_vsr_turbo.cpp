// Real-GPU verification test for NV-VSR-Turbo (native D3D12 NGX nvngx_vsr.dll 1.8.3.0)
// Usage: test_vsr_turbo.exe <dir_containing_nvngx_vsr_1.8.3.dll>

#include "nv_vsr_turbo/nv_vsr_turbo.hpp"

#include <d3d12.h>
#include <dxgi1_6.h>
#include <wrl/client.h>

#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <vector>

using Microsoft::WRL::ComPtr;

namespace {
int gFailures = 0;
void check(bool cond, const char* msg) {
    if (cond) {
        std::printf("  [PASS] %s\n", msg);
    } else {
        ++gFailures;
        std::printf("  [FAIL] %s (lastErr=%s ngx=0x%08X)\n", msg, NvVsr_GetLastError(), NvVsr_GetLastNgxResult());
    }
}

ComPtr<ID3D12Resource> makeTexture(ID3D12Device* dev, UINT w, UINT h, DXGI_FORMAT fmt,
                                   D3D12_RESOURCE_FLAGS flags, D3D12_RESOURCE_STATES initState) {
    D3D12_HEAP_PROPERTIES hp{}; hp.Type = D3D12_HEAP_TYPE_DEFAULT;
    D3D12_RESOURCE_DESC rd{};
    rd.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
    rd.Width = w; rd.Height = h; rd.DepthOrArraySize = 1; rd.MipLevels = 1;
    rd.Format = fmt; rd.SampleDesc.Count = 1; rd.Flags = flags;
    ComPtr<ID3D12Resource> res;
    dev->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &rd, initState, nullptr, IID_PPV_ARGS(&res));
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

void barrier(ID3D12GraphicsCommandList* list, ID3D12Resource* res, D3D12_RESOURCE_STATES before, D3D12_RESOURCE_STATES after) {
    if (before == after) return;
    D3D12_RESOURCE_BARRIER b{};
    b.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
    b.Transition = {res, D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, before, after};
    list->ResourceBarrier(1, &b);
}
} // namespace

int wmain(int argc, wchar_t** argv) {
    if (argc < 2) {
        std::printf("Usage: test_vsr_turbo.exe <dir_containing_nvngx_vsr_1.8.3.dll>\n");
        return 2;
    }
    const std::filesystem::path vsrDir(argv[1]);

    std::printf("=== 1. Capability & Signature Audit ===\n");
    NvVsr_Caps caps{};
    check(nv_turbo::VsrSession::queryCaps(vsrDir, caps), "NvVsr_QueryCaps succeeded");
    std::printf("  DLL=%u.%u.%u.%u signed=%u ngxCore=%u GPU=SM%d.%d\n",
                caps.dllVersionMajor, caps.dllVersionMinor, caps.dllVersionBuild, caps.dllVersionRevision,
                caps.vsrDllSigned, caps.ngxCoreFound, caps.cudaComputeMajor, caps.cudaComputeMinor);
    check(caps.ngxCoreFound == 1, "NVIDIA driver _nvngx.dll found");
    check(caps.vsrDllFound == 1, "nvngx_vsr.dll found");
    check(caps.vsrDllSigned == 1, "nvngx_vsr.dll retains valid NVIDIA Authenticode signature");
    check(caps.supportsStandard == 1 && caps.supportsDenoise == 1 && caps.supportsDeblur == 1 &&
          caps.supportsHighBitrate == 1 && caps.supportsPq10Hdr == 1 && caps.supportsModelStrength == 1,
          "v1.8.3.0 capabilities detected (all families + PQ10 + ModelStrength)");

    // Create NVIDIA D3D12 device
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
    auto flushGpu = [&]() {
        list->Close();
        ID3D12CommandList* lists[] = {list.Get()};
        queue->ExecuteCommandLists(1, lists);
        const UINT64 v = ++fenceVal;
        queue->Signal(fence.Get(), v);
        if (fence->GetCompletedValue() < v) {
            fence->SetEventOnCompletion(v, ev);
            WaitForSingleObject(ev, INFINITE);
        }
        alloc->Reset();
        list->Reset(alloc.Get(), nullptr);
    };

    std::printf("\n=== 2. Standalone NGX Session & Feature Creation ===\n");
    nv_turbo::VsrSession session;
    check(session.init(device.Get(), vsrDir) == NV_VSR_OK, "VsrSession::init (zero nvsdk_ngx_s.lib!)");
    nv_turbo::VsrFeature feature;
    check(feature.create(session.native(), list.Get()) == NV_VSR_OK, "VsrFeature::create");
    flushGpu();

    // Prepare patterned 640x360 RGBA8 input -> 1280x720 output (fast deterministic GPU readback)
    const UINT inW = 640, inH = 360, outW = 1280, outH = 720;
    auto inSdr = makeTexture(device.Get(), inW, inH, DXGI_FORMAT_R8G8B8A8_UNORM, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST);
    auto outSdr = makeTexture(device.Get(), outW, outH, DXGI_FORMAT_R8G8B8A8_UNORM, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COMMON);
    auto out1to1 = makeTexture(device.Get(), inW, inH, DXGI_FORMAT_R8G8B8A8_UNORM, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COMMON);

    D3D12_PLACED_SUBRESOURCE_FOOTPRINT inFp{}, outFp{}, oneFp{};
    UINT64 inBytes = 0, outBytes = 0, oneBytes = 0;
    D3D12_RESOURCE_DESC inDesc = inSdr->GetDesc(), outDesc = outSdr->GetDesc(), oneDesc = out1to1->GetDesc();
    device->GetCopyableFootprints(&inDesc, 0, 1, 0, &inFp, nullptr, nullptr, &inBytes);
    device->GetCopyableFootprints(&outDesc, 0, 1, 0, &outFp, nullptr, nullptr, &outBytes);
    device->GetCopyableFootprints(&oneDesc, 0, 1, 0, &oneFp, nullptr, nullptr, &oneBytes);

    auto upBuf = makeBuffer(device.Get(), inBytes, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ);
    auto rbOut = makeBuffer(device.Get(), outBytes, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST);
    auto rb1to1 = makeBuffer(device.Get(), oneBytes, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST);

    // Fill sharp diagonal + checkerboard + gradient test pattern
    {
        uint8_t* ptr = nullptr;
        upBuf->Map(0, nullptr, reinterpret_cast<void**>(&ptr));
        for (UINT y = 0; y < inH; ++y) {
            uint8_t* row = ptr + y * inFp.Footprint.RowPitch;
            for (UINT x = 0; x < inW; ++x) {
                const bool diag = ((x + y) % 16) < 4;
                const bool chk = (((x / 12) + (y / 12)) & 1) != 0;
                const uint8_t base = diag ? 220 : (chk ? 150 : 45);
                row[x * 4 + 0] = static_cast<uint8_t>(std::min<int>(255, base + (x * 40) / inW));
                row[x * 4 + 1] = static_cast<uint8_t>(std::min<int>(255, base + (y * 40) / inH));
                row[x * 4 + 2] = base;
                row[x * 4 + 3] = 255;
            }
        }
        upBuf->Unmap(0, nullptr);
        D3D12_TEXTURE_COPY_LOCATION s{}, d{};
        s.pResource = upBuf.Get(); s.Type = D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT; s.PlacedFootprint = inFp;
        d.pResource = inSdr.Get(); d.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
        list->CopyTextureRegion(&d, 0, 0, 0, &s, nullptr);
        barrier(list.Get(), inSdr.Get(), D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_COMMON);
        flushGpu();
    }

    auto readbackRgba = [&](ID3D12Resource* tex, ID3D12Resource* rb, const D3D12_PLACED_SUBRESOURCE_FOOTPRINT& fp, UINT w, UINT h) {
        barrier(list.Get(), tex, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_COPY_SOURCE);
        D3D12_TEXTURE_COPY_LOCATION s{}, d{};
        s.pResource = tex; s.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
        d.pResource = rb; d.Type = D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT; d.PlacedFootprint = fp;
        list->CopyTextureRegion(&d, 0, 0, 0, &s, nullptr);
        barrier(list.Get(), tex, D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_COMMON);
        flushGpu();
        std::vector<uint8_t> pixels(size_t(w) * h * 4);
        uint8_t* p = nullptr;
        rb->Map(0, nullptr, reinterpret_cast<void**>(&p));
        for (UINT y = 0; y < h; ++y) std::memcpy(pixels.data() + size_t(y) * w * 4, p + y * fp.Footprint.RowPitch, size_t(w) * 4);
        rb->Unmap(0, nullptr);
        return pixels;
    };

    auto meanLuma = [](const std::vector<uint8_t>& px) {
        double s = 0.0;
        for (size_t i = 0; i < px.size(); i += 4) s += (px[i] + px[i + 1] + px[i + 2]) / 3.0;
        return s / (px.size() / 4.0);
    };
    auto madPixels = [](const std::vector<uint8_t>& a, const std::vector<uint8_t>& b) {
        double s = 0.0;
        for (size_t i = 0; i < a.size(); ++i) s += std::abs(int(a[i]) - int(b[i]));
        return s / double(a.size());
    };

    std::printf("\n=== 3. All 5 Native Model Families (Zero Binary Patches!) ===\n");
    struct FamilyCase { const char* name; uint32_t q; bool sameSize; };
    const FamilyCase cases[] = {
        {"Standard Medium (q=2, 2x)",      NV_VSR_QUALITY_STANDARD_MEDIUM,     false},
        {"Hidden Denoise Medium (q=9, 2x)",NV_VSR_QUALITY_DENOISE_MEDIUM,      false},
        {"1:1 AI Deblur Medium (q=13,1:1)",NV_VSR_QUALITY_DEBLUR_MEDIUM,       true},
        {"HighBitrate Medium (q=17, 2x)",  NV_VSR_QUALITY_HIGH_BITRATE_MEDIUM, false},
        {"Streaming Medium (q=21, 2x)",    NV_VSR_QUALITY_STREAMING_MEDIUM,    false},
    };
    for (const auto& c : cases) {
        if (c.q >= 20 && !caps.supportsStreaming) continue;
        auto* dstTex = c.sameSize ? out1to1.Get() : outSdr.Get();
        const NvVsr_Status st = feature.evaluate(list.Get(), inSdr.Get(), dstTex, c.q, 1.0f);
        flushGpu();
        auto px = c.sameSize ? readbackRgba(out1to1.Get(), rb1to1.Get(), oneFp, inW, inH)
                             : readbackRgba(outSdr.Get(), rbOut.Get(), outFp, outW, outH);
        const double luma = meanLuma(px);
        std::printf("    %s -> status=%d meanLuma=%.2f\n", c.name, int(st), luma);
        check(st == NV_VSR_OK && luma > 30.0 && luma < 230.0, c.name);
    }

    std::printf("\n=== 4. Live VSR.ModelStrength Pixel Response (0.0 vs 1.0) ===\n");
    if (caps.supportsStreaming) {
        check(feature.evaluate(list.Get(), inSdr.Get(), outSdr.Get(), NV_VSR_QUALITY_STREAMING_MEDIUM, 0.0f) == NV_VSR_OK, "Streaming q=21 strength=0.0");
        flushGpu();
        const auto px0 = readbackRgba(outSdr.Get(), rbOut.Get(), outFp, outW, outH);
        check(feature.evaluate(list.Get(), inSdr.Get(), outSdr.Get(), NV_VSR_QUALITY_STREAMING_MEDIUM, 1.0f) == NV_VSR_OK, "Streaming q=21 strength=1.0");
        flushGpu();
        const auto px1 = readbackRgba(outSdr.Get(), rbOut.Get(), outFp, outW, outH);
        const double diff = madPixels(px0, px1);
        std::printf("    Streaming q=21 MAD(strength 0.0 vs 1.0) = %.4f\n", diff);
        check(diff > 0.5, "VSR.ModelStrength genuinely modifies output pixels");
    }

    std::printf("\n=== 5. Native 10-bit PQ HDR10 (DXGI_FORMAT_R10G10B10A2_UNORM) ===\n");
    {
        auto inPq = makeTexture(device.Get(), inW, inH, DXGI_FORMAT_R10G10B10A2_UNORM, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST);
        auto outPq = makeTexture(device.Get(), outW, outH, DXGI_FORMAT_R10G10B10A2_UNORM, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COMMON);
        D3D12_PLACED_SUBRESOURCE_FOOTPRINT pqInFp{}, pqOutFp{};
        UINT64 pqInBytes = 0, pqOutBytes = 0;
        D3D12_RESOURCE_DESC d1 = inPq->GetDesc(), d2 = outPq->GetDesc();
        device->GetCopyableFootprints(&d1, 0, 1, 0, &pqInFp, nullptr, nullptr, &pqInBytes);
        device->GetCopyableFootprints(&d2, 0, 1, 0, &pqOutFp, nullptr, nullptr, &pqOutBytes);
        auto upPq = makeBuffer(device.Get(), pqInBytes, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ);
        auto rbPq = makeBuffer(device.Get(), pqOutBytes, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST);
        // Pack 10-bit PQ values ~870/1023 (~2000 nits) & ~640/1023 (~320 nits)
        auto pack10 = [](uint32_t r, uint32_t g, uint32_t b) { return (3u << 30) | (b << 20) | (g << 10) | r; };
        uint8_t* ptr = nullptr;
        upPq->Map(0, nullptr, reinterpret_cast<void**>(&ptr));
        for (UINT y = 0; y < inH; ++y) {
            auto* row = reinterpret_cast<uint32_t*>(ptr + y * pqInFp.Footprint.RowPitch);
            for (UINT x = 0; x < inW; ++x) {
                const uint32_t v = (((x + y) % 16) < 4) ? 870u : 640u;
                row[x] = pack10(v, v, v);
            }
        }
        upPq->Unmap(0, nullptr);
        D3D12_TEXTURE_COPY_LOCATION s{}, d{};
        s.pResource = upPq.Get(); s.Type = D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT; s.PlacedFootprint = pqInFp;
        d.pResource = inPq.Get(); d.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
        list->CopyTextureRegion(&d, 0, 0, 0, &s, nullptr);
        barrier(list.Get(), inPq.Get(), D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_COMMON);
        const NvVsr_Status st = feature.evaluate(list.Get(), inPq.Get(), outPq.Get(), NV_VSR_QUALITY_HIGH_BITRATE_MEDIUM, 1.0f);
        barrier(list.Get(), outPq.Get(), D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_COPY_SOURCE);
        D3D12_TEXTURE_COPY_LOCATION rs{}, rd{};
        rs.pResource = outPq.Get(); rs.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
        rd.pResource = rbPq.Get(); rd.Type = D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT; rd.PlacedFootprint = pqOutFp;
        list->CopyTextureRegion(&rd, 0, 0, 0, &rs, nullptr);
        flushGpu();
        uint8_t* outPtr = nullptr;
        rbPq->Map(0, nullptr, reinterpret_cast<void**>(&outPtr));
        uint64_t sum10 = 0;
        for (UINT y = 0; y < outH; ++y) {
            auto* row = reinterpret_cast<uint32_t*>(outPtr + y * pqOutFp.Footprint.RowPitch);
            for (UINT x = 0; x < outW; ++x) sum10 += (row[x] & 0x3FFu);
        }
        rbPq->Unmap(0, nullptr);
        const double mean10 = double(sum10) / double(outW * outH);
        std::printf("    PQ10 (R10G10B10A2_UNORM) q=17 -> status=%d mean10bit=%.1f (expected ~698)\n", int(st), mean10);
        check(st == NV_VSR_OK && mean10 > 650.0 && mean10 < 750.0, "Native 10-bit PQ10 HDR10 upscale preserves high-nit luminance");
    }

    feature.release();
    session.destroy();
    CloseHandle(ev);

    std::printf("\n=== VSR Turbo Summary: %d failure(s) ===\n", gFailures);
    return gFailures == 0 ? 0 : 1;
}
