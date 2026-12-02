// Real multi-GPU verification test for VfgAmdDmlBackend:
//   1. Runs Native NVIDIA VFG High (CUDA SASS via VfgD3D12Bridge) on NVIDIA GPU as ground truth.
//   2. Runs VfgAmdDmlBackend (in-memory FGXEMA32 -> DirectML + HLSL) on NVIDIA GPU:
//        - Parity check (PSNR / MAE) at t=0.5, t=1/3, t=2/3, 480p, and 10-bit R10G10B10A2_UNORM
//        - 3X backbone caching proof (reuseBackbone=true vs false bit-parity + latency drop)
//        - Flow resolution scaling (540p -> 480p -> 384p)
//   3. Runs VfgAmdDmlBackend on real AMD Radeon GPU (VendorId 0x1002) if present:
//        - Parity check directly against RTX Native NVIDIA VFG High ground truth!
//        - 3X backbone caching & 10-bit HDR10 execution on real AMD DirectML hardware!
//
// Usage:
//   test_vfg_amd_dml.exe <nvidia_vfg_runtime_dir> <dml_ort_runtime_dir>

#include "nv_vfg_turbo/nv_vfg_amd_dml.h"
#include "nv_vfg_turbo/nv_vfg_d3d12_bridge.h"

#include <d3d12.h>
#include <dxgi1_6.h>
#include <wrl/client.h>

#include <algorithm>
#include <chrono>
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
        std::printf("  [FAIL] %s\n", msg);
    }
}

struct D3DContext {
    std::wstring adapterName;
    UINT vendorId = 0;
    ComPtr<ID3D12Device> device;
    ComPtr<ID3D12CommandQueue> queue;
    ComPtr<ID3D12CommandAllocator> alloc;
    ComPtr<ID3D12GraphicsCommandList> list;
    ComPtr<ID3D12Fence> fence;
    HANDLE ev = nullptr;
    UINT64 fenceVal = 0;

    ~D3DContext() {
        if (ev) CloseHandle(ev);
    }

    bool init(UINT targetVendorId) {
        ComPtr<IDXGIFactory6> factory;
        if (FAILED(CreateDXGIFactory1(IID_PPV_ARGS(&factory)))) return false;

        ComPtr<IDXGIAdapter1> adapter;
        for (UINT i = 0; SUCCEEDED(factory->EnumAdapters1(i, &adapter)); ++i) {
            DXGI_ADAPTER_DESC1 desc{};
            adapter->GetDesc1(&desc);
            if (desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE) {
                adapter.Reset();
                continue;
            }
            if (desc.VendorId == targetVendorId) {
                if (SUCCEEDED(D3D12CreateDevice(adapter.Get(), D3D_FEATURE_LEVEL_12_0, IID_PPV_ARGS(&device)))) {
                    adapterName = desc.Description;
                    vendorId = desc.VendorId;
                    break;
                }
            }
            adapter.Reset();
        }
        if (!device) return false;

        D3D12_COMMAND_QUEUE_DESC qd{};
        qd.Type = D3D12_COMMAND_LIST_TYPE_DIRECT;
        if (FAILED(device->CreateCommandQueue(&qd, IID_PPV_ARGS(&queue)))) return false;
        if (FAILED(device->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&alloc)))) return false;
        if (FAILED(device->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, alloc.Get(), nullptr, IID_PPV_ARGS(&list)))) return false;
        list->Close();
        if (FAILED(device->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&fence)))) return false;
        ev = CreateEventW(nullptr, FALSE, FALSE, nullptr);
        return ev != nullptr;
    }

    void waitIdle() {
        const UINT64 v = ++fenceVal;
        queue->Signal(fence.Get(), v);
        if (fence->GetCompletedValue() < v) {
            fence->SetEventOnCompletion(v, ev);
            WaitForSingleObject(ev, INFINITE);
        }
    }
};

ComPtr<ID3D12Resource> makeTex(ID3D12Device* dev, UINT w, UINT h, DXGI_FORMAT fmt,
                               D3D12_RESOURCE_STATES state, D3D12_RESOURCE_FLAGS flags = D3D12_RESOURCE_FLAG_NONE) {
    D3D12_HEAP_PROPERTIES hp{};
    hp.Type = D3D12_HEAP_TYPE_DEFAULT;
    D3D12_RESOURCE_DESC rd{};
    rd.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
    rd.Width = w;
    rd.Height = h;
    rd.DepthOrArraySize = 1;
    rd.MipLevels = 1;
    rd.Format = fmt;
    rd.SampleDesc.Count = 1;
    rd.Flags = flags;
    ComPtr<ID3D12Resource> res;
    dev->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &rd, state, nullptr, IID_PPV_ARGS(&res));
    return res;
}

ComPtr<ID3D12Resource> makeBuf(ID3D12Device* dev, UINT64 bytes, D3D12_HEAP_TYPE type, D3D12_RESOURCE_STATES state) {
    D3D12_HEAP_PROPERTIES hp{};
    hp.Type = type;
    D3D12_RESOURCE_DESC rd{};
    rd.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
    rd.Width = bytes;
    rd.Height = 1;
    rd.DepthOrArraySize = 1;
    rd.MipLevels = 1;
    rd.SampleDesc.Count = 1;
    rd.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
    ComPtr<ID3D12Resource> res;
    dev->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &rd, state, nullptr, IID_PPV_ARGS(&res));
    return res;
}

// Rich textured moving scene (multi-frequency background + textured moving object + circular badge)
void synthSceneRgb(UINT W, UINT H, int shiftX, int shiftY, std::vector<float>& outRgb) {
    outRgb.resize(size_t(W) * H * 3);
    const float cx = 820.0f + float(shiftX);
    const float cy = 520.0f + float(shiftY);
    for (UINT y = 0; y < H; ++y) {
        const float fy = float(y) / float(H);
        for (UINT x = 0; x < W; ++x) {
            const float fx = float(x) / float(W);
            // Smooth textured background with subtle high-frequency pattern
            float r = 0.14f + 0.28f * fx + 0.08f * std::sin(fx * 35.0f + fy * 14.0f);
            float g = 0.18f + 0.24f * fy + 0.07f * std::cos(fx * 22.0f - fy * 28.0f);
            float b = 0.25f + 0.22f * (1.0f - fx) + 0.06f * std::sin((fx + fy) * 40.0f);

            // Moving textured rectangle
            const int bx0 = 520 + shiftX, bx1 = 1120 + shiftX;
            const int by0 = 260 + shiftY, by1 = 760 + shiftY;
            if (int(x) >= bx0 && int(x) < bx1 && int(y) >= by0 && int(y) < by1) {
                const float lx = float(int(x) - bx0) / 600.0f;
                const float ly = float(int(y) - by0) / 500.0f;
                const float stripe = 0.5f + 0.5f * std::sin((lx * 14.0f + ly * 10.0f) * 3.14159f);
                r = 0.72f + 0.22f * stripe;
                g = 0.35f + 0.40f * ly;
                b = 0.18f + 0.35f * (1.0f - lx);
            }

            // Moving circular emblem inside the box
            const float dx = float(x) - cx;
            const float dy = float(y) - cy;
            const float dist = std::sqrt(dx * dx + dy * dy);
            if (dist < 115.0f) {
                const float ring = 0.5f + 0.5f * std::cos(dist * 0.22f);
                r = 0.15f + 0.20f * ring;
                g = 0.75f + 0.20f * ring;
                b = 0.85f - 0.30f * (dist / 115.0f);
            }

            const size_t idx = (size_t(y) * W + x) * 3;
            outRgb[idx + 0] = std::clamp(r, 0.0f, 1.0f);
            outRgb[idx + 1] = std::clamp(g, 0.0f, 1.0f);
            outRgb[idx + 2] = std::clamp(b, 0.0f, 1.0f);
        }
    }
}

void uploadScene(D3DContext& ctx, ID3D12Resource* tex, DXGI_FORMAT fmt, UINT W, UINT H,
                 const std::vector<float>& rgb, D3D12_RESOURCE_STATES finalState) {
    D3D12_PLACED_SUBRESOURCE_FOOTPRINT fp{};
    UINT64 totalBytes = 0;
    D3D12_RESOURCE_DESC rd = tex->GetDesc();
    ctx.device->GetCopyableFootprints(&rd, 0, 1, 0, &fp, nullptr, nullptr, &totalBytes);

    auto up = makeBuf(ctx.device.Get(), totalBytes, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ);
    uint8_t* ptr = nullptr;
    up->Map(0, nullptr, reinterpret_cast<void**>(&ptr));
    for (UINT y = 0; y < H; ++y) {
        uint8_t* row = ptr + size_t(y) * fp.Footprint.RowPitch;
        for (UINT x = 0; x < W; ++x) {
            const size_t i = (size_t(y) * W + x) * 3;
            const float r = rgb[i + 0], g = rgb[i + 1], b = rgb[i + 2];
            if (fmt == DXGI_FORMAT_R8G8B8A8_UNORM) {
                row[x * 4 + 0] = static_cast<uint8_t>(std::lround(r * 255.0f));
                row[x * 4 + 1] = static_cast<uint8_t>(std::lround(g * 255.0f));
                row[x * 4 + 2] = static_cast<uint8_t>(std::lround(b * 255.0f));
                row[x * 4 + 3] = 255u;
            } else if (fmt == DXGI_FORMAT_R10G10B10A2_UNORM) {
                const uint32_t r10 = static_cast<uint32_t>(std::lround(r * 1023.0f)) & 0x3FFu;
                const uint32_t g10 = static_cast<uint32_t>(std::lround(g * 1023.0f)) & 0x3FFu;
                const uint32_t b10 = static_cast<uint32_t>(std::lround(b * 1023.0f)) & 0x3FFu;
                const uint32_t packed = r10 | (g10 << 10u) | (b10 << 20u) | (3u << 30u);
                std::memcpy(row + x * 4, &packed, 4);
            }
        }
    }
    up->Unmap(0, nullptr);

    ctx.alloc->Reset();
    ctx.list->Reset(ctx.alloc.Get(), nullptr);
    D3D12_TEXTURE_COPY_LOCATION s{}, d{};
    s.pResource = up.Get(); s.Type = D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT; s.PlacedFootprint = fp;
    d.pResource = tex;      d.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
    ctx.list->CopyTextureRegion(&d, 0, 0, 0, &s, nullptr);
    D3D12_RESOURCE_BARRIER b{};
    b.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
    b.Transition = { tex, D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, D3D12_RESOURCE_STATE_COPY_DEST, finalState };
    ctx.list->ResourceBarrier(1, &b);
    ctx.list->Close();
    ID3D12CommandList* lists[] = { ctx.list.Get() };
    ctx.queue->ExecuteCommandLists(1, lists);
    ctx.waitIdle();
}

// Read texture back as normalized RGB float [0, 1]
std::vector<float> readbackRgb(D3DContext& ctx, ID3D12Resource* tex, DXGI_FORMAT fmt, UINT W, UINT H,
                               D3D12_RESOURCE_STATES currentState) {
    D3D12_PLACED_SUBRESOURCE_FOOTPRINT fp{};
    UINT64 totalBytes = 0;
    D3D12_RESOURCE_DESC rd = tex->GetDesc();
    ctx.device->GetCopyableFootprints(&rd, 0, 1, 0, &fp, nullptr, nullptr, &totalBytes);
    auto rb = makeBuf(ctx.device.Get(), totalBytes, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST);

    ctx.alloc->Reset();
    ctx.list->Reset(ctx.alloc.Get(), nullptr);
    D3D12_RESOURCE_BARRIER b{};
    b.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
    b.Transition = { tex, D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, currentState, D3D12_RESOURCE_STATE_COPY_SOURCE };
    ctx.list->ResourceBarrier(1, &b);
    D3D12_TEXTURE_COPY_LOCATION s{}, d{};
    s.pResource = tex;      s.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
    d.pResource = rb.Get(); d.Type = D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT; d.PlacedFootprint = fp;
    ctx.list->CopyTextureRegion(&d, 0, 0, 0, &s, nullptr);
    b.Transition.StateBefore = D3D12_RESOURCE_STATE_COPY_SOURCE;
    b.Transition.StateAfter  = currentState;
    ctx.list->ResourceBarrier(1, &b);
    ctx.list->Close();
    ID3D12CommandList* lists[] = { ctx.list.Get() };
    ctx.queue->ExecuteCommandLists(1, lists);
    ctx.waitIdle();

    std::vector<float> out(size_t(W) * H * 3);
    const uint8_t* ptr = nullptr;
    rb->Map(0, nullptr, reinterpret_cast<void**>(const_cast<uint8_t**>(&ptr)));
    for (UINT y = 0; y < H; ++y) {
        const uint8_t* row = ptr + size_t(y) * fp.Footprint.RowPitch;
        for (UINT x = 0; x < W; ++x) {
            const size_t i = (size_t(y) * W + x) * 3;
            if (fmt == DXGI_FORMAT_R8G8B8A8_UNORM) {
                out[i + 0] = float(row[x * 4 + 0]) / 255.0f;
                out[i + 1] = float(row[x * 4 + 1]) / 255.0f;
                out[i + 2] = float(row[x * 4 + 2]) / 255.0f;
            } else if (fmt == DXGI_FORMAT_R10G10B10A2_UNORM) {
                uint32_t packed = 0;
                std::memcpy(&packed, row + x * 4, 4);
                out[i + 0] = float(packed & 0x3FFu) / 1023.0f;
                out[i + 1] = float((packed >> 10u) & 0x3FFu) / 1023.0f;
                out[i + 2] = float((packed >> 20u) & 0x3FFu) / 1023.0f;
            }
        }
    }
    rb->Unmap(0, nullptr);
    return out;
}

struct DiffMetrics {
    double psnrDb = 0.0;
    double mae255 = 0.0;
    double maxDiff255 = 0.0;
};

DiffMetrics compareImages(const std::vector<float>& a, const std::vector<float>& b) {
    double mse = 0.0, mae = 0.0, maxD = 0.0;
    const size_t n = std::min(a.size(), b.size());
    for (size_t i = 0; i < n; ++i) {
        const double d = std::abs(double(a[i]) - double(b[i]));
        mse += d * d;
        mae += d;
        if (d > maxD) maxD = d;
    }
    mse /= double(n);
    mae /= double(n);
    DiffMetrics m{};
    m.psnrDb = (mse > 1e-12) ? (10.0 * std::log10(1.0 / mse)) : 120.0;
    m.mae255 = mae * 255.0;
    m.maxDiff255 = maxD * 255.0;
    return m;
}

} // namespace

int wmain(int argc, wchar_t** argv) {
    if (argc < 3) {
        std::printf("Usage: test_vfg_amd_dml.exe <nvidia_vfg_dir> <dml_ort_runtime_dir>\n");
        return 2;
    }

    const std::wstring vfgDir(argv[1]);
    const std::wstring dmlDir(argv[2]);
    const UINT W = 1920, H = 1080;

    std::vector<float> scenePrev, sceneCurr;
    synthSceneRgb(W, H, 0, 0, scenePrev);
    synthSceneRgb(W, H, 48, 18, sceneCurr);

    // ========================================================================
    // 1. Native NVIDIA VFG High Ground Truth (CUDA SASS) on NVIDIA GPU
    // ========================================================================
    std::printf("=== 1. Native NVIDIA VFG High Ground Truth (CUDA SASS, 1920x1080) ===\n");
    D3DContext nvCtx;
    check(nvCtx.init(0x10DE), "NVIDIA D3D12 device initialized");
    if (!nvCtx.device) return 1;
    std::wprintf(L"  Adapter: %s\n", nvCtx.adapterName.c_str());

    std::vector<float> gt540_t05, gt540_t13, gt540_t23, gt480_t05, gt540_10bit;
    float nvCuda540Ms = 0.0f, nvCuda480Ms = 0.0f;
    {
        auto prevTex = makeTex(nvCtx.device.Get(), W, H, DXGI_FORMAT_R8G8B8A8_UNORM, D3D12_RESOURCE_STATE_COPY_DEST);
        auto currTex = makeTex(nvCtx.device.Get(), W, H, DXGI_FORMAT_R8G8B8A8_UNORM, D3D12_RESOURCE_STATE_COPY_DEST);
        auto outTex  = makeTex(nvCtx.device.Get(), W, H, DXGI_FORMAT_R8G8B8A8_UNORM, D3D12_RESOURCE_STATE_COPY_DEST);
        uploadScene(nvCtx, prevTex.Get(), DXGI_FORMAT_R8G8B8A8_UNORM, W, H, scenePrev, D3D12_RESOURCE_STATE_COPY_SOURCE);
        uploadScene(nvCtx, currTex.Get(), DXGI_FORMAT_R8G8B8A8_UNORM, W, H, sceneCurr, D3D12_RESOURCE_STATE_COPY_SOURCE);

        auto runNative = [&](uint32_t flowRes, uint32_t mult, uint32_t sub, std::vector<float>& outImg, float& outMs) {
            nv_turbo::VfgD3D12Config cfg{};
            cfg.width = W; cfg.height = H; cfg.format = DXGI_FORMAT_R8G8B8A8_UNORM;
            cfg.primaryMode = NVVFX_VFG_MODE_HIGH;
            cfg.flowResolution = flowRes; cfg.maxMultiplier = mult; cfg.gpuProfile = true;
            cfg.runtimeDir = vfgDir;
            nv_turbo::VfgD3D12Bridge br;
            std::string err;
            if (!br.initialize(nvCtx.device.Get(), nvCtx.queue.Get(), cfg, err)) {
                std::printf("  Native init failed: %s\n", err.c_str());
                return false;
            }
            float sum = 0.0f;
            for (int i = 0; i < 5; ++i) {
                if (!br.generateSync(nvCtx.list.Get(), nvCtx.alloc.Get(), prevTex.Get(), currTex.Get(), outTex.Get(), mult, sub, false, err)) {
                    std::printf("  Native run failed: %s\n", err.c_str());
                    return false;
                }
                if (i >= 2) sum += br.lastRunMs();
            }
            outMs = sum / 3.0f;
            outImg = readbackRgb(nvCtx, outTex.Get(), DXGI_FORMAT_R8G8B8A8_UNORM, W, H, D3D12_RESOURCE_STATE_COPY_DEST);
            return true;
        };

        float dummyMs = 0.0f;
        check(runNative(540, 2, 1, gt540_t05, nvCuda540Ms), "Native VFG High 540p t=0.5 captured");
        check(runNative(540, 3, 1, gt540_t13, dummyMs),     "Native VFG High 540p t=1/3 captured");
        check(runNative(540, 3, 2, gt540_t23, dummyMs),     "Native VFG High 540p t=2/3 captured");
        check(runNative(480, 2, 1, gt480_t05, nvCuda480Ms), "Native VFG High 480p t=0.5 captured");
        std::printf("  Native CUDA SASS timings: 540p=%.3f ms, 480p=%.3f ms\n", nvCuda540Ms, nvCuda480Ms);

        // 10-bit HDR10 (R10G10B10A2_UNORM) ground truth
        auto prev10 = makeTex(nvCtx.device.Get(), W, H, DXGI_FORMAT_R10G10B10A2_UNORM, D3D12_RESOURCE_STATE_COPY_DEST);
        auto curr10 = makeTex(nvCtx.device.Get(), W, H, DXGI_FORMAT_R10G10B10A2_UNORM, D3D12_RESOURCE_STATE_COPY_DEST);
        auto out10  = makeTex(nvCtx.device.Get(), W, H, DXGI_FORMAT_R10G10B10A2_UNORM, D3D12_RESOURCE_STATE_COPY_DEST);
        uploadScene(nvCtx, prev10.Get(), DXGI_FORMAT_R10G10B10A2_UNORM, W, H, scenePrev, D3D12_RESOURCE_STATE_COPY_SOURCE);
        uploadScene(nvCtx, curr10.Get(), DXGI_FORMAT_R10G10B10A2_UNORM, W, H, sceneCurr, D3D12_RESOURCE_STATE_COPY_SOURCE);
        nv_turbo::VfgD3D12Config cfg10{};
        cfg10.width = W; cfg10.height = H; cfg10.format = DXGI_FORMAT_R10G10B10A2_UNORM;
        cfg10.primaryMode = NVVFX_VFG_MODE_HIGH; cfg10.flowResolution = 540; cfg10.maxMultiplier = 2;
        cfg10.runtimeDir = vfgDir;
        nv_turbo::VfgD3D12Bridge br10;
        std::string err;
        bool ok10 = br10.initialize(nvCtx.device.Get(), nvCtx.queue.Get(), cfg10, err) &&
                    br10.generateSync(nvCtx.list.Get(), nvCtx.alloc.Get(), prev10.Get(), curr10.Get(), out10.Get(), 2, 1, false, err);
        if (ok10) gt540_10bit = readbackRgb(nvCtx, out10.Get(), DXGI_FORMAT_R10G10B10A2_UNORM, W, H, D3D12_RESOURCE_STATE_COPY_DEST);
        check(ok10, "Native VFG High 540p R10G10B10A2_UNORM (10-bit HDR10) captured");
    }

    // Helper to run the complete DirectML verification suite on ANY D3D12 GPU (NVIDIA or AMD!)
    auto runDmlSuiteOnGpu = [&](D3DContext& ctx, const char* gpuLabel, bool runExtraResBench) {
        std::printf("\n=== DirectML VFG High Suite on %s ===\n", gpuLabel);
        std::wprintf(L"  Adapter: %s (VendorId=0x%04X)\n", ctx.adapterName.c_str(), ctx.vendorId);

        auto prevTex = makeTex(ctx.device.Get(), W, H, DXGI_FORMAT_R8G8B8A8_UNORM, D3D12_RESOURCE_STATE_COPY_DEST);
        auto currTex = makeTex(ctx.device.Get(), W, H, DXGI_FORMAT_R8G8B8A8_UNORM, D3D12_RESOURCE_STATE_COPY_DEST);
        auto outTex  = makeTex(ctx.device.Get(), W, H, DXGI_FORMAT_R8G8B8A8_UNORM,
                               D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
        uploadScene(ctx, prevTex.Get(), DXGI_FORMAT_R8G8B8A8_UNORM, W, H, scenePrev, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
        uploadScene(ctx, currTex.Get(), DXGI_FORMAT_R8G8B8A8_UNORM, W, H, sceneCurr, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);

        // 1) 540p full test: init, warmup, t=0.5, t=1/3 (full), t=2/3 (cached backbone!), t=2/3 (uncached parity!)
        {
            nv_turbo::VfgAmdDmlConfig cfg{};
            cfg.width = W; cfg.height = H; cfg.format = DXGI_FORMAT_R8G8B8A8_UNORM;
            cfg.flowResolution = 540u; cfg.enableGpuProfile = true;
            cfg.vfgDllPath = vfgDir;
            cfg.dmlRuntimeDir = dmlDir;

            nv_turbo::VfgAmdDmlBackend dml;
            std::string err;
            auto t0 = std::chrono::steady_clock::now();
            bool okInit = dml.initialize(ctx.device.Get(), ctx.queue.Get(), cfg, err);
            double initMs = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            if (!okInit) {
                std::printf("  [%s] init error: %s\n", gpuLabel, err.c_str());
                check(false, "VfgAmdDmlBackend::initialize (540p)");
                return;
            }
            std::printf("  Init (in-memory FGXEMA32 -> ONNX -> DML compile): %.1f ms (flow=%ux%u, pad=%ux%u)\n",
                        initMs, dml.flowWidth(), dml.flowHeight(), dml.paddedFlowWidth(), dml.paddedFlowHeight());
            check(dml.flowWidth() == 960 && dml.flowHeight() == 540 && dml.paddedFlowWidth() == 960 && dml.paddedFlowHeight() == 544,
                  "540p flow geometry exact (960x540 -> 960x544)");

            // Warmup + measure steady-state full pair (t=0.5)
            nv_turbo::VfgAmdDmlTimings avgFull{};
            const int iters = runExtraResBench ? 5 : 3;
            const int warm  = runExtraResBench ? 2 : 1;
            bool okRun = true;
            for (int i = 0; i < iters; ++i) {
                okRun = dml.generateSync(ctx.list.Get(), ctx.alloc.Get(), prevTex.Get(), currTex.Get(), outTex.Get(), 0.5f, false, err);
                if (!okRun) { std::printf("  run error: %s\n", err.c_str()); break; }
                if (i >= warm) {
                    auto tm = dml.lastTimings();
                    avgFull.preprocessMs += tm.preprocessMs;
                    avgFull.backboneMs   += tm.backboneMs;
                    avgFull.flowHeadMs   += tm.flowHeadMs;
                    avgFull.finalMergeMs += tm.finalMergeMs;
                    avgFull.totalMs      += tm.totalMs;
                }
            }
            const float denom = float(iters - warm);
            avgFull.preprocessMs /= denom; avgFull.backboneMs /= denom;
            avgFull.flowHeadMs   /= denom; avgFull.finalMergeMs /= denom;
            avgFull.totalMs      /= denom;

            auto img05 = readbackRgb(ctx, outTex.Get(), DXGI_FORMAT_R8G8B8A8_UNORM, W, H, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
            auto m05 = compareImages(img05, gt540_t05);
            std::printf("  540p t=0.5 (full):   total=%.3f ms [pre=%.2f, bb=%.2f, flow=%.2f, merge=%.2f] | vs Native CUDA: PSNR=%.2f dB, MAE=%.3f/255, max=%.1f/255\n",
                        avgFull.totalMs, avgFull.preprocessMs, avgFull.backboneMs, avgFull.flowHeadMs, avgFull.finalMergeMs,
                        m05.psnrDb, m05.mae255, m05.maxDiff255);
            check(okRun && m05.psnrDb >= 48.0, "540p t=0.5 matches Native NVIDIA VFG High (PSNR >= 48 dB)");

            // 3X pair test: t=1/3 (full backbone) followed by t=2/3 (CACHED backbone!)
            okRun = dml.generateSync(ctx.list.Get(), ctx.alloc.Get(), prevTex.Get(), currTex.Get(), outTex.Get(), 1.0f / 3.0f, false, err);
            auto tm13 = dml.lastTimings();
            auto img13 = readbackRgb(ctx, outTex.Get(), DXGI_FORMAT_R8G8B8A8_UNORM, W, H, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
            auto m13 = compareImages(img13, gt540_t13);
            std::printf("  540p t=1/3 (full):   total=%.3f ms [pre=%.2f, bb=%.2f, flow=%.2f, merge=%.2f] | vs Native CUDA: PSNR=%.2f dB, MAE=%.3f/255\n",
                        tm13.totalMs, tm13.preprocessMs, tm13.backboneMs, tm13.flowHeadMs, tm13.finalMergeMs,
                        m13.psnrDb, m13.mae255);
            check(okRun && m13.psnrDb >= 48.0, "540p t=1/3 matches Native NVIDIA VFG High (PSNR >= 48 dB)");

            // Cached subframe t=2/3 (reuseBackbone = true!)
            nv_turbo::VfgAmdDmlTimings avgCached{};
            for (int i = 0; i < 3; ++i) {
                okRun = dml.generateSync(ctx.list.Get(), ctx.alloc.Get(), prevTex.Get(), currTex.Get(), outTex.Get(), 2.0f / 3.0f, true, err);
                if (!okRun) break;
                auto tm = dml.lastTimings();
                avgCached.flowHeadMs   += tm.flowHeadMs;
                avgCached.finalMergeMs += tm.finalMergeMs;
                avgCached.totalMs      += tm.totalMs;
            }
            avgCached.flowHeadMs /= 3.0f; avgCached.finalMergeMs /= 3.0f; avgCached.totalMs /= 3.0f;
            auto img23Cached = readbackRgb(ctx, outTex.Get(), DXGI_FORMAT_R8G8B8A8_UNORM, W, H, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
            auto m23 = compareImages(img23Cached, gt540_t23);
            std::printf("  540p t=2/3 (CACHED): total=%.3f ms [pre=0.00, bb=0.00, flow=%.2f, merge=%.2f] | vs Native CUDA: PSNR=%.2f dB, MAE=%.3f/255\n",
                        avgCached.totalMs, avgCached.flowHeadMs, avgCached.finalMergeMs, m23.psnrDb, m23.mae255);
            const float avg3xPerFrame = (avgFull.totalMs + avgCached.totalMs) * 0.5f;
            std::printf("  3X amortized per generated frame: %.3f ms (vs %.3f ms without backbone cache -> %.1f%% faster!)\n",
                        avg3xPerFrame, avgFull.totalMs, 100.0f * (1.0f - avg3xPerFrame / std::max(avgFull.totalMs, 0.001f)));
            check(okRun && m23.psnrDb >= 48.0, "540p t=2/3 (cached backbone) matches Native NVIDIA VFG High (PSNR >= 48 dB)");
            check(avgCached.totalMs < avgFull.totalMs * 0.45f, "3X cached subframe is >55% faster than full backbone subframe");

            // Verify cached t=2/3 is bit-identical to uncached t=2/3
            okRun = dml.generateSync(ctx.list.Get(), ctx.alloc.Get(), prevTex.Get(), currTex.Get(), outTex.Get(), 2.0f / 3.0f, false, err);
            auto img23Uncached = readbackRgb(ctx, outTex.Get(), DXGI_FORMAT_R8G8B8A8_UNORM, W, H, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
            auto mCacheDiff = compareImages(img23Cached, img23Uncached);
            check(okRun && mCacheDiff.maxDiff255 == 0.0, "Backbone caching produces bit-identical pixels vs uncached run");
        }

        // 2) Flow resolution scaling (480p + 384p) on primary GPU
        if (runExtraResBench) {
            auto runRes = [&](uint32_t res, float& outFullMs, float& outCachedMs, std::vector<float>& outImg) {
                nv_turbo::VfgAmdDmlConfig cfg{};
                cfg.width = W; cfg.height = H; cfg.format = DXGI_FORMAT_R8G8B8A8_UNORM;
                cfg.flowResolution = res; cfg.enableGpuProfile = true;
                cfg.vfgDllPath = vfgDir; cfg.dmlRuntimeDir = dmlDir;
                nv_turbo::VfgAmdDmlBackend dml;
                std::string err;
                if (!dml.initialize(ctx.device.Get(), ctx.queue.Get(), cfg, err)) {
                    std::printf("  %up init failed: %s\n", res, err.c_str());
                    return false;
                }
                float fSum = 0.0f, cSum = 0.0f;
                for (int i = 0; i < 5; ++i) {
                    if (!dml.generateSync(ctx.list.Get(), ctx.alloc.Get(), prevTex.Get(), currTex.Get(), outTex.Get(), 0.5f, false, err)) return false;
                    if (i >= 2) fSum += dml.lastTimings().totalMs;
                }
                outImg = readbackRgb(ctx, outTex.Get(), DXGI_FORMAT_R8G8B8A8_UNORM, W, H, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
                for (int i = 0; i < 4; ++i) {
                    if (!dml.generateSync(ctx.list.Get(), ctx.alloc.Get(), prevTex.Get(), currTex.Get(), outTex.Get(), 0.5f, true, err)) return false;
                    if (i >= 1) cSum += dml.lastTimings().totalMs;
                }
                outFullMs = fSum / 3.0f;
                outCachedMs = cSum / 3.0f;
                std::printf("  %up (%ux%u pad %ux%u): full=%.3f ms, cached=%.3f ms\n",
                            res, dml.flowWidth(), dml.flowHeight(), dml.paddedFlowWidth(), dml.paddedFlowHeight(),
                            outFullMs, outCachedMs);
                return true;
            };
            float ms480Full = 0, ms480Cache = 0, ms384Full = 0, ms384Cache = 0;
            std::vector<float> img480, img384;
            bool ok480 = runRes(480, ms480Full, ms480Cache, img480);
            auto m480 = compareImages(img480, gt480_t05);
            std::printf("  480p t=0.5 vs Native CUDA 480p: PSNR=%.2f dB, MAE=%.3f/255\n", m480.psnrDb, m480.mae255);
            check(ok480 && m480.psnrDb >= 48.0, "480p DML matches Native NVIDIA VFG High 480p (PSNR >= 48 dB)");
            bool ok384 = runRes(384, ms384Full, ms384Cache, img384);
            check(ok384 && ms384Full < ms480Full * 0.90f, "384p DML is measurably faster (>10%) than 480p");
        }

        // 3) 10-bit HDR10 (DXGI_FORMAT_R10G10B10A2_UNORM) end-to-end test
        {
            auto prev10 = makeTex(ctx.device.Get(), W, H, DXGI_FORMAT_R10G10B10A2_UNORM, D3D12_RESOURCE_STATE_COPY_DEST);
            auto curr10 = makeTex(ctx.device.Get(), W, H, DXGI_FORMAT_R10G10B10A2_UNORM, D3D12_RESOURCE_STATE_COPY_DEST);
            auto out10  = makeTex(ctx.device.Get(), W, H, DXGI_FORMAT_R10G10B10A2_UNORM,
                                  D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
            uploadScene(ctx, prev10.Get(), DXGI_FORMAT_R10G10B10A2_UNORM, W, H, scenePrev, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
            uploadScene(ctx, curr10.Get(), DXGI_FORMAT_R10G10B10A2_UNORM, W, H, sceneCurr, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);

            nv_turbo::VfgAmdDmlConfig cfg10{};
            cfg10.width = W; cfg10.height = H; cfg10.format = DXGI_FORMAT_R10G10B10A2_UNORM;
            cfg10.flowResolution = 540u; cfg10.enableGpuProfile = true;
            cfg10.vfgDllPath = vfgDir; cfg10.dmlRuntimeDir = dmlDir;

            nv_turbo::VfgAmdDmlBackend dml10;
            std::string err;
            bool ok10 = dml10.initialize(ctx.device.Get(), ctx.queue.Get(), cfg10, err) &&
                        dml10.generateSync(ctx.list.Get(), ctx.alloc.Get(), prev10.Get(), curr10.Get(), out10.Get(), 0.5f, false, err);
            if (!ok10) {
                std::printf("  10-bit HDR10 error: %s\n", err.c_str());
                check(false, "10-bit R10G10B10A2_UNORM HDR10 parity");
            } else {
                auto img10 = readbackRgb(ctx, out10.Get(), DXGI_FORMAT_R10G10B10A2_UNORM, W, H, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
                auto m10 = compareImages(img10, gt540_10bit);
                std::printf("  540p 10-bit R10G10B10A2_UNORM vs Native CUDA 10-bit: PSNR=%.2f dB, MAE=%.3f/255\n",
                            m10.psnrDb, m10.mae255);
                check(m10.psnrDb >= 48.0, "10-bit R10G10B10A2_UNORM matches Native NVIDIA VFG High (PSNR >= 48 dB)");
            }
        }
    };

    // ========================================================================
    // 2. Run DirectML Suite on NVIDIA RTX GPU
    // ========================================================================
    runDmlSuiteOnGpu(nvCtx, "NVIDIA DirectML", true);

    // ========================================================================
    // 3. Run DirectML Suite on Real AMD Radeon GPU (VendorId 0x1002)
    // ========================================================================
    D3DContext amdCtx;
    if (amdCtx.init(0x1002)) {
        runDmlSuiteOnGpu(amdCtx, "AMD Radeon DirectML (Real Hardware)", false);
    } else {
        std::printf("\n=== AMD Radeon GPU (0x1002) not found on this host — skipped ===\n");
    }

    std::printf("\n========================================\n");
    std::printf("Summary: %d failure(s)\n", gFailures);
    return gFailures == 0 ? 0 : 1;
}
