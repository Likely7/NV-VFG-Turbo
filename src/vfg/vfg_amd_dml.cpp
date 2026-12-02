#include "nv_vfg_turbo/nv_vfg_amd_dml.h"
#include "vfg_ema32_onnx_builder.h"

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <d3dcompiler.h>
#include <wrl/client.h>

// MIT-licensed ONNX Runtime & DirectML headers (runtime DLLs loaded dynamically)
#include "DirectML.h"
#include "onnxruntime_c_api.h"
#include "dml_provider_factory.h"

#include <algorithm>
#include <array>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <vector>

using Microsoft::WRL::ComPtr;

namespace nv_turbo {
namespace {

// ============================================================================
// IEEE-754 float32 -> float16 (round-to-nearest-even) for scalar timestep
// ============================================================================
uint16_t floatToHalf(float value) {
    uint32_t bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));
    const uint32_t sign = (bits >> 16) & 0x8000u;
    const int32_t exp = int32_t((bits >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = bits & 0x007FFFFFu;
    if (exp <= 0) {
        if (exp < -10) return uint16_t(sign);
        mant = (mant | 0x00800000u) >> (1 - exp);
        if (mant & 0x00001000u) mant += 0x00002000u;
        return uint16_t(sign | (mant >> 13));
    }
    if (exp >= 31) return uint16_t(sign | 0x7C00u);
    if (mant & 0x00001000u) {
        mant += 0x00002000u;
        if (mant & 0x00800000u) {
            mant = 0;
            if (exp + 1 >= 31) return uint16_t(sign | 0x7C00u);
            return uint16_t(sign | uint32_t(exp + 1) << 10);
        }
    }
    return uint16_t(sign | (uint32_t(exp) << 10) | (mant >> 13));
}

constexpr uint64_t alignUp(uint64_t v, uint64_t a) {
    return (v + a - 1u) & ~(a - 1u);
}

std::string formatHr(const char* prefix, HRESULT hr) {
    std::ostringstream oss;
    oss << prefix << " (hr=0x" << std::hex << std::uppercase << static_cast<uint32_t>(hr) << ")";
    return oss.str();
}

bool checkOrt(const OrtApi* api, OrtStatus* st, const char* prefix, std::string& error) {
    if (!st) return true;
    const char* msg = api ? api->GetErrorMessage(st) : "unknown ORT error";
    error = std::string(prefix) + ": " + (msg ? msg : "unknown");
    if (api) api->ReleaseStatus(st);
    return false;
}

bool readFileBytes(const std::wstring& path, std::vector<uint8_t>& out, std::string& error) {
    std::ifstream f(std::filesystem::path(path), std::ios::binary | std::ios::ate);
    if (!f.is_open()) {
        error = "Failed to open ONNX file";
        return false;
    }
    const auto sz = f.tellg();
    if (sz <= 0) {
        error = "ONNX file is empty";
        return false;
    }
    out.resize(static_cast<size_t>(sz));
    f.seekg(0, std::ios::beg);
    if (!f.read(reinterpret_cast<char*>(out.data()), sz)) {
        error = "Failed to read ONNX file";
        return false;
    }
    return true;
}

// ============================================================================
// Embedded SM 5.1 HLSL Compute Shaders (exact match to NVIDIA FGXEMA32)
// ============================================================================
static const char* kPreprocessHlsl = R"HLSL(
cbuffer Params : register(b0) {
    uint flowW;
    uint flowH;
    uint padW;
    uint padH;
    uint padL;
    uint padT;
};

Texture2D<float4> prevTex : register(t0);
Texture2D<float4> currTex : register(t1);
RWByteAddressBuffer imgsPad : register(u0);
SamplerState linearClamp : register(s0);

[numthreads(16, 16, 1)]
void main(uint3 dtid : SV_DispatchThreadID) {
    uint px0 = dtid.x * 2u;
    uint py  = dtid.y;
    uint f   = dtid.z;
    if (px0 >= padW || py >= padH || f >= 2u) return;

    int fx0 = clamp(int(px0)      - int(padL), 0, int(flowW) - 1);
    int fx1 = clamp(int(px0 + 1u) - int(padL), 0, int(flowW) - 1);
    int fy  = clamp(int(py)       - int(padT), 0, int(flowH) - 1);

    float invW = 1.0f / float(flowW);
    float invH = 1.0f / float(flowH);
    float2 uv0 = float2((float(fx0) + 0.5f) * invW, (float(fy) + 0.5f) * invH);
    float2 uv1 = float2((float(fx1) + 0.5f) * invW, (float(fy) + 0.5f) * invH);

    float3 rgb0 = (f == 0u) ? prevTex.SampleLevel(linearClamp, uv0, 0.0f).rgb
                            : currTex.SampleLevel(linearClamp, uv0, 0.0f).rgb;
    float3 rgb1 = (f == 0u) ? prevTex.SampleLevel(linearClamp, uv1, 0.0f).rgb
                            : currTex.SampleLevel(linearClamp, uv1, 0.0f).rgb;

    uint planeStride = padH * padW;
    uint frameBase   = f * 3u * planeStride;
    uint rowOff      = py * padW + px0;

    // Pack two horizontal FP16 elements into one 32-bit aligned store per RGB plane
    uint rPack = f32tof16(rgb0.r) | (f32tof16(rgb1.r) << 16u);
    uint gPack = f32tof16(rgb0.g) | (f32tof16(rgb1.g) << 16u);
    uint bPack = f32tof16(rgb0.b) | (f32tof16(rgb1.b) << 16u);

    imgsPad.Store((frameBase + 0u * planeStride + rowOff) * 2u, rPack);
    imgsPad.Store((frameBase + 1u * planeStride + rowOff) * 2u, gPack);
    imgsPad.Store((frameBase + 2u * planeStride + rowOff) * 2u, bPack);
}
)HLSL";

static const char* kFinalMergeHlsl = R"HLSL(
cbuffer Params : register(b0) {
    uint srcW;
    uint srcH;
    uint flowW;
    uint flowH;
    uint padW;
    uint padH;
    uint padL;
    uint padT;
};

Texture2D<float4> prevTex : register(t0);
Texture2D<float4> currTex : register(t1);
ByteAddressBuffer flowBuf : register(t2);
ByteAddressBuffer maskBuf : register(t3);
RWTexture2D<float4> outTex : register(u0);
SamplerState linearClamp : register(s0);

float loadF16(ByteAddressBuffer buf, uint elemIdx) {
    uint word = buf.Load((elemIdx >> 1u) << 2u);
    uint h = ((elemIdx & 1u) == 0u) ? (word & 0xFFFFu) : (word >> 16u);
    return f16tof32(h);
}

float samplePlane(ByteAddressBuffer buf, uint planeIdx, uint px0, uint px1, uint py0, uint py1, float wx, float wy) {
    uint base = planeIdx * padH * padW;
    uint r0 = base + py0 * padW;
    uint r1 = base + py1 * padW;
    float v00 = loadF16(buf, r0 + px0);
    float v10 = loadF16(buf, r0 + px1);
    float v01 = loadF16(buf, r1 + px0);
    float v11 = loadF16(buf, r1 + px1);
    return lerp(lerp(v00, v10, wx), lerp(v01, v11, wx), wy);
}

float2 makeWarpUv(float ox, float oy, float dx, float dy) {
    float sx = clamp(ox + dx, 0.0f, float(srcW - 1u));
    float sy = clamp(oy + dy, 0.0f, float(srcH - 1u));
    return float2((sx + 0.5f) / float(srcW), (sy + 0.5f) / float(srcH));
}

[numthreads(16, 16, 1)]
void main(uint3 dtid : SV_DispatchThreadID) {
    uint ox = dtid.x;
    uint oy = dtid.y;
    if (ox >= srcW || oy >= srcH) return;

    // Bilinear upsample coordinates matching PyTorch align_corners=False (half_pixel)
    float fx = (float(ox) + 0.5f) * (float(flowW) / float(srcW)) - 0.5f;
    float fy = (float(oy) + 0.5f) * (float(flowH) / float(srcH)) - 0.5f;
    float fxC = clamp(fx, 0.0f, float(flowW - 1u));
    float fyC = clamp(fy, 0.0f, float(flowH - 1u));

    int ix0 = int(floor(fxC));
    int iy0 = int(floor(fyC));
    int ix1 = min(ix0 + 1, int(flowW) - 1);
    int iy1 = min(iy0 + 1, int(flowH) - 1);
    float wx = fxC - float(ix0);
    float wy = fyC - float(iy0);

    uint px0 = uint(ix0) + padL;
    uint px1 = uint(ix1) + padL;
    uint py0 = uint(iy0) + padT;
    uint py1 = uint(iy1) + padT;

    float scaleX = float(srcW) / float(flowW);
    float scaleY = float(srcH) / float(flowH);

    float dx0 = samplePlane(flowBuf, 0u, px0, px1, py0, py1, wx, wy) * scaleX;
    float dy0 = samplePlane(flowBuf, 1u, px0, px1, py0, py1, wx, wy) * scaleY;
    float dx1 = samplePlane(flowBuf, 2u, px0, px1, py0, py1, wx, wy) * scaleX;
    float dy1 = samplePlane(flowBuf, 3u, px0, px1, py0, py1, wx, wy) * scaleY;
    float dx2 = samplePlane(flowBuf, 4u, px0, px1, py0, py1, wx, wy) * scaleX;
    float dy2 = samplePlane(flowBuf, 5u, px0, px1, py0, py1, wx, wy) * scaleX;
    float dx3 = samplePlane(flowBuf, 6u, px0, px1, py0, py1, wx, wy) * scaleX;
    float dy3 = samplePlane(flowBuf, 7u, px0, px1, py0, py1, wx, wy) * scaleY;

    float fOx = float(ox);
    float fOy = float(oy);
    float3 c0 = prevTex.SampleLevel(linearClamp, makeWarpUv(fOx, fOy, dx0, dy0), 0.0f).rgb;
    float3 c1 = currTex.SampleLevel(linearClamp, makeWarpUv(fOx, fOy, dx1, dy1), 0.0f).rgb;
    float3 c2 = prevTex.SampleLevel(linearClamp, makeWarpUv(fOx, fOy, dx2, dy2), 0.0f).rgb;
    float3 c3 = currTex.SampleLevel(linearClamp, makeWarpUv(fOx, fOy, dx3, dy3), 0.0f).rgb;

    float m0 = samplePlane(maskBuf, 0u, px0, px1, py0, py1, wx, wy);
    float m1 = samplePlane(maskBuf, 1u, px0, px1, py0, py1, wx, wy);
    float m2 = samplePlane(maskBuf, 2u, px0, px1, py0, py1, wx, wy);
    float m3 = samplePlane(maskBuf, 3u, px0, px1, py0, py1, wx, wy);

    float mMax = max(max(m0, m1), max(m2, m3));
    float e0 = exp(m0 - mMax);
    float e1 = exp(m1 - mMax);
    float e2 = exp(m2 - mMax);
    float e3 = exp(m3 - mMax);
    float invSum = 1.0f / (e0 + e1 + e2 + e3);

    float3 rgb = (c0 * e0 + c1 * e1 + c2 * e2 + c3 * e3) * invSum;
    outTex[uint2(ox, oy)] = float4(rgb, 1.0f);
}
)HLSL";

// Fused 4-way backward warp + 2x2 bilinear downsample between block.0 (H/4) and block.1 (H/2).
// Eliminates ONNX GridSample, FP32 Casts, 4 MB base_grid constant, and full-res 22ch buffer!
static const char* kFlowMidWarpHlsl = R"HLSL(
cbuffer Params : register(b0) {
    uint padW;
    uint padH;
};

ByteAddressBuffer imgsPad : register(t0);
ByteAddressBuffer b0Out   : register(t1);
RWByteAddressBuffer b1Extra : register(u0);

float loadF16(ByteAddressBuffer buf, uint elemIdx) {
    uint word = buf.Load((elemIdx >> 1u) << 2u);
    uint h = ((elemIdx & 1u) == 0u) ? (word & 0xFFFFu) : (word >> 16u);
    return f16tof32(h);
}

float sampleBilin(ByteAddressBuffer buf, uint planeBase, uint bw, uint x0, uint x1, uint y0, uint y1, float wx, float wy) {
    uint r0 = planeBase + y0 * bw;
    uint r1 = planeBase + y1 * bw;
    float v00 = loadF16(buf, r0 + x0);
    float v10 = loadF16(buf, r0 + x1);
    float v01 = loadF16(buf, r1 + x0);
    float v11 = loadF16(buf, r1 + x1);
    return lerp(lerp(v00, v10, wx), lerp(v01, v11, wx), wy);
}

float3 sampleWarpRgb(uint framePlaneBase, float sx, float sy) {
    float cx = clamp(sx, 0.0f, float(padW - 1u));
    float cy = clamp(sy, 0.0f, float(padH - 1u));
    uint x0 = uint(floor(cx));
    uint y0 = uint(floor(cy));
    uint x1 = min(x0 + 1u, padW - 1u);
    uint y1 = min(y0 + 1u, padH - 1u);
    float wx = cx - float(x0);
    float wy = cy - float(y0);
    uint ps = padH * padW;
    float r = sampleBilin(imgsPad, (framePlaneBase + 0u) * ps, padW, x0, x1, y0, y1, wx, wy);
    float g = sampleBilin(imgsPad, (framePlaneBase + 1u) * ps, padW, x0, x1, y0, y1, wx, wy);
    float b = sampleBilin(imgsPad, (framePlaneBase + 2u) * ps, padW, x0, x1, y0, y1, wx, wy);
    return float3(r, g, b);
}

void evalHalfPixel(uint hx, uint hy, out float ch[30]) {
    for (uint i = 0u; i < 30u; ++i) ch[i] = 0.0f;

    uint w4 = padW >> 2u;
    uint h4 = padH >> 2u;
    uint ps4 = h4 * w4;
    uint psImg = padH * padW;

    [loop] for (uint oy = 0u; oy < 2u; ++oy) {
        uint py = (hy << 1u) + oy;
        float qyC = clamp((float(py) + 0.5f) * 0.25f - 0.5f, 0.0f, float(h4 - 1u));
        uint qy0 = uint(floor(qyC));
        uint qy1 = min(qy0 + 1u, h4 - 1u);
        float qwy = qyC - float(qy0);

        [loop] for (uint ox = 0u; ox < 2u; ++ox) {
            uint px = (hx << 1u) + ox;
            float qxC = clamp((float(px) + 0.5f) * 0.25f - 0.5f, 0.0f, float(w4 - 1u));
            uint qx0 = uint(floor(qxC));
            uint qx1 = min(qx0 + 1u, w4 - 1u);
            float qwx = qxC - float(qx0);

            float f0 = sampleBilin(b0Out, 0u * ps4, w4, qx0, qx1, qy0, qy1, qwx, qwy) * 4.0f;
            float f1 = sampleBilin(b0Out, 1u * ps4, w4, qx0, qx1, qy0, qy1, qwx, qwy) * 4.0f;
            float f2 = sampleBilin(b0Out, 2u * ps4, w4, qx0, qx1, qy0, qy1, qwx, qwy) * 4.0f;
            float f3 = sampleBilin(b0Out, 3u * ps4, w4, qx0, qx1, qy0, qy1, qwx, qwy) * 4.0f;
            float f4 = sampleBilin(b0Out, 4u * ps4, w4, qx0, qx1, qy0, qy1, qwx, qwy) * 4.0f;
            float f5 = sampleBilin(b0Out, 5u * ps4, w4, qx0, qx1, qy0, qy1, qwx, qwy) * 4.0f;
            float f6 = sampleBilin(b0Out, 6u * ps4, w4, qx0, qx1, qy0, qy1, qwx, qwy) * 4.0f;
            float f7 = sampleBilin(b0Out, 7u * ps4, w4, qx0, qx1, qy0, qy1, qwx, qwy) * 4.0f;

            float m0 = sampleBilin(b0Out, 8u  * ps4, w4, qx0, qx1, qy0, qy1, qwx, qwy);
            float m1 = sampleBilin(b0Out, 9u  * ps4, w4, qx0, qx1, qy0, qy1, qwx, qwy);
            float m2 = sampleBilin(b0Out, 10u * ps4, w4, qx0, qx1, qy0, qy1, qwx, qwy);
            float m3 = sampleBilin(b0Out, 11u * ps4, w4, qx0, qx1, qy0, qy1, qwx, qwy);

            uint pixOff = py * padW + px;
            ch[0] += loadF16(imgsPad, 0u * psImg + pixOff);
            ch[1] += loadF16(imgsPad, 1u * psImg + pixOff);
            ch[2] += loadF16(imgsPad, 2u * psImg + pixOff);
            ch[3] += loadF16(imgsPad, 3u * psImg + pixOff);
            ch[4] += loadF16(imgsPad, 4u * psImg + pixOff);
            ch[5] += loadF16(imgsPad, 5u * psImg + pixOff);

            float fpx = float(px);
            float fpy = float(py);
            float3 wp0 = sampleWarpRgb(0u, fpx + f0, fpy + f1);
            float3 wc0 = sampleWarpRgb(3u, fpx + f2, fpy + f3);
            float3 wp1 = sampleWarpRgb(0u, fpx + f4, fpy + f5);
            float3 wc1 = sampleWarpRgb(3u, fpx + f6, fpy + f7);

            ch[6]  += wp0.r; ch[7]  += wp0.g; ch[8]  += wp0.b;
            ch[9]  += wc0.r; ch[10] += wc0.g; ch[11] += wc0.b;
            ch[12] += wp1.r; ch[13] += wp1.g; ch[14] += wp1.b;
            ch[15] += wc1.r; ch[16] += wc1.g; ch[17] += wc1.b;

            ch[18] += m0; ch[19] += m1; ch[20] += m2; ch[21] += m3;
            ch[22] += f0 * 0.5f; ch[23] += f1 * 0.5f; ch[24] += f2 * 0.5f; ch[25] += f3 * 0.5f;
            ch[26] += f4 * 0.5f; ch[27] += f5 * 0.5f; ch[28] += f6 * 0.5f; ch[29] += f7 * 0.5f;
        }
    }

    for (uint j = 0u; j < 30u; ++j) ch[j] *= 0.25f;
}

[numthreads(16, 16, 1)]
void main(uint3 dtid : SV_DispatchThreadID) {
    uint w2 = padW >> 1u;
    uint h2 = padH >> 1u;
    uint hx0 = dtid.x * 2u;
    uint hy  = dtid.y;
    if (hx0 >= w2 || hy >= h2) return;

    float a[30];
    float b[30];
    evalHalfPixel(hx0,      hy, a);
    evalHalfPixel(hx0 + 1u, hy, b);

    uint planeStride = h2 * w2;
    uint rowOff = hy * w2 + hx0;
    for (uint c = 0u; c < 30u; ++c) {
        uint packed = f32tof16(a[c]) | (f32tof16(b[c]) << 16u);
        b1Extra.Store((c * planeStride + rowOff) * 2u, packed);
    }
}
)HLSL";

struct DmlTensorBuf {
    ComPtr<ID3D12Resource> res;
    void* dmlAlloc = nullptr;
    OrtValue* val = nullptr;
    uint64_t tensorBytes = 0;
    uint64_t alignedBytes = 0;
};

using PFN_DMLCreateDevice = HRESULT(WINAPI*)(ID3D12Device*, DML_CREATE_DEVICE_FLAGS, REFIID, void**);
using PFN_OrtGetApiBase   = const OrtApiBase*(ORT_API_CALL*)(void);

DXGI_FORMAT resolveSrvUavFormat(DXGI_FORMAT texFmt, DXGI_FORMAT fallbackFmt) {
    switch (texFmt) {
        case DXGI_FORMAT_R8G8B8A8_TYPELESS: return DXGI_FORMAT_R8G8B8A8_UNORM;
        case DXGI_FORMAT_B8G8R8A8_TYPELESS: return DXGI_FORMAT_B8G8R8A8_UNORM;
        case DXGI_FORMAT_R10G10B10A2_TYPELESS: return DXGI_FORMAT_R10G10B10A2_UNORM;
        case DXGI_FORMAT_R16G16B16A16_TYPELESS: return DXGI_FORMAT_R16G16B16A16_FLOAT;
        case DXGI_FORMAT_UNKNOWN: return fallbackFmt;
        default: return texFmt;
    }
}

} // namespace

struct VfgAmdDmlBackend::Impl {
    ID3D12Device* device = nullptr;
    ID3D12CommandQueue* queue = nullptr;
    VfgAmdDmlConfig cfg{};
    detail::FgxFlowGeometry geo{};
    VfgAmdDmlTimings lastTimings{};

    HMODULE hDml = nullptr;
    HMODULE hOrt = nullptr;
    const OrtApi* ort = nullptr;
    const OrtDmlApi* dml = nullptr;

    ComPtr<IDMLDevice> dmlDevice;
    OrtEnv* env = nullptr;
    OrtMemoryInfo* dmlMemInfo = nullptr;
    OrtSession* bbSession = nullptr;
    OrtSession* fhSession = nullptr;    // optional single-file flow_head path
    OrtSession* fb0Session = nullptr;   // default pure-FP16 fused flow block.0
    OrtSession* fb1Session = nullptr;   // default pure-FP16 fused flow block.1
    OrtIoBinding* bbBinding = nullptr;
    OrtIoBinding* fhBinding = nullptr;
    OrtIoBinding* fb0Binding = nullptr;
    OrtIoBinding* fb1Binding = nullptr;
    OrtRunOptions* runOpts = nullptr;
    bool useSplitFlowHead = true;

    DmlTensorBuf tImgsPad;
    DmlTensorBuf tB4Mot;
    DmlTensorBuf tB4App;
    DmlTensorBuf tB5Mot;
    DmlTensorBuf tB5App;
    DmlTensorBuf tTimestep;
    DmlTensorBuf tB0Out;
    DmlTensorBuf tB1Extra;
    DmlTensorBuf tFlow;
    DmlTensorBuf tMask;

    // HLSL compute pipelines
    ComPtr<ID3D12RootSignature> preRootSig;
    ComPtr<ID3D12PipelineState> prePso;
    ComPtr<ID3D12RootSignature> midWarpRootSig;
    ComPtr<ID3D12PipelineState> midWarpPso;
    ComPtr<ID3D12RootSignature> mergeRootSig;
    ComPtr<ID3D12PipelineState> mergePso;

    // Shader-visible CBV/SRV/UAV descriptor ring (16 slots x 8 descriptors = 128)
    static constexpr uint32_t kDescRingSlots = 16u;
    static constexpr uint32_t kDescsPerSlot  = 8u;
    ComPtr<ID3D12DescriptorHeap> descHeap;
    uint32_t descStride = 0;
    uint32_t descSlotCursor = 0;

    // 4-slot internal command ring for timestep upload & sync timestamps
    static constexpr uint32_t kCmdRingSlots = 4u;
    std::array<ComPtr<ID3D12CommandAllocator>, kCmdRingSlots> miniAllocs;
    std::array<uint64_t, kCmdRingSlots> miniFences{};
    ComPtr<ID3D12GraphicsCommandList> miniList;
    ComPtr<ID3D12Resource> tUploadBuf; // 4 * 256 bytes UPLOAD heap
    uint8_t* tUploadMapped = nullptr;
    uint32_t miniCursor = 0;

    // Sync fence + hardware GPU timestamp profiling
    ComPtr<ID3D12Fence> fence;
    HANDLE fenceEvent = nullptr;
    uint64_t fenceVal = 0;
    ComPtr<ID3D12QueryHeap> tsHeap;
    ComPtr<ID3D12Resource> tsReadback;
    uint64_t queueFreq = 0;
    bool gpuProfileActive = false;

    bool ready = false;

    void waitGpuIdle() {
        if (!queue || !fence || !fenceEvent) return;
        const uint64_t v = ++fenceVal;
        if (SUCCEEDED(queue->Signal(fence.Get(), v))) {
            if (fence->GetCompletedValue() < v) {
                fence->SetEventOnCompletion(v, fenceEvent);
                WaitForSingleObject(fenceEvent, INFINITE);
            }
        }
    }

    void freeTensor(DmlTensorBuf& t) {
        if (t.val && ort) {
            ort->ReleaseValue(t.val);
            t.val = nullptr;
        }
        if (t.dmlAlloc && dml) {
            OrtStatus* st = dml->FreeGPUAllocation(t.dmlAlloc);
            if (st && ort) ort->ReleaseStatus(st);
            t.dmlAlloc = nullptr;
        }
        t.res.Reset();
        t.tensorBytes = 0;
        t.alignedBytes = 0;
    }

    void releaseAll() {
        ready = false;
        waitGpuIdle();

        if (bbBinding && ort)  { ort->ReleaseIoBinding(bbBinding); bbBinding = nullptr; }
        if (fhBinding && ort)  { ort->ReleaseIoBinding(fhBinding); fhBinding = nullptr; }
        if (fb0Binding && ort) { ort->ReleaseIoBinding(fb0Binding); fb0Binding = nullptr; }
        if (fb1Binding && ort) { ort->ReleaseIoBinding(fb1Binding); fb1Binding = nullptr; }
        if (runOpts && ort)    { ort->ReleaseRunOptions(runOpts); runOpts = nullptr; }

        freeTensor(tImgsPad);
        freeTensor(tB4Mot);
        freeTensor(tB4App);
        freeTensor(tB5Mot);
        freeTensor(tB5App);
        freeTensor(tTimestep);
        freeTensor(tB0Out);
        freeTensor(tB1Extra);
        freeTensor(tFlow);
        freeTensor(tMask);

        if (bbSession && ort)  { ort->ReleaseSession(bbSession); bbSession = nullptr; }
        if (fhSession && ort)  { ort->ReleaseSession(fhSession); fhSession = nullptr; }
        if (fb0Session && ort) { ort->ReleaseSession(fb0Session); fb0Session = nullptr; }
        if (fb1Session && ort) { ort->ReleaseSession(fb1Session); fb1Session = nullptr; }
        if (dmlMemInfo && ort) { ort->ReleaseMemoryInfo(dmlMemInfo); dmlMemInfo = nullptr; }
        if (env && ort)        { ort->ReleaseEnv(env); env = nullptr; }

        if (tUploadBuf && tUploadMapped) {
            tUploadBuf->Unmap(0, nullptr);
            tUploadMapped = nullptr;
        }
        tUploadBuf.Reset();
        miniList.Reset();
        for (auto& a : miniAllocs) a.Reset();
        descHeap.Reset();
        prePso.Reset();
        preRootSig.Reset();
        midWarpPso.Reset();
        midWarpRootSig.Reset();
        mergePso.Reset();
        mergeRootSig.Reset();
        tsReadback.Reset();
        tsHeap.Reset();
        fence.Reset();
        if (fenceEvent) {
            CloseHandle(fenceEvent);
            fenceEvent = nullptr;
        }
        dmlDevice.Reset();

        // Keep DLL modules loaded or release cleanly (release in reverse order: ORT before DirectML)
        ort = nullptr;
        dml = nullptr;
        if (hOrt) { FreeLibrary(hOrt); hOrt = nullptr; }
        if (hDml) { FreeLibrary(hDml); hDml = nullptr; }
        device = nullptr;
        queue = nullptr;
    }

    bool loadRuntimeDlls(std::string& error) {
        std::filesystem::path dir(cfg.dmlRuntimeDir);
        if (dir.empty()) {
            wchar_t exeBuf[MAX_PATH]{};
            GetModuleFileNameW(nullptr, exeBuf, MAX_PATH);
            dir = std::filesystem::path(exeBuf).parent_path();
        }

        const auto dmlPath = dir / L"DirectML.dll";
        const auto ortPath = dir / L"onnxruntime.dll";

        // Load DirectML.dll from the target directory FIRST so System32's older inbox DirectML.dll is never bound.
        if (std::filesystem::is_regular_file(dmlPath)) {
            hDml = LoadLibraryExW(dmlPath.c_str(), nullptr,
                                  LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_SYSTEM32);
        }
        if (!hDml) {
            error = "Failed to load DirectML.dll from dmlRuntimeDir (win32=" + std::to_string(GetLastError()) + ")";
            return false;
        }

        if (std::filesystem::is_regular_file(ortPath)) {
            hOrt = LoadLibraryExW(ortPath.c_str(), nullptr,
                                  LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_SYSTEM32);
        }
        if (!hOrt) {
            error = "Failed to load onnxruntime.dll from dmlRuntimeDir (win32=" + std::to_string(GetLastError()) + ")";
            return false;
        }

        auto pDmlCreate = reinterpret_cast<PFN_DMLCreateDevice>(GetProcAddress(hDml, "DMLCreateDevice"));
        auto pOrtBase   = reinterpret_cast<PFN_OrtGetApiBase>(GetProcAddress(hOrt, "OrtGetApiBase"));
        if (!pDmlCreate || !pOrtBase) {
            error = "Missing DMLCreateDevice or OrtGetApiBase export";
            return false;
        }

        const OrtApiBase* base = pOrtBase();
        if (!base) {
            error = "OrtGetApiBase returned null";
            return false;
        }
        uint32_t chosenVer = 0;
        for (uint32_t v = ORT_API_VERSION; v >= 18u; --v) {
            ort = base->GetApi(v);
            if (ort) {
                chosenVer = v;
                break;
            }
        }
        if (!ort) {
            error = "onnxruntime.dll does not support ORT API >= 18";
            return false;
        }

        const void* rawDmlApi = nullptr;
        OrtStatus* st = ort->GetExecutionProviderApi("DML", chosenVer, &rawDmlApi);
        if (st || !rawDmlApi) {
            if (st) ort->ReleaseStatus(st);
            st = ort->GetExecutionProviderApi("DML", ORT_API_VERSION, &rawDmlApi);
        }
        if (!checkOrt(ort, st, "GetExecutionProviderApi(DML)", error) || !rawDmlApi) {
            if (error.empty()) error = "onnxruntime.dll was built without DirectML Execution Provider";
            return false;
        }
        dml = static_cast<const OrtDmlApi*>(rawDmlApi);

        DML_CREATE_DEVICE_FLAGS dmlFlags = DML_CREATE_DEVICE_FLAG_NONE;
        wchar_t dbgEnv[16]{};
        if (GetEnvironmentVariableW(L"NV_VFG_DML_DEBUG", dbgEnv, 16) > 0 && dbgEnv[0] == L'1') {
            dmlFlags = DML_CREATE_DEVICE_FLAG_DEBUG;
        }
        const HRESULT hr = pDmlCreate(device, dmlFlags, IID_PPV_ARGS(&dmlDevice));
        if (FAILED(hr)) {
            error = formatHr("DMLCreateDevice failed", hr);
            return false;
        }
        return true;
    }

    bool allocFp16Tensor(DmlTensorBuf& out, const std::vector<int64_t>& shape, std::string& error) {
        uint64_t elems = 1;
        for (int64_t d : shape) elems *= static_cast<uint64_t>(d);
        out.tensorBytes  = elems * 2u;
        out.alignedBytes = alignUp(std::max<uint64_t>(out.tensorBytes, 4u), 256u);

        D3D12_HEAP_PROPERTIES hp{};
        hp.Type = D3D12_HEAP_TYPE_DEFAULT;
        D3D12_RESOURCE_DESC rd{};
        rd.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
        rd.Width = out.alignedBytes;
        rd.Height = 1;
        rd.DepthOrArraySize = 1;
        rd.MipLevels = 1;
        rd.Format = DXGI_FORMAT_UNKNOWN;
        rd.SampleDesc.Count = 1;
        rd.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
        rd.Flags = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;

        const HRESULT hr = device->CreateCommittedResource(
            &hp, D3D12_HEAP_FLAG_NONE, &rd,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS, nullptr, IID_PPV_ARGS(&out.res));
        if (FAILED(hr)) {
            error = formatHr("CreateCommittedResource(DML tensor)", hr);
            return false;
        }
        if (!checkOrt(ort, dml->CreateGPUAllocationFromD3DResource(out.res.Get(), &out.dmlAlloc),
                      "CreateGPUAllocationFromD3DResource", error)) {
            return false;
        }
        if (!checkOrt(ort, ort->CreateTensorWithDataAsOrtValue(
                          dmlMemInfo, out.dmlAlloc, static_cast<size_t>(out.tensorBytes),
                          shape.data(), shape.size(), ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16, &out.val),
                      "CreateTensorWithDataAsOrtValue", error)) {
            return false;
        }
        return true;
    }

    bool createSessionFromBytes(const char* tag, const std::vector<uint8_t>& bytes,
                                bool graphCapture, bool disableGraphFusion,
                                OrtSession*& outSession, std::string& error) {
        auto tryCreate = [&](bool noFusion, std::string& localErr) -> bool {
            OrtSessionOptions* opts = nullptr;
            if (!checkOrt(ort, ort->CreateSessionOptions(&opts), "CreateSessionOptions", localErr)) return false;
            auto cleanupOpts = [&]() { if (opts) ort->ReleaseSessionOptions(opts); };

            if (!checkOrt(ort, ort->DisableMemPattern(opts), "DisableMemPattern", localErr) ||
                !checkOrt(ort, ort->SetSessionExecutionMode(opts, ORT_SEQUENTIAL), "SetSessionExecutionMode", localErr) ||
                !checkOrt(ort, ort->SetSessionGraphOptimizationLevel(opts, ORT_ENABLE_ALL), "SetSessionGraphOptimizationLevel", localErr)) {
                cleanupOpts();
                return false;
            }
            if (graphCapture) {
                OrtStatus* st = ort->AddSessionConfigEntry(opts, "ep.dml.enable_graph_capture", "1");
                if (st) ort->ReleaseStatus(st);
            }
            if (noFusion) {
                OrtStatus* st = ort->AddSessionConfigEntry(opts, "ep.dml.disable_graph_fusion", "1");
                if (st) ort->ReleaseStatus(st);
            }
            if (!checkOrt(ort, dml->SessionOptionsAppendExecutionProvider_DML1(opts, dmlDevice.Get(), queue),
                          "SessionOptionsAppendExecutionProvider_DML1", localErr)) {
                cleanupOpts();
                return false;
            }
            const std::string errTag = std::string("CreateSessionFromArray(") + tag + ")";
            const bool ok = checkOrt(ort, ort->CreateSessionFromArray(env, bytes.data(), bytes.size(), opts, &outSession),
                                     errTag.c_str(), localErr);
            cleanupOpts();
            return ok;
        };

        if (tryCreate(disableGraphFusion, error)) return true;
        if (!disableGraphFusion) {
            // Some GPU drivers reject fused DML graphs for specific ops (e.g., GridSample); retry without graph fusion.
            std::string fallbackErr;
            if (tryCreate(true, fallbackErr)) {
                error.clear();
                return true;
            }
            error = fallbackErr;
        }
        return false;
    }

    bool createComputePipeline(const char* hlsl, uint32_t numRootConsts, uint32_t numSrvs, uint32_t numUavs,
                               ComPtr<ID3D12RootSignature>& outSig, ComPtr<ID3D12PipelineState>& outPso,
                               std::string& error) {
        ComPtr<ID3DBlob> csBlob, errBlob;
        HRESULT hr = D3DCompile(hlsl, std::strlen(hlsl), nullptr, nullptr, nullptr,
                                "main", "cs_5_1", D3DCOMPILE_OPTIMIZATION_LEVEL1, 0, &csBlob, &errBlob);
        if (FAILED(hr)) {
            std::string msg = errBlob ? std::string(static_cast<const char*>(errBlob->GetBufferPointer()),
                                                    errBlob->GetBufferSize()) : "";
            error = formatHr("D3DCompile failed", hr) + (msg.empty() ? "" : ": " + msg);
            return false;
        }

        D3D12_DESCRIPTOR_RANGE ranges[2]{};
        ranges[0].RangeType = D3D12_DESCRIPTOR_RANGE_TYPE_SRV;
        ranges[0].NumDescriptors = numSrvs;
        ranges[0].BaseShaderRegister = 0;
        ranges[0].OffsetInDescriptorsFromTableStart = 0;

        ranges[1].RangeType = D3D12_DESCRIPTOR_RANGE_TYPE_UAV;
        ranges[1].NumDescriptors = numUavs;
        ranges[1].BaseShaderRegister = 0;
        ranges[1].OffsetInDescriptorsFromTableStart = numSrvs;

        D3D12_ROOT_PARAMETER params[2]{};
        params[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS;
        params[0].Constants.ShaderRegister = 0;
        params[0].Constants.RegisterSpace = 0;
        params[0].Constants.Num32BitValues = numRootConsts;
        params[0].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;

        params[1].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
        params[1].DescriptorTable.NumDescriptorRanges = 2;
        params[1].DescriptorTable.pDescriptorRanges = ranges;
        params[1].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;

        D3D12_STATIC_SAMPLER_DESC samp{};
        samp.Filter = D3D12_FILTER_MIN_MAG_MIP_LINEAR;
        samp.AddressU = D3D12_TEXTURE_ADDRESS_MODE_CLAMP;
        samp.AddressV = D3D12_TEXTURE_ADDRESS_MODE_CLAMP;
        samp.AddressW = D3D12_TEXTURE_ADDRESS_MODE_CLAMP;
        samp.ShaderRegister = 0;
        samp.ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;

        D3D12_ROOT_SIGNATURE_DESC rsDesc{};
        rsDesc.NumParameters = 2;
        rsDesc.pParameters = params;
        rsDesc.NumStaticSamplers = 1;
        rsDesc.pStaticSamplers = &samp;

        ComPtr<ID3DBlob> sigBlob;
        hr = D3D12SerializeRootSignature(&rsDesc, D3D_ROOT_SIGNATURE_VERSION_1, &sigBlob, &errBlob);
        if (FAILED(hr)) {
            error = formatHr("D3D12SerializeRootSignature failed", hr);
            return false;
        }
        hr = device->CreateRootSignature(0, sigBlob->GetBufferPointer(), sigBlob->GetBufferSize(), IID_PPV_ARGS(&outSig));
        if (FAILED(hr)) {
            error = formatHr("CreateRootSignature failed", hr);
            return false;
        }

        D3D12_COMPUTE_PIPELINE_STATE_DESC psoDesc{};
        psoDesc.pRootSignature = outSig.Get();
        psoDesc.CS = { csBlob->GetBufferPointer(), csBlob->GetBufferSize() };
        hr = device->CreateComputePipelineState(&psoDesc, IID_PPV_ARGS(&outPso));
        if (FAILED(hr)) {
            error = formatHr("CreateComputePipelineState failed", hr);
            return false;
        }
        return true;
    }

    bool initAuxD3DResources(std::string& error) {
        if (!createComputePipeline(kPreprocessHlsl, 6u, 2u, 1u, preRootSig, prePso, error)) return false;
        if (!createComputePipeline(kFlowMidWarpHlsl, 2u, 2u, 1u, midWarpRootSig, midWarpPso, error)) return false;
        if (!createComputePipeline(kFinalMergeHlsl, 8u, 4u, 1u, mergeRootSig, mergePso, error)) return false;

        D3D12_DESCRIPTOR_HEAP_DESC hd{};
        hd.Type = D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV;
        hd.NumDescriptors = kDescRingSlots * kDescsPerSlot;
        hd.Flags = D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE;
        HRESULT hr = device->CreateDescriptorHeap(&hd, IID_PPV_ARGS(&descHeap));
        if (FAILED(hr)) {
            error = formatHr("CreateDescriptorHeap failed", hr);
            return false;
        }
        descStride = device->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);

        for (uint32_t i = 0; i < kCmdRingSlots; ++i) {
            hr = device->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&miniAllocs[i]));
            if (FAILED(hr)) {
                error = formatHr("CreateCommandAllocator(mini) failed", hr);
                return false;
            }
            miniFences[i] = 0;
        }
        hr = device->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, miniAllocs[0].Get(), nullptr, IID_PPV_ARGS(&miniList));
        if (FAILED(hr)) {
            error = formatHr("CreateCommandList(mini) failed", hr);
            return false;
        }
        miniList->Close();

        // Persistent UPLOAD buffer for 4-slot scalar FP16 timestep copy
        D3D12_HEAP_PROPERTIES upHeap{};
        upHeap.Type = D3D12_HEAP_TYPE_UPLOAD;
        D3D12_RESOURCE_DESC upDesc{};
        upDesc.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
        upDesc.Width = kCmdRingSlots * 256u;
        upDesc.Height = 1;
        upDesc.DepthOrArraySize = 1;
        upDesc.MipLevels = 1;
        upDesc.SampleDesc.Count = 1;
        upDesc.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
        hr = device->CreateCommittedResource(&upHeap, D3D12_HEAP_FLAG_NONE, &upDesc,
                                             D3D12_RESOURCE_STATE_GENERIC_READ, nullptr, IID_PPV_ARGS(&tUploadBuf));
        if (FAILED(hr)) {
            error = formatHr("CreateCommittedResource(tUploadBuf) failed", hr);
            return false;
        }
        hr = tUploadBuf->Map(0, nullptr, reinterpret_cast<void**>(&tUploadMapped));
        if (FAILED(hr)) {
            error = formatHr("Map(tUploadBuf) failed", hr);
            return false;
        }
        std::memset(tUploadMapped, 0, kCmdRingSlots * 256u);

        hr = device->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&fence));
        if (FAILED(hr)) {
            error = formatHr("CreateFence failed", hr);
            return false;
        }
        fenceEvent = CreateEventW(nullptr, FALSE, FALSE, nullptr);
        if (!fenceEvent) {
            error = "CreateEventW failed";
            return false;
        }

        gpuProfileActive = false;
        if (cfg.enableGpuProfile && SUCCEEDED(queue->GetTimestampFrequency(&queueFreq)) && queueFreq > 0) {
            D3D12_QUERY_HEAP_DESC qh{};
            qh.Type = D3D12_QUERY_HEAP_TYPE_TIMESTAMP;
            qh.Count = 8;
            if (SUCCEEDED(device->CreateQueryHeap(&qh, IID_PPV_ARGS(&tsHeap)))) {
                D3D12_HEAP_PROPERTIES rbHeap{};
                rbHeap.Type = D3D12_HEAP_TYPE_READBACK;
                D3D12_RESOURCE_DESC rbDesc{};
                rbDesc.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
                rbDesc.Width = 8u * sizeof(uint64_t);
                rbDesc.Height = 1;
                rbDesc.DepthOrArraySize = 1;
                rbDesc.MipLevels = 1;
                rbDesc.SampleDesc.Count = 1;
                rbDesc.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
                if (SUCCEEDED(device->CreateCommittedResource(&rbHeap, D3D12_HEAP_FLAG_NONE, &rbDesc,
                                                              D3D12_RESOURCE_STATE_COPY_DEST, nullptr,
                                                              IID_PPV_ARGS(&tsReadback)))) {
                    gpuProfileActive = true;
                }
            }
        }
        return true;
    }

    bool submitMiniTimestamp(uint32_t tsSlot, std::string& error) {
        const uint32_t slot = miniCursor;
        miniCursor = (miniCursor + 1u) % kCmdRingSlots;
        if (miniFences[slot] > 0 && fence->GetCompletedValue() < miniFences[slot]) {
            fence->SetEventOnCompletion(miniFences[slot], fenceEvent);
            WaitForSingleObject(fenceEvent, INFINITE);
        }
        if (FAILED(miniAllocs[slot]->Reset()) || FAILED(miniList->Reset(miniAllocs[slot].Get(), nullptr))) {
            error = "Failed to reset internal command list for timestamp";
            return false;
        }
        if (gpuProfileActive) {
            miniList->EndQuery(tsHeap.Get(), D3D12_QUERY_TYPE_TIMESTAMP, tsSlot);
        }
        if (FAILED(miniList->Close())) {
            error = "Failed to close internal timestamp command list";
            return false;
        }
        ID3D12CommandList* lists[] = { miniList.Get() };
        queue->ExecuteCommandLists(1, lists);
        const uint64_t fv = ++fenceVal;
        queue->Signal(fence.Get(), fv);
        miniFences[slot] = fv;
        return true;
    }

    bool uploadTimestepToGpu(float timestep, std::string& error) {
        const uint32_t slot = miniCursor;
        miniCursor = (miniCursor + 1u) % kCmdRingSlots;
        if (miniFences[slot] > 0 && fence->GetCompletedValue() < miniFences[slot]) {
            fence->SetEventOnCompletion(miniFences[slot], fenceEvent);
            WaitForSingleObject(fenceEvent, INFINITE);
        }

        const uint64_t srcOff = uint64_t(slot) * 256u;
        const uint32_t packed = static_cast<uint32_t>(floatToHalf(timestep));
        std::memcpy(tUploadMapped + srcOff, &packed, sizeof(packed));

        if (FAILED(miniAllocs[slot]->Reset()) || FAILED(miniList->Reset(miniAllocs[slot].Get(), nullptr))) {
            error = "Failed to reset internal command list for timestep upload";
            return false;
        }

        D3D12_RESOURCE_BARRIER b{};
        b.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
        b.Transition = { tTimestep.res.Get(), D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                         D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_DEST };
        miniList->ResourceBarrier(1, &b);

        miniList->CopyBufferRegion(tTimestep.res.Get(), 0, tUploadBuf.Get(), srcOff, 4u);

        b.Transition.StateBefore = D3D12_RESOURCE_STATE_COPY_DEST;
        b.Transition.StateAfter  = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
        miniList->ResourceBarrier(1, &b);

        if (FAILED(miniList->Close())) {
            error = "Failed to close timestep upload command list";
            return false;
        }
        ID3D12CommandList* lists[] = { miniList.Get() };
        queue->ExecuteCommandLists(1, lists);
        const uint64_t fv = ++fenceVal;
        queue->Signal(fence.Get(), fv);
        miniFences[slot] = fv;
        return true;
    }

    bool dispatchFlowMidWarp(std::string& error) {
        const uint32_t slot = miniCursor;
        miniCursor = (miniCursor + 1u) % kCmdRingSlots;
        if (miniFences[slot] > 0 && fence->GetCompletedValue() < miniFences[slot]) {
            fence->SetEventOnCompletion(miniFences[slot], fenceEvent);
            WaitForSingleObject(fenceEvent, INFINITE);
        }
        if (FAILED(miniAllocs[slot]->Reset()) || FAILED(miniList->Reset(miniAllocs[slot].Get(), nullptr))) {
            error = "Failed to reset internal command list for FlowMidWarpCS";
            return false;
        }

        D3D12_RESOURCE_BARRIER preB[2]{};
        preB[0].Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
        preB[0].Transition = { tImgsPad.res.Get(), D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                               D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE };
        preB[1].Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
        preB[1].Transition = { tB0Out.res.Get(), D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                               D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE };
        miniList->ResourceBarrier(2, preB);

        D3D12_CPU_DESCRIPTOR_HANDLE cpu{};
        D3D12_GPU_DESCRIPTOR_HANDLE gpu{};
        nextDescriptorSlot(cpu, gpu);
        createRawBufSrv(tImgsPad, { cpu.ptr + SIZE_T(0) * descStride });
        createRawBufSrv(tB0Out,   { cpu.ptr + SIZE_T(1) * descStride });
        createRawBufUav(tB1Extra, { cpu.ptr + SIZE_T(2) * descStride });

        ID3D12DescriptorHeap* heaps[] = { descHeap.Get() };
        miniList->SetDescriptorHeaps(1, heaps);
        miniList->SetComputeRootSignature(midWarpRootSig.Get());
        miniList->SetPipelineState(midWarpPso.Get());

        const uint32_t consts[2] = { geo.padW, geo.padH };
        miniList->SetComputeRoot32BitConstants(0, 2, consts, 0);
        miniList->SetComputeRootDescriptorTable(1, gpu);

        const uint32_t w2 = geo.padW / 2u;
        const uint32_t h2 = geo.padH / 2u;
        miniList->Dispatch(((w2 / 2u) + 15u) / 16u, (h2 + 15u) / 16u, 1u);

        D3D12_RESOURCE_BARRIER postB[3]{};
        postB[0].Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
        postB[0].Transition = { tImgsPad.res.Get(), D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                                D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS };
        postB[1].Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
        postB[1].Transition = { tB0Out.res.Get(), D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                                D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS };
        postB[2].Type = D3D12_RESOURCE_BARRIER_TYPE_UAV;
        postB[2].UAV.pResource = tB1Extra.res.Get();
        miniList->ResourceBarrier(3, postB);

        if (FAILED(miniList->Close())) {
            error = "Failed to close FlowMidWarpCS command list";
            return false;
        }
        ID3D12CommandList* lists[] = { miniList.Get() };
        queue->ExecuteCommandLists(1, lists);
        const uint64_t fv = ++fenceVal;
        queue->Signal(fence.Get(), fv);
        miniFences[slot] = fv;
        return true;
    }

    void nextDescriptorSlot(D3D12_CPU_DESCRIPTOR_HANDLE& outCpu, D3D12_GPU_DESCRIPTOR_HANDLE& outGpu) {
        const uint32_t slot = descSlotCursor;
        descSlotCursor = (descSlotCursor + 1u) % kDescRingSlots;
        const uint32_t baseIdx = slot * kDescsPerSlot;
        outCpu = descHeap->GetCPUDescriptorHandleForHeapStart();
        outCpu.ptr += static_cast<SIZE_T>(baseIdx) * descStride;
        outGpu = descHeap->GetGPUDescriptorHandleForHeapStart();
        outGpu.ptr += static_cast<UINT64>(baseIdx) * descStride;
    }

    void createTexSrv(ID3D12Resource* tex, D3D12_CPU_DESCRIPTOR_HANDLE cpu) {
        const D3D12_RESOURCE_DESC d = tex->GetDesc();
        D3D12_SHADER_RESOURCE_VIEW_DESC srv{};
        srv.Format = resolveSrvUavFormat(d.Format, cfg.format);
        srv.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D;
        srv.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
        srv.Texture2D.MipLevels = 1;
        device->CreateShaderResourceView(tex, &srv, cpu);
    }

    void createRawBufSrv(const DmlTensorBuf& b, D3D12_CPU_DESCRIPTOR_HANDLE cpu) {
        D3D12_SHADER_RESOURCE_VIEW_DESC srv{};
        srv.Format = DXGI_FORMAT_R32_TYPELESS;
        srv.ViewDimension = D3D12_SRV_DIMENSION_BUFFER;
        srv.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
        srv.Buffer.FirstElement = 0;
        srv.Buffer.NumElements = static_cast<UINT>(b.alignedBytes / 4u);
        srv.Buffer.Flags = D3D12_BUFFER_SRV_FLAG_RAW;
        device->CreateShaderResourceView(b.res.Get(), &srv, cpu);
    }

    void createRawBufUav(const DmlTensorBuf& b, D3D12_CPU_DESCRIPTOR_HANDLE cpu) {
        D3D12_UNORDERED_ACCESS_VIEW_DESC uav{};
        uav.Format = DXGI_FORMAT_R32_TYPELESS;
        uav.ViewDimension = D3D12_UAV_DIMENSION_BUFFER;
        uav.Buffer.FirstElement = 0;
        uav.Buffer.NumElements = static_cast<UINT>(b.alignedBytes / 4u);
        uav.Buffer.Flags = D3D12_BUFFER_UAV_FLAG_RAW;
        device->CreateUnorderedAccessView(b.res.Get(), nullptr, &uav, cpu);
    }
};

VfgAmdDmlBackend::VfgAmdDmlBackend() : impl_(std::make_unique<Impl>()) {}
VfgAmdDmlBackend::~VfgAmdDmlBackend() { shutdown(); }

bool VfgAmdDmlBackend::initialize(ID3D12Device* device, ID3D12CommandQueue* queue,
                                  const VfgAmdDmlConfig& config, std::string& error) {
    shutdown();
    error.clear();
    if (!device || !queue || config.width < 64u || config.height < 64u) {
        error = "Invalid VfgAmdDmlConfig (device/queue/resolution)";
        return false;
    }

    auto& p = *impl_;
    p.device = device;
    p.queue = queue;
    p.cfg = config;
    p.geo = detail::computeFgxFlowGeometry(config.width, config.height,
                                           config.flowResolution ? config.flowResolution : 540u);

    if (!p.loadRuntimeDlls(error)) {
        p.releaseAll();
        return false;
    }

    OrtLoggingLevel logLevel = ORT_LOGGING_LEVEL_WARNING;
    wchar_t verbEnv[16]{};
    if (GetEnvironmentVariableW(L"NV_VFG_DML_VERBOSE", verbEnv, 16) > 0 && verbEnv[0] == L'1') {
        logLevel = ORT_LOGGING_LEVEL_VERBOSE;
    }
    if (!checkOrt(p.ort, p.ort->CreateEnv(logLevel, "nv_vfg_amd_dml", &p.env),
                  "CreateEnv", error)) {
        p.releaseAll();
        return false;
    }

    if (!checkOrt(p.ort, p.ort->CreateMemoryInfo("DML", OrtDeviceAllocator, 0, OrtMemTypeDefault, &p.dmlMemInfo),
                  "CreateMemoryInfo(DML)", error)) {
        p.releaseAll();
        return false;
    }

    if (!checkOrt(p.ort, p.ort->CreateRunOptions(&p.runOpts), "CreateRunOptions", error)) {
        p.releaseAll();
        return false;
    }

    // Build or load split static-shape FP16 ONNX models (in-memory directly from untouched NVIDIA DLL)
    std::vector<uint8_t> bbBytes, fhBytes, fb0Bytes, fb1Bytes;
    p.useSplitFlowHead = config.optionalBackboneOnnx.empty() || config.optionalFlowOnnx.empty();
    if (!p.useSplitFlowHead) {
        if (!readFileBytes(config.optionalBackboneOnnx, bbBytes, error) ||
            !readFileBytes(config.optionalFlowOnnx, fhBytes, error)) {
            p.releaseAll();
            return false;
        }
    } else {
        std::unordered_map<std::string, detail::FgxTensor> weights;
        if (!detail::loadFgxEma32Weights(config.vfgDllPath, weights, error)) {
            p.releaseAll();
            return false;
        }
        if (!detail::buildFgxEma32BackboneOnnx(weights, p.geo.padH, p.geo.padW, bbBytes, error) ||
            !detail::buildFgxEma32FlowB0Onnx(weights, p.geo.padH, p.geo.padW, fb0Bytes, error) ||
            !detail::buildFgxEma32FlowB1Onnx(weights, p.geo.padH, p.geo.padW, fb1Bytes, error)) {
            p.releaseAll();
            return false;
        }
    }

    // Optional DirectML tuning toggles
    bool useGraphCapture = false;
    bool disableGraphFusion = false;
    wchar_t envBuf[16]{};
    if (GetEnvironmentVariableW(L"NV_VFG_DML_GRAPH_CAPTURE", envBuf, 16) > 0 && envBuf[0] == L'1') {
        useGraphCapture = true;
    }
    if (GetEnvironmentVariableW(L"NV_VFG_DML_DISABLE_GRAPH_FUSION", envBuf, 16) > 0 && envBuf[0] == L'1') {
        disableGraphFusion = true;
    }

    if (!p.createSessionFromBytes("backbone", bbBytes, useGraphCapture, disableGraphFusion, p.bbSession, error)) {
        p.releaseAll();
        return false;
    }
    if (p.useSplitFlowHead) {
        if (!p.createSessionFromBytes("flow_b0", fb0Bytes, useGraphCapture, disableGraphFusion, p.fb0Session, error) ||
            !p.createSessionFromBytes("flow_b1", fb1Bytes, useGraphCapture, disableGraphFusion, p.fb1Session, error)) {
            p.releaseAll();
            return false;
        }
    } else {
        if (!p.createSessionFromBytes("flow_head", fhBytes, useGraphCapture, disableGraphFusion, p.fhSession, error)) {
            p.releaseAll();
            return false;
        }
    }
    bbBytes.clear(); bbBytes.shrink_to_fit();
    fhBytes.clear(); fhBytes.shrink_to_fit();
    fb0Bytes.clear(); fb0Bytes.shrink_to_fit();
    fb1Bytes.clear(); fb1Bytes.shrink_to_fit();

    // Allocate zero-copy GPU D3D12 UAV tensor buffers shared between HLSL & DirectML
    const int64_t H  = static_cast<int64_t>(p.geo.padH);
    const int64_t W  = static_cast<int64_t>(p.geo.padW);
    const int64_t h2 = H / 2, w2 = W / 2;
    const int64_t h4 = H / 4, w4 = W / 4;

    if (!p.allocFp16Tensor(p.tImgsPad,  { 2, 3,  H,  W  }, error) ||
        !p.allocFp16Tensor(p.tB4Mot,    { 2, 16, h2, w2 }, error) ||
        !p.allocFp16Tensor(p.tB4App,    { 2, 16, h2, w2 }, error) ||
        !p.allocFp16Tensor(p.tB5Mot,    { 2, 32, h4, w4 }, error) ||
        !p.allocFp16Tensor(p.tB5App,    { 2, 32, h4, w4 }, error) ||
        !p.allocFp16Tensor(p.tTimestep, { 1, 1,  1,  1  }, error) ||
        !p.allocFp16Tensor(p.tFlow,     { 1, 8,  H,  W  }, error) ||
        !p.allocFp16Tensor(p.tMask,     { 1, 4,  H,  W  }, error)) {
        p.releaseAll();
        return false;
    }
    if (p.useSplitFlowHead) {
        if (!p.allocFp16Tensor(p.tB0Out,   { 1, 12, h4, w4 }, error) ||
            !p.allocFp16Tensor(p.tB1Extra, { 1, 30, h2, w2 }, error)) {
            p.releaseAll();
            return false;
        }
    }

    // Bind fixed GPU addresses once via OrtIoBinding (zero host copies per frame!)
    if (!checkOrt(p.ort, p.ort->CreateIoBinding(p.bbSession, &p.bbBinding), "CreateIoBinding(backbone)", error) ||
        !checkOrt(p.ort, p.ort->BindInput(p.bbBinding,  "imgs_pad",  p.tImgsPad.val), "BindInput(imgs_pad)", error) ||
        !checkOrt(p.ort, p.ort->BindOutput(p.bbBinding, "b4_mot_ps", p.tB4Mot.val),   "BindOutput(b4_mot_ps)", error) ||
        !checkOrt(p.ort, p.ort->BindOutput(p.bbBinding, "b4_app_ps", p.tB4App.val),   "BindOutput(b4_app_ps)", error) ||
        !checkOrt(p.ort, p.ort->BindOutput(p.bbBinding, "b5_mot_ps", p.tB5Mot.val),   "BindOutput(b5_mot_ps)", error) ||
        !checkOrt(p.ort, p.ort->BindOutput(p.bbBinding, "b5_app_ps", p.tB5App.val),   "BindOutput(b5_app_ps)", error)) {
        p.releaseAll();
        return false;
    }

    if (p.useSplitFlowHead) {
        if (!checkOrt(p.ort, p.ort->CreateIoBinding(p.fb0Session, &p.fb0Binding), "CreateIoBinding(flow_b0)", error) ||
            !checkOrt(p.ort, p.ort->BindInput(p.fb0Binding,  "imgs_pad",  p.tImgsPad.val),  "BindInput(fb0.imgs_pad)", error) ||
            !checkOrt(p.ort, p.ort->BindInput(p.fb0Binding,  "b5_mot_ps", p.tB5Mot.val),    "BindInput(fb0.b5_mot_ps)", error) ||
            !checkOrt(p.ort, p.ort->BindInput(p.fb0Binding,  "b5_app_ps", p.tB5App.val),    "BindInput(fb0.b5_app_ps)", error) ||
            !checkOrt(p.ort, p.ort->BindInput(p.fb0Binding,  "timestep",  p.tTimestep.val), "BindInput(fb0.timestep)", error) ||
            !checkOrt(p.ort, p.ort->BindOutput(p.fb0Binding, "b0_out",    p.tB0Out.val),    "BindOutput(fb0.b0_out)", error)) {
            p.releaseAll();
            return false;
        }
        if (!checkOrt(p.ort, p.ort->CreateIoBinding(p.fb1Session, &p.fb1Binding), "CreateIoBinding(flow_b1)", error) ||
            !checkOrt(p.ort, p.ort->BindInput(p.fb1Binding,  "b4_mot_ps", p.tB4Mot.val),    "BindInput(fb1.b4_mot_ps)", error) ||
            !checkOrt(p.ort, p.ort->BindInput(p.fb1Binding,  "b4_app_ps", p.tB4App.val),    "BindInput(fb1.b4_app_ps)", error) ||
            !checkOrt(p.ort, p.ort->BindInput(p.fb1Binding,  "b1_extra",  p.tB1Extra.val),  "BindInput(fb1.b1_extra)", error) ||
            !checkOrt(p.ort, p.ort->BindInput(p.fb1Binding,  "b0_out",    p.tB0Out.val),    "BindInput(fb1.b0_out)", error) ||
            !checkOrt(p.ort, p.ort->BindInput(p.fb1Binding,  "timestep",  p.tTimestep.val), "BindInput(fb1.timestep)", error) ||
            !checkOrt(p.ort, p.ort->BindOutput(p.fb1Binding, "flow",      p.tFlow.val),     "BindOutput(fb1.flow)", error) ||
            !checkOrt(p.ort, p.ort->BindOutput(p.fb1Binding, "mask",      p.tMask.val),     "BindOutput(fb1.mask)", error)) {
            p.releaseAll();
            return false;
        }
    } else {
        if (!checkOrt(p.ort, p.ort->CreateIoBinding(p.fhSession, &p.fhBinding), "CreateIoBinding(flow_head)", error) ||
            !checkOrt(p.ort, p.ort->BindInput(p.fhBinding,  "imgs_pad",  p.tImgsPad.val),  "BindInput(fh.imgs_pad)", error) ||
            !checkOrt(p.ort, p.ort->BindInput(p.fhBinding,  "b4_mot_ps", p.tB4Mot.val),    "BindInput(fh.b4_mot_ps)", error) ||
            !checkOrt(p.ort, p.ort->BindInput(p.fhBinding,  "b4_app_ps", p.tB4App.val),    "BindInput(fh.b4_app_ps)", error) ||
            !checkOrt(p.ort, p.ort->BindInput(p.fhBinding,  "b5_mot_ps", p.tB5Mot.val),    "BindInput(fh.b5_mot_ps)", error) ||
            !checkOrt(p.ort, p.ort->BindInput(p.fhBinding,  "b5_app_ps", p.tB5App.val),    "BindInput(fh.b5_app_ps)", error) ||
            !checkOrt(p.ort, p.ort->BindInput(p.fhBinding,  "timestep",  p.tTimestep.val), "BindInput(fh.timestep)", error) ||
            !checkOrt(p.ort, p.ort->BindOutput(p.fhBinding, "flow",      p.tFlow.val),     "BindOutput(fh.flow)", error) ||
            !checkOrt(p.ort, p.ort->BindOutput(p.fhBinding, "mask",      p.tMask.val),     "BindOutput(fh.mask)", error)) {
            p.releaseAll();
            return false;
        }
    }

    if (!p.initAuxD3DResources(error)) {
        p.releaseAll();
        return false;
    }

    p.ready = true;
    return true;
}

void VfgAmdDmlBackend::shutdown() {
    if (impl_) impl_->releaseAll();
}

bool VfgAmdDmlBackend::recordPreprocess(ID3D12GraphicsCommandList* cmdList,
                                        ID3D12Resource* prevTex,
                                        ID3D12Resource* currTex,
                                        std::string& error) {
    auto& p = *impl_;
    if (!p.ready || !cmdList || !prevTex || !currTex) {
        error = "VfgAmdDmlBackend::recordPreprocess invalid state or null resource";
        return false;
    }

    D3D12_CPU_DESCRIPTOR_HANDLE cpu{};
    D3D12_GPU_DESCRIPTOR_HANDLE gpu{};
    p.nextDescriptorSlot(cpu, gpu);

    D3D12_CPU_DESCRIPTOR_HANDLE h0 = cpu;
    D3D12_CPU_DESCRIPTOR_HANDLE h1 = { cpu.ptr + p.descStride };
    D3D12_CPU_DESCRIPTOR_HANDLE h2 = { cpu.ptr + SIZE_T(2) * p.descStride };
    p.createTexSrv(prevTex, h0);
    p.createTexSrv(currTex, h1);
    p.createRawBufUav(p.tImgsPad, h2);

    ID3D12DescriptorHeap* heaps[] = { p.descHeap.Get() };
    cmdList->SetDescriptorHeaps(1, heaps);
    cmdList->SetComputeRootSignature(p.preRootSig.Get());
    cmdList->SetPipelineState(p.prePso.Get());

    const uint32_t consts[6] = {
        p.geo.flowW, p.geo.flowH, p.geo.padW, p.geo.padH, p.geo.padL, p.geo.padT
    };
    cmdList->SetComputeRoot32BitConstants(0, 6, consts, 0);
    cmdList->SetComputeRootDescriptorTable(1, gpu);

    const uint32_t gx = ((p.geo.padW / 2u) + 15u) / 16u;
    const uint32_t gy = (p.geo.padH + 15u) / 16u;
    cmdList->Dispatch(gx, gy, 2u);

    D3D12_RESOURCE_BARRIER uavB{};
    uavB.Type = D3D12_RESOURCE_BARRIER_TYPE_UAV;
    uavB.UAV.pResource = p.tImgsPad.res.Get();
    cmdList->ResourceBarrier(1, &uavB);
    return true;
}

bool VfgAmdDmlBackend::enqueueBackbone(std::string& error) {
    auto& p = *impl_;
    if (!p.ready) {
        error = "VfgAmdDmlBackend::enqueueBackbone not initialized";
        return false;
    }
    return checkOrt(p.ort, p.ort->RunWithBinding(p.bbSession, p.runOpts, p.bbBinding),
                    "RunWithBinding(backbone)", error);
}

bool VfgAmdDmlBackend::enqueueFlowHead(float timestep, std::string& error) {
    auto& p = *impl_;
    if (!p.ready) {
        error = "VfgAmdDmlBackend::enqueueFlowHead not initialized";
        return false;
    }
    if (!p.uploadTimestepToGpu(timestep, error)) return false;
    if (p.useSplitFlowHead) {
        if (!checkOrt(p.ort, p.ort->RunWithBinding(p.fb0Session, p.runOpts, p.fb0Binding),
                      "RunWithBinding(flow_b0)", error)) {
            return false;
        }
        if (!p.dispatchFlowMidWarp(error)) return false;
        return checkOrt(p.ort, p.ort->RunWithBinding(p.fb1Session, p.runOpts, p.fb1Binding),
                        "RunWithBinding(flow_b1)", error);
    }
    return checkOrt(p.ort, p.ort->RunWithBinding(p.fhSession, p.runOpts, p.fhBinding),
                    "RunWithBinding(flow_head)", error);
}

bool VfgAmdDmlBackend::recordFinalMerge(ID3D12GraphicsCommandList* cmdList,
                                        ID3D12Resource* prevTex,
                                        ID3D12Resource* currTex,
                                        ID3D12Resource* outTex,
                                        std::string& error) {
    auto& p = *impl_;
    if (!p.ready || !cmdList || !prevTex || !currTex || !outTex) {
        error = "VfgAmdDmlBackend::recordFinalMerge invalid state or null resource";
        return false;
    }

    // Transition DML output buffers UAV -> NON_PIXEL_SHADER_RESOURCE for HLSL SRV reads
    D3D12_RESOURCE_BARRIER preBarriers[2]{};
    preBarriers[0].Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
    preBarriers[0].Transition = { p.tFlow.res.Get(), D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                                  D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE };
    preBarriers[1].Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
    preBarriers[1].Transition = { p.tMask.res.Get(), D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                                  D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE };
    cmdList->ResourceBarrier(2, preBarriers);

    D3D12_CPU_DESCRIPTOR_HANDLE cpu{};
    D3D12_GPU_DESCRIPTOR_HANDLE gpu{};
    p.nextDescriptorSlot(cpu, gpu);

    p.createTexSrv(prevTex, { cpu.ptr + SIZE_T(0) * p.descStride });
    p.createTexSrv(currTex, { cpu.ptr + SIZE_T(1) * p.descStride });
    p.createRawBufSrv(p.tFlow, { cpu.ptr + SIZE_T(2) * p.descStride });
    p.createRawBufSrv(p.tMask, { cpu.ptr + SIZE_T(3) * p.descStride });

    const D3D12_RESOURCE_DESC outDesc = outTex->GetDesc();
    D3D12_UNORDERED_ACCESS_VIEW_DESC outUav{};
    outUav.Format = resolveSrvUavFormat(outDesc.Format, p.cfg.format);
    outUav.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE2D;
    outUav.Texture2D.MipSlice = 0;
    p.device->CreateUnorderedAccessView(outTex, nullptr, &outUav, { cpu.ptr + SIZE_T(4) * p.descStride });

    ID3D12DescriptorHeap* heaps[] = { p.descHeap.Get() };
    cmdList->SetDescriptorHeaps(1, heaps);
    cmdList->SetComputeRootSignature(p.mergeRootSig.Get());
    cmdList->SetPipelineState(p.mergePso.Get());

    const uint32_t consts[8] = {
        p.geo.srcW, p.geo.srcH, p.geo.flowW, p.geo.flowH,
        p.geo.padW, p.geo.padH, p.geo.padL, p.geo.padT
    };
    cmdList->SetComputeRoot32BitConstants(0, 8, consts, 0);
    cmdList->SetComputeRootDescriptorTable(1, gpu);

    const uint32_t gx = (p.geo.srcW + 15u) / 16u;
    const uint32_t gy = (p.geo.srcH + 15u) / 16u;
    cmdList->Dispatch(gx, gy, 1u);

    // Transition flow/mask back to UAV for the next DirectML run, plus UAV barrier on outTex
    D3D12_RESOURCE_BARRIER postBarriers[3]{};
    postBarriers[0].Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
    postBarriers[0].Transition = { p.tFlow.res.Get(), D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                                   D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS };
    postBarriers[1].Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
    postBarriers[1].Transition = { p.tMask.res.Get(), D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                                   D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS };
    postBarriers[2].Type = D3D12_RESOURCE_BARRIER_TYPE_UAV;
    postBarriers[2].UAV.pResource = outTex;
    cmdList->ResourceBarrier(3, postBarriers);
    return true;
}

bool VfgAmdDmlBackend::generateSync(ID3D12GraphicsCommandList* cmdList,
                                    ID3D12CommandAllocator* allocator,
                                    ID3D12Resource* prevTex,
                                    ID3D12Resource* currTex,
                                    ID3D12Resource* outTex,
                                    float timestep,
                                    bool reuseBackbone,
                                    std::string& error) {
    auto& p = *impl_;
    if (!p.ready || !cmdList || !allocator) {
        error = "VfgAmdDmlBackend::generateSync invalid state";
        return false;
    }

    if (!reuseBackbone) {
        // Stage 1: PreprocessCS (records ts[0] -> Preprocess -> ts[1])
        if (FAILED(allocator->Reset()) || FAILED(cmdList->Reset(allocator, nullptr))) {
            error = "Failed to reset caller command list (preprocess)";
            return false;
        }
        if (p.gpuProfileActive) cmdList->EndQuery(p.tsHeap.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 0);
        if (!recordPreprocess(cmdList, prevTex, currTex, error)) return false;
        if (p.gpuProfileActive) cmdList->EndQuery(p.tsHeap.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 1);
        if (FAILED(cmdList->Close())) {
            error = "Failed to close caller command list (preprocess)";
            return false;
        }
        ID3D12CommandList* lists[] = { cmdList };
        p.queue->ExecuteCommandLists(1, lists);

        // Wait for caller allocator before reusing it in Stage 4? We can reuse after Stage 4 or wait before Stage 4!
        // Wait: Stage 2 submits backbone on the same queue right after Preprocess.
        if (!enqueueBackbone(error)) return false;
        if (!p.submitMiniTimestamp(2, error)) return false;
    } else {
        // Reuse both imgs_pad and feature_bone outputs already resident on GPU!
        if (!p.submitMiniTimestamp(2, error)) return false;
    }

    // Stage 3: Flow Head (t-dependent)
    if (!enqueueFlowHead(timestep, error)) return false;
    if (!p.submitMiniTimestamp(3, error)) return false;

    // Wait for caller allocator before reusing it in Stage 4 (only needed if Stage 1 used it)
    if (!reuseBackbone) {
        p.waitGpuIdle();
    }

    // Stage 4: FinalMergeCS (ts[4] -> FinalMerge -> ts[5] -> resolve timestamps)
    if (FAILED(allocator->Reset()) || FAILED(cmdList->Reset(allocator, nullptr))) {
        error = "Failed to reset caller command list (final merge)";
        return false;
    }
    if (p.gpuProfileActive) cmdList->EndQuery(p.tsHeap.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 4);
    if (!recordFinalMerge(cmdList, prevTex, currTex, outTex, error)) return false;
    if (p.gpuProfileActive) {
        cmdList->EndQuery(p.tsHeap.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 5);
        cmdList->ResolveQueryData(p.tsHeap.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 0, 6, p.tsReadback.Get(), 0);
    }
    if (FAILED(cmdList->Close())) {
        error = "Failed to close caller command list (final merge)";
        return false;
    }
    ID3D12CommandList* lists[] = { cmdList };
    p.queue->ExecuteCommandLists(1, lists);

    p.waitGpuIdle();

    VfgAmdDmlTimings t{};
    t.backboneCached = reuseBackbone;
    if (p.gpuProfileActive && p.queueFreq > 0) {
        uint64_t* ts = nullptr;
        const D3D12_RANGE readRange{ 0, 6u * sizeof(uint64_t) };
        if (SUCCEEDED(p.tsReadback->Map(0, &readRange, reinterpret_cast<void**>(&ts))) && ts) {
            const double toMs = 1000.0 / static_cast<double>(p.queueFreq);
            if (!reuseBackbone) {
                t.preprocessMs = static_cast<float>(double(ts[1] - ts[0]) * toMs);
                t.backboneMs   = static_cast<float>(double(ts[2] - ts[1]) * toMs);
            }
            t.flowHeadMs   = static_cast<float>(double(ts[3] - ts[2]) * toMs);
            t.finalMergeMs = static_cast<float>(double(ts[5] - ts[4]) * toMs);
            t.totalMs      = t.preprocessMs + t.backboneMs + t.flowHeadMs + t.finalMergeMs;
            const D3D12_RANGE emptyRange{ 0, 0 };
            p.tsReadback->Unmap(0, &emptyRange);
        }
    }
    p.lastTimings = t;
    return true;
}

VfgAmdDmlTimings VfgAmdDmlBackend::lastTimings() const { return impl_->lastTimings; }
uint32_t VfgAmdDmlBackend::flowWidth() const { return impl_->geo.flowW; }
uint32_t VfgAmdDmlBackend::flowHeight() const { return impl_->geo.flowH; }
uint32_t VfgAmdDmlBackend::paddedFlowWidth() const { return impl_->geo.padW; }
uint32_t VfgAmdDmlBackend::paddedFlowHeight() const { return impl_->geo.padH; }
bool VfgAmdDmlBackend::ready() const { return impl_->ready; }

} // namespace nv_turbo
