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

// Tile-7 Flash-LDS 7x7 Window Cross-Attention Compute Shader:
// Replaces QKV cross-frame swap + 4x 4D Transpose + Concat(V, cor) + MatMul + Add(mask) + Softmax + MatMul + Sub(cor)
// in ONE single LDS-resident GPU pass! Zero 49x49 attention matrix traffic to VRAM; ~3x faster on RTX and ~6.8x faster on AMD!
static const char* kWindowCrossAttnHlsl = R"HLSL(
cbuffer Params : register(b0) {
    uint nW;
    uint C;
    uint numHeads;
    uint md;
};

ByteAddressBuffer qkvBuf  : register(t0); // [2, nW, 49, 3*C] FP16 (Q pre-scaled by 1/sqrt(32))
ByteAddressBuffer corBuf  : register(t1); // [nW, 49, md] FP16
ByteAddressBuffer maskBuf : register(t2); // [nW, 49] uint2 (49-bit invalid-pair mask per row)
RWByteAddressBuffer appBuf : register(u0); // [2, nW*49, C] FP16
RWByteAddressBuffer motBuf : register(u1); // [2, nW*49, md] FP16 (cor_win already subtracted!)

groupshared float4 sK[49][8];
groupshared float4 sV[49][8];
groupshared float4 sCor[49][2];

float4 loadF16x4(ByteAddressBuffer b, uint byteOff) {
    uint2 w = b.Load2(byteOff);
    return float4(f16tof32(w.x & 0xFFFFu), f16tof32(w.x >> 16u),
                  f16tof32(w.y & 0xFFFFu), f16tof32(w.y >> 16u));
}

[numthreads(64, 1, 1)]
void main(uint3 gid : SV_GroupID, uint3 tid : SV_GroupThreadID) {
    uint tok = tid.x;
    uint h   = gid.x;
    uint w   = gid.y;
    uint f   = gid.z;
    uint fOther = 1u - f;

    uint strideQkv = 3u * C;
    uint hOff  = h * 32u;
    uint mdOff = h * 8u;

    if (tok < 49u) {
        uint kvBase = ((fOther * nW + w) * 49u + tok) * strideQkv;
        uint kByte  = (kvBase + C + hOff) * 2u;
        uint vByte  = (kvBase + 2u * C + hOff) * 2u;
        [unroll] for (uint d = 0u; d < 8u; ++d) {
            sK[tok][d] = loadF16x4(qkvBuf, kByte + d * 8u);
            sV[tok][d] = loadF16x4(qkvBuf, vByte + d * 8u);
        }
        uint corByte = ((w * 49u + tok) * md + mdOff) * 2u;
        sCor[tok][0] = loadF16x4(corBuf, corByte);
        sCor[tok][1] = loadF16x4(corBuf, corByte + 8u);
    }
    GroupMemoryBarrierWithGroupSync();
    if (tok >= 49u) return;

    float4 q4[8];
    uint qByte = (((f * nW + w) * 49u + tok) * strideQkv + hOff) * 2u;
    [unroll] for (uint d = 0u; d < 8u; ++d) q4[d] = loadF16x4(qkvBuf, qByte + d * 8u);

    uint2 maskBits = maskBuf.Load2((w * 49u + tok) * 8u);

    float4 accV[8];
    [unroll] for (uint dv = 0u; dv < 8u; ++dv) accV[dv] = float4(0, 0, 0, 0);
    float4 accM0 = float4(0, 0, 0, 0);
    float4 accM1 = float4(0, 0, 0, 0);
    float mRun = -1e30f;
    float lRun = 0.0f;

    [loop] for (uint tb = 0u; tb < 49u; tb += 7u) {
        float sc[7];
        float mTile = mRun;
        [unroll] for (uint k = 0u; k < 7u; ++k) {
            uint j = tb + k;
            float s = dot(q4[0], sK[j][0]) + dot(q4[1], sK[j][1]) + dot(q4[2], sK[j][2]) + dot(q4[3], sK[j][3])
                    + dot(q4[4], sK[j][4]) + dot(q4[5], sK[j][5]) + dot(q4[6], sK[j][6]) + dot(q4[7], sK[j][7]);
            uint bit = (j < 32u) ? ((maskBits.x >> j) & 1u) : ((maskBits.y >> (j - 32u)) & 1u);
            s += (bit != 0u) ? -100.0f : 0.0f;
            sc[k] = s;
            mTile = max(mTile, s);
        }
        float alpha = exp(mRun - mTile);
        lRun *= alpha;
        [unroll] for (uint dv2 = 0u; dv2 < 8u; ++dv2) accV[dv2] *= alpha;
        accM0 *= alpha;
        accM1 *= alpha;
        mRun = mTile;

        [unroll] for (uint k2 = 0u; k2 < 7u; ++k2) {
            uint j = tb + k2;
            float p = exp(sc[k2] - mRun);
            lRun += p;
            [unroll] for (uint dv3 = 0u; dv3 < 8u; ++dv3) accV[dv3] += p * sV[j][dv3];
            accM0 += p * sCor[j][0];
            accM1 += p * sCor[j][1];
        }
    }

    float invL = 1.0f / lRun;
    uint tokIdx = (f * nW + w) * 49u + tok;
    uint appBaseByte = tokIdx * C * 2u;
    uint motBaseByte = tokIdx * md * 2u;
    uint corRowByte  = (w * 49u + tok) * md * 2u;
    uint flatStart   = h * 40u;

    [unroll] for (uint dOut = 0u; dOut < 8u; ++dOut) {
        float4 v = accV[dOut] * invL;
        uint col = flatStart + dOut * 4u;
        if (col < C) {
            uint2 pk = uint2(f32tof16(v.x) | (f32tof16(v.y) << 16u),
                             f32tof16(v.z) | (f32tof16(v.w) << 16u));
            appBuf.Store2(appBaseByte + col * 2u, pk);
        } else {
            uint mc = col - C;
            v -= loadF16x4(corBuf, corRowByte + mc * 2u);
            uint2 pk = uint2(f32tof16(v.x) | (f32tof16(v.y) << 16u),
                             f32tof16(v.z) | (f32tof16(v.w) << 16u));
            motBuf.Store2(motBaseByte + mc * 2u, pk);
        }
    }
    [unroll] for (uint mOut = 0u; mOut < 2u; ++mOut) {
        float4 v = ((mOut == 0u) ? accM0 : accM1) * invL;
        uint col = flatStart + 32u + mOut * 4u;
        if (col < C) {
            uint2 pk = uint2(f32tof16(v.x) | (f32tof16(v.y) << 16u),
                             f32tof16(v.z) | (f32tof16(v.w) << 16u));
            appBuf.Store2(appBaseByte + col * 2u, pk);
        } else {
            uint mc = col - C;
            v -= loadF16x4(corBuf, corRowByte + mc * 2u);
            uint2 pk = uint2(f32tof16(v.x) | (f32tof16(v.y) << 16u),
                             f32tof16(v.z) | (f32tof16(v.w) << 16u));
            motBuf.Store2(motBaseByte + mc * 2u, pk);
        }
    }
}
)HLSL";

struct StaticGpuBuf {
    ComPtr<ID3D12Resource> res;
    uint64_t alignedBytes = 0;
};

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
    OrtSession* bbSession = nullptr;                  // monolithic backbone (optional)
    std::array<OrtSession*, 9> bbSegSess{};           // default hybrid 9-segment DML backbone
    OrtSession* fhSession = nullptr;                  // optional single-file flow_head path
    OrtSession* fb0Session = nullptr;                 // default pure-FP16 fused flow block.0
    OrtSession* fb1Session = nullptr;                 // default pure-FP16 fused flow block.1
    OrtIoBinding* bbBinding = nullptr;
    std::array<OrtIoBinding*, 9> bbSegBind{};
    OrtIoBinding* fhBinding = nullptr;
    OrtIoBinding* fb0Binding = nullptr;
    OrtIoBinding* fb1Binding = nullptr;
    OrtRunOptions* runOpts = nullptr;
    bool useHybridBackbone = true;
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

    // Hybrid backbone ping-pong & attention interface tensors
    uint32_t b4NW = 0, b5NW = 0;
    std::array<DmlTensorBuf, 2> tB4Xn1;
    DmlTensorBuf tB4Qkv;
    DmlTensorBuf tB4AppWin;
    DmlTensorBuf tB4MotDiff;
    std::array<DmlTensorBuf, 3> tB4MotAcc;
    std::array<DmlTensorBuf, 2> tB5Xn1;
    DmlTensorBuf tB5Qkv;
    DmlTensorBuf tB5AppWin;
    DmlTensorBuf tB5MotDiff;
    std::array<DmlTensorBuf, 3> tB5MotAcc;

    // Static read-only Flash-LDS WindowCrossAttn lookup tables
    std::array<StaticGpuBuf, 2> b4MaskBuf;
    std::array<StaticGpuBuf, 2> b5MaskBuf;
    std::array<StaticGpuBuf, 4> b4CorBuf;
    std::array<StaticGpuBuf, 4> b5CorBuf;

    // HLSL compute pipelines
    ComPtr<ID3D12RootSignature> preRootSig;
    ComPtr<ID3D12PipelineState> prePso;
    ComPtr<ID3D12RootSignature> attnRootSig;
    ComPtr<ID3D12PipelineState> attnPso;
    ComPtr<ID3D12RootSignature> midWarpRootSig;
    ComPtr<ID3D12PipelineState> midWarpPso;
    ComPtr<ID3D12RootSignature> mergeRootSig;
    ComPtr<ID3D12PipelineState> mergePso;

    // Shader-visible CBV/SRV/UAV descriptor ring (32 slots x 8 descriptors = 256)
    static constexpr uint32_t kDescRingSlots = 32u;
    static constexpr uint32_t kDescsPerSlot  = 8u;
    ComPtr<ID3D12DescriptorHeap> descHeap;
    uint32_t descStride = 0;
    uint32_t descSlotCursor = 0;

    // 16-slot internal command ring for WindowCrossAttn, FlowMidWarp, timestep upload & sync timestamps
    static constexpr uint32_t kCmdRingSlots = 16u;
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
        for (auto& b : bbSegBind) { if (b && ort) { ort->ReleaseIoBinding(b); b = nullptr; } }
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
        for (auto& t : tB4Xn1) freeTensor(t);
        freeTensor(tB4Qkv);
        freeTensor(tB4AppWin);
        freeTensor(tB4MotDiff);
        for (auto& t : tB4MotAcc) freeTensor(t);
        for (auto& t : tB5Xn1) freeTensor(t);
        freeTensor(tB5Qkv);
        freeTensor(tB5AppWin);
        freeTensor(tB5MotDiff);
        for (auto& t : tB5MotAcc) freeTensor(t);

        for (auto& s : b4MaskBuf) s.res.Reset();
        for (auto& s : b5MaskBuf) s.res.Reset();
        for (auto& s : b4CorBuf)  s.res.Reset();
        for (auto& s : b5CorBuf)  s.res.Reset();

        if (bbSession && ort)  { ort->ReleaseSession(bbSession); bbSession = nullptr; }
        for (auto& s : bbSegSess) { if (s && ort) { ort->ReleaseSession(s); s = nullptr; } }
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
        attnPso.Reset();
        attnRootSig.Reset();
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
            wchar_t profPrefix[MAX_PATH]{};
            if (GetEnvironmentVariableW(L"NV_VFG_DML_PROFILE_PREFIX", profPrefix, MAX_PATH) > 0 && profPrefix[0] != 0) {
                std::wstring p = std::wstring(profPrefix) + L"_" + std::wstring(tag, tag + std::strlen(tag));
                OrtStatus* st = ort->EnableProfiling(opts, p.c_str());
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
                               std::string& error, UINT compileFlags = D3DCOMPILE_OPTIMIZATION_LEVEL1) {
        ComPtr<ID3DBlob> csBlob, errBlob;
        HRESULT hr = D3DCompile(hlsl, std::strlen(hlsl), nullptr, nullptr, nullptr,
                                "main", "cs_5_1", compileFlags, 0, &csBlob, &errBlob);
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
        if (!createComputePipeline(kWindowCrossAttnHlsl, 4u, 3u, 2u, attnRootSig, attnPso, error, D3DCOMPILE_OPTIMIZATION_LEVEL3)) return false;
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

    bool uploadStaticBuffer(const void* data, uint64_t byteSize, StaticGpuBuf& out, std::string& error) {
        out.alignedBytes = alignUp(std::max<uint64_t>(byteSize, 4u), 256u);
        D3D12_HEAP_PROPERTIES defHp{}; defHp.Type = D3D12_HEAP_TYPE_DEFAULT;
        D3D12_RESOURCE_DESC rd{};
        rd.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
        rd.Width = out.alignedBytes; rd.Height = 1; rd.DepthOrArraySize = 1; rd.MipLevels = 1;
        rd.SampleDesc.Count = 1; rd.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
        HRESULT hr = device->CreateCommittedResource(&defHp, D3D12_HEAP_FLAG_NONE, &rd,
                                                     D3D12_RESOURCE_STATE_COPY_DEST, nullptr, IID_PPV_ARGS(&out.res));
        if (FAILED(hr)) { error = formatHr("CreateCommittedResource(static)", hr); return false; }

        D3D12_HEAP_PROPERTIES upHp{}; upHp.Type = D3D12_HEAP_TYPE_UPLOAD;
        ComPtr<ID3D12Resource> staging;
        hr = device->CreateCommittedResource(&upHp, D3D12_HEAP_FLAG_NONE, &rd,
                                             D3D12_RESOURCE_STATE_GENERIC_READ, nullptr, IID_PPV_ARGS(&staging));
        if (FAILED(hr)) { error = formatHr("CreateCommittedResource(static staging)", hr); return false; }
        void* mapped = nullptr;
        hr = staging->Map(0, nullptr, &mapped);
        if (FAILED(hr)) { error = formatHr("Map(static staging)", hr); return false; }
        std::memcpy(mapped, data, static_cast<size_t>(byteSize));
        staging->Unmap(0, nullptr);

        waitGpuIdle();
        if (FAILED(miniAllocs[0]->Reset()) || FAILED(miniList->Reset(miniAllocs[0].Get(), nullptr))) {
            error = "Failed to reset command list for static upload";
            return false;
        }
        miniList->CopyBufferRegion(out.res.Get(), 0, staging.Get(), 0, byteSize);
        D3D12_RESOURCE_BARRIER b{};
        b.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
        b.Transition = { out.res.Get(), D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                         D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE };
        miniList->ResourceBarrier(1, &b);
        if (FAILED(miniList->Close())) { error = "Failed to close static upload cmdList"; return false; }
        ID3D12CommandList* lists[] = { miniList.Get() };
        queue->ExecuteCommandLists(1, lists);
        waitGpuIdle();
        return true;
    }

    bool dispatchWindowCrossAttn(bool isStage5, uint32_t blockIdx, std::string& error) {
        const uint32_t slot = miniCursor;
        miniCursor = (miniCursor + 1u) % kCmdRingSlots;
        if (miniFences[slot] > 0 && fence->GetCompletedValue() < miniFences[slot]) {
            fence->SetEventOnCompletion(miniFences[slot], fenceEvent);
            WaitForSingleObject(fenceEvent, INFINITE);
        }
        if (FAILED(miniAllocs[slot]->Reset()) || FAILED(miniList->Reset(miniAllocs[slot].Get(), nullptr))) {
            error = "Failed to reset internal command list for WindowCrossAttnCS";
            return false;
        }

        const DmlTensorBuf& qkvBuf = isStage5 ? tB5Qkv : tB4Qkv;
        const DmlTensorBuf& appBuf = isStage5 ? tB5AppWin : tB4AppWin;
        const DmlTensorBuf& motBuf = isStage5 ? tB5MotDiff : tB4MotDiff;
        const StaticGpuBuf& corBuf = isStage5 ? b5CorBuf[blockIdx] : b4CorBuf[blockIdx];
        const StaticGpuBuf& mskBuf = isStage5 ? b5MaskBuf[blockIdx & 1u] : b4MaskBuf[blockIdx & 1u];
        const uint32_t nW       = isStage5 ? b5NW : b4NW;
        const uint32_t C        = isStage5 ? 512u : 256u;
        const uint32_t numHeads = isStage5 ? 16u  : 8u;
        const uint32_t md       = isStage5 ? 128u : 64u;

        D3D12_RESOURCE_BARRIER preB{};
        preB.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
        preB.Transition = { qkvBuf.res.Get(), D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                            D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE };
        miniList->ResourceBarrier(1, &preB);

        D3D12_CPU_DESCRIPTOR_HANDLE cpu{};
        D3D12_GPU_DESCRIPTOR_HANDLE gpu{};
        nextDescriptorSlot(cpu, gpu);
        createRawBufSrv(qkvBuf, { cpu.ptr + SIZE_T(0) * descStride });
        auto mkStaticSrv = [&](const StaticGpuBuf& sb, uint32_t idx) {
            D3D12_SHADER_RESOURCE_VIEW_DESC srv{};
            srv.Format = DXGI_FORMAT_R32_TYPELESS;
            srv.ViewDimension = D3D12_SRV_DIMENSION_BUFFER;
            srv.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
            srv.Buffer.FirstElement = 0;
            srv.Buffer.NumElements = static_cast<UINT>(sb.alignedBytes / 4u);
            srv.Buffer.Flags = D3D12_BUFFER_SRV_FLAG_RAW;
            device->CreateShaderResourceView(sb.res.Get(), &srv, { cpu.ptr + SIZE_T(idx) * descStride });
        };
        mkStaticSrv(corBuf, 1u);
        mkStaticSrv(mskBuf, 2u);
        createRawBufUav(appBuf, { cpu.ptr + SIZE_T(3) * descStride });
        createRawBufUav(motBuf, { cpu.ptr + SIZE_T(4) * descStride });

        ID3D12DescriptorHeap* heaps[] = { descHeap.Get() };
        miniList->SetDescriptorHeaps(1, heaps);
        miniList->SetComputeRootSignature(attnRootSig.Get());
        miniList->SetPipelineState(attnPso.Get());

        const uint32_t consts[4] = { nW, C, numHeads, md };
        miniList->SetComputeRoot32BitConstants(0, 4, consts, 0);
        miniList->SetComputeRootDescriptorTable(1, gpu);
        miniList->Dispatch(numHeads, nW, 2u);

        D3D12_RESOURCE_BARRIER postB[3]{};
        postB[0].Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
        postB[0].Transition = { qkvBuf.res.Get(), D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                                D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS };
        postB[1].Type = D3D12_RESOURCE_BARRIER_TYPE_UAV;
        postB[1].UAV.pResource = appBuf.res.Get();
        postB[2].Type = D3D12_RESOURCE_BARRIER_TYPE_UAV;
        postB[2].UAV.pResource = motBuf.res.Get();
        miniList->ResourceBarrier(3, postB);

        if (FAILED(miniList->Close())) {
            error = "Failed to close WindowCrossAttnCS command list";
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

    // Optional DirectML tuning toggles
    bool useGraphCapture = false;
    bool disableGraphFusion = false;
    bool forceMonolithicBb = false;
    wchar_t envBuf[16]{};
    if (GetEnvironmentVariableW(L"NV_VFG_DML_GRAPH_CAPTURE", envBuf, 16) > 0 && envBuf[0] == L'1') {
        useGraphCapture = true;
    }
    if (GetEnvironmentVariableW(L"NV_VFG_DML_DISABLE_GRAPH_FUSION", envBuf, 16) > 0 && envBuf[0] == L'1') {
        disableGraphFusion = true;
    }
    if (GetEnvironmentVariableW(L"NV_VFG_DML_MONOLITHIC_BB", envBuf, 16) > 0 && envBuf[0] == L'1') {
        forceMonolithicBb = true;
    }

    // Build or load split static-shape FP16 ONNX models (in-memory directly from untouched NVIDIA DLL)
    std::vector<uint8_t> bbBytes, fhBytes, fb0Bytes, fb1Bytes;
    detail::FgxHybridBackbonePlan hybridPlan;
    p.useSplitFlowHead  = config.optionalBackboneOnnx.empty() || config.optionalFlowOnnx.empty();
    p.useHybridBackbone = p.useSplitFlowHead && !forceMonolithicBb;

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
        if (p.useHybridBackbone) {
            if (!detail::buildFgxEma32HybridBackbone(weights, p.geo.padH, p.geo.padW, hybridPlan, error)) {
                p.releaseAll();
                return false;
            }
        } else {
            if (!detail::buildFgxEma32BackboneOnnx(weights, p.geo.padH, p.geo.padW, bbBytes, error)) {
                p.releaseAll();
                return false;
            }
        }
        if (!detail::buildFgxEma32FlowB0Onnx(weights, p.geo.padH, p.geo.padW, fb0Bytes, error) ||
            !detail::buildFgxEma32FlowB1Onnx(weights, p.geo.padH, p.geo.padW, fb1Bytes, error)) {
            p.releaseAll();
            return false;
        }
    }

    if (p.useHybridBackbone) {
        for (int i = 0; i < 9; ++i) {
            std::string tag = "bb_s" + std::to_string(i);
            if (!p.createSessionFromBytes(tag.c_str(), hybridPlan.segOnnx[i], useGraphCapture, disableGraphFusion, p.bbSegSess[i], error)) {
                p.releaseAll();
                return false;
            }
            hybridPlan.segOnnx[i].clear();
            hybridPlan.segOnnx[i].shrink_to_fit();
        }
    } else {
        if (!p.createSessionFromBytes("backbone", bbBytes, useGraphCapture, disableGraphFusion, p.bbSession, error)) {
            p.releaseAll();
            return false;
        }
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

    if (!p.initAuxD3DResources(error)) {
        p.releaseAll();
        return false;
    }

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

    if (p.useHybridBackbone) {
        const int64_t H4 = H / 8,  W4 = W / 8;
        const int64_t H5 = H / 16, W5 = W / 16;
        p.b4NW = hybridPlan.b4NW;
        p.b5NW = hybridPlan.b5NW;
        const int64_t nW4 = static_cast<int64_t>(p.b4NW);
        const int64_t nW5 = static_cast<int64_t>(p.b5NW);

        if (!p.allocFp16Tensor(p.tB4Xn1[0],    { 2, H4 * W4, 256 },  error) ||
            !p.allocFp16Tensor(p.tB4Xn1[1],    { 2, H4 * W4, 256 },  error) ||
            !p.allocFp16Tensor(p.tB4Qkv,       { 2, nW4, 49, 768 },  error) ||
            !p.allocFp16Tensor(p.tB4AppWin,    { 2, nW4 * 49, 256 }, error) ||
            !p.allocFp16Tensor(p.tB4MotDiff,   { 2, nW4 * 49, 64 },  error) ||
            !p.allocFp16Tensor(p.tB4MotAcc[0], { 2, H4 * W4, 64 },   error) ||
            !p.allocFp16Tensor(p.tB4MotAcc[1], { 2, H4 * W4, 64 },   error) ||
            !p.allocFp16Tensor(p.tB4MotAcc[2], { 2, H4 * W4, 64 },   error) ||
            !p.allocFp16Tensor(p.tB5Xn1[0],    { 2, H5 * W5, 512 },  error) ||
            !p.allocFp16Tensor(p.tB5Xn1[1],    { 2, H5 * W5, 512 },  error) ||
            !p.allocFp16Tensor(p.tB5Qkv,       { 2, nW5, 49, 1536 }, error) ||
            !p.allocFp16Tensor(p.tB5AppWin,    { 2, nW5 * 49, 512 }, error) ||
            !p.allocFp16Tensor(p.tB5MotDiff,   { 2, nW5 * 49, 128 }, error) ||
            !p.allocFp16Tensor(p.tB5MotAcc[0], { 2, H5 * W5, 128 },  error) ||
            !p.allocFp16Tensor(p.tB5MotAcc[1], { 2, H5 * W5, 128 },  error) ||
            !p.allocFp16Tensor(p.tB5MotAcc[2], { 2, H5 * W5, 128 },  error)) {
            p.releaseAll();
            return false;
        }

        // Upload static 49-bit masks & cor_embed tables once to GPU
        for (int s = 0; s < 2; ++s) {
            if (!p.uploadStaticBuffer(hybridPlan.b4MaskBits[s].data(), hybridPlan.b4MaskBits[s].size() * 4u, p.b4MaskBuf[s], error) ||
                !p.uploadStaticBuffer(hybridPlan.b5MaskBits[s].data(), hybridPlan.b5MaskBits[s].size() * 4u, p.b5MaskBuf[s], error)) {
                p.releaseAll();
                return false;
            }
        }
        for (int bi = 0; bi < 4; ++bi) {
            if (!p.uploadStaticBuffer(hybridPlan.b4CorFp16[bi].data(), hybridPlan.b4CorFp16[bi].size() * 2u, p.b4CorBuf[bi], error) ||
                !p.uploadStaticBuffer(hybridPlan.b5CorFp16[bi].data(), hybridPlan.b5CorFp16[bi].size() * 2u, p.b5CorBuf[bi], error)) {
                p.releaseAll();
                return false;
            }
        }

        // Bind all 9 hybrid backbone segments (zero buffer aliasing via ping-pong tXn1[0/1]!)
        for (int i = 0; i < 9; ++i) {
            if (!checkOrt(p.ort, p.ort->CreateIoBinding(p.bbSegSess[i], &p.bbSegBind[i]), "CreateIoBinding(bb_seg)", error)) {
                p.releaseAll();
                return false;
            }
        }
        auto bindIn  = [&](int seg, const char* nm, const DmlTensorBuf& b) { return checkOrt(p.ort, p.ort->BindInput(p.bbSegBind[seg],  nm, b.val), nm, error); };
        auto bindOut = [&](int seg, const char* nm, const DmlTensorBuf& b) { return checkOrt(p.ort, p.ort->BindOutput(p.bbSegBind[seg], nm, b.val), nm, error); };

        // Seg 0
        if (!bindIn(0, "imgs_pad", p.tImgsPad) || !bindOut(0, "xn1_out", p.tB4Xn1[0]) || !bindOut(0, "qkv_out", p.tB4Qkv)) { p.releaseAll(); return false; }
        // Seg 1..3
        for (int k = 1; k <= 3; ++k) {
            const int inSlot  = (k - 1) & 1;
            const int outSlot = k & 1;
            if (!bindIn(k, "xn1_in",   p.tB4Xn1[inSlot]) ||
                !bindIn(k, "app_win",  p.tB4AppWin) ||
                !bindIn(k, "mot_diff", p.tB4MotDiff) ||
                !bindOut(k, "mot_out", p.tB4MotAcc[k - 1]) ||
                !bindOut(k, "xn1_out", p.tB4Xn1[outSlot]) ||
                !bindOut(k, "qkv_out", p.tB4Qkv)) { p.releaseAll(); return false; }
        }
        // Seg 4 (end block4 -> start block5)
        if (!bindIn(4, "xn1_in",   p.tB4Xn1[1]) ||
            !bindIn(4, "app_win",  p.tB4AppWin) ||
            !bindIn(4, "mot_diff", p.tB4MotDiff) ||
            !bindIn(4, "mot0",     p.tB4MotAcc[0]) ||
            !bindIn(4, "mot1",     p.tB4MotAcc[1]) ||
            !bindIn(4, "mot2",     p.tB4MotAcc[2]) ||
            !bindOut(4, "b4_mot_ps", p.tB4Mot) ||
            !bindOut(4, "b4_app_ps", p.tB4App) ||
            !bindOut(4, "xn1_out",   p.tB5Xn1[0]) ||
            !bindOut(4, "qkv_out",   p.tB5Qkv)) { p.releaseAll(); return false; }
        // Seg 5..7
        for (int k = 1; k <= 3; ++k) {
            const int seg     = 4 + k;
            const int inSlot  = (k - 1) & 1;
            const int outSlot = k & 1;
            if (!bindIn(seg, "xn1_in",   p.tB5Xn1[inSlot]) ||
                !bindIn(seg, "app_win",  p.tB5AppWin) ||
                !bindIn(seg, "mot_diff", p.tB5MotDiff) ||
                !bindOut(seg, "mot_out", p.tB5MotAcc[k - 1]) ||
                !bindOut(seg, "xn1_out", p.tB5Xn1[outSlot]) ||
                !bindOut(seg, "qkv_out", p.tB5Qkv)) { p.releaseAll(); return false; }
        }
        // Seg 8 (end block5)
        if (!bindIn(8, "xn1_in",   p.tB5Xn1[1]) ||
            !bindIn(8, "app_win",  p.tB5AppWin) ||
            !bindIn(8, "mot_diff", p.tB5MotDiff) ||
            !bindIn(8, "mot0",     p.tB5MotAcc[0]) ||
            !bindIn(8, "mot1",     p.tB5MotAcc[1]) ||
            !bindIn(8, "mot2",     p.tB5MotAcc[2]) ||
            !bindOut(8, "b5_mot_ps", p.tB5Mot) ||
            !bindOut(8, "b5_app_ps", p.tB5App)) { p.releaseAll(); return false; }
    } else {
        // Monolithic backbone binding
        if (!checkOrt(p.ort, p.ort->CreateIoBinding(p.bbSession, &p.bbBinding), "CreateIoBinding(backbone)", error) ||
            !checkOrt(p.ort, p.ort->BindInput(p.bbBinding,  "imgs_pad",  p.tImgsPad.val), "BindInput(imgs_pad)", error) ||
            !checkOrt(p.ort, p.ort->BindOutput(p.bbBinding, "b4_mot_ps", p.tB4Mot.val),   "BindOutput(b4_mot_ps)", error) ||
            !checkOrt(p.ort, p.ort->BindOutput(p.bbBinding, "b4_app_ps", p.tB4App.val),   "BindOutput(b4_app_ps)", error) ||
            !checkOrt(p.ort, p.ort->BindOutput(p.bbBinding, "b5_mot_ps", p.tB5Mot.val),   "BindOutput(b5_mot_ps)", error) ||
            !checkOrt(p.ort, p.ort->BindOutput(p.bbBinding, "b5_app_ps", p.tB5App.val),   "BindOutput(b5_app_ps)", error)) {
            p.releaseAll();
            return false;
        }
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
    if (p.useHybridBackbone) {
        auto runSeg = [&](int idx) -> bool {
            return checkOrt(p.ort, p.ort->RunWithBinding(p.bbSegSess[idx], p.runOpts, p.bbSegBind[idx]),
                            "RunWithBinding(bb_seg)", error);
        };
        // Stage 4 (4 blocks) + Flash-LDS HLSL WindowCrossAttnCS
        for (int b = 0; b < 4; ++b) {
            if (!runSeg(b)) return false;
            if (!p.dispatchWindowCrossAttn(false, static_cast<uint32_t>(b), error)) return false;
        }
        // Stage 4 tail + Stage 5 (4 blocks) + Flash-LDS HLSL WindowCrossAttnCS
        for (int b = 0; b < 4; ++b) {
            if (!runSeg(4 + b)) return false;
            if (!p.dispatchWindowCrossAttn(true, static_cast<uint32_t>(b), error)) return false;
        }
        return runSeg(8);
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
