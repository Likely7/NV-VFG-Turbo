#pragma once

#include <array>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace nv_turbo::detail {

struct FgxTensor {
    std::vector<int64_t> dims;
    std::vector<uint16_t> fp16; // IEEE-754 half precision
};

struct FgxFlowGeometry {
    uint32_t srcW = 0, srcH = 0;
    uint32_t flowW = 0, flowH = 0;
    uint32_t padW = 0, padH = 0;
    uint32_t padL = 0, padR = 0, padT = 0, padB = 0;
};

FgxFlowGeometry computeFgxFlowGeometry(uint32_t srcW, uint32_t srcH, uint32_t targetShort);

// Reads the unencrypted FGXEMA32 FP16 weight table directly from an untouched NVIDIA
// nvVFXVideoFrameGeneration.dll (or standalone FGXEMA32 container), skipping pre-packed
// CUTLASS duplicates (.__fgx_*) and unused unet.* tensors.
bool loadFgxEma32Weights(const std::wstring& dllOrContainerPath,
                         std::unordered_map<std::string, FgxTensor>& outWeights,
                         std::string& error);

// Serializes the split static-shape FP16 ONNX models directly into memory buffers
// (zero protobuf library, zero Python, zero disk writes).
bool buildFgxEma32BackboneOnnx(const std::unordered_map<std::string, FgxTensor>& weights,
                               uint32_t padH, uint32_t padW,
                               std::vector<uint8_t>& outBytes,
                               std::string& error);

bool buildFgxEma32FlowHeadOnnx(const std::unordered_map<std::string, FgxTensor>& weights,
                               uint32_t padH, uint32_t padW,
                               std::vector<uint8_t>& outBytes,
                               std::string& error);

// Pure-FP16 split flow head (no GridSample / no FP32 Cast) for 100% fused DirectML execution
// across all GPU vendors (AMD, NVIDIA, Intel), paired with HLSL FlowMidWarpCS in between.
bool buildFgxEma32FlowB0Onnx(const std::unordered_map<std::string, FgxTensor>& weights,
                             uint32_t padH, uint32_t padW,
                             std::vector<uint8_t>& outBytes,
                             std::string& error);

bool buildFgxEma32FlowB1Onnx(const std::unordered_map<std::string, FgxTensor>& weights,
                             uint32_t padH, uint32_t padW,
                             std::vector<uint8_t>& outBytes,
                             std::string& error);

// Hybrid backbone split into 9 pure-FP16 DirectML segments separated at the 8 7x7 window
// cross-attentions (executed by Flash-LDS HLSL WindowCrossAttnCS — 3x faster on NVIDIA,
// 6.8x faster on AMD, and immune to Windows 2s TDR on low-CU iGPUs).
struct FgxHybridBackbonePlan {
    std::array<std::vector<uint8_t>, 9> segOnnx;
    uint32_t b4NW = 0, b5NW = 0;
    std::array<std::vector<uint32_t>, 2> b4MaskBits; // [0]=shift0, [1]=shift3; nW * 49 * 2 uint32
    std::array<std::vector<uint32_t>, 2> b5MaskBits;
    std::array<std::vector<uint16_t>, 4> b4CorFp16;  // [bi=0..3]; nW * 49 * 64 FP16
    std::array<std::vector<uint16_t>, 4> b5CorFp16;  // [bi=0..3]; nW * 49 * 128 FP16
};

bool buildFgxEma32HybridBackbone(const std::unordered_map<std::string, FgxTensor>& weights,
                                 uint32_t padH, uint32_t padW,
                                 FgxHybridBackbonePlan& outPlan,
                                 std::string& error);

} // namespace nv_turbo::detail
