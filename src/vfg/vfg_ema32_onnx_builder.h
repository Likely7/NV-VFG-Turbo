#pragma once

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

} // namespace nv_turbo::detail
