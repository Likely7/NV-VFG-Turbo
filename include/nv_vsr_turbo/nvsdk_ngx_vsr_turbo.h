#pragma once

// ============================================================================
// NV-VSR-Turbo : Native D3D12 NGX RTX Video Super Resolution 1.8.3.0 SDK
//
// 100% ZERO BINARY PATCHES -- loads untouched NVIDIA-signed `nvngx_vsr.dll 1.8.3.0`
// via NVIDIA's official NGX Core (`_nvngx.dll`) with zero CUDA interop copies!
//
// Exposes ALL hidden/full controls built into `nvngx_vsr.dll 1.8.3.0`:
//   1. All 5 native model families:
//        - Standard     (1..4)  : Compressed video upscale (Turing+ RTX 20/30/40/50)
//        - Denoise      (8..11) : Hidden AI video denoise  (Turing+ RTX 20/30/40/50)
//        - Deblur       (12..15): 1:1 AI deblur / 4K->4K   (Turing+ RTX 20/30/40/50)
//        - HighBitrate  (16..19): Clean detail upscale     (Turing+ RTX 20/30/40/50)
//        - Streaming    (20..23): Sharp / deblock upscale  (Ampere+ RTX 30/40/50)
//   2. Live per-frame `VSR.ModelStrength` [0.0f .. 1.0f]
//   3. Native 10-bit PQ HDR10 (`DXGI_FORMAT_R10G10B10A2_UNORM`) + RGBA8 + BGRA8
//   4. Arbitrary `Rect` / `OutRect` sub-region evaluation
//   5. Works either standalone (loads system `_nvngx.dll` with zero `nvsdk_ngx_s.lib`)
//      OR as drop-in constants alongside an existing NGX Core session!
// ============================================================================

#include <stdint.h>
#include <stddef.h>

#if defined(_WIN32)
  #if defined(NV_VSR_TURBO_BUILD_DLL)
    #define NVVSR_TURBO_API __declspec(dllexport)
  #elif defined(NV_VSR_TURBO_USE_DLL)
    #define NVVSR_TURBO_API __declspec(dllimport)
  #else
    #define NVVSR_TURBO_API
  #endif
  #define NVVSR_TURBO_CC __cdecl
#else
  #define NVVSR_TURBO_API
  #define NVVSR_TURBO_CC
#endif

struct ID3D12Device;
struct ID3D12GraphicsCommandList;
struct ID3D12Resource;

#ifdef __cplusplus
extern "C" {
#endif

// --- Drop-in NGX Parameter Names & Feature ID (for direct use with official nvsdk_ngx.h!) ---
#define NVSDK_NGX_VSR_TURBO_FEATURE_ID              16u  // NVSDK_NGX_Feature_Reserved16
#define NVSDK_NGX_VSR_TURBO_PARAM_INPUT1            "Input1"
#define NVSDK_NGX_VSR_TURBO_PARAM_OUTPUT            "Output"
#define NVSDK_NGX_VSR_TURBO_PARAM_RECT_X            "Rect.X"
#define NVSDK_NGX_VSR_TURBO_PARAM_RECT_Y            "Rect.Y"
#define NVSDK_NGX_VSR_TURBO_PARAM_RECT_W            "Rect.W"
#define NVSDK_NGX_VSR_TURBO_PARAM_RECT_H            "Rect.H"
#define NVSDK_NGX_VSR_TURBO_PARAM_OUTRECT_X         "OutRect.X"
#define NVSDK_NGX_VSR_TURBO_PARAM_OUTRECT_Y         "OutRect.Y"
#define NVSDK_NGX_VSR_TURBO_PARAM_OUTRECT_W         "OutRect.W"
#define NVSDK_NGX_VSR_TURBO_PARAM_OUTRECT_H         "OutRect.H"
#define NVSDK_NGX_VSR_TURBO_PARAM_QUALITY_LEVEL     "VSR.QualityLevel"
#define NVSDK_NGX_VSR_TURBO_PARAM_MODEL_STRENGTH    "VSR.ModelStrength"

// --- All 5 Native Model Families in nvngx_vsr.dll 1.8.3.0 ---
typedef enum NvVsr_QualityLevel {
    // Standard (compressed video upscale; works on v1.6.0.0 & v1.8.3.0, RTX 20+)
    NV_VSR_QUALITY_STANDARD_LOW         = 1,
    NV_VSR_QUALITY_STANDARD_MEDIUM      = 2,
    NV_VSR_QUALITY_STANDARD_HIGH        = 3,
    NV_VSR_QUALITY_STANDARD_ULTRA       = 4,

    // Hidden AI Denoise family (v1.8.3.0, RTX 20+)
    NV_VSR_QUALITY_DENOISE_LOW          = 8,
    NV_VSR_QUALITY_DENOISE_MEDIUM       = 9,
    NV_VSR_QUALITY_DENOISE_HIGH         = 10,
    NV_VSR_QUALITY_DENOISE_ULTRA        = 11,

    // 1:1 AI Deblur family (v1.8.3.0, RTX 20+; supports 1:1 same-resolution e.g. 4K -> 4K!)
    NV_VSR_QUALITY_DEBLUR_LOW           = 12,
    NV_VSR_QUALITY_DEBLUR_MEDIUM        = 13,
    NV_VSR_QUALITY_DEBLUR_HIGH          = 14,
    NV_VSR_QUALITY_DEBLUR_ULTRA         = 15,

    // High Bitrate family (v1.8.3.0, RTX 20+; preserves clean detail without heavy deblocking)
    NV_VSR_QUALITY_HIGH_BITRATE_LOW     = 16,
    NV_VSR_QUALITY_HIGH_BITRATE_MEDIUM  = 17,
    NV_VSR_QUALITY_HIGH_BITRATE_HIGH    = 18,
    NV_VSR_QUALITY_HIGH_BITRATE_ULTRA   = 19,

    // Streaming / Sharp family (v1.8.3.0, Ampere+ RTX 30/40/50; strongest sharpening & deblocking)
    NV_VSR_QUALITY_STREAMING_LOW        = 20,
    NV_VSR_QUALITY_STREAMING_MEDIUM     = 21,
    NV_VSR_QUALITY_STREAMING_HIGH       = 22,
    NV_VSR_QUALITY_STREAMING_ULTRA      = 23,
} NvVsr_QualityLevel;

typedef enum NvVsr_Status {
    NV_VSR_OK                       = 0,
    NV_VSR_ERR_INVALID_ARG          = -1,
    NV_VSR_ERR_NGX_CORE_NOT_FOUND   = -2,
    NV_VSR_ERR_INIT_FAILED          = -3,
    NV_VSR_ERR_CREATE_FAILED        = -4,
    NV_VSR_ERR_ALREADY_EXISTS       = -5,
    NV_VSR_ERR_EVAL_FAILED          = -6,
    NV_VSR_ERR_UNSUPPORTED_FORMAT   = -7,
    NV_VSR_ERR_UNSUPPORTED_QUALITY  = -8,
    NV_VSR_ERR_SEH_EXCEPTION        = -9,
} NvVsr_Status;

typedef struct NvVsr_SessionImpl* NvVsr_Session;
typedef struct NvVsr_FeatureImpl* NvVsr_Feature;

typedef struct NvVsr_Rect {
    uint32_t x;
    uint32_t y;
    uint32_t width;  // 0 = full texture width
    uint32_t height; // 0 = full texture height
} NvVsr_Rect;

typedef struct NvVsr_SessionDesc {
    uint32_t structSize;              // sizeof(NvVsr_SessionDesc)
    const wchar_t* vsr183Dir;         // priority dir containing untouched signed nvngx_vsr.dll 1.8.3.0
    const wchar_t* fallbackRuntimeDir;// optional secondary search path (e.g. older 1.6.0.0 dir)
    const wchar_t* appDataPath;       // writable dir for NGX cache/logs (nullptr = %TEMP%\nv_vsr_turbo)
    const char* projectId;            // optional GUID string (nullptr = built-in default GUID)
    const char* engineVersion;        // optional version string (nullptr = "1.0.0")
    uint32_t enableVerboseNgxLog;     // 0 or 1
} NvVsr_SessionDesc;

typedef struct NvVsr_FeatureDesc {
    uint32_t structSize;    // sizeof(NvVsr_FeatureDesc)
    uint32_t inputWidth;    // 0 = dynamic (sized per Evaluate)
    uint32_t inputHeight;
    uint32_t outputWidth;
    uint32_t outputHeight;
} NvVsr_FeatureDesc;

typedef struct NvVsr_EvalDesc {
    uint32_t structSize;            // sizeof(NvVsr_EvalDesc)
    struct ID3D12Resource* input;   // R8G8B8A8_UNORM, B8G8R8A8_UNORM, or R10G10B10A2_UNORM (PQ10)
    struct ID3D12Resource* output;  // same formats; MUST have D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS
    NvVsr_Rect inRect;              // all zeros = full input texture
    NvVsr_Rect outRect;             // all zeros = full output texture
    uint32_t qualityLevel;          // NvVsr_QualityLevel (1..4, 8..23)
    float modelStrength;            // [0.0f .. 1.0f], default 1.0f (live per-frame)
} NvVsr_EvalDesc;

typedef struct NvVsr_Caps {
    uint32_t structSize;            // sizeof(NvVsr_Caps)
    uint32_t ngxCoreFound;          // 1 if NVIDIA driver _nvngx.dll was located
    uint32_t vsrDllFound;           // 1 if nvngx_vsr.dll was located in search path
    uint32_t vsrDllSigned;          // 1 if nvngx_vsr.dll has valid Authenticode signature
    uint16_t dllVersionMajor;       // e.g. 1
    uint16_t dllVersionMinor;       // e.g. 8
    uint16_t dllVersionBuild;       // e.g. 3
    uint16_t dllVersionRevision;    // e.g. 0
    int32_t  cudaComputeMajor;      // e.g. 7 (Turing), 8 (Ampere/Ada), 12 (Blackwell)
    int32_t  cudaComputeMinor;
    uint32_t supportsStandard;      // 1..4
    uint32_t supportsDenoise;       // 8..11 (v1.8.3+, SM75+)
    uint32_t supportsDeblur;        // 12..15 (v1.8.3+, SM75+, 1:1 4K->4K supported)
    uint32_t supportsHighBitrate;   // 16..19 (v1.8.3+, SM75+)
    uint32_t supportsStreaming;     // 20..23 (v1.8.3+, SM80+ Ampere/Ada/Blackwell)
    uint32_t supportsPq10Hdr;       // R10G10B10A2_UNORM native PQ10 (v1.8.3+)
    uint32_t supportsModelStrength; // VSR.ModelStrength float [0..1] (v1.8.3+)
} NvVsr_Caps;

// Probe available nvngx_vsr.dll version, Authenticode signature, and GPU family support matrix.
NVVSR_TURBO_API NvVsr_Status NVVSR_TURBO_CC NvVsr_QueryCaps(const wchar_t* vsrSearchDir, NvVsr_Caps* outCaps);

// Standalone D3D12 NGX Core session (loads driver's _nvngx.dll automatically; zero nvsdk_ngx_s.lib required).
NVVSR_TURBO_API NvVsr_Status NVVSR_TURBO_CC NvVsr_CreateSessionD3D12(
    struct ID3D12Device* device,
    const NvVsr_SessionDesc* desc,
    NvVsr_Session* outSession);

NVVSR_TURBO_API void NVVSR_TURBO_CC NvVsr_DestroySession(NvVsr_Session session);

// Create / Evaluate / Release a native D3D12 VSR feature on the session.
NVVSR_TURBO_API NvVsr_Status NVVSR_TURBO_CC NvVsr_CreateFeature(
    NvVsr_Session session,
    struct ID3D12GraphicsCommandList* cmdList,
    const NvVsr_FeatureDesc* desc,
    NvVsr_Feature* outFeature);

NVVSR_TURBO_API NvVsr_Status NVVSR_TURBO_CC NvVsr_Evaluate(
    NvVsr_Feature feature,
    struct ID3D12GraphicsCommandList* cmdList,
    const NvVsr_EvalDesc* desc);

NVVSR_TURBO_API void NVVSR_TURBO_CC NvVsr_ReleaseFeature(NvVsr_Feature feature);

// Last detailed error string for the calling thread (UTF-8), plus last raw NGX status code.
NVVSR_TURBO_API const char* NVVSR_TURBO_CC NvVsr_GetLastError(void);
NVVSR_TURBO_API uint32_t    NVVSR_TURBO_CC NvVsr_GetLastNgxResult(void);

#ifdef __cplusplus
} // extern "C"
#endif
