#pragma once

// ============================================================================
// NV-VFG-Turbo : Drop-in Enhanced NVIDIA Video Frame Generation SDK
//
// 100% ABI-compatible with standard NVIDIA Video Effects (NvVFX_*) API while
// exposing hidden & extended controls without mutating a single byte of any
// NVIDIA-signed DLL on disk:
//   - Standard NvVFX_* API: NvVFX_CreateEffect / SetU32 / SetImage / Load / Run
//   - NVVFX_TURBO_FLOW_RESOLUTION:
//       * Mode=1 (Medium): 540 / 720 / 864 / 1080 (native FGX_LARGE_FLOW_RESOLUTION, 0 patches)
//       * Mode=2 (High)  : 540 / 480 / 448 / 416 / 384 (SHA-256 + opcode verified reversible runtime override; 540 = 0 writes)
//   - NVVFX_TURBO_AMPERE_COMPAT:
//       * Opt-in or auto RTX 30 series (SM86) support (reversible IAT + private fatbin copy)
//   - NVVFX_TURBO_SECONDARY_MODE & NVVFX_TURBO_USE_SECONDARY:
//       * Built-in mixed-quality dual-model support (e.g. High middle subframe + Medium side subframes)
//   - NVVFX_TURBO_GPU_PROFILE & NVVFX_TURBO_LAST_RUN_MS:
//       * Hardware CUDA Event GPU timing per NvVFX_Run call
//   - NvVFX_Turbo_QueryCaps():
//       * Probes GPU compute capability, Authenticode signature, SHA-256, and feature matrix
//
// Build modes:
//   1. Static shim library (`nv_vfg_turbo_static`):
//      Every NVIDIA DLL on disk (NVVideoEffects.dll, nvVFXVideoFrameGeneration.dll,
//      NVCVImage.dll) remains 100% untouched with original NVIDIA Authenticode signature.
//   2. Drop-in proxy DLL (`NVVideoEffects.dll` via `nv_vfg_turbo_proxy`):
//      Forwards transparently to untouched NVIDIA-signed `NVVideoEffects_nv.dll` +
//      untouched `nvVFXVideoFrameGeneration.dll` (usable from C/C++/C#/Python).
// ============================================================================

#include <stdint.h>
#include <stddef.h>

#if defined(_WIN32)
  #if defined(NV_VFG_TURBO_BUILD_PROXY_DLL)
    #define NVVFX_TURBO_API __declspec(dllexport)
  #elif defined(NV_VFG_TURBO_USE_PROXY_DLL)
    #define NVVFX_TURBO_API __declspec(dllimport)
  #else
    #define NVVFX_TURBO_API
  #endif
  #define NVVFX_TURBO_CC __cdecl
#else
  #define NVVFX_TURBO_API
  #define NVVFX_TURBO_CC
#endif

#ifdef __cplusplus
extern "C" {
#endif

// --- Standard NVIDIA Video Effects / NvCV types (zero external SDK headers required) ---
typedef int NvCV_Status;
typedef void* NvVFX_Handle;
typedef void* NvVFX_StateObjectHandle;
typedef void* NvVFX_CUstream; // binary-compatible with CUstream
typedef struct NvCVImage NvCVImage;

enum {
    NVCV_SUCCESS                    = 0,
    NVCV_ERR_GENERAL                = -1,
    NVCV_ERR_UNIMPLEMENTED          = -2,
    NVCV_ERR_MEMORY                 = -3,
    NVCV_ERR_EFFECT                 = -4,
    NVCV_ERR_SELECTOR               = -5,
    NVCV_ERR_BUFFER                 = -6,
    NVCV_ERR_PARAMETER              = -7,
    NVCV_ERR_MISMATCH               = -8,
    NVCV_ERR_PIXELFORMAT            = -9,
    NVCV_ERR_MODEL                  = -10,
    NVCV_ERR_LIBRARY                = -11,
    NVCV_ERR_INITIALIZATION         = -12,
    NVCV_ERR_FILE                   = -13,
    NVCV_ERR_FEATURENOTFOUND        = -14,
    NVCV_ERR_MISSINGINPUT           = -15,
    NVCV_ERR_RESOLUTION             = -16,
    NVCV_ERR_UNSUPPORTEDGPU         = -17,
    NVCV_ERR_WRONGGPU               = -18,
    NVCV_ERR_UNSUPPORTEDDRIVER      = -19,
    NVCV_ERR_MODELDEPENDENCIES      = -20,
    NVCV_ERR_PARSE                  = -21,
    NVCV_ERR_MODELSUBSTITUTION      = -22,
    NVCV_ERR_READ                   = -23,
    NVCV_ERR_WRITE                  = -24,
    NVCV_ERR_PARAMREADONLY          = -25,
    NVCV_ERR_TRT_ENQUEUE            = -26,
    NVCV_ERR_TRT_BINDINGS           = -27,
    NVCV_ERR_TRT_CONTEXT            = -28,
    NVCV_ERR_TRT_INFER              = -29,
    NVCV_ERR_TRT_ENGINE             = -30,
    NVCV_ERR_NPP                    = -31,
    NVCV_ERR_CONFIG                 = -32,
    NVCV_ERR_TOOSMALL               = -33,
    NVCV_ERR_TOOBIG                 = -34,
    NVCV_ERR_WRONGSIZE              = -35,
    NVCV_ERR_OBJECTNOTFOUND         = -36,
    NVCV_ERR_SINGULAR               = -37,
    NVCV_ERR_NOTHINGRENDERED        = -38,
    NVCV_ERR_CONVERGENCE            = -39,
    NVCV_ERR_CUDA                   = -100,
};

// --- Standard VFG Effect & Parameter Names (exact NVIDIA SDK strings) ---
#define NVVFX_FX_VIDEO_FRAME_GENERATION             "VideoFrameGeneration"
#define NVVFX_CUDA_STREAM                           "CudaStream"
#define NVVFX_INPUT_WIDTH                           "InputWidth"
#define NVVFX_INPUT_HEIGHT                          "InputHeight"
#define NVVFX_MODE                                  "Mode"
#define NVVFX_SRC_IMAGE_0                           "SrcImage0"
#define NVVFX_SRC_IMAGE_1                           "SrcImage1"
#define NVVFX_DST_IMAGE_0                           "DstImage0"
#define NVVFX_FRAME_MULTIPLIER                      "FrameMultiplier"
#define NVVFX_FRAME_INDEX                           "FrameIndex"
#define NVVFX_SHOT_CHANGE                           "ShotChange"
#define NVVFX_AUTO_SHOT_CHANGE_DETECTION_ENABLED    "AutomaticShotChangeDetectionEnabled"

// Standard VFG quality modes for NVVFX_MODE
#define NVVFX_VFG_MODE_LOW                          0u
#define NVVFX_VFG_MODE_MEDIUM                       1u
#define NVVFX_VFG_MODE_HIGH                         2u

// Verified packed NvCVImage parameters for 10-bit PQ HDR10 (DXGI_FORMAT_R10G10B10A2_UNORM)
#define NVCV_TURBO_PIXEL_FORMAT_RGB10A2             13
#define NVCV_TURBO_COMPONENT_TYPE_P32               11
#define NVCV_TURBO_LAYOUT_INTERLEAVED               0

// --- NV-VFG-Turbo Extended Parameter Names (pass to standard NvVFX_SetU32 / GetU32 / GetF32!) ---

// Optical-flow internal short-edge resolution (set BEFORE NvVFX_Load):
//   - For Mode=1 (Medium): 540 (default), 720, 864, 1080  [native FGX_LARGE_FLOW_RESOLUTION, 0 patches]
//   - For Mode=2 (High)  : 540 (default), 480, 448, 416, 384 [SHA-256 + opcode verified reversible override]
#define NVVFX_TURBO_FLOW_RESOLUTION                 "Turbo.FlowResolution"

// RTX 30 series (SM86 Ampere) compatibility: 0 = off, 1 = auto (install on SM86), 2 = force
// Set BEFORE NvVFX_Load (or globally via NvVFX_Turbo_SetAmpereCompat). Default = 1 (auto).
#define NVVFX_TURBO_AMPERE_COMPAT                   "Turbo.AmpereCompat"

// Built-in secondary quality model for mixed-tier multi-frame generation (set BEFORE NvVFX_Load):
//   0 = Low, 1 = Medium, 2 = High, 0xFFFFFFFF = disabled (default).
// When enabled, SetImage/SetU32/SetCudaStream are automatically mirrored to both models.
#define NVVFX_TURBO_SECONDARY_MODE                  "Turbo.SecondaryMode"

// Routing selector for NvVFX_Run when NVVFX_TURBO_SECONDARY_MODE is enabled:
//   0 = always run primary model
//   1 = always run secondary model
//   2 = automatic mixed routing (middle subframe uses primary, side subframes use secondary!)
#define NVVFX_TURBO_ROUTE_POLICY                    "Turbo.RoutePolicy"

// Enable hardware CUDA Event timing around NvVFX_Run (0 = off, 1 = on).
#define NVVFX_TURBO_GPU_PROFILE                     "Turbo.GpuProfile"

// Read-only float (via NvVFX_GetF32): last synchronized CUDA kernel time in milliseconds.
#define NVVFX_TURBO_LAST_RUN_MS                     "Turbo.LastRunMs"

// Read-only uint32 (via NvVFX_GetU32): actual active flow resolution after NvVFX_Load.
#define NVVFX_TURBO_ACTIVE_FLOW_RESOLUTION          "Turbo.ActiveFlowResolution"

// --- Capability & Runtime Configuration API ---
typedef struct NvVFX_TurboCaps {
    uint32_t structSize;            // caller sets to sizeof(NvVFX_TurboCaps)
    uint32_t sdkVersion;            // NvVFX_GetVersion() result if loaded, else 0
    int32_t  cudaComputeMajor;      // e.g. 8 (RTX 30/40) or 12 (RTX 50)
    int32_t  cudaComputeMinor;      // e.g. 6 (Ampere), 9 (Ada), 0 (Blackwell)
    uint32_t runtimeFound;          // 1 if NVVideoEffects + NVCVImage + nvVFXVideoFrameGeneration exist
    uint32_t dllSignatureValid;     // 1 if nvVFXVideoFrameGeneration.dll has valid Authenticode signature
    uint32_t knownDllIdentity;      // 1 if SHA-256 matches audited nvVFXVideoFrameGeneration.dll
    uint32_t nativeArchSupported;   // 1 on SM89 (RTX 40) / SM120+ (RTX 50)
    uint32_t ampereCompatAvailable; // 1 on SM86 (RTX 30) with knownDllIdentity
    uint32_t mediumFlowResControl;  // 1 (native FGX_LARGE_FLOW_RESOLUTION always available when runtimeFound)
    uint32_t highFlowResControl;    // 1 if knownDllIdentity matches audited RVA 0x25019
    uint32_t reserved[5];
    char     vfgDllSha256[65];      // uppercase hex SHA-256 of nvVFXVideoFrameGeneration.dll
} NvVFX_TurboCaps;

// Optional: set explicit directory containing untouched NVIDIA-signed DLLs
// (NVVideoEffects.dll / NVVideoEffects_nv.dll, NVCVImage.dll, nvVFXVideoFrameGeneration.dll).
// Alternatively set environment variable NV_VFG_TURBO_RUNTIME_DIR or place DLLs next to the executable.
NVVFX_TURBO_API NvCV_Status NVVFX_TURBO_CC NvVFX_Turbo_SetRuntimeDirW(const wchar_t* dirPath);
NVVFX_TURBO_API NvCV_Status NVVFX_TURBO_CC NvVFX_Turbo_SetRuntimeDirA(const char* dirPath);

// Probe GPU compute capability, NVIDIA DLL signature, SHA-256 identity, and available Turbo features.
NVVFX_TURBO_API NvCV_Status NVVFX_TURBO_CC NvVFX_Turbo_QueryCaps(NvVFX_TurboCaps* outCaps);

// Returns the last detailed diagnostic error message for the calling thread (UTF-8).
NVVFX_TURBO_API const char* NVVFX_TURBO_CC NvVFX_Turbo_GetLastError(void);

// Helper: query NvCVImage C API function pointers from the loaded untouched NVCVImage.dll
// (so callers do not need NVCVImage.lib at link time).
typedef struct NvCVImage_TurboTable {
    NvCV_Status(NVVFX_TURBO_CC* Create)(unsigned width, unsigned height, int format, int type, unsigned layout, unsigned memSpace, unsigned alignment, NvCVImage** out);
    void       (NVVFX_TURBO_CC* Destroy)(NvCVImage* im);
    NvCV_Status(NVVFX_TURBO_CC* Alloc)(NvCVImage* im, unsigned width, unsigned height, int format, int type, unsigned layout, unsigned memSpace, unsigned alignment);
    void       (NVVFX_TURBO_CC* Dealloc)(NvCVImage* im);
    NvCV_Status(NVVFX_TURBO_CC* Init)(NvCVImage* im, unsigned width, unsigned height, int pitch, void* pixels, int format, int type, unsigned layout, unsigned memSpace);
    NvCV_Status(NVVFX_TURBO_CC* Transfer)(const NvCVImage* src, NvCVImage* dst, float scale, NvVFX_CUstream stream, NvCVImage* tmp);
    NvCV_Status(NVVFX_TURBO_CC* FromD3DFormat)(unsigned dxgiFormat, int* outFormat, int* outType, unsigned char* outLayout);
    const char*(NVVFX_TURBO_CC* GetErrorStringFromCode)(NvCV_Status code);
} NvCVImage_TurboTable;

NVVFX_TURBO_API NvCV_Status NVVFX_TURBO_CC NvVFX_Turbo_GetNvCVImageTable(NvCVImage_TurboTable* outTable);

// --- Standard Drop-in NVIDIA Video Effects C API ---
NVVFX_TURBO_API NvCV_Status NVVFX_TURBO_CC NvVFX_GetVersion(unsigned int* version);
NVVFX_TURBO_API NvCV_Status NVVFX_TURBO_CC NvVFX_CreateEffect(const char* code, NvVFX_Handle* effect);
NVVFX_TURBO_API void        NVVFX_TURBO_CC NvVFX_DestroyEffect(NvVFX_Handle effect);
NVVFX_TURBO_API NvCV_Status NVVFX_TURBO_CC NvVFX_SetU32(NvVFX_Handle effect, const char* paramName, unsigned int val);
NVVFX_TURBO_API NvCV_Status NVVFX_TURBO_CC NvVFX_SetS32(NvVFX_Handle effect, const char* paramName, int val);
NVVFX_TURBO_API NvCV_Status NVVFX_TURBO_CC NvVFX_SetF32(NvVFX_Handle effect, const char* paramName, float val);
NVVFX_TURBO_API NvCV_Status NVVFX_TURBO_CC NvVFX_SetF64(NvVFX_Handle effect, const char* paramName, double val);
NVVFX_TURBO_API NvCV_Status NVVFX_TURBO_CC NvVFX_SetU64(NvVFX_Handle effect, const char* paramName, unsigned long long val);
NVVFX_TURBO_API NvCV_Status NVVFX_TURBO_CC NvVFX_SetObject(NvVFX_Handle effect, const char* paramName, void* ptr);
NVVFX_TURBO_API NvCV_Status NVVFX_TURBO_CC NvVFX_SetString(NvVFX_Handle effect, const char* paramName, const char* str);
NVVFX_TURBO_API NvCV_Status NVVFX_TURBO_CC NvVFX_SetImage(NvVFX_Handle effect, const char* paramName, NvCVImage* im);
NVVFX_TURBO_API NvCV_Status NVVFX_TURBO_CC NvVFX_SetCudaStream(NvVFX_Handle effect, const char* paramName, NvVFX_CUstream stream);
NVVFX_TURBO_API NvCV_Status NVVFX_TURBO_CC NvVFX_SetStateObjectHandleArray(NvVFX_Handle effect, const char* paramName, NvVFX_StateObjectHandle* handle);

NVVFX_TURBO_API NvCV_Status NVVFX_TURBO_CC NvVFX_GetU32(NvVFX_Handle effect, const char* paramName, unsigned int* val);
NVVFX_TURBO_API NvCV_Status NVVFX_TURBO_CC NvVFX_GetS32(NvVFX_Handle effect, const char* paramName, int* val);
NVVFX_TURBO_API NvCV_Status NVVFX_TURBO_CC NvVFX_GetF32(NvVFX_Handle effect, const char* paramName, float* val);
NVVFX_TURBO_API NvCV_Status NVVFX_TURBO_CC NvVFX_GetF64(NvVFX_Handle effect, const char* paramName, double* val);
NVVFX_TURBO_API NvCV_Status NVVFX_TURBO_CC NvVFX_GetU64(NvVFX_Handle effect, const char* paramName, unsigned long long* val);
NVVFX_TURBO_API NvCV_Status NVVFX_TURBO_CC NvVFX_GetObject(NvVFX_Handle effect, const char* paramName, void** ptr);
NVVFX_TURBO_API NvCV_Status NVVFX_TURBO_CC NvVFX_GetString(NvVFX_Handle effect, const char* paramName, const char** str);
NVVFX_TURBO_API NvCV_Status NVVFX_TURBO_CC NvVFX_GetImage(NvVFX_Handle effect, const char* paramName, NvCVImage* im);
NVVFX_TURBO_API NvCV_Status NVVFX_TURBO_CC NvVFX_GetCudaStream(NvVFX_Handle effect, const char* paramName, NvVFX_CUstream* stream);

NVVFX_TURBO_API NvCV_Status NVVFX_TURBO_CC NvVFX_Load(NvVFX_Handle effect);
NVVFX_TURBO_API NvCV_Status NVVFX_TURBO_CC NvVFX_Run(NvVFX_Handle effect, int async);
NVVFX_TURBO_API NvCV_Status NVVFX_TURBO_CC NvVFX_CudaStreamCreate(NvVFX_CUstream* stream);
NVVFX_TURBO_API void        NVVFX_TURBO_CC NvVFX_CudaStreamDestroy(NvVFX_CUstream stream);
NVVFX_TURBO_API NvCV_Status NVVFX_TURBO_CC NvVFX_CudaStreamSynchronize(NvVFX_CUstream stream);
NVVFX_TURBO_API NvCV_Status NVVFX_TURBO_CC NvVFX_AllocateState(NvVFX_Handle effect, NvVFX_StateObjectHandle* handle);
NVVFX_TURBO_API NvCV_Status NVVFX_TURBO_CC NvVFX_DeallocateState(NvVFX_Handle effect, NvVFX_StateObjectHandle handle);
NVVFX_TURBO_API NvCV_Status NVVFX_TURBO_CC NvVFX_ResetState(NvVFX_Handle effect, NvVFX_StateObjectHandle handle);
NVVFX_TURBO_API NvCV_Status NVVFX_TURBO_CC NvVFX_ConfigureLogger(int verbosity, const char* file, void (*cb)(void*, const char*), void* userData);

#ifdef __cplusplus
} // extern "C"
#endif
