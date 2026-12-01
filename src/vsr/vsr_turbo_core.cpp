#include "nv_vsr_turbo/nvsdk_ngx_vsr_turbo.h"
#include "../common/cuda_dyn.h"
#include "../common/sha256_win.h"

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <Windows.h>
#include <d3d12.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <format>
#include <mutex>
#include <string>
#include <vector>

namespace {
namespace fs = std::filesystem;

thread_local std::string gLastVsrError;
thread_local uint32_t gLastNgxResult = 0;

void setVsrError(const std::string& msg, uint32_t ngxRes = 0) {
    gLastVsrError = msg;
    gLastNgxResult = ngxRes;
}

// --- Clean binary-compatible NGX Core ABI definitions (zero external NGX SDK headers required) ---
constexpr uint32_t kNgxSuccess = 0x1u;
constexpr uint32_t kNgxFailMask = 0xFFF00000u;
constexpr uint32_t kNgxFail = 0xBAD00000u;
constexpr uint32_t kNgxAlreadyExists = kNgxFail | 3u;
constexpr uint32_t kNgxApiVersion = 0x0000015u;

constexpr bool ngxSucceeded(uint32_t r) { return (r & kNgxFailMask) != kNgxFail; }

struct NgxHandle;
struct NgxCommonInternal {
    uint16_t flags = 0;
    uint16_t reserved[3]{};
};
struct ID3D11Resource;

struct NgxParameter {
    virtual void Set(const char* name, unsigned long long val) = 0;
    virtual void Set(const char* name, float val) = 0;
    virtual void Set(const char* name, double val) = 0;
    virtual void Set(const char* name, unsigned int val) = 0;
    virtual void Set(const char* name, int val) = 0;
    virtual void Set(const char* name, ID3D11Resource* val) = 0;
    virtual void Set(const char* name, ID3D12Resource* val) = 0;
    virtual void Set(const char* name, void* val) = 0;

    virtual uint32_t Get(const char* name, unsigned long long* out) const = 0;
    virtual uint32_t Get(const char* name, float* out) const = 0;
    virtual uint32_t Get(const char* name, double* out) const = 0;
    virtual uint32_t Get(const char* name, unsigned int* out) const = 0;
    virtual uint32_t Get(const char* name, int* out) const = 0;
    virtual uint32_t Get(const char* name, ID3D11Resource** out) const = 0;
    virtual uint32_t Get(const char* name, ID3D12Resource** out) const = 0;
    virtual uint32_t Get(const char* name, void** out) const = 0;

    virtual void Reset() = 0;
};

struct NgxPathListInfo {
    const wchar_t* const* Path = nullptr;
    unsigned int Length = 0;
};

using NgxLogCallback = void(__cdecl*)(const char* msg, int level, int component);

struct NgxLoggingInfo {
    NgxLogCallback LoggingCallback = nullptr;
    int MinimumLoggingLevel = 0;
    bool DisableOtherLoggingSinks = false;
};

struct NgxFeatureCommonInfo {
    NgxPathListInfo PathListInfo{};
    NgxCommonInternal* InternalData = nullptr;
    NgxLoggingInfo LoggingInfo{};
};

struct NgxCoreExports {
    HMODULE mod = nullptr;

    // Note: _nvngx.dll's internal D3D12_Init_ProjectID takes sdkVersion BEFORE featureInfo,
    // and D3D12_Shutdown1 takes (device, &outRefCount) — verified against nvsdk_ngx_s.lib ABI.
    uint32_t(__cdecl* D3D12_Init_ProjectID)(
        const char* projectId, int engineType, const char* engineVersion,
        const wchar_t* appDataPath, ID3D12Device* device,
        uint32_t sdkVersion, const NgxFeatureCommonInfo* featureInfo) = nullptr;
    uint32_t(__cdecl* D3D12_Shutdown1)(ID3D12Device* device, uint32_t* outRefCount) = nullptr;
    uint32_t(__cdecl* D3D12_AllocateParameters)(NgxParameter** outParams) = nullptr;
    uint32_t(__cdecl* D3D12_DestroyParameters)(NgxParameter* params) = nullptr;
    uint32_t(__cdecl* D3D12_CreateFeature)(
        ID3D12GraphicsCommandList* cmdList, uint32_t featureId,
        const NgxParameter* params, NgxHandle** outHandle) = nullptr;
    uint32_t(__cdecl* D3D12_EvaluateFeature)(
        ID3D12GraphicsCommandList* cmdList, const NgxHandle* handle,
        const NgxParameter* params, void* progressCb) = nullptr;
    uint32_t(__cdecl* D3D12_ReleaseFeature)(NgxHandle* handle) = nullptr;

    static fs::path locateSystemNgxCoreDll() {
        std::array<wchar_t, 32768> regPath{};
        DWORD bytes = static_cast<DWORD>(regPath.size() * sizeof(wchar_t));
        DWORD type = 0;
        if (RegGetValueW(HKEY_LOCAL_MACHINE, L"SOFTWARE\\NVIDIA Corporation\\Global\\NGXCore",
                         L"FullPath", RRF_RT_REG_SZ, &type, regPath.data(), &bytes) == ERROR_SUCCESS) {
            fs::path p = fs::path(regPath.data()) / L"_nvngx.dll";
            std::error_code ec;
            if (fs::is_regular_file(p, ec)) return p;
        }
        std::array<wchar_t, MAX_PATH> sysDir{};
        if (GetSystemDirectoryW(sysDir.data(), static_cast<DWORD>(sysDir.size()))) {
            fs::path p = fs::path(sysDir.data()) / L"_nvngx.dll";
            std::error_code ec;
            if (fs::is_regular_file(p, ec)) return p;
        }
        return {};
    }

    template <typename Fn>
    static bool bind(HMODULE m, const char* name, Fn& out) {
        out = reinterpret_cast<Fn>(GetProcAddress(m, name));
        return out != nullptr;
    }

    bool load() {
        if (mod) return true;
        const fs::path dllPath = locateSystemNgxCoreDll();
        if (dllPath.empty()) return false;
        mod = LoadLibraryExW(dllPath.c_str(), nullptr, LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_SYSTEM32);
        if (!mod) mod = LoadLibraryW(dllPath.c_str());
        if (!mod) return false;

        bool ok = true;
        ok &= bind(mod, "NVSDK_NGX_D3D12_Init_ProjectID", D3D12_Init_ProjectID);
        ok &= bind(mod, "NVSDK_NGX_D3D12_Shutdown1", D3D12_Shutdown1);
        ok &= bind(mod, "NVSDK_NGX_D3D12_AllocateParameters", D3D12_AllocateParameters);
        ok &= bind(mod, "NVSDK_NGX_D3D12_DestroyParameters", D3D12_DestroyParameters);
        ok &= bind(mod, "NVSDK_NGX_D3D12_CreateFeature", D3D12_CreateFeature);
        ok &= bind(mod, "NVSDK_NGX_D3D12_EvaluateFeature", D3D12_EvaluateFeature);
        ok &= bind(mod, "NVSDK_NGX_D3D12_ReleaseFeature", D3D12_ReleaseFeature);
        if (!ok) {
            FreeLibrary(mod);
            mod = nullptr;
            return false;
        }
        return true;
    }
};

std::mutex gNgxCoreMutex;
NgxCoreExports gNgxCore;

bool ensureNgxCoreLoaded() {
    std::lock_guard lock(gNgxCoreMutex);
    return gNgxCore.load();
}

// Isolated SEH call wrappers (no C++ destructors inside __try)
__declspec(noinline) uint32_t sehInitProjectId(
    const char* projectId, const char* engineVer, const wchar_t* appData,
    ID3D12Device* dev, const NgxFeatureCommonInfo* info, uint32_t& sehCode) {
    sehCode = 0;
    __try {
        return gNgxCore.D3D12_Init_ProjectID(projectId, 0 /*CUSTOM*/, engineVer, appData, dev, kNgxApiVersion, info);
    } __except (EXCEPTION_EXECUTE_HANDLER) {
        sehCode = static_cast<uint32_t>(GetExceptionCode());
        return kNgxFail | 2u;
    }
}

__declspec(noinline) uint32_t sehShutdown1(ID3D12Device* dev, uint32_t& sehCode) {
    sehCode = 0;
    uint32_t remainingRefs = 0;
    __try {
        return gNgxCore.D3D12_Shutdown1(dev, &remainingRefs);
    } __except (EXCEPTION_EXECUTE_HANDLER) {
        sehCode = static_cast<uint32_t>(GetExceptionCode());
        return kNgxFail | 2u;
    }
}

__declspec(noinline) uint32_t sehAllocParams(NgxParameter** out, uint32_t& sehCode) {
    sehCode = 0;
    __try {
        return gNgxCore.D3D12_AllocateParameters(out);
    } __except (EXCEPTION_EXECUTE_HANDLER) {
        sehCode = static_cast<uint32_t>(GetExceptionCode());
        return kNgxFail | 2u;
    }
}

__declspec(noinline) uint32_t sehDestroyParams(NgxParameter* p, uint32_t& sehCode) {
    sehCode = 0;
    __try {
        return gNgxCore.D3D12_DestroyParameters(p);
    } __except (EXCEPTION_EXECUTE_HANDLER) {
        sehCode = static_cast<uint32_t>(GetExceptionCode());
        return kNgxFail | 2u;
    }
}

__declspec(noinline) uint32_t sehCreateFeature(
    ID3D12GraphicsCommandList* list, NgxParameter* params, NgxHandle** outHandle, uint32_t& sehCode) {
    sehCode = 0;
    __try {
        return gNgxCore.D3D12_CreateFeature(list, NVSDK_NGX_VSR_TURBO_FEATURE_ID, params, outHandle);
    } __except (EXCEPTION_EXECUTE_HANDLER) {
        sehCode = static_cast<uint32_t>(GetExceptionCode());
        return kNgxFail | 2u;
    }
}

__declspec(noinline) uint32_t sehEvaluateFeature(
    ID3D12GraphicsCommandList* list, NgxHandle* handle, NgxParameter* params, uint32_t& sehCode) {
    sehCode = 0;
    __try {
        return gNgxCore.D3D12_EvaluateFeature(list, handle, params, nullptr);
    } __except (EXCEPTION_EXECUTE_HANDLER) {
        sehCode = static_cast<uint32_t>(GetExceptionCode());
        return kNgxFail | 2u;
    }
}

__declspec(noinline) uint32_t sehReleaseFeature(NgxHandle* handle, uint32_t& sehCode) {
    sehCode = 0;
    __try {
        return gNgxCore.D3D12_ReleaseFeature(handle);
    } __except (EXCEPTION_EXECUTE_HANDLER) {
        sehCode = static_cast<uint32_t>(GetExceptionCode());
        return kNgxFail | 2u;
    }
}

bool validVsrFormat(DXGI_FORMAT fmt) {
    return fmt == DXGI_FORMAT_R8G8B8A8_UNORM ||
           fmt == DXGI_FORMAT_B8G8R8A8_UNORM ||
           fmt == DXGI_FORMAT_R10G10B10A2_UNORM;
}

bool validVsrQuality(uint32_t q) {
    return (q >= 1u && q <= 4u) || (q >= 8u && q <= 23u);
}

fs::path findVsrDllPath(const wchar_t* hintDir) {
    std::vector<fs::path> dirs;
    if (hintDir && *hintDir) dirs.emplace_back(hintDir);
    {
        std::array<wchar_t, 32768> envBuf{};
        if (GetEnvironmentVariableW(L"NV_VFG_TURBO_RUNTIME_DIR", envBuf.data(), static_cast<DWORD>(envBuf.size())) > 0) {
            dirs.emplace_back(envBuf.data());
        }
    }
    HMODULE self = nullptr;
    GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
                       reinterpret_cast<LPCWSTR>(&findVsrDllPath), &self);
    std::array<wchar_t, 32768> selfBuf{};
    if (GetModuleFileNameW(self, selfBuf.data(), static_cast<DWORD>(selfBuf.size()))) {
        const fs::path base = fs::path(selfBuf.data()).parent_path();
        dirs.push_back(base);
        dirs.push_back(base / L"runtime" / L"nvidia-vfg");
    }
    for (const auto& d : dirs) {
        const fs::path p = d / L"nvngx_vsr.dll";
        std::error_code ec;
        if (fs::is_regular_file(p, ec)) return p;
    }
    return {};
}

} // namespace

struct NvVsr_SessionImpl {
    ID3D12Device* device = nullptr;
    bool initialized = false;
};

struct NvVsr_FeatureImpl {
    NvVsr_SessionImpl* session = nullptr;
    NgxParameter* params = nullptr;
    NgxHandle* handle = nullptr;
};

// ============================================================================
// Public C API Implementation
// ============================================================================

NvVsr_Status NVVSR_TURBO_CC NvVsr_QueryCaps(const wchar_t* vsrSearchDir, NvVsr_Caps* outCaps) {
    if (!outCaps || outCaps->structSize < sizeof(NvVsr_Caps)) {
        setVsrError("invalid NvVsr_Caps argument");
        return NV_VSR_ERR_INVALID_ARG;
    }
    NvVsr_Caps caps{};
    caps.structSize = sizeof(NvVsr_Caps);

    caps.ngxCoreFound = !NgxCoreExports::locateSystemNgxCoreDll().empty() ? 1u : 0u;

    nv_turbo::CudaDriverApi cuda;
    if (cuda.load()) {
        int maj = 0, min = 0;
        if (cuda.queryComputeCapability(0, maj, min)) {
            caps.cudaComputeMajor = maj;
            caps.cudaComputeMinor = min;
        }
    }
    const bool turingPlus = (caps.cudaComputeMajor > 7) || (caps.cudaComputeMajor == 7 && caps.cudaComputeMinor >= 5);
    const bool amperePlus = (caps.cudaComputeMajor >= 8);

    const fs::path dllPath = findVsrDllPath(vsrSearchDir);
    if (!dllPath.empty()) {
        caps.vsrDllFound = 1u;
        caps.vsrDllSigned = nv_turbo::verifyAuthenticodeSigned(dllPath.c_str()) ? 1u : 0u;
        const auto ver = nv_turbo::queryFileVersion(dllPath.c_str());
        if (ver.valid) {
            caps.dllVersionMajor = ver.major;
            caps.dllVersionMinor = ver.minor;
            caps.dllVersionBuild = ver.build;
            caps.dllVersionRevision = ver.revision;
        }
        const bool is183Plus = ver.valid && (ver.major > 1 || (ver.major == 1 && (ver.minor > 8 || (ver.minor == 8 && ver.build >= 3))));
        if (caps.ngxCoreFound && turingPlus) {
            caps.supportsStandard = 1u;
            if (is183Plus) {
                caps.supportsDenoise = 1u;
                caps.supportsDeblur = 1u;
                caps.supportsHighBitrate = 1u;
                caps.supportsStreaming = amperePlus ? 1u : 0u;
                caps.supportsPq10Hdr = 1u;
                caps.supportsModelStrength = 1u;
            }
        }
    }

    *outCaps = caps;
    return NV_VSR_OK;
}

NvVsr_Status NVVSR_TURBO_CC NvVsr_CreateSessionD3D12(
    ID3D12Device* device,
    const NvVsr_SessionDesc* desc,
    NvVsr_Session* outSession) {
    if (!device || !desc || desc->structSize < sizeof(NvVsr_SessionDesc) || !outSession) {
        setVsrError("invalid arguments to NvVsr_CreateSessionD3D12");
        return NV_VSR_ERR_INVALID_ARG;
    }
    *outSession = nullptr;
    if (!ensureNgxCoreLoaded()) {
        setVsrError("NVIDIA driver _nvngx.dll not found");
        return NV_VSR_ERR_NGX_CORE_NOT_FOUND;
    }

    std::vector<std::wstring> searchDirs;
    auto addUnique = [&](const wchar_t* p) {
        if (!p || !*p) return;
        std::error_code ec;
        std::wstring norm = fs::absolute(fs::path(p), ec).lexically_normal().wstring();
        if (norm.empty()) norm = p;
        for (const auto& existing : searchDirs) {
            if (existing == norm) return;
        }
        searchDirs.push_back(std::move(norm));
    };
    addUnique(desc->vsr183Dir);
    addUnique(desc->fallbackRuntimeDir);
    if (searchDirs.empty()) {
        const fs::path autoDll = findVsrDllPath(nullptr);
        if (!autoDll.empty()) addUnique(autoDll.parent_path().c_str());
    }

    std::vector<const wchar_t*> pathPtrs;
    for (const auto& d : searchDirs) pathPtrs.push_back(d.c_str());

    std::wstring appData;
    if (desc->appDataPath && *desc->appDataPath) {
        appData = desc->appDataPath;
    } else {
        std::array<wchar_t, MAX_PATH> tmp{};
        GetTempPathW(static_cast<DWORD>(tmp.size()), tmp.data());
        fs::path cacheDir = fs::path(tmp.data()) / L"nv_vsr_turbo_ngx";
        std::error_code ec;
        fs::create_directories(cacheDir, ec);
        appData = cacheDir.wstring();
    }

    NgxCommonInternal internalData{};
    NgxFeatureCommonInfo common{};
    common.PathListInfo.Path = pathPtrs.empty() ? nullptr : pathPtrs.data();
    common.PathListInfo.Length = static_cast<unsigned int>(pathPtrs.size());
    common.InternalData = &internalData;
    if (desc->enableVerboseNgxLog) {
        common.LoggingInfo.MinimumLoggingLevel = 2; // VERBOSE
    }

    const char* projectId = (desc->projectId && *desc->projectId) ? desc->projectId : "A0F57B54-1DAF-4934-90AE-C4035C19DF04";
    const char* engineVer = (desc->engineVersion && *desc->engineVersion) ? desc->engineVersion : "1.0.0";

    uint32_t seh = 0;
    const uint32_t res = sehInitProjectId(projectId, engineVer, appData.c_str(), device, &common, seh);
    if (seh != 0) {
        setVsrError(std::format("SEH exception 0x{:08X} in NVSDK_NGX_D3D12_Init_ProjectID", seh), res);
        return NV_VSR_ERR_SEH_EXCEPTION;
    }
    if (!ngxSucceeded(res)) {
        setVsrError(std::format("NVSDK_NGX_D3D12_Init_ProjectID failed: 0x{:08X}", res), res);
        return NV_VSR_ERR_INIT_FAILED;
    }

    auto* sess = new NvVsr_SessionImpl();
    sess->device = device;
    sess->initialized = true;
    *outSession = sess;
    return NV_VSR_OK;
}

void NVVSR_TURBO_CC NvVsr_DestroySession(NvVsr_Session session) {
    if (!session) return;
    if (session->initialized && session->device) {
        uint32_t seh = 0;
        (void)sehShutdown1(session->device, seh);
        session->initialized = false;
    }
    delete session;
}

NvVsr_Status NVVSR_TURBO_CC NvVsr_CreateFeature(
    NvVsr_Session session,
    ID3D12GraphicsCommandList* cmdList,
    const NvVsr_FeatureDesc* desc,
    NvVsr_Feature* outFeature) {
    if (!session || !session->initialized || !cmdList || !outFeature) {
        setVsrError("invalid arguments to NvVsr_CreateFeature");
        return NV_VSR_ERR_INVALID_ARG;
    }
    *outFeature = nullptr;

    NgxParameter* params = nullptr;
    uint32_t seh = 0;
    uint32_t res = sehAllocParams(&params, seh);
    if (seh || !ngxSucceeded(res) || !params) {
        setVsrError(std::format("NVSDK_NGX_D3D12_AllocateParameters failed: 0x{:08X} seh=0x{:08X}", res, seh), res);
        return seh ? NV_VSR_ERR_SEH_EXCEPTION : NV_VSR_ERR_CREATE_FAILED;
    }

    params->Set("CreationNodeMask", 1u);
    params->Set("VisibilityNodeMask", 1u);
    if (desc && desc->structSize >= sizeof(NvVsr_FeatureDesc) &&
        desc->inputWidth && desc->inputHeight && desc->outputWidth && desc->outputHeight) {
        params->Set("Width", desc->inputWidth);
        params->Set("Height", desc->inputHeight);
        params->Set("OutWidth", desc->outputWidth);
        params->Set("OutHeight", desc->outputHeight);
    }

    NgxHandle* handle = nullptr;
    res = sehCreateFeature(cmdList, params, &handle, seh);
    if (seh || !ngxSucceeded(res) || !handle) {
        uint32_t dseh = 0;
        (void)sehDestroyParams(params, dseh);
        setVsrError(std::format("NVSDK_NGX_D3D12_CreateFeature(VSR) failed: 0x{:08X} seh=0x{:08X}", res, seh), res);
        if (seh) return NV_VSR_ERR_SEH_EXCEPTION;
        return res == kNgxAlreadyExists ? NV_VSR_ERR_ALREADY_EXISTS : NV_VSR_ERR_CREATE_FAILED;
    }

    auto* feat = new NvVsr_FeatureImpl();
    feat->session = session;
    feat->params = params;
    feat->handle = handle;
    *outFeature = feat;
    return NV_VSR_OK;
}

NvVsr_Status NVVSR_TURBO_CC NvVsr_Evaluate(
    NvVsr_Feature feature,
    ID3D12GraphicsCommandList* cmdList,
    const NvVsr_EvalDesc* desc) {
    if (!feature || !feature->handle || !feature->params || !cmdList ||
        !desc || desc->structSize < sizeof(NvVsr_EvalDesc) || !desc->input || !desc->output) {
        setVsrError("invalid arguments to NvVsr_Evaluate");
        return NV_VSR_ERR_INVALID_ARG;
    }
    if (!validVsrQuality(desc->qualityLevel)) {
        setVsrError("unsupported VSR.QualityLevel (valid: 1..4, 8..23)");
        return NV_VSR_ERR_UNSUPPORTED_QUALITY;
    }

    const D3D12_RESOURCE_DESC inDesc = desc->input->GetDesc();
    const D3D12_RESOURCE_DESC outDesc = desc->output->GetDesc();
    if (!validVsrFormat(inDesc.Format) || !validVsrFormat(outDesc.Format)) {
        setVsrError("unsupported DXGI format (supported: R8G8B8A8_UNORM, B8G8R8A8_UNORM, R10G10B10A2_UNORM)");
        return NV_VSR_ERR_UNSUPPORTED_FORMAT;
    }
    if ((outDesc.Flags & D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS) == 0) {
        setVsrError("output texture must be created with D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS");
        return NV_VSR_ERR_INVALID_ARG;
    }

    const uint32_t inW = desc->inRect.width ? desc->inRect.width : static_cast<uint32_t>(inDesc.Width);
    const uint32_t inH = desc->inRect.height ? desc->inRect.height : inDesc.Height;
    const uint32_t outW = desc->outRect.width ? desc->outRect.width : static_cast<uint32_t>(outDesc.Width);
    const uint32_t outH = desc->outRect.height ? desc->outRect.height : outDesc.Height;
    if (desc->inRect.x + inW > inDesc.Width || desc->inRect.y + inH > inDesc.Height ||
        desc->outRect.x + outW > outDesc.Width || desc->outRect.y + outH > outDesc.Height) {
        setVsrError("inRect or outRect exceeds texture bounds");
        return NV_VSR_ERR_INVALID_ARG;
    }

    auto* p = feature->params;
    p->Set(NVSDK_NGX_VSR_TURBO_PARAM_INPUT1, desc->input);
    p->Set(NVSDK_NGX_VSR_TURBO_PARAM_OUTPUT, desc->output);
    p->Set(NVSDK_NGX_VSR_TURBO_PARAM_RECT_X, desc->inRect.x);
    p->Set(NVSDK_NGX_VSR_TURBO_PARAM_RECT_Y, desc->inRect.y);
    p->Set(NVSDK_NGX_VSR_TURBO_PARAM_RECT_W, inW);
    p->Set(NVSDK_NGX_VSR_TURBO_PARAM_RECT_H, inH);
    p->Set(NVSDK_NGX_VSR_TURBO_PARAM_OUTRECT_X, desc->outRect.x);
    p->Set(NVSDK_NGX_VSR_TURBO_PARAM_OUTRECT_Y, desc->outRect.y);
    p->Set(NVSDK_NGX_VSR_TURBO_PARAM_OUTRECT_W, outW);
    p->Set(NVSDK_NGX_VSR_TURBO_PARAM_OUTRECT_H, outH);
    p->Set(NVSDK_NGX_VSR_TURBO_PARAM_QUALITY_LEVEL, desc->qualityLevel);
    const float clampedStrength = std::clamp(desc->modelStrength, 0.0f, 1.0f);
    p->Set(NVSDK_NGX_VSR_TURBO_PARAM_MODEL_STRENGTH, clampedStrength);

    uint32_t seh = 0;
    const uint32_t res = sehEvaluateFeature(cmdList, feature->handle, p, seh);
    if (seh || !ngxSucceeded(res)) {
        setVsrError(std::format("NVSDK_NGX_D3D12_EvaluateFeature(VSR q={}) failed: 0x{:08X} seh=0x{:08X}",
                                desc->qualityLevel, res, seh), res);
        return seh ? NV_VSR_ERR_SEH_EXCEPTION : NV_VSR_ERR_EVAL_FAILED;
    }
    return NV_VSR_OK;
}

void NVVSR_TURBO_CC NvVsr_ReleaseFeature(NvVsr_Feature feature) {
    if (!feature) return;
    if (feature->handle) {
        uint32_t seh = 0;
        (void)sehReleaseFeature(feature->handle, seh);
        feature->handle = nullptr;
    }
    if (feature->params) {
        uint32_t seh = 0;
        (void)sehDestroyParams(feature->params, seh);
        feature->params = nullptr;
    }
    delete feature;
}

const char* NVVSR_TURBO_CC NvVsr_GetLastError(void) {
    return gLastVsrError.c_str();
}

uint32_t NVVSR_TURBO_CC NvVsr_GetLastNgxResult(void) {
    return gLastNgxResult;
}
