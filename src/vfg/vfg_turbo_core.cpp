#include "nv_vfg_turbo/nvVFXVideoFrameGeneration_turbo.h"
#include "../common/cuda_dyn.h"
#include "../common/sha256_win.h"
#include "vfg_ampere_compat.h"
#include "vfg_flow_scale.h"

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <Windows.h>

#include <algorithm>
#include <array>
#include <cstring>
#include <filesystem>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace {
namespace fs = std::filesystem;

thread_local std::string gLastError;
void setError(const std::string& msg) { gLastError = msg; }

constexpr DWORD kDllLoadFlags =
    LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_SYSTEM32 | LOAD_LIBRARY_SEARCH_USER_DIRS;

struct RealVfxTable {
    NvCV_Status(NVVFX_TURBO_CC* GetVersion)(unsigned int*) = nullptr;
    NvCV_Status(NVVFX_TURBO_CC* CreateEffect)(const char*, NvVFX_Handle*) = nullptr;
    void       (NVVFX_TURBO_CC* DestroyEffect)(NvVFX_Handle) = nullptr;
    NvCV_Status(NVVFX_TURBO_CC* SetU32)(NvVFX_Handle, const char*, unsigned int) = nullptr;
    NvCV_Status(NVVFX_TURBO_CC* SetS32)(NvVFX_Handle, const char*, int) = nullptr;
    NvCV_Status(NVVFX_TURBO_CC* SetF32)(NvVFX_Handle, const char*, float) = nullptr;
    NvCV_Status(NVVFX_TURBO_CC* SetF64)(NvVFX_Handle, const char*, double) = nullptr;
    NvCV_Status(NVVFX_TURBO_CC* SetU64)(NvVFX_Handle, const char*, unsigned long long) = nullptr;
    NvCV_Status(NVVFX_TURBO_CC* SetObject)(NvVFX_Handle, const char*, void*) = nullptr;
    NvCV_Status(NVVFX_TURBO_CC* SetString)(NvVFX_Handle, const char*, const char*) = nullptr;
    NvCV_Status(NVVFX_TURBO_CC* SetImage)(NvVFX_Handle, const char*, NvCVImage*) = nullptr;
    NvCV_Status(NVVFX_TURBO_CC* SetCudaStream)(NvVFX_Handle, const char*, NvVFX_CUstream) = nullptr;
    NvCV_Status(NVVFX_TURBO_CC* SetStateObjectHandleArray)(NvVFX_Handle, const char*, NvVFX_StateObjectHandle*) = nullptr;
    NvCV_Status(NVVFX_TURBO_CC* GetU32)(NvVFX_Handle, const char*, unsigned int*) = nullptr;
    NvCV_Status(NVVFX_TURBO_CC* GetS32)(NvVFX_Handle, const char*, int*) = nullptr;
    NvCV_Status(NVVFX_TURBO_CC* GetF32)(NvVFX_Handle, const char*, float*) = nullptr;
    NvCV_Status(NVVFX_TURBO_CC* GetF64)(NvVFX_Handle, const char*, double*) = nullptr;
    NvCV_Status(NVVFX_TURBO_CC* GetU64)(NvVFX_Handle, const char*, unsigned long long*) = nullptr;
    NvCV_Status(NVVFX_TURBO_CC* GetObject)(NvVFX_Handle, const char*, void**) = nullptr;
    NvCV_Status(NVVFX_TURBO_CC* GetString)(NvVFX_Handle, const char*, const char**) = nullptr;
    NvCV_Status(NVVFX_TURBO_CC* GetImage)(NvVFX_Handle, const char*, NvCVImage*) = nullptr;
    NvCV_Status(NVVFX_TURBO_CC* GetCudaStream)(NvVFX_Handle, const char*, NvVFX_CUstream*) = nullptr;
    NvCV_Status(NVVFX_TURBO_CC* Load)(NvVFX_Handle) = nullptr;
    NvCV_Status(NVVFX_TURBO_CC* Run)(NvVFX_Handle, int) = nullptr;
    NvCV_Status(NVVFX_TURBO_CC* CudaStreamCreate)(NvVFX_CUstream*) = nullptr;
    void       (NVVFX_TURBO_CC* CudaStreamDestroy)(NvVFX_CUstream) = nullptr;
    NvCV_Status(NVVFX_TURBO_CC* CudaStreamSynchronize)(NvVFX_CUstream) = nullptr;
    NvCV_Status(NVVFX_TURBO_CC* AllocateState)(NvVFX_Handle, NvVFX_StateObjectHandle*) = nullptr;
    NvCV_Status(NVVFX_TURBO_CC* DeallocateState)(NvVFX_Handle, NvVFX_StateObjectHandle) = nullptr;
    NvCV_Status(NVVFX_TURBO_CC* ResetState)(NvVFX_Handle, NvVFX_StateObjectHandle) = nullptr;
    NvCV_Status(NVVFX_TURBO_CC* ConfigureLogger)(int, const char*, void (*)(void*, const char*), void*) = nullptr;
};

struct RuntimeHost {
    std::mutex mutex;
    std::wstring configuredDir;
    std::wstring resolvedDir;
    HMODULE modCore = nullptr;
    HMODULE modImage = nullptr;
    HMODULE modVfg = nullptr;
    HMODULE modCudart = nullptr;
    RealVfxTable vfx{};
    NvCVImage_TurboTable nvcv{};
    nv_turbo::CudaDriverApi cuda{};
    bool loaded = false;

    static fs::path selfModuleDir() {
        HMODULE self = nullptr;
        GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
                           reinterpret_cast<LPCWSTR>(&selfModuleDir), &self);
        std::array<wchar_t, 32768> buf{};
        if (GetModuleFileNameW(self, buf.data(), static_cast<DWORD>(buf.size()))) {
            return fs::path(buf.data()).parent_path();
        }
        return {};
    }

    static bool isFile(const fs::path& p) {
        std::error_code ec;
        return fs::is_regular_file(p, ec);
    }

    fs::path resolveCoreDllPath(const fs::path& dir) const {
#if defined(NV_VFG_TURBO_BUILD_PROXY_DLL)
        // When built as drop-in proxy NVVideoEffects.dll, load the untouched NVIDIA-signed
        // original renamed to NVVideoEffects_nv.dll (or NVVideoEffects.dll if in a different folder!).
        const fs::path renamed = dir / L"NVVideoEffects_nv.dll";
        if (isFile(renamed)) return renamed;
        const fs::path standard = dir / L"NVVideoEffects.dll";
        if (isFile(standard)) {
            std::error_code ec;
            if (fs::weakly_canonical(dir, ec) != fs::weakly_canonical(selfModuleDir(), ec)) {
                return standard;
            }
        }
        return {};
#else
        const fs::path standard = dir / L"NVVideoEffects.dll";
        if (isFile(standard)) return standard;
        const fs::path renamed = dir / L"NVVideoEffects_nv.dll";
        if (isFile(renamed)) return renamed;
        return {};
#endif
    }

    bool findRuntimeDir(fs::path& outDir, fs::path& outCoreDll) const {
        std::vector<fs::path> candidates;
        if (!configuredDir.empty()) candidates.emplace_back(configuredDir);
        {
            std::array<wchar_t, 32768> envBuf{};
            if (GetEnvironmentVariableW(L"NV_VFG_TURBO_RUNTIME_DIR", envBuf.data(), static_cast<DWORD>(envBuf.size())) > 0) {
                candidates.emplace_back(envBuf.data());
            }
        }
        const fs::path selfDir = selfModuleDir();
        if (!selfDir.empty()) {
            candidates.push_back(selfDir);
            candidates.push_back(selfDir / L"runtime" / L"nvidia-vfg");
        }
        for (const auto& dir : candidates) {
            if (dir.empty()) continue;
            const fs::path core = resolveCoreDllPath(dir);
            if (!core.empty() && isFile(dir / L"NVCVImage.dll") && isFile(dir / L"nvVFXVideoFrameGeneration.dll")) {
                outDir = dir;
                outCoreDll = core;
                return true;
            }
        }
        return false;
    }

    template <typename Fn>
    static bool bind(HMODULE m, const char* name, Fn& out) {
        out = reinterpret_cast<Fn>(GetProcAddress(m, name));
        return out != nullptr;
    }

    bool ensureLoaded() {
        std::lock_guard lock(mutex);
        if (loaded) return true;

        fs::path dir, corePath;
        if (!findRuntimeDir(dir, corePath)) {
            setError("NVIDIA VFG runtime DLLs not found (set NvVFX_Turbo_SetRuntimeDirW or NV_VFG_TURBO_RUNTIME_DIR)");
            return false;
        }
        resolvedDir = dir.wstring();

        // Preload cudart (if present) and NVCVImage + core + VFG from the exact runtime dir
        const fs::path cudartPath = dir / L"cudart64_12.dll";
        if (isFile(cudartPath)) modCudart = LoadLibraryExW(cudartPath.c_str(), nullptr, kDllLoadFlags);
        modImage = LoadLibraryExW((dir / L"NVCVImage.dll").c_str(), nullptr, kDllLoadFlags);
        modCore = LoadLibraryExW(corePath.c_str(), nullptr, kDllLoadFlags);
        modVfg = LoadLibraryExW((dir / L"nvVFXVideoFrameGeneration.dll").c_str(), nullptr, kDllLoadFlags);

        if (!modImage || !modCore || !modVfg) {
            setError("Failed to LoadLibrary NVIDIA VFG runtime DLLs");
            return false;
        }

        bool ok = true;
        ok &= bind(modCore, "NvVFX_GetVersion", vfx.GetVersion);
        ok &= bind(modCore, "NvVFX_CreateEffect", vfx.CreateEffect);
        ok &= bind(modCore, "NvVFX_DestroyEffect", vfx.DestroyEffect);
        ok &= bind(modCore, "NvVFX_SetU32", vfx.SetU32);
        ok &= bind(modCore, "NvVFX_SetS32", vfx.SetS32);
        ok &= bind(modCore, "NvVFX_SetF32", vfx.SetF32);
        ok &= bind(modCore, "NvVFX_SetF64", vfx.SetF64);
        ok &= bind(modCore, "NvVFX_SetU64", vfx.SetU64);
        ok &= bind(modCore, "NvVFX_SetObject", vfx.SetObject);
        ok &= bind(modCore, "NvVFX_SetString", vfx.SetString);
        ok &= bind(modCore, "NvVFX_SetImage", vfx.SetImage);
        ok &= bind(modCore, "NvVFX_SetCudaStream", vfx.SetCudaStream);
        bind(modCore, "NvVFX_SetStateObjectHandleArray", vfx.SetStateObjectHandleArray);
        ok &= bind(modCore, "NvVFX_GetU32", vfx.GetU32);
        ok &= bind(modCore, "NvVFX_GetS32", vfx.GetS32);
        ok &= bind(modCore, "NvVFX_GetF32", vfx.GetF32);
        ok &= bind(modCore, "NvVFX_GetF64", vfx.GetF64);
        ok &= bind(modCore, "NvVFX_GetU64", vfx.GetU64);
        ok &= bind(modCore, "NvVFX_GetObject", vfx.GetObject);
        ok &= bind(modCore, "NvVFX_GetString", vfx.GetString);
        ok &= bind(modCore, "NvVFX_GetImage", vfx.GetImage);
        ok &= bind(modCore, "NvVFX_GetCudaStream", vfx.GetCudaStream);
        ok &= bind(modCore, "NvVFX_Load", vfx.Load);
        ok &= bind(modCore, "NvVFX_Run", vfx.Run);
        bind(modCore, "NvVFX_CudaStreamCreate", vfx.CudaStreamCreate);
        bind(modCore, "NvVFX_CudaStreamDestroy", vfx.CudaStreamDestroy);
        bind(modCore, "NvVFX_CudaStreamSynchronize", vfx.CudaStreamSynchronize);
        bind(modCore, "NvVFX_AllocateState", vfx.AllocateState);
        bind(modCore, "NvVFX_DeallocateState", vfx.DeallocateState);
        bind(modCore, "NvVFX_ResetState", vfx.ResetState);
        bind(modCore, "NvVFX_ConfigureLogger", vfx.ConfigureLogger);

        bind(modImage, "NvCVImage_Create", nvcv.Create);
        bind(modImage, "NvCVImage_Destroy", nvcv.Destroy);
        bind(modImage, "NvCVImage_Alloc", nvcv.Alloc);
        bind(modImage, "NvCVImage_Dealloc", nvcv.Dealloc);
        bind(modImage, "NvCVImage_Init", nvcv.Init);
        bind(modImage, "NvCVImage_Transfer", nvcv.Transfer);
        bind(modImage, "NvCVImage_FromD3DFormat", nvcv.FromD3DFormat);
        bind(modImage, "NvCV_GetErrorStringFromCode", nvcv.GetErrorStringFromCode);

        cuda.load();

        if (!ok) {
            setError("Missing required NvVFX exports from NVVideoEffects.dll");
            return false;
        }
        loaded = true;
        return true;
    }
};

RuntimeHost& host() {
    static RuntimeHost instance;
    return instance;
}

struct TurboEffectState {
    bool isVfg = false;
    uint32_t primaryMode = NVVFX_VFG_MODE_MEDIUM;
    uint32_t secondaryMode = 0xFFFFFFFFu;
    uint32_t routePolicy = 2u; // 0=primary, 1=secondary, 2=auto-mixed
    uint32_t requestedFlowRes = 540u;
    uint32_t activeFlowRes = 540u;
    uint32_t amperePolicy = 1u; // 0=off, 1=auto(SM86), 2=force
    bool mediumEnvOwned = false;
    bool gpuProfile = false;
    float lastRunMs = 0.0f;

    NvVFX_Handle secondaryHandle = nullptr;
    NvVFX_CUstream stream = nullptr;
    uint32_t multiplier = 2u;
    uint32_t frameIndex = 1u;

    // Recorded configuration for mirroring to secondary mixed-mode handle
    std::unordered_map<std::string, uint32_t> u32Params;
    std::unordered_map<std::string, NvCVImage*> imageParams;

    nv_turbo::VfgAmpereCompat ampereCompat;
    nv_turbo::VfgFlowScalePatch highFlowPatch;
    nv_turbo::CUevent evStart = nullptr;
    nv_turbo::CUevent evStop = nullptr;
};

std::mutex gEffectMapMutex;
std::unordered_map<NvVFX_Handle, std::shared_ptr<TurboEffectState>> gEffects;

std::shared_ptr<TurboEffectState> findState(NvVFX_Handle h) {
    std::lock_guard lock(gEffectMapMutex);
    auto it = gEffects.find(h);
    return it != gEffects.end() ? it->second : nullptr;
}

constexpr uint32_t primarySubframeOf(uint32_t multiplier) {
    return (multiplier + 1u) / 2u;
}

void cleanupEvents(TurboEffectState& st) {
    auto& cu = host().cuda;
    if (cu.loaded()) {
        if (st.evStart) { cu.cuEventDestroy(st.evStart); st.evStart = nullptr; }
        if (st.evStop) { cu.cuEventDestroy(st.evStop); st.evStop = nullptr; }
    }
}

bool ensureEvents(TurboEffectState& st) {
    if (st.evStart && st.evStop) return true;
    auto& cu = host().cuda;
    if (!cu.loaded()) return false;
    if (cu.cuEventCreate(&st.evStart, nv_turbo::kCuEventDefault) != nv_turbo::kCudaSuccess ||
        cu.cuEventCreate(&st.evStop, nv_turbo::kCuEventDefault) != nv_turbo::kCudaSuccess) {
        cleanupEvents(st);
        return false;
    }
    return true;
}

bool isParam(const char* a, const char* b) {
    return a && b && std::strcmp(a, b) == 0;
}

} // namespace

// ============================================================================
// Turbo Extension API
// ============================================================================

NvCV_Status NVVFX_TURBO_CC NvVFX_Turbo_SetRuntimeDirW(const wchar_t* dirPath) {
    if (!dirPath || !*dirPath) return NVCV_ERR_PARAMETER;
    auto& h = host();
    std::lock_guard lock(h.mutex);
    if (h.loaded) {
        setError("Runtime already loaded; call NvVFX_Turbo_SetRuntimeDirW before creating effects");
        return NVCV_ERR_GENERAL;
    }
    h.configuredDir = dirPath;
    return NVCV_SUCCESS;
}

NvCV_Status NVVFX_TURBO_CC NvVFX_Turbo_SetRuntimeDirA(const char* dirPath) {
    if (!dirPath || !*dirPath) return NVCV_ERR_PARAMETER;
    const int n = MultiByteToWideChar(CP_UTF8, 0, dirPath, -1, nullptr, 0);
    if (n <= 1) return NVCV_ERR_PARAMETER;
    std::wstring w(static_cast<size_t>(n - 1), L'\0');
    MultiByteToWideChar(CP_UTF8, 0, dirPath, -1, w.data(), n);
    return NvVFX_Turbo_SetRuntimeDirW(w.c_str());
}

NvCV_Status NVVFX_TURBO_CC NvVFX_Turbo_QueryCaps(NvVFX_TurboCaps* outCaps) {
    if (!outCaps || outCaps->structSize < sizeof(NvVFX_TurboCaps)) return NVCV_ERR_PARAMETER;
    NvVFX_TurboCaps caps{};
    caps.structSize = sizeof(NvVFX_TurboCaps);

    auto& h = host();
    if (h.cuda.load()) {
        int maj = 0, min = 0;
        if (h.cuda.queryComputeCapability(0, maj, min)) {
            caps.cudaComputeMajor = maj;
            caps.cudaComputeMinor = min;
            caps.nativeArchSupported = nv_turbo::vfgNativeArch(maj, min) ? 1u : 0u;
        }
    }

    fs::path dir, coreDll;
    {
        std::lock_guard lock(h.mutex);
        if (h.findRuntimeDir(dir, coreDll)) {
            caps.runtimeFound = 1u;
        }
    }
    if (caps.runtimeFound) {
        const fs::path vfgDll = dir / L"nvVFXVideoFrameGeneration.dll";
        caps.dllSignatureValid = nv_turbo::verifyAuthenticodeSigned(vfgDll.c_str()) ? 1u : 0u;
        nv_turbo::FileIdentity id;
        std::string err;
        if (nv_turbo::computeFileIdentity(vfgDll.c_str(), id, err)) {
            std::memcpy(caps.vfgDllSha256, id.sha256Upper.c_str(), std::min<size_t>(64, id.sha256Upper.size()));
            if (id.sizeBytes == nv_turbo::VfgAmpereCompat::kKnownSize &&
                id.sha256Upper == nv_turbo::VfgAmpereCompat::kKnownSha256) {
                caps.knownDllIdentity = 1u;
            }
        }
        caps.mediumFlowResControl = 1u;
        caps.highFlowResControl = caps.knownDllIdentity;
        caps.ampereCompatAvailable =
            (nv_turbo::vfgAmpereArch(caps.cudaComputeMajor, caps.cudaComputeMinor) && caps.knownDllIdentity) ? 1u : 0u;
        if (h.ensureLoaded() && h.vfx.GetVersion) {
            unsigned ver = 0;
            if (h.vfx.GetVersion(&ver) == NVCV_SUCCESS) caps.sdkVersion = ver;
        }
    }

    *outCaps = caps;
    return NVCV_SUCCESS;
}

const char* NVVFX_TURBO_CC NvVFX_Turbo_GetLastError(void) {
    return gLastError.c_str();
}

NvCV_Status NVVFX_TURBO_CC NvVFX_Turbo_GetNvCVImageTable(NvCVImage_TurboTable* outTable) {
    if (!outTable) return NVCV_ERR_PARAMETER;
    if (!host().ensureLoaded()) return NVCV_ERR_LIBRARY;
    *outTable = host().nvcv;
    return NVCV_SUCCESS;
}

// ============================================================================
// Standard Drop-in NvVFX_* API (100% ABI-compatible)
// ============================================================================

NvCV_Status NVVFX_TURBO_CC NvVFX_GetVersion(unsigned int* version) {
    if (!host().ensureLoaded()) return NVCV_ERR_LIBRARY;
    return host().vfx.GetVersion(version);
}

NvCV_Status NVVFX_TURBO_CC NvVFX_CreateEffect(const char* code, NvVFX_Handle* effect) {
    if (!code || !effect) return NVCV_ERR_PARAMETER;
    *effect = nullptr;
    if (!host().ensureLoaded()) return NVCV_ERR_LIBRARY;

    const bool isVfg = std::strcmp(code, NVVFX_FX_VIDEO_FRAME_GENERATION) == 0;
    auto st = std::make_shared<TurboEffectState>();
    st->isVfg = isVfg;

    // Install Ampere SM86 compat early if current GPU is SM86 so CreateEffect itself succeeds on RTX 30!
    if (isVfg && host().cuda.loaded()) {
        int dev = 0, maj = 0, min = 0;
        if (host().cuda.cuCtxGetDevice(&dev) != nv_turbo::kCudaSuccess) dev = 0;
        if (host().cuda.queryComputeCapability(dev, maj, min) && nv_turbo::vfgAmpereArch(maj, min)) {
            std::string why;
            if (!st->ampereCompat.install(host().modVfg, host().cuda.module, dev, why)) {
                setError(why);
            }
        }
    }

    const NvCV_Status res = host().vfx.CreateEffect(code, effect);
    if (res != NVCV_SUCCESS || !*effect) {
        st->ampereCompat.reset();
        return res;
    }

    {
        std::lock_guard lock(gEffectMapMutex);
        gEffects[*effect] = std::move(st);
    }
    return NVCV_SUCCESS;
}

void NVVFX_TURBO_CC NvVFX_DestroyEffect(NvVFX_Handle effect) {
    if (!effect || !host().loaded) return;
    std::shared_ptr<TurboEffectState> st;
    {
        std::lock_guard lock(gEffectMapMutex);
        auto it = gEffects.find(effect);
        if (it != gEffects.end()) {
            st = std::move(it->second);
            gEffects.erase(it);
        }
    }
    if (st) {
        if (st->secondaryHandle) {
            host().vfx.DestroyEffect(st->secondaryHandle);
            st->secondaryHandle = nullptr;
        }
        cleanupEvents(*st);
    }
    host().vfx.DestroyEffect(effect);
    if (st) {
        if (st->mediumEnvOwned) {
            nv_turbo::setVfgRuntimeEnv("FGX_LARGE_FLOW_RESOLUTION", "");
            st->mediumEnvOwned = false;
        }
        st->highFlowPatch.reset();
        st->ampereCompat.reset();
    }
}

NvCV_Status NVVFX_TURBO_CC NvVFX_SetU32(NvVFX_Handle effect, const char* paramName, unsigned int val) {
    if (!effect || !paramName) return NVCV_ERR_PARAMETER;
    if (!host().ensureLoaded()) return NVCV_ERR_LIBRARY;
    auto st = findState(effect);

    if (st && st->isVfg) {
        if (isParam(paramName, NVVFX_TURBO_FLOW_RESOLUTION)) {
            if (!nv_turbo::VfgFlowScalePatch::validMediumResolution(val) &&
                !nv_turbo::VfgFlowScalePatch::validHighResolution(val)) {
                setError("Unsupported Turbo.FlowResolution (Medium: 540/720/864/1080; High: 540/480/448/416/384)");
                return NVCV_ERR_PARAMETER;
            }
            st->requestedFlowRes = val;
            return NVCV_SUCCESS;
        }
        if (isParam(paramName, NVVFX_TURBO_AMPERE_COMPAT)) {
            st->amperePolicy = val;
            return NVCV_SUCCESS;
        }
        if (isParam(paramName, NVVFX_TURBO_SECONDARY_MODE)) {
            if (val != 0xFFFFFFFFu && val > NVVFX_VFG_MODE_HIGH) return NVCV_ERR_PARAMETER;
            st->secondaryMode = val;
            return NVCV_SUCCESS;
        }
        if (isParam(paramName, NVVFX_TURBO_ROUTE_POLICY)) {
            if (val > 2u) return NVCV_ERR_PARAMETER;
            st->routePolicy = val;
            return NVCV_SUCCESS;
        }
        if (isParam(paramName, NVVFX_TURBO_GPU_PROFILE)) {
            st->gpuProfile = (val != 0u);
            return NVCV_SUCCESS;
        }
        if (isParam(paramName, NVVFX_MODE)) st->primaryMode = val;
        if (isParam(paramName, NVVFX_FRAME_MULTIPLIER)) st->multiplier = val;
        if (isParam(paramName, NVVFX_FRAME_INDEX)) st->frameIndex = val;
        if (!isParam(paramName, NVVFX_MODE)) st->u32Params[paramName] = val;
    }

    const NvCV_Status r = host().vfx.SetU32(effect, paramName, val);
    if (r == NVCV_SUCCESS && st && st->secondaryHandle && !isParam(paramName, NVVFX_MODE)) {
        host().vfx.SetU32(st->secondaryHandle, paramName, val);
    }
    return r;
}

NvCV_Status NVVFX_TURBO_CC NvVFX_GetU32(NvVFX_Handle effect, const char* paramName, unsigned int* val) {
    if (!effect || !paramName || !val) return NVCV_ERR_PARAMETER;
    if (!host().ensureLoaded()) return NVCV_ERR_LIBRARY;
    auto st = findState(effect);
    if (st && st->isVfg) {
        if (isParam(paramName, NVVFX_TURBO_FLOW_RESOLUTION)) { *val = st->requestedFlowRes; return NVCV_SUCCESS; }
        if (isParam(paramName, NVVFX_TURBO_ACTIVE_FLOW_RESOLUTION)) { *val = st->activeFlowRes; return NVCV_SUCCESS; }
        if (isParam(paramName, NVVFX_TURBO_AMPERE_COMPAT)) { *val = st->amperePolicy; return NVCV_SUCCESS; }
        if (isParam(paramName, NVVFX_TURBO_SECONDARY_MODE)) { *val = st->secondaryMode; return NVCV_SUCCESS; }
        if (isParam(paramName, NVVFX_TURBO_ROUTE_POLICY)) { *val = st->routePolicy; return NVCV_SUCCESS; }
        if (isParam(paramName, NVVFX_TURBO_GPU_PROFILE)) { *val = st->gpuProfile ? 1u : 0u; return NVCV_SUCCESS; }
    }
    return host().vfx.GetU32(effect, paramName, val);
}

NvCV_Status NVVFX_TURBO_CC NvVFX_GetF32(NvVFX_Handle effect, const char* paramName, float* val) {
    if (!effect || !paramName || !val) return NVCV_ERR_PARAMETER;
    if (!host().ensureLoaded()) return NVCV_ERR_LIBRARY;
    auto st = findState(effect);
    if (st && st->isVfg && isParam(paramName, NVVFX_TURBO_LAST_RUN_MS)) {
        *val = st->lastRunMs;
        return NVCV_SUCCESS;
    }
    return host().vfx.GetF32(effect, paramName, val);
}

NvCV_Status NVVFX_TURBO_CC NvVFX_SetImage(NvVFX_Handle effect, const char* paramName, NvCVImage* im) {
    if (!host().ensureLoaded()) return NVCV_ERR_LIBRARY;
    auto st = findState(effect);
    if (st && st->isVfg && paramName) st->imageParams[paramName] = im;
    const NvCV_Status r = host().vfx.SetImage(effect, paramName, im);
    if (r == NVCV_SUCCESS && st && st->secondaryHandle) {
        host().vfx.SetImage(st->secondaryHandle, paramName, im);
    }
    return r;
}

NvCV_Status NVVFX_TURBO_CC NvVFX_SetCudaStream(NvVFX_Handle effect, const char* paramName, NvVFX_CUstream stream) {
    if (!host().ensureLoaded()) return NVCV_ERR_LIBRARY;
    auto st = findState(effect);
    if (st && st->isVfg) st->stream = stream;
    const NvCV_Status r = host().vfx.SetCudaStream(effect, paramName, stream);
    if (r == NVCV_SUCCESS && st && st->secondaryHandle) {
        host().vfx.SetCudaStream(st->secondaryHandle, paramName, stream);
    }
    return r;
}

NvCV_Status NVVFX_TURBO_CC NvVFX_Load(NvVFX_Handle effect) {
    if (!effect) return NVCV_ERR_PARAMETER;
    if (!host().ensureLoaded()) return NVCV_ERR_LIBRARY;
    auto st = findState(effect);

    if (st && st->isVfg) {
        // 1. Apply Ampere SM86 compatibility according to policy
        if (host().cuda.loaded()) {
            int dev = 0, maj = 0, min = 0;
            if (host().cuda.cuCtxGetDevice(&dev) != nv_turbo::kCudaSuccess) dev = 0;
            const bool isAmpere = host().cuda.queryComputeCapability(dev, maj, min) && nv_turbo::vfgAmpereArch(maj, min);
            if (st->amperePolicy == 0u && st->ampereCompat.installed()) {
                st->ampereCompat.reset();
            } else if ((st->amperePolicy == 2u || (st->amperePolicy == 1u && isAmpere)) && !st->ampereCompat.installed()) {
                std::string why;
                if (!st->ampereCompat.install(host().modVfg, host().cuda.module, dev, why)) {
                    setError(why);
                    return NVCV_ERR_UNSUPPORTEDGPU;
                }
            }
        }

        // 2. Apply flow short-edge resolution control BEFORE real NvVFX_Load
        st->activeFlowRes = 540u;
        if (st->primaryMode == NVVFX_VFG_MODE_MEDIUM &&
            nv_turbo::VfgFlowScalePatch::validMediumResolution(st->requestedFlowRes)) {
            if (st->requestedFlowRes != 540u) {
                const std::string val = std::to_string(st->requestedFlowRes);
                nv_turbo::setVfgRuntimeEnv("FGX_LARGE_FLOW_RESOLUTION", val.c_str());
                st->mediumEnvOwned = true;
                st->activeFlowRes = st->requestedFlowRes;
            } else if (st->mediumEnvOwned) {
                nv_turbo::setVfgRuntimeEnv("FGX_LARGE_FLOW_RESOLUTION", "");
                st->mediumEnvOwned = false;
            }
        } else if (st->primaryMode == NVVFX_VFG_MODE_HIGH &&
                   nv_turbo::VfgFlowScalePatch::validHighResolution(st->requestedFlowRes)) {
            if (st->requestedFlowRes != 540u) {
                std::string why;
                if (st->highFlowPatch.apply(host().modVfg, st->requestedFlowRes, why)) {
                    st->activeFlowRes = st->highFlowPatch.activeResolution();
                } else {
                    setError(why);
                    st->activeFlowRes = 540u;
                }
            } else {
                st->highFlowPatch.reset();
                st->activeFlowRes = 540u;
            }
        }
    }

    const NvCV_Status primaryRes = host().vfx.Load(effect);
    if (primaryRes != NVCV_SUCCESS) return primaryRes;

    // 3. Optional mixed-quality secondary model creation & load
    if (st && st->isVfg && st->secondaryMode <= NVVFX_VFG_MODE_HIGH && st->secondaryMode != st->primaryMode) {
        if (st->secondaryHandle) {
            host().vfx.DestroyEffect(st->secondaryHandle);
            st->secondaryHandle = nullptr;
        }
        NvVFX_Handle sec = nullptr;
        if (host().vfx.CreateEffect(NVVFX_FX_VIDEO_FRAME_GENERATION, &sec) != NVCV_SUCCESS || !sec) {
            setError("Failed to create secondary mixed-mode VFG handle");
            return NVCV_ERR_INITIALIZATION;
        }
        if (st->stream) host().vfx.SetCudaStream(sec, NVVFX_CUDA_STREAM, st->stream);
        host().vfx.SetU32(sec, NVVFX_MODE, st->secondaryMode);
        for (const auto& [k, v] : st->u32Params) host().vfx.SetU32(sec, k.c_str(), v);
        for (const auto& [k, im] : st->imageParams) host().vfx.SetImage(sec, k.c_str(), im);

        const NvCV_Status secRes = host().vfx.Load(sec);
        if (secRes != NVCV_SUCCESS) {
            host().vfx.DestroyEffect(sec);
            setError("Failed to load secondary mixed-mode VFG model");
            return secRes;
        }
        st->secondaryHandle = sec;
    }

    return NVCV_SUCCESS;
}

NvCV_Status NVVFX_TURBO_CC NvVFX_Run(NvVFX_Handle effect, int async) {
    if (!effect) return NVCV_ERR_PARAMETER;
    if (!host().ensureLoaded()) return NVCV_ERR_LIBRARY;
    auto st = findState(effect);

    NvVFX_Handle target = effect;
    if (st && st->isVfg && st->secondaryHandle) {
        bool useSecondary = false;
        if (st->routePolicy == 1u) {
            useSecondary = true;
        } else if (st->routePolicy == 2u) {
            // Auto mixed: middle subframe uses primary (higher quality), side subframes use secondary!
            useSecondary = (st->frameIndex != primarySubframeOf(st->multiplier));
        }
        if (useSecondary) target = st->secondaryHandle;
    }

    const bool profile = st && st->isVfg && st->gpuProfile && host().cuda.loaded() && ensureEvents(*st);
    if (profile) {
        host().cuda.cuEventRecord(st->evStart, st->stream);
    }

    const NvCV_Status res = host().vfx.Run(target, async);

    if (profile && res == NVCV_SUCCESS) {
        host().cuda.cuEventRecord(st->evStop, st->stream);
        if (!async) {
            host().cuda.cuEventSynchronize(st->evStop);
            float ms = 0.0f;
            if (host().cuda.cuEventElapsedTime(&ms, st->evStart, st->evStop) == nv_turbo::kCudaSuccess) {
                st->lastRunMs = ms;
            }
        } else {
            // Synchronize on stop event only if already complete; otherwise caller can sync stream & query
            if (host().cuda.cuEventQuery(st->evStop) == nv_turbo::kCudaSuccess) {
                float ms = 0.0f;
                if (host().cuda.cuEventElapsedTime(&ms, st->evStart, st->evStop) == nv_turbo::kCudaSuccess) {
                    st->lastRunMs = ms;
                }
            }
        }
    }
    return res;
}

// --- Pure transparent forwarders for the remaining standard NvVFX_* API ---
#define FORWARD_SET(apiName, fieldName, T) \
NvCV_Status NVVFX_TURBO_CC apiName(NvVFX_Handle e, const char* p, T v) { \
    if (!host().ensureLoaded()) return NVCV_ERR_LIBRARY; \
    const NvCV_Status r = host().vfx.fieldName(e, p, v); \
    if (auto st = findState(e); r == NVCV_SUCCESS && st && st->secondaryHandle) host().vfx.fieldName(st->secondaryHandle, p, v); \
    return r; \
}
FORWARD_SET(NvVFX_SetS32, SetS32, int)
FORWARD_SET(NvVFX_SetF32, SetF32, float)
FORWARD_SET(NvVFX_SetF64, SetF64, double)
FORWARD_SET(NvVFX_SetU64, SetU64, unsigned long long)
FORWARD_SET(NvVFX_SetObject, SetObject, void*)
FORWARD_SET(NvVFX_SetString, SetString, const char*)
#undef FORWARD_SET

NvCV_Status NVVFX_TURBO_CC NvVFX_SetStateObjectHandleArray(NvVFX_Handle e, const char* p, NvVFX_StateObjectHandle* h) {
    if (!host().ensureLoaded() || !host().vfx.SetStateObjectHandleArray) return NVCV_ERR_LIBRARY;
    return host().vfx.SetStateObjectHandleArray(e, p, h);
}
NvCV_Status NVVFX_TURBO_CC NvVFX_GetS32(NvVFX_Handle e, const char* p, int* v) {
    if (!host().ensureLoaded()) return NVCV_ERR_LIBRARY;
    return host().vfx.GetS32(e, p, v);
}
NvCV_Status NVVFX_TURBO_CC NvVFX_GetF64(NvVFX_Handle e, const char* p, double* v) {
    if (!host().ensureLoaded()) return NVCV_ERR_LIBRARY;
    return host().vfx.GetF64(e, p, v);
}
NvCV_Status NVVFX_TURBO_CC NvVFX_GetU64(NvVFX_Handle e, const char* p, unsigned long long* v) {
    if (!host().ensureLoaded()) return NVCV_ERR_LIBRARY;
    return host().vfx.GetU64(e, p, v);
}
NvCV_Status NVVFX_TURBO_CC NvVFX_GetObject(NvVFX_Handle e, const char* p, void** v) {
    if (!host().ensureLoaded()) return NVCV_ERR_LIBRARY;
    return host().vfx.GetObject(e, p, v);
}
NvCV_Status NVVFX_TURBO_CC NvVFX_GetString(NvVFX_Handle e, const char* p, const char** v) {
    if (!host().ensureLoaded()) return NVCV_ERR_LIBRARY;
    return host().vfx.GetString(e, p, v);
}
NvCV_Status NVVFX_TURBO_CC NvVFX_GetImage(NvVFX_Handle e, const char* p, NvCVImage* v) {
    if (!host().ensureLoaded()) return NVCV_ERR_LIBRARY;
    return host().vfx.GetImage(e, p, v);
}
NvCV_Status NVVFX_TURBO_CC NvVFX_GetCudaStream(NvVFX_Handle e, const char* p, NvVFX_CUstream* v) {
    if (!host().ensureLoaded()) return NVCV_ERR_LIBRARY;
    return host().vfx.GetCudaStream(e, p, v);
}
NvCV_Status NVVFX_TURBO_CC NvVFX_CudaStreamCreate(NvVFX_CUstream* s) {
    if (!host().ensureLoaded() || !host().vfx.CudaStreamCreate) return NVCV_ERR_LIBRARY;
    return host().vfx.CudaStreamCreate(s);
}
void NVVFX_TURBO_CC NvVFX_CudaStreamDestroy(NvVFX_CUstream s) {
    if (host().loaded && host().vfx.CudaStreamDestroy) host().vfx.CudaStreamDestroy(s);
}
NvCV_Status NVVFX_TURBO_CC NvVFX_CudaStreamSynchronize(NvVFX_CUstream s) {
    if (!host().ensureLoaded() || !host().vfx.CudaStreamSynchronize) return NVCV_ERR_LIBRARY;
    const NvCV_Status r = host().vfx.CudaStreamSynchronize(s);
    // Refresh pending async GPU profile elapsed times on this stream!
    if (r == NVCV_SUCCESS && host().cuda.loaded()) {
        std::lock_guard lock(gEffectMapMutex);
        for (auto& [_, st] : gEffects) {
            if (st && st->gpuProfile && st->stream == s && st->evStart && st->evStop) {
                float ms = 0.0f;
                if (host().cuda.cuEventElapsedTime(&ms, st->evStart, st->evStop) == nv_turbo::kCudaSuccess) {
                    st->lastRunMs = ms;
                }
            }
        }
    }
    return r;
}
NvCV_Status NVVFX_TURBO_CC NvVFX_AllocateState(NvVFX_Handle e, NvVFX_StateObjectHandle* h) {
    if (!host().ensureLoaded() || !host().vfx.AllocateState) return NVCV_ERR_LIBRARY;
    return host().vfx.AllocateState(e, h);
}
NvCV_Status NVVFX_TURBO_CC NvVFX_DeallocateState(NvVFX_Handle e, NvVFX_StateObjectHandle h) {
    if (!host().ensureLoaded() || !host().vfx.DeallocateState) return NVCV_ERR_LIBRARY;
    return host().vfx.DeallocateState(e, h);
}
NvCV_Status NVVFX_TURBO_CC NvVFX_ResetState(NvVFX_Handle e, NvVFX_StateObjectHandle h) {
    if (!host().ensureLoaded() || !host().vfx.ResetState) return NVCV_ERR_LIBRARY;
    return host().vfx.ResetState(e, h);
}
NvCV_Status NVVFX_TURBO_CC NvVFX_ConfigureLogger(int v, const char* f, void (*cb)(void*, const char*), void* u) {
    if (!host().ensureLoaded() || !host().vfx.ConfigureLogger) return NVCV_ERR_LIBRARY;
    return host().vfx.ConfigureLogger(v, f, cb, u);
}
