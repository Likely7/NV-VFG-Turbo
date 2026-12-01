#pragma once

// Header-only C++20 RAII convenience wrapper over nvVFXVideoFrameGeneration_turbo.h.

#include "nvVFXVideoFrameGeneration_turbo.h"
#include <filesystem>
#include <string>
#include <utility>

namespace nv_turbo {

class VfgEffect {
public:
    VfgEffect() = default;
    ~VfgEffect() { destroy(); }
    VfgEffect(const VfgEffect&) = delete;
    VfgEffect& operator=(const VfgEffect&) = delete;
    VfgEffect(VfgEffect&& other) noexcept : handle_(std::exchange(other.handle_, nullptr)) {}
    VfgEffect& operator=(VfgEffect&& other) noexcept {
        if (this != &other) {
            destroy();
            handle_ = std::exchange(other.handle_, nullptr);
        }
        return *this;
    }

    static NvCV_Status setRuntimeDir(const std::filesystem::path& dir) {
        return NvVFX_Turbo_SetRuntimeDirW(dir.c_str());
    }

    static bool queryCaps(NvVFX_TurboCaps& caps) {
        caps = {};
        caps.structSize = sizeof(NvVFX_TurboCaps);
        return NvVFX_Turbo_QueryCaps(&caps) == NVCV_SUCCESS;
    }

    NvCV_Status create(const char* effectName = NVVFX_FX_VIDEO_FRAME_GENERATION) {
        destroy();
        return NvVFX_CreateEffect(effectName, &handle_);
    }

    void destroy() {
        if (handle_) {
            NvVFX_DestroyEffect(handle_);
            handle_ = nullptr;
        }
    }

    NvCV_Status setU32(const char* name, uint32_t val) { return NvVFX_SetU32(handle_, name, val); }
    NvCV_Status getU32(const char* name, uint32_t& val) const { return NvVFX_GetU32(handle_, name, &val); }
    NvCV_Status getF32(const char* name, float& val) const { return NvVFX_GetF32(handle_, name, &val); }
    NvCV_Status setImage(const char* name, NvCVImage* im) { return NvVFX_SetImage(handle_, name, im); }
    NvCV_Status setStream(NvVFX_CUstream stream) { return NvVFX_SetCudaStream(handle_, NVVFX_CUDA_STREAM, stream); }

    NvCV_Status setMode(uint32_t mode) { return setU32(NVVFX_MODE, mode); }
    NvCV_Status setFlowResolution(uint32_t shortEdge) { return setU32(NVVFX_TURBO_FLOW_RESOLUTION, shortEdge); }
    NvCV_Status setAmpereCompat(uint32_t policy) { return setU32(NVVFX_TURBO_AMPERE_COMPAT, policy); }
    NvCV_Status setSecondaryMode(uint32_t mode, uint32_t routePolicy = 2) {
        NvCV_Status st = setU32(NVVFX_TURBO_SECONDARY_MODE, mode);
        if (st == NVCV_SUCCESS) st = setU32(NVVFX_TURBO_ROUTE_POLICY, routePolicy);
        return st;
    }
    NvCV_Status setGpuProfile(bool enable) { return setU32(NVVFX_TURBO_GPU_PROFILE, enable ? 1u : 0u); }

    NvCV_Status load() { return NvVFX_Load(handle_); }
    NvCV_Status run(bool async = true) { return NvVFX_Run(handle_, async ? 1 : 0); }

    float lastRunMs() const {
        float ms = 0.0f;
        return getF32(NVVFX_TURBO_LAST_RUN_MS, ms) == NVCV_SUCCESS ? ms : 0.0f;
    }
    uint32_t activeFlowResolution() const {
        uint32_t res = 540;
        return getU32(NVVFX_TURBO_ACTIVE_FLOW_RESOLUTION, res) == NVCV_SUCCESS ? res : 540;
    }

    NvVFX_Handle native() const { return handle_; }
    explicit operator bool() const { return handle_ != nullptr; }

private:
    NvVFX_Handle handle_ = nullptr;
};

} // namespace nv_turbo
