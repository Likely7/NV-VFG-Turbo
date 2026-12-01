#pragma once

// Header-only C++20 RAII wrapper over nvsdk_ngx_vsr_turbo.h.

#include "nvsdk_ngx_vsr_turbo.h"
#include <filesystem>
#include <utility>

namespace nv_turbo {

class VsrFeature {
public:
    VsrFeature() = default;
    ~VsrFeature() { release(); }
    VsrFeature(const VsrFeature&) = delete;
    VsrFeature& operator=(const VsrFeature&) = delete;
    VsrFeature(VsrFeature&& o) noexcept : handle_(std::exchange(o.handle_, nullptr)) {}
    VsrFeature& operator=(VsrFeature&& o) noexcept {
        if (this != &o) { release(); handle_ = std::exchange(o.handle_, nullptr); }
        return *this;
    }

    NvVsr_Status create(NvVsr_Session session, ID3D12GraphicsCommandList* cmdList,
                        uint32_t inW = 0, uint32_t inH = 0, uint32_t outW = 0, uint32_t outH = 0) {
        release();
        NvVsr_FeatureDesc d{};
        d.structSize = sizeof(d);
        d.inputWidth = inW;
        d.inputHeight = inH;
        d.outputWidth = outW;
        d.outputHeight = outH;
        return NvVsr_CreateFeature(session, cmdList, &d, &handle_);
    }

    NvVsr_Status evaluate(ID3D12GraphicsCommandList* cmdList,
                          ID3D12Resource* input,
                          ID3D12Resource* output,
                          uint32_t qualityLevel,
                          float modelStrength = 1.0f,
                          NvVsr_Rect inRect = {},
                          NvVsr_Rect outRect = {}) const {
        NvVsr_EvalDesc e{};
        e.structSize = sizeof(e);
        e.input = input;
        e.output = output;
        e.inRect = inRect;
        e.outRect = outRect;
        e.qualityLevel = qualityLevel;
        e.modelStrength = modelStrength;
        return NvVsr_Evaluate(handle_, cmdList, &e);
    }

    void release() {
        if (handle_) {
            NvVsr_ReleaseFeature(handle_);
            handle_ = nullptr;
        }
    }

    NvVsr_Feature native() const { return handle_; }
    explicit operator bool() const { return handle_ != nullptr; }

private:
    NvVsr_Feature handle_ = nullptr;
};

class VsrSession {
public:
    VsrSession() = default;
    ~VsrSession() { destroy(); }
    VsrSession(const VsrSession&) = delete;
    VsrSession& operator=(const VsrSession&) = delete;
    VsrSession(VsrSession&& o) noexcept : session_(std::exchange(o.session_, nullptr)) {}
    VsrSession& operator=(VsrSession&& o) noexcept {
        if (this != &o) { destroy(); session_ = std::exchange(o.session_, nullptr); }
        return *this;
    }

    static bool queryCaps(const std::filesystem::path& vsrDir, NvVsr_Caps& outCaps) {
        outCaps = {};
        outCaps.structSize = sizeof(outCaps);
        return NvVsr_QueryCaps(vsrDir.empty() ? nullptr : vsrDir.c_str(), &outCaps) == NV_VSR_OK;
    }

    NvVsr_Status init(ID3D12Device* device,
                      const std::filesystem::path& vsr183Dir,
                      const std::filesystem::path& fallbackDir = {},
                      const std::filesystem::path& appDataDir = {}) {
        destroy();
        NvVsr_SessionDesc d{};
        d.structSize = sizeof(d);
        const std::wstring s1 = vsr183Dir.wstring();
        const std::wstring s2 = fallbackDir.wstring();
        const std::wstring s3 = appDataDir.wstring();
        d.vsr183Dir = s1.empty() ? nullptr : s1.c_str();
        d.fallbackRuntimeDir = s2.empty() ? nullptr : s2.c_str();
        d.appDataPath = s3.empty() ? nullptr : s3.c_str();
        return NvVsr_CreateSessionD3D12(device, &d, &session_);
    }

    void destroy() {
        if (session_) {
            NvVsr_DestroySession(session_);
            session_ = nullptr;
        }
    }

    NvVsr_Session native() const { return session_; }
    explicit operator bool() const { return session_ != nullptr; }

private:
    NvVsr_Session session_ = nullptr;
};

} // namespace nv_turbo
