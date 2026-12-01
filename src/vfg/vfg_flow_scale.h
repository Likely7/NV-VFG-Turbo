#pragma once

// Reversible, SHA-256 + 8-byte opcode-verified process-local runtime override
// for nvVFXVideoFrameGeneration.dll High (Mode=2, dim32) flow short-edge (RVA 0x25019).
// Never modifies any DLL bytes on disk; default 540p performs zero memory writes.

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <Windows.h>
#include <cstdint>
#include <memory>
#include <string>

namespace nv_turbo {
namespace detail { struct VfgFlowScaleState; }

class VfgFlowScalePatch {
public:
    static constexpr uint32_t kDefaultResolution = 540;
    static constexpr uint32_t kPatchRva = 0x25019;

    VfgFlowScalePatch() = default;
    ~VfgFlowScalePatch();
    VfgFlowScalePatch(const VfgFlowScalePatch&) = delete;
    VfgFlowScalePatch& operator=(const VfgFlowScalePatch&) = delete;

    static bool validHighResolution(uint32_t res) {
        return res == 540u || res == 480u || res == 448u || res == 416u || res == 384u;
    }
    static bool validMediumResolution(uint32_t res) {
        return res == 540u || res == 720u || res == 864u || res == 1080u;
    }

    bool apply(HMODULE vfgModule, uint32_t targetResolution, std::string& reason);
    bool reset();
    bool active() const { return bool(state_); }
    uint32_t activeResolution() const { return activeResolution_; }
    static bool restoreUncertain();

private:
    std::shared_ptr<detail::VfgFlowScaleState> state_;
    uint32_t activeResolution_ = kDefaultResolution;
};

// Updates Win32 PEB, local CRT, and dynamic ucrtbase.dll _environ so
// nvVFXVideoFrameGeneration.dll's native getenv("FGX_LARGE_FLOW_RESOLUTION")
// always sees live changes.
void setVfgRuntimeEnv(const char* name, const char* value);

} // namespace nv_turbo
