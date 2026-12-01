#include "vfg_flow_scale.h"
#include "vfg_ampere_compat.h"
#include "../common/sha256_win.h"

#include <array>
#include <atomic>
#include <cstdlib>
#include <cstring>
#include <mutex>

namespace nv_turbo {
namespace detail {
struct VfgFlowScaleState {
    HMODULE module = nullptr;
    uint8_t* immAddr = nullptr;
    uint32_t originalValue = VfgFlowScalePatch::kDefaultResolution;
    uint32_t appliedValue = VfgFlowScalePatch::kDefaultResolution;
    unsigned leases = 0;

    ~VfgFlowScaleState() {
        if (module) FreeLibrary(module);
    }
};
} // namespace detail

namespace {
std::mutex gFlowPatchMutex;
std::atomic<std::shared_ptr<detail::VfgFlowScaleState>> gActiveFlowPatch;
std::atomic<bool> gFlowPatchPoisoned = false;

bool fail(std::string& why, const char* msg) {
    why = msg;
    return false;
}

bool writeImmediate(uint8_t* immAddr, uint32_t expected, uint32_t desired) {
    uint32_t current = 0;
    std::memcpy(&current, immAddr, sizeof(current));
    if (current != expected) return false;
    DWORD prior = 0;
    if (!VirtualProtect(immAddr, sizeof(uint32_t), PAGE_EXECUTE_READWRITE, &prior)) return false;
    std::memcpy(immAddr, &desired, sizeof(desired));
    DWORD ignored = 0;
    bool restored = false;
    for (unsigned attempt = 0; attempt < 3 && !restored; ++attempt) {
        restored = VirtualProtect(immAddr, sizeof(uint32_t), prior, &ignored) != FALSE;
    }
    FlushInstructionCache(GetCurrentProcess(), immAddr - 4, 8);
    uint32_t verify = 0;
    std::memcpy(&verify, immAddr, sizeof(verify));
    if (!restored) gFlowPatchPoisoned = true;
    return restored && verify == desired;
}
} // namespace

void setVfgRuntimeEnv(const char* name, const char* value) {
    const char* v = value ? value : "";
    _putenv_s(name, v);
    SetEnvironmentVariableA(name, *v ? v : nullptr);
    if (HMODULE ucrt = GetModuleHandleW(L"ucrtbase.dll")) {
        using PutEnvFn = errno_t(__cdecl*)(const char*, const char*);
        if (auto fn = reinterpret_cast<PutEnvFn>(GetProcAddress(ucrt, "_putenv_s"))) {
            fn(name, v);
        }
    }
}

VfgFlowScalePatch::~VfgFlowScalePatch() { reset(); }
bool VfgFlowScalePatch::restoreUncertain() { return gFlowPatchPoisoned.load(); }

bool VfgFlowScalePatch::apply(HMODULE vfgModule, uint32_t targetResolution, std::string& reason) {
    reason.clear();
    if (!validHighResolution(targetResolution)) {
        return fail(reason, "unsupported VFG High flow resolution (expected 540/480/448/416/384)");
    }
    if (targetResolution == kDefaultResolution) {
        reset();
        activeResolution_ = kDefaultResolution;
        return true;
    }
    if (state_) {
        if (activeResolution_ == targetResolution) return true;
        if (!reset()) return fail(reason, "failed to reset prior VFG High flow scale override");
    }

    std::lock_guard lock(gFlowPatchMutex);
    if (gFlowPatchPoisoned) return fail(reason, "previous VFG High flow override restoration failed; restart required");

    if (auto existing = gActiveFlowPatch.load()) {
        if (existing->module != vfgModule || existing->appliedValue != targetResolution) {
            return fail(reason, "another VFG High session holds a different flow resolution");
        }
        ++existing->leases;
        state_ = std::move(existing);
        activeResolution_ = targetResolution;
        return true;
    }

    std::array<wchar_t, 32768> path{};
    if (!vfgModule || !GetModuleFileNameW(vfgModule, path.data(), DWORD(path.size()))) {
        return fail(reason, "VFG module path unavailable");
    }
    FileIdentity identity;
    std::string idErr;
    if (!computeFileIdentity(path.data(), identity, idErr) ||
        identity.sizeBytes != VfgAmpereCompat::kKnownSize ||
        identity.sha256Upper != VfgAmpereCompat::kKnownSha256) {
        return fail(reason, "VFG High flow scale does not recognize this DLL version; keeping default 540p");
    }

    auto* base = reinterpret_cast<uint8_t*>(vfgModule);
    const auto* dos = reinterpret_cast<const IMAGE_DOS_HEADER*>(base);
    if (dos->e_magic != IMAGE_DOS_SIGNATURE) return fail(reason, "invalid DOS header");
    const auto* nt = reinterpret_cast<const IMAGE_NT_HEADERS64*>(base + dos->e_lfanew);
    if (nt->Signature != IMAGE_NT_SIGNATURE ||
        uint64_t(kPatchRva) + 8u > nt->OptionalHeader.SizeOfImage) {
        return fail(reason, "VFG High patch RVA out of mapped image bounds");
    }

    // Verify exact instruction bytes: C7 44 24 54 1C 02 00 00 (mov dword ptr [rsp+54h], 21Ch)
    static constexpr uint8_t kExpectedInstr[8] = {0xC7, 0x44, 0x24, 0x54, 0x1C, 0x02, 0x00, 0x00};
    uint8_t* instrAddr = base + kPatchRva;
    if (std::memcmp(instrAddr, kExpectedInstr, sizeof(kExpectedInstr)) != 0) {
        return fail(reason, "VFG High instruction signature mismatch; keeping default 540p");
    }

    auto state = std::make_shared<detail::VfgFlowScaleState>();
    if (!GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS,
                            reinterpret_cast<LPCWSTR>(vfgModule), &state->module)) {
        return fail(reason, "cannot retain VFG module ownership");
    }
    state->immAddr = instrAddr + 4;
    state->originalValue = kDefaultResolution;
    state->appliedValue = targetResolution;

    if (!writeImmediate(state->immAddr, state->originalValue, targetResolution)) {
        return fail(reason, "failed to apply process-local VFG High flow resolution override");
    }

    state->leases = 1;
    gActiveFlowPatch.store(state);
    state_ = std::move(state);
    activeResolution_ = targetResolution;
    return true;
}

bool VfgFlowScalePatch::reset() {
    if (!state_) {
        activeResolution_ = kDefaultResolution;
        return !gFlowPatchPoisoned.load();
    }
    std::lock_guard lock(gFlowPatchMutex);
    auto state = std::move(state_);
    activeResolution_ = kDefaultResolution;
    if (--state->leases > 0) return !gFlowPatchPoisoned.load();

    const bool ok = writeImmediate(state->immAddr, state->appliedValue, state->originalValue);
    if (ok) gActiveFlowPatch.store({});
    else gFlowPatchPoisoned = true;
    return ok && !gFlowPatchPoisoned.load();
}

} // namespace nv_turbo
