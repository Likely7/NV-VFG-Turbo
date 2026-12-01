#pragma once

// Reversible, SHA-256 audited RTX 30 (SM86 Ampere) runtime compatibility for
// nvVFXVideoFrameGeneration.dll (retains 100% original NVIDIA disk signature).

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <Windows.h>
#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <vector>

namespace nv_turbo {

constexpr bool vfgNativeArch(int major, int minor) {
    return (major == 8 && minor == 9) || major >= 12;
}
constexpr bool vfgAmpereArch(int major, int minor) {
    return major == 8 && minor == 6;
}

struct VfgFatbinChanges {
    unsigned containers = 0;
    unsigned elfFlags = 0;
};

bool retargetVfgFatbin(std::span<const std::byte> input, std::vector<std::byte>& output,
                       VfgFatbinChanges& changed, std::string& why);
bool findVfgCudaImports(std::span<const std::byte> image, std::array<uint32_t, 2>& slots, std::string& why);

namespace detail { struct VfgAmpereState; }

class VfgAmpereCompat {
public:
    static constexpr uint64_t kKnownSize = 207321712;
    static constexpr const char* kKnownSha256 = "270CF4FFF9329908F9770D306CB51B910EE04323AF5520CD02A98A2E22ABA795";

    VfgAmpereCompat() = default;
    ~VfgAmpereCompat();
    VfgAmpereCompat(const VfgAmpereCompat&) = delete;
    VfgAmpereCompat& operator=(const VfgAmpereCompat&) = delete;

    bool install(HMODULE vfg, HMODULE cuda, int selectedDevice, std::string& reason);
    bool reset();
    bool installed() const { return bool(state_); }
    static bool restoreUncertain();

private:
    std::shared_ptr<detail::VfgAmpereState> state_;
};

} // namespace nv_turbo
