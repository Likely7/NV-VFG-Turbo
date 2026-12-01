// Derived from Xchen991/RTX30-Broadcast-FrameGen (MIT, Copyright (c) 2026) with
// audited SHA-256 identity, named PE IAT discovery, bounded private fatbin copy,
// reference-counted session ownership, and verified IAT restoration.
// Never mutates any DLL bytes on disk.

#include "vfg_ampere_compat.h"
#include "../common/sha256_win.h"

#include <algorithm>
#include <atomic>
#include <cstring>
#include <mutex>

namespace nv_turbo {
namespace {
constexpr size_t kMaxFatbin = 32u * 1024u * 1024u;

template <class T>
T getPod(std::span<const std::byte> s, size_t p) {
    T v{};
    std::memcpy(&v, s.data() + p, sizeof(v));
    return v;
}
template <class T>
void putPod(std::vector<std::byte>& s, size_t p, T v) {
    std::memcpy(s.data() + p, &v, sizeof(v));
}
bool fits(size_t p, size_t n, size_t size) { return p <= size && n <= size - p; }
bool bad(std::string& why, const char* text) { why = text; return false; }

bool readCString(std::span<const std::byte> s, size_t p, std::string& out) {
    if (!fits(p, 1, s.size())) return false;
    const auto n = std::min(size_t(256), s.size() - p);
    const auto* start = reinterpret_cast<const char*>(s.data() + p);
    const auto* end = static_cast<const char*>(std::memchr(start, 0, n));
    if (!end) return false;
    out.assign(start, end);
    return true;
}

bool safeCopy(void* dst, const void* src, size_t bytes) {
    __try {
        std::memcpy(dst, src, bytes);
        return true;
    } __except (EXCEPTION_EXECUTE_HANDLER) {
        return false;
    }
}

constexpr int reportedAttribute(int value, int attribute, int device, int selectedDevice, int result) {
    return !result && attribute == 76 && device == selectedDevice && value == 6 ? 9 : value;
}
constexpr bool shouldRetargetContext(int currentDevice, int selectedDevice, int result) {
    return !result && currentDevice == selectedDevice;
}
} // namespace

bool retargetVfgFatbin(std::span<const std::byte> input, std::vector<std::byte>& output,
                       VfgFatbinChanges& changed, std::string& why) {
    output.clear();
    changed = {};
    why.clear();
    if (input.size() < 16 || input.size() > kMaxFatbin) return bad(why, "fatbin length outside bounded range");
    if (getPod<uint32_t>(input, 0) != 0xBA55ED50 || getPod<uint16_t>(input, 4) != 1 || getPod<uint16_t>(input, 6) != 16)
        return bad(why, "unknown fatbin header");
    if (getPod<uint64_t>(input, 8) != input.size() - 16) return bad(why, "fatbin payload length mismatch");

    std::vector<std::byte> copy(input.begin(), input.end());
    size_t p = 16;
    unsigned entries = 0;
    while (p < input.size()) {
        if (++entries > 4096 || !fits(p, 64, input.size())) return bad(why, "truncated fatbin entry");
        const auto kind = getPod<uint16_t>(input, p);
        const auto version = getPod<uint16_t>(input, p + 2);
        const auto header = getPod<uint32_t>(input, p + 4);
        const auto bytes = getPod<uint64_t>(input, p + 8);
        if ((kind != 1 && kind != 2) || version != 0x101 || header < 64 || header > 4096 || (header % 8) != 0 ||
            !fits(p, header, input.size()) || bytes > input.size() - p - header || !bytes)
            return bad(why, "invalid fatbin entry bounds or format");
        const auto sm = getPod<uint32_t>(input, p + 28);
        const size_t payload = p + header;
        if (sm == 89) {
            if (kind != 2 || header != 64 || bytes < 64 || getPod<uint32_t>(input, payload) != 0x464c457f ||
                getPod<uint8_t>(input, payload + 4) != 2 || getPod<uint8_t>(input, payload + 5) != 1 ||
                getPod<uint16_t>(input, payload + 18) != 190 || getPod<uint32_t>(input, payload + 48) != 0x00590559)
                return bad(why, "unrecognized SM89 CUDA ELF layout");
            putPod<uint32_t>(copy, p + 28, 86);
            putPod<uint32_t>(copy, payload + 48, 0x00560556);
            ++changed.containers;
            ++changed.elfFlags;
        }
        p = payload + static_cast<size_t>(bytes);
    }
    if (!entries) return bad(why, "empty fatbin");
    output = std::move(copy);
    return true;
}

bool findVfgCudaImports(std::span<const std::byte> image, std::array<uint32_t, 2>& slots, std::string& why) {
    slots = {};
    why.clear();
    if (image.size() < sizeof(IMAGE_DOS_HEADER) || getPod<uint16_t>(image, 0) != IMAGE_DOS_SIGNATURE)
        return bad(why, "invalid DOS header");
    const auto nt = getPod<uint32_t>(image, offsetof(IMAGE_DOS_HEADER, e_lfanew));
    if (!fits(nt, sizeof(IMAGE_NT_HEADERS64), image.size()) || getPod<uint32_t>(image, nt) != IMAGE_NT_SIGNATURE)
        return bad(why, "invalid PE header");
    const auto h = getPod<IMAGE_NT_HEADERS64>(image, nt);
    if (h.FileHeader.Machine != IMAGE_FILE_MACHINE_AMD64 || h.OptionalHeader.Magic != IMAGE_NT_OPTIONAL_HDR64_MAGIC ||
        h.OptionalHeader.SizeOfImage != image.size() || h.OptionalHeader.NumberOfRvaAndSizes <= IMAGE_DIRECTORY_ENTRY_IMPORT)
        return bad(why, "unsupported mapped PE");
    const auto dir = h.OptionalHeader.DataDirectory[IMAGE_DIRECTORY_ENTRY_IMPORT];
    if (dir.Size < sizeof(IMAGE_IMPORT_DESCRIPTOR) || !fits(dir.VirtualAddress, dir.Size, image.size()))
        return bad(why, "invalid import directory");

    bool terminated = false;
    for (size_t offset = 0; fits(offset, sizeof(IMAGE_IMPORT_DESCRIPTOR), dir.Size); offset += sizeof(IMAGE_IMPORT_DESCRIPTOR)) {
        const auto d = getPod<IMAGE_IMPORT_DESCRIPTOR>(image, dir.VirtualAddress + offset);
        if (!d.Name && !d.FirstThunk && !d.OriginalFirstThunk) { terminated = true; break; }
        std::string name;
        if (!readCString(image, d.Name, name)) return bad(why, "invalid import name");
        std::transform(name.begin(), name.end(), name.begin(),
                       [](unsigned char c) { return char(c >= 'A' && c <= 'Z' ? c + 32 : c); });
        if (name != "nvcuda.dll") continue;
        if (!d.OriginalFirstThunk || !d.FirstThunk || (d.FirstThunk % alignof(void*)) != 0)
            return bad(why, "missing or unaligned named CUDA thunks");
        bool end = false;
        for (size_t i = 0; i < 65536; ++i) {
            const size_t original = size_t(d.OriginalFirstThunk) + i * 8;
            const size_t iat = size_t(d.FirstThunk) + i * 8;
            if (!fits(original, 8, image.size()) || !fits(iat, 8, image.size())) return bad(why, "truncated CUDA thunks");
            const auto value = getPod<uint64_t>(image, original);
            if (!value) { end = true; break; }
            if (value & IMAGE_ORDINAL_FLAG64) continue;
            if (value > UINT32_MAX || !readCString(image, size_t(value) + 2, name)) return bad(why, "invalid CUDA function name");
            const int index = name == "cuDeviceGetAttribute" ? 0 : name == "cuModuleLoadData" ? 1 : -1;
            if (index < 0) continue;
            if (slots[size_t(index)]) return bad(why, "ambiguous CUDA import");
            slots[size_t(index)] = uint32_t(iat);
        }
        if (!end) return bad(why, "unterminated CUDA imports");
    }
    if (!terminated || !slots[0] || !slots[1]) return bad(why, "required CUDA imports not unique");
    return true;
}

namespace detail {
struct VfgAmpereState {
    using AttributeFn = int(__stdcall*)(int*, int, int);
    using LoadFn = int(__stdcall*)(void**, const void*);
    using ContextDeviceFn = int(__stdcall*)(int*);

    HMODULE module = nullptr;
    HMODULE driver = nullptr;
    AttributeFn attribute = nullptr;
    LoadFn load = nullptr;
    ContextDeviceFn contextDevice = nullptr;
    int device = -1;
    unsigned leases = 0;
    struct Slot {
        void** pointer = nullptr;
        void* original = nullptr;
        void* hook = nullptr;
        DWORD protection = 0;
        bool changed = false;
    };
    std::array<Slot, 2> slots{};
    std::atomic<unsigned> patchedLoads{0};
    std::atomic<unsigned> attributeSpoofs{0};
    std::atomic<unsigned> rejectedLoads{0};

    ~VfgAmpereState() {
        if (module) FreeLibrary(module);
        if (driver) FreeLibrary(driver);
    }
};
} // namespace detail

namespace {
std::mutex gLeaseMutex;
std::atomic<std::shared_ptr<detail::VfgAmpereState>> gActiveState;
std::atomic<bool> gPoisoned = false;

int __stdcall Hook_cuDeviceGetAttribute(int* value, int attribute, int device) {
    auto state = gActiveState.load();
    if (!state) return 3;
    const int result = state->attribute(value, attribute, device);
    if (!result && value) {
        const int reported = reportedAttribute(*value, attribute, device, state->device, result);
        if (reported != *value) {
            *value = reported;
            ++state->attributeSpoofs;
        }
    }
    return result;
}

int __stdcall Hook_cuModuleLoadData(void** module, const void* image) {
    auto state = gActiveState.load();
    if (!state) return 3;
    int currentDevice = -1;
    const int ctxRes = state->contextDevice(&currentDevice);
    if (!shouldRetargetContext(currentDevice, state->device, ctxRes)) return state->load(module, image);
    uint32_t magic = 0;
    if (!image) return state->load(module, image);
    if (!safeCopy(&magic, image, 4)) { ++state->rejectedLoads; return 200; }
    if (magic != 0xBA55ED50) return state->load(module, image);
    try {
        std::array<std::byte, 16> header{};
        if (!safeCopy(header.data(), image, header.size())) return 200;
        const auto payload = getPod<uint64_t>(header, 8);
        if (payload > kMaxFatbin - 16) { ++state->rejectedLoads; return 200; }
        std::vector<std::byte> original(static_cast<size_t>(payload) + 16), copy;
        if (!safeCopy(original.data(), image, original.size())) { ++state->rejectedLoads; return 200; }
        VfgFatbinChanges changes;
        std::string why;
        if (!retargetVfgFatbin(original, copy, changes, why)) { ++state->rejectedLoads; return 200; }
        if (!changes.containers) return state->load(module, image);
        const int res = state->load(module, copy.data());
        ++state->patchedLoads;
        return res;
    } catch (...) {
        ++state->rejectedLoads;
        return 2;
    }
}

bool changeSlot(detail::VfgAmpereState::Slot& slot, bool restore) {
    DWORD prior = 0;
    if (!VirtualProtect(slot.pointer, sizeof(void*), PAGE_READWRITE, &prior)) return false;
    if (!slot.protection) slot.protection = prior;
    void* expected = restore ? slot.hook : slot.original;
    void* desired = restore ? slot.original : slot.hook;
    const bool changed = InterlockedCompareExchangePointer(slot.pointer, desired, expected) == expected;
    if (changed) slot.changed = !restore;
    DWORD ignored = 0;
    bool protectedAgain = false;
    for (unsigned attempt = 0; attempt < 3 && !protectedAgain; ++attempt)
        protectedAgain = VirtualProtect(slot.pointer, sizeof(void*), slot.protection, &ignored) != FALSE;
    MEMORY_BASIC_INFORMATION actual{};
    protectedAgain = protectedAgain && VirtualQuery(slot.pointer, &actual, sizeof(actual)) && actual.Protect == slot.protection;
    const bool equal = *slot.pointer == desired;
    if (!protectedAgain) gPoisoned = true;
    return changed && protectedAgain && equal;
}

bool restoreSlots(detail::VfgAmpereState& state) {
    bool okay = true;
    for (auto it = state.slots.rbegin(); it != state.slots.rend(); ++it)
        if (it->changed && !changeSlot(*it, true)) okay = false;
    if (!okay) gPoisoned = true;
    return okay && !gPoisoned;
}
} // namespace

VfgAmpereCompat::~VfgAmpereCompat() { reset(); }
bool VfgAmpereCompat::restoreUncertain() { return gPoisoned.load(); }

bool VfgAmpereCompat::install(HMODULE module, HMODULE cuda, int device, std::string& why) {
    if (state_) return bad(why, "compatibility lease already held");
    std::lock_guard lock(gLeaseMutex);
    if (gPoisoned) return bad(why, "previous VFG import restoration failed; restart required");
    if (auto existing = gActiveState.load()) {
        if (existing->module != module || existing->driver != cuda || existing->device != device)
            return bad(why, "another VFG device owns compatibility");
        ++existing->leases;
        state_ = std::move(existing);
        return true;
    }
    std::array<wchar_t, 32768> path{};
    if (!module || !cuda || !GetModuleFileNameW(module, path.data(), DWORD(path.size())))
        return bad(why, "VFG module path unavailable");
    FileIdentity identity;
    std::string idErr;
    if (!computeFileIdentity(path.data(), identity, idErr) ||
        identity.sizeBytes != kKnownSize || identity.sha256Upper != kKnownSha256)
        return bad(why, "RTX 30 VFG compatibility does not recognize this DLL version; native paths unchanged");

    auto state = std::make_shared<detail::VfgAmpereState>();
    if (!GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS, reinterpret_cast<LPCWSTR>(module), &state->module) ||
        !GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS, reinterpret_cast<LPCWSTR>(cuda), &state->driver))
        return bad(why, "cannot retain VFG/CUDA module ownership");

    state->device = device;
    state->attribute = reinterpret_cast<detail::VfgAmpereState::AttributeFn>(GetProcAddress(cuda, "cuDeviceGetAttribute"));
    state->load = reinterpret_cast<detail::VfgAmpereState::LoadFn>(GetProcAddress(cuda, "cuModuleLoadData"));
    state->contextDevice = reinterpret_cast<detail::VfgAmpereState::ContextDeviceFn>(GetProcAddress(cuda, "cuCtxGetDevice"));
    if (!state->attribute || !state->load || !state->contextDevice) return bad(why, "required CUDA exports missing");

    auto* bytes = reinterpret_cast<const std::byte*>(module);
    const auto* dos = reinterpret_cast<const IMAGE_DOS_HEADER*>(module);
    const auto* nt = reinterpret_cast<const IMAGE_NT_HEADERS64*>(bytes + dos->e_lfanew);
    std::array<uint32_t, 2> imports{};
    if (!findVfgCudaImports({bytes, nt->OptionalHeader.SizeOfImage}, imports, why)) return false;

    const std::array<void*, 2> original = {reinterpret_cast<void*>(state->attribute), reinterpret_cast<void*>(state->load)};
    const std::array<void*, 2> hooks = {reinterpret_cast<void*>(Hook_cuDeviceGetAttribute), reinterpret_cast<void*>(Hook_cuModuleLoadData)};
    for (size_t i = 0; i < 2; ++i) {
        auto& slot = state->slots[i];
        slot.pointer = reinterpret_cast<void**>(reinterpret_cast<std::byte*>(module) + imports[i]);
        slot.original = original[i];
        slot.hook = hooks[i];
        if (*slot.pointer != slot.original) return bad(why, "VFG CUDA import already redirected");
    }

    gActiveState.store(state);
    for (auto& slot : state->slots) {
        if (!changeSlot(slot, false)) {
            if (restoreSlots(*state)) gActiveState.store({});
            return bad(why, "cannot install VFG compatibility imports");
        }
    }
    state->leases = 1;
    state_ = std::move(state);
    return true;
}

bool VfgAmpereCompat::reset() {
    if (!state_) return !gPoisoned;
    std::lock_guard lock(gLeaseMutex);
    auto state = std::move(state_);
    if (--state->leases) return !gPoisoned;
    const bool okay = restoreSlots(*state);
    if (okay) gActiveState.store({});
    return okay;
}

} // namespace nv_turbo
