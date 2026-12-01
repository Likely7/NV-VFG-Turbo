#include "cuda_dyn.h"
#include <cstring>

namespace nv_turbo {

namespace {
template <typename Fn>
bool bindSym(HMODULE mod, const char* name, Fn& out) {
    out = reinterpret_cast<Fn>(GetProcAddress(mod, name));
    return out != nullptr;
}
} // namespace

bool CudaDriverApi::load() {
    if (module) return true;
    module = LoadLibraryExW(L"nvcuda.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
    if (!module) return false;

    bool ok = true;
    ok &= bindSym(module, "cuInit", cuInit);
    ok &= bindSym(module, "cuDeviceGetCount", cuDeviceGetCount);
    ok &= bindSym(module, "cuDeviceGet", cuDeviceGet);
    ok &= bindSym(module, "cuDeviceGetLuid", cuDeviceGetLuid);
    ok &= bindSym(module, "cuDeviceGetAttribute", cuDeviceGetAttribute);
    ok &= bindSym(module, "cuCtxGetDevice", cuCtxGetDevice);
    ok &= bindSym(module, "cuCtxGetCurrent", cuCtxGetCurrent);
    ok &= bindSym(module, "cuDevicePrimaryCtxRetain", cuDevicePrimaryCtxRetain);
    ok &= bindSym(module, "cuDevicePrimaryCtxRelease_v2", cuDevicePrimaryCtxRelease) ||
          bindSym(module, "cuDevicePrimaryCtxRelease", cuDevicePrimaryCtxRelease);
    ok &= bindSym(module, "cuCtxPushCurrent_v2", cuCtxPushCurrent) ||
          bindSym(module, "cuCtxPushCurrent", cuCtxPushCurrent);
    ok &= bindSym(module, "cuCtxPopCurrent_v2", cuCtxPopCurrent) ||
          bindSym(module, "cuCtxPopCurrent", cuCtxPopCurrent);
    bindSym(module, "cuCtxCreate_v2", cuCtxCreate_v2);
    ok &= bindSym(module, "cuCtxDestroy_v2", cuCtxDestroy) ||
          bindSym(module, "cuCtxDestroy", cuCtxDestroy);
    ok &= bindSym(module, "cuStreamCreate", cuStreamCreate);
    ok &= bindSym(module, "cuStreamDestroy_v2", cuStreamDestroy) ||
          bindSym(module, "cuStreamDestroy", cuStreamDestroy);
    ok &= bindSym(module, "cuStreamSynchronize", cuStreamSynchronize);
    ok &= bindSym(module, "cuEventCreate", cuEventCreate);
    ok &= bindSym(module, "cuEventRecord", cuEventRecord);
    ok &= bindSym(module, "cuEventSynchronize", cuEventSynchronize);
    ok &= bindSym(module, "cuEventQuery", cuEventQuery);
    ok &= bindSym(module, "cuEventElapsedTime", cuEventElapsedTime);
    ok &= bindSym(module, "cuEventDestroy_v2", cuEventDestroy) ||
          bindSym(module, "cuEventDestroy", cuEventDestroy);
    ok &= bindSym(module, "cuImportExternalMemory", cuImportExternalMemory);
    ok &= bindSym(module, "cuExternalMemoryGetMappedBuffer", cuExternalMemoryGetMappedBuffer);
    ok &= bindSym(module, "cuDestroyExternalMemory", cuDestroyExternalMemory);
    ok &= bindSym(module, "cuMemFree_v2", cuMemFree) || bindSym(module, "cuMemFree", cuMemFree);
    ok &= bindSym(module, "cuImportExternalSemaphore", cuImportExternalSemaphore);
    ok &= bindSym(module, "cuDestroyExternalSemaphore", cuDestroyExternalSemaphore);
    ok &= bindSym(module, "cuWaitExternalSemaphoresAsync", cuWaitExternalSemaphoresAsync);
    ok &= bindSym(module, "cuSignalExternalSemaphoresAsync", cuSignalExternalSemaphoresAsync);

    if (!ok || cuInit(0) != kCudaSuccess) {
        FreeLibrary(module);
        module = nullptr;
        return false;
    }
    return true;
}

bool CudaDriverApi::queryComputeCapability(int deviceIndex, int& major, int& minor) const {
    major = minor = 0;
    if (!module) return false;
    int count = 0;
    if (cuDeviceGetCount(&count) != kCudaSuccess || deviceIndex < 0 || deviceIndex >= count) return false;
    CUdevice dev = 0;
    if (cuDeviceGet(&dev, deviceIndex) != kCudaSuccess) return false;
    return cuDeviceGetAttribute(&major, kCuDevAttrComputeMajor, dev) == kCudaSuccess &&
           cuDeviceGetAttribute(&minor, kCuDevAttrComputeMinor, dev) == kCudaSuccess;
}

bool CudaDriverApi::findDeviceByLuid(LUID luid, CUdevice& outDevice, int& major, int& minor) const {
    outDevice = 0;
    major = minor = 0;
    if (!module) return false;
    int count = 0;
    if (cuDeviceGetCount(&count) != kCudaSuccess || count <= 0) return false;
    for (int i = 0; i < count; ++i) {
        CUdevice dev = 0;
        if (cuDeviceGet(&dev, i) != kCudaSuccess) continue;
        char devLuid[8]{};
        unsigned int nodeMask = 0;
        if (cuDeviceGetLuid(devLuid, &nodeMask, dev) != kCudaSuccess) continue;
        if (std::memcmp(devLuid, &luid, sizeof(luid)) == 0) {
            outDevice = dev;
            cuDeviceGetAttribute(&major, kCuDevAttrComputeMajor, dev);
            cuDeviceGetAttribute(&minor, kCuDevAttrComputeMinor, dev);
            return true;
        }
    }
    return false;
}

} // namespace nv_turbo
