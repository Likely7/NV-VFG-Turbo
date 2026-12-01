#pragma once

// Minimal zero-dependency dynamic CUDA Driver API declarations (loaded from nvcuda.dll).
// No CUDA Toolkit installation is required to compile NV-VFG-Turbo!

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <Windows.h>
#include <cstddef>
#include <cstdint>

namespace nv_turbo {

using CUresult = int;
using CUdevice = int;
using CUdeviceptr = uint64_t;
using CUcontext = void*;
using CUstream = void*;
using CUevent = void*;
using CUexternalMemory = void*;
using CUexternalSemaphore = void*;

inline constexpr CUresult kCudaSuccess = 0;
inline constexpr int kCuDevAttrComputeMajor = 75;
inline constexpr int kCuDevAttrComputeMinor = 76;
inline constexpr unsigned int kCuEventDefault = 0x0;
inline constexpr unsigned int kCuEventDisableTiming = 0x2;
inline constexpr unsigned int kCuStreamNonBlocking = 0x1;

// External memory / semaphore descriptor structs matching CUDA Driver ABI (x64).
enum CUexternalMemoryHandleType : int {
    kCuExtMemHandleTypeD3D12Resource = 5,
};

enum CUexternalSemaphoreHandleType : int {
    kCuExtSemHandleTypeD3D12Fence = 5,
};

struct CUDA_EXTERNAL_MEMORY_HANDLE_DESC {
    CUexternalMemoryHandleType type;
    union {
        int fd;
        struct {
            void* handle;
            const void* name;
        } win32;
        const void* nvSciBufObject;
    } handle;
    unsigned long long size;
    unsigned int flags;
    unsigned int reserved[16];
};

struct CUDA_EXTERNAL_MEMORY_BUFFER_DESC {
    unsigned long long offset;
    unsigned long long size;
    unsigned int flags;
    unsigned int reserved[16];
};

struct CUDA_EXTERNAL_SEMAPHORE_HANDLE_DESC {
    CUexternalSemaphoreHandleType type;
    union {
        int fd;
        struct {
            void* handle;
            const void* name;
        } win32;
        const void* nvSciSyncObj;
    } handle;
    unsigned int flags;
    unsigned int reserved[16];
};

struct CUDA_EXTERNAL_SEMAPHORE_SIGNAL_PARAMS {
    struct {
        struct { unsigned long long value; } fence;
        union { void* fence; unsigned long long reserved; } nvSciSync;
        struct { unsigned long long key; } keyedMutex;
        unsigned int reserved[12];
    } params;
    unsigned int flags;
    unsigned int reserved[16];
};

struct CUDA_EXTERNAL_SEMAPHORE_WAIT_PARAMS {
    struct {
        struct { unsigned long long value; } fence;
        union { void* fence; unsigned long long reserved; } nvSciSync;
        struct { unsigned long long key; unsigned int timeoutMs; } keyedMutex;
        unsigned int reserved[10];
    } params;
    unsigned int flags;
    unsigned int reserved[16];
};

struct CudaDriverApi {
    HMODULE module = nullptr;

    CUresult(__stdcall* cuInit)(unsigned int) = nullptr;
    CUresult(__stdcall* cuDeviceGetCount)(int*) = nullptr;
    CUresult(__stdcall* cuDeviceGet)(CUdevice*, int) = nullptr;
    CUresult(__stdcall* cuDeviceGetLuid)(char*, unsigned int*, CUdevice) = nullptr;
    CUresult(__stdcall* cuDeviceGetAttribute)(int*, int, CUdevice) = nullptr;
    CUresult(__stdcall* cuCtxGetDevice)(CUdevice*) = nullptr;
    CUresult(__stdcall* cuCtxGetCurrent)(CUcontext*) = nullptr;
    CUresult(__stdcall* cuDevicePrimaryCtxRetain)(CUcontext*, CUdevice) = nullptr;
    CUresult(__stdcall* cuDevicePrimaryCtxRelease)(CUdevice) = nullptr;
    CUresult(__stdcall* cuCtxPushCurrent)(CUcontext) = nullptr;
    CUresult(__stdcall* cuCtxPopCurrent)(CUcontext*) = nullptr;
    CUresult(__stdcall* cuCtxCreate_v2)(CUcontext*, unsigned int, CUdevice) = nullptr;
    CUresult(__stdcall* cuCtxDestroy)(CUcontext) = nullptr;
    CUresult(__stdcall* cuStreamCreate)(CUstream*, unsigned int) = nullptr;
    CUresult(__stdcall* cuStreamDestroy)(CUstream) = nullptr;
    CUresult(__stdcall* cuStreamSynchronize)(CUstream) = nullptr;
    CUresult(__stdcall* cuEventCreate)(CUevent*, unsigned int) = nullptr;
    CUresult(__stdcall* cuEventRecord)(CUevent, CUstream) = nullptr;
    CUresult(__stdcall* cuEventSynchronize)(CUevent) = nullptr;
    CUresult(__stdcall* cuEventQuery)(CUevent) = nullptr;
    CUresult(__stdcall* cuEventElapsedTime)(float*, CUevent, CUevent) = nullptr;
    CUresult(__stdcall* cuEventDestroy)(CUevent) = nullptr;
    CUresult(__stdcall* cuImportExternalMemory)(CUexternalMemory*, const CUDA_EXTERNAL_MEMORY_HANDLE_DESC*) = nullptr;
    CUresult(__stdcall* cuExternalMemoryGetMappedBuffer)(CUdeviceptr*, CUexternalMemory, const CUDA_EXTERNAL_MEMORY_BUFFER_DESC*) = nullptr;
    CUresult(__stdcall* cuDestroyExternalMemory)(CUexternalMemory) = nullptr;
    CUresult(__stdcall* cuMemFree)(CUdeviceptr) = nullptr;
    CUresult(__stdcall* cuImportExternalSemaphore)(CUexternalSemaphore*, const CUDA_EXTERNAL_SEMAPHORE_HANDLE_DESC*) = nullptr;
    CUresult(__stdcall* cuDestroyExternalSemaphore)(CUexternalSemaphore) = nullptr;
    CUresult(__stdcall* cuWaitExternalSemaphoresAsync)(const CUexternalSemaphore*, const CUDA_EXTERNAL_SEMAPHORE_WAIT_PARAMS*, unsigned int, CUstream) = nullptr;
    CUresult(__stdcall* cuSignalExternalSemaphoresAsync)(const CUexternalSemaphore*, const CUDA_EXTERNAL_SEMAPHORE_SIGNAL_PARAMS*, unsigned int, CUstream) = nullptr;

    bool load();
    bool loaded() const { return module != nullptr; }
    bool queryComputeCapability(int deviceIndex, int& major, int& minor) const;
    bool findDeviceByLuid(LUID luid, CUdevice& outDevice, int& major, int& minor) const;
};

} // namespace nv_turbo
