#include "nv_vfg_turbo/nv_vfg_d3d12_bridge.h"
#include "../common/cuda_dyn.h"

#include <wrl/client.h>
#include <array>
#include <cstring>

using Microsoft::WRL::ComPtr;

namespace nv_turbo {

struct VfgD3D12Bridge::Impl {
    struct SharedBuf {
        ComPtr<ID3D12Resource> d3dBuf;
        CUexternalMemory extMem = nullptr;
        CUdeviceptr devPtr = 0;
        NvCVImage* nvcvImg = nullptr;
    };

    ID3D12Device* device = nullptr;
    ID3D12CommandQueue* queue = nullptr;
    VfgD3D12Config cfg{};
    CudaDriverApi cuda;
    NvCVImage_TurboTable nvcv{};

    CUdevice cuDevice = 0;
    CUcontext cuCtx = nullptr;
    CUstream cuStream = nullptr;
    bool retainedPrimary = false;

    D3D12_PLACED_SUBRESOURCE_FOOTPRINT footprint{};
    uint64_t bufBytes = 0;
    std::array<SharedBuf, 2> inputs{};
    SharedBuf output{};

    ComPtr<ID3D12Fence> fenceToCuda;
    ComPtr<ID3D12Fence> fenceToD3d;
    HANDLE cpuWaitEvent = nullptr;
    CUexternalSemaphore semToCuda = nullptr;
    CUexternalSemaphore semToD3d = nullptr;
    uint64_t fenceVal = 0;

    NvVFX_Handle vfg = nullptr;
    bool ready = false;

    bool createSharedBuffer(SharedBuf& b, int pixFmt, int compType, unsigned layout, std::string& err) {
        D3D12_HEAP_PROPERTIES heap{};
        heap.Type = D3D12_HEAP_TYPE_DEFAULT;
        D3D12_RESOURCE_DESC desc{};
        desc.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
        desc.Width = bufBytes;
        desc.Height = 1;
        desc.DepthOrArraySize = 1;
        desc.MipLevels = 1;
        desc.SampleDesc.Count = 1;
        desc.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
        desc.Flags = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;

        if (FAILED(device->CreateCommittedResource(&heap, D3D12_HEAP_FLAG_SHARED, &desc,
                                                   D3D12_RESOURCE_STATE_COMMON, nullptr, IID_PPV_ARGS(&b.d3dBuf)))) {
            err = "CreateCommittedResource(shared buffer) failed";
            return false;
        }
        HANDLE hShared = nullptr;
        if (FAILED(device->CreateSharedHandle(b.d3dBuf.Get(), nullptr, GENERIC_ALL, nullptr, &hShared)) || !hShared) {
            err = "CreateSharedHandle(buffer) failed";
            return false;
        }
        CUDA_EXTERNAL_MEMORY_HANDLE_DESC extDesc{};
        extDesc.type = kCuExtMemHandleTypeD3D12Resource;
        extDesc.handle.win32.handle = hShared;
        extDesc.size = bufBytes;
        extDesc.flags = 1u; // CUDA_EXTERNAL_MEMORY_DEDICATED
        const CUresult rImp = cuda.cuImportExternalMemory(&b.extMem, &extDesc);
        CloseHandle(hShared);
        if (rImp != kCudaSuccess) {
            err = "cuImportExternalMemory failed";
            return false;
        }
        CUDA_EXTERNAL_MEMORY_BUFFER_DESC mapDesc{};
        mapDesc.offset = 0;
        mapDesc.size = bufBytes;
        if (cuda.cuExternalMemoryGetMappedBuffer(&b.devPtr, b.extMem, &mapDesc) != kCudaSuccess) {
            err = "cuExternalMemoryGetMappedBuffer failed";
            return false;
        }
        if (nvcv.Create(1, 1, pixFmt, compType, layout, 1 /*GPU*/, 1, &b.nvcvImg) != NVCV_SUCCESS || !b.nvcvImg) {
            err = "NvCVImage_Create failed";
            return false;
        }
        nvcv.Dealloc(b.nvcvImg);
        if (nvcv.Init(b.nvcvImg, cfg.width, cfg.height, static_cast<int>(footprint.Footprint.RowPitch),
                      reinterpret_cast<void*>(b.devPtr), pixFmt, compType, layout, 1 /*GPU*/) != NVCV_SUCCESS) {
            err = "NvCVImage_Init failed";
            return false;
        }
        return true;
    }

    bool importFence(ID3D12Fence* f, CUexternalSemaphore& outSem, std::string& err) {
        HANDLE hShared = nullptr;
        if (FAILED(device->CreateSharedHandle(f, nullptr, GENERIC_ALL, nullptr, &hShared)) || !hShared) {
            err = "CreateSharedHandle(fence) failed";
            return false;
        }
        CUDA_EXTERNAL_SEMAPHORE_HANDLE_DESC desc{};
        desc.type = kCuExtSemHandleTypeD3D12Fence;
        desc.handle.win32.handle = hShared;
        const CUresult r = cuda.cuImportExternalSemaphore(&outSem, &desc);
        CloseHandle(hShared);
        if (r != kCudaSuccess) {
            err = "cuImportExternalSemaphore failed";
            return false;
        }
        return true;
    }

    void destroySharedBuffer(SharedBuf& b) {
        if (b.nvcvImg && nvcv.Destroy) {
            nvcv.Destroy(b.nvcvImg);
            b.nvcvImg = nullptr;
        }
        if (b.devPtr && cuda.cuMemFree) {
            cuda.cuMemFree(b.devPtr);
            b.devPtr = 0;
        }
        if (b.extMem && cuda.cuDestroyExternalMemory) {
            cuda.cuDestroyExternalMemory(b.extMem);
            b.extMem = nullptr;
        }
        b.d3dBuf.Reset();
    }

    void releaseAll() {
        ready = false;
        if (cuCtx && cuda.cuCtxPushCurrent) cuda.cuCtxPushCurrent(cuCtx);
        if (cuStream && cuda.cuStreamSynchronize) cuda.cuStreamSynchronize(cuStream);
        if (vfg) {
            NvVFX_DestroyEffect(vfg);
            vfg = nullptr;
        }
        for (auto& b : inputs) destroySharedBuffer(b);
        destroySharedBuffer(output);
        if (semToCuda && cuda.cuDestroyExternalSemaphore) { cuda.cuDestroyExternalSemaphore(semToCuda); semToCuda = nullptr; }
        if (semToD3d && cuda.cuDestroyExternalSemaphore) { cuda.cuDestroyExternalSemaphore(semToD3d); semToD3d = nullptr; }
        if (cuStream && cuda.cuStreamDestroy) { cuda.cuStreamDestroy(cuStream); cuStream = nullptr; }
        if (cuCtx && cuda.cuCtxPopCurrent) {
            CUcontext popped = nullptr;
            cuda.cuCtxPopCurrent(&popped);
        }
        if (retainedPrimary && cuda.cuDevicePrimaryCtxRelease) {
            cuda.cuDevicePrimaryCtxRelease(cuDevice);
            retainedPrimary = false;
        }
        cuCtx = nullptr;
        fenceToCuda.Reset();
        fenceToD3d.Reset();
        if (cpuWaitEvent) { CloseHandle(cpuWaitEvent); cpuWaitEvent = nullptr; }
    }
};

VfgD3D12Bridge::VfgD3D12Bridge() : impl_(std::make_unique<Impl>()) {}
VfgD3D12Bridge::~VfgD3D12Bridge() { shutdown(); }

bool VfgD3D12Bridge::initialize(ID3D12Device* device, ID3D12CommandQueue* queue,
                                const VfgD3D12Config& config, std::string& error) {
    shutdown();
    error.clear();
    if (!device || !queue || config.width == 0 || config.height == 0 || config.maxMultiplier < 2 || config.maxMultiplier > 8) {
        error = "invalid VfgD3D12Config";
        return false;
    }
    auto& p = *impl_;
    p.device = device;
    p.queue = queue;
    p.cfg = config;

    if (!config.runtimeDir.empty()) {
        NvVFX_Turbo_SetRuntimeDirW(config.runtimeDir.c_str());
    }
    if (!p.cuda.load()) {
        error = "failed to load nvcuda.dll";
        return false;
    }
    if (NvVFX_Turbo_GetNvCVImageTable(&p.nvcv) != NVCV_SUCCESS) {
        error = std::string("failed to load NVCVImage table: ") + NvVFX_Turbo_GetLastError();
        return false;
    }

    int maj = 0, min = 0;
    if (!p.cuda.findDeviceByLuid(device->GetAdapterLuid(), p.cuDevice, maj, min)) {
        error = "matching CUDA device not found for D3D12 adapter LUID";
        return false;
    }
    if (p.cuda.cuDevicePrimaryCtxRetain(&p.cuCtx, p.cuDevice) != kCudaSuccess) {
        error = "cuDevicePrimaryCtxRetain failed";
        return false;
    }
    p.retainedPrimary = true;
    if (p.cuda.cuCtxPushCurrent(p.cuCtx) != kCudaSuccess) {
        error = "cuCtxPushCurrent failed";
        p.releaseAll();
        return false;
    }
    if (p.cuda.cuStreamCreate(&p.cuStream, kCuStreamNonBlocking) != kCudaSuccess) {
        error = "cuStreamCreate failed";
        p.releaseAll();
        return false;
    }

    D3D12_RESOURCE_DESC texDesc{};
    texDesc.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
    texDesc.Width = config.width;
    texDesc.Height = config.height;
    texDesc.DepthOrArraySize = 1;
    texDesc.MipLevels = 1;
    texDesc.Format = config.format;
    texDesc.SampleDesc.Count = 1;
    UINT rows = 0;
    uint64_t rowBytes = 0, totalBytes = 0;
    device->GetCopyableFootprints(&texDesc, 0, 1, 0, &p.footprint, &rows, &rowBytes, &totalBytes);
    p.bufBytes = uint64_t(p.footprint.Footprint.RowPitch) * config.height;

    int pixFmt = 0, compType = 0;
    unsigned char layout = 0;
    if (config.format == DXGI_FORMAT_R10G10B10A2_UNORM) {
        pixFmt = NVCV_TURBO_PIXEL_FORMAT_RGB10A2;
        compType = NVCV_TURBO_COMPONENT_TYPE_P32;
        layout = NVCV_TURBO_LAYOUT_INTERLEAVED;
    } else if (p.nvcv.FromD3DFormat(static_cast<unsigned>(config.format), &pixFmt, &compType, &layout) != NVCV_SUCCESS) {
        error = "unsupported DXGI format for VFG";
        p.releaseAll();
        return false;
    }

    for (auto& b : p.inputs) {
        if (!p.createSharedBuffer(b, pixFmt, compType, layout, error)) { p.releaseAll(); return false; }
    }
    if (!p.createSharedBuffer(p.output, pixFmt, compType, layout, error)) { p.releaseAll(); return false; }

    if (FAILED(device->CreateFence(0, D3D12_FENCE_FLAG_SHARED, IID_PPV_ARGS(&p.fenceToCuda))) ||
        FAILED(device->CreateFence(0, D3D12_FENCE_FLAG_SHARED, IID_PPV_ARGS(&p.fenceToD3d))) ||
        !p.importFence(p.fenceToCuda.Get(), p.semToCuda, error) ||
        !p.importFence(p.fenceToD3d.Get(), p.semToD3d, error)) {
        p.releaseAll();
        return false;
    }
    p.cpuWaitEvent = CreateEventW(nullptr, FALSE, FALSE, nullptr);

    if (NvVFX_CreateEffect(NVVFX_FX_VIDEO_FRAME_GENERATION, &p.vfg) != NVCV_SUCCESS || !p.vfg) {
        error = std::string("NvVFX_CreateEffect failed: ") + NvVFX_Turbo_GetLastError();
        p.releaseAll();
        return false;
    }
    NvCV_Status st = NVCV_SUCCESS;
    st |= NvVFX_SetCudaStream(p.vfg, NVVFX_CUDA_STREAM, p.cuStream);
    st |= NvVFX_SetU32(p.vfg, NVVFX_INPUT_WIDTH, config.width);
    st |= NvVFX_SetU32(p.vfg, NVVFX_INPUT_HEIGHT, config.height);
    st |= NvVFX_SetU32(p.vfg, NVVFX_MODE, config.primaryMode);
    st |= NvVFX_SetU32(p.vfg, NVVFX_AUTO_SHOT_CHANGE_DETECTION_ENABLED, config.autoShotChange ? 1u : 0u);
    st |= NvVFX_SetU32(p.vfg, NVVFX_TURBO_FLOW_RESOLUTION, config.flowResolution);
    st |= NvVFX_SetU32(p.vfg, NVVFX_TURBO_AMPERE_COMPAT, config.ampereCompat);
    if (config.secondaryMode <= NVVFX_VFG_MODE_HIGH) {
        st |= NvVFX_SetU32(p.vfg, NVVFX_TURBO_SECONDARY_MODE, config.secondaryMode);
        st |= NvVFX_SetU32(p.vfg, NVVFX_TURBO_ROUTE_POLICY, config.routePolicy);
    }
    st |= NvVFX_SetU32(p.vfg, NVVFX_TURBO_GPU_PROFILE, config.gpuProfile ? 1u : 0u);
    st |= NvVFX_SetImage(p.vfg, NVVFX_SRC_IMAGE_0, p.inputs[0].nvcvImg);
    st |= NvVFX_SetImage(p.vfg, NVVFX_SRC_IMAGE_1, p.inputs[1].nvcvImg);
    st |= NvVFX_Load(p.vfg);
    st |= NvVFX_SetImage(p.vfg, NVVFX_DST_IMAGE_0, p.output.nvcvImg);
    st |= NvVFX_SetU32(p.vfg, NVVFX_FRAME_MULTIPLIER, config.maxMultiplier);

    CUcontext popped = nullptr;
    p.cuda.cuCtxPopCurrent(&popped);

    if (st != NVCV_SUCCESS) {
        error = std::string("NvVFX_Load/configure failed: ") + NvVFX_Turbo_GetLastError();
        p.releaseAll();
        return false;
    }
    p.ready = true;
    return true;
}

void VfgD3D12Bridge::shutdown() {
    if (impl_) impl_->releaseAll();
}

bool VfgD3D12Bridge::generateSync(ID3D12GraphicsCommandList* cmdList,
                                  ID3D12CommandAllocator* allocator,
                                  ID3D12Resource* prevFrame,
                                  ID3D12Resource* currFrame,
                                  ID3D12Resource* outFrame,
                                  uint32_t multiplier,
                                  uint32_t subframe,
                                  bool shotChange,
                                  std::string& error) {
    auto& p = *impl_;
    if (!p.ready || !cmdList || !allocator || !prevFrame || !currFrame || !outFrame) {
        error = "bridge not ready or null argument";
        return false;
    }

    auto copyTexToBuf = [&](ID3D12Resource* tex, ID3D12Resource* buf) {
        D3D12_TEXTURE_COPY_LOCATION src{}, dst{};
        src.pResource = tex;
        src.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
        dst.pResource = buf;
        dst.Type = D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT;
        dst.PlacedFootprint = p.footprint;
        cmdList->CopyTextureRegion(&dst, 0, 0, 0, &src, nullptr);
    };
    auto copyBufToTex = [&](ID3D12Resource* buf, ID3D12Resource* tex) {
        D3D12_TEXTURE_COPY_LOCATION src{}, dst{};
        src.pResource = buf;
        src.Type = D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT;
        src.PlacedFootprint = p.footprint;
        dst.pResource = tex;
        dst.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
        cmdList->CopyTextureRegion(&dst, 0, 0, 0, &src, nullptr);
    };

    // 1. D3D12 copy prev/curr frames -> shared buffers + signal CUDA
    allocator->Reset();
    cmdList->Reset(allocator, nullptr);
    copyTexToBuf(prevFrame, p.inputs[0].d3dBuf.Get());
    copyTexToBuf(currFrame, p.inputs[1].d3dBuf.Get());
    cmdList->Close();
    ID3D12CommandList* lists[] = {cmdList};
    p.queue->ExecuteCommandLists(1, lists);
    const uint64_t v = ++p.fenceVal;
    p.queue->Signal(p.fenceToCuda.Get(), v);

    // 2. CUDA wait -> NvVFX_Run -> signal D3D12
    p.cuda.cuCtxPushCurrent(p.cuCtx);
    CUDA_EXTERNAL_SEMAPHORE_WAIT_PARAMS wp{};
    wp.params.fence.value = v;
    p.cuda.cuWaitExternalSemaphoresAsync(&p.semToCuda, &wp, 1, p.cuStream);

    NvCV_Status st = NVCV_SUCCESS;
    st |= NvVFX_SetU32(p.vfg, NVVFX_SHOT_CHANGE, shotChange ? 1u : 0u);
    st |= NvVFX_SetU32(p.vfg, NVVFX_FRAME_MULTIPLIER, multiplier);
    st |= NvVFX_SetU32(p.vfg, NVVFX_FRAME_INDEX, subframe);
    st |= NvVFX_Run(p.vfg, 0);

    CUDA_EXTERNAL_SEMAPHORE_SIGNAL_PARAMS sp{};
    sp.params.fence.value = v;
    p.cuda.cuSignalExternalSemaphoresAsync(&p.semToD3d, &sp, 1, p.cuStream);
    CUcontext popped = nullptr;
    p.cuda.cuCtxPopCurrent(&popped);

    if (st != NVCV_SUCCESS) {
        error = std::string("NvVFX_Run failed: ") + NvVFX_Turbo_GetLastError();
        return false;
    }

    // 3. D3D12 wait CUDA -> copy shared output buffer -> outFrame -> wait CPU
    p.queue->Wait(p.fenceToD3d.Get(), v);
    allocator->Reset();
    cmdList->Reset(allocator, nullptr);
    copyBufToTex(p.output.d3dBuf.Get(), outFrame);
    cmdList->Close();
    p.queue->ExecuteCommandLists(1, lists);
    const uint64_t doneVal = ++p.fenceVal;
    p.queue->Signal(p.fenceToD3d.Get(), doneVal);
    if (p.fenceToD3d->GetCompletedValue() < doneVal) {
        p.fenceToD3d->SetEventOnCompletion(doneVal, p.cpuWaitEvent);
        WaitForSingleObject(p.cpuWaitEvent, INFINITE);
    }
    return true;
}

float VfgD3D12Bridge::lastRunMs() const {
    float ms = 0.0f;
    if (impl_ && impl_->vfg) NvVFX_GetF32(impl_->vfg, NVVFX_TURBO_LAST_RUN_MS, &ms);
    return ms;
}

uint32_t VfgD3D12Bridge::activeFlowResolution() const {
    uint32_t r = 540u;
    if (impl_ && impl_->vfg) NvVFX_GetU32(impl_->vfg, NVVFX_TURBO_ACTIVE_FLOW_RESOLUTION, &r);
    return r;
}

bool VfgD3D12Bridge::ready() const { return impl_ && impl_->ready; }

} // namespace nv_turbo
