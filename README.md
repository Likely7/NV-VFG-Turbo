# NV-VFG-Turbo

**面向内部开发的增强版 NVIDIA VFG（视频补帧）与 VSR（RTX 视频超分 1.8.3.0）Drop-in SDK。**

本仓库旨在将 Veyra 项目中深度挖掘并实测验证的 NVIDIA VFG / VSR 底层隐藏参数与扩展控制权抽离为独立内部库，供 Veyra 及其他项目直接复用与持续迭代。

---

## 核心设计原则

1. **100% 沿用 NVIDIA 原版数字签名（零磁盘二进制修改）**
   - 磁盘上所有 NVIDIA 原版运行时 DLL（`nvngx_vsr.dll`、`NVVideoEffects.dll`、`nvVFXVideoFrameGeneration.dll`、`NVCVImage.dll`）**一字节不改**，保持完整的 `CN=NVIDIA Corporation` Authenticode 数字签名。
   - **本源码仓库不包含任何 NVIDIA 闭源 DLL**（`.gitignore` 已强制屏蔽 `*.dll`），运行时从您指定的目录加载原版签名 DLL。
2. **零外部 SDK 依赖，克隆即编译**
   - 编译本仓库 **不需要** 单独下载 CUDA Toolkit、NVIDIA DLSS/NGX SDK 或 NVIDIA Video Effects SDK！
   - 仅需 **Windows 10/11 + Visual Studio 2022（C++20）+ CMake 3.22+**，运行时动态加载系统 NVIDIA 驱动自带的 `nvcuda.dll` / `_nvngx.dll` 与官方运行时 DLL。
3. **熟悉、原汁原味的 Drop-in 接口**
   - **VFG SDK**：直接沿用标准 NVIDIA `NvVFX_CreateEffect / SetU32 / SetImage / Load / Run` 接口，只需额外传入 `NVVFX_TURBO_*` 参数即可获得全套隐藏控制权；同时编出 **静态 Shim 库（`.lib`，全部 DLL 保原版签名）** 和 **代理 `NVVideoEffects.dll`** 两种产物，并附带可选的 **D3D12↔CUDA 零拷贝桥接库**。
   - **VSR SDK**：**100% 纯原版接口零补丁**，开放 `nvngx_vsr.dll 1.8.3.0` 内置全部 **5 大模型家族**（含隐藏的 AI 去噪 `8..11`、1:1 AI 去模糊 `12..15`）、实时 **`VSR.ModelStrength`** 以及原生 **10-bit PQ HDR10 (`R10G10B10A2_UNORM`)**。

---

## 仓库目录结构

```text
NV-VFG-Turbo/
├── CMakeLists.txt
├── README.md
├── include/
│   ├── nv_vfg_turbo/
│   │   ├── nvVFXVideoFrameGeneration_turbo.h  # Drop-in NvVFX_* C API + 全部 Turbo 扩展参数与能力探测
│   │   ├── nv_vfg_turbo.hpp                   # C++20 RAII 封装
│   │   ├── nv_vfg_d3d12_bridge.h              # 可选：D3D12 <-> CUDA 零拷贝共享纹理桥接
│   │   └── nv_vfg_amd_dml.h                   # AMD/跨显卡 DirectML + HLSL VFG High (FGXEMA32) 后端
│   └── nv_vsr_turbo/
│       ├── nvsdk_ngx_vsr_turbo.h              # Drop-in NGX VSR 1.8.3.0 常量 + 独立零依赖 D3D12 C API
│       └── nv_vsr_turbo.hpp                   # C++20 RAII 封装
├── src/
│   ├── common/                                # Windows CNG SHA-256 校验 + 动态 nvcuda.dll 加载器
│   ├── vfg/                                   # VFG 静态/代理核心 + 高档分辨率控制 + RTX 30 兼容 + D3D12 桥 + AMD DML 后端
│   └── vsr/                                   # 原生 D3D12 NGX VSR 1.8.3.0 加载器（动态 _nvngx.dll）
├── third_party/ort_dml_headers/               # MIT 许可 ONNX Runtime / DirectML 头文件（运行时动态加载 DLL）
├── tools/
│   └── export_vfg_ema32_onnx.py               # 可选离线脚本：从原版 DLL 导出静态 FP16 ONNX 用于排查/调试
├── samples/
│   ├── vfg_quickstart.cpp                     # VFG 快速上手示例
│   └── vsr_quickstart.cpp                     # VSR 快速上手示例
└── tests/
    ├── test_vfg_turbo.cpp                     # 真实 GPU 验证（签名/SHA-256/中档/高档/还原/混合3X/代理DLL）
    ├── test_vfg_amd_dml.cpp                   # 真实多卡验证（RTX 5070 CUDA 真值 vs RTX DML vs 实机 AMD Radeon）
    └── test_vsr_turbo.cpp                     # 真实 GPU 验证（全部5家族/ModelStrength像素差/PQ10高光）
```

---

## 一、运行前准备（原版 NVIDIA 签名 DLL）

请将以下 **原版未修改的 NVIDIA 官方签名 DLL** 放在任意运行目录（例如 `runtime/nvidia-vfg/`），通过接口 `NvVFX_Turbo_SetRuntimeDirW(...)` 或环境变量 `NV_VFG_TURBO_RUNTIME_DIR` 指向该目录即可：

- **VSR 所需**：
  - `nvngx_vsr.dll`（建议 **v1.8.3.0**，约 56 MB，支持全部 5 个家族 + `ModelStrength` + PQ10 HDR10；兼容回退 v1.6.0.0 标准 1..4）
  - 系统驱动自带的 `_nvngx.dll`（无需手动放置，SDK 自动通过注册表定位）
- **VFG 所需**：
  - `NVVideoEffects.dll`（静态 `.lib` 模式直接使用原名；若使用代理 DLL 模式，则将原版重命名为 `NVVideoEffects_nv.dll`）
  - `nvVFXVideoFrameGeneration.dll`（约 197 MB，SHA-256 已审计，保持原版签名）
  - `NVCVImage.dll`
  - `cudart64_12.dll`（可选，随运行时同目录）

---

## 二、快速编译与实机自检

在 **x64 Native Tools Command Prompt for VS 2022**（或已初始化 MSVC 环境的 PowerShell）下执行：

```powershell
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel
```

编译产物说明：
- `build/nv_vfg_turbo_static.lib`：VFG 静态 Drop-in Shim 库（**推荐**，所有磁盘 DLL 100% 保留 NVIDIA 原生签名）
- `build/proxy/NVVideoEffects.dll`：VFG 代理 DLL（给非 C++ 或免重编项目直接调用）
- `build/nv_vfg_d3d12_bridge.lib`：可选 D3D12↔CUDA 共享桥接库
- `build/nv_vfg_amd_dml.lib`：AMD / 跨显卡 DirectML + HLSL 后端（运行原版 VFG High `FGXEMA32`）
- `build/nv_vsr_turbo_static.lib` / `build/nv_vsr_turbo.dll`：VSR 1.8.3.0 静态库 / 动态库

运行实机 GPU 验收测试（将 `<RUNTIME_DIR>` 替换为您本地存放原版 NVIDIA DLL 的目录，`<DML_DIR>` 替换为存放 `DirectML.dll` 1.15+ 与 `onnxruntime.dll` 1.20+ 的目录）：

```powershell
# 1. 验证 VSR 1.8.3.0（5大家族 + ModelStrength 真实像素差 + 原生 10-bit PQ10 HDR10）
.\build\test_vsr_turbo.exe "<RUNTIME_DIR>"

# 2. 验证 VFG Turbo（签名/SHA-256 + Medium 540/720p + High 540/480p及还原 + 混合3X + 代理DLL）
.\build\test_vfg_turbo.exe "<RUNTIME_DIR>" ".\build\proxy\NVVideoEffects.dll"

# 3. 验证 AMD / 跨显卡 VFG High DirectML 后端（RTX CUDA 真值 vs RTX DML vs AMD Radeon 硬件）
.\build\test_vfg_amd_dml.exe "<RUNTIME_DIR>" "<DML_DIR>"
```

---

## 三、在您的项目中接入（CMake）

```cmake
add_subdirectory(path/to/NV-VFG-Turbo)

# 按需链接（均自带头文件包含路径与 Windows 系统库依赖）：
target_link_libraries(your_app PRIVATE
    nv_turbo::vfg_static   # VFG Drop-in 静态 Shim（NvVFX_*）
    nv_turbo::vfg_d3d12    # 可选：D3D12 <-> CUDA 零拷贝桥接
    nv_turbo::vfg_amd_dml  # 可选：AMD / 跨显卡 VFG High DirectML + HLSL 后端
    nv_turbo::vsr_static   # VSR 1.8.3.0 原生 D3D12 NGX SDK
)
```

---

## 四、VFG Turbo SDK 使用方式

### 方式 1：原味 `NvVFX_*` Drop-in 调用（推荐，链接 `nv_turbo::vfg_static`）

代码写法与 NVIDIA 官方 Video Effects SDK **完全一致**，仅在 `NvVFX_Load` 之前多设几个 `NVVFX_TURBO_*` 参数即可：

```cpp
#include "nv_vfg_turbo/nvVFXVideoFrameGeneration_turbo.h"

// 1. 指定原版 NVIDIA 运行时目录（也可通过环境变量 NV_VFG_TURBO_RUNTIME_DIR 指定）
NvVFX_Turbo_SetRuntimeDirW(L"D:\\runtime\\nvidia-vfg");

// 2. 探测硬件与 DLL 签名/能力
NvVFX_TurboCaps caps{ sizeof(NvVFX_TurboCaps) };
NvVFX_Turbo_QueryCaps(&caps);

// 3. 标准 NvVFX 创建与配置
NvVFX_Handle vfg = nullptr;
NvVFX_CreateEffect(NVVFX_FX_VIDEO_FRAME_GENERATION, &vfg);
NvVFX_SetCudaStream(vfg, NVVFX_CUDA_STREAM, stream);
NvVFX_SetU32(vfg, NVVFX_INPUT_WIDTH, 3840);
NvVFX_SetU32(vfg, NVVFX_INPUT_HEIGHT, 2160);
NvVFX_SetU32(vfg, NVVFX_MODE, NVVFX_VFG_MODE_HIGH);              // 0=Low, 1=Medium, 2=High
NvVFX_SetU32(vfg, NVVFX_AUTO_SHOT_CHANGE_DETECTION_ENABLED, 0);  // 建议关闭避免内部同步停顿

// 4. 【Turbo 扩展控制权】（必须在 NvVFX_Load 之前设置）
NvVFX_SetU32(vfg, NVVFX_TURBO_FLOW_RESOLUTION, 480);             // High: 540/480/448/416/384 | Medium: 540/720/864/1080
NvVFX_SetU32(vfg, NVVFX_TURBO_AMPERE_COMPAT, 1);                 // 1=RTX 30(SM86)自动启用, 0=关闭
NvVFX_SetU32(vfg, NVVFX_TURBO_SECONDARY_MODE, NVVFX_VFG_MODE_MEDIUM); // 可选：开启高+中混合多档
NvVFX_SetU32(vfg, NVVFX_TURBO_ROUTE_POLICY, 2);                  // 2=自动混合（中间子帧走高档，两侧子帧走中档）
NvVFX_SetU32(vfg, NVVFX_TURBO_GPU_PROFILE, 1);                   // 开启硬件 CUDA Event 计时

NvVFX_SetImage(vfg, NVVFX_SRC_IMAGE_0, prevImg);
NvVFX_SetImage(vfg, NVVFX_SRC_IMAGE_1, currImg);
NvVFX_Load(vfg);

// 5. 每帧推理与计时读取
NvVFX_SetImage(vfg, NVVFX_DST_IMAGE_0, outImg);
NvVFX_SetU32(vfg, NVVFX_FRAME_MULTIPLIER, 3);
NvVFX_SetU32(vfg, NVVFX_FRAME_INDEX, 2); // 3X 中间子帧 -> 自动走 High@480p
NvVFX_Run(vfg, 0);

float gpuMs = 0.0f;
NvVFX_GetF32(vfg, NVVFX_TURBO_LAST_RUN_MS, &gpuMs);

// 6. 销毁时自动恢复环境变量与进程内可逆覆写
NvVFX_DestroyEffect(vfg);
```

### 方式 2：代理 `NVVideoEffects.dll`（免重编 / C# / Python 调用）

1. 将您目录中原版 NVIDIA 签名的 `NVVideoEffects.dll` 重命名为 **`NVVideoEffects_nv.dll`**（保持其 NVIDIA 原生签名，核心 197 MB `nvVFXVideoFrameGeneration.dll` 名称与签名均不动）。
2. 将 `build/proxy/NVVideoEffects.dll` 放到同一目录。
3. 任何直接 `LoadLibrary("NVVideoEffects.dll")` 的程序即可透明使用全部 `NVVFX_TURBO_*` 扩展参数。

### 方式 3：D3D12 零拷贝桥接（`nv_vfg_d3d12_bridge.h`）

如果您本身是 D3D12 渲染管线（支持 `R8G8B8A8_UNORM`、`B8G8R8A8_UNORM` 以及 **HDR10 PQ10 `R10G10B10A2_UNORM`**），直接使用 `nv_turbo::VfgD3D12Bridge` 即可，完整示例见 [`samples/vfg_quickstart.cpp`](samples/vfg_quickstart.cpp)。

### VFG 扩展参数速查表

| 参数宏 | 字符串键 | 取值说明 | 底层机制 |
|---|---|---|---|
| `NVVFX_TURBO_FLOW_RESOLUTION` | `"Turbo.FlowResolution"` | **Medium**：`540`（默认）/ `720` / `864` / `1080`<br>**High**：`540`（默认）/ `480` / `448` / `416` / `384` | Medium 走原版内置 `FGX_LARGE_FLOW_RESOLUTION`（零补丁）；High 默认 540 零写入，非 540 经 SHA-256 + 8 字节指令签名校验后在进程内存中可逆覆写，销毁自动还原。 |
| `NVVFX_TURBO_AMPERE_COMPAT` | `"Turbo.AmpereCompat"` | `0`=关，`1`=SM86 自动（默认），`2`=强制 | 针对已审计 SHA-256 DLL 的可逆 IAT + 私有 fatbin SM89→SM86 重定向，不改磁盘文件。 |
| `NVVFX_TURBO_SECONDARY_MODE` | `"Turbo.SecondaryMode"` | `0`=低，`1`=中，`2`=高，`0xFFFFFFFF`=关 | 内部自动维护第二模型并同步参数/纹理绑定。 |
| `NVVFX_TURBO_ROUTE_POLICY` | `"Turbo.RoutePolicy"` | `0`=主模型，`1`=副模型，`2`=自动混合 | 自动混合下，中间子帧 `(M+1)/2` 走主模型，其余走副模型。 |
| `NVVFX_TURBO_GPU_PROFILE` | `"Turbo.GpuProfile"` | `0`=关，`1`=开 | 在 CUDA Stream 上插入硬件 `cuEventRecord`。 |
| `NVVFX_TURBO_LAST_RUN_MS` | `"Turbo.LastRunMs"` | 只读 `float`（毫秒） | 读取最近一次完成的 VFG 硬件 GPU 耗时。 |
| `NVVFX_TURBO_ACTIVE_FLOW_RESOLUTION` | `"Turbo.ActiveFlowResolution"` | 只读 `uint32` | `NvVFX_Load` 后实际生效的光流短边分辨率。 |

---

## 四-B、AMD / 跨显卡 VFG High（DirectML + HLSL 后端，`nv_turbo::vfg_amd_dml`）

> **⚠️ 严格后端边界（不要混用）**：本 DirectML + HLSL 后端（`VfgAmdDmlBackend`）**专为 AMD Radeon（RX 6000 / 7000 / 9000 / Radeon 核显）等无 CUDA 显卡设计**。**NVIDIA 显卡请始终维持原生 CUDA VFG 管线（`nv_turbo::vfg_static` / `nv_turbo::vfg_d3d12`）**——原生路径支持完整 Low/Medium/High 档位、更低显存与初始化开销，两者严禁混用（本仓库 `test_vfg_amd_dml.exe` 在 RTX 5070 上跑 DirectML 仅用于与同卡原生 CUDA 做画质 PSNR 与性能基准对照）。

针对无 CUDA 的 **AMD Radeon（RX 6000 / 7000 / 9000 / Radeon 核显）**、**Intel Arc** 或通用 D3D12 GPU，`VfgAmdDmlBackend` 可在不修改磁盘上原版 `nvVFXVideoFrameGeneration.dll` 的前提下，直接运行**真正的 NVIDIA VFG High（`FGXEMA32` / EMA-VFI dim=32 no-refine）算法与权重**：

- **零离线依赖、零磁盘修改**：初始化时以只读内存映射读取原版 DLL `.rsrc` 中的 226 张未加密 FP16 `FGXEMA32` 权重（35.07 MiB），通过内置 C++20 Protobuf 序列化器在内存中直接构建纯 FP16 静态形状 ONNX 图（`bb_s0..s8` + `flow_b0` + `flow_b1`），全程不依赖 Python/PyTorch，也不落盘任何权重文件。
- **混合 DirectML + 定制 HLSL 零拷贝管线（性能已追平原生 CUDA SASS！）**：在调用方 `ID3D12Device` / `ID3D12CommandQueue` 上串联：
  1. `PreprocessCS`（HLSL）：支持 `RGBA8`、`BGRA8`、**10-bit HDR10 (`R10G10B10A2_UNORM`)**、`RGBA16F` 直接降采样并对称补边至 `540p/480p/384p` 平面 FP16；
  2. **混合 `backbone`**（每对源帧**只跑一次**，特征常驻 GPU 缓存，`3X/4X` 后续子帧 `reuseBackbone = true` 直接跳过且与非缓存逐 bit 一致）：
     - DirectML 融合段负责全部 Conv / 2D 融合 `QKV` Gemm（预缩放 `Q` 消除 4300 万次缩放乘）/ 1 步 `Gather` 窗口重排（替代 `Pad + Roll + 6D Transpose + Crop`）/ `DWConv3x3 + com.microsoft::FastGelu` 融合；
     - **Tile-7 Flash-LDS HLSL `WindowCrossAttnCS`** 接管全部 8 层 7×7 窗口跨帧注意力（49-bit 位图掩码、`groupshared` LDS 常驻零 49×49 显存回写、在线 Softmax 零寄存器溢出、直出 `appWin` 与已减 `cor_embed` 的 `motDiff`），相比纯 DML 注意力在 RTX 上提速 **3×**、在 AMD 上提速 **6.8×**，同时避免低 CU 核显触发 Windows 2s TDR；
  3. `flow_b0` → `FlowMidWarpCS`（HLSL 4 路反向 Warp + 2×2 融合降采样，彻底消除 ONNX `GridSample` 与 FP32 转换）→ `flow_b1`（全部纯 FP16 DirectML 融合单图，全厂商零报错）；
  4. `FinalMergeCS`（HLSL）：全分辨率 4 路 Softmax 反向 Warp 融合直出 `RWTexture2D`。

```cpp
#include "nv_vfg_turbo/nv_vfg_amd_dml.h"

nv_turbo::VfgAmdDmlConfig cfg{};
cfg.width = 1920;
cfg.height = 1080;
cfg.format = DXGI_FORMAT_R8G8B8A8_UNORM; // 也支持 BGRA8 / R10G10B10A2_UNORM / RGBA16F
cfg.flowResolution = 540;                // 540(默认对齐原生High) / 480 / 448 / 384
cfg.vfgDllPath = L"D:\\runtime\\nvidia-vfg";     // 含原版 nvVFXVideoFrameGeneration.dll
cfg.dmlRuntimeDir = L"D:\\runtime\\dml-ort";     // 含 DirectML.dll(1.15+) + onnxruntime.dll(1.20+)

nv_turbo::VfgAmdDmlBackend vfgDml;
std::string err;
vfgDml.initialize(d3d12Device, cmdQueue, cfg, err);

// 3X 补帧示例：子帧 1/3 计算 backbone，子帧 2/3 直接复用 GPU 特征缓存（快 ~89%）
vfgDml.generateSync(cmdList, allocator, prevTex, currTex, outTex1, 1.0f / 3.0f, /*reuseBackbone=*/false, err);
vfgDml.generateSync(cmdList, allocator, prevTex, currTex, outTex2, 2.0f / 3.0f, /*reuseBackbone=*/true,  err);
```

---

## 五、VSR 1.8.3.0 Turbo SDK 使用方式（100% 零补丁）

### 方式 1：独立零依赖 D3D12 C++20 调用（推荐，链接 `nv_turbo::vsr_static`）

```cpp
#include "nv_vsr_turbo/nv_vsr_turbo.hpp"

// 1. 查询显卡与 nvngx_vsr.dll 版本/签名/家族能力
NvVsr_Caps caps{};
nv_turbo::VsrSession::queryCaps(L"D:\\runtime\\nvidia-vfg", caps);

// 2. 初始化独立 NGX 会话（自动加载驱动 _nvngx.dll，无需 nvsdk_ngx_s.lib）
nv_turbo::VsrSession session;
session.init(d3d12Device, L"D:\\runtime\\nvidia-vfg");

// 3. 创建 VSR Feature（需在 CommandList 上提交并等待一次初始化完成）
nv_turbo::VsrFeature vsr;
vsr.create(session.native(), cmdList);

// 4. 每帧评估（支持动态切换全部 5 大模型家族、ModelStrength、1:1 去模糊、PQ10 HDR10！）
//    输出纹理必须带 D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS
vsr.evaluate(cmdList, inputTex, outputTex, NV_VSR_QUALITY_STREAMING_MEDIUM, 0.80f);

//    4K -> 4K 1:1 AI 去模糊（无需放大即可清晰化）：
vsr.evaluate(cmdList, tex4kIn, tex4kOut, NV_VSR_QUALITY_DEBLUR_MEDIUM, 1.0f);

//    原生 10-bit PQ HDR10（inputTex / outputTex 直接使用 DXGI_FORMAT_R10G10B10A2_UNORM）：
vsr.evaluate(cmdList, hdrPq10In, hdrPq10Out, NV_VSR_QUALITY_HIGH_BITRATE_MEDIUM, 1.0f);
```

### 方式 2：直接复用头文件常量接入现有 NGX Core（如 Veyra 共享 `NgxCoreHost`）

如果您的程序已经链接了 `nvsdk_ngx_s.lib` 并维护着自己的 NGX 会话，只需 `#include "nv_vsr_turbo/nvsdk_ngx_vsr_turbo.h"`，在现有 `NVSDK_NGX_D3D12_EvaluateFeature` 中直接填入常量即可：
- 将包含 `nvngx_vsr.dll 1.8.3.0` 的目录排在 `PathListInfo` 第一位；
- `params->Set(NVSDK_NGX_VSR_TURBO_PARAM_QUALITY_LEVEL, NV_VSR_QUALITY_DEBLUR_MEDIUM);`
- `params->Set(NVSDK_NGX_VSR_TURBO_PARAM_MODEL_STRENGTH, 0.85f);`
- `Input1` / `Output` 直接传入 `DXGI_FORMAT_R10G10B10A2_UNORM` 即可原生处理 10-bit PQ HDR10！

### VSR 1.8.3.0 全部 5 大模型家族与 RTX 5070 实测参考

| 家族 | QualityLevel 枚举与数值 | 支持显卡 | 特点与适用场景 | RTX 5070 实测耗时参考 |
|---|---|---|---|---|
| **Standard（标准）** | `1..4`（低/中/高/超高） | RTX 20/30/40/50 | 通用视频超分，兼顾压缩噪点修复 | 1440p→4K：`q=2` **4.72 ms**、`q=4` **12.57 ms** |
| **Denoise（隐藏去噪）** | `8..11`（低/中/高/超高） | RTX 20/30/40/50 | `1.8.3.0` 内置隐藏 AI 视频去噪模型 | 支持 1:1 及放大去噪 |
| **Deblur（1:1 AI 去模糊）** | `12..15`（低/中/高/超高） | RTX 20/30/40/50 | **支持 4K→4K 同分辨率 AI 去糊锐化**（主机拉伸 4K 画面清晰度提升 1.8×~3.0×） | 4K→4K：`q=12` **6.13 ms**、`q=13` **9.94 ms**、`q=14` **21.24 ms**、`q=15` **39.05 ms** |
| **HighBitrate（高码率）** | `16..19`（低/中/高/超高） | RTX 20/30/40/50 | 保留高质量片源纹理，相比旧版 CUDA VFX 提速 8%~14%、省 ~150 MiB 显存 | 1440p→4K：`q=17` **5.60 ms**、`q=19` **16.55 ms** |
| **Streaming（强锐化）** | `20..23`（低/中/高/超高） | RTX 30/40/50（Ampere+） | 边缘锐化与去压缩最强，相比旧版 CUDA VFX 提速 ~14.6% | 1440p→4K：`q=21` **4.70 ms**、`q=23` **16.44 ms** |

---

## 六、RTX 5070 实机验收结果

在本机 **RTX 5070 (SM12.0)** + 原版签名运行时（`nvngx_vsr.dll 1.8.3.0`、`NVVideoEffects.dll`、`nvVFXVideoFrameGeneration.dll`，全部 `Authenticode = Valid`）下运行本仓库全部自检与示例均 **0 错误通过**：

- **`test_vsr_turbo.exe`**（0 失败）：
  - 独立零依赖会话（未链接 `nvsdk_ngx_s.lib`），直连系统 `_nvngx.dll` 与原版签名 `nvngx_vsr.dll 1.8.3.0`；
  - 全部 5 大家族一次通过：Standard (`q=2`)、Hidden Denoise (`q=9`)、1:1 AI Deblur (`q=13`)、HighBitrate (`q=17`)、Streaming (`q=21`)；
  - `VSR.ModelStrength` 真实像素响应：Streaming `q=21` 下 `0.0` vs `1.0` 输出像素 `MAD = 11.3510`；
  - 原生 10-bit PQ HDR10（`DXGI_FORMAT_R10G10B10A2_UNORM`）高光保真：输出 `mean10bit = 698.4`（输入 698，高光无裁剪）。
- **`test_vfg_turbo.exe`**（0 失败，1080p 测试帧 GPU Event 实测）：
  - `nvVFXVideoFrameGeneration.dll` Authenticode 签名有效 + SHA-256 审计通过；
  - Medium 原生光流缩放（零补丁）：`540p` **2.803 ms** → `720p` **4.044 ms**；
  - High 可逆光流缩放：`540p` 默认（零写入）**15.148 ms** → `480p` **12.186 ms（-19.6%）** → 销毁后 `540p` 干净还原 **15.084 ms**；
  - Mixed-Quality 3X 混合路由：侧子帧 `sub=1/3`（Medium）**2.783 ms**，中子帧 `sub=2/3`（High@480p）**12.189 ms**；
  - 代理 `NVVideoEffects.dll` + 重命名 `NVVideoEffects_nv.dll` 免配置直插透明转发通过。
- **`test_vfg_amd_dml.exe`**（0 失败，1920×1080 纹理运动场景，同进程与本机 RTX 5070 原生 CUDA VFG High 逐像素及耗时对比）：
  - **NVIDIA RTX 5070 DirectML + Flash-LDS HLSL（`0x10DE`）—— 性能已基本追平原生 Blackwell CUDA SASS！**
    - `540p`：`t=0.5` 全链路 **14.354 ms**（`pre=0.01 / bb=11.78 / flow=2.47 / merge=0.09`），同进程原生 CUDA SASS 为 **14.343 ms**（仅差 `+0.011 ms / +0.08%`！），**PSNR = 70.42 dB**（`MAE = 0.006/255`）；
    - `3X` 复用 backbone 缓存：`t=1/3` 全量 **14.213 ms**（**PSNR = 71.58 dB**），`t=2/3` 缓存子帧仅 **2.784 ms**（**PSNR = 71.42 dB**，与非缓存逐 bit 一致），`3X` 均摊每生成帧 **8.569 ms（提速 40.3%）**；
    - 光流降采样扩展：`480p` 全量 **11.609 ms**（同进程原生 CUDA 480p 为 **11.553 ms**，差 `+0.48%`！）/ 缓存 **2.007 ms**（**PSNR = 69.08 dB**）；`384p` 全量 **7.519 ms** / 缓存 **1.401 ms**；
    - 10-bit HDR10（`R10G10B10A2_UNORM`）：对比原生 CUDA 10-bit **PSNR = 73.75 dB**（`MAE = 0.008/255`）。
  - **真实 AMD Radeon 硬件（`AMD Radeon(TM) Graphics`，`0x1002`，Ryzen 7000 2-CU RDNA2 核显）**：
    - 内存建图 + 混合 DirectML/HLSL 会话初始化 **1.71 s**，全程 0 报错、0 CPU 回退、分段执行免疫 Windows 2s TDR；
    - `540p` 对比 RTX 5070 原生 NVIDIA CUDA VFG High：`t=0.5` **PSNR = 69.89 dB**、`t=1/3` **PSNR = 70.90 dB**、`t=2/3`（缓存）**PSNR = 70.76 dB**（与非缓存逐 bit 一致）；10-bit HDR10 **PSNR = 72.18 dB**；
    - 全链路耗时由优化前 `2333.5 ms` 降至 **1352.6 ms（-42.0%）**，其中 `backbone` 由 `2236.8 ms` 降至 **1208.3 ms（-46.0% / 1.85× 提速）**，`3X` 均摊 **750.3 ms**（注：该 2-CU 核显仅用于验证真实 AMD 硬件执行、优化收益与像素一致性，RX 7000 / 9000 独显的实际帧率需在对应独显真机实测）。

---

## 注意事项与合规说明

- 本仓库**仅供团队内部研发与学习调用**，不包含任何 NVIDIA 专有二进制文件。
- 所有增强能力均在**不修改磁盘上 NVIDIA 签名 DLL** 的前提下实现；若未来 NVIDIA 发布新版 `nvVFXVideoFrameGeneration.dll` 导致 SHA-256 变化，`VfgFlowScalePatch` 与 `VfgAmpereCompat` 会自动安全退回原生默认路径，不会发生错位写入或崩溃。
- 若您计划对外分发包含本 SDK 的最终产品，请确保遵守 NVIDIA Video Effects SDK / NGX SDK 及主程序自身的开源/商业许可协议。
