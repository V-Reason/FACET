# FACET 总体概要设计说明书（HLD: System Architecture）

> **文档归属**：`docs/02_design/HLD_System_Architecture.md`  
> **对齐基线**：`FACET-SRS-1.1.3`（[01_requirements/SRS.md](../01_requirements/SRS.md)）  
> **状态**：Phase 3 闭环冻结基线（Frozen v1.2）  
> **架构决策索引**：[ADR-001](../adr/ADR-001_Dual_Stack_and_FP32_GGX.md)、[ADR-002](../adr/ADR-002_Dataset_Calibration_Codecs.md)、[ADR-003](../adr/ADR-003_Vulkan_Memory_and_CoopVec.md)

---

## 1. 架构目标与设计原则

`FACET` 是一个单卡可复现的双栈神经材质评测系统，总体架构遵循四条不可妥协的工程红线：
1. **双栈零运行时耦合（`IR-01`, `ADR-001`）**：训练评估栈（`py_facet`）与原生着色器评测核（`vk_facet`）之间仅通过平面二进制资产（64-Byte Header `.facet` 权重包、`.dds` 硬件纹理与 `lights_quant.json`）通信，严禁引入 ONNX / TensorRT / Windows 本地 CUDA 源码编译扩展（`NFR-05`）。
2. **双域精度严格隔离（`FR-07`, `NFR-02`）**：神经解码按硬件实际部署精度（`UINT8` 特征表 + `FP16` 权重）执行，解码产出的 7 通道 PBR 属性立即提升至 **`FP32`** 执行切线法线重构、Cook-Torrance GGX、闭式 Reinhard 色调映射与 IEC 61966-2-1 sRGB 编码。
3. **双轨光照物理隔离（`DR-03`, `DR-04`）**：定量评测严格锁定 $1:1$ 正交纹素平面 + 8 组空间恒定解析光（`assets/lights_quant.json`），零透视/蒙特卡洛噪声；定性展示 HDRI 与曲面材质球严格隔离于 `artifacts/renders/showcase/`，绝不混入任何 CSV 定量指标。
4. **单卡确定性与防漂移（`NFR-01`, `NFR-03`, `NFR-06`）**：训练峰值显存 $\le 3.0\text{ GB}$、固定随机种子 `seed=42`；Vulkan 1080p 计时使用 `vkCmdWriteTimestamp2` + 200 帧预热 + 500 帧采样 + 3 轮随机交错复测（$\mathrm{CV} < 2.0\%$）。

---

## 2. 系统总体数据流图（System DFD）

```mermaid
flowchart TB
    subgraph D1["Phase 1: 物理数据与块压缩底座 (py_facet/data, baselines)"]
        PH["Poly Haven CC0 API<br/>16 Stratified 1K PBR + 2 HDRIs"] --> PREP["prepare.py<br/>sRGB->Lin, OpenGL +Y Auto-Flip,<br/>metallic_policy, affine_p01_p99"]
        PREP --> CANON["assets/materials/*/canonical.npz<br/>(1024x1024x7 FP32) + manifest.json"]
        CANON --> BCN["Compressonator v4.6.0<br/>BCn-Mip (256/512/1024) -> 192 .dds"]
        CANON --> ASTC["ARM astcenc v5.7.1<br/>ASTC-Var (12x12..4x4) -> 192 .astc (离线)"]
    end

    subgraph D2["Phase 2: 神经表征训练与二进制导出 (py_facet/models, training, export)"]
        CANON --> BUD["budget.py<br/>Iso-bpp Auto-Balancer (<= +/-1%)"]
        BUD --> TRN["trainer.py (5000 steps)<br/>4000 AMP + 1000 STE QAT<br/>TexMSE (240) / PhysHybrid (20)"]
        TRN --> EXP["facet_bin.py<br/>64B Header + 16B Aligned Sections + CRC32"]
        EXP --> FBIN["artifacts/models/*.facet<br/>+ export_manifest.json (SHA256)"]
    end

    subgraph D3["Phase 3: 原生 Vulkan 1.4 / Slang 评测核 (vk_facet/)"]
        FBIN --> VK["vk_facet.exe<br/>Fullscreen Fragment Pipeline"]
        BCN --> VK
        LG["assets/lights_quant.json<br/>8 Analytic Views (15-80 deg)"] --> VK
        VK --> P1["Path A: Scalar FP16 (VkImage TMU / SSBO)"]
        VK --> P2["Path B: VK_NV_cooperative_vector (7->8/16 Pad)"]
        VK --> P3["Path C: BCn-Mip Hardware TMU"]
        P1 & P2 & P3 --> OUT3["Parity Dumps (NFR-02)<br/>& Timestamp2 Bench Logs (NFR-03)"]
    end

    subgraph D4["Phase 1-4: 三维评估与出版级出图 (py_facet/metrics, plots)"]
        CANON & BCN & ASTC & FBIN & OUT3 --> EV["evaluator.py (FR-16)<br/>Texture + FP32 GGX Shading + Latency"]
        LG --> EV
        EV --> CSV1["artifacts/phase1_baselines_summary.csv (112 rows)<br/>+ artifacts/phase2_neural_summary.csv (260+ rows)"]
        OUT3 --> MERGE["CSV Aggregator (IR-02)<br/>Merge Quality + Vulkan Bench Logs"]
        CSV1 --> MERGE
        MERGE --> CSV["artifacts/metrics_summary.csv<br/>(IR-02 33-col Paper SSOT)"]
        CSV --> PLT["paper/figures/*.pdf & paper/tables/*.tex<br/>-> IEEE Transactions PDF (>=8 pp)"]
    end
```

---

## 3. 逻辑视图与模块分层边界（4+1 Logical View）

### 3.1 Python 训练与评测栈（`py_facet/`）

| 子包 | 核心职责 | 关联 SRS ID | 输入 / 输出边界 |
| :--- | :--- | :---: | :--- |
| `py_facet/tools/` | 便携式外部编码器（`Compressonator`、`astcenc`）免全局安装拉取与校验 | `DR-05`, `DR-06` | 输出 `tools/`（`.gitignore` 屏蔽） |
| `py_facet/data/` | 16 套 4×4 材质清单、IEC 色彩转换、OpenGL `+Y` 自动翻转、`metallic_policy`、Lanczos-3 下采样与法线球 QA | `DR-01`, `DR-02`, `DR-04`, `IR-04` | 输出 `assets/materials/*/canonical.npz`、`assets/manifest.json`、`artifacts/qa/normal_spheres_grid.png` |
| `py_facet/rendering/` | 强制关闭外层 AMP 的纯 `FP32` 可微 Cook-Torrance GGX 渲染器、Reinhard 与 sRGB OETF | `DR-03`, `FR-07`, `NFR-02` | 输入 7 通道张量 + `lights_quant.json` → 输出 `RenderOutputs`（独立漫反射/镜面分量） |
| `py_facet/baselines/` | `BCn-Mip`（256/512/1024）与 `ASTC-Var`（12×12..4×4）反稻草人编解码基线 | `DR-05`, `DR-06` | 输出 `artifacts/baselines/{bcn,astc}/`（`.dds`、`.astc`、`reconstructed_1024.npz`） |
| `py_facet/models/` | Iso-bpp 字节自动配平器与 5 P0 (+ 1 P1) 神经表征（含 STE 伪量化与理论 MACs/Bytes 核算） | `FR-01`–`FR-05`, `NFR-01` | 输入 UV $\in [0,1]^2$ → 输出 7 通道 `FP32` 预测与精确字节构成 |
| `py_facet/training/` | 5,000 步微批次训练引擎（4,000 AMP + 1,000 STE）、`TexMSE` 与一阶平衡 + 4 视角 Reinhard/sRGB `PhysHybrid` 损失、断点续训 | `FR-06`, `FR-08`, `NFR-06` | 输出训练权重、日志与显存峰值记录 |
| `py_facet/export/` | 严格 64-Byte `FacetHeader` `.facet` 序列化/反序列化与 `CRC32`/`SHA256` 清单生成 | `FR-09`, `IR-01` | 输出 `artifacts/models/*.facet` 与 `artifacts/export_manifest.json` |
| `py_facet/metrics/` | 贴图域 + 着色域（`LDR-FLIP 67 PPD`、`LPIPS AlexNet v0.1`、Top-10% 纯镜面 RMSE）+ 效率域聚合与 Spearman 检验 | `FR-16`, `IR-02` | 分阶段输出 `phase1_baselines_summary.csv` 与 `phase2_neural_summary.csv`，并与 Phase 3 Vulkan 计时日志归并为唯一论文真源 `artifacts/metrics_summary.csv` |
| `py_facet/plots/` | 数据驱动矢量 PDF 图表（Fig. 1/3/4）与 LaTeX Table I–III 自动生成器 | `FR-17`, `PR-08`, `PR-12` | 输出 `paper/figures/` 与 `paper/tables/` |
| `py_facet/cli.py` | 统一非交互 CLI 入口，强制全局 `seed=42` | `IR-03`, `NFR-06` | `uv run python -m py_facet.cli <subcmd>` |

### 3.2 原生 Vulkan 1.4 / Slang 评测核（`vk_facet/` — Phase 3 实施边界）

| 模块 | 职责与资源映射 | 关联 SRS ID |
| :--- | :--- | :---: |
| `vk_context` | `volk` + `vk-bootstrap` + `VMA` 无窗口离屏设备初始化；强制探测 `textureCompressionBC` 与 `VK_NV_cooperative_vector`（严禁静默降级） | `FR-10`, `NFR-04` |
| `facet_loader` | 纯 C++20 解析 64B `FacetHeader` 并校验 `CRC32`；`Multi-Scale Grid` 上传至 `VkImage (R8G8B8A8_UNORM)`，其余模型上传至 Device-Local `SSBO` | `FR-11`, `IR-01` |
| `dds_loader` | 解析 `DR-05` 混合头 DDS（见第 4 节跨栈契约）上传为硬件压缩 `VkImage` | `FR-12`, `ADR-002` |
| `shaders/*.slang` | Fullscreen Triangle Fragment Shader：5+1 标量 `FP16` 内联解码、CoopVec 矩阵向量乘（`7→8/16` 运行时 0-Pad）、`BCn-Mip` TMU 采样与逐行等价 `FP32` GGX | `FR-12`–`FR-14`, `NFR-02`, `NFR-08` |
| `benchmark` | `vkCmdWriteTimestamp2` + `vkCmdPipelineBarrier2` 计时器（200 预热 + 500 采样 × 3 轮随机交错）与 `nvidia-smi` 频温日志 | `FR-15`, `NFR-03` |

---

## 4. Phase 1→3 冻结跨栈契约（Cross-Stack Interop Boundary）

在进入 Phase 2/3 编码前，以下三项底层数值与格式契约已全量锁定（详证见 [ADR-001](../adr/ADR-001_Dual_Stack_and_FP32_GGX.md) 与 [ADR-002](../adr/ADR-002_Dataset_Calibration_Codecs.md)）：

1. **正交 UV 与边界采样等价性**：
   - 定量评估渲染分辨率为 $1024 \times 1024$（一致性核验）或 $1920 \times 1080$（实时计时）；纹素中心坐标 $(u, v) = \left(\frac{x + 0.5}{W}, \frac{y + 0.5}{H}\right)$。
   - `BCn-Mip` 与 `Multi-Scale Grid` 的 `VkSampler` 统一锁定 **`VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE`**、双线性滤波 `VK_FILTER_LINEAR` 及显式 `SampleLevel(..., 0)`，与 PyTorch `F.interpolate(..., mode="bilinear", align_corners=False)` / `grid_sample(..., padding_mode="border")` 100% 边界等价。
2. **`BCn-Mip` 混合 DDS 头部加载契约（`PH1-02` 防坑锁定）**：

| 贴图文件 | 头部字节 | Offset 84 `FourCC` | Offset 128 `dxgiFormat` | `vk_facet` 强制目标 `VkFormat` |
| :--- | :---: | :---: | :---: | :--- |
| `albedo_bc7.dds` | **148 B** (DX10) | `"DX10"` | `98` (`BC7_UNORM`) | **`VK_FORMAT_BC7_SRGB_BLOCK`**（必须覆写！） |
| `normal_bc5.dds` | **128 B** (DX9) | `"ATI2"` | N/A | **`VK_FORMAT_BC5_UNORM_BLOCK`** |
| `rough_bc4.dds` | **128 B** (DX9) | `"ATI1"` | N/A | **`VK_FORMAT_BC4_UNORM_BLOCK`** |
| `metal_bc4.dds` | **128 B** (DX9) | `"ATI1"` | N/A | **`VK_FORMAT_BC4_UNORM_BLOCK`** |

3. **`FP32` GGX 逐行等价常数**：`vk_facet` Slang 着色器必须一字不差复刻 `py_facet/rendering/ggx.py` 的 `MIN_ALPHA = 0.0016f`、`ndotv >= 1e-4f`、`ndotl_safe >= 1e-4f`、`D` 防零 `1e-12f`、`Vis` 防零 `1e-7f`、`lit_mask = (ndotl_raw > 0.0f)` 与 `reinhard_tonemap` / `linear_to_srgb`。

---

## 5. 运行与部署视图（Hardware & Environment Baseline）

| 组件 | 锁定基线 | 实测验证状态 |
| :--- | :--- | :---: |
| **目标 GPU** | NVIDIA GeForce RTX 4060 Laptop GPU (8,188 MiB VRAM, Ada Lovelace, Vulkan 1.4) | ✅ 已核验 |
| **Vulkan 硬件能力** | `VK_NV_cooperative_vector` (rev 4), `textureCompressionBC = true`, `ASTC = false` | ✅ 已核验 |
| **Python 训练栈** | `uv` 管理 `.venv`：Python `3.13.9` + PyTorch `2.11.0+cu128` + `flip-evaluator 1.7` + `lpips 0.1.4` | ✅ 已核验 |
| **便携压缩工具链** | `Compressonator CLI v4.6.0` (`HPC Q1.0`) + ARM `astcenc v5.7.1` (`avx2`) | ✅ 已核验 |
| **C++ / 论文工具链** | MSVC 2022 (`19.44`) + CMake + Ninja + Vulkan SDK `1.4.370.0` (`slangc 2026.23.1`)；本地 TeX Live 2026 | ✅ 已核验 |
