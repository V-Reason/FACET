# FACET 双轨一体化需求规格说明书（SRS）

> **文档编号**：`FACET-SRS-1.1.3`  
> **状态**：正式基线（Frozen Baseline v1.1.3）  
> **生效日期**：2026-12-25  
> **唯一真源路径**：`docs/01_requirements/SRS.md`（位于 `FACET` 开源仓库文档体系 `docs/README.md` 下）  
> **适用规范**：轻量级 IEEE 830 / ISO/IEC/IEEE 29148（唯一需求编号、MoSCoW 优先级、可量化验收判据与全链路需求追踪矩阵 RTM）

### 版本修订记录（Revision History）

| 版本 | 日期 | 修订摘要 |
| :---: | :---: | :--- |
| `v1.0` | 2026-12-24 | 初版双轨一体化需求基线落地（52 条需求与全链路 RTM）。 |
| `v1.1` | 2026-12-24 | 依据技术审查报告 `docs/04_reviews/SRS_v1.0_Review_Report.md` 完成全部阻断级与高危工程缺陷收敛：① 锁定 `FP16` 解码 / `FP32` GGX + Reinhard 色调映射精度隔离并重写分层 `NFR-02`；② 补全 `Local 2D-RBF` 与 `Grid-KAN` 无歧义闭式数学定义；③ 锁定 OpenGL `+Y` 法线规范与主矩阵默认 MSE 损失（修正 P0 训练计数为 260 次）；④ 固化 64-Byte `FacetHeader` 精确内存布局、Vulkan Fragment 管线、`VkImage` TMU vs. `SSBO` 路径与 `CoopVec` 7→8/16 运行时对齐；⑤ 补全 `Compressonator`/`astcenc` 编码参数、训练步数与指标子参数；⑥ 修正 `NFR-03` CV 公式、解除 `P0→P1` 优先级倒挂、补全 `\FLIP` 宏声明并清理开源仓私有路径污染。 |
| `v1.1.1` | 2026-12-24 | ① 依据工程实际信息密度，取消论文页数上限约束（保留课程硬性下限 $\ge 8$ 页双栏含 References，不设上限，各节具体篇幅在 Phase 4 成文时按内容自然展开）；② 同步 Python 3.13 + CUDA 12.8 实测工具链基线。 |
| `v1.1.2` | 2026-12-24 | 依据 Phase 1 门禁审查报告 `docs/04_reviews/Phase1_Gate_Review_Report.md`（`PH1-01`~`PH1-05`）完成数据物理纯度与跨栈契约同步：① `DR-01` 明确纯介质组实施 `force_dielectric` 金属度清洗，并将第 4 组 `sharp_edge_mixed` 精确定义为“3 套金属–介质锈蚀/涂漆边界 + 1 套釉面瓷砖–哑光勾缝阶跃”；② `DR-02` 透明备案低粗糙度金属组 `affine_p01_p99` 微划痕保留压测校准协议（`m01_blue_metal_plate` 保持 100% 原生）；③ `DR-05`/`FR-12` 锁定 `Compressonator` 混合 DDS 头（148B DX10 `BC7_UNORM` 强制绑定 `VK_FORMAT_BC7_SRGB_BLOCK` + 128B Legacy DX9 `ATI1`/`ATI2`）及 `VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE` 采样契约。 |
| `v1.1.3` | 2026-12-25 | 依据 Phase 3 门禁审查报告 `docs/04_reviews/Phase3_Gate_Review_Report.md`（`PH3-02`）同步 `NFR-02` Layer 2 硬件路径分层阈值：纯 `SSBO` / 同硬件 `CoopVec vs Scalar` / 硬件解码隔离 `BCn-Mip` 保持 `MAE < 5e-4, P99.9 < 2e-3`；跨栈 `VkImage` TMU（vs. PyTorch `FP32 grid_sample` 8-bit 亚纹素定点插值）与 Layer 1 对称定义为 `MAE < 5e-4, P99.9 < 7e-3`。 |

---

## 1. 引言与文档治理（Introduction & Governance）

### 1.1 项目身份与编写目的
本项目名为 **`FACET`**（***F**idelity of **A**ppearance, **C**ompression, and **E**xecution on **T**ensor-shaders*），对应单人独立完成的机器学习课程研究论文及可复现开源基准工程：
* **论文英文题名**：*FACET: Benchmarking Inductive Biases and Shader Co-Design of Compact Neural Representations for Relightable PBR Materials*
* **核心命题**：在严格对齐的全量存储码率（Iso-bpp）约束下，解构不同机器学习函数逼近范式经非线性微表面物理着色算子（Cook-Torrance GGX）后的误差放大机理，并在现代消费级 GPU 原生着色器（含 `VK_NV_cooperative_vector` 硬件协作向量）上确立“存储码率–动态重打光保真度–帧内解码延迟”的真实三维帕累托前沿。

本文档采用**双轨一体化规格设计**，同时作为：
1. **`FACET` 双栈评测软件系统**（PyTorch 可微训练评估栈 + C++20 Vulkan 1.4/Slang 离屏着色器评测核）的工程开发、接口与验收契约；
2. **$\ge 8$ 页 IEEE Transactions 双栏英文学术论文**的结构、论证逻辑、图表规格、排版标准与学术合规契约。

### 1.2 双域目录与唯一真源约定
* **工程与论文唯一真源（Pure ASCII Open-Source Repo）**：本仓库根路径（本地默认 `T:\Open-Source\FACET\`）——统一承载 `docs/`（含 `docs/01_requirements/SRS.md`）、`assets/`、`py_facet/`、`vk_facet/`、`artifacts/` 与 `paper/`，采用 Git 管理，面向开源作品集公开发布。
* **外部课程归档与提交区（`<COURSE_ARCHIVE_DIR>` / `<COURSE_SUBMISSION_DIR>`）**：独立置于本仓库之外，存放课程原始要求、前期选题归档与最终提交 PDF 成品副本，不进入本仓库版本历史。

### 1.3 专业术语与缩略语表

| 术语 / 缩写 | 全称与在本项目中的精确定义 |
| :--- | :--- |
| **PBR** | Physically Based Rendering；本基准限定为 7 标量通道：Linear Albedo (3) + OpenGL `+Y` Tangent Normal XY (2) + Roughness (1) + Metallic (1) |
| **Iso-bpp** | 严格等码率（Total Effective Bits Per Pixel），精确计入量化特征网格/核中心、解码器权重与元数据头的全部磁盘存储字节 |
| **GGX / BRDF** | Trowbridge-Reitz (GGX) 微表面法线分布函数驱动的 Cook-Torrance 双向反射分布函数（全程 `FP32` 执行） |
| **$\text{\FLIP}$** | NVIDIA 感知图像差异评估器（Andersson et al., HPG 2020），本基准采用 `LDR-FLIP`（sRGB 输入，默认 `67 PPD`） |
| **STE** | Straight-Through Estimator，训练末段直通估计器伪量化微调技术，用于对齐 `UINT8`/`FP16` 硬件推理精度 |
| **TMU** | Texture Mapping Unit，GPU 固定功能纹理采样、双线性插值与硬件块解压单元 |
| **`BCn-Mip`** | 桌面硬件块压缩跨分辨率码率对齐协议（`BC7_SRGB` + `BC5_UNORM` + `BC4_UNORM`×2，严格采用真实引擎 2 的幂次分辨率 $256^2 / 512^2 / 1024^2$，对应 1.50 / 6.00 / 24.00 bpp；12.00 bpp 表内记 `—` 且 RD 曲线虚线连接） |
| **`ASTC-Var`** | 移动端可变块尺寸压缩参考（ARM `astcenc` 离线编解码），仅用于 RD 质量曲线，不计入桌面硬件耗时 |
| **CoopVec** | Vulkan 硬件协作向量扩展 `VK_NV_cooperative_vector`，支持单着色器调用（Per-Invocation）级 Tensor Core 稠密矩阵向量乘 |
| **RTM** | Requirements Traceability Matrix，全链路需求追踪矩阵 |

---

## 2. 总体描述与系统边界（Overall Description & Scope）

### 2.1 双栈解耦系统架构

```mermaid
flowchart LR
    A["DR-01/02: 16 套 4x4 分层 1K PBR 数据集 (OpenGL +Y)"] --> B["py_facet: PyTorch 训练 / STE 伪量化 / FP32 可微 GGX"]
    A --> C["DR-05/06: Compressonator (BCn-Mip) & astcenc (ASTC-Var)"]
    B --> D["IR-01: .facet 64B-Header 平面二进制权重包"]
    C --> E[".dds 桌面硬件纹理 & .astc 离线解码图"]
    D --> F["vk_facet: C++20 Vulkan 1.4 + Slang Fullscreen Fragment 评测核"]
    E --> F
    F --> G["路径 A: Scalar FP16 解码 (VkImage TMU / SSBO) + FP32 GGX"]
    F --> H["路径 B: VK_NV_cooperative_vector (7->8/16 Pad) + FP32 GGX"]
    F --> I["路径 C: 硬件 TMU 原生采样基准 (BCn-Mip) + FP32 GGX"]
    G --> J["FR-15/16: 离屏导出、分层一致性校验 (NFR-02) 与 vkCmdWriteTimestamp2"]
    H --> J
    I --> J
    J --> K["FR-17 / PR-08: 原始 CSV、自动曲线与拼图 (Fig.1/3/4) + 手绘架构图 (Fig.2) -> IEEE 论文"]
```

### 2.2 交付基线与 MoSCoW 优先级策略
* **唯一交付基线**：完整全量 `FACET` 双栈评测系统与 $\ge 8$ 页 IEEE 英文论文为唯一交付基线，不设降级回退分支。
* **严格优先级隔离原则（零 `P0→P1` 反向依赖）**：
  - **`P0`（Must-Have 核心闭环）**：构成完整 IEEE 论文（$\ge 8$ 页双栏，不设上限）科学闭环、双栈分层一致性验证与硬件协同结论的全部必备功能、**5 类核心神经表征**、2 类块压缩锚点及全部论文规范。所有 `P0` 需求均可独立完成验收，**严禁反向依赖任何 `P1` 条目**。
  - **`P1`（Should-Have 可选增强）**：在 `P0` 核心闭环跑通后补齐的增强项，包括 `FR-05`（`Multi-Res HashGrid + Tiny MLP` 同族哈希冲突对照）、`FR-18`（交互式/离屏 HDRI 材质球展示导出）与 `CR-04`（开源仓库公开发布修饰）。若 `FR-05` 交付，则无缝扩展纳入全部评测表格与图表作为第 6 类神经表征。

### 2.3 目标硬件与软件运行环境约束
* **基准算力硬件**：单张消费级 **NVIDIA GeForce RTX 4060 Laptop GPU**（8188 MiB VRAM，Ada Lovelace，Driver $\ge 621.47$，Vulkan 1.4.357）。
* **已实测确认的硬件能力边界**：
  - 支持 `VK_NV_cooperative_vector` (rev 4)、`VK_KHR_cooperative_matrix` (rev 2)、`textureCompressionBC = true`；
  - **不支持** `textureCompressionASTC_LDR/HDR`（`= false`），桌面端严禁尝试硬件解码 ASTC。
* **开发与编译工具链**：
  - Python 栈：`uv` 管理的独立 **Python 3.13** 虚拟环境 + 官方 CUDA 12.8 PyTorch wheel；
  - C++ 栈：MSVC (Visual Studio Community) + CMake + Ninja + Vulkan SDK 1.4 + Slang 编译器；
  - 论文编译栈：本地 **TeX Live 2026**（`pdflatex` / `latexmk` / `bibtex`）为主，保持 Overleaf 100% 兼容。

### 2.4 三大核心研究问题（Research Questions）
* **RQ1（归纳偏置与误差传播）**：全局谱基、连续局部核/样条与离散多尺度网格在严格等码率下的重建误差，经 Cook-Torrance GGX 算子传播后分别呈现何种结构性失效模态？
* **RQ2（训练目标对齐）**：在训练目标中引入切线法线余弦角误差与对数压缩在线可微 GGX 重打光损失，能弥合多少贴图域与着色域的保真度鸿沟？哪些残余伪影属于损失函数无法挽救的归纳偏置结构性瓶颈？
* **RQ3（硅片级存算协同）**：在内联部署至原生 Vulkan Fragment 着色器并对比常规标量 `FP16` ALU 与 `VK_NV_cooperative_vector` 硬件协作向量时，硬件 TMU 双线性插值、超越函数开销、访存局部性与存算解耦程度如何重塑三维帕累托前沿？

---

## 3. 数据与物理资产需求（Data & Asset Requirements）

| 需求 ID | 优先级 | 需求名称 | 规格描述 | 量化验收判据（Acceptance Criteria） |
| :---: | :---: | :--- | :--- | :--- |
| **`DR-01`** | `P0` | 16 套 4×4 分层 CC0 PBR 数据集 | 从开源 CC0 库（Poly Haven）精选 16 套高质量 PBR 材质，严格按微表面与频谱特征分为 4 组 × 4 套：① 低粗糙度镜面/拉丝金属（$r \in [0.08, 0.35]$，高金属度 $\bar{m} \ge 0.90$）；② 高频微凹凸硬表面（纯介质砖石/雕刻，`metallic_policy="force_dielectric"` 锁死 $m=0$）；③ 高频周期编织织物（纯介质织物，`force_dielectric` 清除上游非物理金属度脏图）；④ 强边缘混合表面（3 套含真实空间 `Metal` 贴图的金属–介质锈蚀/涂漆边界 + 1 套高反差釉面瓷砖–哑光勾缝阶跃）。 | `assets/manifest.json` 完整记录全部 16 套材质的 ID、分组、CC0 来源 URL、`source_normal_convention`、`metallic_policy`、`roughness_calibration` 与 SHA256 校验和；每组恰好 4 套，无缺通道与非物理金属度污染材质。 |
| **`DR-02`** | `P0` | 7 通道规范化、色彩空间与 OpenGL `+Y` 法线严控 | 全部材质统一清洗至 $1024 \times 1024$ 无缝分辨率，输出 7 标量通道：Linear Albedo $\mathbf{a}_{\text{lin}} \in [0,1]^3$（由 sRGB 按 IEC 61966-2-1 精确反伽马转换）；**强制锁定 OpenGL 切线空间法线标准（`+X` 右、`+Y` 上、`+Z` 朝外）**，清洗管线依据 `manifest.json` 对 DirectX (`-Y`) 来源资产自动执行 $n_y \leftarrow -n_y$ 翻转，存储 $\mathbf{n}_{xy} \in [-1,1]^2$（着色时在 `FP32` 下重构 $n_z = \sqrt{\max(0, 1 - n_x^2 - n_y^2)}$ 并单位化）；Roughness $r \in [0,1]$（着色时锁死 $\alpha = \max(r^2, 0.04^2)$；针对第 1 组中 3 套原始扫描偏哑光的工业金属 `m02`–`m04`，透明执行保留真实微划痕分布的 `affine_p01_p99` 仿射粗糙度压测校准至 $[0.08, 0.35]$ 并全量记录于 `manifest.json`，`m01_blue_metal_plate` 保持 100% 原生低粗糙度）；Metallic $m \in [0,1]$。未压缩基准明确为 **56.00 bpp（7.00 MiB）**。 | 自动化校验脚本确认 16 套材质维度均为 $1024^2$、无 NaN/Inf、重构法线模长 $\|\hat{\mathbf{n}}\|_2 \in [1-10^{-5}, 1+10^{-5}]$；通过物理通道不变式集成门禁与顶部单向光法线球可视化抽检（0 套凹凸翻转）。 |
| **`DR-03`** | `P0` | 定量轨正交平面与闭式解析光源配置 | 为彻底消除透视光栅化插值与蒙特卡洛采样噪声，定量评测严格锁定**全屏 $1:1$ 正交纹素平面**（每像素精确对应单个 $1024^2$ 纹素），在全图施加空间恒定的解析平行光方向 $\mathbf{l}_i$、平行视角方向 $\mathbf{v}_i$ 与固定光源辐照度 $L_i$（统一固化于 `assets/lights_quant.json`，默认白光辐照度标量 $E_i \in [2.5, 4.0]$ 随视角固定）。每套材质配置 8 组视角–光源组合，覆盖正面低角（$\theta_v = 15^\circ$）、中角（$45^\circ$）及**掠射角压测区（$\theta_v \in [70^\circ, 80^\circ]$）**；线性辐射度经闭式 **Reinhard 色调映射 $c/(1+c)$** 后转 sRGB `[0,1]`。 | PyTorch 与 Vulkan 加载同一 `lights_quant.json`，在未压缩真值材质上渲染的 8 帧 sRGB 输出逐像素最大绝对误差 $< 1\times 10^{-4}$。 |
| **`DR-04`** | `P0` | 定性轨展示资产隔离 | 选用 2 张高对比度室外/室内 CC0 HDRI 环境光与标准 3D UV 曲面材质球/斜置平面，仅用于论文视觉对比插图（Fig. 1、Fig. 3），与定量评测指标严格物理隔离。 | 评估脚本禁止将 `showcase/` 目录渲染图纳入 Table II 或 `metrics_summary.csv` 定量统计均值。 |
| **`DR-05`** | `P0` | 桌面硬件块压缩 `BCn-Mip` 资产与无损下采样规范 | 严格遵循真实引擎 2 的幂次 Mip 链生成 3 档桌面锚点：$256^2$（**1.50 bpp**）、$512^2$（**6.00 bpp**）、原生 $1024^2$（**24.00 bpp** 硬件上限）；**12.00 bpp 处不强造非 2 次幂分辨率，表内明确标记 `—` 且 RD 曲线虚线连接**。下采样强制规范：Albedo 先反伽马至线性空间经 **Lanczos-3** 滤波下采样后再转 sRGB；Normal XY 经 Lanczos-3 下采样后**强制单位化**再量化；Roughness/Metallic 线性空间 Lanczos-3 下采样。调用 `Compressonator` 统一开启 **`-EncodeWith HPC -Quality 1.0`** 编码为 `BC7`（Albedo，148B DX10 头内标记 `DXGI_FORMAT_BC7_UNORM=98`，`vk_facet` 侧必须强制绑定 `VK_FORMAT_BC7_SRGB_BLOCK`）+ `BC5`（Normal XY，128B Legacy DX9 `ATI2` 头 → `VK_FORMAT_BC5_UNORM_BLOCK`）+ `BC4`×2（Roughness/Metallic，128B Legacy DX9 `ATI1` 头 → `VK_FORMAT_BC4_UNORM_BLOCK`）。 | 16 套 × 3 档共 48 组（192 个 `.dds`）硬件纹理全部通过混合 DDS 头部与载荷字节校验，可被 `vk_facet` 零报错加载并走原生 TMU 硬件解码，实际有效存储码率精确等于 1.50 / 6.00 / 24.00 bpp。 |
| **`DR-06`** | `P0` | 移动变码率参考 `ASTC-Var` 资产与防稻草人编码参数 | 调用 ARM `astcenc` 统一使用 **`-thorough`** 质量档位进行 3 组贴图打包离线编解码并导出高精 PNG/EXR：① Albedo RGB 使用 **`-cs`**（sRGB 感知误差优化）；② Normal XY 使用 **`-cl -normal`**（2 通道法线角误差专用优化）；③ Roughness/Metallic 打包至 `RG` 通道并使用 **`-cl -cw 1 1 0 0`**（零权重屏蔽空白 B/A 通道，杜绝比特浪费）。覆盖 $12\times 12$（2.67 bpp）、$8\times 8$（**精确 6.00 bpp**）、$6\times 6$（10.67 bpp）、$4\times 4$（**精确 24.00 bpp**）。 | 全部 16 套 × 4 档解压缩贴图成功落盘，仅用于生成离线 RD 质量曲线与 Table II 质量列，效率列严格标记为 `—`。 |

---

## 4. 系统功能需求（Functional Requirements）

### 4.1 码率核算与 PyTorch 训练栈（`py_facet/`）

| 需求 ID | 优先级 | 需求名称 | 规格描述 | 量化验收判据（Acceptance Criteria） |
| :---: | :---: | :--- | :--- | :--- |
| **`FR-01`** | `P0` | 字节级 Iso-bpp 自动配平与审计器 | 实现公式 $\mathrm{bpp}_{\text{total}} = \frac{8 \times (B_{\text{grid/centers}} + B_{\text{decoder}} + B_{\text{meta}})}{1024 \times 1024}$ 的精确字节核算器，在 $1024^2$ 分辨率下按 $1.00\text{ bpp} \equiv 128\text{ KiB}$ 为每类神经模型自动解算 1.50 bpp（192 KiB）、6.00 bpp（768 KiB）、12.00 bpp（1,536 KiB）三档结构超参。 | 任意模型导出 `.facet` 文件后，其实际磁盘文件大小（含 64B Header）与目标档位预算的相对偏差 $\le \pm 1.0\%$，并自动写入预算审计表（支撑 Table I）。 |
| **`FR-02`** | `P0` | 全局谱逼近模型族 | 实现 `Fourier-MLP`（多频正余弦位置编码 + 稠密 ReLU/GELU MLP）与 `SIREN`（$\sin(\omega_0 \mathbf{W}\mathbf{x}+\mathbf{b})$ 周期初始化与激活），全量权重以 `FP16` 核算并配平至 3 档码率。 | 5,000 步内稳定收敛且无梯度爆炸；6.00 bpp 档自动配平至 ~393K `FP16` 参数并正常导出 `.facet`。 |
| **`FR-03`** | `P0` | 连续局部核与局部样条模型族（闭式无歧义定义） | 实现呼应课程第 5 章的两类严格 $O(1)$ 局部逼近模型：<br>① **`Local 2D-RBF`**：将 $[0,1]^2$ 划分为 $G \times G$ 规则网格，每单元存储 $K=1$ 个局部各向同性高斯核（中心偏移 $(\Delta u,\Delta v)\in[-0.5,0.5]^2$ `FP16`、对数倒数宽度 $\log\gamma$ `FP16`、7 维物理通道值 $\mathbf{v}\in\mathbb{R}^7$ `FP16`，每单元精确 $20\text{ Bytes}$）；前向仅查询所在及 $3\times 3$ 邻域共 9 个核，执行 Nadaraya-Watson 归一化混合 $\hat{\mathbf{y}}(u,v)=\frac{\sum_{k=1}^9 \exp(-\gamma_k\|\mathbf{x}-\mathbf{c}_k\|^2)\mathbf{v}_k}{\sum_{k=1}^9 \exp(-\gamma_k\|\mathbf{x}-\mathbf{c}_k\|^2)+10^{-6}}$（严格 9 次 `exp()`、零矩阵乘）。<br>② **`Grid-KAN`**：由 **2D 局部潜特征网格**（$G \times G \times C$，`UINT8` 非对称量化双线性插值）串联 **轻量 2 层 1D 三次 B 样条 KAN 解码器**（$C \to H \to 7$，如 $12 \to 12 \to 7$，每条边遵循 Liu et al. 2024 采用 8 控制节点 `FP16` 1D 三次 B 样条 + SiLU 残差 $\phi_{j,i}(z_i) = w_b\,\mathrm{SiLU}(z_i) + \sum_{m=0}^3 c_{j,i,k+m} B_{3,m}(t)$），兼顾大存储容量与真实 1D 边样条 KAN 机理。 | 两类模型单纹素访存与算子数均为常数 $O(1)$，在 RTX 4060 上微批次训练显存峰值 $\le 3.0\text{ GB}$，且数学公式可 1:1 精确映射至 Slang 着色器并通过 `NFR-02` 校验。 |
| **`FR-04`** | `P0` | 离散多尺度特征网格模型 | 实现 **`Multi-Scale Grid + Tiny MLP`**（无哈希冲突多分辨率 `UINT8` 非对称量化潜特征金字塔 + 极小稠密 `FP16` MLP，支持隐层宽度 16/32/64 配置），训练期采用纯 PyTorch 矢量化双线性插值，部署期直接映射 Vulkan `VkImage`（`VK_FORMAT_R8G8B8A8_UNORM`）硬件 TMU 双线性采样。 | 1.5/6.0/12.0 bpp 三档均实现存算解耦（特征金字塔占 $\ge 90\%$ 磁盘字节，Tiny MLP 固定极小算力），5,000 步单材质训练耗时 $\le 60\text{ s}$。 |
| **`FR-05`** | `P1` | 离散多分辨率哈希网格同族对照 | 实现 **`Multi-Res HashGrid + Tiny MLP`**（纯 PyTorch 矢量化空间哈希索引多分辨率 `UINT8` 表 + 同构 `FP16` Tiny MLP，部署期走 `SSBO` 手动 4-tap 双线性插值），与 `FR-04` 保持完全一致的总字节预算与 MLP 宽度，专门隔离并检验“哈希冲突 vs. 稠密金字塔”对高频法线与访存延迟的双重影响。 | 作为 `P1` 扩展交付时，可直接复用全部训练、导出、Vulkan 与绘图管线，并在高频硬表面组中输出与 `Multi-Scale Grid` 同台对比的法线角误差、`\FLIP` 与帧耗时。 |
| **`FR-06`** | `P0` | 微批次训练引擎、主矩阵默认损失与末段 STE | **主实验矩阵（Table II 全部 16 材质 × 5 P0 模型 × 3 档位 = 240 次）严格锁定使用 `Isotropic Texture MSE` 训练**，以纯净衡量各表征在传统 2D 像素监督下的原生归纳偏置缺陷。统一采用随机连续 UV 微批次采样（`Batch = 65,536` texels/step）、**统一总步数 5,000 steps**（前 4,000 步 AMP 混合精度 + 最后 1,000 步 [20%] 自动开启 STE 伪量化模拟 `UINT8` 特征表与 `FP16` 权重）、AdamW + 余弦退火，并固化族别公平学习率（`Multi-Scale Grid`/`HashGrid` `1e-2`、`Fourier-MLP`/`Local 2D-RBF`/`Grid-KAN` `1e-3`、`SIREN` `1e-4`）。 | 开启 STE 后，量化导出权重相对浮点权重的 Relit PSNR 跌落 $\le 0.25\text{ dB}$；训练引擎支持断点续训并完整记录每轮耗时与显存峰值。 |
| **`FR-07`** | `P0` | `FP32` 可微闭式 Cook-Torrance GGX 渲染器 | 用纯 PyTorch 实现标准微表面物理着色器（GGX $D$ + Height-Correlated Smith $G_2$ + Schlick $F$ + 能量守恒漫反射 $(1-m)(1-F)\mathbf{a}_{\text{lin}}/\pi$）。**强制规定解码后所有物理着色计算、闭式 Reinhard 色调映射 $c/(1+c)$ 与 IEC 61966-2-1 sRGB 编码全程在 `FP32` 下执行**，彻底杜绝 $\alpha^2 = 2.56\times 10^{-6}$ 在 `FP16` 下的下溢/溢出。 | 反向传播梯度零 NaN/Inf（含 $r=0.04$ 极限光滑金属边界单测），且与 Vulkan Slang 实现满足 `NFR-02` 两级一致性红线。 |
| **`FR-08`** | `P0` | 物理引导混合损失消融模块（量级对齐 + 色调映射一致） | 锁定 6.00 bpp 主流档及 4 套代表材质（每组 1 套），**直接复用 `FR-06` 主矩阵中对应的 20 次 `Isotropic Texture MSE` 结果作为对照**，新增 **20 次**（若交付 P1 `FR-05` 则额外 +4 次）`Physically-Guided Hybrid Loss` 训练：$\mathcal{L}_{\text{phys}} = \lambda_a \|\hat{\mathbf{a}}_{\text{lin}}-\mathbf{a}_{\text{lin}}\|_1 + \lambda_n \|\hat{\mathbf{n}}-\mathbf{n}\|_1 + \lambda_r \|\log(\hat{r}+\delta)-\log(r+\delta)\|_1 + \lambda_m \|\hat{m}-m\|_1 + \lambda_{\text{relit}}\,\frac{1}{4}\sum_{k=1}^4\|\hat{I}_{\text{sRGB}}^{(k)} - I_{\text{sRGB}}^{(k)}\|_1$（法线采用一阶单位向量 L1 避免二阶 $1-\cos\theta$ 梯度饿死；在线可微 GGX 重打光每步采样 4 组随机光 [2 常规 + 2 掠射]，在天然有界 Reinhard + IEC sRGB `[0,1]` 感知空间计算 L1 防 HDR 爆炸且直接对齐评测空间）。默认固定权重 $(\lambda_a=1.0, \lambda_n=1.0, \lambda_r=0.5, \lambda_m=0.5, \lambda_{\text{relit}}=0.5, \delta=0.05)$，严禁在测试集上网格搜参。 | 自动化脚本完成 20 次 P0 消融训练并与复用的 20 次 MSE 基准配对汇总，无梯度发散与量级失衡，产出 Table III 完整数据 CSV。 |
| **`FR-09`** | `P0` | `.facet` 平面二进制权重导出器 | 将训练并 STE 伪量化完成的模型按 `IR-01` 精确 64-Byte Header 契约打包为单个 `.facet` 二进制文件，在头内写入覆盖 `[64..total_bytes-1]` 的 IEEE 802.3 `CRC32`，并在伴随清单 `artifacts/export_manifest.json` 中记录全文件 `SHA256` 与分节字节统计。 | 覆盖全部 **5 类 P0 核心模型**（若 `FR-05` 交付则无缝支持第 6 类），PyTorch 反序列化回读权重逐字节一致误差为 $0$。 |

### 4.2 原生 C++20 Vulkan 1.4 / Slang 离屏评测核（`vk_facet/`）

| 需求 ID | 优先级 | 需求名称 | 规格描述 | 量化验收判据（Acceptance Criteria） |
| :---: | :---: | :--- | :--- | :--- |
| **`FR-10`** | `P0` | 极简 Vulkan 1.4 Fullscreen Fragment 离屏框架 | 基于 C++20、`vk-bootstrap`、`VMA`、`volk` 与 CMake/Ninja 构建无窗口离屏评测程序 `vk_facet.exe`。**统一锁定 Graphics Pipeline + Fullscreen Triangle Fragment Shader 架构**（真实契合游戏 G-Buffer/Forward 材质着色器执行微架构），支持 $1024\times 1024$（分层一致性与指标帧导出）与 $1920\times 1080$（实时性能压测）双分辨率。 | Debug 模式下开启 Vulkan Validation Layers 跑完完整初始化、渲染与销毁流程，实现 **0 Validation Errors / 0 Memory Leaks**。 |
| **`FR-11`** | `P0` | `.facet` 通用二进制加载与显存路径映射 | 在 C++ 侧零第三方重型依赖严格按 `IR-01` 64-Byte Header 解析并校验 `CRC32`。按模型类型精准映射设备显存资源：**`Multi-Scale Grid` 的 `UINT8` 特征金字塔上传至 `VkImage`（`VK_FORMAT_R8G8B8A8_UNORM`）走硬件 TMU 双线性采样**；`Fourier-MLP`、`SIREN`、`Local 2D-RBF`、`Grid-KAN`（及可选 P1 `HashGrid`）的特征/参数上传至 Device-Local `SSBO`。 | 全部 **5 类 P0 核心模型**（及可选 P1 `HashGrid`）的 `.facet` 均可正确加载；遇到非法 Magic、版本错配、`CRC32` 校验失败或越界偏移时立即返回非零退出码并输出诊断信息。 |
| **`FR-12`** | `P0` | 桌面硬件块压缩 `BCn-Mip` TMU 着色器 | 加载 `DR-05` 生成的混合头 `.dds` 硬件纹理（按 `pixelFormat.fourCC == "DX10"` 区分 148B DX10 与 128B `ATI1`/`ATI2` 偏移，并对 `albedo_bc7.dds` 强制绑定 `VK_FORMAT_BC7_SRGB_BLOCK`），在同款 Fullscreen Fragment Shader 中使用 `VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE` 采样器执行显式双线性采样 `SampleLevel(..., 0)`（与 PyTorch `align_corners=False` 边界 100% 等价）经 `FP32` GGX 闭式着色。 | `BCn-Mip` 1.50 / 6.00 / 24.00 bpp 三档均零报错渲染，通过 `NFR-02` Layer 2 一致性校验并产出稳定的 TMU 硬件基准耗时。 |
| **`FR-13`** | `P0` | 全模型标量 `FP16` 内联解码 + `FP32` GGX 着色器 | 使用 **Slang** 编写并编译为 SPIR-V，实现全部 **5 类 P0 核心模型**（若交付 P1 `FR-05` 则扩展实现 `HashGrid` `SSBO` 4-tap 插值）的逐像素标量 `float16_t` 内联神经解码；解码输出的 7 通道物理属性**立即提升至 `FP32`** 执行法线单位化、闭式 GGX、Reinhard 色调映射与 sRGB 编码。 | 全部 P0 模型（及可选 P1 模型）均支持 `--dump-raw`（导出 7 通道解码缓冲）与 `--dump-relit`（导出 sRGB 重打光帧），100% 通过 `NFR-02` 两级一致性红线。 |
| **`FR-14`** | `P0` | `VK_NV_cooperative_vector` 硬件张量加速路径 | 面向 `Multi-Scale Grid + Tiny MLP`（若交付 P1 `FR-05` 亦扩展支持 `HashGrid`），启动时经 `vkGetPhysicalDeviceCooperativeVectorPropertiesNV` 校验支持维数，调用 `vkCmdConvertCooperativeVectorMatrixNV` 将行主序 `FP16` MLP 权重转为驱动最优布局；**针对 7 通道输出层执行运行时 0-Padding 对齐至硬件要求的 8 或 16 通道**（该运行时补零仅存于 GPU 转换后缓冲，不计入 `.facet` 磁盘 Iso-bpp，并单独记录显存增量），支持隐层宽度 16/32/64 消融。 | 在 RTX 4060 上成功启用硬件协作向量，输出帧相对同模型 Scalar `FP16` 路径满足 `NFR-02` Layer 2 红线，并准确记录硬件加速比与转换后显存开销。 |
| **`FR-15`** | `P0` | 防漂移 `vkCmdWriteTimestamp2` 硬件计时器 | 使用 Vulkan 1.3/1.4 `vkCmdWriteTimestamp2`（起始 `VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT`、结束 `VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT`，每帧前后插入显式 `vkCmdPipelineBarrier2` 杜绝命令重叠与 CPU 气泡）测量纯 GPU Pass 耗时：每配置执行 **200 帧预热 + 500 帧连续采样**，剔除前后 5% 毛刺，配置间插入 1–2 s 冷却间隔并按随机交错顺序跑 3 轮，同步采集 `nvidia-smi` 稳态核心频率与结温写入日志。 | 3 轮重复测量的 P50 耗时变异系数（$\text{CV} = \sigma/\mu$）满足 `< 2.0%`，结果按 `IR-02` Schema 自动落盘。 |

### 4.3 三维评测与数据驱动出图流水线

| 需求 ID | 优先级 | 需求名称 | 规格描述 | 量化验收判据（Acceptance Criteria） |
| :---: | :---: | :--- | :--- | :--- |
| **`FR-16`** | `P0` | 三维指标自动化评估器（锁定子参数） | 统一计算并汇总三大维度指标：<br>① **贴图域**：Linear/sRGB Albedo PSNR、OpenGL Tangent Normal Mean & P99 Angular Error（$^\circ$）、Roughness & Metallic MAE；<br>② **着色域**（8 帧解析光均值）：Relit PSNR (sRGB)、**NVIDIA `LDR-\FLIP`**（sRGB `[0,1]` 输入，默认 **`67 PPD`**，汇报 Mean & P95）、**`LPIPS`（`AlexNet v0.1` 骨干）**、**Top-10% 高光掩码区局部 RMSE**（掩码严格按真值渲染图的**纯镜面分量亮度**每视角前 10% 分位构造，在 Reinhard+sRGB `[0,1]` 空间计算 RMSE）；<br>③ **效率域**：总有效 bpp（存储字节由 `actual_bpp / 8` 唯一表达）、训练时长（s）、1080p Vulkan P50/P95/IQR 耗时（ms）、每纹素理论 MACs（`macs_per_texel`）与**全栈统一运行期每纹素理论访存字节数**（`bytes_per_texel`：网格 4-tap / 9 核取数 + 解码权重；`BCn-Mip` 为 4 贴图 × 4-tap = `12.00 B`）。 | 一键脚本产出无缺失值的 `artifacts/metrics_summary.csv`，并自动计算“贴图 PSNR vs. 重打光 `\FLIP`”的 Spearman 秩相关系数。 |
| **`FR-17`** | `P0` | 数据驱动出版级图表与 LaTeX 表格生成器 | 依据原始 CSV 与渲染帧自动生成论文全部**数据驱动型**视觉资产至 `paper/figures/` 与 `paper/tables/`：① Fig. 1 首页 Teaser 渲染裁剪与 `\FLIP` 误差条；② Fig. 3 四类材质重打光局部放大 + 法线角误差 & `\FLIP` 热力图；③ Fig. 4 三联矢量 PDF 曲线（RD 曲线含 `BCn-Mip` 6→24 bpp 虚线包络、PSNR–`\FLIP` 散点脱节图、1080p ms–`\FLIP` 帕累托前沿含 CoopVec 跃迁箭头）；④ 自动格式化 Table I–III LaTeX 表格片段（同码率最优 **加粗**、次优 <u>下划线</u>）。*注：概念架构图 `fig2_arch.pdf` 归属 `PR-08` 人工矢量制图，不纳入本脚本验收。* | 所有曲线图为纯矢量 PDF（字号匹配 IEEE 8pt/9pt、无文字重叠），所有放大拼图 $\ge 300\text{ DPI}$ 无插值糊化。 |
| **`FR-18`** | `P1` | 定性材质球与 HDRI 展示帧导出模式 | 支持在离屏模式下加载 `DR-04` 展示轨 HDRI 与 UV 球体网格，渲染高对比度曲面重打光图以丰富 Fig. 1 与 Fig. 3 视觉表现力。 | 稳定导出 $1024^2$ 无噪点展示帧至 `artifacts/renders/showcase/`，与定量输出目录物理隔离。 |

---

## 5. 外部接口与数据格式契约（External Interfaces & Schemas）

| 接口 ID | 优先级 | 接口名称 | 契约细节 |
| :---: | :---: | :--- | :--- |
| **`IR-01`** | `P0` | `.facet` 严格 64-Byte Header 平面二进制权重包契约 | 小端字节序（Little-Endian），Header 严格 **64 Bytes**，各数据分节起始偏移均为 16-Byte 对齐：<br>`[0..3] char magic[4]="FCT1"`；`[4..7] uint32 version=1`；`[8..11] uint32 model_type`（1=FourierMLP, 2=SIREN, 3=LocalRBF, 4=GridKAN, 5=MultiScaleGrid, 6=HashGrid）；`[12..15] uint32 loss_tag`（0=TexMSE, 1=PhysHybrid）；`[16..19] uint32 width=1024`；`[20..23] uint32 height=1024`；`[24..27] uint32 total_bytes`（精确文件总字节，上限 4 GiB）；`[28..31] uint32 flags`（bit0=OpenGL `+Y` 法线，bit1=`VkImage` `UNORM` 特征表，bit2=启用 STE，bit3=`meta` 含 `UNORM` scale/bias `FP32` 数组）；`[32..35] uint32 meta_offset`；`[36..39] uint32 meta_size`；`[40..43] uint32 grid_offset`；`[44..47] uint32 grid_size`；`[48..51] uint32 decoder_offset`；`[52..55] uint32 decoder_size`；`[56..59] uint32 crc32`（IEEE 802.3 CRC32，严格校验字节区间 `[64 .. total_bytes-1]`）；`[60..63] uint32 reserved=0`。<br>全文件 `SHA256` 校验和独立记录于 `artifacts/export_manifest.json`，不占用二进制头。 |
| **`IR-02`** | `P0` | 统一实验日志 CSV/JSON Schema | 主汇总表 `artifacts/metrics_summary.csv` 必选字段：`run_id, material_id, category, model, priority_tier, target_bpp, actual_bpp, loss_type, exec_path, albedo_psnr, normal_mae_deg, normal_p99_deg, rough_mae, metal_mae, relit_psnr, flip_mean, flip_p95, lpips_alex, spec_top10_rmse, train_sec, vk_1080p_p50_ms, vk_1080p_p95_ms, vk_1080p_iqr_ms, vk_run_cv_pct, gpu_clock_mhz, gpu_temp_c, macs_per_texel, bytes_per_texel, layer1_max_abs_err, layer1_mae, layer1_p999, layer2_mae, layer2_p999`。 |
| **`IR-03`** | `P0` | 双栈无交互 CLI 接口契约 | • Python 栈：`uv run python -m py_facet.cli <prepare\|train\|export\|eval\|plot> --config <yaml>`<br>• Vulkan 核：`vk_facet.exe --mode <parity\|bench\|bcn> --input <path.facet\|dds_dir> --lights <lights_quant.json> --exec <scalar\|coopvec\|tmu> --res <1024\|1080p> [--dump-raw] [--dump-relit] --out <dir>`<br>成功返回 `0`，参数/扩展/CRC/校验失败返回非零码并向 `stderr` 打印结构化诊断。 |
| **`IR-04`** | `P0` | 资产清单与论文图表路径绑定 | `assets/manifest.json` 为 16 套材质与数据源信息的唯一入口；`FR-17` 自动生成资产固定落盘至 `paper/figures/fig1_teaser.pdf`、`fig3_qualitative.pdf`、`fig4_pareto.pdf` 及 `paper/tables/table1_budget.tex`、`table2_main.tex`、`table3_ablation.tex`；人工矢量绘制的系统架构图单独归档至 `paper/figures/fig2_arch.pdf`（见 `PR-08`）。 |

---

## 6. 非功能与工程质量需求（Non-Functional Requirements）

| 需求 ID | 优先级 | 质量属性 | 量化约束与验证标准 |
| :---: | :---: | :--- | :--- |
| **`NFR-01`** | `P0` | 单卡显存上限 | 在 RTX 4060 Laptop (8 GB VRAM) 上，全部 P0 模型（及可选 P1 模型）在微批次 `65,536` 下的训练显存峰值必须 **$\le 3.0\text{ GB}$**（保留 $\ge 2.5\times$ 安全余量），全量批处理零 OOM。 |
| **`NFR-02`** | `P0` | 分层双栈数值一致性红线 + `FP32` 着色隔离 | ① **精度域强制隔离**：神经网络权重解码在 `FP16`（及 `UINT8` 特征表）执行，解码输出的 7 通道立即升精度至 **`FP32`**，后续法线重构、Cook-Torrance GGX、Reinhard 色调映射与 sRGB 编码全程强制 `FP32`。<br>② **Layer 1（7 通道原始解码缓冲一致性）**：同 `.facet` 权重下对比 PyTorch 量化解码与 Vulkan `--dump-raw`——纯 `SSBO`/MLP 模型（`Fourier-MLP`、`SIREN`、`Local 2D-RBF`、`Grid-KAN` 及可选 `HashGrid`）满足 $L_\infty < 1\times 10^{-3}$；硬件纹理采样模型（`Multi-Scale Grid` 使用 `VkImage` TMU 8-bit 亚纹素插值）满足 $\mathrm{MAE} < 5\times 10^{-4}$ 且 $P99.9 < 5\times 10^{-3}$。<br>③ **Layer 2（闭式重打光 sRGB 一致性）**：在 `DR-03` 解析光源 + Reinhard 色调映射后的 sRGB `[0,1]` 帧上，全路径均满足逐像素 $\mathrm{MAE} < 5\times 10^{-4}$；其中纯 `SSBO` 模型、同硬件 `CoopVec vs Scalar` 路径及硬件解码隔离 `BCn-Mip` 满足 $P99.9 < 2\times 10^{-3}$，跨栈 `VkImage` TMU 路径（`Multi-Scale Grid` 对照 PyTorch `FP32 grid_sample`，受硬件 8-bit 亚纹素定点插值权重影响）与 Layer 1 对称满足 $P99.9 < 7\times 10^{-3}$。 |
| **`NFR-03`** | `P0` | 硬件计时防漂移与可重复性 | Vulkan 计时须在插电 + Windows 高性能电源模式下运行，强制 200 帧预热 + 500 帧 `vkCmdWriteTimestamp2` 采样 + 配置间 1–2 s 冷却间隔（若驱动支持推荐配合 `nvidia-smi -lgc` 锁定稳态频点），实时记录 `gpu_clock_mhz` 与 `gpu_temp_c`；3 轮交错复测的 P50 耗时**变异系数（标准差/均值，$\mathrm{CV} = \sigma/\mu \times 100\%$）必须 $< 2.0\%$**。 |
| **`NFR-04`** | `P0` | 硬件能力探测与严禁静默降级 | `vk_facet` 启动时必须显式查询 `textureCompressionBC`、`VK_NV_cooperative_vector` 及 `vkGetPhysicalDeviceCooperativeVectorPropertiesNV`；若设备不支持协作向量，调用 `--exec coopvec` 时必须清晰报错退出，严禁静默回退标量路径污染计时数据；桌面端严禁尝试硬件加载 ASTC。 |
| **`NFR-05`** | `P0` | 零 Windows 源码编译依赖风险 | Python 栈固定通过 `uv venv --python 3.13` 与官方 CUDA 12.8 PyTorch wheel 构建，所有多尺度网格与哈希索引均用纯 PyTorch 矢量化张量运算实现，**严禁引入需在 Windows 本地编译 CUDA 扩展的 `tiny-cuda-nn` 等高脆性依赖**。 |
| **`NFR-06`** | `P0` | 确定性与单卡一键复现算力预算 | 全局锁定随机种子（默认 `seed = 42`）与确定性采样序列；全量 **P0 训练矩阵为 `240`（16×5×3 MSE 主矩阵）+ `20`（4×5 Hybrid 消融）= `260` 次训练**（统一 5,000 步，RTX 4060 预计总耗时 **4.0–6.5 小时**；若启用 P1 `FR-05` 则额外 +48 主矩阵 + 4 消融 = +52 次，约 +0.5 小时）；全量 Vulkan 着色器计时 **$< 5$ 分钟**。 |
| **`NFR-07`** | `P0` | 纯英文 ASCII 路径与开源仓洁净度 | 全部代码、构建目录、资产清单与 LaTeX 源码均位于纯英文无空格仓库路径；`.gitignore` 屏蔽大型二进制资产、编译缓存与 LaTeX 辅助文件；仓内严禁残留历史废弃代号、个人私有本地路径、课程平台截图或次抛原型文件。 |
| **`NFR-08`** | `P0` | GPU 防超时重置（Anti-TDR）安全约束 | `Local 2D-RBF`（固定 $3\times 3$ 邻域共 9 核）与 `Grid-KAN`（固定轻量 2 层 1D 样条边）的每纹素算力严格有界 $O(1)$，单帧 1080p 渲染耗时远低于 Windows WDDM TDR 阈值（2,000 ms），杜绝驱动重置。 |

---

## 7. 论文产品与排版需求（Paper Product Requirements）

> 本节固化经中文快速原型审阅确认的 IEEE Transactions 双栏结构、图表与排版契约（**仅锁定课程下限 $\ge 8$ 页，取消页数上限**，具体最终页数与各节展开深度在 Phase 4 正式撰写阶段按实验信息密度自然确定）。

| 需求 ID | 优先级 | 需求项 | 规格描述与量化验收判据 |
| :---: | :---: | :--- | :--- |
| **`PR-01`** | `P0` | 模板、署名与页数下限红线 | 强制使用官方 `IEEEtran.cls`（`journal` 双栏紧凑模式），**单人独立完成**；最终编译 PDF 严格满足 **$\ge 8$ 页双栏（含 References）**，**不设页数上限**（允许按工程实验与图表密度自然展开，仅要求末页视觉排版均衡、避免孤行寡段）。 |
| **`PR-02`** | `P0` | 题名、摘要与关键词契约 | 英文题名锁定为 *FACET: Benchmarking Inductive Biases and Shader Co-Design of Compact Neural Representations for Relightable PBR Materials*；Abstract 严格控制在 **190–220 词**（背景痛点 → 双社区空白与基准 → 核心定量发现 → CoopVec 硬件加速结论）；配置 5 个精准 `Index Terms`。 |
| **`PR-03`** | `P0` | Introduction 逻辑三角与三点式贡献 | 含首页右上角单栏 Fig. 1：按 **Background → Challenge → Impact** 递进论述 Motivation；客观引用 NTC/NAM/TSNC/AF-NTC 与 ML INR 社区以精准锚定“双社区断层”真实 Knowledge Gap（杜绝伪空白）；显式提出 **RQ1–RQ3**，并在引言末尾采用**标准三点式（Bullet Points）**总结 3 条贡献。 |
| **`PR-04`** | `P0` | 批判性 Related Work 规范 | 严格分为 **II-A 硬件纹理块压缩**、**II-B 机器学习函数逼近与 INR（全局谱 vs. 连续局部 RBF/KAN vs. 离散网格）**、**II-C 实时神经材质与着色器硬件协同** 三条脉络横向对比批判，严禁流水账式罗列摘要。 |
| **`PR-05`** | `P0` | Benchmark 五要素完整呈现 | Section III（含跨栏 Fig. 2 与 Table I）：完整清晰交代 Benchmark 五要素（Task、16 套分层 Data、三维 Metrics、等码率/正交解析光/防漂移 Protocol、5 类 P0 [+ 可选 P1 HashGrid] + 2 硬件 Baselines），并用 `equation` 环境给出 `FP32` GGX/Reinhard 方程（`Eq. 1`）与严格 Iso-bpp 公式（`Eq. 2`）。 |
| **`PR-06`** | `P0` | 实验分析与正交消融论证深度 | Section IV（含 Table II、Fig. 3、Table III、Fig. 4，可按需增补材质分组细分表/附加可视化图）：分三子节精准回应 RQ1–RQ3：① **IV-A 主矩阵与失效模态剖析**（在统一 `Isotropic Texture MSE` 基准下定量揭示贴图 PSNR 与重打光 `\FLIP` 秩相关背离，剖析 5 类 P0 模型结构失效；若交付 P1 `FR-05` 则增补哈希冲突 vs. 稠密金字塔对照段落）；② **IV-B 物理引导损失消融**（给出对数压缩混合损失 `Eq. 3`，分离“目标失配”与“归纳偏置瓶颈”）；③ **IV-C 原生着色器微架构归因与 CoopVec 实测**（量化解释 `VkImage` TMU、存算解耦、SFU/样条非规整访存与 Tensor Core 加速收益）。 |
| **`PR-07`** | `P0` | Discussion、Limitations 与 Conclusion | Section V 结合机器学习理论综合解释现象，并坦诚列出 **3 条具体且有据可依的技术局限**（单级 $1024^2$ 未含连续多级 Mipmap 流式切换、单层各向同性 GGX 未含各向异性/次表面散射、桌面独立 GPU 未测移动端原生 ASTC 硬件能耗）；Section VI 正面回应 RQ1–RQ3 并提炼 **3 条可操作实时神经着色器工程选型法则**。严禁空泛套话。 |
| **`PR-08`** | `P0` | 核心图表与跨栏表格版面规格 | 冻结 4 幅核心图与 3 张核心表（默认覆盖全部 5 类 P0 神经模型 + 2 硬件基线；若交付 P1 `FR-05` 则同步增列第 6 行）：<br>• **Fig. 1（单栏 Teaser，自动+精修）**：6.00 bpp 相近贴图 PSNR 下的掠射角重打光高光崩坏对比 + `\FLIP` 误差条；<br>• **Fig. 2（跨栏系统架构图，人工矢量绘制 `fig2_arch.pdf`）**：PyTorch → `.facet` → Vulkan Fullscreen Fragment（`VkImage` TMU / `SSBO` / `CoopVec` / `BCn`）双栈架构与 `FP16→FP32` 误差传播链路；<br>• **Fig. 3（跨栏多材质拼图，自动生成）**：4 类材质重打光局部放大（含定性 IBL 材质球）+ 法线角误差 & `\FLIP` 热力图；<br>• **Fig. 4（跨栏三联矢量曲线，自动生成）**：(a) bpp vs. `\FLIP` RD 曲线（含 `BCn-Mip` 6→24 bpp 虚线连接）、(b) 贴图 PSNR vs. 重打光 `\FLIP` 散点脱节图、(c) 1080p 帧耗时（对数轴）vs. `\FLIP` 三维帕累托前沿；<br>• **Table I（跨栏预算配平表）**：1.50/6.00/12.00/24.00 bpp 预算切分（`BCn-Mip` 12.00 bpp 明确记 `—`）；<br>• **Table II（跨栏全指标主结果大表）**：贴图域 + 着色域 + 效率域全景，同码率神经方法最优 **加粗**、次优 <u>下划线</u>；<br>• **Table III（单栏消融表）**：6.00 bpp `Isotropic Texture MSE` vs. `Physically-Guided Hybrid Loss` 定量对比。 |
| **`PR-09`** | `P0` | 参考文献质量与管理规范 | 配置 **$\ge 30$ 篇**高质量文献，主体选自 **ACM TOG (SIGGRAPH/SIGGRAPH Asia)、NeurIPS、ICML、ICLR、CVPR、EGSR、HPG、JCGT** 等 CCF-A / 图形顶会顶刊及 Khronos/Microsoft 官方技术规范；全部经 `paper/references.bib` 管理，正文严禁照抄原句，须 Paraphrase 改写并准确标注 `\cite{}`。 |
| **`PR-10`** | `P0` | 英文学术写作与人工去 AI 腔流程 | 严格执行“**中文逻辑精稿 → 英文学术改写 → 人工逐句去 AI 腔**”三步工作流：强制剔除 AI 常见的“防御性叠甲”与 5 行级嵌套长难句（目标平均单句 $\le 25\text{–}30$ 词），人工核准机器学习与图形学核心术语。 |
| **`PR-11`** | `P0` | 双环境 LaTeX 编译、`\FLIP` 宏与源码规范 | 主编译环境为本地 **TeX Live 2026**（`latexmk -pdf` 零 Error、零未解析引用 `?`、零严重 Overfull `\hbox`）；导言区显式声明 `\usepackage{graphicx}` 与 `\newcommand{\FLIP}{\protect\reflectbox{F}LIP}`；不引入 Overleaf 缺失的非标宏包以保证 **Overleaf 100% 兼容**；`.tex` 源码严格遵守**一句一行**（空一行分段），插图统一置于 `paper/figures/`。 |
| **`PR-12`** | `P0` | 论文数据 100% 可追溯红线 | 正文、摘要、Table I–III 及 Fig. 1/3/4 出现的所有定量数字必须直接源自 `artifacts/metrics_summary.csv` 与对应原始实验日志，严禁任何手动估算或无据润色。 |

---

## 8. 阶段门禁与合规交付（Milestones, Exit Gates & Compliance）

| 合规/门禁 ID | 优先级 | 门禁名称 | 硬性准出条件（Exit Criteria） |
| :---: | :---: | :--- | :--- |
| **`CR-01`** | `P0` | 四阶段研发硬性门禁（Phase 1–4） | • **Phase 1 Gate**：16 套 OpenGL `+Y` 材质完成清洗与法线球抽检（`DR-01/02`）、正交解析光真值与 `BCn-Mip`/`ASTC-Var` 质量基线落盘（`DR-03~06`）。<br>• **Phase 2 Gate**：5 类 P0 核心模型完成 240 次 MSE 主矩阵 + 20 次 6.00 bpp 对数混合损失消融与 `.facet` 导出（`FR-01~04, FR-06~09`），定量复现贴图–着色保真度脱节现象（*P1 扩展门禁：若启用 `FR-05` 则补跑 52 次 `HashGrid`*）。<br>• **Phase 3 Gate**：`vk_facet` Fullscreen Fragment 管线零 Validation Error 跑通 5 类 P0 模型标量 `FP16`、`VK_NV_cooperative_vector` 与 `BCn-Mip` TMU，全模型通过 `NFR-02` 两级一致性校验且 3 轮计时 $\text{CV} < 2.0\%$（`NFR-03`）（*P1 扩展门禁：若启用 `FR-05` 则同步通过 `HashGrid` `SSBO` 校验与计时*）。<br>• **Phase 4 Gate**：Fig. 1/3/4 自动出图、Fig. 2 人工矢量图与 Table I–III 全部就绪，本地 TeX Live 2026 编译出 $\ge 8$ 页（不设上限、末页排版均衡）零报错英文终稿 PDF。 |
| **`CR-02`** | `P0` | 学术诚信与 AI 辅助边界合规 | 严格遵守学术诚信红线：严禁由 AI 端到端直出全文；AI 仅用于语言翻译、语法润色、LaTeX 排版与工程辅助；所有实验数据与代码须保留单卡可复现记录以备核查。 |
| **`CR-03`** | `P0` | 最终学术提交与成品归档门禁 | 终稿 PDF 通过 `PR-01`~`PR-12` 全部自查项后，归档一份成品副本至外部课程提交区 `<COURSE_SUBMISSION_DIR>`，并按课程平台要求在截止时间前完成提交确认。 |
| **`CR-04`** | `P1` | 开源作品集发布就绪度 | 本仓库根目录 `README.md` 补全一键复现命令、核心结果总览与开源许可证（MIT/Apache-2.0），Git 历史干净无大体积二进制或私有文件污染，可直接推送至 GitHub 公开展示。 |

---

## 9. 全链路需求追踪矩阵（Requirements Traceability Matrix, RTM）

下表将全部 **52 条正式需求**（`DR-01~06`、`FR-01~18`、`IR-01~04`、`NFR-01~08`、`PR-01~12`、`CR-01~04`）与研究问题（RQ）、研发阶段及论文具体落点逐一闭环映射，并严格区分 **P0 核心验收门禁** 与 **P1 可选扩展门禁**：

| 关联主线 | 门禁级别 | 需求 ID 集合 | 所属研发阶段 | 对应论文章节 / 图表 / 交付落点 | 验证方式 |
| :--- | :---: | :--- | :---: | :--- | :--- |
| **物理数据与块压缩底座** | `P0 核心` | `DR-01`, `DR-02`, `DR-03`, `DR-04`, `DR-05`, `DR-06`, `IR-04` | Phase 1 | Section III-A/C/D, Table I, Table II (`BCn-Mip`/`ASTC-Var` 行) | 清单脚本校验 + 法线球抽检 + `.dds`/`.astc` 头校验与读回测试 |
| **RQ1：跨范式等码率归纳偏置与误差传播** | `P0 核心` | `FR-01`, `FR-02`, `FR-03`, `FR-04`, `FR-06`, `FR-07`, `FR-09`, `FR-16`, `IR-01`, `IR-02`, `NFR-01`, `NFR-05`, `NFR-06` | Phase 2 | Section III-B/C/E, Section IV-A, Eq. 1–2, Fig. 1, Fig. 3, Fig. 4(a)(b), Table I, Table II | 字节预算审计 ($\le \pm 1\%$) + VRAM 监控 ($\le 3\text{ GB}$) + 64B Header/CRC 校验 |
| **RQ2：物理引导训练目标对齐消融** | `P0 核心` | `FR-07`, `FR-08`, `FR-16`, `IR-02` | Phase 2 | Section IV-B, Eq. 3, Table III | 20 组新增对数混合损失 + 20 组主矩阵 MSE 复用对照 |
| **RQ3：原生着色器执行与 CoopVec 硬件协同** | `P0 核心` | `FR-10`, `FR-11`, `FR-12`, `FR-13`, `FR-14`, `FR-15`, `IR-01`, `IR-02`, `IR-03`, `NFR-02`, `NFR-03`, `NFR-04`, `NFR-08` | Phase 3 | Section III-E, Section IV-C, Fig. 2, Fig. 4(c), Table II (效率列) | Validation Layers (0 Err) + `NFR-02` 两级校验 + 3 轮计时 $\text{CV} < 2.0\%$ |
| **论文成文、排版规范与合规交付** | `P0 核心` | `FR-17`, `NFR-07`, `PR-01`, `PR-02`, `PR-03`, `PR-04`, `PR-05`, `PR-06`, `PR-07`, `PR-08`, `PR-09`, `PR-10`, `PR-11`, `PR-12`, `CR-01`, `CR-02`, `CR-03` | Phase 4 | 全文 Abstract / Sec. I–VI / References, `paper/` 源码, `<COURSE_SUBMISSION_DIR>` 终稿 PDF | TeX Live 2026 编译检查 ($\ge 8$ 页 0 Err) + Overleaf 兼容测试 + 提交自查表 |
| **可选同族对照、展示渲染与开源修饰** | `P1 扩展` | `FR-05`, `FR-18`, `CR-04` | Phase 2–4 *(可选)* | Table I/II/Fig. 4 (`HashGrid` 扩展行)、Fig. 1/3 展示材质球、GitHub 开源仓发布 | P1 独立扩展门禁（不阻断任何 P0 验收） |
