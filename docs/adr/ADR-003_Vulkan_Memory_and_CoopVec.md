# ADR-003: Vulkan 1.4 Fullscreen Fragment 管线、显存路径分工与 `VK_NV_cooperative_vector` 协同设计

> **状态**：已接受（Accepted — Phase 3 Frozen Baseline）  
> **日期**：2026-12-25  
> **关联需求**：`FR-10`–`FR-15`, `NFR-02`–`NFR-04`, `NFR-08`

---

## 1. 背景与决策问题

进入 Phase 3 原生 GPU 着色器评测核（`vk_facet/`）研发前，需锁定四项直接决定“实时渲染微架构真实性”与“跨栈数值/性能评测公信力”的核心架构决策：
1. 采用 **Graphics Fullscreen Triangle Fragment Pipeline** 还是 **Compute Shader**？
2. 各类神经模型与 `BCn-Mip` 的显存绑定路径如何划分以如实反映硬件优势？
3. `VK_NV_cooperative_vector` 遇到 7 通道非 2 次幂输出维数时如何对齐且不破坏 Iso-bpp 契约？
4. 离屏导出与计时采用何种渲染目标格式与时间戳屏障以同时满足 `NFR-02` 与 `NFR-03`？

---

## 2. 架构决策

### 决策 1：统一采用 Vulkan 1.4 Dynamic Rendering + Fullscreen Triangle Fragment Shader
- **选择**：全部 6 类神经模型（Scalar & CoopVec）及 `BCn-Mip` 硬件基准均在完全相同的 **Graphics Pipeline + Fullscreen Triangle Fragment Shader**（Vulkan 1.3/1.4 `dynamicRendering` + `synchronization2`）中执行。
- **理由**：
  - 真实游戏引擎的材质求值（Forward Shading 或 G-Buffer / Visibility Buffer Material Pass）运行在 Fragment Shader 阶段，硬件光栅化按 $2\times 2$ Quad 调度并直接耦合纹理缓存局部性与 ROP 写回路径；
  - 不同于 `VK_KHR_cooperative_matrix` 仅限 Compute Stage（已在 RTX 4060 `vulkaninfo` 中实测确认 `cooperativeMatrixSupportedStages = COMPUTE_BIT`），`VK_NV_cooperative_vector` 原生支持 Fragment Stage 逐调用（Per-Invocation）加速，使公平同台对比成为可能。

### 决策 2：显存路径按数据结构本质严格分工（`VkImage` TMU vs. `SSBO`）
- **选择**：
  - **`Multi-Scale Grid` (`model_type=5`)** 与 **`BCn-Mip`** 绑定至 **`VkImage` + 硬件 TMU 采样器**（`VK_FORMAT_R8G8B8A8_UNORM` / `VK_FORMAT_BC7_SRGB_BLOCK` 等，`VK_FILTER_LINEAR` + `CLAMP_TO_EDGE` + `SampleLevel(..., 0)`）；
  - **`Fourier-MLP`、`SIREN`、`Local 2D-RBF`、`Grid-KAN` 与 `HashGrid` (`P1`)** 绑定至 Device-Local **`SSBO`**（手动寻址/4-tap/9-核加权）。
- **理由**：这正是 RQ3 论文核心归因的实验自变量——稠密 4 通道规则特征金字塔能天然享受 GPU 免费硬件双线性插值与 2D 空间 Morton 缓存局部性，而哈希表与不规则核函数必须付出标量/随机 `SSBO` 访存代价。强行将 `Multi-Scale Grid` 降级为 `SSBO` 会抹杀其真实硅片协同红利。

### 决策 3：`VK_NV_cooperative_vector` 运行时 `7→8/16` 零填充 + 严禁静默降级
- **选择**：
  - `.facet` 磁盘文件始终只存储精确 7 通道输出权重（保证 `FR-01` Iso-bpp 零水分）；
  - 仅在 `--exec coopvec` 加载期于内存中将末层权重 `[7, W]` 零填充至驱动支持的最小对齐维数 `out_pad ∈ {8, 16}`，经 `vkCmdConvertCooperativeVectorMatrixNV` 重排为 `INFERENCING_OPTIMAL_NV`，并单独记录 `coopvec_extra_bytes` 显存增量；
  - 若设备或驱动缺失 `VK_NV_cooperative_vector` 能力，`--exec coopvec` 强制返回非零退出码，**绝不静默回退 Scalar 路径**（`NFR-04`）。
- **理由**：既守住 Iso-bpp 公平性，又忠实量化 Tensor Core 矩阵布局重排带来的显存膨胀代价，杜绝错误计时混入实验报告。

### 决策 4：无损 `R32G32B32A32_SFLOAT` 离屏缓冲 + 逐帧 `vkCmdPipelineBarrier2` 时间戳隔离
- **选择**：
  - `--dump-raw` 使用 2×MRT `R32G32B32A32_SFLOAT` 单 Pass 输出 7 通道 `FP32`；`--dump-relit` 与 `--mode bench` 使用 1×`R32G32B32A32_SFLOAT` 输出 `FP32` sRGB；
  - 计时期间对 500 采样帧逐帧插入 `vkCmdPipelineBarrier2` 隔离 `TOP_OF_PIPE` / `BOTTOM_OF_PIPE` 的 `vkCmdWriteTimestamp2` 查询，结合 200 帧预热、首尾 5% 截尾与 3 轮随机交错复测（配置间冷却 1.5 s）。
- **理由**：消除 `R8G8B8A8_UNORM` 写回量化对 `NFR-02` $5\times 10^{-4}$ 红线的污染，同时防止异步管线重叠导致 `vkCmdWriteTimestamp2` 低估真实 Pass 延迟或产生 $\text{CV} \ge 2\%$ 漂移。

---

## 3. 后果与风险缓解
- **正面影响**：PyTorch 与 Vulkan 之间实现零中间层耦合与逐像素无损数值核验；Slang 着色器编译期针对 `W ∈ {16, 32, 64}` 特化，确保 `CoopVec<half, W>` 零运行时分支开销。
- **已知代价**：`R32G32B32A32_SFLOAT` 写回带宽略高于生产级 `R8G8B8A8_UNORM`（1080p 每帧多写 ~24 MB，约 +0.08 ms 常数底噪），但因所有模型与 `BCn-Mip` 共用完全相同的附件格式，该常数项对所有配置严格公平；将在论文 Section IV-C 透明说明。
