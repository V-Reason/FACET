# FACET Phase 1.5 全量文档深度审查报告与 Phase 2 准入门禁（Entry Gate）

> **审查对象**：Phase 1.5（Git Commit `2f36584`）全部 8 份核心文档及对应实测数据/测试资产  
> **审查依据**：`FACET-SRS-1.1.2`（[01_requirements/SRS.md](../01_requirements/SRS.md)）、实测磁盘产物（`assets/manifest.json`、`artifacts/phase1_baselines_summary.csv`、`artifacts/qa/normal_spheres_grid.png`）与 `pytest` 实跑结果  
> **审查日期**：2026-12-24  
> **Phase 2 准入总裁定**：**`HOLD FOR LLD PATCH`（有条件暂缓 — Phase 1 数据、基线与门禁测试已 100% 达标 `FULL PASS`，但即将指导 260 次全量训练的 `LLD_Neural_Models_and_Facet_Format.md` 存在 4 项 P0 级隐性数学/二进制协议缺陷；修补 LLD 升级至 `v1.1` 后即可立即放行进入 Phase 2！）**

---

## 1. 审查总览与逐文档评分（Executive Summary）

### 1.1 Phase 1.5 全量 8 份文档量化评分卡（满分 10 分）

| # | 文档路径 | 版本/状态 | 得分 | 评级 | 核心评语 |
| :-: | :--- | :---: | :---: | :---: | :--- |
| 1 | `docs/01_requirements/SRS.md` | `v1.1.2` | **9.6 / 10** | 卓越 | 完整吸纳 `PH1-01`~`05` 与取消页数上限修订；零旧路径残留，仅剩 1 处 `KTX2/DDS` 措辞微瑕。 |
| 2 | `docs/04_reviews/Phase1_Review_Remediation_Log.md` | `Full Pass` | **9.8 / 10** | 卓越 | 经独立脚本全量复核，16 材质物理统计、112 行 CSV 均值与 Spearman 系数与磁盘文件 **100.00% 逐位一致**，0 笔误。 |
| 3 | `docs/adr/ADR-001_Dual_Stack_and_FP32_GGX.md` | `Frozen` | **9.5 / 10** | 卓越 | 精确锁死 7 项 `FP32` GGX 跨栈常数（`0.0016f`/`1e-4f`/`1e-12f`/`1e-7f`），可直接作为 Phase 3 Slang 验收单。 |
| 4 | `docs/adr/ADR-002_Dataset_Calibration_Codecs.md` | `Frozen` | **9.5 / 10** | 卓越 | 完整固化 `metallic_policy`、`affine_p01_p99`、148B DX10 / 128B ATI1-2 混合 DDS 加载契约与 `CLAMP_TO_EDGE`。 |
| 5 | `docs/02_design/HLD_System_Architecture.md` | `Frozen v1.0` | **9.2 / 10** | 优秀 | 4+1 逻辑视图、系统 DFD 与跨栈边界清晰克制；仅需补注 `phase1`/`phase2` → `metrics_summary.csv` 合并链路。 |
| 6 | `docs/03_verification/Test_Plan.md` | `Frozen v1.0` | **9.0 / 10** | 优秀 | L1–L4 四层 V&V 闭环完整，8/8 Phase 1+1.5 用例已实跑通过；建议补充 `TC-P2-04` 执行范围与 `SIREN`/`Grid-KAN` 数值单测。 |
| 7 | `docs/README.md` | `Baseline` | **9.8 / 10** | 卓越 | 全部相对 Markdown 链接 100% 有效（0 断链），生命周期状态与仓库实际文件完全同步。 |
| 8 | **`docs/02_design/LLD_Neural_Models_and_Facet_Format.md`** | `Frozen v1.0` | **5.5 / 10** | **需补丁** | **存在 4 项 P0 级硬伤**：`SIREN` 隐层公式/初始化自相矛盾（$30\times$ 衰减致死）、`Local 2D-RBF` 与全局 `sigmoid` 冲突、`Grid-KAN` 第 2 层定义域溢出、`UNORM` $255\times$ 尺度歧义与 `meta` C-struct 字节布局缺失。 |

### 1.2 核心结论：为什么要先修 LLD 再动工 Phase 2？
Phase 1.5 对前序缺陷 `PH1-01`~`PH1-05` 的修复质量**堪称教科书级**（8/8 测试实测全绿，物理纯度与 384 个二进制文件头零错配）。然而，Phase 2 要消耗 **4.0–6.5 小时**单卡算力执行 **260 次训练**并导出数百个 `.facet` 供 Phase 3 Vulkan 加载——如果带着当前 `LLD v1.0` 的 4 项 P0 缺陷直接编码，`SIREN` 会全军覆没、`Local 2D-RBF` 会在纯介质上彻底偏色、`Grid-KAN` 样条会退化、Phase 3 `.facet` 加载器将无法与 Python 字节对齐。**现在花 ~20 分钟将 `LLD` 补丁升级至 `v1.1`，可彻底规避数小时训练返工。**

---

## 2. Phase 1.5 修复闭环独立复核（`PH1-01`–`PH1-05` 真伪核验）

经独立脚本与目视检查交叉验证，确认 Phase 1.5 的修复闭环全部属实且高质量达标：
1. **自动化门禁测试复跑**：执行 `uv run pytest -v`，**8/8 全部通过（5.62 s）**，其中新增的 `tests/test_phase1_gate.py` 真实校验了磁盘上全部 16 套 `canonical.npz` SHA256、物理通道不变式、192 个 DDS 混合头（48×148B `dxgi=98` + 48×128B `ATI2` + 96×128B `ATI1`）、192 个 `.astc` 头与 112 行 CSV 单调性。
2. **台账数字逐位核对**：独立脚本由磁盘 `artifacts/phase1_baselines_summary.csv` 重新计算全部 7 档基线均值与 6.00 bpp Spearman 系数（`BCn-Mip`: $\rho = -0.1676, p = 0.5349$；`ASTC-Var`: $\rho = -0.4559, p = 0.0759$），与 `Phase1_Review_Remediation_Log.md` 所列数值 **100% 一致**。
3. **新版法线球 QA 视觉复核**：人工检查重新生成的 `artifacts/qa/normal_spheres_grid.png`，新引入的 `m01_blue_metal_plate`（原生低粗糙度蓝漆/阳极氧化金属板）高光柔和真实，迁移至第 4 组的 `m15_metal_plate`（压纹花纹铁板）金属–涂污反差鲜明，全部 16 颗球体顶光凹凸朝向完全统一（0 翻转）。
4. **全仓跨文档链接扫描**：扫描 10 份活跃 Markdown 文档，**0 处断链**、**0 处残留 `8.00–8.25` 页上限**、**0 处残留旧路径 `docs/SRS.md` 或 `docs/reviews/`**。

---

## 3. `LLD_Neural_Models_and_Facet_Format.md` 深度技术审计（核心问题剖析）

### 3.1 四项 P0-Blocker 阻断级数学与接口缺陷

#### [LLD-P0-01] `SIREN` 隐层前向公式与初始化存在致命 $30\times$ 衰减 Bug（`LLD` Sec. 2.1, L39）
* **原文摘录**：`首层 sin(omega_0 (W_0 x + b_0)) (omega_0=30, 均匀初始化 ±1/d_in)，后续 3 隐层 sin(W_l h + b_l)（初始化 ±sqrt(6/W)/omega_0）`。
* **致命数学错误**：
  - 按 Sitzmann et al. (NeurIPS 2020, Sec. 3.2)，为保证每层 pre-activation 保持单位方差分布 $\mathcal{N}(0, 1)$，隐层权重满足 $\mathbf{W}_l \sim \mathcal{U}\!\left(-\frac{\sqrt{6/W}}{\omega_0},\, +\frac{\sqrt{6/W}}{\omega_0}\right)$ 的**前提是前向激活必须乘以 $\omega_0$**：$\sin(\omega_0(\mathbf{W}_l \mathbf{h} + \mathbf{b}_l))$！
  - 若前向不乘 $\omega_0$（写成了 $\sin(\mathbf{W}_l \mathbf{h} + \mathbf{b}_l)$），则初始化必须是 $\mathcal{U}(-\sqrt{6/W}, +\sqrt{6/W})$（不除以 $\omega_0$）。
  - 当前 `LLD` **前向漏乘 $\omega_0$ 却初始化除以 $\omega_0 = 30$**，导致每层隐向量幅值衰减 $30\times$（3 层叠加衰减 $30^3 = 27{,}000\times$），`sin()` 彻底退化为近零线性函数，整个 `SIREN` 对照组会直接崩溃！
* **修订要求**：二选一严格锁定——推荐将 $\omega_0$ 吸收进权重（推理期省去额外标量乘法，且与常规 `FP16` 矩阵乘完全一致）：首层初始化 $\mathbf{W}_0 \sim \mathcal{U}(-30/d_{\text{in}}, +30/d_{\text{in}})$、隐层初始化 $\mathbf{W}_l \sim \mathcal{U}(-\sqrt{6/W}, +\sqrt{6/W})$，全隐层前向统一为 $\sin(\mathbf{W}_l \mathbf{h} + \mathbf{b}_l)$（等价于 $\omega_0 = 30$，零额外算子！）；或在每层显式乘 `omega_0 = 30.0` 并保持 `±sqrt(6/W)/omega_0` 初始化。

#### [LLD-P0-02] 输出激活函数存在未决歧义，且与 `Local 2D-RBF` 直接冲突（`LLD` Sec. 2 L28–30 vs. Sec. 2.1 L40）
* **原文摘录**：
  - Sec. 2：`输出映射锁定为：a_lin = clamp(y_0:3, 0, 1) 或 sigmoid(y_0:3)（采用有界 sigmoid 映射 a_lin, r, m ∈ (0,1) 与 tanh 映射 n_xy ∈ (-1,1)...）`；
  - Sec. 2.1：`Local 2D-RBF` 每单元存储 `7 维物理通道值 v_0..6` 并执行 Nadaraya-Watson 加权平均 $\hat{\mathbf{y}} = \frac{\sum w_k \mathbf{v}_k}{\sum w_k + 10^{-6}}$。
* **双重致命问题**：
  1. **直接逻辑矛盾**：若 `Local 2D-RBF` 的 $\mathbf{v}_{0..6}$ 已是物理值，再经过全局 `sigmoid`/`tanh` 会导致 `0.0 → 0.50`、`1.0 → 0.731`，彻底毁掉重建；反之若 $\mathbf{v}_{0..6}$ 存 logit，则 Nadaraya-Watson 混合的是 logit 而非物理属性，且与 Sec. 2.1 描述不符。
  2. **`sigmoid` 拟合精确边界 `0.0`/`1.0` 的 `FP16` 饱和陷阱**：本数据集有 **9 套纯介质（`metallic == 0.0`）** 与 **2 套纯金属（`metallic == 1.0`）**。若用 `sigmoid`，要输出 `0.0001` 需要 logit $y \approx -9.2$，在 `FP16` 与 `weight_decay` 拉扯下极易引发梯度消失或残留底噪（导致纯介质 `metal_mae` 无法归零）。
* **修订要求**：取消“或”字歧义，按模型本质精确锁定输出映射：
  - **`Local 2D-RBF`**：$\mathbf{v}_{0..6}$ 直接存物理空间值，前向混合后直接 `clamp(a, r, m, 0, 1)`、`clamp(n_xy, -1, 1)`（**绝不套 `sigmoid`/`tanh`**）；
  - **其余 4+1 类含线性输出头的模型（`Fourier-MLP`/`SIREN`/`Grid-KAN`/`Multi-Scale Grid`/`HashGrid`）**：统一明确采用 **`clamp` 线性头**（`TexMSE` 训练期直接监督线性输出，推理/着色/STE 导出时按 `clamp(0,1)` / `clamp(-1,1)` 截断——能精确无损达到 `0.0` 与 `1.0` 且 Slang 零 `exp()` 开销）**或**明确采用 **`sigmoid`/`tanh`**（若选用则须在 `Local 2D-RBF` 中显式豁免，并确认 `metallic` 底噪可接受）。*强烈推荐全模型统一采用“无 `sigmoid` 线性头 + 推理/着色端 `clamp`”：既消灭纯介质/裸金属边界饱和，又避免着色器末层 7 次额外 SFU `exp()`，实现 5+1 模型输出头 100% 统一！*

#### [LLD-P0-03] `Grid-KAN` 第 2 层 B 样条定义域 `[-1, 1]` 必然溢出，且缺少显式基函数多项式（`LLD` Sec. 2.1, L41）
* **原文摘录**：`2D 潜特征网格 G×G×12 (UINT8) 串联 2 层 1D 三次 B 样条 KAN 解码器 (12 -> 12 -> 7, 每条边 8 个 FP16 控制节点 + FP16 w_b, 定义域 [-1, 1] 均匀节点)`。
* **技术隐患**：
  1. **隐层定义域必然越界**：Layer 1（$12 \to 12$）每个输出节点是 12 条边（三次 B 样条 + `w_b * SiLU(z)`）之和再加偏置，其数值范围极易达到 $[-4, +4]$，远超 Layer 2 固定的 $[-1, 1]$ 样条定义域。如果不对 Layer 2 输入做约束（如 `tanh(h)` 映射到 $(-1, 1)$），大部分隐藏激活会落在样条定义域之外，KAN 退化为普通 SiLU MLP！
  2. **缺少闭式三次 B 样条多项式与节点区间定义**：8 个控制点 `c_0..c_7` 构成 $8 - 3 = 5$ 段均匀区间（每段宽 $h = 2/5 = 0.4$），映射 $s = \mathrm{clamp}\!\left(\frac{z + 1}{0.4},\, 0,\, 5 - 10^{-5}\right)$、段索引 $k = \lfloor s \rfloor \in \{0,1,2,3,4\}$、局部参数 $t = s - k \in [0, 1)$，4 个均匀三次 B 样条基函数必须显式写死：
     $$B_0(t)=\frac{(1-t)^3}{6},\quad B_1(t)=\frac{3t^3-6t^2+4}{6},\quad B_2(t)=\frac{-3t^3+3t^2+3t+1}{6},\quad B_3(t)=\frac{t^3}{6}$$
     （注：经典 `B_0..B_3` 满足单位分解 $\sum_{m=0}^3 B_m(t) \equiv 1$，且 PyTorch 与 Slang 仅需 10 行 FMA 即可逐位等价！）
  3. **潜网格输入区间同样需锁定**：第 1 层输入来自 `UINT8` 网格，经 `tanh` 或量化后同样需明确映射至 $[-1, 1]$。

#### [LLD-P0-04] `UINT8` `scale` 与 Vulkan `R8G8B8A8_UNORM` 存在 $255\times$ 尺度歧义，且缺失 `meta` 二进制 C-struct 精确布局（`LLD` Sec. 3.1 L58 & Sec. 4.2 L99）
* **问题 1（$255\times$ 尺度歧义）**：
  - `LLD` Sec. 3.1 写：`q = round(clamp((x - zp) / scale, 0, 255))`、`x_q = q * scale + zp`（这里的 `scale = (x_max - x_min) / 255.0` 是针对整数 $q \in [0, 255]$）。
  - 但 `LLD` Sec. 4.2 将 `Multi-Scale Grid` 上传至 `VK_FORMAT_R8G8B8A8_UNORM`——硬件 TMU 采样返回的浮点数是归一化值 $u = q / 255.0 \in [0.0, 1.0]$！
  - 若 `meta` 里只含糊写“存储 `scale, zero_point`”，Phase 3 Slang 一旦写成 `tex.SampleLevel(...) * scale + zp`，特征值直接缩小 **255 倍**！
  - **统一解法**：在 `IR-01` `meta` 中强制统一存储 **`unorm_scale = x_max - x_min`** 与 **`unorm_bias = x_min`**（即对任意 `u = q / 255.0 ∈ [0, 1]`，反量化公式全栈统一为 **`x = u * unorm_scale + unorm_bias`**！无论 `VkImage UNORM` 硬件采样还是 `SSBO` 读 `uint8 / 255.0`，公式 100% 统一，彻底消灭 $255\times$ 误用可能！）。
* **问题 2（`meta` 分节 C-struct 未定型）**：`LLD` Sec. 4.2 仅口头描述了 `meta` 含“层级数、分辨率数组、MLP 层宽数组、量化参数等”，未给出 6 类模型逐字节偏移定义。进入 Phase 2 写 `facet_bin.py` 前必须冻结精确 `struct.pack` 格式，详见第 6.2 节草案。

---

### 3.2 `LLD` Sec. 2.1 Iso-bpp 预解算超参表精确字节重算核对

经独立脚本按 `64B Header + align16(meta) + align16(grid) + align16(decoder)` 逐模型重算全部 15 组配置（所有 15 组均在 $\pm 1.0\%$ 合法区间内，但发现 **2 处表内算术误差与 1 处分辨率简写歧义**）：

| 模型 | 档位 | `LLD` 声称结构与偏差 | 独立脚本实算总字节与真实偏差 | 核验结论 |
| :--- | :---: | :--- | :--- | :--- |
| `Fourier-MLP` (4 隐层) | 1.50 bpp | $W=172$ (`-0.37%`) | `195,888 B` (`-0.366%`) | ✅ 吻合（最优 $W=172$） |
| **`Fourier-MLP`** (4 隐层) | **6.00 bpp** | **$W=354$ (`-0.11%`)** | **`789,568 B` (`+0.399%`)** | **⚠ 算术误差**：最优应为 **$W=353$ (`-0.155%`)** |
| **`Fourier-MLP`** (4 隐层) | **12.00 bpp** | **$W=504$ (`+0.35%`)** | **`1,577,664 B` (`+0.305%`)** | **⚠ 次优**：最优应为 **$W=503$ (`-0.085%`)** |
| `SIREN` (4 隐层) | 1.50 / 6.00 / 12.00 | $W=179 / 360 / 510$ | `+0.228%` / `+0.085%` / `+0.073%` | ✅ 全部精确吻合 |
| `Local 2D-RBF` | 1.50 / 6.00 / 12.00 | $G=99 / 198 / 280$ | `-0.228%` / `-0.283%` / `-0.301%` | ✅ 全部精确吻合 |
| `Grid-KAN` | 1.50 / 6.00 / 12.00 | $G=127 / 255 / 361$ | `+0.618%` / `-0.236%` / `-0.301%` | ✅ 全部精确吻合 |
| **`Multi-Scale Grid`** | **1.50 bpp** | **`24..190` (`+0.02%`)** | `[24,48,95,190]` 为 **`-0.366%`** | **⚠ 简写歧义**：须显式写明 4 级数组（如 `[24,48,96,190]` 仅 `-0.07%`） |
| `Multi-Scale Grid` | 6.00 / 12.00 bpp | `48..384` / `68..544` | `[48,96,192,384]` (`+0.100%`) / `[68,136,272,544]` (`+0.200%`) | ✅ 精确吻合（存算解耦 99.5%/99.8%） |

---

### 3.3 训练公平性与实现细节审计（`P1-Major`）

1. **`AdamW(weight_decay=1e-4)` 误施于特征网格与 RBF 参数（`LLD` Sec. 3.1, L53）**：神经纹理压缩属于单资产过拟合记忆任务，对 `Local 2D-RBF` 的物理通道值 $\mathbf{v}_{0..6}$ 及 `Multi-Scale Grid` / `Grid-KAN` 的潜特征网格施加权重衰减会系统性压低幅值、拉慢收敛。建议锁定：**特征网格 / RBF 核参数 `weight_decay = 0.0`**，仅 MLP / KAN 解码权重可选 `weight_decay = 1e-5` 或统一 `0.0`。
2. **`Local 2D-RBF` 坐标度量单位未明（`LLD` Sec. 2.1, L40）**：必须显式注明 $(\Delta u, \Delta v) \in [-0.5, 0.5]^2$ 与距离 $\|\mathbf{x}-\mathbf{c}_k\|^2$ 统一在**网格单元坐标系 $[0, G]^2$** 中计算（核中心 $\mathbf{c}_{i,j} = (i + 0.5 + \Delta u_{i,j},\, j + 0.5 + \Delta v_{i,j})$，初始 $\log\gamma = 0 \implies \gamma = 1.0$ 恰好覆盖 $3\times 3$ 邻域），避免在 $[0,1]^2$ UV 坐标下 $\gamma$ 需要飙升到 $G^2 \approx 78{,}400$ 而爆掉 `FP16` 最大值 `65,504`！
   - **极重要隐藏深坑**：在 12.00 bpp 档 $G = 280$，若用 UV `[0,1]` 距离，高斯核要达到 1 个 cell 宽度需 $\gamma \sim G^2 = 78{,}400 > 65{,}504$（`FP16` 直接溢出 `+Inf`！），而用 **cell 坐标系 $[0, G]^2$** 时 $\gamma \sim O(1)$，在任何分辨率下永不溢出 `FP16`！
3. **`HashGrid` (`P1`) 跨语言无符号 32 位哈希等价规则（`LLD` Sec. 2.1, L43）**：PyTorch 端须在 `torch.int64` 下显式截断 `((x & 0xFFFFFFFF) ^ ((y * 2654435761) & 0xFFFFFFFF)) % T`，确保与 C++/Slang `uint32_t` 溢出回绕 100% 逐位一致。

---

## 4. 跨文档一致性审计（`HLD` / `Test_Plan` / `SRS v1.1.2` / `ADR`）

1. **CSV 汇总链路命名需在 `HLD` 与 `Test_Plan` 对齐**：Phase 1 输出 `artifacts/phase1_baselines_summary.csv`，`Test_Plan.md` `TC-P2-06` 写 Phase 2 输出 `artifacts/phase2_neural_summary.csv`，而 `HLD` 与 `SRS.md` (`IR-02`) 写总表 `artifacts/metrics_summary.csv`。建议在 `HLD` 中显式注明三表归并关系：`phase1_baselines_summary.csv` + `phase2_neural_summary.csv` + Phase 3 Vulkan 计时日志 → 合并产出唯一论文真源 `artifacts/metrics_summary.csv`。
2. **`Test_Plan.md` `TC-P2-04`（STE 跌落 $\le 0.25\text{ dB}$）单测执行口径**：建议明确自动化单元测试在代表材质（如 `m01_blue_metal_plate` @ 6.00 bpp，快跑校验）上验证 STE 管线无退化，并在全量 Phase 2 跑批后对 260 次产物统一统计 STE 跌落上限。
3. **极轻微残留措辞（`P2-Minor`）**：`README.md:25` 与 `SRS.md:61` 等处仍保留 `KTX2/DDS` 字样（Phase 1 实际统一采用 `.dds`），顺手收口为 `.dds` 即可。

---

## 5. 缺陷分级总台账（Issue Register）

| 编号 | 级别 | 涉及文档与位置 | 缺陷摘要 | 若不修复的后果 |
| :---: | :---: | :--- | :--- | :--- |
| **`LLD-P0-01`** | **P0-Blocker** | `LLD` Sec. 2.1 (L39) | `SIREN` 隐层前向缺 $\omega_0$ 却初始化除以 $\omega_0=30$ | 信号 3 层衰减 $27{,}000\times$，`SIREN` 全线崩溃 |
| **`LLD-P0-02`** | **P0-Blocker** | `LLD` Sec. 2 (L28–30) & 2.1 (L40) | `clamp 或 sigmoid` 歧义；全局 `sigmoid` 破坏 `Local 2D-RBF` 且在 `0/1` 金属度边界饱和 | `Local 2D-RBF` 严重偏色，纯介质底噪难消除 |
| **`LLD-P0-03`** | **P0-Blocker** | `LLD` Sec. 2.1 (L41) | `Grid-KAN` 第 2 层无定义域约束导致 `[-1,1]` 溢出；缺显式三次 B 样条多项式 | `Grid-KAN` 退化且 Phase 3 Slang 无法 1:1 复现 |
| **`LLD-P0-04`** | **P0-Blocker** | `LLD` Sec. 3.1 (L58) & 4.2 (L99) | `UINT8` `scale` 与 `VkImage UNORM` 差 $255\times$；6 类模型 `meta` C-struct 布局未定义 | Phase 2/3 `.facet` 二进制协议错位与 $255\times$ 缩放 Bug |
| **`LLD-P1-01`** | **P1-Major** | `LLD` Sec. 2.1 (L40) | `Local 2D-RBF` 未锁死 cell 坐标系 $[0, G]^2$ | 12 bpp ($G=280$) 下若用 UV 坐标，$\gamma \sim 78{,}400$ 溢出 `FP16` |
| **`LLD-P1-02`** | **P1-Major** | `LLD` Sec. 3.1 (L53) | 对特征网格/RBF 施加 `weight_decay=1e-4` | 系统性压低特征/物理通道幅值，损害重建精度 |
| **`LLD-P1-03`** | **P1-Major** | `LLD` Sec. 2.1 (L38, L42, L43) | `Fourier-MLP` 6 bpp 偏差笔误；`Multi-Scale Grid` 缺 4 级精确表；`HashGrid` 缺 `int64` 截断规则 | Table I 预估偏差与跨栈哈希不一致 |
| **`DOC-P2-01`** | **P2-Minor** | `HLD` / `Test_Plan` / `README` / `SRS` | CSV 合并拓扑未显式成文；残留 `KTX2/DDS` 措辞 | 轻微文档衔接瑕疵 |

---

## 6. 可直接落地的 `LLD v1.1` 关键补丁草案

### 6.1 四项数学契约补丁（直接替换 `LLD` Sec. 2 & 3.1）
1. **统一输出头（修 `LLD-P0-02`）**：全部 5+1 模型输出原始线性物理通道，训练 `TexMSE` 时直接监督线性输出（`PhysHybrid` 及推理/导出/Slang 着色器端统一执行 `clamp(albedo/r/m, 0.0, 1.0)`、`clamp(n_xy, -1.0, 1.0)` 后立即 `FP32` 单位化法线），零 `sigmoid` 边界饱和、零额外 SFU `exp()`。
2. **`SIREN` 吸收 $\omega_0$（修 `LLD-P0-01`）**：首层 $\mathbf{W}_0 \sim \mathcal{U}(-30/d_{\text{in}}, +30/d_{\text{in}})$，后续 3 隐层 $\mathbf{W}_l \sim \mathcal{U}(-\sqrt{6/W}, +\sqrt{6/W})$，所有隐层前向统一 $\sin(\mathbf{W}_l \mathbf{h} + \mathbf{b}_l)$（等价 $\omega_0 = 30$）。
3. **`Local 2D-RBF` 锁死 Cell 坐标系（修 `LLD-P1-01`）**：查询点 $\mathbf{p} = (u G,\, v G) \in [0, G]^2$，单元 $(i,j)$ 核中心 $\mathbf{c}_{i,j} = (i + 0.5 + \Delta u,\, j + 0.5 + \Delta v)$（$\Delta u, \Delta v \in [-0.5, 0.5]$），距离平方 $d^2 = \|\mathbf{p} - \mathbf{c}_{i,j}\|^2$，宽度参数 $\gamma = \exp(\text{clamp}(\log\gamma, -4.0, 4.0))$（恒在 $[0.018, 54.6]$，绝不溢出 `FP16`），累加与分母 `+ 1e-6` 在 `FP32` 执行。
4. **`Grid-KAN` 域归一化与显式三次 B 样条（修 `LLD-P0-03`）**：Layer 1 与 Layer 2 输入均经 `z = tanh(x)` 压缩至 $(-1, 1)$；5 段均匀三次 B 样条 $s = \mathrm{clamp}((z + 1.0) \times 2.5,\, 0.0,\, 4.9999)$，$k = \lfloor s \rfloor$，$t = s - k$，使用上文标准 4 项基函数 $B_0(t)..B_3(t)$ 求和并加 `w_b * SiLU(z)`。
5. **统一 `UNORM` 反量化口径（修 `LLD-P0-04`）**：`meta` 统一存储 **`unorm_scale = x_max - x_min`** 与 **`unorm_bias = x_min`**（`FP32`）；PyTorch 与 Vulkan（`VkImage UNORM` / `SSBO uint8 / 255.0`）统一使用 `x = u * unorm_scale + unorm_bias`。

### 6.2 6 类模型统一 `meta` 分节 C-Struct 布局（修 `LLD-P0-04`）
采用固定 32 字节通用头 `ModelMetaBase` + 模型专属紧排 `FP32` 数组（总长度经 `align16` 对齐）：

```c
// Common 32-Byte Meta Prefix (starts at file offset 64, Little-Endian)
struct ModelMetaBase {
    uint32_t num_levels;      // Grid levels: 0 (MLP/SIREN), 1 (RBF/KAN), 4 (MultiScaleGrid), 8 (HashGrid)
    uint32_t channels_per_lv; // 0 (MLP/SIREN), 10 (RBF), 12 (KAN), 4 (MultiScaleGrid), 2 (HashGrid)
    uint32_t mlp_in_dim;      // 42 (FourierMLP), 2 (SIREN), 0 (RBF), 12 (KAN), 16 (MultiScale/Hash)
    uint32_t mlp_hidden_dim;  // W (MLP/SIREN/TinyMLP), 12 (KAN hidden), 0 (RBF)
    uint32_t mlp_num_hidden;  // 4 (MLP/SIREN), 2 (TinyMLP), 1 (KAN), 0 (RBF)
    uint32_t mlp_out_dim;     // Always 7
    uint32_t extra_u32_0;     // FourierMLP: num_freqs=10; GridKAN: num_knots=8; HashGrid: hash_table_size T
    uint32_t extra_u32_1;     // Reserved / HashGrid prime flag (0)
};
// Followed immediately by:
// - uint32_t level_res[num_levels];                   // Grid resolution G_l per level
// - float32  unorm_scale[num_levels * channels_per_lv]; // For UINT8 grids only (KAN/MultiScale/Hash)
// - float32  unorm_bias[num_levels * channels_per_lv];  // For UINT8 grids only
```

---

## 7. 进入 Phase 2 的硬性准入条件清单（Phase 2 Entry Gate — Go / No-Go）

### A. 阻断级前置条件（Must-Fix Before Coding — 预计 15–20 分钟，缺一不可放行）
- [ ] **Entry-01**：更新 `docs/02_design/LLD_Neural_Models_and_Facet_Format.md` 至 **`v1.1`**，修复全部 4 项 P0 缺陷（`LLD-P0-01` `SIREN` $\omega_0$、`LLD-P0-02` 统一输出头与 `Local 2D-RBF`、`LLD-P0-03` `Grid-KAN` `tanh` 域约束与显式三次 B 样条多项式、`LLD-P0-04` 统一 `unorm_scale`/`unorm_bias` 与 `ModelMetaBase` C-struct 布局）。
- [ ] **Entry-02**：在 `LLD v1.1` 中同步修复 3 项 P1 缺陷（`Local 2D-RBF` Cell 坐标系 $[0,G]^2$、网格/RBF 设 `weight_decay=0.0`、修正 `Fourier-MLP` $W=353/503$ 与 `Multi-Scale Grid` 精确 4 级分辨率表、`HashGrid` `int64 & 0xFFFFFFFF` 规则）。

### B. Phase 2 首日同步落地条件（Day-1 Engineering Guardrails）
- [ ] **Entry-03**：在编写全量 260 次跑批脚本前，先实现 `tests/test_phase2.py` 冒烟门禁（`TC-P2-01`~`05`），对全部 5 类 P0 模型在单材质 `m01_blue_metal_plate` 上完成 **1 次 500 步快跑 + `.facet` 导出/回读零误差测试 + `torch.cuda.max_memory_allocated() <= 3.0 GiB` 验证**，确认 `SIREN`/`Local 2D-RBF`/`Grid-KAN`/`Multi-Scale Grid` 收敛正常后再启动 4–6.5 小时全量训练矩阵！
- [ ] **Entry-04**：按 `IR-03` 在 `py_facet/cli.py` 中补齐 `train` / `export` / `eval --phase2` 子命令及 `--config <yaml>` 支持，并在 `HLD` 中补注 `phase1 + phase2 + phase3 → artifacts/metrics_summary.csv` 合并口径。

### C. 已验证全绿的 Phase 1 基础准入项（Verified Green — 无需返工）
- [x] **Green-01**：16 套 4×4 CC0 PBR 材质物理纯度与 OpenGL `+Y` 法线规范全部就绪（`tests/test_phase1_gate.py` 全绿）。
- [x] **Green-02**：192 DDS + 192 ASTC + 112 行 Phase 1 基线 CSV 全量零错配、0 RD 单调性违例，且已提前复现核心科学命题。
- [x] **Green-03**：`FP32` 可微 Cook-Torrance GGX 渲染器（`ggx.py`）与三维评估器（`evaluator.py`）极限梯度与自反性单测 5/5 通过。
- [x] **Green-04**：`docs/` 全生命周期文档体系与 Git 开源仓洁净度 100% 达标（0 断链、0 二进制污染）。
