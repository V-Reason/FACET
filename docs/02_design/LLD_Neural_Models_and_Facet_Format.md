# FACET Phase 2 详细设计说明书（LLD: Neural Models, STE QAT & `.facet` Binary Format）

> **文档归属**：`docs/02_design/LLD_Neural_Models_and_Facet_Format.md`  
> **对齐基线**：`FACET-SRS-1.1.2`（`FR-01`–`FR-09`, `IR-01`, `NFR-01`, `NFR-02`, `NFR-06`）  
> **状态**：Phase 2 闭环冻结蓝图（**Frozen v1.2** — 同步闭环 `PH2-01` 一阶平衡 + 4 视角 Reinhard/sRGB `PhysHybrid` 公式）

---

## 1. Iso-bpp 字节精确配平算法（`py_facet/models/budget.py`, `FR-01`）

### 1.1 目标预算与容忍区间
在 $1024 \times 1024 = 1,048,576$ 纹素基准下，定义严格总有效码率：
$$\mathrm{bpp}_{\text{total}} = \frac{8 \times \left(64 + \mathrm{align16}(B_{\text{meta}}) + \mathrm{align16}(B_{\text{grid}}) + \mathrm{align16}(B_{\text{decoder}})\right)}{1024 \times 1024}$$
其中所有分节长度均按 16 字节向上对齐（`align16(n) = (n + 15) & ~15`），确保 Vulkan `SSBO` / `VkImage` 映射零越界且导出磁盘文件大小与理论字节严格逐字节相等：

| 码率档位 | 目标总字节（含 64B Header） | 允许 $\pm 1.0\%$ 区间（Bytes） | 相对 56 bpp 压缩比 |
| :---: | :---: | :---: | :---: |
| **`1.50 bpp`** | `196,608` B (`192 KiB`) | `[194,642, 198,574]` | `37.33×` |
| **`6.00 bpp`** | `786,432` B (`768 KiB`) | `[778,568, 794,296]` | `9.33×` |
| **`12.00 bpp`** | `1,572,864` B (`1,536 KiB`) | `[1,557,135, 1,588,593]` | `4.67×` |

### 1.2 自动求解器接口契约
`solve_budget_config(model_name: str, target_bpp: float, **overrides) -> ModelBudgetSpec`：
- 给定目标字节 `target_bytes = round(target_bpp * 1024 * 1024 / 8)`，对每类模型的单一主尺度自由度（MLP 隐宽 $W$、RBF/KAN 网格分辨率 $G$、多尺度金字塔顶层分辨率 $G_{\max}$、Hash 最大表长 $T$）执行精确离散枚举求解，最小化 `abs(actual_bytes - target_bytes) / target_bytes`；
- 若最优解相对误差 $> 1.0\%$，立即抛出 `BudgetToleranceError` 阻断训练；
- 同时输出 `bytes_meta`, `bytes_grid`, `bytes_decoder`, `total_bytes`, `actual_bpp`, `budget_err_pct`, `macs_per_texel`, `bytes_per_texel`，自动喂给 `Table I` 预算审计表。

---

## 2. 5 类 P0 (+ 1 类 P1) 神经表征闭式规范（`FR-02`–`FR-05`）

### 2.1 全模型统一接口、输出头契约与采样坐标契约
所有模型统一实现抽象基类 `FacetNeuralMaterial(nn.Module)`：
- **输入**：`uv: Tensor[..., 2]` $\in [0, 1]^2$（`FP32`）；
- **统一输出头契约（闭环 `LLD-P0-02`）**：
  - 全部 5+1 类模型（含 `Local 2D-RBF`）均直接输出 **7 通道原始线性物理预测 $\mathbf{y} \in \mathbb{R}^7$**（顺序：`[a_r, a_g, a_b, n_x, n_y, r, m]`），**全线严禁使用 `sigmoid` / `tanh` 输出头**（彻底消除 `Local 2D-RBF` 物理平均冲突、消除 9 套纯介质 `metallic==0.0` 与 2 套纯金属 `metallic==1.0` 的 `FP16` 饱和底噪，且 Slang 末层零额外 SFU `exp()` 开销）；
  - `TexMSE`（`loss_tag=0`）训练期直接监督未截断线性输出 $\mathbf{y}$，确保全程无零梯度死区；
  - 推理、评估、`.facet` 导出复测及 Phase 3 Slang 着色器端，全部模型统一执行完全一致的后处理截断与 `FP32` 法线重构：
    $$\hat{\mathbf{a}}_{\text{lin}} = \mathrm{clamp}(\mathbf{y}_{0:3}, 0, 1),\quad \hat{\mathbf{n}}_{xy} = \mathrm{clamp}(\mathbf{y}_{3:5}, -1, 1),\quad \hat{r} = \mathrm{clamp}(y_5, 0, 1),\quad \hat{m} = \mathrm{clamp}(y_6, 0, 1)$$
    紧接着在 `FP32` 下调用 `reconstruct_normal_xyz_torch` / 等价 Slang 函数重构单位法线 $\hat{\mathbf{n}} \in \mathbb{S}^2$；
- **统一网格采样坐标契约（消除 PyTorch↔Vulkan 半纹素偏移）**：
  - **`Grid-KAN` 与 `Multi-Scale Grid`**：严格采用**纹素中心对齐**（`F.grid_sample(..., mode="bilinear", padding_mode="border", align_corners=False)`，第 $i$ 个纹素中心位于 $\frac{i+0.5}{G}$），与 Vulkan `VkImage` `VK_FILTER_LINEAR` + `VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE` 逐纹素严格等价；
  - **`Local 2D-RBF`**：严格采用 **cell 坐标系** $\mathbf{p} = (u G, v G) \in [0, G]^2$；
  - **`HashGrid` (`P1`)**：严格采用**顶点晶格 4-tap 双线性插值**（$\mathbf{p}_l = (u(G_l - 1), v(G_l - 1)) \in [0, G_l - 1]^2$，$x_0 = \lfloor p_x \rfloor, x_1 = \min(x_0 + 1, G_l - 1), f_x = p_x - x_0$）；
- **统一暴露方法**：`enable_ste(flag: bool)`、`export_sections() -> FacetPayload` 与 `theoretical_cost() -> tuple[float, float]`（`macs_per_texel`, `bytes_per_texel`）。

### 2.2 模型族闭式前向与实算 Iso-bpp 精确超参表（含 `ModelMetaBase` + `align16`）

| `model_type` | 模型名称 | 优先级 | 内存路径 (`vk_facet`) | 闭式前向与跨栈精确规格 | 1.50 / 6.00 / 12.00 bpp 精确结构与实算偏差 |
| :---: | :--- | :---: | :---: | :--- | :--- |
| `1` | **`Fourier-MLP`** | `P0` | `SSBO` (`FP16`) | 多频编码 $\gamma(u,v) = [u, v, \sin(2^k\pi u), \cos(2^k\pi u), \sin(2^k\pi v), \cos(2^k\pi v)]_{k=0}^{9}$（$L=10 \implies d_{\text{in}}=42$）+ 4 隐层 ReLU MLP + 线性输出 7 维（全 `FP16` 权重）。 | $W=172$ (`195,856 B`, `-0.38%`)<br>$W=353$ (`785,184 B`, `-0.16%`)<br>$W=503$ (`1,571,488 B`, `-0.09%`) |
| `2` | **`SIREN`** | `P0` | `SSBO` (`FP16`) | 输入缩放 $\mathbf{x}=2\cdot\mathbf{u}-1 \in [-1,1]^2$（$d_{\text{in}}=2$），4 隐层周期激活 + 末层线性输出 7 维（见 2.3 节 $\omega_0=30$ 训练与 STE/导出融合规范，彻底修复 `LLD-P0-01`）。 | $W=179$ (`197,024 B`, `+0.21%`)<br>$W=360$ (`787,072 B`, `+0.08%`)<br>$W=510$ (`1,573,984 B`, `+0.07%`) |
| `3` | **`Local 2D-RBF`** | `P0` | `SSBO` (`FP16`) | Cell 坐标系 $\mathbf{p}=(uG, vG)\in[0,G]^2$，$G\times G$ 每单元 1 核（10 个 `FP16` = **20 B/cell**），$3\times 3$ 邻域 Nadaraya-Watson 混合（越界跳过、零矩阵乘，见 2.3 节）。 | $G=99$ (`196,144 B`, `-0.24%`)<br>$G=198$ (`784,192 B`, `-0.28%`)<br>$G=280$ (`1,568,112 B`, `-0.30%`) |
| `4` | **`Grid-KAN`** | `P0` | `SSBO` (`UINT8` + `FP16`) | $G\times G\times 12$ `UINT8` 网格（`UNORM` 反量化 + `align_corners=False` 双线性）串联 2 层 1D 三次 B 样条 KAN（$12\to 12\to 7$，双层输入均 `tanh` 归一化，8 节点 5 段闭式多项式 + SiLU 残差，见 2.3 节）。 | $G=127$ (`197,904 B`, `+0.66%`)<br>$G=255$ (`784,656 B`, `-0.23%`)<br>$G=362$ (`1,576,880 B`, `+0.26%`) |
| `5` | **`Multi-Scale Grid + Tiny MLP`** | `P0` | **`VkImage` TMU** (`R8G8B8A8_UNORM`) + `SSBO` / **CoopVec** | 4 级稠密 `UINT8` RGBA 特征金字塔（每级 $C=4$，总 16 维，`res_l = [max(8,round(G/8)), max(16,round(G/4)), max(32,round(G/2)), G]`）+ `FP16` ReLU Tiny MLP（默认 $16\to 32\to 32\to 7$，`3,662 B`，存算解耦 $98.0\%\text{–}99.8\%$；支持 $W\in\{16,64\}$ 宽度消融）。 | `[24,48,95,190]` (`195,936 B`, `-0.34%`)<br>`[48,96,192,384]` (`787,264 B`, `+0.11%`)<br>`[68,136,272,543]` (`1,571,728 B`, `-0.07%`) |
| `6` | **`Multi-Res HashGrid + Tiny MLP`** | `P1` | `SSBO` 4-tap (`UINT8`) + `SSBO` / **CoopVec** | 8 级几何分辨率 `16 -> 1024`（`[16,29,53,95,172,312,565,1024]`，每级 $C=2$ `UINT8`，总 16 维），每级表项 `entries_l = min(G_l^2, T)`（粗级稠密、细级无符号 32 位素数哈希 `2654435761`）+ 与 `model_type=5` 同构 Tiny MLP（$W=32$）。 | $T=20,852$ (`196,608 B`, `+0.00%`)<br>$T=125,695$ (`786,432 B`, `+0.00%`)<br>$T=325,381$ (`1,572,864 B`, `+0.00%`) |

> **注（`Multi-Scale Grid` $W\in\{16, 64\}$ 宽度消融精确配平参考）**：
> - $W=16$（`dec = 1,326 B`）：`[24,48,96,191]` (`-0.37%`) / `[48,96,192,384]` (`-0.19%`) / `[68,136,272,544]` (`+0.05%`)；
> - $W=64$（`dec = 11,406 B`）：`[23,47,94,187]` (`+0.62%`) / `[48,96,191,382]` (`+0.12%`) / `[68,136,271,542]` (`+0.01%`)。

### 2.3 三类易错模型逐行数学契约（PyTorch 与 Phase 3 Slang 唯一真源）

1. **`SIREN`（`model_type = 2`，修复 `LLD-P0-01`）**：
   - **训练期（Steps `0..3,999`）**：严格遵循 Sitzmann et al. (NeurIPS 2020) 原论文参数化以保持 `lr=1e-4` 标准优化动力学：
     - 首层（$l=0$）：$\mathbf{W}_0 \sim \mathcal{U}(-1/d_{\text{in}}, +1/d_{\text{in}})$，$\mathbf{h}_1 = \sin(\omega_0 (\mathbf{W}_0 \mathbf{x} + \mathbf{b}_0))$，$\omega_0 = 30.0$；
     - 隐层（$l=1,2,3$）：$\mathbf{W}_l \sim \mathcal{U}(-\sqrt{6/W}/\omega_0, +\sqrt{6/W}/\omega_0)$，$\mathbf{h}_{l+1} = \sin(\omega_0 (\mathbf{W}_l \mathbf{h}_l + \mathbf{b}_l))$，$\omega_0 = 30.0$；
     - 输出层（$l=4$）：$\mathbf{W}_4 \sim \mathcal{U}(-\sqrt{6/W}/\omega_0, +\sqrt{6/W}/\omega_0)$，$\mathbf{y} = \mathbf{W}_4 \mathbf{h}_4 + \mathbf{b}_4$（纯线性，不乘 $\omega_0$）。
   - **STE 微调期（Steps `4,000..4,999`）与 `.facet` 导出**：对全部 4 个隐层执行**融合量化**：
     $$\mathbf{W}_{l,\text{fused}} = \mathrm{STE\_FP16}(\omega_0 \mathbf{W}_l),\quad \mathbf{b}_{l,\text{fused}} = \mathrm{STE\_FP16}(\omega_0 \mathbf{b}_l),\quad \mathbf{h}_{l+1} = \sin(\mathbf{W}_{l,\text{fused}} \mathbf{h}_l + \mathbf{b}_{l,\text{fused}})$$
     导出至 `.facet` 的正是融合后的 `FP16` 权重 $(\mathbf{W}_{l,\text{fused}}, \mathbf{b}_{l,\text{fused}})$（最大绝对值 $\sim 15.0 \ll 65{,}504$，绝不溢出），因此 Phase 3 Slang 直接执行 $\sin(\mathbf{W}_l \mathbf{h} + \mathbf{b}_l)$，**零额外标量乘法且与 PyTorch STE 逐位一致**。

2. **`Local 2D-RBF`（`model_type = 3`，修复 `LLD-P0-02` & `LLD-P1-01`）**：
   - 查询点 $\mathbf{p} = (u G, v G) \in [0, G]^2$，中心单元 $(i_0, j_0) = (\mathrm{clamp}(\lfloor p_x \rfloor, 0, G-1),\, \mathrm{clamp}(\lfloor p_y \rfloor, 0, G-1))$；
   - 训练期约束映射：$\Delta u = 0.5\tanh(\widetilde{\Delta u}) \in (-0.5, 0.5)$、$\Delta v = 0.5\tanh(\widetilde{\Delta v}) \in (-0.5, 0.5)$、$\log\gamma = \mathrm{clamp}(\widetilde{\log\gamma}, -4.0, 4.0)$（初始化 $\widetilde{\Delta u}=\widetilde{\Delta v}=\widetilde{\log\gamma}=0 \implies \gamma=1.0$ 恰好覆盖 $3\times 3$ cell 邻域，且 $\gamma \in [0.0183, 54.60]$ 在任意 $G$ 下永不溢出 `FP16`）；
   - **STE 与 `.facet` 导出**：直接将约束后的 $(\Delta u, \Delta v, \log\gamma, v_0..v_6)$ 转为 `FP16` 存储，推理/Slang 端直接读取无需再执行 `tanh`/`clamp`；
   - $3\times 3$ 邻域遍历 $i \in \{i_0-1, i_0, i_0+1\},\; j \in \{j_0-1, j_0, j_0+1\}$，**越界邻域严格跳过**（`0 <= i < G && 0 <= j < G`，严禁 `clamp` 重复计权），核中心 $\mathbf{c}_{i,j}=(i+0.5+\Delta u_{i,j},\; j+0.5+\Delta v_{i,j})$，在 `FP32` 下计算：
     $$w_{i,j} = \exp\!\left(-\exp(\log\gamma_{i,j}) \cdot \|\mathbf{p}-\mathbf{c}_{i,j}\|_2^2\right),\quad \mathbf{y} = \frac{\sum_{\text{in-bounds}} w_{i,j} \mathbf{v}_{i,j}}{\sum_{\text{in-bounds}} w_{i,j} + 10^{-6}}$$

3. **`Grid-KAN`（`model_type = 4`，修复 `LLD-P0-03`）**：
   - 对每一层 KAN（Layer 1: $12\to 12$，Layer 2: $12\to 7$），先对输入向量执行逐元素域压缩 $\mathbf{z} = \tanh(\mathbf{x}) \in (-1, 1)^{d_{\text{in}}}$；
   - 每条边 $(o, i)$ 含 8 个 `FP16` 控制点 $c_{o,i,0..7}$、1 个 `FP16` 残差权 $w_{b,o,i}$，以及每输出节点 1 个 `FP16` 偏置 $b_o$；
   - 8 个控制点定义 $8 - 3 = 5$ 段均匀区间，闭式均匀三次 B 样条（满足单位分解 $\sum_{m=0}^3 B_m(t)\equiv 1$）：
     $$s = \mathrm{clamp}\!\left((z_i + 1.0) \times 2.5,\; 0.0,\; 4.99999\right),\quad k = \lfloor s \rfloor \in \{0,1,2,3,4\},\quad t = s - k \in [0, 1)$$
     $$B_0(t)=\frac{(1-t)^3}{6},\quad B_1(t)=\frac{3t^3-6t^2+4}{6},\quad B_2(t)=\frac{-3t^3+3t^2+3t+1}{6},\quad B_3(t)=\frac{t^3}{6}$$
     $$\phi_{o,i}(z_i) = \sum_{m=0}^{3} B_m(t)\, c_{o,i,k+m} + w_{b,o,i}\cdot \frac{z_i}{1 + e^{-z_i}},\quad y_o = b_o + \sum_{i=0}^{d_{\text{in}}-1} \phi_{o,i}(z_i)$$

4. **`Multi-Res HashGrid`（`model_type = 6`, `P1`，修复 `LLD-P1-03`）**：
   - 第 $l \in \{0..7\}$ 级网格分辨率 $G_l \in \{16, 29, 53, 95, 172, 312, 565, 1024\}$，该级表项数 $E_l = \min(G_l^2, T)$；
   - 若 $G_l^2 \le T$（粗级无冲突），整数格点 $(x, y)$ 直接映射到 $idx = y \cdot G_l + x$；
   - 若 $G_l^2 > T$（细级空间哈希），PyTorch 须在 `torch.int64` 下显式截断 32 位无符号算术，与 C++/Slang `uint32_t` 逐位一致：
     $$\mathrm{idx}(x, y) = \left((x \mathbin{\&} \texttt{0xFFFFFFFF}) \oplus ((y \times 2654435761) \mathbin{\&} \texttt{0xFFFFFFFF})\right) \bmod T$$

---

## 3. 微批次训练、末段 STE 伪量化与双损失协议（`FR-06`, `FR-08`, `NFR-01`）

### 3.1 训练调度、统一 `UNORM` 量化口径与显存控制
- **单步微批次**：随机均匀采样 `Batch = 65,536` 纹素中心坐标（$u = (x+0.5)/1024, v = (y+0.5)/1024$，使用确定性 `torch.Generator(seed=42)`），确保全部模型单卡峰值显存 **$\le 3.0\text{ GB}$**。
- **优化器与公平超参（闭环 `LLD-P1-02`）**：全 6 类模型统一采用 **`AdamW(weight_decay=0.0)`** + 余弦退火至 `0.01 * lr`（单资产神经压缩属过拟合记忆任务，禁用权重衰减以杜绝对特征网格与 RBF 物理值的系统性幅值衰减）。
- **总步数与两阶段精度**：
  - **Step `0 .. 3,999`（前 80%）**：`torch.amp.autocast('cuda', dtype=torch.float16)` 混合精度训练（`ggx.py` 内部强制 `FP32` 隔离）。
  - **Step `4,000 .. 4,999`（末 20%）**：开启 **STE（Straight-Through Estimator）伪量化微调**：
    - `FP16` 权重（含 `SIREN` 融合权重与 `Local 2D-RBF` 预约束核参数）：`w_q = w + (w.half().float() - w).detach()`；
    - `UINT8` 非对称特征网格（**全栈统一 `UNORM` 尺度，闭环 `LLD-P0-04`**）：按每级每通道统计 `[x_min, x_max]`，定义 **`unorm_scale = max(x_max - x_min, 1e-8)`**、**`unorm_bias = x_min`**：
      $$q = \mathrm{round}\!\left(\mathrm{clamp}\!\left(\frac{x - \text{unorm\_bias}}{\text{unorm\_scale}} \times 255.0,\; 0,\; 255\right)\right),\quad u = \frac{q}{255.0} \in [0, 1]$$
      $$x_q = u \cdot \text{unorm\_scale} + \text{unorm\_bias},\quad x_{\text{STE}} = x + (x_q - x).\mathrm{detach}()$$
      无论是 Vulkan `VkImage (VK_FORMAT_R8G8B8A8_UNORM)` 硬件 TMU 采样直接返回 $u \in [0,1]$，还是 `SSBO` 读取 `uint8 / 255.0`，反量化公式 100% 统一为 `u * unorm_scale + unorm_bias`，彻底杜绝 $255\times$ 尺度错配；
    - 导出 `.facet` 后复测 Relit PSNR 相对浮点权重的精度损失须满足 **$\le 0.25\text{ dB}$**（`FR-06`）。
- **族别公平初始学习率（`FR-06`）**：
  - `Multi-Scale Grid + Tiny MLP` / `HashGrid`：`1e-2`
  - `Fourier-MLP` / `Local 2D-RBF` / `Grid-KAN`：`1e-3`
  - `SIREN`：`1e-4`

### 3.2 主矩阵损失 vs. 物理引导混合损失消融（含 `STE-clamp` 保护）
1. **主矩阵默认损失（`loss_tag = 0`, `TexMSE`, 240 次训练 = 16×5×3）**：
   直接监督未截断线性输出 $\mathbf{y} = (\mathbf{y}_a, \mathbf{y}_{nxy}, y_r, y_m)$：
   $$\mathcal{L}_{\text{MSE}} = \frac{1}{7}\left(\|\mathbf{y}_a - \mathbf{a}_{\text{lin}}\|_2^2 + \|\mathbf{y}_{nxy} - \mathbf{n}_{xy}\|_2^2 + (y_r - r)^2 + (y_m - m)^2\right)$$
2. **物理引导混合损失消融（`loss_tag = 1`, `PhysHybrid`, 20 次训练 = 4 代表材质 × 5 P0 模型 @ 6.00 bpp，闭环 `PH2-01`）**：
   - 锁定 4 套代表材质：`m01_blue_metal_plate`、`m05_brick_floor`、`m09_denim_fabric`、`m13_metal_grate_rusty`；
   - 每步对微批次随机抽取 **4 组**半球解析光方向 $(\mathbf{v}, \mathbf{l})$（**2 常规 + 2 掠射 $60^\circ\text{–}80^\circ$**，固定辐照度 $E=3.5$），调用 `FP32` `shade_cook_torrance_ggx()` 计算 Reinhard + IEC sRGB `[0, 1]` 感知帧 $\hat{I}_{\text{sRGB}}^{(k)}, I_{\text{sRGB}}^{(k)}$（天然有界防 HDR 梯度爆炸且与评测空间直接对齐）；
   - **一阶量级对齐与防死梯度契约**：法线项改用一阶单位向量 L1（$\|\hat{\mathbf{n}}-\mathbf{n}\|_1$，消除二阶 $1-\cos\theta$ 相对 L1 弱 $2{,}400\times$ 的梯度饿死）；`albedo`/`metallic` 直接监督未截断 $\mathbf{y}_a, y_m$；粗糙度对数项使用 `r_safe = ste_clamp(y_r, 0.0, 1.0)`：
   $$\mathcal{L}_{\text{phys}} = 1.0\|\mathbf{y}_a - \mathbf{a}_{\text{lin}}\|_1 + 1.0\|\hat{\mathbf{n}} - \mathbf{n}\|_1 + 0.5\|\log(r_{\text{safe}}+0.05)-\log(r+0.05)\|_1 + 0.5\|y_m - m\|_1 + 0.5\,\frac{1}{4}\sum_{k=1}^{4}\|\hat{I}_{\text{sRGB}}^{(k)} - I_{\text{sRGB}}^{(k)}\|_1$$
   - 严禁在测试集上调参；直接复用主矩阵中对应 20 次 `TexMSE` 结果构成 `Table III` 配对消融对照。

---

## 4. `.facet` 严格 64-Byte 二进制协议（`py_facet/export/facet_bin.py`, `IR-01`）

### 4.1 精确 64-Byte `FacetHeader` 内存布局（Little-Endian）

```text
Offset  Size  Type      Field            Description
------  ----  --------  ---------------  ------------------------------------------------------
0       4     char[4]   magic            ASCII "FCT1" (0x46, 0x43, 0x54, 0x31)
4       4     uint32    version          Format version = 1
8       4     uint32    model_type       1=FourierMLP, 2=SIREN, 3=LocalRBF, 4=GridKAN, 5=MultiScaleGrid, 6=HashGrid
12      4     uint32    loss_tag         0=TexMSE, 1=PhysHybrid
16      4     uint32    width            Canonical texture width = 1024
20      4     uint32    height           Canonical texture height = 1024
24      4     uint32    total_bytes      Exact total file size in bytes (64 + aligned sections)
28      4     uint32    flags            bit0=OpenGL +Y normal, bit1=VkImage UNORM grid,
                                         bit2=STE enabled, bit3=meta contains UNORM scale/bias FP32 arrays
32      4     uint32    meta_offset      Always 64 (16B aligned)
36      4     uint32    meta_size        Byte size of model-specific binary metadata struct
40      4     uint32    grid_offset      align16(meta_offset + meta_size)
44      4     uint32    grid_size        Byte size of grid/center payload (0 for FourierMLP/SIREN)
48      4     uint32    decoder_offset   align16(grid_offset + grid_size)
52      4     uint32    decoder_size     Byte size of FP16 decoder payload (0 for LocalRBF)
56      4     uint32    crc32            IEEE 802.3 CRC32 (zlib.crc32) over bytes [64 .. total_bytes-1]
60      4     uint32    reserved         Must be 0
```

### 4.2 冻结 `meta` 分节 C-Struct 精确字节布局（闭环 `LLD-P0-04`）
`meta` 分节从文件偏移 `64` 开始，零 JSON 依赖，采用固定 32 字节小端前缀 `ModelMetaBase` + 紧排类型化数组（Python `struct.pack("<8I...")` 与 C++20 `memcpy` 逐字节对应）：

```c
// Fixed 32-Byte Prefix at file offset 64 (Little-Endian, 8 x uint32_t)
struct ModelMetaBase {
    uint32_t num_levels;      // 0 (FourierMLP/SIREN), 1 (RBF/KAN), 4 (MultiScaleGrid), 8 (HashGrid)
    uint32_t channels_per_lv; // 0 (FourierMLP/SIREN), 10 (RBF), 12 (KAN), 4 (MultiScaleGrid), 2 (HashGrid)
    uint32_t mlp_in_dim;      // 42 (FourierMLP), 2 (SIREN), 0 (RBF), 12 (KAN), 16 (MultiScale/Hash)
    uint32_t mlp_hidden_dim;  // W (FourierMLP/SIREN/TinyMLP), 12 (KAN hidden), 0 (RBF)
    uint32_t mlp_num_hidden;  // 4 (FourierMLP/SIREN), 2 (TinyMLP), 1 (KAN), 0 (RBF)
    uint32_t mlp_out_dim;     // Always 7
    uint32_t extra_u32_0;     // FourierMLP: num_freqs=10; SIREN: nominal_omega0=30 (audit only, already fused);
                              // GridKAN: num_knots=8; HashGrid: max_table_size T; others: 0
    uint32_t extra_u32_1;     // HashGrid: spatial_hash_prime=2654435761 (0x9E3779B1); others: 0
};
// Immediately followed by (packed tightly, then padded to align16 at section end):
// 1. uint32_t level_res[num_levels];                               // Grid resolution G_l per level
// 2. If (header.flags & 0x8) != 0 (UINT8 grids: GridKAN / MultiScaleGrid / HashGrid):
//    float32  unorm_scale[num_levels * channels_per_lv];           // x_max - x_min per (level, channel)
//    float32  unorm_bias[num_levels * channels_per_lv];            // x_min per (level, channel)
```

| `model_type` | `flags` | `num_levels` | `ch_per_lv` | `mlp_in/hid/n_hid/out` | `extra_0 / extra_1` | `meta_size` (aligned) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `1` (`FourierMLP`) | `0x05` | `0` | `0` | `42 / W / 4 / 7` | `10 / 0` | `32 B` (`32 B`) |
| `2` (`SIREN`) | `0x05` | `0` | `0` | `2 / W / 4 / 7` | `30 / 0` | `32 B` (`32 B`) |
| `3` (`LocalRBF`) | `0x05` | `1` | `10` | `0 / 0 / 0 / 7` | `0 / 0` | `36 B` (`48 B`) |
| `4` (`GridKAN`) | `0x0D` | `1` | `12` | `12 / 12 / 1 / 7` | `8 / 0` | `132 B` (`144 B`) |
| `5` (`MultiScaleGrid`) | `0x0F` | `4` | `4` | `16 / W / 2 / 7` | `0 / 0` | `176 B` (`176 B`) |
| `6` (`HashGrid`, `P1`) | `0x0D` | `8` | `2` | `16 / 32 / 2 / 7` | `T / 2654435761` | `192 B` (`192 B`) |

### 4.3 `grid` 与 `decoder` 分节载荷约定
- **`grid` 分节**（按 16B 补零对齐至 `decoder_offset`）：
  - `Local 2D-RBF`：`[G, G, 10]` 行主序 `FP16`（已预约束的 $\Delta u, \Delta v, \log\gamma, v_0..v_6$）；
  - `Grid-KAN`：`[G, G, 12]` 行主序 `UINT8`；
  - `Multi-Scale Grid`：按 level `0..3` 连续拼接的 `[G_l, G_l, 4]` `UINT8` RGBA 块（直接对应 `vkCmdCopyBufferToImage` 上传 `VK_FORMAT_R8G8B8A8_UNORM`）；
  - `HashGrid` (`P1`)：按 level `0..7` 连续拼接的 `[entries_l, 2]` `UINT8` 表，其中 `entries_l = min(G_l^2, T)`。
- **`decoder` 分节**（按 16B 补零对齐至 `total_bytes`）：
  - MLP 权重（`FourierMLP`, `SIREN` 融合权重, `MultiScaleGrid`, `HashGrid`）按层连续存储：行主序 `W_l` `[out_dim, in_dim]` `FP16` + `b_l` `[out_dim]` `FP16`（供 Phase 3 Scalar 路径直接读取，并供 `vkCmdConvertCooperativeVectorMatrixNV` 转换且在末层 7→8/16 运行时 0-Pad）；
  - `Grid-KAN` 权重按层（`12->12`, `12->7`）连续存储：`knots` `[out_dim, in_dim, 8]` `FP16` + `w_base` `[out_dim, in_dim]` `FP16` + `bias` `[out_dim]` `FP16`。
- **外部审计清单**：`artifacts/export_manifest.json` 记录每个 `.facet` 的 `run_id`、`SHA256`、`total_bytes`、`actual_bpp`、预算偏差百分比与分节偏移。
