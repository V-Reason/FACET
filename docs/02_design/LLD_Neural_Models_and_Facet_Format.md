# FACET Phase 2 详细设计说明书（LLD: Neural Models, STE QAT & `.facet` Binary Format）

> **文档归属**：`docs/02_design/LLD_Neural_Models_and_Facet_Format.md`  
> **对齐基线**：`FACET-SRS-1.1.2`（`FR-01`–`FR-09`, `IR-01`, `NFR-01`, `NFR-02`, `NFR-06`）  
> **状态**：Phase 1→2 冻结蓝图（Frozen v1.0，直接指导 Phase 2 编码）

---

## 1. Iso-bpp 字节精确配平算法（`py_facet/models/budget.py`, `FR-01`）

### 1.1 目标预算与容忍区间
在 $1024 \times 1024 = 1,048,576$ 纹素基准下，定义严格总有效码率：
$$\mathrm{bpp}_{\text{total}} = \frac{8 \times \left(64 + B_{\text{meta\_aligned}} + B_{\text{grid\_aligned}} + B_{\text{decoder\_aligned}}\right)}{1024 \times 1024}$$
其中所有分节长度均按 16 字节向上对齐（`align16(n) = (n + 15) & ~15`），确保 Vulkan `SSBO` / `VkImage` 映射零越界且导出磁盘文件大小与理论字节严格逐字节相等：

| 码率档位 | 目标总字节（含 64B Header） | 允许 $\pm 1.0\%$ 区间（Bytes） | 相对 56 bpp 压缩比 |
| :---: | :---: | :---: | :---: |
| **`1.50 bpp`** | `196,608` B (`192 KiB`) | `[194,642, 198,574]` | `37.33×` |
| **`6.00 bpp`** | `786,432` B (`768 KiB`) | `[778,568, 794,296]` | `9.33×` |
| **`12.00 bpp`** | `1,572,864` B (`1,536 KiB`) | `[1,557,135, 1,588,593]` | `4.67×` |

### 1.2 自动求解器接口契约
`solve_budget_config(model_name: str, target_bpp: float, **overrides) -> ModelBudgetSpec`：
- 给定目标字节 `target_bytes = round(target_bpp * 1024 * 1024 / 8)`，对每类模型的单一主尺度自由度（MLP 隐宽 $W$、RBF/KAN 网格分辨率 $G$、多尺度金字塔顶层分辨率 $G_{\max}$、Hash 表长 $T$）执行离散枚举/二分求解，最小化 `abs(actual_bytes - target_bytes) / target_bytes`；
- 若最优解相对误差 $> 1.0\%$，立即抛出 `BudgetToleranceError` 阻断训练；
- 同时输出 `bytes_meta`, `bytes_grid`, `bytes_decoder`, `total_bytes`, `actual_bpp`, `macs_per_texel`, `bytes_per_texel`，自动喂给 `Table I` 预算审计表。

---

## 2. 5 类 P0 (+ 1 类 P1) 神经表征闭式规范（`FR-02`–`FR-05`）

所有模型统一实现抽象基类 `FacetNeuralMaterial(nn.Module)`：
- 输入：`uv: Tensor[..., 2]` $\in [0, 1]^2$（`FP32`）；
- 输出：7 通道物理参数字典（`albedo_lin` $\in [0,1]^3$、`normal_xy` $\in [-1,1]^2$、`roughness` $\in [0,1]^1$、`metallic` $\in [0,1]^1$），输出映射锁定为：
  - $\hat{\mathbf{a}}_{\text{lin}} = \mathrm{clamp}(\mathbf{y}_{0:3}, 0, 1)$ 或 $\sigma(\mathbf{y}_{0:3})$（采用有界 `sigmoid` 映射 $\mathbf{a}_{\text{lin}}, r, m \in (0,1)$ 与 `tanh` 映射 $\mathbf{n}_{xy} \in (-1,1)$，保证无界梯度零死区且与 Slang 着色器 1:1 对应；解码后立即在 `FP32` 下按 `reconstruct_normal_xyz` 单位化）；
- 统一暴露 `enable_ste(flag: bool)`、`export_sections() -> FacetPayload` 与 `theoretical_cost() -> tuple[float, float]`（`macs_per_texel`, `bytes_per_texel`）。

### 2.1 模型族结构、闭式方程与预解算 Iso-bpp 超参表

| `model_type` | 模型名称 | 优先级 | 内存路径 (`vk_facet`) | 闭式前向与量化规格 | 1.50 / 6.00 / 12.00 bpp 目标结构（误差均 $< 0.7\%$） |
| :---: | :--- | :---: | :---: | :--- | :--- |
| `1` | **`Fourier-MLP`** | `P0` | `SSBO` (`FP16`) | 固定多频正余弦编码 $\gamma(u,v) = [u, v, \sin(2^k\pi u), \cos(2^k\pi u), \sin(2^k\pi v), \cos(2^k\pi v)]_{k=0}^{L-1}$（$L=10 \implies d_{\text{in}}=42$）+ 4 隐层 ReLU MLP（全 `FP16` 权重）。 | $W = 172$ (`-0.37%`) / $W = 354$ (`-0.11%`) / $W = 504$ (`+0.35%`) |
| `2` | **`SIREN`** | `P0` | `SSBO` (`FP16`) | 输入缩放至 $[-1,1]^2$（$d_{\text{in}}=2$），首层 $\sin(\omega_0(\mathbf{W}_0\mathbf{x}+\mathbf{b}_0))$（$\omega_0=30$，Sitzmann 均匀初始化 $\pm 1/d_{\text{in}}$），后续 3 隐层 $\sin(\mathbf{W}_l\mathbf{h}+\mathbf{b}_l)$（初始化 $\pm\sqrt{6/W}/\omega_0$），末层线性输出 7 维（全 `FP16`）。 | $W = 179$ (`+0.20%`) / $W = 360$ (`+0.07%`) / $W = 510$ (`+0.06%`) |
| `3` | **`Local 2D-RBF`** | `P0` | `SSBO` (`FP16`) | $[0,1]^2$ 划为 $G\times G$ 规则网格，每单元 $K=1$ 核（$\Delta u, \Delta v, \log\gamma, \mathbf{v}_{0..6}$ 共 10 个 `FP16` = **20 B/cell**）；前向仅遍历所在与 $3\times 3$ 邻域共 9 核，执行 Nadaraya-Watson 混合 $\hat{\mathbf{y}} = \frac{\sum_{k=1}^9 \exp(-\gamma_k\|\mathbf{x}-\mathbf{c}_k\|^2)\mathbf{v}_k}{\sum_{k=1}^9 \exp(-\gamma_k\|\mathbf{x}-\mathbf{c}_k\|^2)+10^{-6}}$（严格 9 次 `exp()`、零矩阵乘）。 | $G = 99$ (`-0.25%`) / $G = 198$ (`-0.28%`) / $G = 280$ (`-0.30%`) |
| `4` | **`Grid-KAN`** | `P0` | `SSBO` (`UINT8` + `FP16`) | 2D 潜特征网格 $G\times G\times 12$（`UINT8` 非对称量化 + 双线性插值）串联 2 层 1D 三次 B 样条 KAN 解码器（$12 \to 12 \to 7$，共 228 条边，每条边固定 8 个 `FP16` 控制节点 + `FP16` SiLU 残差权 $w_b$，定义域 $[-1, 1]$ 均匀节点，严格 $O(1)$）。 | $G = 127$ (`+0.63%`) / $G = 255$ (`-0.23%`) / $G = 361$ (`-0.30%`) |
| `5` | **`Multi-Scale Grid + Tiny MLP`** | `P0` | **`VkImage` TMU** (`R8G8B8A8_UNORM`) + `SSBO` / **CoopVec** | 4 级稠密多分辨率 `UINT8` 非对称量化特征金字塔（每级 $C=4$ 通道，总输入 16 维，匹配 RGBA 硬件 TMU）+ 极小 `FP16` ReLU MLP（默认 $16 \to 32 \to 32 \to 7$，仅 `3.6 KiB`，存算解耦 $>98\%$；支持 $W \in \{16, 32, 64\}$ 宽度消融）。 | 4 级分辨率 `24..190` (`+0.02%`) / `48..384` (`+0.10%`) / `68..544` (`+0.20%`) |
| `6` | **`Multi-Res HashGrid + Tiny MLP`** | `P1` | `SSBO` 4-tap (`UINT8`) + `SSBO` / **CoopVec** | 8 级空间哈希表（每级 $C=2$ `UINT8` 通道，总输入 16 维，分辨率几何递增 $16 \to 512$，空间素数哈希 $h(x,y) = (x \oplus 2654435761\,y) \bmod T$）+ 与 `model_type=5` 完全同构的 `FP16` Tiny MLP。 | 同总字节下自动解算每级表长 $T$（$\le \pm 0.5\%$） |

---

## 3. 微批次训练、末段 STE 伪量化与双损失协议（`FR-06`, `FR-08`, `NFR-01`）

### 3.1 训练调度与显存控制
- **单步微批次**：随机均匀采样 `Batch = 65,536` 连续纹素坐标（按 $1024^2$ 纹素中心网格采样并支持完整确定性 `torch.Generator(seed=42)`），确保全部模型单卡峰值显存 **$\le 3.0\text{ GB}$**（远低于 RTX 4060 8 GB 上限）。
- **总步数与两阶段精度**：
  - **Step `0 .. 3,999`（前 80%）**：`torch.amp.autocast('cuda', dtype=torch.float16)` 混合精度训练（`ggx.py` 内部自动强制 `FP32` 隔离），AdamW（`weight_decay=1e-4`）+ 余弦退火至 `0.01 * lr`。
  - **Step `4,000 .. 4,999`（末 20%）**：开启 **STE（Straight-Through Estimator）伪量化微调**：
    - `FP16` 权重：`w_q = w + (w.half().float() - w).detach()`；
    - `UINT8` 非对称特征网格（按每级/每通道维护动态 `[min, max]` 导出为 `scale, zero_point`）：`q = round(clamp((x - zp) / scale, 0, 255))`，`x_q = x + (q * scale + zp - x).detach()`；
    - 导出 `.facet` 后复测 Relit PSNR 相对浮点权重的精度损失须满足 **$\le 0.25\text{ dB}$**（`FR-06`）。
- **族别公平初始学习率（`FR-06`）**：
  - `Multi-Scale Grid + Tiny MLP` / `HashGrid`：`1e-2`
  - `Fourier-MLP` / `Local 2D-RBF` / `Grid-KAN`：`1e-3`
  - `SIREN`：`1e-4`

### 3.2 主矩阵损失 vs. 物理引导混合损失消融
1. **主矩阵默认损失（`loss_tag = 0`, `TexMSE`, 240 次训练 = 16×5×3）**：
   $$\mathcal{L}_{\text{MSE}} = \frac{1}{7}\left(\|\hat{\mathbf{a}}_{\text{lin}} - \mathbf{a}_{\text{lin}}\|_2^2 + \|\hat{\mathbf{n}}_{xy} - \mathbf{n}_{xy}\|_2^2 + (\hat{r}-r)^2 + (\hat{m}-m)^2\right)$$
2. **物理引导混合损失消融（`loss_tag = 1`, `PhysHybrid`, 20 次训练 = 4 代表材质 × 5 P0 模型 @ 6.00 bpp）**：
   - 锁定 4 套代表材质：`m01_blue_metal_plate`、`m05_brick_floor`、`m09_denim_fabric`、`m13_metal_grate_rusty`；
   - 每步对微批次随机抽取 2 组半球解析光方向 $(\mathbf{v}, \mathbf{l})$（含 $50\%$ 概率采样 $60^\circ\text{–}80^\circ$ 掠射角区，固定辐照度 $E=3.5$），调用 `FP32` `shade_cook_torrance_ggx()` 计算在线重打光辐射度 $\hat{L}, L$：
   $$\mathcal{L}_{\text{phys}} = 1.0\|\hat{\mathbf{a}}_{\text{lin}}-\mathbf{a}_{\text{lin}}\|_1 + 0.5(1 - \hat{\mathbf{n}}\cdot\mathbf{n}) + 0.5\|\log(\hat{r}+0.05)-\log(r+0.05)\|_1 + 0.5\|\hat{m}-m\|_1 + 1.0\|\log(1+\hat{L}) - \log(1+L)\|_1$$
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
28      4     uint32    flags            bit0=OpenGL +Y normal, bit1=VkImage UNORM grid, bit2=STE enabled
32      4     uint32    meta_offset      Always 64 (16B aligned)
36      4     uint32    meta_size        Byte size of model-specific binary metadata struct
40      4     uint32    grid_offset      align16(meta_offset + meta_size)
44      4     uint32    grid_size        Byte size of grid/center payload (0 for FourierMLP/SIREN)
48      4     uint32    decoder_offset   align16(grid_offset + grid_size)
52      4     uint32    decoder_size     Byte size of FP16 decoder payload (0 for LocalRBF)
56      4     uint32    crc32            IEEE 802.3 CRC32 (zlib.crc32) over bytes [64 .. total_bytes-1]
60      4     uint32    reserved         Must be 0
```

### 4.2 各分节载荷约定
- **`meta` 分节**：采用固定小端 C-struct（`struct.pack("<...")`），零 JSON 解析依赖，便于 C++20 直接 `memcpy` 映射（含层级数、分辨率数组、MLP 层宽数组、量化 `scale`/`zero_point` `FP32` 数组、`omega_0`、`num_freqs`、B 样条控制点数等）。
- **`grid` 分节**：
  - `Local 2D-RBF`：`[G, G, 10]` 行主序 `FP16`（紧排 $\Delta u, \Delta v, \log\gamma, v_0..v_6$）；
  - `Grid-KAN`：`[G, G, 12]` 行主序 `UINT8`；
  - `Multi-Scale Grid`：按 level `0..3` 连续拼接的 `[G_l, G_l, 4]` `UINT8` RGBA 块（直接对应 `vkCmdCopyBufferToImage` 上传 `VK_FORMAT_R8G8B8A8_UNORM`）；
  - `HashGrid` (`P1`)：按 level `0..7` 拼接的 `[T_l, 2]` `UINT8` 表。
- **`decoder` 分节**：
  - MLP 权重按层连续存储：行主序 `W_l` `[out_dim, in_dim]` `FP16` + `b_l` `[out_dim]` `FP16`（供 Phase 3 Scalar 路径直接读取，并供 `vkCmdConvertCooperativeVectorMatrixNV` 转换且在末层 7→8/16 运行时 0-Pad）；
  - `Grid-KAN` 权重按层连续存储：`knots` `[out_dim, in_dim, 8]` `FP16` + `w_base` `[out_dim, in_dim]` `FP16` + `bias` `[out_dim]` `FP16`。
- **外部审计清单**：`artifacts/export_manifest.json` 记录每个 `.facet` 的 `run_id`、`SHA256`、`total_bytes`、`actual_bpp`、预算偏差百分比与分节偏移。
