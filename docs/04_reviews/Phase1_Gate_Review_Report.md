# FACET Phase 1 全面技术审查与门禁审计报告

> **审查对象**：`T:\Open-Source\FACET\`（Git Commit `3e82bed` / `3f2ea4b`，Phase 1 全量代码、资产与基线产物）  
> **审查依据**：`FACET-SRS-1.1`（`DR-01~06`、`FR-07`、`FR-16`、`IR-02`、`IR-03`、`IR-04`、`NFR-05`、`NFR-07`、`CR-01 Phase 1 Gate`）  
> **审查日期**：2026-12-24  
> **总体裁定**：**`CONDITIONAL PASS`（有条件放行 — 工程管线、数值精度、压缩基线与仓库洁净度均已达到极高水准；但存在 1 项数据物理分层缺陷与 1 项 Phase 3 DDS 加载高危坑点，建议先拍板修复或文档对齐，再启动 Phase 2 全量 260 次训练）**

---

## 1. 审查总览与 Phase 1 门禁裁定（Executive Summary & Gate Verdict）

### 1.1 实测审计覆盖范围
本次审查采取**源码逐行审查 + 二进制文件头解析 + 张量全量统计 + 视觉抽检 + 自动化测试复跑**五位一体方式，覆盖 Phase 1 全部交付物：
* **源码与配置**：`py_facet/` 全部 8 个核心模块、`tests/test_phase1.py`、`pyproject.toml`、`.gitignore`、`assets/lights_quant.json`、`assets/manifest.json`；
* **规范化数据资产**：16 套 `assets/materials/<id>/canonical.npz`（$16\times 1024^2\times 7$ 通道 `float32`）及 2 套展示轨 HDRI（`assets/hdri/`）；
* **压缩基线二进制产物**：192 个 `.dds` 文件（16 材质 × 3 档 × 4 图）、192 个 `.astc` 文件（16 材质 × 4 档 × 3 图）、112 个 `reconstructed_1024.npz`；
* **定量结果与视觉 QA**：`artifacts/phase1_baselines_summary.csv`（112 行 × 33 列）、`artifacts/qa/normal_spheres_grid.png`、`pytest`（5/5 通过）。

### 1.2 六维质量量化评分卡（满分 10 分）

| 评估维度 | 得分 | 评级 | 核心评语 |
| :--- | :---: | :---: | :--- |
| **1. 数据集物理真实性与分层严谨度** | **6.5 / 10** | **需修正** | 16 套 4×4 均无 NaN/Inf 且法线模长误差 $\le 6\times 10^{-8}$，但存在 3 处物理通道异常：`sharp_edge_mixed` 中 `m15`/`m16` 零金属度、`woven_fabric` 中 `m10` 牛仔布金属度高达 `0.681`、`low_rough_metal` 中 `m04` 金属度锁死 `0.20` 且全组启用未写入 SRS 的 `roughness_remap`。 |
| **2. 渲染器与评估器数值严谨性** | **9.5 / 10** | 优秀 | `ggx.py` 强制禁用外层 AMP 并在 `FP32` 下执行 GGX + Reinhard + sRGB，极限光滑金属（$r=0.01\to\alpha=0.0016$）前后向零 NaN；128 视角 Top-10% 高光掩码零退化（最大占比 `10.21%`）。 |
| **3. 块压缩基线公平性与反稻草人质量** | **9.0 / 10** | 优秀 | 112 行基线在全部 16 材质上 **0 处 RD 单调性违例**；`astcenc -cl -normal` + `-dsw raz1` 与 `-cw 1 1 0 0` 精确落地；唯一需警示的是 `Compressonator` 生成了混合格式 DDS 头（48 个 148B DX10 `BC7_UNORM` + 144 个 128B Legacy DX9 `ATI1`/`ATI2`）。 |
| **4. 产物完整性与 Schema 一致性** | **9.5 / 10** | 优秀 | 192 DDS + 192 ASTC 全部通过魔数与载荷字节数校验（0 错配）；CSV 严格匹配 `IR-02` 33 列，0 非有限值；2 套 HDRI 物理隔离就绪。 |
| **5. 工程复现性、测试覆盖与 CLI 规范** | **8.0 / 10** | 良好 | `uv` 锁定依赖且 5/5 单测通过；存在 Python 3.13.9 vs. SRS `NFR-05` (3.11) 轻微漂移、`cli.py` 缺 `--config <yaml>`，且单测尚未覆盖真实资产与 CSV 门禁集成断言。 |
| **6. 开源仓库洁净度（`NFR-07`）** | **10.0 / 10** | 卓越 | `git ls-files` 仅追踪 29 个纯文本/源码/清单/CSV 文件，大体积工具二进制、原始贴图与 `.dds`/`.astc` 100% 被 `.gitignore` 精准拦截。 |
| **加权综合得分** | **8.75 / 10** | **Conditional Pass** | **Phase 1 工程实现质量极高，且已提前用实测数据印证了 `FACET` 核心科学命题；仅需在进入 Phase 2 全量训练前解决 3 套材质的物理通道异常并备案 DDS 加载契约。** |

### 1.3 重大利好发现：Phase 1 实测数据已提前印证论文核心命题！
对 `artifacts/phase1_baselines_summary.csv` 进行跨材质聚合与 Spearman 秩相关审计后，Phase 1 基线已经展现出极具冲击力的物理失真规律：
* **6.00 bpp 下 `low_rough_metal` 出现剧烈“高贴图 PSNR → 崩坏重打光”反差**：
  - `BCn-Mip @ 6.00 bpp` 在 `low_rough_metal` 上的 Albedo PSNR 高达 **`37.54 dB`**（4 组中**最高**），但其 Relit PSNR 暴跌至 **`22.67 dB`**（跌落 **14.87 dB**，4 组中**最差**），`\FLIP` 高达 **`0.1193`**，`SpecRMSE` 达 **`0.0883`**；
  - 反观 `woven_fabric`，Albedo PSNR 仅 `31.33 dB`（低 6.2 dB），Relit PSNR 却达 `28.99 dB`，`\FLIP` 仅 `0.0566`（不到金属组的一半）。
* **贴图域与着色域秩相关脱节**：在 6.00 bpp 下跨 16 套材质计算 $\text{Spearman}(\text{Albedo PSNR}, \text{\FLIP})$：
  - `BCn-Mip`：$\rho = +0.1294$（$p = 0.6329$，完全无显著负相关，甚至轻度正相关倒挂）；
  - `ASTC-Var`：$\rho = -0.4676$（$p = 0.0678$，仍未达 $p < 0.05$ 显著性）。
* **跨分辨率 `BCn-Mip` vs. 同码率 `ASTC-Var` 6.00 bpp 实测对比**：同样 6.00 bpp 下，原生 $1024^2$ 分辨率的 `ASTC 8×8` 在 `\FLIP`（`0.0542` vs. `0.0765`）与 `LPIPS`（`0.0750` vs. `0.3318`）上全面碾压 $512^2$ 上采样的 `BCn-Mip`，但在 24.00 bpp 全分辨率下 `BCn-Mip`（`BC7+BC5+BC4×2`）反超 `ASTC 4×4`（`\FLIP` `0.0182` vs. `0.0209`，`Normal MAE` `0.63°` vs. `0.84°`）。这组结果在图形学上 100% 合理，反向证明了 `Compressonator` 与 `astcenc` 编码参数均未制造“稻草人基线”。

---

## 2. 数据集与物理资产深度审计（`DR-01` / `DR-02` / `DR-04`）

### 2.1 16 套材质全量张量统计与物理异常诊断
全部 16 套 `canonical.npz` 均通过维度 `(1024, 1024, C)`、`float32`、有限性及法线单位长度校验（最大模长误差 `6.0e-08 << 1e-5`）。但逐材质物理统计暴露出 **3 项必须正视的数据异常**：

| ID | 分组 | 法线源 | Roughness `[min, mean, max]` | 重映射 | Metallic `[min, mean, max]` (`std`) | 金属来源 | 法线倾角均值 (P95) | 审查状态 |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- | :---: | :---: |
| `m01_metal_plate` | `low_rough_metal` | GL | `[0.097, 0.229, 0.350]` | **Y** | `[0.000, 0.386, 0.960]` (`0.232`) | PH Metal | `6.5° (25.0°)` | ⚠ 重映射需入 SRS；金属均值偏低 |
| `m02_metal_plate_02` | `low_rough_metal` | GL | `[0.080, 0.238, 0.350]` | **Y** | `[0.353, 0.913, 0.989]` (`0.108`) | PH Metal | `1.6° (4.0°)` | ⚠ 重映射需入 SRS |
| `m03_corrugated_iron` | `low_rough_metal` | DX→GL | `[0.100, 0.224, 0.350]` | **Y** | `[0.000, 0.989, 1.000]` (`0.047`) | PH Metal | `22.1° (33.5°)` | ⚠ 原粗糙度 `[0.65,0.75]` 重映射幅度大 |
| **`m04_corrugated_iron_02`** | `low_rough_metal` | GL | `[0.080, 0.183, 0.330]` | **Y** | **`[0.100, 0.198, 0.200]` (`0.002`)** | PH Metal | `10.0° (34.5°)` | **❌ 非物理半金属（常数 ~0.20）** |
| `m05_brick_floor` | `high_freq_hard` | GL | `[0.075, 0.971, 1.000]` | N | `0.000` (`0.000`) | const 0 | `9.8° (38.2°)` | ✅ 优良 |
| `m06_brick_pavement_02` | `high_freq_hard` | DX→GL | `[0.796, 0.880, 0.961]` | N | `0.000` (`0.000`) | const 0 | `12.1° (37.1°)` | ✅ 优良（有效验证 DX→GL） |
| `m07_japanese_stone_wall` | `high_freq_hard` | GL | `[0.663, 0.790, 0.937]` | N | `0.000` (`0.000`) | const 0 | `24.4° (68.4°)` | ✅ 优良 |
| `m08_coral_stone_wall` | `high_freq_hard` | GL | `[0.667, 0.735, 0.839]` | N | `0.000` (`0.000`) | const 0 | `21.5° (49.3°)` | ✅ 优良 |
| `m09_denim_fabric` | `woven_fabric` | GL | `[0.404, 0.813, 0.980]` | N | `0.000` (`0.000`) | const 0 | `6.2° (12.5°)` | ✅ 优良 |
| **`m10_denim_fabric_03`** | `woven_fabric` | GL | `[0.372, 0.690, 0.988]` | N | **`[0.000, 0.232, 0.681]` (`0.068`)** | PH Metal | `8.8° (15.4°)` | **❌ 织物混入高金属度脏图** |
| `m11_cotton_jersey` | `woven_fabric` | GL | `[0.604, 0.802, 1.000]` | N | `[0.000, 0.000, 0.011]` (`0.000`) | PH Metal | `4.0° (7.8°)` | ✅ 正常（微噪可置 0） |
| `m12_caban` | `woven_fabric` | GL | `[0.448, 0.811, 1.000]` | N | `[0.000, 0.033, 0.350]` (`0.033`) | PH Metal | `3.0° (5.9°)` | ⚠ 织物含 0.35 金属噪点 |
| `m13_metal_grate_rusty` | `sharp_edge_mixed` | GL | `[0.325, 0.724, 1.000]` | N | `[0.000, 0.084, 0.776]` (`0.109`) | PH Metal | `10.5° (51.3°)` | ✅ 有效混合金属–锈蚀 |
| `m14_rusty_metal_04` | `sharp_edge_mixed` | GL | `[0.448, 0.703, 0.918]` | N | `[0.000, 0.212, 0.868]` (`0.223`) | PH Metal | `5.7° (19.3°)` | ✅ 有效混合金属–氧化 |
| **`m15_painted_metal_shutter`** | `sharp_edge_mixed` | GL | `[0.504, 0.633, 0.993]` | N | **`0.000` (`0.000`)** | const 0 | `17.6° (38.5°)` | **❌ 零金属度（缺金属–介质边缘）** |
| **`m16_floor_tiles_02`** | `sharp_edge_mixed` | GL | `[0.000, 0.383, 0.682]` | N | **`0.000` (`0.000`)** | const 0 | `1.3° (5.5°)` | **❌ 纯介质瓷砖（非金属–介质）** |

**根因剖析**：
1. `prepare.py:210-217` 只要上游 Poly Haven 返回了 `Metal` 键就无条件加载，导致 `woven_fabric` 组内的 `m10_denim_fabric_03` 与 `m12_caban` 加载了上游非物理的灰阶金属图（金属度高达 `0.681`/`0.350`，违背织物纯介质物理规律）；
2. `catalog.py` 将 `m15_painted_metal_shutter`（Poly Haven 无 Metal 图）与 `m16_floor_tiles_02`（纯介质瓷砖）选入 `sharp_edge_mixed`，导致该组（SRS `DR-01` 定义为“金属–介质强边缘混合表面”）一半材质 `metal_mae` 恒为 `0.000000`；
3. `low_rough_metal` 全部 4 套材质启用了 `roughness_remap`（如 `m03` 原粗糙度 `[0.646, 0.754]` 仿射压缩至 `[0.12, 0.32]`），且 `m04` 的上游 `Metal` 图几乎恒为非物理值 `0.20`（PBR 物理金属度应接近二值 `0` 或 `1`）。

### 2.2 OpenGL `+Y` 法线规范与 `normal_spheres_grid.png` 视觉复核
* 人工目视审查了 `artifacts/qa/normal_spheres_grid.png`（4×4 顶部单向光法线球）：
  - `m06_brick_pavement_02 (directx->GL)` 的水平砖块上沿受光发亮、下沿凹缝呈阴影，与同组 `m05_brick_floor (opengl->GL)` 完全一致，**实证 `DR-02` DirectX `-Y` → OpenGL `+Y` 自动翻转逻辑正确无误**；
  - 小瑕疵：`m03_corrugated_iron` 为纯垂直波纹（法线主要在 $\pm X$ 方向），顶部单向光 `L=(0, 0.72, 0.694)` 无法在视觉上显性区分其 $Y$ 轴朝向，且 `m11_cotton_jersey` / `m12_caban` 在 256px 缩略球上细节较平，属 QA 可视化小细节（非数据错误）。

---

## 3. 闭式渲染器与三维评估器代码审查（`DR-03` / `FR-07` / `FR-16`）

### 3.1 `py_facet/rendering/ggx.py` 数值精度与 Phase 3 Slang 对齐要点
* **优点**：
  - 全程 `with torch.amp.autocast(..., enabled=False):` 强制锁死 `FP32`，`test_fp32_ggx_extreme_smooth_metal_and_grazing_gradients` 实测 $r=0.01 \to \alpha=0.0016$（$\alpha^2=2.56\times 10^{-6}$）与 $80^\circ$ 掠射角前向/反向零 NaN/Inf；
  - `linear_to_srgb_torch` 在幂分支内对 `x` 做 `min=1e-12` 钳位，防止反向传播在 $x=0$ 处出现 $\infty$ 梯度；
  - 独立返回 `radiance_specular` 与 `radiance_diffuse`，直接干净支撑 `FR-16` 纯镜面 Top-10% 掩码。
* **Phase 3 Slang 逐行对齐锁定点（务必写入 Phase 3 着色器规范）**：
  - `ggx.py:135` 使用 `ndotv = clamp(dot(N, V), min=1e-4, max=1.0)`、`ndotl_safe = clamp(ndotl, min=1e-4)`、`D = alpha2 / (PI * denom_d^2 + 1e-12)`、`Vis = 0.5 / (lambda_v + lambda_l + 1e-7)`、`lit_mask = (ndotl_raw > 0.0)`；
  - 在 `m07_japanese_stone_wall`（P95 法线倾角 `68.4°`）遇 $80^\circ$ 掠射角时，部分陡峭缝隙存在 $N \cdot V < 0$，Slang 着色器必须**一字不差地复刻上述 `clamp` 下界与防零 `eps`（`1e-4`、`1e-12`、`1e-7`、`1e-8`）**，否则会在掠射角像素上突破 `NFR-02` Layer 2 一致性红线。

### 3.2 `py_facet/metrics/evaluator.py` 核查
* **已实测通过项**：
  - `LDR-FLIP` 正确传入 `inputsRGB=True, applyMagma=False, parameters={"ppd": 67.0}`，并基于原始标量误差图精确计算 `P95`；
  - `LPIPS` 锁定 `net="alex", version="0.1"`，输入归一化至 `[-1, 1]`；
  - 实测全量 16 材质 × 8 视角 = **128 视角**的 Top-10% 纯镜面掩码：**0 个视角出现 `thresh == 0`**，最大选中像素比例为 `10.21%`（`m16_floor_tiles_02` view 7），统计行为非常健康。
* **小缺口**：
  - `evaluator.py:157` 建议对 `thresh <= 0.0` 增加防御性断言或日志告警，防止 Phase 2 若出现退化预测图时掩码悄然膨胀；
  - `FR-16` 要求的“贴图 PSNR vs. 重打光 `\FLIP` Spearman 秩相关系数”尚未封装为 `evaluator.py` 的导出函数（建议在 Phase 2 汇总 `metrics_summary.csv` 时补齐）。

---

## 4. 硬件块压缩基线与二进制产物实测审计（`DR-05` / `DR-06`）

### 4.1 192 个 DDS 与 192 个 ASTC 文件头二进制实测结果
对磁盘上全部 384 个压缩文件逐一解析二进制头后，发现 **1 项 Phase 3 必须提前规避的 DDS 混合格式陷阱**：

| 文件组 | 文件数 | 实测魔数 | 实测头部长度 | 实测格式标记 | 载荷字节校验 | Phase 3 `vk_facet` 加载注意事项 |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `albedo_bc7.dds` | 48 | `DDS ` | **148 Bytes（DX10）** | **`DXGI_FORMAT_BC7_UNORM` (`98`)** | 0 错配 | **高危**：文件头写的是 `UNORM (98)` 而非 `UNORM_SRGB (99)`！`vk_facet` 加载时必须显式强制指定 **`VK_FORMAT_BC7_SRGB_BLOCK`**，否则将发生严重伽马错乱！ |
| `normal_bc5.dds` | 48 | `DDS ` | **128 Bytes（Legacy DX9）** | FourCC **`ATI2`**（无 DX10 头） | 0 错配 | **高危**：`block_compress.py` 注释误称为 DX10 DDS，实际无 20B DX10 扩展头！`vk_facet` DDS 解析器必须按 `pf.fourCC == "DX10"` 条件分支处理 148B vs. 128B 偏移，映射到 `VK_FORMAT_BC5_UNORM_BLOCK`。 |
| `rough_bc4.dds` / `metal_bc4.dds` | 96 | `DDS ` | **128 Bytes（Legacy DX9）** | FourCC **`ATI1`**（无 DX10 头） | 0 错配 | 同上，按 128B 头部偏移解析并映射到 `VK_FORMAT_BC4_UNORM_BLOCK`。 |
| `*.astc`（4 档） | 192 | `0x5CA1AB13` | 16 Bytes | `(12,12)/(8,8)/(6,6)/(4,4)` @ `1024²` | 0 错配 | 离线参考完好无损（注：`12×12` 与 `6×6` 因 `ceil(1024/B)` 边缘块取整，实际码率为 `2.7085` 与 `10.7084 bpp`，代码按精确字节核算非常严谨）。 |

### 4.2 112 组 Phase 1 基线汇总统计（16 材质均值，0 处单调性违例）

| 基线方法 | 目标码率 | 实际码率 | Albedo PSNR (dB) ↑ | Normal MAE (°) ↓ | Relit PSNR (dB) ↑ | `LDR-FLIP` ↓ | `LPIPS` ↓ | `SpecRMSE` ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`BCn-Mip`** ($256^2$) | 1.50 bpp | 1.5000 | 30.42 | 5.32 | 24.26 | 0.1249 | 0.5515 | 0.0744 |
| **`BCn-Mip`** ($512^2$) | 6.00 bpp | 6.0000 | 32.98 | 3.70 | 27.04 | 0.0765 | 0.3318 | 0.0527 |
| **`BCn-Mip`** ($1024^2$) | 24.00 bpp | 24.0000 | **47.54** | **0.63** | **42.03** | **0.0182** | **0.0042** | **0.0082** |
| **`ASTC-Var`** ($12\times 12$) | 2.67 bpp | 2.7085 | 33.99 | 3.53 | 28.51 | 0.0735 | 0.1678 | 0.0459 |
| **`ASTC-Var`** ($8\times 8$) | 6.00 bpp | 6.0000 | 37.14 | 2.75 | 31.08 | 0.0542 | 0.0750 | 0.0331 |
| **`ASTC-Var`** ($6\times 6$) | 10.67 bpp | 10.7084 | 40.76 | 2.05 | 33.98 | 0.0398 | 0.0323 | 0.0230 |
| **`ASTC-Var`** ($4\times 4$) | 24.00 bpp | 24.0000 | 47.48 | 0.84 | 41.06 | 0.0209 | 0.0058 | 0.0093 |

*注：`BCn-Mip` Python 侧采用 `F.interpolate(..., align_corners=False)`（边界 Clamp-to-Edge），Phase 3 Vulkan 采样器请同步锁定 `VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE` 以保持边界纹素 100% 等价。*

---

## 5. 工具链、CLI、测试覆盖与仓库洁净度审查

1. **Python 版本文档轻微漂移（`NFR-05` vs. `pyproject.toml`）**：`SRS.md` `NFR-05` 仍写 `Python 3.11 + CUDA 12`，而 `pyproject.toml` 实际锁定 `requires-python = ">=3.12,<3.14"`（实测 `.venv` 为 **Python 3.13.9 + PyTorch CUDA 12.8**）且运行顺畅。建议反向同步更新 `SRS.md` 中的 Python 版本说明，保持文档与实装一致。
2. **CLI 契约（`IR-03` vs. `cli.py`）**：`cli.py` 目前提供 `setup-tools`、`prepare`、`baselines`、`eval --phase1`，运行干净且默认 `seed=42`；进入 Phase 2 时按 `IR-03` 补齐 `train`/`export`/`plot` 及 `--config <yaml>` 参数即可。
3. **测试覆盖与警告**：`tests/test_phase1.py` 的 5 条核心数学单测全部秒过（3.94 s），但缺失对真实资产清单完整性、112 行 CSV 非空/单调性及 DDS/ASTC 落盘的 Phase 1 门禁集成测试；`lpips` 触发 2 条 `torchvision` 废弃参数警告（上游库行为，非本项目 Bug）。
4. **Git 仓库洁净度**：`git ls-files` 仅含 29 个受控文件，无任何 `.dds` / `.astc` / `.png` / `.npz` / `.exe` 污染，完全符合 `NFR-07` 与开源作品集标准。

---

## 6. 缺陷分级汇总表（Issue Register）

| 编号 | 级别 | 位置 | 问题描述 | 影响范围 |
| :---: | :---: | :--- | :--- | :--- |
| **`PH1-01`** | **P1-High** | `py_facet/data/catalog.py`, `prepare.py:210` | **3 处数据集物理通道异常**：`m10_denim_fabric_03`（织物）金属度高达 `0.681`；`m04_corrugated_iron_02`（低粗糙度金属）金属度几乎恒为非物理 `0.20`；`m15`/`m16`（金属–介质混合组）金属度全零。 | 直接影响论文 Table II 分组说服力与审稿人物理质疑 |
| **`PH1-02`** | **P1-High** | `py_facet/baselines/block_compress.py:155-166` | **DDS 混合头部格式陷阱**：`albedo_bc7.dds` 为 148B DX10 `BC7_UNORM (98)`（非 `SRGB 99`），而 `BC5`/`BC4` 为 128B Legacy DX9（`ATI2`/`ATI1`），与源码注释“DX10 DDS”不符。 | Phase 3 `vk_facet` 若按单一 148B DX10 或信任头内 DXGI 格式加载将直接花屏/伽马错乱 |
| **`PH1-03`** | **P1-Med** | `catalog.py`, `docs/SRS.md` (`DR-01/02`) | `low_rough_metal` 全部 4 套材质启用了 `roughness_remap` 仿射拉伸（将原粗糙度 `0.28–0.94` 压至 `0.08–0.35`），但未在 `SRS.md` 显式说明该校准协议。 | 若论文未透明交代，可能被质疑暗改开源数据集 |
| **`PH1-04`** | **P2-Low** | `pyproject.toml:6`, `docs/SRS.md` (`NFR-05`) | Python 实装为 `3.13.9 + CUDA 12.8`，与 `SRS.md` 写明的 `3.11 + CUDA 12` 存在文档漂移。 | 复现文档一致性 |
| **`PH1-05`** | **P2-Low** | `py_facet/metrics/evaluator.py`, `tests/test_phase1.py` | 缺少 Top-10% 掩码 `thresh == 0` 防御检查、`FR-16` Spearman 秩相关辅助函数及 Phase 1 产物集成门禁测试。 | Phase 2 鲁棒性与自动化回归 |

---

## 7. 定向修复方案与进入 Phase 2 前行动清单

为避免在 Phase 2 跑完 260 次全量训练后再被迫换材质重跑，强烈建议**现在（耗时 < 15 分钟）完成以下 3 项轻量收口**：

1. **修复 `PH1-01`（数据物理纯度收口 — 建议立刻执行）**：
   - **`woven_fabric` 组**：在 `prepare.py` 中对 `woven_fabric`（及 `high_freq_hard`）纯介质类别强制忽略上游非物理 `Metal` 脏图（锁死 `metallic = 0.0`），彻底消除 `m10_denim_fabric_03` 的 `0.681` 金属度污染；
   - **`sharp_edge_mixed` 组**：二选一——**选项 A（最严谨）**：将 `m15`/`m16` 替换为 2 套 Poly Haven 真正带 `Metal` 掩码的金属–介质混合材质（如锈蚀涂漆/剥落金属），或为 `m04` 替换为真正高金属度（$m \approx 1.0$）金属材质，重跑这 3–4 套材质的 `prepare` + `baselines` + `eval`（仅需 2 分钟）；**选项 B（零重跑）**：若保留 `m15`/`m16`，则将 `SRS.md` `DR-01` 第 4 组定义实事求是地微调为“强边缘混合表面（金属–锈蚀剥落与釉面–接缝阶跃）”，且仅清理 `m10` 织物金属度。
2. **备案 `PH1-02` & `PH1-03`（零重跑文档/注释对齐）**：
   - 在 `block_compress.py` 注释与 Phase 3 `vk_facet` 接口说明中明确标注：DDS 加载器需同时支持 `148B DX10` 与 `128B ATI1/ATI2`，且对 `albedo_bc7.dds` 强制绑定 `VK_FORMAT_BC7_SRGB_BLOCK`、采样器用 `CLAMP_TO_EDGE`；
   - 在 `SRS.md` `DR-01`/`DR-02` 中补注 `low_rough_metal` 组的“保留真实微划痕纹理的仿射粗糙度压测校准（`affine_p01_p99`）”，并在 `NFR-05` 同步更新为 `Python 3.13 + CUDA 12.8`。
3. **顺手补齐 `PH1-05`**：在 `evaluator.py` 补上 `thresh > 0` 防御与 `compute_spearman_psnr_flip()`，为 Phase 2/4 铺平道路。

---

## 8. Phase 1 Gate 最终验收核对表

| 需求 ID | 验收项 | 实测结果 | 判定 |
| :---: | :--- | :--- | :---: |
| **`DR-01`** | 16 套 4×4 分层 CC0 材质与 `manifest.json` SHA256 | 16 套 4×4 齐全、SHA256 完整，但 `m04`/`m10`/`m15`/`m16` 存在金属度分层瑕疵 | **⚠ 需按 `PH1-01` 收口** |
| **`DR-02`** | $1024^2$ 7 通道、OpenGL `+Y` 自动翻转与法线球抽检 | 0 NaN/Inf，模长误差 $\le 6\times 10^{-8}$，`m06` 目视确认翻转正确；`roughness_remap` 需入 SRS | **✅ 技术通过（补文档）** |
| **`DR-03`** | 正交 1:1 平面与 8 视角解析光源配置 | `lights_quant.json` 完整覆盖 $15^\circ\text{–}80^\circ$，Reinhard + `FP32` GGX 闭式就绪 | **✅ 通过** |
| **`DR-04`** | 2 套展示轨 HDRI 物理隔离 | `hdri_outdoor.hdr`、`hdri_indoor.hdr` 落盘且未混入定量 CSV | **✅ 通过** |
| **`DR-05`** | `BCn-Mip` 48 组硬件纹理与 Lanczos-3 无损下采样 | 192 个 `.dds` 零载荷错配、0 RD 单调性违例；已标出 128B/148B 与 `BC7_SRGB` 加载注意事项 | **✅ 通过（带 Phase 3 警示）** |
| **`DR-06`** | `ASTC-Var` 64 组离线参考与反稻草人参数 | 192 个 `.astc` 零字节错配，`-cs`/`-cl -normal -dsw raz1`/`-cw 1 1 0 0` 全部准确执行 | **✅ 通过** |
| **`FR-07`** | `FP32` 可微闭式 Cook-Torrance GGX 渲染器 | 强制关闭外层 AMP，极限光滑金属与掠射角前/反向零 NaN | **✅ 通过** |
| **`FR-16` / `IR-02`** | 112 行 Phase 1 三维指标汇总表 | 严格 33 列、0 非有限值、128 视角 Top-10% 掩码零退化、已复现 PSNR–`\FLIP` 脱节 | **✅ 通过** |
| **`NFR-07`** | 仓库洁净度与 `.gitignore` | 仅追踪 29 个纯文本/源码文件，零大文件污染 | **✅ 通过** |
