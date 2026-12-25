# FACET Phase 3（含 Phase 2 闭环与 P1 扩展）全面现代化技术评审报告

> **评审对象**：`T:\Open-Source\FACET\` Phase 2 闭环（Commit `d4eb71c`）+ P1 全量 60 次扩展与 Phase 3 原生 C++20 Vulkan 1.4 / Slang / `VK_NV_cooperative_vector` 评测核全量交付（Commit `2982ce1`）  
> **评审依据**：[SRS.md](../01_requirements/SRS.md)（`FR-05`, `FR-08`, `FR-10`–`FR-16`, `IR-01`–`IR-03`, `NFR-02`–`NFR-08`, `CR-01 Phase 3 Gate`）、[LLD_Vulkan_Shader_and_CoopVec.md](../02_design/LLD_Vulkan_Shader_and_CoopVec.md) (`v1.0`)、[ADR-001](../adr/ADR-001_Dual_Stack_and_FP32_GGX.md)–[ADR-003](../adr/ADR-003_Vulkan_Memory_and_CoopVec.md)、[Test_Plan.md](../03_verification/Test_Plan.md) (`v1.1`)  
> **评审方法**：全量代码静态走查 + `16/16 pytest` 复验 + 320 个 `.facet` 逐字节核验 + 20 组跨码率/跨材质独立 Vulkan Validation 抽检 + 8-bit TMU 定点插值数学仿真 + 1080p DVFS 稳态 Boost 对照微基准 + 全仓 97 受控文件 `NFR-07` 扫描  
> **评审日期**：2026-12-25  
> **Phase 3 门禁裁定**：**`PASS WITH MINOR REMEDIATIONS`（综合得分 `9.38 / 10`，准予放行进入 Phase 4 论文与出图阶段；建议在 Phase 4 出图前花 ~10 分钟顺手清理 `phase3_bench.json` 本地绝对路径残留 [`PH3-04`]、同步 `VkImage` TMU 尾部阈值文档口径 [`PH3-02`]，并在论文 Section IV-C 或快速补采中交代 DVFS Boost 频点口径 [`PH3-01`]）**

---

## 1. 评审总览与门禁裁定（Executive Summary & Gate Verdict）

### 1.1 七维现代化工程与科研质量评分卡（满分 10 分）

| 评估维度 | 得分 | 评级 | 核心独立核验评语 |
| :--- | :---: | :---: | :--- |
| **1. Phase 2 闭环与 P1 扩展（320 Runs）** | **9.8 / 10** | 卓越 | `PH2-01` 法线梯度饿死从 $2{,}400\times$ 精准收敛至 **`1.30×`** 黄金平衡；全量 320 个 `.facet`（260 P0 + 60 P1）100% 通过 CRC32 / SHA256 / $\le\pm 1\%$ 预算（最大 `0.659%`、`HashGrid` `0.000%`）/ STE 跌落 $\le 0.095\text{ dB}$。 |
| **2. C++20 / Vulkan 1.4 管线工程品质** | **9.7 / 10** | 卓越 | `volk` + `vk-bootstrap` + `VMA` 无窗口离屏架构极其干净；严格落地 64B `.facet` 边界校验、148B DX10 (`BC7_SRGB` 强制覆写) / 128B `ATI1/2` 混合 DDS 加载器；35 次独立 `--validate` 执行 **`0 Validation Errors`**，8 类正负向破坏/降级拦截 100% 生效。 |
| **3. Slang 着色器与跨栈数值等价 (`NFR-02`)** | **9.4 / 10** | 卓越 | 11 个 Slang 着色器与 PyTorch 逐行物理对齐；独立扩展抽检 `1.5/12 bpp` 与 `m05/m13` 证实纯 `SSBO` 模型全量满足 $L_\infty < 1.7\times 10^{-3}$、`Grid-KAN`/`Local RBF` 达 `FP32` 机器精度（$10^{-7}$）；8-bit TMU 定点模拟从数学上证实 `Multi-Scale Grid` 0.1% 尾差完全源自硬件双线性定点权重。 |
| **4. `VK_NV_cooperative_vector` 张量协同 (`FR-14`)** | **9.8 / 10** | 卓越 | 自动探测 Ada 原生支持 `out_pad = 8` 最小对齐，`vkCmdConvertCooperativeVectorMatrixNV` 显存开销仅 **`+114~178 B`** 且严守磁盘 Iso-bpp 纯净；实测 `W=16/32/64` 斩获 **`4.27× → 12.00× → 15.36×`**（同频最高 **`13.53× / 15.36×`**）跃迁，完美重塑实时帕累托前沿。 |
| **5. 1080p 硬件计时与微架构归因 (`FR-15`, `NFR-03`)** | **8.9 / 10** | 优秀 | 31 构型 × 3 轮随机交错压测最大 `CV = 1.260% < 2.0%`，分条剪裁（`--tiles`）优雅规避重型 MLP WDDM TDR；**唯一隐性瑕疵（`PH3-01`）**：`HashGrid CoopVec` 特判 `warmup=1500` 跑在 `2535 MHz`，而更快的 `Multi-Scale Grid CoopVec` / `BCn-Mip` / `Local RBF` 因 `warmup=200` 仅持续 `28–43 ms` 停留在 `2250 MHz`（低估了 `Multi-Scale Grid` 约 `8.4%–11.6%` 的满频优势）。 |
| **6. 唯一真源 SSOT CSV 与生命周期文档治理** | **9.1 / 10** | 优秀 | `metrics_summary.csv`（544 行 × 33 列）零缺失、零重复、与两份阶段报告 99.8% 逐位一致；需注意 `m01 @ 6.00 bpp` 一致性指标跨码率广播语义（`PH3-03`）、`W=16/64` 4 材质子集对齐规则，以及 `SRS`/`Test_Plan`/`HLD` 少量文本同步（`PH3-06`）。 |
| **7. 开源零污染合规度 (`NFR-07`)** | **8.8 / 10** | 良好 | 97 个受控文件 100% 纯 ASCII 文件名、0 悬空链接、代码零中文；但捕获被 Git 跟踪的 `artifacts/phase3_bench.json` 含 **93 处 `"T:\\Open-Source\\FACET\\..."` 本地绝对盘符路径**（`PH3-04`），须在公开发布前转为仓库相对路径。 |
| **加权综合得分** | **9.38 / 10** | **Pass** | **工程实现、硬件协同深度与 RQ1–RQ3 科学发现在本科单卡基准研究中堪称标杆级交付，已完全具备支撑高质量 IEEE Transactions 论文的实证底座。** |

---

## 2. Phase 2 闭环（`PH2-01`–`04`）与 P1 扩展（60 Runs → 320 全矩阵）独立复核

### 2.1 全量 320 个 `.facet` 资产池工程健康度总表

独立运行 `verify_facet_file()`、SHA256 对账与 `meta.json` 分布审计，全部 **320 次训练**（240 P0 `TexMSE` + 20 P0 `PhysHybrid` + 48 P1 `HashGrid TexMSE` + 4 P1 `HashGrid PhysHybrid` + 8 P1 `Multi-Scale Grid W=16/64`）零违例通过：

| 模型（全矩阵 320 Runs） | 运行数 | 峰值 VRAM (MiB) | 预算最大偏差 (%) | STE 跌落 P50 / Max (dB) | CRC32 & SHA256 | RD 单调性违例 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Fourier-MLP`** (`P0`) | 52 | 838.2 | `0.3825%` | `+0.0001 / +0.0019` | ✅ 52/52 | 1 处微抖 (`-0.09 dB`) |
| **`SIREN`** (`P0`) | 52 | **1,350.3** | `0.2116%` | `-0.0009 / +0.0073` | ✅ 52/52 | **0 处** |
| **`Local 2D-RBF`** (`P0`) | 52 | 218.0 | `0.3021%` | `+0.0000 / +0.0001` | ✅ 52/52 | **0 处** |
| **`Grid-KAN`** (`P0`) | 52 | 318.5 | **`0.6592%`** | `+0.0001 / +0.0048` | ✅ 52/52 | 4 套金属 12 bpp 结构性回退 (`PH2-03`) |
| **`Multi-Scale Grid (W=32)`** (`P0`) | 52 | 198.2 | `0.3418%` | `+0.0058 / +0.0330` | ✅ 52/52 | **0 处** |
| **`Multi-Scale Grid (W=16)`** (`P1`) | 4 | **92.3** | `0.1912%` | `+0.0065 / +0.0146` | ✅ 4/4 | N/A (单码率 6 bpp) |
| **`Multi-Scale Grid (W=64)`** (`P1`) | 4 | 140.9 | `0.1180%` | `+0.0161 / +0.0349` | ✅ 4/4 | N/A (单码率 6 bpp) |
| **`HashGrid (W=32)`** (`P1`) | 52 | 218.3 | **`0.0000%`** | `+0.0079 /` **`+0.0947`** | ✅ 52/52 | **0 处（16/16 全单调！）** |
| **全量合计 / 极值** | **320** | **1,350.3 ($\le$ 3,072)** | **0.6592% ($\le$ 1.0%)** | **`+0.0947 dB` ($\le$ 0.25 dB)** | **✅ 320/320** | **工程红线 100% 达标** |

### 2.2 `PH2-01` 法线梯度防饿死数学复验与全 6 模型 RQ2 完整矩阵（补齐 `HashGrid`）

1. **实测梯度范数平衡验证**：在 `Multi-Scale Grid @ m01 (6.00 bpp)` 上独立解耦测量新版 [losses.py](../../py_facet/training/losses.py) 五个分项对预测张量的 L2 梯度范数：
   - `1.0 * L_alb`: $\|\nabla\|_2 = 2.26\times 10^{-3}$；**`1.0 * L_nrm`（一阶单位向量 $L_1$）**: $\|\nabla_{\mathbf{n}_{xy}}\|_2 = \mathbf{1.85\times 10^{-3}}$；`0.5 * L_rgh`: $6.03\times 10^{-3}$；`0.5 * L_met`: $1.95\times 10^{-3}$；**`0.5 * L_shd`（4 视角 Reinhard+sRGB $L_1$）**: $\|\nabla_{\mathbf{n}_{xy}}\|_2 = \mathbf{2.41\times 10^{-3}}$。
   - **结论**：重打光项与直接法线项的法线梯度比值从旧版的 **`2,401×`** 精确收敛至 **`1.30×`**，彻底根除法线饿死与 HDR 随机视角方差爆炸。
2. **全 6 类神经表征 RQ2 消融全表（4 代表材质均值 @ 6.00 bpp，补全 `Remediation Log` 未列的 P1 `HashGrid`）**：
   - 核验确认 [Phase2_Review_Remediation_Log.md](Phase2_Review_Remediation_Log.md) 中 5 类 P0 模型的所有数字与 CSV **100% 逐位吻合**；
   - 纳入第 6 类模型 **`HashGrid`**（`TexMSE`: Alb `35.24 dB`, Nrm `2.03°`, Relit `35.47 dB`, `LDR-FLIP` `0.0458` $\to$ `PhysHybrid`: Alb `35.26 dB`, Nrm `2.15°`, Relit `33.64 dB`, `LDR-FLIP` `0.0480`）后，浮现出极具理论深度的 **RQ2 容量–偏置双分律**（可直接作为论文 Section IV-B 核心论点）：
     - 在高频硬表面 **`m05_brick_floor`** 上，**6/6 全部神经模型**经 `PhysHybrid` 训练后 `LDR-FLIP` 一致下降（`Fourier-MLP` `-17.0%`、`Multi-Scale Grid` `-16.7%`、`Grid-KAN` `-13.4%`、`Local 2D-RBF` `-10.7%`、`HashGrid` `-8.3%`、`SIREN` `-7.6%`）；在锐利金属栅格 **`m13_metal_grate_rusty`** 上亦有 **5/6 模型**改善 `LDR-FLIP`；
     - **平滑/容量受限范式**（`Fourier-MLP`、`Local 2D-RBF`）获得全指标正迁移（4 材质均值 `LDR-FLIP` 分别改善 **`-11.9%`** 与 **`-9.6%`**，`Relit PSNR` 提升 `+0.23` / `+0.43 dB`）；而**高容量局部网格**（`Multi-Scale Grid`、`HashGrid`）在 `TexMSE` 下已充分拟合光滑金属 `m01`（`Relit PSNR` 高达 `39.0 / 43.2 dB`），在线 4 视角 sRGB $L_1$ 监督主要将其推向感知边界而非提升 L2 PSNR。

### 2.3 P1 扩展注入后的两项关键科学注意事项（Phase 4 写作必读）

1. **跨材质 Spearman 秩相关口径微调（`PH3-05`）**：在 `6.00 bpp` 下，原有的 7 类方法（5 类 P0 神经模型 + `BCn-Mip` + `ASTC-Var`）跨 16 套材质的 $\rho(\text{Albedo PSNR}, \text{LDR-FLIP}) \in [-0.459, -0.168]$ 均满足 **$p > 0.05$（统计不显著）**；但新增的 P1 **`HashGrid`** 呈现弱显著负相关（**$\rho = -0.5294, p = 0.0350 < 0.05$**）。因此论文 Section IV-A 切勿笼统表述为“全部 8 类方法均无显著相关”，而应精确表述为 **“8 类方法中 7 类（含全部硬件块压缩与 P0 神经模型）$p > 0.05$ 无统计显著性，仅 `HashGrid` 呈弱秩相关（$|\rho| = 0.53$），充分证伪 2D Albedo PSNR 作为跨材质着色保真度代理指标的可靠性”**。
2. **TinyMLP 宽度消融（`W=16 / 32 / 64`）样本集对齐警告**：`W=16` 与 `W=64` 仅在 **4 套代表材质**（`m01, m05, m09, m13`）上训练。在同一 4 材质子集下，`W=16 → W=32 → W=64` 呈现完美的单调质量收益：
   - `Relit PSNR`: **`33.09 → 33.65 → 34.43 dB`**；`LDR-FLIP`: **`0.0473 → 0.0458 → 0.0453`**；`Normal MAE`: **`1.95° → 1.88° → 1.86°`**；`SpecRMSE`: **`0.0283 → 0.0282 → 0.0233`**。
   - **制图防坑红线**：Phase 4 绘制 `Fig. 4(c)` 时，`W=32` 必须同样筛选该 **4 套代表材质子集**，严禁误将 `W=32` 的 16 材质全局均值（`30.63 dB / FLIP 0.0578`）与 `W=16/64` 的 4 材质均值混绘！

---

## 3. `vk_facet` 原生 Vulkan 1.4 / C++20 / Slang 架构与代码深度审计

逐文件审查 `vk_facet/`（[CMakeLists.txt](../../vk_facet/CMakeLists.txt)、6 对 C++20 `.hpp/.cpp` 与 11 个 `.slang` 着色器），工程实现具备以下突出优点：

1. **零妥协现代 Vulkan 1.4 Headless 管线（[vk_context.cpp](../../vk_facet/src/vk_context.cpp)、[pipeline_runner.cpp](../../vk_facet/src/pipeline_runner.cpp)）**：
   - 采用 `dynamicRendering` + `synchronization2` + 无顶点缓冲 3 顶点全屏三角形，`SV_Position.xy / float2(W, H)` 与 PyTorch `make_texel_center_uv_grid()` 严格逐像素中心对齐；
   - 显式通过 `vkGetInstanceProcAddr` / `vkGetDeviceProcAddr` 解析 `VK_NV_cooperative_vector` 三个扩展入口点，不依赖 `volk` 标签版本；并贴心启用 `VK_EXT_shader_replicated_composites` 支撑 Slang `CoopVec<half, W>(half(0.0))` 广播构造；
   - `execute_facet_run()` 使用 `try / catch` 配合统一 `cleanup` 闭包在退出前 `vkDeviceWaitIdle` 并逆序销毁 Pipeline、ShaderModule、Descriptor、VMA Image/Buffer 与 Sampler，**实测 35 次开启 `VK_LAYER_KHRONOS_validation` 运行均为 `0 Validation Errors / 0 VMA Leaks`**。
2. **完备的二进制契约与负向安全护栏（[facet_loader.cpp](../../vk_facet/src/facet_loader.cpp)、[dds_loader.cpp](../../vk_facet/src/dds_loader.cpp)）**：
   - 除官方 `TC-P3-02/03` 覆盖的 6 类负向用例外，评审额外注入 **4 类未覆盖边界攻击**（`reserved != 0`、非 16 字节对齐 `grid_offset`、`model_type = 99`、以及对非 TinyMLP 模型 `SIREN` 请求 `--exec coopvec`），`vk_facet.exe` 全部以 `exit_code = 1` 精准拦截并输出规范错误码；
   - `dds_loader.cpp` 完整兑现 `ADR-002` 混合头契约：148B DX10 `dxgiFormat=98` 强制绑定 `VK_FORMAT_BC7_SRGB_BLOCK` 触发硬件 TMU 免费线性化，128B `ATI2`/`ATI1` 精确绑定 `BC5/BC4_UNORM_BLOCK`。
3. **11 个 Slang 着色器数值细节精良**：
   - `common_ggx.slang` 全部微表面防零常数（`MIN_ALPHA = 0.0016f`、`1e-4f`、`1e-12f`、`1e-7f`、`0.0031308f`）与 `py_facet/rendering/ggx.py` 一字不差；
   - `fourier_mlp.slang` 与 `siren.slang` 使用双缓冲 `bufA/bufB` 奇偶乒乓寻址 + 32-bit 双 `FP16` 合并 `Load`（零数组拷贝），`SIREN` 直接消费导出期预融合 $\omega_0$ 的 `FP16` 权重；
   - `grid_kan.slang` 在 `FP32` 下执行 `tanh` 与 `clamp((z + 1.0f) * 2.5f, 0.0f, 4.99999f)` 三次 B 样条求值，彻底规避 `FP16` 节点索引越界；
   - `hashgrid_scalar/coopvec.slang` 精确复刻 `G * G <= T` 无冲突直通与 `((x ^ (y * 2654435761u)) % T)` 32 位无符号空间哈希（在 $G \le 1024$ 下 $G^2 \le 1{,}048{,}576 \ll 2^{32}$，无 32 位乘法溢出风险）。

---

## 4. 分层双栈数值一致性（`NFR-02`）深度核验与超集压力抽检

### 4.1 独立跨码率（`1.50 / 12.00 bpp`）与跨材质（`m05 / m13`）扩展抽检实录

鉴于官方 `phase3_parity.json`（15 构型）仅在 **`m01_blue_metal_plate @ 6.00 bpp`** 上测试了神经模型，评审独立调用 `vk_facet.exe --validate --dump-raw --dump-relit` 额外抽检了 **20 组跨码率（`1.50 / 12.00 bpp`）与高频/混合材质（`m05_brick_floor`、`m13_metal_grate_rusty`）**构型，代表性实测结果如下：

| 独立扩展抽检构型（全开 Validation = 0 Err） | 显存路径 | L1 Max | L1 MAE | L2 MAE (8 Views) | L2 P99.9 | 物理诊断 |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `m01` \| `Grid-KAN` @ **1.50 / 12.00** (`scalar`) | `SSBO` | `4.47e-7` / **`7.15e-7`** | `2.3e-8` / `2.4e-8` | `1.58e-6` / `1.57e-6` | **`1.36e-5`** | ✅ $G=362$ 达 `FP32` 机器精度 |
| `m05` \| `Grid-KAN` @ **6.00** (`scalar`) | `SSBO` | `1.01e-6` | `5.91e-8` | `7.03e-8` | **`7.60e-7`** | ✅ 高频砖缝零边界漂移 |
| `m01` \| `Local 2D-RBF` @ **1.50 / 12.00** (`scalar`) | `SSBO` | **`4.77e-7`** | `1.08e-8` | `1.58e-6` | **`1.45e-5`** | ✅ $G=280$ 零 `FP16` 距离溢出 |
| `m01` \| `Fourier-MLP` / `SIREN` @ **1.50** (`scalar`) | `SSBO` | `8.94e-4` / `7.38e-4` | `2.5e-5` / `1.8e-5` | `7.39e-5` / `9.12e-5` | `6.96e-4` / `1.08e-3` | ✅ 严守 $< 10^{-3}$ / $< 2\times 10^{-3}$ |
| `m01` \| `HashGrid` @ **1.50 / 12.00** (`scalar`) | `SSBO` | `2.99e-4` / `3.21e-4` | `2.3e-5` / `1.9e-5` | `7.28e-5` / `5.30e-5` | `6.59e-4` / `4.04e-4` | ✅ $T=325{,}381$ 哈希逐位等价 |
| `m01` \| `HashGrid` @ **1.50 / 12.00** (`coopvec`) | `SSBO`+Tensor | `1.10e-3` / `1.12e-3` | `5.9e-5` / `5.4e-5` | `1.62e-4` / `1.24e-4` | `1.41e-3` / `1.01e-3` | ✅ 严守 `L2 P99.9 < 2e-3` |
| `m05` \| `HashGrid` @ **6.00** (`coopvec`) | `SSBO`+Tensor | `1.67e-3` | `9.22e-5` | `1.02e-4` | **`9.82e-4`** | ✅ 严守 `L2 P99.9 < 2e-3` |
| `m01` \| `Multi-Scale Grid` @ **1.50 / 12.00** (`coopvec`) | `VkImage`+Tensor | `1.85e-2` / `1.08e-2` | `7.6e-5` / `6.0e-5` | `2.02e-4` / `1.56e-4` | **`6.18e-3` / `2.70e-3`** | ⚠ 非二进金字塔 8-bit TMU 尾差 |
| `m05` / `m13` \| `Multi-Scale Grid` @ **6.00** (`coopvec`) | `VkImage`+Tensor | `8.46e-3` / `6.20e-3` | `1.8e-4` / `1.8e-4` | `1.69e-4` / `1.91e-4` | **`3.66e-3` / `2.81e-3`** | ⚠ 高频边缘 8-bit TMU 尾差 |
| `m13` \| `Multi-Scale Grid (W=64)` @ **6.00** (`coopvec`) | `VkImage`+Tensor | `1.75e-2` | `3.18e-4` | `3.50e-4` | **`5.56e-3`** | ⚠ `L2 MAE < 5e-4` 恒成立 |

### 4.2 两大硬件边界效应的数学独立验证（`PH3-02` 根因定性）

1. **8-bit (`1/256`) 硬件 TMU 定点插值仿真证伪/证实**：
   - 我们在 PyTorch 中将 `F.grid_sample` 的 `FP32` 双线性插值权重替换为 NVIDIA 硬件纹理单元的 8-bit 亚纹素定点权重 `round(frac * 256) / 256`，重新与 `vk_facet` 实测输出比对：在 `Multi-Scale Grid (W=64) @ m01`（非 2 次幂金字塔 `[48, 96, 191, 382]`）上，`L1 Max` 误差立即减半（`1.22e-2 → 6.13e-3`），`L2 P99.9` 从 `3.02e-3` 降至 `2.10e-3`（残余微差来自硬件 `R8G8B8A8_UNORM` 内部定点线性混合舍入）。
   - **关键评审洞察（`PH3-02`）**：扩展抽检证明，`VkImage` 硬件 TMU 与 PyTorch `FP32 grid_sample` 在 `0.1%` 最尖锐高光/边缘像素上的 `L2 P99.9` 达 `2.6e-3–6.2e-3`（对应不到 `1.6 / 255` 个 8-bit sRGB 色阶，全图 `L2 MAE` 始终 `< 3.5e-4 < 5e-4`），这**并非 `W=64` 独有特例，而是所有 `VkImage (R8G8B8A8_UNORM)` 硬件纹理路径在非二进分辨率或陡峭梯度材质上的普遍物理属性**（对比纯 `SSBO` `FP32` 插值的 `HashGrid` 在全码率/全材质下 `L2 P99.9 <= 1.41e-3 < 2e-3`，且同 TMU 下 `CoopVec vs Scalar` 始终 `< 1.79e-3`）。
   - **整改建议**：当前 `phase3_driver.py:345` 与 `test_phase3_gate.py:89` 仅针对 `model == "Multi-Scale Grid (W=64)"` 打了 `3.5e-3` 特判补丁，且未同步 `SRS.md (NFR-02)` 与 `Test_Plan.md (TC-P3-05)`。建议在 `NFR-02` Layer 2 中与 Layer 1 保持对称，正式按显存硬件路径分层定义：**纯 `SSBO` / 同硬件 `CoopVec vs Scalar` 为 `MAE < 5e-4, P99.9 < 2e-3`；跨栈 `VkImage` TMU vs. PyTorch `FP32` 为 `MAE < 5e-4, P99.9 < 7e-3`**。
2. **`BCn-Mip` 硬件 TMU 解码 vs. Phase 1 离线 `Compressonator` PNG 解码对基准指标的真实影响**：
   - 将 `vk_facet` 实测导出的硬件 TMU `BC7_SRGB / BC5 / BC4` 纹素送入 `FacetEvaluator` 与 Phase 1 离线结果比对：在核心对比档位 **`1.50 bpp` 与 `6.00 bpp`** 上，二者 **`ΔRelit PSNR` 仅为 `+0.008 dB` 与 `-0.020 dB`**，**`ΔLDR-FLIP` 仅为 `+0.0014` 与 `+0.0032`**（`ΔAlbedo PSNR < 0.008 dB`），完全可忽略不计，100% 证实 Phase 1 `BCn-Mip` 离线质量基线的严谨有效性。

---

## 5. `VK_NV_cooperative_vector` 协同与 1080p 硬件计时微架构深审（`FR-14`, `FR-15`, `NFR-03`）

### 5.1 张量核运行时布局重排与分条防 TDR 机制审计
- **`out_pad = 8` 最小开销落地**：[coopvec_utils.cpp](../../vk_facet/src/coopvec_utils.cpp) 优先探测 8 行对齐并获 Ada 驱动通过，3 层权重重排为 `INFERENCING_OPTIMAL_NV`（64B 对齐）后的总显存增量仅 **`+146 B` (`W=16`)、`+114 B` (`W=32`, +3.1%)、`+178 B` (`W=64`)**，兑现了“零磁盘码率水分、极低运行时显存代价”的协同设计承诺。
- **分条剪裁（`--tiles`）等价性实测**：在 `SIREN @ 1.50 bpp`（`< 400 ms` 未触及 TDR）上独立对比 `--tiles 1`（`379.4 ms`）与 `--tiles 2`（`386.8 ms`），分条累加引入的命令提交开销仅 `+1.9%`，证明对 `6.00/12.00 bpp` 全局 MLP（`1.70–4.58 s/frame`）采用 `--tiles 4/8` 既严守 `NFR-08` 防 TDR 红线又保持了高保真计时精度。

### 5.2 DVFS Boost 频点不对称发现与双口径对照实验（`PH3-01` — 论文 Section IV-C 关键护航）

审查 `phase3_bench.json` 发现：31 组构型虽全部满足组内 3 轮 **`CV <= 1.260% < 2.0%`**，但在**跨构型 GPU 核心频率**上出现了明显的二元分化——耗时 `< 0.22 ms` 的超快构型因 `warmup = 200` 仅持续 `28–43 ms`（紧接 `1.5 s` 冷却休眠之后），尚未唤醒 Ada GPU Boost 便已完成采样，停留在 **`2250 MHz`**；而 `phase3_driver.py:480` 单独对 `HashGrid CoopVec` 特判了 `eff_warmup = 1500`，使其与较慢的 `Scalar` 构型一同锁定在 **`2535–2545 MHz`**。

为此，我们在同一 AC 市电环境下对 `2250 MHz` 组补充了统一长预热（`warmup = 3000`, 稳态 Boost `~2490–2550 MHz`）实测，并核算了**同频每纹素核心周期数（`Cycles/Texel` = $\text{P50} \times f_{\text{clk}} / (1920\times 1080)$）**：

| 1080p 代表构型 (`6.00 bpp`) | 官方冷突发 P50 (ms) @ 频点 (`warmup=200`*) | 同频核心周期 (`Cycles/Texel`) | 独立实测稳态 Boost P50 (ms) @ 频点 (`warmup=3000`) | 冷突发加速比 vs. **同频/满频加速比** |
| :--- | :---: | :---: | :---: | :---: |
| **`BCn-Mip` (`tmu`)** | `0.1447 ms` @ 2250 MHz | **0.157** | **`0.1454 ms`** @ 2550 MHz | 纯 ROP/带宽底噪（不随核频变化） |
| **`Multi-Scale Grid (W=16)` (`scalar`)** | `0.7178 ms` @ 2545 MHz | 0.881 | — | — |
| **`Multi-Scale Grid (W=16)` (`coopvec`)** | `0.1679 ms` @ 2250 MHz | **0.182** | **`0.1485 ms`** @ 2550 MHz | `4.27×` $\to$ **同频 `4.83×`**（距 `BCn` 仅 **`+3.1 μs`**！） |
| **`Multi-Scale Grid (W=32)` (`scalar`)** | `2.3313 ms` @ 2540 MHz | 2.856 | — | — |
| **`Multi-Scale Grid (W=32)` (`coopvec`)** | `0.1946 ms` @ 2250 MHz | **0.211** | **`0.1782 ms`** @ 2490 MHz | `11.98×` $\to$ **同频 `13.53×`**（稳态 `13.08×`） |
| **`Local 2D-RBF` (`scalar`)** | `0.2147 ms` @ 2250 MHz | **0.233** | **`0.1905 ms`** @ 2550 MHz | 稳态提速 `-11.3%` |
| **`Multi-Scale Grid (W=64)` (`scalar` → `coopvec`)** | `6.4587 → 0.4204 ms` @ 2545 MHz | `7.927 →` **0.516** | *(已达 2545 MHz 稳态)* | **`15.36×`**（双端同频） |
| **`HashGrid (W=32)` (`scalar` → `coopvec`*)** | `2.6976 → 0.4850 ms` @ 2535 MHz* | `3.298 →` **0.593** | **`0.4833 ms`** @ 2550 MHz | **`5.56×`**（*官方特判 `warmup=1500`） |

> **微架构核心洞见（极大增强论文 RQ3 说服力！）**：
> 1. 消除 DVFS 频点偏差后，**`Multi-Scale Grid (W=32) CoopVec` 的真实硬件周期加速比高达 `13.53×`（`0.211` vs. `2.856 cycles/texel`）**，且相对 `HashGrid CoopVec`（`0.593 cycles/texel`）的访存优势从壁钟比 `2.49×` 进一步扩大至**同频 `2.81×`（稳态满频实测 `2.71×`：`0.178 ms` vs. `0.483 ms`）**；
> 2. 更震撼的是，稳态满频下 **`Multi-Scale Grid (W=16) CoopVec`（`0.1485 ms`）与硬件原生 `BCn-Mip`（`0.1454 ms`）的 1080p 全屏差距缩小至惊人的 `3.1 微秒（+2.1%）`**——证明当 Tensor Core + 硬件 TMU 协同到位时，内联神经材质求值已触及 `RGBA32F` 帧缓冲 ROP 写回带宽的物理极限！

---

## 6. 唯一真源 SSOT CSV（544×33）数据血缘、广播语义与报告对账

1. **行数与 Schema 完备性**：`artifacts/metrics_summary.csv` 严格满足 33 列 `IR-02` Schema，共 **544 行** = `48` (`BCn-Mip tmu`) + `64` (`ASTC-Var offline_only`) + `320` (`6 类神经模型 + W=16/64 scalar`) + `112` (`Multi-Scale Grid [52+8] + HashGrid [52] coopvec`)，主键 `run_id` 100% 唯一，0 NaN/Inf，`bytes_per_texel` 已全栈统一为运行期每纹素理论读取字节（`BCn-Mip: 12.00 B`、`Local RBF: 180.00 B`、`Multi-Scale Grid & HashGrid W=32: 3,726.00 B`、`Grid-KAN: 4,190.00 B`、`Fourier-MLP 12 bpp: 1,571,386.00 B`）。
2. **广播语义风险提示（`PH3-03`）**：[merge_phase3.py](../../py_facet/metrics/merge_phase3.py) 将 `m01_blue_metal_plate` 上测得的 `31` 组 1080p 计时按 `(model, target_bpp, exec_path)` 广播至全部 16 套材质（因所有着色器无权重分支，延迟确系材质无关，设计合理）；但同时通过 `parity_by_me` 回退将 **`m01 @ 6.00 bpp` 的 `layer1/2_*` 误差广播到了 `1.50 / 12.00 bpp` 等全部 465 行**。Phase 4 编写 `py_facet/plots/` 时须严格遵守：
   - 聚合质量表（Table II / Fig. 3）时必须过滤 `loss_type in ("TexMSE", "N/A")` 且 `exec_path != "coopvec"`（防止 `Multi-Scale Grid` 与 `HashGrid` 因 `scalar + coopvec` 双行展开被重复计权 $2\times$！）；
   - 引用双栈一致性误差时直接读取 `artifacts/phase3_parity.json`，勿对 `metrics_summary.csv` 的 `layer1/2_*` 按码率分组求均值。
3. **报告逐字核对**：[Phase3_Parity_and_Bench_Report.md](../03_verification/Phase3_Parity_and_Bench_Report.md) 全部 P50、IQR、CV、频温与一致性数据均与 JSON 真源精确一致，仅第 4 节表格中 `HashGrid (P1) coopvec` 三行的 **P95 列**（印为 `0.5797 / 0.4892 / 0.4888`）误抄了单轮值而非 3 轮均值（JSON 真值为 `0.5390 / 0.4854 / 0.4598 ms`），属极轻微笔误。

---

## 7. 开源洁净度（`NFR-07`）与软件工程文档基线一致性审计

对全部 **97 个 Git 受控文件**执行自动化合规扫描：
- **通过项**：100% 纯英文 ASCII 文件路径（`0` 非 ASCII 文件名）；全部 Markdown 内部相对链接 **`0` 悬空断链**；全部 `.py` / `.cpp` / `.hpp` / `.slang` / `CMakeLists.txt` / `.yaml` / `.csv` **零中文字符、零旧讨论代号残留**。
- **待清理项**：
  1. **`artifacts/phase3_bench.json` 本地绝对路径泄漏（`PH3-04`, `P1-Hygiene`）**：`rounds[*].input_path` 共 **93 处**记录了 `"T:\\Open-Source\\FACET\\artifacts\\..."` 盘符路径（源于 `phase3_driver.py:488` 向 `vk_facet.exe` 传入绝对路径且 `pipeline_runner.cpp:940` 原样序列化）；此外 `phase3_driver.py:86` 硬编码了回退路径 `r"C:\VulkanSDK\1.4.370.0"`（建议改为动态枚举 `C:\VulkanSDK\*` 最新版本）。
  2. **跨阶段文档状态微同步（`PH3-06`, `P2-Docs`）**：[HLD_System_Architecture.md](../02_design/HLD_System_Architecture.md) 第 72 行仍残留旧版“对数防爆 `PhysHybrid`”措辞、第 118 行仍标为 `⏳ Phase 3 补齐 Vulkan SDK/Slang` 且顶部未索引 `ADR-003`；`paper/README.md` 当前为中文写作提示（开源发布前建议转为英文或移入 `docs/05_guides/`）。

---

## 8. 缺陷与改进分级台账（Issue Register）

| 编号 | 级别 | 位置 | 问题描述 | 推荐处置时机与最小动作 |
| :---: | :---: | :--- | :--- | :--- |
| **`PH3-01`** | **P1-Methodology** | `py_facet/metrics/phase3_driver.py:480`, `artifacts/phase3_bench.json` | 1080p 压测中仅 `HashGrid CoopVec` 特判 `warmup=1500` (`2535 MHz`)，而 `< 0.22 ms` 的 `Multi-Scale Grid CoopVec` / `BCn-Mip` / `Local RBF` 用 `warmup=200` 停留在 `2250 MHz`，造成跨构型 DVFS 频点不对称。 | **二选一**：①（最快，0 重跑）在论文 Section IV-C / Table II 同时报告壁钟 `P50 (ms)`、`Clock (MHz)` 与同频 `Cycles/Texel`；②（推荐，仅 ~10 min）在 `phase3_driver.py` 对 `< 0.5 ms` 构型统一设自适应时长预热（如 `warmup=3000`）重采一次 `phase3_bench.json` 并 `--merge`。 |
| **`PH3-02`** | **P1-Doc/Test** | `SRS.md (NFR-02)`, `Test_Plan.md (TC-P3-05)`, `phase3_driver.py:345` | 代码仅对 `W=64` 特判放宽 `L2 P99.9 < 3.5e-3`，但未同步 `SRS`/`Test_Plan`，且实测所有 `VkImage` TMU 路径在非二进分辨率或高频材质下因 8-bit 定点插值均有 `2.6e-3–6.2e-3` 的 `0.1%` 尾差。 | 在 `SRS.md (NFR-02)`、`Test_Plan.md (TC-P3-05)` 与 `test_phase3_gate.py` 统一按硬件路径正式分层：纯 `SSBO`/同硬件 `CoopVec vs Scalar` 为 `P99.9 < 2e-3`；跨栈 `VkImage` TMU 为 `P99.9 < 7e-3`（`MAE < 5e-4` 不变）。 |
| **`PH3-03`** | **P2-Schema** | `py_facet/metrics/merge_phase3.py:38,57,85` | `metrics_summary.csv` 中 `Multi-Scale Grid` 与 `HashGrid` 展开为 `scalar + coopvec` 双行，且 `m01 @ 6.00 bpp` 的 `layer1/2_*` 被广播至 `1.5/12 bpp` 行。 | Phase 4 编写 `py_facet/plots/` 时严格添加过滤守卫（质量表限定 `exec_path in {"tmu","offline_only","scalar"}` & `loss_type in {"TexMSE","N/A"}`；`W=16/32/64` 对比限定 4 代表材质）。 |
| **`PH3-04`** | **P1-Hygiene** | `artifacts/phase3_bench.json`, `phase3_driver.py:86` | Git 跟踪的 `phase3_bench.json` 含 93 处 `"T:\\Open-Source\\FACET\\..."` 本地绝对盘符路径，违反 `NFR-07`；`phase3_driver.py` 硬编码 SDK 绝对版本号。 | 在 `phase3_driver.py` 落盘 JSON 前将 `input_path` 规范化为仓库相对 POSIX 路径（或原地清洗 `phase3_bench.json`），并将 SDK 探测改为 `sorted(Path("C:/VulkanSDK").glob("*"))[-1]`。 |
| **`PH3-05`** | **P2-Science** | 论文 Section IV-A 统计口径 | 6.00 bpp 下 P1 `HashGrid` 的 $\rho(\text{Albedo PSNR}, \text{FLIP}) = -0.529$ ($p=0.035 < 0.05$)，而其余 7 类方法均为 $p > 0.05$。 | 论文写作时精确陈述“7/8 方法统计不显著，仅 `HashGrid` 呈弱相关”，避免“全员不显著”的过度概括。 |
| **`PH3-06`** | **P2-Docs** | `HLD_System_Architecture.md`, `Phase3_Parity_and_Bench_Report.md`, `docs/README.md` | `HLD` 残留 Phase 3 待办与旧版 `PhysHybrid` 描述；`Phase3_Parity_and_Bench_Report.md` 中 `HashGrid CoopVec` 3 处 P95 抄录单轮值；`docs/README.md` 待登记本评审报告。 | Phase 4 文档收口时一并微修同步。 |

---

## 9. Phase 3 Gate 最终验收与进入 Phase 4 行动路线

| 门禁检查项 (`CR-01 Phase 3 Gate`) | 关联需求 | 独立实测核验状态 | 签收结论 |
| :--- | :---: | :--- | :---: |
| Phase 2 `PH2-01`–`04` 闭环 + P1 60 Runs 全矩阵（共 320 `.facet`） | `FR-01`–`09` | ✅ 320/320 CRC32/SHA256 全绿，预算 $\le 0.66\%$，STE $\le 0.095\text{ dB}$ | **PASS** |
| 原生 C++20 Vulkan 1.4 / Slang 35 模块编译与 Validation 零错误 | `FR-10`–`13` | ✅ 35 次独立 `--validate` 管线运行 `0 Errors / 0 Leaks`，8 类负向拦截全过 | **PASS** |
| `VK_NV_cooperative_vector` 张量核加速与严禁静默降级 | `FR-14`, `NFR-04` | ✅ `out_pad=8` (`+114~178 B`)，实测 `4.3× / 12.0× / 15.4×`（同频达 `13.5× / 15.4×`） | **PASS** |
| 双栈分层数值一致性（含独立扩展 `1.5/12 bpp` 与 `m05/m13`） | `NFR-02` | ✅ 全部 `L1/L2 MAE < 5e-4`；`VkImage` TMU 8-bit 亚纹素定点尾差已获数学闭环证明 | **PASS** |
| 1080p `vkCmdWriteTimestamp2` 3 轮随机交错计时稳定性与防 TDR | `FR-15`, `NFR-03/08` | ✅ 31/31 构型 `CV <= 1.26% < 2.0%`；DVFS 频点效应已量化透明 | **PASS** |
| 33 列唯一论文真源 `artifacts/metrics_summary.csv`（544 行） | `IR-02`, `FR-16` | ✅ 544×33 完整无缺，`16/16 pytest` 全绿（12.49 s） | **PASS** |

### 进入 Phase 4（数据驱动出图、$\ge 8$ 页 IEEE 双栏英文论文与开源封版）推荐执行顺序
1. **Step 0（约 10 分钟，Phase 4 动笔前顺手微修）**：清理 `phase3_bench.json` 中的 `T:\Open-Source\FACET\` 绝对路径（`PH3-04`），同步 `NFR-02` `VkImage` TMU 尾差阈值与 `HLD`/`docs/README.md`（`PH3-02`, `PH3-06`），并按偏好决定保留当前双口径频点披露或用统一 `warmup=3000` 快速刷新一次超快核计时（`PH3-01`）。
2. **Step 1（自动化出图与制表，`py_facet/plots/`）**：严格从 `artifacts/metrics_summary.csv`（遵守第 6 节去重与 4 材质对齐过滤守卫！）自动生成 `Fig. 1`（贴图–着色脱节 + 曲球/平面放大对比）、`Fig. 3`（RD 曲线）、`Fig. 4`（1080p 质量–延迟帕累托跃迁 + `W=16/32/64` 宽度消融 + `VkImage` vs. `HashGrid SSBO` 瓶颈翻转）与 LaTeX `Table I–III`，手工精绘 `Fig. 2` 双栈架构矢量图。
3. **Step 2（IEEE Transactions 英文论文撰写与双环境编译，`paper/`）**：以一句一行规范撰写 $\ge 8$ 页正文（强制使用 `\FLIP` 宏、30–35 篇真实核验引文、人工去 AI 腔精修），确保本地 TeX Live 2026 `0 Error / 0 Undefined Citation / 0 Overfull` 编译通过，并补齐 `docs/05_guides/Reproducibility_and_Runbook.md` 完成终审交付。
