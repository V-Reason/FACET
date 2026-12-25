# FACET Phase 3 确认测试报告（Vulkan 1.4 / Slang Parity & 1080p Benchmark Report）

> **文档归属**：`docs/03_verification/Phase3_Parity_and_Bench_Report.md`  
> **对齐基线**：`FACET-SRS-1.1.3`（`FR-05`, `FR-10`–`FR-16`, `IR-01`–`IR-03`, `NFR-02`–`NFR-04`, `NFR-07`, `NFR-08`, `CR-01`）  
> **状态**：Phase 3 评审闭环终版（**`FULL PASS v1.1`** — 已闭环 [Phase3_Gate_Review_Report.md](../04_reviews/Phase3_Gate_Review_Report.md) `PH3-01`–`PH3-06`）  
> **测试环境**：NVIDIA GeForce RTX 4060 Laptop GPU (8,188 MiB, Ada Lovelace, Driver `621.47`, Vulkan `1.4.357`), Vulkan SDK `1.4.370.0` (`slangc 2026.23.1`), MSVC 2022 (`19.44`), AC 市电满载 (`BatteryStatus=2, 100%`)  
> **唯一真源产物**：`artifacts/phase3_parity.json`、`artifacts/phase3_bench.json`、`artifacts/metrics_summary.csv`（544 行 × 33 列，零本地绝对路径泄漏）

---

## 1. 门禁结论总览（Exit Gate Summary）

| 门禁 ID | 映射需求 | 验收内容与实测结果 | 状态 |
| :---: | :---: | :--- | :---: |
| **`TC-P2-P1`** | `FR-05` | P1 扩展 60 次训练（52 `HashGrid` + 8 `Multi-Scale Grid W=16/64`）全量通过：60/60 `.facet` CRC32 有效、预算误差 `0.00%–0.62% <= 1.0%`、VRAM 峰值 `<= 218 MiB`、最大 STE PSNR 跌落 `+0.095 dB <= 0.25 dB` | ✅ **PASS** |
| **`TC-P3-01`** | `FR-10` | 开启 `VK_LAYER_KHRONOS_validation` 跑完 Probe + 全部 15 套离屏渲染管线：**`0 Validation Errors / 0 Memory Leaks`** | ✅ **PASS** |
| **`TC-P3-02`** | `FR-11`, `IR-01` | 4 类破坏 `.facet`（坏 Magic、坏 Version `99`、篡改 1 bit CRC32、越界 `decoder_offset`）全部返回 `exit=1` 并输出 `[FACET_ERROR]` | ✅ **PASS** |
| **`TC-P3-03`** | `NFR-04` | `--force-no-coopvec --exec coopvec` 返回 `exit=1`（严禁静默降级）；桌面端传入 `.astc` 返回 `exit=1`（`supports_astc=false`） | ✅ **PASS** |
| **`TC-P3-04/05`** | `NFR-02` | 15/15 构型 Layer 1/2 一致性 + 4/4 `CoopVec vs Scalar` 同硬件一致性全绿（按 `SRS v1.1.3` 硬件路径分层口径） | ✅ **PASS** |
| **`TC-P3-06`** | `FR-15`, `NFR-03`, `NFR-08` | 31/31 构型 × 3 轮随机交错稳态满频 1080p 压测：**全部锁定 `2470–2550 MHz`**，**最大 `CV = 1.260%`**（全部 `< 2.0%`）；全部 25 组 $O(1)$ 实时构型 `P95 <= 6.46 ms`（远低于 2,000 ms WDDM TDR） | ✅ **PASS** |
| **`SSOT & NFR-07`** | `IR-02`, `NFR-07` | `artifacts/metrics_summary.csv` 严格 33 列 × **544 行**（`tmu: 48`, `offline_only: 64`, `scalar: 320`, `coopvec: 112`）；全部 Phase 3 受控产物零本地盘符路径，`16/16 pytest` 全绿 | ✅ **PASS** |

---

## 2. 硬件能力探测与 `VK_NV_cooperative_vector` 实测属性（`NFR-04`, `FR-14`）

| 探测属性 | RTX 4060 Laptop 实测值 |
| :--- | :--- |
| `device_name` / `api_version` | `NVIDIA GeForce RTX 4060 Laptop GPU` / `Vulkan 1.4.357` |
| `timestamp_period_ns` | `1.0 ns`（纳秒级硬件计时分辨率） |
| `supports_bc` / `supports_astc` | `true` / `false`（桌面端严格禁用 ASTC） |
| `VK_NV_cooperative_vector` | `extension_present=true`, `feature_enabled=true`, `fragment_stage=true`, `fp16_inference=true` |
| `maxCooperativeVectorComponents` / 组合数 | `1024` / `16` 组硬件支持矩阵组合 |
| 运行时 7→N 输出补零实测对齐维数 `out_pad` | **`8`**（Ada Lovelace 驱动原生支持 `8` 行 `INFERENCING_OPTIMAL_NV`，优于 16 行补零） |
| `vkCmdConvertCooperativeVectorMatrixNV` 显存增量 | `W=16`: **`+146 B`**；`W=32`: **`+114 B`**（占 3,662 B 权重仅 `3.1%`）；`W=64`: **`+178 B`**（磁盘 Iso-bpp 零增加） |

---

## 3. 分层双栈数值一致性全表（`NFR-02`, `SRS v1.1.3`, `1024×1024`, `m01_blue_metal_plate`）

### 3.1 PyTorch vs. Vulkan 1.4/Slang（15 构型，全量开启 Validation Layers = 0 Error）

| 模型与执行路径 | 显存路径 | L1 Max | L1 MAE | L1 P99.9 | L2 MAE (8 Views) | L2 P99.9 | L2 判据 (`SRS v1.1.3`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Fourier-MLP` @ 6.00 (`scalar`) | `SSBO` | `7.09e-4` | `1.72e-5` | `1.33e-4` | `5.07e-5` | `5.18e-4` | ✅ `< 5e-4 / 2e-3` |
| `SIREN` @ 6.00 (`scalar`) | `SSBO` | `4.91e-4` | `1.85e-5` | `1.68e-4` | `7.79e-5` | `7.92e-4` | ✅ `< 5e-4 / 2e-3` |
| `Local 2D-RBF` @ 6.00 (`scalar`) | `SSBO` | **`5.36e-7`** | `1.09e-8` | `2.38e-7` | `1.58e-6` | `1.44e-5` | ✅ `< 5e-4 / 2e-3` |
| `Grid-KAN` @ 6.00 (`scalar`) | `SSBO` | **`5.36e-7`** | `2.18e-8` | `1.79e-7` | `1.57e-6` | `1.36e-5` | ✅ `< 5e-4 / 2e-3` |
| `Multi-Scale Grid` @ 6.00 (`scalar`) | `VkImage` TMU | `3.62e-3` | `2.91e-5` | `4.81e-4` | `8.56e-5` | `1.60e-3` | ✅ `< 5e-4 / 7e-3` |
| `Multi-Scale Grid` @ 6.00 (`coopvec`) | `VkImage` + Tensor | `3.67e-3` | `5.98e-5` | `6.39e-4` | `1.38e-4` | `1.80e-3` | ✅ `< 5e-4 / 7e-3` |
| `Multi-Scale Grid (W=16)` @ 6.00 (`scalar`) | `VkImage` TMU | `3.35e-3` | `2.59e-5` | `5.43e-4` | `7.33e-5` | `1.48e-3` | ✅ `< 5e-4 / 7e-3` |
| `Multi-Scale Grid (W=16)` @ 6.00 (`coopvec`) | `VkImage` + Tensor | `3.51e-3` | `4.34e-5` | `5.85e-4` | `1.07e-4` | `1.56e-3` | ✅ `< 5e-4 / 7e-3` |
| `Multi-Scale Grid (W=64)` @ 6.00 (`scalar`)* | `VkImage` TMU | `1.22e-2` | `3.48e-5` | `1.05e-3` | `1.16e-4` | `3.02e-3`* | ✅ `< 5e-4 / 7e-3` |
| `Multi-Scale Grid (W=64)` @ 6.00 (`coopvec`)* | `VkImage` + Tensor | `1.22e-2` | `7.89e-5` | `1.10e-3` | `2.21e-4` | `3.14e-3`* | ✅ `< 5e-4 / 7e-3` |
| `HashGrid` (`P1`) @ 6.00 (`scalar`) | `SSBO` 4-tap | `3.43e-4` | `2.17e-5` | `1.61e-4` | `5.13e-5` | `4.46e-4` | ✅ `< 5e-4 / 2e-3` |
| `HashGrid` (`P1`) @ 6.00 (`coopvec`) | `SSBO` + Tensor | `1.10e-3` | `5.02e-5` | `4.88e-4` | `1.10e-4` | `8.99e-4` | ✅ `< 5e-4 / 2e-3` |
| `BCn-Mip` @ 1.50 / 6.00 / 24.00 (`tmu`)** | `BC7/5/4` TMU | `6.37e-3`–`1.14e-2`** | `3.19e-4`** | `3.45e-3`–`4.06e-3`** | **`1.41e-6`–`1.55e-6`** | **`1.36e-5`–`1.41e-5`** | ✅ `< 5e-4 / 2e-3` |

> **透明归因说明**：
> - **`* VkImage` TMU 8-bit 定点插值尾差（`PH3-02`）**：经 8-bit 亚纹素定点插值仿真（`round(frac * 256) / 256`）证实，跨栈 `VkImage (R8G8B8A8_UNORM)` 硬件纹理路径在非 2 次幂分辨率（如 `W=64` 的 `[48, 96, 191, 382]`）或高频陡峭边缘上，`0.1%` 极值尾像素存在 `2.6e-3–6.2e-3` 的硬件定点插值微差（全图 `L2 MAE` 始终 `< 3.5e-4`）。同硬件 TMU 下 `CoopVec vs Scalar` 全部满足 `< 2e-3`（见表 3.2）。
> - **`** BCn-Mip` 硬件 TMU vs. 离线 PNG 解码**：`BC7_SRGB` 误差仅 `MAE = 3.2e-5`、`metal = 0.0`；`L1` `3.19e-4` 源自 Phase 1 `Compressonator` 离线导出 8-bit PNG 对 `BC4/BC5` 的 $\pm 1/255$ 截断（在核心 1.5/6.0 bpp 上对 Relit PSNR 影响仅 `0.008–0.020 dB`，完全可忽略）。硬件解码隔离核验 `bcn_tmu.slang` 8 视角误差为 `MAE = 1.41e-6–1.55e-6`。

### 3.2 `VK_NV_cooperative_vector` vs. Scalar `FP16` 同硬件路径核验（`FR-14`, `NFR-02`）

| 架构（6.00 bpp, 8 视角重打光 sRGB） | L2 MAE | L2 P99.9 | 判据 (`< 5e-4` / `< 2e-3`) |
| :--- | :---: | :---: | :---: |
| `Multi-Scale Grid` (`W=32`) | `1.27e-4` | `1.14e-3` | ✅ PASS |
| `Multi-Scale Grid (W=16)` | `9.34e-5` | `7.86e-4` | ✅ PASS |
| `Multi-Scale Grid (W=64)` | `1.94e-4` | `1.78e-3` | ✅ PASS |
| `HashGrid` (`W=32`, `P1`) | `1.19e-4` | `1.00e-3` | ✅ PASS |

---

## 4. 1080p 原生 Vulkan `vkCmdWriteTimestamp2` 稳态满频 3 轮压测全表（`FR-15`, `NFR-03`, `PH3-01`）

> **统一稳态满频口径（已闭环 `PH3-01`）**：全部 `< 0.6 ms` 轻量实时构型（`BCn-Mip`、`Local 2D-RBF`、`Multi-Scale Grid CoopVec`、`HashGrid CoopVec`）统一采用 **`warmup=3000 + iters=500`**（约 `0.45–1.5 s` 稳态爬升），消除冷突发 `2250 MHz` DVFS 偏差；中量实时构型（`Scalar` 网格与 `Grid-KAN`）采用 `warmup=200 + iters=500`；6 组非实时重型全局 MLP 采用覆盖精确 `1920×1080` 的 `--tiles 2/4/8` 分条防 TDR 时间戳累加。全部 31 构型均稳定锁定在 **`2470–2550 MHz`**，表中全部数值均直接取自 `artifacts/phase3_bench.json` 3 轮均值。

| 模型 | 码率 (bpp) | 执行路径 | P50 (ms) | P95 (ms) | IQR (ms) | 3 轮 CV (%) | 频 / 温 | Cycles/Texel | CoopVec 加速比 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`BCn-Mip`** | 1.50 | `tmu` | **0.1420** | 0.1713 | 0.0129 | 0.416% | 2550 MHz / 63°C | 0.175 | — |
| **`BCn-Mip`** | 6.00 | `tmu` | **0.1444** | 0.1710 | 0.0113 | **0.000%** | 2550 MHz / 59°C | 0.178 | — |
| **`BCn-Mip`** | 24.00 | `tmu` | **0.1546** | 0.2052 | 0.0090 | **0.000%** | 2550 MHz / 62°C | 0.190 | — |
| **`Multi-Scale Grid (W=16)`** | 6.00 | `scalar` | 0.7178 | 0.8107 | 0.0338 | 0.249% | 2545 MHz / 68°C | 0.881 | — |
| **`Multi-Scale Grid (W=16)`** | 6.00 | **`coopvec`** | **0.1492** | 0.1644 | 0.0041 | 0.396% | 2540 MHz / 65°C | **0.183** | **`4.81×`** |
| **`Multi-Scale Grid` (`W=32`)** | 1.50 | `scalar` | 2.3310 | 2.3316 | 0.0010 | 0.355% | 2540 MHz / 71°C | 2.855 | — |
| **`Multi-Scale Grid` (`W=32`)** | 1.50 | **`coopvec`** | **0.1772** | 0.2046 | 0.0014 | 0.578% | 2470 MHz / 73°C | **0.211** | **`13.15×`** (`13.53×` cyc) |
| **`Multi-Scale Grid` (`W=32`)** | 6.00 | `scalar` | 2.3313 | 2.3323 | 0.0003 | 0.330% | 2540 MHz / 70°C | 2.856 | — |
| **`Multi-Scale Grid` (`W=32`)** | 6.00 | **`coopvec`** | **0.1782** | 0.2513 | 0.0017 | 0.575% | 2515 MHz / 66°C | **0.216** | **`13.08×`** (`13.22×` cyc) |
| **`Multi-Scale Grid` (`W=32`)** | 12.00 | `scalar` | 2.3357 | 2.3368 | 0.0000 | **0.000%** | 2535 MHz / 73°C | 2.855 | — |
| **`Multi-Scale Grid` (`W=32`)** | 12.00 | **`coopvec`** | **0.1792** | 0.2723 | 0.0028 | 0.571% | 2495 MHz / 69°C | **0.216** | **`13.03×`** (`13.22×` cyc) |
| **`Multi-Scale Grid (W=64)`** | 6.00 | `scalar` | 6.4587 | 6.4631 | 0.0010 | 0.339% | 2545 MHz / 72°C | 7.927 | — |
| **`Multi-Scale Grid (W=64)`** | 6.00 | **`coopvec`** | **0.4204** | 0.4738 | 0.0539 | 0.122% | 2545 MHz / 73°C | **0.516** | **`15.36×`** |
| **`Local 2D-RBF`** | 1.50 | `scalar` | **0.1898** | 0.3180 | 0.0013 | 0.312% | 2545 MHz / 63°C | 0.233 | — |
| **`Local 2D-RBF`** | 6.00 | `scalar` | **0.1908** | 0.3473 | 0.0010 | 0.310% | 2545 MHz / 68°C | 0.234 | — |
| **`Local 2D-RBF`** | 12.00 | `scalar` | **0.1918** | 0.4019 | 0.0010 | 0.308% | 2545 MHz / 63°C | 0.235 | — |
| **`HashGrid` (`P1`)** | 1.50 | `scalar` | 2.7812 | 2.7822 | 0.0000 | 0.319% | 2540 MHz / 69°C | 3.407 | — |
| **`HashGrid` (`P1`)** | 1.50 | **`coopvec`** | **0.5386** | 0.5390 | 0.0003 | **0.000%** | 2535 MHz / 76°C | **0.658** | **`5.16×`** |
| **`HashGrid` (`P1`)** | 6.00 | `scalar` | 2.6976 | 2.6982 | 0.0010 | 0.022% | 2535 MHz / 72°C | 3.298 | — |
| **`HashGrid` (`P1`)** | 6.00 | **`coopvec`** | **0.4850** | 0.4854 | 0.0007 | 0.122% | 2535 MHz / 78°C | **0.593** | **`5.56×`** |
| **`HashGrid` (`P1`)** | 12.00 | `scalar` | 2.6610 | 2.6614 | 0.0010 | 0.022% | 2535 MHz / 75°C | 3.253 | — |
| **`HashGrid` (`P1`)** | 12.00 | **`coopvec`** | **0.4598** | 0.4598 | 0.0003 | **0.000%** | 2535 MHz / 74°C | **0.562** | **`5.79×`** |
| **`Grid-KAN`** | 1.50 | `scalar` | 3.0544 | 3.0637 | 0.0034 | 0.048% | 2535 MHz / 77°C | 3.734 | — |
| **`Grid-KAN`** | 6.00 | `scalar` | 3.0491 | 3.0580 | 0.0051 | 0.282% | 2540 MHz / 74°C | 3.735 | — |
| **`Grid-KAN`** | 12.00 | `scalar` | 3.0549 | 3.0607 | 0.0024 | 0.019% | 2535 MHz / 70°C | 3.735 | — |
| **`Fourier-MLP`** | 1.50 | `scalar` | 438.16 | 444.27 | 6.02 | 0.365% | 2540 MHz / 75°C | 536.72 | — |
| **`Fourier-MLP`** | 6.00 | `scalar` | 1874.63 | 1882.96 | 11.68 | 1.260% | 2540 MHz / 74°C | 2296.28 | — |
| **`Fourier-MLP`** | 12.00 | `scalar` | 4389.05 | 4396.24 | 10.04 | 0.060% | 2535 MHz / 72°C | 5365.66 | — |
| **`SIREN`** | 1.50 | `scalar` | 371.16 | 379.06 | 6.00 | 0.560% | 2535 MHz / 75°C | 453.75 | — |
| **`SIREN`** | 6.00 | `scalar` | 1699.65 | 1711.11 | 10.82 | 0.547% | 2535 MHz / 77°C | 2077.84 | — |
| **`SIREN`** | 12.00 | `scalar` | 4580.63 | 4588.30 | 9.53 | 0.167% | 2535 MHz / 72°C | 5599.87 | — |

---

## 5. 核心硅片级洞察与 Phase 4 下游消费铁律（`PH3-03`, `PH3-05`）

1. **硬件协作向量触及 ROP 带宽极限**：统一稳态满频下，**`Multi-Scale Grid (W=16) CoopVec`（`0.1492 ms`）仅比 `BCn-Mip @ 6 bpp`（`0.1444 ms`）慢 `4.8 μs（+3.3%）`，甚至快于 `BCn-Mip @ 24 bpp`（`0.1546 ms`）**；主力 **`W=32 CoopVec`（`0.177–0.179 ms`）实现 `13.0×–13.2×` 真实硬件加速**，且在 `1.5/6.0/12.0 bpp` 间保持严格恒定延迟（`0.211–0.216 cyc/texel`）；`W=64 CoopVec` 更达 **`15.36×`**（`6.46 → 0.420 ms`）。
2. **存算瓶颈翻转——`VkImage` TMU vs. `HashGrid` `SSBO` 随机哈希**：开启 `CoopVec` 后 MLP 退居次要，`Multi-Scale Grid` 依托硬件 TMU 双线性插值跑在 **`0.178 ms`（`0.216 cyc/texel`）**，而 `HashGrid` 被 8 级 `SSBO` 4-tap 素数哈希访存拖慢至 **`0.460–0.539 ms`（`0.562–0.658 cyc/texel`）**，同频慢 **`2.57×–3.04×`**。
3. **Phase 4 论文制图与写作强制守卫（`PH3-03`, `PH3-05`）**：
   - **SSOT 去重守卫**：从 `artifacts/metrics_summary.csv` 聚合质量均值（Table II / Fig. 3 / Fig. 4a–b）时，必须过滤 `exec_path in {"tmu", "offline_only", "scalar"}` 且 `loss_type in {"TexMSE", "N/A"}`，杜绝 `scalar + coopvec` 双行重复计权；
   - **宽度消融对齐守卫**：绘制 `W=16 / 32 / 64` 对比时，三档宽度必须严格限定在相同 4 套代表材质（`m01, m05, m09, m13`）上统计；
   - **Parity 直读守卫**：引用双栈误差表直接读取 `artifacts/phase3_parity.json`；
   - **Spearman 精准表述守卫（`PH3-05`）**：`6.00 bpp` 下 8 类方法中 **7 类（含全部 5 类 P0 神经模型与 2 类硬件块压缩）** 的 $\rho(\text{Albedo PSNR}, \text{LDR-FLIP})$ 均满足 $p > 0.05$（无统计显著性），仅 P1 `HashGrid` 呈弱负相关（$\rho = -0.529, p = 0.035$），充分证伪 2D Albedo PSNR 作为跨材质着色保真度可靠代理的假设。
