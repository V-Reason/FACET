# FACET Phase 2 门禁评审闭环台账与里程碑签收（Remediation Log）

> **文档归属**：`docs/04_reviews/Phase2_Review_Remediation_Log.md`  
> **对应评审报告**：[Phase2_Gate_Review_Report.md](Phase2_Gate_Review_Report.md)（原裁定：`CONDITIONAL PASS`, `8.65 / 10`）  
> **对齐基线**：`FACET-SRS-1.1.2`（`FR-08` / `FR-16` 同步校准）、[LLD_Neural_Models_and_Facet_Format.md](../02_design/LLD_Neural_Models_and_Facet_Format.md) (`Frozen v1.2`)  
> **最终门禁裁定**：**`FULL PASS`（Phase 2 P0 全部 260 次训练、双阶段统一口径评估与 13/13 自动化门禁测试 100% 通过）**

---

## 1. 评审缺陷闭环总表（`PH2-01` – `PH2-04`）

| 编号 | 级别 | 评审问题摘要 | 闭环修复措施与验证证据 | 状态 |
| :---: | :---: | :--- | :--- | :---: |
| **`PH2-01`** | **P0-Science** | `PhysHybrid` 二阶法线项 `0.5*(1-cos θ)` 梯度比 `log1p(HDR)` 重打光项弱 `2,400×` 且 2 视角随机方差过高，导致 5 类模型法线全面恶化 `+0.55°`–`+0.98°`。 | 在 [losses.py](../../py_facet/training/losses.py) 升级为一阶平衡 + 4 视角 Reinhard/sRGB 公式（`1.0*L1(alb) + 1.0*L1(n_pred) + 0.5*L1(log(r_safe+0.05)) + 0.5*L1(met) + 0.5*L1(srgb_relit, 4 views)`）；在 [test_phase2.py](../../tests/test_phase2.py) 增补法线梯度防饿死回归断言；同步更新 `SRS.md (FR-08)` 与 `LLD v1.2`；**仅重跑 20 次 P0 消融**（240 次 `TexMSE` 主矩阵原封不动）并刷新 `phase2_neural_summary.csv`。 | **✅ 已闭环** |
| **`PH2-02`** | **P1-Schema** | `phase1_baselines_summary.csv` 的 `bytes_per_texel` 为存储字节，而 `phase2_neural_summary.csv` 为运行期访存字节，直接合并会污染 Table II。 | 保持 `IR-02` 33 列零破坏：全栈统一 `bytes_per_texel` 为**运行期每纹素理论访存字节**（存储字节由 `actual_bpp / 8` 唯一表达），在 [evaluator.py](../../py_facet/metrics/evaluator.py) 为 `BCn-Mip` 补齐 `macs_per_texel=28.00`、`bytes_per_texel=12.00`（`ASTC-Var`: `28.00` / `4*actual_bpp/8`），同步更新 `SRS.md (FR-16)` 并重跑 `eval --phase1`。 | **✅ 已闭环** |
| **`PH2-03`** | **P2-Fairness** | `Grid-KAN` 12 bpp 单尺度高分辨率网格（$G=362$）在 4 套金属上出现单调性回退。 | **不推翻 240 次主矩阵**；保留为 RQ1 高价值结构性实证（单尺度局部网格缺乏粗层低频梯度共享，残余高频微噪被低粗糙度 GGX 指数放大），将在论文 Section IV-A 与 Limitations 中透明讨论。 | **✅ 已备案** |
| **`PH2-04`** | **P2-Minor** | `load_facet()` 反序列化重建 `ModelBudgetSpec` 时名义 `target_bpp` 置为 `actual_bpp`。 | 已在 [facet_bin.py](../../py_facet/export/facet_bin.py) `_reconstruct_spec_from_header_and_meta()` 中补充 docstring 明确预算审计以 `artifacts/export_manifest.json` 为准。 | **✅ 已闭环** |

---

## 2. `PH2-01` 修复前后 Table III 全量实测对比（4 代表材质均值 @ 6.00 bpp）

| 模型 | 损失函数 | Albedo PSNR↑ (dB) | Normal MAE↓ (°) | Relit PSNR↑ (dB) | `LDR-FLIP`↓ | `LPIPS`↓ | `SpecRMSE`↓ | 相对 `TexMSE` 关键变化 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`Fourier-MLP`** | `TexMSE` | 29.37 | 3.38 | 28.56 | 0.0959 | 0.4358 | 0.0531 | 基准 |
| `Fourier-MLP` | `PhysHybrid` *(旧)* | 30.11 | 4.24 | 27.99 | 0.0931 | 0.4504 | 0.0557 | 法线恶化 `+0.86°` |
| **`Fourier-MLP`** | **`PhysHybrid` *(新)*** | **29.99** | **3.25** | **28.80** | **0.0845** | 0.4477 | 0.0549 | **`FLIP -11.9%`, `Nrm -0.13°`, `Relit +0.24 dB`** |
| **`SIREN`** | `TexMSE` | 30.29 | 2.73 | 29.51 | 0.0724 | 0.5031 | 0.0484 | 基准 |
| `SIREN` | `PhysHybrid` *(旧)* | 29.59 | 3.41 | 27.35 | 0.0832 | 0.5870 | 0.0584 | Relit 暴跌 `-2.16 dB` |
| **`SIREN`** | **`PhysHybrid` *(新)*** | 30.03 | 2.87 | 28.88 | **0.0723** | 0.5290 | 0.0530 | **`FLIP` 追平反超，法线退化收窄 79%** |
| **`Local 2D-RBF`** | `TexMSE` | 28.96 | 3.24 | 28.22 | 0.0770 | 0.4522 | 0.0546 | 基准 |
| `Local 2D-RBF` | `PhysHybrid` *(旧)* | 30.37 | 3.79 | 27.82 | 0.0770 | 0.4678 | 0.0570 | 法线恶化 `+0.55°` |
| **`Local 2D-RBF`** | **`PhysHybrid` *(新)*** | **30.57** | **3.14** | **28.65** | **0.0696** | **0.4380** | 0.0550 | **横扫 5 项：`Alb +1.61`, `Nrm -0.10°`, `Relit +0.43`, `FLIP -9.6%`, `LPIPS -0.014`** |
| **`Grid-KAN`** | `TexMSE` | 30.11 | 2.43 | 29.85 | 0.0694 | 0.2566 | 0.0441 | 基准 |
| `Grid-KAN` | `PhysHybrid` *(旧)* | 30.90 | 3.41 | 27.96 | 0.0759 | 0.2739 | 0.0499 | 法线恶化 `+0.98°` |
| **`Grid-KAN`** | **`PhysHybrid` *(新)*** | **30.75** | 2.54 | 28.56 | 0.0698 | 0.2657 | 0.0492 | **法线退化收窄 89%，`FLIP` 持平** |
| **`Multi-Scale Grid`** | `TexMSE` | 33.70 | 1.88 | 33.65 | 0.0458 | 0.0884 | 0.0282 | 基准 |
| `Multi-Scale Grid` | `PhysHybrid` *(旧)* | 34.44 | 2.48 | 32.49 | 0.0467 | 0.1018 | 0.0305 | 法线恶化 `+0.60°` |
| **`Multi-Scale Grid`** | **`PhysHybrid` *(新)*** | **34.12** | 1.97 | 32.92 | **0.0452** | 0.1048 | 0.0316 | **`FLIP` 优于 `TexMSE`，法线退化收窄 85%** |

* **RQ2 核心洞察（支撑论文 Section IV-B）**：
  1. 在 `m01_blue_metal_plate`（低粗糙度金属）与 `m05_brick_floor`（高频硬表面）上，修正后的 `PhysHybrid` 使 **5/5 全部模型在 `LDR-FLIP` 感知重打光指标上一致优于 `TexMSE`**；
  2. **容量受限/平滑偏置范式收益最大**：`Fourier-MLP`（`FLIP -11.9%`, `Relit +0.24 dB`, `Nrm -0.13°`）与 `Local 2D-RBF`（`FLIP -9.6%`, `Relit +0.43 dB`, `Nrm -0.10°`, `LPIPS -0.014`）通过在线 GGX 梯度将有限容量优先分配给感知关键的法线与高光特征；而高容量 `Multi-Scale Grid` 在 `TexMSE` 下贴图误差已极低，物理引导主要将其沿 L1-vs-L2 感知边界微调（改善 `LDR-FLIP` 与 Albedo，在高频织物 `m09` 上轻微权衡 L2 峰值 PSNR）。
* **实验条件透明度备注**：20 组 `PhysHybrid` 消融重跑的最后 8 组（`m09` 后半段与 `m13`）期间因宿舍临时断电切换为笔记本电池供电；固定 5,000 步与固定 `seed=42` 保证全部 `.facet` 权重与质量指标 100% 确定性不受降频影响，但该批 `PhysHybrid` 的 `train_sec` 不纳入市电训练速度对比（Table II 240 组主矩阵均在完整市电稳态下完成）。

---

## 3. Phase 2 最终门禁签收（`CR-01`）

| 验收项 | 最终实测结果 | 签收判定 |
| :--- | :--- | :---: |
| 全套自动化测试（`uv run pytest -v`） | **13/13 passed**（含 `PH2-01` 法线梯度平衡断言与 `TC-P2-06` 全量门禁） | **✅ PASS** |
| 260 次 P0 产物完整性、CRC32 与预算偏差 | 260/260 全员有效，最大预算偏差 **`0.6592% <= 1.0%`** | **✅ PASS** |
| 260 次峰值显存与末段 STE 跌落 | 最大 VRAM **`1,350.3 MiB <= 3,072 MiB`**；最大 STE 跌落 **`+0.0330 dB <= 0.25 dB`**（均值 `+0.0008 dB`） | **✅ PASS** |
| 跨阶段 CSV 口径一致性（`PH2-02`） | `phase1_baselines_summary.csv`（112 行）与 `phase2_neural_summary.csv`（260 行）均严格符合 33 列 `IR-02` 与统一 `bytes_per_texel` 语义 | **✅ PASS** |
| **Phase 2 Gate 总裁定** | **`FULL PASS`（已处理完评审并待命；待恢复市电后择机启动 P1 扩展与 Phase 3 规划）** | **✅ FULL PASS** |
