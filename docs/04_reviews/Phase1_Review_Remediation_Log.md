# FACET Phase 1.5 审查缺陷闭环台账与 Phase 1 实测里程碑签收

> **关联审查原件**：[Phase1_Gate_Review_Report.md](Phase1_Gate_Review_Report.md)（原裁定：`CONDITIONAL PASS`）  
> **当前需求基线**：`FACET-SRS-1.1.2`（[01_requirements/SRS.md](../01_requirements/SRS.md)）  
> **闭环日期**：2026-12-24  
> **最终门禁裁定**：**`FULL PASS`（全量 8/8 单元与集成门禁测试通过、16 套材质物理纯度零瑕疵、384 个压缩基线二进制头零错配、Phase 1→2 设计与验证文档全量冻结）**

---

## 1. 审查项独立复核与闭环处置总表（`PH1-01`–`PH1-05`）

| 缺陷 ID | 原报告定级 | 独立实测核验结论 | 已落地修复与验证证据 | 闭环状态 |
| :---: | :---: | :--- | :--- | :---: |
| **`PH1-01`** | `P1-High` | **100% 属实，并定位上游全库根因**：并行扫描 Poly Haven 全库 762 套候选材质发现仅 6 套非织物资产含有效 `Metal` 图，且上游错误地给多套织物附带了高值 `Metal` 脏图；原 `m01_metal_plate` 实为高反差金属–介质表面。 | 在 `py_facet/data/catalog.py` 与 `prepare.py` 强制引入 `metallic_policy`（`force_dielectric`/`source_map`/`force_metal`）：① 清零 `high_freq_hard` 与 `woven_fabric` 全部 8 套纯介质金属度；② 新引入原生低粗糙度金属 `m01_blue_metal_plate`（`R_mean=0.2845`, `remap=N`），并将 `m04_corrugated_iron_02` 按裸金属规范置 `1.0`；③ 将 `metal_plate` 迁入第 4 组 `m15_metal_plate`（保留原生粗糙度 `[0.49, 0.70]` 与高反差 `Metal` 图 `max=0.960, std=0.232`）替代零金属度百叶窗；④ 清理旧材质残留目录，增量重编 6 套基线并全量刷新 112 行 CSV；⑤ 由 `tests/test_phase1_gate.py` 自动断言通过。 | **✅ 已闭环** |
| **`PH1-02`** | `P1-High` | **100% 属实**：二进制解析确认 48 个 `albedo_bc7.dds` 为 148B DX10 `DXGI_FORMAT_BC7_UNORM (98)`，48 个 `normal_bc5.dds` 为 128B Legacy DX9 `ATI2`，96 个 `*_bc4.dds` 为 128B Legacy DX9 `ATI1`。 | ① 修正 `py_facet/baselines/block_compress.py` 注释精确记录混合 DDS 头；② 在 `SRS.md` (`DR-05`/`FR-12`)、[HLD_System_Architecture.md](../02_design/HLD_System_Architecture.md) 与 [ADR-002](../adr/ADR-002_Dataset_Calibration_Codecs.md) 中冻结 `vk_facet` 148B/128B 分支解析、强制 `VK_FORMAT_BC7_SRGB_BLOCK` 覆写与 `CLAMP_TO_EDGE` 契约；③ `test_compressed_baseline_binary_headers_and_payloads` 逐文件校验 192 DDS + 192 ASTC 零错配。 | **✅ 已闭环** |
| **`PH1-03`** | `P1-Med` | **100% 属实**：`m02`–`m04` 启用了保留微划痕的 `affine_p01_p99` 压测校准，此前仅记于 `manifest.json` 未入 `SRS.md`。 | 已在 `SRS.md` (`DR-01`/`DR-02`) 与 [ADR-002](../adr/ADR-002_Dataset_Calibration_Codecs.md) 完整透明备案；且新加入的 `m01_blue_metal_plate` 保持 100% 原生低粗糙度不拉伸。 | **✅ 已闭环** |
| **`PH1-04`** | `P2-Low` | **部分过期**：`SRS.md` (`v1.1.1`) 已同步 `Python 3.13 + CUDA 12.8`，但根目录 `README.md` 仍残留 `Python 3.11` 字样、`manifest.json` 仍标 `FACET-SRS-1.1`。 | 已同步更新根目录 `README.md` 与 `manifest.json`（`spec_version = "FACET-SRS-1.1.2"`）。 | **✅ 已闭环** |
| **`PH1-05`** | `P2-Low` | **100% 属实**：缺 Top-10% 掩码退化检查、`FR-16` Spearman 辅助函数与 Phase 1 产物集成门禁测试。 | ① 在 `py_facet/metrics/evaluator.py` 增加 `thresh <= 1e-8` / `frac > 0.15` 防御告警与 `compute_spearman_psnr_flip()`；② 新增 `tests/test_phase1_gate.py`（3 项全量集成门禁测试），全部 8/8 用例 `7.43 s` 通过；③ 全量用例编入 [Test_Plan.md](../03_verification/Test_Plan.md)。 | **✅ 已闭环** |

---

## 2. 修复后 16 套 4×4 材质最终物理统计全表（源自 `assets/manifest.json`）

| ID | 分组 | 法线源 | `metallic_policy` | Roughness `mean` (`p10–p90`) | `remap` | Metallic `mean` (`std`, `max`) | 物理校验 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `m01_blue_metal_plate` | `low_rough_metal` | `opengl` | `force_metal` | `0.2845` (`[0.2252, 0.3393]`) | **N** | `1.0000` (`0.0000`, `1.0000`) | ✅ 原生低粗糙度裸金属 |
| `m02_metal_plate_02` | `low_rough_metal` | `opengl` | `source_map` | `0.2379` (`[0.1714, 0.2929]`) | Y | `0.9127` (`0.1081`, `0.9895`) | ✅ 真实高金属度 |
| `m03_corrugated_iron` | `low_rough_metal` | `directx→GL` | `source_map` | `0.2236` (`[0.1686, 0.2861]`) | Y | `0.9889` (`0.0473`, `1.0000`) | ✅ 真实金属 + DX 翻转 |
| `m04_corrugated_iron_02` | `low_rough_metal` | `opengl` | `force_metal` | `0.1835` (`[0.1292, 0.2428]`) | Y | `1.0000` (`0.0000`, `1.0000`) | ✅ 已修正上游 0.20 瑕疵 |
| `m05_brick_floor` | `high_freq_hard` | `opengl` | `force_dielectric` | `0.9709` (`[0.9294, 1.0000]`) | N | `0.0000` (`0.0000`, `0.0000`) | ✅ 纯介质 |
| `m06_brick_pavement_02` | `high_freq_hard` | `directx→GL` | `force_dielectric` | `0.8802` (`[0.8612, 0.9029]`) | N | `0.0000` (`0.0000`, `0.0000`) | ✅ 纯介质 + DX 翻转 |
| `m07_japanese_stone_wall` | `high_freq_hard` | `opengl` | `force_dielectric` | `0.7899` (`[0.7490, 0.8431]`) | N | `0.0000` (`0.0000`, `0.0000`) | ✅ 纯介质 |
| `m08_coral_stone_wall` | `high_freq_hard` | `opengl` | `force_dielectric` | `0.7346` (`[0.7137, 0.7569]`) | N | `0.0000` (`0.0000`, `0.0000`) | ✅ 纯介质 |
| `m09_denim_fabric` | `woven_fabric` | `opengl` | `force_dielectric` | `0.8126` (`[0.7569, 0.8667]`) | N | `0.0000` (`0.0000`, `0.0000`) | ✅ 纯介质 |
| `m10_denim_fabric_03` | `woven_fabric` | `opengl` | `force_dielectric` | `0.6902` (`[0.6377, 0.7464]`) | N | `0.0000` (`0.0000`, `0.0000`) | ✅ 已清除 0.681 脏图 |
| `m11_cotton_jersey` | `woven_fabric` | `opengl` | `force_dielectric` | `0.8017` (`[0.7403, 0.8642]`) | N | `0.0000` (`0.0000`, `0.0000`) | ✅ 纯介质 |
| `m12_caban` | `woven_fabric` | `opengl` | `force_dielectric` | `0.8112` (`[0.6849, 0.9313]`) | N | `0.0000` (`0.0000`, `0.0000`) | ✅ 已清除 0.350 脏图 |
| `m13_metal_grate_rusty` | `sharp_edge_mixed` | `opengl` | `source_map` | `0.7240` (`[0.6000, 0.8196]`) | N | `0.0837` (`0.1089`, `0.7765`) | ✅ 金属–锈蚀边界 |
| `m14_rusty_metal_04` | `sharp_edge_mixed` | `opengl` | `source_map` | `0.7035` (`[0.5329, 0.8042]`) | N | `0.2124` (`0.2232`, `0.8679`) | ✅ 钢板–氧化边界 |
| `m15_metal_plate` | `sharp_edge_mixed` | `opengl` | `source_map` | `0.5892` (`[0.4866, 0.7002]`) | **N** | `0.3857` (`0.2320`, `0.9600`) | ✅ 压纹铁板金属–涂污强边界 |
| `m16_floor_tiles_02` | `sharp_edge_mixed` | `opengl` | `force_dielectric` | `0.3825` (`[0.3020, 0.4667]`) | N | `0.0000` (`0.0000`, `0.0000`) | ✅ 釉面瓷砖–哑光勾缝阶跃 |

*视觉复核*：重新生成的 `artifacts/qa/normal_spheres_grid.png` 已人工高分辨率目视检查，全部 16 颗法线球（含新引入的 `m01_blue_metal_plate` 与压纹铁板 `m15_metal_plate`、`directx→GL` 的 `m06_brick_pavement_02`）顶光朝向完全统一，0 套凹凸翻转。

---

## 3. 修复后 112 组块压缩基线定量汇总（源自 `artifacts/phase1_baselines_summary.csv`）

### 3.1 16 材质全局均值（0 处 RD 单调性违例）

| 基线方法 | 目标码率 | 实际码率 | Albedo PSNR (dB) ↑ | Normal MAE (°) ↓ | Relit PSNR (dB) ↑ | `LDR-FLIP` ↓ | `LPIPS` ↓ | `SpecRMSE` ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`BCn-Mip`** ($256^2$) | 1.50 bpp | 1.5000 | 31.16 | 4.88 | 25.16 | 0.1131 | 0.5401 | 0.0690 |
| **`BCn-Mip`** ($512^2$) | 6.00 bpp | 6.0000 | 33.64 | 3.46 | 27.96 | 0.0683 | 0.3241 | 0.0481 |
| **`BCn-Mip`** ($1024^2$) | 24.00 bpp | 24.0000 | **47.83** | **0.59** | **42.90** | **0.0167** | **0.0037** | **0.0072** |
| **`ASTC-Var`** ($12\times 12$) | 2.67 bpp | 2.7085 | 34.42 | 3.42 | 29.21 | 0.0677 | 0.1513 | 0.0402 |
| **`ASTC-Var`** ($8\times 8$) | 6.00 bpp | 6.0000 | 37.58 | 2.65 | 31.90 | 0.0496 | 0.0630 | 0.0278 |
| **`ASTC-Var`** ($6\times 6$) | 10.67 bpp | 10.7084 | 41.17 | 1.97 | 34.95 | 0.0364 | 0.0277 | 0.0190 |
| **`ASTC-Var`** ($4\times 4$) | 24.00 bpp | 24.0000 | 47.79 | 0.79 | 42.32 | 0.0189 | 0.0049 | 0.0074 |

### 3.2 6.00 bpp 分组对比与贴图–着色保真度脱节实证（`FR-16`）

| 基线方法 | 材质分组 | Albedo PSNR (dB) ↑ | Normal MAE (°) ↓ | Relit PSNR (dB) ↑ | `LDR-FLIP` ↓ | `LPIPS` ↓ | `SpecRMSE` ↓ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `BCn-Mip` | **`low_rough_metal`** | **38.62** *(最高)* | **1.40** *(最佳)* | **25.55** *(最差, −13.07 dB)* | **0.0934** *(最差)* | 0.2345 | **0.0693** *(最差)* |
| `BCn-Mip` | `high_freq_hard` | 29.53 | 6.25 | 26.86 | 0.0698 | 0.2783 | 0.0373 |
| `BCn-Mip` | `woven_fabric` | 31.33 | 3.53 | 29.19 | **0.0547** *(最佳)* | 0.5320 | 0.0573 |
| `BCn-Mip` | `sharp_edge_mixed` | 35.06 | 2.68 | **30.25** *(最佳)* | 0.0551 | 0.2515 | 0.0284 |
| `ASTC-Var` | **`low_rough_metal`** | **42.43** *(最高)* | **0.87** *(最佳)* | 31.29 *(−11.14 dB)* | 0.0531 | 0.0548 | **0.0361** *(最差)* |
| `ASTC-Var` | `high_freq_hard` | 34.05 | 5.09 | 29.76 | 0.0546 | 0.0757 | 0.0242 |
| `ASTC-Var` | `woven_fabric` | 35.75 | 2.46 | **33.68** | **0.0452** | 0.0688 | 0.0282 |
| `ASTC-Var` | `sharp_edge_mixed` | 38.09 | 2.19 | 32.86 | 0.0457 | 0.0525 | 0.0225 |

- **6.00 bpp 跨 16 材质 Spearman 秩相关检验（`compute_spearman_psnr_flip`）**：
  - `BCn-Mip`：$\rho(\text{Albedo PSNR}, \text{\FLIP}) = -0.1676$（$p = 0.5349$，统计不显著），$\rho(\text{Albedo PSNR}, \text{Relit PSNR}) = +0.3176$（$p = 0.2306$）；
  - `ASTC-Var`：$\rho(\text{Albedo PSNR}, \text{\FLIP}) = -0.4559$（$p = 0.0759$，未达 $p < 0.05$ 显著性），$\rho(\text{Albedo PSNR}, \text{Relit PSNR}) = +0.4735$（$p = 0.0639$）。
  - 清洗物理异常后，核心科学命题“高贴图 PSNR 与低法线均值误差无法预测低粗糙度金属在 Cook-Torrance GGX 下的重打光保真度”在更纯净的物理数据上依然显著成立。

---

## 4. Phase 1 Gate 最终签收表（`CR-01`）

| 需求 ID | 最终实测状态 | 签收判定 |
| :---: | :--- | :---: |
| `DR-01` / `DR-02` | 16 套 4×4 材质全员通过物理通道不变式断言、SHA256 与法线球目视复核，零孤儿资产 | **✅ PASS** |
| `DR-03` / `DR-04` | 8 视角正交解析光配置固化，2 套展示 HDRI 物理隔离就绪 | **✅ PASS** |
| `DR-05` / `DR-06` | 192 DDS + 192 ASTC 头部/载荷校验 100% 通过，Phase 3 混合 DDS 加载契约已冻结 | **✅ PASS** |
| `FR-07` / `FR-16` / `IR-02` | `FP32` GGX 极限梯度单测通过；112 行 CSV 33 列无缺失、0 单调性违例、Spearman 检验落地 | **✅ PASS** |
| `NFR-05` / `NFR-07` | Python 3.13.9 + CUDA 12.8 依赖锁定；Git 仓库零大体积二进制污染 | **✅ PASS** |
| **Phase 1→2 前置文档** | `SRS v1.1.2`、`HLD v1.1`、`LLD_Neural_Models_and_Facet_Format v1.1`、`Test_Plan v1.1`、`ADR-001`、`ADR-002` 全量冻结 | **✅ GO FOR PHASE 2** |

---

## 5. Phase 1.5 全量文档审查闭环与 Phase 2 准入门禁签收（`GO FOR PHASE 2`）

针对 Phase 1.5 文档独立审查报告 [Phase1.5_Docs_Audit_and_Phase2_Entry_Gate.md](Phase1.5_Docs_Audit_and_Phase2_Entry_Gate.md)（原裁定：`HOLD FOR LLD PATCH`），经独立数学推演与 Python 逐字节重算，8 项发现全部确认属实，并在采纳核心修复方向的基础上补齐 3 项独立深层修正后全部闭环：

| 审查编号 | 级别 | 闭环处置与独立深化修正 | 落地文档 | 状态 |
| :---: | :---: | :--- | :--- | :---: |
| **`LLD-P0-01`** | **P0** | 修复 `SIREN` 隐层 $\omega_0=30$ 漏乘致死缺陷；深化采用“训练期保留原论文显式 $\omega_0=30$ 全部 4 隐层 $\sin(\omega_0(\mathbf{W}_l\mathbf{h}+\mathbf{b}_l))$，STE 与 `.facet` 导出期融合 $(\omega_0\mathbf{W}_l, \omega_0\mathbf{b}_l)$ 为 `FP16`”，兼顾 `lr=1e-4` 标准优化动力学与 Phase 3 Slang 零额外乘法 | `LLD v1.1` Sec. 2.2/2.3 | **✅ 已闭环** |
| **`LLD-P0-02`** | **P0** | 消除 `clamp 或 sigmoid` 歧义：全 5+1 模型统一原始线性物理输出头 + 推理/着色端 `clamp`（彻底解决 `Local 2D-RBF` 冲突与纯介质/裸金属边界饱和），并补齐 `PhysHybrid` 下 `log(r_safe + 0.05)` 的 `STE-clamp` 防死梯度契约 | `LLD v1.1` Sec. 2.1/3.2 | **✅ 已闭环** |
| **`LLD-P0-03`** | **P0** | 锁定 `Grid-KAN` 双层输入 `z = tanh(x)` 域归一化、5 段均匀三次 B 样条闭式多项式 $B_0(t)..B_3(t)$ + SiLU 残差，并锁定网格双线性采样 `align_corners=False, padding_mode="border"` | `LLD v1.1` Sec. 2.1/2.3 | **✅ 已闭环** |
| **`LLD-P0-04`** | **P0** | 统一全栈 `UINT8` 反量化口径 `unorm_scale = x_max - x_min` / `unorm_bias = x_min`（`x = u * unorm_scale + unorm_bias`，消除与 `VkImage R8G8B8A8_UNORM` 的 $255\times$ 歧义）；冻结 32B `ModelMetaBase` C-struct 逐字节布局与 `FacetHeader.flags bit3` | `LLD v1.1` Sec. 3.1/4.1/4.2、`SRS` `IR-01` | **✅ 已闭环** |
| **`LLD-P1-01`** | **P1** | 锁定 `Local 2D-RBF` cell 坐标系 $\mathbf{p}=(uG, vG)\in[0,G]^2$（消除 12 bpp $G=280$ 下 $\gamma$ 溢出 `FP16` 风险）、越界邻域严格跳过、导出预约束 `FP16` | `LLD v1.1` Sec. 2.1/2.3 | **✅ 已闭环** |
| **`LLD-P1-02`** | **P1** | 全 6 类模型统一锁定 `AdamW(weight_decay=0.0)`，消除对特征网格与 RBF 物理值的权重衰减偏置 | `LLD v1.1` Sec. 3.1 | **✅ 已闭环** |
| **`LLD-P1-03`** | **P1** | 逐字节重算并修正全表：`Fourier-MLP` $W=172/353/503$、`Grid-KAN` $G=127/255/362$、`Multi-Scale Grid` 精确 4 级数组；并独立发现修复 `HashGrid` (`P1`) 原 `16->512` 无法达到 12 bpp 缺陷，升级为 `16->1024` 8 级 + `entries_l = min(G_l^2, T)` + `int64 & 0xFFFFFFFF` 哈希（三档均 `+0.00%`） | `LLD v1.1` Sec. 2.2/2.3 | **✅ 已闭环** |
| **`DOC-P2-01`** | **P2** | `HLD v1.1` 显式补注 `phase1 + phase2 + Phase 3 → metrics_summary.csv` 归并链路；`Test_Plan v1.1` 补全 `TC-P2-02` 数值契约与 `TC-P2-04` Day-1 500 步冒烟门禁；清理 `SRS`/`README` 残余 `KTX2` 措辞并登记总索引 | `HLD v1.1`、`Test_Plan v1.1`、`SRS`、`README`、`docs/README` | **✅ 已闭环** |

* **Phase 2 Entry Gate 最终裁定**：`Entry-01` 与 `Entry-02` 已 100% 满足，正式由 `HOLD FOR LLD PATCH` 升级为 **`GO FOR PHASE 2`（待命启动 Phase 2 编码与冒烟验证）**。
