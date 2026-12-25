# FACET 工程文档体系总索引（Documentation Hub & Configuration Baseline）

本目录遵循软件工程全生命周期规范（**需求定义 → 架构/详细设计 → 验证与确认 V&V → 阶段门禁评审 SQA → 交付维护与架构决策记录 SCM/ADR**），为 **`FACET`** 双栈评测基准与 IEEE 英文论文提供高信号、零冗余的“活文档”基线。

---

## 一、目录结构与配置状态总览（SCM Baseline）

| 目录 / 文档 | 软工生命周期归属 | 对应研发阶段 | 当前状态 | 说明 |
| :--- | :--- | :---: | :---: | :--- |
| **`01_requirements/`** | **定义期（需求分析）** | Phase 0 | — | 需求唯一真源与全链路 RTM |
| ├ [SRS.md](01_requirements/SRS.md) | 需求规格说明书（IEEE 830 / 29148） | Phase 0 (全周期) | ✅ `Frozen v1.1.3` | 52 条双轨一体化正式需求、MoSCoW 与 RTM（已同步 `PH1`–`PH3` 全量基线） |
| **`02_design/`** | **开发期（总体设计 + 详细设计）** | Phase 1–3 | — | 架构视图、数学闭式与二进制/着色器接口蓝图 |
| ├ [HLD_System_Architecture.md](02_design/HLD_System_Architecture.md) | 概要设计说明书（4+1 视图 / DFD） | Phase 1→3 | ✅ `Frozen v1.2` | PyTorch/Vulkan 双栈解耦边界、模块依赖、CSV 归并链路、ADR-003 与全工具链核验 |
| ├ [LLD_Neural_Models_and_Facet_Format.md](02_design/LLD_Neural_Models_and_Facet_Format.md) | Phase 2 详细设计说明书 | Phase 1→2 前 | ✅ `Frozen v1.2` | 5+1 类神经表征闭式方程、Iso-bpp 配平、STE/UNORM、一阶平衡 `PhysHybrid` 与 64B `.facet` 协议 |
| ├ [LLD_Vulkan_Shader_and_CoopVec.md](02_design/LLD_Vulkan_Shader_and_CoopVec.md) | Phase 3 详细设计说明书 | Phase 2→3 前 | ✅ `Frozen v1.0` | Fragment 管线、`VkImage`/`SSBO`、DDS 128B/148B、`FP32` GGX 与 CoopVec 7→8/16 |
| **`03_verification/`** | **开发期（V&V 测试计划与确认报告）** | Phase 1–3 | — | 总体设计即定测试计划，实测出确认报告 |
| ├ [Test_Plan.md](03_verification/Test_Plan.md) | 总体 V&V 测试计划 | Phase 1→3 | ✅ `Frozen v1.2` | 单元测试、Phase 1 门禁、Phase 2 预算/数值/STE 用例与 Phase 3 `NFR-02/03/07` 硬件分层用例 |
| ├ [Phase3_Parity_and_Bench_Report.md](03_verification/Phase3_Parity_and_Bench_Report.md) | Phase 3 确认测试报告 | Phase 3 结束 | ✅ `Full Pass v1.1` | 15 构型双栈误差、31 构型统一满频 3 轮 CV (`<=1.26%`)、`Cycles/Texel` 与 `CoopVec` (`4.8×–15.4×`) 实录 |
| **`04_reviews/`** | **SQA 质量保证（评审与阶段门禁）** | Phase 0–4 | — | 里程碑独立只读审查，严控阶段准出质量 |
| ├ [SRS_v1.0_Review_Report.md](04_reviews/SRS_v1.0_Review_Report.md) | 需求基线技术审查报告 | Phase 0 | ✅ 已闭环 | 发现并闭环 5 P0 / 6 P1 / 4 P2 缺陷，推动升级至 `v1.1` |
| ├ [Phase1_Gate_Review_Report.md](04_reviews/Phase1_Gate_Review_Report.md) | Phase 1 门禁审计报告 | Phase 1 | ✅ 已闭环 (`Full Pass`) | 全量审计 16 材质 / 192 DDS / 192 ASTC / 112 CSV；标记 `PH1-01`~`05` |
| ├ [Phase1_Review_Remediation_Log.md](04_reviews/Phase1_Review_Remediation_Log.md) | Phase 1.5 闭环台账与里程碑签收 | Phase 1.5 | ✅ `Full Pass` | `PH1-01`~`05` 与 Phase 2 准入门禁 `LLD-P0-01`~`04` 闭环台账、16 材质/112 基线全表与放行签收 |
| ├ [Phase1.5_Docs_Audit_and_Phase2_Entry_Gate.md](04_reviews/Phase1.5_Docs_Audit_and_Phase2_Entry_Gate.md) | Phase 1.5 文档深审与 Phase 2 准入门禁报告 | Phase 1.5→2 | ✅ 已闭环 (`GO`) | 发现 `LLD-P0-01`~`04` 与 `LLD-P1-01`~`03`，经 `LLD/HLD/Test_Plan v1.1` 补丁全部闭环放行 |
| ├ [Phase2_Gate_Review_Report.md](04_reviews/Phase2_Gate_Review_Report.md) | Phase 2 门禁审计报告 | Phase 2 结束 | ✅ 已闭环 (`Full Pass`) | 审计 260 次训练、STE 跌落与 RQ1/RQ2；标记 `PH2-01`~`04` 并给出 P1 ROI 分析 |
| ├ [Phase2_Review_Remediation_Log.md](04_reviews/Phase2_Review_Remediation_Log.md) | Phase 2 评审闭环台账与门禁签收 | Phase 2 闭环 | ✅ `Full Pass` | `PH2-01`~`04` 闭环实录、修复前后 Table III 对照、统一 `bytes_per_texel` 与全量 13/13 验收 |
| ├ [Phase3_Gate_Review_Report.md](04_reviews/Phase3_Gate_Review_Report.md) | Phase 3 门禁审计报告 | Phase 3 结束 | ✅ 已闭环 (`9.38/10`) | 独立复验 320 `.facet`、35 次 Validation、8-bit TMU 仿真与 DVFS 频点；标记 `PH3-01`–`06` |
| ├ [Phase3_Review_Remediation_Log.md](04_reviews/Phase3_Review_Remediation_Log.md) | Phase 3 评审闭环台账与门禁签收 | Phase 3 闭环 | ✅ `Full Pass` | 闭环 `PH3-01`–`06`（10 构型满频补采、`NFR-02` 分层、`NFR-07` 路径清理与 `16/16 pytest` 放行签收） |
| ├ [Phase4_Paper_Submission_Audit.md](04_reviews/Phase4_Paper_Submission_Audit.md) | Phase 4 论文终稿与发布审计报告 | Phase 4 交付前 | ✅ `Full Pass v1.1` | 逐条签收 `PR-01`–`PR-12` 与 `CR-01`–`CR-04`（10 页满版终稿、7 图 4 表、36 篇文献、19/19 pytest） |
| ├ [Phase4_Gate_Review_Report.md](04_reviews/Phase4_Gate_Review_Report.md) | Phase 4 终稿全面深度评审报告 | Phase 4 审校 | ✅ 已闭环 (`8.82→终稿`) | 逐像素目视审阅、44 条盒模型诊断、去 AI 味/规格泄漏清查与“修 5 增 2”视觉升维设计 |
| ├ [Phase4_Review_Remediation_Log.md](04_reviews/Phase4_Review_Remediation_Log.md) | Phase 4 评审闭环台账与终稿签收 | Phase 4 闭环 | ✅ `Full Pass` | Batch 1–3 全量闭环实录（0 规格泄漏、0 Overfull、新增 Fig. 6/7 与中英双稿 100% 同步） |
| **`05_guides/`** | **交付与维护期（用户与维护手册）** | Phase 4 | — | 面向开源社区与审稿复现的操作指南 |
| ├ [Reproducibility_and_Runbook.md](05_guides/Reproducibility_and_Runbook.md) | 环境搭建与单卡复现手册 | Phase 4 交付前 | ✅ `Released` | `uv`+CUDA 12.8、Vulkan/Slang、Phase 1–4 一键命令、稳态满频与 Anti-TDR 排障 |
| **`adr/`** | **SCM 变更追溯（架构决策记录）** | 全周期 | — | 轻量 1 页式记录关键技术取舍，支撑论文 Discussion |
| ├ [ADR-001_Dual_Stack_and_FP32_GGX.md](adr/ADR-001_Dual_Stack_and_FP32_GGX.md) | 架构决策 #001 | Phase 1→2 前 | ✅ `Frozen` | `.facet` 平面二进制解耦与 `FP16` 解码 / `FP32` GGX 精度隔离及常数锁定 |
| ├ [ADR-002_Dataset_Calibration_Codecs.md](adr/ADR-002_Dataset_Calibration_Codecs.md) | 架构决策 #002 | Phase 1→2 前 | ✅ `Frozen` | OpenGL `+Y` 法线、`metallic_policy`、粗糙度校准、混合 DDS 契约与 ASTC 隔离 |
| ├ [ADR-003_Vulkan_Memory_and_CoopVec.md](adr/ADR-003_Vulkan_Memory_and_CoopVec.md) | 架构决策 #003 | Phase 2→3 前 | ✅ `Frozen` | `Multi-Scale Grid` (`VkImage`) vs. `HashGrid` (`SSBO`) 与 CoopVec 7→8/16 Pad |

---

## 二、文档编写与维护铁律

1. **单一真源（SSOT）**：所有需求编号（`DR`/`FR`/`IR`/`NFR`/`PR`/`CR`）的权威定义仅存在于 [01_requirements/SRS.md](01_requirements/SRS.md)，其余设计、测试与评审文档一律通过 ID 引用，避免重复抄写导致漂移。
2. **先设计后编码，先测试后准出**：Phase 2 编码前先冻结 `HLD`、`LLD_Neural_Models_and_Facet_Format` 与 `Test_Plan`；Phase 3 编码前先冻结 `LLD_Vulkan_Shader_and_CoopVec`；每个 Phase 结束必须产出一份独立审查报告归档至 `04_reviews/`。
3. **开源洁净度红线（`NFR-07`）**：本目录所有文档严格使用纯英文 ASCII 文件名，严禁混入个人本地私有路径、课程平台截图或临时草稿。
