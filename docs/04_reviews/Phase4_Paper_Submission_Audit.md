# FACET Phase 4 论文终稿与开源发布门禁审计报告（Paper & Release Submission Audit）

> **文档归属**：`docs/04_reviews/Phase4_Paper_Submission_Audit.md`  
> **对齐基线**：`FACET-SRS-1.1.3`（`FR-17`, `FR-18`, `IR-03`, `IR-04`, `PR-01`–`PR-12`, `CR-01`–`CR-04`, `NFR-07`）  
> **审计结论**：**`100% FULL PASS — READY FOR SUBMISSION & OPEN-SOURCE RELEASE`**  
> **终稿产物**：`paper/main.pdf`（10 页双栏 IEEE Transactions，3.75 MB，已同步归档副本至外部课程提交区 `FACET_Paper.pdf`）

---

## 1. 论文规范逐条核验矩阵（`PR-01`–`PR-12`）

| 需求 ID | 核验项 | 实测结果与客观证据 | 判定 |
| :---: | :--- | :--- | :---: |
| **`PR-01`** | 模板、单人署名与页数下限 | 官方 `IEEEtran.cls`（`journal` 双栏），单人作者 `Yushan Zhou`（`College of Software, Jilin University, Changchun, China`），编译输出 **10 页双栏**（$\ge 8$ 页下限），Page 9 正文收尾、Page 10 参考文献左右栏对称（`\IEEEtriggeratref{19}`）。 | ✅ PASS |
| **`PR-02`** | 题名、摘要与关键词 | 锁定英文题名；Abstract 实测 **199 词**（精准落入 `190–220` 词要求）；配置 5 个精准 `Index Terms`。 | ✅ PASS |
| **`PR-03`** | Introduction 逻辑三角 | Page 1 含单栏 **Fig. 1** Teaser（`m15_metal_plate @ 6.00 bpp` 掠射角脱节实证）；按 Background → Challenge → Impact 递进，精准锚定 ML INR 与 Graphics NTC/NAM 双社区断层，显式列出 **RQ1–RQ3** 及标准三点式 Contributions。 | ✅ PASS |
| **`PR-04`** | 批判性 Related Work | Section II 清晰拆分为 II-A 硬件块压缩与法线滤波、II-B 机器学习函数逼近与 INR、II-C 实时神经材质与张量着色器协同，横向批判对比，无流水账罗列。 | ✅ PASS |
| **`PR-05`** | Benchmark 五要素与公式 | Section III 完整交代 Task、16 套 4×4 分层 Data（含 `force_dielectric` / `affine_p01_p99` 透明披露）、3D Metrics、Protocol、6+2 Baselines，含 `Eq. (1)`（`FP32` GGX+Reinhard）、`Eq. (2)`（精确 Iso-bpp）、跨栏 **Fig. 2** 与 **Table I**。 | ✅ PASS |
| **`PR-06`** | 实验分析与正交消融深度 | Section IV 分 IV-A（RQ1，**Table II**、**Fig. 3**、**Fig. 5**）、IV-B（RQ2，`Eq. (3)` `PhysHybrid` + **Table III**）、IV-C（RQ3，**Fig. 4** 含 `W=16/32/64` Inset + **Table IV** 双栈一致性）三子节深度论证。 | ✅ PASS |
| **`PR-07`** | Discussion / Limitations / Conclusion | Section V 融合 ML 逼近论与 GPU 微架构统一归因，并坦诚列举 3 条具体局限（单级 $1024^2$ 无连续 Mipmap 流式、单层各向同性 GGX、桌面独立 GPU 无移动端原生 ASTC 能耗）；Section VI 正面回应 RQ1–RQ3 并提炼 3 条实时神经着色器工程选型法则。 | ✅ PASS |
| **`PR-08`** | 核心图表版面与序号对齐 | **Fig. 1–5** 与 **Table I–IV** 序号 100% 严格对齐；经 `read_file` 10 页逐页高清视觉终审，零文字重叠、零表列溢出、同码率最优加粗与次优下划线准确无误。 | ✅ PASS |
| **`PR-09`** | 参考文献质量与覆盖率 | `paper/references.bib` 经核验收录 **36 篇**权威 CCF-A / SIGGRAPH / NeurIPS / ICLR / CVPR / EGSR / HPG / Khronos 文献（$\ge 30$ 篇），正文 **36/36 = 100%** 引用，无未引或缺失项。 | ✅ PASS |
| **`PR-10`** | 英文写作与去 AI 腔审计 | 全文主动语态、直切定量数据，AI 高频套话扫描命中 **0 处**，无防御性长难从句。 | ✅ PASS |
| **`PR-11`** | 双环境编译、`\FLIP` 宏与源码规范 | 本地 **TeX Live 2026**（`latexmk -pdf`）**0 Error / 0 undefined citation / 0 severe Overfull `\hbox` (>5pt)**；显式声明 `\usepackage{graphicx}` 与 `\newcommand{\FLIP}{\protect\reflectbox{F}LIP}`；仅使用标准核心宏包 + 内置 `IEEEtran.cls/bst` + `cmtt` 等宽族，**100% Overleaf 兼容**。 | ✅ PASS |
| **`PR-12`** | 数据 100% 可追溯与 `PH3-03/05` 守卫 | 全部图表均由 `uv run python -m py_facet.cli plot --all` 直读 `artifacts/metrics_summary.csv`、`budget_audit.json`、`phase3_parity.json`、`phase3_bench.json` 生成，严格通过 `tests/test_phase4_gate.py` 中的 `PH3-03` 去重与 `PH3-05` Spearman 守卫。 | ✅ PASS |

---

## 2. 工程门禁与开源交付核验（`FR-17`, `FR-18`, `CR-01`–`CR-04`, `NFR-07`）

- **`FR-17` / `IR-03`**：`py_facet/plots/` 与 `py_facet.cli plot --all` 一键复现全部 5 幅 PDF 图、4 张 `.tex` 表与 5 帧 HDRI 材质球。
- **`FR-18` / `DR-04`**：5 帧 $512^2$ HDRI 曲面材质球展示图隔离输出至 `artifacts/renders/showcase/`，绝不混入定量 CSV 均值。
- **`CR-01` / `CR-04`**：`docs/05_guides/Reproducibility_and_Runbook.md`、`LICENSE`（MIT）、根 `README.md` 与 `paper/README.md` 全部就绪；全套回归测试 **`19/19 pytest` PASSED**；`docs/` 全量 Markdown 相对链接零失效。
- **`NFR-07`**：仓库路径与文件名 100% 纯 ASCII，受控代码/产物/文档中零私有用户目录路径泄漏，LaTeX 辅助临时文件由 `.gitignore` 屏蔽清理。
- **`CR-03`**：最终验收版 PDF 已复制归档至外部课程提交区 `FACET_Paper.pdf`，待作者在截止时间前上传超星学习通即可完成全部课程与开源交付。
