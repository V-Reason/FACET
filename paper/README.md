# FACET IEEE Transactions Paper Workspace

本目录为 `FACET` IEEE Transactions 双栏英文论文（$\ge 8$ 页，不设上限）的唯一 LaTeX 源码区。

## 基线约束（摘自 `../docs/01_requirements/SRS.md` `PR-01` ~ `PR-12`）

1. **模板与页数**：已预置官方 `IEEEtran.cls`；单人完成，严格满足 **$\ge 8$ 页双栏（含 References）**，**不设页数上限**，具体最终页数在正式撰写阶段按内容自然确定。
2. **源码规范**：
   - `.tex` 源码严格遵守**一句一行**（空一行分段），方便审校句长、人工去 AI 腔与 Git diff；
   - 所有插图统一存放于 `figures/`（矢量曲线与架构图使用 PDF，渲染放大图使用无损 PNG / 300 DPI PDF）；
   - 所有参考文献统一维护于 `references.bib`（目标 30–35 篇高质量文献）。
3. **双环境编译兼容与必需宏**：
   - **主编译环境**：本地 **TeX Live 2026**（`latexmk -pdf -interaction=nonstopmode main.tex` 或 `pdflatex` + `bibtex`）；
   - **必需导言区宏**：显式声明 `\usepackage{graphicx}` 与 `\newcommand{\FLIP}{\protect\reflectbox{F}LIP}`（对应 SRS `PR-11`）；
   - **云端兼容**：严禁引入 Overleaf 默认镜像缺失的非标宏包，确保整包上传 Overleaf 可零报错直出相同版式。
