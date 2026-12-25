# FACET Phase 4 论文终稿全面深度评审报告（文风去 AI 化、微排版美学与视觉叙事升维）

> **评审对象**：`T:\Open-Source\FACET\paper\main.pdf`（10 页双栏 IEEE Transactions 英文终稿，Commit `6d7827d`）、[main.tex](../../paper/main.tex)、[references.bib](../../paper/references.bib)、5 幅 PDF 插图、4 张自动生成 `.tex` 表格、[Reproducibility_and_Runbook.md](../05_guides/Reproducibility_and_Runbook.md) 及外部提交区英文/中文伴读稿  
> **评审标尺**：**IEEE TVCG / TPAMI / ACM TOG 一区顶刊真人学者写作与排版标准** + 多弱信号“AI 味（*AI tells*）”语言学鉴别框架 + [SRS.md](../01_requirements/SRS.md) (`PR-01`–`PR-12`, `NFR-07`)  
> **评审方法**：10 页高分辨率页面图像逐像素目视审阅 + 沙盒 `pdflatex` 盒模型日志诊断（抓取全部 44 条 `Overfull/Underfull` 警报）+ 140 句正文突发性（Burstiness）与词频指纹统计 + 全文数值 100% 逆向溯源对账 + 新增插图选材定量筛查  
> **评审日期**：2026-12-25  
> **终稿审校裁定**：**`STRONG WORK — POLISH RECOMMENDED BEFORE FINAL SUBMISSION`（综合得分 `8.82 / 10`；工程底座与实验硬核度远超本科课程大作业上限、甚至具备冲击图形学/系统工作坊的实证厚度；但当前文稿存在显著的“软件工程规格书编号泄漏 + RLHF 防御性自证 + 局部图表穿线/口径瑕疵”，且缺少直接展示“切线法线病灶→GGX 放大”与“RQ2 物理损失定性恢复”的核心机制图。按本报告三阶清单打磨 1–1.5 小时，即可脱胎换骨为真正发表级质感）**

---

## 1. 评审总览与终稿七维出版质量评分卡

### 1.1 七维出版级审稿评分卡（满分 10 分）

| 审稿维度 | 得分 | 评级 | 核心审稿定性 |
| :--- | :---: | :---: | :--- |
| **1. 科学立意与实验硬核度** | **9.8 / 10** | 顶刊级 | 320 次等码率训练 + 原生 Vulkan 1.4/Slang + `VK_NV_cooperative_vector` 稳态满频实测，完整闭环贴图域、非线性微表面着色域与硬件延迟域，绝非空壳论文。 |
| **2. 规格书/代码黑话隔离度** | **6.8 / 10** | **最高危红旗** | 全文及图表残留 **30 处**未定义的软件工程内部编号（`IR-01/02`、`NFR-02/03`、`DR-03`、`FR-18`、`SSOT`、`P0/P1`）及原始仓库目录/函数名，且滥用 **218 次 `\texttt{...}`**，导致学术论文带有强烈的“Agent 规格书 + 代码 README”拼贴感。 |
| **3. 学术文风与“去 AI 味/防御感”** | **7.6 / 10** | **需重点润色** | 虽无 `delve/tapestry` 等低级违禁词，但暴露出明显的 **RLHF 优等生防御性自证**（`honestly left blank`、4 次强调 `zero-validation-error`、11 处 `strictly/explicit`、`well-understood`）、低句长突发性（Related Work `CV=0.375`）、`15.7%` 句子拖带 `,-ing` 分词尾句及“三段式”机械复读。 |
| **4. 双栏微排版与盒模型健康度** | **8.2 / 10** | 良好 | 沙盒重编译捕获 **1 处 `Overfull \hbox (4.85pt)`**（式 2 挤落编号）、**38 处 `Underfull \hbox`（含 15 处 `badness 10000` 空白河，以第 3 页左栏行内公式撕裂最刺眼）**，以及 **第 8 页“三图一表扎堆”**（浮动体占 ~78% 版面、`Fig. 5` 与 `Table III` 跨两节滞后漂移）。 |
| **5. 现有图表微观严谨度** | **8.4 / 10** | 良好 | 配色（Okabe-Ito 盲友色板）与信息密度出色；但捕获 **`Fig. 4(c)` 辅助线穿字 + 子图刻度压死外框横轴**、**`Fig. 5` 静默漏绘 `SIREN`**、**`Fig. 1` 75° 单视角热力图误贴 8 视角均值白字**、**`Table I` 数学逗号空格（`20, 852`）**及 **`Fig. 2` 纯 ASCII 伪符号**。 |
| **6. 视觉叙事表现力与图谱完整度** | **8.3 / 10** | 有大提升空间 | 现有 5 幅图偏重宏观曲线与重打光终态，**全文竟无一张解码切线法线贴图 `(n+1)/2` 或法线角误差图**，且 Section IV-B（RQ2）零插图。**新增 2 幅物理机制图**将使视觉说服力产生质的飞跃。 |
| **7. 数据/代码/文献一致性** | **9.4 / 10** | 优秀 | 核心实验数值与 CSV/JSON 真源 99.9% 逐位吻合，36 篇引文 100% 真实有效；仅捕获 **2 处事实/口径笔误**（`Fourier-MLP` 实为 **`ReLU`** 却误写为 `GELU`；`Grid-KAN` 6 bpp 网格 `Table I` 为 `255` 而正文写 `256`）与 **1 处符号重载**（$\hat{\mathbf{n}}$）。 |
| **加权综合得分** | **8.82 / 10** | **推荐精修终稿** | **对仓库内现有自检表 [Phase4_Paper_Submission_Audit.md](Phase4_Paper_Submission_Audit.md) 的客观纠偏**：该自检表对硬性门禁（页数、引文数、编译零报错）核验准确，但将文风与图表微观排版盲目判为“0 瑕疵”，忽略了上述规格代号泄漏与版面穿线问题。 |

---

## 2. 最高危红旗清剿：工程规格书与代码仓库内部代号跨界泄漏台账

在同行评审中，未加定义的需求追踪编号（`FR/IR/NFR/DR`）与排期优先级代号（`P0/P1`）一旦出现在期刊正文或架构图中，审稿人会立即意识到稿件脱胎于自动化软件工程流水线。全仓共检出 **30 处跨界泄漏**，必须按以下标准一次性剥离：

| 泄漏类型 | 具体位置（文件与行号） | 当前原文 / 图面文字 | 问题定性 | 规范学术语言替换方案 |
| :--- | :--- | :--- | :--- | :--- |
| **SRS 需求编号进插图** | [figures.py](../../py_facet/plots/figures.py) `L265, L285, L292–294`（第 4 页 **Fig. 2**） | `.facet (IR-01)`、`FP16 -> FP32 Barrier (NFR-02)`、`8 Analytic Views (DR-03)`、`vkCmdWriteTimestamp2 (NFR-03)`、`Layer 1 & 2 Parity + SSOT CSV`、`544-Row IR-02` | `IR/NFR/DR` 与 `SSOT` 属软件工程内部术语，正文零定义。 | 改为：`64-Byte .facet Binary`、`FP16 → FP32 Precision Barrier`、`8 Analytic Views (15°–80°)`、`vkCmdWriteTimestamp2 Profiling`、`Cross-Stack Parity & Unified CSV`、`544-Row Benchmark Log`。 |
| **SRS 需求编号进图注** | [main.tex](../../paper/main.tex) `L210`（第 7 页 **Fig. 3** 图注） | `Leftmost column shows isolated \texttt{FR-18} HDRI curved-sphere overviews;` | 极其扎眼的规格书编号残留。 | 改为：`Leftmost column shows isolated HDRI environment-lit sphere previews;` |
| **项目管理优先级 `P0/P1`** | `main.tex` `L175, L186, L217, L240`；`figures.py` `L255`；`table1/2.tex` 表注 | `As a P1 same-family collision control`、`240 P0 + 48 P1 main matrix`、`Only P1 \texttt{HashGrid}`、`HashGrid (P1 SSBO)` | `P0/P1` 是敏捷排期术语，非学术实验分组。 | 统一删除 `P0/P1`：分别改为 `As a same-family hashed control`、`288 main-matrix runs`、`Only HashGrid`、`HashGrid (Hashed SSBO)`。 |
| **源码路径/函数开关进正文** | `main.tex` `L123, L152, L157–158, L188, L195, L262` | `\texttt{py\_facet}` / `\texttt{vk\_facet}`、`\texttt{affine\_p01\_p99}`、`\texttt{force\_dielectric}`、`\texttt{showcase/}`、`\texttt{m01\_blue\_metal\_plate}` | 将内部包名、数据清洗开关与长下划线文件名当作学术概念叙述，且长下划线不可断行直接诱发 TeX 空白河。 | 仅在 Sec. III 开篇括注一次实现栈名称；数据清洗改写为 `an affine [1st, 99th]-percentile roughness remapping` 与 `enforcing zero metallicity ($m{=}0$)`；材质统一用 `m01 (blue metal plate)`、`m05 (brick floor)`、`m15 (brushed steel plate)`。 |
| **`\texttt{...}` 等宽体泛滥** | `main.tex` 全文共 **218 处** | `\texttt{Multi-Scale Grid}` (25 次)、`\texttt{BCn-Mip}` (20 次)、`\texttt{Isotropic Texture MSE}`、`\texttt{High-Freq Hard}` 等 | 打断衬线阅读质感，与 `Table I–IV` 正体方法名冲突，且禁止连字符断词引发 15 处 `badness 10000`。 | **立下唯一字体铁律**：所有模型名（Multi-Scale Grid, Fourier-MLP, BCn-Mip 等）、材质类别名、损失函数名一律改用**标准罗马正体**（与 Table I–IV 完全统一！）；仅 Vulkan API/扩展名、着色器类型与文件后缀（`\texttt{VK\_NV\_cooperative\_vector}`, `\texttt{VkImage}`, `\texttt{SSBO}`, `\texttt{.facet}`）保留 `\texttt`，预计从 218 处降至 **~28 处**！ |

---

## 3. 深度去“AI 味”与去“防御性自证”语言学专项审校

遵循现代语言学对 *AI tells* 的界定——**拒绝死板删除破折号或故意制造语病的“反 AI 洁癖”**，重点拆除大语言模型在 RLHF 对齐下形成的**“抢先自证清白”“高频宏大套词”“低句长突发性与三段式模具”**三重叠加弱信号。

### 3.1 全文句法突发性（Burstiness）与生成指纹实测数据
对 `main.tex` 全部 **140 个正文句子**（剔除公式与图表环境）做定量统计：
- **局部低突发性（匀速念经感）**：`Related Work` 21 句均长 `24.48 ± 9.17` 词（**变异系数 `CV = 0.375`**），`Abstract` 8 句均长 `25.25 ± 10.53` 词（`CV = 0.417`），`Introduction` 19 句均长 `29.26 ± 12.32` 词（`CV = 0.421`）——句长高度集中在 22–32 词区间，缺少短促有力的 8–12 词论断句来制造节奏呼吸。
- **`,-ing` 伴随/结果分词尾句高频出现**：全篇 `140` 句中多达 **22 句（`15.7%`，每 6.4 句即出现一次）** 采用 `..., forcing / leaving open / delivering / allowing / converging / offering / eliminating / bringing / yielding / proving / stalling ...` 的英式大模型高频拖尾结构。
- **列表模具化（5/9 处三段式）**：全篇 9 个 `itemize/enumerate` 中有 **5 个严格凑成 3 点**（3 RQs、3 Contributions、3 Width Ablations、3 Limitations、3 Rules），尤其 Sec. IV-C2 宽度消融三行全部套用 `$W{=}X$: 数字 — 长破折号评语` 同一模具；且括号数字串 `(7/8 methods p > 0.05)`、`12.0%`、`13.0×–15.4×`、`0.149–0.178 ms` 在摘要、贡献、正文、结论中**原样复读 4 遍**。

### 3.2 RLHF 防御性自证（Defensive Phrasing）与失准词汇逐条清退单

| 病灶类别 | 行号 | 原文片段 | 违和感剖析 | 地道克制改写 |
| :--- | :---: | :--- | :--- | :--- |
| **情感化自证** | `L176` | `12.00 bpp is honestly left blank (---).` | `honestly` 是极其典型的口语化“我没作弊”自证副词。 | `12.00 bpp is omitted (---) because power-of-two mipmaps cannot realize intermediate rates.` |
| **说教式开篇** | `L122` | `A credible benchmark requires five explicit pillars: task formulation...` | 教科书式先给审稿人上课什么是“可信基准”，再暗示自己全满足。 | 直接删去说教帽，用一句话亮出五模块结构（见第 4 节改写稿）。 |
| **底线当卖点** | `L83, L193` + `Fig.2` + `Tab.IV` | `zero-validation-error C++20 Vulkan...`（全文重复 **4 次**） | Vulkan 验证层零报错是工程及格线，写进学术贡献2与表题显得心虚。 | 仅在 Sec. III-D 实验实现段保留一句 `verified under Khronos validation layers`；从 Contribution 2、Fig. 2 和 Table IV 标题移除。 |
| **防杠精副词堆砌** | 全文 **11 处** | `strictly matched`、`strictly equal`、`isolated strictly`、`shaded strictly`、`explicit pillars/questions/barrier` | 靠高频副词声明“我很严谨”，反而显得机械紧绷。 | 砍掉 70% 以上的 `strictly` / `explicit`（如 `equal disk bitrates`、`shaded in FP32`、`three research questions`）。 |
| **安抚式托词** | `L152, L158, L195` | `well-understood ... tail`、`documented affine quantile calibration`、`never enter quantitative CSV metrics`、`zero disk Iso-bpp inflation` | `well-understood` 像掩饰 bug 的托词；`documented` 冗余；`never enter CSV` 像财务审计报告。 | 改为 `an expected ... tail arising from...`、`an affine [1st, 99th]-percentile calibration`、`reserved for qualitative sphere previews (Fig. 3)`、`without changing serialized file size`。 |
| **LLM 肌肉记忆句** | `L298, L325, L281` | `Our measurements reconcile ML approximation theory with GPU microarchitecture.` / `we distill three actionable engineering selection rules` / `makes the trade-off sharper still:` | `reconcile X with Y` 与 `distill actionable rules` 是 GPT/Claude 标志性总结套话。 | 直接用物理因果开篇 Discussion；结论改为 `These findings suggest three practical guidelines for real-time material pipelines:`；`clarifies how decoder width trades fidelity for latency:`。 |
| **词汇双向混用与过度断言** | `L53, L65, L280`；`L263`；`L309` | `collapses` 既形容 `Fourier-MLP` 质量崩塌又形容 `CoopVec` 延迟下降；4 材质消融写 `proving that...`；`Three specific boundaries bound...` | 同一强动词褒贬混用；小样本忌用 `proving`；`boundaries bound` 同根词生硬重复；`Silicon-*` 出现 7 次略显浮夸。 | 第 280 行延迟改为 `cuts` 或 `reduces`；`proving` 改为 `indicating`；第 309 行改为 `Three scope choices bound our conclusions:`；多数 `Silicon` 换回朴实的 `Hardware` / `GPU`。 |

---

## 4. 关键章节“真人一区顶刊风”逐段对照改写稿（Before → After，可直接替换）

以下改写严格保持所有实验事实与引文不变，重点注入**长短句交替的呼吸感（提高 Burstiness）**、拔除全部工程编号与防御副词，并消解机械“三段式”列表：

### 4.1 Abstract（精修后 197 词，严格落入 `190–220` 词区间，句长错落 `13–34` 词）
> **Before 问题**：含 `audits`、`strictly matched`、两处 38 词并列长句，且提前透支过多细碎括号。  
> **After 推荐定稿**：
```latex
\begin{abstract}
Real-time physically based rendering (PBR) depends on multi-channel surface maps whose memory footprint scales quadratically with resolution.
Learned coordinate networks compress these assets beyond fixed-rate block codecs, yet machine learning studies typically score reconstructions with 2D pixel PSNR.
That metric ignores both nonlinear microfacet shading and fragment-shader execution cost.
We introduce \textbf{FACET}, a dual-stack benchmark pairing PyTorch quantization-aware training with a native C++20 Vulkan~1.4/Slang fragment evaluator across six function approximation families and two block compression anchors (desktop BCn-Mip and offline ASTC-Var) at equal disk bitrates (1.50, 6.00, and 12.00\,bpp).
Evaluated across 16 stratified $1024^2$ materials under eight analytic FP32 Cook-Torrance GGX lighting conditions, 2D albedo PSNR fails to predict relit perceptual error (\FLIP): seven of the eight methods show no statistically significant rank correlation ($p > 0.05$).
Training with a balanced physics-guided relighting loss reduces \FLIP\ by up to 12.0\% on smooth, capacity-limited models, separating objective mismatch from architectural inductive-bias ceilings.
On an RTX~4060 Laptop GPU at 1080p, \texttt{VK\_NV\_cooperative\_vector} speeds up TMU-backed Multi-Scale Grid decoding by $13.0\times$--$15.4\times$ to 0.149--0.178\,ms, approaching fixed-function BCn-Mip latency (0.144\,ms) while improving relit PSNR by $+2.67$\,dB and LPIPS by $2.55\times$.
\end{abstract}
```

### 4.2 Section I 结尾：Research Questions 引句与三点贡献（去 `Silicon` 营销腔与 `zero-validation-error` 自证）
```latex
To bridge these perspectives, \textbf{FACET} (\emph{Fidelity of Appearance, Compression, and Execution on Tensor-shaders}) addresses three research questions:
% [RQ1-RQ3 中仅需将 RQ1 "strictly matched" -> "equal", RQ3 "Silicon-Level" -> "Hardware-Aware"]

Our main contributions are:
\begin{enumerate}
\item \textbf{Quantifying the Texture--Shading Disconnect:} Across 16 stratified PBR assets, six neural function families, and two block codecs, we show that 2D albedo PSNR is statistically uncorrelated with relit \FLIP\ for seven of eight methods ($p > 0.05$), and trace each paradigm's failure mode through the GGX microfacet operator.
\item \textbf{Dual-Stack Iso-bpp Benchmark:} We release a single-GPU reproducible pipeline linking PyTorch STE quantization-aware training to a native C++20 Vulkan~1.4/Slang fragment renderer via a compact 64-byte CRC32 \texttt{.facet} binary format with verified cross-stack numerical equivalence.
\item \textbf{Hardware-Measured Rate--Fidelity--Latency Frontier:} By profiling scalar FP16 ALU, fixed-function BCn-Mip TMUs, and \texttt{VK\_NV\_cooperative\_vector} fragment shaders at 1080p, we show that hardware-filtered Multi-Scale Grid decoding reaches 0.149--0.178\,ms---$2.57\times$--$3.04\times$ faster than prime-hashed \texttt{SSBO} lookup---while surpassing BCn-Mip in relit quality.
\end{enumerate}
```

### 4.3 Section III 开篇、`III-B` 数据校准与 `III-C` 模型描述（去说教帽、修 **`ReLU`** 事实错误、去 `P0/P1` 与 `honestly`）
```latex
% Section III opening (replaces "A credible benchmark requires five explicit pillars...")
Fig.~\ref{fig:arch} overviews the \textbf{FACET} pipeline, which decouples offline PyTorch training (\texttt{py\_facet}) from native C++20 Vulkan~1.4/Slang fragment evaluation (\texttt{vk\_facet}) across standardized tasks, stratified materials, shading metrics, fixed budgets, and hardware codec baselines.

% Section III-B item 1 & closing paragraph (natural prose without function/folder slugs)
\item \textbf{Low-Roughness Metal (m01--m04):} Smooth and brushed metal plates ($\bar{m} \ge 0.90$, $r \in [0.08, 0.35]$) that produce narrow GGX specular lobes. Asset m01 (blue metal plate) retains its native roughness map, whereas three originally matte industrial scans (m02--m04) undergo an affine [1st, 99th]-percentile remapping into $[0.08, 0.35]$ that preserves micro-scratch structure under sharp reflections.
...
All normal maps follow the OpenGL $+Y$ convention (converting DirectX $-Y$ inputs and checking directional sphere shading for inverted relief), and pure dielectric categories enforce zero metallicity ($m{=}0$) to suppress scanner noise.
Two CC0 equirectangular HDRIs are reserved for qualitative sphere previews (Fig.~\ref{fig:qualitative}) and excluded from quantitative benchmarks.

% Section III-C (CRITICAL FIX: GELU -> ReLU; remove P1 & "honestly left blank")
\item \textbf{Global Spectral MLPs:} Fourier-MLP ($L{=}10$ dyadic sin/cos frequencies + 4-hidden-layer ReLU MLP in FP16)~\cite{tancik2020fourier} and SIREN ($\omega_0{=}30$, 4-hidden-layer sinusoidal MLP in FP16)~\cite{sitzmann2020implicit}.
...
As a same-family collision control, HashGrid matches total serialized bytes and decoder width using an 8-level prime-hashed UINT8 table~\cite{muller2022instant} sampled via 4-tap manual bilinear interpolation from \texttt{SSBO}.
\item \textbf{Hardware Block Codecs:} Desktop BCn-Mip encodes BC7 (sRGB albedo, bound as \texttt{VK\_FORMAT\_BC7\_SRGB\_BLOCK}), BC5 (normals), and $2{\times}$BC4 (roughness, metallic) via Compressonator (\texttt{-Quality 1.0}) with linear-space Lanczos-3 downsampling and normal re-normalization at $256^2$ (1.50\,bpp), $512^2$ (6.00\,bpp), and $1024^2$ (24.00\,bpp); 12.00\,bpp is omitted (\texttt{---}) because power-of-two mipmaps cannot represent intermediate bitrates.
```

### 4.4 Section IV-C2 宽度消融（打破机械长破折号三段式列表，化为高密度分析自然段）
```latex
Enabling \texttt{VK\_NV\_cooperative\_vector} reduces Multi-Scale Grid ($W{=}32$) latency by \textbf{$13.03\times$--$13.15\times$} to \textbf{0.1772--0.1792\,ms} across 1.50--12.00\,bpp (0.211--0.216 cycles/texel).
Varying the TinyMLP width across the four representative materials (Fig.~\ref{fig:pareto}(c), inset) pinpoints the latency--quality knee.
Shrinking the decoder to $W{=}16$ cuts pass time from 0.7178 to \textbf{0.1492\,ms} ($4.81\times$ speedup, $+146$\,B VRAM; 33.09\,dB Relit PSNR, 0.0473 \FLIP), landing within $4.8\,\mu\text{s}$ of 6\,bpp BCn-Mip (0.1444\,ms) and outrunning native $1024^2$ 24\,bpp BCn-Mip (0.1546\,ms).
At $W{=}32$, latency remains sub-0.18\,ms while gaining $+0.56$\,dB Relit PSNR (33.65\,dB, 0.0458 \FLIP) for just $+114$\,B of converted weight padding.
Doubling width further to $W{=}64$ achieves the highest tensor speedup ($6.4587 \to \mathbf{0.4204}\,\text{ms}$, $15.37\times$), yet more than doubles frame cost for a marginal 0.0005 \FLIP\ gain (0.0453).
```

### 4.5 Section V Discussion 开篇、`V-B` Limitations 与 Section VI Conclusion（去宏大空话、去数字复读）
```latex
% Section V-A opening (replaces "Our measurements reconcile ML approximation theory with GPU microarchitecture.")
The performance gap across paradigms stems directly from the spatial statistics of PBR maps and how GPUs fetch memory.
Surface appearance maps are piecewise-smooth fields punctuated by sharp local transients---scratches, mortar joints, and rust borders---that pass through a steep microfacet nonlinearity.

% Section V-B opening (fixes "Three specific boundaries bound..." & converts or tightens prose)
\subsection{Limitations}
Three scope choices bound our conclusions.
First, quantitative scoring evaluates a single 1:1 orthographic $1024^2$ level to isolate reconstruction error from rasterization aliasing; continuous camera-distance LOD streaming and anisotropic neural mipmaps~\cite{kuznetsov2021neumip,vaidyanathan2023random} remain outside our protocol.
Second, we restrict shading to the standard 7-channel isotropic metallic-roughness GGX model, excluding anisotropic tangent fields, clearcoat layers, iridescence, and subsurface transport that could demand wider decoders.
Third, all shader timings come from an Ada Lovelace discrete laptop GPU (RTX~4060) with native BCn and cooperative vectors; mobile tile-based GPUs with dedicated ASTC silicon and strict millijoule-per-frame budgets warrant separate SoC profiling.

% Section VI Conclusion (cuts verbatim 4th-time number repetition; replaces "distill three actionable rules")
\section{Conclusion}
\label{sec:conclusion}
\textbf{FACET} benchmarks six machine learning coordinate representations against desktop BCn-Mip and offline ASTC-Var across matched storage budgets, \texttt{FP32} Cook-Torrance GGX relighting, and native Vulkan~1.4 fragment shaders.
Our experiments establish three findings: 2D albedo PSNR is an unreliable proxy for relit appearance because micro-normal and roughness errors amplify nonlinearly in specular lobes; balancing first-order normal supervision with bounded sRGB relighting mitigates objective mismatch in smooth models without lifting architectural capacity ceilings; and pairing hardware-filtered \texttt{VkImage} feature pyramids with \texttt{VK\_NV\_cooperative\_vector} brings neural decoding down to fixed-function BCn latency while avoiding the uncoalesced \texttt{SSBO} gather bottleneck of spatial hashing.

These findings translate into three practical guidelines for real-time rendering pipelines:
\begin{itemize}
\item \textbf{Default Real-Time Choice (1.5--6\,bpp):} Use \texttt{VkImage}-backed Multi-Scale Grid with Cooperative Vectors at $W{=}32$ (0.178\,ms, 15.4\% lower \FLIP\ than BCn-Mip) or $W{=}16$ (0.149\,ms) when sub-0.2\,ms fragment budgets and speckle-free highlights are required.
\item \textbf{High-Bitrate Hero Assets ($\ge 12$\,bpp):} Reserve HashGrid ($W{=}32$, 0.460\,ms) for budgets above $\sim 10$\,bpp, where large tables suppress hash collisions enough to justify $2.6\times$ higher fragment cost and $5.3\times$ slower encoding.
\item \textbf{GPUs Without Cooperative Vectors:} Avoid inline scalar MLPs ($>2.3$\,ms) and spline edge decoders (Grid-KAN, 3.05\,ms) in primary G-buffer passes; retain hardware BCn-Mip (0.144\,ms) or restrict non-tensor neural shaders to lightweight Local 2D-RBF (0.191\,ms) trained with physics-guided supervision on diffuse surfaces.
\end{itemize}
```

---

## 5. IEEE 双栏微排版、盒模型警告与浮动体锚点重排方案

沙盒重编译 `main.log` 共检出 **44 条排版盒模型警告**（1 条 `Overfull \hbox`、38 条 `Underfull \hbox`、5 条 `Underfull \vbox`，BibTeX 警告 `0` 条）。根因与一步到位的修法如下：

1. **修复第 3 页右栏 `Eq. (2)` `Overfull \hbox (4.85pt)`（公式过宽把编号 `(2)` 挤到下一行）**：
   - 将 `main.tex:166` 中的冗长下标 `B_{\mathrm{grid/centers}}` 精简为 `B_{\mathrm{grid}}`（并在紧接句子中说明含 RBF 核参数），公式立即可回缩 ~14 pt，编号 `(2)` 完美归位同行右侧！
2. **修复第 3 页左栏 ~1 cm 字距空白河（`L138–139`, `badness 10000`）**：
   - 原文将不可断行的长数学盒 `$\hat{\mathbf{n}} = \mathrm{normalize}(n_x, n_y, \sqrt{\max(0, 1 - n_x^2 - n_y^2)})$` 嵌在行内；
   - **修法**（同时消除 $\hat{\mathbf{n}}$ 符号重载！）：改为 `After reconstructing $n_z = \sqrt{\max(0, 1 - n_x^2 - n_y^2)}$ and unit normal $\mathbf{n} = \mathrm{normalize}(n_x, n_y, n_z)$ in FP32, the outgoing radiance $L_o$...`，空白河瞬间消失！
3. **消除其余 30+ 处 `Underfull \hbox`**：执行第 2 节的“`\texttt` 从 218 处减至 ~28 处”后，普通正体单词自动恢复 `microtype` 连字符断词能力；对极少数必须保留的长 API 名（如 `\texttt{vkCmdConvert\-CooperativeVector\-MatrixNV}`）插入可选断词符 `\-` 或使用 `\allowbreak`。
4. **根治第 8 页“三图一表扎堆”与跨两节滞后漂移**：
   - **现状病灶**：`\input{tables/table3_ablation}` 放在了 Sec. IV-B 中段，`Fig. 4` 与 `Fig. 5` 放在了 Sec. IV-A 中后段，结果 LaTeX 双栏队列堵塞，把 `Fig. 4`、`Fig. 5`（属于 IV-A！）和 `Table III`（属于 IV-B！）全部推迟堆积到 **第 8 页**（Sec. IV-C），导致第 8 页近 80% 是图表且 `Underfull \vbox (badness 10000)`。
   - **锚点前移排布法**：① 将 `\input{tables/table1_budget}` 提至 Sec. III-B 末尾，使其稳落 **第 4 页**或第 5 页顶；② 将 `Fig. 3` 提至 Sec. IV-A 首段后（稳落 **第 6 页或第 7 页顶**）；③ 将单栏 `Fig. 5` 紧贴 Sec. IV-A1 末尾（落在 **第 6 页单栏**，不再跨节漂移至第 8 页！）；④ 将 `Table III` 提至 Sec. IV-B 首段 `Eq. (3)` 之前（稳落 **第 7 页右栏**）；⑤ 将跨栏 `Fig. 4` 置于 Sec. IV-C 开头（独占 **第 8 页顶部**，下方双栏自然排满 Sec. IV-C 正文！）；⑥ 第 10 页参考文献将 `\IEEEtriggeratref{19}` 调为 `18`（左 18 右 18 绝对对称）。

---

## 6. 现有图表（`Fig. 1–5` & `Table I–IV`）微观硬伤与数据/符号一致性逐项精修单

经自动化脚本逐位核验与视觉复查，列出全部 **12 项微观修补指令**（均可在 `py_facet/plots/` 与 `main.tex` 中几分钟内精确修完）：

1. **`Fig. 1`（第 1 页）75° 单视角局部误差图与 8 视角全图均值口径错位 + 截断轴视觉夸大**：
   - **实锤数据**：[figures.py:134](../../py_facet/plots/figures.py) 在 `v6_grazing_75` 单视角 $256^2$ 裁剪误差图右下角贴的白字 `0.062 / 0.134 / 0.059`，实为 **8 视角全图均值**（与下方柱状图重复）。我们实测该 `75°` 裁剪窗内的真实单视角 `\FLIP` 分别为：**`BCn-Mip = 0.084`、`Fourier-MLP = 0.180`、`MS-Grid = 0.070`**（掠射角下 `MS-Grid` 领先 `BCn-Mip` 达 **`-17.4%`**，视觉反差比 8 视角均值 `-4.8%` 更震撼！）。**修法**：中排热力图白字改为真实的 `75°` 裁剪区 `\FLIP`（`0.084 / 0.180 / 0.070`）并注明 `Crop FLIP`，下方保留 8 视角全图指标；同时左下 `Albedo PSNR` 横轴改为从 `0` 起绘或添加双斜杠断轴标记 `//`（或改绘圆点棒棒糖图），杜绝“截断纵轴夸大柱长”质疑。
2. **`Fig. 2`（第 4 页）纯 ASCII 伪数学符号升级**：除清除第 2 节指出的全部 `(IR-01)` 等编号外，将框内 `<= +/-1%`、`CV <= 1.26%`、`7->8 Pad`、`FP16 -> FP32`、`c/(1+c) -> IEC sRGB`、`n_z`、`alpha` 全部替换为 Matplotlib 规范 Unicode/LaTeX 符号（`≤ ±1%`、`→`、`$n_z$`、`$\alpha$`）。
3. **`Fig. 3`（第 7 页）色条贴边与首行暗部对比度**：左下 `FLIP` 水平色条与 `m13` 缩略图底边零间距紧贴，在 `figures.py:399` 将 `cax` 纵坐标下移 `0.10` 留出呼吸空间；首行 `m02` 金属局部偏暗，可考虑换用高光对比更锐利的同组 `m04_corrugated_iron_02`（`BCn` vs `MS-Grid` `\FLIP`: `0.191` vs `0.067`！）或在图注说明低漫反射金属特性。
4. **`Fig. 4(c)`（第 8 页）严重文字穿线与右下 Inset 刻度压框**：
   - `1 ms` 绿虚线穿过 `Local 2D-RBF` / `HashGrid CV` / `MS-Grid CV` 文字，`60 FPS` 红虚线穿过 `Fourier-MLP` / `Grid-KAN` 文字 → 为所有散点文本标注统一加上半透明白底晕圈 `bbox=dict(boxstyle="round,pad=0.10", facecolor="white", edgecolor="none", alpha=0.82)` 并微调偏移；
   - 右下角 `MS-Grid CV` 内嵌子图（Inset）底部刻度 `0.2 / 0.4` 直接压死在外框主横轴线上，`W=16` 紧贴子图左框 → 将 `inset_axes` 的 `loc="lower right"` 改为手动 `bbox_to_anchor=(0.56, 0.14, 0.41, 0.35)` 抬离底轴，横轴范围扩为 `(0.09, 0.50)`。
5. **`Fig. 5`（第 8 页）静默漏绘 `SIREN`**：[figures.py:631](../../py_facet/plots/figures.py) 的 `plot_models` 列表漏写了 `"SIREN"`（仅画了 7 根柱），补回 `"SIREN"`（并将顶部图例设为 `ncol=4` 两行整齐排列）使全 8 类方法 100% 完整对齐！
6. **`Table I`（第 5 页）数学模式千分位逗号多余空格**：[tables.py:86](../../py_facet/plots/tables.py) 中 `$T{{=}}{t:,}$` 在数学模式下直接输出普通逗号，被 TeX 渲染为 `20, 852` / `125, 695` / `325, 381` → 改为 `{t:,}`.replace(",", "{,}")，消除多余空格。
7. **`Grid-KAN` 6.00 bpp 分辨率不一致**：`Table I`（源自 `budget_audit.json` 真值）为 **`255²×12`**，而正文 `main.tex:239` 误写为 `$G{=}256{\to}362$` → 正文修正为 **`$G{=}255{\to}362$`**。
8. **`ASTC-Var` 省略档位说明**：正文与 `Fig. 4(a)` 绘制了 `ASTC-Var` 全部 4 档（`2.67, 6.00, 10.67, 24.00 bpp`），`Table I/II` 仅展示对齐主档位的 `6.00` 与 `24.00 bpp` → 在 `Table I/II` 表注补半句：`Intermediate ASTC-Var tiers ($12{\times}12$ at 2.67\,bpp, \FLIP\ 0.0677; $6{\times}6$ at 10.67\,bpp, \FLIP\ 0.0364) appear in Fig.~4(a).`（也可将 `ASTC-Var` 整行数值设为斜体以视觉区分离线移动参考基线）。
9. **`Table II`（第 6 页）`Scalar (ms)` 列头混入硬件 TMU**：`BCn-Mip`（`0.1444 ms`）运行在固定功能 TMU 而非标量着色器，将列头 `Scalar` 改为 **`Scalar/TMU`** 更严谨。
10. **`Table III`（第 8 页）未舍入差值 $\Delta$ 说明**：如 `28.56 → 28.80` 对应 $\Delta = \mathbf{+0.23}$（实为 `28.7968 - 28.5642 = +0.2326`），表注补一句 `$\Delta$ is computed prior to two-decimal rounding.` 即可彻底免除算术质疑。
11. **`Eq. (1)` 与 `Eq. (3)` 中 $\hat{\mathbf{n}}$ 符号重载冲突**：`Eq. (1)` 用粗体无帽 **$\mathbf{n}$** 表示单位法线，把尖帽 `^` 专属留给 `Eq. (3)` 中的网络预测值（$\hat{\mathbf{a}}_{\mathrm{lin}}, \hat{\mathbf{n}}, \hat{r}, \hat{m}, \hat{I}_{\mathrm{sRGB}}$），全篇符号体系即 100% 正交自洽。
12. **首页悬空仓库脚注**：`main.tex:27` `available in the FACET repository.` 缺少链接或开源状态说明 → 附上真实 GitHub 仓库 `\url{https://github.com/...}`（或若尚未公开推远端，写明 `Code, benchmark manifests, and evaluation scripts are included in the supplementary FACET repository.`）。

---

## 7. 视觉表达升维设计蓝图：为什么强烈建议“修 5 增 2”？

针对您提出的**“是否需要增加更多图片提升视觉表达？”**，我们的明确审稿意见是：**非常需要，且不宜盲目凑数，而应精准新增 2 幅高信息密度的“物理机理与消融定性”插图（从 5 图升级为 7 图，总篇幅自然舒展至 10.5–11 页双栏，`SRS v1.1.3` 无页数上限）**。

### 7.1 现有视觉链条的两大断层
目前 5 幅图中，读者只能看到“最终重打光出来的 RGB 图和 FLIP 误差图”，却**看不见中间的物理桥梁**：
1. **断层一（RQ1 缺“病因解剖图”）**：论文核心论点是“2D 反照率看着差不多，但微表面切线法线的高频失真（块模糊、正弦周期振铃、哈希冲突麻点）被 GGX 高光瓣指数级放大”——然而全篇**竟然没有展示过哪怕一张解码后的切线空间法线贴图 `(n+1)/2` 或法线角误差热力图（°）**！
2. **断层二（RQ2 缺“疗效对比图”）**：Section IV-B 整节只有 `Eq. (3)` 和 `Table III` 数字，没有任何视觉画面展示 `PhysHybrid` 到底如何把散裂的高光与模糊的砖缝救回来。

### 7.2 强烈推荐新增的 2 幅高冲击力插图精确设计规格（已从 SSOT 筛出最佳实测素材）

#### 🔥 新增图 A（置于 Section IV-A，跨栏或紧凑单栏）：`Channel-to-Shading Error Propagation Anatomy @ 6.00 bpp`
- **最佳实测选材（经全矩阵 16 材质筛查）**：
  - **案例 1（反照率倒挂 + 硬表面边缘）— `m08_coral_stone_wall`**：`BCn-Mip` 的 2D Albedo PSNR 比 `Multi-Scale Grid` **高出 `+2.98 dB`**，但切线法线角误差从 `5.88°` 恶化至 **`8.77°`（`+2.89°`）**，重打光 `\FLIP` 恶化 `+35.5%`（`0.0988` vs. `0.0729`），`HashGrid` 也暴露出 `0.0820` 哈希噪点！
  - **案例 2（光滑金属镜面放大 + SIREN 周期振铃）— `m04_corrugated_iron_02`（或 `m01_blue_metal_plate`）**：在 `m04` 上，`SIREN` 在平坦金属面上产生肉眼极其震撼的**全局正弦波纹伪影**（LPIPS `0.284` vs. `MS-Grid` `0.056`，差 **`5.1×`**！），而 `BCn-Mip` $512^2$ 下采样法线阶梯使掠射高光崩坏（`\FLIP` **`0.1907` vs. `0.0666`，差 `2.86×`**！）。
- **版式结构（3 行 × 6 列：`GT | BCn-Mip | SIREN | Local 2D-RBF | HashGrid | Multi-Scale Grid`）**：
  - **第 1 行**：`Decoded sRGB Albedo`（视觉几乎一模一样，直观建立“2D 像素指标失明”的悬念）；
  - **第 2 行**：`Decoded Tangent Normal Map (0.5*n + 0.5)` + 右下角嵌法线角误差热力小窗（瞬间肉眼看清：`BCn` 马赛克阶梯、`SIREN` 水波纹振铃、`RBF` 各向同性糊成一片、`HashGrid` 椒盐哈希麻点、`MS-Grid` 干净锐利！）；
  - **第 3 行**：`Grazing-Angle FP32 GGX Relit Crop`（亲眼目睹第 2 行的微小法线病灶如何在高光区爆炸成严重视觉伪影）。
- **代码复用成本极低**：100% 复用 `py_facet/plots/render_showcase.py` 已有的 `decode_method_textures()`、`compute_normal_angle_map_deg()` 与 `render_analytic_view()`，仅需 ~70 行 Matplotlib 拼版代码！

#### 🔥 新增图 B（置于 Section IV-B，单栏 `3.5 in`）：`Visual Effect of Physics-Guided Training (TexMSE vs. PhysHybrid @ 6.00 bpp)`
- **最佳实测选材（全 24 组消融实测冠亚军）**：
  - **上排（镜面高光瓣聚拢）— `Local 2D-RBF` on `m01 (Blue Metal Plate)`**：`\FLIP` 从 `0.0632` 暴降至 **`0.0379`（`-40.0%`！）**，`Relit PSNR` 提升 **`+1.19 dB`**——直观展示物理重打光梯度如何驱动各向同性高斯核主动向高光敏感微结构迁移；
  - **下排（砖缝法线与高光锐化）— `Fourier-MLP`（`-17.0%`, `0.1160 → 0.0962`）或 `Multi-Scale Grid`（`-16.7%`, `0.0481 → 0.0401`）on `m05 (Brick Floor)`**。
- **版式结构（2 组材质 × 4 列：`Ground Truth | TexMSE Relit (+FLIP badge) | PhysHybrid Relit (+FLIP badge) | Error Reduction Map (ΔFLIP)`）**：单栏高约 `2.3 in`，恰填补 Section IV-B 的视觉空白，使整篇论文从第 1 页到第 9 页每一页都有精美的图文呼应！

*(注：至于 16 套 $4\times 4$ 分层材质球缩略图集，鉴于 `Fig. 3` 左列已优雅嵌入 4 类代表 HDRI 材质球，为保持全篇图表聚焦度与紧凑感，**“修 5 增 2（共 7 幅图 + 4 张表，排成饱满的 11 页双栏）”** 是视觉冲击力与阅读节奏的最优解，无需再额外堆砌第 8 幅数据集平铺图。)*

---

## 8. 36 篇参考文献、Runbook 与外部中文伴读稿联动核查清单

1. **参考文献（`paper/references.bib`, 第 10 页）逐条核验**：
   - 36 篇文献全部为真实权威顶刊/顶会/官方规范，零幻觉编造，正文 `36/36` 100% 覆盖引用，`bibtex` 编译 `0 Warning`；
   - **唯一需修的 BibTeX 条目（`[19] kaplanyan2016filtering`）**：HPG 2016 为会议论文集，`references.bib:111` 误用了 `@article`（导致渲染出 `in High Performance Graphics` 缺少 `Proc.`）→ 改为 `@inproceedings` + `booktitle = {Proceedings of the ACM SIGGRAPH/Eurographics Symposium on High Performance Graphics (HPG)}`（与 `[4] nystad2012adaptive` 格式完全统一！）；
   - **免误改提示**：第 10 页 `[11]` (`pp. 18 507–18 516`) 与 `[23]` (`pp. 11 358–11 367`) 的五位页码千位窄空格并非手误，而是 IEEE 官方 `IEEEtran.bst` 对 $\ge 5$ 位页码自动插入的标准排版规范，**切勿手动硬改**。
2. **复现手册 CLI 笔误（[Reproducibility_and_Runbook.md:32](../05_guides/Reproducibility_and_Runbook.md)）**：
   - 第 32 行 `.\vk_facet\build\vk_facet.exe --probe` 实跑会报 `Unknown argument: --probe`，须按 `vk_facet/src/main.cpp:35` 修正为 `.\vk_facet\build\vk_facet.exe --mode probe`。
3. **外部提交区同步审计（`submission/`）**：
   - `submission/FACET_Paper.pdf` 与 `paper/main.pdf` 的 SHA256（`d27f2fd0...`）**100% 字节级一致**；
   - 中文伴读对照稿 `submission/FACET_Paper_CN.md` 与 `FACET_Paper_CN.tex` 经自动扫描确认**同步镜像了英文稿的 5 处问题**（同样写成了 `GELU`、`G=256→362`、`FR-18`、`P0/P1` 及第 176 行对译词），在修订英文主稿后须同步刷新中文对照稿并重拷 `FACET_Paper.pdf`。

---

## 9. 终稿打磨三级落地路线图（Actionable Polish Roadmap）

按投入产出比划分为三个清晰批次，全部完成仅需约 **1–1.5 小时**：

| 优先级批次 | 包含任务项 | 预计工作量 | 达成效果 |
| :---: | :--- | :---: | :--- |
| **Batch 1：必改事实纠错与去规格泄漏 (`P0-Must`)** | ① 修 `Fourier-MLP` `GELU → ReLU`、`Grid-KAN` `256 → 255`、`Runbook --mode probe`；<br>② 彻底清除 `main.tex`、`figures.py`、`table1/2.tex` 中全部 30 处 `IR/NFR/DR/FR/SSOT/P0/P1` 与长下划线文件名，将 `\texttt` 从 218 处收敛至 ~28 处；<br>③ 修 `Eq. (1)/(3)` $\hat{\mathbf{n}}$ 重载、`Eq. (2)` `4.85pt` 溢出与 Page 3 左栏行内公式空白河；<br>④ 修 `Fig. 4(c)` 穿线/压框、`Fig. 5` 补回 `SIREN`、`Fig. 1` `75°` 局部 `\FLIP` 标注、`Fig. 2` 数学符号、`Table I` `{,}` 逗号、`Table II/III` 表头表注、`[19]` BibTeX 与首页仓库脚注。 | **~30 min** | **彻底消除审稿红旗、数据/符号打架与全部 `badness 10000` / `Overfull` 排版硬伤** |
| **Batch 2：真人一区顶刊风去 AI 味精修 (`P1-High`)** | 套用本报告 **第 4 节** 的逐段对照改写稿，替换 `Abstract`、`Contributions`、`Sec. III` 开篇与校准段、`Sec. IV-C2` 宽度消融自然段、`Sec. V` 讨论与局限、`Sec. VI` 结论与实践准则，并前移浮动体锚点根治第 8 页扎堆。 | **~25 min** | **拔除 RLHF 防御自证、三段式模具与机械数字复读，呈现沉稳老练的人类学者语感** |
| **Batch 3：新增 2 幅物理机制插图升维 (`P2-Visual`)** | 在 `py_facet/plots/figures.py` 新增 **图 A**（`m04`+`m08` 反照率→切线法线/角误差→GGX 放大三层解剖图）与 **图 B**（`m01 RBF` + `m05 FMLP` `TexMSE` vs. `PhysHybrid` 定性恢复图），重编为图文节奏舒展的 **11 页 IEEE 双栏终稿**，并同步刷新外部 `submission/` 中英双稿。 | **~40 min** | **补齐 RQ1 法线病灶与 RQ2 损失对齐两大视觉证据链，视觉表现力直达 SIGGRAPH / TVCG 水准** |
