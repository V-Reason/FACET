# FACET 双轨一体化需求规格说明书（`FACET-SRS-1.0`）全面技术审查报告

> **审查对象**：`T:\Open-Source\FACET\docs\SRS.md`（版本 `FACET-SRS-1.0`，210 行，52 条需求）  
> **审查日期**：2026-12-24  
> **审查基准**：ISO/IEC/IEEE 29148（需求完整性、一致性、无歧义性、可验证性）、实时图形学/Vulkan 硬件规范、机器学习实证基准方法论、上游基线文档及仓库开源合规约束  
> **总体裁定**：**`CONDITIONAL HOLD`（有条件挂起 — 建议先修订 5 项 P0 阻断级缺陷并升级为 `SRS v1.1`，再正式进入 Phase 1–3 编码实现）**

---

## 1. 审查总览与准出裁定（Executive Summary & Verdict）

### 1.1 审查范围与交叉比对基线
本次审查对 `T:\Open-Source\FACET\docs\SRS.md` 进行了逐行、逐条的静态分析与数学/硬件可行性验证，并与以下仓库文件及上游基线进行了一致性核对：
* 仓库结构与说明：`T:\Open-Source\FACET\README.md`、`paper/README.md`、`.gitignore`；
* 上游选题总纲：`FACET_选题解构与执行路线.md`；
* 课程硬性规范：`论文撰写要点和规范文档.md`；
* 本机硬件实测边界：NVIDIA GeForce RTX 4060 Laptop GPU（8188 MiB VRAM，Ada Lovelace，Driver 621.47，Vulkan 1.4.357，`VK_NV_cooperative_vector` rev 4，`textureCompressionBC = true`，`textureCompressionASTC_LDR/HDR = false`）。

### 1.2 六维质量量化评分卡（满分 10 分）

| 评估维度 | 得分 | 评级 | 核心评语 |
| :--- | :---: | :---: | :--- |
| **1. 结构完整性与追踪性** | **8.5 / 10** | 优良 | 52 条需求全部具备唯一 ID、MoSCoW 优先级与验收判据，RTM（Sec. 9）实现 52/52 无遗漏闭环。 |
| **2. 内部一致性（Consistency）** | **6.0 / 10** | 需修订 | 存在 P0/P1 优先级倒挂（`FR-05` HashGrid）、`BCn-Mip` 12.00 bpp 断档、主矩阵训练损失未指定导致 280 次训练口径矛盾。 |
| **3. 数学与数值严谨性** | **4.5 / 10** | **高危** | `NFR-02` 全像素 $L_\infty < 10^{-3}$ 在 GGX 镜面峰与 sRGB 斜率放大下数学不可达；未锁定 GGX `FP32` 精度（`FP16` 会下溢/溢出）；`NFR-03` 变异系数公式笔误；`Grid-KAN` 数学概念混用。 |
| **4. GPU/Vulkan 硬件可行性** | **5.5 / 10** | 需修订 | `IR-01` 64B 头部字段可能字节溢出；`Multi-Scale Grid` 未敲定 `VkImage` TMU vs. `SSBO` 访存路径；`FR-14` 未定义 7 通道输出的张量核维数对齐策略；未区分 Fragment vs. Compute 管线。 |
| **5. 实验公平性与可复现性** | **6.0 / 10** | 需修订 | 缺失法线 OpenGL/DirectX 坐标系规范；`BCn-Mip` 下采样滤波与 `astcenc` 通道/质量参数缺失（易成稻草人基线）；缺少主矩阵损失、步数、色调映射与指标细节。 |
| **6. 开源仓治理与合规性** | **7.0 / 10** | 良好 | 双域路径思路清晰，但 `docs/SRS.md` 内残留历史代号 `S1`、个人本地中文路径及课程平台名称，与 `NFR-07`/`CR-04` 开源洁净度要求冲突。 |
| **加权综合得分** | **6.25 / 10** | **Conditional Hold** | **顶层架构与研究叙事极具水准，但底层数值契约、二进制布局与实验细节存在多处“一写代码必踩坑”的硬伤，必须先收口至 `SRS v1.1`。** |

### 1.3 总体裁定与亮点肯定
在展开严肃批评前，先客观肯定 `FACET-SRS-1.0` 做得非常扎实的基线设计：
1. **双轨一体化工程规范清晰**：将软件工程契约（`DR`/`FR`/`IR`/`NFR`）与 8 页 IEEE 论文规格（`PR`/`CR`）统一在单一真源内，52 条需求在 RTM 中 100% 闭环，无悬空条目。
2. **硬件约束实事求是**：明确隔离不支持硬件解码的桌面端 `ASTC-Var`（`textureCompressionASTC_LDR/HDR = false`），明确禁止引入 Windows 本地编译高危的 `tiny-cuda-nn`（`NFR-05`），且将 VRAM 峰值死锁在 $\le 3.0\text{ GB}$（`NFR-01`）。
3. **双轨光照隔离意识优秀**：区分解析闭式光源（定量轨）与 HDRI 材质球（定性轨），从源头避免了蒙特卡洛环境光采样噪声污染双栈对比。

但正因为这是一份标注为 **`Frozen Baseline`（正式冻结基线）** 的开发契约，以下 **5 项 P0 阻断级缺陷**、**6 项 P1 高危风险** 与 **4 项 P2 治理瑕疵** 必须在进入编码前彻底解决。

---

## 2. P0-Blocker 阻断级缺陷深度剖析（必须先修订再编码）

> 以下 5 项问题若不修订，将在 Phase 2/3 直接导致**算法无法唯一实现、验收判据数学上不可通过、数据静默损坏或二进制协议崩溃**。

### [P0-01] `NFR-02` 双栈数值一致性红线（$L_\infty < 10^{-3}$）数学上不可达，且缺失 GGX `FP32` 强制精度与色调映射契约
* **涉及需求**：`NFR-02`、`DR-02`、`DR-03`、`FR-07`、`FR-13`、`FR-14`
* **原文问题描述**：
  - `NFR-02` 要求：PyTorch 量化推理输出帧与 Vulkan `vk_facet`（含 Scalar `FP16` 与 `CoopVec`）的**逐像素最大绝对误差必须 $< 10^{-3}$（`[0,1]` 线性与 sRGB 空间均校验）**。
  - `FR-07` 仅模糊提及“线性转 sRGB 色调映射/伽马编码”，未锁定具体色调映射算子与光源辐照度；`FR-13` 仅写“标量 `float16_t` 内联神经解码 + 同款闭式 GGX 着色”，未强制规定 GGX 着色算子必须在 `FP32` 下执行。
* **数学反例与致命后果**：
  1. **GGX 在 `FP16` 下必然发生下溢/溢出与 NaN**：`DR-02` 锁定 $\alpha = \max(r^2, 0.04^2) = 1.6 \times 10^{-3}$，则 GGX 法线分布项中的关键平方量：
     $$\alpha^2 = 0.04^4 = 2.56 \times 10^{-6}$$
     而 IEEE 754 `float16_t` 的**最小正规数**为 $2^{-14} \approx 6.10 \times 10^{-5}$，**最大值**为 $65{,}504$。$\alpha^2 = 2.56 \times 10^{-6}$ 已深陷 `FP16` 非规格化区间（仅剩约 5 bit 有效精度，开启 FTZ 时直接归零导致 $0/0 = \text{NaN}$）；同时高光峰值 $D_{\text{GGX}}(\mathbf{n}\cdot\mathbf{h}=1) = \frac{1}{\pi\alpha^2} \approx 124{,}340 > 65{,}504$，直接溢出为 `+Inf`！
  2. **高光梯度与 sRGB 斜率双重放大导致 $L_\infty < 10^{-3}$ 必挂**：即便 GGX 强制用 `FP32`，在低粗糙度金属（$r=0.08 \implies D_{\text{GGX}}(1) \approx 7{,}771$）的高光峰上，PyTorch 与 Vulkan（或 Scalar `FP16` 与 Tensor Core `CoopVec` FMA 累加序）在解码输出 $\mathbf{n}_{xy}$ 上哪怕仅有 1-ULP `FP16` 差异（$\sim 5\times 10^{-4}$），经 $\partial L / \partial n \sim 10^2\text{–}10^3$ 放大后，渲染像素误差即可达 $10^{-2}$ 量级；此外 sRGB 传输函数在暗部（$x \le 0.0031308$）斜率高达 $12.92$，线性空间 $10^{-4}$ 误差在 sRGB 下直接变成 $1.292 \times 10^{-3} > 10^{-3}$。
  3. **线性辐射度并非 `[0,1]` 有界**：未指定光源强度 $L_i$ 与色调映射算子（如 Reinhard `c/(1+c)` 或 ACES Filmic 或 `clamp(0,1)`），镜面高光线性辐射度远超 `1.0`，`NFR-02` 所称“`[0,1]` 线性空间”自相矛盾。
* **修订要求**：见第 6.1 节，拆分为**“原始 7 通道解码输出层（$L_\infty < 10^{-3}$）”**与**“色调映射后 sRGB 着色输出层（MAE $< 5\times 10^{-4}$ 且 P99.9 $< 2\times 10^{-3}$）”**两级红线；强制规定**解码器在 `FP16`、GGX 物理着色与色调映射全程在 `FP32` 执行**，并锁定精确的色调映射公式与光源辐照度。

---

### [P0-02] `FR-03` 中 `Grid-KAN` 存在根本数学概念混用，且 `Local 2D-RBF` 关键拓扑未定义
* **涉及需求**：`FR-03`、`FR-13`、`IR-01`、`NFR-08`
* **原文问题描述**：
  - `FR-03` 将 `Grid-KAN` 描述为：“基于二维局部网格的分段三次 B 样条边函数网络，控制点支持 `INT8`/`FP16` 量化”，并要求其与 `Local 2D-RBF` 满足“单纹素访存与算子数量均为常数 $O(1)$”。
  - `Local 2D-RBF` 仅写明“规则二维单元网格索引局部高斯径向基，前向仅查询 $3\times 3$ 邻域单元核并混合解码”。
* **技术根因与致命后果**：
  1. **KAN 边函数 vs. 2D 样条曲面完全是两种模型**：经典 KAN（Liu et al., 2024）的每一条网络边是 **1D 单变量 B 样条函数** $\phi_{l,j,i}(x_i)$，多层堆叠时其计算量与隐藏层宽度平方成正比（$O(W^2)$），并非 2D 空间网格局部查表；而基于二维空间规则网格查表求值的局部样条模型实质是 **2D 张量积双三次 B 样条特征网格（2D Bicubic B-Spline Grid）+ 极小解码头**（每次采样访问 $4\times 4 = 16$ 个邻域控制点）。若在 SRS 中含糊混写，论文将被审稿人直接质疑“混淆 1D 边函数 KAN 与 2D 样条曲面”，且 PyTorch/Slang 实现者根本不知道该写哪一种结构！
  2. **`Local 2D-RBF` 缺少可实现参数**：每网格单元放几个核（$K=1$ 还是 $K=2/4$）？高斯核是各向同性标量方差 $\sigma_k$ 还是各向异性 $2\times 2$ 协方差？混合方式是 Nadaraya-Watson 归一化加权 $\frac{\sum w_k \mathbf{v}_k}{\sum w_k + \epsilon}$ 还是非归一化线性叠加？核输出是直接 7 通道还是 $C$ 维潜特征再接小型线性/MLP 解码？不同选择导致参数量、显存带宽与着色器 `exp()` 次数相差数倍。
* **修订要求**：见第 6.3 节，在 `SRS v1.1` 中为 `Local 2D-RBF` 和 `Grid-KAN`（明确界定为“2D 空间 B 样条基特征层 + 单层 1D B 样条 KAN 解码边”或“纯 2D 分段三次 B 样条局部网格”，二者择一并给出闭式前向方程）锁定唯一数学定义。

---

### [P0-03] 主实验矩阵（$16 \times 5 \times 3$）缺失训练损失函数指定，导致 `FR-08` 与 `NFR-06` 算力口径矛盾
* **涉及需求**：`FR-02`、`FR-03`、`FR-04`、`FR-06`、`FR-08`、`NFR-06`、`PR-06`、`PR-08`
* **原文问题描述**：
  - `FR-08` 定义了 6.00 bpp 下的 40 组消融实验（4 代表材质 × 5 模型 × 2 损失：`Isotropic Texture MSE` vs. `Physically-Guided Hybrid Loss`）。
  - `NFR-06` 统计总训练次数为：`16 材质 × 5 模型 × 3 档 + 40 消融 = 280 次训练`。
  - **但整份 `SRS.md` 从未写明主矩阵（$16 \times 5 \times 3 = 240$ 次，即 Table II 数据来源）究竟采用哪一种损失函数训练！**
* **逻辑矛盾与后果**：
  - 若主矩阵用 `Isotropic Texture MSE`，则 `FR-08` 中 4 材质 × 5 模型 × MSE 这 20 组实验**与主矩阵完全重复**，实际只需新增 20 组 Hybrid Loss（总计 260 次，非 280 次）；且此时 Table II 汇报的将是未对齐损失的结果，需确认这是否符合 RQ1 意图（通常是合理的：RQ1 先在标准 MSE 下揭示失真，RQ2 再用 Hybrid Loss 消融挽救，或在 Table II 中明确标注主矩阵所采用损失）。
  - 反之，若主矩阵直接用 `Hybrid Loss`，则 Fig. 1 与 RQ1 想展示的“贴图 PSNR 相近但重打光崩坏”的典型反差将被大幅削弱，且 `FR-08` 同样有 20 组重复。
* **修订要求**：在 `FR-06` 中**显式锁定主矩阵的默认训练损失**（强烈建议：主矩阵全部 240 次锁定为 `Isotropic Texture MSE` 以客观回答 RQ1 的原生归纳偏置缺陷；`FR-08` 在 6.00 bpp 上对 4 代表材质补跑 20 次 `Physically-Guided Hybrid Loss` 并直接复用主矩阵的 20 次 MSE 作为对照，将 `NFR-06` 口径修正为 **240 + 20 = 260 次 P0 训练**；或若想全量对比则明确说明）。

---

### [P0-04] `DR-02` 缺失切线空间法线坐标系规范（OpenGL `+Y` vs. DirectX `-Y`），存在半数数据集静默翻转风险
* **涉及需求**：`DR-01`、`DR-02`、`FR-07`、`FR-12`、`FR-13`
* **原文问题描述**：`DR-01` 指定从 **Poly Haven** 与 **ambientCG** 精选 16 套 CC0 材质；`DR-02` 仅写“切线空间法线 $\mathbf{n}_{xy} \in [-1,1]^2$（重构 $n_z = \sqrt{\max(0, 1 - n_x^2 - n_y^2)}$ 并强制单位化）”，**未指定 Y 轴（Green 通道）朝向约定**。
* **技术根因与致命后果**：
  - Poly Haven 默认导出 **OpenGL 法线（`+Y` 向上）**，而 ambientCG 默认下载包中同时提供 `NormalGL` 与 `NormalDX`（历史资产常默认 **DirectX `-Y` 向下**）。
  - 若清洗脚本不做强制来源核查与坐标系统一，混合两库材质将导致部分材质凹凸反向（光照从上方照射时，凹槽亮部出现在错误一侧），在 `DR-03` 掠射角压测与 Fig. 3 视觉对比中出现灾难性物理错误，且常规的 `L2` 模长校验（$\|\hat{\mathbf{n}}\|_2 = 1$）**完全无法检出此错误**！
* **修订要求**：在 `DR-02` 中强制锁定 **OpenGL 切线空间标准（`+X` 右、`+Y` 上、`+Z` 朝外）**；在 `assets/manifest.json` 中为每套材质增加 `source_normal_convention: "opengl" | "directx"` 字段，清洗管线对 `directx` 资产自动执行 $n_y \leftarrow -n_y$ 翻转并做可视化法线球抽检。

---

### [P0-05] `IR-01` `.facet` 二进制 64 字节头部存在字段字节溢出与位宽未定义缺陷
* **涉及需求**：`IR-01`、`FR-01`、`FR-09`、`FR-11`
* **原文问题描述**：`IR-01` 规定 Header 为 **64 Bytes**，列出字段：`magic[4]`、`version (uint32)`、`model_type (uint32)`、`loss_tag (uint32)`、`width/height (uint32×2)`、`total_bytes (uint64)`、`grid_offset/size`、`decoder_offset/size`、`meta_offset/size`、`crc32 (uint32)`。同时 `FR-09` 要求输出“CRC32/SHA256 校验和”。
* **精确字节核算**：
  - 前 7 个已标位宽字段合计：$4 + 4 + 4 + 4 + 8 + 8 = 32\text{ Bytes}$。
  - 后 6 个 `*_offset/*_size` 字段**未标明位宽**，且末尾 `crc32` 占 4 Bytes：
    - 若按 `total_bytes` 习惯用 `uint64`：$32 + 6 \times 8 + 4 = \mathbf{84\text{ Bytes} > 64\text{ Bytes}}$（直接爆掉 64B 头部且破坏 16B 对齐！）；
    - 若改为 `uint32`（单包最大 4 GiB，远超 1.5 MiB 上限）：$32 + 6 \times 4 + 4 = \mathbf{60\text{ Bytes}}$，需补 4 Bytes `flags`/`reserved` 才严格等于 64 Bytes。
  - **额外缺失**：未写明 `crc32` 校验覆盖范围（全文件置零 `crc32` 后计算，还是仅覆盖 Payload+Meta？）；`IR-01` 中无 `SHA256` 字段，与 `FR-09` 口径不一致（应明确 `SHA256` 写入伴随 manifest/CSV，而非二进制头）。
* **修订要求**：见第 6.2 节，在 `IR-01` 中以精确 C `struct` 表格锁定每个字段的字节偏移（`0..63`）、精确类型与 `crc32` 计算口径。

---

## 3. P1-Major 高危工程与实验设计风险剖析

> 以下 6 项问题虽不直接阻断立项，但会严重扭曲核心实验结论（RQ1–RQ3 的帕累托前沿与公平性）或引发中后期返工。

### [P1-01] `Multi-Scale Grid` 在 Vulkan 中的访存路径未定（`VkImage` TMU 插值 vs. `SSBO` 软件插值）
* **涉及需求**：`FR-04`、`FR-11`、`FR-13`、`FR-14`、`NFR-02`
* **问题分析**：`FR-11` 含糊写为“上传 SSBO / 特征纹理”，未明确 `Multi-Scale Grid`（及 `HashGrid`）的 `INT8` 特征金字塔在着色器中究竟采用：
  - **路径 1（`VkImage` + 硬件 TMU 双线性插值）**：利用固定功能纹理单元免费做双线性滤波，速度极快（符合工业界 NTC 真实做法），但硬件 TMU 采用 8-bit 定点亚纹素权重（256 级），与 PyTorch `F.grid_sample` FP32 双线性插值之间存在最高 $\sim 1/256 \approx 3.9\times 10^{-3}$ 的固有偏差（再次与 `NFR-02` 冲突！）；
  - **路径 2（`SSBO` + 着色器手动 4-tap 取数与软件 lerp）**：与 PyTorch 数值高度一致，但帧耗时将比硬件 TMU 慢 $2\times\text{–}4\times$，会人为拉低 `Multi-Scale Grid` 在 RQ3 帕累托前沿上的真实硬件优势。
* **修订建议**：明确 `Multi-Scale Grid` 采用 **`VkImage`（`VK_FORMAT_R8G8B8A8_UNORM`）硬件 TMU 双线性采样**（以反映真实实时渲染管线），并在 PyTorch 校验模式中提供可选的“硬件 8-bit 亚纹素对齐”或放宽 `VkImage` 路径的解码一致性容差（见第 6.1 节）；`HashGrid` 因空间哈希非连续性只能走 `SSBO` 4-tap 手动插值，二者差异本身就是 RQ3 极具价值的架构洞察！

### [P1-02] `FR-14` `VK_NV_cooperative_vector` 维数对齐与 Vulkan 渲染管线形态（Fragment vs. Compute）未明确
* **涉及需求**：`FR-10`、`FR-12`、`FR-13`、`FR-14`
* **问题分析**：
  1. **7 通道输出头无法直接满足 CoopVec 硬件对齐**：PBR 最终输出为 **7 个标量通道**，但 `VK_NV_cooperative_vector` 矩阵乘加在 Ada Lovelace Tensor Core 上通常要求向量维数为 8 或 16 的倍数（且须在运行时经 `vkGetPhysicalDeviceCooperativeVectorPropertiesNV` 校验支持组合）。SRS 未规定最后一层 `H → 7` 是**补零对齐至 8/16 通道（Padding，且明确该 Padding 仅存在于运行时显存而不计入 `.facet` 磁盘 Iso-bpp）**，还是**隐层走 CoopVec + 末层 7 通道走标量 ALU**。
  2. **管线形态未定**：`FR-10` 称“全屏 Pass”，`FR-12` 称“硬件采样器（双线性/各向异性过滤）”。需注意：各向异性过滤依赖屏幕空间偏导数（`dFdx`/`dFdy`），仅 **Graphics Pipeline + Fragment Shader** 自动提供；若用 Compute Shader，需改用 `SampleGrad` 手动传梯度，且 `DR-03` 全屏正交平面 UV 映射下各向异性实际退化为双线性。
* **修订建议**：锁定 `vk_facet` 统一采用 **Compute Shader（`vkCmdDispatch` 8×8 线程组）或 Fullscreen Triangle Fragment Shader**（推荐 Fragment Shader 以直接契合真实游戏 G-Buffer/Forward 材质着色器微架构，并在 `FR-12` 中明确 $1024^2$/1080p 正交全屏下使用统一双线性过滤避免隐式导数差异）；明确 `FR-14` 输出层采用 **运行时 0-Padding 至 8/16 通道**（并记录转换前后显存开销）。

### [P1-03] `DR-05` / `DR-06` 块压缩基线关键参数缺失 & 12.00 bpp 档位存在“表图断档”
* **涉及需求**：`DR-05`、`DR-06`、`FR-12`、`PR-08`
* **问题分析**：
  1. **12.00 bpp 档位口径断档**：`DR-05` 和 `FR-12` 仅生成并计时 `BCn-Mip` 的 `256² (1.5 bpp)`、`512² (6.0 bpp)`、`1024² (24.0 bpp)` 三档，但 `PR-08` Table I 写的是 `1.5/6.0/12.0/24.0 bpp × 5+1 模型 + 2 硬件锚点`。12.00 bpp 处 `BCn-Mip` 究竟是留空 `—`、跨分辨率线性内插（无真实 Vulkan 耗时），还是采用合法的 4-对齐非二次幂分辨率 $724\times 724$（$724^2 / 1024^2 \times 24 = 11.997\text{ bpp}$）？必须统一。
  2. **易成“稻草人基线”的参数缺失**：
     - `DR-05` (`BCn-Mip`)：未指定下采样滤波器（Box vs. Lanczos）、未强制要求 Albedo 在**线性空间下采样**后再转 sRGB、未强制要求法线图下采样后**重归一化**、未指定 `Compressonator` 质量档位（如 `-Quality 1.0`）。
     - `DR-06` (`ASTC-Var`)：未指定 `astcenc` 档位（如 `-thorough`）、色彩空间标志（Albedo 用 `-cs`，Normal/RM 用 `-cl`），最致命的是**未指定 Normal XY (`-normal` / swizzle `rggb`) 与 Rough/Metal 双通道打包的 `-cw` 通道权重 / 双平面优化**——若直接按默认 RGBA 压缩，ASTC 会把大量比特浪费在空白 B/A 通道上，严重压低 ASTC 真实画质，引发审稿人攻击！
* **修订建议**：见第 6.3 节，固化 `Compressonator` 与 `astcenc` 的完整命令行模板，并明确 `BCn-Mip` 在 12.00 bpp 的处理策略（推荐在 Table I/II 标记为 `—` 并在 Fig. 4(a) 以虚线连接 6.0→24.0 bpp，或在 `DR-05` 正式增设 $724^2$ 档）。

### [P1-04] MoSCoW 优先级倒挂：`P0` 需求硬依赖 `P1` 模型 `FR-05` (`Multi-Res HashGrid`)
* **涉及需求**：`Sec. 2.2`、`FR-05` (`P1`)、`FR-09` (`P0`)、`FR-11` (`P0`)、`FR-13` (`P0`)、`PR-06` (`P0`)、`PR-08` (`P0`)、`CR-01` (`P0`)
* **问题分析**：在 ISO/IEC/IEEE 29148 与 MoSCoW 规范中，**高优先级（`P0` Must-Have）需求的验收判据严禁反向依赖低优先级（`P1` Should-Have）需求**。当前 `FR-05` 标为 `P1`，但 `FR-09/11/13` 的验收判据均写“覆盖全部 `5+1` 类模型”，`PR-06` (`P0`) 要求正文必须包含“P1 `Multi-Res HashGrid` 哈希冲突对照分析”，`PR-08` (`P0`) 要求 Table I 必须包含 `5+1` 模型。若开发期决定暂缓 `P1`，将导致 5 条 `P0` 需求全部无法验收！
* **修订建议**：二选一彻底解耦——**方案 A（推荐）**：鉴于 `HashGrid` 纯 PyTorch 实现成本极低且对 RQ1/RQ3 对比价值极大，直接将 `FR-05` 升级为 `P0`（总核心模型数定为 6 类，同步更新 `NFR-06` 训练量核算）；**方案 B**：保留 `FR-05` 为 `P1`，并将 `FR-09/11/13/PR-06/PR-08` 中的 `5+1` 全部改为“5 类 P0 必选（若 `FR-05` 交付则扩展纳入）”。

### [P1-05] `NFR-03` 统计公式笔误与 RTX 4060 Laptop 热降频/Vulkan 时间戳阶段缺失
* **涉及需求**：`FR-15`、`NFR-03`
* **问题分析**：
  1. **数学定义错误**：`NFR-03` 写明 `变异系数（方差/均值）必须 < 2.0%`——**严重笔误**！变异系数（Coefficient of Variation, CV）的严格定义是**标准差除以均值**：$\mathrm{CV} = \frac{\sigma}{\mu} \times 100\%$（无量纲），而“方差/均值”是离散指数（Fano factor，带时间单位 $\text{ms}$），不能用百分比衡量！
  2. **笔记本 GPU 功耗墙与热降频漂移**：RTX 4060 Laptop 在持续 100% 满载执行多轮 700 帧压测时，Boost 频率容易随结温从 ~2370 MHz 跌至 ~1800 MHz，导致轮间 CV 轻松突破 2%。
  3. **Vulkan 时间戳管线阶段未锁定**：`FR-15` 仅写 `VkQueryPool`，未规定使用 `vkCmdWriteTimestamp2` 的精确管线阶段（起始 `ALL_COMMANDS` / 结束 `BOTTOM_OF_PIPE` 或 Compute/Fragment 阶段，并确保前后无 CPU 气泡与每帧独立 `vkCmdPipelineBarrier2`）。
* **修订建议**：修正公式为 `变异系数（标准差/均值，CV = σ/μ）< 2.0%`；在 `NFR-03` 增加“建议通过 `nvidia-smi -lgc` 锁定稳态核心频率（若驱动支持）或在每配置间插入 1–2 s 冷却间隔并记录 `nvidia-smi` 实测频率与结温至日志”；在 `FR-15` 明确 `vkCmdWriteTimestamp2` 的屏障与阶段规范。

### [P1-06] 训练公平性、混合损失超参防爆机制与部分评估指标口径缺失
* **涉及需求**：`FR-02`、`FR-06`、`FR-08`、`FR-16`
* **问题分析**：
  1. **训练步数/收敛公平性未定**：`FR-02` 写“2,500 步内稳定收敛”，`FR-06` 未写全模型统一训练总步数。全局 MLP（`Fourier-MLP` / `SIREN`）在 2,500 步时通常远未收敛，若一刀切设为 2,500 步，会被 ML 审稿人质疑“人为欠训练全局表征以抬高网格方法”。需明确**统一总步数（如 5,000 步，后 1,000 步开 STE）或等收敛早停协议**，并给出各模型学习率策略（如 `SIREN` 典型 `lr=1e-4` 远低于 `Multi-Scale Grid` 的 `lr=1e-2`）。
  2. **`FR-08` 混合损失缺超参与梯度防爆设计**：$\mathcal{L}_{\text{GGX-relit}}$ 若直接在线性 HDR 辐射度上求 MSE/L1，高光峰值梯度可达 $10^4$ 量级直接冲毁 `FP16`/AMP 训练。必须明确 $\mathcal{L}_{\text{GGX-relit}}$ 在**对数压缩或色调映射后的空间**（如 $\|\log(1+\hat{L}) - \log(1+L)\|_1$）计算，并给出 $(\lambda_a, \lambda_n, \lambda_r, \lambda_m, \lambda_{\text{relit}}, \delta)$ 的默认初值与调参协议（仅在独立验证材质或固定经验配比上选定，避免在测试集上过拟合超参）。
  3. **`FR-16` 指标子参数未锁定**：未指定 **Top-10% 高光掩码**的精确构造（是按真值渲染图的**纯镜面分量亮度**还是总亮度取每视角 Top-10% 分位？在 sRGB 还是线性空间算 RMSE？）；未指定 `LPIPS` 骨干网络（`alex` vs. `vgg`）；未指定 `\FLIP` 采用 `LDR-FLIP`（sRGB 输入、默认 `67 PPD`）。

---

## 4. P2-Minor 规范瑕疵与开源治理污染清单

| 编号 | 涉及位置 | 问题描述 | 修订建议 |
| :---: | :--- | :--- | :--- |
| **`P2-01`** | Sec. 1.2, 1.3, 2.2, `CR-03` | **开源仓洁净度污染（与 `NFR-07`/`CR-04` 冲突）**：Sec. 2.2 残留历史选题讨论代号 `S1`（“不设 S1 综述回退分支”）；Sec. 1.3 硬编码作者私人中文路径 `t:\杂七杂八\5.学习\...`；`CR-03` 将课程作业平台 `超星学习通` 写进了面向 GitHub 开源作品集的 `docs/SRS.md`。 | 删除 `S1` 字样（改为“唯一交付基线，不设降级分支”）；将私有中文路径与超星学习通提交细节剥离至本地课程归档区（或独立不入库的 `course_submission_checklist.md`），保持开源仓 `docs/SRS.md` 100% 专业独立。 |
| **`P2-02`** | `FR-17`、`IR-04` | **自动化出图职责越界**：`FR-17`/`IR-04` 要求 Python 数据出图脚本自动生成 `fig2_arch.pdf`（系统双栈架构与误差传播概念图）。架构示意图属于人工矢量绘制（Figma / Illustrator / TikZ），不应绑定至 CSV 自动化脚本验收判据。 | 将 `fig2_arch.pdf` 从 `FR-17` 自动化脚本产出物中移出，归入 `PR-08` 人工矢量制图交付项。 |
| **`P2-03`** | Sec. 1.4, `FR-16`, `PR-08` | **LaTeX 宏未声明风险**：文档多处使用 `\text{\FLIP}`，但 `\FLIP` 并非标准 LaTeX 或 IEEE 模板内置命令（系 NVIDIA HPG 2020 论文自定义宏），直接编译会报 `Undefined control sequence`。 | 在 `PR-11` 与 `paper/README.md` 中显式规定在导言区定义 `\newcommand{\FLIP}{\protect\reflectbox{F}LIP}`（依赖 `graphicx`）。 |
| **`P2-04`** | `DR-03` | **定量轨渲染几何细节略显简略**：`DR-03` 规定了 8 个视角–光源组合（$\theta_v \in [15^\circ, 80^\circ]$），但未说明定量渲染的几何体是**单位平面正交投影（每纹素 $1:1$ 映射且 $\mathbf{v}, \mathbf{l}$ 恒定方向）**还是透视相机斜置平面。前者才能保证双栈无光栅化插值差异且精确对齐 $1024^2$ 纹素。 | 在 `DR-03` 中显式锁定：定量轨采用**全屏 $1:1$ 正交纹素平面**（方向光 $\mathbf{l}_i$、平行视角 $\mathbf{v}_i$ 在全图恒定，彻底排除透视光栅化插值误差）。 |

---

## 5. 逐节交叉核查与需求追踪矩阵（RTM）审计

### 5.1 逐节审查摘要
* **Section 1（引言与文档治理）**：身份定义、术语表精炼准确；需清理 Sec. 1.3 私人本地中文路径，并将术语表中的 `BCn-Mip` 补注 12.00 bpp 口径。
* **Section 2（总体描述与系统边界）**：Mermaid 架构图与 RQ1–RQ3 高度聚焦；需清除 Sec. 2.2 的 `S1` 历史污染并修复 `P0/P1` 边界。
* **Section 3（数据与物理资产 `DR-01~06`）**：分层设计与双轨光照隔离极佳；核心缺口为 `DR-02` 法线坐标系、`DR-03` 正交几何与光照强度、`DR-05/06` 压缩器参数及 12 bpp 衔接。
* **Section 4（功能需求 `FR-01~18`）**：覆盖全链路；核心缺口为 `FR-03` 局部模型数学定义、`FR-06` 主矩阵损失与训练步数、`FR-07` `FP32` GGX 与色调映射、`FR-11/13/14` 纹理/SSBO 与 CoopVec 7→8/16 对齐。
* **Section 5（外部接口 `IR-01~04`）**：接口契约意识强；必须重构 `IR-01` 64 字节头部精确字段表，解耦 `IR-04` 中的 `fig2_arch.pdf`。
* **Section 6（非功能需求 `NFR-01~08`）**：显存、依赖防踩坑与 Anti-TDR 意识突出；必须重写 `NFR-02` 分层误差红线、修正 `NFR-03` CV 公式笔误、同步 `NFR-06` 训练次数口径。
* **Section 7–8（论文规范 `PR-01~12` & 门禁 `CR-01~04`）**：与课程硬性规范（8 页双栏 IEEEtran、三点式贡献、防 AI 腔、去伪空白）高度吻合；需解除 `PR-06`/`PR-08` 对 `P1` 的硬绑定，并将 `CR-03` 课程提交动作与开源仓脱钩。

### 5.2 RTM（Section 9）完整度核验结果
* 经逐条核点，`DR-01~06` (6) + `FR-01~18` (18) + `IR-01~04` (4) + `NFR-01~08` (8) + `PR-01~12` (12) + `CR-01~04` (4) = **52 条需求，RTM 覆盖率 100%（52/52）**，无孤立需求、无重复编号。
* **唯一追踪瑕疵**：RTM 第 2 行与第 4 行中将 `FR-05 (P1)`、`FR-18 (P1)` 与大量 `P0` 需求混列于同一主线且未区分验证门禁归属，建议在 RTM 中为 `P1` 条目明确标注“可选扩展门禁”。

---

## 6. 关键技术契约修订建议（可直接落地的 `SRS v1.1` 草案）

### 6.1 重写 `NFR-02`：分层数值一致性契约 + 强制 `FP32` 着色精度
建议将原 `NFR-02` 替换为以下可数学达标且严格防 Bug 的分层红线：
> **`NFR-02`（双栈数值一致性红线）**：
> 1. **精度域隔离**：所有神经模型的权重解码在 `FP16`（及 `INT8` 特征表）下执行，但解码输出立即提升至 **`FP32`**，后续法线归一化、Cook-Torrance GGX 着色、固定色调映射（**ACES Filmic 或 Reinhard `c/(1+c)`，二选一固化**）与 sRGB 伽马编码全程强制在 `FP32` 下执行，杜绝 $\alpha^2 = 2.56\times 10^{-6}$ 的 `FP16` 下溢/溢出。
> 2. **Layer 1（解码输出一致性）**：在相同 `.facet` 权重下，对比 PyTorch 量化解码与 Vulkan `vk_facet` 直接导出的 7 通道原始材质缓冲：
>    - 纯 `SSBO` / 全连接模型（`Fourier-MLP`、`SIREN`、`Local 2D-RBF`、`Grid-KAN`、`HashGrid`）：逐像素最大绝对误差 $L_\infty < 1\times 10^{-3}$；
>    - 硬件纹理采样模型（`Multi-Scale Grid` 使用 `VkImage` TMU 8-bit 亚纹素插值）：逐像素平均绝对误差 $\mathrm{MAE} < 5\times 10^{-4}$，且 $P99.9 < 5\times 10^{-3}$。
> 3. **Layer 2（闭式重打光一致性）**：在 `DR-03` 解析光源 + 固定色调映射后的 sRGB `[0,1]` 输出帧上，双栈逐像素 $\mathrm{MAE} < 5\times 10^{-4}$ 且 $P99.9 < 2\times 10^{-3}$（`CoopVec` 路径相对同模型 Scalar `FP16` 路径亦满足同标准）。

### 6.2 重构 `IR-01`：精确 64-Byte `.facet` Header 内存布局
建议在 `IR-01` 中固化以下严格 64 字节（16 字节对齐、小端序）C 结构体契约：

```c
// Strict 64-Byte Header (Little-Endian, 16-Byte Aligned Sections)
struct FacetHeader {
    char     magic[4];        // Offset  0: "FCT1"
    uint32_t version;         // Offset  4: 1
    uint32_t model_type;      // Offset  8: 1=FourierMLP, 2=SIREN, 3=LocalRBF, 4=GridKAN, 5=MultiScaleGrid, 6=HashGrid
    uint32_t loss_tag;        // Offset 12: 0=TexMSE, 1=PhysHybrid
    uint32_t width;           // Offset 16: 1024
    uint32_t height;          // Offset 20: 1024
    uint32_t total_bytes;     // Offset 24: Exact file size in bytes (<= 4 GiB)
    uint32_t flags;           // Offset 28: Bitmask (bit0: OpenGL +Y normal, bit1: VkImage UNORM grid, ...)
    uint32_t meta_offset;     // Offset 32: 16B-aligned offset to Metadata section
    uint32_t meta_size;       // Offset 36: Byte size of Metadata section
    uint32_t grid_offset;     // Offset 40: 16B-aligned offset to Grid/Centers payload
    uint32_t grid_size;       // Offset 44: Byte size of Grid/Centers payload
    uint32_t decoder_offset;  // Offset 48: 16B-aligned offset to FP16 Decoder weights
    uint32_t decoder_size;    // Offset 52: Byte size of Decoder weights
    uint32_t crc32;           // Offset 56: IEEE 802.3 CRC32 over bytes [64 .. total_bytes-1]
    uint32_t reserved;        // Offset 60: 0 (pad to exact 64 bytes)
}; // sizeof(FacetHeader) == 64
```
* 伴随说明：`SHA256` 校验和记录于 `artifacts/export_manifest.json` 中，不占用二进制头空间。

### 6.3 补全 `FR-03` 局部模型数学定义与 `DR-05/06` 压缩编码参数模板
1. **`Local 2D-RBF`（明确可实现拓扑）**：
   - 将 $[0,1]^2$ 划分为 $G \times G$ 规则网格，每单元存储 $K=1$ 个局部各向同性高斯核：中心偏移 $(\Delta u, \Delta v) \in [-0.5, 0.5]^2$（`FP16`）、对数倒数宽度 $\log \gamma$（`FP16`）及 7 维物理通道值 $\mathbf{v} \in \mathbb{R}^7$（`FP16`，每核共 $10 \times 2 = 20\text{ Bytes}$）；前向仅查询查询点所在单元及 $3\times 3$ 邻域共 9 个核，采用 Nadaraya-Watson 归一化混合 $\hat{\mathbf{y}}(u,v) = \frac{\sum_{k=1}^9 \exp(-\gamma_k \|\mathbf{x}-\mathbf{c}_k\|^2)\,\mathbf{v}_k}{\sum_{k=1}^9 \exp(-\gamma_k \|\mathbf{x}-\mathbf{c}_k\|^2) + 10^{-6}}$（严格 $O(1)$、9 次 `exp()`、零矩阵乘）。
2. **`Grid-KAN`（明确去歧义定义 — 二选一）**：
   - **推荐方案（2D 局部双三次 B 样条网格 + 极小样条/线性头）**：明确界定为“基于二维规则控制点网格（$G \times G \times C$，`INT8` 量化）的局部张量积三次 B 样条插值（每像素固定查 $4\times 4 = 16$ 个控制点，严格 $O(1)$），接轻量单层 1D 三次 B 样条 KAN 边函数映射至 7 通道（或直接输出 7 通道）”，在论文中精准定位为“连续 $C^2$ 局部样条表征”。
3. **`DR-05` (`BCn-Mip`) 与 `DR-06` (`ASTC-Var`) 编码参数固化**：
   - **Mipmap 生成**：Albedo 先反伽马至线性空间经 Lanczos-3 滤波下采样后再编码 sRGB；Normal XY 下采样后强制单位化再量化；Roughness/Metallic 线性空间 Lanczos-3 下采样。
   - **`Compressonator`**：统一采用高质量档（`-Quality 1.0`），格式锁定 `BC7_SRGB`（Albedo）、`BC5_UNORM`（Normal XY）、`BC4_UNORM`（Roughness、Metallic）。
   - **`astcenc`**：统一采用 `-thorough` 质量档；Albedo 使用 `-cs`（sRGB 感知误差优化）；Normal XY 使用 `-cl -normal`（两通道法线专用模式与角误差优化）；Roughness/Metallic 打包至 `RG` 通道并使用 `-cl -cw 1 1 0 0`（零权重屏蔽 B/A 通道，避免比特浪费）。

---

## 7. 风险影响矩阵与修订优先级路线图

```mermaid
flowchart TD
    A["Phase 0: 冻结前修订 SRS v1.0 -> v1.1"] --> B["Batch 1 (立即修复 P0-01~05)"]
    B --> B1["锁定 FP32 GGX + 分层 NFR-02 + 色调映射"]
    B --> B2["锁定 OpenGL +Y 法线与主矩阵默认损失"]
    B --> B3["固化 Local RBF / Grid-KAN 闭式方程与 64B .facet 头"]
    B1 & B2 & B3 --> C["Batch 2 (收口 P1-01~06)"]
    C --> C1["定案 VkImage vs SSBO、CoopVec 7->8/16 对齐与管线形态"]
    C --> C2["补全 Compressonator/astcenc 参数、12 bpp 口径与 HashGrid P0/P1"]
    C --> C3["修正 NFR-03 CV 公式与训练步数/损失超参/指标口径"]
    C1 & C2 & C3 --> D["Batch 3 (治理清理 P2-01~04)"]
    D --> E["SRS v1.1 正式签发 -> 启动 Phase 1 数据与基线开发"]
```

| 缺陷编号 | 严重级别 | 若未修复的最坏后果 | 预计修订工时 |
| :---: | :---: | :--- | :---: |
| `P0-01` | **P0-Blocker** | Phase 3 双栈验收必然失败；`FP16` GGX 出现 NaN/Inf 污染整批实验 | 30 min |
| `P0-02` | **P0-Blocker** | Phase 2 无法唯一编码 `Grid-KAN`/`Local RBF`，论文遭审稿人概念打假 | 30 min |
| `P0-03` | **P0-Blocker** | 240 次主矩阵跑完后发现与 Table III 逻辑错位，需重跑数小时训练 | 15 min |
| `P0-04` | **P0-Blocker** | 半数 CC0 材质法线 Y 轴静默翻转，全部实验数据作废 | 15 min |
| `P0-05` | **P0-Blocker** | Python 导出器与 C++ 加载器内存错位崩溃 | 20 min |
| `P1-01~06` | **P1-Major** | 硬件帕累托曲线失真、ASTC 沦为稻草人基线、计时 CV 超限或 P0 验收死锁 | 60 min |
| `P2-01~04` | **P2-Minor** | 开源仓残留私人/历史文本、LaTeX 编译报错、脚本职责不清 | 20 min |

---

## 8. `SRS v1.1` 重新冻结准出检查清单（Sign-off Checklist）

在将 `T:\Open-Source\FACET\docs\SRS.md` 升级为 `FACET-SRS-1.1` 并正式启动 Phase 1 开发前，须逐项勾选确认：

- [ ] **P0-01**：`NFR-02` 已拆分为解码层与着色层两级判据；`FR-07`/`FR-13` 已强制锁定 `FP32` GGX 着色与具体色调映射算子（含固定光源辐照度）。
- [ ] **P0-02**：`FR-03` 已给出 `Local 2D-RBF` 与 `Grid-KAN` 的无歧义闭式数学定义与参数字节公式。
- [ ] **P0-03**：`FR-06` 已明确主矩阵默认训练损失，`NFR-06` 训练总次数与 `FR-08` 消融次数无重复计算。
- [ ] **P0-04**：`DR-02` 已锁定 OpenGL (`+Y`) 切线空间法线标准并在 `manifest.json` 中记录源坐标系转换标记。
- [ ] **P0-05**：`IR-01` 已固化严格 64-Byte `FacetHeader` 结构体偏移表与 `crc32` 覆盖范围。
- [ ] **P1-01/02**：已敲定 `Multi-Scale Grid` 走 `VkImage` TMU 采样、`vk_facet` 管线类型（Fragment/Compute）及 `CoopVec` 7 通道输出层的 8/16 运行时对齐方案。
- [ ] **P1-03/04**：已补齐 `Compressonator`/`astcenc` 编码参数与 `BCn-Mip` 12.00 bpp 处理策略；已消除 `FR-05` (`HashGrid`) 的 P0/P1 优先级倒挂。
- [ ] **P1-05/06**：已将 `NFR-03` 修正为“标准差/均值（CV）”并补充防降频与时间戳阶段规范；已锁定训练步数策略、`FR-08` 损失防爆形式与 `FR-16` 指标子参数（LPIPS backbone、LDR-`\FLIP` PPD、Top-10% 掩码定义）。
- [ ] **P2-01~04**：已清除 `S1`、私人本地中文路径与课程平台字样；已将 `fig2_arch.pdf` 移出自动化脚本验收；已声明 `\FLIP` 宏与 `DR-03` 正交平面几何。
