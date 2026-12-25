# FACET 总体 V&V 测试与确认计划（Test Plan）

> **文档归属**：`docs/03_verification/Test_Plan.md`  
> **对齐基线**：`FACET-SRS-1.1.3`（全量 52 条需求与 `CR-01` 四阶段门禁）  
> **状态**：Phase 3 闭环冻结基线（Frozen v1.2）

---

## 1. 验证与确认（V&V）分层策略

为遵循“先设计后编码、先测试后准出”的工程原则，本基准将测试体系划分为四层自动化门禁，逐阶段阻断数值退化、跨栈漂移与硬件计时毛刺：

| 层级 | 测试类型 | 目标模块 | 执行时机 | 工具栈 |
| :---: | :--- | :--- | :---: | :--- |
| **L1** | 合成数学单元测试 | 色彩空间、法线翻转、Lanczos-3、`FP32` GGX 极限梯度、指标自反性 | 每次代码改动 | `pytest` (`tests/test_phase1.py`) |
| **L2** | Phase 1 资产与基线集成门禁 | 16 材质物理纯度、384 压缩文件二进制头、112 行 CSV Schema 与 RD 单调性 | Phase 1/1.5 准出 | `pytest` (`tests/test_phase1_gate.py`) |
| **L3** | Phase 2 模型、预算、STE 与二进制往返测试 | 5+1 模型前反向、Iso-bpp $\le\pm 1\%$、显存 $\le 3\text{ GB}$、STE 跌落 $\le 0.25\text{ dB}$、`.facet` 零误差回读 | Phase 2 准出 | `pytest` (`tests/test_phase2.py`) |
| **L4** | Phase 3 双栈一致性和硬件防漂移计时确认 | Vulkan Validation 0 Err、`NFR-02` Layer 1/2 误差红线、`NFR-03` 3 轮计时 $\mathrm{CV}<2\%$、`NFR-04` 降级阻断 | Phase 3 准出 | `vk_facet.exe` + 自动化校验脚本 |

---

## 2. Phase 1 / 1.5 测试用例矩阵（已实现）

| 用例 ID | 映射需求 | 验证目标与断言判据 | 实现位置 |
| :---: | :---: | :--- | :--- |
| **`TC-P1-01`** | `DR-02` | IEC 61966-2-1 sRGB↔Linear `FP32` 往返最大误差 $< 10^{-6}$ | `tests/test_phase1.py::test_srgb_linear_roundtrip_precision` |
| **`TC-P1-02`** | `DR-02` | DirectX `-Y` → OpenGL `+Y` 自动翻转精确匹配且法线单位长度误差 $< 10^{-6}$ | `tests/test_phase1.py::test_directx_to_opengl_normal_auto_flip` |
| **`TC-P1-03`** | `DR-05` | Lanczos-3 线性下采样后法线强制再单位化误差 $< 10^{-5}$、粗糙/金属度保持 $[0,1]$ | `tests/test_phase1.py::test_lanczos3_downsample_renormalizes_normals` |
| **`TC-P1-04`** | `FR-07`, `NFR-02` | 外层包裹 `FP16` AMP 上下文时，$r=0.01\to\alpha=0.0016$ 与 $80^\circ$ 掠射角前/反向零 NaN/Inf | `tests/test_phase1.py::test_fp32_ggx_extreme_smooth_metal_and_grazing_gradients` |
| **`TC-P1-05`** | `FR-16` | 真值自测：`PSNR >= 99.9 dB`、`Normal MAE < 1e-4°`、`FLIP < 1e-5`、`LPIPS < 1e-5`、`SpecRMSE < 1e-6` | `tests/test_phase1.py::test_metrics_identity_self_check` |
| **`TC-P1-06`** | `DR-01`, `DR-02`, `DR-04` | 16 材质 4×4 清单 SHA256 完整、零孤儿目录；纯介质组 `metallic == 0.0`；金属组 $\bar{m} \ge 0.90, \bar{r} \le 0.35$；混合组 $\ge 3$ 套强金属对比；2 套 HDRI SHA256 完整 | `tests/test_phase1_gate.py::test_manifest_and_physical_stratification_invariants` |
| **`TC-P1-07`** | `DR-05`, `DR-06`, `PH1-02` | 192 个 DDS（48×148B DX10 `dxgi=98` + 48×128B `ATI2` + 96×128B `ATI1`）与 192 个 `.astc`（`0x5CA1AB13`）头部及载荷字节零错配 | `tests/test_phase1_gate.py::test_compressed_baseline_binary_headers_and_payloads` |
| **`TC-P1-08`** | `FR-16`, `IR-02` | `phase1_baselines_summary.csv` 严格 33 列 × 112 行、0 非有限值、全 16 材质 0 处 RD 单调性违例、Spearman 检验正常返回 | `tests/test_phase1_gate.py::test_phase1_csv_schema_finiteness_and_rd_monotonicity` |

---

## 3. Phase 2 测试用例矩阵（编码前冻结，`tests/test_phase2.py`）

| 用例 ID | 映射需求 | 验证目标与断言判据 |
| :---: | :---: | :--- |
| **`TC-P2-01`** | `FR-01` | 全部 5 P0（+ P1 HashGrid）模型在 `1.50 / 6.00 / 12.00 bpp` 下的 `.facet` 实际总字节相对偏差均 $\le \pm 1.0\%$ |
| **`TC-P2-02`** | `FR-02`–`FR-05`, `NFR-01` | 全部模型在 `Batch = 65,536` 前/反向训练一步无 NaN/Inf 且 `torch.cuda.max_memory_allocated() <= 3.0 GiB`；并验证 `LLD v1.1` 数值契约：`SIREN` 4 隐层激活方差非坍塌（输出 std 与输入同阶）、`Local 2D-RBF` 精确拟合 `0.0/1.0` 且 $G=280$ 无 `FP16` 溢出、`Grid-KAN` 双层 `tanh` 域约束与 B 样条单位分解 $\sum_{m=0}^3 B_m(t)=1$、`UINT8` `UNORM` 反量化 `q/255.0 * unorm_scale + unorm_bias` 零误差 |
| **`TC-P2-03`** | `FR-09`, `IR-01` | 全部模型导出 `.facet`：Header 严格 64B（含 `flags bit3` 与 32B `ModelMetaBase`）、分节 16B 对齐、`CRC32` 校验通过、篡改任意载荷 1 bit 触发校验失败；PyTorch 反序列化回读权重与前向输出逐字节误差 $= 0$ |
| **`TC-P2-04`** | `FR-06` | 两层验证口径：① **Phase 2 Day-1 冒烟门禁**：在 `m01_blue_metal_plate` @ 6.00 bpp 上对全部 5 类 P0 模型执行 500 步快跑（含末段 STE 与 `.facet` 回读），确认收敛与 STE 管线无退化后再启动全量跑批；② **全量准出审计**：全量 260 次产物末段 20% STE 导出量化权重相对浮点权重，Relit PSNR 跌落 $\le 0.25\text{ dB}$ |
| **`TC-P2-05`** | `FR-08` | 对数压缩 `PhysHybrid` 损失在低粗糙度金属（$r\approx 0.1$）与 $80^\circ$ 掠射光下多步反向传播梯度有限无爆炸 |
| **`TC-P2-06`** | `CR-01` | 全量 P0 `240` MSE + `20` Hybrid 产物与 `artifacts/phase2_neural_summary.csv` 完整性校验（0 缺失、0 NaN、完整覆盖 `IR-02` 字段） |

---

## 4. Phase 3 确认测试用例矩阵（Vulkan 1.4 / Slang 准出红线）

| 用例 ID | 映射需求 | 验证目标与通过阈值 |
| :---: | :---: | :--- |
| **`TC-P3-01`** | `FR-10` | Debug + Vulkan Validation Layers 跑完初始化、渲染与销毁：**0 Validation Errors / 0 Memory Leaks** |
| **`TC-P3-02`** | `FR-11`, `IR-01` | 负向测试：损坏 Magic / 错误 version / 篡改 CRC32 / 越界 offset 的 `.facet` 均返回非零退出码并向 `stderr` 输出诊断 |
| **`TC-P3-03`** | `NFR-04` | 能力探测：不支持 `VK_NV_cooperative_vector` 时 `--exec coopvec` 清晰报错退出，严禁静默降级；拒绝加载 ASTC |
| **`TC-P3-04`** | `NFR-02` (Layer 1) | 同 `.facet` 权重下对比 PyTorch 量化解码与 `vk_facet --dump-raw`：纯 `SSBO` 模型满足 $L_\infty < 1\times 10^{-3}$；`VkImage` TMU 模型（`Multi-Scale Grid`）满足 $\mathrm{MAE} < 5\times 10^{-4}$ 且 $P99.9 < 5\times 10^{-3}$ |
| **`TC-P3-05`** | `NFR-02` (Layer 2) | 在 `lights_quant.json` 8 视角重打光 sRGB 帧上，全路径 $\mathrm{MAE} < 5\times 10^{-4}$；纯 `SSBO` / 同硬件 `CoopVec vs Scalar` / 硬件解码隔离 `BCn-Mip` 满足 $P99.9 < 2\times 10^{-3}$，跨栈 `VkImage` TMU（`Multi-Scale Grid` 对照 PyTorch `FP32`）满足 $P99.9 < 7\times 10^{-3}$ |
| **`TC-P3-06`** | `FR-15`, `NFR-03`, `NFR-08` | 1080p 200 预热 + 500 帧采样 × 3 轮随机交错复测：所有配置 P50 变异系数 $\mathrm{CV} = \sigma/\mu \times 100\% < 2.0\%$，单帧耗时远低于 2,000 ms TDR 阈值，且完整记录 `gpu_clock_mhz` 与 `gpu_temp_c` |

---

## 5. 标准执行命令

```powershell
# Phase 1 + 1.5 + Phase 2 + Phase 3 全量单元与集成门禁测试
cd T:\Open-Source\FACET
uv run pytest -v

# Phase 3 独立门禁复验 (TC-P3-01..06)
uv run pytest tests/test_phase3_gate.py -v
```
