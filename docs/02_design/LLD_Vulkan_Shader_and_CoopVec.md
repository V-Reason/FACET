# FACET Phase 3 详细设计说明书（LLD: Vulkan 1.4 / Slang Shaders & `VK_NV_cooperative_vector`）

> **文档归属**：`docs/02_design/LLD_Vulkan_Shader_and_CoopVec.md`  
> **对齐基线**：`FACET-SRS-1.1.2`（`FR-10`–`FR-15`, `IR-01`–`IR-03`, `NFR-02`–`NFR-04`, `NFR-08`）  
> **状态**：Phase 3 冻结蓝图（**Frozen v1.0**）  
> **关联架构决策**：[ADR-001](../adr/ADR-001_Dual_Stack_and_FP32_GGX.md)、[ADR-002](../adr/ADR-002_Dataset_Calibration_Codecs.md)、[ADR-003](../adr/ADR-003_Vulkan_Memory_and_CoopVec.md)

---

## 1. 无窗口离屏 Vulkan 1.4 管线架构（`FR-10`）

### 1.1 运行时初始化与能力探测（`vk_context.hpp/.cpp`, `NFR-04`）
- **核心加载器与内存管理**：`volk`（动态加载 Vulkan 1.4 实例/设备/扩展函数指针）+ `vk-bootstrap`（现代 Vulkan 1.4 实例与物理设备选择）+ `VMA`（Device-Local 显存分配与零泄漏审计）。
- **API 版本与必备特性**：
  - `VkApplicationInfo.apiVersion = VK_API_VERSION_1_4`（启用 Vulkan 1.3/1.4 核心特性 `dynamicRendering = true`、`synchronization2 = true`、`storageBuffer16BitAccess = true`、`uniformAndStorageBuffer16BitAccess = true`、`shaderFloat16 = true`、`shaderInt8 = true`、`vulkanMemoryModel = true`、`vulkanMemoryModelDeviceScope = true`、`samplerAnisotropy = false`）；
  - 物理设备选择策略：强制锁定独立 GPU（`VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU`），并显式校验：
    1. `features.textureCompressionBC == VK_TRUE`（缺失则 `--mode bcn` 报错退出）；
    2. 严禁加载 ASTC（桌面端遇到 `.astc` 或请求 ASTC 立即报错退出，`NFR-04`）；
    3. 显式查询 `VK_NV_cooperative_vector` 扩展及 `VkPhysicalDeviceCooperativeVectorFeaturesNV::cooperativeVector`、`VkPhysicalDeviceCooperativeVectorPropertiesNV::cooperativeVectorSupportedStages`（须含 `VK_SHADER_STAGE_FRAGMENT_BIT`）和 `vkGetPhysicalDeviceCooperativeVectorPropertiesNV` 组合表；若不支持或请求 `--exec coopvec` 时特性未就绪，立即向 `stderr` 输出结构化错误并以非零退出码终止，**严禁静默降级至 Scalar 路径**。
  - `--validate` 或 Debug 构建时启用 `VK_LAYER_KHRONOS_validation` 与 `VK_EXT_debug_utils` 回调，收集全部 Validation Error 计数并在退出前断言 `error_count == 0`（`TC-P3-01`）。

### 1.2 Fullscreen Triangle 光栅化与精确 UV 坐标系
- 无顶点缓冲 3 顶点全屏三角形（`fullscreen_vs.slang`）：
  ```slang
  static const float2 kPos[3] = { float2(-1.0, -1.0), float2(3.0, -1.0), float2(-1.0, 3.0) };
  ```
- Fragment Shader 输入 `float4 sv_pos : SV_Position`：在 Vulkan 规范下像素 `(x, y)`（`y=0` 位于顶行）的中心坐标精确等于 `(x + 0.5, y + 0.5)`，故
  ```slang
  float2 uv = sv_pos.xy / float2(pc.out_width, pc.out_height);
  ```
  与 `py_facet/models/base.py::make_texel_center_uv_grid()` 100% 逐像素中心等价，零 Y 轴翻转、零半纹素偏移。

### 1.3 双离屏渲染目标（无损 `FP32` 导出）
- **Raw 解码模式（`--dump-raw`，校验 `NFR-02` Layer 1）**：使用 2 个 `VK_FORMAT_R32G32B32A32_SFLOAT` Color Attachment（MRT）：
  - `SV_Target0 = float4(albedo_lin.rgb, normal_xy.x)`
  - `SV_Target1 = float4(normal_xy.y, roughness, metallic, 0.0f)`
  回读后打包为 `(H, W, 7)` `float32` `.npy`（`raw_decoded.npy`），实现 0 量化损失比对。
- **Relit 重打光 / 性能计时模式（`--dump-relit` / `--mode bench`）**：使用 1 个 `VK_FORMAT_R32G32B32A32_SFLOAT` Color Attachment：
  - `SV_Target0 = float4(rgb_srgb, 1.0f)`（经 `FP32` GGX + Reinhard + IEC 61966-2-1 sRGB 输出）
  - `--dump-relit` 遍历 `lights_quant.json` 全部 8 个解析视角，输出 `relit_v00.npy .. relit_v07.npy`（`(H, W, 3)` `float32`）。

---

## 2. `.facet` 与混合 `.dds` 资产加载契约（`FR-11`, `FR-12`）

### 2.1 `.facet` C++20 严格解析与负向拦截（`facet_loader.hpp/.cpp`）
- 逐字节校验 `IR-01` 64-Byte `FacetHeader`：
  1. 文件字节数 $\ge 64$，`magic == "FCT1"`，`version == 1`，`reserved == 0`；
  2. `total_bytes == file_size`，`meta_offset == 64`，三节偏移均满足 `(off & 15) == 0`；
  3. 严格等式：`grid_offset == align16(meta_offset + meta_size)`、`decoder_offset == align16(grid_offset + grid_size)`、`total_bytes == align16(decoder_offset + decoder_size)`；
  4. 计算覆盖字节区间 `[64 .. total_bytes - 1]` 的 IEEE 802.3 `CRC32`（多项式 `0xEDB88320`）并与 `header.crc32` 比对；
  5. 校验 `ModelMetaBase`（32B）+ `level_res[num_levels]` + 若 `(flags & 0x8) != 0` 则校验 `unorm_scale` / `unorm_bias` 长度精确匹配 `meta_size`。
- 任意项失败即打印 `[FACET_ERROR]` 诊断信息至 `stderr` 并返回非零码（覆盖 `TC-P3-02` 全部负向用例）。

### 2.2 显存资源映射规则

| `model_type` | 模型 | `grid` 显存路径 | `decoder` 显存路径 | 支持 `--exec` |
| :---: | :--- | :--- | :--- | :---: |
| `1` | `Fourier-MLP` | 无（`grid_size = 0`） | `SSBO`（`FP16` 行主序权重+偏置） | `scalar` |
| `2` | `SIREN` | 无（`grid_size = 0`） | `SSBO`（已融合 $\omega_0$ 的 `FP16` 权重+偏置） | `scalar` |
| `3` | `Local 2D-RBF` | `SSBO`（`[G,G,10]` 预约束 `FP16`） | 无（`decoder_size = 0`） | `scalar` |
| `4` | `Grid-KAN` | `SSBO`（`[G,G,12]` `UINT8` + `UNORM` scale/bias） | `SSBO`（2 层 `knots/w_base/bias` `FP16`） | `scalar` |
| `5` | `Multi-Scale Grid` | **4×`VkImage` (`VK_FORMAT_R8G8B8A8_UNORM`) + TMU Sampler** | `SSBO`（Scalar `FP16` 或 CoopVec `InferencingOptimal`） | `scalar`, **`coopvec`** |
| `6` | `HashGrid` (`P1`) | `SSBO`（8 级 `[entries_l, 2]` `UINT8` + `UNORM` scale/bias） | `SSBO`（Scalar `FP16` 或 CoopVec `InferencingOptimal`） | `scalar`, **`coopvec`** |
| `BCn` | `BCn-Mip` | 4×硬件压缩 `VkImage` + TMU Sampler | 无 | **`tmu`** |

### 2.3 混合头 `.dds` 加载器（`dds_loader.hpp/.cpp`, `ADR-002`）
- 校验前 4 字节 `"DDS "` 及 `DDS_HEADER.dwSize == 124`；检查 `ddspf.dwFourCC`（偏移 84）：
  - `"DX10"` → 数据起始偏移 **148 B**；针对 `albedo_bc7.dds` 强制绑定 **`VK_FORMAT_BC7_SRGB_BLOCK`**（使硬件 TMU 在采样时自动执行 sRGB → Linear 解码，零着色器反伽马开销）；
  - `"ATI2"` → 数据起始偏移 **128 B**，绑定 **`VK_FORMAT_BC5_UNORM_BLOCK`**（解包 `normal_xy = sample.rg * 2.0f - 1.0f`）；
  - `"ATI1"` → 数据起始偏移 **128 B**，绑定 **`VK_FORMAT_BC4_UNORM_BLOCK`**（`roughness = sample.r`, `metallic = sample.r`）。
- 统一 `VkSampler`：`VK_FILTER_LINEAR`、`VK_SAMPLER_MIPMAP_MODE_NEAREST`、`VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE`、`maxAnisotropy = 1.0`；着色器内显式调用 `SampleLevel(sampler, uv, 0.0f)`，与 PyTorch `align_corners=False` 边界 100% 等价。

---

## 3. Slang 着色器逐行数值等价规范（`FR-12`–`FR-14`, `NFR-02`）

### 3.1 `common_ggx.slang`（严格 `FP32` 物理着色隔离）
一字不差复刻 `py_facet/rendering/ggx.py`：
- 解码 7 通道立即升为 `float` 并截断：`alb = clamp(raw[0..2], 0, 1)`、`nxy = clamp(raw[3..4], -1, 1)`、`r = clamp(raw[5], 0, 1)`、`m = clamp(raw[6], 0, 1)`；
- 法线重构：若 `dot(xy, xy) > 1.0f` 则乘 `rsqrt(dot(xy, xy))`，`nz = sqrt(max(1.0f - dot(xy, xy), 1e-8f))`，`N = normalize(float3(xy, nz))`；
- 微表面常数：`MIN_ALPHA = 0.0016f`、`ndotv = clamp(dot(N, V), 1e-4f, 1.0f)`、`ndotl_safe = max(ndotl, 1e-4f)`、`D = alpha2 / (PI * denom * denom + 1e-12f)`、`Vis = 0.5f / (lambda_v + lambda_l + 1e-7f)`、`lit_mask = (ndotl_raw > 0.0f) ? 1.0f : 0.0f`；
- 色调映射与 OETF：`tm = max(rad, 0.0f) / (1.0f + max(rad, 0.0f))`，`x <= 0.0031308f ? 12.92f * x : 1.055f * pow(max(x, 1e-12f), 1.0f / 2.4f) - 0.055f`。

### 3.2 六类神经模型解码精度要点
1. **`Fourier-MLP` / `SIREN`**：输入/权重以 `float16_t` 从 `ByteAddressBuffer` / `StructuredBuffer<uint>` 解包，在 `float` 累加或 `float16_t` 运算（`Fourier-MLP` 位置编码 `sin(2^k * PI * u)` 与 `SIREN` `sin()` 在 `FP32` 计算超越函数以防止高频相位量化噪声，权重取数严格 `FP16` 与 PyTorch STE `ste_fp16` 对齐）。
2. **`Local 2D-RBF`**：`float2 p = uv * float(G); int2 c0 = clamp(int2(floor(p)), 0, int(G)-1);` 遍历 `dy, dx in {-1, 0, 1}`，越界 `continue` 跳过；从 `SSBO` 读取 10 个 `float16_t` 并转 `float` 执行 `exp(-exp(log_g) * dist2)` 加权平均（除 `w_sum + 1e-6f`）。
3. **`Grid-KAN`**：
   - 网格 4-tap `align_corners=False` 精确公式：`float2 p = uv * float(G) - 0.5f; float2 f = floor(p); int2 i0 = clamp(int2(f), 0, G-1); int2 i1 = clamp(i0 + 1, 0, G-1); float2 w = clamp(p - f, 0.0f, 1.0f);` 对 12 通道按 `uint8 / 255.0f * scale + bias` 线性插值；
   - 2 层 KAN（`12->12`, `12->7`）每层先在 `FP32` 下算 `z = tanh(x)` 与 5 段均匀三次 B 样条 `s = clamp((z + 1.0f) * 2.5f, 0.0f, 4.99999f)`、`k = int(floor(s))`、`t = s - float(k)`，权重从 `FP16` 解包累加，彻底消除 `FP16` 下 `4.99999 -> 5.0` 越界风险。
4. **`Multi-Scale Grid`（Scalar & CoopVec）**：4 张 `Texture2D<float4>` 调用 `SampleLevel(linClampSampler, uv, 0.0f)` 直接由硬件 TMU 完成 `R8G8B8A8_UNORM` 双线性插值，乘 `unorm_scale` 加 `unorm_bias` 拼为 16 维输入向量 `h0`，送入 TinyMLP（`16 -> W -> W -> 7`, `W ∈ {16, 32, 64}`）。
5. **`HashGrid`（`P1`, Scalar & CoopVec）**：8 级顶点晶格 `float2 p = uv * float(G_l - 1)`，粗级 `G_l*G_l <= T` 走 `y * G_l + x`，细级走 `((uint(x) ^ (uint(y) * 2654435761u)) % T)`，从 `SSBO` 解包 2 字节 `UINT8` 转 `UNORM` 乘 `scale` 加 `bias`，拼为 16 维送入同构 TinyMLP（`W = 32`）。

---

## 4. `VK_NV_cooperative_vector` 矩阵转换与 `7→8/16` 补零契约（`FR-14`）

1. **支持性查询与输出对齐维度决策**：
   - 遍历 `vkGetPhysicalDeviceCooperativeVectorPropertiesNV` 返回的条目，筛选满足 `inputType == FLOAT16 && inputInterpretation == FLOAT16 && matrixInterpretation == FLOAT16 && biasInterpretation == FLOAT16 && resultType == FLOAT16` 的能力；
   - 确认输出层行数 7 对齐至硬件允许的最小目标维度 `out_pad`（优先 `8`，若驱动要求 16 对齐则使用 `16`；按 NVIDIA Ada Lovelace `VK_NV_cooperative_vector` 实测特性自动记录于 `phase3_bench.json`）。
2. **矩阵行主序补零与布局转换**：
   - `.facet` 中的行主序 `FP16` 权重不作任何离线修改（严格保持 Iso-bpp 字节纯净）；
   - 加载期在 CPU 侧将输出层权重 `[7, W]` 零填充为 `[out_pad, W]`、偏置 `[7]` 零填充为 `[out_pad]`；
   - 对 3 层权重矩阵 `[W, 16]`、`[W, W]`、`[out_pad, W]` 分别调用 `vkConvertCooperativeVectorMatrixNV`（`dstData.hostAddress = nullptr`）查询 `VK_COOPERATIVE_VECTOR_MATRIX_LAYOUT_INFERENCING_OPTIMAL_NV` 所需的精确目标字节数（按 64 字节对齐布局在同一 `ByteAddressBuffer` 内），随后通过临时 staging buffer + 一次性 CommandBuffer 调用 **`vkCmdConvertCooperativeVectorMatrixNV`** 完成设备端最优布局重排，并记录总显存增量 `coopvec_extra_bytes = converted_buffer_bytes - raw_decoder_bytes`。
3. **Slang 编译期特化**：
   - 使用 `slangc -target spirv -profile spirv_1_6 -entry fragMain -stage fragment -DMLP_WIDTH=<16|32|64> -DOUT_PAD=<8|16>` 预编译 `.spv`，调用 `linalg::CoopVec<half, N>` / `coopVecMatMulAdd`（按实际安装的 Vulkan SDK 1.4 内置 Slang 版本精确校验标准库签名）执行 3 层矩阵向量乘，输出仅取前 7 分量进入 `common_ggx.slang`。

---

## 5. 防漂移硬件计时与 CLI 契约（`FR-15`, `IR-03`, `NFR-03`）

- **CLI 严格契约（`IR-03`）**：
  ```text
  vk_facet.exe --mode <parity|bench|bcn> --input <path.facet|dds_dir> \
               --lights <lights_quant.json> --exec <scalar|coopvec|tmu> \
               --res <1024|1080p> [--dump-raw] [--dump-relit] [--validate] \
               [--warmup 200] [--iters 500] --out <dir>
  ```
- **时间戳隔离机制**：
  - `VkQueryPool`（`VK_QUERY_TYPE_TIMESTAMP`, `2 * iters` slots）；
  - 先提交 200 帧预热并 `vkQueueWaitIdle`；
  - 对 500 帧采样：每帧提交独立屏障（`vkCmdPipelineBarrier2` 阻塞上一帧 `COLOR_ATTACHMENT_OUTPUT` 至下一帧 `TOP_OF_PIPE`），紧接 `vkCmdWriteTimestamp2(TOP_OF_PIPE)` → Fullscreen Draw → `vkCmdWriteTimestamp2(BOTTOM_OF_PIPE)`，确保零跨帧流水线重叠；
  - 将 `(t_end - t_start) * timestampPeriod * 1e-6`（ms）排序，剔除最低 5% 与最高 5%，输出 `p50_ms, p95_ms, iqr_ms, min_ms, max_ms, coopvec_extra_bytes` 至 `--out/bench_result.json`。
- **3 轮随机交错编排（`py_facet/metrics/phase3_driver.py`）**：
  - 全量核心构型按固定种子（`seed=42 + round_idx`）打乱顺序跑 3 轮，配置间插入 `1.5s` 冷却间隔，每配置紧接采样 `nvidia-smi` 核心频率与温度；
  - 计算 3 轮 P50 的 `mean`、`std` 与 `CV = std / mean * 100%`，硬性断言所有构型 **`CV < 2.0%`** 且 `p95_ms < 200.0 ms`（远低于 2,000 ms WDDM TDR 红线）。
