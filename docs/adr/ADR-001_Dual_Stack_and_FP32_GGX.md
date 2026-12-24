# ADR-001: `.facet` Flat Binary Decoupling & `FP16` Decode / `FP32` GGX Precision Isolation

- **Status**: Accepted & Frozen (`FACET-SRS-1.1.2`)
- **Date**: 2026-12-24
- **Related Requirements**: `FR-07`, `FR-09`, `FR-11`, `FR-13`, `IR-01`, `NFR-02`, `NFR-05`

---

## 1. Context

`FACET` evaluates 5+1 diverse neural material representations (`Fourier-MLP`, `SIREN`, `Local 2D-RBF`, `Grid-KAN`, `Multi-Scale Grid + Tiny MLP`, and optional `Multi-Res HashGrid + Tiny MLP`) across two distinct software stacks:
1. A Python/PyTorch differentiable training and offline evaluation stack (`py_facet`);
2. A native C++20 Vulkan 1.4 + Slang Fullscreen Fragment shader benchmarking kernel (`vk_facet`) supporting both Scalar `FP16` ALU and `VK_NV_cooperative_vector` Tensor Core execution.

Two foundational architectural risks had to be resolved before Phase 2/3 implementation:
- **Risk A (Cross-stack runtime coupling & Windows build fragility)**: Exporting neural shaders through ONNX Runtime, TensorRT, or CUDA-Vulkan interop libraries introduces heavy dependencies, obscures shader-level memory/ALU attribution, and fails to represent how real-time game engines deploy inline neural material decoders inside Fragment shaders.
- **Risk B (`FP16` microfacet numerical breakdown)**: Executing Cook-Torrance GGX shading on low-roughness metals ($r = 0.04 \implies \alpha = r^2 = 0.0016 \implies \alpha^2 = 2.56 \times 10^{-6}$) inside IEEE-754 `FP16` (smallest normal $\approx 6.1 \times 10^{-5}$, maximum finite $= 65,504$) causes immediate **subnormal underflow** in $\alpha^2$ and **infinity overflow** in the GGX normal distribution peak $D_{\text{GGX}}(1) = \frac{1}{\pi \alpha^2} \approx 124,340 > 65,504$.

---

## 2. Decisions

### Decision 1: Zero-Dependency `.facet` 64-Byte Header Flat Binary Container (`IR-01`)
- `py_facet` serializes all trained, STE-quantized neural representations into a single little-endian `.facet` binary file with a strict **64-byte `FacetHeader`** (offsets `0..63`, all `uint32_t`, 16-byte aligned payload sections `meta`, `grid`, `decoder`) and an IEEE 802.3 `CRC32` checksum covering `[64 .. total_bytes - 1]`.
- Whole-file `SHA256` hashes and section byte audits are stored externally in `artifacts/export_manifest.json` rather than bloating the binary header.
- `vk_facet` parses `.facet` directly in standard C++20 with zero external ML runtime dependencies, mapping `grid` payloads to `VkImage` (`VK_FORMAT_R8G8B8A8_UNORM`, hardware TMU) or device-local `SSBO` according to `header.flags` and `header.model_type`.

### Decision 2: Strict `FP16` Decode → `FP32` Physical Shading Precision Isolation (`FR-07`, `NFR-02`)
- Neural weight evaluation (MLP linear layers, RBF payloads, Grid-KAN spline knots) executes in `FP16` (with `UINT8` asymmetric quantized feature tables where applicable) to reflect authentic real-time inference precision and bandwidth.
- Immediately upon producing the 7 decoded PBR scalars $(\hat{\mathbf{a}}_{\text{lin}}, \hat{\mathbf{n}}_{xy}, \hat{r}, \hat{m})$, both `py_facet` and `vk_facet` **promote all values to `FP32`**.
- Tangent-space normal $z$-reconstruction + unit normalization, Cook-Torrance GGX ($D$, Height-Correlated Smith $G_2$, Schlick $F$, energy-conserving diffuse), closed-form Reinhard tonemapping $c/(1+c)$, and IEC 61966-2-1 sRGB OETF execute **exclusively in `FP32`**.
- In PyTorch (`py_facet/rendering/ggx.py`), `shade_cook_torrance_ggx()` wraps the entire shading block in `torch.amp.autocast(device_type=..., enabled=False)` so outer AMP training loops can never downcast BRDF math to `FP16`.

### Decision 3: Bit-Exact Cross-Stack `FP32` GGX Constants (`py_facet` ↔ Slang)
To satisfy `NFR-02` Layer 2 parity ($\mathrm{MAE} < 5 \times 10^{-4}$, $P99.9 < 2 \times 10^{-3}$ in sRGB `[0, 1]`), especially at $80^\circ$ grazing angles on steep normal slopes (e.g., `m07_japanese_stone_wall` P95 tilt $68.4^\circ$), `vk_facet` Slang shaders MUST match `py_facet/rendering/ggx.py` constants verbatim:

| Operation | Locked `FP32` Formula / Constant |
| :--- | :--- |
| Roughness floor | `MIN_ROUGHNESS = 0.04f`, `MIN_ALPHA = 0.0016f`, `alpha = max(r * r, 0.0016f)` |
| Normal $z$-reconstruction | Project `xy` onto unit disk via `rsqrt(max(dot(xy, xy), 1.0f))`, `nz = sqrt(max(1.0f - dot(xy, xy), 1e-8f))`, normalize with `eps = 1e-8f` |
| Dot-product clamps | `ndotv = clamp(dot(N, V), 1e-4f, 1.0f)`, `ndotl = clamp(ndotl_raw, 0.0f, 1.0f)`, `ndotl_safe = max(ndotl, 1e-4f)` |
| GGX NDF $D$ | `denom_d = ndoth * ndoth * (alpha2 - 1.0f) + 1.0f`; `D = alpha2 / (PI * denom_d * denom_d + 1e-12f)` |
| Smith Visibility $V$ | `Vis = 0.5f / (lambda_v + lambda_l + 1e-7f)` |
| Back-facing guard | `lit_mask = (ndotl_raw > 0.0f) ? 1.0f : 0.0f` |
| sRGB OETF power clamp | `x <= 0.0031308f ? 12.92f * x : 1.055f * pow(max(x, 1e-12f), 1.0f / 2.4f) - 0.055f` |

---

## 3. Consequences

- **Positive**:
  - Verified zero NaN/Inf in both forward and backward passes at extreme smooth metal ($r = 0.01 \to \alpha = 0.0016$) and $80^\circ$ grazing views (`tests/test_phase1.py::test_fp32_ggx_extreme_smooth_metal_and_grazing_gradients`).
  - Clean separation between **model compression/quantization error** (`NFR-02` Layer 1) and **microfacet shading parity** (`NFR-02` Layer 2).
  - Zero ONNX/TensorRT/CUDA-extension build friction on Windows (`NFR-05`).
- **Trade-offs**:
  - Each neural model requires a small, dedicated Slang decoder function (~30–60 LOC each), which is deliberate and directly enables microarchitectural attribution (TMU vs. SSBO vs. SFU vs. CoopVec) in Section IV-C of the paper.
