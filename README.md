# FACET

**F**idelity of **A**ppearance, **C**ompression, and **E**xecution on **T**ensor-shaders

> **Benchmarking Inductive Biases and Shader Co-Design of Compact Neural Representations for Relightable PBR Materials**

`FACET` is a single-GPU reproducible dual-stack benchmark combining **PyTorch differentiable quantization-aware training (`py_facet`)** with a **native C++20 Vulkan 1.4 / Slang fullscreen fragment evaluator (`vk_facet`)**. Under strictly matched serialized disk bitrates (**Iso-bpp**: `1.50`, `6.00`, `12.00 bpp`), FACET dissects how six machine learning function approximation paradigms propagate reconstruction error through the nonlinear `FP32` Cook-Torrance GGX microfacet operator and establishes the real-world **Rate–Shading Fidelity–Frame Latency** 3D Pareto frontier on consumer GPU silicon (`NVIDIA GeForce RTX 4060 Laptop`, `VK_NV_cooperative_vector`, native `BCn` TMU).

---

## Key Quantitative Findings (6.00 bpp, 16 Stratified Materials, RTX 4060 1080p)

| Method | Family / Path | Albedo PSNR ↑ | Normal MAE ↓ | Relit PSNR ↑ | LDR-FLIP ↓ | LPIPS ↓ | 1080p Scalar (ms) | 1080p CoopVec (ms) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`BCn-Mip`** ($512^2$) | Hardware TMU (`BC7/5/4`) | 33.64 dB | 3.46° | 27.96 dB | 0.0683 | 0.3241 | **0.1444** | — |
| **`ASTC-Var`** ($8\times 8$) | Offline Mobile Reference | 37.58 dB | 2.65° | 31.90 dB | 0.0496 | 0.0630 | — | — |
| **`Fourier-MLP`** | Global Spectral (`SSBO`) | 30.67 dB | 4.20° | 26.71 dB | 0.1096 | 0.4213 | 1,874.6 | — |
| **`SIREN`** | Global Periodic (`SSBO`) | 31.11 dB | 4.01° | 27.02 dB | 0.0932 | 0.5289 | 1,699.7 | — |
| **`Local 2D-RBF`** | $3\times 3$ Kernel (`SSBO`) | 30.35 dB | 4.47° | 25.92 dB | 0.1040 | 0.4967 | 0.1908 | — |
| **`Grid-KAN`** | Grid + 1D B-Spline (`SSBO`) | 31.09 dB | 3.44° | 27.59 dB | 0.0853 | 0.2734 | 3.0491 | — |
| **`Multi-Scale Grid`** | 4-lv `VkImage` + MLP ($W{=}32$) | 33.90 dB | **2.55°** | 30.63 dB | **0.0578** | 0.1270 | 2.3313 | **0.1782** (`13.1×`) |
| **`HashGrid`** (P1) | 8-lv Hash `SSBO` + MLP ($W{=}32$) | **34.33 dB** | 2.58° | **31.47 dB** | 0.0607 | **0.1154** | 2.6976 | 0.4850 (`5.6×`) |

- **Texture–Shading Disconnect**: Across 16 materials at 6.00 bpp, **7 of 8** methods show no statistically significant Spearman rank correlation ($p > 0.05$) between 2D Albedo PSNR and 8-view relit `LDR-FLIP` (only `HashGrid` exhibits weak $\rho = -0.529, p = 0.035$).
- **Tensor-Shader Parity with Hardware `BCn-Mip`**: Enabling `VK_NV_cooperative_vector` (`+114–178 B` runtime VRAM, `7→8` output padding, zero disk Iso-bpp inflation) accelerates `Multi-Scale Grid` by **`13.0×–15.4×`** (`W=16: 0.1492 ms`, within `+4.8 μs` of `BCn-Mip 6 bpp` and faster than `BCn-Mip 24 bpp`; `W=32: 0.1782 ms`), while exposing the `2.57×–3.04×` `SSBO` random-hash latency penalty in `HashGrid`.
- **Verified Cross-Stack Equivalence**: Zero Vulkan Validation Errors across all 15 pipelines; all 31 steady-boost (`2470–2550 MHz`) 1080p timing configs achieve 3-round `CV <= 1.26%`.

---

## Quickstart

Full environment setup, step-by-step commands, and troubleshooting are documented in [docs/05_guides/Reproducibility_and_Runbook.md](docs/05_guides/Reproducibility_and_Runbook.md).

```powershell
# 1. Install uv Python 3.13 + PyTorch CUDA 12.8 environment
uv sync

# 2. Build native Vulkan 1.4 / Slang evaluator (requires Vulkan SDK 1.4 + MSVC + Ninja)
cmake -S vk_facet -B vk_facet/build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build vk_facet/build --parallel

# 3. Regenerate all 7 publication figures, HDRI showcase spheres & 4 LaTeX tables from tracked logs
uv run python -m py_facet.cli plot --all

# 4. Run full regression & gate test suite
uv run pytest -q

# 5. Compile 10-page IEEE Transactions PDF (7 figures, 4 tables, 36 references)
Push-Location paper; latexmk -pdf -interaction=nonstopmode main.tex; Pop-Location
```

---

## Repository Layout & Documentation Hub

- **Lifecycle Documentation Hub**: [docs/README.md](docs/README.md)
- **Software & Paper Requirements Specification**: [docs/01_requirements/SRS.md](docs/01_requirements/SRS.md) (`FACET-SRS-1.1.3`)
- **Single-GPU Reproducibility Runbook**: [docs/05_guides/Reproducibility_and_Runbook.md](docs/05_guides/Reproducibility_and_Runbook.md)
- **Paper Authoring & Build Guide**: [paper/README.md](paper/README.md)

```text
FACET/
├── docs/           # Full lifecycle docs (SRS, HLD/LLDs, Test Plan, Parity/Bench Report, Gate Reviews, Runbook, ADRs)
├── assets/         # 16 stratified 1K CC0 PBR manifest, analytic lights_quant.json, showcase HDRIs
├── configs/        # YAML experiment configs (phase2_p0.yaml, phase2_p1.yaml)
├── py_facet/       # uv Python 3.13 + CUDA 12.8 stack: Iso-bpp balancer, 6 ML models, STE QAT, GGX, metrics & plots
├── vk_facet/       # C++20 Vulkan 1.4 + Slang offscreen evaluator (.facet loader, Scalar/CoopVec/BCn, VkQueryPool)
├── artifacts/      # Tracked SSOT logs (metrics_summary.csv 544x33, phase3_parity.json, phase3_bench.json, budget_audit.json)
├── tests/          # Automated pytest gate suite (Phase 1-4 verification)
└── paper/          # Self-contained IEEE Transactions LaTeX source (IEEEtran.cls/bst, main.tex, references.bib, figures/, tables/)
```

---

## Citation & License

```bibtex
@misc{zhou2026facet,
  author = {Yushan Zhou},
  title  = {{FACET}: Benchmarking Inductive Biases and Shader Co-Design of Compact Neural Representations for Relightable {PBR} Materials},
  year   = {2026},
  note   = {College of Software, Jilin University}
}
```

Released under the [MIT License](LICENSE). All bundled PBR materials and HDRIs are public domain (CC0) from Poly Haven.
