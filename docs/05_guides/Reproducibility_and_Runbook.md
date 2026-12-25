# FACET Single-GPU Reproducibility Guide & Runbook

> **Document Scope**: `docs/05_guides/Reproducibility_and_Runbook.md` (`FACET-SRS-1.1.3` / `CR-04`)  
> **Reference Hardware**: NVIDIA GeForce RTX 4060 Laptop GPU (8,188 MiB VRAM, Ada Lovelace, Vulkan 1.4.357, `VK_NV_cooperative_vector` rev 4)  
> **Operating System**: Windows 11 (x64), AC power + High-Performance power plan

---

## 1. Environment Prerequisites

### 1.1 Python / PyTorch Stack (`py_facet`)
- **Package manager**: [`uv`](https://docs.astral.sh/uv/)
- **Python**: `3.13` (managed automatically by `uv`, no manual CUDA extension compilation required — `NFR-05`)
- **PyTorch**: Official CUDA 12.8 wheels (`torch>=2.6.0`, verified on `2.11.0+cu128`)

```powershell
# From repository root (pure ASCII path without spaces, e.g., <path-to-FACET>)
uv sync
uv run python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

### 1.2 Native Vulkan 1.4 / Slang Stack (`vk_facet`)
- **Compiler**: Visual Studio 2022 (MSVC C++20 `19.44+`) + CMake (`>=3.25`) + Ninja
- **Vulkan SDK**: LunarG Vulkan SDK `1.4.370.0+` (includes `slangc`, Vulkan 1.4 headers, and `VK_LAYER_KHRONOS_validation`)

```powershell
# Configure and build Release binary + 35 SPIR-V 1.6 shader modules
$env:VULKAN_SDK = (Get-ChildItem "C:\VulkanSDK" -Directory | Sort-Object Name -Descending | Select-Object -First 1).FullName
cmake -S vk_facet -B vk_facet/build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build vk_facet/build --parallel

# Probe GPU capabilities & VK_NV_cooperative_vector support (NFR-04)
.\vk_facet\build\vk_facet.exe --mode probe
```

### 1.3 LaTeX Paper Build Stack (`paper/`)
- **Local primary**: TeX Live 2026 (`pdflatex`, `bibtex`, `latexmk`) — requires only standard core packages (`amsmath`, `amssymb`, `array`, `booktabs`, `cite`, `graphicx`, `microtype`, `url`, `xcolor`, `hyperref`).
- **Cloud alternative**: Upload the entire `paper/` folder (which bundles official `IEEEtran.cls` and `IEEEtran.bst`) directly to **Overleaf** for identical compilation.

---

## 2. End-to-End Reproduction Pipeline (Phase 1 to Phase 4)

All commands are non-interactive, deterministic (`--seed 42`), and support safe resume if interrupted (`NFR-06`).

### Step 1: External Codecs & 16-Material Stratified Dataset (`Phase 1`)
```powershell
# Download portable Compressonator CLI (v4.6.0) and ARM astcenc (v5.7.1)
uv run python -m py_facet.cli setup-tools

# Download, normalize (OpenGL +Y, force_dielectric, affine_p01_p99), and verify 16 PBR assets + 2 HDRIs
uv run python -m py_facet.cli prepare

# Encode 192 BCn-Mip (.dds) and 192 ASTC-Var (.astc) baseline textures
uv run python -m py_facet.cli baselines

# Evaluate Phase 1 baselines -> artifacts/phase1_baselines_summary.csv (112 rows)
uv run python -m py_facet.cli eval --phase1
```

### Step 2: Neural Training, STE QAT & `.facet` Export (`Phase 2`)
```powershell
# Smoke test (500 steps, single material, writes under artifacts/smoke/)
uv run python -m py_facet.cli train --config configs/phase2_p0.yaml --materials m01_blue_metal_plate --models multiscale_grid --bpps 6.0 --steps 500 --smoke

# Full P0 production matrix (240 TexMSE + 20 PhysHybrid = 260 runs, ~4.5h on RTX 4060, peak VRAM <= 1.35 GiB)
uv run python -m py_facet.cli train --config configs/phase2_p0.yaml

# Optional P1 extension (48 HashGrid TexMSE + 4 HashGrid PhysHybrid + 8 MS-Grid W=16/64 = 60 runs, ~1.0h)
uv run python -m py_facet.cli train --config configs/phase2_p1.yaml

# Refresh export_manifest.json (SHA256/CRC32) & Table I budget_audit.json, then evaluate all 320 models
uv run python -m py_facet.cli export --budget-audit
uv run python -m py_facet.cli eval --phase2
```

### Step 3: Native Vulkan Parity, 1080p Steady-Boost Timing & SSOT Merge (`Phase 3`)
> **Important (`NFR-03`)**: Plug into **AC power** and select Windows **High Performance** mode before benchmarking to prevent laptop battery DVFS throttling.

```powershell
# Run Validation Layers (0 Errors), negative header/CRC tests, NFR-04 probes, and Layer 1/2 parity -> artifacts/phase3_parity.json
uv run python -m py_facet.cli phase3 --parity

# Run 3-round randomized 1080p vkCmdWriteTimestamp2 benchmark (31 configs, CV <= 1.26%) -> artifacts/phase3_bench.json
uv run python -m py_facet.cli phase3 --bench --rounds 3 --cooldown 1.5

# Merge Phase 1 + 2 + 3 into the 544-row x 33-col SSOT CSV -> artifacts/metrics_summary.csv
uv run python -m py_facet.cli phase3 --merge
```

### Step 4: Publication Figures, LaTeX Tables & PDF Compilation (`Phase 4`)
```powershell
# Generate FR-18 HDRI showcase spheres, Figs 1-5 (PDF), and Tables I-IV (.tex)
uv run python -m py_facet.cli plot --all

# Compile IEEE Transactions manuscript -> paper/main.pdf (10 pages, 0 errors)
Push-Location paper
latexmk -pdf -interaction=nonstopmode main.tex
Pop-Location
```

---

## 3. Automated Regression & Gate Verification

```powershell
# Run full unit + Phase 1/2/3/4 gate test suite (NFR-02, NFR-03, NFR-07, PH3-03, PR-01..12)
uv run pytest -q
```

---

## 4. Troubleshooting Guide

| Symptom | Root Cause | Resolution |
| :--- | :--- | :--- |
| **`vk_facet` exits with `[FACET_ERROR]` on `--exec coopvec`** | GPU or driver does not expose `VK_NV_cooperative_vector` (`NFR-04` forbids silent fallback). | Upgrade NVIDIA driver ($\ge 570+$ / `621.47`) on Turing/Ampere/Ada/Blackwell, or use `--exec scalar`. |
| **WDDM `VK_ERROR_DEVICE_LOST` (`-4`) on `Fourier-MLP`/`SIREN` 6–12 bpp** | Single 1080p dispatch exceeds Windows 2,000\,ms TDR timeout. | `phase3_driver.py` automatically passes `--tiles 2/4/8` horizontal scissor strips; pass `--tiles 8` manually if invoking `vk_facet.exe` directly. |
| **Benchmark `CV > 2.0%` or clock drops below `2400 MHz`** | Laptop on battery, thermal throttling, or insufficient warmup on `< 0.6 ms` shaders. | Switch to AC power, close GPU-active background apps, and keep the unified `warmup=3000` setting for sub-0.6\,ms kernels (`PH3-01`). |
| **TeX Live missing Courier bold (`pcrb7t`) or `IEEEtran.bst`** | Minimal TeX Live installation. | `paper/main.tex` uses core `cmtt` monospace and `paper/IEEEtran.bst` is bundled directly in `paper/`. |
| **Downstream CSV quality averages look inflated/shifted** | Forgetting `PH3-03` deduplication on `metrics_summary.csv`. | Always filter `exec_path in {"tmu", "offline_only", "scalar"}` and `loss_type in {"TexMSE", "N/A"}` for quality aggregation; restrict `W=16/32/64` to the 4 representative materials. |
