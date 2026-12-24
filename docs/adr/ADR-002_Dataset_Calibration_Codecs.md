# ADR-002: Dataset Physical Purity, Roughness Calibration & Block-Codec Interop

- **Status**: Accepted & Frozen (`FACET-SRS-1.1.2`)
- **Date**: 2026-12-24
- **Related Requirements**: `DR-01`, `DR-02`, `DR-05`, `DR-06`, `FR-12`, `NFR-04`
- **Audit Origin**: Phase 1 Gate Review (`PH1-01`, `PH1-02`, `PH1-03`)

---

## 1. Context

During Phase 1 data curation and the subsequent independent Phase 1 Gate Review (`docs/04_reviews/Phase1_Gate_Review_Report.md`), four real-world photogrammetry and hardware codec issues surfaced:
1. **Upstream CC0 fabric `Metal` noise**: A full 762-texture Poly Haven metadata audit revealed that upstream photogrammetry exports attach non-physical grayscale `Metal` maps to several woven fabrics (`denim_fabric_03` up to `0.681`, `caban` up to `0.350`), while conversely exporting a non-physical constant `0.20` metallic map for galvanized iron (`corrugated_iron_02`).
2. **Scanned metal roughness bias**: Real-world outdoor/industrial scanned bare metals in Poly Haven typically exhibit weathered roughness (`0.28–0.94`), exceeding the `DR-01` specular stress regime ($r \in [0.08, 0.35]$) required to expose Cook-Torrance GGX normal/roughness error amplification.
3. **Mixed DDS container headers from `Compressonator` CLI**: Binary inspection of the 192 generated `.dds` files revealed that `Compressonator v4.6.0` emits a **148-byte DX10 header** with `DXGI_FORMAT_BC7_UNORM (98)` (NOT `SRGB=99`) for `albedo_bc7.dds`, while emitting **128-byte Legacy DX9 headers** (`FourCC = 'ATI2'` / `'ATI1'`) for `BC5` and `BC4`.
4. **Desktop GPU hardware codec boundaries**: Local hardware probing confirmed `textureCompressionBC = true` and `textureCompressionASTC_LDR/HDR = false` on RTX 4060 Laptop.

---

## 2. Decisions

### Decision 1: Explicit `metallic_policy` & Stratified 4×4 Dataset Curation (`DR-01`)
Every entry in `py_facet/data/catalog.py` declares an explicit `metallic_policy` logged verbatim to `assets/manifest.json`:
- `"force_dielectric"` ($m \equiv 0.0$): Applied to all 4 `high_freq_hard` materials, all 4 `woven_fabric` materials, and `m16_floor_tiles_02`, completely eliminating upstream fabric metallic noise.
- `"source_map"` (authentic Poly Haven `Metal` map, hard-failing if absent): Applied to `m02_metal_plate_02` ($\bar{m}=0.913$), `m03_corrugated_iron` ($\bar{m}=0.989$), `m13_metal_grate_rusty`, `m14_rusty_metal_04`, and `m15_metal_plate` (relocated from Group 1 to Group 4 with its native un-remapped roughness `[0.29, 0.80]` and high-contrast metal–dielectric mask `[0.00, 0.96]`, $\sigma_m = 0.232$).
- `"force_metal"` ($m \equiv 1.0$): Applied to physically bare/anodized metal sheets `m01_blue_metal_plate` (native low roughness $\bar{r} \approx 0.284$) and `m04_corrugated_iron_02` (correcting the upstream constant `0.20` export cap).
- Group 4 (`sharp_edge_mixed`) is transparently defined in `SRS.md` as **3 metal–dielectric boundaries + 1 glazed ceramic/grout roughness step** (`m16_floor_tiles_02`).

### Decision 2: OpenGL `+Y` Normal Standard & Documented `affine_p01_p99` Roughness Calibration (`DR-02`)
- Canonical normals strictly follow OpenGL tangent space (`+X` right, `+Y` up, `+Z` out). Two assets (`m03_corrugated_iron`, `m06_brick_pavement_02`) intentionally pull upstream `nor_dx` maps to continuously exercise DirectX `-Y → +Y` auto-flip, verified visually via the 4×4 top-lit hemisphere QA grid (`artifacts/qa/normal_spheres_grid.png`).
- Within `low_rough_metal`, `m01_blue_metal_plate` uses **100% native roughness** (no remap), while `m02`, `m03`, and `m04` apply a transparent affine percentile calibration (`affine_p01_p99`) mapping `[p01, p99]` to target sub-intervals inside `[0.08, 0.35]`. This preserves authentic scanned micro-scratch spatial spectra while ensuring GGX specular stress sensitivity; exact source/target intervals are logged in `assets/manifest.json` and reported in the paper methodology.

### Decision 3: Anti-Strawman Block Codecs, Mixed DDS Contract & 12.00 bpp Protocol (`DR-05`, `DR-06`, `FR-12`)
- **`BCn-Mip` encoding**: Linear-space Lanczos-3 downsampling + mandatory normal re-normalization at exact power-of-two engine mip levels ($256^2$ = 1.50 bpp, $512^2$ = 6.00 bpp, $1024^2$ = 24.00 bpp). Encoded with `Compressonator CLI v4.6.0 -EncodeWith HPC -Quality 1.0` (14.5× faster than default CPU mode while preserving ~47.5 dB 1024² quality). No synthetic non-power-of-two resolution is fabricated at 12.00 bpp (Table I/II mark `—`; Fig. 4a connects 6→24 bpp via a dashed envelope).
- **Mandatory Phase 3 `vk_facet` DDS Loading Contract**:
  1. Inspect `header.ddspf.dwFourCC` at byte offset `84`: if `"DX10"`, payload begins at offset **`148`**; if `"ATI1"` or `"ATI2"`, payload begins at offset **`128`**.
  2. For `albedo_bc7.dds`, **override** `DXGI_FORMAT_BC7_UNORM (98)` to **`VK_FORMAT_BC7_SRGB_BLOCK`** so GPU TMU performs exact hardware sRGB→Linear decode.
  3. Map `ATI2` → `VK_FORMAT_BC5_UNORM_BLOCK` (reconstruct $n_z$ in `FP32` from `rg * 2.0 - 1.0`), `ATI1` → `VK_FORMAT_BC4_UNORM_BLOCK`.
  4. Bind sampler with **`VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE`** and explicit `SampleLevel(..., 0)` to match PyTorch `F.interpolate(..., mode="bilinear", align_corners=False)` bit-for-bit at texture borders.
- **`ASTC-Var` offline reference (`NFR-04`)**: Encoded at native $1024^2$ via ARM `astcenc v5.7.1 -thorough` with `-cs` (Albedo), `-cl -normal` + `-dsw raz1` (unit 3-channel Normal), and `-cl -cw 1 1 0 0` (Rough/Metal RG packing). Strictly offline quality reference only; never loaded or timed on desktop Vulkan GPUs.

---

## 3. Consequences

- **Positive**: Every channel across all 16 materials obeys physical PBR constraints, verified automatically by `tests/test_phase1_gate.py`. Phase 3 Vulkan integration is shielded from silent gamma corruption (`BC7_UNORM` vs `BC7_SRGB`) and 20-byte header offset crashes (`148B` vs `128B`).
- **Paper Defense**: Transparently disclosing `affine_p01_p99` calibration and `metallic_policy` preempts reviewer concerns regarding dataset curation while keeping all assets 100% CC0 reproducible via a single CLI command.
