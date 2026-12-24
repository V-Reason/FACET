"""Desktop BCn-Mip (DR-05) and mobile offline ASTC-Var (DR-06) block-compression baselines.

Strictly implements FACET-SRS-1.1.2:
- DR-05 (BCn-Mip): Power-of-two engine mip levels 256^2 (1.50 bpp), 512^2 (6.00 bpp),
  1024^2 (24.00 bpp). Linear-space Lanczos-3 downsampling with mandatory normal
  re-normalization; Compressonator CLI (-EncodeWith HPC -Quality 1.0) encoding to DDS
  (BC7 + BC5 + BC4 x 2).
  IMPORTANT Phase 3 vk_facet DDS Interop Contract (PH1-02 / ADR-002):
    * albedo_bc7.dds uses a 148-byte DX10 header with DXGI_FORMAT_BC7_UNORM (98) even
      though pixel data is IEC sRGB; vk_facet MUST override to VK_FORMAT_BC7_SRGB_BLOCK.
    * normal_bc5.dds (FourCC 'ATI2') and rough/metal_bc4.dds (FourCC 'ATI1') use 128-byte
      Legacy DX9 headers (no 20-byte DX10 extension); vk_facet MUST dispatch header size
      by pixelFormat.fourCC == 'DX10' (148B) vs legacy (128B).
    * Bilinear upsampling uses align_corners=False (border clamp), matching Vulkan
      VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE + SampleLevel(..., 0).
- DR-06 (ASTC-Var): ARM astcenc (-thorough) across 12x12 (2.67 bpp), 8x8 (6.00 bpp),
  6x6 (10.67 bpp), 4x4 (24.00 bpp) using anti-strawman flags (-cs for Albedo,
  -cl -normal + -dsw raz1 for Normal XY, -cl -cw 1 1 0 0 for Rough/Metal RG).
"""

from __future__ import annotations

import json
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from tqdm import tqdm

from py_facet.data.color import (
    downsample_pbr_lanczos3,
    linear_to_srgb_np,
    pack_normal_xyz_to_uint8,
    reconstruct_normal_xyz_np,
    srgb_to_linear_np,
)
from py_facet.tools.setup_external_tools import find_astcenc, find_compressonator

BCN_RES_TIERS: tuple[tuple[int, float], ...] = (
    (256, 1.50),
    (512, 6.00),
    (1024, 24.00),
)

# 3 packed textures at 1024x1024: each ASTC block is 128 bits = 16 bytes
ASTC_BLOCK_TIERS: tuple[tuple[str, int, float], ...] = (
    ("12x12", 12, 3.0 * 128.0 / (12 * 12)),  # 2.6667 bpp
    ("8x8", 8, 3.0 * 128.0 / (8 * 8)),       # 6.0000 bpp (exact)
    ("6x6", 6, 3.0 * 128.0 / (6 * 6)),       # 10.6667 bpp
    ("4x4", 4, 3.0 * 128.0 / (4 * 4)),       # 24.0000 bpp (exact)
)


@dataclass
class BaselineArtifact:
    material_id: str
    category: str
    model: str
    target_bpp: float
    actual_bpp: float
    reconstructed_npz: Path
    encoded_bytes: int


def _run_cli(cmd: list[str]) -> None:
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(
            f"CLI failed (rc={proc.returncode}): {' '.join(cmd)}\n"
            f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )


def _bilinear_upsample_hwc(arr: np.ndarray, target_res: int = 1024) -> np.ndarray:
    """Bilinear upsample (H, W, C) float32 matching GPU TMU SampleLevel(..., 0) semantics."""
    if arr.shape[0] == target_res and arr.shape[1] == target_res:
        return arr.astype(np.float32)
    t = torch.from_numpy(arr.astype(np.float32)).permute(2, 0, 1).unsqueeze(0)
    up = F.interpolate(t, size=(target_res, target_res), mode="bilinear", align_corners=False)
    return up.squeeze(0).permute(1, 2, 0).numpy().astype(np.float32)


def _load_png_rgb_01(path: Path) -> np.ndarray:
    with Image.open(path) as img:
        return np.asarray(img.convert("RGB"), dtype=np.float32) / 255.0


def _load_png_rgba_01(path: Path) -> np.ndarray:
    with Image.open(path) as img:
        return np.asarray(img.convert("RGBA"), dtype=np.float32) / 255.0


def _load_png_gray_01(path: Path) -> np.ndarray:
    with Image.open(path) as img:
        # Compressonator BC4 decode outputs RGB where R=G=B or L; take first channel cleanly
        arr = np.asarray(img, dtype=np.float32) / 255.0
        if arr.ndim == 3:
            return arr[..., 0]
        return arr


def _dds_payload_bytes(res: int, bpp_format: int) -> int:
    blocks = (res // 4) * (res // 4)
    bytes_per_block = 16 if bpp_format == 8 else 8
    return blocks * bytes_per_block


def run_bcn_for_material(
    mat_rec: dict[str, Any],
    repo_root: Path,
    cmp_exe: Path,
    force: bool = False,
) -> list[BaselineArtifact]:
    mat_id = mat_rec["material_id"]
    category = mat_rec["category"]
    canon = np.load(repo_root / mat_rec["canonical_npz"])
    alb_gt = canon["albedo_lin"]
    nxy_gt = canon["normal_xy"]
    r_gt = canon["roughness"]
    m_gt = canon["metallic"]

    outputs: list[BaselineArtifact] = []
    for res, target_bpp in BCN_RES_TIERS:
        out_dir = repo_root / "artifacts" / "baselines" / "bcn" / mat_id / f"{res}"
        out_dir.mkdir(parents=True, exist_ok=True)
        npz_out = out_dir / "reconstructed_1024.npz"

        dds_alb = out_dir / "albedo_bc7.dds"
        dds_nrm = out_dir / "normal_bc5.dds"
        dds_rgh = out_dir / "rough_bc4.dds"
        dds_met = out_dir / "metal_bc4.dds"

        # Expected exact GPU block payload bytes (BC7: 8bpp, BC5: 8bpp, BC4x2: 8bpp = 24bpp at res^2)
        expected_payload = (
            _dds_payload_bytes(res, 8)
            + _dds_payload_bytes(res, 8)
            + _dds_payload_bytes(res, 4)
            + _dds_payload_bytes(res, 4)
        )
        actual_bpp = 8.0 * expected_payload / (1024.0 * 1024.0)

        if npz_out.exists() and dds_alb.exists() and dds_nrm.exists() and not force:
            outputs.append(
                BaselineArtifact(mat_id, category, "BCn-Mip", target_bpp, actual_bpp, npz_out, expected_payload)
            )
            continue

        # 1. Linear-space Lanczos-3 downsampling + normal re-normalization (DR-05)
        alb_ds, nxy_ds, r_ds, m_ds = downsample_pbr_lanczos3(alb_gt, nxy_gt, r_gt, m_gt, res)

        in_alb = out_dir / "_in_albedo_srgb.png"
        in_nrm = out_dir / "_in_normal_xy.png"
        in_rgh = out_dir / "_in_rough.png"
        in_met = out_dir / "_in_metal.png"

        Image.fromarray(np.rint(linear_to_srgb_np(alb_ds) * 255.0).astype(np.uint8), mode="RGB").save(in_alb)

        # Pack OpenGL +Y normal_xy into R, G channels (B=255 dummy, BC5 encodes only R & G)
        n_rg = np.clip(nxy_ds * 0.5 + 0.5, 0.0, 1.0)
        n_rgb = np.concatenate([n_rg, np.ones((res, res, 1), dtype=np.float32)], axis=-1)
        Image.fromarray(np.rint(n_rgb * 255.0).astype(np.uint8), mode="RGB").save(in_nrm)
        Image.fromarray(np.rint(np.clip(r_ds[..., 0], 0.0, 1.0) * 255.0).astype(np.uint8), mode="L").save(in_rgh)
        Image.fromarray(np.rint(np.clip(m_ds[..., 0], 0.0, 1.0) * 255.0).astype(np.uint8), mode="L").save(in_met)

        # 2. Encode to DDS via Compressonator CLI (-EncodeWith HPC -Quality 1.0, AVX2 multi-core).
        #    Note: BC7 writes a 148B DX10 header (DXGI_FORMAT_BC7_UNORM=98; override to VK_FORMAT_BC7_SRGB_BLOCK
        #    in vk_facet), while BC5 ('ATI2') and BC4 ('ATI1') write 128B legacy DX9 DDS headers.
        _run_cli(
            [str(cmp_exe), "-silent", "-noprogress", "-EncodeWith", "HPC", "-fd", "BC7", "-Quality", "1.0", str(in_alb), str(dds_alb)]
        )
        _run_cli(
            [str(cmp_exe), "-silent", "-noprogress", "-EncodeWith", "HPC", "-fd", "BC5", "-Quality", "1.0", str(in_nrm), str(dds_nrm)]
        )
        _run_cli(
            [str(cmp_exe), "-silent", "-noprogress", "-EncodeWith", "HPC", "-fd", "BC4", "-Quality", "1.0", str(in_rgh), str(dds_rgh)]
        )
        _run_cli(
            [str(cmp_exe), "-silent", "-noprogress", "-EncodeWith", "HPC", "-fd", "BC4", "-Quality", "1.0", str(in_met), str(dds_met)]
        )

        # 3. Decode DDS back to lossless PNG for Phase 1 quality evaluation
        dec_alb = out_dir / "_dec_albedo.png"
        dec_nrm = out_dir / "_dec_normal.png"
        dec_rgh = out_dir / "_dec_rough.png"
        dec_met = out_dir / "_dec_metal.png"

        _run_cli([str(cmp_exe), "-silent", "-noprogress", str(dds_alb), str(dec_alb)])
        _run_cli([str(cmp_exe), "-silent", "-noprogress", str(dds_nrm), str(dec_nrm)])
        _run_cli([str(cmp_exe), "-silent", "-noprogress", str(dds_rgh), str(dec_rgh)])
        _run_cli([str(cmp_exe), "-silent", "-noprogress", str(dds_met), str(dec_met)])

        # 4. Convert to canonical linear FP32 & bilinearly upsample to 1024^2 (matching GPU TMU)
        alb_lin_dec = srgb_to_linear_np(_load_png_rgb_01(dec_alb))
        alb_1024 = np.clip(_bilinear_upsample_hwc(alb_lin_dec, 1024), 0.0, 1.0)

        nrm_rgb_dec = _load_png_rgb_01(dec_nrm)
        nrm_xy_dec = nrm_rgb_dec[..., :2] * 2.0 - 1.0
        nrm_xy_1024 = _bilinear_upsample_hwc(nrm_xy_dec, 1024)
        nrm_xyz_1024 = reconstruct_normal_xyz_np(nrm_xy_1024)
        nrm_xy_1024 = nrm_xyz_1024[..., :2].astype(np.float32)

        r_dec = _load_png_gray_01(dec_rgh)[..., None]
        m_dec = _load_png_gray_01(dec_met)[..., None]
        r_1024 = np.clip(_bilinear_upsample_hwc(r_dec, 1024), 0.0, 1.0)
        m_1024 = np.clip(_bilinear_upsample_hwc(m_dec, 1024), 0.0, 1.0)

        np.savez(
            npz_out,
            albedo_lin=alb_1024.astype(np.float32),
            normal_xy=nrm_xy_1024.astype(np.float32),
            roughness=r_1024.astype(np.float32),
            metallic=m_1024.astype(np.float32),
        )

        # Clean up temporary intermediate PNGs (keep .dds and reconstructed_1024.npz)
        for tmp in (in_alb, in_nrm, in_rgh, in_met, dec_alb, dec_nrm, dec_rgh, dec_met):
            if tmp.exists():
                tmp.unlink()

        outputs.append(
            BaselineArtifact(mat_id, category, "BCn-Mip", target_bpp, actual_bpp, npz_out, expected_payload)
        )
    return outputs


def run_astc_for_material(
    mat_rec: dict[str, Any],
    repo_root: Path,
    astc_exe: Path,
    force: bool = False,
) -> list[BaselineArtifact]:
    mat_id = mat_rec["material_id"]
    category = mat_rec["category"]
    canon = np.load(repo_root / mat_rec["canonical_npz"])
    alb_gt = canon["albedo_lin"]
    nxy_gt = canon["normal_xy"]
    r_gt = canon["roughness"]
    m_gt = canon["metallic"]

    base_dir = repo_root / "artifacts" / "baselines" / "astc" / mat_id
    base_dir.mkdir(parents=True, exist_ok=True)

    # Prepare 3 packed 1024^2 input PNGs once per material
    in_alb = base_dir / "_in_albedo_srgb.png"
    in_nrm = base_dir / "_in_normal_xy.png"
    in_rm = base_dir / "_in_rm_rg.png"

    outputs: list[BaselineArtifact] = []
    need_any = force or any(
        not (base_dir / blk_name / "reconstructed_1024.npz").exists() for blk_name, _, _ in ASTC_BLOCK_TIERS
    )
    if need_any:
        Image.fromarray(np.rint(linear_to_srgb_np(alb_gt) * 255.0).astype(np.uint8), mode="RGB").save(in_alb)

        # astcenc -normal expects true 3-component unit normal (R=X, G=Y, B=Z) for angular optimization
        n_xyz_gt = reconstruct_normal_xyz_np(nxy_gt)
        Image.fromarray(pack_normal_xyz_to_uint8(n_xyz_gt), mode="RGB").save(in_nrm)

        # Roughness + Metallic packed into R, G (B=0, A=255) with -cw 1 1 0 0
        rm_rgba = np.concatenate(
            [
                np.clip(r_gt, 0.0, 1.0),
                np.clip(m_gt, 0.0, 1.0),
                np.zeros((1024, 1024, 1), dtype=np.float32),
                np.ones((1024, 1024, 1), dtype=np.float32),
            ],
            axis=-1,
        )
        Image.fromarray(np.rint(rm_rgba * 255.0).astype(np.uint8), mode="RGBA").save(in_rm)

    for blk_name, blk_dim, target_bpp in ASTC_BLOCK_TIERS:
        out_dir = base_dir / blk_name
        out_dir.mkdir(parents=True, exist_ok=True)
        npz_out = out_dir / "reconstructed_1024.npz"

        blocks_1d = (1024 + blk_dim - 1) // blk_dim
        payload_bytes = 3 * blocks_1d * blocks_1d * 16  # 16 bytes per ASTC block x 3 textures
        actual_bpp = 8.0 * payload_bytes / (1024.0 * 1024.0)

        if npz_out.exists() and not force:
            outputs.append(
                BaselineArtifact(mat_id, category, "ASTC-Var", round(target_bpp, 4), actual_bpp, npz_out, payload_bytes)
            )
            continue

        astc_alb = out_dir / "albedo.astc"
        astc_nrm = out_dir / "normal.astc"
        astc_rm = out_dir / "rm.astc"

        dec_alb = out_dir / "_dec_albedo.png"
        dec_nrm = out_dir / "_dec_normal.png"
        dec_rm = out_dir / "_dec_rm.png"

        # Anti-strawman DR-06 astcenc encoding flags:
        # - Albedo: -cs -thorough
        # - Normal XY: -cl -normal -thorough (astcenc -normal packs R->RGB, G->A; decode with -dsw rag1 -> R=x, G=y)
        # - Rough/Metal RG: -cl -cw 1 1 0 0 -thorough
        _run_cli([str(astc_exe), "-cs", str(in_alb), str(astc_alb), blk_name, "-thorough", "-silent"])
        _run_cli([str(astc_exe), "-ds", str(astc_alb), str(dec_alb), "-silent"])

        _run_cli([str(astc_exe), "-cl", str(in_nrm), str(astc_nrm), blk_name, "-thorough", "-normal", "-silent"])
        _run_cli([str(astc_exe), "-dl", str(astc_nrm), str(dec_nrm), "-dsw", "raz1", "-silent"])

        _run_cli(
            [str(astc_exe), "-cl", str(in_rm), str(astc_rm), blk_name, "-thorough", "-cw", "1", "1", "0", "0", "-silent"]
        )
        _run_cli([str(astc_exe), "-dl", str(astc_rm), str(dec_rm), "-silent"])

        alb_dec = srgb_to_linear_np(_load_png_rgb_01(dec_alb))
        nrm_dec_rgb = _load_png_rgb_01(dec_nrm)
        # With -dsw raz1: R = original R (nx), G = original A (ny), B = reconstructed nz
        nrm_xy_dec = nrm_dec_rgb[..., :2] * 2.0 - 1.0
        nrm_xyz_dec = reconstruct_normal_xyz_np(nrm_xy_dec)
        nrm_xy_dec = nrm_xyz_dec[..., :2].astype(np.float32)

        rm_dec = _load_png_rgba_01(dec_rm)
        r_dec = np.clip(rm_dec[..., 0:1], 0.0, 1.0)
        m_dec = np.clip(rm_dec[..., 1:2], 0.0, 1.0)

        np.savez(
            npz_out,
            albedo_lin=alb_dec.astype(np.float32),
            normal_xy=nrm_xy_dec.astype(np.float32),
            roughness=r_dec.astype(np.float32),
            metallic=m_dec.astype(np.float32),
        )

        for tmp in (dec_alb, dec_nrm, dec_rm):
            if tmp.exists():
                tmp.unlink()

        outputs.append(
            BaselineArtifact(mat_id, category, "ASTC-Var", round(target_bpp, 4), actual_bpp, npz_out, payload_bytes)
        )

    for tmp in (in_alb, in_nrm, in_rm):
        if tmp.exists():
            tmp.unlink()
    return outputs


def run_all_block_baselines(
    repo_root: Path,
    force: bool = False,
    only_materials: set[str] | None = None,
) -> list[BaselineArtifact]:
    manifest = json.loads((repo_root / "assets" / "manifest.json").read_text(encoding="utf-8"))
    tools_dir = repo_root / "tools"
    cmp_exe = find_compressonator(tools_dir)
    astc_exe = find_astcenc(tools_dir)
    if cmp_exe is None or astc_exe is None:
        raise RuntimeError("External tools missing. Run `uv run python -m py_facet.cli setup-tools` first.")

    all_artifacts: list[BaselineArtifact] = []
    for mat_rec in tqdm(manifest["materials"], desc="Running BCn-Mip & ASTC-Var baselines"):
        mat_force = force and (only_materials is None or mat_rec["material_id"] in only_materials)
        all_artifacts.extend(run_bcn_for_material(mat_rec, repo_root, cmp_exe, force=mat_force))
        all_artifacts.extend(run_astc_for_material(mat_rec, repo_root, astc_exe, force=mat_force))
    return all_artifacts
