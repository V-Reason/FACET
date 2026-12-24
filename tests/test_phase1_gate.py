"""Phase 1 & 1.5 integration gate tests verifying on-disk assets, binary headers, and CSV invariants.

Validates FACET-SRS-1.1.2 DR-01, DR-02, DR-04, DR-05, DR-06, FR-16, and IR-02 on real
generated Phase 1 artifacts (zero synthetic mocking).
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import struct
from pathlib import Path

import numpy as np
import pytest

from py_facet.baselines.block_compress import ASTC_BLOCK_TIERS, BCN_RES_TIERS
from py_facet.data.color import reconstruct_normal_xyz_np
from py_facet.metrics.evaluator import IR02_COLUMNS, compute_spearman_psnr_flip

REPO_ROOT = Path(__file__).resolve().parents[1]
MANIFEST_PATH = REPO_ROOT / "assets" / "manifest.json"
PHASE1_CSV = REPO_ROOT / "artifacts" / "phase1_baselines_summary.csv"


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


@pytest.mark.skipif(not MANIFEST_PATH.exists(), reason="Phase 1 assets/manifest.json not prepared")
def test_manifest_and_physical_stratification_invariants() -> None:
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    assert manifest["spec_version"] == "FACET-SRS-1.1.2"
    assert manifest["material_count"] == 16
    assert manifest["canonical_normal_convention"] == "opengl_plus_y"

    mats = manifest["materials"]
    assert len(mats) == 16

    by_cat: dict[str, list[dict]] = {}
    expected_ids: set[str] = set()
    for m in mats:
        by_cat.setdefault(m["category"], []).append(m)
        expected_ids.add(m["material_id"])

        npz_path = REPO_ROOT / m["canonical_npz"]
        assert npz_path.exists(), f"Missing canonical.npz: {npz_path}"
        assert _sha256(npz_path) == m["canonical_sha256"], f"SHA256 mismatch for {m['material_id']}"

        with np.load(npz_path) as data:
            alb = data["albedo_lin"]
            nxy = data["normal_xy"]
            rgh = data["roughness"]
            met = data["metallic"]

        assert alb.shape == (1024, 1024, 3) and alb.dtype == np.float32
        assert nxy.shape == (1024, 1024, 2) and nxy.dtype == np.float32
        assert rgh.shape == (1024, 1024, 1) and rgh.dtype == np.float32
        assert met.shape == (1024, 1024, 1) and met.dtype == np.float32

        for name, arr in (("albedo_lin", alb), ("normal_xy", nxy), ("roughness", rgh), ("metallic", met)):
            assert np.all(np.isfinite(arr)), f"Non-finite values in {m['material_id']}.{name}"

        norms = np.linalg.norm(reconstruct_normal_xyz_np(nxy), axis=-1)
        assert float(np.max(np.abs(norms - 1.0))) <= 1e-5

        # Physical channel invariants per category (PH1-01 closure)
        cat = m["category"]
        if cat in ("high_freq_hard", "woven_fabric"):
            assert float(met.max()) == 0.0, f"Dielectric {m['material_id']} contaminated with metallic={met.max()}"
        elif cat == "low_rough_metal":
            assert float(met.mean()) >= 0.90, f"Low-rough metal {m['material_id']} metallic mean too low: {met.mean()}"
            assert float(rgh.mean()) <= 0.35, f"Low-rough metal {m['material_id']} roughness mean too high: {rgh.mean()}"

    assert set(by_cat.keys()) == {"low_rough_metal", "high_freq_hard", "woven_fabric", "sharp_edge_mixed"}
    for cat, items in by_cat.items():
        assert len(items) == 4, f"Category {cat} has {len(items)} != 4 materials"

    # At least 3 of 4 sharp_edge_mixed materials must exhibit genuine metal-dielectric dynamic range
    mixed_dynamic = 0
    for m in by_cat["sharp_edge_mixed"]:
        if m["stats"]["metallic_max"] >= 0.70 and m["stats"]["metallic_std"] >= 0.10:
            mixed_dynamic += 1
    assert mixed_dynamic >= 3, f"Expected >=3 metal-dielectric mixed materials, got {mixed_dynamic}"

    # Ensure zero orphan material directories under assets/materials/
    actual_mat_dirs = {p.name for p in (REPO_ROOT / "assets" / "materials").iterdir() if p.is_dir()}
    assert actual_mat_dirs == expected_ids, f"Orphan/missing dirs: {actual_mat_dirs ^ expected_ids}"

    # Verify DR-04 showcase HDRIs exist and match SHA256
    assert len(manifest["showcase_hdris"]) == 2
    for h in manifest["showcase_hdris"]:
        hp = REPO_ROOT / h["path"]
        assert hp.exists() and _sha256(hp) == h["sha256"]

    # Verify QA normal-spheres grid exists
    assert (REPO_ROOT / manifest["qa_normal_spheres_grid"]).exists()


@pytest.mark.skipif(not MANIFEST_PATH.exists(), reason="Phase 1 assets/manifest.json not prepared")
def test_compressed_baseline_binary_headers_and_payloads() -> None:
    """Verify all 192 DDS and 192 ASTC files conform to exact PH1-02 / DR-05 / DR-06 binary layouts."""
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    dds_checked = 0
    astc_checked = 0

    for m in manifest["materials"]:
        mat_id = m["material_id"]

        # 1. BCn-Mip: 3 tiers x 4 DDS files = 12 per material (192 total)
        for res, _ in BCN_RES_TIERS:
            bdir = REPO_ROOT / "artifacts" / "baselines" / "bcn" / mat_id / f"{res}"
            blocks = (res // 4) * (res // 4)
            specs = (
                ("albedo_bc7.dds", 148, b"DX10", 98, blocks * 16),
                ("normal_bc5.dds", 128, b"ATI2", None, blocks * 16),
                ("rough_bc4.dds", 128, b"ATI1", None, blocks * 8),
                ("metal_bc4.dds", 128, b"ATI1", None, blocks * 8),
            )
            for fname, hdr_sz, exp_fourcc, exp_dxgi, exp_payload in specs:
                fpath = bdir / fname
                assert fpath.exists(), f"Missing DDS: {fpath}"
                raw = fpath.read_bytes()
                assert raw[:4] == b"DDS ", f"Bad DDS magic in {fpath}"
                assert raw[84:88] == exp_fourcc, f"Unexpected FourCC {raw[84:88]!r} != {exp_fourcc!r} in {fpath}"
                if exp_dxgi is not None:
                    dxgi = struct.unpack_from("<I", raw, 128)[0]
                    assert dxgi == exp_dxgi, f"Unexpected DXGI format {dxgi} != {exp_dxgi} in {fpath}"
                assert len(raw) == hdr_sz + exp_payload, (
                    f"DDS size mismatch in {fpath}: got {len(raw)}, expected {hdr_sz + exp_payload}"
                )
                dds_checked += 1

        # 2. ASTC-Var: 4 tiers x 3 ASTC files = 12 per material (192 total)
        for blk_name, blk_dim, _ in ASTC_BLOCK_TIERS:
            adir = REPO_ROOT / "artifacts" / "baselines" / "astc" / mat_id / blk_name
            blocks_1d = (1024 + blk_dim - 1) // blk_dim
            exp_total = 16 + blocks_1d * blocks_1d * 16
            for fname in ("albedo.astc", "normal.astc", "rm.astc"):
                fpath = adir / fname
                assert fpath.exists(), f"Missing ASTC: {fpath}"
                raw = fpath.read_bytes()
                magic, bx, by, bz = struct.unpack_from("<IBBB", raw, 0)
                assert magic == 0x5CA1AB13, f"Bad ASTC magic in {fpath}"
                assert (bx, by, bz) == (blk_dim, blk_dim, 1), f"Bad ASTC block dim {(bx, by, bz)} in {fpath}"
                assert len(raw) == exp_total, f"ASTC size mismatch in {fpath}: {len(raw)} != {exp_total}"
                astc_checked += 1

    assert dds_checked == 192
    assert astc_checked == 192


@pytest.mark.skipif(not PHASE1_CSV.exists(), reason="Phase 1 CSV not generated")
def test_phase1_csv_schema_finiteness_and_rd_monotonicity() -> None:
    """Verify 112-row IR-02 CSV schema, zero NaN/Inf, zero RD monotonicity violations, and Spearman helper."""
    with PHASE1_CSV.open("r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        assert tuple(reader.fieldnames or ()) == IR02_COLUMNS
        rows = list(reader)

    assert len(rows) == 112

    metric_cols = (
        "target_bpp",
        "actual_bpp",
        "albedo_psnr",
        "normal_mae_deg",
        "normal_p99_deg",
        "rough_mae",
        "metal_mae",
        "relit_psnr",
        "flip_mean",
        "flip_p95",
        "lpips_alex",
        "spec_top10_rmse",
        "bytes_per_texel",
    )
    grouped: dict[tuple[str, str], list[dict[str, float]]] = {}
    for r in rows:
        vals: dict[str, float] = {}
        for col in metric_cols:
            v = float(r[col])
            assert math.isfinite(v), f"Non-finite {col} in {r['run_id']}"
            vals[col] = v
        grouped.setdefault((r["material_id"], r["model"]), []).append(vals)

    # Strict rate-distortion monotonicity across all 16 materials x 2 baseline models
    for (mat_id, model), items in grouped.items():
        items.sort(key=lambda d: d["actual_bpp"])
        for lo, hi in zip(items, items[1:]):
            assert hi["albedo_psnr"] >= lo["albedo_psnr"] - 1e-6, f"RD violation (albedo_psnr) on {mat_id}/{model}"
            assert hi["relit_psnr"] >= lo["relit_psnr"] - 1e-6, f"RD violation (relit_psnr) on {mat_id}/{model}"
            assert hi["flip_mean"] <= lo["flip_mean"] + 1e-6, f"RD violation (flip_mean) on {mat_id}/{model}"

    # Verify FR-16 Spearman correlation helper works cleanly on 6.00 bpp slice
    sp = compute_spearman_psnr_flip(PHASE1_CSV, target_bpp=6.0)
    assert set(sp.keys()) == {"ASTC-Var", "BCn-Mip"}
    for model, stats in sp.items():
        assert stats["n"] == 16.0
        assert -1.0 <= stats["rho_albedo_flip"] <= 1.0
        assert 0.0 <= stats["p_albedo_flip"] <= 1.0
