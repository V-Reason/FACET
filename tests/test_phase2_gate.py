"""Phase 2 full-artifact exit gate integration tests (TC-P2-04 full audit & TC-P2-06, Test_Plan v1.1)."""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path

import pytest

from py_facet.export.facet_bin import verify_facet_file
from py_facet.metrics.evaluator import IR02_COLUMNS, compute_spearman_psnr_flip
from py_facet.models import P0_MODEL_NAMES
from py_facet.training.runner import expand_runs_from_config

REPO_ROOT = Path(__file__).resolve().parents[1]
PHASE2_CSV = REPO_ROOT / "artifacts" / "phase2_neural_summary.csv"
EXPORT_MANIFEST = REPO_ROOT / "artifacts" / "export_manifest.json"
P0_CONFIG = REPO_ROOT / "configs" / "phase2_p0.yaml"
P1_CONFIG = REPO_ROOT / "configs" / "phase2_p1.yaml"


@pytest.mark.skipif(not PHASE2_CSV.exists(), reason="Phase 2 batch artifacts not generated yet")
def test_tc_p2_06_p0_completeness_manifest_and_csv_schema() -> None:
    """TC-P2-06: Verify all 260 P0 runs exist, pass CRC32/budget/STE audits, and conform to IR-02 33-col CSV."""
    import yaml

    cfg = yaml.safe_load(P0_CONFIG.read_text(encoding="utf-8"))
    expected_runs = expand_runs_from_config(REPO_ROOT, cfg)
    assert len(expected_runs) == 260, f"Expected 260 P0 runs, got {len(expected_runs)}"
    expected_ids = {r.run_id for r in expected_runs}

    # 1. Verify export_manifest.json and every .facet CRC32 + <= +/-1.0% budget
    assert EXPORT_MANIFEST.exists(), "artifacts/export_manifest.json missing"
    manifest = json.loads(EXPORT_MANIFEST.read_text(encoding="utf-8"))
    by_id = {e["run_id"]: e for e in manifest["exports"]}
    missing_exports = expected_ids - set(by_id.keys())
    assert not missing_exports, f"Missing P0 .facet exports: {sorted(missing_exports)[:5]}"

    max_ste_drop = -1e9
    ste_violations: list[tuple[str, float]] = []
    for run_id in sorted(expected_ids):
        rec = by_id[run_id]
        assert abs(float(rec["budget_err_pct"])) <= 1.0, f"{run_id} budget err {rec['budget_err_pct']}%"
        fpath = REPO_ROOT / rec["path"]
        assert fpath.exists()
        verify_facet_file(fpath)

        meta = json.loads((REPO_ROOT / "artifacts" / "runs" / run_id / "meta.json").read_text(encoding="utf-8"))
        assert float(meta["peak_vram_mib"]) <= 3072.0, f"{run_id} VRAM {meta['peak_vram_mib']} MiB > 3 GiB"
        drop = float(meta["ste_psnr_drop_db"])
        max_ste_drop = max(max_ste_drop, drop)
        if drop > 0.25:
            ste_violations.append((run_id, drop))

    assert not ste_violations, f"STE PSNR drop > 0.25 dB in {len(ste_violations)} runs: {ste_violations[:5]}"

    # 2. Verify phase2_neural_summary.csv strict 33-col schema & finiteness
    with PHASE2_CSV.open("r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        assert tuple(reader.fieldnames or ()) == IR02_COLUMNS
        rows = list(reader)

    csv_ids = {r["run_id"] for r in rows}
    missing_csv = expected_ids - csv_ids
    assert not missing_csv, f"Missing P0 rows in CSV: {sorted(missing_csv)[:5]}"

    numeric_cols = (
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
        "train_sec",
        "macs_per_texel",
        "bytes_per_texel",
    )
    for row in rows:
        for col in numeric_cols:
            val = float(row[col])
            assert math.isfinite(val), f"Non-finite {col} in {row['run_id']}"

    # 3. Verify Spearman PSNR-FLIP helper returns all 5 P0 models at 6.00 bpp TexMSE (n=16)
    sp = compute_spearman_psnr_flip(PHASE2_CSV, target_bpp=6.0, loss_type="TexMSE")
    for m_name in P0_MODEL_NAMES:
        assert m_name in sp, f"Model {m_name} missing from 6.00 bpp TexMSE Spearman summary"
        assert int(sp[m_name]["n"]) == 16
        assert math.isfinite(sp[m_name]["rho_albedo_flip"])


@pytest.mark.skipif(not PHASE2_CSV.exists(), reason="Phase 2 batch artifacts not generated yet")
def test_tc_p2_p1_extension_completeness_and_integrity() -> None:
    """P1 optional extension gate: validate all 60 P1 runs (52 HashGrid + 8 Multi-Scale Grid W=16/64) when present."""
    import yaml

    if not P1_CONFIG.exists():
        pytest.skip("P1 config missing")

    cfg = yaml.safe_load(P1_CONFIG.read_text(encoding="utf-8"))
    expected_runs = expand_runs_from_config(REPO_ROOT, cfg)
    assert len(expected_runs) == 60, f"Expected 60 P1 runs, got {len(expected_runs)}"
    expected_ids = {r.run_id for r in expected_runs}

    with PHASE2_CSV.open("r", newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    rows_by_id = {r["run_id"]: r for r in rows}

    # Skip cleanly if P1 has not been executed yet (zero P0 -> P1 inversion per SRS)
    if not any(rid in rows_by_id for rid in expected_ids):
        pytest.skip("P1 extension runs not yet present in phase2_neural_summary.csv")

    missing_csv = expected_ids - set(rows_by_id.keys())
    assert not missing_csv, f"Missing P1 rows in CSV: {sorted(missing_csv)[:5]}"

    manifest = json.loads(EXPORT_MANIFEST.read_text(encoding="utf-8"))
    by_id = {e["run_id"]: e for e in manifest["exports"]}

    for run_id in sorted(expected_ids):
        rec = by_id[run_id]
        assert abs(float(rec["budget_err_pct"])) <= 1.0, f"{run_id} budget err {rec['budget_err_pct']}%"
        verify_facet_file(REPO_ROOT / rec["path"])

        meta = json.loads((REPO_ROOT / "artifacts" / "runs" / run_id / "meta.json").read_text(encoding="utf-8"))
        assert float(meta["peak_vram_mib"]) <= 3072.0, f"{run_id} VRAM {meta['peak_vram_mib']} MiB > 3 GiB"
        assert float(meta["ste_psnr_drop_db"]) <= 0.25, f"{run_id} STE drop {meta['ste_psnr_drop_db']} dB > 0.25"
        assert rows_by_id[run_id]["priority_tier"] == "P1", f"{run_id} priority_tier must be P1"

    sp = compute_spearman_psnr_flip(PHASE2_CSV, target_bpp=6.0, loss_type="TexMSE")
    assert "HashGrid" in sp and int(sp["HashGrid"]["n"]) == 16
    assert math.isfinite(sp["HashGrid"]["rho_albedo_flip"])
