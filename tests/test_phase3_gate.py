"""Phase 3 Vulkan 1.4 / Slang parity and benchmark exit gate tests (TC-P3-01..06, Test_Plan v1.1)."""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path

import pytest

from py_facet.metrics.evaluator import IR02_COLUMNS

REPO_ROOT = Path(__file__).resolve().parents[1]
PARITY_JSON = REPO_ROOT / "artifacts" / "phase3_parity.json"
BENCH_JSON = REPO_ROOT / "artifacts" / "phase3_bench.json"
SSOT_CSV = REPO_ROOT / "artifacts" / "metrics_summary.csv"


@pytest.mark.skipif(not PARITY_JSON.exists(), reason="Phase 3 parity artifacts not generated yet")
def test_tc_p3_01_to_05_validation_negative_guards_and_parity() -> None:
    """Verify TC-P3-01 (0 Validation Errors), TC-P3-02 (bad .facet), TC-P3-03 (NFR-04), TC-P3-04/05 (NFR-02)."""
    data = json.loads(PARITY_JSON.read_text(encoding="utf-8"))

    # TC-P3-01: Probe + Validation 0 errors
    probe = data["device_probe"]
    assert probe["validation_errors"] == 0
    assert probe["supports_bc"] is True
    assert probe["supports_astc"] is False
    assert probe["coopvec_feature_enabled"] is True
    assert probe["coopvec_fragment_stage"] is True

    # TC-P3-02: Negative .facet corruption rejection
    neg = data["tc_p3_02_negative_facet"]
    for case_name in ("bad_magic", "bad_version", "bad_crc32", "oob_offset"):
        assert neg[case_name]["rejected"] is True, f"Corrupt .facet case {case_name} was not rejected"

    # TC-P3-03: NFR-04 no silent CoopVec fallback & desktop ASTC rejection
    guards = data["tc_p3_03_nfr04_guards"]
    assert guards["coopvec_no_silent_fallback"]["rejected"] is True
    assert guards["desktop_astc_rejected"]["rejected"] is True

    # TC-P3-04 & TC-P3-05: Layer 1 & Layer 2 NFR-02 redlines + 0 Validation Errors across all models
    cases = data["parity_cases"]
    assert len(cases) >= 9, f"Expected >= 9 parity cases, got {len(cases)}"
    for rec in cases:
        assert rec["validation_errors"] == 0, f"Validation error in {rec['key']}"
        assert rec["layer1_pass"] is True, f"Layer 1 parity failed for {rec['key']}: {rec}"
        assert rec["layer2_pass"] is True, f"Layer 2 parity failed for {rec['key']}: {rec}"

    # Verify same-hardware CoopVec vs Scalar strictly satisfies MAE < 5e-4, P99.9 < 2e-3 (NFR-02)
    cv_vs_sc = data.get("coopvec_vs_scalar", [])
    assert len(cv_vs_sc) >= 1
    for item in cv_vs_sc:
        assert item["pass"] is True, f"CoopVec vs Scalar parity failed: {item}"
        assert float(item["l2_mae"]) < 5e-4
        assert float(item["l2_p999"]) < 2e-3


@pytest.mark.skipif(not BENCH_JSON.exists(), reason="Phase 3 benchmark artifacts not generated yet")
def test_tc_p3_06_timestamp2_cv_tdr_and_ssot_csv() -> None:
    """Verify TC-P3-06 (3-round CV < 2.0%, anti-TDR) and final 33-col artifacts/metrics_summary.csv."""
    bdata = json.loads(BENCH_JSON.read_text(encoding="utf-8"))
    assert int(bdata["rounds"]) == 3
    configs = bdata["configs"]
    assert len(configs) >= 21, f"Expected >= 21 benchmark configs, got {len(configs)}"

    for cfg in configs:
        p50 = float(cfg["vk_1080p_p50_ms"])
        p95 = float(cfg["vk_1080p_p95_ms"])
        cv = float(cfg["vk_run_cv_pct"])
        assert p50 > 0.0 and math.isfinite(p50)
        # NFR-08: All O(1) local/grid/TMU models must stay far below Windows WDDM 2000ms TDR
        if cfg["model"] not in ("Fourier-MLP", "SIREN"):
            assert p95 < 200.0, f"Near-TDR latency in O(1) model {cfg['config_key']}: P95={p95} ms"
        assert cv < 2.0, f"NFR-03 CV >= 2.0% in {cfg['config_key']}: CV={cv:.3f}%"
        assert math.isfinite(float(cfg["gpu_clock_mhz"]))
        assert math.isfinite(float(cfg["gpu_temp_c"]))

    # Final 33-col IR-02 SSOT CSV check
    assert SSOT_CSV.exists(), "artifacts/metrics_summary.csv missing"
    with SSOT_CSV.open("r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        assert tuple(reader.fieldnames or ()) == IR02_COLUMNS
        rows = list(reader)

    assert len(rows) >= 372
    exec_paths = {r["exec_path"] for r in rows}
    assert {"tmu", "offline_only", "scalar", "coopvec"}.issubset(exec_paths)

    for r in rows:
        if r["exec_path"] == "offline_only":
            assert r["vk_1080p_p50_ms"] == ""
        else:
            assert float(r["vk_1080p_p50_ms"]) > 0.0
            assert float(r["vk_run_cv_pct"]) < 2.0
            assert float(r["layer2_mae"]) < 5e-4
            # Stratified NFR-02 Layer 2 threshold (SRS v1.1.3 / PH3-02)
            p999_lim = 7e-3 if r["model"].startswith("Multi-Scale Grid") else 2e-3
            assert float(r["layer2_p999"]) < p999_lim

    # NFR-07 open-source hygiene guard (PH3-04): zero local drive absolute paths in tracked Phase 3 artifacts
    for tracked in (BENCH_JSON, PARITY_JSON, SSOT_CSV):
        raw_txt = tracked.read_text(encoding="utf-8")
        assert ":\\" not in raw_txt and ":/" not in raw_txt, f"Local absolute path leaked in {tracked.name}"
