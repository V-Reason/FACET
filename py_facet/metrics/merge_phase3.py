"""Merge Phase 1 baselines, Phase 2 neural runs, and Phase 3 Vulkan parity/benchmarks into 33-col IR-02 SSOT CSV.

Phase 4 downstream consumption contract (PH3-03):
1. Quality aggregation (Table II, Fig. 3, Fig. 4a/4b): filter `exec_path in {"tmu", "offline_only", "scalar"}`
   and `loss_type in {"TexMSE", "N/A"}` so Multi-Scale Grid and HashGrid (expanded into scalar + coopvec rows)
   are never double-counted.
2. TinyMLP width ablation (W=16 / W=32 / W=64 in Fig. 4c): restrict all three widths strictly to the 4
   representative materials {m01_blue_metal_plate, m05_brick_floor, m09_denim_fabric, m13_metal_grate_rusty}.
3. Cross-stack parity tables: read directly from `artifacts/phase3_parity.json` (CSV columns `layer1/2_*`
   broadcast m01 @ 6.00 bpp parity stats across rows to keep IR-02 non-null per FR-16).
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

from py_facet.metrics.evaluator import IR02_COLUMNS


def _fmt(val: float | None, digits: int = 6) -> str:
    if val is None:
        return ""
    return f"{float(val):.{digits}f}"


def merge_phase3_to_ssot(repo_root: Path) -> Path:
    p1_csv = repo_root / "artifacts" / "phase1_baselines_summary.csv"
    p2_csv = repo_root / "artifacts" / "phase2_neural_summary.csv"
    parity_json = repo_root / "artifacts" / "phase3_parity.json"
    bench_json = repo_root / "artifacts" / "phase3_bench.json"

    for req in (p1_csv, p2_csv, parity_json, bench_json):
        if not req.exists():
            raise FileNotFoundError(f"Required merge input missing: {req}")

    parity_data = json.loads(parity_json.read_text(encoding="utf-8"))
    bench_data = json.loads(bench_json.read_text(encoding="utf-8"))

    # Index parity by (model, exec_path) and exact (model, bpp_str, exec_path)
    parity_exact: dict[tuple[str, str, str], dict[str, Any]] = {}
    parity_by_me: dict[tuple[str, str], dict[str, Any]] = {}
    for rec in parity_data["parity_cases"]:
        bpp_s = f"{float(rec['target_bpp']):.2f}"
        parity_exact[(rec["model"], bpp_s, rec["exec_path"])] = rec
        parity_by_me[(rec["model"], rec["exec_path"])] = rec

    # Index benchmark by (model, bpp_str, exec_path)
    bench_map: dict[tuple[str, str, str], dict[str, Any]] = {}
    for rec in bench_data["configs"]:
        bpp_s = f"{float(rec['target_bpp']):.2f}"
        bench_map[(rec["model"], bpp_s, rec["exec_path"])] = rec

    merged_rows: list[dict[str, str]] = []

    def apply_vk_fields(row: dict[str, str], exec_path: str) -> None:
        model = row["model"]
        bpp_s = f"{float(row['target_bpp']):.2f}"
        row["exec_path"] = exec_path

        b = bench_map.get((model, bpp_s, exec_path))
        if b is not None:
            row["vk_1080p_p50_ms"] = _fmt(b["vk_1080p_p50_ms"], 4)
            row["vk_1080p_p95_ms"] = _fmt(b["vk_1080p_p95_ms"], 4)
            row["vk_1080p_iqr_ms"] = _fmt(b["vk_1080p_iqr_ms"], 4)
            row["vk_run_cv_pct"] = _fmt(b["vk_run_cv_pct"], 4)
            row["gpu_clock_mhz"] = _fmt(b["gpu_clock_mhz"], 1)
            row["gpu_temp_c"] = _fmt(b["gpu_temp_c"], 1)

        p = parity_exact.get((model, bpp_s, exec_path)) or parity_by_me.get((model, exec_path))
        if p is not None:
            row["layer1_max_abs_err"] = _fmt(p["layer1_max_abs_err"], 6)
            row["layer1_mae"] = _fmt(p["layer1_mae"], 6)
            row["layer1_p999"] = _fmt(p["layer1_p999"], 6)
            row["layer2_mae"] = _fmt(p["layer2_mae"], 6)
            row["layer2_p999"] = _fmt(p["layer2_p999"], 6)

    # 1. Phase 1 rows (BCn-Mip -> tmu; ASTC-Var -> offline_only)
    with p1_csv.open("r", newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            out = {col: row.get(col, "") for col in IR02_COLUMNS}
            if out["model"] == "BCn-Mip":
                apply_vk_fields(out, "tmu")
            else:
                out["exec_path"] = "offline_only"
            merged_rows.append(out)

    # 2. Phase 2 rows (scalar + expanded coopvec rows for TinyMLP architectures)
    with p2_csv.open("r", newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            scalar_row = {col: row.get(col, "") for col in IR02_COLUMNS}
            apply_vk_fields(scalar_row, "scalar")
            merged_rows.append(scalar_row)

            bpp_s = f"{float(row['target_bpp']):.2f}"
            if (row["model"], bpp_s, "coopvec") in bench_map:
                cv_row = {col: row.get(col, "") for col in IR02_COLUMNS}
                cv_row["run_id"] = f"{row['run_id']}_coopvec"
                apply_vk_fields(cv_row, "coopvec")
                merged_rows.append(cv_row)

    out_csv = repo_root / "artifacts" / "metrics_summary.csv"
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=IR02_COLUMNS)
        writer.writeheader()
        writer.writerows(merged_rows)
    return out_csv
