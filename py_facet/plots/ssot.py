"""Centralized SSOT data loader and publication styling for Phase 4 (PH3-03, PH3-05, FR-17).

Enforces the three mandatory PH3-03 downstream consumption guards:
1. Quality aggregation filters exec_path in {"tmu", "offline_only", "scalar"} and
   loss_type in {"TexMSE", "N/A"} so scalar + coopvec rows are never double-counted.
2. Multi-Scale Grid TinyMLP width ablation (W=16 / W=32 / W=64 @ 6.00 bpp) strictly
   restricts all three widths to the 4 representative materials.
3. Cross-stack numerical parity reads directly from artifacts/phase3_parity.json.
"""

from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import matplotlib as mpl
import numpy as np
from scipy.stats import spearmanr

REP_MATERIALS: tuple[str, ...] = (
    "m01_blue_metal_plate",
    "m05_brick_floor",
    "m09_denim_fabric",
    "m13_metal_grate_rusty",
)

QUALITY_EXEC_PATHS: frozenset[str] = frozenset({"tmu", "offline_only", "scalar"})
QUALITY_LOSS_TYPES: frozenset[str] = frozenset({"TexMSE", "N/A"})

MAIN_MODELS_ORDER: tuple[str, ...] = (
    "BCn-Mip",
    "ASTC-Var",
    "Fourier-MLP",
    "SIREN",
    "Local 2D-RBF",
    "Grid-KAN",
    "Multi-Scale Grid",
    "HashGrid",
)

NEURAL_MODELS_ORDER: tuple[str, ...] = (
    "Fourier-MLP",
    "SIREN",
    "Local 2D-RBF",
    "Grid-KAN",
    "Multi-Scale Grid",
    "HashGrid",
)

CATEGORY_ORDER: tuple[str, ...] = (
    "low_rough_metal",
    "high_freq_hard",
    "woven_fabric",
    "sharp_edge_mixed",
)

CATEGORY_LABELS: dict[str, str] = {
    "low_rough_metal": "Low-Rough Metal",
    "high_freq_hard": "High-Freq Hard",
    "woven_fabric": "Woven Fabric",
    "sharp_edge_mixed": "Sharp-Edge Mixed",
}

# Colorblind-safe Okabe-Ito / Paul Tol palette tuned for IEEE print & screen clarity
MODEL_STYLE: dict[str, dict[str, Any]] = {
    "BCn-Mip": {
        "color": "#222222",
        "marker": "s",
        "ls": "-",
        "short": "BCn-Mip",
        "lw": 1.6,
    },
    "ASTC-Var": {
        "color": "#777777",
        "marker": "D",
        "ls": "-.",
        "short": "ASTC-Var (off.)",
        "lw": 1.4,
    },
    "Fourier-MLP": {
        "color": "#D55E00",
        "marker": "^",
        "ls": "-",
        "short": "Fourier-MLP",
        "lw": 1.5,
    },
    "SIREN": {
        "color": "#CC79A7",
        "marker": "v",
        "ls": "-",
        "short": "SIREN",
        "lw": 1.5,
    },
    "Local 2D-RBF": {
        "color": "#E69F00",
        "marker": "P",
        "ls": "-",
        "short": "Local 2D-RBF",
        "lw": 1.5,
    },
    "Grid-KAN": {
        "color": "#56B4E9",
        "marker": "X",
        "ls": "-",
        "short": "Grid-KAN",
        "lw": 1.5,
    },
    "Multi-Scale Grid": {
        "color": "#0072B2",
        "marker": "o",
        "ls": "-",
        "short": "MS-Grid",
        "lw": 1.9,
    },
    "HashGrid": {
        "color": "#009E73",
        "marker": "*",
        "ls": "-",
        "short": "HashGrid",
        "lw": 1.7,
    },
}

CATEGORY_COLORS: dict[str, str] = {
    "low_rough_metal": "#0072B2",
    "high_freq_hard": "#D55E00",
    "woven_fabric": "#009E73",
    "sharp_edge_mixed": "#CC79A7",
}


def apply_ieee_style() -> None:
    """Configure Matplotlib for crisp IEEE Transactions double-column PDF typography."""
    mpl.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "DejaVu Serif", "Liberation Serif"],
            "mathtext.fontset": "stix",
            "font.size": 8.0,
            "axes.titlesize": 8.5,
            "axes.labelsize": 8.0,
            "xtick.labelsize": 7.2,
            "ytick.labelsize": 7.2,
            "legend.fontsize": 6.8,
            "figure.titlesize": 9.0,
            "axes.linewidth": 0.7,
            "grid.linewidth": 0.45,
            "grid.alpha": 0.35,
            "lines.linewidth": 1.4,
            "lines.markersize": 4.5,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.03,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )


def _to_float(val: str | None) -> float | None:
    if val is None or val == "":
        return None
    return float(val)


def load_all_ssot_rows(repo_root: Path) -> list[dict[str, Any]]:
    csv_path = repo_root / "artifacts" / "metrics_summary.csv"
    rows: list[dict[str, Any]] = []
    with csv_path.open("r", newline="", encoding="utf-8") as f:
        for raw in csv.DictReader(f):
            parsed: dict[str, Any] = dict(raw)
            for num_col in (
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
                "vk_1080p_p50_ms",
                "vk_1080p_p95_ms",
                "vk_1080p_iqr_ms",
                "vk_run_cv_pct",
                "gpu_clock_mhz",
                "gpu_temp_c",
                "macs_per_texel",
                "bytes_per_texel",
                "layer1_max_abs_err",
                "layer1_mae",
                "layer1_p999",
                "layer2_mae",
                "layer2_p999",
            ):
                parsed[num_col] = _to_float(raw.get(num_col))
            rows.append(parsed)
    return rows


def load_quality_rows(repo_root: Path, exclude_width_ablations: bool = True) -> list[dict[str, Any]]:
    """PH3-03 Rule 1: Deduplicated quality rows (never double-count coopvec or mix PhysHybrid)."""
    all_rows = load_all_ssot_rows(repo_root)
    out = [
        r
        for r in all_rows
        if r["exec_path"] in QUALITY_EXEC_PATHS and r["loss_type"] in QUALITY_LOSS_TYPES
    ]
    if exclude_width_ablations:
        out = [r for r in out if "(W=" not in r["model"]]
    return out


def load_ablation_rows(repo_root: Path) -> list[dict[str, Any]]:
    """Load matched 6.00 bpp TexMSE vs PhysHybrid rows on the 4 representative materials."""
    all_rows = load_all_ssot_rows(repo_root)
    rep_set = set(REP_MATERIALS)
    return [
        r
        for r in all_rows
        if r["exec_path"] == "scalar"
        and abs(float(r["target_bpp"]) - 6.0) < 1e-3
        and r["material_id"] in rep_set
        and "(W=" not in r["model"]
        and r["loss_type"] in {"TexMSE", "PhysHybrid"}
    ]


def ablation_lookup_by_mat_model_loss(repo_root: Path) -> dict[tuple[str, str, str], dict[str, Any]]:
    """Index 6.00 bpp ablation rows by (material_id, model, loss_type)."""
    return {(r["material_id"], r["model"], r["loss_type"]): r for r in load_ablation_rows(repo_root)}


def load_width_ablation_rows(repo_root: Path) -> dict[int, dict[str, float]]:
    """PH3-03 Rule 2: Strict 4-material-aligned Multi-Scale Grid W=16/32/64 @ 6.00 bpp TexMSE."""
    all_rows = load_all_ssot_rows(repo_root)
    bench = load_bench_lookup(repo_root)
    rep_set = set(REP_MATERIALS)
    width_map = {
        16: "Multi-Scale Grid (W=16)",
        32: "Multi-Scale Grid",
        64: "Multi-Scale Grid (W=64)",
    }
    summary: dict[int, dict[str, float]] = {}
    for w, model_name in width_map.items():
        subset = [
            r
            for r in all_rows
            if r["model"] == model_name
            and r["exec_path"] == "scalar"
            and r["loss_type"] == "TexMSE"
            and abs(float(r["target_bpp"]) - 6.0) < 1e-3
            and r["material_id"] in rep_set
        ]
        if len(subset) != 4:
            raise ValueError(f"Expected 4 rep materials for {model_name}, got {len(subset)}")
        b_sc = bench[(model_name, 6.0, "scalar")]
        b_cv = bench[(model_name, 6.0, "coopvec")]
        summary[w] = {
            "albedo_psnr": float(np.mean([r["albedo_psnr"] for r in subset])),
            "normal_mae_deg": float(np.mean([r["normal_mae_deg"] for r in subset])),
            "relit_psnr": float(np.mean([r["relit_psnr"] for r in subset])),
            "flip_mean": float(np.mean([r["flip_mean"] for r in subset])),
            "lpips_alex": float(np.mean([r["lpips_alex"] for r in subset])),
            "spec_top10_rmse": float(np.mean([r["spec_top10_rmse"] for r in subset])),
            "scalar_ms": float(b_sc["vk_1080p_p50_ms"]),
            "coopvec_ms": float(b_cv["vk_1080p_p50_ms"]),
            "speedup": float(b_sc["vk_1080p_p50_ms"]) / float(b_cv["vk_1080p_p50_ms"]),
        }
    return summary


def load_bench_lookup(repo_root: Path) -> dict[tuple[str, float, str], dict[str, Any]]:
    data = json.loads((repo_root / "artifacts" / "phase3_bench.json").read_text(encoding="utf-8"))
    out: dict[tuple[str, float, str], dict[str, Any]] = {}
    for rec in data["configs"]:
        out[(rec["model"], round(float(rec["target_bpp"]), 2), rec["exec_path"])] = rec
    return out


def load_parity_json(repo_root: Path) -> dict[str, Any]:
    """PH3-03 Rule 3: Read cross-stack parity directly from phase3_parity.json."""
    return json.loads((repo_root / "artifacts" / "phase3_parity.json").read_text(encoding="utf-8"))


def load_budget_audit(repo_root: Path) -> list[dict[str, Any]]:
    return json.loads((repo_root / "artifacts" / "budget_audit.json").read_text(encoding="utf-8"))


def compute_spearman_summary(repo_root: Path, bpp: float = 6.0) -> dict[str, dict[str, float]]:
    """Compute Spearman(albedo_psnr, flip_mean) per model at target bpp (PH3-05)."""
    rows = [
        r
        for r in load_quality_rows(repo_root)
        if abs(float(r["target_bpp"]) - bpp) < 1e-3
    ]
    by_model: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        by_model[r["model"]].append(r)

    res: dict[str, dict[str, float]] = {}
    for m in MAIN_MODELS_ORDER:
        grp = by_model.get(m, [])
        if len(grp) < 3:
            continue
        x = [float(r["albedo_psnr"]) for r in grp]
        y = [float(r["flip_mean"]) for r in grp]
        rho, pval = spearmanr(x, y)
        res[m] = {"rho": float(rho), "p_value": float(pval), "n": float(len(grp))}
    return res


def aggregate_quality_by_model_bpp(
    repo_root: Path,
) -> dict[tuple[str, float], dict[str, float]]:
    """Return 16-material mean metrics keyed by (model, rounded_bpp)."""
    rows = load_quality_rows(repo_root)
    grouped: dict[tuple[str, float], list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        grouped[(r["model"], round(float(r["target_bpp"]), 2))].append(r)

    metric_cols = (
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
    out: dict[tuple[str, float], dict[str, float]] = {}
    for key, grp in grouped.items():
        agg: dict[str, float] = {"count": float(len(grp))}
        for col in metric_cols:
            vals = [float(r[col]) for r in grp if r[col] is not None]
            if vals:
                agg[col] = float(np.mean(vals))
        out[key] = agg
    return out
