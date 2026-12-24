"""Iso-bpp byte-exact budget auto-balancer for FACET neural models (FR-01, LLD v1.1)."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

CANONICAL_RES = 1024
CANONICAL_TEXELS = CANONICAL_RES * CANONICAL_RES  # 1,048,576
FACET_HEADER_BYTES = 64
META_BASE_BYTES = 32  # 8 x uint32_t ModelMetaBase
BUDGET_TOLERANCE = 0.01  # +/- 1.0% hard cap (FR-01)

TARGET_BPP_TIERS: tuple[float, ...] = (1.50, 6.00, 12.00)
HASHGRID_LEVEL_RES: tuple[int, ...] = (16, 29, 53, 95, 172, 312, 565, 1024)
HASHGRID_PRIME: int = 2654435761  # 0x9E3779B1

MODEL_TYPE_FOURIER_MLP = 1
MODEL_TYPE_SIREN = 2
MODEL_TYPE_LOCAL_RBF = 3
MODEL_TYPE_GRID_KAN = 4
MODEL_TYPE_MULTISCALE_GRID = 5
MODEL_TYPE_HASH_GRID = 6

MODEL_ALIASES: dict[str, str] = {
    "fourier-mlp": "Fourier-MLP",
    "fourier_mlp": "Fourier-MLP",
    "fourier": "Fourier-MLP",
    "siren": "SIREN",
    "local 2d-rbf": "Local 2D-RBF",
    "local_rbf": "Local 2D-RBF",
    "rbf": "Local 2D-RBF",
    "grid-kan": "Grid-KAN",
    "grid_kan": "Grid-KAN",
    "kan": "Grid-KAN",
    "multi-scale grid": "Multi-Scale Grid",
    "multi-scale grid + tiny mlp": "Multi-Scale Grid",
    "multiscale_grid": "Multi-Scale Grid",
    "multiscale": "Multi-Scale Grid",
    "hashgrid": "HashGrid",
    "hash_grid": "HashGrid",
    "multi-res hashgrid": "HashGrid",
    "multi-res hashgrid + tiny mlp": "HashGrid",
}

P0_MODEL_NAMES: tuple[str, ...] = (
    "Fourier-MLP",
    "SIREN",
    "Local 2D-RBF",
    "Grid-KAN",
    "Multi-Scale Grid",
)

ALL_MODEL_NAMES: tuple[str, ...] = P0_MODEL_NAMES + ("HashGrid",)

MODEL_DEFAULT_LR: dict[str, float] = {
    "Fourier-MLP": 1e-3,
    "SIREN": 1e-4,
    "Local 2D-RBF": 1e-3,
    "Grid-KAN": 1e-3,
    "Multi-Scale Grid": 1e-2,
    "HashGrid": 1e-2,
}

MODEL_PRIORITY_TIER: dict[str, str] = {
    "Fourier-MLP": "P0",
    "SIREN": "P0",
    "Local 2D-RBF": "P0",
    "Grid-KAN": "P0",
    "Multi-Scale Grid": "P0",
    "HashGrid": "P1",
}

MODEL_SLUG: dict[str, str] = {
    "Fourier-MLP": "fourier_mlp",
    "SIREN": "siren",
    "Local 2D-RBF": "local_rbf",
    "Grid-KAN": "grid_kan",
    "Multi-Scale Grid": "multiscale_grid",
    "HashGrid": "hash_grid",
}


class BudgetToleranceError(ValueError):
    """Raised when no valid model hyperparameter fits within +/-1.0% of target_bpp."""


def canonicalize_model_name(name: str) -> str:
    key = name.strip().lower()
    if key not in MODEL_ALIASES:
        raise ValueError(f"Unknown model name {name!r}. Valid: {ALL_MODEL_NAMES}")
    return MODEL_ALIASES[key]


def align16(n: int) -> int:
    return (int(n) + 15) & ~15


def compute_meta_bytes(num_levels: int, channels_per_lv: int, has_unorm_meta: bool) -> int:
    size = META_BASE_BYTES + 4 * num_levels
    if has_unorm_meta:
        size += 2 * 4 * (num_levels * channels_per_lv)
    return size


def compute_mlp_bytes(in_dim: int, hidden_dim: int, num_hidden: int, out_dim: int = 7) -> int:
    dims = [in_dim] + [hidden_dim] * num_hidden + [out_dim]
    params = sum(dims[i] * dims[i + 1] + dims[i + 1] for i in range(len(dims) - 1))
    return params * 2  # FP16


def compute_mlp_macs(in_dim: int, hidden_dim: int, num_hidden: int, out_dim: int = 7) -> float:
    dims = [in_dim] + [hidden_dim] * num_hidden + [out_dim]
    return float(sum(dims[i] * dims[i + 1] for i in range(len(dims) - 1)))


def compute_kan_bytes(in_dim: int = 12, hidden_dim: int = 12, out_dim: int = 7, num_knots: int = 8) -> int:
    dims = [in_dim, hidden_dim, out_dim]
    params = 0
    for i in range(len(dims) - 1):
        di, do = dims[i], dims[i + 1]
        params += do * di * num_knots + do * di + do
    return params * 2  # FP16


def compute_total_facet_bytes(meta_size: int, grid_size: int, decoder_size: int) -> int:
    return FACET_HEADER_BYTES + align16(meta_size) + align16(grid_size) + align16(decoder_size)


@dataclass(frozen=True)
class ModelBudgetSpec:
    model_name: str
    model_type: int
    priority_tier: str
    target_bpp: float
    target_bytes: int
    actual_bytes: int
    actual_bpp: float
    budget_err_pct: float
    bytes_header: int
    bytes_meta: int
    bytes_meta_aligned: int
    bytes_grid: int
    bytes_grid_aligned: int
    bytes_decoder: int
    bytes_decoder_aligned: int
    # Architecture parameters
    num_levels: int
    channels_per_lv: int
    level_res: tuple[int, ...]
    mlp_in_dim: int
    mlp_hidden_dim: int
    mlp_num_hidden: int
    mlp_out_dim: int
    extra_u32_0: int
    extra_u32_1: int
    has_unorm_meta: bool
    uses_vkimage: bool
    # Theoretical per-texel costs (FR-16 / Table I)
    macs_per_texel: float
    bytes_per_texel: float  # Runtime per-texel memory read footprint (grid taps + decoder weights)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _multiscale_pyramid(g_max: int) -> tuple[int, int, int, int]:
    return (
        max(8, round(g_max / 8)),
        max(16, round(g_max / 4)),
        max(32, round(g_max / 2)),
        int(g_max),
    )


def solve_budget_config(
    model_name: str,
    target_bpp: float,
    *,
    mlp_hidden_dim: int | None = None,
    tolerance: float = BUDGET_TOLERANCE,
) -> ModelBudgetSpec:
    """Solve exact Iso-bpp hyperparameters within +/-1.0% including 64B header and 16B alignment."""
    canon = canonicalize_model_name(model_name)
    if target_bpp <= 0.0:
        raise BudgetToleranceError(f"target_bpp must be positive, got {target_bpp}")
    target_bytes = round(target_bpp * CANONICAL_TEXELS / 8.0)

    if canon == "Fourier-MLP":
        num_freqs = 10
        in_dim = 2 + 4 * num_freqs  # 42
        num_hidden = 4
        meta_sz = compute_meta_bytes(0, 0, False)
        best_w = min(
            range(16, 2048),
            key=lambda w: abs(compute_total_facet_bytes(meta_sz, 0, compute_mlp_bytes(in_dim, w, num_hidden)) - target_bytes),
        )
        dec_sz = compute_mlp_bytes(in_dim, best_w, num_hidden)
        grid_sz = 0
        total_b = compute_total_facet_bytes(meta_sz, grid_sz, dec_sz)
        # 42 Fourier encoding ops (~40 sin/cos) + MLP MACs
        macs = compute_mlp_macs(in_dim, best_w, num_hidden)
        read_bytes = float(dec_sz)
        spec_kwargs: dict[str, Any] = dict(
            model_type=MODEL_TYPE_FOURIER_MLP,
            num_levels=0,
            channels_per_lv=0,
            level_res=(),
            mlp_in_dim=in_dim,
            mlp_hidden_dim=best_w,
            mlp_num_hidden=num_hidden,
            mlp_out_dim=7,
            extra_u32_0=num_freqs,
            extra_u32_1=0,
            has_unorm_meta=False,
            uses_vkimage=False,
        )

    elif canon == "SIREN":
        in_dim = 2
        num_hidden = 4
        meta_sz = compute_meta_bytes(0, 0, False)
        best_w = min(
            range(16, 2048),
            key=lambda w: abs(compute_total_facet_bytes(meta_sz, 0, compute_mlp_bytes(in_dim, w, num_hidden)) - target_bytes),
        )
        dec_sz = compute_mlp_bytes(in_dim, best_w, num_hidden)
        grid_sz = 0
        total_b = compute_total_facet_bytes(meta_sz, grid_sz, dec_sz)
        macs = compute_mlp_macs(in_dim, best_w, num_hidden)
        read_bytes = float(dec_sz)
        spec_kwargs = dict(
            model_type=MODEL_TYPE_SIREN,
            num_levels=0,
            channels_per_lv=0,
            level_res=(),
            mlp_in_dim=in_dim,
            mlp_hidden_dim=best_w,
            mlp_num_hidden=num_hidden,
            mlp_out_dim=7,
            extra_u32_0=30,  # nominal omega_0 (audit only; fused into FP16 weights at export)
            extra_u32_1=0,
            has_unorm_meta=False,
            uses_vkimage=False,
        )

    elif canon == "Local 2D-RBF":
        meta_sz = compute_meta_bytes(1, 10, False)
        best_g = min(
            range(8, 1024),
            key=lambda g: abs(compute_total_facet_bytes(meta_sz, g * g * 20, 0) - target_bytes),
        )
        grid_sz = best_g * best_g * 20
        dec_sz = 0
        total_b = compute_total_facet_bytes(meta_sz, grid_sz, dec_sz)
        # 9 neighbors x (2 coord diffs + 2 sq + 1 gamma scale + 7 value accum) = 108 MACs (0 matmul)
        macs = 9.0 * 12.0
        read_bytes = 9.0 * 20.0  # 9 neighbors x 20 B/cell
        spec_kwargs = dict(
            model_type=MODEL_TYPE_LOCAL_RBF,
            num_levels=1,
            channels_per_lv=10,
            level_res=(best_g,),
            mlp_in_dim=0,
            mlp_hidden_dim=0,
            mlp_num_hidden=0,
            mlp_out_dim=7,
            extra_u32_0=0,
            extra_u32_1=0,
            has_unorm_meta=False,
            uses_vkimage=False,
        )

    elif canon == "Grid-KAN":
        meta_sz = compute_meta_bytes(1, 12, True)
        dec_sz = compute_kan_bytes(12, 12, 7, 8)
        best_g = min(
            range(8, 1024),
            key=lambda g: abs(compute_total_facet_bytes(meta_sz, g * g * 12, dec_sz) - target_bytes),
        )
        grid_sz = best_g * best_g * 12
        total_b = compute_total_facet_bytes(meta_sz, grid_sz, dec_sz)
        # Bilinear 12x4 + 228 KAN edges x (4 knot MACs + 1 residual MAC) + 24 input spline basis evals (~8 MACs each)
        macs = 12.0 * 4.0 + 228.0 * 5.0 + 24.0 * 8.0
        read_bytes = float(4 * 12 + dec_sz)  # 4-tap 12B grid + 4,142B KAN knots/weights
        spec_kwargs = dict(
            model_type=MODEL_TYPE_GRID_KAN,
            num_levels=1,
            channels_per_lv=12,
            level_res=(best_g,),
            mlp_in_dim=12,
            mlp_hidden_dim=12,
            mlp_num_hidden=1,
            mlp_out_dim=7,
            extra_u32_0=8,  # num_knots
            extra_u32_1=0,
            has_unorm_meta=True,
            uses_vkimage=False,
        )

    elif canon == "Multi-Scale Grid":
        w_mlp = 32 if mlp_hidden_dim is None else int(mlp_hidden_dim)
        meta_sz = compute_meta_bytes(4, 4, True)
        dec_sz = compute_mlp_bytes(16, w_mlp, 2, 7)

        def _ms_total(g_max: int) -> int:
            res = _multiscale_pyramid(g_max)
            g_bytes = sum(r * r * 4 for r in res)
            return compute_total_facet_bytes(meta_sz, g_bytes, dec_sz)

        best_gmax = min(range(32, 1024), key=lambda g: abs(_ms_total(g) - target_bytes))
        res_tuple = _multiscale_pyramid(best_gmax)
        grid_sz = sum(r * r * 4 for r in res_tuple)
        total_b = compute_total_facet_bytes(meta_sz, grid_sz, dec_sz)
        # 4 levels x 4-tap RGBA bilinear (64 MACs) + TinyMLP MACs
        macs = 4.0 * 4.0 * 4.0 + compute_mlp_macs(16, w_mlp, 2, 7)
        read_bytes = float(4 * 4 * 4 + dec_sz)  # 4 levels x 4 taps x 4B + TinyMLP weights
        spec_kwargs = dict(
            model_type=MODEL_TYPE_MULTISCALE_GRID,
            num_levels=4,
            channels_per_lv=4,
            level_res=res_tuple,
            mlp_in_dim=16,
            mlp_hidden_dim=w_mlp,
            mlp_num_hidden=2,
            mlp_out_dim=7,
            extra_u32_0=0,
            extra_u32_1=0,
            has_unorm_meta=True,
            uses_vkimage=True,
        )

    elif canon == "HashGrid":
        w_mlp = 32 if mlp_hidden_dim is None else int(mlp_hidden_dim)
        meta_sz = compute_meta_bytes(8, 2, True)
        dec_sz = compute_mlp_bytes(16, w_mlp, 2, 7)
        max_dense_entries = sum(r * r for r in HASHGRID_LEVEL_RES)
        max_possible_bytes = compute_total_facet_bytes(meta_sz, max_dense_entries * 2, dec_sz)
        if target_bytes > max_possible_bytes * (1.0 + tolerance):
            raise BudgetToleranceError(
                f"HashGrid target_bytes={target_bytes} exceeds max dense capacity {max_possible_bytes}."
            )

        # Binary search monotone total_bytes(T) over T in [256, 1024*1024]
        lo, hi = 256, CANONICAL_RES * CANONICAL_RES

        def _hg_grid_bytes(t_val: int) -> int:
            return sum(min(r * r, t_val) for r in HASHGRID_LEVEL_RES) * 2

        while lo < hi:
            mid = (lo + hi) // 2
            if compute_total_facet_bytes(meta_sz, _hg_grid_bytes(mid), dec_sz) < target_bytes:
                lo = mid + 1
            else:
                hi = mid
        candidates = [t for t in range(max(256, lo - 4), min(CANONICAL_RES * CANONICAL_RES, lo + 5))]
        best_t = min(
            candidates,
            key=lambda t: abs(compute_total_facet_bytes(meta_sz, _hg_grid_bytes(t), dec_sz) - target_bytes),
        )
        grid_sz = _hg_grid_bytes(best_t)
        total_b = compute_total_facet_bytes(meta_sz, grid_sz, dec_sz)
        # 8 levels x 4-tap x 2 ch bilinear (64 MACs) + TinyMLP MACs
        macs = 8.0 * 4.0 * 2.0 + compute_mlp_macs(16, w_mlp, 2, 7)
        read_bytes = float(8 * 4 * 2 + dec_sz)  # 8 levels x 4 taps x 2B + TinyMLP weights
        spec_kwargs = dict(
            model_type=MODEL_TYPE_HASH_GRID,
            num_levels=8,
            channels_per_lv=2,
            level_res=HASHGRID_LEVEL_RES,
            mlp_in_dim=16,
            mlp_hidden_dim=w_mlp,
            mlp_num_hidden=2,
            mlp_out_dim=7,
            extra_u32_0=best_t,
            extra_u32_1=HASHGRID_PRIME,
            has_unorm_meta=True,
            uses_vkimage=False,
        )
    else:
        raise ValueError(f"Unhandled model: {canon}")

    rel_err = (total_b - target_bytes) / float(target_bytes)
    if abs(rel_err) > tolerance:
        raise BudgetToleranceError(
            f"{canon} @ {target_bpp:.2f} bpp: solved total_bytes={total_b} vs target={target_bytes} "
            f"(err={rel_err * 100:+.3f}% exceeds +/-{tolerance * 100:.2f}%)"
        )

    actual_bpp = 8.0 * total_b / float(CANONICAL_TEXELS)
    return ModelBudgetSpec(
        model_name=canon,
        priority_tier=MODEL_PRIORITY_TIER[canon],
        target_bpp=float(target_bpp),
        target_bytes=int(target_bytes),
        actual_bytes=int(total_b),
        actual_bpp=float(actual_bpp),
        budget_err_pct=float(rel_err * 100.0),
        bytes_header=FACET_HEADER_BYTES,
        bytes_meta=int(meta_sz),
        bytes_meta_aligned=align16(meta_sz),
        bytes_grid=int(grid_sz),
        bytes_grid_aligned=align16(grid_sz),
        bytes_decoder=int(dec_sz),
        bytes_decoder_aligned=align16(dec_sz),
        macs_per_texel=float(macs),
        bytes_per_texel=float(read_bytes),
        **spec_kwargs,
    )


def export_budget_audit_json(out_path: Path) -> list[dict[str, Any]]:
    """Export complete Table I budget audit across all 6 models x 3 bitrate tiers + W=16/64 ablations."""
    records: list[dict[str, Any]] = []
    for model_name in ALL_MODEL_NAMES:
        for bpp in TARGET_BPP_TIERS:
            records.append(solve_budget_config(model_name, bpp).to_dict())
    for w_ablate in (16, 64):
        for bpp in TARGET_BPP_TIERS:
            rec = solve_budget_config("Multi-Scale Grid", bpp, mlp_hidden_dim=w_ablate).to_dict()
            rec["ablation_tag"] = f"W{w_ablate}"
            records.append(rec)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(records, indent=2), encoding="utf-8")
    return records
