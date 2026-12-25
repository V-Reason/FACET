"""Three-dimensional FACET metric evaluator (FR-16, IR-02).

Computes:
1. Texture domain: sRGB Albedo PSNR, OpenGL Tangent Normal Mean & P99 Angular Error (deg),
   Roughness MAE, Metallic MAE.
2. Shading domain (mean over 8 DR-03 analytic views in strict FP32 GGX + Reinhard + sRGB):
   Relit PSNR (sRGB), NVIDIA LDR-FLIP (67 PPD, Mean & P95), LPIPS (AlexNet v0.1),
   Top-10% pure specular lobe luminance mask sRGB RMSE.
3. Outputs CSV strictly conforming to FACET-SRS-1.1 IR-02 schema.
"""

from __future__ import annotations

import csv
import json
import math
import warnings
from pathlib import Path
from typing import Any

import flip_evaluator as flip
import lpips
import numpy as np
from scipy.stats import spearmanr
import torch
from tqdm import tqdm

from py_facet.baselines.block_compress import ASTC_BLOCK_TIERS, BCN_RES_TIERS
from py_facet.data.color import linear_to_srgb_np, reconstruct_normal_xyz_np
from py_facet.rendering.ggx import AnalyticView, load_quantitative_views, shade_cook_torrance_ggx

# Exact 33-column IR-02 schema from FACET-SRS-1.1
IR02_COLUMNS: tuple[str, ...] = (
    "run_id",
    "material_id",
    "category",
    "model",
    "priority_tier",
    "target_bpp",
    "actual_bpp",
    "loss_type",
    "exec_path",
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
)


def compute_psnr(ref: np.ndarray, pred: np.ndarray, max_val: float = 1.0) -> float:
    mse = float(np.mean((ref.astype(np.float64) - pred.astype(np.float64)) ** 2))
    if mse <= 1e-12:
        return 100.0
    return float(10.0 * math.log10((max_val * max_val) / mse))


def compute_texture_metrics(
    gt: dict[str, np.ndarray],
    pred: dict[str, np.ndarray],
) -> dict[str, float]:
    alb_gt_srgb = linear_to_srgb_np(gt["albedo_lin"])
    alb_pr_srgb = linear_to_srgb_np(pred["albedo_lin"])
    albedo_psnr = compute_psnr(alb_gt_srgb, alb_pr_srgb)

    n_gt = reconstruct_normal_xyz_np(gt["normal_xy"])
    n_pr = reconstruct_normal_xyz_np(pred["normal_xy"])
    dots = np.clip(np.sum(n_gt * n_pr, axis=-1), -1.0, 1.0)
    angles_deg = np.degrees(np.arccos(dots))

    return {
        "albedo_psnr": albedo_psnr,
        "normal_mae_deg": float(np.mean(angles_deg)),
        "normal_p99_deg": float(np.percentile(angles_deg, 99)),
        "rough_mae": float(np.mean(np.abs(gt["roughness"] - pred["roughness"]))),
        "metal_mae": float(np.mean(np.abs(gt["metallic"] - pred["metallic"]))),
    }


def _specular_luminance_np(rad_spec: np.ndarray) -> np.ndarray:
    """Rec.709 luminance of pure specular radiance for FR-16 Top-10% mask."""
    return 0.2126 * rad_spec[..., 0] + 0.7152 * rad_spec[..., 1] + 0.0722 * rad_spec[..., 2]


class FacetEvaluator:
    """Reusable GPU-accelerated Texture + Shading evaluator conforming to FR-16."""

    def __init__(self, lights_json: Path, device: str | None = None) -> None:
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.views: list[AnalyticView] = load_quantitative_views(lights_json)
        self.lpips_fn = lpips.LPIPS(net="alex", version="0.1").to(self.device).eval()
        for p in self.lpips_fn.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def render_views(self, mat: dict[str, np.ndarray]) -> list[tuple[np.ndarray, np.ndarray]]:
        """Render all 8 DR-03 views strictly in FP32. Returns list of (rgb_srgb, rad_spec) numpy HWC."""
        alb = torch.from_numpy(mat["albedo_lin"]).to(self.device, dtype=torch.float32)
        nxy = torch.from_numpy(mat["normal_xy"]).to(self.device, dtype=torch.float32)
        rgh = torch.from_numpy(mat["roughness"]).to(self.device, dtype=torch.float32)
        met = torch.from_numpy(mat["metallic"]).to(self.device, dtype=torch.float32)

        rendered: list[tuple[np.ndarray, np.ndarray]] = []
        for view in self.views:
            v_dir = torch.tensor(view.view_dir, device=self.device, dtype=torch.float32)
            l_dir = torch.tensor(view.light_dir, device=self.device, dtype=torch.float32)
            irr = torch.tensor(view.irradiance, device=self.device, dtype=torch.float32)
            out = shade_cook_torrance_ggx(alb, nxy, rgh, met, v_dir, l_dir, irr)
            rendered.append((out.rgb_srgb.cpu().numpy(), out.radiance_specular.cpu().numpy()))
        return rendered

    @torch.no_grad()
    def compute_shading_metrics(
        self,
        gt_views: list[tuple[np.ndarray, np.ndarray]],
        pred_views: list[tuple[np.ndarray, np.ndarray]],
    ) -> dict[str, float]:
        psnrs: list[float] = []
        flip_means: list[float] = []
        flip_p95s: list[float] = []
        lpips_vals: list[float] = []
        spec_rmses: list[float] = []

        for (gt_srgb, gt_spec), (pr_srgb, _) in zip(gt_views, pred_views):
            psnrs.append(compute_psnr(gt_srgb, pr_srgb))

            # NVIDIA LDR-FLIP (67 PPD default, sRGB [0, 1] inputs, raw scalar map for exact P95)
            flip_map, mean_flip, _ = flip.evaluate(
                gt_srgb.astype(np.float32),
                pr_srgb.astype(np.float32),
                "LDR",
                inputsRGB=True,
                applyMagma=False,
                computeMeanError=True,
                parameters={"ppd": 67.0},
            )
            flip_means.append(float(mean_flip))
            flip_p95s.append(float(np.percentile(flip_map, 95)))

            # LPIPS AlexNet v0.1 (inputs scaled to [-1, 1], NCHW)
            t_gt = torch.from_numpy(gt_srgb).permute(2, 0, 1).unsqueeze(0).to(self.device) * 2.0 - 1.0
            t_pr = torch.from_numpy(pr_srgb).permute(2, 0, 1).unsqueeze(0).to(self.device) * 2.0 - 1.0
            lpips_vals.append(float(self.lpips_fn(t_gt, t_pr).item()))

            # Top-10% pure specular lobe luminance mask RMSE in Reinhard+sRGB [0, 1]
            spec_lum = _specular_luminance_np(gt_spec)
            thresh = float(np.percentile(spec_lum, 90))
            mask = spec_lum >= thresh
            mask_frac = float(np.mean(mask))
            if thresh <= 1e-8 or mask_frac > 0.15:
                warnings.warn(
                    f"Degenerate Top-10% specular mask detected: thresh={thresh:.3e}, frac={mask_frac:.3f}",
                    RuntimeWarning,
                    stacklevel=2,
                )
            diff_sq = (gt_srgb[mask].astype(np.float64) - pr_srgb[mask].astype(np.float64)) ** 2
            spec_rmses.append(float(math.sqrt(float(np.mean(diff_sq)))))

        return {
            "relit_psnr": float(np.mean(psnrs)),
            "flip_mean": float(np.mean(flip_means)),
            "flip_p95": float(np.mean(flip_p95s)),
            "lpips_alex": float(np.mean(lpips_vals)),
            "spec_top10_rmse": float(np.mean(spec_rmses)),
        }

    def evaluate_pair(
        self,
        gt: dict[str, np.ndarray],
        pred: dict[str, np.ndarray],
        gt_views_cache: list[tuple[np.ndarray, np.ndarray]] | None = None,
    ) -> dict[str, float]:
        tex_m = compute_texture_metrics(gt, pred)
        gt_views = gt_views_cache if gt_views_cache is not None else self.render_views(gt)
        pr_views = self.render_views(pred)
        shd_m = self.compute_shading_metrics(gt_views, pr_views)
        return {**tex_m, **shd_m}


def _load_npz_dict(path: Path) -> dict[str, np.ndarray]:
    with np.load(path) as data:
        return {k: data[k].astype(np.float32) for k in ("albedo_lin", "normal_xy", "roughness", "metallic")}


def evaluate_phase1_baselines(repo_root: Path) -> Path:
    manifest = json.loads((repo_root / "assets" / "manifest.json").read_text(encoding="utf-8"))
    evaluator = FacetEvaluator(repo_root / "assets" / "lights_quant.json")

    rows: list[dict[str, Any]] = []
    for mat_rec in tqdm(manifest["materials"], desc="Evaluating Phase 1 block baselines"):
        mat_id = mat_rec["material_id"]
        category = mat_rec["category"]
        gt = _load_npz_dict(repo_root / mat_rec["canonical_npz"])
        gt_views = evaluator.render_views(gt)

        # 1. BCn-Mip (3 tiers: 1.50 / 6.00 / 24.00 bpp)
        for res, target_bpp in BCN_RES_TIERS:
            npz_path = repo_root / "artifacts" / "baselines" / "bcn" / mat_id / f"{res}" / "reconstructed_1024.npz"
            pred = _load_npz_dict(npz_path)
            metrics = evaluator.evaluate_pair(gt, pred, gt_views_cache=gt_views)
            actual_bpp = 24.0 * (res * res) / (1024.0 * 1024.0)
            row = {col: "" for col in IR02_COLUMNS}
            row.update(
                {
                    "run_id": f"bcn_{mat_id}_{res}",
                    "material_id": mat_id,
                    "category": category,
                    "model": "BCn-Mip",
                    "priority_tier": "P0",
                    "target_bpp": f"{target_bpp:.2f}",
                    "actual_bpp": f"{actual_bpp:.4f}",
                    "loss_type": "N/A",
                    "exec_path": "tmu_pending_phase3",
                    # Unified FR-16/IR-02 runtime per-texel fetch semantics (PH2-02):
                    # 4 hardware textures (BC7 1B + BC5 1B + BC4 0.5B + BC4 0.5B = 3.0 B) x 4-tap bilinear = 12.0 B;
                    # 7 channels x 4-tap bilinear = 28.0 MACs (storage bytes/texel is actual_bpp / 8.0).
                    "macs_per_texel": "28.00",
                    "bytes_per_texel": "12.00",
                    **{k: f"{v:.6f}" for k, v in metrics.items()},
                }
            )
            rows.append(row)

        # 2. ASTC-Var (4 tiers: 2.67 / 6.00 / 10.67 / 24.00 bpp; offline quality only)
        for blk_name, blk_dim, target_bpp in ASTC_BLOCK_TIERS:
            npz_path = repo_root / "artifacts" / "baselines" / "astc" / mat_id / blk_name / "reconstructed_1024.npz"
            pred = _load_npz_dict(npz_path)
            metrics = evaluator.evaluate_pair(gt, pred, gt_views_cache=gt_views)
            blocks_1d = (1024 + blk_dim - 1) // blk_dim
            actual_bpp = 8.0 * (3 * blocks_1d * blocks_1d * 16) / (1024.0 * 1024.0)
            row = {col: "" for col in IR02_COLUMNS}
            row.update(
                {
                    "run_id": f"astc_{mat_id}_{blk_name}",
                    "material_id": mat_id,
                    "category": category,
                    "model": "ASTC-Var",
                    "priority_tier": "P0",
                    "target_bpp": f"{target_bpp:.2f}",
                    "actual_bpp": f"{actual_bpp:.4f}",
                    "loss_type": "N/A",
                    "exec_path": "offline_only",
                    # Offline reference: 4-tap compressed block fetch footprint (4 * actual_bpp / 8.0)
                    "macs_per_texel": "28.00",
                    "bytes_per_texel": f"{4.0 * actual_bpp / 8.0:.2f}",
                    **{k: f"{v:.6f}" for k, v in metrics.items()},
                }
            )
            rows.append(row)

    out_csv = repo_root / "artifacts" / "phase1_baselines_summary.csv"
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=IR02_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    return out_csv


def evaluate_phase2_neural(repo_root: Path) -> Path:
    """Evaluate all exported Phase 2 .facet runs by deserializing exact binary weights (FR-16, IR-02)."""
    from py_facet.export.facet_bin import load_facet

    manifest = json.loads((repo_root / "assets" / "manifest.json").read_text(encoding="utf-8"))
    mat_by_id = {m["material_id"]: m for m in manifest["materials"]}

    runs_dir = repo_root / "artifacts" / "runs"
    meta_files = sorted(runs_dir.glob("*/meta.json"))
    if not meta_files:
        raise FileNotFoundError(f"No Phase 2 run metadata found under {runs_dir}")

    # Group runs by material_id so each material's 8 GT views are rendered only ONCE
    by_material: dict[str, list[dict[str, Any]]] = {}
    for mf in meta_files:
        rec = json.loads(mf.read_text(encoding="utf-8"))
        by_material.setdefault(rec["material_id"], []).append(rec)

    evaluator = FacetEvaluator(repo_root / "assets" / "lights_quant.json")
    rows: list[dict[str, Any]] = []

    pbar = tqdm(total=len(meta_files), desc="Evaluating Phase 2 neural .facet models")
    for mat_id in sorted(by_material.keys()):
        mat_rec = mat_by_id[mat_id]
        gt = _load_npz_dict(repo_root / mat_rec["canonical_npz"])
        gt_views = evaluator.render_views(gt)

        for rec in sorted(by_material[mat_id], key=lambda r: r["run_id"]):
            facet_path = repo_root / rec["facet_path"]
            _, model = load_facet(facet_path, device=str(evaluator.device))
            pred = model.render_full_texture()
            metrics = evaluator.evaluate_pair(gt, pred, gt_views_cache=gt_views)

            w_ovr = rec.get("mlp_hidden_dim_override")
            is_width_ablation = (
                w_ovr is not None and rec["model_name"] == "Multi-Scale Grid" and int(w_ovr) != 32
            )
            model_label = f"{rec['model_name']} (W={w_ovr})" if is_width_ablation else rec["model_name"]
            priority_tier = "P1" if is_width_ablation else rec["priority_tier"]
            exec_path = (
                "vkimage_tinymlp_pending_phase3"
                if rec["model_name"] == "Multi-Scale Grid"
                else "ssbo_pending_phase3"
            )

            row = {col: "" for col in IR02_COLUMNS}
            row.update(
                {
                    "run_id": rec["run_id"],
                    "material_id": rec["material_id"],
                    "category": rec["category"],
                    "model": model_label,
                    "priority_tier": priority_tier,
                    "target_bpp": f"{float(rec['target_bpp']):.2f}",
                    "actual_bpp": f"{float(rec['actual_bpp']):.4f}",
                    "loss_type": rec["loss_type"],
                    "exec_path": exec_path,
                    "train_sec": f"{float(rec['train_sec']):.4f}",
                    "macs_per_texel": f"{float(rec['macs_per_texel']):.2f}",
                    "bytes_per_texel": f"{float(rec['bytes_per_texel']):.2f}",
                    **{k: f"{v:.6f}" for k, v in metrics.items()},
                }
            )
            rows.append(row)
            pbar.update(1)
    pbar.close()

    rows.sort(key=lambda r: r["run_id"])
    out_csv = repo_root / "artifacts" / "phase2_neural_summary.csv"
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=IR02_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    return out_csv


def compute_spearman_psnr_flip(
    csv_path: Path,
    target_bpp: float = 6.0,
    loss_type: str | None = None,
) -> dict[str, dict[str, float]]:
    """Compute cross-material Spearman rank correlations per model at a fixed bitrate (FR-16).

    Quantifies the texture-vs-shading fidelity disconnect:
    - rho_albedo_flip / p_albedo_flip: Spearman(albedo_psnr, flip_mean) (ideal strong negative)
    - rho_albedo_relit / p_albedo_relit: Spearman(albedo_psnr, relit_psnr)
    """
    by_model: dict[str, list[tuple[float, float, float]]] = {}
    with csv_path.open("r", newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if abs(float(row["target_bpp"]) - target_bpp) > 1e-2:
                continue
            if loss_type is not None and row["loss_type"] != loss_type:
                continue
            by_model.setdefault(row["model"], []).append(
                (float(row["albedo_psnr"]), float(row["flip_mean"]), float(row["relit_psnr"]))
            )

    summary: dict[str, dict[str, float]] = {}
    for model, triples in sorted(by_model.items()):
        arr = np.asarray(triples, dtype=np.float64)
        res_flip = spearmanr(arr[:, 0], arr[:, 1])
        res_relit = spearmanr(arr[:, 0], arr[:, 2])
        summary[model] = {
            "n": float(len(triples)),
            "rho_albedo_flip": float(res_flip.statistic),
            "p_albedo_flip": float(res_flip.pvalue),
            "rho_albedo_relit": float(res_relit.statistic),
            "p_albedo_relit": float(res_relit.pvalue),
        }
    return summary
