"""Single-run micro-batch AMP + STE trainer for FACET Phase 2 (FR-06, FR-08, NFR-01, NFR-06, LLD v1.1)."""

from __future__ import annotations

import json
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from py_facet.export.facet_bin import export_facet, load_facet
from py_facet.models import (
    MODEL_DEFAULT_LR,
    MODEL_SLUG,
    build_model,
    canonicalize_model_name,
)
from py_facet.models.base import make_texel_center_uv_grid
from py_facet.rendering.ggx import AnalyticView, load_quantitative_views, shade_cook_torrance_ggx
from py_facet.training.losses import (
    LOSS_TAG_PHYS_HYBRID,
    LOSS_TAG_TEX_MSE,
    LOSS_TAG_TO_NAME,
    phys_hybrid_loss,
    tex_mse_loss,
)


@dataclass(frozen=True)
class TrainRunResult:
    run_id: str
    material_id: str
    category: str
    model_name: str
    priority_tier: str
    target_bpp: float
    actual_bpp: float
    budget_err_pct: float
    loss_tag: int
    loss_type: str
    mlp_hidden_dim_override: int | None
    steps: int
    ste_start_step: int
    batch_size: int
    lr: float
    seed: int
    train_sec: float
    peak_vram_mib: float
    final_loss: float
    relit_psnr_fp32: float
    relit_psnr_facet: float
    ste_psnr_drop_db: float
    facet_path: str
    facet_sha256: str
    total_bytes: int
    macs_per_texel: float
    bytes_per_texel: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def make_run_id(
    material_id: str,
    model_name: str,
    target_bpp: float,
    loss_tag: int,
    mlp_hidden_dim: int | None = None,
) -> str:
    canon = canonicalize_model_name(model_name)
    slug = MODEL_SLUG[canon]
    if mlp_hidden_dim is not None and canon == "Multi-Scale Grid" and mlp_hidden_dim != 32:
        slug = f"{slug}_w{mlp_hidden_dim}"
    bpp_tag = f"{int(round(target_bpp * 100)):04d}bpp"
    loss_slug = "mse" if loss_tag == LOSS_TAG_TEX_MSE else "phys"
    return f"{slug}_{material_id}_{bpp_tag}_{loss_slug}"


def _load_canonical_tensor(npz_path: Path, device: torch.device) -> tuple[torch.Tensor, dict[str, np.ndarray]]:
    with np.load(npz_path) as data:
        gt_np = {k: data[k].astype(np.float32) for k in ("albedo_lin", "normal_xy", "roughness", "metallic")}
    packed = np.concatenate(
        [gt_np["albedo_lin"], gt_np["normal_xy"], gt_np["roughness"], gt_np["metallic"]],
        axis=-1,
    )  # (1024, 1024, 7)
    gt_flat = torch.from_numpy(packed.reshape(-1, 7)).to(device=device, dtype=torch.float32)
    return gt_flat, gt_np


@torch.no_grad()
def _fast_relit_psnr_gpu(
    gt_np: dict[str, np.ndarray],
    pred_np: dict[str, np.ndarray],
    views: list[AnalyticView],
    device: torch.device,
) -> float:
    gt_alb = torch.from_numpy(gt_np["albedo_lin"]).to(device, dtype=torch.float32)
    gt_nxy = torch.from_numpy(gt_np["normal_xy"]).to(device, dtype=torch.float32)
    gt_rgh = torch.from_numpy(gt_np["roughness"]).to(device, dtype=torch.float32)
    gt_met = torch.from_numpy(gt_np["metallic"]).to(device, dtype=torch.float32)

    pr_alb = torch.from_numpy(pred_np["albedo_lin"]).to(device, dtype=torch.float32)
    pr_nxy = torch.from_numpy(pred_np["normal_xy"]).to(device, dtype=torch.float32)
    pr_rgh = torch.from_numpy(pred_np["roughness"]).to(device, dtype=torch.float32)
    pr_met = torch.from_numpy(pred_np["metallic"]).to(device, dtype=torch.float32)

    psnrs: list[float] = []
    for view in views:
        v_dir = torch.tensor(view.view_dir, device=device, dtype=torch.float32)
        l_dir = torch.tensor(view.light_dir, device=device, dtype=torch.float32)
        irr = torch.tensor(view.irradiance, device=device, dtype=torch.float32)
        out_gt = shade_cook_torrance_ggx(gt_alb, gt_nxy, gt_rgh, gt_met, v_dir, l_dir, irr)
        out_pr = shade_cook_torrance_ggx(pr_alb, pr_nxy, pr_rgh, pr_met, v_dir, l_dir, irr)
        mse = float(torch.mean((out_gt.rgb_srgb - out_pr.rgb_srgb) ** 2).item())
        psnrs.append(100.0 if mse <= 1e-12 else 10.0 * math.log10(1.0 / mse))
    return float(np.mean(psnrs))


def train_single_run(
    repo_root: Path,
    material_id: str,
    category: str,
    canonical_npz: Path,
    model_name: str,
    target_bpp: float,
    *,
    loss_tag: int = LOSS_TAG_TEX_MSE,
    mlp_hidden_dim: int | None = None,
    steps: int = 5000,
    batch_size: int = 65536,
    seed: int = 42,
    device_str: str | None = None,
    out_subdir: str | None = None,
) -> TrainRunResult:
    """Train one FACET neural material with 80% AMP + 20% STE, export .facet, and verify STE drop."""
    canon = canonicalize_model_name(model_name)
    device = torch.device(device_str or ("cuda" if torch.cuda.is_available() else "cpu"))
    use_cuda = device.type == "cuda"

    # Deterministic per-run seeding
    torch.manual_seed(seed)
    np.random.seed(seed)
    if use_cuda:
        torch.cuda.manual_seed_all(seed)
        torch.cuda.reset_peak_memory_stats(device)

    model = build_model(canon, target_bpp, mlp_hidden_dim=mlp_hidden_dim).to(device)
    lr = MODEL_DEFAULT_LR[canon]
    # LLD-P1-02: uniform weight_decay=0.0 across all 6 model families
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.0)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=steps, eta_min=0.01 * lr)
    scaler = torch.amp.GradScaler("cuda", init_scale=2048.0, enabled=use_cuda)

    gt_flat, gt_np = _load_canonical_tensor(canonical_npz, device)
    uv_flat = make_texel_center_uv_grid(1024, 1024, device=device).reshape(-1, 2)
    n_texels = uv_flat.shape[0]
    gen = torch.Generator(device=device)
    gen.manual_seed(seed)

    ste_start = int(round(steps * 0.8))
    model.enable_ste(False)
    model.train()

    if use_cuda:
        torch.cuda.synchronize(device)
    t0 = time.perf_counter()

    final_loss = float("nan")
    for step in range(steps):
        if step == ste_start:
            model.enable_ste(True)

        idx = torch.randint(0, n_texels, (batch_size,), device=device, generator=gen)
        uv_b = uv_flat[idx]
        gt_b = gt_flat[idx]

        optimizer.zero_grad(set_to_none=True)
        in_ste = step >= ste_start
        if use_cuda and not in_ste:
            with torch.amp.autocast(device_type="cuda", dtype=torch.float16):
                pred = model(uv_b)
                if loss_tag == LOSS_TAG_TEX_MSE:
                    loss = tex_mse_loss(pred, gt_b)
                else:
                    loss = phys_hybrid_loss(pred, gt_b, generator=gen)
            scale_before = scaler.get_scale()
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            if scaler.get_scale() >= scale_before:
                scheduler.step()
        else:
            # Final 20% STE QAT (or CPU): exact FP32 accumulation with simulated FP16/UINT8 quantization
            pred = model(uv_b)
            if loss_tag == LOSS_TAG_TEX_MSE:
                loss = tex_mse_loss(pred, gt_b)
            else:
                loss = phys_hybrid_loss(pred, gt_b, generator=gen)
            loss.backward()
            optimizer.step()
            scheduler.step()
        final_loss = float(loss.detach().item())
        if not math.isfinite(final_loss):
            raise RuntimeError(f"Non-finite loss at step {step} for {canon} on {material_id} @ {target_bpp} bpp")

    if use_cuda:
        torch.cuda.synchronize(device)
    train_sec = time.perf_counter() - t0
    peak_vram_mib = float(torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0)) if use_cuda else 0.0

    # Measure float vs exported .facet Relit PSNR (FR-06 STE drop audit)
    views = load_quantitative_views(repo_root / "assets" / "lights_quant.json")
    model.eval()
    model.enable_ste(False)
    pred_fp32 = model.render_full_texture()
    relit_psnr_fp32 = _fast_relit_psnr_gpu(gt_np, pred_fp32, views, device)

    model.enable_ste(True)
    run_id = make_run_id(material_id, canon, target_bpp, loss_tag, mlp_hidden_dim=mlp_hidden_dim)
    if out_subdir:
        facet_path = repo_root / "artifacts" / out_subdir / "models" / f"{run_id}.facet"
        meta_path = repo_root / "artifacts" / out_subdir / "runs" / run_id / "meta.json"
    else:
        facet_path = repo_root / "artifacts" / "models" / f"{run_id}.facet"
        meta_path = repo_root / "artifacts" / "runs" / run_id / "meta.json"

    stats = export_facet(model, facet_path, loss_tag=loss_tag)
    _, reloaded = load_facet(facet_path, device=str(device))
    pred_facet = reloaded.render_full_texture()
    relit_psnr_facet = _fast_relit_psnr_gpu(gt_np, pred_facet, views, device)
    ste_drop_db = relit_psnr_fp32 - relit_psnr_facet

    macs, read_bytes = model.theoretical_cost()
    res = TrainRunResult(
        run_id=run_id,
        material_id=material_id,
        category=category,
        model_name=canon,
        priority_tier=model.spec.priority_tier,
        target_bpp=float(target_bpp),
        actual_bpp=stats.actual_bpp,
        budget_err_pct=stats.budget_err_pct,
        loss_tag=loss_tag,
        loss_type=LOSS_TAG_TO_NAME[loss_tag],
        mlp_hidden_dim_override=mlp_hidden_dim,
        steps=steps,
        ste_start_step=ste_start,
        batch_size=batch_size,
        lr=lr,
        seed=seed,
        train_sec=round(train_sec, 4),
        peak_vram_mib=round(peak_vram_mib, 2),
        final_loss=final_loss,
        relit_psnr_fp32=round(relit_psnr_fp32, 6),
        relit_psnr_facet=round(relit_psnr_facet, 6),
        ste_psnr_drop_db=round(ste_drop_db, 6),
        facet_path=str(facet_path.relative_to(repo_root)).replace("\\", "/"),
        facet_sha256=stats.sha256,
        total_bytes=stats.total_bytes,
        macs_per_texel=macs,
        bytes_per_texel=read_bytes,
    )

    meta_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_meta = meta_path.with_suffix(".json.tmp")
    tmp_meta.write_text(json.dumps(res.to_dict(), indent=2), encoding="utf-8")
    tmp_meta.replace(meta_path)
    return res
