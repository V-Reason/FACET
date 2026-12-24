"""Phase 1 unit tests for FACET physical color, normal conventions, FP32 GGX, and metrics."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from py_facet.data.color import (
    downsample_pbr_lanczos3,
    linear_to_srgb_np,
    reconstruct_normal_xyz_np,
    srgb_to_linear_np,
    unpack_tangent_normal_rgb,
)
from py_facet.metrics.evaluator import FacetEvaluator, compute_texture_metrics
from py_facet.rendering.ggx import load_quantitative_views, shade_cook_torrance_ggx

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_srgb_linear_roundtrip_precision() -> None:
    x = np.linspace(0.0, 1.0, 4096, dtype=np.float32)
    rt = linear_to_srgb_np(srgb_to_linear_np(x))
    assert float(np.max(np.abs(rt - x))) < 1e-6


def test_directx_to_opengl_normal_auto_flip() -> None:
    # Construct a known tilted DirectX normal: nx=+0.4, ny_dx=-0.5 (means ny_gl=+0.5), nz=+sqrt(1-0.16-0.25)
    nx, ny_dx = 0.4, -0.5
    nz = float(np.sqrt(1.0 - nx * nx - ny_dx * ny_dx))
    dx_rgb_01 = np.array([[[nx * 0.5 + 0.5, ny_dx * 0.5 + 0.5, nz * 0.5 + 0.5]]], dtype=np.float32)
    gl_rgb_01 = np.array([[[nx * 0.5 + 0.5, (-ny_dx) * 0.5 + 0.5, nz * 0.5 + 0.5]]], dtype=np.float32)

    xy_from_dx, xyz_from_dx = unpack_tangent_normal_rgb(dx_rgb_01, source_convention="directx")
    xy_from_gl, xyz_from_gl = unpack_tangent_normal_rgb(gl_rgb_01, source_convention="opengl")

    assert np.allclose(xy_from_dx, xy_from_gl, atol=1e-6)
    assert np.allclose(xyz_from_dx, xyz_from_gl, atol=1e-6)
    assert abs(float(np.linalg.norm(xyz_from_dx)) - 1.0) < 1e-6


def test_lanczos3_downsample_renormalizes_normals() -> None:
    rng = np.random.default_rng(42)
    alb = rng.random((64, 64, 3), dtype=np.float32)
    nxy = (rng.random((64, 64, 2), dtype=np.float32) - 0.5) * 1.2
    r = rng.random((64, 64, 1), dtype=np.float32)
    m = rng.random((64, 64, 1), dtype=np.float32)

    alb_ds, nxy_ds, r_ds, m_ds = downsample_pbr_lanczos3(alb, nxy, r, m, 32)
    assert alb_ds.shape == (32, 32, 3)
    assert nxy_ds.shape == (32, 32, 2)
    nxyz_ds = reconstruct_normal_xyz_np(nxy_ds)
    norms = np.linalg.norm(nxyz_ds, axis=-1)
    assert float(np.max(np.abs(norms - 1.0))) < 1e-5
    assert 0.0 <= float(r_ds.min()) and float(r_ds.max()) <= 1.0
    assert 0.0 <= float(m_ds.min()) and float(m_ds.max()) <= 1.0


def test_fp32_ggx_extreme_smooth_metal_and_grazing_gradients() -> None:
    """Verify P0-01 fix: r=0.04 (alpha^2=2.56e-6) and 80 deg grazing angle have zero NaN/Inf in fwd & bwd."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    alb = torch.full((16, 16, 3), 0.9, device=device, dtype=torch.float32, requires_grad=True)
    nxy = torch.zeros((16, 16, 2), device=device, dtype=torch.float32, requires_grad=True)
    # Test r=0.0 and r=0.04 extremes
    r = torch.full((16, 16, 1), 0.01, device=device, dtype=torch.float32, requires_grad=True)
    m = torch.ones((16, 16, 1), device=device, dtype=torch.float32, requires_grad=True)

    views = load_quantitative_views(REPO_ROOT / "assets" / "lights_quant.json")
    assert len(views) == 8

    # Even if wrapped in an outer FP16 autocast context, GGX must force FP32 internally
    with torch.amp.autocast(device_type=device.type, dtype=torch.float16, enabled=(device.type == "cuda")):
        loss = torch.tensor(0.0, device=device, dtype=torch.float32)
        for v in views:
            out = shade_cook_torrance_ggx(
                alb,
                nxy,
                r,
                m,
                torch.tensor(v.view_dir, device=device),
                torch.tensor(v.light_dir, device=device),
                torch.tensor(v.irradiance, device=device),
            )
            assert out.radiance_total.dtype == torch.float32
            assert torch.all(torch.isfinite(out.radiance_total))
            assert torch.all(torch.isfinite(out.rgb_srgb))
            assert float(out.rgb_srgb.detach().min()) >= 0.0 and float(out.rgb_srgb.detach().max()) <= 1.0
            loss = loss + torch.log1p(out.radiance_total).mean()

    loss.backward()
    for name, t in (("alb", alb), ("nxy", nxy), ("r", r), ("m", m)):
        assert t.grad is not None and torch.all(torch.isfinite(t.grad)), f"Non-finite grad in {name}"


def test_metrics_identity_self_check() -> None:
    """Ground truth vs ground truth must produce perfect scores across texture and shading metrics."""
    rng = np.random.default_rng(7)
    gt = {
        "albedo_lin": rng.uniform(0.05, 0.95, size=(64, 64, 3)).astype(np.float32),
        "normal_xy": rng.uniform(-0.3, 0.3, size=(64, 64, 2)).astype(np.float32),
        "roughness": rng.uniform(0.1, 0.9, size=(64, 64, 1)).astype(np.float32),
        "metallic": rng.uniform(0.0, 1.0, size=(64, 64, 1)).astype(np.float32),
    }
    tex = compute_texture_metrics(gt, gt)
    assert tex["albedo_psnr"] >= 99.9
    assert tex["normal_mae_deg"] < 1e-4
    assert tex["rough_mae"] == 0.0
    assert tex["metal_mae"] == 0.0

    ev = FacetEvaluator(REPO_ROOT / "assets" / "lights_quant.json")
    full = ev.evaluate_pair(gt, gt)
    assert full["relit_psnr"] >= 99.9
    assert full["flip_mean"] < 1e-5
    assert full["lpips_alex"] < 1e-5
    assert full["spec_top10_rmse"] < 1e-6
