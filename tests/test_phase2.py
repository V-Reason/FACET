"""Phase 2 unit & numerical contract tests (TC-P2-01 .. TC-P2-05, Test_Plan v1.1)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from py_facet.export.facet_bin import (
    FACET_HEADER_BYTES,
    FLAG_HAS_UNORM_META,
    FLAG_VKIMAGE_UNORM,
    FacetFormatError,
    export_facet,
    load_facet,
)
from py_facet.models import (
    ALL_MODEL_NAMES,
    TARGET_BPP_TIERS,
    BudgetToleranceError,
    build_model,
    solve_budget_config,
)
from py_facet.models.base import quantize_channel_tensor_unorm
from py_facet.models.grid_kan import CubicBSplineKANLayer, eval_uniform_cubic_bspline_basis
from py_facet.models.hash_grid import hash_2d_uint32
from py_facet.models.siren import SIREN
from py_facet.training.losses import phys_hybrid_loss


def test_tc_p2_01_budget_solver_all_models_within_one_percent() -> None:
    """TC-P2-01: All 6 models x 3 bitrate tiers + W=16/64 ablations satisfy <= +/-1.0% exact bytes."""
    for model_name in ALL_MODEL_NAMES:
        for bpp in TARGET_BPP_TIERS:
            spec = solve_budget_config(model_name, bpp)
            assert abs(spec.budget_err_pct) <= 1.0, f"{model_name}@{bpp}: {spec.budget_err_pct:.4f}%"
            assert spec.bytes_header == 64
            assert spec.actual_bytes == (
                64 + spec.bytes_meta_aligned + spec.bytes_grid_aligned + spec.bytes_decoder_aligned
            )
            assert spec.macs_per_texel > 0.0 and spec.bytes_per_texel > 0.0

    for w in (16, 64):
        for bpp in TARGET_BPP_TIERS:
            spec = solve_budget_config("Multi-Scale Grid", bpp, mlp_hidden_dim=w)
            assert abs(spec.budget_err_pct) <= 1.0

    with pytest.raises(BudgetToleranceError):
        solve_budget_config("HashGrid", 99.0)


def test_tc_p2_02_models_forward_backward_vram_and_lld_invariants() -> None:
    """TC-P2-02: Batch=65,536 VRAM <= 3.0 GiB + all LLD v1.1 numerical invariants."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    uv = torch.rand(65536, 2, device=device, dtype=torch.float32)
    target = torch.rand(65536, 7, device=device, dtype=torch.float32)

    # 1. Forward + backward + peak VRAM <= 3.0 GiB across all 6 models at max bitrate (12.00 bpp)
    for model_name in ALL_MODEL_NAMES:
        if device.type == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)
        model = build_model(model_name, 12.00).to(device)
        model.enable_ste(True)
        out = model(uv)
        assert out.shape == (65536, 7)
        assert torch.isfinite(out).all(), f"{model_name} produced non-finite forward values"
        loss = torch.mean((out - target) ** 2)
        loss.backward()
        for p in model.parameters():
            assert p.grad is not None and torch.isfinite(p.grad).all(), f"{model_name} non-finite grad"
        if device.type == "cuda":
            peak_gib = torch.cuda.max_memory_allocated(device) / (1024.0 ** 3)
            assert peak_gib <= 3.0, f"{model_name}@12bpp peak VRAM {peak_gib:.3f} GiB > 3.0 GiB"
        del model, out, loss

    # 2. LLD-P0-01: SIREN hidden layer activation variance must NOT collapse across all 4 hidden layers
    siren = build_model("SIREN", 6.00).to(device)
    assert isinstance(siren, SIREN)
    with torch.no_grad():
        h = uv[:4096] * 2.0 - 1.0
        for idx in range(4):
            h = torch.sin(siren.omega_0 * torch.nn.functional.linear(h, siren.layers[idx].weight, siren.layers[idx].bias))
            std_val = float(h.std().item())
            assert std_val > 0.35, f"SIREN layer {idx} collapsed: std={std_val:.4f}"

    # 3. LLD-P0-02 & LLD-P1-01: Local 2D-RBF exact 0.0 / 1.0 boundary fit & no FP16 overflow at G=280
    rbf = build_model("Local 2D-RBF", 12.00).to(device)
    with torch.no_grad():
        rbf.cells[..., 3:10] = 0.0  # pure zero physical channels
        rbf.cells[..., 9] = 1.0     # bare metal = 1.0
    out_rbf = rbf(uv[:1024])
    assert float(out_rbf[:, 0:3].abs().max().item()) < 1e-6, "Local 2D-RBF failed exact 0.0 boundary"
    assert float((out_rbf[:, 6] - 1.0).abs().max().item()) < 1e-5, "Local 2D-RBF failed exact 1.0 boundary"
    rbf.enable_ste(True)
    payload_rbf = rbf.export_payload()
    arr_rbf = np.frombuffer(payload_rbf.grid_bytes, dtype="<f2")
    assert np.isfinite(arr_rbf).all(), "Local 2D-RBF exported non-finite FP16 values at G=280"

    # 4. LLD-P0-03: Grid-KAN cubic B-spline partition of unity & GEMM vs explicit per-edge sum parity
    z_test = torch.linspace(-1.0, 1.0, 2048, device=device, dtype=torch.float32)
    k, b0, b1, b2, b3 = eval_uniform_cubic_bspline_basis(z_test)
    assert int(k.min().item()) >= 0 and int(k.max().item()) <= 4
    pou_err = float(((b0 + b1 + b2 + b3) - 1.0).abs().max().item())
    assert pou_err < 1e-6, f"B-spline partition of unity violated: err={pou_err:.2e}"

    kan_layer = CubicBSplineKANLayer(12, 7, num_knots=8).to(device)
    x_wild = torch.randn(256, 12, device=device) * 5.0  # exceeds [-1, 1] -> must be safely tanh-bounded
    y_gemm = kan_layer(x_wild)
    # Naive explicit per-edge reference evaluation
    z = torch.tanh(x_wild)
    kk, bb0, bb1, bb2, bb3 = eval_uniform_cubic_bspline_basis(z)
    y_ref = kan_layer.bias.unsqueeze(0).expand(256, 7).clone()
    for o in range(7):
        for i in range(12):
            c = kan_layer.knots[o, i]
            ki = kk[:, i]
            sp = bb0[:, i] * c[ki] + bb1[:, i] * c[ki + 1] + bb2[:, i] * c[ki + 2] + bb3[:, i] * c[ki + 3]
            y_ref[:, o] = y_ref[:, o] + sp + kan_layer.w_base[o, i] * torch.nn.functional.silu(z[:, i])
    assert float((y_gemm - y_ref).abs().max().item()) < 1e-5, "KAN GEMM differs from explicit B-spline formula"

    # 5. LLD-P0-04: UNORM quantization exact parity (q/255.0 * unorm_scale + unorm_bias)
    g_test = torch.randn(1, 4, 32, 32, device=device, dtype=torch.float32) * 2.5 - 0.7
    x_ste, q_u8, sc, bi = quantize_channel_tensor_unorm(g_test, channel_dim=1)
    recon = (q_u8.to(torch.float32) / 255.0) * sc.view(1, 4, 1, 1) + bi.view(1, 4, 1, 1)
    assert float((x_ste - recon).abs().max().item()) == 0.0

    # 6. LLD-P1-03: HashGrid uint32 prime hash determinism & bounds
    xs = torch.tensor([0, 1, 511, 1023], dtype=torch.int64, device=device)
    ys = torch.tensor([0, 17, 512, 1023], dtype=torch.int64, device=device)
    h_idx = hash_2d_uint32(xs, ys, table_size=20852)
    assert int(h_idx.min().item()) >= 0 and int(h_idx.max().item()) < 20852
    # Check exact match with Python uint32 arithmetic
    for xv, yv, hv in zip(xs.tolist(), ys.tolist(), h_idx.tolist()):
        exp_h = ((xv & 0xFFFFFFFF) ^ ((yv * 2654435761) & 0xFFFFFFFF)) % 20852
        assert hv == exp_h


def test_tc_p2_03_facet_binary_roundtrip_and_crc_tamper(tmp_path: Path) -> None:
    """TC-P2-03: All 6 models export valid 64B .facet with exact zero-error reload & CRC tamper rejection."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    uv = torch.rand(4096, 2, device=device, dtype=torch.float32)

    for model_name in ALL_MODEL_NAMES:
        model = build_model(model_name, 1.50).to(device)
        model.eval()
        model.enable_ste(True)
        with torch.no_grad():
            ref_out = model(uv)

        out_path = tmp_path / f"{model_name.replace(' ', '_').lower()}.facet"
        stats = export_facet(model, out_path, loss_tag=0)
        raw = out_path.read_bytes()
        assert len(raw) == stats.total_bytes == model.spec.actual_bytes
        assert raw[:4] == b"FCT1"
        assert (stats.meta_offset == FACET_HEADER_BYTES) and (stats.grid_offset % 16 == 0) and (stats.decoder_offset % 16 == 0)

        if model_name in ("Grid-KAN", "Multi-Scale Grid", "HashGrid"):
            assert bool(stats.flags & FLAG_HAS_UNORM_META)
        else:
            assert not bool(stats.flags & FLAG_HAS_UNORM_META)
        if model_name == "Multi-Scale Grid":
            assert bool(stats.flags & FLAG_VKIMAGE_UNORM)

        header, reloaded = load_facet(out_path, device=str(device))
        assert header.total_bytes == stats.total_bytes
        with torch.no_grad():
            rel_out = reloaded(uv)
        max_diff = float((ref_out - rel_out).abs().max().item())
        assert max_diff == 0.0, f"{model_name} .facet roundtrip non-zero diff: {max_diff:.3e}"

        # Flip 1 bit in payload -> must raise FacetFormatError
        corrupted = bytearray(raw)
        corrupted[-1] ^= 0x01
        bad_path = out_path.with_suffix(".bad.facet")
        bad_path.write_bytes(bytes(corrupted))
        with pytest.raises(FacetFormatError):
            load_facet(bad_path, device=str(device))


def test_tc_p2_05_phys_hybrid_loss_extreme_smooth_metal_gradients() -> None:
    """TC-P2-05: PhysHybrid loss stays finite with non-zero gradients on r=0.1 bare metal & negative raw init."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gen = torch.Generator(device=device)
    gen.manual_seed(42)

    # Deliberately test negative raw roughness/albedo to verify STE-clamp prevents dead gradients
    pred = torch.tensor(
        [[-0.15, 0.2, 0.3, 0.05, -0.05, -0.10, 0.95]] * 2048,
        device=device,
        dtype=torch.float32,
        requires_grad=True,
    )
    target = torch.tensor(
        [[0.85, 0.85, 0.90, 0.0, 0.0, 0.10, 1.0]] * 2048,
        device=device,
        dtype=torch.float32,
    )

    for _ in range(5):
        if pred.grad is not None:
            pred.grad.zero_()
        with torch.amp.autocast(device_type=device.type, dtype=torch.float16, enabled=(device.type == "cuda")):
            loss = phys_hybrid_loss(pred, target, generator=gen, num_views=4)
        assert torch.isfinite(loss), f"Non-finite PhysHybrid loss: {loss}"
        loss.backward()
        assert pred.grad is not None and torch.isfinite(pred.grad).all()
        # Negative raw roughness (-0.10) vs target 0.10 MUST receive strictly negative gradient (pushing UP)
        assert float(pred.grad[:, 5].mean().item()) < -1e-4, "Dead gradient on negative raw roughness!"
        # Negative raw albedo (-0.15) vs target 0.85 MUST receive strictly negative gradient
        assert float(pred.grad[:, 0].mean().item()) < -1e-4, "Dead gradient on negative raw albedo!"

    # PH2-01 regression guard: direct normal gradient magnitude must be same order as albedo (no 2,400x starvation)
    p_near = target.clone().detach()
    p_near[:, 0:3] = torch.clamp(p_near[:, 0:3] + 0.01, 0.0, 1.0)
    p_near[:, 3:5] = p_near[:, 3:5] + 0.01  # ~0.6 deg perturbation
    p_near.requires_grad_(True)
    loss_near = phys_hybrid_loss(p_near, target, generator=gen, num_views=4)
    loss_near.backward()
    g_alb = float(p_near.grad[:, 0:3].norm().item())
    g_nrm = float(p_near.grad[:, 3:5].norm().item())
    assert g_nrm >= 0.3 * g_alb, f"Normal gradient starved vs albedo: g_nrm={g_nrm:.3e}, g_alb={g_alb:.3e}"
