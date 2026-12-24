"""Loss functions for FACET Phase 2 training: TexMSE (loss_tag=0) and PhysHybrid (loss_tag=1, FR-08, LLD v1.1)."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from py_facet.models.base import ste_clamp
from py_facet.rendering.ggx import reconstruct_normal_xyz_torch, shade_cook_torrance_ggx

LOSS_TAG_TEX_MSE = 0
LOSS_TAG_PHYS_HYBRID = 1

LOSS_NAME_TO_TAG: dict[str, int] = {
    "texmse": LOSS_TAG_TEX_MSE,
    "tex_mse": LOSS_TAG_TEX_MSE,
    "mse": LOSS_TAG_TEX_MSE,
    "physhybrid": LOSS_TAG_PHYS_HYBRID,
    "phys_hybrid": LOSS_TAG_PHYS_HYBRID,
    "hybrid": LOSS_TAG_PHYS_HYBRID,
}

LOSS_TAG_TO_NAME: dict[int, str] = {
    LOSS_TAG_TEX_MSE: "TexMSE",
    LOSS_TAG_PHYS_HYBRID: "PhysHybrid",
}


def tex_mse_loss(pred_raw: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """7-channel unweighted texture-space MSE directly on unconstrained linear predictions (LLD v1.1 Sec. 3.2)."""
    return F.mse_loss(pred_raw.to(torch.float32), target.to(torch.float32))


def sample_random_analytic_view(
    device: torch.device,
    generator: torch.Generator | None = None,
    grazing: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Sample a spatially uniform hemisphere (V, L, E=3.5) pair for online PhysHybrid relighting."""
    if grazing:
        # 60-80 deg grazing zone with specular-biased azimuth so grazing microfacet lobes fire reliably
        u_v = torch.rand(1, device=device, generator=generator).item()
        u_l = torch.rand(1, device=device, generator=generator).item()
        th_v = math.radians(60.0 + 20.0 * u_v)
        th_l = math.radians(60.0 + 20.0 * u_l)
        phi_v = 2.0 * math.pi * torch.rand(1, device=device, generator=generator).item()
        dphi = math.radians(-20.0 + 40.0 * torch.rand(1, device=device, generator=generator).item())
        phi_l = phi_v + math.pi + dphi
    else:
        th_v = math.radians(5.0 + 55.0 * torch.rand(1, device=device, generator=generator).item())
        th_l = math.radians(5.0 + 55.0 * torch.rand(1, device=device, generator=generator).item())
        phi_v = 2.0 * math.pi * torch.rand(1, device=device, generator=generator).item()
        phi_l = 2.0 * math.pi * torch.rand(1, device=device, generator=generator).item()

    v_dir = torch.tensor(
        [math.sin(th_v) * math.cos(phi_v), math.sin(th_v) * math.sin(phi_v), math.cos(th_v)],
        device=device,
        dtype=torch.float32,
    )
    l_dir = torch.tensor(
        [math.sin(th_l) * math.cos(phi_l), math.sin(th_l) * math.sin(phi_l), math.cos(th_l)],
        device=device,
        dtype=torch.float32,
    )
    irr = torch.tensor([3.5, 3.5, 3.5], device=device, dtype=torch.float32)
    return v_dir, l_dir, irr


def phys_hybrid_loss(
    pred_raw: torch.Tensor,
    target: torch.Tensor,
    generator: torch.Generator | None = None,
    num_views: int = 4,
) -> torch.Tensor:
    """First-order balanced, display-space physics-guided hybrid loss strictly in FP32 (FR-08, LLD v1.2, PH2-01).

    Fixes the 2,400x gradient-scale mismatch of quadratic (1 - cos theta) vs log1p(HDR):
    - Direct normal term uses first-order unit-vector L1 (1.0 * ||n_pred - n_gt||_1), matched 1:1 with albedo L1.
    - Online relighting evaluates 4 random hemisphere views (2 general + 2 grazing 60-80 deg, E=3.5)
      in bounded Reinhard + IEC sRGB [0, 1] space (0.5 * L1), preventing HDR gradient explosion while
      aligning directly with Relit PSNR and LDR-FLIP evaluation space.
    - Uses raw unconstrained linear pred for albedo/metallic L1 and STE-clamp on roughness log term
      so gradients remain strictly non-zero and finite even if linear outputs start outside [0, 1].
    """
    with torch.amp.autocast(device_type=pred_raw.device.type, enabled=False):
        p = pred_raw.to(torch.float32)
        t = target.to(torch.float32)

        y_alb, t_alb = p[..., 0:3], t[..., 0:3]
        y_nxy, t_nxy = p[..., 3:5], t[..., 3:5]
        y_r, t_r = p[..., 5:6], t[..., 5:6]
        y_m, t_m = p[..., 6:7], t[..., 6:7]

        # 1. Albedo L1 (unclamped -> zero dead gradient)
        l_alb = torch.mean(torch.abs(y_alb - t_alb))

        # 2. First-order unit normal L1 in FP32 (prevents quadratic 1-cos gradient starvation)
        n_pred = reconstruct_normal_xyz_torch(y_nxy)
        n_gt = reconstruct_normal_xyz_torch(t_nxy)
        l_nrm = torch.mean(torch.abs(n_pred - n_gt))

        # 3. Log-roughness L1 with STE-clamp (forward >= 0.05 safe, backward gradient intact)
        r_safe = ste_clamp(y_r, 0.0, 1.0)
        l_rgh = torch.mean(torch.abs(torch.log(r_safe + 0.05) - torch.log(t_r + 0.05)))

        # 4. Metallic L1 (unclamped -> exact 0.0/1.0 convergence)
        l_met = torch.mean(torch.abs(y_m - t_m))

        # 5. Online FP32 GGX Reinhard+sRGB L1 over 4 random views (2 general + 2 grazing)
        alb_ggx = ste_clamp(y_alb, 0.0, 1.0)
        m_ggx = ste_clamp(y_m, 0.0, 1.0)
        l_shd = torch.zeros((), device=p.device, dtype=torch.float32)
        for v_idx in range(num_views):
            is_grazing = (v_idx % 2 == 1) if num_views >= 2 else bool(
                torch.rand(1, device=p.device, generator=generator).item() < 0.5
            )
            v_dir, l_dir, irr = sample_random_analytic_view(p.device, generator=generator, grazing=is_grazing)
            out_pred = shade_cook_torrance_ggx(alb_ggx, y_nxy, r_safe, m_ggx, v_dir, l_dir, irr)
            with torch.no_grad():
                out_gt = shade_cook_torrance_ggx(t_alb, t_nxy, t_r, t_m, v_dir, l_dir, irr)
            l_shd = l_shd + torch.mean(torch.abs(out_pred.rgb_srgb - out_gt.rgb_srgb))
        l_shd = l_shd / float(num_views)

        return 1.0 * l_alb + 1.0 * l_nrm + 0.5 * l_rgh + 0.5 * l_met + 0.5 * l_shd
