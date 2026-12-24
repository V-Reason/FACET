"""Strict FP32 differentiable closed-form Cook-Torrance GGX renderer (DR-03, FR-07, NFR-02).

Precision guarantees per FACET-SRS-1.1:
- All microfacet BRDF arithmetic, normal reconstruction, Reinhard tonemapping, and
  IEC 61966-2-1 sRGB encoding execute strictly in torch.float32 (never FP16), preventing
  alpha^2 = 2.56e-6 underflow and D_GGX(1) ~= 124,340 FP16 overflow.
- Separately returns diffuse and specular radiance to support FR-16 Top-10% pure specular
  highlight mask construction.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn.functional as F

PI = math.pi
MIN_ROUGHNESS = 0.04
MIN_ALPHA = MIN_ROUGHNESS * MIN_ROUGHNESS  # 0.0016


@dataclass(frozen=True)
class AnalyticView:
    view_id: str
    group: str
    view_dir: tuple[float, float, float]
    light_dir: tuple[float, float, float]
    irradiance: tuple[float, float, float]


@dataclass
class RenderOutputs:
    radiance_total: torch.Tensor     # (..., 3) linear HDR float32
    radiance_diffuse: torch.Tensor   # (..., 3) linear HDR float32
    radiance_specular: torch.Tensor  # (..., 3) linear HDR float32
    rgb_tonemapped: torch.Tensor     # (..., 3) linear [0, 1] after Reinhard c/(1+c)
    rgb_srgb: torch.Tensor           # (..., 3) sRGB [0, 1] float32


def spherical_to_cartesian_opengl(theta_deg: float, phi_deg: float) -> tuple[float, float, float]:
    """Convert polar angle from +Z normal (theta) and azimuth (phi) to OpenGL unit vector."""
    th = math.radians(theta_deg)
    ph = math.radians(phi_deg)
    sin_th = math.sin(th)
    x = sin_th * math.cos(ph)
    y = sin_th * math.sin(ph)
    z = math.cos(th)
    norm = math.sqrt(x * x + y * y + z * z)
    return (x / norm, y / norm, z / norm)


def load_quantitative_views(lights_json_path: Path) -> list[AnalyticView]:
    data = json.loads(lights_json_path.read_text(encoding="utf-8"))
    views: list[AnalyticView] = []
    for item in data["views"]:
        v_dir = spherical_to_cartesian_opengl(float(item["theta_v_deg"]), float(item["phi_v_deg"]))
        l_dir = spherical_to_cartesian_opengl(float(item["theta_l_deg"]), float(item["phi_l_deg"]))
        irr = tuple(float(c) for c in item["irradiance"])
        views.append(
            AnalyticView(
                view_id=item["id"],
                group=item["group"],
                view_dir=v_dir,
                light_dir=l_dir,
                irradiance=(irr[0], irr[1], irr[2]),
            )
        )
    return views


def linear_to_srgb_torch(linear: torch.Tensor) -> torch.Tensor:
    """Exact IEC 61966-2-1 linear -> sRGB OETF strictly in FP32 with safe gradients at 0."""
    x = torch.clamp(linear.to(torch.float32), 0.0, 1.0)
    # Safe clamp inside power branch to keep backward derivative finite at x=0
    high = 1.055 * torch.pow(torch.clamp(x, min=1e-12), 1.0 / 2.4) - 0.055
    low = 12.92 * x
    return torch.where(x <= 0.0031308, low, high)


def reinhard_tonemap(radiance: torch.Tensor) -> torch.Tensor:
    """Closed-form Reinhard tonemapping c / (1 + c) strictly in FP32."""
    c = torch.clamp(radiance.to(torch.float32), min=0.0)
    return c / (1.0 + c)


def reconstruct_normal_xyz_torch(normal_xy: torch.Tensor) -> torch.Tensor:
    """Reconstruct unit OpenGL +Y normal_xyz from 2-channel normal_xy strictly in FP32."""
    xy = normal_xy.to(torch.float32)
    xy_sq = torch.sum(xy * xy, dim=-1, keepdim=True)
    # Smoothly project back onto unit disk if outside (preserves clean gradients)
    scale = torch.rsqrt(torch.clamp(xy_sq, min=1.0))
    xy = xy * scale
    xy_sq = torch.sum(xy * xy, dim=-1, keepdim=True)
    nz = torch.sqrt(torch.clamp(1.0 - xy_sq, min=1e-8))
    xyz = torch.cat([xy, nz], dim=-1)
    return F.normalize(xyz, dim=-1, eps=1e-8)


def shade_cook_torrance_ggx(
    albedo_lin: torch.Tensor,
    normal_xy: torch.Tensor,
    roughness: torch.Tensor,
    metallic: torch.Tensor,
    view_dir: torch.Tensor,
    light_dir: torch.Tensor,
    irradiance: torch.Tensor,
) -> RenderOutputs:
    """Evaluate closed-form Cook-Torrance GGX shading strictly in FP32.

    Args:
        albedo_lin: (..., 3) linear albedo in [0, 1].
        normal_xy:  (..., 2) OpenGL +Y tangent normal XY in [-1, 1].
        roughness:  (..., 1) perceptual roughness in [0, 1].
        metallic:   (..., 1) metallic factor in [0, 1].
        view_dir:   (..., 3) or (3,) unit view vector(s) in tangent space.
        light_dir:  (..., 3) or (3,) unit light vector(s) in tangent space.
        irradiance: (..., 3) or (3,) directional light irradiance in linear RGB.
    """
    with torch.amp.autocast(device_type=albedo_lin.device.type, enabled=False):
        alb = torch.clamp(albedo_lin.to(torch.float32), 0.0, 1.0)
        r = torch.clamp(roughness.to(torch.float32), 0.0, 1.0)
        m = torch.clamp(metallic.to(torch.float32), 0.0, 1.0)
        N = reconstruct_normal_xyz_torch(normal_xy)

        V = F.normalize(view_dir.to(torch.float32), dim=-1, eps=1e-8)
        L = F.normalize(light_dir.to(torch.float32), dim=-1, eps=1e-8)
        E = irradiance.to(torch.float32)

        # Broadcast V, L, E cleanly to match leading dimensions of N
        while V.ndim < N.ndim:
            V = V.unsqueeze(0)
        while L.ndim < N.ndim:
            L = L.unsqueeze(0)
        while E.ndim < N.ndim:
            E = E.unsqueeze(0)

        H = F.normalize(V + L, dim=-1, eps=1e-8)

        ndotv = torch.clamp(torch.sum(N * V, dim=-1, keepdim=True), min=1e-4, max=1.0)
        ndotl_raw = torch.sum(N * L, dim=-1, keepdim=True)
        ndotl = torch.clamp(ndotl_raw, min=0.0, max=1.0)
        ndoth = torch.clamp(torch.sum(N * H, dim=-1, keepdim=True), min=0.0, max=1.0)
        vdoth = torch.clamp(torch.sum(V * H, dim=-1, keepdim=True), min=0.0, max=1.0)

        # Microfacet roughness lower bound alpha = max(r^2, 0.04^2) (DR-02)
        alpha = torch.clamp(r * r, min=MIN_ALPHA)
        alpha2 = alpha * alpha

        # 1. Trowbridge-Reitz GGX NDF: D(n.h)
        denom_d = (ndoth * ndoth) * (alpha2 - 1.0) + 1.0
        D = alpha2 / (PI * denom_d * denom_d + 1e-12)

        # 2. Height-Correlated Smith Visibility term V_Smith = G2 / (4 * ndotv * ndotl)
        #    V_Smith = 0.5 / (ndotl * sqrt(ndotv^2 * (1 - alpha^2) + alpha^2)
        #                     + ndotv * sqrt(ndotl^2 * (1 - alpha^2) + alpha^2))
        ndotl_safe = torch.clamp(ndotl, min=1e-4)
        lambda_v = ndotl_safe * torch.sqrt(ndotv * ndotv * (1.0 - alpha2) + alpha2)
        lambda_l = ndotv * torch.sqrt(ndotl_safe * ndotl_safe * (1.0 - alpha2) + alpha2)
        Vis = 0.5 / (lambda_v + lambda_l + 1e-7)

        # 3. Schlick Fresnel: F(v.h)
        f0 = 0.04 * (1.0 - m) + alb * m
        one_minus_vh = torch.clamp(1.0 - vdoth, 0.0, 1.0)
        pow5 = one_minus_vh * one_minus_vh * one_minus_vh * one_minus_vh * one_minus_vh
        F_term = f0 + (1.0 - f0) * pow5

        # Specular & energy-conserving Lambertian diffuse BRDF
        brdf_spec = D * Vis * F_term
        brdf_diff = (1.0 - m) * (1.0 - F_term) * alb / PI

        lit_mask = (ndotl_raw > 0.0).to(torch.float32)
        rad_spec = brdf_spec * E * ndotl * lit_mask
        rad_diff = brdf_diff * E * ndotl * lit_mask
        rad_total = rad_diff + rad_spec

        rgb_tm = reinhard_tonemap(rad_total)
        rgb_srgb = linear_to_srgb_torch(rgb_tm)

        return RenderOutputs(
            radiance_total=rad_total,
            radiance_diffuse=rad_diff,
            radiance_specular=rad_spec,
            rgb_tonemapped=rgb_tm,
            rgb_srgb=rgb_srgb,
        )
