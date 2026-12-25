"""Qualitative rendering utilities: analytic relit crops, FLIP/Normal error maps, and FR-18 HDRI spheres.

Strictly maintains DR-04 isolation: all qualitative HDRI sphere showcase outputs are written
under artifacts/renders/showcase/ and never enter metrics_summary.csv.
"""

from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any

import flip_evaluator as flip
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from py_facet.data.color import linear_to_srgb_np, reconstruct_normal_xyz_np
from py_facet.export.facet_bin import load_facet
from py_facet.rendering.ggx import (
    AnalyticView,
    linear_to_srgb_torch,
    load_quantitative_views,
    reinhard_tonemap,
    shade_cook_torrance_ggx,
)

MODEL_TO_FACET_PREFIX: dict[str, str] = {
    "Fourier-MLP": "fourier_mlp",
    "SIREN": "siren",
    "Local 2D-RBF": "local_rbf",
    "Grid-KAN": "grid_kan",
    "Multi-Scale Grid": "multiscale_grid",
    "HashGrid": "hash_grid",
}

SHOWCASE_SPHERE_MATERIALS: tuple[tuple[str, str], ...] = (
    ("m02_metal_plate_02", "hdri_outdoor.hdr"),
    ("m05_brick_floor", "hdri_outdoor.hdr"),
    ("m09_denim_fabric", "hdri_indoor.hdr"),
    ("m13_metal_grate_rusty", "hdri_outdoor.hdr"),
    ("m15_metal_plate", "hdri_outdoor.hdr"),
)


def load_gt_material(repo_root: Path, material_id: str) -> dict[str, np.ndarray]:
    manifest = json.loads((repo_root / "assets" / "manifest.json").read_text(encoding="utf-8"))
    for rec in manifest["materials"]:
        if rec["material_id"] == material_id:
            with np.load(repo_root / rec["canonical_npz"]) as d:
                return {k: d[k].astype(np.float32) for k in ("albedo_lin", "normal_xy", "roughness", "metallic")}
    raise KeyError(f"Unknown material_id: {material_id}")


def decode_method_textures(
    repo_root: Path,
    model_name: str,
    material_id: str,
    target_bpp: float = 6.0,
    loss_suffix: str = "mse",
    device: str = "cuda",
) -> dict[str, np.ndarray]:
    """Load or decode the exact 7-channel 1024x1024 texture dict for GT, BCn-Mip, ASTC-Var, or neural .facet."""
    if model_name == "GT":
        return load_gt_material(repo_root, material_id)
    if model_name == "BCn-Mip":
        res = {1.5: 256, 6.0: 512, 24.0: 1024}[round(target_bpp, 2)]
        npz_path = repo_root / "artifacts" / "baselines" / "bcn" / material_id / f"{res}" / "reconstructed_1024.npz"
        with np.load(npz_path) as d:
            return {k: d[k].astype(np.float32) for k in ("albedo_lin", "normal_xy", "roughness", "metallic")}
    if model_name == "ASTC-Var":
        blk = {2.67: "12x12", 6.0: "8x8", 10.67: "6x6", 24.0: "4x4"}[round(target_bpp, 2)]
        npz_path = repo_root / "artifacts" / "baselines" / "astc" / material_id / blk / "reconstructed_1024.npz"
        with np.load(npz_path) as d:
            return {k: d[k].astype(np.float32) for k in ("albedo_lin", "normal_xy", "roughness", "metallic")}

    prefix = MODEL_TO_FACET_PREFIX[model_name]
    bpp_code = f"{int(round(target_bpp * 100)):04d}bpp"
    facet_path = repo_root / "artifacts" / "models" / f"{prefix}_{material_id}_{bpp_code}_{loss_suffix}.facet"
    dev = device if (device == "cuda" and torch.cuda.is_available()) else "cpu"
    _, model = load_facet(facet_path, device=dev)
    return model.render_full_texture()


@torch.no_grad()
def render_analytic_view(
    tex: dict[str, np.ndarray],
    view: AnalyticView,
    device: str = "cuda",
) -> np.ndarray:
    """Render a single 1024x1024 DR-03 analytic view in strict FP32 GGX + Reinhard + sRGB [0,1]."""
    dev = torch.device(device if (device == "cuda" and torch.cuda.is_available()) else "cpu")
    alb = torch.from_numpy(tex["albedo_lin"]).to(dev, dtype=torch.float32)
    nxy = torch.from_numpy(tex["normal_xy"]).to(dev, dtype=torch.float32)
    rgh = torch.from_numpy(tex["roughness"]).to(dev, dtype=torch.float32)
    met = torch.from_numpy(tex["metallic"]).to(dev, dtype=torch.float32)
    v_dir = torch.tensor(view.view_dir, device=dev, dtype=torch.float32)
    l_dir = torch.tensor(view.light_dir, device=dev, dtype=torch.float32)
    irr = torch.tensor(view.irradiance, device=dev, dtype=torch.float32)
    out = shade_cook_torrance_ggx(alb, nxy, rgh, met, v_dir, l_dir, irr)
    return out.rgb_srgb.detach().cpu().numpy().astype(np.float32)


def compute_flip_map(ref_srgb: np.ndarray, pred_srgb: np.ndarray) -> tuple[np.ndarray, float]:
    """Compute pixel-wise scalar NVIDIA LDR-FLIP (67 PPD) map in [0, 1] and scalar mean."""
    err_map, mean_val, _ = flip.evaluate(
        np.clip(ref_srgb, 0.0, 1.0).astype(np.float32),
        np.clip(pred_srgb, 0.0, 1.0).astype(np.float32),
        "LDR",
        inputsRGB=True,
        applyMagma=False,
    )
    arr = np.squeeze(np.asarray(err_map, dtype=np.float32))
    if arr.ndim == 3:
        arr = arr[..., 0]
    return arr, float(mean_val)


def compute_normal_angle_map_deg(gt_nxy: np.ndarray, pred_nxy: np.ndarray) -> np.ndarray:
    """Compute per-texel OpenGL tangent normal angular error in degrees."""
    n_gt = reconstruct_normal_xyz_np(gt_nxy)
    n_pr = reconstruct_normal_xyz_np(pred_nxy)
    dots = np.clip(np.sum(n_gt * n_pr, axis=-1), -1.0, 1.0)
    return np.degrees(np.arccos(dots)).astype(np.float32)


def _load_hdri_equirect(hdri_path: Path) -> np.ndarray:
    """Zero-dependency pure-NumPy Radiance RGBE (.hdr) decoder (supports new & legacy RLE)."""
    raw = hdri_path.read_bytes()
    pos = 0
    # Parse ASCII header until empty line
    while pos < len(raw):
        nl = raw.find(b"\n", pos)
        if nl == -1:
            raise ValueError(f"Malformed HDR header in {hdri_path}")
        line = raw[pos:nl].strip()
        pos = nl + 1
        if line == b"":
            break
    # Parse resolution string: e.g. "-Y 512 +X 1024"
    nl = raw.find(b"\n", pos)
    res_line = raw[pos:nl].decode("ascii", errors="ignore").strip()
    pos = nl + 1
    m = re.match(r"([+-][XY])\s+(\d+)\s+([+-][XY])\s+(\d+)", res_line)
    if not m:
        raise ValueError(f"Unsupported HDR resolution line: {res_line!r}")
    height = int(m.group(2))
    width = int(m.group(4))
    data = memoryview(raw)[pos:]
    idx = 0
    rgbe = np.empty((height, width, 4), dtype=np.uint8)

    for y in range(height):
        if width < 8 or width > 0x7FFF or data[idx] != 2 or data[idx + 1] != 2 or (data[idx + 2] & 0x80):
            # Uncompressed scanline
            n_bytes = width * 4
            rgbe[y] = np.frombuffer(data[idx : idx + n_bytes], dtype=np.uint8).reshape(width, 4)
            idx += n_bytes
        else:
            # New Radiance RLE per-channel
            scan_w = (int(data[idx + 2]) << 8) | int(data[idx + 3])
            if scan_w != width:
                raise ValueError(f"HDR scanline width mismatch: {scan_w} != {width}")
            idx += 4
            for ch in range(4):
                x = 0
                while x < width:
                    code = int(data[idx])
                    idx += 1
                    if code > 128:
                        cnt = code - 128
                        val = int(data[idx])
                        idx += 1
                        rgbe[y, x : x + cnt, ch] = val
                        x += cnt
                    else:
                        cnt = code
                        rgbe[y, x : x + cnt, ch] = np.frombuffer(data[idx : idx + cnt], dtype=np.uint8)
                        idx += cnt
                        x += cnt

    rgb = rgbe[..., :3].astype(np.float32)
    exp = rgbe[..., 3:4].astype(np.int32)
    scale = np.where(exp > 0, np.ldexp(1.0, exp - 136).astype(np.float32), 0.0)
    hdr = (rgb + 0.5) * scale
    hdr = np.nan_to_num(hdr, nan=0.0, posinf=20.0, neginf=0.0)
    return np.clip(hdr, 0.0, 40.0).astype(np.float32)


@torch.no_grad()
def render_hdri_sphere(
    tex: dict[str, np.ndarray],
    hdri_path: Path,
    res: int = 512,
    num_lights: int = 96,
    uv_tile: float = 2.0,
    exposure: float = 1.15,
    device: str = "cuda",
) -> np.ndarray:
    """FR-18 pure-PyTorch FP32 GGX curved sphere showcase under CC0 equirectangular HDRI (DR-04 isolated)."""
    dev = torch.device(device if (device == "cuda" and torch.cuda.is_available()) else "cpu")
    hdr_np = _load_hdri_equirect(hdri_path)
    H_env, W_env, _ = hdr_np.shape

    # Sample Fibonacci sphere directions and extract directional HDRI radiance weights
    idx = np.arange(num_lights, dtype=np.float32) + 0.5
    golden = (1.0 + math.sqrt(5.0)) / 2.0
    z_l = 1.0 - 2.0 * idx / float(num_lights)
    r_l = np.sqrt(np.maximum(0.0, 1.0 - z_l * z_l))
    phi_l = 2.0 * math.pi * idx / golden
    # World frame: X right, Y up, Z towards camera
    lx = r_l * np.cos(phi_l)
    ly = z_l
    lz = r_l * np.sin(phi_l)
    light_dirs_np = np.stack([lx, ly, lz], axis=-1)  # (L, 3)

    # Map directions to equirectangular (u, v)
    u_env = (np.arctan2(lx, lz) / (2.0 * math.pi) + 0.5) % 1.0
    v_env = np.arccos(np.clip(ly, -1.0, 1.0)) / math.pi
    px_env = np.clip((u_env * (W_env - 1)).astype(np.int32), 0, W_env - 1)
    py_env = np.clip((v_env * (H_env - 1)).astype(np.int32), 0, H_env - 1)
    # Solid angle per Fibonacci sample = 4*pi / num_lights, scaled for pleasing showcase exposure
    d_omega = (4.0 * math.pi / float(num_lights)) * exposure
    light_irrad_np = hdr_np[py_env, px_env] * d_omega

    # Build orthographic camera rays hitting unit sphere (radius 0.90) with clean soft background
    lin = torch.linspace(-1.0, 1.0, res, device=dev, dtype=torch.float32)
    yy, xx = torch.meshgrid(-lin, lin, indexing="ij")  # Y up, X right
    r2 = xx * xx + yy * yy
    rad = 0.92
    inside = r2 <= (rad * rad)
    nx_g = torch.where(inside, xx / rad, torch.zeros_like(xx))
    ny_g = torch.where(inside, yy / rad, torch.zeros_like(yy))
    nz_g = torch.where(inside, torch.sqrt(torch.clamp(1.0 - nx_g * nx_g - ny_g * ny_g, min=1e-6)), torch.ones_like(xx))

    # Spherical UV parametrization with gentle tile repetition
    u_sph = (torch.atan2(nx_g, nz_g) / (2.0 * math.pi) + 0.5) * uv_tile
    v_sph = (torch.acos(torch.clamp(ny_g, -1.0, 1.0)) / math.pi) * uv_tile
    u_wrap = torch.remainder(u_sph, 1.0) * 2.0 - 1.0
    v_wrap = torch.remainder(v_sph, 1.0) * 2.0 - 1.0
    grid = torch.stack([u_wrap, v_wrap], dim=-1).unsqueeze(0)  # (1, res, res, 2)

    def sample_tex(arr: np.ndarray) -> torch.Tensor:
        t = torch.from_numpy(arr).to(dev, dtype=torch.float32).permute(2, 0, 1).unsqueeze(0)
        s = F.grid_sample(t, grid, mode="bilinear", padding_mode="border", align_corners=False)
        return s.squeeze(0).permute(1, 2, 0)  # (res, res, C)

    alb = torch.clamp(sample_tex(tex["albedo_lin"]), 0.0, 1.0)
    nxy_t = sample_tex(tex["normal_xy"])
    rgh = torch.clamp(sample_tex(tex["roughness"]), 0.0, 1.0)
    met = torch.clamp(sample_tex(tex["metallic"]), 0.0, 1.0)

    # Geometric TBN frame on sphere (OpenGL +Y tangent space -> World space)
    N_geo = F.normalize(torch.stack([nx_g, ny_g, nz_g], dim=-1), dim=-1)
    # Tangent along increasing u (azimuthal): (-sin(phi), 0, cos(phi)) -> normalize(cross(up, N))
    up = torch.tensor([0.0, 1.0, 0.0], device=dev, dtype=torch.float32).view(1, 1, 3)
    T = F.normalize(torch.cross(up.expand_as(N_geo), N_geo, dim=-1) + 1e-6, dim=-1)
    B = F.normalize(torch.cross(N_geo, T, dim=-1), dim=-1)

    nxy_sq = torch.sum(nxy_t * nxy_t, dim=-1, keepdim=True)
    nxy_t = nxy_t * torch.rsqrt(torch.clamp(nxy_sq, min=1.0))
    nz_t = torch.sqrt(torch.clamp(1.0 - torch.sum(nxy_t * nxy_t, dim=-1, keepdim=True), min=1e-6))
    N_world = F.normalize(
        T * nxy_t[..., 0:1] + B * nxy_t[..., 1:2] + N_geo * nz_t,
        dim=-1,
    )

    # View vector along +Z in world space
    V = torch.tensor([0.0, 0.0, 1.0], device=dev, dtype=torch.float32).view(1, 1, 3).expand_as(N_world)
    ndotv = torch.clamp(torch.sum(N_world * V, dim=-1, keepdim=True), min=1e-4, max=1.0)

    alpha = torch.clamp(rgh * rgh, min=0.04 * 0.04)
    alpha2 = alpha * alpha
    f0 = 0.04 * (1.0 - met) + alb * met
    kd_base = (1.0 - met) * alb / math.pi

    radiance = torch.zeros((res, res, 3), device=dev, dtype=torch.float32)
    light_dirs = torch.from_numpy(light_dirs_np).to(dev, dtype=torch.float32)
    light_irrad = torch.from_numpy(light_irrad_np).to(dev, dtype=torch.float32)

    for i in range(num_lights):
        L = light_dirs[i].view(1, 1, 3)
        E = light_irrad[i].view(1, 1, 3)
        ndotl = torch.clamp(torch.sum(N_world * L, dim=-1, keepdim=True), min=0.0, max=1.0)
        H = F.normalize(V + L, dim=-1)
        ndoth = torch.clamp(torch.sum(N_world * H, dim=-1, keepdim=True), min=0.0, max=1.0)
        vdoth = torch.clamp(torch.sum(V * H, dim=-1, keepdim=True), min=0.0, max=1.0)

        denom_d = (ndoth * ndoth) * (alpha2 - 1.0) + 1.0
        D = alpha2 / (math.pi * denom_d * denom_d + 1e-12)

        ndotl_safe = torch.clamp(ndotl, min=1e-4)
        vis_v = ndotl_safe * torch.sqrt(ndotv * ndotv * (1.0 - alpha2) + alpha2)
        vis_l = ndotv * torch.sqrt(ndotl_safe * ndotl_safe * (1.0 - alpha2) + alpha2)
        V_smith = 0.5 / (vis_v + vis_l + 1e-8)

        om = torch.clamp(1.0 - vdoth, min=0.0, max=1.0)
        F_term = f0 + (1.0 - f0) * (om ** 5)

        spec = (D * V_smith) * F_term
        diff = (1.0 - F_term) * kd_base
        radiance = radiance + (diff + spec) * E * ndotl

    # Subtle ambient fill & Reinhard tonemapping + sRGB
    rgb_srgb = linear_to_srgb_torch(reinhard_tonemap(radiance))

    # Anti-aliased soft studio white background outside sphere
    edge_dist = (rad - torch.sqrt(torch.clamp(r2, min=1e-8))) * (res * 0.5)
    alpha_mask = torch.clamp(edge_dist + 0.5, 0.0, 1.0).unsqueeze(-1)
    bg = torch.full_like(rgb_srgb, 0.97)
    comp = rgb_srgb * alpha_mask + bg * (1.0 - alpha_mask)
    return comp.detach().cpu().numpy().astype(np.float32)


def render_all_showcase_spheres(repo_root: Path, res: int = 512, force: bool = False) -> dict[str, Path]:
    """Render and cache FR-18 HDRI showcase spheres under artifacts/renders/showcase/."""
    out_dir = repo_root / "artifacts" / "renders" / "showcase"
    out_dir.mkdir(parents=True, exist_ok=True)
    paths: dict[str, Path] = {}

    for mat_id, hdri_name in SHOWCASE_SPHERE_MATERIALS:
        out_path = out_dir / f"sphere_{mat_id}.png"
        paths[mat_id] = out_path
        if out_path.exists() and not force:
            continue
        tex = load_gt_material(repo_root, mat_id)
        hdri_path = repo_root / "assets" / "hdri" / hdri_name
        img = render_hdri_sphere(tex, hdri_path, res=res)
        u8 = np.clip(np.round(img * 255.0), 0, 255).astype(np.uint8)
        Image.fromarray(u8, mode="RGB").save(out_path)
    return paths


def pick_best_crop_box(
    ref_srgb: np.ndarray,
    err_map: np.ndarray,
    crop_size: int = 256,
    stride: int = 32,
) -> tuple[int, int, int, int]:
    """Deterministically locate a high-contrast, high-error 256x256 crop window (y0, x0, h, w)."""
    H, W = err_map.shape
    best_score = -1.0
    best_yx = (H // 2 - crop_size // 2, W // 2 - crop_size // 2)
    lum = 0.2126 * ref_srgb[..., 0] + 0.7152 * ref_srgb[..., 1] + 0.0722 * ref_srgb[..., 2]
    for y in range(64, H - crop_size - 64 + 1, stride):
        for x in range(64, W - crop_size - 64 + 1, stride):
            e_mean = float(np.mean(err_map[y : y + crop_size, x : x + crop_size]))
            c_std = float(np.std(lum[y : y + crop_size, x : x + crop_size]))
            score = e_mean * (0.5 + c_std)
            if score > best_score:
                best_score = score
                best_yx = (y, x)
    return (best_yx[0], best_yx[1], crop_size, crop_size)
