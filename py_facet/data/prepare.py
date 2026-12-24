"""Download, canonicalize, and validate the 16 CC0 1K PBR materials and 2 showcase HDRIs.

Implements FACET-SRS-1.1 DR-01, DR-02, DR-04, and IR-04:
- Downloads 1K maps from Poly Haven CC0 API with deterministic caching under assets/raw/.
- Normalizes to 1024x1024 canonical 7-channel float32 (Linear Albedo, OpenGL +Y Normal XY,
  Roughness, Metallic) under assets/materials/<material_id>/canonical.npz.
- Enforces DR-02 DirectX -Y -> OpenGL +Y auto-flip for directx-convention sources.
- Writes assets/manifest.json with source URLs, conventions, stats, and SHA256 hashes.
- Renders a 4x4 top-lit normal-sphere QA grid at artifacts/qa/normal_spheres_grid.png.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import requests
from PIL import Image, ImageDraw
from tqdm import tqdm

from py_facet.data.catalog import MATERIAL_CATALOG, SHOWCASE_HDRIS, MaterialSpec
from py_facet.data.color import (
    linear_to_srgb_np,
    pack_normal_xyz_to_uint8,
    reconstruct_normal_xyz_np,
    resize_float_lanczos3,
    srgb_to_linear_np,
    unpack_tangent_normal_rgb,
)

POLYHAVEN_FILES_API = "https://api.polyhaven.com/files/{asset_id}"
REQUEST_HEADERS = {"User-Agent": "FACET-Benchmark/0.1 (+https://github.com/V-Reason/FACET)"}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download_file(url: str, dst: Path) -> Path:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() and dst.stat().st_size > 0:
        return dst
    resp = requests.get(url, headers=REQUEST_HEADERS, stream=True, timeout=60)
    resp.raise_for_status()
    tmp = dst.with_suffix(dst.suffix + ".part")
    with tmp.open("wb") as f:
        for chunk in resp.iter_content(chunk_size=1 << 16):
            if chunk:
                f.write(chunk)
    tmp.replace(dst)
    return dst


def pick_polyhaven_map_url(files_json: dict[str, Any], map_key: str, res: str = "1k") -> tuple[str, str] | None:
    """Return (url, ext) preferring lossless PNG over JPG for a Poly Haven texture channel."""
    entry = files_json.get(map_key)
    if not isinstance(entry, dict):
        return None
    res_block = entry.get(res) or entry.get("2k")
    if not isinstance(res_block, dict):
        return None
    for ext in ("png", "jpg"):
        if ext in res_block and isinstance(res_block[ext], dict) and "url" in res_block[ext]:
            return res_block[ext]["url"], ext
    return None


def load_image_01(path: Path, mode: str) -> np.ndarray:
    """Load an 8-bit or 16-bit image into float32 [0, 1]."""
    with Image.open(path) as img:
        if mode == "L" and img.mode in ("I;16", "I;16B", "I;16L", "I"):
            arr = np.asarray(img, dtype=np.float32) / 65535.0
            return np.clip(arr, 0.0, 1.0)
        converted = img.convert(mode)
        arr = np.asarray(converted, dtype=np.float32) / 255.0
        return np.clip(arr, 0.0, 1.0)


def render_normal_sphere_tile(
    albedo_lin: np.ndarray,
    normal_xy: np.ndarray,
    roughness: np.ndarray,
    label: str,
    tile_size: int = 256,
) -> Image.Image:
    """Render a top-lit hemisphere with tangent-space normal perturbation for DR-02 QA inspection.

    Light comes strictly from the top (+Y, +Z) so any DirectX -Y inversion shows immediately
    as inverted ridge shading compared to OpenGL +Y materials.
    """
    yy, xx = np.mgrid[0:tile_size, 0:tile_size].astype(np.float32)
    u = (xx + 0.5) / tile_size
    v = (yy + 0.5) / tile_size
    sx = u * 2.0 - 1.0
    sy = 1.0 - v * 2.0  # +Y up in screen space
    r2 = sx * sx + sy * sy
    mask = r2 <= 0.90**2

    sz = np.sqrt(np.maximum(0.0, 0.90**2 - r2)) / 0.90
    nx_s = np.where(mask, sx / 0.90, 0.0)
    ny_s = np.where(mask, sy / 0.90, 0.0)
    nz_s = np.where(mask, sz, 1.0)
    N_geo = np.stack([nx_s, ny_s, nz_s], axis=-1)
    N_geo /= np.maximum(np.linalg.norm(N_geo, axis=-1, keepdims=True), 1e-8)

    # Tangent frame on sphere (T along +X, B along +Y)
    up = np.array([0.0, 1.0, 0.0], dtype=np.float32)
    T = np.cross(up, N_geo)
    t_norm = np.linalg.norm(T, axis=-1, keepdims=True)
    T = np.where(t_norm > 1e-4, T / np.maximum(t_norm, 1e-8), np.array([1.0, 0.0, 0.0], dtype=np.float32))
    B = np.cross(N_geo, T)
    B /= np.maximum(np.linalg.norm(B, axis=-1, keepdims=True), 1e-8)

    # Sample canonical texture at tile resolution
    alb_t = np.clip(resize_float_lanczos3(albedo_lin, (tile_size, tile_size)), 0.0, 1.0)
    nxyz_t = reconstruct_normal_xyz_np(resize_float_lanczos3(normal_xy, (tile_size, tile_size)))
    rough_t = np.clip(resize_float_lanczos3(roughness, (tile_size, tile_size)), 0.04, 1.0)

    # Perturb sphere normal using OpenGL +Y tangent frame: N = T*nx + B*ny + N_geo*nz
    N = (
        T * nxyz_t[..., 0:1]
        + B * nxyz_t[..., 1:2]
        + N_geo * nxyz_t[..., 2:3]
    )
    N /= np.maximum(np.linalg.norm(N, axis=-1, keepdims=True), 1e-8)

    # Top-front directional light (+Y up, +Z toward viewer)
    L = np.array([0.0, 0.72, 0.694], dtype=np.float32)
    V = np.array([0.0, 0.0, 1.0], dtype=np.float32)
    H = (L + V) / np.linalg.norm(L + V)

    ndotl = np.maximum(0.0, np.sum(N * L, axis=-1, keepdims=True))
    ndoth = np.maximum(0.0, np.sum(N * H, axis=-1, keepdims=True))
    alpha = np.maximum(rough_t * rough_t, 0.04**2)
    spec = np.power(ndoth, np.clip(2.0 / np.maximum(alpha, 1e-3), 2.0, 128.0)) * 0.25

    lit = alb_t * (0.08 + 1.15 * ndotl) + spec * ndotl
    lit = lit / (1.0 + lit)
    srgb = linear_to_srgb_np(lit)
    bg = np.full_like(srgb, 0.12)
    out = np.where(mask[..., None], srgb, bg)
    img = Image.fromarray(np.rint(np.clip(out, 0.0, 1.0) * 255.0).astype(np.uint8), mode="RGB")

    draw = ImageDraw.Draw(img)
    draw.rectangle([0, tile_size - 22, tile_size, tile_size], fill=(16, 16, 16))
    draw.text((6, tile_size - 18), label, fill=(235, 235, 235))
    return img


def prepare_material(spec: MaterialSpec, repo_root: Path, target_res: int = 1024) -> tuple[dict[str, Any], Image.Image]:
    raw_dir = repo_root / "assets" / "raw" / spec.material_id
    mat_dir = repo_root / "assets" / "materials" / spec.material_id
    mat_dir.mkdir(parents=True, exist_ok=True)

    meta_resp = requests.get(POLYHAVEN_FILES_API.format(asset_id=spec.polyhaven_id), headers=REQUEST_HEADERS, timeout=30)
    meta_resp.raise_for_status()
    files_json = meta_resp.json()

    # 1. Albedo (sRGB -> Linear FP32)
    diff_info = pick_polyhaven_map_url(files_json, "Diffuse", "1k")
    if diff_info is None:
        raise RuntimeError(f"Missing Diffuse map for {spec.polyhaven_id}")
    diff_url, diff_ext = diff_info
    diff_path = download_file(diff_url, raw_dir / f"diffuse.{diff_ext}")
    albedo_srgb = load_image_01(diff_path, "RGB")
    albedo_lin = srgb_to_linear_np(albedo_srgb)
    albedo_lin = np.clip(resize_float_lanczos3(albedo_lin, (target_res, target_res)), 0.0, 1.0)

    # 2. Tangent Normal (source_normal_convention -> OpenGL +Y unit normal_xy)
    normal_key = "nor_dx" if spec.source_normal_convention == "directx" else "nor_gl"
    norm_info = pick_polyhaven_map_url(files_json, normal_key, "1k")
    if norm_info is None:
        raise RuntimeError(f"Missing {normal_key} map for {spec.polyhaven_id}")
    norm_url, norm_ext = norm_info
    norm_path = download_file(norm_url, raw_dir / f"{normal_key}.{norm_ext}")
    norm_rgb_raw = load_image_01(norm_path, "RGB")
    norm_xy_raw, _ = unpack_tangent_normal_rgb(norm_rgb_raw, source_convention=spec.source_normal_convention)
    norm_xyz_rs = resize_float_lanczos3(reconstruct_normal_xyz_np(norm_xy_raw), (target_res, target_res))
    norm_xyz_rs[..., 2] = np.maximum(norm_xyz_rs[..., 2], 1e-4)
    norm_xyz_rs /= np.maximum(np.linalg.norm(norm_xyz_rs, axis=-1, keepdims=True), 1e-8)
    normal_xy = norm_xyz_rs[..., :2].astype(np.float32)

    # 3. Roughness (Linear FP32 [0, 1]), with optional documented affine calibration for DR-01 low-roughness metals
    rough_info = pick_polyhaven_map_url(files_json, "Rough", "1k")
    if rough_info is None:
        raise RuntimeError(f"Missing Rough map for {spec.polyhaven_id}")
    rough_url, rough_ext = rough_info
    rough_path = download_file(rough_url, raw_dir / f"rough.{rough_ext}")
    rough_2d = load_image_01(rough_path, "L")
    rough_rs = np.clip(resize_float_lanczos3(rough_2d, (target_res, target_res)), 0.0, 1.0)
    rough_calib: dict[str, Any] | None = None
    if spec.roughness_remap is not None:
        r_lo, r_hi = spec.roughness_remap
        p01, p99 = float(np.percentile(rough_rs, 1)), float(np.percentile(rough_rs, 99))
        span = max(p99 - p01, 1e-4)
        rough_rs = np.clip(r_lo + (rough_rs - p01) / span * (r_hi - r_lo), max(0.08, r_lo - 0.02), min(0.35, r_hi + 0.03))
        rough_calib = {"method": "affine_p01_p99", "src_p01_p99": [round(p01, 4), round(p99, 4)], "target_range": [r_lo, r_hi]}
    roughness = rough_rs[..., None].astype(np.float32)

    # 4. Metallic (Linear FP32 [0, 1]) governed strictly by spec.metallic_policy (FACET-SRS-1.1.2 DR-01, ADR-002)
    metal_url: str | None = None
    if spec.metallic_policy == "force_dielectric":
        metallic = np.zeros((target_res, target_res, 1), dtype=np.float32)
        metal_source = "physical_dielectric_0.00"
    elif spec.metallic_policy == "force_metal":
        metallic = np.ones((target_res, target_res, 1), dtype=np.float32)
        metal_source = "physical_bare_metal_1.00"
    elif spec.metallic_policy == "source_map":
        metal_info = pick_polyhaven_map_url(files_json, "Metal", "1k")
        if metal_info is None:
            raise RuntimeError(
                f"Material {spec.material_id} requires metallic_policy='source_map', "
                f"but Poly Haven asset {spec.polyhaven_id!r} has no Metal map."
            )
        metal_url, metal_ext = metal_info
        metal_path = download_file(metal_url, raw_dir / f"metal.{metal_ext}")
        metal_2d = load_image_01(metal_path, "L")
        metallic = np.clip(resize_float_lanczos3(metal_2d, (target_res, target_res)), 0.0, 1.0)[..., None]
        metal_source = "polyhaven_metal_map"
    else:
        raise ValueError(f"Unsupported metallic_policy for {spec.material_id}: {spec.metallic_policy!r}")

    # Strict DR-02 numerical validation
    for name, arr in (
        ("albedo_lin", albedo_lin),
        ("normal_xy", normal_xy),
        ("roughness", roughness),
        ("metallic", metallic),
    ):
        if arr.shape[:2] != (target_res, target_res):
            raise AssertionError(f"{spec.material_id}.{name} shape mismatch: {arr.shape}")
        if not np.all(np.isfinite(arr)):
            raise AssertionError(f"{spec.material_id}.{name} contains NaN/Inf")

    reconstructed = reconstruct_normal_xyz_np(normal_xy)
    norms = np.linalg.norm(reconstructed, axis=-1)
    max_norm_err = float(np.max(np.abs(norms - 1.0)))
    if max_norm_err > 1e-5:
        raise AssertionError(f"{spec.material_id} normal length deviation {max_norm_err:.2e} > 1e-5")

    # Save canonical 7-channel float32 bundle + clean reference PNGs
    npz_path = mat_dir / "canonical.npz"
    np.savez(
        npz_path,
        albedo_lin=albedo_lin.astype(np.float32),
        normal_xy=normal_xy.astype(np.float32),
        roughness=roughness.astype(np.float32),
        metallic=metallic.astype(np.float32),
    )

    albedo_srgb_u8 = np.rint(linear_to_srgb_np(albedo_lin) * 255.0).astype(np.uint8)
    Image.fromarray(albedo_srgb_u8, mode="RGB").save(mat_dir / "albedo_srgb.png")
    Image.fromarray(pack_normal_xyz_to_uint8(reconstructed), mode="RGB").save(mat_dir / "normal_gl.png")
    Image.fromarray(np.rint(roughness[..., 0] * 255.0).astype(np.uint8), mode="L").save(mat_dir / "roughness.png")
    Image.fromarray(np.rint(metallic[..., 0] * 255.0).astype(np.uint8), mode="L").save(mat_dir / "metallic.png")

    qa_tile = render_normal_sphere_tile(
        albedo_lin,
        normal_xy,
        roughness,
        label=f"{spec.material_id} ({spec.source_normal_convention}->GL)",
    )

    record = {
        "material_id": spec.material_id,
        "polyhaven_id": spec.polyhaven_id,
        "category": spec.category,
        "description": spec.description,
        "license": "CC0-1.0",
        "resolution": [target_res, target_res],
        "source_normal_convention": spec.source_normal_convention,
        "canonical_normal_convention": "opengl_plus_y",
        "metallic_policy": spec.metallic_policy,
        "metal_source": metal_source,
        "roughness_calibration": rough_calib,
        "source_urls": {
            "page": f"https://polyhaven.com/a/{spec.polyhaven_id}",
            "diffuse": diff_url,
            "normal": norm_url,
            "roughness": rough_url,
            "metallic": metal_url,
        },
        "canonical_npz": str(npz_path.relative_to(repo_root).as_posix()),
        "canonical_sha256": sha256_file(npz_path),
        "stats": {
            "albedo_lin_mean": [round(float(x), 4) for x in albedo_lin.mean(axis=(0, 1))],
            "roughness_mean": round(float(roughness.mean()), 4),
            "roughness_p10_p90": [
                round(float(np.percentile(roughness, 10)), 4),
                round(float(np.percentile(roughness, 90)), 4),
            ],
            "metallic_mean": round(float(metallic.mean()), 4),
            "metallic_std": round(float(metallic.std()), 4),
            "metallic_max": round(float(metallic.max()), 4),
            "normal_max_unit_err": max_norm_err,
        },
    }
    return record, qa_tile


def prepare_showcase_hdris(repo_root: Path) -> list[dict[str, Any]]:
    hdri_dir = repo_root / "assets" / "hdri"
    hdri_dir.mkdir(parents=True, exist_ok=True)
    records = []
    for hdri_id, ph_id, desc in SHOWCASE_HDRIS:
        resp = requests.get(POLYHAVEN_FILES_API.format(asset_id=ph_id), headers=REQUEST_HEADERS, timeout=30)
        resp.raise_for_status()
        files_json = resp.json()
        hdri_block = files_json.get("hdri", {}).get("1k", {})
        hdr_entry = hdri_block.get("hdr") or hdri_block.get("exr")
        if not hdr_entry:
            raise RuntimeError(f"Missing 1k HDRI for {ph_id}")
        ext = "hdr" if "hdr" in hdri_block else "exr"
        url = hdr_entry["url"]
        dst = download_file(url, hdri_dir / f"{hdri_id}.{ext}")
        records.append(
            {
                "hdri_id": hdri_id,
                "polyhaven_id": ph_id,
                "description": desc,
                "license": "CC0-1.0",
                "usage": "qualitative_showcase_only_DR04",
                "source_url": url,
                "path": str(dst.relative_to(repo_root).as_posix()),
                "sha256": sha256_file(dst),
            }
        )
    return records


def run_prepare_all(repo_root: Path) -> Path:
    records: list[dict[str, Any]] = []
    tiles: list[Image.Image] = []

    for spec in tqdm(MATERIAL_CATALOG, desc="Preparing 16 CC0 PBR materials"):
        rec, tile = prepare_material(spec, repo_root)
        records.append(rec)
        tiles.append(tile)

    # Assemble 4x4 normal-sphere QA grid for manual visual confirmation (DR-02)
    tile_sz = tiles[0].width
    grid = Image.new("RGB", (tile_sz * 4, tile_sz * 4), (16, 16, 16))
    for idx, tile in enumerate(tiles):
        r, c = divmod(idx, 4)
        grid.paste(tile, (c * tile_sz, r * tile_sz))
    qa_path = repo_root / "artifacts" / "qa" / "normal_spheres_grid.png"
    qa_path.parent.mkdir(parents=True, exist_ok=True)
    grid.save(qa_path)

    hdri_records = prepare_showcase_hdris(repo_root)

    manifest = {
        "schema_version": 1,
        "spec_version": "FACET-SRS-1.1.2",
        "uncompressed_bpp": 56.0,
        "canonical_normal_convention": "opengl_plus_y",
        "material_count": len(records),
        "categories": sorted({r["category"] for r in records}),
        "materials": records,
        "showcase_hdris": hdri_records,
        "qa_normal_spheres_grid": str(qa_path.relative_to(repo_root).as_posix()),
    }
    manifest_path = repo_root / "assets" / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest_path
