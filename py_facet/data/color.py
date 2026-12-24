"""Exact FP32 color space, OpenGL +Y tangent normal, and Lanczos-3 resampling utilities.

Strictly implements FACET-SRS-1.1 DR-02 and DR-05 requirements:
- Exact IEC 61966-2-1 sRGB <-> Linear RGB conversions in float32.
- OpenGL (+X right, +Y up, +Z out) tangent-space normal unpacking, DirectX -Y auto-flip,
  and strict z-reconstruction + unit-length normalization.
- Linear-space Lanczos-3 downsampling with mandatory normal re-normalization.
"""

from __future__ import annotations

import numpy as np
from PIL import Image


def srgb_to_linear_np(srgb: np.ndarray) -> np.ndarray:
    """Convert sRGB in [0, 1] to linear RGB in float32 using exact IEC 61966-2-1 EOTF."""
    x = np.clip(np.asarray(srgb, dtype=np.float32), 0.0, 1.0)
    return np.where(x <= 0.04045, x / 12.92, np.power((x + 0.055) / 1.055, 2.4)).astype(np.float32)


def linear_to_srgb_np(linear: np.ndarray) -> np.ndarray:
    """Convert linear RGB in [0, 1] to sRGB in float32 using exact IEC 61966-2-1 OETF."""
    x = np.clip(np.asarray(linear, dtype=np.float32), 0.0, 1.0)
    return np.where(x <= 0.0031308, 12.92 * x, 1.055 * np.power(np.maximum(x, 1e-12), 1.0 / 2.4) - 0.055).astype(
        np.float32
    )


def unpack_tangent_normal_rgb(
    normal_rgb_01: np.ndarray,
    source_convention: str = "opengl",
) -> tuple[np.ndarray, np.ndarray]:
    """Decode [0, 1] RGB tangent-space normal map to OpenGL +Y unit vectors.

    Args:
        normal_rgb_01: Float array of shape (..., 3) in [0, 1].
        source_convention: Either "opengl" (+Y up) or "directx" (-Y down).

    Returns:
        (normal_xy, normal_xyz): float32 arrays of shapes (..., 2) and (..., 3),
        strictly unit-normalized in OpenGL (+X right, +Y up, +Z out) space.
    """
    conv = source_convention.lower().strip()
    if conv not in ("opengl", "directx"):
        raise ValueError(f"Unsupported normal convention: {source_convention!r}")

    n = np.asarray(normal_rgb_01, dtype=np.float32) * 2.0 - 1.0
    if conv == "directx":
        n = n.copy()
        n[..., 1] = -n[..., 1]

    # Clamp z positive to guarantee outward hemisphere, then normalize
    n[..., 2] = np.maximum(n[..., 2], 1e-4)
    norm = np.linalg.norm(n, axis=-1, keepdims=True)
    n = n / np.maximum(norm, 1e-8)

    # Reconstruct z from xy to guarantee exact 2-channel consistency per DR-02
    n_xy = np.clip(n[..., :2], -0.9995, 0.9995)
    xy_sq = np.sum(n_xy * n_xy, axis=-1, keepdims=True)
    # Scale down xy if numerical drift exceeds unit disk
    over = xy_sq > (1.0 - 1e-6)
    if np.any(over):
        scale = np.sqrt((1.0 - 1e-6) / np.maximum(xy_sq, 1e-8))
        n_xy = np.where(over, n_xy * scale, n_xy)
        xy_sq = np.sum(n_xy * n_xy, axis=-1, keepdims=True)

    n_z = np.sqrt(np.maximum(0.0, 1.0 - xy_sq))
    n_xyz = np.concatenate([n_xy, n_z], axis=-1).astype(np.float32)
    n_xyz /= np.maximum(np.linalg.norm(n_xyz, axis=-1, keepdims=True), 1e-8)
    return n_xyz[..., :2].astype(np.float32), n_xyz.astype(np.float32)


def reconstruct_normal_xyz_np(normal_xy: np.ndarray) -> np.ndarray:
    """Reconstruct unit OpenGL +Y normal_xyz from 2-channel normal_xy in [-1, 1]."""
    xy = np.asarray(normal_xy, dtype=np.float32)
    xy_sq = np.sum(xy * xy, axis=-1, keepdims=True)
    over = xy_sq > 1.0
    if np.any(over):
        xy = np.where(over, xy / np.sqrt(np.maximum(xy_sq, 1e-8)), xy)
        xy_sq = np.sum(xy * xy, axis=-1, keepdims=True)
    z = np.sqrt(np.maximum(0.0, 1.0 - xy_sq))
    xyz = np.concatenate([xy, z], axis=-1)
    xyz /= np.maximum(np.linalg.norm(xyz, axis=-1, keepdims=True), 1e-8)
    return xyz.astype(np.float32)


def pack_normal_xyz_to_uint8(normal_xyz: np.ndarray) -> np.ndarray:
    """Pack unit normal_xyz in [-1, 1] to uint8 [0, 255] RGB image."""
    packed = np.clip(normal_xyz * 0.5 + 0.5, 0.0, 1.0)
    return np.rint(packed * 255.0).astype(np.uint8)


def resize_float_lanczos3(arr: np.ndarray, target_size: tuple[int, int]) -> np.ndarray:
    """Resize a (H, W) or (H, W, C) float32 array using high-precision Lanczos-3 filtering.

    PIL's Image.Resampling.LANCZOS on 'F' mode performs exact 3-lobed Lanczos filtering
    directly in float32 without 8-bit quantization artifacts.
    """
    target_w, target_h = target_size
    arr = np.asarray(arr, dtype=np.float32)
    if arr.ndim == 2:
        if arr.shape == (target_h, target_w):
            return arr.copy()
        img = Image.fromarray(arr, mode="F")
        resized = img.resize((target_w, target_h), resample=Image.Resampling.LANCZOS)
        return np.asarray(resized, dtype=np.float32)

    if arr.ndim == 3:
        if arr.shape[0] == target_h and arr.shape[1] == target_w:
            return arr.copy()
        channels = []
        for c in range(arr.shape[2]):
            img = Image.fromarray(arr[..., c], mode="F")
            resized = img.resize((target_w, target_h), resample=Image.Resampling.LANCZOS)
            channels.append(np.asarray(resized, dtype=np.float32))
        return np.stack(channels, axis=-1).astype(np.float32)

    raise ValueError(f"Expected 2D or 3D array, got shape {arr.shape}")


def downsample_pbr_lanczos3(
    albedo_lin: np.ndarray,
    normal_xy: np.ndarray,
    roughness: np.ndarray,
    metallic: np.ndarray,
    target_res: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Downsample canonical 7-channel PBR material in linear space per DR-05.

    - Albedo: filtered in linear FP32, clamped to [0, 1].
    - Normal: reconstructed to XYZ, filtered in linear FP32, then strictly re-normalized.
    - Roughness / Metallic: filtered in linear FP32, clamped to [0, 1].
    """
    size = (target_res, target_res)
    albedo_ds = np.clip(resize_float_lanczos3(albedo_lin, size), 0.0, 1.0)

    normal_xyz = reconstruct_normal_xyz_np(normal_xy)
    normal_xyz_ds = resize_float_lanczos3(normal_xyz, size)
    normal_xyz_ds[..., 2] = np.maximum(normal_xyz_ds[..., 2], 1e-4)
    normal_xyz_ds /= np.maximum(np.linalg.norm(normal_xyz_ds, axis=-1, keepdims=True), 1e-8)
    normal_xy_ds = normal_xyz_ds[..., :2].astype(np.float32)

    rough_ds = np.clip(resize_float_lanczos3(roughness, size), 0.0, 1.0)
    metal_ds = np.clip(resize_float_lanczos3(metallic, size), 0.0, 1.0)
    return albedo_ds, normal_xy_ds, rough_ds, metal_ds
