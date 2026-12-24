"""Abstract base class and STE quantization primitives for FACET neural models (LLD v1.1)."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn

from py_facet.models.budget import CANONICAL_RES, ModelBudgetSpec


@dataclass
class FacetPayload:
    """In-memory serialized payload sections ready for 64B-header .facet packaging."""

    model_type: int
    flags: int
    num_levels: int
    channels_per_lv: int
    mlp_in_dim: int
    mlp_hidden_dim: int
    mlp_num_hidden: int
    mlp_out_dim: int
    extra_u32_0: int
    extra_u32_1: int
    level_res: tuple[int, ...]
    unorm_scale: np.ndarray | None  # float32 [num_levels * channels_per_lv] or None
    unorm_bias: np.ndarray | None   # float32 [num_levels * channels_per_lv] or None
    grid_bytes: bytes
    decoder_bytes: bytes


def ste_fp16(x: torch.Tensor) -> torch.Tensor:
    """Straight-through estimator for IEEE 754 FP16 quantization."""
    x_q = x.to(torch.float16).to(x.dtype)
    return x + (x_q - x).detach()


def ste_clamp(x: torch.Tensor, lo: float, hi: float) -> torch.Tensor:
    """Straight-through clamp: exact bounded value forward, identity gradient backward."""
    return x + (torch.clamp(x, lo, hi) - x).detach()


def quantize_channel_tensor_unorm(
    x: torch.Tensor,
    channel_dim: int = 1,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Asymmetric per-channel UINT8 UNORM quantization with STE (LLD v1.1 Sec. 3.1).

    Defines unorm_bias = x_min, unorm_scale = max(x_max - x_min, 1e-8) in FP32 so that
    both Vulkan VkImage (R8G8B8A8_UNORM) and SSBO uint8/255.0 share the exact formula:
        x_q = (q / 255.0) * unorm_scale + unorm_bias.

    Returns:
        (x_ste, q_uint8, unorm_scale_1d, unorm_bias_1d)
    """
    x_f32 = x.to(torch.float32)
    reduce_dims = tuple(d for d in range(x_f32.ndim) if d != channel_dim)
    x_min = x_f32.amin(dim=reduce_dims, keepdim=True)
    x_max = x_f32.amax(dim=reduce_dims, keepdim=True)
    scale = torch.clamp(x_max - x_min, min=1e-8)

    q_float = torch.round(torch.clamp((x_f32 - x_min) / scale * 255.0, 0.0, 255.0))
    u = q_float / 255.0
    x_q = u * scale + x_min

    x_ste = x + (x_q.to(x.dtype) - x).detach()
    q_u8 = q_float.to(torch.uint8)
    return x_ste, q_u8, scale.reshape(-1), x_min.reshape(-1)


def unpack_raw_channels_clamped(raw7: torch.Tensor) -> dict[str, torch.Tensor]:
    """Apply unified LLD v1.1 post-decode clamping on raw 7-channel linear physical outputs."""
    y = raw7.to(torch.float32)
    return {
        "albedo_lin": torch.clamp(y[..., 0:3], 0.0, 1.0),
        "normal_xy": torch.clamp(y[..., 3:5], -1.0, 1.0),
        "roughness": torch.clamp(y[..., 5:6], 0.0, 1.0),
        "metallic": torch.clamp(y[..., 6:7], 0.0, 1.0),
    }


def make_texel_center_uv_grid(height: int = CANONICAL_RES, width: int = CANONICAL_RES, device: torch.device | str = "cpu") -> torch.Tensor:
    """Return canonical texel-center UV coordinates of shape (H, W, 2) in FP32."""
    xs = (torch.arange(width, device=device, dtype=torch.float32) + 0.5) / float(width)
    ys = (torch.arange(height, device=device, dtype=torch.float32) + 0.5) / float(height)
    gy, gx = torch.meshgrid(ys, xs, indexing="ij")
    return torch.stack([gx, gy], dim=-1)


class FacetNeuralMaterial(nn.Module, ABC):
    """Unified base class for all 5 P0 + 1 P1 FACET neural material representations."""

    def __init__(self, spec: ModelBudgetSpec) -> None:
        super().__init__()
        self.spec = spec
        self._ste_enabled: bool = False
        self._loaded_from_facet: bool = False

    @property
    def ste_enabled(self) -> bool:
        return self._ste_enabled

    def enable_ste(self, flag: bool = True) -> None:
        self._ste_enabled = bool(flag)

    def theoretical_cost(self) -> tuple[float, float]:
        return (self.spec.macs_per_texel, self.spec.bytes_per_texel)

    @abstractmethod
    def forward(self, uv: torch.Tensor) -> torch.Tensor:
        """Predict raw unconstrained 7-channel linear physical values [a_r,a_g,a_b,n_x,n_y,r,m]."""

    def decode_clamped(self, uv: torch.Tensor) -> dict[str, torch.Tensor]:
        return unpack_raw_channels_clamped(self.forward(uv))

    @torch.no_grad()
    def render_full_texture(
        self,
        height: int = CANONICAL_RES,
        width: int = CANONICAL_RES,
        chunk_size: int = 131072,
    ) -> dict[str, np.ndarray]:
        """Evaluate full-resolution (H, W) PBR maps in bounded GPU memory."""
        was_training = self.training
        self.eval()
        device = next(self.parameters()).device
        uv_flat = make_texel_center_uv_grid(height, width, device=device).reshape(-1, 2)
        n_total = uv_flat.shape[0]
        chunks: list[torch.Tensor] = []
        for start in range(0, n_total, chunk_size):
            end = min(start + chunk_size, n_total)
            raw = self.forward(uv_flat[start:end]).to(torch.float32)
            chunks.append(raw)
        pred_all = torch.cat(chunks, dim=0).reshape(height, width, 7)
        clamped = unpack_raw_channels_clamped(pred_all)
        out = {k: v.cpu().numpy().astype(np.float32) for k, v in clamped.items()}
        if was_training:
            self.train()
        return out

    @abstractmethod
    def export_payload(self) -> FacetPayload:
        """Serialize quantized binary sections conforming strictly to LLD v1.1 IR-01."""

    @abstractmethod
    def load_payload(self, payload: FacetPayload) -> None:
        """Load deserialized .facet binary sections with zero forward reconstruction error."""
