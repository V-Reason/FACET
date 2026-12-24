"""Grid-KAN representation: 2D UINT8 UNORM latent grid + 2-layer cubic B-spline KAN (model_type=4, P0, FR-03, LLD v1.1)."""

from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from py_facet.models.base import (
    FacetNeuralMaterial,
    FacetPayload,
    quantize_channel_tensor_unorm,
    ste_fp16,
)
from py_facet.models.budget import MODEL_TYPE_GRID_KAN, ModelBudgetSpec


def eval_uniform_cubic_bspline_basis(z: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Closed-form 5-segment uniform cubic B-spline basis on z in [-1, 1] strictly in FP32.

    Guarantees partition of unity B0(t) + B1(t) + B2(t) + B3(t) == 1.0 and safe index k in {0..4}.
    """
    z_f32 = z.to(torch.float32)
    s = torch.clamp((z_f32 + 1.0) * 2.5, 0.0, 4.99999)
    k = torch.floor(s).to(torch.long)  # {0, 1, 2, 3, 4}
    t = s - k.to(torch.float32)        # [0, 1)
    om = 1.0 - t
    t2 = t * t
    t3 = t2 * t
    b0 = (om * om * om) / 6.0
    b1 = (3.0 * t3 - 6.0 * t2 + 4.0) / 6.0
    b2 = (-3.0 * t3 + 3.0 * t2 + 3.0 * t + 1.0) / 6.0
    b3 = t3 / 6.0
    return k, b0, b1, b2, b3


class CubicBSplineKANLayer(nn.Module):
    """Single O(1) 1D uniform cubic B-spline KAN layer with tanh domain normalization & SiLU residual."""

    def __init__(self, in_dim: int, out_dim: int, num_knots: int = 8) -> None:
        super().__init__()
        assert num_knots == 8, "LLD v1.1 locks num_knots=8 (5 uniform segments)."
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.num_knots = num_knots

        scale_k = 0.1 / math.sqrt(float(in_dim))
        scale_b = 1.0 / math.sqrt(float(in_dim))
        self.knots = nn.Parameter(torch.randn(out_dim, in_dim, num_knots) * scale_k)
        self.w_base = nn.Parameter(torch.empty(out_dim, in_dim).uniform_(-scale_b, scale_b))
        self.bias = nn.Parameter(torch.zeros(out_dim))

    def forward(self, x: torch.Tensor, ste: bool = False) -> torch.Tensor:
        # Strictly evaluate tanh + cubic B-spline basis in FP32 to avoid FP16 4.99999 -> 5.0 rounding
        z = torch.tanh(x.to(torch.float32))  # [B, in_dim]
        k, b0, b1, b2, b3 = eval_uniform_cubic_bspline_basis(z)

        # Zero-error single-GEMM vectorization: scatter 4 basis terms into [B, in_dim, 8]
        basis = torch.zeros(z.shape[0], self.in_dim, self.num_knots, device=z.device, dtype=torch.float32)
        basis.scatter_add_(2, k.unsqueeze(-1), b0.unsqueeze(-1))
        basis.scatter_add_(2, (k + 1).unsqueeze(-1), b1.unsqueeze(-1))
        basis.scatter_add_(2, (k + 2).unsqueeze(-1), b2.unsqueeze(-1))
        basis.scatter_add_(2, (k + 3).unsqueeze(-1), b3.unsqueeze(-1))

        knots = self.knots.to(torch.float32)
        w_base = self.w_base.to(torch.float32)
        bias = self.bias.to(torch.float32)
        if ste:
            knots = ste_fp16(knots)
            w_base = ste_fp16(w_base)
            bias = ste_fp16(bias)

        spline_out = F.linear(
            basis.reshape(z.shape[0], self.in_dim * self.num_knots),
            knots.reshape(self.out_dim, self.in_dim * self.num_knots),
        )
        silu_out = F.linear(F.silu(z), w_base, bias)
        return spline_out + silu_out


class GridKAN(FacetNeuralMaterial):
    """GxGx12 UINT8 UNORM bilinear grid + 2-layer cubic B-spline KAN decoder (12 -> 12 -> 7)."""

    def __init__(self, spec: ModelBudgetSpec) -> None:
        super().__init__(spec)
        assert spec.model_type == MODEL_TYPE_GRID_KAN
        self.grid_res: int = int(spec.level_res[0])
        self.channels: int = int(spec.channels_per_lv)  # 12
        self.num_knots: int = int(spec.extra_u32_0)     # 8

        # Stored as [1, C, G, G] to match F.grid_sample directly
        self.grid = nn.Parameter(torch.empty(1, self.channels, self.grid_res, self.grid_res).uniform_(-0.5, 0.5))
        self.kan1 = CubicBSplineKANLayer(self.channels, spec.mlp_hidden_dim, self.num_knots)
        self.kan2 = CubicBSplineKANLayer(spec.mlp_hidden_dim, spec.mlp_out_dim, self.num_knots)

    def forward(self, uv: torch.Tensor) -> torch.Tensor:
        g = self.grid.to(torch.float32)
        if self._ste_enabled and not self._loaded_from_facet:
            g, _, _, _ = quantize_channel_tensor_unorm(g, channel_dim=1)

        # align_corners=False maps u=(i+0.5)/G -> exact Vulkan texel centers
        grid_coords = (uv.to(torch.float32) * 2.0 - 1.0).view(1, 1, -1, 2)
        feat = F.grid_sample(g, grid_coords, mode="bilinear", padding_mode="border", align_corners=False)
        feat = feat.squeeze(0).squeeze(1).transpose(0, 1).contiguous()  # [B, 12]

        use_ste = self._ste_enabled and not self._loaded_from_facet
        h = self.kan1(feat, ste=use_ste)
        out = self.kan2(h, ste=use_ste)
        return out

    @torch.no_grad()
    def export_payload(self) -> FacetPayload:
        _, q_u8, scale, bias = quantize_channel_tensor_unorm(self.grid.detach().to(torch.float32), channel_dim=1)
        # Export row-major [G, G, 12] uint8
        grid_hwc = q_u8.squeeze(0).permute(1, 2, 0).contiguous().cpu().numpy().astype(np.uint8)

        dec_chunks: list[bytes] = []
        for layer in (self.kan1, self.kan2):
            dec_chunks.append(np.ascontiguousarray(layer.knots.detach().to(torch.float16).cpu().numpy(), dtype="<f2").tobytes())
            dec_chunks.append(np.ascontiguousarray(layer.w_base.detach().to(torch.float16).cpu().numpy(), dtype="<f2").tobytes())
            dec_chunks.append(np.ascontiguousarray(layer.bias.detach().to(torch.float16).cpu().numpy(), dtype="<f2").tobytes())

        flags = 0x1 | 0x8 | (0x4 if (self._ste_enabled or self._loaded_from_facet) else 0x0)
        return FacetPayload(
            model_type=MODEL_TYPE_GRID_KAN,
            flags=flags,
            num_levels=1,
            channels_per_lv=self.channels,
            mlp_in_dim=self.spec.mlp_in_dim,
            mlp_hidden_dim=self.spec.mlp_hidden_dim,
            mlp_num_hidden=self.spec.mlp_num_hidden,
            mlp_out_dim=self.spec.mlp_out_dim,
            extra_u32_0=self.num_knots,
            extra_u32_1=0,
            level_res=(self.grid_res,),
            unorm_scale=scale.cpu().numpy().astype("<f4"),
            unorm_bias=bias.cpu().numpy().astype("<f4"),
            grid_bytes=grid_hwc.tobytes(),
            decoder_bytes=b"".join(dec_chunks),
        )

    @torch.no_grad()
    def load_payload(self, payload: FacetPayload) -> None:
        G, C = self.grid_res, self.channels
        device = self.grid.device
        assert payload.unorm_scale is not None and payload.unorm_bias is not None
        q_arr = np.frombuffer(payload.grid_bytes, dtype=np.uint8).reshape(G, G, C)
        scale = torch.from_numpy(payload.unorm_scale.astype(np.float32)).to(device).view(1, C, 1, 1)
        bias = torch.from_numpy(payload.unorm_bias.astype(np.float32)).to(device).view(1, C, 1, 1)
        q_t = torch.from_numpy(q_arr.astype(np.float32)).to(device).permute(2, 0, 1).unsqueeze(0)
        self.grid.copy_((q_t / 255.0) * scale + bias)

        buf = memoryview(payload.decoder_bytes)
        offset = 0
        for layer in (self.kan1, self.kan2):
            for param in (layer.knots, layer.w_base, layer.bias):
                n_bytes = param.numel() * 2
                arr = np.frombuffer(buf[offset : offset + n_bytes], dtype="<f2").reshape(param.shape)
                offset += n_bytes
                param.copy_(torch.from_numpy(arr.astype(np.float32)).to(device))
        if offset != len(buf):
            raise ValueError(f"GridKAN decoder byte mismatch: consumed {offset} != {len(buf)}")
        self._loaded_from_facet = True
        self._ste_enabled = False
