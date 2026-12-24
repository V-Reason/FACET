"""Fourier-MLP neural material representation (model_type=1, P0, FR-02, LLD v1.1)."""

from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from py_facet.models.base import FacetNeuralMaterial, FacetPayload, ste_fp16
from py_facet.models.budget import MODEL_TYPE_FOURIER_MLP, ModelBudgetSpec


class FourierMLP(FacetNeuralMaterial):
    """Fixed multi-frequency sin/cos positional encoding (L=10 -> d_in=42) + 4-hidden ReLU MLP."""

    def __init__(self, spec: ModelBudgetSpec) -> None:
        super().__init__(spec)
        assert spec.model_type == MODEL_TYPE_FOURIER_MLP
        self.num_freqs = int(spec.extra_u32_0)
        dims = [spec.mlp_in_dim] + [spec.mlp_hidden_dim] * spec.mlp_num_hidden + [spec.mlp_out_dim]
        self.layers = nn.ModuleList([nn.Linear(dims[i], dims[i + 1]) for i in range(len(dims) - 1)])
        freqs = (2.0 ** torch.arange(self.num_freqs, dtype=torch.float32)) * math.pi
        self.register_buffer("freqs", freqs, persistent=False)

    def _encode(self, uv: torch.Tensor) -> torch.Tensor:
        # gamma(u, v) = [u, v, sin(2^k pi u), cos(2^k pi u), sin(2^k pi v), cos(2^k pi v)]_{k=0..L-1}
        uv_f32 = uv.to(torch.float32)
        u = uv_f32[..., 0:1] * self.freqs  # [..., L]
        v = uv_f32[..., 1:2] * self.freqs  # [..., L]
        parts = [uv_f32]
        su, cu = torch.sin(u), torch.cos(u)
        sv, cv = torch.sin(v), torch.cos(v)
        # Interleave per frequency k: [sin(u_k), cos(u_k), sin(v_k), cos(v_k)]
        stacked = torch.stack([su, cu, sv, cv], dim=-1).reshape(*uv_f32.shape[:-1], 4 * self.num_freqs)
        parts.append(stacked)
        return torch.cat(parts, dim=-1)

    def forward(self, uv: torch.Tensor) -> torch.Tensor:
        h = self._encode(uv)
        n_layers = len(self.layers)
        for idx, layer in enumerate(self.layers):
            w = layer.weight
            b = layer.bias
            if self._ste_enabled and not self._loaded_from_facet:
                w = ste_fp16(w)
                b = ste_fp16(b)
            h = F.linear(h, w, b)
            if idx < n_layers - 1:
                h = F.relu(h)
        return h

    @torch.no_grad()
    def export_payload(self) -> FacetPayload:
        chunks: list[bytes] = []
        for layer in self.layers:
            w_f16 = layer.weight.detach().to(torch.float16).cpu().numpy()
            b_f16 = layer.bias.detach().to(torch.float16).cpu().numpy()
            chunks.append(np.ascontiguousarray(w_f16, dtype="<f2").tobytes())
            chunks.append(np.ascontiguousarray(b_f16, dtype="<f2").tobytes())
        flags = 0x1 | (0x4 if (self._ste_enabled or self._loaded_from_facet) else 0x0)
        return FacetPayload(
            model_type=MODEL_TYPE_FOURIER_MLP,
            flags=flags,
            num_levels=0,
            channels_per_lv=0,
            mlp_in_dim=self.spec.mlp_in_dim,
            mlp_hidden_dim=self.spec.mlp_hidden_dim,
            mlp_num_hidden=self.spec.mlp_num_hidden,
            mlp_out_dim=self.spec.mlp_out_dim,
            extra_u32_0=self.num_freqs,
            extra_u32_1=0,
            level_res=(),
            unorm_scale=None,
            unorm_bias=None,
            grid_bytes=b"",
            decoder_bytes=b"".join(chunks),
        )

    @torch.no_grad()
    def load_payload(self, payload: FacetPayload) -> None:
        buf = memoryview(payload.decoder_bytes)
        offset = 0
        device = self.layers[0].weight.device
        for layer in self.layers:
            w_count = layer.weight.numel()
            w_bytes = w_count * 2
            w_arr = np.frombuffer(buf[offset : offset + w_bytes], dtype="<f2").reshape(layer.weight.shape)
            offset += w_bytes
            b_count = layer.bias.numel()
            b_bytes = b_count * 2
            b_arr = np.frombuffer(buf[offset : offset + b_bytes], dtype="<f2").reshape(layer.bias.shape)
            offset += b_bytes
            layer.weight.copy_(torch.from_numpy(w_arr.astype(np.float32)).to(device))
            layer.bias.copy_(torch.from_numpy(b_arr.astype(np.float32)).to(device))
        if offset != len(buf):
            raise ValueError(f"FourierMLP decoder byte mismatch: consumed {offset} != {len(buf)}")
        self._loaded_from_facet = True
        self._ste_enabled = False
