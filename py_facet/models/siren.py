"""SIREN periodic neural material representation (model_type=2, P0, FR-02, LLD v1.1).

Strictly implements LLD-P0-01 fix:
- Training (ste=False): canonical Sitzmann et al. (NeurIPS 2020) parameterization with
  explicit omega_0 = 30.0 in ALL 4 hidden layers (preserving lr=1e-4 optimization dynamics).
- STE QAT (ste=True) and .facet export: fuse (omega_0 * W_l, omega_0 * b_l) into FP16 weights
  so Phase 3 Slang executes plain sin(W_fused h + b_fused) with zero extra scalar multiplies
  and zero STE-to-export quantization gap.
"""

from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from py_facet.models.base import FacetNeuralMaterial, FacetPayload, ste_fp16
from py_facet.models.budget import MODEL_TYPE_SIREN, ModelBudgetSpec


class SIREN(FacetNeuralMaterial):
    """4-hidden-layer SIREN with canonical omega_0=30 training and fused FP16 STE/export."""

    def __init__(self, spec: ModelBudgetSpec) -> None:
        super().__init__(spec)
        assert spec.model_type == MODEL_TYPE_SIREN
        self.omega_0: float = float(spec.extra_u32_0 or 30)
        self.omega_fused: bool = False
        dims = [spec.mlp_in_dim] + [spec.mlp_hidden_dim] * spec.mlp_num_hidden + [spec.mlp_out_dim]
        self.layers = nn.ModuleList([nn.Linear(dims[i], dims[i + 1]) for i in range(len(dims) - 1)])
        self._init_sitzmann_weights()

    def _init_sitzmann_weights(self) -> None:
        with torch.no_grad():
            for idx, layer in enumerate(self.layers):
                in_f = layer.in_features
                if idx == 0:
                    bound = 1.0 / float(in_f)
                else:
                    bound = math.sqrt(6.0 / float(in_f)) / self.omega_0
                layer.weight.uniform_(-bound, bound)
                if layer.bias is not None:
                    b_bound = 1.0 / math.sqrt(float(in_f)) if idx == 0 else bound
                    layer.bias.uniform_(-b_bound, b_bound)

    def forward(self, uv: torch.Tensor) -> torch.Tensor:
        # Scale UV from [0, 1]^2 to [-1, 1]^2
        h = uv.to(torch.float32) * 2.0 - 1.0
        n_layers = len(self.layers)
        for idx, layer in enumerate(self.layers):
            is_hidden = idx < n_layers - 1
            if self.omega_fused:
                # Loaded directly from .facet fused FP16 weights
                h = F.linear(h, layer.weight, layer.bias)
                if is_hidden:
                    h = torch.sin(h)
            elif self._ste_enabled:
                # Fuse omega_0 into FP16 STE weights for hidden layers so export is bit-exact
                if is_hidden:
                    w_eff = ste_fp16(layer.weight * self.omega_0)
                    b_eff = ste_fp16(layer.bias * self.omega_0)
                    h = torch.sin(F.linear(h, w_eff, b_eff))
                else:
                    w_eff = ste_fp16(layer.weight)
                    b_eff = ste_fp16(layer.bias)
                    h = F.linear(h, w_eff, b_eff)
            else:
                # Canonical Sitzmann training forward
                h = F.linear(h, layer.weight, layer.bias)
                if is_hidden:
                    h = torch.sin(self.omega_0 * h)
        return h

    @torch.no_grad()
    def export_payload(self) -> FacetPayload:
        chunks: list[bytes] = []
        n_layers = len(self.layers)
        for idx, layer in enumerate(self.layers):
            is_hidden = idx < n_layers - 1
            scale = 1.0 if (self.omega_fused or not is_hidden) else self.omega_0
            w_f16 = (layer.weight.detach() * scale).to(torch.float16).cpu().numpy()
            b_f16 = (layer.bias.detach() * scale).to(torch.float16).cpu().numpy()
            chunks.append(np.ascontiguousarray(w_f16, dtype="<f2").tobytes())
            chunks.append(np.ascontiguousarray(b_f16, dtype="<f2").tobytes())
        flags = 0x1 | (0x4 if (self._ste_enabled or self._loaded_from_facet) else 0x0)
        return FacetPayload(
            model_type=MODEL_TYPE_SIREN,
            flags=flags,
            num_levels=0,
            channels_per_lv=0,
            mlp_in_dim=self.spec.mlp_in_dim,
            mlp_hidden_dim=self.spec.mlp_hidden_dim,
            mlp_num_hidden=self.spec.mlp_num_hidden,
            mlp_out_dim=self.spec.mlp_out_dim,
            extra_u32_0=int(round(self.omega_0)),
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
            w_bytes = layer.weight.numel() * 2
            w_arr = np.frombuffer(buf[offset : offset + w_bytes], dtype="<f2").reshape(layer.weight.shape)
            offset += w_bytes
            b_bytes = layer.bias.numel() * 2
            b_arr = np.frombuffer(buf[offset : offset + b_bytes], dtype="<f2").reshape(layer.bias.shape)
            offset += b_bytes
            layer.weight.copy_(torch.from_numpy(w_arr.astype(np.float32)).to(device))
            layer.bias.copy_(torch.from_numpy(b_arr.astype(np.float32)).to(device))
        if offset != len(buf):
            raise ValueError(f"SIREN decoder byte mismatch: consumed {offset} != {len(buf)}")
        self.omega_fused = True
        self._loaded_from_facet = True
        self._ste_enabled = False
