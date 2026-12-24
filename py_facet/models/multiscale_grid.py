"""Multi-Scale Grid + Tiny MLP representation (model_type=5, P0, FR-04, LLD v1.1).

4-level dense UINT8 RGBA pyramid (matching Vulkan VkImage R8G8B8A8_UNORM + hardware TMU
CLAMP_TO_EDGE bilinear) concatenated to 16 dims + FP16 Tiny MLP (16 -> W -> W -> 7, W in {16,32,64}).
"""

from __future__ import annotations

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
from py_facet.models.budget import MODEL_TYPE_MULTISCALE_GRID, ModelBudgetSpec


class MultiScaleGridTinyMLP(FacetNeuralMaterial):
    """Hardware-friendly 4-level RGBA pyramid + Tiny MLP (98%+ storage-compute decoupling)."""

    def __init__(self, spec: ModelBudgetSpec) -> None:
        super().__init__(spec)
        assert spec.model_type == MODEL_TYPE_MULTISCALE_GRID
        self.level_res: tuple[int, ...] = tuple(int(r) for r in spec.level_res)
        self.channels_per_lv: int = int(spec.channels_per_lv)  # 4

        self.grids = nn.ParameterList(
            [
                nn.Parameter(torch.empty(1, self.channels_per_lv, r, r).uniform_(-0.2, 0.2))
                for r in self.level_res
            ]
        )
        dims = [spec.mlp_in_dim] + [spec.mlp_hidden_dim] * spec.mlp_num_hidden + [spec.mlp_out_dim]
        self.layers = nn.ModuleList([nn.Linear(dims[i], dims[i + 1]) for i in range(len(dims) - 1)])

    def forward(self, uv: torch.Tensor) -> torch.Tensor:
        grid_coords = (uv.to(torch.float32) * 2.0 - 1.0).view(1, 1, -1, 2)
        use_ste = self._ste_enabled and not self._loaded_from_facet
        feats: list[torch.Tensor] = []
        for g_param in self.grids:
            g = g_param.to(torch.float32)
            if use_ste:
                g, _, _, _ = quantize_channel_tensor_unorm(g, channel_dim=1)
            f_lv = F.grid_sample(g, grid_coords, mode="bilinear", padding_mode="border", align_corners=False)
            feats.append(f_lv.squeeze(0).squeeze(1).transpose(0, 1))  # [B, 4]

        h = torch.cat(feats, dim=-1).contiguous()  # [B, 16]
        n_layers = len(self.layers)
        for idx, layer in enumerate(self.layers):
            w = layer.weight
            b = layer.bias
            if use_ste:
                w = ste_fp16(w)
                b = ste_fp16(b)
            h = F.linear(h, w, b)
            if idx < n_layers - 1:
                h = F.relu(h)
        return h

    @torch.no_grad()
    def export_payload(self) -> FacetPayload:
        grid_chunks: list[bytes] = []
        scales: list[np.ndarray] = []
        biases: list[np.ndarray] = []
        for g_param in self.grids:
            _, q_u8, sc, bi = quantize_channel_tensor_unorm(g_param.detach().to(torch.float32), channel_dim=1)
            # Row-major [G_l, G_l, 4] RGBA UINT8 directly matching VkImage R8G8B8A8_UNORM
            hwc = q_u8.squeeze(0).permute(1, 2, 0).contiguous().cpu().numpy().astype(np.uint8)
            grid_chunks.append(hwc.tobytes())
            scales.append(sc.cpu().numpy().astype("<f4"))
            biases.append(bi.cpu().numpy().astype("<f4"))

        dec_chunks: list[bytes] = []
        for layer in self.layers:
            dec_chunks.append(np.ascontiguousarray(layer.weight.detach().to(torch.float16).cpu().numpy(), dtype="<f2").tobytes())
            dec_chunks.append(np.ascontiguousarray(layer.bias.detach().to(torch.float16).cpu().numpy(), dtype="<f2").tobytes())

        # bit0=OpenGL +Y, bit1=VkImage UNORM, bit2=STE, bit3=has UNORM meta
        flags = 0x1 | 0x2 | 0x8 | (0x4 if (self._ste_enabled or self._loaded_from_facet) else 0x0)
        return FacetPayload(
            model_type=MODEL_TYPE_MULTISCALE_GRID,
            flags=flags,
            num_levels=len(self.level_res),
            channels_per_lv=self.channels_per_lv,
            mlp_in_dim=self.spec.mlp_in_dim,
            mlp_hidden_dim=self.spec.mlp_hidden_dim,
            mlp_num_hidden=self.spec.mlp_num_hidden,
            mlp_out_dim=self.spec.mlp_out_dim,
            extra_u32_0=0,
            extra_u32_1=0,
            level_res=self.level_res,
            unorm_scale=np.concatenate(scales, axis=0).astype("<f4"),
            unorm_bias=np.concatenate(biases, axis=0).astype("<f4"),
            grid_bytes=b"".join(grid_chunks),
            decoder_bytes=b"".join(dec_chunks),
        )

    @torch.no_grad()
    def load_payload(self, payload: FacetPayload) -> None:
        assert payload.unorm_scale is not None and payload.unorm_bias is not None
        device = self.grids[0].device
        g_buf = memoryview(payload.grid_bytes)
        g_off = 0
        C = self.channels_per_lv
        for lv, (r, g_param) in enumerate(zip(self.level_res, self.grids)):
            n_bytes = r * r * C
            q_arr = np.frombuffer(g_buf[g_off : g_off + n_bytes], dtype=np.uint8).reshape(r, r, C)
            g_off += n_bytes
            sc = torch.from_numpy(payload.unorm_scale[lv * C : (lv + 1) * C].astype(np.float32)).to(device).view(1, C, 1, 1)
            bi = torch.from_numpy(payload.unorm_bias[lv * C : (lv + 1) * C].astype(np.float32)).to(device).view(1, C, 1, 1)
            q_t = torch.from_numpy(q_arr.astype(np.float32)).to(device).permute(2, 0, 1).unsqueeze(0)
            g_param.copy_((q_t / 255.0) * sc + bi)
        if g_off != len(g_buf):
            raise ValueError(f"MultiScaleGrid grid byte mismatch: consumed {g_off} != {len(g_buf)}")

        d_buf = memoryview(payload.decoder_bytes)
        d_off = 0
        for layer in self.layers:
            for param in (layer.weight, layer.bias):
                n_bytes = param.numel() * 2
                arr = np.frombuffer(d_buf[d_off : d_off + n_bytes], dtype="<f2").reshape(param.shape)
                d_off += n_bytes
                param.copy_(torch.from_numpy(arr.astype(np.float32)).to(device))
        if d_off != len(d_buf):
            raise ValueError(f"MultiScaleGrid decoder byte mismatch: consumed {d_off} != {len(d_buf)}")
        self._loaded_from_facet = True
        self._ste_enabled = False
