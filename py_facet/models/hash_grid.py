"""Multi-Res HashGrid + Tiny MLP representation (model_type=6, P1, FR-05, LLD v1.1).

Pure PyTorch GPU implementation (zero Windows CUDA C++ extension dependencies per NFR-05):
- 8 geometric levels [16, 29, 53, 95, 172, 312, 565, 1024], 2 UINT8 UNORM channels/level (16 dims total).
- Canonical Instant-NGP entries_l = min(G_l^2, T): dense indexing for coarse levels,
  explicit int64 & 0xFFFFFFFF 32-bit unsigned spatial hash (prime 2654435761) for fine levels.
- Vertex-lattice 4-tap bilinear interpolation + identical FP16 Tiny MLP (16 -> 32 -> 32 -> 7).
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
from py_facet.models.budget import HASHGRID_PRIME, MODEL_TYPE_HASH_GRID, ModelBudgetSpec


def hash_2d_uint32(x: torch.Tensor, y: torch.Tensor, table_size: int, prime: int = HASHGRID_PRIME) -> torch.Tensor:
    """Bit-exact unsigned 32-bit spatial hash in PyTorch int64 matching C++/Slang uint32_t."""
    x_u32 = x.to(torch.int64) & 0xFFFFFFFF
    y_u32 = (y.to(torch.int64) * int(prime)) & 0xFFFFFFFF
    return torch.remainder(torch.bitwise_xor(x_u32, y_u32), int(table_size))


class MultiResHashGridTinyMLP(FacetNeuralMaterial):
    """8-level spatial HashGrid (SSBO 4-tap) + Tiny MLP same-family ablation (P1)."""

    def __init__(self, spec: ModelBudgetSpec) -> None:
        super().__init__(spec)
        assert spec.model_type == MODEL_TYPE_HASH_GRID
        self.level_res: tuple[int, ...] = tuple(int(r) for r in spec.level_res)
        self.channels_per_lv: int = int(spec.channels_per_lv)  # 2
        self.max_table_size: int = int(spec.extra_u32_0)
        self.hash_prime: int = int(spec.extra_u32_1 or HASHGRID_PRIME)

        self.level_entries: tuple[int, ...] = tuple(min(r * r, self.max_table_size) for r in self.level_res)
        self.tables = nn.ParameterList(
            [
                nn.Parameter(torch.empty(ent, self.channels_per_lv).uniform_(-1e-2, 1e-2))
                for ent in self.level_entries
            ]
        )

        dims = [spec.mlp_in_dim] + [spec.mlp_hidden_dim] * spec.mlp_num_hidden + [spec.mlp_out_dim]
        self.layers = nn.ModuleList([nn.Linear(dims[i], dims[i + 1]) for i in range(len(dims) - 1)])

    def _index_level(self, x: torch.Tensor, y: torch.Tensor, res: int) -> torch.Tensor:
        if res * res <= self.max_table_size:
            return y * res + x
        return hash_2d_uint32(x, y, self.max_table_size, self.hash_prime)

    def forward(self, uv: torch.Tensor) -> torch.Tensor:
        uv_f32 = uv.to(torch.float32)
        use_ste = self._ste_enabled and not self._loaded_from_facet
        feats: list[torch.Tensor] = []

        for res, tbl_param in zip(self.level_res, self.tables):
            tbl = tbl_param.to(torch.float32)  # [E_l, 2]
            if use_ste:
                tbl, _, _, _ = quantize_channel_tensor_unorm(tbl, channel_dim=1)

            # Vertex-lattice 4-tap bilinear on [0, G_l - 1]^2
            p = uv_f32 * float(res - 1)
            x0 = torch.clamp(torch.floor(p[..., 0]).to(torch.int64), 0, res - 1)
            y0 = torch.clamp(torch.floor(p[..., 1]).to(torch.int64), 0, res - 1)
            x1 = torch.clamp(x0 + 1, max=res - 1)
            y1 = torch.clamp(y0 + 1, max=res - 1)
            fx = (p[..., 0] - x0.to(torch.float32)).unsqueeze(-1)
            fy = (p[..., 1] - y0.to(torch.float32)).unsqueeze(-1)

            v00 = tbl[self._index_level(x0, y0, res)]
            v10 = tbl[self._index_level(x1, y0, res)]
            v01 = tbl[self._index_level(x0, y1, res)]
            v11 = tbl[self._index_level(x1, y1, res)]

            w00 = (1.0 - fx) * (1.0 - fy)
            w10 = fx * (1.0 - fy)
            w01 = (1.0 - fx) * fy
            w11 = fx * fy
            feats.append(w00 * v00 + w10 * v10 + w01 * v01 + w11 * v11)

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
        for tbl_param in self.tables:
            _, q_u8, sc, bi = quantize_channel_tensor_unorm(tbl_param.detach().to(torch.float32), channel_dim=1)
            grid_chunks.append(np.ascontiguousarray(q_u8.cpu().numpy(), dtype=np.uint8).tobytes())
            scales.append(sc.cpu().numpy().astype("<f4"))
            biases.append(bi.cpu().numpy().astype("<f4"))

        dec_chunks: list[bytes] = []
        for layer in self.layers:
            dec_chunks.append(np.ascontiguousarray(layer.weight.detach().to(torch.float16).cpu().numpy(), dtype="<f2").tobytes())
            dec_chunks.append(np.ascontiguousarray(layer.bias.detach().to(torch.float16).cpu().numpy(), dtype="<f2").tobytes())

        flags = 0x1 | 0x8 | (0x4 if (self._ste_enabled or self._loaded_from_facet) else 0x0)
        return FacetPayload(
            model_type=MODEL_TYPE_HASH_GRID,
            flags=flags,
            num_levels=len(self.level_res),
            channels_per_lv=self.channels_per_lv,
            mlp_in_dim=self.spec.mlp_in_dim,
            mlp_hidden_dim=self.spec.mlp_hidden_dim,
            mlp_num_hidden=self.spec.mlp_num_hidden,
            mlp_out_dim=self.spec.mlp_out_dim,
            extra_u32_0=self.max_table_size,
            extra_u32_1=self.hash_prime,
            level_res=self.level_res,
            unorm_scale=np.concatenate(scales, axis=0).astype("<f4"),
            unorm_bias=np.concatenate(biases, axis=0).astype("<f4"),
            grid_bytes=b"".join(grid_chunks),
            decoder_bytes=b"".join(dec_chunks),
        )

    @torch.no_grad()
    def load_payload(self, payload: FacetPayload) -> None:
        assert payload.unorm_scale is not None and payload.unorm_bias is not None
        device = self.tables[0].device
        g_buf = memoryview(payload.grid_bytes)
        g_off = 0
        C = self.channels_per_lv
        for lv, (ent, tbl_param) in enumerate(zip(self.level_entries, self.tables)):
            n_bytes = ent * C
            q_arr = np.frombuffer(g_buf[g_off : g_off + n_bytes], dtype=np.uint8).reshape(ent, C)
            g_off += n_bytes
            sc = torch.from_numpy(payload.unorm_scale[lv * C : (lv + 1) * C].astype(np.float32)).to(device).view(1, C)
            bi = torch.from_numpy(payload.unorm_bias[lv * C : (lv + 1) * C].astype(np.float32)).to(device).view(1, C)
            q_t = torch.from_numpy(q_arr.astype(np.float32)).to(device)
            tbl_param.copy_((q_t / 255.0) * sc + bi)
        if g_off != len(g_buf):
            raise ValueError(f"HashGrid grid byte mismatch: consumed {g_off} != {len(g_buf)}")

        d_buf = memoryview(payload.decoder_bytes)
        d_off = 0
        for layer in self.layers:
            for param in (layer.weight, layer.bias):
                n_bytes = param.numel() * 2
                arr = np.frombuffer(d_buf[d_off : d_off + n_bytes], dtype="<f2").reshape(param.shape)
                d_off += n_bytes
                param.copy_(torch.from_numpy(arr.astype(np.float32)).to(device))
        if d_off != len(d_buf):
            raise ValueError(f"HashGrid decoder byte mismatch: consumed {d_off} != {len(d_buf)}")
        self._loaded_from_facet = True
        self._ste_enabled = False
