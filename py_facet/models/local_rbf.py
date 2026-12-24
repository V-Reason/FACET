"""Local 2D-RBF spatial kernel mixture representation (model_type=3, P0, FR-03, LLD v1.1).

Strictly implements LLD-P0-02 & LLD-P1-01 fixes:
- Operates in cell coordinates p = (u*G, v*G) in [0, G]^2 so gamma ~ O(1) never overflows FP16.
- 3x3 neighborhood strictly SKIPS out-of-bounds neighbors (0 <= ix < G, 0 <= iy < G).
- Direct physical Nadaraya-Watson blending (zero sigmoid/tanh output head, zero matmul).
- Exports pre-constrained (du, dv, log_gamma, v_0..6) in FP16 row-major [G, G, 10] (20 B/cell).
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

from py_facet.models.base import FacetNeuralMaterial, FacetPayload, ste_fp16
from py_facet.models.budget import MODEL_TYPE_LOCAL_RBF, ModelBudgetSpec


class Local2DRBF(FacetNeuralMaterial):
    """Regular GxG cell grid with K=1 isotropic Gaussian kernel per cell and 3x3 NW blending."""

    def __init__(self, spec: ModelBudgetSpec) -> None:
        super().__init__(spec)
        assert spec.model_type == MODEL_TYPE_LOCAL_RBF
        self.grid_res: int = int(spec.level_res[0])
        self.params_preconstrained: bool = False

        # [G, G, 10]: (du_raw, dv_raw, log_gamma_raw, a_r, a_g, a_b, n_x, n_y, r, m)
        init = torch.zeros(self.grid_res, self.grid_res, 10, dtype=torch.float32)
        init[..., 3:6] = 0.5  # albedo_lin midpoint
        init[..., 8] = 0.5    # roughness midpoint
        init[..., 9] = 0.5    # metallic midpoint (symmetric for dielectrics 0.0 and bare metals 1.0)
        self.cells = nn.Parameter(init)

        offsets = torch.tensor(
            [(-1, -1), (0, -1), (1, -1), (-1, 0), (0, 0), (1, 0), (-1, 1), (0, 1), (1, 1)],
            dtype=torch.long,
        )
        self.register_buffer("neighbor_offsets", offsets, persistent=False)

    def _effective_cells(self) -> torch.Tensor:
        if self.params_preconstrained:
            return self.cells.to(torch.float32)
        raw = self.cells.to(torch.float32)
        du = 0.5 * torch.tanh(raw[..., 0:1])
        dv = 0.5 * torch.tanh(raw[..., 1:2])
        log_g = torch.clamp(raw[..., 2:3], -4.0, 4.0)
        vals = raw[..., 3:10]
        eff = torch.cat([du, dv, log_g, vals], dim=-1)
        if self._ste_enabled:
            eff = ste_fp16(eff)
        return eff

    def forward(self, uv: torch.Tensor) -> torch.Tensor:
        G = self.grid_res
        p = uv.to(torch.float32) * float(G)  # [B, 2] in [0, G]^2
        i0 = torch.clamp(torch.floor(p[..., 0]).to(torch.long), 0, G - 1)  # col (x)
        j0 = torch.clamp(torch.floor(p[..., 1]).to(torch.long), 0, G - 1)  # row (y)

        # 3x3 neighbor indices [B, 9]
        ix = i0.unsqueeze(-1) + self.neighbor_offsets[:, 0].unsqueeze(0)
        iy = j0.unsqueeze(-1) + self.neighbor_offsets[:, 1].unsqueeze(0)
        valid = (ix >= 0) & (ix < G) & (iy >= 0) & (iy < G)

        ix_safe = torch.clamp(ix, 0, G - 1)
        iy_safe = torch.clamp(iy, 0, G - 1)
        flat_idx = iy_safe * G + ix_safe  # row-major [y, x]

        eff_flat = self._effective_cells().reshape(G * G, 10)
        nb = eff_flat[flat_idx]  # [B, 9, 10] in FP32

        du = nb[..., 0]
        dv = nb[..., 1]
        log_gamma = nb[..., 2]
        vals = nb[..., 3:10]  # [B, 9, 7]

        cx = ix_safe.to(torch.float32) + 0.5 + du
        cy = iy_safe.to(torch.float32) + 0.5 + dv
        dx = p[..., 0:1] - cx
        dy = p[..., 1:2] - cy
        dist2 = dx * dx + dy * dy

        gamma = torch.exp(log_gamma)
        w = torch.exp(-gamma * dist2) * valid.to(torch.float32)  # [B, 9]

        w_sum = torch.sum(w, dim=-1, keepdim=True) + 1e-6  # [B, 1]
        out = torch.sum(w.unsqueeze(-1) * vals, dim=-2) / w_sum  # [B, 7]
        return out

    @torch.no_grad()
    def export_payload(self) -> FacetPayload:
        eff = self._effective_cells()
        grid_f16 = np.ascontiguousarray(eff.detach().to(torch.float16).cpu().numpy(), dtype="<f2")
        flags = 0x1 | (0x4 if (self._ste_enabled or self._loaded_from_facet) else 0x0)
        return FacetPayload(
            model_type=MODEL_TYPE_LOCAL_RBF,
            flags=flags,
            num_levels=1,
            channels_per_lv=10,
            mlp_in_dim=0,
            mlp_hidden_dim=0,
            mlp_num_hidden=0,
            mlp_out_dim=7,
            extra_u32_0=0,
            extra_u32_1=0,
            level_res=(self.grid_res,),
            unorm_scale=None,
            unorm_bias=None,
            grid_bytes=grid_f16.tobytes(),
            decoder_bytes=b"",
        )

    @torch.no_grad()
    def load_payload(self, payload: FacetPayload) -> None:
        G = self.grid_res
        expected = G * G * 10 * 2
        if len(payload.grid_bytes) != expected:
            raise ValueError(f"Local2DRBF grid byte mismatch: {len(payload.grid_bytes)} != {expected}")
        arr = np.frombuffer(payload.grid_bytes, dtype="<f2").reshape(G, G, 10)
        self.cells.copy_(torch.from_numpy(arr.astype(np.float32)).to(self.cells.device))
        self.params_preconstrained = True
        self._loaded_from_facet = True
        self._ste_enabled = False
