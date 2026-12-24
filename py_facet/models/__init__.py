"""Factory and exports for FACET 5+1 neural material representations."""

from __future__ import annotations

from py_facet.models.base import FacetNeuralMaterial, FacetPayload
from py_facet.models.budget import (
    ALL_MODEL_NAMES,
    MODEL_DEFAULT_LR,
    MODEL_PRIORITY_TIER,
    MODEL_SLUG,
    MODEL_TYPE_FOURIER_MLP,
    MODEL_TYPE_GRID_KAN,
    MODEL_TYPE_HASH_GRID,
    MODEL_TYPE_LOCAL_RBF,
    MODEL_TYPE_MULTISCALE_GRID,
    MODEL_TYPE_SIREN,
    P0_MODEL_NAMES,
    TARGET_BPP_TIERS,
    BudgetToleranceError,
    ModelBudgetSpec,
    canonicalize_model_name,
    solve_budget_config,
)
from py_facet.models.fourier_mlp import FourierMLP
from py_facet.models.grid_kan import GridKAN
from py_facet.models.hash_grid import MultiResHashGridTinyMLP
from py_facet.models.local_rbf import Local2DRBF
from py_facet.models.multiscale_grid import MultiScaleGridTinyMLP
from py_facet.models.siren import SIREN

MODEL_CLASS_BY_TYPE: dict[int, type[FacetNeuralMaterial]] = {
    MODEL_TYPE_FOURIER_MLP: FourierMLP,
    MODEL_TYPE_SIREN: SIREN,
    MODEL_TYPE_LOCAL_RBF: Local2DRBF,
    MODEL_TYPE_GRID_KAN: GridKAN,
    MODEL_TYPE_MULTISCALE_GRID: MultiScaleGridTinyMLP,
    MODEL_TYPE_HASH_GRID: MultiResHashGridTinyMLP,
}

MODEL_NAME_BY_TYPE: dict[int, str] = {
    MODEL_TYPE_FOURIER_MLP: "Fourier-MLP",
    MODEL_TYPE_SIREN: "SIREN",
    MODEL_TYPE_LOCAL_RBF: "Local 2D-RBF",
    MODEL_TYPE_GRID_KAN: "Grid-KAN",
    MODEL_TYPE_MULTISCALE_GRID: "Multi-Scale Grid",
    MODEL_TYPE_HASH_GRID: "HashGrid",
}


def build_model_from_spec(spec: ModelBudgetSpec) -> FacetNeuralMaterial:
    cls = MODEL_CLASS_BY_TYPE.get(spec.model_type)
    if cls is None:
        raise ValueError(f"Unsupported model_type={spec.model_type}")
    return cls(spec)


def build_model(
    model_name: str,
    target_bpp: float,
    *,
    mlp_hidden_dim: int | None = None,
) -> FacetNeuralMaterial:
    spec = solve_budget_config(model_name, target_bpp, mlp_hidden_dim=mlp_hidden_dim)
    return build_model_from_spec(spec)


__all__ = [
    "ALL_MODEL_NAMES",
    "BudgetToleranceError",
    "FacetNeuralMaterial",
    "FacetPayload",
    "FourierMLP",
    "GridKAN",
    "Local2DRBF",
    "MODEL_CLASS_BY_TYPE",
    "MODEL_DEFAULT_LR",
    "MODEL_NAME_BY_TYPE",
    "MODEL_PRIORITY_TIER",
    "MODEL_SLUG",
    "ModelBudgetSpec",
    "MultiResHashGridTinyMLP",
    "MultiScaleGridTinyMLP",
    "P0_MODEL_NAMES",
    "SIREN",
    "TARGET_BPP_TIERS",
    "build_model",
    "build_model_from_spec",
    "canonicalize_model_name",
    "solve_budget_config",
]
