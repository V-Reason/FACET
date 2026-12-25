"""Data-driven publication figures, FR-18 HDRI showcase renders, and LaTeX tables for FACET (FR-17, FR-18)."""

from __future__ import annotations

from py_facet.plots.figures import generate_all_figures
from py_facet.plots.render_showcase import render_all_showcase_spheres
from py_facet.plots.tables import generate_all_tables

__all__ = [
    "generate_all_figures",
    "generate_all_tables",
    "render_all_showcase_spheres",
]
