"""Publication-grade figure generators for FACET (FR-17, PR-08, PR-12, PH3-03).

Outputs under paper/figures/:
- fig1_teaser.pdf      : Single-column grazing-angle highlight collapse teaser (m15 @ 6.00 bpp)
- fig2_arch.pdf        : Double-column clean vector dual-stack architecture & FP16->FP32 diagram
- fig3_qualitative.pdf : Double-column 4-category qualitative relit crops + FR-18 HDRI spheres + FLIP strips
- fig4_pareto.pdf      : Double-column 3-panel RD / PSNR-FLIP disconnect / 1080p CoopVec Pareto + W=16/32/64 inset
- fig5_categories.pdf  : Single-column category-stratified Normal MAE & Relit FLIP breakdown @ 6.00 bpp
"""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Any

import matplotlib.gridspec as gridspec
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
from mpl_toolkits.axes_grid1.inset_locator import inset_axes
from PIL import Image

from py_facet.plots.render_showcase import (
    compute_flip_map,
    decode_method_textures,
    pick_best_crop_box,
    render_all_showcase_spheres,
    render_analytic_view,
)
from py_facet.plots.ssot import (
    CATEGORY_COLORS,
    CATEGORY_LABELS,
    CATEGORY_ORDER,
    MAIN_MODELS_ORDER,
    MODEL_STYLE,
    NEURAL_MODELS_ORDER,
    aggregate_quality_by_model_bpp,
    apply_ieee_style,
    compute_spearman_summary,
    load_bench_lookup,
    load_quality_rows,
    load_width_ablation_rows,
)
from py_facet.rendering.ggx import load_quantitative_views


def _save_pdf(fig: plt.Figure, out_path: Path, dpi: int = 350) -> Path:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, format="pdf", dpi=dpi, bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)
    return out_path


def generate_fig1_teaser(repo_root: Path) -> Path:
    """Single-column Page-1 teaser: m15_metal_plate @ 6.00 bpp grazing-angle disconnect."""
    apply_ieee_style()
    mat_id = "m15_metal_plate"
    views = load_quantitative_views(repo_root / "assets" / "lights_quant.json")
    grazing_view = next(v for v in views if v.view_id == "v6_grazing_75")

    # Fetch exact 8-view SSOT metrics for m15 @ 6.00 bpp
    q_rows = [
        r
        for r in load_quality_rows(repo_root)
        if r["material_id"] == mat_id and abs(float(r["target_bpp"]) - 6.0) < 1e-3
    ]
    m15_metrics = {r["model"]: r for r in q_rows}

    methods = ["GT", "BCn-Mip", "Fourier-MLP", "Multi-Scale Grid"]
    labels = ["Ground Truth", "BCn-Mip", "Fourier-MLP", "MS-Grid"]
    rendered: dict[str, np.ndarray] = {}
    for m in methods:
        tex = decode_method_textures(repo_root, m, mat_id, target_bpp=6.0)
        rendered[m] = render_analytic_view(tex, grazing_view)

    flip_maps: dict[str, np.ndarray] = {}
    for m in methods[1:]:
        fmap, _ = compute_flip_map(rendered["GT"], rendered[m])
        flip_maps[m] = fmap

    # Deterministic high-contrast high-error 256x256 crop anchored on Fourier-MLP failure
    y0, x0, ch, cw = pick_best_crop_box(rendered["GT"], flip_maps["Fourier-MLP"], crop_size=256, stride=32)

    fig = plt.figure(figsize=(3.5, 3.25))
    gs = gridspec.GridSpec(
        3,
        4,
        figure=fig,
        height_ratios=[1.05, 0.56, 0.92],
        hspace=0.22,
        wspace=0.07,
    )

    # Row 0: Grazing-angle relit crops
    for col, (m, lbl) in enumerate(zip(methods, labels)):
        ax = fig.add_subplot(gs[0, col])
        crop = np.clip(rendered[m][y0 : y0 + ch, x0 : x0 + cw], 0.0, 1.0)
        ax.imshow(crop, interpolation="nearest")
        ax.set_title(lbl, fontsize=6.9, pad=2.5, fontweight="bold" if m == "Multi-Scale Grid" else "normal")
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(True)
            sp.set_linewidth(0.6)
            sp.set_edgecolor("#0072B2" if m == "Multi-Scale Grid" else "#444444")

    # Row 1: Col 0 shows FLIP colorbar legend, Cols 1..3 show FLIP error maps
    ax_cb = fig.add_subplot(gs[1, 0])
    ax_cb.axis("off")
    ax_cb.text(
        0.5,
        0.78,
        "LDR-FLIP\nError Map",
        ha="center",
        va="center",
        fontsize=6.5,
        fontweight="bold",
        color="#222222",
    )
    ax_cb.text(
        0.5,
        0.40,
        r"$\theta_v{=}75^\circ$ grazing",
        ha="center",
        va="center",
        fontsize=5.8,
        color="#555555",
    )
    sm = plt.cm.ScalarMappable(cmap="magma", norm=plt.Normalize(vmin=0.0, vmax=0.45))
    cax = ax_cb.inset_axes([0.10, 0.06, 0.80, 0.16])
    cb = fig.colorbar(sm, cax=cax, orientation="horizontal")
    cb.set_ticks([0.0, 0.22, 0.45])
    cb.set_ticklabels(["0", "0.22", "0.45"])
    cb.ax.tick_params(labelsize=5.4, length=1.8, pad=1.0)

    for col, m in enumerate(methods[1:], start=1):
        ax = fig.add_subplot(gs[1, col])
        f_crop = flip_maps[m][y0 : y0 + ch, x0 : x0 + cw]
        ax.imshow(f_crop, cmap="magma", vmin=0.0, vmax=0.45, interpolation="nearest")
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(True)
            sp.set_linewidth(0.5)
            sp.set_edgecolor("#444444")
        f_val = float(m15_metrics[m]["flip_mean"])
        ax.text(
            0.96,
            0.07,
            f"{f_val:.3f}",
            transform=ax.transAxes,
            ha="right",
            va="bottom",
            fontsize=5.8,
            color="white",
            fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.14", facecolor="black", alpha=0.6, lw=0),
        )

    # Row 2: Paired horizontal bars (Left: 2D Albedo PSNR, Right: 8-View Relit FLIP)
    bar_models = ["BCn-Mip", "Fourier-MLP", "Multi-Scale Grid"]
    bar_labels = ["BCn-Mip", "Fourier-MLP", "MS-Grid"]
    bar_colors = [MODEL_STYLE[m]["color"] for m in bar_models]
    y_pos = np.arange(len(bar_models))

    ax_alb = fig.add_subplot(gs[2, 0:2])
    alb_vals = [float(m15_metrics[m]["albedo_psnr"]) for m in bar_models]
    bars1 = ax_alb.barh(y_pos, alb_vals, height=0.58, color=bar_colors, edgecolor="none", alpha=0.92)
    ax_alb.set_yticks(y_pos)
    ax_alb.set_yticklabels(bar_labels, fontsize=6.4)
    ax_alb.invert_yaxis()
    ax_alb.set_xlim(28.0, 42.5)
    ax_alb.set_xlabel(r"2D Albedo PSNR (dB) $\uparrow$", fontsize=6.6, labelpad=1.5)
    ax_alb.grid(axis="x", linestyle="--", alpha=0.35)
    ax_alb.tick_params(axis="x", labelsize=6.0)
    for bar, val in zip(bars1, alb_vals):
        ax_alb.text(val + 0.3, bar.get_y() + bar.get_height() / 2, f"{val:.2f}", va="center", fontsize=5.8)

    ax_flp = fig.add_subplot(gs[2, 2:4])
    flp_vals = [float(m15_metrics[m]["flip_mean"]) for m in bar_models]
    bars2 = ax_flp.barh(y_pos, flp_vals, height=0.58, color=bar_colors, edgecolor="none", alpha=0.92)
    ax_flp.set_yticks(y_pos)
    ax_flp.set_yticklabels([])
    ax_flp.invert_yaxis()
    ax_flp.set_xlim(0.0, 0.180)
    ax_flp.set_xlabel(r"8-View Relit FLIP $\downarrow$", fontsize=6.6, labelpad=1.5)
    ax_flp.grid(axis="x", linestyle="--", alpha=0.35)
    ax_flp.tick_params(axis="x", labelsize=6.0)
    for bar, val in zip(bars2, flp_vals):
        ax_flp.text(val + 0.004, bar.get_y() + bar.get_height() / 2, f"{val:.4f}", va="center", fontsize=5.8)

    return _save_pdf(fig, repo_root / "paper" / "figures" / "fig1_teaser.pdf", dpi=350)


def generate_fig2_architecture(repo_root: Path) -> Path:
    """Double-column handcrafted vector system architecture & FP16->FP32 error propagation diagram (PR-08)."""
    apply_ieee_style()
    fig, ax = plt.subplots(figsize=(7.16, 2.75))
    ax.set_xlim(0, 108)
    ax.set_ylim(0, 38)
    ax.axis("off")

    def box(
        x: float,
        y: float,
        w: float,
        h: float,
        title: str,
        body: str = "",
        fc: str = "#F5F8FC",
        ec: str = "#2C5282",
        lw: float = 0.85,
        title_size: float = 5.9,
        body_size: float = 4.9,
        title_color: str = "#1A202C",
    ) -> None:
        p = patches.FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle="round,pad=0.30,rounding_size=0.8",
            facecolor=fc,
            edgecolor=ec,
            linewidth=lw,
        )
        ax.add_patch(p)
        if body:
            ax.text(x + w / 2, y + h * 0.72, title, ha="center", va="center", fontsize=title_size, fontweight="bold", color=title_color)
            ax.text(x + w / 2, y + h * 0.30, body, ha="center", va="center", fontsize=body_size, color="#2D3748", linespacing=1.20)
        else:
            ax.text(x + w / 2, y + h / 2, title, ha="center", va="center", fontsize=title_size, fontweight="bold", color=title_color)

    def arrow(x1: float, y1: float, x2: float, y2: float, color: str = "#4A5568", ls: str = "-", lw: float = 0.95) -> None:
        ax.annotate(
            "",
            xy=(x2, y2),
            xytext=(x1, y1),
            arrowprops=dict(arrowstyle="-|>,head_length=0.40,head_width=0.22", color=color, lw=lw, linestyle=ls),
        )

    # Background group panels with generous horizontal gaps
    ax.add_patch(patches.FancyBboxPatch((0.6, 1.0), 35.8, 35.6, boxstyle="round,pad=0.3,rounding_size=1.1", facecolor="#F8FAFC", edgecolor="#CBD5E0", lw=0.8))
    ax.text(18.5, 35.2, "Offline PyTorch Stack (py_facet)", ha="center", va="center", fontsize=6.0, fontweight="bold", color="#1A365D")

    ax.add_patch(patches.FancyBboxPatch((38.6, 1.0), 14.2, 35.6, boxstyle="round,pad=0.3,rounding_size=1.1", facecolor="#FFFBEB", edgecolor="#D69E2E", lw=0.85, linestyle="--"))
    ax.text(45.7, 35.2, "Binary Contract", ha="center", va="center", fontsize=5.8, fontweight="bold", color="#744210")

    ax.add_patch(patches.FancyBboxPatch((55.0, 1.0), 52.4, 35.6, boxstyle="round,pad=0.3,rounding_size=1.1", facecolor="#F0FFF4", edgecolor="#9AE6B4", lw=0.8))
    ax.text(81.2, 35.2, "Native Vulkan 1.4 / Slang Fragment Evaluator (vk_facet)", ha="center", va="center", fontsize=6.0, fontweight="bold", color="#22543D")

    # Left: PyTorch Stack
    box(2.0, 25.0, 15.6, 8.0, "16 Stratified PBR", "4x4 Categories (1024²)\nOpenGL +Y, 7-ch (56 bpp)", fc="#EBF8FF", ec="#3182CE", title_size=5.5, body_size=4.5)
    box(19.6, 25.0, 15.4, 8.0, "Iso-bpp Balancer", "1.5 / 6.0 / 12.0 bpp\nBudget Error <= +/-1%", fc="#EBF8FF", ec="#3182CE", title_size=5.5, body_size=4.5)
    box(2.0, 13.4, 33.0, 8.8, "6 ML Function Approximation Paradigms", "Global: Fourier-MLP, SIREN  |  Local: 2D-RBF, Grid-KAN\nGrids: Multi-Scale Grid (VkImage), HashGrid (P1 SSBO)", fc="#FFFFFF", ec="#2B6CB0", title_size=5.5, body_size=4.4)
    box(2.0, 2.4, 15.6, 8.2, "5k-Step AMP + STE", "4k AMP + 1k STE QAT\nTexMSE & PhysHybrid", fc="#EDF2F7", ec="#4A5568", title_size=5.3, body_size=4.5)
    box(19.6, 2.4, 15.4, 8.2, "Block Codecs", "BCn-Mip (BC7/5/4 DDS)\nASTC-Var (offline only)", fc="#EDF2F7", ec="#4A5568", title_size=5.3, body_size=4.5)

    arrow(17.9, 29.0, 19.3, 29.0)
    arrow(9.8, 24.7, 9.8, 22.5)
    arrow(27.3, 24.7, 27.3, 22.5)
    arrow(9.8, 13.1, 9.8, 10.9)

    # Center: .facet & DDS Contract
    box(39.8, 14.6, 11.8, 18.4, ".facet (IR-01)", "64B FCT1 Header\nCRC32 + 16B Align\n-----------\nMeta (UNORM s/b)\nGrid (UINT8/FP16)\nDecoder (FP16)", fc="#FEFCBF", ec="#B7791F", title_size=5.8, body_size=4.6)
    box(39.8, 2.4, 11.8, 9.8, "Hardware DDS", "148B DX10 BC7\n128B ATI1/ATI2\n1.5 / 6 / 24 bpp", fc="#EDF2F7", ec="#718096", title_size=5.8, body_size=4.7)

    # Clean non-crossing arrows from PyTorch stack to Binary Contract
    ax.plot([9.8, 9.8, 37.2, 37.2], [2.1, 1.5, 1.5, 22.0], color="#B7791F", lw=0.95)
    arrow(37.2, 22.0, 39.5, 22.0, color="#B7791F", lw=1.0)
    arrow(35.3, 6.5, 39.5, 6.5, color="#4A5568", lw=0.95)

    # Right: Vulkan 1.4 3 Silicon Paths -> Precision Barrier -> GGX -> Outputs
    box(56.4, 24.6, 18.6, 8.4, "Path A: VkImage + CoopVec", "TMU UNORM Bilinear\nTensor Core 7->8 Pad (+114B)", fc="#E6FFFA", ec="#0072B2", lw=1.05, title_size=5.6, body_size=4.7)
    box(56.4, 13.5, 18.6, 8.4, "Path B: SSBO Scalar FP16", "Global MLP / 9-RBF /\nKAN B-Spline / Hash 4-tap", fc="#FFF5F5", ec="#C53030", title_size=5.6, body_size=4.7)
    box(56.4, 2.4, 18.6, 8.4, "Path C: BCn-Mip TMU", "Fixed-Function BC7/5/4\nCLAMP_TO_EDGE SampleLevel(0)", fc="#EDF2F7", ec="#4A5568", title_size=5.6, body_size=4.6)

    arrow(51.9, 26.8, 56.1, 28.8, color="#0072B2")
    arrow(51.9, 19.6, 56.1, 17.7, color="#C53030")
    arrow(51.9, 6.6, 56.1, 6.6, color="#4A5568")

    # FP16 -> FP32 Precision Barrier vertical strip
    barrier = patches.FancyBboxPatch((77.0, 2.4), 3.4, 30.6, boxstyle="round,pad=0.2,rounding_size=0.5", facecolor="#FED7D7", edgecolor="#C53030", lw=0.95, linestyle="--")
    ax.add_patch(barrier)
    ax.text(78.7, 17.7, "FP16 -> FP32 Barrier (NFR-02)", rotation=90, ha="center", va="center", fontsize=5.4, fontweight="bold", color="#9B2C2C")

    arrow(75.3, 28.8, 76.8, 28.8, color="#0072B2")
    arrow(75.3, 17.7, 76.8, 17.7, color="#C53030")
    arrow(75.3, 6.6, 76.8, 6.6, color="#4A5568")

    # FP32 GGX + Outputs
    box(82.4, 18.8, 23.6, 14.2, "FP32 Cook-Torrance GGX", "Unit Normal n_z + alpha=max(r², 0.04²)\nGGX D + Smith G2 + Schlick F\nReinhard c/(1+c) -> IEC sRGB\n8 Analytic Views (DR-03)", fc="#FFFFFF", ec="#2F855A", lw=0.95, title_size=5.8, body_size=4.7)
    box(82.4, 10.2, 23.6, 6.6, "vkCmdWriteTimestamp2 (NFR-03)", "1080p Steady Boost (2470-2550 MHz)\n3-Round Randomized, CV <= 1.26%", fc="#EBF8FF", ec="#2B6CB0", title_size=5.5, body_size=4.7)
    box(82.4, 2.4, 23.6, 5.8, "Layer 1 & 2 Parity + SSOT CSV", "0 Validation Errors | 544-Row IR-02", fc="#FEFCBF", ec="#B7791F", title_size=5.5, body_size=4.7)

    arrow(80.7, 25.9, 82.1, 25.9, color="#2F855A")
    arrow(94.2, 18.5, 94.2, 17.1, color="#2B6CB0")
    arrow(94.2, 9.9, 94.2, 8.5, color="#B7791F")

    return _save_pdf(fig, repo_root / "paper" / "figures" / "fig2_arch.pdf", dpi=350)


def generate_fig3_qualitative(repo_root: Path) -> Path:
    """Double-column 4-category qualitative relit crops + FR-18 HDRI spheres + FLIP strips @ 6.00 bpp."""
    apply_ieee_style()
    sphere_paths = render_all_showcase_spheres(repo_root, res=512, force=False)
    views = load_quantitative_views(repo_root / "assets" / "lights_quant.json")
    v_by_id = {v.view_id: v for v in views}

    # Exact 8-view SSOT metrics for annotations
    q6 = {
        (r["material_id"], r["model"]): r
        for r in load_quality_rows(repo_root)
        if abs(float(r["target_bpp"]) - 6.0) < 1e-3
    }

    row_specs = [
        ("m02_metal_plate_02", "Low-Rough\nMetal (m02)", "v3_mid_raking"),
        ("m05_brick_floor", "High-Freq\nHard (m05)", "v3_mid_raking"),
        ("m09_denim_fabric", "Woven\nFabric (m09)", "v2_mid_specular"),
        ("m13_metal_grate_rusty", "Sharp-Edge\nMixed (m13)", "v6_grazing_75"),
    ]
    col_models = [
        "GT",
        "BCn-Mip",
        "Fourier-MLP",
        "SIREN",
        "Local 2D-RBF",
        "Grid-KAN",
        "Multi-Scale Grid",
        "HashGrid",
    ]
    col_headers = [
        "HDRI Sphere",
        "Ground Truth",
        "BCn-Mip",
        "Fourier-MLP",
        "SIREN",
        "Local RBF",
        "Grid-KAN",
        "MS-Grid",
        "HashGrid*",
    ]

    fig = plt.figure(figsize=(7.16, 4.95))
    outer = gridspec.GridSpec(4, 1, figure=fig, hspace=0.14)

    for r_idx, (mat_id, row_lbl, view_id) in enumerate(row_specs):
        view = v_by_id[view_id]
        renders: dict[str, np.ndarray] = {}
        for m in col_models:
            tex = decode_method_textures(repo_root, m, mat_id, target_bpp=6.0)
            renders[m] = render_analytic_view(tex, view)

        fmaps: dict[str, np.ndarray] = {}
        for m in col_models[1:]:
            fmap, _ = compute_flip_map(renders["GT"], renders[m])
            fmaps[m] = fmap

        # Pick deterministic informative crop using Fourier-MLP + BCn combined error
        comb_err = 0.6 * fmaps["Fourier-MLP"] + 0.4 * fmaps["BCn-Mip"]
        y0, x0, ch, cw = pick_best_crop_box(renders["GT"], comb_err, crop_size=256, stride=32)

        sub = gridspec.GridSpecFromSubplotSpec(
            2,
            9,
            subplot_spec=outer[r_idx],
            height_ratios=[1.0, 0.34],
            hspace=0.04,
            wspace=0.05,
        )

        # Col 0: FR-18 HDRI curved sphere spanning both sub-rows
        ax_sph = fig.add_subplot(sub[:, 0])
        sph_img = np.asarray(Image.open(sphere_paths[mat_id]))
        ax_sph.imshow(sph_img)
        ax_sph.set_xticks([])
        ax_sph.set_yticks([])
        for sp in ax_sph.spines.values():
            sp.set_visible(False)
        ax_sph.set_ylabel(row_lbl, fontsize=6.4, fontweight="bold", labelpad=3.0)
        if r_idx == 0:
            ax_sph.set_title(col_headers[0], fontsize=6.6, pad=3.0, fontweight="bold")

        # Cols 1..8: Relit crop (top) + FLIP heatmap strip (bottom)
        for c_idx, m in enumerate(col_models, start=1):
            ax_top = fig.add_subplot(sub[0, c_idx])
            crop = np.clip(renders[m][y0 : y0 + ch, x0 : x0 + cw], 0.0, 1.0)
            ax_top.imshow(crop, interpolation="nearest")
            ax_top.set_xticks([])
            ax_top.set_yticks([])
            for sp in ax_top.spines.values():
                sp.set_visible(True)
                sp.set_linewidth(0.55 if m != "Multi-Scale Grid" else 0.9)
                sp.set_edgecolor("#0072B2" if m == "Multi-Scale Grid" else "#444444")
            if r_idx == 0:
                ax_top.set_title(
                    col_headers[c_idx],
                    fontsize=6.6,
                    pad=3.0,
                    fontweight="bold" if m in ("GT", "Multi-Scale Grid") else "normal",
                )

            ax_bot = fig.add_subplot(sub[1, c_idx])
            if m == "GT":
                ax_bot.axis("off")
                if r_idx == 3:
                    sm = plt.cm.ScalarMappable(cmap="magma", norm=plt.Normalize(vmin=0.0, vmax=0.45))
                    cax = ax_bot.inset_axes([0.04, 0.35, 0.92, 0.36])
                    cb = fig.colorbar(sm, cax=cax, orientation="horizontal")
                    cb.set_ticks([0.0, 0.45])
                    cb.set_ticklabels(["0", "0.45"])
                    cb.ax.tick_params(labelsize=5.0, length=1.5, pad=0.8)
                    ax_bot.text(0.5, 0.88, "FLIP", ha="center", va="bottom", fontsize=5.2, color="#333333")
                else:
                    ax_bot.text(0.5, 0.52, "8-View Mean\nFLIP / Nrm°", ha="center", va="center", fontsize=5.0, color="#555555")
            else:
                # Middle horizontal strip of FLIP error map for compact clarity
                f_crop = fmaps[m][y0 + ch // 3 : y0 + 2 * ch // 3, x0 : x0 + cw]
                ax_bot.imshow(f_crop, cmap="magma", vmin=0.0, vmax=0.45, aspect="auto", interpolation="nearest")
                ax_bot.set_xticks([])
                ax_bot.set_yticks([])
                for sp in ax_bot.spines.values():
                    sp.set_visible(True)
                    sp.set_linewidth(0.4)
                    sp.set_edgecolor("#444444")
                rec = q6[(mat_id, m)]
                flp = float(rec["flip_mean"])
                nrm = float(rec["normal_mae_deg"])
                ax_bot.text(
                    0.5,
                    0.5,
                    f"{flp:.3f} / {nrm:.1f}°",
                    transform=ax_bot.transAxes,
                    ha="center",
                    va="center",
                    fontsize=5.0,
                    color="white",
                    fontweight="bold",
                    bbox=dict(boxstyle="square,pad=0.08", facecolor="black", alpha=0.52, lw=0),
                )

    return _save_pdf(fig, repo_root / "paper" / "figures" / "fig3_qualitative.pdf", dpi=350)


def generate_fig4_pareto(repo_root: Path) -> Path:
    """Double-column 3-panel vector figure: (a) RD, (b) PSNR-FLIP disconnect, (c) 1080p Pareto + W inset."""
    apply_ieee_style()
    agg = aggregate_quality_by_model_bpp(repo_root)
    bench = load_bench_lookup(repo_root)
    q6_rows = [r for r in load_quality_rows(repo_root) if abs(float(r["target_bpp"]) - 6.0) < 1e-3]
    spearman = compute_spearman_summary(repo_root, bpp=6.0)
    width_ab = load_width_ablation_rows(repo_root)

    fig, axes = plt.subplots(1, 3, figsize=(7.16, 2.75), gridspec_kw={"wspace": 0.30})
    fig.subplots_adjust(bottom=0.27)

    # --- Panel (a): Rate-Distortion (bpp vs Relit FLIP) ---
    ax_a = axes[0]
    for m in NEURAL_MODELS_ORDER:
        st = MODEL_STYLE[m]
        xs = [1.5, 6.0, 12.0]
        ys = [agg[(m, b)]["flip_mean"] for b in xs]
        ax_a.plot(xs, ys, color=st["color"], marker=st["marker"], linestyle=st["ls"], lw=st["lw"], ms=4.3, label=st["short"])

    # ASTC-Var offline reference (2.67, 6.0, 10.67, 24.0)
    st_astc = MODEL_STYLE["ASTC-Var"]
    astc_x = [2.67, 6.0, 10.67, 24.0]
    astc_y = [agg[("ASTC-Var", b)]["flip_mean"] for b in astc_x]
    ax_a.plot(astc_x, astc_y, color=st_astc["color"], marker=st_astc["marker"], linestyle="-.", lw=1.3, ms=3.7, label=st_astc["short"])

    # BCn-Mip: solid 1.5->6.0, dashed 6.0->24.0 (explicitly denoting no 12 bpp power-of-two tier)
    st_bcn = MODEL_STYLE["BCn-Mip"]
    bcn_y15 = agg[("BCn-Mip", 1.5)]["flip_mean"]
    bcn_y60 = agg[("BCn-Mip", 6.0)]["flip_mean"]
    bcn_y24 = agg[("BCn-Mip", 24.0)]["flip_mean"]
    ax_a.plot([1.5, 6.0], [bcn_y15, bcn_y60], color=st_bcn["color"], marker="s", linestyle="-", lw=1.6, ms=4.0, label=st_bcn["short"])
    ax_a.plot([6.0, 24.0], [bcn_y60, bcn_y24], color=st_bcn["color"], marker="s", linestyle="--", lw=1.3, ms=4.0)
    ax_a.annotate("no 12 bpp\nmip tier", xy=(15.5, (bcn_y60 + bcn_y24) / 2 - 0.002), xytext=(18.5, 0.072),
                  fontsize=5.4, color="#333333", ha="center",
                  arrowprops=dict(arrowstyle="->", color="#555555", lw=0.6))

    ax_a.set_title("(a) Rate–Distortion (16-Mat Mean)", fontsize=7.6, fontweight="bold", pad=4)
    ax_a.set_xlabel("Effective Bitrate (bpp)", fontsize=7.2)
    ax_a.set_ylabel(r"8-View Relit FLIP $\downarrow$", fontsize=7.2)
    ax_a.set_xlim(0.5, 25.4)
    ax_a.set_ylim(0.012, 0.168)
    ax_a.set_xticks([1.5, 6, 12, 24])
    ax_a.grid(True, linestyle="--", alpha=0.35)

    # --- Panel (b): Albedo PSNR vs Relit FLIP Disconnect @ 6.00 bpp ---
    ax_b = axes[1]
    for cat in CATEGORY_ORDER:
        sub = [r for r in q6_rows if r["category"] == cat]
        xs = [float(r["albedo_psnr"]) for r in sub]
        ys = [float(r["flip_mean"]) for r in sub]
        ax_b.scatter(xs, ys, s=12, alpha=0.72, color=CATEGORY_COLORS[cat], edgecolors="white", linewidths=0.25, label=CATEGORY_LABELS[cat])

    # Highlight m15 BCn vs MS-Grid inversion example in clean upper-left space
    r_bcn_m15 = next(r for r in q6_rows if r["material_id"] == "m15_metal_plate" and r["model"] == "BCn-Mip")
    ax_b.annotate(
        "m15: BCn +3.3 dB Alb\nyet worse FLIP",
        xy=(float(r_bcn_m15["albedo_psnr"]), float(r_bcn_m15["flip_mean"])),
        xytext=(21.2, 0.136),
        fontsize=5.2,
        color="#222222",
        arrowprops=dict(arrowstyle="->", color="#444444", lw=0.65, connectionstyle="arc3,rad=-0.12"),
        bbox=dict(boxstyle="round,pad=0.18", facecolor="#FFFBEB", edgecolor="#D69E2E", lw=0.5),
    )

    n_nonsig = sum(1 for v in spearman.values() if v["p_value"] > 0.05)
    hg_rho = spearman["HashGrid"]["rho"]
    hg_p = spearman["HashGrid"]["p_value"]
    ax_b.text(
        0.03,
        0.04,
        f"Spearman @ 6 bpp:\n{n_nonsig}/8 methods $p>0.05$\nHashGrid: $\\rho={hg_rho:.2f}$ ($p={hg_p:.3f}$)",
        transform=ax_b.transAxes,
        fontsize=5.2,
        va="bottom",
        ha="left",
        bbox=dict(boxstyle="round,pad=0.20", facecolor="white", edgecolor="#CBD5E0", alpha=0.93, lw=0.6),
    )

    ax_b.set_title("(b) Texture vs. Shading @ 6.00 bpp", fontsize=7.6, fontweight="bold", pad=4)
    ax_b.set_xlabel("2D Albedo PSNR (dB)", fontsize=7.2)
    ax_b.set_ylabel(r"8-View Relit FLIP $\downarrow$", fontsize=7.2)
    ax_b.set_xlim(19.5, 49.0)
    ax_b.set_ylim(0.012, 0.165)
    ax_b.grid(True, linestyle="--", alpha=0.35)
    ax_b.legend(loc="upper right", fontsize=5.1, frameon=True, framealpha=0.90, handletextpad=0.2, borderpad=0.22)

    # --- Panel (c): 3D Hardware Pareto Frontier @ 6.00 bpp + W=16/32/64 Inset in lower-right ---
    ax_c = axes[2]
    ax_c.axvline(1.0, color="#2F855A", linestyle=":", lw=0.9, alpha=0.8)
    ax_c.text(0.84, 0.126, "1 ms", rotation=90, fontsize=5.4, color="#2F855A", ha="right", va="top")
    ax_c.axvline(16.67, color="#C53030", linestyle=":", lw=0.9, alpha=0.8)
    ax_c.text(14.0, 0.126, "60 FPS", rotation=90, fontsize=5.4, color="#C53030", ha="right", va="top")

    # Plot BCn-Mip 6 bpp (tmu)
    bcn_ms = bench[("BCn-Mip", 6.0, "tmu")]["vk_1080p_p50_ms"]
    bcn_flp = agg[("BCn-Mip", 6.0)]["flip_mean"]
    ax_c.scatter([bcn_ms], [bcn_flp], color="#222222", marker="s", s=30, zorder=5)
    ax_c.annotate("BCn", (bcn_ms, bcn_flp), xytext=(2, 5), textcoords="offset points", fontsize=5.3, color="#222222")

    # Plot scalar neural models @ 6.00 bpp
    offsets = {
        "Local 2D-RBF": (4, 2),
        "Grid-KAN": (4, 2),
        "Multi-Scale Grid": (3, -6),
        "HashGrid": (3, 3),
        "SIREN": (-36, -1),
        "Fourier-MLP": (-50, 1),
    }
    for m in NEURAL_MODELS_ORDER:
        st = MODEL_STYLE[m]
        ms_sc = bench[(m, 6.0, "scalar")]["vk_1080p_p50_ms"]
        flp_m = agg[(m, 6.0)]["flip_mean"]
        is_cv_capable = (m, 6.0, "coopvec") in bench
        ax_c.scatter(
            [ms_sc],
            [flp_m],
            color=st["color"],
            marker=st["marker"],
            s=34 if not is_cv_capable else 26,
            facecolors="none" if is_cv_capable else st["color"],
            edgecolors=st["color"],
            linewidths=1.1,
            zorder=5,
        )
        dx, dy = offsets[m]
        tag = "Sc" if is_cv_capable else st["short"]
        ax_c.annotate(tag, (ms_sc, flp_m), xytext=(dx, dy), textcoords="offset points", fontsize=4.9, color=st["color"])

    # Plot CoopVec leaps for Multi-Scale Grid and HashGrid with crisp non-overlapping combined labels
    for m, txt_off, lbl_txt in [
        ("Multi-Scale Grid", (-3, -12), "MS-Grid CV (13.1x)"),
        ("HashGrid", (-8, 7), "HashGrid CV (5.6x)"),
    ]:
        st = MODEL_STYLE[m]
        ms_sc = bench[(m, 6.0, "scalar")]["vk_1080p_p50_ms"]
        ms_cv = bench[(m, 6.0, "coopvec")]["vk_1080p_p50_ms"]
        flp_m = agg[(m, 6.0)]["flip_mean"]
        ax_c.scatter([ms_cv], [flp_m], color=st["color"], marker=st["marker"], s=40, zorder=6)
        ax_c.annotate(
            "",
            xy=(ms_cv * 1.15, flp_m),
            xytext=(ms_sc * 0.85, flp_m),
            arrowprops=dict(arrowstyle="-|>,head_length=0.35,head_width=0.2", color=st["color"], lw=1.15),
            zorder=4,
        )
        ax_c.annotate(
            lbl_txt,
            (ms_cv, flp_m),
            xytext=txt_off,
            textcoords="offset points",
            fontsize=5.0,
            fontweight="bold",
            color=st["color"],
        )

    ax_c.set_xscale("log")
    ax_c.set_xlim(0.08, 6500.0)
    ax_c.set_ylim(0.042, 0.130)
    ax_c.set_title("(c) 1080p Latency–Fidelity @ 6 bpp", fontsize=7.6, fontweight="bold", pad=4)
    ax_c.set_xlabel("1080p Vulkan P50 Latency (ms, log)", fontsize=7.2)
    ax_c.set_ylabel(r"8-View Relit FLIP $\downarrow$", fontsize=7.2)
    ax_c.grid(True, which="major", linestyle="--", alpha=0.35)

    # Inset cleanly placed in open lower-right quadrant (PH3-03 Rule 2: 4-mat aligned W=16/32/64)
    ax_in = inset_axes(ax_c, width="38%", height="34%", loc="lower right", borderpad=0.65)
    ws = [16, 32, 64]
    in_x = [width_ab[w]["coopvec_ms"] for w in ws]
    in_y = [width_ab[w]["flip_mean"] for w in ws]
    ax_in.plot(in_x, in_y, color="#0072B2", marker="o", lw=1.15, ms=3.2)
    for w, xw, yw in zip(ws, in_x, in_y):
        ax_in.annotate(f"W={w}", (xw, yw), xytext=(0, 3.2 if w != 32 else -7.5), textcoords="offset points", ha="center", fontsize=4.6, color="#0072B2", fontweight="bold")
    ax_in.set_title("MS-Grid CV (4-mat, ms)", fontsize=4.8, pad=1.5)
    ax_in.set_xlim(0.10, 0.49)
    ax_in.set_ylim(0.0442, 0.0486)
    ax_in.tick_params(labelsize=4.5, length=1.5, pad=0.8)
    ax_in.grid(True, linestyle=":", alpha=0.4)

    # Shared compact legend cleanly below all x-axis labels
    handles, labels = ax_a.get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.005),
        ncol=4,
        fontsize=6.2,
        frameon=False,
        columnspacing=1.0,
        handlelength=1.7,
    )

    return _save_pdf(fig, repo_root / "paper" / "figures" / "fig4_pareto.pdf", dpi=350)


def generate_fig5_categories(repo_root: Path) -> Path:
    """Single-column category-stratified Normal MAE & Relit FLIP breakdown @ 6.00 bpp."""
    apply_ieee_style()
    rows = [r for r in load_quality_rows(repo_root) if abs(float(r["target_bpp"]) - 6.0) < 1e-3]
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        grouped[(r["category"], r["model"])].append(r)

    plot_models = ["BCn-Mip", "ASTC-Var", "Fourier-MLP", "Local 2D-RBF", "Grid-KAN", "Multi-Scale Grid", "HashGrid"]
    n_m = len(plot_models)
    x = np.arange(len(CATEGORY_ORDER))
    bar_w = 0.80 / n_m

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(3.5, 2.85), sharex=True, gridspec_kw={"hspace": 0.14})

    for idx, m in enumerate(plot_models):
        st = MODEL_STYLE[m]
        offset = (idx - (n_m - 1) / 2.0) * bar_w
        nrm_vals = [float(np.mean([r["normal_mae_deg"] for r in grouped[(c, m)]])) for c in CATEGORY_ORDER]
        flp_vals = [float(np.mean([r["flip_mean"] for r in grouped[(c, m)]])) for c in CATEGORY_ORDER]
        ax1.bar(x + offset, nrm_vals, width=bar_w * 0.92, color=st["color"], label=st["short"], alpha=0.9)
        ax2.bar(x + offset, flp_vals, width=bar_w * 0.92, color=st["color"], alpha=0.9)

    ax1.set_ylabel(r"Normal MAE ($^\circ$) $\downarrow$", fontsize=7.0)
    ax1.grid(axis="y", linestyle="--", alpha=0.35)
    ax1.set_ylim(0, 8.8)

    ax2.set_ylabel(r"Relit FLIP $\downarrow$", fontsize=7.0)
    ax2.grid(axis="y", linestyle="--", alpha=0.35)
    ax2.set_ylim(0, 0.165)
    ax2.set_xticks(x)
    ax2.set_xticklabels(["Low-Rough\nMetal", "High-Freq\nHard", "Woven\nFabric", "Sharp-Edge\nMixed"], fontsize=6.5)

    handles, labels = ax1.get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.03),
        ncol=4,
        fontsize=5.6,
        frameon=False,
        columnspacing=0.65,
        handlelength=1.1,
    )

    return _save_pdf(fig, repo_root / "paper" / "figures" / "fig5_categories.pdf", dpi=350)


def generate_all_figures(repo_root: Path) -> list[Path]:
    return [
        generate_fig1_teaser(repo_root),
        generate_fig2_architecture(repo_root),
        generate_fig3_qualitative(repo_root),
        generate_fig4_pareto(repo_root),
        generate_fig5_categories(repo_root),
    ]
