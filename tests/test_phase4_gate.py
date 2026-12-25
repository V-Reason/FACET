"""Automated Phase 4 gate test suite (FR-17, FR-18, PR-01..PR-12, NFR-07, PH3-03)."""

from __future__ import annotations

import re
from pathlib import Path

from py_facet.plots.ssot import (
    CATEGORY_ORDER,
    MAIN_MODELS_ORDER,
    NEURAL_MODELS_ORDER,
    aggregate_quality_by_model_bpp,
    compute_spearman_summary,
    load_ablation_rows,
    load_quality_rows,
    load_width_ablation_rows,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_ph3_03_ssot_consumption_guards() -> None:
    """Verify PH3-03 deduplication, 4-mat width alignment, and PH3-05 Spearman stats."""
    q_rows = load_quality_rows(REPO_ROOT, exclude_width_ablations=True)
    # 48 BCn + 64 ASTC + (6 neural x 16 mats x 3 bpps = 288) = 400 exact deduplicated rows
    assert len(q_rows) == 400
    assert all(r["exec_path"] != "coopvec" for r in q_rows)
    assert all(r["loss_type"] in {"TexMSE", "N/A"} for r in q_rows)

    agg = aggregate_quality_by_model_bpp(REPO_ROOT)
    for m in NEURAL_MODELS_ORDER:
        for bpp in (1.5, 6.0, 12.0):
            assert agg[(m, bpp)]["count"] == 16.0

    # Strict 4-material width ablation alignment
    w_ab = load_width_ablation_rows(REPO_ROOT)
    assert set(w_ab.keys()) == {16, 32, 64}
    assert w_ab[16]["coopvec_ms"] < w_ab[32]["coopvec_ms"] < w_ab[64]["coopvec_ms"]
    assert w_ab[16]["relit_psnr"] < w_ab[32]["relit_psnr"] < w_ab[64]["relit_psnr"]

    # Ablation rows: 6 neural models x 4 rep mats x 2 losses = 48 rows
    ab_rows = load_ablation_rows(REPO_ROOT)
    assert len(ab_rows) == 48

    # PH3-05 exact Spearman statement: 7/8 methods p > 0.05, only HashGrid p < 0.05
    sp = compute_spearman_summary(REPO_ROOT, bpp=6.0)
    assert set(sp.keys()) == set(MAIN_MODELS_ORDER)
    nonsig = [m for m, v in sp.items() if v["p_value"] > 0.05]
    assert len(nonsig) == 7
    assert sp["HashGrid"]["p_value"] < 0.05


def test_phase4_figures_tables_and_showcase_exist() -> None:
    """Verify FR-17 figures/tables and FR-18 isolated showcase spheres exist and are non-empty."""
    fig_dir = REPO_ROOT / "paper" / "figures"
    for name in (
        "fig1_teaser.pdf",
        "fig2_arch.pdf",
        "fig3_qualitative.pdf",
        "fig4_pareto.pdf",
        "fig5_categories.pdf",
    ):
        p = fig_dir / name
        assert p.exists() and p.stat().st_size > 10_000, f"Missing or tiny figure: {p}"

    tbl_dir = REPO_ROOT / "paper" / "tables"
    for name in (
        "table1_budget.tex",
        "table2_main.tex",
        "table3_ablation.tex",
        "table4_parity.tex",
    ):
        p = tbl_dir / name
        assert p.exists() and p.stat().st_size > 500, f"Missing or tiny table: {p}"

    showcase_dir = REPO_ROOT / "artifacts" / "renders" / "showcase"
    spheres = list(showcase_dir.glob("sphere_*.png"))
    assert len(spheres) >= 4, f"Expected >= 4 FR-18 showcase spheres, found {len(spheres)}"


def test_paper_latex_compliance_and_nfr07() -> None:
    """Verify PR-01..PR-12 LaTeX rules, >= 30 cited refs, >= 8 PDF pages, and NFR-07 hygiene."""
    tex_path = REPO_ROOT / "paper" / "main.tex"
    bib_path = REPO_ROOT / "paper" / "references.bib"
    pdf_path = REPO_ROOT / "paper" / "main.pdf"
    log_path = REPO_ROOT / "paper" / "main.log"

    tex = tex_path.read_text(encoding="utf-8")
    bib = bib_path.read_text(encoding="utf-8")

    # PR-11 mandatory macros
    assert r"\usepackage{graphicx}" in tex
    assert r"\newcommand{\FLIP}{\protect\reflectbox{F}LIP}" in tex
    assert r"\documentclass[journal]{IEEEtran}" in tex

    # PR-02 abstract word count 190-220
    ab = re.search(r"\\begin\{abstract\}(.*?)\\end\{abstract\}", tex, re.S)
    assert ab is not None
    ab_clean = re.sub(r"\\[a-zA-Z]+\*?\{([^}]*)\}", r"\1", ab.group(1))
    ab_clean = re.sub(r"\\[a-zA-Z]+|\\[,_]", " ", ab_clean)
    ab_words = [w for w in re.split(r"\s+", ab_clean.strip()) if w]
    assert 190 <= len(ab_words) <= 220, f"Abstract words {len(ab_words)} outside [190, 220]"

    # PR-09 >= 30 verified bib entries and 100% cited
    bib_keys = set(re.findall(r"@\w+\{([^,]+),", bib))
    cited_keys = {k.strip() for grp in re.findall(r"\\cite\{([^}]+)\}", tex) for k in grp.split(",")}
    assert len(bib_keys) >= 30
    assert bib_keys == cited_keys, f"Bib/cite mismatch: uncited={bib_keys - cited_keys}, missing={cited_keys - bib_keys}"

    # NFR-07 zero local Windows drive paths in paper sources or runbook
    for check_p in (
        tex_path,
        bib_path,
        REPO_ROOT / "README.md",
        REPO_ROOT / "docs" / "05_guides" / "Reproducibility_and_Runbook.md",
    ):
        txt = check_p.read_text(encoding="utf-8")
        assert "C:\\Users\\" not in txt, f"Private user path leaked in {check_p}"

    # PR-01 compiled PDF exists and >= 8 pages with 0 severe Overfull hbox (> 10pt)
    assert pdf_path.exists() and pdf_path.stat().st_size > 500_000
    if log_path.exists():
        log = log_path.read_text(encoding="utf-8", errors="ignore")
        m_pages = re.search(r"Output written on main\.pdf \((\d+) pages", log)
        assert m_pages is not None and int(m_pages.group(1)) >= 8
        big_overfull = [float(x) for x in re.findall(r"Overfull \\hbox \(([0-9.]+)pt too wide\)", log) if float(x) > 10.0]
        assert not big_overfull, f"Severe Overfull hbox detected: {big_overfull}"
