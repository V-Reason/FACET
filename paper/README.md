# FACET IEEE Transactions Paper Workspace

Self-contained LaTeX source for the single-author IEEE Transactions manuscript:

> **FACET: Benchmarking Inductive Biases and Shader Co-Design of Compact Neural Representations for Relightable PBR Materials**  
> Yushan Zhou — College of Software, Jilin University, Changchun, China

## Directory Contents

- `main.tex`: IEEE Transactions (`journal` two-column) manuscript adhering to one-sentence-per-line formatting (`PR-11`).
- `references.bib`: 36 verified CCF-A / SIGGRAPH / NeurIPS / ICLR / CVPR / EGSR / HPG / Khronos bibliography entries (`PR-09`).
- `IEEEtran.cls` & `IEEEtran.bst`: Bundled official IEEE Transactions class and bibliography style for zero-dependency compilation.
- `figures/`: Publication PDFs (`fig1_teaser.pdf`–`fig5_categories.pdf`) generated from `artifacts/` SSOT via `uv run python -m py_facet.cli plot --figures`.
- `tables/`: Auto-formatted `booktabs` LaTeX tables (`table1_budget.tex`–`table4_parity.tex`) generated via `uv run python -m py_facet.cli plot --tables`.

## Building Locally (TeX Live 2026)

```powershell
cd paper
latexmk -pdf -interaction=nonstopmode main.tex
```

To clean auxiliary files while keeping `main.pdf`:

```powershell
latexmk -c
```

## Overleaf Compatibility

`main.tex` uses only standard core LaTeX packages (`amsmath`, `amssymb`, `array`, `booktabs`, `cite`, `graphicx`, `microtype`, `url`, `xcolor`, `hyperref`), core `cmtt` monospace, the mandatory `\newcommand{\FLIP}{\protect\reflectbox{F}LIP}` macro, and `\IEEEtriggeratref` column balancing. Zip and upload the entire `paper/` directory to Overleaf (`pdfLaTeX` compiler) for bit-for-bit equivalent output.
