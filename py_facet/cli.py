"""Unified non-interactive CLI for FACET (IR-03)."""

from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

import numpy as np
import torch

from py_facet.baselines.block_compress import run_all_block_baselines
from py_facet.data.prepare import run_prepare_all
from py_facet.export.facet_bin import write_export_manifest
from py_facet.metrics.evaluator import evaluate_phase1_baselines, evaluate_phase2_neural
from py_facet.models.budget import export_budget_audit_json
from py_facet.tools.setup_external_tools import setup_external_tools
from py_facet.training.losses import LOSS_NAME_TO_TAG
from py_facet.training.runner import run_phase2_from_config


def seed_everything(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def default_repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="py_facet.cli", description="FACET Benchmark CLI")
    parser.add_argument("--repo-root", type=Path, default=default_repo_root())
    parser.add_argument("--seed", type=int, default=42)

    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("setup-tools", help="Download and verify portable Compressonator CLI & astcenc")
    sub.add_parser("prepare", help="Download, normalize, and validate 16 CC0 PBR materials + 2 HDRIs")

    p_base = sub.add_parser("baselines", help="Run BCn-Mip and ASTC-Var block compression baselines")
    p_base.add_argument("--force", action="store_true", help="Re-encode even if cached artifacts exist")
    p_base.add_argument(
        "--materials",
        type=str,
        default=None,
        help="Optional comma-separated material_ids to scope --force re-encoding",
    )

    p_train = sub.add_parser("train", help="Train Phase 2 neural material representations from YAML config")
    p_train.add_argument("--config", type=Path, required=True, help="Path to YAML experiment config")
    p_train.add_argument("--force", action="store_true", help="Re-train even if valid .facet already exists")
    p_train.add_argument("--steps", type=int, default=None, help="Override training steps (e.g. 500 for smoke)")
    p_train.add_argument("--batch-size", type=int, default=None, help="Override micro-batch size")
    p_train.add_argument("--materials", type=str, default=None, help="Comma-separated material_ids filter")
    p_train.add_argument("--models", type=str, default=None, help="Comma-separated model names filter")
    p_train.add_argument("--bpps", type=str, default=None, help="Comma-separated bpp tiers filter (e.g. 6.0)")
    p_train.add_argument("--losses", type=str, default=None, help="Comma-separated loss names filter (TexMSE,PhysHybrid)")
    p_train.add_argument("--smoke", action="store_true", help="Write outputs under artifacts/smoke/ instead of production")

    p_export = sub.add_parser("export", help="Refresh export_manifest.json and Table I budget_audit.json")
    p_export.add_argument("--budget-audit", action="store_true", help="Also emit artifacts/budget_audit.json")

    p_eval = sub.add_parser("eval", help="Evaluate texture & shading metrics")
    p_eval.add_argument("--phase1", action="store_true", help="Evaluate Phase 1 block compression baselines")
    p_eval.add_argument("--phase2", action="store_true", help="Evaluate Phase 2 exported .facet neural models")

    p_p3 = sub.add_parser("phase3", help="Run Phase 3 Vulkan 1.4 parity verification, 1080p benchmarks, and SSOT CSV merge")
    p_p3.add_argument("--parity", action="store_true", help="Run TC-P3-01..05 Validation, negative, NFR-04, and Layer 1/2 parity")
    p_p3.add_argument("--bench", action="store_true", help="Run 3-round randomized 1080p vkCmdWriteTimestamp2 benchmark (TC-P3-06)")
    p_p3.add_argument("--merge", action="store_true", help="Merge Phase 1+2+3 into 33-col artifacts/metrics_summary.csv")
    p_p3.add_argument("--rounds", type=int, default=3, help="Benchmark rounds (default 3)")
    p_p3.add_argument("--cooldown", type=float, default=1.5, help="Inter-config cooldown seconds (default 1.5)")

    p_plot = sub.add_parser("plot", help="Generate Phase 4 publication figures, FR-18 HDRI showcase, and LaTeX tables")
    p_plot.add_argument("--all", action="store_true", help="Generate showcase renders, all figures (Fig. 1-5), and all tables (Table I-IV)")
    p_plot.add_argument("--figures", action="store_true", help="Generate paper/figures/fig{1..5}.pdf")
    p_plot.add_argument("--tables", action="store_true", help="Generate paper/tables/table{1..4}.tex")
    p_plot.add_argument("--showcase", action="store_true", help="Render FR-18 HDRI showcase spheres under artifacts/renders/showcase/")
    p_plot.add_argument("--force", action="store_true", help="Re-render cached showcase spheres")

    args = parser.parse_args(argv)
    seed_everything(args.seed)
    repo_root: Path = args.repo_root.resolve()

    if args.command == "setup-tools":
        setup_external_tools(repo_root)
        return 0
    if args.command == "prepare":
        manifest_path = run_prepare_all(repo_root)
        print(f"[prepare] Done -> {manifest_path}")
        return 0
    if args.command == "baselines":
        only_mats = {m.strip() for m in args.materials.split(",") if m.strip()} if args.materials else None
        artifacts = run_all_block_baselines(repo_root, force=args.force, only_materials=only_mats)
        print(f"[baselines] Completed {len(artifacts)} block-compressed artifacts.")
        return 0
    if args.command == "train":
        cfg_path = args.config if args.config.is_absolute() else (repo_root / args.config)
        only_mats = {m.strip() for m in args.materials.split(",") if m.strip()} if args.materials else None
        only_models = {m.strip() for m in args.models.split(",") if m.strip()} if args.models else None
        only_bpps = {float(b.strip()) for b in args.bpps.split(",") if b.strip()} if args.bpps else None
        only_losses = (
            {LOSS_NAME_TO_TAG[l.strip().lower()] for l in args.losses.split(",") if l.strip()}
            if args.losses
            else None
        )
        run_phase2_from_config(
            repo_root=repo_root,
            config_path=cfg_path,
            force=args.force,
            steps_override=args.steps,
            batch_size_override=args.batch_size,
            seed_override=args.seed,
            only_materials=only_mats,
            only_models=only_models,
            only_bpps=only_bpps,
            only_losses=only_losses,
            smoke=args.smoke,
        )
        return 0
    if args.command == "export":
        m_path = write_export_manifest(repo_root)
        print(f"[export] Manifest refreshed -> {m_path}")
        if args.budget_audit:
            b_path = repo_root / "artifacts" / "budget_audit.json"
            export_budget_audit_json(b_path)
            print(f"[export] Budget audit written -> {b_path}")
        return 0
    if args.command == "eval":
        ran = False
        if args.phase1:
            csv_path = evaluate_phase1_baselines(repo_root)
            print(f"[eval] Phase 1 baseline summary saved -> {csv_path}")
            ran = True
        if args.phase2:
            csv_path = evaluate_phase2_neural(repo_root)
            print(f"[eval] Phase 2 neural summary saved -> {csv_path}")
            ran = True
        if not ran:
            print("[eval] Specify --phase1 and/or --phase2.", file=sys.stderr)
            return 2
        return 0
    if args.command == "phase3":
        from py_facet.metrics.merge_phase3 import merge_phase3_to_ssot
        from py_facet.metrics.phase3_driver import run_phase3_benchmark, run_phase3_parity

        ran = False
        if args.parity:
            p_out = run_phase3_parity(repo_root)
            print(f"[phase3] Parity report saved -> {p_out}")
            ran = True
        if args.bench:
            b_out = run_phase3_benchmark(repo_root, rounds=args.rounds, cooldown_sec=args.cooldown)
            print(f"[phase3] Benchmark report saved -> {b_out}")
            ran = True
        if args.merge:
            m_out = merge_phase3_to_ssot(repo_root)
            print(f"[phase3] Merged 33-col SSOT CSV -> {m_out}")
            ran = True
        if not ran:
            print("[phase3] Specify --parity, --bench, and/or --merge.", file=sys.stderr)
            return 2
        return 0
    if args.command == "plot":
        from py_facet.plots import generate_all_figures, generate_all_tables, render_all_showcase_spheres

        ran = False
        if args.all or args.showcase:
            sph = render_all_showcase_spheres(repo_root, force=args.force)
            print(f"[plot] Rendered {len(sph)} FR-18 showcase spheres -> artifacts/renders/showcase/")
            ran = True
        if args.all or args.tables:
            tbls = generate_all_tables(repo_root)
            print(f"[plot] Generated {len(tbls)} LaTeX tables -> paper/tables/")
            ran = True
        if args.all or args.figures:
            figs = generate_all_figures(repo_root)
            print(f"[plot] Generated {len(figs)} publication PDFs -> paper/figures/")
            ran = True
        if not ran:
            print("[plot] Specify --all, --figures, --tables, and/or --showcase.", file=sys.stderr)
            return 2
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
