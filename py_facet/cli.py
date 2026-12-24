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
from py_facet.metrics.evaluator import evaluate_phase1_baselines
from py_facet.tools.setup_external_tools import setup_external_tools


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

    p_eval = sub.add_parser("eval", help="Evaluate texture & shading metrics")
    p_eval.add_argument("--phase1", action="store_true", help="Evaluate Phase 1 block compression baselines")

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
    if args.command == "eval":
        if args.phase1:
            csv_path = evaluate_phase1_baselines(repo_root)
            print(f"[eval] Phase 1 baseline summary saved -> {csv_path}")
            return 0
        print("[eval] Specify --phase1 for Phase 1 baseline evaluation.", file=sys.stderr)
        return 2
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
