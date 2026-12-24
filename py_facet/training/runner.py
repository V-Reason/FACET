"""Resumable YAML-driven Phase 2 batch runner (IR-03, CR-01)."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from py_facet.export.facet_bin import FacetFormatError, verify_facet_file, write_export_manifest
from py_facet.models import canonicalize_model_name
from py_facet.training.losses import LOSS_NAME_TO_TAG, LOSS_TAG_TO_NAME
from py_facet.training.trainer import TrainRunResult, make_run_id, train_single_run


@dataclass(frozen=True)
class PlannedRun:
    material_id: str
    category: str
    canonical_npz: Path
    model_name: str
    target_bpp: float
    loss_tag: int
    mlp_hidden_dim: int | None = None

    @property
    def run_id(self) -> str:
        return make_run_id(
            self.material_id,
            self.model_name,
            self.target_bpp,
            self.loss_tag,
            mlp_hidden_dim=self.mlp_hidden_dim,
        )


def expand_runs_from_config(
    repo_root: Path,
    cfg: dict[str, Any],
    *,
    only_materials: set[str] | None = None,
    only_models: set[str] | None = None,
    only_bpps: set[float] | None = None,
    only_losses: set[int] | None = None,
) -> list[PlannedRun]:
    manifest = json.loads((repo_root / "assets" / "manifest.json").read_text(encoding="utf-8"))
    mat_by_id = {m["material_id"]: m for m in manifest["materials"]}
    all_mat_ids = [m["material_id"] for m in manifest["materials"]]

    canon_model_filter = {canonicalize_model_name(m) for m in only_models} if only_models else None
    planned: list[PlannedRun] = []
    seen_ids: set[str] = set()

    for suite in cfg.get("suites", []):
        mat_ids = all_mat_ids if suite.get("materials") == "all" else list(suite["materials"])
        models = [canonicalize_model_name(m) for m in suite["models"]]
        bpps = [float(b) for b in suite["bpps"]]
        loss_tag = LOSS_NAME_TO_TAG[str(suite["loss"]).strip().lower()]
        w_override = suite.get("mlp_hidden_dim", None)
        if w_override is not None:
            w_override = int(w_override)

        for mat_id in mat_ids:
            if only_materials and mat_id not in only_materials:
                continue
            mat_rec = mat_by_id[mat_id]
            for m_name in models:
                if canon_model_filter and m_name not in canon_model_filter:
                    continue
                for bpp in bpps:
                    if only_bpps and not any(abs(bpp - b) < 1e-3 for b in only_bpps):
                        continue
                    if only_losses is not None and loss_tag not in only_losses:
                        continue
                    pr = PlannedRun(
                        material_id=mat_id,
                        category=mat_rec["category"],
                        canonical_npz=repo_root / mat_rec["canonical_npz"],
                        model_name=m_name,
                        target_bpp=bpp,
                        loss_tag=loss_tag,
                        mlp_hidden_dim=w_override,
                    )
                    if pr.run_id not in seen_ids:
                        seen_ids.add(pr.run_id)
                        planned.append(pr)
    return planned


def _is_completed_and_valid(repo_root: Path, run_id: str, out_subdir: str | None) -> bool:
    if out_subdir:
        facet_path = repo_root / "artifacts" / out_subdir / "models" / f"{run_id}.facet"
        meta_path = repo_root / "artifacts" / out_subdir / "runs" / run_id / "meta.json"
    else:
        facet_path = repo_root / "artifacts" / "models" / f"{run_id}.facet"
        meta_path = repo_root / "artifacts" / "runs" / run_id / "meta.json"
    if not (facet_path.exists() and meta_path.exists()):
        return False
    try:
        verify_facet_file(facet_path)
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        return meta.get("run_id") == run_id and "relit_psnr_facet" in meta
    except (FacetFormatError, ValueError, OSError):
        return False


def run_phase2_from_config(
    repo_root: Path,
    config_path: Path,
    *,
    force: bool = False,
    steps_override: int | None = None,
    batch_size_override: int | None = None,
    seed_override: int | None = None,
    only_materials: set[str] | None = None,
    only_models: set[str] | None = None,
    only_bpps: set[float] | None = None,
    only_losses: set[int] | None = None,
    smoke: bool = False,
) -> list[dict[str, Any]]:
    cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    steps = int(steps_override if steps_override is not None else cfg.get("steps", 5000))
    batch_size = int(batch_size_override if batch_size_override is not None else cfg.get("batch_size", 65536))
    seed = int(seed_override if seed_override is not None else cfg.get("seed", 42))
    out_subdir = "smoke" if smoke else None

    planned = expand_runs_from_config(
        repo_root,
        cfg,
        only_materials=only_materials,
        only_models=only_models,
        only_bpps=only_bpps,
        only_losses=only_losses,
    )
    total = len(planned)
    print(f"[train] Planned {total} runs (steps={steps}, batch={batch_size}, seed={seed}, smoke={smoke})")

    results: list[dict[str, Any]] = []
    skipped = 0
    executed = 0
    t_batch = time.perf_counter()

    for idx, pr in enumerate(planned, 1):
        if not force and _is_completed_and_valid(repo_root, pr.run_id, out_subdir):
            skipped += 1
            meta_p = (
                repo_root / "artifacts" / out_subdir / "runs" / pr.run_id / "meta.json"
                if out_subdir
                else repo_root / "artifacts" / "runs" / pr.run_id / "meta.json"
            )
            results.append(json.loads(meta_p.read_text(encoding="utf-8")))
            continue

        res: TrainRunResult = train_single_run(
            repo_root=repo_root,
            material_id=pr.material_id,
            category=pr.category,
            canonical_npz=pr.canonical_npz,
            model_name=pr.model_name,
            target_bpp=pr.target_bpp,
            loss_tag=pr.loss_tag,
            mlp_hidden_dim=pr.mlp_hidden_dim,
            steps=steps,
            batch_size=batch_size,
            seed=seed,
            out_subdir=out_subdir,
        )
        executed += 1
        results.append(res.to_dict())
        elapsed = time.perf_counter() - t_batch
        avg_s = elapsed / executed
        remaining = total - idx
        eta_min = (remaining * avg_s) / 60.0
        print(
            f"[{idx:03d}/{total:03d}] {res.run_id} | {LOSS_TAG_TO_NAME[res.loss_tag]} | "
            f"{res.train_sec:.1f}s | VRAM {res.peak_vram_mib:.0f}MiB | "
            f"Relit {res.relit_psnr_facet:.2f}dB (STE drop {res.ste_psnr_drop_db:+.3f}dB) | "
            f"ETA {eta_min:.1f}m",
            flush=True,
        )

    if not smoke:
        manifest_path = write_export_manifest(repo_root)
        print(f"[train] Export manifest refreshed -> {manifest_path}")
    print(f"[train] Done: total={total}, executed={executed}, skipped={skipped}, wall={(time.perf_counter()-t_batch)/60.0:.2f}m")
    return results
