"""Stage registry and runner.

Two kinds of stages:

* **shard** stages are embarrassingly parallel maps: ``process_shard(shard_id, cfg, paths)``
  returns one DataFrame per input shard (ingest, segment, quality, transcript).
* **global** stages need a view across shards: ``run(cfg, paths) -> dict`` (dedup, classify,
  export). At scale these become shuffle/reduce steps (see README "scaling").

Each stage's fingerprint = hash(stage name, code version, its config sections, upstream
fingerprints), so edits invalidate exactly the affected suffix of the DAG.
"""

from __future__ import annotations

import hashlib
import importlib
import logging
import os
import time
from dataclasses import dataclass
from pathlib import Path

from voicesieve import executor as ex
from voicesieve.config import Config
from voicesieve.shards import (
    atomic_write_json,
    atomic_write_parquet,
    ensure_stage_dir,
    list_shards,
    read_parquet,
)

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class StageSpec:
    name: str
    module: str
    sections: tuple[str, ...]
    upstream: tuple[str, ...]
    kind: str = "shard"  # shard | global
    gpu: bool = False
    version: int = 1
    optional: bool = False  # runs only when cfg.<name>.enabled


STAGES: list[StageSpec] = [
    StageSpec("ingest", "voicesieve.stages.ingest", ("ingest",), ("dataset",)),
    StageSpec("segment", "voicesieve.stages.segment", ("segment",), ("ingest",)),
    StageSpec("quality", "voicesieve.stages.quality", ("quality",), ("segment",)),
    StageSpec(
        "transcript", "voicesieve.stages.transcript", ("transcript",), ("segment",), gpu=True
    ),
    StageSpec("fingerprint", "voicesieve.stages.fingerprint", ("fingerprint",), ("segment",)),
    # v2: fixed keeper assignment; v3: energy-envelope near-dup method
    StageSpec(
        "dedup",
        "voicesieve.stages.dedup",
        ("dedup",),
        ("quality", "transcript", "fingerprint"),
        "global",
        version=3,
    ),
    StageSpec(
        "classify",
        "voicesieve.stages.classify",
        ("classify", "heuristic"),
        ("dedup",),
        "global",
    ),
    StageSpec("export", "voicesieve.stages.export", (), ("classify",), "global"),
    # evaluation-side check, outside the curation DAG: nothing downstream depends on it
    StageSpec(
        "scribe", "voicesieve.stages.scribe", ("scribe",), ("transcript",), "global", optional=True
    ),
]
STAGE_BY_NAME = {s.name: s for s in STAGES}


class Paths:
    """Resolved locations for a config."""

    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.dataset = cfg.dataset_dir
        self.dataset_shards = self.dataset / "shards"
        self.labels = self.dataset / "labels.parquet"
        self.heldout = self.dataset / "heldout"
        self.run = cfg.paths.run_dir
        self.metrics = self.run / "metrics"
        self.eval = self.run / "eval"
        self.report = self.run / "report"

    def stage(self, name: str) -> Path:
        return self.run / "stages" / name

    def stage_shard(self, name: str, shard_id: str) -> Path:
        return self.stage(name) / f"{shard_id}.parquet"


def fingerprint(cfg: Config, name: str, _memo: dict | None = None) -> str:
    if name == "dataset":
        return cfg.hash_sections("data", "corrupt", "seed")
    spec = STAGE_BY_NAME[name]
    h = hashlib.sha256()
    h.update(f"{spec.name}:v{spec.version}".encode())
    h.update(cfg.hash_sections(*spec.sections).encode() if spec.sections else b"")
    for up in spec.upstream:
        h.update(fingerprint(cfg, up).encode())
    return h.hexdigest()


# ----------------------------------------------------------------------------- shard stages


def _shard_worker(stage_name: str, shard_id: str, cfg_json: str) -> dict:
    """Top-level (picklable) task: compute one shard of one stage and write it atomically."""
    cfg = Config.model_validate_json(cfg_json)
    paths = Paths(cfg)
    spec = STAGE_BY_NAME[stage_name]
    mod = importlib.import_module(spec.module)
    t0 = time.perf_counter()
    df = mod.process_shard(shard_id, cfg, paths)
    seconds = time.perf_counter() - t0
    atomic_write_parquet(df, paths.stage_shard(stage_name, shard_id))
    if "duration_s" in df:
        audio_s = float(df["duration_s"].sum())
    else:
        audio_s = float(
            read_parquet(paths.stage_shard("ingest", shard_id), ["duration_s"])["duration_s"].sum()
        )
    return {
        "shard": shard_id,
        "clips": len(df),
        "audio_s": audio_s,
        "seconds": seconds,
        "pid": os.getpid(),
    }


def run_shard_stage(cfg: Config, spec: StageSpec) -> dict:
    paths = Paths(cfg)
    out_dir = paths.stage(spec.name)
    ensure_stage_dir(out_dir, fingerprint(cfg, spec.name))
    all_shards = list_shards(paths.dataset_shards)
    done = set(list_shards(out_dir))
    todo = [s for s in all_shards if s not in done]
    if not todo:
        log.info("[%s] up to date (%d shards)", spec.name, len(all_shards))
        return {"stage": spec.name, "skipped": True}

    mod = importlib.import_module(spec.module)
    if hasattr(mod, "prepare_resources"):  # e.g. model downloads, done once on the driver
        mod.prepare_resources(cfg)
    kind = ex.resolve_executor(cfg.execution.executor, cfg.execution.num_workers)
    if spec.gpu and kind == "process":
        kind = "serial"
    workers = 1 if (spec.gpu or kind == "serial") else min(cfg.execution.num_workers, len(todo))
    log.info(
        "[%s] %d/%d shards to run on %s x%d", spec.name, len(todo), len(all_shards), kind, workers
    )

    cfg_json = cfg.model_dump_json()
    t0 = time.perf_counter()
    per_shard = []
    for i, res in enumerate(
        ex.map_tasks(
            _shard_worker,
            [(spec.name, s, cfg_json) for s in todo],
            executor=kind,
            num_workers=workers,
            gpu=spec.gpu,
        ),
        1,
    ):
        per_shard.append(res)
        log.info(
            "[%s] %s done (%d/%d) %d clips in %.1fs",
            spec.name, res["shard"], i, len(todo), res["clips"], res["seconds"],
        )  # fmt: skip
    wall = time.perf_counter() - t0
    metrics = summarize(spec.name, per_shard, wall, kind, workers, len(all_shards) - len(todo))
    atomic_write_json(metrics, paths.metrics / f"{spec.name}.json")
    log.info(
        "[%s] %d clips, %.2f h audio in %.1fs -> %.1f clips/s, %.0fx realtime",
        spec.name, metrics["clips"], metrics["audio_hours"], wall,
        metrics["clips_per_s"], metrics["x_realtime"],
    )  # fmt: skip
    return metrics


def summarize(name, per_shard, wall, kind, workers, skipped) -> dict:
    clips = sum(r["clips"] for r in per_shard)
    audio_s = sum(r["audio_s"] for r in per_shard)
    busy = sum(r["seconds"] for r in per_shard)
    return {
        "stage": name,
        "executor": kind,
        "workers": workers,
        "shards_run": len(per_shard),
        "shards_skipped": skipped,
        "clips": clips,
        "audio_hours": audio_s / 3600,
        "wall_s": wall,
        "task_s": busy,
        "clips_per_s": clips / wall if wall else 0.0,
        "clips_per_s_per_worker": clips / busy if busy else 0.0,
        "x_realtime": audio_s / wall if wall else 0.0,
        "parallel_efficiency": busy / (wall * workers) if wall and workers else 0.0,
    }


# ---------------------------------------------------------------------------- global stages


def run_global_stage(cfg: Config, spec: StageSpec) -> dict:
    paths = Paths(cfg)
    out_dir = paths.stage(spec.name)
    reusable = ensure_stage_dir(out_dir, fingerprint(cfg, spec.name))
    if reusable and (out_dir / "_DONE").exists():
        log.info("[%s] up to date", spec.name)
        return {"stage": spec.name, "skipped": True}
    mod = importlib.import_module(spec.module)
    t0 = time.perf_counter()
    info = mod.run(cfg, paths) or {}
    wall = time.perf_counter() - t0
    if info.get("skipped"):  # e.g. missing API key: leave no _DONE so a later run retries
        return {"stage": spec.name, "skipped": True}
    clips = int(info.get("clips", 0))
    metrics = {
        "stage": spec.name,
        "executor": "driver",
        "workers": 1,
        "clips": clips,
        "audio_hours": float(info.get("audio_hours", 0.0)),
        "wall_s": wall,
        "clips_per_s": clips / wall if wall else 0.0,
        "x_realtime": float(info.get("audio_hours", 0.0)) * 3600 / wall if wall else 0.0,
        **{k: v for k, v in info.items() if k not in {"clips", "audio_hours"}},
    }
    atomic_write_json(metrics, paths.metrics / f"{spec.name}.json")
    (out_dir / "_DONE").touch()
    log.info("[%s] done in %.1fs", spec.name, wall)
    return metrics


def run_pipeline(cfg: Config, stages: list[str] | None = None) -> list[dict]:
    from voicesieve.data.prepare import prepare

    prepare(cfg)
    selected = stages or [s.name for s in STAGES]
    unknown = set(selected) - set(STAGE_BY_NAME)
    if unknown:
        raise ValueError(f"unknown stages: {sorted(unknown)}")
    results = []
    try:
        for spec in STAGES:
            if spec.name not in selected:
                continue
            if spec.optional and not getattr(cfg, spec.name).enabled:
                log.info("[%s] disabled (set %s.enabled=true)", spec.name, spec.name)
                continue
            runner = run_shard_stage if spec.kind == "shard" else run_global_stage
            results.append(runner(cfg, spec))
    finally:
        ex.shutdown()
    return results
