import pandas as pd

from voicesieve import pipeline as P
from voicesieve.config import load_config
from voicesieve.executor import map_tasks, resolve_executor
from voicesieve.shards import atomic_write_parquet, ensure_stage_dir, shard_name

SPEC = P.StageSpec("fake", "tests.fake_stage", ("segment",), ("dataset",))


def _setup(cfg, tmp_path, monkeypatch, n_shards=3):
    log = tmp_path / "calls.log"
    monkeypatch.setenv("FAKE_STAGE_LOG", str(log))
    monkeypatch.setitem(P.STAGE_BY_NAME, "fake", SPEC)
    paths = P.Paths(cfg)
    for i in range(n_shards):
        atomic_write_parquet(
            pd.DataFrame({"id": [f"x{i}a", f"x{i}b"]}),
            paths.dataset_shards / f"{shard_name(i)}.parquet",
        )
    return paths, log


def _calls(log):
    return log.read_text().split() if log.exists() else []


def test_stage_runs_resumes_and_invalidates(cfg, tmp_path, monkeypatch):
    paths, log = _setup(cfg, tmp_path, monkeypatch)
    m = P.run_shard_stage(cfg, SPEC)
    assert m["clips"] == 6 and m["shards_run"] == 3 and m["clips_per_s"] > 0
    assert (paths.metrics / "fake.json").exists()
    # idempotent: nothing to do
    assert P.run_shard_stage(cfg, SPEC)["skipped"]
    assert len(_calls(log)) == 3
    # resume: a lost shard is recomputed, the others are not
    paths.stage_shard("fake", shard_name(1)).unlink()
    P.run_shard_stage(cfg, SPEC)
    assert _calls(log)[-1] == shard_name(1) and len(_calls(log)) == 4
    # config change in the stage's section invalidates everything
    cfg2 = cfg.model_copy(deep=True)
    cfg2.segment.vad_threshold = 0.6
    P.run_shard_stage(cfg2, SPEC)
    assert len(_calls(log)) == 7
    # unrelated section does not
    cfg3 = cfg2.model_copy(deep=True)
    cfg3.dedup.emb_knn = 3
    assert P.run_shard_stage(cfg3, SPEC)["skipped"]


def test_fingerprints_chain_downstream(cfg):
    a = {s.name: P.fingerprint(cfg, s.name) for s in P.STAGES}
    cfg2 = cfg.model_copy(deep=True)
    cfg2.transcript.model = "openai/whisper-tiny"
    b = {s.name: P.fingerprint(cfg2, s.name) for s in P.STAGES}
    changed = {k for k in a if a[k] != b[k]}
    assert changed == {"transcript", "dedup", "classify", "export", "scribe"}


def test_ensure_stage_dir(tmp_path):
    d = tmp_path / "s"
    assert ensure_stage_dir(d, "a") is False
    (d / "shard-00000.parquet").write_text("x")
    assert ensure_stage_dir(d, "a") is True
    assert ensure_stage_dir(d, "b") is False and not (d / "shard-00000.parquet").exists()


def _square(x):
    return x * x


def test_process_executor_and_resolution():
    assert sorted(map_tasks(_square, [(i,) for i in range(5)], "process", 2)) == [0, 1, 4, 9, 16]
    assert resolve_executor("auto", 1) == "serial"


def test_config_overrides(tmp_path):
    p = tmp_path / "c.yaml"
    p.write_text("seed: 3\nexecution:\n  num_workers: 2\n")
    cfg = load_config(p, ["execution.num_workers=7", "classify.model=mlp"])
    assert cfg.seed == 3 and cfg.execution.num_workers == 7 and cfg.classify.model == "mlp"


def test_operational_knobs_do_not_invalidate_scribe(cfg):
    a = P.fingerprint(cfg, "scribe")
    cfg2 = cfg.model_copy(deep=True)
    cfg2.scribe.enabled, cfg2.scribe.max_cost_usd, cfg2.scribe.concurrency = True, 5.0, 8
    assert P.fingerprint(cfg2, "scribe") == a
    cfg2.scribe.model_id = "scribe_v2"
    assert P.fingerprint(cfg2, "scribe") != a
