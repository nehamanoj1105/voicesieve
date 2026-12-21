"""`voicesieve evaluate`: filter metrics vs. ground truth (+ downstream fine-tune)."""

from __future__ import annotations

import logging

from voicesieve.config import Config
from voicesieve.eval import filter_eval as fe
from voicesieve.pipeline import Paths, fingerprint
from voicesieve.shards import (
    atomic_write_json,
    atomic_write_parquet,
    read_parquet,
    stage_fingerprint,
)

log = logging.getLogger(__name__)


def evaluate(cfg: Config) -> dict:
    paths = Paths(cfg)
    df = fe.load_eval_frame(paths)
    t = cfg.classify.threshold
    sysd = fe.systems(df, t)
    results = {
        "n_rows": len(df),
        "corrupted_fraction": float((df["corruption"] != "none").mean()),
        "systems": {k: fe.confusion(df, v) for k, v in sysd.items()},
        "per_type_recall": {k: fe.per_type_recall(df, v) for k, v in sysd.items()},
        "type_counts": df["corruption"].value_counts().to_dict(),
        "quality_filter": fe.quality_filter_metrics(df, t),
        "dedup": fe.dedup_purity(df),
        "zero_shot_wer": fe.zero_shot_wer(df, sysd["pipeline_final"]),
        "leave_one_type_out": fe.leave_one_type_out(cfg, paths, df),
    }
    atomic_write_parquet(fe.reason_matrix(df).reset_index(names="corruption"),
                         paths.eval / "reason_matrix.parquet")  # fmt: skip
    keep_cols = ["id", "corruption", "expected_action", "action", "drop_reasons", "p_drop_logreg",
                 "p_drop_mlp", "heuristic_drop", "dup_cluster", "snr_db", "dnsmos_ovr", "wer",
                 "clipping_ratio", "speech_ratio", "duration_s", "trimmed_duration_s", "subset"]  # fmt: skip
    atomic_write_parquet(df[keep_cols], paths.eval / "decisions.parquet")
    for name, m in results["systems"].items():
        log.info("[eval] %-24s P=%.3f R=%.3f F1=%.3f clean-false-drop=%.3f",
                 name, m["precision"], m["recall"], m["f1"], m["clean_false_drop_rate"])  # fmt: skip
    sc_path = paths.stage("scribe") / "result.parquet"
    if sc_path.exists() and stage_fingerprint(paths.stage("scribe")) == fingerprint(cfg, "scribe"):
        results["scribe"] = fe.scribe_comparison(df, read_parquet(sc_path), cfg.heuristic.wer_max)
        for name, r in results["scribe"]["rules"].items():
            log.info("[eval] scribe %-13s weighted P=%.3f R=%.3f F1=%.3f", name,
                     r["weighted"]["precision"], r["weighted"]["recall"], r["weighted"]["f1"])  # fmt: skip
    if cfg.eval.finetune.enabled:
        from voicesieve.eval.downstream import run_downstream

        results["downstream"] = run_downstream(cfg, paths)
    if cfg.eval.probe.enabled:
        from voicesieve.eval.probe import run_probe

        results["probe"] = run_probe(cfg, paths)
    atomic_write_json(results, paths.eval / "results.json")
    return results
