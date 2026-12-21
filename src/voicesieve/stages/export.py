"""Stage 7 - export: curated manifest + data card.

The manifest references audio by (shard, id) plus trim offsets instead of copying audio: in a
large deployment the curated set is a *view* over immutable ingested shards in object storage,
so re-curating with new thresholds never rewrites audio.
"""

from __future__ import annotations

import logging
from datetime import UTC, datetime

import numpy as np
import pandas as pd

from voicesieve import __version__
from voicesieve.config import Config
from voicesieve.features import add_derived, load_features
from voicesieve.shards import atomic_write_json, atomic_write_parquet, read_parquet

log = logging.getLogger(__name__)

MANIFEST_COLS = [
    "id", "shard", "text", "speaker_id", "subset", "action", "trim_start", "trim_end",
    "trimmed_duration_s", "snr_db", "dnsmos_ovr", "wer", "p_drop",
]  # fmt: skip


def _dist(s: pd.Series) -> dict:
    s = pd.to_numeric(s, errors="coerce").dropna()
    if s.empty:
        return {}
    q = s.quantile([0.05, 0.25, 0.5, 0.75, 0.95])
    return {"mean": float(s.mean()), **{f"p{int(k * 100)}": float(v) for k, v in q.items()}}


def build_card(df: pd.DataFrame, cfg: Config) -> dict:
    kept = df[df["action"] != "drop"]
    reason_rows = df.loc[df["action"] == "drop", "drop_reasons"].str.split(";").explode()
    reason_rows = reason_rows.str.replace(r"\[.*\]", "", regex=True)
    reason_hours = {}
    for reason in reason_rows.unique():
        ids = df.loc[df["drop_reasons"].str.contains(reason, regex=False), "duration_s"]
        reason_hours[reason] = float(ids.sum() / 3600)
    metrics = ["trimmed_duration_s", "snr_db", "dnsmos_ovr", "wer", "speech_ratio"]
    return {
        "name": "voicesieve curated LibriSpeech-dev (dirty) set",
        "created": datetime.now(UTC).isoformat(timespec="seconds"),
        "voicesieve_version": __version__,
        "config_fingerprint": cfg.hash_sections(*cfg.model_fields)[:16],
        "decision_rule": f"{cfg.classify.decision} ({cfg.classify.model}, t={cfg.classify.threshold})",
        "input": {
            "clips": len(df),
            "hours": float(df["duration_s"].sum() / 3600),
            "speakers": int(df["speaker_id"].nunique()),
        },
        "output": {
            "clips": len(kept),
            "hours": float(kept["trimmed_duration_s"].sum() / 3600),
            "speakers": int(kept["speaker_id"].nunique()),
            "trimmed_clips": int((kept["action"] == "trim").sum()),
            "hours_removed_by_trimming": float(
                (kept["duration_s"] - kept["trimmed_duration_s"]).sum() / 3600
            ),
        },
        "removed": {
            "clips": int((df["action"] == "drop").sum()),
            "by_reason_clips": reason_rows.value_counts().to_dict(),
            "by_reason_hours": reason_hours,
        },
        "distributions": {
            "before": {m: _dist(df[m]) for m in metrics},
            "after": {m: _dist(kept[m]) for m in metrics},
        },
        "per_subset": {
            s: {"in": int((df["subset"] == s).sum()), "kept": int((kept["subset"] == s).sum())}
            for s in sorted(df["subset"].unique())
        },
    }


def card_markdown(card: dict) -> str:
    i, o, r = card["input"], card["output"], card["removed"]
    lines = [
        f"# Data card: {card['name']}",
        "",
        f"- created: {card['created']}  |  voicesieve {card['voicesieve_version']}  |  config `{card['config_fingerprint']}`",
        f"- decision rule: {card['decision_rule']}",
        "",
        "| | clips | hours | speakers |",
        "|---|---:|---:|---:|",
        f"| input | {i['clips']} | {i['hours']:.2f} | {i['speakers']} |",
        f"| curated | {o['clips']} | {o['hours']:.2f} | {o['speakers']} |",
        "",
        f"{o['trimmed_clips']} clips were repaired by trimming edge silence "
        f"({o['hours_removed_by_trimming'] * 60:.1f} min of silence removed).",
        "",
        "## Removal reasons (a clip can have several)",
        "",
        "| reason | clips | hours |",
        "|---|---:|---:|",
    ]
    for k, v in sorted(r["by_reason_clips"].items(), key=lambda kv: -kv[1]):
        lines.append(f"| {k} | {v} | {r['by_reason_hours'].get(k, 0):.2f} |")
    lines += [
        "",
        "## Distributions (median [p5, p95])",
        "",
        "| metric | before | after |",
        "|---|---|---|",
    ]
    for m, b in card["distributions"]["before"].items():
        a = card["distributions"]["after"].get(m, {})
        if b and a:
            lines.append(
                f"| {m} | {b['p50']:.2f} [{b['p5']:.2f}, {b['p95']:.2f}] "
                f"| {a['p50']:.2f} [{a['p5']:.2f}, {a['p95']:.2f}] |"
            )
    return "\n".join(lines) + "\n"


def run(cfg: Config, paths) -> dict:
    df = add_derived(load_features(paths))
    res = read_parquet(paths.stage("classify") / "result.parquet")
    df = df.merge(res, on="id", how="left", validate="one_to_one")
    df["p_drop"] = df[f"p_drop_{cfg.classify.model}"]
    out = paths.stage("export")
    manifest = df.loc[df["action"] != "drop", MANIFEST_COLS].sort_values("id")
    atomic_write_parquet(manifest, out / "curated_manifest.parquet")
    manifest.to_json(out / "curated_manifest.jsonl", orient="records", lines=True)
    removed = df.loc[df["action"] == "drop", ["id", "shard", "drop_reasons", "duration_s"]]
    atomic_write_parquet(removed, out / "removed.parquet")
    card = build_card(df, cfg)
    atomic_write_json(card, out / "data_card.json")
    (out / "DATA_CARD.md").write_text(card_markdown(card))
    log.info("[export] kept %d/%d clips (%.2f/%.2f h)", card["output"]["clips"],
             card["input"]["clips"], card["output"]["hours"], card["input"]["hours"])  # fmt: skip
    return {"clips": len(df), "audio_hours": float(np.nansum(df["duration_s"]) / 3600),
            "kept": card["output"]["clips"]}  # fmt: skip
