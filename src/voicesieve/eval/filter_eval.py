"""Score curation decisions against the ground-truth corruption labels.

Duplicate handling is *group-aware*: for a true group {source, copy} exactly one member must be
dropped, and it does not matter which (keeping the copy and dropping the source is fine).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from voicesieve.data.corrupt import ALL_TYPES, DUP_TYPES
from voicesieve.features import add_derived, load_features
from voicesieve.shards import read_parquet
from voicesieve.stages.classify import QUALITY_TYPES


def load_eval_frame(paths) -> pd.DataFrame:
    df = add_derived(load_features(paths))
    for name in ("dedup", "classify"):
        res = read_parquet(paths.stage(name) / "result.parquet")
        res = res.drop(columns=[c for c in res.columns if c in df.columns and c != "id"])
        df = df.merge(res, on="id", how="left", validate="one_to_one")
    labels = read_parquet(paths.labels)
    labels = labels.drop(columns=["speaker_id", "subset"])
    return df.merge(labels, on="id", how="left", validate="one_to_one")


def confusion(df: pd.DataFrame, pred_drop: np.ndarray) -> dict:
    """Group-aware precision/recall of 'drop' decisions."""
    pred = pd.Series(np.asarray(pred_drop, dtype=bool), index=df.index)
    truth = df["expected_action"].eq("drop")
    tp = fp = fn = 0
    in_group = pd.Series(False, index=df.index)
    # duplicate groups: source + its copies
    copies = df[df["corruption"].isin(DUP_TYPES)]
    id_to_idx = pd.Series(df.index, index=df["id"])
    for src_id, g in copies.groupby("source_id"):
        members = list(g.index) + ([id_to_idx[src_id]] if src_id in id_to_idx else [])
        in_group[members] = True
        need = len(members) - 1
        d = int(pred[members].sum())
        t = min(d, need)
        tp, fp, fn = tp + t, fp + (d - t), fn + (need - t)
    rest = ~in_group
    tp += int((pred & truth & rest).sum())
    fp += int((pred & ~truth & rest).sum())
    fn += int((~pred & truth & rest).sum())
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * p * r / (p + r) if p + r else 0.0
    clean = df["corruption"].eq("none") & ~in_group
    return {
        "precision": p, "recall": r, "f1": f1, "tp": tp, "fp": fp, "fn": fn,
        "dropped": int(pred.sum()),
        "clean_false_drop_rate": float(pred[clean].mean()) if clean.any() else 0.0,
        "kept_hours": float(df.loc[~pred, "duration_s"].sum() / 3600),
    }  # fmt: skip


def per_type_recall(df: pd.DataFrame, pred_drop: np.ndarray) -> dict[str, float]:
    """Detection rate per corruption type.

    * in-place drop types: the clip is dropped (for any reason)
    * long_silence: the clip is repaired (trimmed) and kept
    * duplicate types: copy and source land in the same dedup cluster
    """
    pred = np.asarray(pred_drop, dtype=bool)
    out = {}
    cluster = df.set_index("id")["dup_cluster"]
    for t in ALL_TYPES:
        m = (df["corruption"] == t).to_numpy()
        if not m.any():
            continue
        if t in DUP_TYPES:
            sub = df[m]
            same = [
                cluster.get(s, -1) >= 0 and cluster.get(s, -1) == c
                for s, c in zip(sub["source_id"], sub["dup_cluster"], strict=True)
            ]
            out[t] = float(np.mean(same))
        elif t == "long_silence":
            out[t] = float((df.loc[m, "needs_trim"] & ~pred[m]).mean())
        else:
            out[t] = float(pred[m].mean())
    return out


def systems(df: pd.DataFrame, threshold: float) -> dict[str, np.ndarray]:
    """End-to-end decision rules to compare (dedup + speech check are shared)."""
    base = df["is_dup_drop"].fillna(False) | df["too_little_speech"].fillna(True)
    base = base | df["decode_failed"].fillna(False)
    return {
        "no_curation": np.zeros(len(df), dtype=bool),
        "dedup_only": df["is_dup_drop"].fillna(False).to_numpy(),
        "heuristic": (base | df["heuristic_drop"]).to_numpy(),
        "learned_logreg": (base | (df["p_drop_logreg"] >= threshold)).to_numpy(),
        "learned_mlp": (base | (df["p_drop_mlp"] >= threshold)).to_numpy(),
        "union_logreg_heuristic": (
            base | (df["p_drop_logreg"] >= threshold) | df["heuristic_drop"]
        ).to_numpy(),
        "pipeline_final": df["final_drop"].to_numpy(),
    }


def quality_filter_metrics(df: pd.DataFrame, threshold: float) -> dict:
    """The classifier task in isolation (non-duplicate rows; target = quality corruption)."""
    from sklearn.metrics import (
        average_precision_score,
        precision_recall_fscore_support,
        roc_auc_score,
    )

    sub = df[~df["corruption"].isin(DUP_TYPES)]
    y = sub["corruption"].isin(QUALITY_TYPES).to_numpy().astype(int)
    out = {}
    scores = {
        "heuristic": sub["heuristic_drop"].astype(float).to_numpy(),
        "logreg": sub["p_drop_logreg"].to_numpy(),
        "mlp": sub["p_drop_mlp"].to_numpy(),
    }
    for name, s in scores.items():
        pred = s >= (0.5 if name == "heuristic" else threshold)
        p, r, f, _ = precision_recall_fscore_support(y, pred, average="binary", zero_division=0)
        out[name] = {"precision": p, "recall": r, "f1": f}
        if len(np.unique(y)) == 2 and name != "heuristic":
            out[name] |= {"roc_auc": roc_auc_score(y, s), "pr_auc": average_precision_score(y, s)}
    return out


def reason_matrix(df: pd.DataFrame) -> pd.DataFrame:
    """Share of each corruption type flagged by each heuristic rule (interpretability)."""
    rules = ["low_snr", "clipping", "high_wer", "low_dnsmos", "little_speech"]
    rows = {}
    for t in ["none", *ALL_TYPES]:
        m = df["corruption"] == t
        if m.any():
            r = df.loc[m, "heuristic_reasons"].fillna("")
            rows[t] = {k: float(r.str.contains(k).mean()) for k in rules}
            rows[t]["duplicate"] = float(df.loc[m, "is_dup_drop"].mean())
    return pd.DataFrame(rows).T


def dedup_purity(df: pd.DataFrame) -> dict:
    """Pair-level precision of predicted duplicate links vs. true groups."""
    true_group = df["id"].copy()
    m = df["corruption"].isin(DUP_TYPES)
    true_group[m] = df.loc[m, "source_id"]
    pred = df[df["dup_cluster"] >= 0]
    links = correct = 0
    for _, g in pred.groupby("dup_cluster"):
        tg = true_group[g.index].tolist()
        n = len(tg)
        links += n * (n - 1) // 2
        correct += sum(tg.count(x) * (tg.count(x) - 1) // 2 for x in set(tg))
    n_true = int(m.sum())
    detected = per_type_recall(df, np.zeros(len(df), bool))
    rec = np.average(
        [detected.get(t, 0) for t in DUP_TYPES],
        weights=[(df["corruption"] == t).sum() for t in DUP_TYPES],
    ) if n_true else 0.0  # fmt: skip
    return {"pair_precision": correct / links if links else 1.0, "pairs": links,
            "true_dup_rows": n_true, "dup_recall": float(rec)}  # fmt: skip


def zero_shot_wer(df: pd.DataFrame, pred_drop: np.ndarray) -> dict:
    """Corpus WER of Whisper (stage-4 model) against the dataset's own labels."""
    err = df["wer"] * df["n_ref_words"]

    def corpus(mask):
        return float(err[mask].sum() / max(df.loc[mask, "n_ref_words"].sum(), 1))

    keep = ~np.asarray(pred_drop, dtype=bool)
    return {
        "raw": corpus(np.ones(len(df), bool)),
        "curated": corpus(keep),
        "oracle_clean": corpus((df["corruption"] == "none").to_numpy()),
    }


def leave_one_type_out(cfg, paths, df: pd.DataFrame) -> dict:
    """Recall on corruption type T when T's examples are hidden from training."""
    from voicesieve.features import embedding_matrix, load_features
    from voicesieve.stages.classify import design_matrix, oof_scores

    emb = None
    if cfg.classify.use_embeddings:
        e = load_features(paths, with_emb=True)[["id", "emb"]]
        emb = embedding_matrix(df[["id"]].merge(e, on="id", how="left"))
    X = design_matrix(df, emb)
    n_emb = emb.shape[1] if emb is not None else 0
    y = df["corruption"].isin(QUALITY_TYPES).to_numpy().astype(int)
    folds = df["fold"].to_numpy()
    base_train = ~df["corruption"].isin(DUP_TYPES).to_numpy()
    out = {}
    for t in QUALITY_TYPES:
        m = (df["corruption"] == t).to_numpy()
        if m.sum() < 5:
            continue
        p = oof_scores(X, y, base_train & ~m, folds, cfg.classify.model, n_emb, cfg.seed)
        out[t] = {
            "recall_unseen": float((p[m] >= cfg.classify.threshold).mean()),
            "recall_seen": float(
                (df.loc[m, f"p_drop_{cfg.classify.model}"] >= cfg.classify.threshold).mean()
            ),
            "heuristic_recall": float(df.loc[m, "heuristic_drop"].mean()),
        }
    return out


BAD_TEXT_TYPES = ("wrong_transcript", "garbled_transcript")


def _prf(y: np.ndarray, pred: np.ndarray, w: np.ndarray) -> dict:
    tp = float((w * (pred & y)).sum())
    fp = float((w * (pred & ~y)).sum())
    fn = float((w * (~pred & y)).sum())
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    return {"precision": p, "recall": r, "f1": 2 * p * r / (p + r) if p + r else 0.0}


def scribe_comparison(df: pd.DataFrame, sc: pd.DataFrame, threshold: float) -> dict:
    """Whisper vs. ElevenLabs Scribe as detectors of bad transcripts, on the Scribe sample.

    ``weighted`` metrics re-weight each stratum to its population size, i.e. what the rule would
    score on the full dirty pool; ``sample`` metrics are the raw counts on the stratified sample.
    """
    from sklearn.metrics import average_precision_score, roc_auc_score

    m = sc.merge(df[["id", "corruption", "wer"]], on="id", how="inner")
    y = m["corruption"].isin(BAD_TEXT_TYPES).to_numpy()
    w = m["weight"].to_numpy(dtype=float)
    whisper, scribe = m["wer"].to_numpy(), m["scribe_wer"].to_numpy()
    rules = {
        "whisper_only": whisper > threshold,
        "scribe_only": scribe > threshold,
        "both_agree": (whisper > threshold) & (scribe > threshold),
        "either": (whisper > threshold) | (scribe > threshold),
    }
    soft = {"whisper_only": whisper, "scribe_only": scribe,
            "both_agree": np.minimum(whisper, scribe), "either": np.maximum(whisper, scribe)}  # fmt: skip
    out: dict = {"n": len(m), "positives": int(y.sum()), "threshold": threshold, "rules": {}}
    for name, pred in rules.items():
        row = {"sample": _prf(y, pred, np.ones_like(w)), "weighted": _prf(y, pred, w)}
        if 0 < y.sum() < len(y):
            row["roc_auc"] = float(roc_auc_score(y, soft[name], sample_weight=w))
            row["pr_auc"] = float(average_precision_score(y, soft[name], sample_weight=w))
        out["rules"][name] = row
    out["flag_rate_by_type"] = {
        t: {
            name: float(pred[(m["corruption"] == t).to_numpy()].mean())
            for name, pred in rules.items()
        }
        | {"n": int((m["corruption"] == t).sum())}
        for t in sorted(m["corruption"].unique())
    }
    clean = (m["corruption"] == "none").to_numpy()
    out["corpus_wer_on_clean"] = {
        "whisper": float(np.average(whisper[clean])) if clean.any() else None,
        "scribe": float(np.average(scribe[clean])) if clean.any() else None,
    }
    out["wer_correlation"] = float(np.corrcoef(whisper, scribe)[0, 1]) if len(m) > 2 else None
    return out
