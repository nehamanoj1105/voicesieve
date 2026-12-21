"""Stage 6 - keep/drop decision: heuristic baseline vs. learned quality filter (global).

Labels: in production these come from a small human-audited seed set. Here they come from the
corruption ground truth, used *only* through speaker-grouped K-fold: every clip's score is
produced by a model that never saw that speaker (out-of-fold), so the reported metrics are an
honest estimate of performance on unseen speakers.

Target ``y_quality`` = corruption in {noise, clipping, truncation, wrong/garbled transcript}.
Duplicates are dedup's job and long silence is repaired by trimming, so duplicate copies are
excluded from training and long-silence clips count as "keep".
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from voicesieve.config import Config
from voicesieve.data.corrupt import DUP_TYPES
from voicesieve.features import add_derived, embedding_matrix, load_features
from voicesieve.shards import atomic_write_parquet, read_parquet

log = logging.getLogger(__name__)

QUALITY_TYPES = ("noise", "clipping", "truncation", "wrong_transcript", "garbled_transcript")

FEATURES = [
    "duration_s", "trimmed_duration_s", "loudness_lufs", "rms_db", "peak",
    "speech_ratio", "raw_speech_ratio", "speech_s", "lead_silence_s", "trail_silence_s",
    "max_pause_s", "n_segments", "ends_in_speech",
    "snr_pct_db", "snr_vad_db", "clipping_ratio", "spectral_flatness", "rolloff99_hz",
    "dnsmos_sig", "dnsmos_bak", "dnsmos_ovr",
    "wer", "cer", "sub_rate", "del_rate", "ins_rate", "avg_logprob", "len_ratio",
    "ref_words_per_speech_s", "hyp_words_per_speech_s",
]  # fmt: skip


def heuristic(df: pd.DataFrame, h) -> tuple[np.ndarray, list[str]]:
    rules = {
        "low_snr": df["snr_db"] < h.snr_db_min,
        "clipping": df["clipping_ratio"] > h.clipping_ratio_max,
        "high_wer": df["wer"] > h.wer_max,
        "low_dnsmos": df["dnsmos_ovr"] < h.dnsmos_ovr_min if "dnsmos_ovr" in df else False,
        "little_speech": df["speech_ratio"] < h.min_speech_ratio,
    }
    flags = pd.DataFrame({k: np.asarray(v, dtype=bool) & True for k, v in rules.items()})
    reasons = flags.apply(lambda r: ",".join(k for k, v in r.items() if v), axis=1)
    return flags.any(axis=1).to_numpy(), reasons.tolist()


def make_model(kind: str, n_emb: int, seed: int):
    from sklearn.compose import ColumnTransformer
    from sklearn.decomposition import PCA
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.neural_network import MLPClassifier
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler

    n_feat = len(FEATURES)
    tabular = Pipeline(
        [
            ("impute", SimpleImputer(strategy="median", add_indicator=True)),
            ("scale", StandardScaler()),
        ]
    )
    parts = [("tab", tabular, list(range(n_feat)))]
    if n_emb:
        emb = Pipeline(
            [("scale", StandardScaler()), ("pca", PCA(n_components=32, random_state=seed))]
        )
        parts.append(("emb", emb, list(range(n_feat, n_feat + n_emb))))
    pre = ColumnTransformer(parts)
    if kind == "logreg":
        clf = LogisticRegression(
            alpha=2.0, class_weight="balanced", max_iter=2000, random_state=seed
        )
    elif kind == "mlp":
        clf = MLPClassifier(
            hidden_layer_sizes=(64, 32), alpha=1e-3, early_stopping=True,
            max_iter=500, random_state=seed,
        )  # fmt: skip
    else:
        raise ValueError(kind)
    return Pipeline([("pre", pre), ("clf", clf)])


def design_matrix(df: pd.DataFrame, emb: np.ndarray | None) -> np.ndarray:
    X = df[FEATURES].astype(float).to_numpy()
    X[~np.isfinite(X)] = np.nan
    return np.hstack([X, emb]) if emb is not None else X


def speaker_folds(speakers: np.ndarray, k: int, seed: int) -> np.ndarray:
    uniq = np.array(sorted(set(speakers.tolist())))
    rng = np.random.default_rng(seed)
    perm = rng.permutation(uniq)
    k = max(2, min(k, len(uniq)))
    fold_of = {s: i % k for i, s in enumerate(perm)}
    return np.array([fold_of[s] for s in speakers])


def oof_scores(X, y, train_mask, folds, kind, n_emb, seed) -> np.ndarray:
    p = np.full(len(y), np.nan)
    for f in np.unique(folds):
        tr = (folds != f) & train_mask
        te = folds == f
        if len(np.unique(y[tr])) < 2:
            p[te] = y[tr].mean() if tr.any() else 0.0
            continue
        model = make_model(kind, n_emb, seed).fit(X[tr], y[tr])
        p[te] = model.predict_proba(X[te])[:, 1]
    return p


def run(cfg: Config, paths) -> dict:
    ccfg = cfg.classify
    df = add_derived(load_features(paths, with_emb=ccfg.use_embeddings))
    dedup = read_parquet(paths.stage("dedup") / "result.parquet")
    df = df.merge(dedup, on="id", how="left", validate="one_to_one")
    labels = read_parquet(paths.labels, ["id", "corruption"])
    df = df.merge(labels, on="id", how="left", validate="one_to_one")

    emb = embedding_matrix(df) if ccfg.use_embeddings else None
    X = design_matrix(df, emb)
    n_emb = emb.shape[1] if emb is not None else 0
    y = df["corruption"].isin(QUALITY_TYPES).to_numpy().astype(int)
    train_mask = ~df["corruption"].isin(DUP_TYPES).to_numpy()
    groups = df["speaker_id"].to_numpy()
    if len(np.unique(groups)) < 2 * ccfg.folds:
        log.warning("too few speakers for grouped CV; falling back to clip-level folds")
        groups = df["id"].to_numpy()
    folds = speaker_folds(groups, ccfg.folds, cfg.seed)

    out = pd.DataFrame({"id": df["id"], "fold": folds})
    for kind in ("logreg", "mlp"):
        out[f"p_drop_{kind}"] = oof_scores(X, y, train_mask, folds, kind, n_emb, cfg.seed)
    heur_drop, heur_reasons = heuristic(df, cfg.heuristic)
    out["heuristic_drop"] = heur_drop
    out["heuristic_reasons"] = heur_reasons
    out["learned_drop"] = out[f"p_drop_{ccfg.model}"] >= ccfg.threshold
    quality_drop = {
        "learned": out["learned_drop"],
        "heuristic": out["heuristic_drop"],
        "union": out["learned_drop"] | out["heuristic_drop"],
    }[ccfg.decision].to_numpy()
    out["quality_drop"] = quality_drop
    out["too_little_speech"] = df["too_little_speech"].fillna(True).to_numpy()
    out["is_dup_drop"] = df["is_dup_drop"].fillna(False).to_numpy()
    out["decode_failed"] = ~df["decode_ok"].fillna(False).to_numpy()

    reasons = []
    for r in out.itertuples():
        rs = []
        if r.decode_failed:
            rs.append("decode_failed")
        if r.is_dup_drop:
            rs.append("duplicate")
        if r.too_little_speech:
            rs.append("too_little_speech")
        if r.quality_drop:
            rs.append(f"quality[{r.heuristic_reasons or ccfg.decision}]")
        reasons.append(";".join(rs))
    out["drop_reasons"] = reasons
    out["final_drop"] = out["drop_reasons"] != ""
    out["action"] = np.where(
        out["final_drop"], "drop", np.where(df["needs_trim"].fillna(False), "trim", "keep")
    )
    atomic_write_parquet(out, paths.stage("classify") / "result.parquet")
    log.info("[classify] actions: %s", out["action"].value_counts().to_dict())
    return {
        "clips": len(out),
        "audio_hours": float(df["duration_s"].sum() / 3600),
        "actions": out["action"].value_counts().to_dict(),
    }
