"""Join per-shard stage outputs into one clip-level feature table (no audio)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from voicesieve.shards import read_all


def _cols_without(directory, drop: set[str]) -> list[str]:
    first = sorted(directory.glob("shard-*.parquet"))[0]
    return [c for c in pq.read_schema(first).names if c not in drop]


def load_features(paths, with_emb: bool = False) -> pd.DataFrame:
    ing_dir = paths.stage("ingest")
    df = read_all(ing_dir, _cols_without(ing_dir, {"audio"}))
    shard_of = []
    for f in sorted(ing_dir.glob("shard-*.parquet")):
        n = pq.read_metadata(f).num_rows
        shard_of += [f.stem] * n
    df["shard"] = shard_of
    for stage in ("segment", "quality", "transcript"):
        d = paths.stage(stage)
        drop = set() if (with_emb or stage != "transcript") else {"emb"}
        part = read_all(d, _cols_without(d, drop))
        df = df.merge(part, on="id", how="left", validate="one_to_one")
    return df


def embedding_matrix(df: pd.DataFrame) -> np.ndarray:
    return np.stack(df["emb"].map(lambda v: np.asarray(v, dtype=np.float32)).to_list())


def add_derived(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    sp = df["speech_s"].clip(lower=0.1)
    df["ref_words_per_speech_s"] = df["n_ref_words"] / sp
    df["hyp_words_per_speech_s"] = df["n_hyp_words"] / sp
    df["snr_db"] = df["snr_vad_db"].fillna(df["snr_pct_db"])
    df["trimmed_duration_s"] = (df["trim_end"] - df["trim_start"]) / 16000
    return df
