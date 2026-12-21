"""Stage 5 - deduplication (global).

1. **Exact**: identical int16 PCM hash (catches re-wrapped containers, not just identical files).
2. **Near-duplicate, audio**: Whisper-encoder clip embeddings, mean-centred + L2-normalised,
   exact kNN with FAISS inner product; pairs above ``emb_cos_high``.
3. **Near-duplicate, envelope**: energy-contour fingerprints (stage 4b) are invariant to pitch
   shift, gain, codec and tempo; kNN pairs above ``env_corr`` are accepted when duration ratio
   is plausible and the ASR hypotheses share at least some content (``env_min_text_jaccard``).
   This catches pitch-shifted copies that Whisper embeddings miss.
4. **Near-duplicate, text**: MinHash-LSH over character 5-grams of the *ASR hypothesis* (not the
   provided label, which may itself be wrong/copied); candidate pairs verified with exact
   Jaccard, embedding agreement (``emb_cos_low``) and a duration-ratio bound.

Pairs are merged with union-find; each cluster keeps its best member (highest DNSMOS OVR,
then longest, then id) and marks the rest ``is_dup_drop``.

At 1M+ hours the same structure holds: exact hashes become a shuffle on hash; FAISS IVF-PQ
(or ScaNN) replaces the flat index; LSH buckets are sharded by band key (see README).
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from voicesieve.config import Config
from voicesieve.features import embedding_matrix, load_features
from voicesieve.shards import atomic_write_parquet, read_all

log = logging.getLogger(__name__)


class UnionFind:
    def __init__(self, n: int):
        self.parent = list(range(n))

    def find(self, a: int) -> int:
        while self.parent[a] != a:
            self.parent[a] = self.parent[self.parent[a]]
            a = self.parent[a]
        return a

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[max(ra, rb)] = min(ra, rb)


def normalize_embeddings(e: np.ndarray) -> np.ndarray:
    e = e - e.mean(axis=0, keepdims=True)
    return (e / (np.linalg.norm(e, axis=1, keepdims=True) + 1e-9)).astype(np.float32)


def knn(e: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    import faiss

    index = faiss.IndexFlatIP(e.shape[1])
    index.add(e)
    sims, idx = index.search(e, min(k + 1, len(e)))
    return sims, idx


def shingles(text: str, k: int) -> set[str]:
    t = " ".join(text.split())
    if len(t) < k:
        return {t} if t else set()
    return {t[i : i + k] for i in range(len(t) - k + 1)}


def jaccard(a: set, b: set) -> float:
    return len(a & b) / len(a | b) if (a or b) else 0.0


def text_candidates(texts: list[str], dcfg, min_chars: int = 20) -> set[tuple[int, int]]:
    from datasketch import MinHash, MinHashLSH

    lsh = MinHashLSH(threshold=dcfg.text_jaccard, num_perm=dcfg.num_perm)
    pairs: set[tuple[int, int]] = set()
    for i, t in enumerate(texts):
        sh = shingles(t, dcfg.shingle)
        if len(t) < min_chars:
            continue
        m = MinHash(num_perm=dcfg.num_perm, seed=1)
        m.update_batch([s.encode() for s in sh])
        for j in lsh.query(m):
            pairs.add((min(i, j), max(i, j)))
        lsh.insert(i, m)
    return pairs


def find_duplicates(
    df: pd.DataFrame, emb: np.ndarray, dcfg, env: np.ndarray | None = None
) -> tuple[pd.DataFrame, pd.DataFrame]:
    n = len(df)
    uf = UnionFind(n)
    pair_rows = []

    # 1) exact
    for _, idx in df.groupby("pcm_hash").indices.items():
        if len(idx) > 1 and df["pcm_hash"].iloc[idx[0]]:
            for j in idx[1:]:
                uf.union(int(idx[0]), int(j))
                pair_rows.append((int(idx[0]), int(j), "exact", 1.0, 1.0))

    # 2) audio-embedding kNN
    e = normalize_embeddings(emb)
    sims, nbrs = knn(e, dcfg.emb_knn)
    nn_cos = np.full(n, np.nan)
    for i in range(n):
        others = [(s, j) for s, j in zip(sims[i], nbrs[i], strict=True) if j != i and j >= 0]
        if others:
            nn_cos[i] = others[0][0]
        for s, j in others:
            if s >= dcfg.emb_cos_high:
                uf.union(i, int(j))
                pair_rows.append((min(i, j), max(i, j), "embedding", float(s), np.nan))

    texts = df["hyp_norm"].fillna("").tolist()
    dur = df["duration_s"].to_numpy()
    sh = [shingles(t, dcfg.shingle) for t in texts]

    def dur_ratio(i, j):
        return max(dur[i], dur[j]) / max(min(dur[i], dur[j]), 1e-3)

    # 3) energy-envelope fingerprint kNN, guarded by duration ratio + weak text agreement
    if env is not None:
        esims, enbrs = knn(np.ascontiguousarray(env, dtype=np.float32), dcfg.emb_knn)
        for i in range(n):
            for s, j in zip(esims[i], enbrs[i], strict=True):
                j = int(j)
                if j <= i or s < dcfg.env_corr or dur_ratio(i, j) > dcfg.env_max_dur_ratio:
                    continue
                jac = jaccard(sh[i], sh[j])
                if jac >= dcfg.env_min_text_jaccard:
                    uf.union(i, j)
                    pair_rows.append((i, j, "envelope", float(s), jac))

    # 4) ASR-text MinHash-LSH, verified
    for i, j in sorted(text_candidates(texts, dcfg)):
        jac = jaccard(sh[i], sh[j])
        cos = float(e[i] @ e[j])
        if (
            jac >= dcfg.text_jaccard
            and cos >= dcfg.emb_cos_low
            and dur_ratio(i, j) <= dcfg.max_dur_ratio
        ):
            uf.union(i, j)
            pair_rows.append((i, j, "text", cos, jac))

    pairs = pd.DataFrame(pair_rows, columns=["i", "j", "method", "cos", "jaccard"])
    roots = np.array([uf.find(i) for i in range(n)])
    out = pd.DataFrame({"id": df["id"].to_numpy(), "dup_cluster": roots, "nn_cos": nn_cos})
    sizes = out["dup_cluster"].map(out["dup_cluster"].value_counts())
    out.loc[sizes == 1, "dup_cluster"] = -1

    # pick keepers
    score = df["dnsmos_ovr"].fillna(df.get("snr_vad_db", 0)).fillna(0).to_numpy()
    out["is_dup_drop"] = False
    out["dup_of"] = None
    method_of = {}
    for r in pairs.itertuples():
        method_of.setdefault(r.i, set()).add(r.method)
        method_of.setdefault(r.j, set()).add(r.method)
    # NB: group on the *full* frame so .indices are positions in `out` (not in a filtered view)
    for cluster, idx in out.groupby("dup_cluster").indices.items():
        if cluster < 0:
            continue
        order = sorted(idx, key=lambda k: (-score[k], -dur[k], out["id"].iloc[k]))
        keeper = order[0]
        for k in order[1:]:
            out.iat[k, out.columns.get_loc("is_dup_drop")] = True
            out.iat[k, out.columns.get_loc("dup_of")] = out["id"].iloc[keeper]
    out["dup_methods"] = [",".join(sorted(method_of.get(k, []))) for k in range(n)]
    pairs["id_i"] = df["id"].to_numpy()[pairs["i"]] if len(pairs) else []
    pairs["id_j"] = df["id"].to_numpy()[pairs["j"]] if len(pairs) else []
    return out, pairs


def run(cfg: Config, paths) -> dict:
    df = load_features(paths, with_emb=True)
    emb = embedding_matrix(df)
    fp = read_all(paths.stage("fingerprint"))
    env = np.stack(df[["id"]].merge(fp, on="id", how="left")["envelope"].map(np.asarray).to_list())
    out, pairs = find_duplicates(df, emb, cfg.dedup, env=env)
    d = paths.stage("dedup")
    atomic_write_parquet(out, d / "result.parquet")
    atomic_write_parquet(pairs.drop(columns=["i", "j"]), d / "pairs.parquet")
    n_drop = int(out["is_dup_drop"].sum())
    log.info("[dedup] %d clusters, %d duplicates to drop", out["dup_cluster"].nunique() - 1, n_drop)
    return {
        "clips": len(df),
        "audio_hours": float(df["duration_s"].sum() / 3600),
        "dup_drops": n_drop,
        "pairs_by_method": pairs["method"].value_counts().to_dict(),
    }
