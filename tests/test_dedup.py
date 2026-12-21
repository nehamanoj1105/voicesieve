import numpy as np
import pandas as pd

from voicesieve.config import DedupConfig
from voicesieve.stages.dedup import UnionFind, find_duplicates, jaccard, shingles


def test_union_find():
    uf = UnionFind(5)
    uf.union(0, 1)
    uf.union(3, 1)
    assert uf.find(3) == uf.find(0) != uf.find(2)


def test_shingles_jaccard():
    a, b = shingles("hello world", 5), shingles("hello world", 5)
    assert jaccard(a, b) == 1.0
    assert jaccard(a, shingles("completely different", 5)) < 0.1


def _frame():
    rng = np.random.default_rng(0)
    n = 40
    texts = [
        f"sentence number {i} about {'abcdefghij'[i % 10]} things and stuff {i * 7}"
        for i in range(n)
    ]
    emb = rng.standard_normal((n, 64)).astype(np.float32)
    df = pd.DataFrame(
        {
            "id": [f"c{i}" for i in range(n)],
            "pcm_hash": [f"h{i}" for i in range(n)],
            "hyp_norm": texts,
            "duration_s": rng.uniform(3, 8, n),
            "dnsmos_ovr": rng.uniform(2.5, 3.5, n),
        }
    )
    # 1: exact dup of 0 ; 3: embedding near-dup of 2 ; 5: text near-dup of 4 (pitch-shift style)
    df.loc[1, "pcm_hash"] = "h0"
    emb[1] = emb[0]
    emb[3] = emb[2] + 0.01 * rng.standard_normal(64)
    df.loc[5, "hyp_norm"] = df.loc[4, "hyp_norm"].replace("things", "thing")
    emb[5] = emb[4] + 0.3 * rng.standard_normal(64)
    df.loc[5, "duration_s"] = df.loc[4, "duration_s"] / 1.2
    df.loc[0, "dnsmos_ovr"] = 3.9  # 0 should be the keeper of {0, 1}
    return df, emb


def test_find_duplicates_all_three_methods():
    df, emb = _frame()
    out, pairs = find_duplicates(df, emb, DedupConfig(emb_cos_low=0.5))
    cl = out.set_index("id")["dup_cluster"]
    assert cl["c0"] == cl["c1"] >= 0
    assert cl["c2"] == cl["c3"] >= 0
    assert cl["c4"] == cl["c5"] >= 0
    assert set(pairs["method"]) == {"exact", "embedding", "text"}
    drops = out.set_index("id")["is_dup_drop"]
    assert not drops["c0"] and drops["c1"]
    assert drops.sum() == 3  # exactly one drop per pair
    assert (out.loc[6:, "dup_cluster"] == -1).all()  # no false merges among the rest


def test_drops_land_on_cluster_members_when_clusters_are_not_first():
    """Regression: keeper/drop flags must be written to the right rows wherever clusters sit."""
    df, emb = _frame()
    perm = np.random.default_rng(1).permutation(len(df))  # scatter dup pairs across the frame
    df, emb = df.iloc[perm].reset_index(drop=True), emb[perm]
    out, _ = find_duplicates(df, emb, DedupConfig(emb_cos_low=0.5))
    dropped = set(out.loc[out["is_dup_drop"], "id"])
    assert len(dropped) == 3
    assert all(out.loc[out["is_dup_drop"], "dup_cluster"] >= 0)
    assert dropped <= {"c0", "c1", "c2", "c3", "c4", "c5"}
    assert "c0" not in dropped  # highest DNSMOS member is the keeper


def test_envelope_fingerprint_is_pitch_tempo_gain_invariant():
    from voicesieve.data.corrupt import change_speed, pitch_shift
    from voicesieve.stages.fingerprint import envelope

    from .conftest import SR, speechlike

    x = speechlike(4, seed=0)
    e = envelope(x)
    assert abs(float(e @ e) - 1.0) < 1e-4
    assert float(e @ envelope(0.3 * x)) > 0.999  # gain
    assert float(e @ envelope(pitch_shift(x, SR, 2.0))) > 0.9  # pitch
    assert float(e @ envelope(change_speed(x, 1.2))) > 0.9  # tempo
    # a different utterance (different syllable timing) is far less similar
    t = np.arange(4 * SR) / SR
    other = (np.sin(2 * np.pi * 150 * t) * (1 + np.sin(2 * np.pi * 2.3 * t + 1)) ** 3).astype(
        np.float32
    )
    assert float(e @ envelope(other)) < 0.6
    assert not envelope(x[:1000]).any()  # too short -> zeros, never matches


def test_envelope_method_links_pitch_copies_with_text_guard():
    df, emb = _frame()
    env = np.random.default_rng(3).standard_normal((len(df), 32)).astype(np.float32)
    env /= np.linalg.norm(env, axis=1, keepdims=True)
    # rows 6/7: pitch-shift-like pair (embeddings unrelated) with identical envelope + overlapping text
    env[7] = env[6]
    df.loc[7, "hyp_norm"] = df.loc[6, "hyp_norm"]
    # rows 8/9: identical envelope but unrelated text -> rejected by the text guard
    env[9] = env[8]
    out, pairs = find_duplicates(df, emb, DedupConfig(emb_cos_low=0.5), env=env)
    cl = out.set_index("id")["dup_cluster"]
    assert cl["c6"] == cl["c7"] >= 0
    assert cl["c8"] == -1 and cl["c9"] == -1
    assert "envelope" in set(pairs["method"])
