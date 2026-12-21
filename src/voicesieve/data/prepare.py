"""Build the dirty dataset + ground-truth labels from LibriSpeech.

Output (``cfg.dataset_dir``)::

    shards/shard-*.parquet   id, audio (encoded bytes, mixed containers/rates), text, speaker_id
    labels.parquet           ground truth: corruption type, params, source_id, expected action
    heldout/shard-*.parquet  clean audio from held-out speakers (downstream test set only)
    _DONE                    summary stats; presence makes prepare idempotent

Every clip uses its own RNG seeded by (global seed, original id), so results do not depend on
worker count or scheduling order.
"""

from __future__ import annotations

import json
import logging
import time
import zlib
from pathlib import Path

import numpy as np
import pandas as pd

from voicesieve import audio as A
from voicesieve import executor as ex
from voicesieve.config import Config
from voicesieve.data import corrupt as C
from voicesieve.shards import atomic_write_json, atomic_write_parquet, read_parquet, shard_name

log = logging.getLogger(__name__)
SR = 16000

REPOS = {
    "librispeech": "openslr/librispeech_asr",
    "librispeech_dummy": "hf-internal-testing/librispeech_asr_dummy",
}


# ------------------------------------------------------------------------------- download


def _fetch(repo: str, split: str) -> list[Path]:
    """Parquet files for one split; uses the local HF cache if the network is unavailable."""
    from huggingface_hub import snapshot_download

    kw = {"repo_type": "dataset", "allow_patterns": [f"{split}/*.parquet", f"{split}-*.parquet"]}
    try:
        root = snapshot_download(repo, **kw)
    except Exception as e:  # offline / rate-limited: fall back to cache
        log.warning("HF hub unreachable (%s); using local cache", type(e).__name__)
        root = snapshot_download(repo, local_files_only=True, **kw)
    files = sorted(Path(root).glob(f"{split}/*.parquet")) + sorted(
        Path(root).glob(f"{split}-*.parquet")
    )
    if not files:
        raise FileNotFoundError(f"no parquet files for split {split!r} in {repo}")
    return files


def download(cfg: Config) -> pd.DataFrame:
    repo = REPOS[cfg.data.source]
    frames = []
    for split in cfg.data.splits:
        subset = split.split("/")[0]
        for local in _fetch(repo, split):
            df = read_parquet(local)
            frames.append(
                pd.DataFrame(
                    {
                        "orig_id": df["id"].astype(str),
                        "audio": [a["bytes"] for a in df["audio"]],
                        "text": df["text"].astype(str),
                        "speaker_id": df["speaker_id"].astype(int),
                        "subset": subset,
                    }
                )
            )
            log.info("loaded %s (%d clips)", local.name, len(df))
    out = pd.concat(frames, ignore_index=True).drop_duplicates("orig_id")
    return out.sort_values("orig_id").reset_index(drop=True)


# ------------------------------------------------------------------------------ planning


def _rng(seed: int, key: str) -> np.random.Generator:
    return np.random.default_rng([seed, zlib.crc32(key.encode())])


def opaque_id(seed: int, key: str) -> str:
    """IDs carry no hint of corruption or provenance (no leakage into the pipeline)."""
    import hashlib

    return "utt-" + hashlib.blake2b(f"{seed}:{key}".encode(), digest_size=6).hexdigest()


def plan_counts(n_pool: int, target: float, weights: dict[str, float]) -> dict[str, int]:
    """Per-type counts so corrupted rows / all rows ~= target, accounting for added dup rows."""
    w = {k: v / sum(weights.values()) for k, v in weights.items() if v > 0}
    dup_share = sum(v for k, v in w.items() if k in C.DUP_TYPES)
    total_corrupt = target * n_pool / (1 - target * dup_share)
    counts = {k: round(total_corrupt * v) for k, v in w.items()}
    n_inplace = sum(v for k, v in counts.items() if k not in C.DUP_TYPES)
    n_dup = sum(v for k, v in counts.items() if k in C.DUP_TYPES)
    if n_inplace + n_dup > n_pool:  # tiny datasets: scale down
        f = n_pool / (n_inplace + n_dup)
        counts = {k: int(v * f) for k, v in counts.items()}
    return counts


def split_heldout(df: pd.DataFrame, frac: float, seed: int, min_speakers: int = 5) -> np.ndarray:
    """Boolean held-out mask. Speaker-disjoint when there are enough speakers; tiny samples
    (e.g. the 1-speaker CI set) fall back to a clip-level split, with a warning."""
    if df["speaker_id"].nunique() >= min_speakers:
        return df["speaker_id"].isin(split_speakers(df, frac, seed)).to_numpy()
    log.warning("only %d speaker(s): held-out split is clip-level, NOT speaker-disjoint",
                df["speaker_id"].nunique())  # fmt: skip
    rng = np.random.default_rng(seed)
    mask = np.zeros(len(df), dtype=bool)
    mask[rng.choice(len(df), size=round(len(df) * frac), replace=False)] = True
    return mask


def split_speakers(df: pd.DataFrame, frac: float, seed: int) -> set[int]:
    """Held-out speakers, chosen per subset (clean/other) so both conditions are represented."""
    rng = np.random.default_rng(seed)
    held: set[int] = set()
    for _, g in df.groupby("subset"):
        spk = np.array(sorted(g["speaker_id"].unique()))
        k = round(len(spk) * frac)
        if 0 < k < len(spk):
            held |= set(rng.choice(spk, size=k, replace=False).tolist())
    return held


def make_plan(pool: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    """Assign each pool row a corruption (or none) and add duplicate rows."""
    rng = np.random.default_rng(cfg.seed + 1)
    counts = plan_counts(len(pool), cfg.corrupt.target_fraction, cfg.corrupt.weights)
    order = rng.permutation(len(pool))
    plan = pool.copy()
    plan["corruption"] = "none"
    plan["source_orig_id"] = None
    i = 0
    for t in C.AUDIO_TYPES + C.TEXT_TYPES:
        n = counts.get(t, 0)
        plan.iloc[order[i : i + n], plan.columns.get_loc("corruption")] = t
        i += n
    dup_rows = []
    for t in C.DUP_TYPES:
        for j in order[i : i + counts.get(t, 0)]:
            src = plan.iloc[j]
            dup_rows.append(src.to_dict() | {"corruption": t, "source_orig_id": src["orig_id"]})
        i += counts.get(t, 0)
    sources = {r["source_orig_id"] for r in dup_rows}
    # Storage-format variety on clean, non-source rows (ingest must normalise these).
    plan["store_as"] = "flac16k"
    clean_idx = [j for j in order[i:] if plan.iloc[j]["orig_id"] not in sources]
    n_var = int(len(plan) * cfg.corrupt.format_variety_frac)
    plan.iloc[clean_idx[:n_var], plan.columns.get_loc("store_as")] = "wav44k_stereo"
    if dup_rows:
        dups = pd.DataFrame(dup_rows)
        dups["store_as"] = "flac16k"
        dups["orig_id"] = [f"{r['source_orig_id']}#{r['corruption']}" for r in dup_rows]
        plan = pd.concat([plan, dups], ignore_index=True)
    plan["id"] = [opaque_id(cfg.seed, k) for k in plan["orig_id"]]
    return plan


# ------------------------------------------------------------------------------ execution


def corrupt_row(row: dict, cfg_json: str, bank_path: str, vocab: list[str], texts: list[str]):
    """Apply the planned corruption to one row. Returns (record, label)."""
    cfg = Config.model_validate_json(cfg_json)
    cc = cfg.corrupt
    t = row["corruption"]
    rng = _rng(cfg.seed, row["orig_id"])
    x = A.load_mono(row["audio"], SR)
    text = row["text"]
    params: dict = {}
    fmt = "flac16k"

    def u(lo_hi):
        return float(rng.uniform(*lo_hi))

    if t == "noise":
        kind = ["white", "pink", "brown", "babble"][rng.integers(4)]
        if kind == "babble":
            bank = np.load(bank_path)["babble"]
            noise = bank[rng.integers(len(bank))]
        else:
            noise = C.colored_noise(len(x), kind, rng)
        params = {"kind": kind, "snr_db": u(cc.snr_db)}
        x = C.add_noise(x, params["snr_db"], noise)
    elif t == "clipping":
        params = {"gain_db": u(cc.clip_gain_db)}
        x = C.hard_clip(x, params["gain_db"])
    elif t == "long_silence":
        total = u(cc.silence_s)
        split = float(rng.uniform(0.2, 0.8))
        params = {"lead_s": total * split, "trail_s": total * (1 - split)}
        x = C.add_edge_silence(x, SR, params["lead_s"], params["trail_s"], rng)
    elif t == "truncation":
        params = {"keep_frac": u(cc.truncate_keep)}
        x = C.truncate(x, params["keep_frac"])
    elif t == "wrong_transcript":
        other = text
        while other == text:
            other = texts[rng.integers(len(texts))]
        text = other
    elif t == "garbled_transcript":
        params = {"frac": u(cc.garble_frac)}
        text = C.garble(text, params["frac"], vocab, rng)
    elif t == "dup_exact":
        fmt = "wav16k"  # identical PCM, different container -> different file bytes
    elif t == "dup_reencode":
        params = {"compression": u((0.6, 0.95)), "gain_db": u((-3.0, 3.0))}
        x = np.clip(x * 10 ** (params["gain_db"] / 20), -1, 1)
        fmt = "lossy22k"
    elif t == "dup_pitch":
        st = u(cc.pitch_semitones) * (1 if rng.random() < 0.5 else -1)
        params = {"semitones": st}
        x = C.pitch_shift(x, SR, st)
    elif t == "dup_speed":
        params = {"rate": u(cc.speed_rate)}
        x = C.change_speed(x, params["rate"])
    if row["store_as"] == "wav44k_stereo":
        fmt = "wav44k_stereo"

    x = np.clip(x, -1.0, 1.0).astype(np.float32)
    data, fmt = _store(x, fmt, params)
    rec = {
        "id": row["id"],
        "audio": data,
        "text": text,
        "speaker_id": int(row["speaker_id"]),
        "subset": row["subset"],
    }
    label = {
        "id": row["id"],
        "orig_id": row["orig_id"],
        "corruption": t,
        "params": json.dumps(params),
        "source_orig_id": row["source_orig_id"],
        "expected_action": C.EXPECTED_ACTION[t],
        "stored_format": fmt,
        "speaker_id": int(row["speaker_id"]),
        "subset": row["subset"],
        "orig_text": row["text"],
    }
    return rec, label


def _store(x: np.ndarray, fmt: str, params: dict) -> tuple[bytes, str]:
    if fmt == "flac16k":
        return A.encode(x, SR, "FLAC"), fmt
    if fmt == "wav16k":
        return A.encode(x, SR, "WAV"), fmt
    if fmt == "wav44k_stereo":
        y = A.resample(x, SR, 44100)
        return A.encode(np.stack([y, y], axis=1), 44100, "WAV"), fmt
    if fmt == "lossy22k":
        y = A.resample(x, SR, 22050)
        try:
            return (
                A.encode(
                    y,
                    22050,
                    "MP3",
                    subtype="MPEG_LAYER_III",
                    compression_level=params.get("compression", 0.8),
                ),
                "mp3_22k",
            )
        except Exception:  # libsndfile without MP3 support
            return A.encode(y, 22050, "OGG", subtype="VORBIS"), "ogg_22k"
    raise ValueError(fmt)


def _corrupt_chunk(rows, cfg_json, bank_path, vocab, texts):
    return [corrupt_row(r, cfg_json, bank_path, vocab, texts) for r in rows]


def build_babble_bank(pool: pd.DataFrame, seed: int, n_tracks: int = 12, talkers: int = 5):
    rng = np.random.default_rng(seed + 2)
    n = SR * 20
    tracks = []
    for _ in range(n_tracks):
        idx = rng.choice(len(pool), size=min(talkers, len(pool)), replace=False)
        srcs = [A.load_mono(pool.iloc[i]["audio"], SR) for i in idx]
        tracks.append(C.babble(srcs, n, rng))
    return np.stack(tracks)


def prepare(cfg: Config) -> Path:
    out = cfg.dataset_dir
    if (out / "_DONE").exists():
        log.info("[prepare] dataset ready at %s", out)
        return out
    t0 = time.perf_counter()
    raw = download(cfg)
    if cfg.data.max_clips and len(raw) > cfg.data.max_clips:
        raw = raw.sample(cfg.data.max_clips, random_state=cfg.seed).sort_values("orig_id")
        raw = raw.reset_index(drop=True)
    held_mask = split_heldout(raw, cfg.data.heldout_speaker_frac, cfg.seed)
    heldout = raw[held_mask].reset_index(drop=True)
    pool = raw[~held_mask].reset_index(drop=True)
    held_spk = set(heldout["speaker_id"]) - set(pool["speaker_id"])
    log.info("[prepare] pool %d clips / heldout %d clips (%d speakers)",
             len(pool), len(heldout), len(held_spk))  # fmt: skip

    out.mkdir(parents=True, exist_ok=True)
    # Held-out clean test set (never corrupted, never curated).
    hs = cfg.execution.shard_size
    for k in range(0, len(heldout), hs):
        part = heldout.iloc[k : k + hs]
        atomic_write_parquet(
            part[["orig_id", "audio", "text", "speaker_id", "subset"]].rename(
                columns={"orig_id": "id"}
            ),
            out / "heldout" / f"{shard_name(k // hs)}.parquet",
        )

    plan = make_plan(pool, cfg)
    bank_path = out / "noise_bank.npz"
    np.savez_compressed(bank_path, babble=build_babble_bank(pool, cfg.seed))
    vocab = sorted({w for t in pool["text"] for w in t.split()})
    texts = pool["text"].tolist()

    rows = plan.to_dict("records")
    chunks = [rows[k : k + 64] for k in range(0, len(rows), 64)]
    cfg_json = cfg.model_dump_json()
    results = []
    for res in ex.map_tasks(
        _corrupt_chunk,
        [(c, cfg_json, str(bank_path), vocab, texts) for c in chunks],
        executor=cfg.execution.executor,
        num_workers=cfg.execution.num_workers,
    ):
        results.extend(res)
    ex.shutdown()

    recs = pd.DataFrame([r for r, _ in results])
    labels = pd.DataFrame([lab for _, lab in results])
    # Map dup sources to their *opaque* ids so evaluation can find pairs.
    id_of = dict(zip(labels["orig_id"], labels["id"], strict=True))
    labels["source_id"] = labels["source_orig_id"].map(id_of)
    # Shuffle so duplicates are scattered across shards (global dedup is required).
    recs = recs.sample(frac=1.0, random_state=cfg.seed).reset_index(drop=True)
    for k in range(0, len(recs), hs):
        atomic_write_parquet(
            recs.iloc[k : k + hs], out / "shards" / f"{shard_name(k // hs)}.parquet"
        )
    atomic_write_parquet(labels.sort_values("id"), out / "labels.parquet")

    stats = {
        "pool_clips": len(pool),
        "dirty_rows": len(recs),
        "heldout_clips": len(heldout),
        "heldout_speakers": len(held_spk),
        "corrupted_fraction": float((labels["corruption"] != "none").mean()),
        "per_type": labels["corruption"].value_counts().to_dict(),
        "stored_formats": labels["stored_format"].value_counts().to_dict(),
        "seconds": time.perf_counter() - t0,
    }
    atomic_write_json(stats, out / "_DONE")
    log.info("[prepare] %d rows, %.1f%% corrupted, %.0fs",
             len(recs), 100 * stats["corrupted_fraction"], stats["seconds"])  # fmt: skip
    return out
