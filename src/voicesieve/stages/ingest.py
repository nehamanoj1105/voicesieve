"""Stage 1 - ingest: decode any container, normalise to 16 kHz mono int16 FLAC, add metadata.

Outputs one row per clip: normalised audio + duration, original format/rate/channels, peak,
RMS, integrated loudness (LUFS), and two hashes: ``file_hash`` (raw bytes) and ``pcm_hash``
(decoded samples), so exact duplicates are found even when re-wrapped in another container.
"""

from __future__ import annotations

import hashlib
import io
import logging

import numpy as np
import pandas as pd
import soundfile as sf

from voicesieve import audio as A
from voicesieve.config import Config
from voicesieve.shards import read_parquet

log = logging.getLogger(__name__)


def ingest_one(data: bytes, target_sr: int) -> dict:
    out: dict = {"file_hash": hashlib.blake2b(data, digest_size=16).hexdigest()}
    try:
        info = sf.info(io.BytesIO(data))
        x, sr = A.decode(data)
    except Exception as e:  # corrupt/unsupported file: keep the row, flag it
        log.warning("decode failed: %s", e)
        return out | {"decode_ok": False, "audio": b"", "duration_s": 0.0, "orig_sr": 0,
                      "orig_channels": 0, "orig_format": "unknown", "peak": 0.0,
                      "rms_db": -200.0, "loudness_lufs": float("nan"), "pcm_hash": ""}  # fmt: skip
    y = A.quantize16(A.resample(A.to_mono(x), sr, target_sr))
    return out | {
        "decode_ok": True,
        "audio": A.encode(y, target_sr, "FLAC"),
        "duration_s": len(y) / target_sr,
        "orig_sr": int(sr),
        "orig_channels": int(x.shape[1]),
        "orig_format": f"{info.format}/{info.subtype}",
        "peak": float(np.max(np.abs(y))) if len(y) else 0.0,
        "rms_db": A.rms_db(y),
        "loudness_lufs": A.loudness_lufs(y, target_sr),
        "pcm_hash": A.pcm_hash(y),
    }


def process_shard(shard_id: str, cfg: Config, paths) -> pd.DataFrame:
    src = read_parquet(paths.dataset_shards / f"{shard_id}.parquet")
    rows = [ingest_one(b, cfg.ingest.target_sr) for b in src["audio"]]
    meta = pd.DataFrame(rows)
    return pd.concat([src.drop(columns=["audio"]).reset_index(drop=True), meta], axis=1)
