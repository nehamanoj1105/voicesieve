"""Stage 2 - segment: silero-VAD speech detection, edge-silence trimming, speech flags.

Decisions made here:
* ``needs_trim``  - leading/trailing silence longer than ``max_edge_silence_s`` (a *repair*:
  the clip is kept, but downstream stages and the export use the trimmed span).
* ``too_little_speech`` - speech ratio / total speech below thresholds (drop).
* ``ends_in_speech`` - speech runs into the final sample: a truncation signal used as a feature.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from voicesieve import audio as A
from voicesieve.config import Config
from voicesieve.shards import read_parquet

_MODEL = None


def _vad_model():
    global _MODEL
    if _MODEL is None:
        from silero_vad import load_silero_vad

        _MODEL = load_silero_vad(onnx=False)
    return _MODEL


def speech_segments(x: np.ndarray, sr: int, threshold: float) -> list[tuple[int, int]]:
    import torch
    from silero_vad import get_speech_timestamps

    if len(x) < sr // 10:
        return []
    ts = get_speech_timestamps(
        torch.from_numpy(np.ascontiguousarray(x)), _vad_model(), threshold=threshold,
        sampling_rate=sr, min_silence_duration_ms=300, speech_pad_ms=30,
    )  # fmt: skip
    return [(int(t["start"]), int(t["end"])) for t in ts]


def segment_features(n: int, sr: int, segs: list[tuple[int, int]], scfg) -> dict:
    """Pure function of VAD output -> features + trim decision (unit tested)."""
    if n == 0 or not segs:
        return {
            "speech_s": 0.0, "speech_ratio": 0.0, "lead_silence_s": n / sr if sr else 0.0,
            "trail_silence_s": 0.0, "n_segments": 0, "max_pause_s": 0.0, "needs_trim": False,
            "too_little_speech": True, "ends_in_speech": False, "trim_start": 0, "trim_end": n,
            "speech_segments": [],
        }  # fmt: skip
    speech = sum(e - s for s, e in segs)
    lead = segs[0][0] / sr
    trail = (n - segs[-1][1]) / sr
    pauses = [(segs[i + 1][0] - segs[i][1]) / sr for i in range(len(segs) - 1)]
    needs_trim = max(lead, trail) > scfg.max_edge_silence_s
    pad = int(scfg.trim_pad_s * sr)
    t0, t1 = (max(0, segs[0][0] - pad), min(n, segs[-1][1] + pad)) if needs_trim else (0, n)
    span = max(t1 - t0, 1)
    return {
        "speech_s": speech / sr,
        "speech_ratio": speech / span,  # ratio *after* repair
        "raw_speech_ratio": speech / n,
        "lead_silence_s": lead,
        "trail_silence_s": trail,
        "n_segments": len(segs),
        "max_pause_s": max(pauses, default=0.0),
        "needs_trim": bool(needs_trim),
        "too_little_speech": bool(
            speech / span < scfg.min_speech_ratio or speech / sr < scfg.min_speech_s
        ),
        "ends_in_speech": bool(trail < 0.05),
        "trim_start": int(t0),
        "trim_end": int(t1),
        # flattened [s0, e0, s1, e1, ...] relative to the untrimmed audio
        "speech_segments": [int(v) for se in segs for v in se],
    }


def process_shard(shard_id: str, cfg: Config, paths) -> pd.DataFrame:
    src = read_parquet(paths.stage_shard("ingest", shard_id), ["id", "audio", "decode_ok"])
    sr = cfg.ingest.target_sr
    rows = []
    for cid, data, ok in zip(src["id"], src["audio"], src["decode_ok"], strict=True):
        x = A.load_mono(data, sr) if ok else np.zeros(0, np.float32)
        segs = speech_segments(x, sr, cfg.segment.vad_threshold)
        rows.append({"id": cid} | segment_features(len(x), sr, segs, cfg.segment))
    df = pd.DataFrame(rows)
    if "raw_speech_ratio" in df:
        df["raw_speech_ratio"] = df["raw_speech_ratio"].fillna(0.0)
    return df


def load_trimmed(paths, shard_id: str, sr: int) -> pd.DataFrame:
    """Helper for downstream stages: ingest audio decoded + trimmed per segment decisions."""
    ing = read_parquet(paths.stage_shard("ingest", shard_id), ["id", "audio", "decode_ok", "text"])
    seg = read_parquet(
        paths.stage_shard("segment", shard_id), ["id", "trim_start", "trim_end", "speech_segments"]
    )
    df = ing.merge(seg, on="id", how="left", validate="one_to_one")
    wavs = []
    for data, ok, t0, t1 in zip(
        df["audio"], df["decode_ok"], df["trim_start"], df["trim_end"], strict=True
    ):
        x = A.load_mono(data, sr) if ok else np.zeros(0, np.float32)
        wavs.append(x[int(t0) : int(t1)])
    df["wav"] = wavs
    return df.drop(columns=["audio"])
