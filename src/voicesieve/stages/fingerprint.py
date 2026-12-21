"""Stage 4b - acoustic fingerprint for near-duplicate detection.

A clip's log-energy contour (20 ms frames over the trimmed span), resampled to a fixed number
of bins and z-normalised. Inner product = Pearson correlation of contours.

Why: Whisper-encoder embeddings are *not* robust to pitch shifting. Pitch-shifted copies sit at
cosine ~0.80 from their source, the same as the median nearest *unrelated* clip, and their ASR
text drifts too. The energy contour is invariant to pitch shift and gain (timing is unchanged),
nearly unchanged by lossy re-encoding, and resampling to fixed length makes it invariant to a
uniform tempo change. It is cheap (no model) and small (128 floats).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from voicesieve.config import Config
from voicesieve.stages.segment import load_trimmed


def envelope(x: np.ndarray, bins: int = 128, frame: int = 320) -> np.ndarray:
    """Unit-norm, zero-mean log-energy contour of length ``bins`` (zeros if too short)."""
    n = len(x) // frame
    if n < 8:
        return np.zeros(bins, np.float32)
    e = np.log(
        np.mean(np.square(x[: n * frame].reshape(n, frame), dtype=np.float64), axis=1) + 1e-8
    )
    e = np.interp(np.linspace(0, n - 1, bins), np.arange(n), e)
    e = (e - e.mean()) / (e.std() + 1e-8)
    return (e / np.sqrt(bins)).astype(np.float32)


def process_shard(shard_id: str, cfg: Config, paths) -> pd.DataFrame:
    sr = cfg.ingest.target_sr
    df = load_trimmed(paths, shard_id, sr)
    frame = int(cfg.fingerprint.frame_ms / 1000 * sr)
    return pd.DataFrame(
        {
            "id": df["id"],
            "envelope": [envelope(x, cfg.fingerprint.bins, frame).tolist() for x in df["wav"]],
        }
    )
