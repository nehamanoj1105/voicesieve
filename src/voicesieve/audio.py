"""Audio helpers: decode/encode, mono+resample normalisation, hashing, loudness."""

from __future__ import annotations

import hashlib
import io
from math import gcd

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly


def decode(data: bytes) -> tuple[np.ndarray, int]:
    """Decode any libsndfile-supported container (FLAC/WAV/OGG/MP3) to float32 [n, ch]."""
    x, sr = sf.read(io.BytesIO(data), dtype="float32", always_2d=True)
    return x, sr


def to_int16(x: np.ndarray) -> np.ndarray:
    """Float [-1, 1) -> int16 with the same 1/32768 convention libsndfile uses when reading."""
    return np.clip(np.round(x * 32768.0), -32768, 32767).astype(np.int16)


def encode(x: np.ndarray, sr: int, fmt: str = "FLAC", subtype: str | None = None, **kw) -> bytes:
    """Lossless formats are quantised by us (bit-exact across containers); lossy get floats."""
    buf = io.BytesIO()
    if fmt in ("FLAC", "WAV") and subtype is None:
        sf.write(buf, to_int16(x), sr, format=fmt, subtype="PCM_16", **kw)
    else:
        sf.write(buf, x, sr, format=fmt, subtype=subtype, **kw)
    return buf.getvalue()


def to_mono(x: np.ndarray) -> np.ndarray:
    return x.mean(axis=1) if x.ndim == 2 else x


def resample(x: np.ndarray, sr_in: int, sr_out: int) -> np.ndarray:
    if sr_in == sr_out:
        return x.astype(np.float32, copy=False)
    g = gcd(sr_in, sr_out)
    return resample_poly(x, sr_out // g, sr_in // g).astype(np.float32)


def quantize16(x: np.ndarray) -> np.ndarray:
    """Round to the int16 grid (what is actually stored) as float32 in [-1, 1)."""
    return (to_int16(x) / 32768.0).astype(np.float32)


def pcm_hash(x: np.ndarray) -> str:
    """Content hash of the int16 PCM samples (container/metadata independent)."""
    q = to_int16(x).astype("<i2")
    return hashlib.blake2b(q.tobytes(), digest_size=16).hexdigest()


def load_mono(data: bytes, target_sr: int) -> np.ndarray:
    x, sr = decode(data)
    return resample(to_mono(x), sr, target_sr)


def loudness_lufs(x: np.ndarray, sr: int) -> float:
    """Integrated loudness (ITU-R BS.1770). NaN for clips too short to gate."""
    import pyloudnorm as pyln

    if len(x) < int(0.4 * sr) + 1 or not np.any(x):
        return float("nan")
    with np.errstate(divide="ignore"):
        val = pyln.Meter(sr).integrated_loudness(x.astype(np.float64))
    return float(val) if np.isfinite(val) else float("nan")


def rms_db(x: np.ndarray) -> float:
    r = float(np.sqrt(np.mean(np.square(x, dtype=np.float64)))) if len(x) else 0.0
    return 20 * np.log10(max(r, 1e-10))
