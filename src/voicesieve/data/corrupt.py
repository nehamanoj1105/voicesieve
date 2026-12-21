"""Deterministic corruption operators used to build the "dirty" dataset.

All functions are pure: (audio float32 mono @ sr, params, rng) -> audio, so they are trivially
unit-testable and the dirty dataset is bit-for-bit reproducible from the seed.
"""

from __future__ import annotations

from fractions import Fraction

import numpy as np
from scipy.signal import lfilter, resample_poly

AUDIO_TYPES = ("noise", "clipping", "long_silence", "truncation")
TEXT_TYPES = ("wrong_transcript", "garbled_transcript")
DUP_TYPES = ("dup_exact", "dup_reencode", "dup_pitch", "dup_speed")
ALL_TYPES = AUDIO_TYPES + TEXT_TYPES + DUP_TYPES

# What a perfect curator should do with each type. long_silence is *repairable* (trim edges).
EXPECTED_ACTION = {t: "drop" for t in ALL_TYPES} | {"long_silence": "trim", "none": "keep"}


def _power(x: np.ndarray) -> float:
    return float(np.mean(np.square(x, dtype=np.float64))) + 1e-12


def colored_noise(n: int, kind: str, rng: np.random.Generator) -> np.ndarray:
    white = rng.standard_normal(n)
    if kind == "white":
        y = white
    elif kind == "pink":
        # Paul Kellet's economy pink filter (approx. -3 dB/oct)
        b = [0.049922035, -0.095993537, 0.050612699, -0.004408786]
        a = [1, -2.494956002, 2.017265875, -0.522189400]
        y = lfilter(b, a, white)
    elif kind == "brown":
        y = np.cumsum(white)
        y = y - np.linspace(y[0], y[-1], n)  # remove drift
    else:
        raise ValueError(kind)
    return (y / (np.std(y) + 1e-12)).astype(np.float32)


def add_noise(x: np.ndarray, snr_db: float, noise: np.ndarray) -> np.ndarray:
    """Mix ``noise`` (tiled/cropped to len(x)) at the requested SNR, then avoid clipping."""
    if len(noise) < len(x):
        noise = np.tile(noise, int(np.ceil(len(x) / len(noise))))
    noise = noise[: len(x)]
    scale = np.sqrt(_power(x) / (_power(noise) * 10 ** (snr_db / 10)))
    y = x + scale * noise
    peak = np.max(np.abs(y))
    return (y / peak * 0.95 if peak > 0.99 else y).astype(np.float32)


def hard_clip(x: np.ndarray, gain_db: float, ceiling: float = 0.99) -> np.ndarray:
    """Amplify by ``gain_db`` relative to a 0.5 peak and saturate (digital clipping)."""
    peak = np.max(np.abs(x)) + 1e-9
    y = x / peak * 0.5 * 10 ** (gain_db / 20)
    return np.clip(y, -ceiling, ceiling).astype(np.float32)


def add_edge_silence(
    x: np.ndarray, sr: int, lead_s: float, trail_s: float, rng: np.random.Generator
) -> np.ndarray:
    """Pad with near-silence (-70 dBFS noise floor, like a real room/mic, not digital zero)."""
    floor = 10 ** (-70 / 20)
    lead = rng.standard_normal(int(lead_s * sr)).astype(np.float32) * floor
    trail = rng.standard_normal(int(trail_s * sr)).astype(np.float32) * floor
    return np.concatenate([lead, x, trail]).astype(np.float32)


def truncate(x: np.ndarray, keep_frac: float) -> np.ndarray:
    return x[: max(1, int(len(x) * keep_frac))].copy()


def change_speed(x: np.ndarray, rate: float) -> np.ndarray:
    """Tape-style speed change (tempo and pitch): rate>1 is faster/shorter."""
    frac = Fraction(1 / rate).limit_denominator(200)
    return resample_poly(x, frac.numerator, frac.denominator).astype(np.float32)


def pitch_shift(x: np.ndarray, sr: int, semitones: float) -> np.ndarray:
    import librosa

    return librosa.effects.pitch_shift(x, sr=sr, n_steps=semitones).astype(np.float32)


def garble(text: str, frac: float, vocab: list[str], rng: np.random.Generator) -> str:
    """Corrupt ~``frac`` of word positions with substitutions, deletions and insertions."""
    words = text.split()
    out: list[str] = []
    for w in words:
        if rng.random() >= frac:
            out.append(w)
            continue
        op = rng.integers(3)
        if op == 0:  # substitute
            out.append(vocab[rng.integers(len(vocab))])
        elif op == 1:  # delete
            continue
        else:  # insert a random word before the original
            out.extend([vocab[rng.integers(len(vocab))], w])
    if not out or out == words:
        out = [vocab[rng.integers(len(vocab))], *words[1:]]
    return " ".join(out)


def babble(sources: list[np.ndarray], n: int, rng: np.random.Generator) -> np.ndarray:
    """Sum several talkers (random offsets) into a crowd-noise track of length n."""
    y = np.zeros(n, dtype=np.float32)
    for s in sources:
        s = np.tile(s, int(np.ceil(n / len(s))) + 1)
        off = rng.integers(0, len(s) - n)
        seg = s[off : off + n]
        y += seg / (np.std(seg) + 1e-9)
    return (y / (np.std(y) + 1e-9)).astype(np.float32)
