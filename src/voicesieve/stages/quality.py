"""Stage 3 - signal quality on the (trimmed) audio.

Features:
* ``snr_vad_db``   speech-frame power vs. non-speech-frame power (uses VAD from stage 2)
* ``snr_pct_db``   blind percentile estimate: loud frames vs. noise floor (no VAD needed)
* ``clipping_ratio`` fraction of samples in flat runs at the clip's peak (saturation)
* ``spectral_flatness`` median over frames (noise is spectrally flat, speech is not)
* ``rolloff99_hz`` 99%-energy bandwidth (codec / band-limited re-encodes show up here)
* ``dnsmos_sig/bak/ovr`` Microsoft DNSMOS P.835 (ONNX, CPU), non-intrusive MOS estimates
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd

from voicesieve.config import Config
from voicesieve.stages.segment import load_trimmed

log = logging.getLogger(__name__)
DNSMOS_FILE = "dnsmos_sig_bak_ovr.onnx"
_SESSION = None


# ------------------------------------------------------------------------ pure features


def frame_power(x: np.ndarray, frame: int) -> np.ndarray:
    n = len(x) // frame
    if n == 0:
        return np.array([np.mean(np.square(x)) if len(x) else 0.0])
    return np.mean(np.square(x[: n * frame].reshape(n, frame), dtype=np.float64), axis=1)


def snr_percentile_db(x: np.ndarray, frame: int) -> float:
    p = frame_power(x, frame) + 1e-12
    lo, hi = np.percentile(p, 5), np.percentile(p, 95)
    return float(10 * np.log10(max(hi - lo, 1e-12) / lo))


def snr_vad_db(x: np.ndarray, frame: int, speech_mask: np.ndarray) -> float:
    """``speech_mask`` is per-sample bool; needs >=4 noise-only frames, else NaN."""
    p = frame_power(x, frame)
    n = len(p)
    m = (
        speech_mask[: n * frame].reshape(n, frame).mean(axis=1)
        if n * frame <= len(speech_mask)
        else None
    )
    if m is None or len(x) < frame:
        return float("nan")
    speech, noise = p[m > 0.9], p[m < 0.1]
    if len(noise) < 4 or len(speech) < 4:
        return float("nan")
    ps, pn = np.mean(speech), np.mean(noise) + 1e-12
    return float(10 * np.log10(max(ps - pn, 1e-12) / pn))


def clipping_ratio(x: np.ndarray, rel: float = 0.999, min_run: int = 2) -> float:
    """Share of samples that sit in runs (>= min_run) at the waveform's own peak level."""
    if len(x) == 0:
        return 0.0
    peak = np.max(np.abs(x))
    if peak <= 0:
        return 0.0
    at_peak = np.abs(x) >= rel * peak
    # run-length encode the boolean mask
    padded = np.concatenate([[False], at_peak, [False]])
    d = np.diff(padded.astype(np.int8))
    starts, ends = np.flatnonzero(d == 1), np.flatnonzero(d == -1)
    runs = ends - starts
    return float(runs[runs >= min_run].sum() / len(x))


def spectral_features(x: np.ndarray, sr: int, n_fft: int = 512) -> tuple[float, float]:
    if len(x) < n_fft:
        return float("nan"), float("nan")
    hop = n_fft // 2
    n = 1 + (len(x) - n_fft) // hop
    idx = np.arange(n_fft)[None, :] + hop * np.arange(n)[:, None]
    frames = x[idx] * np.hanning(n_fft)[None, :]
    mag = np.abs(np.fft.rfft(frames, axis=1)) ** 2 + 1e-12
    energy = mag.sum(axis=1)
    loud = energy > np.percentile(energy, 50)  # speech-dominant frames
    flat = np.exp(np.mean(np.log(mag), axis=1)) / np.mean(mag, axis=1)
    spec = mag[loud].sum(axis=0)
    cdf = np.cumsum(spec) / spec.sum()
    freqs = np.fft.rfftfreq(n_fft, 1 / sr)
    return float(np.median(flat[loud])), float(freqs[np.searchsorted(cdf, 0.99)])


# ------------------------------------------------------------------------------ DNSMOS


def prepare_resources(cfg: Config) -> None:
    """Driver-side: download the DNSMOS model once, before workers start."""
    if not cfg.quality.dnsmos:
        return
    target = Path(cfg.paths.models_dir) / DNSMOS_FILE
    if target.exists():
        return
    import requests

    target.parent.mkdir(parents=True, exist_ok=True)
    log.info("downloading DNSMOS model -> %s", target)
    r = requests.get(cfg.quality.dnsmos_url, timeout=120)
    r.raise_for_status()
    tmp = target.with_suffix(".part")
    tmp.write_bytes(r.content)
    tmp.replace(target)


def _session(models_dir: Path):
    global _SESSION
    if _SESSION is None:
        import onnxruntime as ort

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 1
        opts.inter_op_num_threads = 1
        _SESSION = ort.InferenceSession(
            str(Path(models_dir) / DNSMOS_FILE), opts, providers=["CPUExecutionProvider"]
        )
    return _SESSION


_P_OVR = np.poly1d([-0.06766283, 1.11546468, 0.04602535])
_P_SIG = np.poly1d([-0.08397278, 1.22083953, 0.0052439])
_P_BAK = np.poly1d([-0.13166888, 1.60915514, -0.39604546])


def dnsmos(
    x: np.ndarray, sr: int, models_dir: Path, hop_s: float = 1.0
) -> tuple[float, float, float]:
    """DNSMOS P.835 per Microsoft's reference dnsmos_local.py (non-personalised).

    ``hop_s=1.0`` reproduces the reference exactly; larger hops trade overlap for speed.
    """
    if len(x) < sr // 4:
        return (float("nan"),) * 3
    win = int(9.01 * sr)
    while len(x) < win:
        x = np.concatenate([x, x])
    hop = int(hop_s * sr)
    hops = max(1, int((len(x) - win) // hop) + 1)
    sess = _session(models_dir)
    vals = []
    for i in range(hops):
        seg = x[i * hop : i * hop + win]
        if len(seg) < win:
            continue
        sig, bak, ovr = sess.run(None, {"input_1": seg.astype(np.float32)[None, :]})[0][0]
        vals.append((_P_SIG(sig), _P_BAK(bak), _P_OVR(ovr)))
    s, b, o = np.mean(vals, axis=0)
    return float(s), float(b), float(o)


# --------------------------------------------------------------------------------- stage


def quality_one(x: np.ndarray, sr: int, segs_flat, trim_start: int, cfg: Config) -> dict:
    frame = int(cfg.quality.frame_ms / 1000 * sr)
    mask = np.zeros(len(x), dtype=bool)
    segs = np.asarray(segs_flat, dtype=np.int64).reshape(-1, 2) - int(trim_start)
    for s, e in segs:
        mask[max(s, 0) : max(min(e, len(x)), 0)] = True
    flat, rolloff = spectral_features(x, sr)
    out = {
        "snr_pct_db": snr_percentile_db(x, frame) if len(x) else float("nan"),
        "snr_vad_db": snr_vad_db(x, frame, mask),
        "clipping_ratio": clipping_ratio(x),
        "spectral_flatness": flat,
        "rolloff99_hz": rolloff,
    }
    if cfg.quality.dnsmos:
        s, b, o = dnsmos(x, sr, Path(cfg.paths.models_dir), cfg.quality.dnsmos_hop_s)
        out |= {"dnsmos_sig": s, "dnsmos_bak": b, "dnsmos_ovr": o}
    return out


def process_shard(shard_id: str, cfg: Config, paths) -> pd.DataFrame:
    sr = cfg.ingest.target_sr
    df = load_trimmed(paths, shard_id, sr)
    rows = [
        {"id": cid} | quality_one(x, sr, segs, t0, cfg)
        for cid, x, segs, t0 in zip(
            df["id"], df["wav"], df["speech_segments"], df["trim_start"], strict=True
        )
    ]
    return pd.DataFrame(rows)
