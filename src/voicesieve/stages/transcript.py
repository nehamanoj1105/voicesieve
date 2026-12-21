"""Stage 4 - transcript consistency with Whisper (GPU, batched).

For every clip we run Whisper once and get *two* things from the same encoder pass:

* the hypothesis -> WER/CER against the provided transcript (high WER = suspicious label,
  truncated audio, or unintelligible audio), plus the decoder's mean token log-prob;
* a clip embedding = mean of encoder states over the valid frames, reused by dedup (stage 5)
  and the learned quality filter (stage 6). One model pass instead of two.

Clips longer than Whisper's 30 s window are split at VAD pauses and stitched back together.
"""

from __future__ import annotations

import logging
import math

import numpy as np
import pandas as pd

from voicesieve.config import Config
from voicesieve.stages.segment import load_trimmed
from voicesieve.utils import resolve_device

log = logging.getLogger(__name__)
_ASR: dict = {}
FRAME = 320  # samples per Whisper encoder frame at 16 kHz (10 ms hop x stride 2)


def prepare_resources(cfg: Config) -> None:
    from huggingface_hub import snapshot_download

    snapshot_download(
        cfg.transcript.model,
        allow_patterns=["*.json", "*.safetensors", "*.txt", "*.model", "merges.txt", "vocab.*"],
    )


def asr_windows(n: int, segs: np.ndarray, sr: int, max_s: float = 29.5) -> list[tuple[int, int]]:
    """Split [0, n) into windows <= max_s, cutting at pause midpoints between VAD segments."""
    max_len = int(max_s * sr)
    if n <= max_len:
        return [(0, n)]
    cuts = [int((segs[i][1] + segs[i + 1][0]) // 2) for i in range(len(segs) - 1)]
    cuts = sorted(c for c in cuts if 0 < c < n)
    windows, start = [], 0
    while n - start > max_len:
        valid = [c for c in cuts if start < c <= start + max_len]
        cut = valid[-1] if valid else start + max_len
        windows.append((start, cut))
        start = cut
    windows.append((start, n))
    return windows


def _load(cfg: Config):
    if cfg.transcript.model not in _ASR:
        import torch
        from transformers import WhisperForConditionalGeneration, WhisperProcessor

        device = resolve_device(cfg.execution.device)
        dtype = torch.float16 if (device == "cuda" and cfg.transcript.fp16) else torch.float32
        proc = WhisperProcessor.from_pretrained(cfg.transcript.model)
        model = WhisperForConditionalGeneration.from_pretrained(
            cfg.transcript.model, torch_dtype=dtype
        )
        model = model.to(device).eval()
        _ASR[cfg.transcript.model] = (proc, model, device, dtype)
    return _ASR[cfg.transcript.model]


def transcribe_batch(wavs: list[np.ndarray], cfg: Config):
    """Returns (texts, mean token logprobs, n tokens, embeddings[B, d])."""
    import torch

    proc, model, device, dtype = _load(cfg)
    feats = proc.feature_extractor(wavs, sampling_rate=16000, return_tensors="pt")
    x = feats.input_features.to(device, dtype)
    with torch.inference_mode():
        enc = model.model.encoder(x)
        hs = enc.last_hidden_state
        lens = [max(1, min(hs.shape[1], math.ceil(len(w) / FRAME))) for w in wavs]
        emb = torch.stack([hs[i, :L].float().mean(0) for i, L in enumerate(lens)]).cpu().numpy()
        out = model.generate(
            encoder_outputs=enc,
            language="en",
            task="transcribe",
            max_new_tokens=cfg.transcript.max_new_tokens,
            return_dict_in_generate=True,
            output_scores=True,
        )
    seq = out.sequences
    steps = len(out.scores)
    gen = seq[:, -steps:]
    eos = model.generation_config.eos_token_id
    lp = torch.stack(
        [torch.log_softmax(s.float(), -1).gather(1, gen[:, t : t + 1]).squeeze(1) for t, s in enumerate(out.scores)],
        dim=1,
    )  # fmt: skip
    # count tokens up to and including the first EOS
    is_eos = gen == eos
    first = torch.where(
        is_eos.any(1), is_eos.float().argmax(1), torch.full_like(gen[:, 0], steps - 1)
    )
    mask = torch.arange(steps, device=gen.device)[None, :] <= first[:, None]
    lp = torch.where(torch.isfinite(lp) & mask, lp, torch.zeros_like(lp))
    ntok = mask.sum(1).clamp(min=1)
    mean_lp = (lp.sum(1) / ntok).cpu().numpy()
    texts = proc.batch_decode(seq, skip_special_tokens=True)
    return [t.strip() for t in texts], mean_lp, ntok.cpu().numpy(), emb


def wer_stats(ref_norm: str, hyp_norm: str) -> dict:
    import jiwer

    if not ref_norm.strip():
        bad = float(bool(hyp_norm.strip()))
        return {"wer": bad, "cer": bad, "sub_rate": 0.0, "del_rate": 0.0, "ins_rate": bad}
    if not hyp_norm.strip():
        return {"wer": 1.0, "cer": 1.0, "sub_rate": 0.0, "del_rate": 1.0, "ins_rate": 0.0}
    o = jiwer.process_words(ref_norm, hyp_norm)
    n = max(1, o.hits + o.substitutions + o.deletions)
    return {
        "wer": o.wer,
        "cer": jiwer.cer(ref_norm, hyp_norm),
        "sub_rate": o.substitutions / n,
        "del_rate": o.deletions / n,
        "ins_rate": o.insertions / n,
    }


def process_shard(shard_id: str, cfg: Config, paths) -> pd.DataFrame:
    sr = cfg.ingest.target_sr
    df = load_trimmed(paths, shard_id, sr)
    proc = _load(cfg)[0]
    # explode long clips into <=30 s windows
    jobs = []  # (row index, window audio)
    for i, (x, segs, t0) in enumerate(
        zip(df["wav"], df["speech_segments"], df["trim_start"], strict=True)
    ):
        if len(x) < sr // 10:
            continue
        rel = np.asarray(segs, dtype=np.int64).reshape(-1, 2) - int(t0)
        for a, b in asr_windows(len(x), rel, sr):
            jobs.append((i, x[a:b]))
    jobs.sort(key=lambda j: len(j[1]))  # similar lengths -> similar decode lengths
    texts: dict[int, list] = {}
    bs = cfg.transcript.batch_size
    for k in range(0, len(jobs), bs):
        chunk = jobs[k : k + bs]
        t, lp, nt, emb = transcribe_batch([w for _, w in chunk], cfg)
        for (i, w), ti, li, ni, ei in zip(chunk, t, lp, nt, emb, strict=True):
            texts.setdefault(i, []).append((ti, li, ni, ei, len(w)))
    dim = next(iter(texts.values()))[0][3].shape[0] if texts else 0

    rows = []
    for i, (cid, ref) in enumerate(zip(df["id"], df["text"], strict=True)):
        parts = texts.get(i, [])
        hyp = " ".join(p[0] for p in parts).strip()
        ntok = sum(p[2] for p in parts)
        lp = float(sum(p[1] * p[2] for p in parts) / ntok) if ntok else float("nan")
        if parts:
            w = np.array([p[4] for p in parts], dtype=np.float64)
            emb = (np.stack([p[3] for p in parts]) * (w / w.sum())[:, None]).sum(0)
        else:
            emb = np.zeros(dim, dtype=np.float32)
        ref_n, hyp_n = proc.tokenizer.normalize(ref), proc.tokenizer.normalize(hyp)
        n_ref, n_hyp = len(ref_n.split()), len(hyp_n.split())
        rows.append(
            {"id": cid, "hyp": hyp, "ref_norm": ref_n, "hyp_norm": hyp_n, "avg_logprob": lp,
             "n_ref_words": n_ref, "n_hyp_words": n_hyp,
             "len_ratio": n_hyp / max(n_ref, 1), "emb": emb.astype(np.float32).tolist()}
            | wer_stats(ref_n, hyp_n)
        )  # fmt: skip
    return pd.DataFrame(rows)
