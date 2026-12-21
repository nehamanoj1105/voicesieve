"""Downstream proxy #2: a CTC probe trained from scratch on frozen Whisper encoder features.

Fine-tuning a strong pretrained ASR model for a few hundred steps is nearly insensitive to
training-data quality (its prior dominates). A small head that learns *only* from these labels
is much closer to "a model trained on this data": wrong transcripts, garbled text and audio
truncated mid-sentence directly corrupt what it learns.

Recipe: frozen encoder states (computed once, shared by all arms) -> small frame-wise head ->
character CTC. Same steps / batch / LR / seed per arm; greedy-decoded WER and CER on held-out
speakers.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import re
import time

import numpy as np
import pandas as pd

from voicesieve import audio as A
from voicesieve.config import Config
from voicesieve.shards import atomic_write_json, read_all, read_parquet
from voicesieve.utils import resolve_device, seed_everything

log = logging.getLogger(__name__)
SR = 16000
FRAME = 320
VOCAB = ["<blank>", " ", "'", *list("abcdefghijklmnopqrstuvwxyz")]
CHAR2ID = {c: i for i, c in enumerate(VOCAB)}


def encode_text(t: str) -> list[int]:
    t = re.sub(r"[^a-z' ]", "", t.lower())
    return [CHAR2ID[c] for c in " ".join(t.split())]


def decode_ids(ids) -> str:
    out, prev = [], 0
    for i in ids:
        if i != prev and i != 0:
            out.append(VOCAB[i])
        prev = i
    return " ".join("".join(out).split())


def extract(model_name: str, wavs: list[np.ndarray], device: str, bs: int = 32) -> list[np.ndarray]:
    """Frozen encoder states for the valid frames of each clip (fp16, [T, d])."""
    import torch
    from transformers import WhisperFeatureExtractor, WhisperModel

    fe = WhisperFeatureExtractor.from_pretrained(model_name)
    dtype = torch.float16 if device == "cuda" else torch.float32
    enc = WhisperModel.from_pretrained(model_name, torch_dtype=dtype).encoder.to(device).eval()
    out: list[np.ndarray | None] = [None] * len(wavs)
    order = sorted(range(len(wavs)), key=lambda i: len(wavs[i]))
    for k in range(0, len(order), bs):
        idx = order[k : k + bs]
        kw = {"device": device} if device == "cuda" else {}
        feats = fe([wavs[i] for i in idx], sampling_rate=SR, return_tensors="pt", **kw)
        with torch.inference_mode():
            hs = enc(feats.input_features.to(device, dtype)).last_hidden_state
        for j, i in enumerate(idx):
            n = max(1, min(hs.shape[1], math.ceil(len(wavs[i]) / FRAME)))
            out[i] = hs[j, :n].cpu().numpy().astype(np.float16)
    return out  # type: ignore[return-value]


class Head:
    """2-layer frame-wise MLP -> chars (kept tiny on purpose: it must learn from the labels)."""

    @staticmethod
    def build(dim: int, hidden: int):
        import torch.nn as nn

        return nn.Sequential(
            nn.LayerNorm(dim), nn.Linear(dim, hidden), nn.GELU(), nn.Dropout(0.1),
            nn.Linear(hidden, len(VOCAB)),
        )  # fmt: skip


def _batch(items, device):
    import torch

    T = max(f.shape[0] for f, _ in items)
    d = items[0][0].shape[1]
    x = torch.zeros(len(items), T, d)
    for i, (f, _) in enumerate(items):
        x[i, : f.shape[0]] = torch.from_numpy(f.astype(np.float32))
    in_lens = torch.tensor([f.shape[0] for f, _ in items])
    tgt = [torch.tensor(t if t else [CHAR2ID[" "]]) for _, t in items]
    tgt_lens = torch.tensor([len(t) for t in tgt])
    return x.to(device), in_lens, torch.cat(tgt), tgt_lens


def train_probe(train, cfg: Config, seed: int, device: str):
    import torch

    pcfg = cfg.eval.probe
    seed_everything(seed)
    model = Head.build(train[0][0].shape[1], pcfg.hidden).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=pcfg.lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=pcfg.lr, total_steps=pcfg.steps, pct_start=0.1
    )
    ctc = torch.nn.CTCLoss(blank=0, zero_infinity=True)
    rng = np.random.default_rng(seed)
    order: list[int] = []
    model.train()
    for _ in range(pcfg.steps):
        if len(order) < pcfg.batch_size:
            order += rng.permutation(len(train)).tolist()
        x, il, tg, tl = _batch([train[order.pop()] for _ in range(pcfg.batch_size)], device)
        logp = model(x).log_softmax(-1).transpose(0, 1)  # [T, B, V]
        loss = ctc(logp, tg, il, tl)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        opt.zero_grad(set_to_none=True)
    return model


def eval_probe(model, data, device) -> dict:
    import jiwer
    import torch

    model.eval()
    refs, hyps = [], []
    with torch.inference_mode():
        for k in range(0, len(data), 64):
            chunk = data[k : k + 64]
            x, il, _, _ = _batch([(f, t) for f, t, _ in chunk], device)
            ids = model(x).argmax(-1).cpu().numpy()
            hyps += [decode_ids(ids[i, : il[i]]) for i in range(len(chunk))]
            refs += [r for _, _, r in chunk]
    pairs = [(r, h) for r, h in zip(refs, hyps, strict=True) if r]
    r, h = [p[0] for p in pairs], [p[1] for p in pairs]
    return {"wer": float(jiwer.wer(r, h)), "cer": float(jiwer.cer(r, h))}


def run_probe(cfg: Config, paths) -> dict:
    pcfg = cfg.eval.probe
    device = resolve_device(cfg.execution.device)
    out_dir = paths.eval / "probe"
    fp = hashlib.sha256(
        (json.dumps(pcfg.model_dump(), sort_keys=True)
         + (paths.stage("export") / "_stage.json").read_text()).encode()
    ).hexdigest()[:12]  # fmt: skip

    t0 = time.perf_counter()
    ing = read_all(paths.stage("ingest"), ["id", "audio", "text", "decode_ok"])
    seg = read_all(paths.stage("segment"), ["id", "trim_start", "trim_end"])
    lab = read_parquet(paths.labels, ["id", "corruption"])
    pool = ing[ing["decode_ok"]].merge(seg, on="id").merge(lab, on="id")
    wavs = [A.load_mono(b, SR) for b in pool["audio"]]
    keep = np.array([len(w) / SR <= pcfg.max_audio_s for w in wavs])
    pool, wavs = (
        pool[keep].reset_index(drop=True),
        [w for w, k in zip(wavs, keep, strict=True) if k],
    )
    held = read_all(paths.heldout)
    hw = [A.load_mono(b, SR) for b in held["audio"]]
    hk = [i for i, w in enumerate(hw) if len(w) / SR <= pcfg.max_audio_s]
    log.info(
        "[probe] extracting %s encoder states for %d + %d clips", pcfg.model, len(wavs), len(hk)
    )
    feats = extract(pcfg.model, wavs + [hw[i] for i in hk], device)
    pf, hf = feats[: len(wavs)], feats[len(wavs) :]
    heldout = [
        (f, None, " ".join(re.sub(r"[^a-z' ]", "", held["text"].iloc[i].lower()).split()))
        for f, i in zip(hf, hk, strict=True)
    ]
    log.info("[probe] features ready in %.0fs", time.perf_counter() - t0)

    manifest = set(read_parquet(paths.stage("export") / "curated_manifest.parquet", ["id"])["id"])
    texts = [encode_text(t) for t in pool["text"]]

    def rows(mask, trim: bool):
        out = []
        for i in np.flatnonzero(mask):
            f = pf[i]
            if trim:
                a = int(pool["trim_start"].iloc[i]) // FRAME
                b = max(a + 1, math.ceil(int(pool["trim_end"].iloc[i]) / FRAME))
                f = f[a:b]
            out.append((f, texts[i]))
        return out

    results: dict = {"heldout_clips": len(heldout), "runs": []}
    for seed in pcfg.seeds:
        rng = np.random.default_rng(seed + 7)
        cur = pool["id"].isin(manifest).to_numpy()
        rand = np.zeros(len(pool), bool)
        rand[rng.choice(len(pool), size=int(cur.sum()), replace=False)] = True
        arms = {
            "raw": rows(np.ones(len(pool), bool), trim=False),
            "random_subset": rows(rand, trim=False),
            "curated": rows(cur, trim=True),
            "oracle": rows((pool["corruption"] == "none").to_numpy(), trim=False),
        }
        for arm, data in arms.items():
            path = out_dir / f"{arm}-s{seed}-{fp}.json"
            if path.exists():
                res = json.loads(path.read_text())
            else:
                t1 = time.perf_counter()
                model = train_probe(data, cfg, seed, device)
                res = {"arm": arm, "seed": seed, "train_clips": len(data),
                       "train_s": time.perf_counter() - t1} | eval_probe(model, heldout, device)  # fmt: skip
                atomic_write_json(res, path)
            log.info("[probe] arm=%-13s seed=%d clips=%d WER=%.4f CER=%.4f",
                     arm, seed, res["train_clips"], res["wer"], res["cer"])  # fmt: skip
            results["runs"].append(res)
    df = pd.DataFrame(results["runs"])
    results["summary"] = {
        arm: {"wer_mean": float(g["wer"].mean()), "wer_std": float(g["wer"].std(ddof=0)),
              "cer_mean": float(g["cer"].mean()), "cer_std": float(g["cer"].std(ddof=0)),
              "n_seeds": len(g), "train_clips": int(g["train_clips"].iloc[0])}
        for arm, g in df.groupby("arm")
    }  # fmt: skip
    return results
