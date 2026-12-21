"""Downstream proxy: does curated data train a better model for the same compute?

Fine-tune Whisper-tiny for a *fixed number of steps* (same batch size, LR, seed) on each arm:

* ``raw``            every row of the dirty pool, as delivered (untrimmed)
* ``random_subset``  random rows of the dirty pool, same count as ``curated`` (size control)
* ``curated``        voicesieve's manifest (trimmed audio, dropped rows removed)
* ``oracle``         ground-truth clean rows only (upper bound for a perfect filter)

and evaluate corpus WER on held-out speakers that were never corrupted or curated.
Results are cached per (arm, seed, fingerprint), so the experiment is resumable too.
"""

from __future__ import annotations

import hashlib
import json
import logging
import time

import numpy as np
import pandas as pd

from voicesieve import audio as A
from voicesieve.config import Config
from voicesieve.shards import atomic_write_json, read_all, read_parquet
from voicesieve.utils import resolve_device, seed_everything

log = logging.getLogger(__name__)
SR = 16000


def _audio_table(paths) -> pd.DataFrame:
    """id -> int16 waveform (untrimmed ingest audio) for all dirty rows."""
    ing = read_all(paths.stage("ingest"), ["id", "audio", "text", "decode_ok"])
    seg = read_all(paths.stage("segment"), ["id", "trim_start", "trim_end"])
    ing = ing[ing["decode_ok"]].merge(seg, on="id")
    ing["wav"] = [A.to_int16(A.load_mono(b, SR)) for b in ing["audio"]]
    return ing.drop(columns=["audio"])


def build_arms(cfg: Config, paths, table: pd.DataFrame, seed: int) -> dict[str, list]:
    labels = read_parquet(paths.labels, ["id", "corruption"])
    manifest = read_parquet(paths.stage("export") / "curated_manifest.parquet", ["id"])
    t = table.merge(labels, on="id")
    t["dur"] = t["wav"].map(len) / SR
    t = t[t["dur"] <= cfg.eval.finetune.max_audio_s]
    rng = np.random.default_rng(seed + 7)

    def rows(df, trim: bool):
        out = []
        for r in df.itertuples():
            w = r.wav[int(r.trim_start) : int(r.trim_end)] if trim else r.wav
            out.append((w, r.text))
        return out

    curated = t[t["id"].isin(set(manifest["id"]))]
    arms = {
        "raw": rows(t, trim=False),
        "curated": rows(curated, trim=True),
        "oracle": rows(t[t["corruption"] == "none"], trim=False),
    }
    idx = rng.choice(len(t), size=min(len(curated), len(t)), replace=False)
    arms["random_subset"] = rows(t.iloc[np.sort(idx)], trim=False)
    return {k: v for k, v in arms.items() if k in cfg.eval.finetune.arms}


def _heldout(cfg: Config, paths) -> list:
    h = read_all(paths.heldout)
    out = []
    for b, text in zip(h["audio"], h["text"], strict=True):
        w = A.load_mono(b, SR)
        if len(w) / SR <= cfg.eval.finetune.max_audio_s:
            out.append((w, text))
    if cfg.eval.finetune.eval_max_clips:
        out = out[: cfg.eval.finetune.eval_max_clips]
    return out


def evaluate_wer(model, proc, data, device, batch_size: int = 32) -> float:
    import jiwer
    import torch

    model.eval()
    refs, hyps = [], []
    order = sorted(range(len(data)), key=lambda i: len(data[i][0]))
    for k in range(0, len(order), batch_size):
        chunk = [data[i] for i in order[k : k + batch_size]]
        feats = _features(proc, [w for w, _ in chunk], device).to(next(model.parameters()).dtype)
        with torch.inference_mode():
            ids = model.generate(feats, language="en", task="transcribe", max_new_tokens=160)
        hyps += proc.batch_decode(ids, skip_special_tokens=True)
        refs += [t for _, t in chunk]
    norm = proc.tokenizer.normalize
    pairs = [(norm(r), norm(h)) for r, h in zip(refs, hyps, strict=True) if norm(r).strip()]
    return float(jiwer.wer([r for r, _ in pairs], [h for _, h in pairs]))


def _features(proc, wavs: list[np.ndarray], device: str):
    """Log-mel features; computed on the GPU when available (~4x faster than numpy)."""
    kw = {"device": device} if device == "cuda" else {}
    out = proc.feature_extractor(
        [_f32(w) for w in wavs], sampling_rate=SR, return_tensors="pt", **kw
    )
    return out.input_features.to(device)


def _f32(w: np.ndarray) -> np.ndarray:
    return w.astype(np.float32) / 32768.0 if w.dtype == np.int16 else w


def finetune(cfg: Config, train: list, heldout: list, seed: int) -> dict:
    import torch
    from transformers import WhisperForConditionalGeneration, WhisperProcessor

    fcfg = cfg.eval.finetune
    seed_everything(seed)
    device = resolve_device(cfg.execution.device)
    proc = WhisperProcessor.from_pretrained(fcfg.model)
    proc.tokenizer.set_prefix_tokens(language="en", task="transcribe", predict_timestamps=False)
    model = WhisperForConditionalGeneration.from_pretrained(fcfg.model).to(device)
    model.generation_config.forced_decoder_ids = None
    model.config.forced_decoder_ids = None
    start_id = model.config.decoder_start_token_id

    opt = torch.optim.AdamW(model.parameters(), lr=fcfg.lr, weight_decay=0.01)

    def lr_lambda(step):
        if step < fcfg.warmup_steps:
            return (step + 1) / fcfg.warmup_steps
        return max(0.0, (fcfg.steps - step) / max(1, fcfg.steps - fcfg.warmup_steps))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    rng = np.random.default_rng(seed)
    order: list[int] = []
    use_amp = device == "cuda"
    t0 = time.perf_counter()
    losses = []
    model.train()
    for step in range(fcfg.steps):
        if len(order) < fcfg.batch_size:
            order += rng.permutation(len(train)).tolist()
        batch = [train[order.pop()] for _ in range(fcfg.batch_size)]
        feats = _features(proc, [w for w, _ in batch], device)
        lab = proc.tokenizer([t.lower() for _, t in batch], padding=True, return_tensors="pt")
        labels = lab.input_ids.masked_fill(lab.attention_mask == 0, -100)
        if (labels[:, 0] == start_id).all():
            labels = labels[:, 1:]
        labels = labels.to(device)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_amp):
            loss = model(input_features=feats, labels=labels).loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        opt.zero_grad(set_to_none=True)
        losses.append(loss.detach().item())
        if (step + 1) % 50 == 0:
            log.info("  step %d/%d loss %.3f", step + 1, fcfg.steps, np.mean(losses[-50:]))
    train_s = time.perf_counter() - t0
    t1 = time.perf_counter()
    wer = evaluate_wer(model, proc, heldout, device)
    log.info("  trained %.0fs, evaluated %.0fs", train_s, time.perf_counter() - t1)
    return {"wer": wer, "train_s": train_s, "final_loss": float(np.mean(losses[-50:])),
            "train_clips": len(train), "epochs": fcfg.steps * fcfg.batch_size / len(train)}  # fmt: skip


def zero_shot(cfg: Config, heldout: list) -> float:
    from transformers import WhisperForConditionalGeneration, WhisperProcessor

    device = resolve_device(cfg.execution.device)
    proc = WhisperProcessor.from_pretrained(cfg.eval.finetune.model)
    model = WhisperForConditionalGeneration.from_pretrained(cfg.eval.finetune.model).to(device)
    return evaluate_wer(model, proc, heldout, device)


def run_downstream(cfg: Config, paths) -> dict:
    fcfg = cfg.eval.finetune
    out_dir = paths.eval / "downstream"
    fp = hashlib.sha256(
        (
            json.dumps(fcfg.model_dump(), sort_keys=True)
            + (paths.stage("export") / "_stage.json").read_text()
        ).encode()
    ).hexdigest()[:12]
    t0 = time.perf_counter()
    table = _audio_table(paths)
    heldout = _heldout(cfg, paths)
    log.info("[downstream] loaded %d train-pool / %d held-out clips in %.0fs",
             len(table), len(heldout), time.perf_counter() - t0)  # fmt: skip
    results: dict = {"heldout_clips": len(heldout), "runs": []}
    zs_path = out_dir / f"zero_shot-{fp}.json"
    if zs_path.exists():
        results["zero_shot_wer"] = json.loads(zs_path.read_text())["wer"]
    else:
        results["zero_shot_wer"] = zero_shot(cfg, heldout)
        atomic_write_json({"wer": results["zero_shot_wer"]}, zs_path)
    log.info(
        "[downstream] zero-shot %s WER on held-out: %.4f", fcfg.model, results["zero_shot_wer"]
    )
    for seed in fcfg.seeds:
        arms = build_arms(cfg, paths, table, seed)
        for arm, data in arms.items():
            path = out_dir / f"{arm}-s{seed}-{fp}.json"
            if path.exists():
                res = json.loads(path.read_text())
            else:
                log.info(
                    "[downstream] arm=%s seed=%d (%d clips, %d steps)",
                    arm,
                    seed,
                    len(data),
                    fcfg.steps,
                )
                res = {"arm": arm, "seed": seed} | finetune(cfg, data, heldout, seed)
                atomic_write_json(res, path)
            log.info("[downstream] arm=%s seed=%d WER=%.4f", arm, seed, res["wer"])
            results["runs"].append(res)
    df = pd.DataFrame(results["runs"])
    results["summary"] = {
        arm: {"wer_mean": float(g["wer"].mean()), "wer_std": float(g["wer"].std(ddof=0)),
              "n_seeds": len(g), "train_clips": int(g["train_clips"].iloc[0])}
        for arm, g in df.groupby("arm")
    }  # fmt: skip
    return results
