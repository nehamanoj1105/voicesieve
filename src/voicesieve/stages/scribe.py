"""Optional stage: an independent transcript check with ElevenLabs Scribe (speech-to-text).

Whisper's WER against the provided label is one opinion; a second, independently trained ASR
system is another. A clip is suspicious when Scribe's transcript disagrees with the label.
``voicesieve evaluate`` then compares Whisper-only, Scribe-only, both-must-agree and
either-one rules on the bad-transcript corruptions.

API facts (checked against the ElevenLabs docs and SDK source on 2026-12-21):
* ``POST https://api.elevenlabs.io/v1/speech-to-text``, header ``xi-api-key``; SDK
  ``elevenlabs`` 2.85: ``ElevenLabs(api_key=...).speech_to_text.convert(model_id=..., file=...)``
* current batch model ``scribe_v3``; $0.20 per audio hour, billed per second, no minimum

Safety rails:
* off by default (``scribe.enabled``) and skipped cleanly when ``ELEVENLABS_API_KEY`` is unset;
* the key is read from the environment / .env only and redacted from every error message;
* runs on a stratified *sample* by default; the estimated cost is logged before any call and
  the run refuses to start above ``scribe.max_cost_usd`` (raise it to approve a bigger run);
  ``voicesieve scribe-estimate`` prints the estimate without calling the API;
* every response is cached on disk keyed by (audio hash, model, params): reruns are free;
* 429 / 5xx / network errors are retried with exponential backoff honouring Retry-After.
"""

from __future__ import annotations

import concurrent.futures as cf
import hashlib
import json
import logging
import os
import random
import time
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd

from voicesieve import audio as A
from voicesieve.config import Config
from voicesieve.shards import atomic_write_json, atomic_write_parquet, read_all, read_parquet

log = logging.getLogger(__name__)
ENV_KEY = "ELEVENLABS_API_KEY"
RETRYABLE = {408, 409, 425, 429, 500, 502, 503, 504}


class BudgetExceeded(RuntimeError):
    pass


class ScribeError(RuntimeError):
    pass


def api_key() -> str | None:
    v = os.environ.get(ENV_KEY, "").strip()
    return v or None


def redact(msg: str) -> str:
    key = api_key()
    return msg.replace(key, "***") if key else msg


# --------------------------------------------------------------------------- sampling + cost


def stratified_sample(
    labels: pd.DataFrame, n: int | None, none_share: float, seed: int
) -> pd.DataFrame:
    """Sample ids stratified by corruption type; returns id, corruption, weight.

    ``weight`` = stratum population / stratum sample size, so metrics can be re-weighted back to
    the real prevalence (the sample deliberately over-represents rare corruption types).
    """
    if n is None or n >= len(labels):
        out = labels[["id", "corruption"]].copy()
        out["weight"] = 1.0
        return out.sort_values("id").reset_index(drop=True)
    rng = np.random.default_rng(seed)
    groups = {t: g for t, g in labels.groupby("corruption")}
    others = sorted(t for t in groups if t != "none")
    alloc = {"none": min(round(n * none_share), len(groups.get("none", [])))}
    left = n - alloc["none"]
    # equal split across corruption types, capped by availability, remainder redistributed
    while others and left > 0:
        open_types = [t for t in others if alloc.get(t, 0) < len(groups[t])]
        if not open_types:
            break
        share = max(1, left // len(open_types))
        for t in open_types:
            take = min(share, len(groups[t]) - alloc.get(t, 0), left)
            alloc[t] = alloc.get(t, 0) + take
            left -= take
            if left == 0:
                break
    parts = []
    for t, k in alloc.items():
        if k <= 0 or t not in groups:
            continue
        g = groups[t].sort_values("id")
        pick = g.iloc[np.sort(rng.choice(len(g), size=k, replace=False))]
        parts.append(pick[["id", "corruption"]].assign(weight=len(g) / k))
    return pd.concat(parts).sort_values("id").reset_index(drop=True)


def estimate(durations_s: np.ndarray, cached: np.ndarray, price_per_hour: float) -> dict:
    d = np.asarray(durations_s, dtype=float)
    c = np.asarray(cached, dtype=bool)
    to_call = float(d[~c].sum())
    return {
        "clips": len(d),
        "cached_clips": int(c.sum()),
        "api_calls": int((~c).sum()),
        "audio_minutes_total": float(d.sum() / 60),
        "audio_minutes_billed": to_call / 60,
        "estimated_usd": to_call / 3600 * price_per_hour,
    }


# ------------------------------------------------------------------------------------ cache


class Cache:
    def __init__(self, directory: Path):
        self.dir = Path(directory)

    @staticmethod
    def key(audio: bytes, model_id: str, params: dict) -> str:
        h = hashlib.sha256(audio)
        h.update(json.dumps({"model_id": model_id, **params}, sort_keys=True).encode())
        return h.hexdigest()

    def path(self, key: str) -> Path:
        return self.dir / key[:2] / f"{key}.json"

    def get(self, key: str) -> dict | None:
        p = self.path(key)
        return json.loads(p.read_text()) if p.exists() else None

    def put(self, key: str, value: dict) -> None:
        atomic_write_json(value, self.path(key))


# ----------------------------------------------------------------------------------- client


def request_params(scfg) -> dict:
    return {
        "language_code": scfg.language_code,
        "tag_audio_events": False,  # no "(laughter)" tokens in the text we score
        "timestamps_granularity": "none",
    }


def _to_dict(resp) -> dict:
    d = resp.model_dump() if hasattr(resp, "model_dump") else dict(resp.dict())
    keep = (
        "text",
        "language_code",
        "language_probability",
        "audio_duration_secs",
        "transcription_id",
    )
    return {k: d.get(k) for k in keep}


def _retry_after(err) -> float | None:
    headers = {str(k).lower(): v for k, v in (getattr(err, "headers", None) or {}).items()}
    for name, scale in (("retry-after-ms", 1e-3), ("retry-after", 1.0)):
        try:
            if name in headers:
                return max(0.0, float(headers[name]) * scale)
        except (TypeError, ValueError):
            pass
    return None


class ScribeClient:
    def __init__(self, scfg, client=None, sleep: Callable[[float], None] = time.sleep):
        self.cfg = scfg
        self._sleep = sleep
        if client is None:
            from elevenlabs.client import ElevenLabs

            client = ElevenLabs(api_key=api_key(), timeout=scfg.timeout_s)
        self.client = client

    def transcribe(self, audio: bytes) -> dict:
        last = None
        for attempt in range(self.cfg.max_attempts):
            try:
                resp = self.client.speech_to_text.convert(
                    model_id=self.cfg.model_id,
                    file=("clip.flac", audio, "audio/flac"),
                    request_options={"max_retries": 0},  # retries handled here, visibly
                    **request_params(self.cfg),
                )
                return _to_dict(resp)
            except Exception as e:  # SDK ApiError, httpx transport errors, timeouts
                status = getattr(e, "status_code", None)
                transient = status in RETRYABLE or (status is None and _is_network_error(e))
                last = f"{type(e).__name__} (HTTP {status})" if status else type(e).__name__
                if not transient or attempt == self.cfg.max_attempts - 1:
                    body = str(getattr(e, "body", "") or e)[:300]
                    raise ScribeError(redact(f"{last}: {body}")) from None
                wait = _retry_after(e)
                if wait is None:
                    wait = min(60.0, 2**attempt) * (0.5 + random.random() / 2)
                log.warning("[scribe] %s, retry %d/%d in %.1fs",
                            last, attempt + 1, self.cfg.max_attempts - 1, wait)  # fmt: skip
                self._sleep(wait)
        raise ScribeError(redact(str(last)))


def _is_network_error(e: Exception) -> bool:
    names = {c.__name__ for c in type(e).__mro__}
    return bool(names & {"TransportError", "TimeoutException", "ConnectionError", "TimeoutError"})


def transcribe_all(items: list[tuple[str, bytes]], client: ScribeClient, cache: Cache,
                   concurrency: int) -> dict[str, dict]:  # fmt: skip
    """id -> response dict; cached responses are reused, misses fetched concurrently."""
    params = {"model_id": client.cfg.model_id, **request_params(client.cfg)}
    results, todo = {}, []
    for cid, audio in items:
        k = Cache.key(audio, client.cfg.model_id, params)
        hit = cache.get(k)
        if hit is not None:
            results[cid] = hit | {"cached": True}
        else:
            todo.append((cid, audio, k))

    def work(job):
        cid, audio, k = job
        resp = client.transcribe(audio)
        cache.put(k, resp)
        return cid, resp

    done = 0
    with cf.ThreadPoolExecutor(max_workers=max(1, concurrency)) as pool:
        for cid, resp in pool.map(work, todo):
            results[cid] = resp | {"cached": False}
            done += 1
            if done % 50 == 0:
                log.info("[scribe] %d/%d API calls done", done, len(todo))
    return results


# ------------------------------------------------------------------------------------ stage


def plan(cfg: Config, paths) -> tuple[pd.DataFrame, dict]:
    """Sample + trimmed FLAC audio + cost estimate. Makes no API calls."""
    scfg = cfg.scribe
    labels = read_parquet(paths.labels, ["id", "corruption"])
    sample = stratified_sample(labels, scfg.sample_size, scfg.none_share, cfg.seed)
    wanted = set(sample["id"])
    from voicesieve.stages.segment import load_trimmed

    rows = []
    for shard in sorted(p.stem for p in paths.stage("ingest").glob("shard-*.parquet")):
        ids = read_parquet(paths.stage_shard("ingest", shard), ["id"])["id"]
        if not wanted & set(ids):
            continue
        d = load_trimmed(paths, shard, cfg.ingest.target_sr)
        for cid, w in zip(d["id"], d["wav"], strict=True):
            if cid in wanted and len(w) >= cfg.ingest.target_sr // 10:  # API minimum 100 ms
                rows.append({"id": cid, "audio": A.encode(w, cfg.ingest.target_sr, "FLAC"),
                             "duration_s": len(w) / cfg.ingest.target_sr})  # fmt: skip
    items = sample.merge(pd.DataFrame(rows), on="id")
    cache = Cache(scfg.cache_dir)
    params = request_params(scfg)
    items["cached"] = [
        cache.get(Cache.key(a, scfg.model_id, {"model_id": scfg.model_id, **params})) is not None
        for a in items["audio"]
    ]
    est = estimate(items["duration_s"], items["cached"], scfg.price_per_hour_usd)
    est |= {"model_id": scfg.model_id, "sample_size": scfg.sample_size,
            "max_cost_usd": scfg.max_cost_usd,
            "per_type": items["corruption"].value_counts().to_dict()}  # fmt: skip
    return items, est


def run(cfg: Config, paths) -> dict:
    if not api_key():  # checked first: without a key nothing else is touched
        log.warning("[scribe] skipped: %s is not set (see .env.example)", ENV_KEY)
        return {"skipped": True}
    scfg = cfg.scribe
    items, est = plan(cfg, paths)
    log.info("[scribe] %d clips (%d cached), %.1f audio min to bill, est. $%.3f (budget $%.2f)",
             est["clips"], est["cached_clips"], est["audio_minutes_billed"],
             est["estimated_usd"], scfg.max_cost_usd)  # fmt: skip
    if est["estimated_usd"] > scfg.max_cost_usd:
        raise BudgetExceeded(
            f"estimated ${est['estimated_usd']:.2f} exceeds scribe.max_cost_usd="
            f"{scfg.max_cost_usd}; raise it (e.g. --set scribe.max_cost_usd=...) to approve"
        )
    client = ScribeClient(scfg)
    t0 = time.perf_counter()
    res = transcribe_all(list(zip(items["id"], items["audio"], strict=True)), client,
                         Cache(scfg.cache_dir), scfg.concurrency)  # fmt: skip
    wall = time.perf_counter() - t0
    out = score(items.drop(columns=["audio"]), res, cfg, paths)
    d = paths.stage("scribe")
    atomic_write_parquet(out, d / "result.parquet")
    atomic_write_json(est | {"wall_s": wall}, d / "estimate.json")
    return {"clips": len(out), "audio_hours": float(items["duration_s"].sum() / 3600),
            "api_calls": est["api_calls"], "estimated_usd": est["estimated_usd"]}  # fmt: skip


def score(items: pd.DataFrame, res: dict[str, dict], cfg: Config, paths) -> pd.DataFrame:
    """Scribe WER vs. the provided label, normalised exactly like the Whisper check."""
    from transformers import WhisperTokenizer

    from voicesieve.stages.transcript import wer_stats

    norm = WhisperTokenizer.from_pretrained(cfg.transcript.model).normalize
    tr = read_all(paths.stage("transcript"), ["id", "ref_norm"])
    items = items.merge(tr, on="id", how="left")
    rows = []
    for r in items.itertuples():
        resp = res.get(r.id, {})
        hyp = norm(resp.get("text") or "")
        s = wer_stats(r.ref_norm or "", hyp)
        rows.append({"id": r.id, "weight": r.weight, "scribe_text": resp.get("text"),
                     "scribe_norm": hyp, "scribe_wer": s["wer"], "scribe_cer": s["cer"],
                     "scribe_language": resp.get("language_code"),
                     "scribe_cached": bool(resp.get("cached"))})  # fmt: skip
    return pd.DataFrame(rows)
