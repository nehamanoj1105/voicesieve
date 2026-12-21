"""ElevenLabs Scribe stage, with the API mocked (no network, no key, no cost)."""

import logging

import numpy as np
import pandas as pd
import pytest

from voicesieve.config import ScribeConfig
from voicesieve.eval.filter_eval import scribe_comparison
from voicesieve.stages import scribe as S

FAKE_KEY = "sk_test_0123456789abcdef_do_not_leak"


class FakeApiError(Exception):
    """Mimics elevenlabs.core.api_error.ApiError (status_code, headers, body)."""

    def __init__(self, status_code, headers=None, body=None):
        super().__init__(f"status {status_code}")
        self.status_code, self.headers, self.body = status_code, headers or {}, body


class FakeResponse:
    def __init__(self, text):
        self.text = text

    def model_dump(self):
        return {"text": self.text, "language_code": "eng", "language_probability": 0.99,
                "audio_duration_secs": 1.0, "words": []}  # fmt: skip


class FakeSTT:
    def __init__(self, script):
        self.script = list(script)  # items: exception instances or response texts
        self.calls = []

    def convert(self, **kw):
        self.calls.append(kw)
        item = self.script.pop(0) if self.script else "hello world"
        if isinstance(item, Exception):
            raise item
        return FakeResponse(item)


class FakeSDK:
    def __init__(self, script=()):
        self.speech_to_text = FakeSTT(script)


def _client(script=(), **cfg):
    sleeps = []
    c = S.ScribeClient(ScribeConfig(**cfg), client=FakeSDK(script), sleep=sleeps.append)
    return c, sleeps


def test_skipped_cleanly_without_key(monkeypatch, caplog):
    monkeypatch.delenv(S.ENV_KEY, raising=False)
    with caplog.at_level(logging.WARNING):
        assert S.run(None, None) == {"skipped": True}  # returns before touching cfg/paths
    assert "skipped" in caplog.text


def test_request_uses_documented_model_and_params():
    c, _ = _client(["the cat sat"])
    out = c.transcribe(b"flac-bytes")
    call = c.client.speech_to_text.calls[0]
    assert call["model_id"] == "scribe_v3"
    assert call["file"][0] == "clip.flac" and call["file"][1] == b"flac-bytes"
    assert call["timestamps_granularity"] == "none" and call["tag_audio_events"] is False
    assert call["request_options"] == {"max_retries": 0}
    assert out["text"] == "the cat sat" and "words" not in out


def test_retries_rate_limits_honouring_retry_after():
    c, sleeps = _client([FakeApiError(429, {"Retry-After": "2"}),
                         FakeApiError(503), "ok text"])  # fmt: skip
    assert c.transcribe(b"x")["text"] == "ok text"
    assert sleeps[0] == 2.0 and len(sleeps) == 2 and 0 < sleeps[1] <= 2.0
    assert len(c.client.speech_to_text.calls) == 3


def test_gives_up_after_max_attempts_and_on_client_errors():
    c, sleeps = _client([FakeApiError(429)] * 3, max_attempts=3)
    with pytest.raises(S.ScribeError):
        c.transcribe(b"x")
    assert len(sleeps) == 2
    c, sleeps = _client([FakeApiError(401, body="invalid api key")])
    with pytest.raises(S.ScribeError, match="401"):
        c.transcribe(b"x")
    assert sleeps == []  # auth errors are not retried


def test_key_is_redacted_from_errors(monkeypatch):
    monkeypatch.setenv(S.ENV_KEY, FAKE_KEY)
    c, _ = _client([FakeApiError(400, body=f"bad request for key {FAKE_KEY}")])
    with pytest.raises(S.ScribeError) as e:
        c.transcribe(b"x")
    assert FAKE_KEY not in str(e.value) and "***" in str(e.value)


def test_cache_makes_reruns_free_and_never_stores_key(tmp_path, monkeypatch, caplog):
    monkeypatch.setenv(S.ENV_KEY, FAKE_KEY)
    cache = S.Cache(tmp_path / "cache")
    items = [(f"c{i}", f"audio-{i}".encode()) for i in range(6)]
    c, _ = _client([f"text {i}" for i in range(6)])
    with caplog.at_level(logging.DEBUG):
        first = S.transcribe_all(items, c, cache, concurrency=3)
    assert len(c.client.speech_to_text.calls) == 6 and not any(r["cached"] for r in first.values())
    c2, _ = _client()
    second = S.transcribe_all(items, c2, cache, concurrency=3)
    assert c2.client.speech_to_text.calls == []  # all served from disk
    assert all(r["cached"] for r in second.values())
    assert {k: v["text"] for k, v in first.items()} == {k: v["text"] for k, v in second.items()}
    # a different model id is a different cache entry
    c3, _ = _client(model_id="scribe_v2")
    S.transcribe_all(items[:1], c3, cache, concurrency=1)
    assert len(c3.client.speech_to_text.calls) == 1
    for f in (tmp_path / "cache").rglob("*"):
        if f.is_file():
            assert FAKE_KEY not in f.read_text()
    assert FAKE_KEY not in caplog.text


def test_stratified_sample():
    labels = pd.DataFrame({
        "id": [f"u{i:04d}" for i in range(1000)],
        "corruption": ["none"] * 700 + ["noise"] * 200 + ["wrong_transcript"] * 60 + ["clipping"] * 40,
    })  # fmt: skip
    s = S.stratified_sample(labels, 100, 0.3, seed=0)
    counts = s["corruption"].value_counts().to_dict()
    assert len(s) == 100 and counts["none"] == 30
    split = [counts["noise"], counts["wrong_transcript"], counts["clipping"]]
    assert sum(split) == 70 and max(split) - min(split) <= 1  # equal split across types
    assert abs(s.loc[s.corruption == "none", "weight"].iloc[0] - 700 / 30) < 1e-9
    assert s.equals(S.stratified_sample(labels, 100, 0.3, seed=0))  # deterministic
    full = S.stratified_sample(labels, None, 0.3, seed=0)
    assert len(full) == 1000 and (full["weight"] == 1).all()
    # tiny strata are capped and the rest redistributed
    small = S.stratified_sample(labels, 300, 0.1, seed=0)
    assert len(small) == 300 and small["corruption"].value_counts()["clipping"] == 40


def test_estimate_and_budget_math():
    est = S.estimate(np.array([1800.0, 1800.0, 600.0]), np.array([False, False, True]), 0.20)
    assert est["api_calls"] == 2 and est["cached_clips"] == 1
    assert abs(est["estimated_usd"] - 0.20) < 1e-12  # one billed hour
    assert abs(est["audio_minutes_billed"] - 60) < 1e-9


def test_comparison_and_or_logic():
    df = pd.DataFrame({
        "id": list("abcdef"),
        "corruption": ["wrong_transcript", "garbled_transcript", "noise", "none", "none", "garbled_transcript"],
        "wer": [1.0, 0.6, 0.9, 0.05, 0.5, 0.2],
    })  # fmt: skip
    sc = pd.DataFrame({"id": list("abcdef"), "weight": 1.0,
                       "scribe_wer": [1.0, 0.1, 0.1, 0.0, 0.6, 0.5]})  # fmt: skip
    r = scribe_comparison(df, sc, threshold=0.4)
    s = {k: v["sample"] for k, v in r["rules"].items()}
    # positives: a, b, f.  whisper flags a,b,c,e ; scribe flags a,e,f
    assert s["whisper_only"]["recall"] == 2 / 3 and s["whisper_only"]["precision"] == 0.5
    assert s["scribe_only"]["recall"] == 2 / 3 and s["scribe_only"]["precision"] == 2 / 3
    assert s["both_agree"]["recall"] == 1 / 3 and s["both_agree"]["precision"] == 0.5
    assert s["either"]["recall"] == 1.0 and s["either"]["precision"] == 3 / 5
    assert r["flag_rate_by_type"]["noise"]["whisper_only"] == 1.0
    assert r["flag_rate_by_type"]["noise"]["scribe_only"] == 0.0
