import numpy as np
import pytest

from voicesieve.data import corrupt as C
from voicesieve.data.prepare import make_plan, opaque_id, plan_counts, split_speakers

from .conftest import SR, speechlike


@pytest.mark.parametrize("kind", ["white", "pink", "brown"])
@pytest.mark.parametrize("target", [-5.0, 0.0, 5.0])
def test_add_noise_hits_target_snr(kind, target):
    rng = np.random.default_rng(0)
    x = speechlike(3)
    y = C.add_noise(x, target, C.colored_noise(len(x), kind, rng))
    # y = g * (x + noise); estimate g by projection (noise ~ uncorrelated with x)
    g = float(np.dot(y, x) / np.dot(x, x))
    resid = y - g * x
    est = 10 * np.log10(np.mean((g * x) ** 2) / np.mean(resid**2))
    assert abs(est - target) < 1.5
    assert np.max(np.abs(y)) <= 1.0


def test_hard_clip_saturates():
    y = C.hard_clip(speechlike(2), gain_db=18)
    assert np.isclose(np.max(np.abs(y)), 0.99)
    assert np.mean(np.abs(y) >= 0.99) > 0.01


def test_edge_silence_and_truncation():
    rng = np.random.default_rng(0)
    x = speechlike(2)
    y = C.add_edge_silence(x, SR, 3.0, 2.0, rng)
    assert len(y) == len(x) + 5 * SR
    assert np.max(np.abs(y[: 3 * SR])) < 3e-3  # -70 dBFS floor
    assert len(C.truncate(x, 0.5)) == len(x) // 2


def test_speed_and_pitch_lengths():
    x = speechlike(2)
    assert abs(len(C.change_speed(x, 1.25)) - len(x) / 1.25) < 10
    assert len(C.pitch_shift(x, SR, 2.0)) == len(x)


def test_garble_changes_text_deterministically():
    vocab = ["alpha", "beta", "gamma"]
    t = "the quick brown fox jumps over the lazy dog"
    a = C.garble(t, 0.5, vocab, np.random.default_rng(1))
    b = C.garble(t, 0.5, vocab, np.random.default_rng(1))
    assert a == b and a != t


def test_plan_counts_targets_fraction():
    w = {"noise": 0.5, "dup_exact": 0.5}
    c = plan_counts(1000, 0.3, w)
    total_rows = 1000 + c["dup_exact"]
    assert abs(sum(c.values()) / total_rows - 0.3) < 0.01


def test_make_plan_and_speaker_split(cfg):
    import pandas as pd

    pool = pd.DataFrame(
        {
            "orig_id": [f"s{i // 10}-{i}" for i in range(200)],
            "audio": [b""] * 200,
            "text": [f"text {i}" for i in range(200)],
            "speaker_id": [i // 10 for i in range(200)],
            "subset": ["clean"] * 200,
        }
    )
    held = split_speakers(pool, 0.2, 0)
    assert len(held) == 4
    plan = make_plan(pool, cfg)
    frac = (plan["corruption"] != "none").mean()
    assert 0.25 < frac < 0.35
    dups = plan[plan["corruption"].str.startswith("dup_")]
    srcs = set(dups["source_orig_id"])
    # duplicate sources are clean originals
    assert (plan[plan["orig_id"].isin(srcs)]["corruption"] == "none").all()
    assert plan["id"].is_unique
    assert opaque_id(1, "x") != opaque_id(2, "x")


def test_heldout_fallback_for_tiny_single_speaker_sets():
    import pandas as pd

    from voicesieve.data.prepare import split_heldout

    one = pd.DataFrame({"speaker_id": [1] * 20, "subset": ["clean"] * 20})
    assert split_heldout(one, 0.25, 0).sum() == 5
    many = pd.DataFrame({"speaker_id": np.repeat(np.arange(10), 4), "subset": ["clean"] * 40})
    m = split_heldout(many, 0.2, 0)
    assert not set(many.speaker_id[m]) & set(many.speaker_id[~m])  # speaker-disjoint
