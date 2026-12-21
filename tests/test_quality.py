import numpy as np

from voicesieve.data.corrupt import add_noise, colored_noise, hard_clip
from voicesieve.stages.quality import (
    clipping_ratio,
    snr_percentile_db,
    snr_vad_db,
    spectral_features,
)

from .conftest import SR, speechlike


def test_clipping_ratio_separates_clipped_from_clean():
    x = speechlike(3)
    assert clipping_ratio(x) < 1e-3
    assert clipping_ratio(hard_clip(x, 18)) > 0.01
    assert clipping_ratio(np.zeros(100)) == 0.0


def _with_gaps(snr_db, seed=0):
    rng = np.random.default_rng(seed)
    speech = speechlike(2)
    gap = np.zeros(SR, np.float32)
    x = np.concatenate([gap, speech, gap])
    mask = np.zeros(len(x), bool)
    mask[SR : SR + len(speech)] = True
    noise = colored_noise(len(x), "white", rng)
    p_s = np.mean(speech**2)
    noise *= np.sqrt(p_s / 10 ** (snr_db / 10))
    return x + noise, mask


def test_snr_estimators_are_monotonic():
    frame = 400
    vad = [snr_vad_db(_with_gaps(s)[0], frame, _with_gaps(s)[1]) for s in (0, 10, 20)]
    pct = [snr_percentile_db(_with_gaps(s)[0], frame) for s in (0, 10, 20)]
    assert vad[0] < vad[1] < vad[2]
    assert pct[0] < pct[1] < pct[2]
    assert abs(vad[1] - 10) < 3  # VAD-based estimate is close to the truth


def test_snr_vad_needs_noise_frames():
    x = speechlike(2)
    assert np.isnan(snr_vad_db(x, 400, np.ones(len(x), bool)))


def test_spectral_flatness_and_rolloff():
    rng = np.random.default_rng(0)
    noisy = add_noise(speechlike(2), -5, colored_noise(2 * SR, "white", rng))
    f_clean, r_clean = spectral_features(speechlike(2), SR)
    f_noisy, r_noisy = spectral_features(noisy, SR)
    assert f_noisy > f_clean and r_noisy > r_clean


def test_dnsmos_window_count(monkeypatch, tmp_path):
    from voicesieve.stages import quality as Q

    calls = []

    class FakeSession:
        def run(self, _, feeds):
            calls.append(feeds["input_1"].shape)
            return [np.array([[3.0, 3.0, 3.0]])]

    monkeypatch.setattr(Q, "_session", lambda _: FakeSession())
    x = speechlike(20)
    Q.dnsmos(x, SR, tmp_path, hop_s=1.0)  # reference: floor(20 - 9.01) + 1 = 11 windows
    assert len(calls) == 11 and calls[0] == (1, int(9.01 * SR))
    calls.clear()
    Q.dnsmos(x, SR, tmp_path, hop_s=9.01)
    assert len(calls) == 2
