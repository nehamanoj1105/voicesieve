import numpy as np

from voicesieve.stages.transcript import asr_windows, wer_stats

SR = 16000


def test_short_clip_single_window():
    assert asr_windows(10 * SR, np.array([[0, 10 * SR]]), SR) == [(0, 10 * SR)]


def test_long_clip_split_at_pauses():
    segs = np.array([[0, 12 * SR], [13 * SR, 25 * SR], [26 * SR, 40 * SR]])
    w = asr_windows(40 * SR, segs, SR)
    assert w[0] == (0, int(25.5 * SR)) and w[-1][1] == 40 * SR
    assert all(b - a <= 29.5 * SR for a, b in w)
    assert all(w[i][1] == w[i + 1][0] for i in range(len(w) - 1))


def test_long_clip_without_pauses_hard_cut():
    w = asr_windows(70 * SR, np.array([[0, 70 * SR]]), SR)
    assert len(w) == 3 and all(b - a <= 29.5 * SR for a, b in w)


def test_wer_stats():
    assert wer_stats("a b c d", "a b c d")["wer"] == 0
    s = wer_stats("a b c d", "a b")
    assert s["wer"] == 0.5 and s["del_rate"] == 0.5
    assert wer_stats("a b", "")["wer"] == 1.0
    assert wer_stats("", "")["wer"] == 0.0
