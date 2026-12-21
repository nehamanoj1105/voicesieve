from voicesieve.config import SegmentConfig
from voicesieve.stages.segment import segment_features

SR = 16000
S = SegmentConfig(max_edge_silence_s=1.0, trim_pad_s=0.25, min_speech_ratio=0.3)


def test_long_edge_silence_is_trimmed_with_padding():
    n = 12 * SR
    segs = [(5 * SR, 7 * SR), (7 * SR + 4000, 9 * SR)]
    f = segment_features(n, SR, segs, S)
    assert f["needs_trim"]
    assert f["trim_start"] == 5 * SR - SR // 4
    assert f["trim_end"] == 9 * SR + SR // 4
    assert abs(f["lead_silence_s"] - 5) < 1e-6 and abs(f["trail_silence_s"] - 3) < 1e-6
    assert f["speech_ratio"] > f["raw_speech_ratio"]  # ratio measured after repair
    assert not f["too_little_speech"]


def test_normal_clip_untouched_and_end_in_speech():
    n = 4 * SR
    f = segment_features(n, SR, [(int(0.2 * SR), n)], S)
    assert not f["needs_trim"] and (f["trim_start"], f["trim_end"]) == (0, n)
    assert f["ends_in_speech"]


def test_no_speech_is_flagged():
    f = segment_features(3 * SR, SR, [], S)
    assert f["too_little_speech"] and f["speech_s"] == 0


def test_sparse_speech_flagged():
    n = 10 * SR
    segs = [(int(0.5 * SR), int(0.9 * SR)), (int(9.0 * SR), int(9.3 * SR))]
    f = segment_features(n, SR, segs, S)
    assert f["too_little_speech"]
