import numpy as np

from voicesieve import audio as A
from voicesieve.stages.ingest import ingest_one

from .conftest import SR, speechlike


def test_stereo_44k_wav_normalised_to_16k_mono():
    x = speechlike(1.5)
    y = A.resample(x, SR, 44100)
    data = A.encode(np.stack([y, y], 1), 44100, "WAV")
    out = ingest_one(data, SR)
    assert out["decode_ok"]
    assert out["orig_sr"] == 44100 and out["orig_channels"] == 2
    assert abs(out["duration_s"] - 1.5) < 0.01
    z, sr = A.decode(out["audio"])
    assert sr == SR and z.shape[1] == 1


def test_pcm_hash_is_container_independent():
    x = A.quantize16(speechlike(1.0))
    a = ingest_one(A.encode(x, SR, "FLAC"), SR)
    b = ingest_one(A.encode(x, SR, "WAV"), SR)
    assert a["file_hash"] != b["file_hash"]
    assert a["pcm_hash"] == b["pcm_hash"]


def test_undecodable_bytes_are_flagged_not_fatal():
    out = ingest_one(b"not audio at all", SR)
    assert out["decode_ok"] is False and out["audio"] == b""


def test_loudness_sane():
    x = speechlike(2.0)
    assert -40 < A.loudness_lufs(x, SR) < 0
    assert np.isnan(A.loudness_lufs(x[:100], SR))
