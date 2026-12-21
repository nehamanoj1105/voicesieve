import numpy as np
import pytest

from voicesieve.config import Config

SR = 16000


def speechlike(seconds: float = 2.0, sr: int = SR, seed: int = 0) -> np.ndarray:
    """Harmonic 'voice' with syllable-rate amplitude modulation (deterministic)."""
    rng = np.random.default_rng(seed)
    t = np.arange(int(seconds * sr)) / sr
    f0 = 120 + 20 * np.sin(2 * np.pi * 0.5 * t)
    phase = 2 * np.pi * np.cumsum(f0) / sr
    x = sum(np.sin(k * phase) / k for k in range(1, 8))
    env = 0.5 * (1 + np.sin(2 * np.pi * 4 * t)) ** 2
    x = x * env + 0.001 * rng.standard_normal(len(t))
    return (0.3 * x / np.max(np.abs(x))).astype(np.float32)


@pytest.fixture
def cfg(tmp_path) -> Config:
    return Config.model_validate(
        {
            "paths": {
                "data_dir": str(tmp_path / "data"),
                "run_dir": str(tmp_path / "run"),
                "models_dir": str(tmp_path / "models"),
            },
            "execution": {"executor": "serial", "num_workers": 1, "shard_size": 4},
            "quality": {"dnsmos": False},
        }
    )
