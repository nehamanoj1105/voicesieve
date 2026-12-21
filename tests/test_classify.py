import numpy as np
import pandas as pd

from voicesieve.config import HeuristicConfig
from voicesieve.stages.classify import FEATURES, heuristic, oof_scores, speaker_folds


def test_speaker_folds_are_disjoint_by_speaker():
    spk = np.repeat(np.arange(20), 5)
    f = speaker_folds(spk, 5, 0)
    for s in range(20):
        assert len(set(f[spk == s])) == 1
    assert len(set(f)) == 5


def test_heuristic_rules_and_reasons():
    df = pd.DataFrame(
        {
            "snr_db": [30, 5, 30],
            "clipping_ratio": [0, 0, 0.05],
            "wer": [0.05, 0.1, 0.9],
            "dnsmos_ovr": [3.2, 3.0, 3.1],
            "speech_ratio": [0.8, 0.8, 0.8],
        }
    )
    drop, reasons = heuristic(df, HeuristicConfig())
    assert drop.tolist() == [False, True, True]
    assert reasons[1] == "low_snr" and reasons[2] == "clipping,high_wer"


def test_oof_scores_learn_a_separable_signal():
    rng = np.random.default_rng(0)
    n = 400
    X = rng.standard_normal((n, len(FEATURES)))
    y = (X[:, FEATURES.index("wer")] > 0.5).astype(int)
    X[3, 0] = np.nan  # NaNs are imputed
    folds = speaker_folds(np.repeat(np.arange(40), 10), 5, 0)
    p = oof_scores(X, y, np.ones(n, bool), folds, "logreg", 0, 0)
    from sklearn.metrics import roc_auc_score

    assert roc_auc_score(y, p) > 0.95
    assert not np.isnan(p).any()
