import numpy as np
import pandas as pd

from voicesieve.eval.filter_eval import confusion, per_type_recall


def _df():
    return pd.DataFrame(
        {
            "id": ["a", "b", "c", "d", "e"],
            "corruption": ["none", "dup_exact", "noise", "none", "long_silence"],
            "source_id": [None, "a", None, None, None],
            "expected_action": ["keep", "drop", "drop", "keep", "trim"],
            "duration_s": [1.0] * 5,
            "dup_cluster": [0, 0, -1, -1, -1],
            "needs_trim": [False, False, False, False, True],
        }
    )


def test_group_aware_dup_scoring():
    df = _df()
    # dropping the source instead of the copy is equally correct
    m1 = confusion(df, np.array([False, True, True, False, False]))
    m2 = confusion(df, np.array([True, False, True, False, False]))
    assert m1["precision"] == m2["precision"] == 1.0 and m1["recall"] == 1.0
    # dropping both members of a dup pair: one is a false positive
    m3 = confusion(df, np.array([True, True, True, False, False]))
    assert m3["fp"] == 1 and m3["tp"] == 2
    # dropping a clean clip and the repairable one hurts precision
    m4 = confusion(df, np.array([False, True, False, True, True]))
    assert m4["fp"] == 2 and m4["fn"] == 1


def test_per_type_recall():
    df = _df()
    r = per_type_recall(df, np.array([False, True, True, False, False]))
    assert r == {"noise": 1.0, "long_silence": 1.0, "dup_exact": 1.0}
