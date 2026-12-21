"""A trivial shard stage used to test the runner's resume / invalidation logic."""

import os

import pandas as pd

from voicesieve.shards import read_parquet


def process_shard(shard_id, cfg, paths):
    with open(os.environ["FAKE_STAGE_LOG"], "a") as f:
        f.write(shard_id + "\n")
    src = read_parquet(paths.dataset_shards / f"{shard_id}.parquet")
    return pd.DataFrame({"id": src["id"], "duration_s": 1.0})
