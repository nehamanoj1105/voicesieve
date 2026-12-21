"""Sharded Parquet storage with atomic writes and stage fingerprints.

Layout of a run directory::

    runs/<name>/stages/<stage>/_stage.json        fingerprint of (stage code version, config, upstream)
    runs/<name>/stages/<stage>/shard-00000.parquet
    runs/<name>/metrics/<stage>.json              throughput for the last execution

A shard file only appears once it is fully written (write to tmp + ``os.replace``), so a crashed
or interrupted run can always be resumed: present shards are complete, missing ones are redone.
If the fingerprint changes (config edit / code version bump) the stage directory is wiped.
"""

from __future__ import annotations

import json
import os
import shutil
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

SHARD_FMT = "shard-{:05d}"


def shard_name(i: int) -> str:
    return SHARD_FMT.format(i)


def list_shards(directory: Path) -> list[str]:
    return sorted(p.stem for p in Path(directory).glob("shard-*.parquet"))


def atomic_write_parquet(df: pd.DataFrame, path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    table = pa.Table.from_pandas(df.reset_index(drop=True), preserve_index=False)
    pq.write_table(table, tmp, compression="zstd")
    os.replace(tmp, path)


def atomic_write_json(obj, path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    tmp.write_text(json.dumps(obj, indent=2, default=str))
    os.replace(tmp, path)


def read_parquet(path: Path, columns: list[str] | None = None) -> pd.DataFrame:
    return pq.read_table(path, columns=columns).to_pandas()


def read_all(directory: Path, columns: list[str] | None = None) -> pd.DataFrame:
    files = sorted(Path(directory).glob("shard-*.parquet"))
    if not files:
        raise FileNotFoundError(f"no shards in {directory}")
    return pd.concat([read_parquet(f, columns) for f in files], ignore_index=True)


def ensure_stage_dir(directory: Path, fingerprint: str) -> bool:
    """Create/validate a stage dir. Returns True if existing outputs are reusable."""
    directory = Path(directory)
    meta = directory / "_stage.json"
    if meta.exists():
        old = json.loads(meta.read_text()).get("fingerprint")
        if old == fingerprint:
            return True
        shutil.rmtree(directory)
    directory.mkdir(parents=True, exist_ok=True)
    atomic_write_json({"fingerprint": fingerprint}, meta)
    return False


def stage_fingerprint(directory: Path) -> str | None:
    meta = Path(directory) / "_stage.json"
    if not meta.exists():
        return None
    return json.loads(meta.read_text()).get("fingerprint")
