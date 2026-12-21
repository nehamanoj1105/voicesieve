"""Typed configuration loaded from a single YAML file.

Every knob of the pipeline lives here so a run is fully described by (code version, config).
Each stage fingerprints *its own* section plus its upstream fingerprints, so changing e.g. the
Whisper model only invalidates the transcript stage and everything downstream of it.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import ClassVar, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field


class _Section(BaseModel):
    model_config = ConfigDict(extra="forbid")


class PathsConfig(_Section):
    data_dir: Path = Path("data")
    run_dir: Path = Path("runs/default")
    models_dir: Path = Path("data/models")


class DataConfig(_Section):
    # "librispeech": openslr/librispeech_asr dev-clean + dev-other parquet files.
    # "librispeech_dummy": hf-internal-testing/librispeech_asr_dummy (73 clips) for CI.
    source: Literal["librispeech", "librispeech_dummy"] = "librispeech"
    splits: list[str] = ["clean/validation", "other/validation"]
    max_clips: int | None = None  # cap for quick experiments
    heldout_speaker_frac: float = 0.2  # clean, never-curated test speakers for downstream eval


class CorruptConfig(_Section):
    target_fraction: float = 0.30  # fraction of rows in the dirty pool that carry a corruption
    # relative weights over corruption types (normalised internally)
    weights: dict[str, float] = Field(
        default_factory=lambda: {
            "noise": 0.17,
            "clipping": 0.12,
            "long_silence": 0.10,
            "truncation": 0.12,
            "wrong_transcript": 0.10,
            "garbled_transcript": 0.10,
            "dup_exact": 0.07,
            "dup_reencode": 0.07,
            "dup_pitch": 0.07,
            "dup_speed": 0.08,
        }
    )
    snr_db: tuple[float, float] = (-5.0, 5.0)
    clip_gain_db: tuple[float, float] = (12.0, 24.0)
    silence_s: tuple[float, float] = (4.0, 10.0)
    truncate_keep: tuple[float, float] = (0.35, 0.65)
    garble_frac: tuple[float, float] = (0.3, 0.6)
    pitch_semitones: tuple[float, float] = (1.0, 3.0)
    speed_rate: tuple[float, float] = (1.1, 1.25)
    format_variety_frac: float = 0.10  # clean clips stored as 44.1 kHz stereo WAV


class ExecutionConfig(_Section):
    executor: Literal["auto", "ray", "process", "serial"] = "auto"
    num_workers: int = 8
    shard_size: int = 256
    device: Literal["auto", "cpu", "cuda"] = "auto"


class IngestConfig(_Section):
    target_sr: int = 16000


class SegmentConfig(_Section):
    vad_threshold: float = 0.5
    min_speech_ratio: float = 0.3  # below this the clip is dropped (too little speech)
    max_edge_silence_s: float = 1.0  # longer leading/trailing silence -> trimmed ("repair")
    trim_pad_s: float = 0.25  # silence kept around speech after trimming
    min_speech_s: float = 0.5


class QualityConfig(_Section):
    dnsmos: bool = True
    dnsmos_url: str = (
        "https://github.com/microsoft/DNS-Challenge/raw/master/DNSMOS/DNSMOS/sig_bak_ovr.onnx"
    )
    # Reference DNSMOS slides a 9.01 s window with a 1 s hop (~7 windows for a 15 s clip at
    # ~0.5 s CPU each). Non-overlapping windows give the same clip mean far cheaper.
    dnsmos_hop_s: float = 9.01
    frame_ms: float = 25.0


class TranscriptConfig(_Section):
    model: str = "openai/whisper-base"
    batch_size: int = 16
    max_new_tokens: int = 160
    fp16: bool = True


class FingerprintConfig(_Section):
    bins: int = 128
    frame_ms: float = 20.0


class DedupConfig(_Section):
    emb_knn: int = 10
    emb_cos_high: float = 0.985  # embedding-only near-dup threshold
    emb_cos_low: float = 0.90  # embedding agreement required for text-based candidates
    text_jaccard: float = 0.7  # MinHash-LSH threshold on ASR-hypothesis char 5-grams
    num_perm: int = 128
    shingle: int = 5
    max_dur_ratio: float = 1.4
    # energy-envelope fingerprint (pitch/tempo/codec invariant) + weak ASR-text agreement guard
    env_corr: float = 0.9
    env_max_dur_ratio: float = 1.3
    env_min_text_jaccard: float = 0.1


class ScribeConfig(_Section):
    """Optional ElevenLabs Scribe transcript check (needs ELEVENLABS_API_KEY; costs money)."""

    # operational knobs that cannot change the stage's output stay out of its fingerprint
    NOT_FINGERPRINTED: ClassVar[set[str]] = {
        "enabled", "max_cost_usd", "price_per_hour_usd", "concurrency", "max_attempts", "timeout_s",
    }  # fmt: skip

    enabled: bool = False
    model_id: str = "scribe_v3"
    language_code: str = "en"
    sample_size: int | None = 500  # stratified across corruption types; null = every clip
    none_share: float = 0.3  # share of the sample drawn from uncorrupted clips
    max_cost_usd: float = 0.50  # refuse to start above this estimate (raise to approve)
    price_per_hour_usd: float = 0.20  # elevenlabs.io/pricing/api, checked 2026-12-21
    concurrency: int = 4  # below the lowest plan's batch concurrency limit
    max_attempts: int = 6
    timeout_s: float = 120.0
    cache_dir: Path = Path("data/cache/elevenlabs")


class HeuristicConfig(_Section):
    """A-priori thresholds (NOT tuned on labels) for the heuristic baseline filter."""

    snr_db_min: float = 12.0
    clipping_ratio_max: float = 0.002
    wer_max: float = 0.4
    dnsmos_ovr_min: float = 2.6
    min_speech_ratio: float = 0.3


class ClassifyConfig(_Section):
    model: Literal["logreg", "mlp"] = "logreg"
    folds: int = 5
    threshold: float = 0.5
    use_embeddings: bool = True
    decision: Literal["learned", "heuristic", "union"] = "learned"


class FinetuneConfig(_Section):
    enabled: bool = True
    model: str = "openai/whisper-tiny"
    arms: list[str] = ["raw", "random_subset", "curated", "oracle"]
    steps: int = 300
    batch_size: int = 16
    lr: float = 1e-5
    warmup_steps: int = 30
    seeds: list[int] = [0]
    eval_max_clips: int | None = None
    max_audio_s: float = 30.0


class ProbeConfig(_Section):
    enabled: bool = True
    model: str = "openai/whisper-base"  # frozen encoder
    hidden: int = 256
    steps: int = 1500
    batch_size: int = 32
    lr: float = 2e-3
    seeds: list[int] = [0, 1, 2]
    max_audio_s: float = 30.0


class EvalConfig(_Section):
    finetune: FinetuneConfig = Field(default_factory=FinetuneConfig)
    probe: ProbeConfig = Field(default_factory=ProbeConfig)


class Config(_Section):
    seed: int = 1337
    paths: PathsConfig = Field(default_factory=PathsConfig)
    data: DataConfig = Field(default_factory=DataConfig)
    corrupt: CorruptConfig = Field(default_factory=CorruptConfig)
    execution: ExecutionConfig = Field(default_factory=ExecutionConfig)
    ingest: IngestConfig = Field(default_factory=IngestConfig)
    segment: SegmentConfig = Field(default_factory=SegmentConfig)
    quality: QualityConfig = Field(default_factory=QualityConfig)
    transcript: TranscriptConfig = Field(default_factory=TranscriptConfig)
    fingerprint: FingerprintConfig = Field(default_factory=FingerprintConfig)
    dedup: DedupConfig = Field(default_factory=DedupConfig)
    scribe: ScribeConfig = Field(default_factory=ScribeConfig)
    heuristic: HeuristicConfig = Field(default_factory=HeuristicConfig)
    classify: ClassifyConfig = Field(default_factory=ClassifyConfig)
    eval: EvalConfig = Field(default_factory=EvalConfig)

    @property
    def dataset_dir(self) -> Path:
        """Prepared (dirty) dataset location; shared across runs with the same data config."""
        return self.paths.data_dir / "prepared" / self.hash_sections("data", "corrupt", "seed")[:12]

    def hash_sections(self, *sections: str) -> str:
        payload = {s: _jsonable(getattr(self, s)) for s in sections}
        blob = json.dumps(payload, sort_keys=True, default=str).encode()
        return hashlib.sha256(blob).hexdigest()


def _jsonable(obj):
    if isinstance(obj, BaseModel):
        return obj.model_dump(mode="json", exclude=getattr(obj, "NOT_FINGERPRINTED", set()))
    return obj


def load_config(path: str | Path, overrides: list[str] | None = None) -> Config:
    """Load YAML and apply dotted overrides like ``execution.num_workers=4``."""
    raw = yaml.safe_load(Path(path).read_text()) or {}
    for ov in overrides or []:
        key, _, value = ov.partition("=")
        node = raw
        parts = key.split(".")
        for p in parts[:-1]:
            node = node.setdefault(p, {})
        node[parts[-1]] = yaml.safe_load(value)
    return Config.model_validate(raw)
