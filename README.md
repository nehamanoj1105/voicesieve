# voicesieve

A reproducible, resumable, *measurable* data-curation pipeline for speech audio: the kind of
system that prepares TTS/ASR training data. It filters, repairs, deduplicates and scores clips,
and, because a curation pipeline is only as good as you can prove it is, it is evaluated
end-to-end against **ground-truth corruption labels** and a **downstream training experiment**.

## Results (full run: LibriSpeech dev-clean + dev-other, RTX 5070 laptop)

**Setup.** 5,567 LibriSpeech dev clips. 15 speakers (1,195 clips) are held out as a clean test
set. The remaining 4,372 clips become a **dirty pool of 4,790 rows (9.2 h), of which 30.0% carry
a logged corruption**. All numbers below are produced by `voicesieve run` and rendered into
[`docs/REPORT.md`](docs/REPORT.md) (full report) and [`docs/DATA_CARD.md`](docs/DATA_CARD.md).

### 1. Curated data trains a better model for the same compute

A character-CTC head trained **from scratch** on frozen Whisper-base encoder states. Every arm
gets the same 1,500 steps × 32 clips, and all are scored on the held-out speakers
(mean ± std over 3 seeds):

| training arm | clips | held-out WER | held-out CER |
|---|---:|---:|---:|
| raw dirty pool | 4,782 | 53.47 ± 0.24 | 17.84 ± 0.06 |
| random subset (size-matched to curated) | 3,461 | 54.81 ± 0.35 | 18.38 ± 0.21 |
| **voicesieve curated** | **3,461** | **48.51 ± 0.29** | **15.52 ± 0.05** |
| ground-truth clean (oracle) | 3,347 | 48.50 ± 0.06 | 15.54 ± 0.04 |

![CTC probe](docs/figures/probe.png)

* Curation cuts held-out WER by **9.3% relative (−5.0 points) while training on 28% fewer
  clips**, which **matches the oracle** that knows the ground-truth labels.
* The size-matched random subset is *worse* than raw, so the gain comes from *which* clips are
  kept, not from having fewer of them.
* Whisper-base's WER against the dataset's own labels (a label/audio consistency measure) drops
  from **17.8% (raw) to 8.1% (curated)**. The ground-truth-clean subset scores 8.5%.

**A negative result worth knowing.** Fully fine-tuning Whisper-tiny for 300 steps does *not*
discriminate data quality. All arms, the oracle included, land within ±0.2 WER points of
zero-shot (11.6%; raw 11.55, curated 11.58, oracle 11.77, random 11.75, 2 seeds). A strong
pretrained model barely moves in a short, low-LR fine-tune, so its prior dominates and label
noise has nothing to bite on. That is why the probe exists: **pick a downstream proxy that can
actually see the thing you're measuring.**

### 2. Filter quality vs. ground truth

End-to-end keep/drop, group-aware for duplicates (all systems share dedup and the
too-little-speech check; they differ in the quality rule):

| system | precision | recall | F1 | clean clips wrongly dropped | hours kept |
|---|---:|---:|---:|---:|---:|
| no curation | – | 0 | – | 0% | 9.20 |
| dedup only | 0.995 | 0.308 | 0.470 | 0.03% | 8.43 |
| heuristic thresholds (a priori) | 0.810 | 0.927 | 0.865 | 8.2% | 6.63 |
| **learned filter, logreg (pipeline default)** | **0.933** | **0.954** | **0.944** | **2.7%** | 6.85 |
| learned filter, MLP | 0.937 | 0.875 | 0.905 | 2.3% | 7.05 |
| union(logreg, heuristic) | 0.803 | 0.985 | 0.885 | 9.1% | 6.47 |

The learned filter on its own (quality corruptions only, out-of-fold over 5 speaker-grouped
folds): **ROC-AUC 0.991, PR-AUC 0.972**, F1 0.920 vs. 0.806 for the heuristic thresholds.

Per-corruption detection (duplicates: copy linked to its source; long silence: trimmed *and kept*):

| corruption | n | heuristic | learned (logreg) |
|---|---:|---:|---:|
| noise (−5…5 dB SNR; white/pink/brown/babble) | 244 | 0.967 | 0.910 |
| clipping | 172 | 0.994 | 0.959 |
| truncation (35–65% kept) | 172 | 0.773 | **0.988** |
| wrong transcript | 144 | 1.000 | 1.000 |
| garbled transcript (30–60% of words) | 144 | 0.681 | **0.833** |
| long edge silence → *repaired* | 144 | 0.917 | 1.000 |
| exact duplicate (different container) | 101 | 1.000 | 1.000 |
| re-encoded duplicate (MP3 22 kHz, ±3 dB) | 101 | 1.000 | 1.000 |
| pitch-shifted duplicate (±1–3 semitones) | 101 | 0.802 | 0.802 |
| sped-up duplicate (1.1–1.25×) | 115 | 0.983 | 0.983 |

![Per-type detection](docs/figures/per_type_recall.png)

**Generalisation is the real question.** When one corruption *type* is removed from training
(leave-one-type-out), recall on that unseen type drops, sometimes all the way:

| held-out type | recall when seen | recall when unseen | heuristic |
|---|---:|---:|---:|
| noise | 0.910 | 0.652 | 0.967 |
| clipping | 0.959 | **0.000** | 0.994 |
| truncation | 0.988 | 0.924 | 0.773 |
| wrong transcript | 1.000 | 1.000 | 1.000 |
| garbled transcript | 0.833 | 0.444 | 0.681 |

The classifier never learns "clipping is bad" from other corruptions, while a one-line rule
catches 99% of it. In production, unseen failure modes are the norm, so the learned model
should run **alongside** cheap physical rules for known hazards (clipping, silence, SNR floors):
the `union` row trades 6 points of precision for 98.5% recall. `classify.decision` selects the policy.

### 3. Deduplication

Pair precision **0.988**, recall **0.947** over 418 injected duplicates. Getting there was the
most instructive part of the project:

| method set | dup recall | pitch-shift recall | speed-up recall |
|---|---:|---:|---:|
| PCM hash + Whisper-embedding kNN + ASR-text MinHash | 0.644 | 0.030 | 0.565 |
| **+ energy-envelope fingerprint** (default) | **0.947** | **0.802** | **0.983** |

Pitch-shifted copies sit at cosine **0.80** from their source in Whisper-embedding space, the
same as the median *unrelated* nearest neighbour (0.79), and their ASR text drifts (char-5-gram
Jaccard median 0.43). The fix is a 128-bin log-energy contour, which is invariant to pitch,
gain and codec and becomes tempo-invariant once resampled to a fixed length. It is accepted
only if the ASR hypotheses share *some* content (Jaccard ≥ 0.1; unrelated clips have median
0.0), which cut false links from 227 to 4. *Caveat: those thresholds were chosen while looking
at this dataset's labels. A production setting would tune them on a separate audited sample.*
Of the 5 "false" links, some pair clips with identical ASR text and near-identical embeddings. These are possibly repeated recordings already in LibriSpeech (not verified by listening).

### 4. A second opinion on transcripts: ElevenLabs Scribe (optional stage)

The optional `scribe` stage sends clips to ElevenLabs Scribe (`scribe_v3`, `POST /v1/speech-to-text`)
and flags a clip when *Scribe's* transcript disagrees with the provided label (WER > 0.4, the
same a-priori threshold as the Whisper check). Run on a **500-clip stratified sample** (150
clean + 35 of each corruption type; 55 audio minutes, **$0.18**). Metrics are re-weighted to
the full pool's prevalence. The task is detecting **wrong or garbled transcripts** (70 of the 500).

| rule | precision | recall | F1 | PR-AUC (threshold-free) |
|---|---:|---:|---:|---:|
| Whisper-base only | 0.31 | **0.86** | 0.45 | 0.58 |
| Scribe only | 0.52 | 0.77 | 0.62 | 0.77 |
| both must agree | **0.53** | 0.77 | **0.63** | **0.79** |
| either one | 0.30 | 0.86 | 0.45 | 0.58 |

| flagged as bad transcript | clean | noise | pitch-shift dup | garbled | wrong |
|---|---:|---:|---:|---:|---:|
| Whisper-base | 6% | 57% | 40% | 71% | 100% |
| Scribe | **0%** | 26% | 0% | 54% | 100% |

What this says, honestly:
* **Scribe is the more accurate transcriber** here (mean WER on clean clips 1.6% vs. 10.5% for
  Whisper-base), so it raises far fewer *false* transcript alarms on clean, noisy and
  pitch-shifted audio. Precision rises from 0.31 to 0.52 and PR-AUC from 0.58 to 0.77.
* **It does not raise recall.** At the shared threshold, Whisper "catches" more garbled labels
  (71% vs. 54%) partly because *its own* recognition errors push WER over 0.4. That is not
  a skill. A lower threshold for the more accurate model would recover recall, but I did not
  tune it on these labels.
* **"Either" adds nothing over Whisper**, because Scribe's flags are nearly a subset of Whisper's.
  **"Both agree" ≈ Scribe alone.** The value of the second opinion is precision, and in this
  pipeline the learned filter already gets most of that from the other features.
* Caveats: the baseline is the small Whisper-*base* used for throughput, and a larger Whisper
  would narrow the gap. 70 positives means wide confidence intervals. Synthetic garbling is
  not real label noise.

Safety rails: the stage is off by default (`scribe.enabled`) and skipped cleanly without
`ELEVENLABS_API_KEY` (read from `.env` only). `voicesieve scribe-estimate` prints clips, audio
minutes and dollars without calling the API, and the run refuses to start above
`scribe.max_cost_usd`. Every response is cached on disk (the re-run cost $0.00), 429/5xx
responses are retried with backoff honouring `Retry-After`, and the key is redacted from errors.
Tests mock the API, and a scan confirms the key is absent from code, logs, outputs, the cache
and git history.

```bash
cp .env.example .env    # add ELEVENLABS_API_KEY
uv run --no-sync voicesieve scribe-estimate -c configs/default.yaml            # no API calls
uv run --no-sync voicesieve run -c configs/default.yaml --stages scribe --set scribe.enabled=true
uv run --no-sync voicesieve evaluate -c configs/default.yaml && uv run --no-sync voicesieve report -c configs/default.yaml
```

### 5. Throughput and where the time goes

| stage | executor | clips/s | × realtime | wall |
|---|---|---:|---:|---:|
| prepare (corrupt + write; download excluded) | ray ×12 | – | – | 23 s |
| 1 ingest | ray ×12 | 204 | 1,412× | 23 s |
| 2 segment (silero-VAD) | ray ×12 | 102 | 705× | 47 s |
| 3 quality (incl. DNSMOS on CPU) | ray ×12 | 16 | 110× | 300 s |
| 4 transcript (Whisper-base, fp16, GPU) | ray ×1 GPU | 10.8 | 75× | 442 s |
| 4b fingerprint | ray ×12 | 420 | 2,906× | 11 s |
| 5–7 dedup + classify + export | driver | – | – | 14 s |
| evaluate: filter metrics | driver | – | – | ~30 s |
| evaluate: Whisper-tiny fine-tunes (4 arms × 2 seeds) | GPU | – | – | ~10 min |
| evaluate: CTC probe (features + 4 arms × 3 seeds) | GPU | – | – | ~13 min |

**Pipeline: ~14 min. With the full evaluation: ~37 min**, plus a one-time ~650 MB download.
The GPU ASR stage and DNSMOS-on-CPU are ~90% of pipeline time. Profiling showed DNSMOS was
~98% of the quality stage's per-clip cost (0.53 s per 9 s window on one core), and moving from
the reference 1 s hop to non-overlapping windows raised the stage's throughput 6.5×. Ingest's
low parallel efficiency (0.56) suggests per-task overhead dominates at 23 s of total work:
larger shards, not more workers, would help there. A resumed run after a config change re-runs
only invalidated stages (e.g. adding the fingerprint stage re-ran 11 s + downstream, not the 12
min of DNSMOS/Whisper).

![Throughput](docs/figures/throughput.png)

### 6. What curation did to the data (data card excerpt)

| | clips | hours |
|---|---:|---:|
| input | 4,790 | 9.20 |
| curated | 3,467 | 6.56 |
| dropped: quality | 993 | 1.70 |
| dropped: duplicate | 400 | 0.77 |
| repaired: edge silence trimmed | 144 | (17 min of silence removed) |

Median [p5] SNR rises from 32.5 [9.1] to 33.5 [16.6] dB, DNSMOS OVR from 3.24 [1.93] to 3.28
[2.74], and Whisper WER vs. label p95 falls from 0.88 to 0.35.

![Distributions](docs/figures/distributions.png)


## Architecture

```mermaid
flowchart LR
    subgraph prepare["voicesieve prepare"]
        HF[(LibriSpeech dev-clean + dev-other<br/>HF parquet)] --> SPLIT{speaker split}
        SPLIT -->|20% speakers| HELD[(held-out clean<br/>test set)]
        SPLIT -->|80% speakers| CORR[corrupt ~30%<br/>noise, clipping, silence, truncation,<br/>wrong/garbled text, 4 kinds of dups]
        CORR --> DIRTY[(dirty shards<br/>mixed FLAC/WAV/MP3, 16/22/44.1 kHz)]
        CORR --> LABELS[(ground-truth labels)]
    end
    subgraph run["voicesieve run (sharded Parquet, resumable)"]
        DIRTY --> I[1 ingest<br/>16 kHz mono, loudness, hashes]
        I --> S[2 segment<br/>silero-VAD, trim, speech flags]
        S --> Q[3 quality<br/>SNR, clipping, spectrum, DNSMOS]
        S --> T[4 transcript<br/>Whisper WER + encoder embedding<br/>GPU]
        Q --> D[5 dedup<br/>PCM hash, FAISS kNN, MinHash-LSH]
        T --> D
        D --> C[6 classify<br/>heuristic vs learned filter]
        C --> E[7 export<br/>manifest + data card]
    end
    LABELS -.->|speaker-grouped K-fold| C
    E --> EV[evaluate<br/>P/R per type, dedup purity,<br/>Whisper-tiny fine-tune]
    LABELS -.-> EV
    HELD --> EV
    EV --> R[report.html / REPORT.md]
```

Stages 1–4 are **shard-parallel maps**: each task gets a shard *path*, reads it, and writes
one output shard atomically. Stages 5–7 are **global** because they need a cross-shard view.

| stage | output per clip | key decisions |
|---|---|---|
| 1 ingest | 16 kHz mono FLAC, duration, original rate/channels/format, peak, RMS, LUFS, `file_hash`, `pcm_hash` | decode failures are flagged, never fatal |
| 2 segment | speech segments, speech ratio, edge silences, `ends_in_speech` | **repair** long edge silence by trimming; drop if too little speech |
| 3 quality | VAD-based and blind SNR, clipping ratio, spectral flatness, 99% roll-off, DNSMOS SIG/BAK/OVR | computed on trimmed audio |
| 4 transcript | Whisper-base hypothesis, WER/CER/sub/del/ins vs. label, mean token log-prob, **512-d encoder embedding** | long clips split at VAD pauses |
| 5 dedup | cluster id, keeper, method | exact PCM hash ∪ embedding kNN ∪ ASR-text MinHash-LSH (verified) |
| 6 classify | heuristic flags + reasons, out-of-fold P(drop) for logreg and MLP, final action | keep / **trim** / drop |
| 7 export | `curated_manifest.{parquet,jsonl}`, `removed.parquet`, `DATA_CARD.md`, `data_card.json` | manifest references (shard, id, trim) instead of copying audio |

## Quick start

```bash
git clone https://github.com/nehamanoj1105/voicesieve.git && cd voicesieve
make install            # uv sync; picks CUDA 12.8 torch if nvidia-smi exists, else CPU; adds Ray
make test               # unit tests: synthetic audio, no network
make smoke              # end-to-end on a 73-clip sample (what CI runs), a few minutes on CPU
make run                # full run: voicesieve run --config configs/default.yaml
make report             # re-render plots + runs/default/report/{REPORT.md,report.html}
```

```bash
uv run --no-sync voicesieve prepare --config configs/default.yaml        # download + build the dirty set
uv run --no-sync voicesieve run --config configs/default.yaml            # all stages + evaluate + report
uv run --no-sync voicesieve run -c configs/default.yaml --stages ingest,segment
uv run --no-sync voicesieve run -c configs/default.yaml --set execution.num_workers=4 --set classify.model=mlp
uv run --no-sync voicesieve evaluate -c configs/default.yaml
uv run --no-sync voicesieve report -c configs/default.yaml
```

Requirements: Linux/macOS, [uv](https://docs.astral.sh/uv/), ~8 GB disk for the CUDA environment (CPU-only works; the Whisper stage is then ~5–10× slower), ~2 GB for data.

No secrets are needed: data and models are public. An optional `HF_TOKEN` is read from the
environment or a git-ignored `.env` file (see `.env.example`).

Docker (CPU): `make docker && docker run -v $PWD/data:/app/data -v $PWD/runs:/app/runs voicesieve:latest`.

## Reproducibility and resumability

* **One YAML file** describes a run (`configs/default.yaml`). It is validated with pydantic, so
  unknown keys are errors. `--set a.b=c` overrides are applied before validation.
* **Deterministic**: every corruption uses an RNG seeded by `(seed, clip id)`, so the dirty
  dataset is identical regardless of worker count or scheduling. Folds, PCA and models are seeded.
* **Atomic shards**: outputs are written to a temp file and `os.replace`d, so a present shard is
  always complete. Kill the run at any point and re-run: finished shards are skipped.
* **Stage fingerprints**: `hash(stage version, its config sections, upstream fingerprints)` is
  stored in each stage dir. Changing the Whisper model re-runs `transcript → dedup → classify →
  export` and nothing upstream. This is tested in `tests/test_pipeline.py`.
* The prepared dataset is content-addressed by `hash(data, corrupt, seed)` and shared across runs.

## Evaluation methodology

* **Held-out speakers.** 20% of speakers, stratified over clean/other, are never corrupted and
  never curated. They are only used as the downstream test set.
* **Group-aware scoring of duplicates.** For a {source, copy} pair, exactly one must be dropped,
  and it doesn't matter which.
* **Repairs aren't drops.** Long edge silence is expected to be *trimmed and kept*. Dropping it
  is counted as a false positive.
* **No label leakage in the learned filter.** Labels are used only through 5-fold
  **speaker-grouped** cross-validation, so every clip is scored by a model that never saw its
  speaker. A **leave-one-corruption-type-out** run measures recall on corruption *kinds* the
  model never saw, which is the honest question for a learned filter in production.
* **Heuristic thresholds are fixed a priori** in the config, not tuned on the labels.
* **Downstream:** the same Whisper-tiny recipe and the same number of optimizer steps on each arm
  (raw / size-matched random subset / curated / ground-truth-clean oracle), scored on held-out
  speakers. The random-subset arm separates "less data" from "better data".

## Limitations and honest caveats

* **Synthetic corruptions.** Real crawled data has failure modes nobody injected (music beds,
  multiple speakers, wrong language, TTS-generated audio, misaligned segmentation). The
  leave-one-type-out table is the best proxy here for how the learned filter handles those, and
  it says: keep the rules.
* **Labels for the learned filter** come from the injected ground truth, used only out-of-fold
  and speaker-grouped. Real deployments need a small human-audited seed set and active learning.
* **Dedup thresholds** for the envelope method were picked while inspecting this data's labels
  (see above). The heuristic thresholds were fixed beforehand.
* **Scale**: 10 h. Global stages run on the driver. The scaling section describes what changes.
* **Downstream proxy**: the CTC probe is a small model. The full fine-tune comparison came out
  null, and that is reported as such rather than tuned until it "worked".

## Repository layout

```
configs/            default.yaml (full run), ci.yaml (73-clip smoke run)
src/voicesieve/
  cli.py            voicesieve prepare | run | evaluate | report
  config.py         pydantic schema for the single YAML file
  pipeline.py       stage registry, fingerprints, shard runner, throughput metrics
  shards.py         atomic Parquet shard I/O, stage dirs
  executor.py       ray / process / serial map over shard paths
  data/             prepare.py (download, speaker split, plan), corrupt.py (pure operators)
  stages/           ingest, segment, quality, transcript, fingerprint, dedup, classify, export,
                    scribe (optional ElevenLabs check)
  eval/             filter_eval, downstream (fine-tune), probe (CTC), report
tests/              one module per stage + pipeline resume/invalidation tests (60 tests, ~7 s)
docs/               REPORT.md, DATA_CARD.md and figures from the full run
```

## Design trade-offs

* **Parquet shards, not one file per clip.** Small files are the main pain of audio data on
  object storage (S3 LIST/GET overhead, inode pressure). 256 clips per shard (~25 MB) gives
  shard-sized units of work, retries and caching. Stage outputs are *columns keyed by id*, so
  only ingest stores audio, and later stages store kilobytes per clip.
* **Repair before reject.** Long edge silence is trimmed rather than dropped, and the manifest
  stores trim offsets instead of re-encoded audio. Re-curating with new thresholds never
  rewrites audio.
* **One GPU pass, two products.** Whisper's encoder states are mean-pooled into the clip
  embedding used by dedup and the classifier, so no second embedding model (WavLM/ECAPA) is
  needed. The trade-off: Whisper is built to be robust to acoustic variation, so its embedding is
  a weak detector of noise and of pitch-shifted copies (see dedup results). The hand-crafted
  SNR/DNSMOS/clipping features and the energy-envelope fingerprint cover those gaps.
* **Dedup on ASR text, not on labels.** In scraped data the provided transcript may be wrong or
  copied from elsewhere. Hashing the *hypothesis* makes dedup independent of the labels being
  audited, and the embedding check keeps different speakers reading the same sentence apart.
  Exact kNN (`IndexFlatIP`) is fine at 5k clips. At scale it becomes IVF-PQ.
* **Learned filter + interpretable reasons.** The classifier decides, but every clip also
  carries the heuristic rule flags and its raw scores, so a reviewer can see *why* something
  was dropped. The data card aggregates removals by reason and hours.
* **Labels are the scarce resource.** The learned filter needs audited examples. Here they come
  from synthetic corruptions, which is optimistic. The leave-one-type-out table shows how much
  recall survives on corruption *kinds* the model never saw. That is the number to watch, and
  the argument for keeping the a-priori rules in a union for rare failure modes.
* **DNSMOS hop.** The reference implementation slides a 9 s window with a 1 s hop. DNSMOS was
  ~98% of the quality stage's per-clip cost, so `quality.dnsmos_hop_s` defaults to
  non-overlapping windows (6.5× stage throughput). `1.0` reproduces the reference exactly.
* **Ray vs. process pool.** Tasks receive shard *paths* and the executors are interchangeable
  (`execution.executor`). Locally, Ray mainly adds scheduling, retries (`max_retries=2`) and a GPU
  resource for the Whisper stage. On a cluster the same code runs unchanged.

## How this would scale to 1M+ hours

1M hours is ~400M clips at ~9 s, about 1,000× LibriSpeech-960 and ~110,000× this demo. The DAG
stays the same. What changes is where the bytes live and which stage is the bottleneck.

**Storage and layout.** Raw crawled audio lands in object storage (S3/GCS) as immutable,
content-addressed shards (WebDataset tar or Parquet, ~1 GB, 10–50k clips). Stage outputs are
columnar side-tables (Parquet/Delta/Iceberg) keyed by clip id and partitioned by shard, so
re-running one stage rewrites only its own columns. The fingerprint scheme here carries over
directly: `(stage version, config, upstream fingerprint)` becomes the output prefix, which makes
runs cache-addressable and lets two configs share all their common upstream work.

**Ingestion from crawlers.** Crawlers write to a landing bucket and emit messages (URL,
license, source metadata) to a queue. Ingest workers pull, decode, normalise, compute
`file_hash`/`pcm_hash`, and drop exact duplicates *at the door* with a hash-keyed KV store
(e.g. DynamoDB/Bigtable). Cheap URL- and file-level dedup happens before any GPU time is spent.
Per-source provenance and license fields travel with the clip into the data card.

**Compute.** CPU stages (decode, VAD, signal features) scale horizontally: Ray Data or Spark
on spot instances, with shard-level retries since each task is idempotent. GPU stages
(Whisper, DNSMOS on GPU, embeddings) run as long-lived actors with large batches and
length-bucketing. At 75× realtime per laptop GPU, 1M hours needs ~13k GPU-hours for
whisper-base. Distil/turbo models with CTranslate2/TensorRT batching and fp8 on L4/H100 give
roughly 5–20× more per GPU, so ~1–3k GPU-hours. Running Whisper only on clips that pass the
cheap CPU filters cuts that further. **Ordering matters**: cheapest filters first, GPU last.

**Global stages.** Exact dedup is a shuffle on `pcm_hash`. Near-dup becomes (a) MinHash-LSH
bucketing: group by band key, compare within buckets, a classic Spark/Ray shuffle, and
(b) ANN over embeddings with FAISS IVF-PQ or ScaNN, sharded by an IVF coarse cluster so each
worker searches one partition, then union-find over candidate edges (a connected-components
job). The classifier trains on a small audited sample and *inference* is a shard-parallel map.

**Cost sketch (rough, list prices).** Storage: 1M h of 16 kHz 16-bit mono is ~115 TB as raw
PCM, ~60–70 TB as FLAC, ≈ $1.5k/month on S3 standard (less on infrequent-access tiers).
CPU: measured per-core rates here are ~118× realtime for ingest and ~9× for the quality stage
(DNSMOS on CPU dominates), i.e. ~8.5k core-hours for ingest and ~110k core-hours for quality
at 1M h. That is ≈ $1–2k on spot, or far less with DNSMOS moved onto the GPU next to Whisper.
GPU ASR: ~13k laptop-GPU-hours for whisper-base as run here, or ~1–3k L4-hours with an
optimised runtime and a smaller/distilled model ≈ $1–3k.
The expensive part is not compute but *audit labels and iteration*: each re-run of a stage
costs only that stage's columns because of the fingerprinted layout.

**Observability.** The per-stage throughput metrics here (`clips/s`, `x realtime`,
`parallel_efficiency`) become dashboards and alerts. Per-source drop rates are tracked over time,
so a crawler that starts returning clipped or mislabelled audio shows up as a shift in the
data card's removal-reason mix.

