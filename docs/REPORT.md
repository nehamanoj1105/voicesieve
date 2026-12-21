# voicesieve curation report

Dirty pool: 4790 rows (30.0% carry a known corruption), plus 1195 clean held-out clips from 15 unseen speakers. Curated output: 3467 clips / 6.56 h of 9.20 h.

## End-to-end keep/drop vs. ground truth

Group-aware: for each duplicate pair exactly one member must go. All systems share dedup + the too-little-speech check; they differ in the quality rule.

| system | precision | recall | f1 | clean_false_drop_rate | dropped | kept_hours |
|---|---|---|---|---|---|---|
| no_curation | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 9.20 |
| dedup_only | 0.9950 | 0.3076 | 0.4699 | 0.0003 | 400 | 8.43 |
| heuristic | 0.8097 | 0.9274 | 0.8646 | 0.0818 | 1482 | 6.63 |
| learned_logreg | 0.9335 | 0.9544 | 0.9438 | 0.0266 | 1323 | 6.85 |
| learned_mlp | 0.9371 | 0.8748 | 0.9049 | 0.0228 | 1208 | 7.05 |
| union_logreg_heuristic | 0.8029 | 0.9853 | 0.8848 | 0.0910 | 1588 | 6.47 |
| pipeline_final | 0.9335 | 0.9544 | 0.9438 | 0.0266 | 1323 | 6.85 |

## Per-corruption detection

![per type](figures/per_type_recall.png)

| corruption | n | heuristic | learned_logreg | learned_mlp |
|---|---|---|---|---|
| noise | 244 | 0.9672 | 0.9098 | 0.7992 |
| clipping | 172 | 0.9942 | 0.9593 | 0.8953 |
| truncation | 172 | 0.7733 | 0.9884 | 0.9477 |
| wrong_transcript | 144 | 1.00 | 1.00 | 0.9792 |
| garbled_transcript | 144 | 0.6806 | 0.8333 | 0.4583 |
| long_silence | 144 | 0.9167 | 1.00 | 1.00 |
| dup_exact | 101 | 1.00 | 1.00 | 1.00 |
| dup_reencode | 101 | 1.00 | 1.00 | 1.00 |
| dup_pitch | 101 | 0.8020 | 0.8020 | 0.8020 |
| dup_speed | 115 | 0.9826 | 0.9826 | 0.9826 |

## Learned filter vs. heuristic thresholds (quality corruptions only)

Out-of-fold scores, 5 speaker-grouped folds: every prediction comes from a model that never saw that speaker. Heuristic thresholds were fixed a priori.

![PR curve](figures/pr_curve.png)

| filter | precision | recall | f1 | roc_auc | pr_auc |
|---|---|---|---|---|---|
| heuristic | 0.7350 | 0.8927 | 0.8062 | - | - |
| logreg | 0.9042 | 0.9372 | 0.9204 | 0.9906 | 0.9724 |
| mlp | 0.9066 | 0.8196 | 0.8609 | 0.9682 | 0.9319 |

### Generalisation to unseen corruption types (leave-one-type-out)

| held-out type | recall_unseen | recall_seen | heuristic_recall |
|---|---|---|---|
| noise | 0.6516 | 0.9098 | 0.9672 |
| clipping | 0.0000 | 0.9593 | 0.9942 |
| truncation | 0.9244 | 0.9884 | 0.7733 |
| wrong_transcript | 1.00 | 1.00 | 1.00 |
| garbled_transcript | 0.4444 | 0.8333 | 0.6806 |

## Which signal catches what

![reasons](figures/reason_matrix.png)

## Deduplication

Pair precision 0.988 over 401 predicted links; recall 0.947 over 418 injected duplicates.

## Second transcript check: ElevenLabs Scribe vs. Whisper

Stratified sample of 500 clips (70 with wrong/garbled transcripts). A clip is flagged when WER vs. its label exceeds 0.4. 'weighted' re-weights strata to the full pool's prevalence. Mean per-clip WER on uncorrupted clips: Whisper 0.105, Scribe 0.016; WER correlation 0.97.

| rule | P (weighted) | R (weighted) | F1 (weighted) | P (sample) | R (sample) | ROC-AUC | PR-AUC |
|---|---|---|---|---|---|---|---|
| whisper_only | 0.3066 | 0.8571 | 0.4516 | 0.4255 | 0.8571 | 0.9442 | 0.5813 |
| scribe_only | 0.5223 | 0.7714 | 0.6229 | 0.5870 | 0.7714 | 0.9791 | 0.7701 |
| both_agree | 0.5284 | 0.7714 | 0.6272 | 0.5934 | 0.7714 | 0.9801 | 0.7902 |
| either | 0.3047 | 0.8571 | 0.4496 | 0.4225 | 0.8571 | 0.9432 | 0.5752 |

### Flag rate by corruption type

| corruption | whisper_only | scribe_only | both_agree | either | n |
|---|---|---|---|---|---|
| clipping | 0.1429 | 0.0571 | 0.0571 | 0.1429 | 35 |
| dup_exact | 0.0286 | 0.0286 | 0.0286 | 0.0286 | 35 |
| dup_pitch | 0.4000 | 0.0000 | 0.0000 | 0.4000 | 35 |
| dup_reencode | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 35 |
| dup_speed | 0.0857 | 0.0000 | 0.0000 | 0.0857 | 35 |
| garbled_transcript | 0.7143 | 0.5429 | 0.5429 | 0.7143 | 35 |
| long_silence | 0.0857 | 0.0000 | 0.0000 | 0.0857 | 35 |
| noise | 0.5714 | 0.2571 | 0.2571 | 0.5714 | 35 |
| none | 0.0600 | 0.0000 | 0.0000 | 0.0600 | 150 |
| truncation | 0.7429 | 0.7429 | 0.7143 | 0.7714 | 35 |
| wrong_transcript | 1.00 | 1.00 | 1.00 | 1.00 | 35 |

## Downstream

Whisper-base corpus WER against the dataset's own labels (label/audio consistency): raw 0.178 -> curated 0.081 (ground-truth clean subset: 0.085).

Whisper-tiny fine-tuned for 300 steps x 16 clips on each arm, evaluated on 1185 held-out clips. Zero-shot: 0.1161.

![downstream](figures/downstream.png)

| arm | wer_mean | wer_std | n_seeds | train_clips |
|---|---|---|---|---|
| curated | 0.1158 | 0.0011 | 2 | 3461 |
| oracle | 0.1177 | 0.0002 | 2 | 3347 |
| random_subset | 0.1175 | 0.0000 | 2 | 3461 |
| raw | 0.1155 | 0.0004 | 2 | 4782 |

### CTC probe trained from scratch on each arm

Frozen Whisper-base encoder states -> 2-layer head -> character CTC, 1500 steps x 32 clips per arm, 3 seeds, greedy decoding, 1185 held-out clips. Unlike a full fine-tune, the head can only learn from the labels.

![probe](figures/probe.png)

| arm | wer_mean | wer_std | cer_mean | cer_std | n_seeds | train_clips |
|---|---|---|---|---|---|---|
| curated | 0.4851 | 0.0029 | 0.1552 | 0.0005 | 3 | 3461 |
| oracle | 0.4850 | 0.0006 | 0.1554 | 0.0004 | 3 | 3347 |
| random_subset | 0.5481 | 0.0035 | 0.1838 | 0.0021 | 3 | 3461 |
| raw | 0.5347 | 0.0024 | 0.1784 | 0.0006 | 3 | 4782 |

## Data card

![distributions](figures/distributions.png)

- created: 2026-12-21T06:27:37+00:00  |  voicesieve 0.1.0  |  config `c956e137f3e2c699`
- decision rule: learned (logreg, t=0.5)

| | clips | hours | speakers |
|---|---:|---:|---:|
| input | 4790 | 9.20 | 58 |
| curated | 3467 | 6.56 | 58 |

144 clips were repaired by trimming edge silence (17.3 min of silence removed).

## Removal reasons (a clip can have several)

| reason | clips | hours |
|---|---:|---:|
| quality | 993 | 1.70 |
| duplicate | 400 | 0.77 |
| too_little_speech | 3 | 0.00 |

## Distributions (median [p5, p95])

| metric | before | after |
|---|---|---|
| trimmed_duration_s | 5.54 [2.20, 15.58] | 5.63 [2.31, 15.57] |
| snr_db | 32.51 [9.13, 50.95] | 33.52 [16.56, 51.54] |
| dnsmos_ovr | 3.24 [1.93, 3.50] | 3.28 [2.74, 3.51] |
| wer | 0.08 [0.00, 0.88] | 0.05 [0.00, 0.35] |
| speech_ratio | 0.87 [0.68, 0.97] | 0.87 [0.68, 0.97] |


## Throughput

![throughput](figures/throughput.png)

| stage | executor | workers | clips | wall_s | clips_per_s | x_realtime | parallel_efficiency |
|---|---|---|---|---|---|---|---|
| ingest | ray | 12 | 4790 | 23.44 | 204.32 | 1412.17 | 0.5649 |
| segment | ray | 12 | 4790 | 46.98 | 101.97 | 704.76 | 0.7947 |
| quality | ray | 12 | 4790 | 299.63 | 15.99 | 110.49 | 0.8097 |
| transcript | ray | 1 | 4790 | 442.49 | 10.83 | 74.82 | 0.9166 |
| fingerprint | ray | 12 | 4790 | 11.39 | 420.42 | 2905.74 | 0.1913 |
| dedup | driver | 1 | 4790 | 2.14 | 2235.06 | 15447.64 | - |
| classify | driver | 1 | 4790 | 11.35 | 421.93 | 2916.14 | - |
| export | driver | 1 | 4790 | 0.2008 | 23855.99 | 164881.04 | - |
| scribe | driver | 1 | 500 | 9.93 | 50.34 | 334.23 | - |
