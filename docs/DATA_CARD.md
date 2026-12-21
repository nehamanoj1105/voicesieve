# Data card: voicesieve curated LibriSpeech-dev (dirty) set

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
