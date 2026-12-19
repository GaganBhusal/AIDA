# Local submission comparison

All candidates keep the 50 translations from the original dual file. Changed counts compare the 124 recognition rows with that file.
The first two folds guided model selection. The semifinal replay is a separate check with some overlapping examples. These are recognition scores only. No file was uploaded.

| Candidate | Recognition mean 0–1 | Semifinal replay | Changes | File |
|---|---:|---:|---:|---|
| Original dual | 0.21569 | 0.14271 | 0 | [Original](../../alignment/submission_dual.csv) |
| DilatedTCN s2026 + dual | 0.25289 | 0.17064 | 66 | [submission_tcn_seed2026_dual.csv](submission_tcn_seed2026_dual.csv) |
| DilatedTCN s42 + dual | 0.24031 | 0.15798 | 65 | [submission_tcn_seed42_dual.csv](submission_tcn_seed42_dual.csv) |
| BiGRU s42 + dual | 0.23931 | 0.17491 | 61 | [submission_bigru_seed42_dual.csv](submission_bigru_seed42_dual.csv) |
| GRU and TCN 3 seeds + dual | 0.23501 | 0.16822 | 57 | [submission_gru_tcn_dual.csv](submission_gru_tcn_dual.csv) |
| DilatedTCN 3 seeds + dual | 0.23158 | 0.16863 | 58 | [submission_tcn_dual.csv](submission_tcn_dual.csv) |
| BiGRU 3 seeds + dual | 0.23124 | 0.16883 | 55 | [submission_bigru_dual.csv](submission_bigru_dual.csv) |

## Training set comparison

Each value is the mean of the five held-out fold scores for an encoder on its own, with seed 42. The one-example condition reduces both training and the reference library.

| Encoder | All examples | One per sign |
|---|---:|---:|
| BiGRU | 0.15503 | 0.09784 |
| DilatedTCN | 0.15213 | 0.10046 |
| ConvAttention | 0.15414 | 0.10249 |
| New encoders | 0.16858 | 0.10235 |

[Full per-fold comparison](comparison.md) · [Event log](events.jsonl) · [File checksums](manifest.json)
