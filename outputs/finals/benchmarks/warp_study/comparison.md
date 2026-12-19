# Matched training comparisons

Each row combines translation and recognition at equal weight. The first two columns for each condition show the component scores. Higher is better. [Protocol](protocol.md) · [All scores](summary.json) · [Audit](audit.json)

Baseline uses the original inference crop. Trim trains on cropped clips. Warp adds a DTW loss during training. Sync uses the 20% fixed-time matcher, hybrid the 20% DTW matcher, and DTW replaces the whole recognition ensemble with the DTW matcher. Solo uses the new networks alone with the usual duration prior and recognition density correction.

## Unmodified validation clips

| Method | T1 | T2 | Five folds | Folds 2–4 | Replay | T1 signer | T2 signer / 233 | Novel / 239 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline_sync | 0.18793 | 0.21267 | 0.20030 | 0.19277 | 0.20127 | 0.05500 | 67 | 39 |
| baseline_dtw | 0.18793 | 0.21307 | 0.20050 | 0.19256 | 0.20943 | 0.05500 | 69 | 43 |
| baseline_hybrid | 0.18793 | 0.20796 | 0.19795 | 0.19041 | 0.19861 | 0.05500 | 69 | 41 |
| baseline_solo | 0.18266 | 0.20691 | 0.19479 | 0.18932 | 0.19263 | 0.05546 | 64 | 40 |
| [trim_sync](submission_trim_sync.csv) | 0.18623 | 0.21376 | 0.19999 | 0.19225 | 0.20494 | 0.05779 | 68 | 40 |
| [trim_dtw](submission_trim_dtw.csv) | 0.18623 | 0.21917 | 0.20270 | 0.19686 | 0.21253 | 0.05779 | 73 | 45 |
| [trim_hybrid](submission_trim_hybrid.csv) | 0.18623 | 0.21045 | 0.19834 | 0.19337 | 0.19849 | 0.05779 | 70 | 42 |
| [trim_solo](submission_trim_solo.csv) | 0.18518 | 0.20646 | 0.19582 | 0.19029 | 0.18878 | 0.05890 | 63 | 39 |
| [warp_sync](submission_warp_sync.csv) | 0.18487 | 0.21079 | 0.19783 | 0.19258 | 0.19507 | 0.05372 | 67 | 39 |
| [warp_dtw](submission_warp_dtw.csv) | 0.18487 | 0.21499 | 0.19993 | 0.19412 | 0.19281 | 0.05372 | 71 | 43 |
| [warp_hybrid](submission_warp_hybrid.csv) | 0.18487 | 0.21053 | 0.19770 | 0.19408 | 0.19454 | 0.05372 | 68 | 38 |
| [warp_solo](submission_warp_solo.csv) | 0.18321 | 0.20170 | 0.19246 | 0.18611 | 0.18910 | 0.05204 | 61 | 36 |

### Paired five-fold changes

95% intervals from 2,000 paired clip resamples within folds. The intervals omit training, signer and model selection uncertainty.

| Comparison | Change | Low | High | Folds won |
|---|---:|---:|---:|---:|
| trim_sync vs baseline_sync | -0.00030 | -0.00515 | +0.00392 | 3 |
| trim_dtw vs baseline_dtw | +0.00220 | -0.00278 | +0.00687 | 3 |
| trim_hybrid vs baseline_hybrid | +0.00039 | -0.00462 | +0.00504 | 3 |
| trim_solo vs baseline_solo | +0.00103 | -0.00391 | +0.00628 | 3 |
| warp_sync vs baseline_sync | -0.00246 | -0.00787 | +0.00286 | 2 |
| warp_sync vs trim_sync | -0.00216 | -0.00638 | +0.00264 | 1 |
| warp_dtw vs baseline_dtw | -0.00057 | -0.00687 | +0.00576 | 3 |
| warp_dtw vs trim_dtw | -0.00277 | -0.00755 | +0.00200 | 2 |
| warp_hybrid vs baseline_hybrid | -0.00024 | -0.00534 | +0.00462 | 3 |
| warp_hybrid vs trim_hybrid | -0.00064 | -0.00419 | +0.00284 | 1 |
| warp_solo vs baseline_solo | -0.00233 | -0.00823 | +0.00269 | 2 |
| warp_solo vs trim_solo | -0.00336 | -0.00933 | +0.00144 | 1 |

## Simulated camera change and noise

| Method | T1 | T2 | Five folds | Folds 2–4 | Replay | T1 signer | T2 signer / 233 | Novel / 239 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline_sync | 0.18572 | 0.21332 | 0.19952 | 0.19646 | 0.20182 | 0.05558 | 64 | 42 |
| baseline_dtw | 0.18572 | 0.20757 | 0.19664 | 0.18757 | 0.20968 | 0.05558 | 67 | 42 |
| baseline_hybrid | 0.18572 | 0.21432 | 0.20002 | 0.19400 | 0.19861 | 0.05558 | 68 | 42 |
| baseline_solo | 0.18200 | 0.20488 | 0.19344 | 0.18859 | 0.19579 | 0.05518 | 59 | 42 |
| [trim_sync](submission_trim_sync.csv) | 0.17906 | 0.21158 | 0.19532 | 0.19167 | 0.18801 | 0.05637 | 66 | 42 |
| [trim_dtw](submission_trim_dtw.csv) | 0.17906 | 0.21308 | 0.19607 | 0.18936 | 0.19901 | 0.05637 | 70 | 45 |
| [trim_hybrid](submission_trim_hybrid.csv) | 0.17906 | 0.21242 | 0.19574 | 0.19143 | 0.19148 | 0.05637 | 69 | 41 |
| [trim_solo](submission_trim_solo.csv) | 0.17531 | 0.21090 | 0.19310 | 0.18714 | 0.18147 | 0.05423 | 65 | 40 |
| [warp_sync](submission_warp_sync.csv) | 0.17685 | 0.21304 | 0.19494 | 0.18977 | 0.18395 | 0.05470 | 65 | 39 |
| [warp_dtw](submission_warp_dtw.csv) | 0.17685 | 0.20919 | 0.19302 | 0.19164 | 0.18556 | 0.05470 | 67 | 42 |
| [warp_hybrid](submission_warp_hybrid.csv) | 0.17685 | 0.21270 | 0.19477 | 0.19006 | 0.18745 | 0.05470 | 66 | 39 |
| [warp_solo](submission_warp_solo.csv) | 0.17777 | 0.21056 | 0.19417 | 0.18620 | 0.18457 | 0.05127 | 62 | 36 |

### Paired five-fold changes

95% intervals from 2,000 paired clip resamples within folds. The intervals omit training, signer and model selection uncertainty.

| Comparison | Change | Low | High | Folds won |
|---|---:|---:|---:|---:|
| trim_sync vs baseline_sync | -0.00420 | -0.00825 | +0.00024 | 1 |
| trim_dtw vs baseline_dtw | -0.00057 | -0.00561 | +0.00473 | 3 |
| trim_hybrid vs baseline_hybrid | -0.00428 | -0.00962 | +0.00107 | 1 |
| trim_solo vs baseline_solo | -0.00034 | -0.00460 | +0.00412 | 2 |
| warp_sync vs baseline_sync | -0.00458 | -0.00946 | +0.00058 | 1 |
| warp_sync vs trim_sync | -0.00038 | -0.00462 | +0.00398 | 3 |
| warp_dtw vs baseline_dtw | -0.00362 | -0.01039 | +0.00330 | 2 |
| warp_dtw vs trim_dtw | -0.00305 | -0.00871 | +0.00226 | 2 |
| warp_hybrid vs baseline_hybrid | -0.00524 | -0.00992 | -0.00050 | 1 |
| warp_hybrid vs trim_hybrid | -0.00097 | -0.00461 | +0.00235 | 2 |
| warp_solo vs baseline_solo | +0.00073 | -0.00415 | +0.00578 | 1 |
| warp_solo vs trim_solo | +0.00106 | -0.00270 | +0.00442 | 4 |
