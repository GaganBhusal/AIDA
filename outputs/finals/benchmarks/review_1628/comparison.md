# Finals model comparison · 18 December from 4:28 pm Kathmandu time

All 40 local exports passed the 174-row ID and task-order check. The 11 files with only recognition results are compared separately. The remaining 29 have both scores. Every score below is local. No upload or tuning on leaderboard results occurred in this review.
## Which result matters most?

**First choice — [Pose Core](../pose_study/submission_pose_core.csv).** Density had the highest clean mean. Core finished 0.00099 behind, won three of the five clean folds and led on folds 2–4. The paired 95% interval for Core minus Density was −0.00525 to +0.00344 over 2,000 within-fold clip resamples. The clean winner is uncertain. Under the simulated camera changes, Core scored 0.19938 against 0.06884 for Density. The [measured wrist discrepancy](../pose_study/EVIDENCE.md) in the real test clips makes this shift relevant, although a simulation cannot predict the public score.

**Best replay — [Pose Retrained](../pose_study/submission_pose_retrained.csv).** It scored 0.19108 on the former semifinal examples and 0.19283 when those examples were shifted. It also had the highest minimum across the four aggregate conditions (clean and shifted five-fold means, clean and shifted replay) among the ten exports with all four measurements. The five-fold minimum in the table measures a different question. Pose Ensemble had the strongest single worst clean fold at 0.17754.

**Signer and vocabulary limits.** The translation blend in the earlier deep study led its sentence-only signer check at 0.07476. A stricter check also removed the person from the isolated dictionary. There the retrained translation network scored 0.05534 and the aligned blend 0.05522. On the separate recognition checks the pose blend got 65 of 233 supported queries from excluded signers right and the retrained recognizer got 63. On held-out classes with one example supplied after training, they got 40 and 39 of 239. The earlier unscaled recognition blend got 45 of 239. These are component tests with different training controls. They cannot rank entire CSVs on unseen signers or vocabulary.

**Comparison limits.** The camera test covers ten of the 29 combined files. Ordinary recognition validation can directly score only repeated labels. Only 170 of 1,498 label classes have repeats. The counts above describe specific checks with overlapping data. We did not train new neural networks or submit any files.


## How to read the columns

The five-fold means, worst folds, later folds (2–4) and shifted five-fold means consistently exclude the historical BiLSTM. Its checkpoints cover only folds 0 and 1 and replay. The screening and replay columns use the actual exported recipe, including the BiLSTM when present. Core and Fusion therefore share a five-fold proxy. Pose Geometry uses its corresponding proxy. Folds 0 and 1 informed selection. Replay uses the former semifinal test clips now labeled in finals and partially overlaps the folds. A dash means that combination was unavailable.

The camera test perturbs held-out inputs only. The original labeled clips provide the clean scores. A fold minimum is descriptive and can be noisy. No score combines clean and shifted performance into a single arbitrary ranking.

## Both tasks, ordered by clean five-fold mean

| Candidate | Clean mean | Worst fold | Folds 2–4 | Screen | Replay | Shifted mean | Shifted replay |
|---|---:|---:|---:|---:|---:|---:|---:|
| [density](../deep_study/submission_density.csv) | 0.20029 | 0.16882 | 0.19123 | 0.21953 | 0.18436 | 0.06884 | 0.08537 |
| [pose_core](../pose_study/submission_pose_core.csv) | 0.19930 | 0.17196 | 0.19261 | 0.20933 | 0.18025 | 0.19938 | 0.18381 |
| [pose_fusion](../pose_study/submission_pose_fusion.csv) | 0.19930 | 0.17196 | 0.19261 | 0.20932 | 0.18344 | 0.19938 | 0.18381 |
| [pose_aligned](../pose_study/submission_pose_aligned.csv) | 0.19789 | 0.17730 | 0.19140 | 0.20761 | 0.17264 | 0.19525 | 0.16992 |
| [pose_geometry](../pose_study/submission_pose_geometry.csv) | 0.19734 | 0.17294 | 0.18953 | 0.20951 | 0.18151 | 0.19543 | 0.17238 |
| [length](../deep_study/submission_length.csv) | 0.19686 | 0.17665 | 0.18788 | 0.21863 | 0.18310 | 0.07804 | 0.08378 |
| [joint](../deep_study/submission_joint.csv) | 0.19624 | 0.16853 | 0.18968 | 0.21136 | 0.18762 | 0.06928 | 0.08906 |
| [pose_mixed](../pose_study/submission_pose_mixed.csv) | 0.19592 | 0.17594 | 0.18888 | 0.20647 | 0.18369 | 0.19689 | 0.19092 |
| [pose_retrained](../pose_study/submission_pose_retrained.csv) | 0.19537 | 0.17014 | 0.18992 | 0.20354 | 0.19108 | 0.19229 | 0.19283 |
| [blended](../deep_study/submission_blended.csv) | 0.19505 | 0.17430 | 0.18600 | 0.21693 | 0.17732 | — | — |
| [pose_ensemble](../pose_study/submission_pose_ensemble.csv) | 0.19439 | 0.17754 | 0.18951 | 0.20170 | 0.18073 | 0.19220 | 0.19002 |
| [switch](../transfer_lab/submission_switch.csv) | 0.18569 | 0.16203 | 0.18025 | 0.20217 | 0.17284 | — | — |
| [translation](../transfer_lab/submission_translation.csv) | 0.18022 | 0.14213 | 0.17535 | 0.20809 | 0.16568 | — | — |
| [ordered](../transfer_lab/submission_ordered.csv) | 0.18004 | 0.16100 | 0.17127 | 0.20149 | 0.17695 | — | — |
| [primary](../translation_lab/submission_primary.csv) | 0.17791 | 0.14385 | 0.17033 | 0.20985 | 0.15199 | — | — |
| [shared_rank](../stream_lab/submission_shared_rank.csv) | 0.17762 | 0.13874 | 0.16985 | 0.20984 | 0.15454 | — | — |
| [full_vocab](../stream_lab/submission_full_vocab.csv) | 0.17731 | 0.13815 | 0.16982 | 0.20912 | 0.15364 | — | — |
| [stream](../stream_lab/submission_stream.csv) | 0.17683 | 0.13888 | 0.16883 | 0.20941 | 0.15434 | — | — |
| [filtered](../stream_lab/submission_filtered.csv) | 0.17642 | 0.13874 | 0.16852 | 0.20885 | 0.15432 | — | — |
| [retrieval](../translation_lab/submission_retrieval.csv) | 0.17536 | 0.13876 | 0.16871 | 0.20591 | 0.15546 | — | — |
| [agreement](../translation_lab/submission_agreement.csv) | 0.17472 | 0.13944 | 0.16578 | 0.20872 | 0.15263 | — | — |
| [relative](../translation_lab/submission_relative.csv) | 0.17337 | 0.13633 | 0.16410 | 0.20786 | 0.14579 | — | — |
| [translation_only](../translation_lab/submission_translation_only.csv) | 0.16791 | 0.13416 | 0.15770 | 0.20442 | 0.15001 | — | — |
| [agreement_translation_only](../translation_lab/submission_agreement_translation_only.csv) | 0.16473 | 0.12975 | 0.15315 | 0.20329 | 0.15065 | — | — |
| [speed](../stream_lab/submission_speed.csv) | 0.15180 | 0.11918 | 0.14342 | 0.18494 | 0.14289 | — | — |
| [free](../stream_lab/submission_free.csv) | 0.14995 | 0.10512 | 0.13771 | 0.18888 | 0.13191 | — | — |
| [all_speed](../stream_lab/submission_all_speed.csv) | 0.14933 | 0.11255 | 0.14173 | 0.18131 | 0.12554 | — | — |
| [free_weighted](../stream_lab/submission_free_weighted.csv) | 0.14882 | 0.11381 | 0.13867 | 0.18462 | 0.13519 | — | — |
| [free_filtered](../stream_lab/submission_free_filtered.csv) | 0.14853 | 0.11131 | 0.13995 | 0.18197 | 0.12654 | — | — |

## Track 2 only, ordered by replay

These files retain an older translator without matching replay scores. Their recognition scores cannot be ranked against combined scores.

| Candidate | Screen | Replay |
|---|---:|---:|
| [bigru_seed42_dual](../dec18/submission_bigru_seed42_dual.csv) | 0.23931 | 0.17491 |
| [recognition_only](../translation_lab/submission_recognition_only.csv) | 0.26375 | 0.17460 |
| [tcn_seed2026_dual](../dec18/submission_tcn_seed2026_dual.csv) | 0.25289 | 0.17064 |
| [bigru_dual](../dec18/submission_bigru_dual.csv) | 0.23124 | 0.16883 |
| [tcn_dual](../dec18/submission_tcn_dual.csv) | 0.23158 | 0.16863 |
| [gru_tcn_dual](../dec18/submission_gru_tcn_dual.csv) | 0.23501 | 0.16822 |
| [tcn_seed42_dual](../dec18/submission_tcn_seed42_dual.csv) | 0.24031 | 0.15798 |
| [dual](../../alignment/submission_dual.csv) | 0.21569 | 0.14271 |
| [reranked](../../alignment/submission_reranked.csv) | 0.19990 | 0.13786 |
| [temporal](../../alignment/submission_temporal.csv) | 0.18636 | 0.12399 |
| [anatomy](../../alignment/submission_anatomy.csv) | 0.17793 | 0.11255 |

## Source records

| Group | Local export times | Files | Record |
|---|---|---:|---|
| alignment | 16:32–16:37 | 4 | [Results](../../alignment/dual_validation.json) |
| dec18 | 17:50–17:50 | 6 | [Results](../dec18/comparison.md) |
| translation_lab | 19:13–19:13 | 7 | [Results](../translation_lab/comparison.md) |
| stream_lab | 19:37–19:37 | 9 | [Results](../stream_lab/comparison.md) |
| transfer_lab | 21:52–21:52 | 3 | [Results](../transfer_lab/comparison.md) |
| deep_study | 22:25–22:25 | 4 | [Results](../deep_study/comparison.md) |
| pose_study | 23:11–23:11 | 7 | [Results](../pose_study/comparison.md) |

[All hashes and fold scores](inventory.json) · [Clean input comparison](clean.json) · [Robustness tests](../pose_study/comparison.md) · [Earlier signer and class checks](../deep_study/comparison.md)

For this review the missing clean-aligned comparison was reconstructed from the fixed networks and the same historical classifier recipes on the same folds. Each hand-shape and temporal classifier was refitted on its original training pairs. All seven final pose exports were reproduced. See [the evaluation script](compare.py), [the verifier replay](check_clean.py) and [additional camera checks for Joint and Length](extra.py).
