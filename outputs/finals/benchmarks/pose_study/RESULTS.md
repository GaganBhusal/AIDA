# AIDA finals · Correcting the camera frame

**First submission after reset — [submission_pose_core.csv](submission_pose_core.csv)**

This file uses the combination we could compare on all five folds. It contains 50 translations and 124 isolated signs. It changes 50 translations and 104 sign labels relative to the [previous density submission](../deep_study/submission_density.csv). No predictions were uploaded. The Kaggle score is unknown.

## Why this file

The two detectors in the data each locate the wrist. They disagreed by more than 0.35 shoulder widths on fewer than 1% of visible wrist pairs in training and over 99% in the actual finals test clips. After estimating a coordinate system independently for each clip, disagreement fell from 99.81% to 1.27% for translation and from 99.75% to 0.16% for recognition. These percentages measure geometry. They say nothing directly about which sign a person made.

We tested whether that discrepancy could explain poor predictions. We rotated, translated, scaled and added noise to held-out examples with known answers. The median wrist discrepancy in these simulations was 2.11 shoulder widths in translation and 2.08 in recognition, close to the observed 2.22 and 2.04. Then we scored the same examples before and after alignment. The unmodified clips provide a reference for how much performance could be recovered.

| Five-fold validation condition | Translation | Recognition | Combined |
|---|---:|---:|---:|
| Previous system on original clips | 0.18936 | 0.21122 | 0.20029 |
| Previous system on shifted clips | 0.06356 | 0.07411 | 0.06884 |
| Same shifted clips, aligned before prediction | 0.17831 | 0.21256 | 0.19543 |
| Same alignment, previous and retrained models combined | **0.18325** | **0.21551** | **0.19938** |

![Held-out scores by task and input condition](camera_study.png)

**Most of the recovery came from preprocessing.** Alignment gained 0.12659 in combined score, with a paired 95% interval of +0.10885 to +0.14211. Adding the retrained models gained about 0.00395 more, with an interval of +0.00092 to +0.00646. We averaged the two tasks equally using the supplied metric. The intervals resample clips within each fold and omit uncertainty about future signers and the actual shift.

Folds 0 and 1 informed preprocessing selection. On folds 2–4 alone the combined scores were 0.06736 before correction, 0.19172 after correction and 0.19268 with the blend. On these later folds the extra gain from blending is uncertain (95% interval −0.00226 to +0.00366). The earlier studies had already used these folds. The former semifinal replay, with 50 translations and 123 isolated signs held out, gave 0.08891, 0.17140 and 0.18381 under the same simulated conditions. The retrained neural models alone scored higher on that replay at 0.19283, but lower across the five folds at 0.19229.

This supports robustness to the simulated shift. It leaves the clean-data ceiling and the actual leaderboard score open. On clean inputs the two main neural models scored 0.19830 before the changes and 0.19592 when blended. In particular, 0.19938 is a local stress-test result. The hidden clips could also differ in signer, vocabulary, cropping or tracking errors.

## What we learned on each track

**Translation.** Plain geometric alignment won the four-way input comparison. The network combines a temporal convolution, bidirectional recurrent encoder, attention and a learned timing model. We also recomputed the sentence length estimate after alignment. Among 281 shifted validation sentences, the count with no word in common with the reference fell from 195 to 76 after alignment and to 73 after blending. Only five blended predictions matched the exact reference. Excluding each signer from both the sentence data and the isolated dictionary gave a pooled clean score of 0.05522 for the blend. This remains the clearest weakness. Some outputs are grammatically awkward or list unrelated words.

**Recognition.** Training with extra simulated camera changes followed by realignment won the input comparison. We kept the reference-based recognizer, the shape and temporal comparisons and the earlier supporting networks. On 409 shifted queries the combined recognizer went from 40 correct to 114 after alignment and 115 after blending. In a separate single-seed test of the main neural recognizer, alignment and blending raised hits from 14 to 65 out of 233 signer-excluded queries and from 4 to 41 out of 239 class-excluded queries. Class exclusion supplies one example of each held-out sign after fitting. The regular five-fold analysis can score only repeated classes. It cannot measure the 1,328 singleton classes directly.

**What we left out.** Strong smoothing and the face-relative trajectory variant lost the initial comparison. The extra BiLSTM existed for just two folds and replay. Adding it changed four of the 124 final sign labels, moved the two-fold shifted score from 0.20943 to 0.20959 and left the replay score unchanged. The [BiLSTM variant](submission_pose_fusion.csv) is kept for comparison. I would spend only one submission on this group initially.

## Audit and reproducibility

We reprocessed all 2,192 clips. We trained 25 translation networks and 29 recognition networks over 77,250 optimizer updates, plus 14 shape and temporal classifier fits. The four input choices used the same neural architectures and schedules so we could isolate the effect of preprocessing. The two tracks have independent encoders. Each selected configuration used two seeds for the five folds, replay and full training. The harder signer and class exclusions used a single seed.

The export audit covered 54 new checkpoints and 96 prediction caches. All eight main full-data checkpoints were reloaded to reproduce predictions. The previous submission was reproduced exactly before exporting the alternatives. Every CSV passed row ordering, identity, nonempty prediction and vocabulary checks. All 65 repository tests passed with 24 warnings. A verification bug during development assumed the first input view was clean. The corrected check selects the view by name and has a regression test. The training inputs were unaffected.

[Detailed diagnostics](EVIDENCE.md) · [Research, methods and reproduction](METHODS.md) · [All scores and intervals](comparison.md) · [Protocol](PROTOCOL.md) · [Run log](events.jsonl) · [File audit](audit.json) · [Source snapshot](source/)
