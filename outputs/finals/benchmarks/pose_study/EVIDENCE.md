# What was wrong with the landmarks?

Two trackers report each wrist. The hand detector measures fingers relative to the hand. The pose detector measures wrists along with the rest of the body. Their depth origins differ, but their image coordinates should usually be close.

On the labeled data, fewer than 1% of visible wrist pairs disagreed by more than 0.35 shoulder widths. In the unlabeled finals clips, almost every pair disagreed. This happens on both tasks, including frames where pose confidence is high.

| Source | Before | After alignment | Median distance before → after, in shoulder widths |
|---|---:|---:|---:|
| Track 1 training | 550 / 71,568 | 550 / 71,568 | 0.064 → 0.064 |
| Track 1 test | 12,258 / 12,281 | 156 / 12,281 | 2.221 → 0.063 |
| Track 2 training | 1,028 / 243,157 | 1,028 / 243,157 | 0.064 → 0.064 |
| Track 2 test | 17,374 / 17,417 | 28 / 17,417 | 2.036 → 0.065 |

The new preprocessing estimates the depth direction from corresponding wrist pairs, checks it against the plane traced by the wrists, and estimates horizontal from the shoulders and eyes. It expresses the movement in this coordinate frame before constructing the hand, body and mouth features. This happens independently for every clip. A low discrepancy alone would be weak evidence because the transform uses the wrists. We therefore tested the effect on actual predictions.

## Independent check with frozen models

We applied fresh changes to held-out clips in folds 2–4. We kept the earlier seed 943 networks and the translation word counts fixed. The first column measures the original input. The next two columns measure the very same clips after artificial camera rotation, scale and translation, then after alignment. The last column adds noise alone to the original inputs.

| Task | Original | Changed viewpoint | After alignment | Noise alone |
|---|---:|---:|---:|---:|
| Translation | 0.15712 | 0.05565 | 0.15872 | 0.15562 |
| Recognition | 0.17693 | 0.04435 | 0.17377 | 0.18315 |

The change of viewpoint was far more damaging than the tested level of random noise. On a harder check, we changed the viewpoint, added noise and removed both hands for about 14% of the clip. Alignment improved translation from 0.04599 to 0.13044 and recognition from 0.03946 to 0.16924. Alignment recovers the reference frame, but it cannot reconstruct every missing movement.

## What new translation training contributed

On the primary two-seed stress test across five folds, the original translator got no sentences exactly right and 195 of 281 predictions shared no word with the reference. Reusing it after alignment produced five exact matches and 76 predictions with no overlap. Combining the old and retrained models after alignment produced five exact matches and 73 predictions with no overlap. On the original clean data the previous translator and the combination both got nine exact sentences right.

Strict signer separation remains difficult. Removing each held-out signer from both the sentence corpus and the isolated dictionary gave 0.05492 for the earlier clean model, 0.05534 for the retrained one and 0.05522 for their combination. These are pooled single-seed scores. Better camera handling cannot resolve missing vocabulary or differences in how people sign.

[Full numerical appendix](comparison.md) · [Papers and implementation](METHODS.md) · [Main findings](RESULTS.md)
