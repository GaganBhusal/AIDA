# Combining Pose Core and Pose Retrained · 19 December

**First choice — [trimmed blend with fixed timing](submission_crop_sync.csv).** It narrowly led both parents across five folds and led by more on the former semifinal examples. Its worst mean across the four columns was 0.19952. This is a retrospective choice among several experiments. Hidden scores remain unknown.

**Second choice — [trimmed translation blend with DTW recognition](submission_crop_dtw_only.csv).** It matched signs using only the new DTW distances. It had the best replay results and stronger recognition on excluded signers, with a lower five-fold score under camera shifts. It keeps exactly the same translations as the first choice, so comparing those two files isolates recognition.

## How much was still at the edges?

We inspected all 2,192 clips before comparing predictions. The existing encoder already keeps the interval between the first and last frame showing a hand when at least four frames have hand detections. The new rule also looks for little wrist and fingertip movement relative to the shoulders at either end. All percentages here are frame-weighted. The last column is a percentage of the frames remaining after the old crop.

| Data | Clips | Removed by old rule | Clips with low-motion edges | Further frames removed |
|---|---:|---:|---:|---:|
| Translation training | 281 | 6.55% | 73 | 1.39% |
| Translation test | 50 | 3.96% | 18 | 2.14% |
| Recognition training | 1,737 | 17.54% | 289 | 2.17% |
| Recognition test | 124 | 17.65% | 10 | 0.69% |

A stretch of at least six low-motion frames qualifies. We preserve three context frames, cap removal at 20% per end and leave interior holds intact. The detector smooths trajectories, checks either hand for activity and skips short or nearly static clips. This is a motion proxy. Only annotated sign boundaries could tell us whether a particular hold has meaning. The old rule already removed much of the easy padding in recognition.

## Scores from both tracks

The first two columns average five folds. Replay uses 50 former semifinal sentences and 123 isolated signs, now labeled. Shifted inputs use the prior study’s simulated camera transformations and noise. All comparisons use the same held-out queries, fixed training references and equal task weights. No test labels were used.

| Core / Retrained or variation | Clean | Shifted | Replay | Shifted replay |
|---|---:|---:|---:|---:|
| Core | 0.19930 | 0.19938 | 0.18025 | 0.18381 |
| [75 / 25](submission_r25.csv) | 0.20049 | 0.20000 | 0.18483 | 0.18413 |
| [50 / 50](submission_half.csv) | 0.19835 | 0.19828 | 0.19417 | 0.18754 |
| [25 / 75](submission_r75.csv) | 0.19616 | 0.19237 | 0.19783 | 0.19244 |
| Retrained | 0.19537 | 0.19229 | 0.19108 | 0.19283 |
| [50 / 50 with crop](submission_crop.csv) | 0.19948 | 0.19866 | 0.19459 | 0.18862 |
| 50 / 50 with fixed timing | 0.19830 | 0.19810 | 0.19764 | 0.19728 |
| [50 / 50 with DTW](submission_dtw.csv) | 0.19586 | 0.19759 | 0.19497 | 0.19407 |
| [Crop and fixed timing](submission_crop_sync.csv) | 0.20030 | 0.19952 | 0.20127 | 0.20182 |
| [Crop and DTW at 20%](submission_crop_dtw.csv) | 0.19795 | 0.20002 | 0.19861 | 0.19861 |
| [Crop and DTW at 100% for recognition](submission_crop_dtw_only.csv) | 0.20050 | 0.19664 | 0.20943 | 0.20968 |

The first choice’s change versus Core has a paired 95% interval of −0.00448 to +0.00723 on clean folds and −0.00658 to +0.00678 on shifted folds. On replay those intervals are +0.00819 to +0.03471 and +0.00518 to +0.03013. Both replay intervals versus Retrained include zero. The intervals use 2,000 paired clip resamples per fold and omit selection uncertainty. Replay and folds overlap. The earlier runs already used these examples. Small differences do not establish a general win.

## How the changes work

Core already includes the retrained networks. A 50/50 blend gives the new translation network 75% of the word probabilities after accounting for this overlap. The models vote before word count selection and sequence decoding. Recognition averages class similarity scores. The crop affects the added Retrained query branch and the additional frame matcher, leaving the original Core branch, training gallery and duration priors fixed. This tests inference with existing checkpoints. Training on cropped recordings remains untested.

The earlier temporal verifier already used dynamic time warping on hand-crafted features. Here we compared 16 successive learned movement vectors per sign with the same training references, using two saved recognition seeds. Fixed timing pairs identical positions. DTW lets a position match up to four steps earlier or later. The recommended recognition recipe uses 40% Core, 40% cropped Retrained and 20% fixed-time scores. The DTW-only variant replaces all three with the new DTW matcher for recognition. Translation keeps its own learned alignment because the sentence and dictionary signs do not have a one-to-one correspondence.

In isolation, cropped DTW improved the recognition score over fixed timing from 0.18428 to 0.21307 on clean folds and from 0.18453 to 0.20757 on shifted folds. Adding it at 20% to the ensemble was less consistent. On folds 2–4 alone, the 75/25 blend scored 0.19499 clean and 0.19608 shifted, compared with 0.19277 and 0.19646 for the first choice.

## Harder splits

The signer and class checks use a single seed and only the available main neural components in place of Core’s full historical ensemble. The signer split removes translation signers from both training sources. The class split supplies one reference per excluded sign after fitting. Recognition numbers are counts of correct predictions.

| Clean component check | Translation, unseen signers | Recognition, unseen signers / 233 | Excluded signs / 239 |
|---|---:|---:|---:|
| Core components | 0.05522 | 65 | 40 |
| Retrained | 0.05534 | 63 | 39 |
| 50 / 50 | 0.05496 | 63 | 41 |
| Crop and fixed timing | 0.05500 | 67 | 39 |
| Crop and DTW at 20% | 0.05500 | 69 | 41 |
| Crop and DTW at 100% | 0.05500 | 69 | 43 |

Translation for new signers is still weak. No candidate leads every check. The strongest evidence for DTW here concerns recognizing isolated signs.

[Frame counts](frames.log) · [Fold scores, track scores and paired intervals](scores.json) · [Signer and class checks](exclusions.json) · [Evaluation plan](protocol.md) · [Prediction differences](final.log)
