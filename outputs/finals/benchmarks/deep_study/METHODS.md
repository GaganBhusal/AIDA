# How the two-track study was run

[Decision and findings](RESULTS.md) · [Numerical appendix](comparison.md) · [Original plan](PROTOCOL.md) · [Spelling follow-up](spelling_plan.md)

## Data and split design

The local finals release contains 281 signed sentences and 1,737 isolated clips. The hidden files require 50 translations and 124 sign labels. Each experiment used the provided landmarks and training labels. The earlier semifinal tables identify which released labels can be held back for the replay. Names, participant identifiers and file order never enter the learned features. The training data, old model outputs and new predictions stay local.

Each track has five fixed folds with seed 42. Translation uses shuffled sentences. Recognition rotates clips from the 170 repeated classes and retains all 1,328 singleton classes as competing references. A validation label therefore always has support. This evaluates all 409 repeated-class recordings once, but cannot measure performance directly on singleton classes.

The replay withholds the former semifinal test items now labeled in the finals, 50 sentences and 123 isolated clips. It also restricts the translation dictionary to former training signs. Its examples overlap the five folds and earlier research used its scores. It is a stress test, with no claim to a blind test score.

We recorded the [T1 choice](T1_selection.json) and [T2 choice](T2_selection.json) from the final update on folds 0 and 1 at seed 943 before computing the new predictions for folds 2 through 4. We repeated the selected models at seed 287. Earlier studies have used these folds. The length and retrieval comparisons are development experiments. The density correction and spelling runs followed examination of the initial results. None of the 95% intervals corrects for all these choices.

## Motion representation

The loader selects 80 of 543 landmarks and trims long inactive ends. It interpolates tracking gaps, centers the skeleton on the shoulders and smooths motion. Neither new model uses knee, ankle or foot coordinates. For each hand we encode wrist-relative joints, bone directions, finger distances, bends, wrist and elbow positions and detection reliability. When a wrist disappears, the corresponding pose wrist supplies a fallback and finger features fade. The sign recognizer takes 288 channels. For the translator 40 additional channels capture changing lip geometry.

Each clip has two timelines. The first uses uniform sampling. The second allocates more samples to periods with high wrist speed or rapid hand-shape change. A constant component keeps pauses represented. Training statistics for normalization come from that fold's training clips. The complete clip is required for these transforms and bidirectional encoding, so this is an offline continuous-clip translator.

## Track 1 experiments

The segment-based approach in [SAGE](https://arxiv.org/abs/2507.09266) motivated learning where a visual unit begins and ends. Our model processes 96 time steps with temporal convolutions, a bidirectional GRU and local and contextual attention. A positive learned rate gives a monotone progression through a clip. Word positions can have different durations. Local attention favors the corresponding interval while contextual attention can look elsewhere in the sentence.

A batch contains 32 real signed sentences and 16 synthetic sequences of isolated signs. The full target sentence supervises the real examples. Artificial sequences supply exact training boundaries. These concatenate independently recorded signs, so they lack natural transitions and grammar. [Work on concatenation in speech translation](https://aclanthology.org/2021.iwslt-1.33/) motivated this test. We vary speed, mask channels and briefly hide frames. Synthetic alignment targets use the same time warp as their features. We never augment a validation target.

| Training arm | What changed |
|---|---|
| Fixed | Four equal-duration isolated signs in every synthetic clip. Uniform clock. |
| Variable | Between two and seven isolated signs, each with a random duration. Uniform clock. |
| Adaptive | Variable synthesis plus a learned clock, synthetic timing supervision and partial movement-based resampling. This arm tests several changes together. |

Each fit used AdamW with a peak learning rate of 0.0018, 1,350 updates, 0.055 label smoothing, synthetic loss weight 0.45 and an extra clock penalty of 3 for adaptive. Both the real sentence vocabulary and all eligible one-word isolated labels are available. There is no shared recognition checkpoint. The isolated clips act as additional training examples for a dedicated translation network.

The direct decoder estimates word count from log active duration by ridge regression. Each seed supplies its 12 best words per position, normalized over the shortlist. Word probabilities are aligned by spelling. Viterbi decoding rewards observed adjacent word pairs and discourages immediate repeats. The blended translator averages with the earlier six word models. The switch variant can use a retrieved sentence at high confidence.

[Mask-Predict](https://aclanthology.org/D19-1633/) motivated considering several lengths. Our separate 240-tree model estimates length from duration, wrist and shape movement, lip movement and peak counts. For lengths 2 through 11, we add the mean log confidence of the best words, 0.48 times the log of the smoothed length probability plus 0.02 inside the log, and a penalty of 0.08 per word away from the ridge prediction. All predictors fit the training split. The oracle diagnostic alone uses reference lengths. Export rejects the oracle on the test split.

[Luong and Manning](https://aclanthology.org/P16-1100/) motivated a follow-up on rare words. A separate GRU spells Unicode characters given frozen visual features at a word position. It learns from 12 draws of augmented training sentences and synthetic signs over 750 updates. We compared spelling every slot and spelling only when word confidence fell below 0.35. This is a small adaptation of a hybrid word and character approach.

## Track 2 experiments

The recognition encoder uses 48 time steps, a projection shared between hands and three temporal blocks with dilations 1, 2 and 4. The global representation summarizes the whole sign, halves and quarters. The local representation compares 15 ordered pairs drawn from six intervals. [Temporal-Relational CrossTransformers](https://arxiv.org/abs/2101.06184) motivated ordered relations and [HyRSM++](https://arxiv.org/abs/2301.03330) motivated bidirectional best-match pooling. We used lightweight modules trained from scratch.

Each episode samples 96 different sign labels with two observations per label. Repeat classes receive four times the sampling weight. We use different recordings whenever available. A singleton gets two independently perturbed views. The model learns to match the correct counterpart against 95 others. Perturbations include smooth time warps, shifts, speed variation, feature dropout, Gaussian noise and a short contiguous mask.

| Training arm | Research question |
|---|---|
| Dense | What does a higher-resolution global and local matcher achieve on its own? |
| Memory | Can a moving bank of previous training embeddings produce more useful negatives? [Cross-Batch Memory](https://arxiv.org/abs/1912.06798) motivated the bank. The label exclusions follow the principle of [supervised contrastive learning](https://arxiv.org/abs/2004.11362). No memory entry with the same label as a query is used as a negative. |
| Restore | Can predicting a hidden stretch of right-hand features improve the encoder? [SignBERT+](https://arxiv.org/abs/2305.04868) motivated masked reconstruction. We reconstruct 144 features with a smooth L1 auxiliary loss during supervised training. We use no parametric hand model or pretrained weights. |

AdamW uses a peak learning rate of 0.00125 over 1,500 steps. The global, ordered pair, memory and restoration terms have coefficients 1, 0.60, 0.50 and 1.50 where enabled. Inference uses the best reference per class, normalizes each row by the gap between first and tenth place, then combines global and local evidence with weights 0.55 and 0.45. Both timelines and both seeds are averaged.

An additional experiment addresses the [hubness problem in few-shot classification](https://arxiv.org/abs/2303.09352). Some references resemble unrelated signs. Following the local scaling idea in [Conneau et al.](https://arxiv.org/abs/1710.04087), each reference loses half its mean similarity to its ten nearest other-label training references. We calculate the penalty separately for global and local similarities, before pooling. Test queries never serve as neighbors for each other. In the novel-class test the reference set includes one post-training support clip from each excluded class.

## Controls and interpretation

- The ordinary translation signer test excludes a participant from sentences. The stricter version also removes their isolated signs. The latter uses seed 943 and the direct word count. The five groups contain 193, 40, 24, 22 and 2 sentences. The final group pools the two smallest signers. We score all pooled clips, avoiding equal weight for the two-example group.
- Recognition signer tests retrain both the earlier tuple encoder and the new encoder without that signer. We keep only signs represented by another signer and require at least ten supported queries. Different galleries make accuracy counts more interpretable than averaging macro F1 across signers.
- The class exclusion test removes all training recordings of the held-out signs. Once training ends, one example per missing class joins the gallery. All 1,498 labels still compete. The earlier comparison is a four-model ensemble trained under that same restriction.
- The raw official scorer assigns translation 40% BLEU-4, 30% ROUGE-L and 30% chrF++. Recognition uses 40% accuracy and 60% macro F1 over the union of true and predicted labels. Both tasks carry equal weight. Averaging the fold scores and scoring pooled sentences are different operations.
- We resampled paired clips 2,000 times within each fold, recomputing corpus BLEU and macro F1. A separate 5,000-draw recognition check resampled whole sign classes. These estimates condition on the trained models and do not account for all signer correlations, overlap of training sets or multiple comparisons.

## Reproduction and files

Run `bash scripts/run_deep_study.sh` in the project ML environment to start a fresh, sequential study with a timestamped output folder. It requires the existing semifinal and finals data, benchmark and alignment caches, prior translation and recognition models and the transfer study. It does not fetch datasets or submit. The workstation ran independent jobs concurrently for parts of this experiment. GPU arithmetic can vary slightly between runs.

[Source snapshot](source/) · [Event ledger](events.jsonl) · [Checkpoints and export hashes](audit.json) · [Paired estimates](matched.json) · [Controls](controls.json) · [Novel classes](novel.json) · [Density stress checks](stress.json) · [Tests](full_suite.log). The two initial training source files are also retained alongside the snapshot because strict split support was added during the main run. The first Track 2 decision was saved before its log writer encountered a duplicate time field. The writer was corrected and the unchanged decision recorded before the confirmation runs.
