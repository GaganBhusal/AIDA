# AIDA finals · What improved on each track

18 December 2026 · Team 32 bit

**Try [submission_density.csv](submission_density.csv) first.** It improved the combined score on all five matched folds and on the former semifinal test. The strongest evidence is for better sentence translation. The recognition change is promising and much less certain. No file was uploaded to Kaggle.

## What 0.20029 means

We scored our own held-out predictions with the supplied [competition metric](../../data/final-public/metric.py). We compared with the earlier [Ordered candidate](../transfer_lab/submission_ordered.csv) on identical clips. On the five-fold comparison, both sides omit the older BiLSTM because its matching validation checkpoints exist for only the first two folds. The actual CSVs include that BiLSTM in their recognition ensemble.

| Local measurement | Earlier Ordered | New density candidate | Change |
|---|---:|---:|---:|
| Translation, five-fold mean | 0.15572 | 0.18936 | +0.03364 |
| Recognition, same five-fold baseline | 0.20435 | 0.21122 | +0.00687 |
| Both tasks, same five-fold baseline | 0.18004 | **0.20029** | +0.02025 |
| Both tasks, folds 2–4 only | 0.17127 | 0.19123 | +0.01996 |
| Both tasks, full ensemble on folds 0–1 | 0.20149 | 0.21953 | +0.01804 |
| Both tasks, full ensemble on replay | 0.17695 | 0.18436 | +0.00741 |

Replay uses the 50 translations and 123 recognition clips from the former semifinal test that were released with labels in the finals. All these evaluations reuse some data from development. **0.20029 is a local comparison. The hidden score and team ranking remain unknown.** Older semifinal leaderboard numbers and the new validation scores use different samples.

The five-fold paired interval for the joint change was +0.00822 to +0.03001. The replay interval was −0.00769 to +0.02367. The exploratory five-fold result looks encouraging, while replay is also consistent with a small regression. Earlier studies used these folds, and we considered multiple decoders. Treat the intervals as measures of sensitivity to the sampled clips.

## How much training actually ran?

The earlier [training log](../transfer_lab/events.jsonl) contains 72 translation fits at 420 updates each and 146 recognition fits at 450 each. All 218 checkpoint hashes were verified. That study logged 95,940 optimizer updates in a run spanning about 11 minutes 46 seconds. Small models, cached features and concurrent GPU jobs made it fast. Those counts include seeds, folds, ablations and controls. They do not represent 218 separate architectures.

This study used 33 translation fits at 1,350 updates, 32 recognition fits at 1,500, four matched older recognition controls at 450 and two spelling probes at 750. That is **71 trained checkpoints and 95,850 optimizer updates**. The 69 main fits ran over 14 minutes 54 seconds of wall time, excluding initial feature creation and the later spelling probes. The selected translator has 747,857 parameters on the first fold and the new recognizer has 472,880. Training time alone cannot establish quality.

On the two screening folds, the selected translation recipe at seed 943 improved from 0.14721 at update 420 to 0.16265 at 1,350. The selected recognizer improved from 0.19171 at update 450 to 0.21088 at 1,500. Other curves flattened or declined toward the end. We used the scheduled final update throughout. These are within-run measurements and the learning rate schedules differ from the earlier study.

## Track 1 · What made sentences better?

The new translator learns how quickly to advance through a signed sentence. It trains on real sentences and synthetic sequences of two to seven isolated signs with known boundaries. It predicts several candidate words for each part of the movement and scores possible word orders. The final decoder considers several sentence lengths, using both movement and the model's word confidence. The recognition network trains separately.

| Translation approach | Five-fold mean | Replay | Held-out translation signers |
|---|---:|---:|---:|
| Earlier Ordered | 0.15572 | 0.16499 | 0.07189 |
| Earlier Switch | 0.16704 | 0.15676 | 0.05594 |
| New adaptive model, two seeds | 0.18261 | 0.16932 | 0.07011 |
| Average of new and earlier word predictions | 0.18574 | 0.16573 | **0.07476** |
| New model with tree-based word count | 0.18487 | 0.17472 | 0.06941 |
| New model with length search | **0.18936** | **0.17728** | 0.06823 |
| True reference length, diagnostic only | 0.19865 | 0.19221 | 0.07326 |

**What actually changed in the text?** On 281 held-out sentences, exact matches rose from two to nine. All nine were sentences missing from their respective training folds. The number with no shared word fell from 88 to 71. Word overlap increased from 339 to 376 of 1,265 tokens and correct length predictions increased from 109 to 135. The blended model recovered 387 tokens but did worse on word order and the overall score. On replay, length search still had zero exact sentences and zero BLEU-4. ROUGE-L and chrF++ account for its replay gain.

**Could it just be guessing from duration?** In a control using the 49 replay clips with another prediction of the same length, swapping outputs among clips with equal predicted word counts reduced the score from 0.17690 to 0.03478 on average across 500 rotations. The correspondence between motion and text matters beyond length. This test cannot establish that the model understands grammar.

**Where does it fail?** Across the five validation splits, 555 reference tokens were absent from the sentences used to train their respective models. Adding isolated signs still left 423 of 1,265 tokens outside the decoder vocabulary. Only 182 of 697 distinct words in the full sentence corpus exactly match isolated labels. Keeping only that intersection would discard useful sentence supervision. The [earlier vocabulary audit](../stream_lab/coverage.json) shows just 12 of 281 sentences are fully covered by the isolated dictionary.

A follow-up tested whether a character GRU could spell the missing words from the visual features. On the same two folds, word decoding scored 0.16265, character decoding 0.10019 and a confidence-based fallback 0.13057. The character decoder produced 234 tokens outside its word vocabulary and correctly recovered zero. It failed the [promotion criteria](spelling_plan.md). All four exports retain word decoding.

**Unfamiliar signers are the largest risk.** All six translation signers also appear in the isolated-sign data. The regular signer test removes their sentences but still permits their isolated clips. Removing those clips as well reduced the same single-seed translator from 0.06476 to 0.05443. One person contributes 193 of 281 sentences. This stricter check changes both the signer mix and dictionary coverage, so we cannot attribute the entire loss to signer identity.

## Track 2 · What made sign recognition better?

A higher-resolution temporal network compares a whole clip and ordered pairs of movements. We tested a larger pool of training negatives and reconstruction of short hidden hand movements. The new two-seed network on its own scored 0.20303. Averaging it with the comparable prior system scored 0.20312, just below the previous 0.20435.

The useful follow-up reduced the influence of references that also look similar to many unrelated signs. This raised the five-fold mean to 0.21122. It fixed 12 errors and lost nine correct answers, moving from 110 to 113 correct out of 409. It won three folds and lost two. The paired 95% score interval for the change was −0.00880 to +0.02182. The old and new full systems both got 31 of 123 replay clips right. Different wrong guesses changed macro F1.

| Stress test | Earlier control | New unadjusted blend | Density-adjusted blend |
|---|---:|---:|---:|
| Classes hidden during training, one reference added afterward | 39/239 | **45/239** | 44/239 |
| Entire signer excluded, only signs with another reference | 55/233 | **63/233** | 62/233 |

The first control combines four previous models under class exclusion. The second retrains a single earlier tuple model without each person. These counts describe separate tasks. See [the appendix](comparison.md) for gallery sizes and scores.

Visibility remains a major problem. At least one wrist was absent throughout 615 of 1,737 training clips and 81 of 124 recognition test clips. On validation, the density blend got just 7 of 153 queries right when no correct reference shared that visibility pattern, against 106 of 256 with a match. The evaluator uses the true label to define these groups. This information is unavailable to the predictor. A missing wrist may indicate a one-handed sign or tracking loss.

## Which file to use

| Candidate | Translation | Recognition | Full folds 0–1 | Full replay | Changed answers vs Ordered, T1 / T2 |
|---|---|---|---:|---:|---:|
| [Density](submission_density.csv) | Length search | Adjusted blend | **0.21953** | 0.18436 | 49 / 76 |
| [Length](submission_length.csv) | Length search | Earlier system | 0.21863 | 0.18310 | 49 / 0 |
| [Joint](submission_joint.csv) | Length search | Unadjusted blend | 0.21136 | **0.18762** | 49 / 74 |
| [Blended](submission_blended.csv) | Old and new word models | Earlier system | 0.21693 | 0.17732 | 40 / 0 |

I recommend Density first because it improved all five matched joint scores and both complete-system comparisons. If isolating the translation gain matters most, use Length. It keeps all 124 previous recognition answers. Joint was strongest on replay and the harder recognition checks. Blended had the strongest translation result on the ordinary signer split. There is little reason to spend four submissions at once.

## Verification and remaining work

All four files have the required header and sample order, 174 unique sequence IDs, 50 nonempty translations and 124 valid recognition labels. They passed the competition alignment check and CSV round trip. Reconstructing the two previous submissions reproduced their rows exactly. No duplicate feature arrays were found within either task. This cannot rule out near duplicates.

The [checkpoint replay](verified.json) reloaded both full-data seeds for each track on the GPU and reproduced the saved translation shortlist scores and recognition scores with zero measured difference. A separate [CPU replay](portability.json) recomputed both new components against the same previous-model caches. The CPU scores differed slightly, exceeding the original strict numerical tolerance. Three intermediate top-word choices changed across all tested lengths of one seed. **Zero final answers changed in any of the four CSVs.** The [test suite](full_suite.log) passed 57 tests with 24 warnings.

The highest-value next experiment would add independently verified word boundaries and new recordings from underrepresented signers if the contest permits them. With the current data, the first target is recovering words whose inflections differ from the dictionary while retaining grammatical word order. For recognition, the evidence favors work on mismatched visibility and signer diversity over simply extending the schedule.

[Methods and papers](METHODS.md) · [Fold tables](comparison.md) · [Event log](events.jsonl) · [Results and file hashes](audit.json) · [Text controls](controls.json) · [Spelling results](spelling.json)
