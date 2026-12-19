# AIDA finals · Can we translate a sentence we have never seen?

18 December 2026 · Team 32 bit

**I would try [submission_ordered.csv](submission_ordered.csv) first.** It produced the best result on the former semifinal test and the best translation result on held-out signers in this study. It also lost ground on the two standard folds with a complete baseline. Keep the previous [shared-rank CSV](../stream_lab/submission_shared_rank.csv). The new files have not been submitted to Kaggle.

## What changed in plain language

Previously, our strongest translator chose one of 281 training sentences. If the right sentence was missing, it could only choose something similar. The new translator estimates the number of words from the active signing time. It then looks at overlapping parts of the movement to decide what each word could be. It compares several possible words at each position and chooses a sequence using word pairs it has seen during training.

We trained three versions. One learned only from sentences. Another also saw single signs with word labels. The third practiced on artificial sequences of four isolated signs in a known order. We trained each twice. The recommended translator combines these six predictions. It can compose new sentences, although its output can still be ungrammatical.

For isolated signs, the previous model summarized an entire clip. The added model compares ordered pairs of moments. For example, a movement at the beginning and end of one clip can match the same sequence performed at a different pace. The final recognition decision gives equal weight to the previous averaged scores and this new three-seed matcher.

## The decision in numbers

Higher scores are better. These are local scores from the competition's metric.

| File | Translation on replay | Recognition on replay | Combined replay | Combined mean on folds 0 and 1 | Translation on held-out signers |
|---|---:|---:|---:|---:|---:|
| Previous shared rank | 0.13448 | 0.17460 | 0.15454 | **0.20984** | 0.04326 |
| [Ordered generation](submission_ordered.csv) | **0.16499** | **0.18892** | **0.17695** | 0.20149 | **0.07189** |
| [Switch between generation and retrieval](submission_switch.csv) | 0.15676 | **0.18892** | 0.17284 | 0.20217 | 0.05594 |
| [Switch with previous recognition](submission_translation.csv) | 0.15676 | 0.17460 | 0.16568 | 0.20809 | 0.05594 |

**How to use the files.** Ordered and Switch give identical recognition answers. Comparing them isolates the translation approach. Switch and the translation-only control have identical translations, so that comparison isolates the new recognition model. Ordered changes 50 translation and 63 recognition answers versus the previous CSV. Switch changes 35 and 63. The control changes 35 and zero.

**Why the results disagree.** The replay uses the 50 translation and 123 recognition examples that were hidden in the semifinal and labeled in the finals. We used their scores during model development. The random folds, the replay and the signer test reuse some of the same underlying data. None is a blind leaderboard estimate. The old BiLSTM has matching checkpoints for folds 0 and 1 only. In a separate five-fold comparison that removed it from both sides, Switch plus the new recognition matcher rose from 0.17762 to 0.18569 overall. The paired interval for that change ran from −0.00105 to +0.01773. On replay, Ordered gained 0.02241 with an exploratory interval of +0.00669 to +0.04004. These checks do not establish a public score of 0.2.

## Track 1 findings

- **Duration helped estimate sentence length.** Active frame count correlated 0.795 with word count in the 281 labeled clips. Duration alone does not explain the scores. Swapping Ordered predictions among clips with equal predicted word counts dropped replay performance from 0.16499 to an average of 0.03407 over 300 swaps.
- **Real sentence context helped the word spotter.** Its first predicted word occurred in the reference on 102 of 281 validation clips when it searched examples taken from sentences, versus 43 with the isolated dictionary. These libraries have different vocabularies and sizes. This comparison alone cannot establish the cause.
- **Synthetic training was useful in combination.** At seed 42 the sentence-only generator scored 0.13333 across five folds, adding isolated signs scored 0.13514 and synthetic sequences scored 0.13770. All three together reached 0.14979. With seed 137 the combined model scored 0.14553. Voting across both seeds reached 0.15375. The earlier direct generator scored 0.11020. Synthetic data alone gave a small and uncertain gain.
- **The strongest choice depends on the split.** The Switch model reached 0.16704 across five folds, versus 0.16184 previously and 0.15572 for Ordered. Ordered did better on replay and on held-out signers. The highest five-fold translation result, 0.16859 for a conservative word replacement rule, did worse on both stress tests than Ordered.
- **The language model remains limited.** Ordered cut consecutive word repetitions from 38 to 7 of 281 predictions versus simple voting. It generated 271 sentences absent from their training folds, yet exactly matched just two references. It emitted 75 words unseen in the corresponding sentence training split and only nine matched the reference by token count. On replay it had no exact sentence matches and zero BLEU-4. The gain came from ROUGE-L and chrF++. Novel output and fluent translation are different measures.

## Track 2 findings

Only 170 of 1,498 labels have multiple clips. The other 1,328 have one clip each. Ordinary validation therefore measures performance on a narrow subset of signs.

| Question | Finding |
|---|---|
| Does seeing both hands matter? | One wrist was never detected in 615 of 1,737 training clips and 81 of 124 final recognition clips. Across folds, the previous classifier got 7 of 153 queries right when none of the correct references matched the one-hand versus two-hand visibility pattern, and 105 of 256 when at least one did. |
| Did hiding the left hand solve it? | No. A right-hand model reached only 0.15287 over five folds. Simulated whole-hand loss reached 0.17151. On replay the new selected matcher still missed all 45 mismatched cases. An absent detection can represent either natural one-handed signing or tracking failure. |
| Did augmentation generalize? | The strongest single replay result of 0.20573 with style mixing and tracking gaps fell to 0.13618 and 0.16485 on other seeds. We did not select that run. Dynamic mouth features alone averaged 0.05353. |
| Did ordered motion help? | Adding the three-seed matcher to the common recognition baseline improved five-fold performance from 0.19340 to 0.20435. With the complete baseline it improved replay from 28 to 31 correct out of 123, but dropped from 55 to 53 correct on folds 0 and 1 together. |
| What if the encoder has never trained on the sign? | A separate test excluded each query class entirely from encoder training and gave it one reference afterward. The four-model average got 39 of 239 queries right across 1,498 possible labels. This measures a more difficult form of transfer. |

**The next data investment I would prioritize** is a permitted set of repeated recordings with matching meanings across signing conditions, plus verified word boundaries on a small training subset. The current data cannot cleanly separate tracking failure, signing variations and label ambiguity. No external data was used.

[Full comparisons](comparison.md) · [Papers, methods and reproduction](METHODS.md) · [Raw event log](events.jsonl) · [Score and file audit](audit.json) · [Test results](full_suite.log)
