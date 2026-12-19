# NSL finals · Translation and recognition experiments
18 December 2026 · Team 32 bit

**Try [submission_agreement.csv](submission_agreement.csv) first.** It combines sentence retrieval and neural scoring with the regional recognition model. Its average on the two matched model-selection folds was **0.20872**. The former semifinal replay scored **0.15263**. Both use the official local scorer. No new score has been measured on Kaggle.

The main risk is how well translation transfers between signers. If a second submission is available, [submission_recognition_only.csv](submission_recognition_only.csv) keeps exactly the same 124 recognition answers and restores all 50 translations from the previous public recipe. That comparison isolates the effect of changing translation.

## Results on matched splits

| Evaluation | Translation | Recognition | Combined |
|---|---:|---:|---:|
| Fold 0 | 0.15554 | 0.23914 | 0.19734 |
| Fold 1 | 0.15183 | 0.28836 | 0.22009 |
| Mean of folds 0 and 1 | 0.15368 | 0.26375 | 0.20872 |
| Former semifinal test | 0.13066 | 0.17460 | 0.15263 |

The official metric gives each task half the weight. The two folds were used to select models and seeds. The replay uses 50 translations and 123 recognition clips whose labels became available in the finals. It overlaps with the random folds, and we inspected its results during development. None of these numbers is a blind estimate of the leaderboard. Previous public results provide a warning. The BiLSTM translation recipe with the earlier motion matcher scored 0.05398, while swapping in Squeezeformer translations scored 0.03675 despite higher local translation scores.

## Track 1 · What worked

There are 281 labeled sentences. Across five folds, 555 of 1,265 held-out word occurrences were absent from that fold's training sentences. Only four held-out sentences also appeared verbatim in the corresponding training fold. The competition assigns 40% of translation credit to unsmoothed corpus BLEU-4. A split with no matching four-word sequence receives zero for this component, as happened on the replay.

| Translation strategy | Mean of five folds | Replay | Held-out translation signers, pooled |
|---|---:|---:|---:|
| Word-level GRU from scratch | 0.09915 | 0.07373 | 0.04260 |
| Learned phrase retrieval | 0.14225 | 0.10606 | 0.04481 |
| Four retrieval rankings | 0.15733 | 0.13632 | 0.04588 |
| Neural reranking | **0.16242** | 0.12938 | 0.04552 |
| Normalized matcher and decoder | 0.15335 | 0.11698 | 0.04727 |
| **Recommended agreement rule** | **0.15605** | **0.13066** | **0.04898** |

The agreement model compares landmark sequences and short segments using hand shape, motion, and isolated-sign embeddings. Four matchers nominate training sentences. Three neural decoders score the top 12 choices given the clip. The leading phrase is retained if it also ranks in the top five of a separate matcher that normalizes each visual cue against the training library. Otherwise that matcher and the three decoders choose a replacement.

This approach can return only sentences present in the training library. It cannot translate a genuinely new sentence verbatim. We compared it against direct generation with GRUs, a temporal CNN, convolutional attention, subwords, transfer learning, word supervision, history masking, and mixed isolated-sign training. Direct generation had lower five-fold scores. See the [complete table](comparison.md) for all outcomes.

**Why the top random-fold result was passed over.** DecoderRank returned one phrase 18 times across 50 test predictions. Agreement reduced this to 11 and improved the replay and held-out-signer scores. The [normalized alternative](submission_relative.csv) reduced repetition to five but gave a lower replay score. No test labels, manual edits or per-phrase quotas were used. We inspected aggregate prediction frequencies during development.

**Generalization check.** The agreement model scored 0.15603 when all five out-of-fold predictions were scored together, compared with 0.03076 averaged across 20 mismatched reference rotations. When signers were excluded from sentence training, its pooled score dropped to 0.04898. The largest signer accounts for 193 of the 281 clips, leaving only 88 training sentences for that split. This test changes training size and vocabulary as well as signer overlap. Isolated-sign pretraining can still contain the same signers. The score cannot be attributed to signer identity alone.

## Track 2 · What changed

The added model projects each hand with shared weights, represents the upper body separately, then pools motion over the entire clip, halves and quarters. It learns by comparing augmented examples of the same sign with other signs. We tried a single projection, regional projections, and a regional model with an extra classification loss. The latter two were trained with seeds 42, 137 and 2026.

| Recognition recipe | Mean of folds 0 and 1 | Replay |
|---|---:|---:|
| Previous TCN with BiLSTM and both verifiers | 0.25289 | 0.17064 |
| Add regional encoder, seed 42 | **0.26375** | 0.17460 |
| Add regional encoder, seed 137 | 0.25831 | 0.16627 |
| Add regional encoder, seed 2026 | 0.25467 | 0.18156 |
| Add regional classifier, seed 2026 | 0.24350 | **0.18782** |

The recommended model recognized 55 of 164 validation signs, up from 53. On the replay, both models got 28 of 123 right. The small score gain came from macro F1. Folds 2–4 lack compatible BiLSTM checkpoints. Removing BiLSTM from both sides gives a matched five-fold comparison, improving from 0.17340 to 0.19340 with the new encoder. The split keeps single-example classes in training and can only evaluate repeated signs.

## Research decisions

- [Lin et al., ACL 2023](https://aclanthology.org/2023.acl-long.722/) use shared concepts in gloss-free translation. We tested recurring-word supervision as a lightweight adaptation. It did not reliably improve generation.
- [Cross-lingual few-shot sign language recognition](https://www.sciencedirect.com/science/article/pii/S0031320324001250) motivates separate representations of hand shape, location and body features. We tested shared hand projections and temporal pooling, using the competition landmarks.
- [Matching signs using dominant-hand joint positions](https://aclanthology.org/2020.signlang-1.11/) motivates comparing motion over different time scales. We used short windows with the two recognition encoders and compared their local matches.
- [Rethinking Sign Language Translation, EMNLP Findings 2025](https://aclanthology.org/2025.findings-emnlp.997/) motivates reporting signer overlap explicitly. The extra signer test revealed a substantial weakness that random validation obscured.

These are adaptations to the available data. No third-party training corpus or pretrained model was added.

## Records and reproduction

The [event log](events.jsonl) records 180 fits including 60 neural translation runs, one short CPU smoke test, 49 recognition runs and 70 sentence-matcher fits including replayed fits. These are repeated trials and controls, not 180 different architectures. [Official score audit and file hashes](audit.json) · [Detailed comparisons](comparison.md) · [Test log](tests.log) · [Prior benchmark](../dec18/comparison.md).

Run `bash scripts/run_sign_lab.sh` from the repository root in the existing ML environment to repeat the study in a separate timestamped directory. It expects the local competition data, existing alignment caches and the dec18 checkpoint library. It never submits to Kaggle. GPU results may vary slightly. All model outputs and private data remain local under ignored paths.
