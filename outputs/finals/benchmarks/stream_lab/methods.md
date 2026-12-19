# How the motion-to-text study was run

18 December 2026 · AIDA finals · Track 1

## What the papers suggested

| Research | Test on the finals landmarks |
|---|---|
| [Ko et al. on speed perturbation in speech recognition](https://www.isca-archive.org/interspeech_2015/ko15_interspeech.pdf) | Change the duration of every training clip by a random factor between 0.82 and 1.18, within the model's length limits. Warp the sampling grid smoothly while preserving frame order and both endpoints. |
| [Park et al. on SpecAugment](https://arxiv.org/abs/1904.08779) and [Bahar et al. on direct speech translation](https://aclanthology.org/2019.iwslt-1.22/) | Mask a contiguous span of up to 13% of the sequence, sometimes hiding the features of one finger as well. A separate experiment hides one hand's local shape for about 17% of the clip and leaves its wrist path visible. |
| [Nguyen, Murray and Chiang on concatenation in low-resource translation](https://aclanthology.org/2021.iwslt-1.33/) | Join complete movement clips and their complete sentences in the same order. Use six joined examples per batch of 32. Only pairs that fit are eligible. An artificial join lacks the natural transition between signs. |
| [Kim, Hori and Watanabe on joint CTC and attention](https://arxiv.org/abs/1609.06773) | Ask an auxiliary head to align words with frames in order. Compare full text with a target containing only shared words. The main decoder always learns the full sentence. Sign order can differ from written word order, so this is a hypothesis to test. |
| [Zuo, Wei and Mak on online continuous signing](https://aclanthology.org/2024.emnlp-main.619/) | Test whether an isolated-sign dictionary helps a dedicated translator. This adaptation transfers weights into a separate model and compares moving segments. It does not reproduce the paper's online gloss pipeline. |

These studies motivate the experiments. Their published results use different datasets and do not predict our scores.

## Data and architecture

The earlier landmark filter reduces 543 points to 80. It keeps the hips and excludes knees, ankles and feet. The new neural features use 42 hand landmarks, 20 lip points, the nose, two eye anchors and six pose points covering shoulders, elbows and wrists. Hips have no dedicated input channel. The shared preprocessing fallback can use other available points from the 80 if shoulder anchors are absent. The retrieval stage also reuses older landmark distances. There was no controlled hips-only comparison.

The model reads 16 to 128 time steps, with 178 values per step. Each hand uses the same shape projection. A separate path encodes position, upper-body geometry and lip motion. A causal temporal convolution and a forward GRU encode the sequence, then an attention decoder predicts one word at a time. Clip trimming, smoothing and decoder initialization use the complete clip. This is continuous motion to text with an end-of-clip prediction. We did not test live simultaneous translation.

Each isolated-sign pretraining run uses 240 updates of 64 examples with time warping and masking. A temporary classifier learns the sign labels and is then discarded. The translator gets its own copy of the encoder. It trains for 420 updates of 32 examples with dropout, label smoothing and 12% history masking. Every paired data condition uses the same update budget. The filtered bank is smaller, so each retained clip is sampled more frequently. No live Track 2 encoder is shared or updated.

Direct decoding can reorder known words and generate unseen combinations. The word vocabulary comes solely from that split's Track 1 training sentences. A separate approach learns how similar two translations are from their motion. Two boosted tree regressors use raw and query-normalized landmark distances, including short-window comparisons and dynamic time warping. The geometry scores are standardized and mixed at 35% and 65%. The decoder rescores the top 12 training sentences by mean token log likelihood, adding 0.55 times the standardized neural score. The reranker can return only a complete training sentence.

## Reading the [experiment table](comparison.md)

| Recipe | Meaning |
|---|---|
| scratch | Train the translator without isolated signs |
| all | Pretrain on every available isolated sign |
| shared | Pretrain only on signs that exactly match words in this training fold |
| matched | Use unrelated signs with the same number of clips, classes and examples per class as shared |
| weighted | Retain all signs and draw half of each batch specifically from the shared bank |
| speed, mask, occlusion | Start with shared pretraining and add the specified augmentation to sentence training |
| combined, splice | Combine speed and masking, then additionally join sentence pairs in splice |
| all_speed, all_mask, all_combined, weighted_speed, scratch_combined | Change the source of the encoder, with the suffix specifying sentence augmentation |
| ctc_all, ctc_shared | Use shared pretraining and combined augmentation. Add 0.12 times the auxiliary CTC loss on all words or on shared words only. Skip empty auxiliary targets. |
| elastic | Rank sentences from motion alone |
| restricted, unrestricted, consensus | Average neural scores before reranking. The first uses shared and mask, the second uses all and all_mask, and the third uses all four. |
| Agreement | Previous [translation and recognition study](../translation_lab/RESULTS.md) |

## Evaluation and reproducibility

- The five shuffled folds use seed 42. Each validation clip appears once. Means weight folds equally. The official Track 1 score assigns 40% to unsmoothed corpus BLEU-4, 30% to ROUGE-L and 30% to chrF++. Scoring all predictions together can give a different number from averaging folds.
- For the historical replay, 231 former semifinal training sentences and 1,614 isolated clips train the models. The 50 former semifinal test sentences are scored using labels released for the finals. This replay overlaps the random folds and was inspected during development.
- Five additional splits hold out translation signers. The largest holds out 193 of 281 clips, leaving only 88 to train on. This changes vocabulary and training size too. The isolated-sign bank may include those people. Participant IDs define the evaluation groups only.
- The dictionary applies NFC normalization and whitespace tokenization. Inflections, synonyms and alternative spellings may miss genuine relationships. Each split uses only its own training text for vocabulary, filtering and ranking. Test labels were unavailable. We inspected aggregate prediction frequencies.
- The paired analysis resamples the same clips within each fold 2,000 times, recomputing corpus scores. Intervals condition on the fitted models, reuse the same draws across seeds and omit signer clustering and the effect of trying many recipes. Use them as exploratory evidence.
- [Training and scoring events](events.jsonl), [coverage](coverage.json), [audit](audit.json), [diagnostics](diagnostics.json), [tests](verification.log) and [source snapshot](source/) are local. For a fresh run from the repository root in the mlai_env environment use `bash scripts/run_stream_study.sh`. It writes a new timestamped directory and requires the two local competition datasets and the existing translation_lab geometry, Agreement predictions and reference submission. GPU results can vary slightly.
