# Research notes and reproduction

[Findings](RESULTS.md) · [Fold tables](comparison.md)

## What we borrowed from the literature

The experiments adapt published ideas to a small landmark dataset. They do not replicate the papers' benchmarks or use their pretrained weights.

| Source | Design decision and evidence |
|---|---|
| [Perrett et al., Temporal-Relational CrossTransformers](https://arxiv.org/abs/2101.06184) | Compare temporally ordered tuples of frames. Our smaller network uses five bins, ten ordered pairs and symmetric best-match pooling in place of a full cross-transformer. Compare global and tuples. |
| [Zhou et al., Domain Generalization with MixStyle](https://arxiv.org/abs/2104.02008) | Partially mix channel means and scales between examples in training batches. Compare tuples with style and drop with full. The method was sensitive to seed. |
| [BSL-1K on mouthing cues](https://arxiv.org/abs/2007.12131) | Test centered lip motion as an additional input and as a standalone diagnostic. Our landmarks provide much less detail than visual speech video. |
| [Watch, Read and Lookup](https://arxiv.org/abs/2010.04002) and [Scaling Up Sign Spotting Through Sign Language Dictionaries](https://arxiv.org/abs/2205.04152) | Use weak word presence in sentence text to learn matching across short windows. Compare isolated signs to approximate segments of other training sentences. There are no manual word timestamps. |
| [Ko et al. on speed perturbation](https://www.isca-archive.org/interspeech_2015/ko15_interspeech.pdf) and [Bahar et al. on augmentation for direct speech translation](https://aclanthology.org/2019.iwslt-1.22/) | Train on warped time grids, dropped feature channels and brief temporal gaps. The [previous matched study](../stream_lab/RESULTS.md) motivated keeping these common across the new translation arms. Their individual effect in the new encoder was not isolated. |
| [Nguyen et al. on concatenation](https://aclanthology.org/2021.iwslt-1.33/) | Train on four whole isolated clips in the order of their word targets. This supplies approximate timing. Real coarticulation and grammar are missing from the synthetic examples. |
| [Retrieve, edit and rerank](https://aclanthology.org/2020.acl-main.228/) and [Eikema and Aziz on minimum Bayes risk](https://arxiv.org/abs/2108.04718) | Test individual edits and approximate expected word and character overlap against a shortlist. The shortlist is a heuristic distribution over retrieved phrases. It is not sampled from a calibrated translation posterior. |

## Track 1

Use 60 time samples per sentence and 20 per isolated clip. The inputs from the prior study describe hands, upper-body geometry and centered lip movement. The 543-to-80 landmark filter excludes knees, ankles and feet. This study reused derived features and did not run a separate leg-removal experiment. No participant identifier is a network input.

Three independently trained sequence models use a projection, two dilated temporal blocks, a bidirectional GRU, soft temporal windows and attention over the full clip. Each output position predicts a word from a cosine classifier. A ridge regression of word count on log active duration supplies the number of slots, clipped to 2–11. Each fit uses 420 updates with 32 sentence examples, label smoothing and AdamW. Training includes time warping, channel masking and span masking. The decoder consumes the complete clip. It does not emit live captions.

- **gen_text** trains on complete sentences. **gen_dictionary** adds 64 isolated examples per update. **gen_synth** adds 16 synthetic four-word sequences. Auxiliary losses carry weight 0.4 and use training-only isolated clips with single-token labels. The main references remain intact. The default seed is 42 and suffix 137 indicates a repeat.
- **generate** combines the three models at one seed. **paired** combines both seeds. Each sums probabilities normalized over the six highest-scoring words per model and discourages repeating the preceding word. **ordered** searches for the best full path through the resulting candidate words. It rewards word pairs seen in training and penalizes adjacent duplicates. **analogy** adds word votes from visually similar training sentences. **lattice** combines those votes with word-pair evidence. **switch** chooses a whole retrieved phrase when its normalized shortlist weight exceeds 0.62 and length differs by at most one. Otherwise it uses lattice. These cutoffs are heuristics.
- **prior** is the previous filtered encoder with reranking. **agreement** is the previous multi-matcher rule. **old_speed** is the previous autoregressive generator. **rank_** variants add new per-position scores to the prior's twelve candidates. **slots** averages those scores. **duration** penalizes length error.
- **spot_context** and **spot_isolated** add word evidence from the two reference sources. We compared 68 candidate windows per sentence with each reference in nine views of movement. A boosted classifier learns if the word occurs anywhere in the sentence. Self-pairs are excluded during training. The context library uses equal-spaced approximate word centers. Isolated examples use the central 77% of the clip.
- **combine** mixes slot, duration and spotting evidence. **risk** chooses the candidate with highest expected overlap. **edit** inserts a spotted word when the sentence appears short. **copy** also allows isolated labels. **replace** substitutes a high-confidence slot prediction when lengths agree. **hybrid** switches to generation on weak or length-mismatched retrievals.

## Track 2

Each network trains for 450 AdamW updates on batches of 96 sign classes. Two different recordings are drawn when available. A single recording supplies two augmented views otherwise. Sampling upweights multi-example classes by four. The contrastive objective compares both directions. Each clip is represented by 20 time samples. Hand projections share weights between left and right.

- **global** uses a temporal pyramid. **tuples** adds a local contrastive objective with weight 0.65. Its recognition score combines global and local similarity at 55% and 45% after query-specific scaling. **drop** interpolates a three-step gap for one hand on a subset of training observations. **style** mixes feature statistics. **full** uses both interventions.
- **right** excludes left-hand features, left pose cues and inter-hand differences. **erase** randomly applies that exclusion to 42% of training examples. **erase_style** also mixes statistics. **lips** adds time-centered mouth motion to the regional representation. **mouth_only** removes hand and body evidence at the fusion layer.
- The four modes global, tuples, drop and full have three seeds each, 42, 137 and 2026. Other modes have one. Unsuffixed scores average available seed scores within a mode before prediction. **relations** averages tuples, drop and full. **all_aug** averages the eight non-mouth modes. **common** combines the earlier two verifiers, dilated temporal CNN and regional encoder. **previous** adds the earlier BiLSTM where available. The plus sign in the table means averaging baseline components first and adding the new model's score with equal influence.
- The [novel-class check](unseen.json) splits the 170 repeated labels into five disjoint sets. The encoder sees no examples of the held-out labels during optimization or normalization. At prediction time one randomly chosen example of each held-out class joins the gallery of training signs. The other recordings are queries. All 1,498 labels compete. This is a diagnostic of transfer, with different labels held out in each fold.

## Audits and limitations

The study contains 72 translation checkpoints, 126 standard recognition checkpoints and 20 recognition checkpoints for novel-class evaluation. These counts include folds, seeds and full-data fits. In addition, 24 completed word-spotting fits supplied predictions. The first spotter attempt passed an incorrect feature dimension during prediction. Its error is preserved in [the initial log](spot_initial.log). After fixing the feature axis, all splits completed. All 218 neural checkpoint hashes were verified. The full repository suite passed 48 tests with 24 warnings.

The official local score averages both tasks equally. Translation uses 40% corpus BLEU-4, 30% ROUGE-L and 30% chrF++. Recognition uses 40% accuracy and 60% macro F1 over the union of predicted and reference labels. Intervals resample matched clips within folds. For translation, corpus BLEU is recomputed from n-gram counts. Recognition recomputes the observed label union. Repeated experiments, overlapping datasets and signer clustering limit interpretation.

The data audit uses frame measurements and aggregate detection counts. Missing wrist measurements are a proxy for visibility. The same number of detected hands does not imply the same sign. The translation signer check excludes participants from sentence training only. Its largest split leaves just 88 sentences for training and the isolated bank can still include those signers. The replay uses the former semifinal training partitions for both tasks. These splits were inspected while developing the models.

## Reproduction

Run `bash scripts/run_transfer_study.sh` from the repository root with the mlai_env environment active. The script creates a fresh timestamped directory under outputs/finals/benchmarks. It expects the competition datasets, the existing alignment, dec18, translation_lab and stream_lab artifacts, and the repository's prior helper scripts. All new code and tests are also copied to [source](source/). The consolidated script runs stages serially. The original study ran some training jobs concurrently and saved earlier versions of the model script as it evolved. Numerical differences are possible on GPU.

[Population audit](population.json) · [Word spotting](spot.log) · [Seed comparisons](generation.json) · [Length-preserving control](length_control.json) · [Word paths](paths.json) · [Recognition](recognition_3.json) · [Combined scores](audit.json) · [Event history](events.jsonl)
